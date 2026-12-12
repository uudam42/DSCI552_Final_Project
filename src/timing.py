"""Training-time accounting that does not count periods in which the computer was asleep.

``epoch_seconds`` in each training history is wall-clock time. If macOS sleeps during an epoch
(for example when the laptop lid is closed), the training process is suspended and resumes on
wake, so that epoch's wall-clock time includes the sleep. This module removes those periods.

* ``--extract-sleep-log`` (macOS only) reads ``pmset -g log`` and saves every sleep interval,
  from "Entering Sleep state" to the next "Wake"/"DarkWake", to ``logs/system_sleep_intervals.csv``.
* Each epoch's interval is reconstructed as [t_end - epoch_seconds, t_end], with t_end taken from
  the timestamp of that epoch's line in ``logs/train_<model>.log`` (1 s resolution; it is logged
  just after the epoch's timer stops, so intervals are accurate to a few seconds).
* The overlap with the sleep intervals is subtracted to give awake seconds per epoch.

Outputs ``results/training_time_per_epoch.csv`` and ``results/training_time_summary.csv``.
Epoch time includes the extra pass over the un-augmented training set that this project runs
after every epoch for the error curves, so it is larger than the cost of training alone.

Usage:  python -m src.timing [--extract-sleep-log]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.config import get_logger, load_config, load_json, relative_to_root, results_path

LOG = get_logger("timing")
TS_FMT = "%Y-%m-%d %H:%M:%S"
SLEEP_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) [+-]\d{4} +Sleep\s+Entering Sleep state due to '([^']*)'")
WAKE_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) [+-]\d{4} +(?:Dark)?Wake\s+(?:Dark)?Wake from")
EPOCH_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) INFO train\.(\w+): epoch (\d+): ")


def sleep_intervals_path(cfg):
    return cfg["paths"]["logs_dir"] / "system_sleep_intervals.csv"


def extract_sleep_log(cfg) -> pd.DataFrame:
    """Parse ``pmset -g log`` into sleep intervals and save them (macOS only)."""
    if sys.platform != "darwin":
        raise SystemExit("--extract-sleep-log needs macOS (pmset)")
    text = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, check=True).stdout
    rows, start, reason = [], None, None
    for line in text.splitlines():
        if m := SLEEP_RE.match(line):
            if start is None:
                start, reason = m.group(1), m.group(2)
        elif (m := WAKE_RE.match(line)) and start is not None:
            secs = (datetime.strptime(m.group(1), TS_FMT) - datetime.strptime(start, TS_FMT)).total_seconds()
            rows.append({"sleep_start": start, "wake": m.group(1), "seconds": secs, "reason": reason})
            start = None
    df = pd.DataFrame(rows, columns=["sleep_start", "wake", "seconds", "reason"])
    # Keep only the training window: from the first line of the earliest training log onwards.
    firsts = []
    for arch in cfg["model"]["architectures"]:
        log_file = cfg["paths"]["logs_dir"] / f"train_{arch}.log"
        if log_file.exists():
            with open(log_file) as f:
                firsts.append(f.readline()[:19])
    if firsts:
        df = df[df["wake"] >= min(firsts)]
    path = sleep_intervals_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():  # pmset rotates its log: keep intervals saved earlier
        df = pd.concat([pd.read_csv(path), df]).drop_duplicates(["sleep_start", "wake"])
    df = df.sort_values("sleep_start").reset_index(drop=True)
    df.to_csv(path, index=False)
    LOG.info("Saved %d sleep intervals to %s", len(df), relative_to_root(path))
    return df


def _epoch_end_times(log_file) -> dict[int, datetime]:
    """Timestamp of the last log line for each epoch (a resumed run overwrites earlier attempts)."""
    ends = {}
    with open(log_file) as f:
        for line in f:
            if m := EPOCH_RE.match(line):
                ends[int(m.group(3))] = datetime.strptime(m.group(1), TS_FMT)
    return ends


def _overlap_seconds(start: datetime, end: datetime, intervals: list[tuple[datetime, datetime]]) -> float:
    return sum(max(0.0, (min(end, w) - max(start, s)).total_seconds()) for s, w in intervals)


def training_time_tables(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = sleep_intervals_path(cfg)
    if path.exists():
        sl = pd.read_csv(path)
        intervals = [(datetime.strptime(a, TS_FMT), datetime.strptime(b, TS_FMT))
                     for a, b in zip(sl["sleep_start"], sl["wake"])]
    else:
        LOG.warning("%s not found: sleep time cannot be subtracted", relative_to_root(path))
        intervals = []

    per_epoch, summary = [], []
    for arch in cfg["model"]["architectures"]:
        hist_path = results_path(cfg, "histories", f"{arch}.csv")
        info_path = results_path(cfg, "model_info", f"{arch}.json")
        if not (hist_path.exists() and info_path.exists()):
            continue
        hist, info = pd.read_csv(hist_path), load_json(info_path)
        ends = _epoch_end_times(cfg["paths"]["logs_dir"] / f"train_{arch}.log")
        missing = sorted(set(hist["epoch"]) - set(ends))
        if missing:
            raise RuntimeError(f"{arch}: no log timestamp for epochs {missing}")
        for e, secs in zip(hist["epoch"], hist["epoch_seconds"]):
            end = ends[int(e)]
            slept = min(secs, _overlap_seconds(end - timedelta(seconds=float(secs)), end, intervals))
            per_epoch.append({"model": arch, "epoch": int(e), "epoch_end": end.strftime(TS_FMT),
                              "wall_seconds": secs, "sleep_seconds": slept, "awake_seconds": secs - slept})
        ep = pd.DataFrame([r for r in per_epoch if r["model"] == arch])
        clean = ep[ep["sleep_seconds"] == 0]["awake_seconds"]
        slept = ep[ep["sleep_seconds"] > 0]["awake_seconds"]
        best = int(info["best_epoch"])
        summary.append({
            "model": arch, "epochs_completed": int(info["epochs_completed"]), "best_epoch": best,
            "wall_clock_minutes": ep["wall_seconds"].sum() / 60,
            "sleep_minutes": ep["sleep_seconds"].sum() / 60,
            "awake_minutes": ep["awake_seconds"].sum() / 60,
            "awake_minutes_to_best_epoch": ep.loc[ep["epoch"] <= best, "awake_seconds"].sum() / 60,
            "n_epochs_overlapping_sleep": int((ep["sleep_seconds"] > 0).sum()),
            "median_awake_seconds_per_epoch": float(ep["awake_seconds"].median()),
            "median_seconds_epochs_without_sleep": float(clean.median()) if len(clean) else np.nan,
            "median_awake_seconds_epochs_with_sleep": float(slept.median()) if len(slept) else np.nan,
        })
    return pd.DataFrame(per_epoch), pd.DataFrame(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extract-sleep-log", action="store_true", help="read pmset -g log first (macOS)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    if args.extract_sleep_log:
        extract_sleep_log(cfg)
    per_epoch, summary = training_time_tables(cfg)
    for name, df in (("training_time_per_epoch.csv", per_epoch), ("training_time_summary.csv", summary)):
        df.to_csv(results_path(cfg, name), index=False)
        LOG.info("Saved results/%s (%d rows)", name, len(df))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
