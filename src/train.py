"""Train the classification head of each frozen backbone.

    python -m src.train --model ResNet50            # one model (resumes automatically)
    python -m src.train --model all --data-dir path/to/Data   # dataset outside the project folder
    python -m src.train --model all                 # all four, sequentially
    python -m src.train --model all --smoke --restart   # tiny smoke test, separate output folders
    python -m src.train --model VGG16 --restart     # discard previous progress for a model
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import get_logger, load_config, load_json, results_path, save_json, set_global_seed

LOG = get_logger("train")


def run_dirs(cfg: dict, arch: str, smoke: bool) -> dict:
    tag = "_smoke" if smoke else ""
    ckpt = cfg["paths"]["checkpoints_dir"] / (f"_smoke/{arch}" if smoke else arch)
    ckpt.mkdir(parents=True, exist_ok=True)
    return dict(
        ckpt=ckpt,
        best=ckpt / "best.keras",
        last=ckpt / "last.keras",
        state=ckpt / "state.json",
        history=results_path(cfg, f"histories{tag}", f"{arch}.csv"),
        info=results_path(cfg, f"model_info{tag}", f"{arch}.json"),
        log=cfg["paths"]["logs_dir"] / f"train{tag}_{arch}.log",
    )


def _atomic_save(model, path: Path) -> None:
    tmp = path.with_name(path.stem + ".tmp.keras")
    model.save(tmp)
    os.replace(tmp, path)


def make_epoch_callback(dirs, state, history_rows, clean_train_ds, min_epochs, patience, max_epochs, log):
    """One callback for clean-train evaluation, history, best checkpoint, early stopping and resume state."""
    import keras

    class EpochManager(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self._t0 = time.time()

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            e = epoch + 1
            row = dict(epoch=e,
                       train_loss=logs["loss"], train_accuracy=logs["accuracy"], train_error=1.0 - logs["accuracy"],
                       val_loss=logs["val_loss"], val_accuracy=logs["val_accuracy"], val_error=1.0 - logs["val_accuracy"])
            if clean_train_ds is not None:
                r = self.model.evaluate(clean_train_ds, verbose=0, return_dict=True)
                row.update(clean_train_loss=r["loss"], clean_train_accuracy=r["accuracy"],
                           clean_train_error=1.0 - r["accuracy"])

            # Lowest validation classification error wins; an exact tie is broken by lower val loss.
            improved = (row["val_error"] < state["best_val_error"] - 1e-12 or
                        (abs(row["val_error"] - state["best_val_error"]) <= 1e-12
                         and row["val_loss"] < state["best_val_loss"]))
            if improved:
                _atomic_save(self.model, dirs["best"])
                state.update(best_epoch=e, best_val_error=row["val_error"], best_val_loss=row["val_loss"])
            row["is_best_so_far"] = improved
            row["epoch_seconds"] = time.time() - self._t0
            history_rows.append(row)
            pd.DataFrame(history_rows).to_csv(dirs["history"], index=False)

            state["epochs_completed"] = e
            state["train_seconds"] += row["epoch_seconds"]
            stop = e >= min_epochs and (e - state["best_epoch"]) >= patience
            if stop:
                state["stop_reason"] = f"early_stopping (no improvement for {patience} epochs after epoch {state['best_epoch']})"
                self.model.stop_training = True
            elif e >= max_epochs:
                state["stop_reason"] = "max_epochs"
            state["finished"] = bool(stop or e >= max_epochs)
            _atomic_save(self.model, dirs["last"])  # resume point, saved after the best checkpoint
            save_json(state, dirs["state"])
            extra = f" clean_train_err={row['clean_train_error']:.4f}" if "clean_train_error" in row else ""
            log.info("epoch %d: train_err=%.4f val_err=%.4f val_loss=%.4f%s best=%d (%.4f) %.0fs%s",
                     e, row["train_error"], row["val_error"], row["val_loss"], extra, state["best_epoch"],
                     state["best_val_error"], row["epoch_seconds"], "  <- saved best" if improved else "")

    return EpochManager()


def smoke_subset(images, labels, per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(labels.argmax(1) == c), per_class, replace=False)
                          for c in range(labels.shape[1])])
    return images[np.sort(idx)], labels[np.sort(idx)]


def train_model(arch: str, cfg: dict, smoke: bool = False, restart: bool = False,
                max_epochs: int | None = None) -> dict:
    import keras

    from src.data import build_augmentation, load_split_images, make_dataset
    from src.models import backbone_name, build_model, load_trained_model, parameter_summary, weights_fingerprint

    t = cfg["training"]
    seed = cfg["seed"]
    min_epochs, patience = (1, 1) if smoke else (t["min_epochs"], t["patience"])
    max_epochs = max_epochs or (2 if smoke else t["max_epochs"])
    dirs = run_dirs(cfg, arch, smoke)
    log = get_logger(f"train.{arch}{'.smoke' if smoke else ''}", dirs["log"])

    if restart:
        for key in ("best", "last", "state", "history"):
            dirs[key].unlink(missing_ok=True)
    state = load_json(dirs["state"]) if dirs["state"].exists() and dirs["last"].exists() else None
    if state and state.get("finished"):
        # A run that only hit its epoch limit can be extended by asking for more epochs.
        if state["stop_reason"] == "max_epochs" and state["epochs_completed"] < max_epochs:
            state["finished"] = False
        else:
            log.info("%s already finished (%d epochs, best epoch %d); use --restart to retrain",
                     arch, state["epochs_completed"], state["best_epoch"])
            return state

    # A resumed run continues with a fresh shuffle/augmentation stream instead of replaying the
    # first epoch's batches (resumed runs are therefore not bit-identical to uninterrupted ones).
    stream_seed = seed + (state["epochs_completed"] if state else 0)
    set_global_seed(stream_seed)
    train_x, train_y, _ = load_split_images(cfg, "train")
    val_x, val_y, _ = load_split_images(cfg, "val")
    if smoke:
        train_x, train_y = smoke_subset(train_x, train_y, 6, seed)
        val_x, val_y = smoke_subset(val_x, val_y, 3, seed)
    log.info("%s: %d training / %d validation images, batch size %d", arch, len(train_x), len(val_x), t["batch_size"])

    train_ds = make_dataset(train_x, train_y, t["batch_size"], training=True,
                            augmenter=build_augmentation(cfg, seed=stream_seed), seed=stream_seed)
    val_ds = make_dataset(val_x, val_y, t["eval_batch_size"], training=False)
    clean_ds = (make_dataset(train_x, train_y, t["eval_batch_size"], training=False)
                if t["eval_clean_train_each_epoch"] else None)

    if state:
        model = load_trained_model(dirs["last"])
        history_rows = pd.read_csv(dirs["history"]).to_dict("records") if dirs["history"].exists() else []
        history_rows = [r for r in history_rows if r["epoch"] <= state["epochs_completed"]]
        log.info("Resuming %s after epoch %d (best epoch %d, val error %.4f)", arch,
                 state["epochs_completed"], state["best_epoch"], state["best_val_error"])
    else:
        model = build_model(arch, cfg)
        history_rows = []
        state = dict(model=arch, epochs_completed=0, best_epoch=0, best_val_error=float("inf"),
                     best_val_loss=float("inf"), train_seconds=0.0, finished=False, stop_reason="",
                     backbone_fingerprint_imagenet=weights_fingerprint(model.get_layer(backbone_name(arch))),
                     resumed_at_epochs=[])
        log.info("Built %s: %s", arch, parameter_summary(model, arch))
    if state["epochs_completed"]:
        state["resumed_at_epochs"].append(state["epochs_completed"])

    callback = make_epoch_callback(dirs, state, history_rows, clean_ds, min_epochs, patience, max_epochs, log)
    model.fit(train_ds, validation_data=val_ds, epochs=max_epochs, initial_epoch=state["epochs_completed"],
              callbacks=[callback], verbose=2 if smoke else 0)

    # Final checks on the selected checkpoint: frozen weights unchanged, parameter counts.
    best = load_trained_model(dirs["best"])
    fp_best = weights_fingerprint(best.get_layer(backbone_name(arch)))
    fp_last = weights_fingerprint(model.get_layer(backbone_name(arch)))
    info = dict(
        **parameter_summary(best, arch),
        epochs_completed=state["epochs_completed"], best_epoch=state["best_epoch"],
        best_val_error=state["best_val_error"], best_val_loss=state["best_val_loss"],
        stop_reason=state["stop_reason"], train_seconds=state["train_seconds"],
        resumed_at_epochs=state["resumed_at_epochs"],
        backbone_unchanged_best=fp_best == state["backbone_fingerprint_imagenet"],
        backbone_unchanged_last=fp_last == state["backbone_fingerprint_imagenet"],
        backbone_fingerprint=fp_best, batch_size=t["batch_size"], learning_rate=t["learning_rate"],
        max_epochs=max_epochs, min_epochs=min_epochs, patience=patience, smoke=smoke,
    )
    save_json(info, dirs["info"])
    if not (info["backbone_unchanged_best"] and info["backbone_unchanged_last"]):
        raise RuntimeError(f"{arch}: pretrained backbone weights changed during training")
    log.info("Finished %s: %d epochs, best epoch %d, best val error %.4f, %.1f min, backbone unchanged",
             arch, state["epochs_completed"], state["best_epoch"], state["best_val_error"], state["train_seconds"] / 60)
    del model, best
    keras.backend.clear_session()
    gc.collect()
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", default=["all"], help="architecture name(s) or 'all'")
    parser.add_argument("--smoke", action="store_true", help="2-epoch run on 42 images; outputs kept separate")
    parser.add_argument("--restart", action="store_true", help="ignore and overwrite previous progress")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="override training.max_epochs (e.g. to extend a run that hit the limit)")
    parser.add_argument("--data-dir", default=None, help="original dataset folder (contains seg_train/, seg_test/)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config, data_dir=args.data_dir)
    archs = cfg["model"]["architectures"] if args.model == ["all"] else args.model
    unknown = set(archs) - set(cfg["model"]["architectures"])
    if unknown:
        parser.error(f"unknown architecture(s) {sorted(unknown)}")
    for arch in archs:
        train_model(arch, cfg, smoke=args.smoke, restart=args.restart, max_epochs=args.max_epochs)


if __name__ == "__main__":
    main()
