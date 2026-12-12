"""Independent check that training did not change the pretrained ImageNet backbone weights.

For every architecture this script

1. builds the complete original network directly from ``keras.applications`` with ImageNet
   weights (a fresh copy that never went through the training code) and removes ``predictions``;
2. loads the saved ``best.keras`` and ``last.keras`` checkpoints;
3. compares every backbone weight tensor element by element: convolution and dense kernels,
   biases, BatchNorm gamma/beta and BatchNorm moving mean/variance;
4. confirms that the saved backbone has no trainable weights and that every trainable weight in
   the saved model belongs to the new classification head;
5. checks that the fingerprint recorded at the start of training equals the fingerprint of the
   fresh ImageNet weights;
6. checks the feature layer against the original network: the saved backbone ends at the layer
   that feeds the 1000-way ``predictions`` layer of the original Keras model and contains every
   original layer except ``predictions``.

As a positive control it also reports how much the head weights differ between the best and
the last checkpoint, which shows that training updated the parameters it was allowed to update.

Outputs: ``results/backbone_verification.csv`` (one row per model) and
``results/backbone_verification_tensors.csv`` (one row per checkpoint and backbone tensor).

Usage:  python -m src.verify_backbone [--model ResNet50 ...]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import get_logger, load_config, load_json, relative_to_root, results_path

LOG = get_logger("verify_backbone")


def _arrays(weights) -> list[tuple[str, np.ndarray]]:
    import keras
    return [(w.path, np.asarray(keras.ops.convert_to_numpy(w))) for w in weights]


def _compare(reference: list, candidate: list, model: str, checkpoint: str) -> tuple[list[dict], bool, float]:
    if len(reference) != len(candidate):
        raise RuntimeError(f"{model} {checkpoint}: {len(candidate)} backbone tensors, expected {len(reference)}")
    rows, all_equal, max_diff = [], True, 0.0
    for (ref_path, ref), (cand_path, cand) in zip(reference, candidate):
        # Paths may carry a different outer prefix; the layer/variable suffix must agree.
        if ref_path.split("/")[-2:] != cand_path.split("/")[-2:] or ref.shape != cand.shape:
            raise RuntimeError(f"{model} {checkpoint}: tensor mismatch {ref_path} {ref.shape} vs {cand_path} {cand.shape}")
        equal = bool(np.array_equal(ref, cand))
        diff = float(np.max(np.abs(ref.astype(np.float64) - cand.astype(np.float64)))) if ref.size else 0.0
        all_equal &= equal
        max_diff = max(max_diff, diff)
        rows.append({"model": model, "checkpoint": checkpoint, "tensor": "/".join(ref_path.split("/")[-2:]),
                     "shape": "x".join(map(str, ref.shape)), "n_values": int(ref.size),
                     "is_bn_moving_stat": ref_path.endswith(("moving_mean", "moving_variance")),
                     "identical": equal, "max_abs_diff": diff})
    return rows, all_equal, max_diff


def _is_input(layer) -> bool:
    import keras
    return isinstance(layer, keras.layers.InputLayer)


def original_network(arch: str, input_size: int):
    """The complete original Keras ImageNet classifier and the layer that feeds its 1000-way
    ``predictions`` layer. Built here directly from ``keras.applications``, independently of
    ``src.models.build_feature_extractor``."""
    from src.models import ARCHITECTURES

    full = ARCHITECTURES[arch]["constructor"](weights="imagenet", include_top=True,
                                              input_shape=(input_size, input_size, 3))
    return full, full.get_layer("predictions").input._keras_history.operation


def _layer_names(model) -> list[str]:
    # Input layers are left out: their names are auto-generated per session ("input_layer_1", ...).
    return [l.name for l in model.layers if l.name != "predictions" and not _is_input(l)]


def verify_model(arch: str, cfg: dict) -> tuple[dict, list[dict]]:
    import keras

    from src.models import backbone_name, load_trained_model, weights_fingerprint
    from src.train import run_dirs

    dirs = run_dirs(cfg, arch, smoke=False)
    state = load_json(dirs["state"])
    if not state.get("finished"):
        raise RuntimeError(f"{arch}: training has not finished ({state.get('epochs_completed')} epochs so far)")

    full, feeding = original_network(arch, cfg["data"]["image_size"])
    orig_penultimate, orig_dim, orig_layers = feeding.name, int(feeding.output.shape[-1]), _layer_names(full)
    reference_model = keras.Model(full.inputs, feeding.output)  # the original network minus `predictions`
    reference = _arrays(reference_model.weights)
    fp_fresh = weights_fingerprint(reference_model)

    row = {"model": arch, "original_penultimate_layer": orig_penultimate, "original_feature_dim": orig_dim,
           "n_backbone_tensors": len(reference),
           "n_backbone_values": int(sum(a.size for _, a in reference)),
           "n_bn_moving_stat_tensors": int(sum(p.endswith(("moving_mean", "moving_variance")) for p, _ in reference)),
           "fingerprint_fresh_imagenet": fp_fresh,
           "fingerprint_at_training_start": state["backbone_fingerprint_imagenet"],
           "start_fingerprint_matches_fresh_imagenet": fp_fresh == state["backbone_fingerprint_imagenet"]}
    tensor_rows, heads = [], {}
    for checkpoint in ("best", "last"):
        model = load_trained_model(dirs[checkpoint])
        backbone = model.get_layer(backbone_name(arch))
        rows, equal, max_diff = _compare(reference, _arrays(backbone.weights), arch, checkpoint)
        tensor_rows += rows
        outside_head = [w.path for w in model.trainable_weights if not w.path.split("/")[0].startswith("head_")]
        if checkpoint == "best":
            row.update(saved_feature_layer=backbone.layers[-1].name, saved_feature_dim=int(backbone.output.shape[-1]),
                       saved_layers_equal_original_without_predictions=_layer_names(backbone) == orig_layers)
        row.update({f"{checkpoint}_all_tensors_identical": equal,
                    f"{checkpoint}_max_abs_diff": max_diff,
                    f"{checkpoint}_fingerprint": weights_fingerprint(backbone),
                    f"{checkpoint}_backbone_trainable_weights": len(backbone.trainable_weights),
                    f"{checkpoint}_trainable_weights_outside_head": len(outside_head)})
        heads[checkpoint] = {w.path: np.asarray(keras.ops.convert_to_numpy(w)) for w in model.weights
                             if w.path.split("/")[0].startswith("head_")}
        del model
        keras.backend.clear_session()

    row["head_max_abs_diff_best_vs_last"] = float(max(np.max(np.abs(heads["best"][k] - heads["last"][k]))
                                                      for k in heads["best"]))
    row["best_epoch"], row["epochs_completed"] = state["best_epoch"], state["epochs_completed"]
    row["penultimate_layer_correct"] = bool(
        row["saved_feature_layer"] == orig_penultimate and row["saved_feature_dim"] == orig_dim
        and row["saved_layers_equal_original_without_predictions"])
    row["head_trained"] = bool(row["head_max_abs_diff_best_vs_last"] > 0)
    row["backbone_unchanged"] = bool(
        row["start_fingerprint_matches_fresh_imagenet"]
        and all(row[f"{c}_all_tensors_identical"] and row[f"{c}_backbone_trainable_weights"] == 0
                and row[f"{c}_trainable_weights_outside_head"] == 0 for c in ("best", "last")))
    LOG.info("%s: %d tensors (%d values, %d BN moving-stat tensors); best identical=%s, last identical=%s, "
             "max |diff| best=%g last=%g; head changed best->last by up to %.4g; verdict unchanged=%s",
             arch, row["n_backbone_tensors"], row["n_backbone_values"], row["n_bn_moving_stat_tensors"],
             row["best_all_tensors_identical"], row["last_all_tensors_identical"], row["best_max_abs_diff"],
             row["last_max_abs_diff"], row["head_max_abs_diff_best_vs_last"], row["backbone_unchanged"])
    return row, tensor_rows


def write_markdown_summary(cfg: dict, csv_path) -> None:
    """Human-readable version of backbone_verification.csv (results/backbone_verification.md)."""
    df = pd.read_csv(csv_path)
    yes = lambda v: "yes" if bool(v) else "**NO**"
    lines = ["# Backbone verification", "",
             "Saved checkpoints compared with a fresh copy of the ImageNet weights from `keras.applications`",
             "(`python -m src.verify_backbone`). Every backbone tensor is compared element by element, including",
             "BatchNorm moving means and variances.", "",
             "| Model | Feature layer (dim) | Same layers as original minus `predictions` | Backbone tensors (values) "
             "| BN moving-stat tensors | best.keras identical (max abs diff) | last.keras identical (max abs diff) "
             "| Trainable backbone weights | Head changed best vs last (max abs diff) | Verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        verdict = "PASS" if r.backbone_unchanged and r.penultimate_layer_correct and r.head_trained else "FAIL"
        lines.append(
            f"| {r.model} | `{r.saved_feature_layer}` ({int(r.saved_feature_dim)}) | {yes(r.penultimate_layer_correct)} "
            f"| {r.n_backbone_tensors} ({int(r.n_backbone_values):,}) | {r.n_bn_moving_stat_tensors} "
            f"| {yes(r.best_all_tensors_identical)} ({r.best_max_abs_diff:g}) "
            f"| {yes(r.last_all_tensors_identical)} ({r.last_max_abs_diff:g}) "
            f"| {r.best_backbone_trainable_weights} | {yes(r.head_trained)} ({r.head_max_abs_diff_best_vs_last:.3g}) "
            f"| {verdict} |")
    lines += ["", "The fingerprint recorded before the first training epoch equals the fingerprint of the fresh weights "
              f"for {int(df['start_fingerprint_matches_fresh_imagenet'].sum())} of {len(df)} models. "
              "Per-tensor results: `results/backbone_verification_tensors.csv`."]
    path = results_path(cfg, "backbone_verification.md")
    path.write_text("\n".join(lines) + "\n")
    LOG.info("Saved %s", relative_to_root(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", default=["all"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    tf.config.set_visible_devices([], "GPU")  # weight comparison only: keep the GPU free for training

    cfg = load_config(args.config) if args.config else load_config()
    archs = cfg["model"]["architectures"] if args.model == ["all"] else args.model
    summary, tensors = [], []
    for arch in archs:
        row, rows = verify_model(arch, cfg)
        summary.append(row)
        tensors += rows

    order = {a: i for i, a in enumerate(cfg["model"]["architectures"])}
    out = {"summary": (results_path(cfg, "backbone_verification.csv"), pd.DataFrame(summary)),
           "tensors": (results_path(cfg, "backbone_verification_tensors.csv"), pd.DataFrame(tensors))}
    for path, df in out.values():
        if path.exists() and args.model != ["all"]:
            old = pd.read_csv(path)
            df = pd.concat([old[~old["model"].isin(archs)], df], ignore_index=True)
        df = df.sort_values("model", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
        df.to_csv(path, index=False)
        LOG.info("Saved %s (%d rows)", relative_to_root(path), len(df))

    write_markdown_summary(cfg, out["summary"][0])
    failed = [r["model"] for r in summary
              if not (r["backbone_unchanged"] and r["penultimate_layer_correct"] and r["head_trained"])]
    if failed:
        raise SystemExit(f"Backbone check failed for: {failed} (see results/backbone_verification.csv)")


if __name__ == "__main__":
    main()
