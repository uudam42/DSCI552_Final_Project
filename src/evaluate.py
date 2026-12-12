"""Evaluate the best checkpoint of every model on the training (no augmentation), validation and test sets.

    python -m src.evaluate                  # all models, then the statistical comparison
    python -m src.evaluate --model VGG16    # one model (metrics.csv is updated for that model only)
    python -m src.evaluate --smoke          # evaluate the smoke-test checkpoints
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from src.config import get_logger, load_config, load_json, results_path, save_json
from src.data import SPLITS, load_class_names, load_split_images, make_dataset

LOG = get_logger("evaluate")
METRICS = ["accuracy", "classification_error", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro"]


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_classes: int) -> dict:
    """Macro-averaged multi-class metrics. Undefined values are reported, never invented."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = y_prob.argmax(axis=1)
    labels = np.arange(n_classes)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    notes = []
    never_predicted = labels[np.bincount(y_pred, minlength=n_classes) == 0]
    if len(never_predicted):
        notes.append(f"precision of never-predicted classes {never_predicted.tolist()} set to 0 (zero division)")
    absent = labels[np.bincount(y_true, minlength=n_classes) == 0]
    if len(absent):
        notes.append(f"classes {absent.tolist()} absent from y_true: recall set to 0 (zero division)")
    try:  # one-vs-rest AUC per class from the predicted probabilities, then the unweighted mean
        auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels))
        if np.isnan(auc):  # recent scikit-learn returns NaN instead of raising
            notes.append(f"ROC-AUC undefined: classes {absent.tolist()} have no positive samples")
    except ValueError as exc:
        auc = float("nan")
        notes.append(f"ROC-AUC undefined: {exc}")
    acc = accuracy_score(y_true, y_pred)
    return dict(n_samples=len(y_true), accuracy=acc, classification_error=1.0 - acc, precision_macro=precision,
                recall_macro=recall, f1_macro=f1, roc_auc_ovr_macro=auc, notes="; ".join(notes))


def predict_probabilities(model, images: np.ndarray, batch_size: int) -> np.ndarray:
    dummy = np.zeros((len(images), model.output_shape[-1]), dtype="float32")
    ds = make_dataset(images, dummy, batch_size, training=False)  # fixed order, no augmentation
    return model.predict(ds, verbose=0)


def evaluate_model(arch: str, cfg: dict, smoke: bool = False) -> list[dict]:
    import keras

    from src.models import load_trained_model
    from src.train import run_dirs, smoke_subset

    tag = "_smoke" if smoke else ""
    class_names = load_class_names(cfg)
    n_classes = len(class_names)
    dirs = run_dirs(cfg, arch, smoke)
    state = load_json(dirs["state"])
    if not state.get("finished"):
        raise RuntimeError(f"{arch}: training has not finished; run `python -m src.train --model {arch}`")
    model = load_trained_model(dirs["best"])
    rows = []
    for split in SPLITS:
        images, labels, manifest = load_split_images(cfg, split)
        if smoke:
            images, labels = smoke_subset(images, labels, 3, cfg["seed"])
            manifest = None
        prob = predict_probabilities(model, images, cfg["training"]["eval_batch_size"])
        y_true = labels.argmax(axis=1)
        if prob.shape != (len(images), n_classes) or not np.allclose(prob.sum(axis=1), 1.0, atol=1e-3):
            raise RuntimeError(f"{arch}/{split}: invalid probability matrix")

        pred = prob.argmax(axis=1)
        out = pd.DataFrame({"filepath": manifest["filepath"] if manifest is not None else np.arange(len(y_true)),
                            "true_index": y_true, "true_label": np.array(class_names)[y_true],
                            "pred_index": pred, "pred_label": np.array(class_names)[pred]})
        for i, c in enumerate(class_names):
            out[f"prob_{c}"] = prob[:, i]
        out.to_csv(results_path(cfg, f"predictions{tag}", f"{arch}_{split}.csv"), index=False)

        m = compute_metrics(y_true, prob, n_classes)
        rows.append(dict(model=arch, split=split, **m))

        report = classification_report(y_true, pred, labels=range(n_classes), target_names=class_names,
                                       output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(results_path(cfg, f"classification_reports{tag}", f"{arch}_{split}.csv"))
        cm = confusion_matrix(y_true, pred, labels=range(n_classes))
        pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
            results_path(cfg, f"confusion_matrices{tag}", f"{arch}_{split}.csv"))
        LOG.info("%s %-5s acc=%.4f P=%.4f R=%.4f F1=%.4f AUC=%.4f", arch, split, m["accuracy"],
                 m["precision_macro"], m["recall_macro"], m["f1_macro"], m["roc_auc_ovr_macro"])

    # The restored checkpoint must reproduce the validation accuracy logged at its best epoch.
    hist = pd.read_csv(dirs["history"])
    logged = float(hist.loc[hist["epoch"] == state["best_epoch"], "val_accuracy"].iloc[0])
    recomputed = next(r["accuracy"] for r in rows if r["split"] == "val")
    check = dict(model=arch, best_epoch=state["best_epoch"], val_accuracy_logged_at_best_epoch=logged,
                 val_accuracy_recomputed_from_checkpoint=recomputed,
                 checkpoint_restoration_ok=abs(logged - recomputed) < 1e-3)
    save_json(check, results_path(cfg, f"model_info{tag}", f"{arch}_checkpoint_check.json"))
    if not check["checkpoint_restoration_ok"]:
        raise RuntimeError(f"{arch}: restored checkpoint does not reproduce the logged validation accuracy: {check}")
    del model
    keras.backend.clear_session()
    return rows


def compare_models(cfg: dict, archs: list[str], n_boot: int = 2000) -> None:
    """Paired bootstrap of test-set differences and exact McNemar tests between every pair of models."""
    class_names = load_class_names(cfg)
    n_classes = len(class_names)
    preds = {a: pd.read_csv(results_path(cfg, "predictions", f"{a}_test.csv")) for a in archs}
    y_true = preds[archs[0]]["true_index"].to_numpy()
    for a in archs:
        if not np.array_equal(preds[a]["true_index"].to_numpy(), y_true):
            raise RuntimeError("test predictions are not aligned across models")
    y_pred = {a: preds[a]["pred_index"].to_numpy() for a in archs}

    rng = np.random.default_rng(cfg["seed"])
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    boot = {a: dict(accuracy=np.empty(n_boot), f1_macro=np.empty(n_boot)) for a in archs}
    for b in range(n_boot):
        yt = y_true[idx[b]]
        for a in archs:
            yp = y_pred[a][idx[b]]
            boot[a]["accuracy"][b] = np.mean(yt == yp)
            boot[a]["f1_macro"][b] = f1_score(yt, yp, labels=range(n_classes), average="macro", zero_division=0)

    point = {a: dict(accuracy=np.mean(y_true == y_pred[a]),
                     f1_macro=f1_score(y_true, y_pred[a], labels=range(n_classes), average="macro", zero_division=0))
             for a in archs}
    ci_rows = []
    for a in archs:
        for metric in ("accuracy", "f1_macro"):
            lo, hi = np.percentile(boot[a][metric], [2.5, 97.5])
            ci_rows.append(dict(model=a, metric=metric, estimate=point[a][metric], ci95_low=lo, ci95_high=hi))
    pd.DataFrame(ci_rows).to_csv(results_path(cfg, "test_bootstrap_ci.csv"), index=False)

    pair_rows = []
    for a, b in itertools.combinations(archs, 2):
        ca, cb = y_pred[a] == y_true, y_pred[b] == y_true
        n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))  # a right / b wrong, and vice versa
        p_mcnemar = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        row = dict(model_a=a, model_b=b, a_correct_b_wrong=n01, a_wrong_b_correct=n10, mcnemar_exact_p=p_mcnemar)
        for metric in ("accuracy", "f1_macro"):
            lo, hi = np.percentile(boot[a][metric] - boot[b][metric], [2.5, 97.5])
            row.update({f"{metric}_diff": point[a][metric] - point[b][metric],
                        f"{metric}_diff_ci95_low": lo, f"{metric}_diff_ci95_high": hi})
        pair_rows.append(row)
    pairs = pd.DataFrame(pair_rows)
    # Holm correction across the 6 pairwise McNemar tests.
    order = np.argsort(pairs["mcnemar_exact_p"].to_numpy())
    m = len(pairs)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pairs["mcnemar_exact_p"].iloc[i]))
        adj[i] = running
    pairs["mcnemar_holm_p"] = adj
    pairs.to_csv(results_path(cfg, "test_pairwise_comparison.csv"), index=False)
    LOG.info("Pairwise comparison:\n%s", pairs.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", default=["all"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data-dir", default=None, help="original dataset folder (contains seg_train/, seg_test/)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config, data_dir=args.data_dir)
    archs = cfg["model"]["architectures"] if args.model == ["all"] else args.model
    tag = "_smoke" if args.smoke else ""

    rows = [r for a in archs for r in evaluate_model(a, cfg, smoke=args.smoke)]
    metrics_path = results_path(cfg, f"metrics{tag}.csv")
    new = pd.DataFrame(rows)
    if metrics_path.exists() and args.model != ["all"]:
        old = pd.read_csv(metrics_path)
        new = pd.concat([old[~old["model"].isin(archs)], new], ignore_index=True)
    order = {a: i for i, a in enumerate(cfg["model"]["architectures"])}
    new = new.sort_values(["model", "split"], key=lambda s: s.map(order) if s.name == "model" else
                          s.map({k: i for i, k in enumerate(SPLITS)})).reset_index(drop=True)
    new.to_csv(metrics_path, index=False)
    LOG.info("Saved results/%s (%d rows)", metrics_path.name, len(new))

    if not args.smoke and set(cfg["model"]["architectures"]) <= set(new["model"]):
        compare_models(cfg, cfg["model"]["architectures"])


if __name__ == "__main__":
    main()
