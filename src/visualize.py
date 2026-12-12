"""Generate every figure from saved results (no training needed).

    python -m src.visualize --data-dir path/to/Data           # every figure
    python -m src.visualize --data-dir path/to/Data --data    # dataset/augmentation figures only

Photo grids are saved as JPEG, plots as PNG. `make_all_figures` also records the SHA-256 of the
result files the figures were drawn from (results/figures/figure_inputs.json), so a test can tell
whether a figure is out of date without relying on file modification times.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from src.config import get_logger, image_path, load_config, load_json, results_path  # noqa: E402
from src.data import SPLITS, load_class_names, load_manifest, load_split_images  # noqa: E402

LOG = get_logger("visualize")
TEXT1, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
SPLIT_COLORS = dict(train=BLUE, val=ORANGE, test=AQUA)
SPLIT_NAMES = dict(train="Training", val="Validation", test="Test")

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
    "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT1, "axes.titlesize": 11, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "legend.frameon": False, "lines.linewidth": 2, "figure.titlesize": 13, "axes.axisbelow": True,
})


def _save(fig, cfg, name):
    path = results_path(cfg, "figures", name)
    if path.suffix == ".jpg":  # photographs: JPEG keeps the notebook small
        fig.savefig(path, facecolor="white", dpi=150, pil_kwargs={"quality": 90})
    else:
        fig.savefig(path, facecolor="white")
    plt.close(fig)
    LOG.info("saved results/figures/%s", name)
    return path


def _archs(cfg):
    return cfg["model"]["architectures"]


# ----------------------------------------------------------------------------- dataset figures
def plot_class_distribution(cfg):
    classes = load_class_names(cfg)
    counts = pd.DataFrame({s: load_manifest(cfg, s)["label"].value_counts().reindex(classes) for s in SPLITS})
    fig, ax = plt.subplots(figsize=(9, 4))
    width, x = 0.27, np.arange(len(classes))
    for i, s in enumerate(SPLITS):
        bars = ax.bar(x + (i - 1) * width, counts[s], width * 0.92, color=SPLIT_COLORS[s],
                      label=f"{SPLIT_NAMES[s]} (n={counts[s].sum():,})")
        ax.bar_label(bars, fontsize=7, color=TEXT2, padding=1)
    ax.set_xticks(x, classes)
    ax.set_ylabel("Number of images")
    ax.grid(axis="x", visible=False)
    ax.set_title("Images per class in the training, validation and test splits")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return _save(fig, cfg, "class_distribution.png")


def plot_sample_images(cfg, n_per_class=6):
    classes = load_class_names(cfg)
    train = load_manifest(cfg, "train")
    rng = np.random.default_rng(cfg["seed"])
    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(1.7 * n_per_class, 1.75 * len(classes)))
    for r, cls in enumerate(classes):
        paths = rng.choice(train.loc[train["label"] == cls, "filepath"].to_numpy(), n_per_class, replace=False)
        for c, p in enumerate(paths):
            ax = axes[r, c]
            with Image.open(image_path(cfg, p)) as im:
                ax.imshow(im.convert("RGB"))
                ax.set_title(f"{im.width}x{im.height}", fontsize=7, color=TEXT2, pad=2)
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[r, 0].set_ylabel(cls, fontsize=10, color=TEXT1, rotation=0, ha="right", va="center", labelpad=8)
    fig.suptitle("Random training images per class (original resolution shown above each image)", y=1.0)
    fig.tight_layout()
    return _save(fig, cfg, "sample_images.jpg")


def plot_augmentation_examples(cfg, n_draws=5):
    """Each of the six augmentations on its own, then the full training pipeline."""
    import keras
    import tensorflow as tf

    from src.data import build_augmentation

    keras.utils.set_random_seed(cfg["seed"])
    aug = build_augmentation(cfg, seed=cfg["seed"])
    get = aug.get_layer
    singles = [
        ("Random crop", [get("crop_resize"), get("random_crop")]),
        ("Random flip", [get("random_flip")]),
        ("Random rotation", [get("random_rotation")]),
        ("Random zoom", [get("random_zoom")]),
        ("Random translation", [get("random_translation")]),
        ("Random contrast", [get("random_contrast")]),
        ("All six (training pipeline)", [aug]),
    ]
    images, _, manifest = load_split_images(cfg, "train")
    idx = int(np.flatnonzero(manifest["label"].to_numpy() == "street")[7])
    img = tf.constant(images[idx], tf.float32)

    def apply(layers_, x):
        for layer in layers_:
            x = layer(x, training=True)
        return x

    fig, axes = plt.subplots(len(singles), n_draws + 1, figsize=(1.8 * (n_draws + 1), 1.9 * len(singles)))
    for r, (name, layers_) in enumerate(singles):
        axes[r, 0].imshow(images[idx])
        for c in range(1, n_draws + 1):
            axes[r, c].imshow(np.clip(apply(layers_, img).numpy(), 0, 255).astype("uint8"))
        axes[r, 0].set_ylabel(name, fontsize=9, color=TEXT1, rotation=0, ha="right", va="center", labelpad=6)
        for ax in axes[r]:
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    axes[0, 0].set_title("original", fontsize=9)
    for c in range(1, n_draws + 1):
        axes[0, c].set_title(f"draw {c}", fontsize=9, color=TEXT2)
    fig.suptitle("Training-time augmentation, each technique alone and combined (224 x 224 inputs)", y=1.0)
    fig.tight_layout()
    return _save(fig, cfg, "augmentation_examples.jpg")


# ----------------------------------------------------------------------------- training curves
def _history(cfg, arch):
    path = results_path(cfg, "histories", f"{arch}.csv")
    return pd.read_csv(path) if path.exists() else None


def _curve_panel(ax, hist, info, kind, ylim):
    e = hist["epoch"]
    col = "error" if kind == "error" else "loss"
    ax.plot(e, hist[f"train_{col}"], color=BLUE, label="Training (augmented, dropout on)")
    if f"clean_train_{col}" in hist:
        ax.plot(e, hist[f"clean_train_{col}"], color=AQUA, ls="--", label="Training (no augmentation)")
    ax.plot(e, hist[f"val_{col}"], color=ORANGE, label="Validation")
    best = info["best_epoch"]
    best_val = float(hist.loc[hist["epoch"] == best, f"val_{col}"].iloc[0])
    ax.axvline(best, color="#9c9c9c", lw=1, ls=":")
    ax.plot([best], [best_val], "o", ms=8, mfc=ORANGE, mec="white", mew=2, zorder=5)
    label = f"best epoch {best}\nval error {best_val:.2%}" if kind == "error" else f"best epoch {best}"
    # Label halfway between the validation and the (higher) augmented-training curve, where no line runs;
    # to the left of the marker when the best epoch lies in the last quarter of the run.
    mid = (best_val + float(hist.loc[hist["epoch"] == best, f"train_{col}"].iloc[0])) / 2
    left = best > 0.75 * e.max()
    ax.annotate(label, (best, best_val), xytext=(best + (-0.8 if left else 0.8), mid), textcoords="data",
                ha="right" if left else "left", va="center", fontsize=8, color=TEXT1,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9),
                arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8, shrinkB=5))
    ax.axvspan(0.5, 20.5, color="#f3f3f3", zorder=0, lw=0)
    ax.text(1, ylim[0] + 0.02 * (ylim[1] - ylim[0]), "first 20 epochs: early stopping disabled",
            fontsize=7, color=TEXT2, va="bottom")
    ax.set_xlim(0.5, max(e.max(), 20) + 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylim(*ylim)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Classification error (1 - accuracy)" if kind == "error" else "Cross-entropy loss (incl. L2)")
    if kind == "error":
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def plot_training_curves(cfg):
    archs = [a for a in _archs(cfg) if _history(cfg, a) is not None]
    if not archs:
        LOG.warning("no training histories yet")
        return
    hists = {a: _history(cfg, a) for a in archs}
    infos = {a: load_json(results_path(cfg, "model_info", f"{a}.json")) if
             results_path(cfg, "model_info", f"{a}.json").exists() else
             dict(best_epoch=int(hists[a].loc[hists[a]["val_error"].idxmin(), "epoch"])) for a in archs}
    for kind in ("error", "loss"):
        cols = [c for c in hists[archs[0]].columns if c.endswith(f"_{kind}") and not c.startswith("is_")]
        top = max(float(h[cols].max().max()) for h in hists.values())
        ylim = (0, min(top * 1.08, 1.0)) if kind == "error" else (0, top * 1.08)
        if kind == "error":  # one figure per model, as required, with a common y-scale
            for a in archs:
                fig, ax = plt.subplots(figsize=(7, 4.2))
                _curve_panel(ax, hists[a], infos[a], kind, ylim)
                ax.set_title(f"{a}: training and validation classification error per epoch")
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3, fontsize=8)
                _save(fig, cfg, f"error_curves_{a}.png")
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharey=True)
        for ax, a in zip(axes.flat, archs):
            _curve_panel(ax, hists[a], infos[a], kind, ylim)
            ax.set_title(a)
        for ax in axes.flat[len(archs):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.02))
        what = "classification error" if kind == "error" else "cross-entropy loss"
        fig.suptitle(f"Training and validation {what} per epoch")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        _save(fig, cfg, f"{kind}_curves_all.png")


# ----------------------------------------------------------------------------- evaluation figures
def _predictions(cfg, arch, split="test"):
    path = results_path(cfg, "predictions", f"{arch}_{split}.csv")
    return pd.read_csv(path) if path.exists() else None


def plot_confusion_matrices(cfg):
    classes = load_class_names(cfg)
    archs = [a for a in _archs(cfg) if _predictions(cfg, a) is not None]
    if not archs:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11))
    for ax, a in zip(axes.flat, archs):
        cm = pd.read_csv(results_path(cfg, "confusion_matrices", f"{a}_test.csv"), index_col=0).to_numpy()
        rate = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                        color="white" if rate[i, j] > 0.55 else TEXT1)
        ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{a} (test accuracy {acc:.2%})")
        ax.grid(False)
    fig.suptitle("Test-set confusion matrices (counts; shading = share of the true class)")
    fig.tight_layout()
    return _save(fig, cfg, "confusion_matrices_test.png")


def plot_roc_curves(cfg):
    classes = load_class_names(cfg)
    archs = [a for a in _archs(cfg) if _predictions(cfg, a) is not None]
    if not archs:
        return
    metrics = pd.read_csv(results_path(cfg, "metrics.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5), sharex=True, sharey=True)
    grid = np.logspace(-4, 0, 400)
    for ax, a in zip(axes.flat, archs):
        p = _predictions(cfg, a)
        y = p["true_index"].to_numpy()
        tprs = []
        for k, c in enumerate(classes):
            fpr, tpr, _ = roc_curve(y == k, p[f"prob_{c}"])
            tprs.append(np.interp(grid, fpr, tpr))
            ax.plot(np.maximum(fpr, 1e-4), tpr, color="#c4c4c4", lw=1)
        ax.plot(grid, np.mean(tprs, axis=0), color=BLUE, lw=2.2, label="macro average over the 7 one-vs-rest curves")
        auc = metrics.query("model == @a and split == 'test'")["roc_auc_ovr_macro"].iloc[0]
        ax.set_xscale("log")
        ax.set_title(f"{a} (test macro OvR AUC {auc:.4f})")
        ax.set_xlabel("False positive rate (log scale)")
        ax.set_ylabel("True positive rate")
    axes.flat[0].plot([], [], color="#c4c4c4", lw=1, label="individual classes")
    axes.flat[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Test-set one-vs-rest ROC curves")
    fig.tight_layout()
    return _save(fig, cfg, "roc_curves_test.png")


def plot_metric_comparison(cfg):
    path = results_path(cfg, "metrics.csv")
    if not path.exists():
        return
    m = pd.read_csv(path)
    archs = [a for a in _archs(cfg) if a in set(m["model"])]
    ci_path = results_path(cfg, "test_bootstrap_ci.csv")
    ci = pd.read_csv(ci_path) if ci_path.exists() else None
    names = dict(accuracy="Accuracy", precision_macro="Precision (macro)", recall_macro="Recall (macro)",
                 f1_macro="F1 (macro)", roc_auc_ovr_macro="ROC-AUC (macro OvR)")
    fig, axes = plt.subplots(1, len(names), figsize=(15, 3.4), sharey=True)
    y = np.arange(len(archs))[::-1]
    for ax, (col, title) in zip(axes, names.items()):
        for s, offset in zip(SPLITS, (0.22, 0.0, -0.22)):
            vals = [m.query("model == @a and split == @s")[col].iloc[0] for a in archs]
            ax.plot(vals, y + offset, "o", ms=7, color=SPLIT_COLORS[s], mec="white", mew=1.5,
                    label=SPLIT_NAMES[s], zorder=3)
            if s == "test":
                for yi, v in zip(y + offset, vals):
                    ax.annotate(f"{v:.3f}", (v, yi), xytext=(0, -11), textcoords="offset points",
                                ha="center", fontsize=7, color=TEXT1)
                if ci is not None and col in ("accuracy", "f1_macro"):
                    for yi, a in zip(y + offset, archs):
                        r = ci.query("model == @a and metric == @col").iloc[0]
                        ax.plot([r["ci95_low"], r["ci95_high"]], [yi, yi], color=AQUA, lw=1.5, zorder=2)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.25)
        ax.set_ylim(y.min() - 0.7, y.max() + 0.5)  # room for the value labels under the lowest model
    axes[0].set_yticks(y, archs)
    axes[0].legend(loc="upper center", bbox_to_anchor=(2.9, -0.13), ncols=3)
    fig.suptitle("Macro-averaged metrics per model and split (test: value and 95% bootstrap CI where shown)", y=1.04)
    return _save(fig, cfg, "metric_comparison.png")


def plot_per_class_f1(cfg):
    classes = load_class_names(cfg)
    archs = [a for a in _archs(cfg) if results_path(cfg, "classification_reports", f"{a}_test.csv").exists()]
    if not archs:
        return
    f1 = np.array([pd.read_csv(results_path(cfg, "classification_reports", f"{a}_test.csv"),
                               index_col=0).loc[classes, "f1-score"].to_numpy() for a in archs])
    fig, ax = plt.subplots(figsize=(9, 3.2))
    lo = np.floor(f1.min() * 20) / 20
    ax.imshow(f1, cmap="Blues", vmin=lo, vmax=1.0, aspect="auto")
    for i in range(len(archs)):
        for j in range(len(classes)):
            ax.text(j, i, f"{f1[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if (f1[i, j] - lo) / (1 - lo) > 0.6 else TEXT1)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(archs)), archs)
    ax.grid(False)
    ax.set_title(f"Test-set F1 score per class (colour scale {lo:.2f} to 1.00)")
    return _save(fig, cfg, "per_class_f1_test.png")


def plot_pairwise_differences(cfg):
    """Test-set differences between every pair of models with paired-bootstrap 95% CIs; the exact
    McNemar test (per-image correctness, Holm-corrected) is shown next to the accuracy differences."""
    path = results_path(cfg, "test_pairwise_comparison.csv")
    if not path.exists():
        return
    pairs = pd.read_csv(path)
    labels = [f"{a} − {b}" for a, b in zip(pairs["model_a"], pairs["model_b"])]
    y = np.arange(len(pairs))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
    for ax, metric, title in zip(axes, ("accuracy", "f1_macro"),
                                 ("Accuracy (McNemar test, Holm-corrected)", "Macro-F1")):
        d = pairs[f"{metric}_diff"] * 100
        lo, hi = pairs[f"{metric}_diff_ci95_low"] * 100, pairs[f"{metric}_diff_ci95_high"] * 100
        ax.axvline(0, color="#9c9c9c", lw=1)
        ax.hlines(y, lo, hi, color=BLUE, lw=2)
        ax.plot(d, y, "o", ms=7, color=BLUE, mec="white", mew=1.5, zorder=3)
        for yi, v, h, pv in zip(y, d, hi, pairs["mcnemar_holm_p"]):
            text = f"{v:+.2f}" + (f"   p = {pv:.2g}" if metric == "accuracy" else "")
            ax.annotate(text, (h, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5,
                        color=TEXT1)
        ax.set_xlim(lo.min() - 0.6, hi.max() + (2.4 if metric == "accuracy" else 1.1))
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Difference A − B (percentage points)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    fig.suptitle("Pairwise test-set differences with 95% paired-bootstrap confidence intervals (3,400 images)",
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, cfg, "pairwise_differences_test.png")


def plot_misclassified_examples(cfg, n_per_pair: int = 5):
    """Test images that all models misclassify into the same wrong class, for the most frequent
    confusions. Images are drawn at random (fixed seed) from that set, not picked by hand."""
    archs = [a for a in _archs(cfg) if _predictions(cfg, a) is not None]
    if not archs:
        return
    preds = {a: _predictions(cfg, a) for a in archs}
    base = preds[archs[0]][["filepath", "true_label"]].copy()
    pred_labels = pd.DataFrame({a: preds[a]["pred_label"] for a in archs})
    agree = pred_labels.nunique(axis=1) == 1
    base["pred"] = pred_labels[archs[0]]
    wrong = base[agree & (base["pred"] != base["true_label"])]
    classes = load_class_names(cfg)
    mean_prob = sum(preds[a][[f"prob_{c}" for c in classes]].to_numpy() for a in archs) / len(archs)
    pairs = wrong.groupby(["true_label", "pred"]).size().sort_values(ascending=False).head(4)
    rng = np.random.default_rng(cfg["seed"])
    fig, axes = plt.subplots(len(pairs), n_per_pair, figsize=(2.1 * n_per_pair + 1.6, 2.3 * len(pairs) + 0.4))
    for r, ((true, pred), count) in enumerate(pairs.items()):
        cand = wrong[(wrong["true_label"] == true) & (wrong["pred"] == pred)]
        pick = cand.iloc[np.sort(rng.choice(len(cand), size=min(n_per_pair, len(cand)), replace=False))]
        for c in range(n_per_pair):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(pick):
                continue
            row = pick.iloc[c]
            ax.imshow(Image.open(image_path(cfg, row["filepath"])).convert("RGB"))
            p = mean_prob[row.name, classes.index(pred)]
            ax.set_title(f"{row['filepath'].split('/')[-1]}\np({pred}) = {p:.2f}", fontsize=7, color=TEXT2, pad=2)
        axes[r, 0].text(-0.08, 0.5, f"true {true}\n→ predicted {pred}\n({count} images)", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=9, color=TEXT1)
    fig.suptitle(f"Test images misclassified identically by all {len(archs)} models (random draw, seed 42; "
                 "p = mean predicted probability)", fontsize=10)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.93, bottom=0.01, wspace=0.06, hspace=0.32)
    return _save(fig, cfg, "misclassified_examples_test.jpg")


def plot_training_time(cfg):
    """Awake training time (sleep of the laptop subtracted, see src/timing.py) and time per epoch."""
    path = results_path(cfg, "training_time_summary.csv")
    if not path.exists():
        return
    t = pd.read_csv(path)
    t = t.set_index("model").loc[[a for a in _archs(cfg) if a in set(t["model"])]].reset_index()
    y = np.arange(len(t))[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True, gridspec_kw={"width_ratios": [1.35, 1]})
    ax1.barh(y, t["awake_minutes"], 0.55, color=BLUE)
    for yi, r in zip(y, t.itertuples()):
        note = f"{r.awake_minutes:.0f} min, {r.epochs_completed} epochs (best {r.best_epoch})"
        if r.sleep_minutes >= 1:
            note += f"\nwall clock {r.wall_clock_minutes:.0f} min incl. {r.sleep_minutes:.0f} min asleep"
        ax1.text(r.awake_minutes + t["awake_minutes"].max() * 0.02, yi, note, va="center", fontsize=7.5, color=TEXT1)
    ax1.set_xlim(0, t["awake_minutes"].max() * 2.0)
    ax1.set_xlabel("Sleep-adjusted elapsed time (minutes)")
    ax1.set_title("Total until early stopping", loc="left", fontsize=10)
    ax2.barh(y, t["median_awake_seconds_per_epoch"], 0.55, color=BLUE)
    for yi, v in zip(y, t["median_awake_seconds_per_epoch"]):
        ax2.text(v + t["median_awake_seconds_per_epoch"].max() * 0.02, yi, f"{v:.0f} s", va="center",
                 fontsize=8, color=TEXT1)
    ax2.set_xlim(0, t["median_awake_seconds_per_epoch"].max() * 1.25)
    ax2.set_xlabel("Median sleep-adjusted seconds per epoch")
    ax2.set_title("Per epoch", loc="left", fontsize=10)
    ax1.set_yticks(y, t["model"])
    for ax in (ax1, ax2):
        ax.grid(axis="y", visible=False)
    fig.suptitle("Training time (Apple M5 Max GPU, batch size 5; epoch includes a clean pass over the training set)",
                 fontsize=9, color=TEXT2, y=0.995)
    fig.tight_layout()
    return _save(fig, cfg, "training_time.png")


FIGURE_INPUTS = "figure_inputs.json"


def figure_input_hashes(cfg) -> dict:
    """SHA-256 of every saved result file that the figures are drawn from."""
    r = cfg["paths"]["results_dir"]
    files = [r / f for f in ("class_mapping.json", "metrics.csv", "test_pairwise_comparison.csv",
                             "training_time_summary.csv")]
    for sub in ("splits", "histories", "model_info", "predictions"):
        files += sorted((r / sub).glob("*.*"))
    return {f.relative_to(r).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.exists()}


def make_all_figures(cfg, data_only: bool = False) -> None:
    plot_class_distribution(cfg)
    plot_sample_images(cfg)
    plot_augmentation_examples(cfg)
    if data_only:
        return
    plot_training_curves(cfg)
    plot_training_time(cfg)
    if results_path(cfg, "metrics.csv").exists():
        plot_confusion_matrices(cfg)
        plot_roc_curves(cfg)
        plot_metric_comparison(cfg)
        plot_per_class_f1(cfg)
        plot_pairwise_differences(cfg)
        plot_misclassified_examples(cfg)
    figures = sorted(p.name for p in results_path(cfg, "figures", "x").parent.glob("*") if p.suffix in (".png", ".jpg"))
    with open(results_path(cfg, "figures", FIGURE_INPUTS), "w") as f:
        json.dump({"figures": figures, "inputs_sha256": figure_input_hashes(cfg)}, f, indent=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", action="store_true", help="only the dataset and augmentation figures")
    parser.add_argument("--data-dir", default=None, help="original dataset folder (contains seg_train/, seg_test/)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config, data_dir=args.data_dir)
    make_all_figures(cfg, data_only=args.data)


if __name__ == "__main__":
    main()
