"""Write notebook/Agudanmu_Fnu_Final_Project.ipynb from the cells below (executes nothing).

    python scripts/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebook/Agudanmu_Fnu_Final_Project.ipynb

The notebook loads the saved results by default; the RUN_* flags in its second code cell recompute stages.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Agudanmu_Fnu_Final_Project.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s, *tags: cells.append(nbf.v4.new_code_cell(s.strip(), metadata={"tags": list(tags)} if tags else {}))

md(r"""
# DSCI 552 Final Project: Transfer Learning for Image Classification

This notebook answers the final project in the order of the assignment: (a), (b-i), (b-ii), (c-i) to (c-v).
The implementation is in `src/`. Key functions are printed with `inspect`, so the code shown is the code that ran.

**How to run**

1. Install the packages in `requirements.txt` (Python 3.12).
2. Set `DATA_DIR` in the next cell to the original dataset folder, the one that contains `seg_train/` and `seg_test/`.
   No other change is needed.
3. Run all cells. The first run needs internet access because Keras downloads the ImageNet weights.

By default the notebook loads the saved results in `results/` and checks them again. Training all four models took
about 4 hours on an Apple M5 Max, so training is off by default. The `RUN_*` flags rerun individual stages.
""")
code(r'''
from pathlib import Path

# Original dataset folder. It contains seg_train/ (one zip file per class) and seg_test/ (one folder per class).
# This is the only line to change. A relative path is relative to this notebook's folder.
DATA_DIR = Path("../Data")
''')
code(r'''
# Set a flag to True to recompute that stage instead of loading the saved results.
RUN_DATA_PREP = False   # extract, inspect and split the dataset again (about a minute; gives the same split)
RUN_TRAINING = False    # train every model that has no finished checkpoint in checkpoints/ (about 4 h for all four)
RUN_VERIFY = False      # compare the frozen backbones with fresh ImageNet weights (needs the trained checkpoints)
RUN_EVALUATION = False  # recompute predictions, metrics and statistical tests (needs the trained checkpoints)
RUN_FIGURES = False     # redraw every figure from the saved results
''')
code(r'''
import inspect
import os
import platform
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's informational messages

# The project root is the folder that contains src/. This works from notebook/ and from the root.
PROJECT_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src" / "config.py").is_file())
sys.path.insert(0, str(PROJECT_ROOT))
DATA_DIR_SETTING = DATA_DIR
DATA_DIR = (PROJECT_ROOT / "notebook" / DATA_DIR.expanduser()).resolve()  # an absolute DATA_DIR is kept as is

import numpy as np
import pandas as pd
import tensorflow as tf
from IPython.display import Image, Markdown, display

from src import data, evaluate, models, timing, train, verify_backbone, visualize
from src.config import check_data_dir, load_config, load_json, results_path

cfg = load_config(data_dir=DATA_DIR)  # every dataset path used below is derived from DATA_DIR
check_data_dir(cfg)
ARCHS = cfg["model"]["architectures"]
CLASSES = data.load_class_names(cfg)

pd.set_option("display.precision", 4)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


def show_source(*objects):
    display(Markdown("\n".join(f"```python\n{inspect.getsource(o)}```" for o in objects)))


def show_figure(name, width=900):
    display(Image(filename=str(results_path(cfg, "figures", name)), width=width))


tf.constant(0.0)  # start TensorFlow here, so its start-up messages appear in this cell
print(f"DATA_DIR = {DATA_DIR_SETTING}: found seg_train/ and seg_test/")
print("Python", platform.python_version(), "| TensorFlow", tf.__version__, "| Keras", models.keras.__version__,
      "| GPUs:", [d.name for d in tf.config.list_physical_devices("GPU")])
''')

# ---------------------------------------------------------------------------------------------- (a)
md(r"""
## (a) Problem Definition

The task is to classify photographs into seven scene categories: buildings, desert, forest, glacier, mountain, sea and
street. Four ImageNet-pretrained networks (ResNet50, ResNet101, EfficientNetB0 and VGG16) are used as frozen feature
extractors. For each network, only a new final layer is trained on the output of its penultimate layer. The four
classifiers are then compared on the training, validation and test sets.

**ResNet100.** The assignment lists ResNet100, which is not a standard Keras architecture. ResNet101, the standard
residual network of that depth in `keras.applications`, is used instead. No instructor clarification on this point was
available.
""")

# ---------------------------------------------------------------------------------------------- (b)
md(r"""
## (b) Data Exploration and Pre-processing

### (b-i) Data Exploration and Validation Split

`DATA_DIR/seg_train/` contains one zip file per class, and `DATA_DIR/seg_test/` contains one folder per class. The zip
files are extracted to `data_prepared/seg_train/`, outside the dataset folder, so the original files are only read.
Every image is decoded once to check that it is readable and to record its size, colour mode and two hashes: MD5 for
exact copies and a 64-bit perceptual hash (pHash) for re-encoded copies.

Images per class, counted directly in the original dataset folder:
""")
code(r'''
if RUN_DATA_PREP:
    data.prepare_dataset(cfg)
data.count_original_images(cfg)
''')
code(r'''
inv = pd.read_csv(results_path(cfg, "image_inventory.csv"), keep_default_na=False)
inv["size"] = inv["width"].astype(str) + "x" + inv["height"].astype(str)
inv.groupby("label").agg(
    images=("filepath", "size"), readable=("readable", "sum"),
    share_150x150=("size", lambda s: (s == "150x150").mean()), distinct_sizes=("size", "nunique"),
    most_common_size=("size", lambda s: s.value_counts().index[0]),
    min_width=("width", "min"), max_width=("width", "max"),
    mode=("mode", lambda s: ",".join(sorted(set(s)))), format=("format", lambda s: ",".join(sorted(set(s)))))
''')
md(r"""
All 19,434 images are readable RGB JPEGs. Six classes are almost entirely 150 x 150 pixels. The desert class comes
from a different source: none of its images is 150 x 150, the sizes vary, and some images carry stock-photo watermarks.
""")
code('show_figure("sample_images.jpg", width=820)')
md(r"""
**Duplicates.** The training folder contains byte-identical and re-encoded copies, and some copies carry different
labels. In addition, 53 training images (41 of them desert) are copies of test images. These 53 images are excluded
from training and validation, so the test set stays exactly as provided and is not inflated by memorised copies.
Hash matching finds only exact copies and copies with the same pHash. Crops, heavy edits or different photos of the same
scene can still appear in two splits.
""")
code(r'''
summary = load_json(results_path(cfg, "data_summary.json"))
exact = pd.read_csv(results_path(cfg, "duplicates_exact.csv"))
excluded = pd.read_csv(results_path(cfg, "excluded_train_copies_of_test.csv"))
conflicting = exact.groupby("md5").filter(lambda g: g["label"].nunique() > 1)
display(pd.Series({
    "groups of byte-identical files": summary["exact_duplicate_groups"],
    "files in these groups": summary["exact_duplicate_files"],
    "groups with conflicting labels": summary["exact_duplicate_groups_with_conflicting_labels"],
    "further pairs with identical pHash": summary["near_duplicate_pairs_phash0"],
    "training images excluded as copies of test images": summary["n_train_images_excluded_as_test_copies"],
}, name="count").to_frame())
conflicting.groupby("md5")["label"].agg(lambda s: " / ".join(sorted(s))).value_counts().rename("groups").to_frame()
''')
md(r"""
**Validation split.** A random 20% of each class of the training folder forms the validation set (stratified, seed 42).
Copies with the same MD5 or pHash are kept in the same split. Groups whose copies have different labels stay in the
training split. The file lists are saved in `results/splits/`, so all four models use the same split.
""")
code("show_source(data.duplicate_groups, data.stratified_split)")
code(r'''
manifests = {s: data.load_manifest(cfg, s) for s in data.SPLITS}
counts = pd.DataFrame({s: m["label"].value_counts().reindex(CLASSES) for s, m in manifests.items()})
counts.loc["total"] = counts.sum()
counts["validation share"] = counts["val"] / (counts["train"] + counts["val"])
counts
''')
code('show_figure("class_distribution.png", width=760)')
md(r"""
**One-hot encoding.** Classes are indexed in alphabetical order (`results/class_mapping.json`), and each label becomes a
7-dimensional one-hot vector for the categorical cross-entropy loss.
""")
code(r'''
images_val, onehot_val, manifest_val = data.load_split_images(cfg, "val")  # the images are described in (b-ii)
print("class index:", dict(enumerate(CLASSES)))
pd.DataFrame(onehot_val[[0, 500, 1000]].astype(int), columns=CLASSES, index=manifest_val["filepath"].iloc[[0, 500, 1000]])
''')
md("**Checks on the splits used for training.** The cell fails if any check fails.")
code(r'''
test_files = [p for p in cfg["paths"]["test_dir"].rglob("*") if p.suffix.lower() in cfg["data"]["image_extensions"]]
overlap_keys = [k for k in summary if k.endswith("_shared_paths") or "_files_with_" in k]
checks = {
    "7 classes in alphabetical order, the same in every split": len(CLASSES) == 7 and CLASSES == sorted(CLASSES)
        and all(sorted(m["label"].unique()) == CLASSES for m in manifests.values()),
    "split sizes 12,784 / 3,197 / 3,400": [len(manifests[s]) for s in data.SPLITS] == [12784, 3197, 3400],
    "validation share of every class between 19.5% and 20.5%":
        bool(counts.loc[CLASSES, "validation share"].between(0.195, 0.205).all()),
    "no file, MD5 or pHash shared by two splits": sum(summary[k] for k in overlap_keys) == 0,
    "no duplicate group spans two splits": summary["exact_duplicate_groups_spanning_final_splits"] == 0
        and summary["near_duplicate_pairs_spanning_final_splits"] == 0,
    "test split = every image in DATA_DIR/seg_test": len(test_files) == len(manifests["test"]),
    "labels one-hot and equal to the class index": bool((onehot_val.sum(axis=1) == 1).all()
        and (onehot_val.argmax(axis=1) == manifest_val["label_index"].to_numpy()).all()),
}
assert all(checks.values()), checks
pd.Series(checks, name="passed").to_frame()
''')

md(r"""
### (b-ii) Image Preprocessing

The images do not all have the same size, so every image is resized to 224 x 224 x 3, the input size of the four
networks. Each file is decoded as RGB and resized with bilinear interpolation (antialiasing on). The 150 x 150 images
are enlarged by a factor of about 1.5. The non-square desert images are stretched rather than zero-padded. Padding would
add black borders to one class only, which the classifier could use as a shortcut. The resized images are cached as
uint8 arrays, so every model sees exactly the same pixels.

The network-specific input preprocessing is part of each model and is described in (c-i).
""")
code("show_source(data.load_split_images)")
code(r'''
print("validation images:", images_val.shape, images_val.dtype, "| pixel range", images_val.min(), "to", images_val.max())
# The cached arrays equal a fresh decode and resize of the original files (up to rounding).
for i in (0, 1500, len(manifest_val) - 1):
    raw = tf.io.decode_image(tf.io.read_file(str(data.image_path(cfg, manifest_val["filepath"][i]))), channels=3)
    fresh = np.round(tf.image.resize(tf.cast(raw, tf.float32), (224, 224), method="bilinear", antialias=True).numpy())
    print(f"{manifest_val['filepath'][i]}: original {tuple(raw.shape)}, max |cache - fresh| = {np.abs(fresh - images_val[i]).max():.0f}")
''')

# ---------------------------------------------------------------------------------------------- (c-i)
md(r"""
## (c) Transfer Learning

### (c-i) Transfer Learning with Frozen Pretrained Networks

Each network is loaded with its complete ImageNet classifier (`include_top=True`). Only the final 1000-way
`predictions` layer is removed. The output of the layer that fed it, the penultimate layer, is the feature vector:

| Model | Penultimate layer | Feature size |
|---|---|---:|
| ResNet50 | `avg_pool` (global average pooling) | 2,048 |
| ResNet101 | `avg_pool` (global average pooling) | 2,048 |
| EfficientNetB0 | `top_dropout` (equal to `avg_pool` at inference) | 1,280 |
| VGG16 | `fc2` (second pretrained fully connected layer) | 4,096 |

For VGG16 this keeps the pretrained `fc1` and `fc2` layers, which `include_top=False` would drop. All pretrained layers
are frozen (`trainable = False`). Frozen BatchNormalization layers use their stored statistics, and the internal dropout
of EfficientNetB0 is switched off, so the extractor gives the same output during training and evaluation.

Input preprocessing follows each network's Keras convention. ResNet and VGG16 use the "caffe" transform: RGB to BGR,
then subtraction of the ImageNet channel means. EfficientNetB0 takes raw [0, 255] pixels because the Keras model
contains its own rescaling and normalization layers.
""")
code("show_source(models.CaffePreprocess, models.build_feature_extractor)")
code(r'''
rows = []
for arch in ARCHS:
    extractor, penultimate = models.build_feature_extractor(arch)
    rows.append(dict(model=arch, penultimate_layer=penultimate, feature_shape=tuple(extractor.output.shape),
                     trainable=extractor.trainable, trainable_weights=len(extractor.trainable_weights),
                     parameters=extractor.count_params()))
    del extractor
models.keras.backend.clear_session()
pd.DataFrame(rows).set_index("model")
''')
md(r"""
**Are the pretrained weights unchanged after training?** `src/verify_backbone.py` builds each original network again
from `keras.applications` with fresh ImageNet weights. It then compares every backbone tensor of the saved best and
last checkpoints with it, element by element. This includes the BatchNormalization moving means and variances, which
would change if a frozen layer had run in training mode. The check also confirms that the saved feature layer is the
layer that feeds `predictions` in the original network, that no backbone weight is trainable, and that the head weights
did change during training.
""")
code(r'''
if RUN_VERIFY:
    rows = [verify_backbone.verify_model(a, cfg)[0] for a in ARCHS]
    pd.DataFrame(rows).to_csv(results_path(cfg, "backbone_verification.csv"), index=False)
ver = pd.read_csv(results_path(cfg, "backbone_verification.csv")).set_index("model").reindex(ARCHS)
assert (ver["backbone_unchanged"] & ver["penultimate_layer_correct"] & ver["head_trained"]).all()
ver[["saved_feature_layer", "penultimate_layer_correct", "n_backbone_tensors", "n_bn_moving_stat_tensors",
     "best_max_abs_diff", "last_max_abs_diff", "best_backbone_trainable_weights", "head_max_abs_diff_best_vs_last"]]
''')
md(r"""
For all four models, every backbone tensor in both checkpoints is identical to the fresh ImageNet weights (maximum
absolute difference 0). Only the weights of the new head changed.
""")

# ---------------------------------------------------------------------------------------------- (c-ii)
md(r"""
### (c-ii) Image Augmentation

The six required transformations are applied to training images only. They run on the 224 x 224 pixels before the
network-specific preprocessing:

| Transformation | Setting |
|---|---|
| Random crop | resize to 240 x 240, then take a random 224 x 224 window |
| Random zoom | in or out by up to 15% |
| Random rotation | up to ±15° |
| Random flip | horizontal (a vertical flip would put the sky at the bottom) |
| Random contrast | factor in [0.8, 1.2] |
| Random translation | up to ±10% of the height and width |

Areas left empty by rotation, zoom and translation are filled by reflection. Each image gets its own random
transformation. Validation images, test images and every evaluation pass over the training set use a separate
pipeline without augmentation.
""")
code("show_source(data.build_augmentation, data.make_dataset)")
code('show_figure("augmentation_examples.jpg", width=760)')
code(r'''
aug = data.build_augmentation(cfg, seed=cfg["seed"])
x, y = images_val[:16], onehot_val[:16]
evaluated = np.concatenate([b.numpy() for b, _ in data.make_dataset(x, y, 8, training=False)])
augmented = np.concatenate([b.numpy() for b, _ in data.make_dataset(x, y, 8, training=True, augmenter=aug, seed=0)])
print("augmentation layers:", [layer.name for layer in aug.layers])
print("evaluation pipeline, max |output - input|:", np.abs(evaluated - x.astype(np.float32)).max())
print("training pipeline, distinct outputs for 16 inputs:", len({a.tobytes() for a in augmented}))
assert np.array_equal(evaluated, x.astype(np.float32))
''')

# ---------------------------------------------------------------------------------------------- (c-iii)
md(r"""
### (c-iii) Model Architecture and Optimization

The same head is placed on top of every frozen network:

```
frozen network -> penultimate features -> ReLU -> BatchNormalization -> Dropout(0.2) -> Dense(7, L2 = 1e-4) -> softmax
```

The Dense layer is the only new fully connected layer, as (c-i) asks to train only the last fully connected layer. The
trainable parameters are its weights and the scale and offset of the new BatchNormalization layer.

**ReLU placement.** The assignment asks for "ReLU activation functions in the last layer and a softmax layer". With a
single trained layer, its output must go through softmax, so the ReLU is applied to the penultimate features, the input
of that layer. This is an interpretation of the wording. For ResNet and VGG16 the features are already non-negative,
so this ReLU changes nothing. For EfficientNetB0 it sets negative features to zero. Adding a hidden Dense + ReLU layer
would be another reading, but it would train two layers.

Training uses the Adam optimizer, categorical (multinomial) cross-entropy on the one-hot labels, and batch size 5.
""")
code("show_source(models.build_model, models.compile_model)")
code(r'''
t = cfg["training"]
pd.Series({
    "input": "224 x 224 x 3", "classes": cfg["model"]["num_classes"], "optimizer": f"Adam (learning rate {t['learning_rate']})",
    "loss": "categorical cross-entropy", "L2 coefficient (Dense kernel)": cfg["model"]["l2"],
    "dropout rate": cfg["model"]["dropout"], "batch size": t["batch_size"],
    "epochs": f"at least {t['min_epochs']}, at most {t['max_epochs']}", "early-stopping patience": t["patience"],
    "random seed": cfg["seed"]}, name="setting").to_frame()
''')
code(r'''
example = models.build_model("ResNet50", cfg)
example.summary(line_length=100)
del example
models.keras.backend.clear_session()
''')
code(r'''
info = {a: load_json(results_path(cfg, "model_info", f"{a}.json")) for a in ARCHS}
params = pd.DataFrame(info).T[["feature_dim", "total_params", "backbone_params", "trainable_params"]].astype(int)
params["trainable share"] = params["trainable_params"] / params["total_params"]
params
''')

# ---------------------------------------------------------------------------------------------- (c-iv)
md(r"""
### (c-iv) Training and Early Stopping

Each model is trained separately on the same split:

* After every epoch, the classification error (1 − accuracy) is computed on the validation set. The weights with the
  lowest validation error so far are saved as the best checkpoint. A tie goes to the lower validation loss.
* Training stops after 10 epochs without a new best validation error, but never before epoch 20 and never after epoch 50.
* The error reported by Keras for the training set is measured on augmented images with dropout active. The error on
  the un-augmented training set is therefore also recorded after each epoch.
* The test set is not used for training, early stopping or checkpoint selection.
""")
code("show_source(train.make_epoch_callback)")
code(r'''
if RUN_TRAINING:
    for arch in ARCHS:
        train.train_model(arch, cfg)
info = {a: load_json(results_path(cfg, "model_info", f"{a}.json")) for a in ARCHS}
hist = {a: pd.read_csv(results_path(cfg, "histories", f"{a}.csv")) for a in ARCHS}
rows = []
for a in ARCHS:
    h, i = hist[a], info[a]
    b = h.loc[h["epoch"] == i["best_epoch"]].iloc[0]
    rows.append(dict(model=a, epochs_trained=len(h), best_epoch=i["best_epoch"], val_error=b["val_error"],
                     train_error_unaugmented=b["clean_train_error"], train_error_augmented=b["train_error"],
                     stop_reason=i["stop_reason"]))
training_summary = pd.DataFrame(rows).set_index("model")
assert (training_summary["epochs_trained"] >= cfg["training"]["min_epochs"]).all(), "a model trained < 20 epochs"
training_summary
''')
md(r"""
**Consistency check.** The best epoch is recomputed from each history and compared with the saved training state and
the model-info file. The validation accuracy logged at the best epoch is compared with the accuracy of the reloaded
best checkpoint. The stopping rule is checked as well.
""")
code(r'''
rows = []
for a in ARCHS:
    h, i = hist[a], info[a]
    state = load_json(cfg["paths"]["checkpoints_dir"] / a / "state.json")
    check = load_json(results_path(cfg, "model_info", f"{a}_checkpoint_check.json"))
    n = len(h)
    rows.append(dict(model=a, epochs=n, best_from_history=int(h.sort_values(["val_error", "val_loss"], kind="stable").iloc[0]["epoch"]),
                     best_in_state=state["best_epoch"], best_in_info=i["best_epoch"],
                     val_acc_logged=check["val_accuracy_logged_at_best_epoch"],
                     val_acc_reloaded=check["val_accuracy_recomputed_from_checkpoint"],
                     epochs_after_best=n - state["best_epoch"]))
consistency = pd.DataFrame(rows).set_index("model")
consistency["consistent"] = (
    (consistency["best_from_history"] == consistency["best_in_state"]) & (consistency["best_in_state"] == consistency["best_in_info"])
    & ((consistency["val_acc_logged"] - consistency["val_acc_reloaded"]).abs() < 1e-6)
    & (consistency["epochs"] >= cfg["training"]["min_epochs"])
    & ((consistency["epochs_after_best"] == cfg["training"]["patience"]) | (consistency["epochs"] == cfg["training"]["max_epochs"])))
assert consistency["consistent"].all()
consistency
''')
md(r"""
**Training and validation error per epoch.** One plot per model, on a shared y-axis. The marker shows the epoch whose
weights are kept.
""")
code(r'''
if RUN_FIGURES:
    visualize.make_all_figures(cfg)
for arch in ARCHS:
    show_figure(f"error_curves_{arch}.png", width=700)
''')
code('show_figure("loss_curves_all.png", width=860)')
md(r"""
Validation error falls quickly in the first epochs and then levels off. From epoch 11 on, its standard deviation is
0.5 to 0.9 percentage points, so the choice of the best epoch is partly noise. Training error on augmented images with dropout (14–18% at the best
epoch) is higher than the validation error. Training uses augmentation and dropout, and validation does not. The error
on the un-augmented training set stays close to the validation error, so the training and validation results show no
clear evidence of substantial overfitting.

**Training time.** The laptop slept during parts of the EfficientNetB0 and VGG16 runs (lid closed). Sleep paused the
process but did not change the training. `src/timing.py` subtracts the sleep intervals recorded in the macOS power log
from the wall-clock time. The result is elapsed time while the computer was awake, not pure GPU time: it also includes
data loading, augmentation and the extra pass over the training set after each epoch.
""")
code(r'''
if RUN_TRAINING:
    per_epoch, time_summary = timing.training_time_tables(cfg)
    per_epoch.to_csv(results_path(cfg, "training_time_per_epoch.csv"), index=False)
    time_summary.to_csv(results_path(cfg, "training_time_summary.csv"), index=False)
times = pd.read_csv(results_path(cfg, "training_time_summary.csv")).set_index("model").reindex(ARCHS)
times[["epochs_completed", "wall_clock_minutes", "sleep_minutes", "awake_minutes",
       "median_awake_seconds_per_epoch"]].round(1).rename(columns={
    "epochs_completed": "epochs", "wall_clock_minutes": "wall clock (min)", "sleep_minutes": "asleep (min)",
    "awake_minutes": "sleep-adjusted (min)", "median_awake_seconds_per_epoch": "median s per epoch (sleep-adjusted)"})
''')
code('show_figure("training_time.png", width=820)')

# ---------------------------------------------------------------------------------------------- (c-v)
md(r"""
### (c-v) Evaluation and Model Comparison

The best checkpoint of each model is evaluated on the un-augmented training set, the validation set and the test set.
Because this is a multi-class problem:

* precision, recall and F1 are macro-averaged: the score of each class is computed, then the seven scores are averaged
  with equal weight;
* ROC-AUC is the macro average of the seven one-vs-rest AUCs, computed from the predicted class probabilities.

The predicted probabilities of every image are saved in `results/predictions/`, so every number can be recomputed.
""")
code("show_source(evaluate.compute_metrics)")
md("**Training, validation and test metrics of the four models (12 model/split combinations):**")
code(r'''
if RUN_EVALUATION:
    rows = [r for a in ARCHS for r in evaluate.evaluate_model(a, cfg)]
    pd.DataFrame(rows).to_csv(results_path(cfg, "metrics.csv"), index=False)
    evaluate.compare_models(cfg, ARCHS)
metrics = pd.read_csv(results_path(cfg, "metrics.csv"))
split_names = {"train": "Training", "val": "Validation", "test": "Test"}
table = metrics.set_index(["model", "split"]).loc[[(a, s) for a in ARCHS for s in data.SPLITS],
    ["n_samples", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro", "accuracy"]]
table = table.rename(index=split_names, level="split")
table.index.names = ["Model", "Split"]
table.columns = ["Images", "Precision", "Recall", "F1", "AUC", "Accuracy"]
table.style.format("{:.4f}").format("{:,d}", subset=["Images"])
''', "metrics-table")
code(r'''
# Recompute all 12 rows from the saved per-image probabilities.
rows = []
for a in ARCHS:
    for s in data.SPLITS:
        p = pd.read_csv(results_path(cfg, "predictions", f"{a}_{s}.csv"))
        prob = p[[f"prob_{c}" for c in CLASSES]].to_numpy()
        recomputed = evaluate.compute_metrics(p["true_index"].to_numpy(), prob, len(CLASSES))
        saved = metrics.query("model == @a and split == @s").iloc[0]
        rows.append(dict(model=a, split=s, images=len(p),
                         same_images_and_labels=list(p["filepath"]) == list(manifests[s]["filepath"])
                             and np.array_equal(p["true_index"], manifests[s]["label_index"]),
                         prediction_is_argmax=bool(np.array_equal(prob.argmax(axis=1), p["pred_index"])),
                         max_abs_diff=max(abs(recomputed[k] - saved[k]) for k in evaluate.METRICS)))
recheck = pd.DataFrame(rows)
assert recheck[["same_images_and_labels", "prediction_is_argmax"]].all().all() and recheck["max_abs_diff"].max() < 1e-12
assert not metrics[evaluate.METRICS].isna().any().any()
print(f"{len(recheck)} rows recomputed from saved predictions; largest difference from metrics.csv: {recheck['max_abs_diff'].max():.1e}")
''')
code('show_figure("metric_comparison.png", width=860)')
code('show_figure("roc_curves_test.png", width=820)')
md(r"""
**Generalization gaps** (accuracy, percentage points):
""")
code(r'''
acc = metrics.pivot(index="model", columns="split", values="accuracy").reindex(ARCHS)
pd.DataFrame({"train - validation": 100 * (acc["train"] - acc["val"]),
              "validation - test": 100 * (acc["val"] - acc["test"]),
              "train - test": 100 * (acc["train"] - acc["test"])}).round(2)
''')
md(r"""
Training and validation accuracy differ by less than one percentage point for every model. Test accuracy is 0.1 to
2.2 points below validation accuracy. One likely reason is that the checkpoint was selected on the validation set,
which makes the validation score optimistic. The test score is the unbiased estimate.

**Statistical comparison.** All models are evaluated on the same 3,400 test images, so the comparison is paired. The
95% confidence intervals come from 2,000 paired bootstrap resamples of the test set. McNemar's exact test compares the
per-image correctness of each pair, with a Holm correction for the six pairs. These tests measure the uncertainty from
the finite test set only. Each model was trained once with one seed, so they do not measure variation between training
runs.
""")
code(r'''
ci = pd.read_csv(results_path(cfg, "test_bootstrap_ci.csv"))
ci["value (95% CI)"] = ci.apply(lambda r: f"{r.estimate:.4f} ({r.ci95_low:.4f} to {r.ci95_high:.4f})", axis=1)
display(ci.pivot(index="model", columns="metric", values="value (95% CI)").reindex(ARCHS)
        .rename(columns={"accuracy": "test accuracy", "f1_macro": "test macro F1"}))
pairs = pd.read_csv(results_path(cfg, "test_pairwise_comparison.csv"))
pd.DataFrame({
    "pair (A - B)": pairs["model_a"] + " - " + pairs["model_b"],
    "accuracy difference, pp (95% CI)": pairs.apply(lambda r: f"{100 * r.accuracy_diff:+.2f} ({100 * r.accuracy_diff_ci95_low:+.2f} to {100 * r.accuracy_diff_ci95_high:+.2f})", axis=1),
    "only A correct / only B correct": pairs["a_correct_b_wrong"].astype(str) + " / " + pairs["a_wrong_b_correct"].astype(str),
    "McNemar p": pairs["mcnemar_exact_p"].map("{:.2g}".format),
    "Holm-adjusted p": pairs["mcnemar_holm_p"].map("{:.2g}".format),
}).set_index("pair (A - B)")
''')
code('show_figure("pairwise_differences_test.png", width=860)')
md(r"""
**Is there a model that clearly outperforms the others?** No.

* **VGG16 is clearly the weakest.** It has the lowest test score on every metric. Its test accuracy is 1.9 to 3.4
  points below each of the other models, and all three differences are significant after the Holm correction.
* **ResNet101 has the highest test score on every metric** (accuracy 92.41%, macro F1 0.9266). It is significantly
  better than EfficientNetB0 (+1.41 points, Holm-adjusted p = 0.011). Its advantage over ResNet50 (+0.91 points) is not
  significant at the 0.05 level after the Holm correction (adjusted p = 0.072).
* **ResNet50 had the highest validation accuracy** (92.93%, against 92.49% for ResNet101), so the two data sets do not
  rank the top models the same way.
* **ResNet50 and EfficientNetB0 cannot be separated** (+0.50 points, adjusted p = 0.30).

ResNet101 is the best model in this run, but its lead over ResNet50 is not established. With one training run per
model, the results do not show that one architecture is better in general.
""")
md(r"""
**Error analysis.** Confusion matrices and per-class F1 on the test set:
""")
code('show_figure("confusion_matrices_test.png", width=860)')
code('show_figure("per_class_f1_test.png", width=760)')
code(r'''
cms = {a: pd.read_csv(results_path(cfg, "confusion_matrices", f"{a}_test.csv"), index_col=0) for a in ARCHS}
confusions = pd.DataFrame({a: {(t, p): int(cm.loc[t, p]) for t in CLASSES for p in CLASSES if t != p} for a, cm in cms.items()})
confusions["all models"] = confusions.sum(axis=1)
confusions.index.names = ["true class", "predicted class"]
top = confusions.sort_values("all models", ascending=False).head(6)
top["share of all errors"] = (top["all models"] / confusions["all models"].sum()).round(3)
top
''')
code(r'''
preds = {a: pd.read_csv(results_path(cfg, "predictions", f"{a}_test.csv")) for a in ARCHS}
wrong = pd.DataFrame({a: preds[a]["pred_index"] != preds[a]["true_index"] for a in ARCHS})
pd.Series({"misclassified by at least one model": int(wrong.any(axis=1).sum()),
           "misclassified by exactly one model": int((wrong.sum(axis=1) == 1).sum()),
           "misclassified by all four models": int(wrong.all(axis=1).sum())}, name="test images").to_frame()
''')
code('show_figure("misclassified_examples_test.jpg", width=860)')
md(r"""
Measured results:

* Glacier ↔ mountain causes 44% of all test errors (summed over the four models), and buildings ↔ street 23%.
* Glacier and mountain have the lowest F1 for every model. Forest has the highest.
* 120 test images are misclassified by all four models.
* Desert is where the models differ most. Desert recall is 0.98 or higher for the two ResNets, 0.92 for EfficientNetB0
  and 0.85 for VGG16, which often predicts mountain or sea for desert images.

Possible explanation (not tested): the most confused classes overlap in content. A snowy mountain can also look like a
glacier scene, and a street is lined with buildings. The training data contains identical images labelled both glacier
and mountain (7 groups) or both buildings and street (5 groups), so some errors may come from label noise. The images
above fit this explanation, but the share of errors caused by label noise was not measured.

### Conclusion and limitations

Frozen ImageNet features with one trained softmax layer reach 89–92% test accuracy and a macro ROC-AUC of about 0.99.
All pretrained weights stayed unchanged, every model trained for more than 20 epochs, and early stopping on the
validation set selected the kept weights. No model clearly outperforms all others: VGG16 is clearly the weakest, and
ResNet101 leads in this run without a significant margin over ResNet50.

Limitations:

* One split and one seed per model, so the variation between training runs is unknown.
* The significance tests cover test-set sampling only.
* Frozen features and one fixed training setup; fine-tuning could change the ranking.
* Validation scores are optimistic because they were used to select the checkpoint.
* The desert images come from a different source, and some carry watermarks; whether the models use these cues was not tested.
* Duplicate detection uses exact and perceptual hashes only.

`Final_Report.md` discusses these results in more detail.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
nb["metadata"]["language_info"] = {"name": "python"}
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT.relative_to(ROOT), "with", len(cells), "cells")
