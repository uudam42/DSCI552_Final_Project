"""Automated checks for the data pipeline, models, metrics and saved results.

    DATA_DIR=path/to/Data pytest -q    # everything; DATA_DIR defaults to paths.data_dir in the config
    pytest -q -m "not results"         # only checks that do not need trained models

Tests that read images are skipped when the original dataset is not found; the one test that
reloads a trained checkpoint is skipped when checkpoints/ has no .keras files (they are not in git).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT, check_data_dir, image_id, image_path, load_config, load_json, results_path
from src.data import SPLITS, build_augmentation, load_class_names, load_manifest, load_split_images, make_dataset, \
    stratified_split
from src.evaluate import METRICS, compute_metrics

CFG = load_config()
ARCHS = CFG["model"]["architectures"]
CLASSES = load_class_names(CFG)
EXPECTED_PENULTIMATE = {"ResNet50": "avg_pool", "ResNet101": "avg_pool", "EfficientNetB0": "top_dropout", "VGG16": "fc2"}
NOTEBOOK = PROJECT_ROOT / "notebook" / "Agudanmu_Fnu_Final_Project.ipynb"
requires_data = pytest.mark.skipif(not CFG["paths"]["test_dir"].is_dir(),
                                   reason="original dataset not found (set DATA_DIR)")


@pytest.fixture(scope="module")
def manifests():
    return {s: load_manifest(CFG, s) for s in SPLITS}


# ------------------------------------------------------------------------------------------- data
def test_data_dir_controls_every_dataset_path(tmp_path, monkeypatch):
    elsewhere = tmp_path / "my data"
    cfg = load_config(data_dir=elsewhere)
    assert cfg["paths"]["data_dir"] == elsewhere.resolve()
    assert cfg["paths"]["train_zip_dir"] == elsewhere.resolve() / "seg_train"
    assert cfg["paths"]["test_dir"] == elsewhere.resolve() / "seg_test"
    for key in ("extracted_train_dir", "results_dir", "checkpoints_dir", "logs_dir"):  # generated files stay here
        assert cfg["paths"][key].is_relative_to(PROJECT_ROOT) and not cfg["paths"][key].is_relative_to(elsewhere)
    monkeypatch.setenv("DATA_DIR", str(elsewhere))
    assert load_config()["paths"]["test_dir"] == elsewhere.resolve() / "seg_test"
    for ident in ("seg_test/forest/123.jpg", "seg_train/sea/7.jpg"):
        assert image_id(cfg, image_path(cfg, ident)) == ident
    assert image_path(cfg, "seg_test/forest/123.jpg").is_relative_to(elsewhere.resolve())
    with pytest.raises(FileNotFoundError, match="DATA_DIR"):
        check_data_dir(cfg)


def test_saved_files_use_portable_image_ids(manifests):
    pattern = r"^seg_(train|test)/[a-z]+/[^/]+\.(jpe?g|png|bmp)$"
    frames = dict(manifests, inventory=pd.read_csv(results_path(CFG, "image_inventory.csv"), keep_default_na=False))
    frames.update({f.stem: pd.read_csv(f) for f in sorted(results_path(CFG, "predictions", "x").parent.glob("*.csv"))})
    for name, df in frames.items():
        assert df["filepath"].str.match(pattern).all(), name
    assert manifests["train"]["filepath"].str.startswith("seg_train/").all()
    assert manifests["val"]["filepath"].str.startswith("seg_train/").all()
    assert manifests["test"]["filepath"].str.startswith("seg_test/").all()


@requires_data
def test_exactly_seven_classes_matching_folders():
    folders = sorted(p.name for p in CFG["paths"]["test_dir"].iterdir() if p.is_dir())
    assert len(CLASSES) == 7
    assert CLASSES == folders == sorted(p.stem for p in CFG["paths"]["train_zip_dir"].glob("*.zip"))


def test_class_ordering_consistent(manifests):
    mapping = load_json(results_path(CFG, "class_mapping.json"))["class_to_index"]
    for df in manifests.values():
        assert (df["label"].map(mapping) == df["label_index"]).all()
        assert sorted(df["label"].unique()) == CLASSES


def test_stratified_validation_fraction(manifests):
    train, val = manifests["train"], manifests["val"]
    for cls in CLASSES:
        n_val, n_tr = (val["label"] == cls).sum(), (train["label"] == cls).sum()
        assert abs(n_val / (n_val + n_tr) - CFG["data"]["validation_fraction"]) < 0.01, cls


def test_no_path_or_content_overlap_between_splits(manifests):
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        for col in ("filepath", "md5", "phash"):
            shared = set(manifests[a][col]) & set(manifests[b][col])
            assert not shared, f"{a}/{b} share {len(shared)} values of {col}"


@requires_data
def test_test_set_is_complete_and_untouched(manifests):
    files = sorted(image_id(CFG, p) for p in CFG["paths"]["test_dir"].rglob("*")
                   if p.is_file() and not p.name.startswith("."))
    assert sorted(manifests["test"]["filepath"]) == files


def test_split_is_reproducible(manifests):
    inv = pd.read_csv(results_path(CFG, "image_inventory.csv"), keep_default_na=False)
    excluded = set(pd.read_csv(results_path(CFG, "excluded_train_copies_of_test.csv"))["filepath"])
    pool = inv[(inv["source_split"] == "train") & inv["readable"] & ~inv["filepath"].isin(excluded)]
    train, val = stratified_split(pool, CFG["data"]["validation_fraction"], CFG["seed"])
    assert set(train["filepath"]) == set(manifests["train"]["filepath"])
    assert set(val["filepath"]) == set(manifests["val"]["filepath"])


@requires_data
def test_images_shape_dtype_and_one_hot_labels():
    images, labels, manifest = load_split_images(CFG, "val")
    assert images.shape == (len(manifest), 224, 224, 3) and images.dtype == np.uint8
    assert labels.shape == (len(manifest), 7)
    assert np.all(labels.sum(axis=1) == 1) and set(np.unique(labels)) == {0.0, 1.0}
    assert np.array_equal(labels.argmax(axis=1), manifest["label_index"].to_numpy())


@requires_data
def test_cache_matches_fresh_decode():
    import tensorflow as tf

    images, _, manifest = load_split_images(CFG, "test")
    for i in (0, 1234, len(manifest) - 1):
        raw = tf.io.decode_image(tf.io.read_file(str(image_path(CFG, manifest["filepath"][i]))), channels=3)
        fresh = tf.image.resize(tf.cast(raw, tf.float32), (224, 224), method="bilinear", antialias=True)
        assert np.abs(np.round(fresh.numpy()) - images[i]).max() <= 1


# ----------------------------------------------------------------------------------- augmentation
def test_augmentation_contains_all_six_techniques():
    names = {type(layer).__name__ for layer in build_augmentation(CFG).layers}
    assert {"RandomCrop", "RandomZoom", "RandomRotation", "RandomFlip", "RandomContrast",
            "RandomTranslation"} <= names


@requires_data
def test_augmentation_is_random_per_image_and_keeps_shape():
    images, labels, _ = load_split_images(CFG, "val")
    repeated = np.repeat(images[:1], 8, axis=0)
    ds = make_dataset(repeated, labels[:8], 8, training=True, augmenter=build_augmentation(CFG, seed=1), seed=1)
    batch = next(iter(ds))[0].numpy()
    assert batch.shape == (8, 224, 224, 3)
    assert batch.min() >= 0 and batch.max() <= 255
    assert len({b.tobytes() for b in batch}) == 8, "images in a batch received identical augmentations"


@requires_data
def test_evaluation_pipeline_has_no_augmentation_and_keeps_order():
    images, labels, _ = load_split_images(CFG, "val")
    ds = make_dataset(images[:200], labels[:200], 64, training=False)
    x = np.concatenate([b[0].numpy() for b in ds])
    y = np.concatenate([b[1].numpy() for b in ds])
    assert np.array_equal(x, images[:200].astype("float32")) and np.array_equal(y, labels[:200])


# ----------------------------------------------------------------------------------------- models
@pytest.fixture(scope="module", params=ARCHS)
def built_model(request):
    import keras

    from src.models import build_model

    model = build_model(request.param, CFG)
    yield request.param, model
    keras.backend.clear_session()


@requires_data
def test_model_structure_and_frozen_backbone(built_model):
    from src.models import backbone_name, build_feature_extractor, parameter_summary

    arch, model = built_model
    backbone = model.get_layer(backbone_name(arch))
    assert model.output_shape == (None, 7)
    assert not backbone.trainable and len(backbone.trainable_weights) == 0
    head_vars = {v.path for n in ("head_bn", "head_dense") for v in model.get_layer(n).trainable_weights}
    assert {v.path for v in model.trainable_weights} == head_vars
    assert backbone.layers[-1].name == EXPECTED_PENULTIMATE[arch]
    if arch == "VGG16":  # the pretrained fully connected layers must be kept
        assert {"fc1", "fc2"} <= {layer.name for layer in backbone.layers}
    s = parameter_summary(model, arch)
    assert s["backbone_trainable_params"] == 0
    assert s["trainable_params"] == s["head_trainable_params"] == 2 * s["feature_dim"] + s["feature_dim"] * 7 + 7


@requires_data
def test_probabilities_and_train_inference_modes(built_model):
    """Backbone is identical in both modes; head BN/dropout really switch (regression test)."""
    import keras

    arch, model = built_model
    x = load_split_images(CFG, "val")[0][::500][:5].astype("float32")
    probe = keras.Model(model.input, [model.get_layer("head_relu").input, model.get_layer("head_bn").output,
                                      model.output])
    f_tr, bn_tr, p_tr = [t.numpy() for t in probe(x, training=True)]
    f_inf, bn_inf, p_inf = [t.numpy() for t in probe(x, training=False)]
    assert np.allclose(f_tr, f_inf, atol=1e-4), "backbone is not in inference mode during training"
    assert not np.allclose(bn_tr, bn_inf), "head BatchNormalization ignores the training flag"
    assert np.allclose(p_inf.sum(axis=1), 1.0, atol=1e-5) and (p_inf >= 0).all()


@requires_data
def test_train_step_leaves_backbone_unchanged(built_model):
    from src.models import backbone_name, weights_fingerprint

    arch, model = built_model
    images, labels, _ = load_split_images(CFG, "val")
    before = weights_fingerprint(model.get_layer(backbone_name(arch)))
    head_before = model.get_layer("head_dense").get_weights()[0].copy()
    model.train_on_batch(images[:5].astype("float32"), labels[:5])
    assert weights_fingerprint(model.get_layer(backbone_name(arch))) == before
    assert not np.allclose(model.get_layer("head_dense").get_weights()[0], head_before)


def test_caffe_preprocessing_matches_keras():
    import keras

    from src.models import CaffePreprocess

    x = np.random.default_rng(0).uniform(0, 255, (2, 224, 224, 3)).astype("float32")
    ours = CaffePreprocess()(x).numpy()
    assert np.allclose(ours, keras.applications.resnet.preprocess_input(x.copy()), atol=1e-4)
    assert np.allclose(ours, keras.applications.vgg16.preprocess_input(x.copy()), atol=1e-4)
    assert np.array_equal(keras.applications.efficientnet.preprocess_input(x.copy()), x)


# ---------------------------------------------------------------------------------------- metrics
def test_compute_metrics_known_values():
    y = np.array([0, 0, 1, 1, 2, 2])
    prob = np.eye(3)[[0, 1, 1, 1, 2, 0]] * 0.8 + 0.2 / 3
    m = compute_metrics(y, prob, 3)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision_macro"] == pytest.approx(np.mean([1 / 2, 2 / 3, 1.0]))
    assert m["recall_macro"] == pytest.approx(np.mean([1 / 2, 1.0, 1 / 2]))
    assert m["f1_macro"] == pytest.approx(np.mean([1 / 2, 0.8, 2 / 3]))
    assert 0 < m["roc_auc_ovr_macro"] <= 1


def test_compute_metrics_reports_undefined_values():
    y = np.array([0, 0, 1, 1])
    prob = np.array([[0.9, 0.05, 0.05], [0.6, 0.3, 0.1], [0.7, 0.2, 0.1], [0.2, 0.7, 0.1]])
    m = compute_metrics(y, prob, 3)  # class 2 never occurs and is never predicted
    assert np.isnan(m["roc_auc_ovr_macro"]) and "ROC-AUC undefined" in m["notes"]
    assert "zero division" in m["notes"]


# ---------------------------------------------------- saved results (need finished training runs)
def _require(path):
    if not path.exists():
        pytest.skip(f"{path.relative_to(PROJECT_ROOT)} not found")
    return path


@pytest.mark.results
@pytest.mark.parametrize("arch", ARCHS)
def test_training_history(arch):
    hist = pd.read_csv(_require(results_path(CFG, "histories", f"{arch}.csv")))
    state = load_json(CFG["paths"]["checkpoints_dir"] / arch / "state.json")
    info = load_json(_require(results_path(CFG, "model_info", f"{arch}.json")))
    assert state["finished"] and len(hist) == state["epochs_completed"] >= CFG["training"]["min_epochs"]
    assert list(hist["epoch"]) == list(range(1, len(hist) + 1))
    assert np.allclose(hist["val_error"], 1 - hist["val_accuracy"])
    best = hist[np.isclose(hist["val_error"], hist["val_error"].min())].sort_values("val_loss").iloc[0]
    assert int(best["epoch"]) == state["best_epoch"] == info["best_epoch"]
    stopped_early = state["epochs_completed"] < CFG["training"]["max_epochs"]
    if stopped_early:
        assert state["epochs_completed"] - state["best_epoch"] == CFG["training"]["patience"] or \
            state["epochs_completed"] == CFG["training"]["min_epochs"]
    assert info["backbone_unchanged_best"] and info["backbone_unchanged_last"]
    assert info["backbone_trainable_params"] == 0


@pytest.mark.results
@pytest.mark.parametrize("arch", ARCHS)
def test_backbone_matches_fresh_imagenet_weights(arch):
    """Output of src/verify_backbone.py: tensor-by-tensor comparison with a fresh ImageNet copy."""
    ver = pd.read_csv(_require(results_path(CFG, "backbone_verification.csv"))).set_index("model")
    row = ver.loc[arch]
    assert row["backbone_unchanged"] and row["start_fingerprint_matches_fresh_imagenet"]
    assert row["penultimate_layer_correct"] and row["saved_layers_equal_original_without_predictions"]
    assert row["original_penultimate_layer"] == row["saved_feature_layer"] == EXPECTED_PENULTIMATE[arch]
    assert row["head_trained"] and row["head_max_abs_diff_best_vs_last"] > 0
    for ckpt in ("best", "last"):
        assert row[f"{ckpt}_all_tensors_identical"] and row[f"{ckpt}_max_abs_diff"] == 0
        assert row[f"{ckpt}_backbone_trainable_weights"] == 0 == row[f"{ckpt}_trainable_weights_outside_head"]
    assert row["n_bn_moving_stat_tensors"] > 0 or arch == "VGG16"  # VGG16 has no BatchNorm
    tensors = pd.read_csv(results_path(CFG, "backbone_verification_tensors.csv"))
    tensors = tensors[tensors["model"] == arch]
    assert len(tensors) == 2 * row["n_backbone_tensors"] and tensors["identical"].all()
    assert row["n_backbone_values"] == load_json(results_path(CFG, "model_info", f"{arch}.json"))["backbone_params"]


@pytest.mark.results
@pytest.mark.parametrize("arch", ARCHS)
def test_training_time_accounting(arch):
    per_epoch = pd.read_csv(_require(results_path(CFG, "training_time_per_epoch.csv")))
    ep = per_epoch[per_epoch["model"] == arch]
    hist = pd.read_csv(results_path(CFG, "histories", f"{arch}.csv"))
    assert list(ep["epoch"]) == list(hist["epoch"])
    assert np.allclose(ep["awake_seconds"] + ep["sleep_seconds"], ep["wall_seconds"])
    assert (ep["awake_seconds"] > 0).all() and (ep["sleep_seconds"] >= 0).all()
    clean = ep.loc[ep["sleep_seconds"] == 0, "awake_seconds"]
    if len(clean) >= 5:  # subtracting sleep should bring interrupted epochs back to the normal duration
        typical = clean.median()
        assert ep["awake_seconds"].between(0.5 * typical, 1.5 * typical).all()


@pytest.mark.results
@pytest.mark.parametrize("arch", ARCHS)
def test_checkpoint_restoration_and_predictions(arch, manifests):
    check = load_json(_require(results_path(CFG, "model_info", f"{arch}_checkpoint_check.json")))
    assert check["checkpoint_restoration_ok"]
    for split in SPLITS:
        pred = pd.read_csv(results_path(CFG, "predictions", f"{arch}_{split}.csv"))
        assert list(pred["filepath"]) == list(manifests[split]["filepath"])
        assert np.array_equal(pred["true_index"], manifests[split]["label_index"])
        prob = pred[[f"prob_{c}" for c in CLASSES]].to_numpy()
        assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-3)
        assert np.array_equal(prob.argmax(axis=1), pred["pred_index"])


@pytest.mark.results
def test_metrics_table_matches_saved_predictions():
    metrics = pd.read_csv(_require(results_path(CFG, "metrics.csv")))
    assert len(metrics) == 12 and set(metrics["model"]) == set(ARCHS) and set(metrics["split"]) == set(SPLITS)
    for _, row in metrics.iterrows():
        pred = pd.read_csv(results_path(CFG, "predictions", f"{row['model']}_{row['split']}.csv"))
        m = compute_metrics(pred["true_index"].to_numpy(), pred[[f"prob_{c}" for c in CLASSES]].to_numpy(), 7)
        for k in METRICS:
            assert m[k] == pytest.approx(row[k], abs=1e-9), (row["model"], row["split"], k)


@pytest.mark.results
@requires_data
def test_reloaded_checkpoint_reproduces_saved_probabilities():
    import keras

    from src.evaluate import predict_probabilities
    from src.models import load_trained_model

    arch = "EfficientNetB0"
    model = load_trained_model(_require(CFG["paths"]["checkpoints_dir"] / arch / "best.keras"))
    images, _, _ = load_split_images(CFG, "test")
    saved = pd.read_csv(results_path(CFG, "predictions", f"{arch}_test.csv"))
    idx = np.arange(0, len(images), 97)
    prob = predict_probabilities(model, images[idx], 64)
    assert np.allclose(prob, saved.loc[idx, [f"prob_{c}" for c in CLASSES]].to_numpy(), atol=1e-4)
    keras.backend.clear_session()


FIGURES_FROM_DATA = ["class_distribution.png", "sample_images.jpg", "augmentation_examples.jpg"]
FIGURES_FROM_HISTORIES = [f"error_curves_{a}.png" for a in ARCHS] + ["error_curves_all.png", "loss_curves_all.png",
                                                                      "training_time.png"]
FIGURES_FROM_METRICS = ["metric_comparison.png", "confusion_matrices_test.png", "roc_curves_test.png",
                        "per_class_f1_test.png", "pairwise_differences_test.png", "misclassified_examples_test.jpg"]


@pytest.mark.results
def test_all_figures_generated_and_up_to_date():
    """Every figure exists, and the result files they were drawn from have not changed since
    (SHA-256 recorded by src.visualize.make_all_figures; file times are not kept by git)."""
    from src.visualize import FIGURE_INPUTS, figure_input_hashes

    figures = results_path(CFG, "figures", "x").parent
    for name in FIGURES_FROM_DATA + FIGURES_FROM_HISTORIES + FIGURES_FROM_METRICS:
        path = figures / name
        assert path.exists() and path.stat().st_size > 10_000, name
    record = load_json(_require(figures / FIGURE_INPUTS))
    assert set(FIGURES_FROM_DATA + FIGURES_FROM_HISTORIES + FIGURES_FROM_METRICS) <= set(record["figures"])
    current = figure_input_hashes(CFG)
    changed = sorted(k for k in current.keys() | record["inputs_sha256"].keys()
                     if current.get(k) != record["inputs_sha256"].get(k))
    assert not changed, f"figures are older than these result files: {changed}"


@pytest.mark.results
def test_executed_notebook_is_complete_and_error_free():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(_require(NOTEBOOK), as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert code and [c.execution_count for c in code] == list(range(1, len(code) + 1)), "not executed top to bottom"
    assert code[0].source.splitlines()[-1].startswith("DATA_DIR = Path("), "DATA_DIR must be set in the first code cell"
    for c in code:
        assert not [o for o in c.outputs if o.output_type == "error"], c.source[:80]
    images = sum(bool({"image/png", "image/jpeg"} & set(o.get("data", {}))) for c in code for o in c.outputs)
    assert images >= len(FIGURES_FROM_DATA + FIGURES_FROM_HISTORIES + FIGURES_FROM_METRICS) - 2
    text = "\n".join(c.source for c in nb.cells)
    assert "pending" not in text.lower() and "TODO" not in text and "scratchpad" not in text
    assert "/Users/" not in nbformat.writes(nb), "absolute local path in the notebook"
    # The executed metrics table shows exactly the values in results/metrics.csv (all 48 required values).
    table = [c for c in code if "metrics-table" in c.metadata.get("tags", [])]
    assert len(table) == 1
    shown = "".join(o.get("data", {}).get("text/html", "") + o.get("data", {}).get("text/plain", "")
                    for o in table[0].outputs)
    metrics = pd.read_csv(results_path(CFG, "metrics.csv"))
    for _, row in metrics.iterrows():
        for k in ("precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro"):
            assert f"{row[k]:.4f}" in shown, (row["model"], row["split"], k)
