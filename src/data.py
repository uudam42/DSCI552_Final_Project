"""Dataset preparation: extraction, inspection, duplicate detection, splitting, tf.data pipelines.

Run once before training (DATA_DIR is the original dataset folder):
    python -m src.data --data-dir path/to/Data --build-cache
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import (TRAIN_FOLDER, check_data_dir, get_logger, image_id, image_path, load_config, load_json,
                        results_path, save_json)

LOG = get_logger("data")
SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------------------
# Extraction (the original zip files are only read, never modified)
# --------------------------------------------------------------------------------------
def extract_training_zips(cfg: dict) -> pd.DataFrame:
    """Extract DATA_DIR/seg_train/<class>.zip into data_prepared/seg_train/<class>/.

    The archives are flat (one image per entry plus a bare "/" directory entry), so every
    member is written under its basename only; this also rules out path traversal.
    Extraction is idempotent: files that already exist with the right size are skipped.
    """
    check_data_dir(cfg)
    zip_dir, out_root = cfg["paths"]["train_zip_dir"], cfg["paths"]["extracted_train_dir"]
    exts = tuple(cfg["data"]["image_extensions"])
    rows = []
    zips = sorted(zip_dir.glob("*.zip"))
    for zpath in zips:
        cls = zpath.stem
        out_dir = out_root / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        written = skipped = ignored = 0
        with zipfile.ZipFile(zpath) as zf:
            seen = set()
            for info in zf.infolist():
                name = Path(info.filename).name
                if info.is_dir() or not name:
                    continue
                if name.startswith(".") or not name.lower().endswith(exts):
                    ignored += 1
                    continue
                if name in seen:
                    raise ValueError(f"Duplicate member name {name!r} in {zpath}")
                seen.add(name)
                target = out_dir / name
                if target.exists() and target.stat().st_size == info.file_size:
                    skipped += 1
                    continue
                with zf.open(info) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                written += 1
        rows.append(dict(cls=cls, zip=f"{TRAIN_FOLDER}/{zpath.name}", images=len(seen), written=written,
                         already_present=skipped, ignored_entries=ignored))
        LOG.info("%s: %d images (%d written, %d already present, %d ignored)", cls, len(seen), written, skipped, ignored)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Inventory and inspection
# --------------------------------------------------------------------------------------
def discover_classes(cfg: dict) -> list[str]:
    """Class names are the sub-folder names; train and test must agree. Sorted alphabetically."""
    train_classes = sorted(p.name for p in cfg["paths"]["extracted_train_dir"].iterdir() if p.is_dir())
    test_classes = sorted(p.name for p in cfg["paths"]["test_dir"].iterdir() if p.is_dir())
    if train_classes != test_classes:
        raise ValueError(f"Train classes {train_classes} differ from test classes {test_classes}")
    if len(train_classes) != cfg["model"]["num_classes"]:
        raise ValueError(f"Expected {cfg['model']['num_classes']} classes, found {train_classes}")
    return train_classes


def list_images(cfg: dict, root: Path, classes: list[str], exts: tuple[str, ...]) -> pd.DataFrame:
    """One row per image; `filepath` is the portable identifier from `src.config.image_id`."""
    rows = []
    for idx, cls in enumerate(classes):
        for p in sorted((root / cls).iterdir()):
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in exts:
                rows.append(dict(filepath=image_id(cfg, p), label=cls, label_index=idx))
    return pd.DataFrame(rows)


def count_original_images(cfg: dict) -> pd.DataFrame:
    """Images per class read directly from the original dataset folder (zip members and test files)."""
    import zipfile

    exts = tuple(cfg["data"]["image_extensions"])
    is_image = lambda name: not name.startswith(".") and name.lower().endswith(exts)
    train = {z.stem: sum(is_image(Path(n).name) for n in zipfile.ZipFile(z).namelist())
             for z in sorted(cfg["paths"]["train_zip_dir"].glob("*.zip"))}
    test = {d.name: sum(is_image(f.name) for f in d.iterdir() if f.is_file())
            for d in sorted(cfg["paths"]["test_dir"].iterdir()) if d.is_dir()}
    counts = pd.DataFrame({"seg_train (zip members)": train, "seg_test (files)": test})
    counts.loc["total"] = counts.sum()
    return counts


def _inspect_one(item: tuple[str, str]) -> dict:
    import imagehash  # imported here so worker processes load it lazily

    rel_path, path = item[0], Path(item[1])
    rec = dict(filepath=rel_path, file_bytes=path.stat().st_size, readable=True, error="",
               format="", mode="", width=-1, height=-1, md5="", phash="")
    try:
        data = path.read_bytes()
        rec["md5"] = hashlib.md5(data).hexdigest()
        with Image.open(path) as im:
            im.verify()  # structural check
        with Image.open(path) as im:
            im.load()    # full decode catches truncated files
            rec.update(format=im.format or "", mode=im.mode, width=im.width, height=im.height)
            rec["phash"] = str(imagehash.phash(im.convert("RGB")))
    except Exception as exc:  # report every unreadable file rather than failing silently
        rec.update(readable=False, error=f"{type(exc).__name__}: {exc}")
    return rec


def inspect_images(cfg: dict, df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    items = [(f, str(image_path(cfg, f))) for f in df["filepath"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        recs = list(pool.map(_inspect_one, items, chunksize=64))
    return df.merge(pd.DataFrame(recs), on="filepath", validate="one_to_one")


def find_exact_duplicates(inv: pd.DataFrame) -> pd.DataFrame:
    """Groups of byte-identical files (same MD5)."""
    dup = inv[inv.duplicated("md5", keep=False) & (inv["md5"] != "")]
    return dup.sort_values(["md5", "filepath"])[["md5", "source_split", "label", "filepath"]]


def find_near_duplicates(inv: pd.DataFrame, max_distance: int = 0) -> pd.DataFrame:
    """Pairs of different files whose 64-bit perceptual hashes differ by <= max_distance bits.

    These are candidates only (resized/re-encoded copies of the same photo); they are reported,
    not removed.
    """
    inv = inv[inv["phash"] != ""].reset_index(drop=True)
    hashes = np.array([int(h, 16) for h in inv["phash"]], dtype=np.uint64)
    md5 = inv["md5"].to_numpy()
    pairs = []
    chunk = 512
    for start in range(0, len(hashes), chunk):
        block = hashes[start:start + chunk]
        xor = np.bitwise_xor(block[:, None], hashes[None, :])
        dist = np.unpackbits(xor.view(np.uint8).reshape(len(block), -1, 8), axis=2).sum(axis=2)
        ii, jj = np.nonzero(dist <= max_distance)
        ii = ii + start
        keep = (jj > ii) & (md5[ii] != md5[jj])  # exact duplicates are reported separately
        for i, j in zip(ii[keep], jj[keep]):
            pairs.append(dict(filepath_a=inv.at[i, "filepath"], split_a=inv.at[i, "source_split"],
                              label_a=inv.at[i, "label"], filepath_b=inv.at[j, "filepath"],
                              split_b=inv.at[j, "source_split"], label_b=inv.at[j, "label"],
                              hamming_distance=int(dist[i - start, j])))
    return pd.DataFrame(pairs, columns=["filepath_a", "split_a", "label_a", "filepath_b", "split_b",
                                        "label_b", "hamming_distance"])


def content_overlap(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> dict:
    """Number of files in `a` whose content (MD5) or pHash also occurs in `b`, and shared paths."""
    return {
        f"{name_a}_{name_b}_shared_paths": int(len(set(a["filepath"]) & set(b["filepath"]))),
        f"{name_a}_files_with_md5_in_{name_b}": int(a["md5"].isin(set(b["md5"])).sum()),
        f"{name_a}_files_with_phash_in_{name_b}": int(a["phash"].isin(set(b["phash"])).sum()),
    }


# --------------------------------------------------------------------------------------
# Train / validation split
# --------------------------------------------------------------------------------------
def duplicate_groups(df: pd.DataFrame) -> pd.Series:
    """Group id per row: rows sharing an MD5 or an identical perceptual hash are linked (union-find)."""
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for col in ("md5", "phash"):
        first = {}
        for i, key in enumerate(df[col].to_numpy()):
            if key == "" or pd.isna(key):
                continue
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    return pd.Series([find(i) for i in range(len(df))], index=df.index)


def stratified_split(train_df: pd.DataFrame, val_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Randomly move ~val_fraction of every class into the validation set.

    Exact (MD5) and perceptual (identical pHash) duplicates are grouped and each group is
    assigned as a unit, so no copy of a validation image is also a training image. The few
    groups whose copies carry different class labels are kept in the training split.
    """
    df = train_df.sort_values(["label_index", "filepath"]).reset_index(drop=True)
    df["group"] = duplicate_groups(df)
    n_labels = df.groupby("group")["label"].nunique()
    multi_label = set(n_labels[n_labels > 1].index)

    rng = np.random.default_rng(seed)
    val_groups = set()
    for cls in sorted(df["label"].unique()):
        cls_df = df[df["label"] == cls]
        target = int(round(val_fraction * len(cls_df)))
        groups = sorted(set(cls_df["group"]) - multi_label)
        sizes = cls_df.groupby("group").size()
        n_val = 0
        for gi in rng.permutation(len(groups)):
            if n_val >= target:
                break
            val_groups.add(groups[gi])
            n_val += int(sizes[groups[gi]])
    is_val = df["group"].isin(val_groups)
    train = df[~is_val].drop(columns="group").reset_index(drop=True)
    val = df[is_val].drop(columns="group").reset_index(drop=True)
    return train, val


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def prepare_dataset(cfg: dict) -> None:
    seed, exts = cfg["seed"], tuple(cfg["data"]["image_extensions"])
    extraction = extract_training_zips(cfg)
    extraction.to_csv(results_path(cfg, "extraction_log.csv"), index=False)

    classes = discover_classes(cfg)
    save_json({"class_names": classes, "class_to_index": {c: i for i, c in enumerate(classes)}},
              results_path(cfg, "class_mapping.json"))
    LOG.info("Classes (%d): %s", len(classes), classes)

    train_all = list_images(cfg, cfg["paths"]["extracted_train_dir"], classes, exts).assign(source_split="train")
    test = list_images(cfg, cfg["paths"]["test_dir"], classes, exts).assign(source_split="test")
    LOG.info("Inspecting %d training and %d test images ...", len(train_all), len(test))
    inv = inspect_images(cfg, pd.concat([train_all, test], ignore_index=True))
    inv.to_csv(results_path(cfg, "image_inventory.csv"), index=False)

    bad = inv[~inv["readable"]]
    bad.to_csv(results_path(cfg, "unreadable_images.csv"), index=False)
    if len(bad):
        LOG.warning("%d unreadable images excluded from the manifests: %s", len(bad), bad["filepath"].tolist())
    inv = inv[inv["readable"]]

    exact = find_exact_duplicates(inv)
    exact.to_csv(results_path(cfg, "duplicates_exact.csv"), index=False)
    near = find_near_duplicates(inv, max_distance=0)
    near.to_csv(results_path(cfg, "duplicates_near_phash.csv"), index=False)

    test = inv[inv["source_split"] == "test"].sort_values(["label_index", "filepath"]).reset_index(drop=True)
    train_pool = inv[inv["source_split"] == "train"]
    # The test folder is kept intact; training images that are copies of a test image are
    # left out of train/val instead, so the test set measures generalisation to unseen images.
    leaks = train_pool["md5"].isin(set(test["md5"])) | train_pool["phash"].isin(set(test["phash"]))
    train_pool[leaks].to_csv(results_path(cfg, "excluded_train_copies_of_test.csv"), index=False)
    LOG.info("Excluding %d training images that duplicate a test image", int(leaks.sum()))
    train_pool = train_pool[~leaks]
    train, val = stratified_split(train_pool, cfg["data"]["validation_fraction"], seed)

    cols = ["filepath", "label", "label_index", "md5", "phash"]
    for name, df in zip(SPLITS, (train, val, test)):
        df[cols].to_csv(results_path(cfg, "splits", f"{name}.csv"), index=False)

    stats = []
    for name, df in zip(SPLITS, (train, val, test)):
        for cls in classes:
            sub = df[df["label"] == cls]
            stats.append(dict(split=name, cls=cls, n_images=len(sub),
                              fraction_of_split=round(len(sub) / len(df), 4),
                              n_not_150x150=int(((sub.width != 150) | (sub.height != 150)).sum()),
                              min_width=int(sub.width.min()), max_width=int(sub.width.max()),
                              min_height=int(sub.height.min()), max_height=int(sub.height.max()),
                              modes=";".join(sorted(sub["mode"].unique())),
                              formats=";".join(sorted(sub["format"].unique()))))
    pd.DataFrame(stats).to_csv(results_path(cfg, "dataset_statistics.csv"), index=False)

    split_of = {fp: s for s, df in zip(SPLITS, (train, val, test)) for fp in df["filepath"]}
    split_of.update({fp: "excluded" for fp in inv["filepath"] if fp not in split_of})
    exact_by_split = exact.assign(split=exact["filepath"].map(split_of))
    # Duplicate groups/pairs whose copies end up in different final splits (excluded files ignored).
    kept = exact_by_split[exact_by_split["split"] != "excluded"]
    cross = kept.groupby("md5")["split"].nunique()
    near_split_pairs = [(split_of[a], split_of[b]) for a, b in zip(near["filepath_a"], near["filepath_b"])]
    summary = dict(
        n_classes=len(classes), classes=classes,
        n_train=len(train), n_val=len(val), n_test=len(test),
        n_unreadable=int(len(bad)),
        n_train_images_excluded_as_test_copies=int(leaks.sum()),
        exact_duplicate_groups=int(exact["md5"].nunique()),
        exact_duplicate_files=int(len(exact)),
        exact_duplicate_groups_spanning_final_splits=int((cross > 1).sum()),
        exact_duplicate_groups_with_conflicting_labels=int((exact.groupby("md5")["label"].nunique() > 1).sum()),
        near_duplicate_pairs_phash0=int(len(near)),
        near_duplicate_pairs_spanning_final_splits=int(sum(a != b and "excluded" not in (a, b)
                                                           for a, b in near_split_pairs)),
        near_duplicate_pairs_conflicting_labels=int((near["label_a"] != near["label_b"]).sum()),
        **content_overlap(train, val, "train", "val"),
        **content_overlap(train, test, "train", "test"),
        **content_overlap(val, test, "val", "test"),
        seed=seed, validation_fraction=cfg["data"]["validation_fraction"],
    )
    save_json(summary, results_path(cfg, "data_summary.json"))
    LOG.info("Summary: %s", summary)


def load_class_names(cfg: dict) -> list[str]:
    return load_json(results_path(cfg, "class_mapping.json"))["class_names"]


def load_manifest(cfg: dict, split: str) -> pd.DataFrame:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}")
    path = results_path(cfg, "splits", f"{split}.csv")
    if not path.exists():
        raise FileNotFoundError(f"{path.name} missing: run `python -m src.data --data-dir <DATA_DIR>` first")
    return pd.read_csv(path)


# --------------------------------------------------------------------------------------
# Image loading (resize once, cache as uint8) and tf.data pipelines
# --------------------------------------------------------------------------------------
def _cache_file(cfg: dict, split: str) -> Path:
    return cfg["paths"]["extracted_train_dir"].parent / "cache" / f"{split}_{cfg['data']['image_size']}.npz"


def load_split_images(cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return (images uint8 [N, 224, 224, 3], one-hot labels float32 [N, 7], manifest).

    Resizing: every image is decoded as 3-channel RGB and resized to 224 x 224 with bilinear
    interpolation (antialiasing on), then rounded to uint8. The 150 x 150 originals are
    therefore upsampled by a factor of ~1.49; the few non-square images are stretched rather
    than padded. The result is cached on disk (data_prepared/cache/) keyed by the manifest's file
    list; a missing or stale cache is rebuilt from DATA_DIR, extracting the training zips if needed.
    """
    import tensorflow as tf

    manifest = load_manifest(cfg, split)
    n_classes, size = cfg["model"]["num_classes"], cfg["data"]["image_size"]
    key = hashlib.md5("\n".join(manifest["filepath"] + "|" + manifest["md5"]).encode()).hexdigest()
    cache = _cache_file(cfg, split)
    if cache.exists():
        with np.load(cache) as npz:
            if str(npz["key"]) == key:
                images = npz["images"]
                return images, np.eye(n_classes, dtype="float32")[manifest["label_index"]], manifest
        LOG.info("Cache %s is stale; rebuilding", cache)

    def decode(path):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(tf.cast(img, tf.float32), (size, size), method="bilinear", antialias=True)
        return tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)

    paths = [image_path(cfg, p) for p in manifest["filepath"]]
    if not all(p.exists() for p in paths):
        extract_training_zips(cfg)  # a fresh checkout has no extracted copy yet; test images are read in place
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images of the {split} manifest not found, e.g. {missing[0]}")
    paths = [str(p) for p in paths]
    ds = tf.data.Dataset.from_tensor_slices(paths).map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(256)
    images = np.concatenate([b.numpy() for b in ds], axis=0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, images=images, key=key)
    LOG.info("Cached %s images %s -> data_prepared/cache/%s", split, images.shape, cache.name)
    return images, np.eye(n_classes, dtype="float32")[manifest["label_index"]], manifest


def build_augmentation(cfg: dict, seed: int | None = None):
    """The six required augmentations as one Keras Sequential, operating on single images in [0, 255]."""
    import keras
    from keras import layers

    a, size = cfg["augmentation"], cfg["data"]["image_size"]
    return keras.Sequential([
        # 1) random crop: enlarge slightly, then take a random 224 x 224 window
        layers.Resizing(a["crop_resize_to"], a["crop_resize_to"], interpolation="bilinear", name="crop_resize"),
        layers.RandomCrop(size, size, seed=seed, name="random_crop"),
        # 2) random flip
        layers.RandomFlip(a["flip_mode"], seed=seed, name="random_flip"),
        # 3) random rotation (factor is a fraction of a full turn)
        layers.RandomRotation(a["rotation_degrees"] / 360.0, fill_mode=a["fill_mode"], seed=seed, name="random_rotation"),
        # 4) random zoom in / out
        layers.RandomZoom((-a["zoom_factor"], a["zoom_factor"]), fill_mode=a["fill_mode"], seed=seed, name="random_zoom"),
        # 5) random translation
        layers.RandomTranslation(a["translation_factor"], a["translation_factor"], fill_mode=a["fill_mode"],
                                 seed=seed, name="random_translation"),
        # 6) random contrast (output clipped to [0, 255])
        layers.RandomContrast(a["contrast_factor"], value_range=(0, 255), seed=seed, name="random_contrast"),
    ], name="augmentation")


def make_dataset(images: np.ndarray, labels: np.ndarray, batch_size: int, training: bool,
                 augmenter=None, seed: int = 42):
    """tf.data pipeline yielding float32 images in [0, 255] and one-hot labels.

    training=True: shuffle every epoch and apply `augmenter` per image (so each image gets its
    own random crop offset etc.). training=False: fixed manifest order, no augmentation; this
    keeps predictions aligned with the manifest rows.
    """
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
        if augmenter is not None:
            # Deliberately sequential: the Keras layers keep their RNG state in a variable, and
            # parallel map calls read it concurrently, which gave neighbouring images identical
            # transforms (verified empirically). Sequential calls give each image its own draw.
            ds = ds.map(lambda x, y: (augmenter(tf.cast(x, tf.float32), training=True), y),
                        num_parallel_calls=None)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract, inspect and split the dataset.")
    parser.add_argument("--data-dir", default=None, help="original dataset folder (contains seg_train/, seg_test/)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--build-cache", action="store_true", help="also pre-compute resized image caches")
    args = parser.parse_args()
    cfg = load_config(args.config, data_dir=args.data_dir)
    prepare_dataset(cfg)
    if args.build_cache:
        for split in SPLITS:
            load_split_images(cfg, split)


if __name__ == "__main__":
    main()
