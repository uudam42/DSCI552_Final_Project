"""Configuration loading and project paths."""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
# Folder names inside the original dataset directory (kept exactly as distributed).
TRAIN_FOLDER, TEST_FOLDER = "seg_train", "seg_test"


def load_config(path: str | Path | None = None, data_dir: str | Path | None = None) -> dict:
    """Load the YAML configuration and resolve its paths.

    `data_dir` is the original dataset folder: it contains seg_train/ (one zip file per class) and
    seg_test/ (one folder per class). It is taken from, in order: the `data_dir` argument, the
    DATA_DIR environment variable, and `paths.data_dir` in the YAML file. A relative argument or
    environment value is relative to the current directory; the YAML value is relative to the
    project root. Generated files (extracted images, caches, checkpoints, results, logs) are written
    under the project root, never into the dataset folder.
    """
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    paths = dict(cfg["paths"])
    yaml_data_dir = paths.pop("data_dir")
    data_dir = data_dir or os.environ.get("DATA_DIR")
    data_dir = Path(data_dir).expanduser().resolve() if data_dir else PROJECT_ROOT / yaml_data_dir
    cfg["paths"] = {k: PROJECT_ROOT / v for k, v in paths.items()}
    cfg["paths"].update(data_dir=data_dir, train_zip_dir=data_dir / TRAIN_FOLDER, test_dir=data_dir / TEST_FOLDER)
    return cfg


def check_data_dir(cfg: dict) -> None:
    """Fail early, with a clear message, if the dataset folder does not have the original structure."""
    zips = sorted(cfg["paths"]["train_zip_dir"].glob("*.zip"))
    test_dir = cfg["paths"]["test_dir"]
    if not zips or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset not found in DATA_DIR={cfg['paths']['data_dir']}. DATA_DIR must be the original dataset "
            f"folder, which contains {TRAIN_FOLDER}/<class>.zip and {TEST_FOLDER}/<class>/<image>.")


def image_id(cfg: dict, path: str | Path) -> str:
    """Portable identifier of an image, used in every manifest and prediction file.

    It is the image's location inside the original dataset folder: seg_test/<class>/<file> for test
    images and seg_train/<class>/<file> for the member <file> of seg_train/<class>.zip (training images
    are read from the extracted copy of the zip files). It does not depend on where DATA_DIR is.
    """
    path = Path(path)
    for base, folder in ((cfg["paths"]["extracted_train_dir"], TRAIN_FOLDER), (cfg["paths"]["test_dir"], TEST_FOLDER)):
        if path.is_relative_to(base):
            return (Path(folder) / path.relative_to(base)).as_posix()
    raise ValueError(f"{path} is neither an extracted training image nor a test image")


def image_path(cfg: dict, image_id: str) -> Path:
    """Inverse of `image_id`: the file to read for an image identifier on this machine."""
    folder, _, rest = image_id.partition("/")
    if folder == TRAIN_FOLDER:
        return cfg["paths"]["extracted_train_dir"] / rest
    if folder == TEST_FOLDER:
        return cfg["paths"]["test_dir"] / rest
    raise ValueError(f"Unexpected image identifier {image_id!r}")


def results_path(cfg: dict, *parts: str) -> Path:
    path = cfg["paths"]["results_dir"].joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def relative_to_root(path: str | Path) -> str:
    """A project file's path relative to the project root (for log messages)."""
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras

        keras.utils.set_random_seed(seed)  # seeds Python, NumPy and the backend (TensorFlow)
    except ImportError:
        pass


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str | Path):
    with open(path) as f:
        return json.load(f)


def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger
