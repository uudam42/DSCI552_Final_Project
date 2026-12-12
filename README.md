# DSCI 552 Final Project: Transfer Learning for Image Classification

Seven-class scene classification (buildings, desert, forest, glacier, mountain, sea, street) with four frozen
ImageNet networks: ResNet50, ResNet101, EfficientNetB0 and VGG16. Only a new softmax layer is trained on each
network's penultimate-layer features. Keras 3 on TensorFlow 2.18.

- **Main notebook (executed, all answers and outputs):**
  [`notebook/Agudanmu_Fnu_Final_Project.ipynb`](notebook/Agudanmu_Fnu_Final_Project.ipynb)
- **Report:** [`Final_Report.md`](Final_Report.md)

If GitHub does not display the notebook, open it on
[nbviewer](https://nbviewer.org/github/uudam42/DSCI552_Final_Project/blob/main/notebook/Agudanmu_Fnu_Final_Project.ipynb).

## Results

Test set, 3,400 images (best checkpoint of each model; macro-averaged precision, recall and F1; macro one-vs-rest AUC):

| Model | Accuracy | Precision | Recall | F1 | AUC | Epochs (best) |
|---|---:|---:|---:|---:|---:|---|
| ResNet50 | 0.9150 | 0.9170 | 0.9196 | 0.9181 | 0.9929 | 36 (26) |
| ResNet101 | 0.9241 | 0.9270 | 0.9273 | 0.9266 | 0.9935 | 38 (28) |
| EfficientNetB0 | 0.9100 | 0.9127 | 0.9128 | 0.9126 | 0.9918 | 30 (20) |
| VGG16 | 0.8906 | 0.8949 | 0.8903 | 0.8917 | 0.9883 | 43 (33) |

No model clearly outperforms all others. VGG16 is significantly worse than the other three. ResNet101 has the highest
test scores, but its advantage over ResNet50 is not significant after the Holm correction (adjusted McNemar
p = 0.072). Training and validation metrics are in the notebook and in `results/metrics.csv`.

ResNet101 is used for the assignment's "ResNet100", which is not a standard Keras architecture.

## Repository layout

```
notebook/Agudanmu_Fnu_Final_Project.ipynb   main submission: answers (a) to (c-v) with all outputs
Final_Report.md                             written report
src/                                        implementation (data, models, train, evaluate, verify_backbone, timing, visualize)
configs/experiment.yaml                     hyperparameters and paths
results/                                    saved results: splits, histories, predictions, metrics, statistical tests, figures
checkpoints/<model>/state.json              training state of each run (model weights are not included)
logs/                                       training logs and the sleep intervals used for the timing table
scripts/build_notebook.py                   writes the notebook cells (used to create the notebook)
tests/test_pipeline.py, pytest.ini          automated checks (pytest)
```

## Setup

Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`tensorflow-metal` is installed only on Apple-silicon Macs. For an NVIDIA GPU on Linux, install
`tensorflow[and-cuda]==2.18.1` as well. On first use, Keras downloads the ImageNet weights (about 820 MB) to
`~/.keras/models`.

## Dataset and `DATA_DIR`

The dataset is not included. The code expects the original folder structure, unchanged:

```
Data/
├── seg_train/   buildings.zip, desert.zip, forest.zip, glacier.zip, mountain.zip, sea.zip, street.zip
└── seg_test/    buildings/, desert/, forest/, glacier/, mountain/, sea/, street/
```

- **Notebook:** set `DATA_DIR` in the first code cell. The default, `Path("../Data")`, is relative to the `notebook/`
  folder, so it points to a `Data/` folder at the repository root. An absolute path also works.
- **Command line:** pass `--data-dir path/to/Data`, or set the `DATA_DIR` environment variable. Without either, the
  code uses `Data/` at the repository root (`configs/experiment.yaml`).

The dataset folder is only read. Generated files go to `data_prepared/` (extracted training images and a resized image
cache), `checkpoints/`, `results/` and `logs/`. Saved file lists identify each image by its path inside the dataset
folder, for example `seg_test/forest/20056.jpg`, so they do not depend on where `DATA_DIR` is.

## Three ways to use this repository

**1. View the results.** Open the notebook on GitHub or nbviewer. It is already executed. No installation is needed.

**2. Re-execute the notebook with the saved results.** Set `DATA_DIR`, then run all cells in Jupyter, or run this
command from the repository root:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook/Agudanmu_Fnu_Final_Project.ipynb
```

This reads the dataset, loads the saved results and checks them. It does not train. The first run also extracts the
zip files, caches the resized images and downloads the ImageNet weights. After that, a full run takes well under a
minute on the machine used here.

**3. Reproduce training and evaluation.** Run from the repository root:

```bash
python -m src.data --data-dir path/to/Data --build-cache         # extract, inspect, split, cache (under 1 min)
python -m src.train --model all --data-dir path/to/Data          # about 4 hours on an Apple M5 Max
python -m src.evaluate --model all --data-dir path/to/Data       # metrics and statistical tests
python -m src.verify_backbone                                    # frozen weights vs fresh ImageNet weights
python -m src.timing                                             # training-time tables from logs/
python -m src.visualize --data-dir path/to/Data                  # all figures
```

Training writes `checkpoints/<model>/best.keras` and `last.keras`. An interrupted run resumes from `last.keras` when the
same command is repeated; `--restart` starts a model again from scratch. In the notebook, the `RUN_*` flags in the
second code cell rerun the same stages. GPU training is not bit-for-bit deterministic, so retrained models can differ
slightly from the saved results.

A quick check of the training code (2 epochs on 42 images; outputs go to separate `_smoke` folders):

```bash
python -m src.train --model all --smoke --restart --data-dir path/to/Data
python -m src.evaluate --model all --smoke --data-dir path/to/Data
```

## Tests

```bash
DATA_DIR=path/to/Data pytest -q
```

Tests that read images are skipped if the dataset is not found. The test that reloads a trained model is skipped
because the model weights are not in the repository.

## Not included

- The dataset (Piazza note 214: the original dataset does not need to be submitted).
- `data_prepared/`: extracted images and caches, rebuilt from the dataset.
- Model weights (`checkpoints/*/*.keras`, about 3 GB), recreated by the training commands above.

## Implementation notes

- In Keras 3, calling the frozen backbone with `training=False` also switched the new head's BatchNormalization and
  Dropout to inference mode during training. The backbone is therefore called without this flag. Frozen
  BatchNormalization layers still use their stored statistics, and a unit test checks both behaviours.
- The augmentation map in `tf.data` runs sequentially. Parallel calls shared the Keras random state and gave
  neighbouring images identical transformations.
- The laptop slept during parts of two training runs. `src/timing.py` subtracts the sleep intervals from the macOS
  power log; the notebook reports both wall-clock and sleep-adjusted times.

## AI assistance

This project was completed with extensive help from an AI coding assistant (Claude Code, by Anthropic). Following my
instructions, the assistant wrote most of the code, ran the training, evaluation and checks, made the figures, and
drafted the report, the notebook text and this README. Every reported number was produced by running the code on the
dataset, and the saved outputs and tests allow each number to be checked.
