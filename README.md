# DSCI 552 Final Project: Transfer Learning for Image Classification

**Student:** Danmu Agudanmu

The executed notebook contains all answers, code and outputs:
[`notebook/Agudanmu_Fnu_Final_Project.ipynb`](notebook/Agudanmu_Fnu_Final_Project.ipynb).
If GitHub does not display it, open it on
[nbviewer](https://nbviewer.org/github/uudam42/DSCI552_Final_Project/blob/main/notebook/Agudanmu_Fnu_Final_Project.ipynb).

## Setup

The notebook needs **Python 3.12**: TensorFlow 2.18 has no packages for Python 3.13 or later. From the repository
folder:

```bash
python3.12 -m venv .venv                # or: conda create -n dsci552 python=3.12 && conda activate dsci552
source .venv/bin/activate               # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebook/Agudanmu_Fnu_Final_Project.ipynb
```

In VS Code or another editor, select this Python 3.12 environment as the notebook kernel. `tensorflow-metal` is
installed only on Apple-silicon Macs. On first use, Keras downloads the ImageNet weights (about 820 MB).

## Dataset and `DATA_DIR`

The dataset is not included. The notebook expects the original folder structure:

```
Data/
├── seg_train/   buildings.zip, desert.zip, forest.zip, glacier.zip, mountain.zip, sea.zip, street.zip
└── seg_test/    buildings/, desert/, forest/, glacier/, mountain/, sea/, street/
```

Set `DATA_DIR` in the first code cell of the notebook. This is the only path to change. The default,
`Path("../Data")`, is relative to the `notebook/` folder and points to `Data/` at the repository root. The dataset
folder is only read; files generated during training go to `cache/` and `checkpoints/`.

## Running the notebook

Open the notebook in Jupyter and run all cells, or run from the repository root:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook/Agudanmu_Fnu_Final_Project.ipynb
```

By default the notebook does not retrain. It reads the dataset, rebuilds the validation split, and computes every
table and figure from the saved results in `results/`. This takes about a minute once the ImageNet weights are
downloaded.

## Reproducing training and evaluation

Set `RUN_TRAINING = True` and `RUN_EVALUATION = True` in the second code cell and run all cells. This trains the four
models from the original dataset (about 4 hours on an Apple M5 Max), saves them in `checkpoints/`, and writes new
histories, predictions and metrics to `results/`. GPU training is not bit-for-bit deterministic, so the new results can
differ slightly from the saved ones. `RUN_BACKBONE_CHECK = True` compares the trained backbones with fresh ImageNet
weights.

## Saved results

- `results/splits/`: the training, validation and test file lists used for all models
- `results/histories/`: training and validation error and loss per epoch
- `results/predictions/`: predicted class probabilities for every image, model and split
- `results/metrics.csv`: precision, recall, F1, AUC and accuracy for every model and split
- `results/backbone_check.csv`: comparison of the trained backbones with the ImageNet weights
