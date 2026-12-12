# Transfer Learning for Seven-Class Scene Classification

DSCI 552 Final Project. The executed notebook,
[`notebook/Agudanmu_Fnu_Final_Project.ipynb`](notebook/Agudanmu_Fnu_Final_Project.ipynb), contains the code and all
outputs. This report summarizes the method and results by assignment question. Every number comes from a file in
`results/`.

Four frozen ImageNet networks were used as feature extractors, and one softmax layer was trained on each. ResNet101
reached the highest test accuracy (92.41%), but its advantage over ResNet50 (91.50%) was not statistically significant.
VGG16 was significantly worse than the other three models.

## (a) Problem Definition

The task is to classify photographs into seven scene categories: buildings, desert, forest, glacier, mountain, sea and
street. The four pretrained networks are ResNet50, ResNet101, EfficientNetB0 and VGG16. Each one stays frozen, and only
a new final layer is trained on its penultimate-layer features.

The assignment lists ResNet100, which is not a standard Keras architecture. ResNet101, the standard residual network
of that depth in `keras.applications`, is used instead. No instructor clarification on this point was found in the
course materials available for this project.

## (b) Data Exploration and Pre-processing

### (b-i) Data exploration and validation split

The dataset folder contains `seg_train/` with one zip file per class and `seg_test/` with one folder per class. The zip
files are extracted to `data_prepared/seg_train/`, so the original files are only read. All 19,434 images were decoded:
every one is a readable RGB JPEG (`results/image_inventory.csv`).

| Class | Training folder | Test folder | Share that is 150 x 150 | Distinct sizes |
|---|---:|---:|---:|---:|
| buildings | 2,191 | 437 | 99.96% | 2 |
| desert | 2,000 | 400 | 0% | 261 |
| forest | 2,271 | 474 | 99.67% | 8 |
| glacier | 2,404 | 553 | 99.29% | 17 |
| mountain | 2,512 | 525 | 99.37% | 17 |
| sea | 2,274 | 510 | 99.86% | 3 |
| street | 2,382 | 501 | 99.97% | 2 |
| total | 16,034 | 3,400 | | |

The classes are roughly balanced. Six classes are almost entirely 150 x 150 pixels. The desert class comes from a
different source: its sizes vary (median 275 x 183), and some images carry stock-photo watermarks. The number of
watermarked images was not counted.

**Duplicates.** Each image was hashed with MD5 (exact copies) and a 64-bit perceptual hash, pHash (re-encoded copies).

* 99 groups of byte-identical files (203 files). 13 of these groups have conflicting labels: glacier/mountain (7),
  buildings/street (5) and mountain/sea (1).
* 92 further pairs share the same pHash.
* 53 training images are copies of test images (41 desert, 6 forest, 2 mountain, 2 street, 1 buildings, 1 glacier).
  They are excluded from training and validation, so the test set stays exactly as provided
  (`results/excluded_train_copies_of_test.csv`).

Hash matching finds only exact copies and copies with the same pHash. Crops, heavy edits or different photos of the
same scene can still occur in two splits, so this check does not rule out every form of leakage.

**Validation split.** A random 20% of each class of the training folder forms the validation set (stratified, seed 42).
Copies with the same MD5 or pHash are kept in the same split, and groups with conflicting labels stay in the training
split. The file lists are saved in `results/splits/`.

| Split | buildings | desert | forest | glacier | mountain | sea | street | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 1,752 | 1,567 | 1,812 | 1,922 | 2,008 | 1,819 | 1,904 | 12,784 |
| Validation | 438 | 392 | 453 | 481 | 502 | 455 | 476 | 3,197 |
| Test | 437 | 400 | 474 | 553 | 525 | 510 | 501 | 3,400 |

The validation share is 20.0% for every class. After the split, no file, MD5 or pHash is shared by two splits
(`results/data_summary.json`). Classes are indexed in alphabetical order (`results/class_mapping.json`), and labels
are one-hot encoded for the categorical cross-entropy loss.

### (b-ii) Image preprocessing

Every image is decoded as RGB and resized to 224 x 224 x 3 with bilinear interpolation and antialiasing
(`src/data.py: load_split_images`). The non-square desert images are stretched rather than zero-padded. Padding would
add black borders to one class only, which the classifier could use as a shortcut. The resized images are cached as
uint8 arrays, so all models see the same pixels.

## (c) Transfer Learning

### (c-i) Frozen pretrained networks

Each network is loaded with its complete ImageNet classifier (`include_top=True`), and only the final `predictions`
layer is removed. The features are the output of the layer that fed `predictions`:

| Model | Penultimate layer | Feature size | Frozen parameters | Trainable parameters |
|---|---|---:|---:|---:|
| ResNet50 | `avg_pool` | 2,048 | 23,587,712 | 18,439 |
| ResNet101 | `avg_pool` | 2,048 | 42,658,176 | 18,439 |
| EfficientNetB0 | `top_dropout` (equal to `avg_pool` at inference) | 1,280 | 4,049,571 | 11,527 |
| VGG16 | `fc2` (pretrained fully connected layer) | 4,096 | 134,260,544 | 36,871 |

For VGG16 this keeps the pretrained `fc1` and `fc2` layers, which `include_top=False` would drop. All pretrained layers
are frozen. Frozen BatchNormalization layers use their stored statistics, and the internal dropout of EfficientNetB0
is switched off, so the extractor gives the same output in training and evaluation. ResNet and VGG16 inputs use the
"caffe" preprocessing (RGB to BGR, minus the ImageNet channel means). EfficientNetB0 takes raw pixels because its Keras
model contains its own normalization layers.

**Verification.** `src/verify_backbone.py` rebuilds each original network with fresh ImageNet weights and compares
every backbone tensor of the best and last checkpoints with it, element by element
(`results/backbone_verification.csv`).

| Model | Backbone tensors | BatchNorm moving-statistic tensors | Max difference, best / last checkpoint | Trainable backbone weights |
|---|---:|---:|---|---:|
| ResNet50 | 318 | 106 | 0 / 0 | 0 |
| ResNet101 | 624 | 208 | 0 / 0 | 0 |
| EfficientNetB0 | 312 | 98 | 0 / 0 | 0 |
| VGG16 | 30 | 0 (no BatchNorm) | 0 / 0 | 0 |

Every pretrained weight, including the BatchNorm moving means and variances, is unchanged after training. The check
also confirms that each saved feature layer is the layer that fed `predictions` in the original network, and that the
head weights differ between the two checkpoints. Only the new head was trained.

### (c-ii) Image augmentation

The six required transformations are applied to training images only (`src/data.py: build_augmentation`):

| Transformation | Setting |
|---|---|
| Random crop | resize to 240 x 240, then take a random 224 x 224 window |
| Random zoom | in or out by up to 15% |
| Random rotation | up to ±15° |
| Random flip | horizontal |
| Random contrast | factor in [0.8, 1.2] |
| Random translation | up to ±10% of the height and width |

Empty areas are filled by reflection, and each image gets its own random transformation. Validation images, test images
and evaluation passes over the training set use a pipeline without augmentation. The notebook checks that this
pipeline returns the images unchanged.

### (c-iii) Model architecture and optimization

The same head is used for every network (`src/models.py: build_model`):

```
frozen network -> penultimate features -> ReLU -> BatchNormalization -> Dropout(0.2) -> Dense(7, L2 = 1e-4) -> softmax
```

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 0.001 |
| Loss | categorical (multinomial) cross-entropy |
| Regularization | L2 1e-4 on the Dense weights, BatchNormalization, dropout 0.2, augmentation |
| Batch size | 5 |
| Epochs | at least 20, at most 50 |
| Seed | 42 |

The Dense layer is the only trained fully connected layer, as (c-i) requires. The trainable parameters are its weights
and the scale and offset of the new BatchNormalization layer, 0.03% to 0.28% of each model's parameters.

The assignment asks for "ReLU activation functions in the last layer and a softmax layer". With one trained layer, its
output must go through softmax, so the ReLU is applied to the penultimate features. This is an interpretation of the
wording. ResNet and VGG16 features are already non-negative, so the ReLU changes nothing for them. For EfficientNetB0 it
sets negative features to zero.

### (c-iv) Training and early stopping

* After every epoch, the validation classification error (1 − accuracy) is computed. The weights with the lowest
  validation error are saved as the best checkpoint; a tie goes to the lower validation loss.
* Training stops after 10 epochs without a new best, but never before epoch 20 and never after epoch 50.
* The error on the un-augmented training set is also recorded, because the Keras training error is measured on
  augmented images with dropout active.
* The test set is not used for training, early stopping or checkpoint selection.

| Model | Epochs trained | Best epoch | Validation error | Training error, un-augmented | Training error, augmented |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 36 | 26 | 7.07% | 7.05% | 14.19% |
| ResNet101 | 38 | 28 | 7.51% | 6.60% | 14.03% |
| EfficientNetB0 | 30 | 20 | 7.57% | 7.14% | 15.14% |
| VGG16 | 43 | 33 | 8.79% | 9.23% | 17.98% |

Errors are given at the best epoch. Every model trained for more than 20 epochs and stopped 10 epochs after its best
epoch. The best epoch recomputed from each history matches the saved training state. The reloaded best checkpoint
reproduces the logged validation accuracy.

![Training and validation error per epoch](results/figures/error_curves_all.png)

Validation error falls quickly in the first epochs and then levels off. From epoch 11 on, its standard deviation is
0.47 to 0.85 percentage points, so the choice of the best epoch is partly noise. VGG16 starts much worse (15.70%
validation error after epoch 1) and takes longest to settle. The augmented training error is higher than the validation
error because training uses augmentation and dropout and validation does not. The un-augmented training error stays
close to the validation error. The training and validation results therefore show no clear evidence of substantial
overfitting.

**Training time.** The laptop slept during parts of the EfficientNetB0 and VGG16 runs (lid closed). Sleep paused the
process but did not change the training. `src/timing.py` subtracts the sleep intervals from the macOS power log
(`logs/system_sleep_intervals.csv`).

| Model | Wall clock (min) | Asleep (min) | Sleep-adjusted (min) | Median per epoch, sleep-adjusted (s) |
|---|---:|---:|---:|---:|
| ResNet50 | 48.7 | 0.0 | 48.7 | 82 |
| ResNet101 | 76.3 | 0.1 | 76.3 | 118 |
| EfficientNetB0 | 503.5 | 466.2 | 37.3 | 74 |
| VGG16 | 373.6 | 299.6 | 73.9 | 100 |

The sleep-adjusted time is elapsed time while the computer was awake. It is not pure GPU time: it includes data
loading, augmentation and the extra pass over the training set after each epoch. After the correction, epochs that
overlapped a sleep interval take as long as the others (EfficientNetB0: median 74.3 s against 75.2 s). Two VGG16 epochs
(20 and 21) ran at the same time as evaluation jobs and took about 25% longer.

### (c-v) Evaluation and model comparison

The best checkpoint of each model was evaluated on the un-augmented training set, the validation set and the test set.
Precision, recall and F1 are macro-averaged over the seven classes. ROC-AUC is the macro average of the seven
one-vs-rest AUCs, computed from the predicted probabilities. The predictions for every image are saved, and the notebook
recomputes all metrics from them.

| Model | Split | Images | Precision | Recall | F1 | AUC | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet50 | Training | 12,784 | 0.9309 | 0.9322 | 0.9314 | 0.9946 | 0.9295 |
| ResNet50 | Validation | 3,197 | 0.9309 | 0.9324 | 0.9315 | 0.9936 | 0.9293 |
| ResNet50 | Test | 3,400 | 0.9170 | 0.9196 | 0.9181 | 0.9929 | 0.9150 |
| ResNet101 | Training | 12,784 | 0.9357 | 0.9363 | 0.9358 | 0.9950 | 0.9340 |
| ResNet101 | Validation | 3,197 | 0.9273 | 0.9274 | 0.9272 | 0.9939 | 0.9249 |
| ResNet101 | Test | 3,400 | **0.9270** | **0.9273** | **0.9266** | **0.9935** | **0.9241** |
| EfficientNetB0 | Training | 12,784 | 0.9308 | 0.9299 | 0.9302 | 0.9950 | 0.9286 |
| EfficientNetB0 | Validation | 3,197 | 0.9257 | 0.9261 | 0.9257 | 0.9928 | 0.9243 |
| EfficientNetB0 | Test | 3,400 | 0.9127 | 0.9128 | 0.9126 | 0.9918 | 0.9100 |
| VGG16 | Training | 12,784 | 0.9115 | 0.9083 | 0.9093 | 0.9910 | 0.9077 |
| VGG16 | Validation | 3,197 | 0.9160 | 0.9139 | 0.9145 | 0.9912 | 0.9121 |
| VGG16 | Test | 3,400 | 0.8949 | 0.8903 | 0.8917 | 0.9883 | 0.8906 |

Bold marks the highest test value of each metric. ResNet50 has the highest validation accuracy and validation F1.

**Generalization gaps** (accuracy, percentage points):

| Model | Training − validation | Validation − test | Training − test |
|---|---:|---:|---:|
| ResNet50 | +0.02 | +1.43 | +1.45 |
| ResNet101 | +0.91 | +0.08 | +0.99 |
| EfficientNetB0 | +0.43 | +1.43 | +1.86 |
| VGG16 | −0.44 | +2.15 | +1.71 |

Training and validation accuracy differ by less than one point. Test accuracy is 0.1 to 2.2 points below validation
accuracy. One likely reason is that the checkpoint was chosen on the validation set, which makes the validation score
optimistic. The test set may also differ slightly from the training folder. This experiment cannot separate the two
explanations.

**Statistical comparison.** All models are evaluated on the same 3,400 test images, so the comparison is paired. The
95% confidence intervals come from 2,000 paired bootstrap resamples. McNemar's exact test compares per-image correctness,
with a Holm correction for the six pairs (`results/test_pairwise_comparison.csv`).

| Model | Test accuracy (95% CI) | Test macro F1 (95% CI) |
|---|---|---|
| ResNet50 | 91.50% (90.53 to 92.47) | 0.9181 (0.9086 to 0.9271) |
| ResNet101 | 92.41% (91.50 to 93.29) | 0.9266 (0.9177 to 0.9347) |
| EfficientNetB0 | 91.00% (90.06 to 91.94) | 0.9126 (0.9034 to 0.9214) |
| VGG16 | 89.06% (88.03 to 90.12) | 0.8917 (0.8813 to 0.9018) |

| Pair (A − B) | Accuracy difference, pp (95% CI) | Only A correct / only B correct | McNemar p | Holm-adjusted p |
|---|---|---:|---:|---:|
| ResNet50 − ResNet101 | −0.91 (−1.77 to −0.09) | 87 / 118 | 0.036 | 0.072 |
| ResNet50 − EfficientNetB0 | +0.50 (−0.41 to +1.44) | 126 / 109 | 0.30 | 0.30 |
| ResNet50 − VGG16 | +2.44 (+1.44 to +3.41) | 183 / 100 | 9.2e-7 | 4.6e-6 |
| ResNet101 − EfficientNetB0 | +1.41 (+0.50 to +2.32) | 155 / 107 | 0.0036 | 0.011 |
| ResNet101 − VGG16 | +3.35 (+2.41 to +4.29) | 200 / 86 | 1.3e-11 | 7.6e-11 |
| EfficientNetB0 − VGG16 | +1.94 (+0.85 to +2.94) | 186 / 120 | 1.9e-4 | 7.7e-4 |

**Is there a model that clearly outperforms the others?** No.

* VGG16 is clearly the weakest. It has the lowest test score on every metric, and it is significantly worse than each
  other model after the Holm correction.
* ResNet101 has the highest test score on every metric. It is significantly better than EfficientNetB0 (adjusted
  p = 0.011). Its advantage over ResNet50 (+0.91 points) is not significant at the 0.05 level after the Holm correction
  (adjusted p = 0.072). The bootstrap interval for this difference just excludes zero, but it is not corrected for
  multiple comparisons.
* ResNet50 and EfficientNetB0 cannot be separated (adjusted p = 0.30).
* Macro ROC-AUC barely separates the models (0.9883 to 0.9935).

These tests describe only the uncertainty from the finite test set, for one trained instance of each model. They do not
show how the ranking would change with another seed or split.

**Error analysis.** Test F1 per class (`results/classification_reports/`):

| Model | buildings | desert | forest | glacier | mountain | sea | street |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet50 | 0.915 | 0.974 | 0.987 | 0.839 | 0.836 | 0.948 | 0.927 |
| ResNet101 | 0.917 | 0.971 | 0.988 | 0.853 | 0.868 | 0.961 | 0.926 |
| EfficientNetB0 | 0.916 | 0.930 | 0.995 | 0.837 | 0.845 | 0.942 | 0.922 |
| VGG16 | 0.883 | 0.877 | 0.996 | 0.844 | 0.805 | 0.933 | 0.904 |

![Test confusion matrices](results/figures/confusion_matrices_test.png)

Measured results:

* The four models make 1,225 test errors in total. Glacier ↔ mountain accounts for 538 of them (43.9%) and
  buildings ↔ street for 280 (22.9%). Next are glacier ↔ sea (7.0%), desert ↔ mountain (5.9%) and desert ↔ sea (5.2%).
* Glacier and mountain have the lowest F1 for every model, and forest the highest.
* 120 test images are misclassified by all four models; 610 by at least one.
* Desert recall is 0.985 and 0.980 for the two ResNets, 0.920 for EfficientNetB0 and 0.848 for VGG16. VGG16 predicts
  mountain for 34 desert images and sea for 17.

In a random sample of images that all four models get wrong (`results/figures/misclassified_examples_test.jpg`),
glacier images predicted as mountain mostly show green valleys and rock, and mountain images predicted as glacier are
dominated by snow and ice. Buildings images predicted as street show roads and vehicles.

Possible explanation (not tested): the most confused classes overlap in content, and the training data contains
identical images labelled both glacier and mountain (7 groups) or both buildings and street (5 groups). Some errors may
therefore come from ambiguous or noisy labels. The share of such errors was not measured.

## Limitations

1. One split and one seed per model. The variation between training runs is unknown, and validation and test already
   rank the top models differently.
2. The significance tests cover test-set sampling only, not training variation.
3. The backbones are frozen and all models share one training setup (batch size 5, learning rate 0.001). Fine-tuning or
   per-model tuning could change the ranking.
4. Validation scores are optimistic because they were used to select the checkpoint.
5. Some labels appear ambiguous or noisy, so the best achievable accuracy is unknown.
6. The desert images differ in source, size and style, and some carry watermarks. Whether the models use these cues was
   not tested.
7. Duplicate detection uses MD5 and identical pHash only.
8. Op-level determinism was not enforced on the GPU, so retraining may not give bit-identical weights. Evaluating the
   saved checkpoints is reproducible.

## Conclusion

Frozen ImageNet features with one trained softmax layer reach 89–92% test accuracy and macro ROC-AUC of about 0.99 on
this task. All pretrained weights stayed unchanged, and every model trained for more than 20 epochs with early stopping
on the validation set. No model clearly outperforms all others. VGG16 is clearly the weakest. ResNet101 has the best
test results in this run, but its lead over ResNet50 is not statistically significant after correction. Most errors are
confusions between overlapping classes, glacier/mountain and buildings/street.

## Appendix: Requirement Checklist

| Requirement | Where | Status |
|---|---|---|
| (a) Classifier for seven scenes | notebook (a); `src/` | Done |
| (b-i) Class folders read; 20% stratified validation split; one-hot labels | notebook (b-i); `results/splits/` | Done |
| (b-ii) Resize or zero-pad to one size | 224 x 224 x 3 resize; notebook (b-ii) | Done (resize) |
| (c-i) ResNet50, ResNet100, EfficientNetB0, VGG16 | ResNet101 used for ResNet100 | Done, with substitution |
| (c-i) Penultimate-layer features; frozen backbone; train only the last layer | notebook (c-i); backbone verification | Done |
| (c-ii) Crop, zoom, rotate, flip, contrast, translate training images | notebook (c-ii) | Done |
| (c-iii) ReLU, softmax, L2, batch normalization, dropout 0.2, Adam, cross-entropy, batch size 5 | notebook (c-iii) | Done (ReLU placement is an interpretation) |
| (c-iv) At least 20 epochs; early stopping on validation; keep lowest validation error; error curves | notebook (c-iv) | Done (30–43 epochs) |
| (c-v) Training, validation and test precision, recall, AUC and F1 | notebook (c-v); `results/metrics.csv` | Done (48 values) |
| (c-v) Does one model clearly outperform the others? | notebook (c-v) | Answered: no |

## AI Assistance

This project was completed with extensive help from an AI coding assistant (Claude Code, by Anthropic). Following my
instructions, the assistant wrote most of the code, ran the training, evaluation and checks, made the figures, and
drafted this report, the notebook text and the README. Every reported number was produced by running the code on the
dataset. The saved outputs and tests in this repository allow each number to be checked.
