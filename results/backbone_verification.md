# Backbone verification

Saved checkpoints compared with a fresh copy of the ImageNet weights from `keras.applications`
(`python -m src.verify_backbone`). Every backbone tensor is compared element by element, including
BatchNorm moving means and variances.

| Model | Feature layer (dim) | Same layers as original minus `predictions` | Backbone tensors (values) | BN moving-stat tensors | best.keras identical (max abs diff) | last.keras identical (max abs diff) | Trainable backbone weights | Head changed best vs last (max abs diff) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| ResNet50 | `avg_pool` (2048) | yes | 318 (23,587,712) | 106 | yes (0) | yes (0) | 0 | yes (5.09) | PASS |
| ResNet101 | `avg_pool` (2048) | yes | 624 (42,658,176) | 208 | yes (0) | yes (0) | 0 | yes (3.3) | PASS |
| EfficientNetB0 | `top_dropout` (1280) | yes | 312 (4,049,571) | 98 | yes (0) | yes (0) | 0 | yes (0.416) | PASS |
| VGG16 | `fc2` (4096) | yes | 30 (134,260,544) | 0 | yes (0) | yes (0) | 0 | yes (10.8) | PASS |

The fingerprint recorded before the first training epoch equals the fingerprint of the fresh weights for 4 of 4 models. Per-tensor results: `results/backbone_verification_tensors.csv`.
