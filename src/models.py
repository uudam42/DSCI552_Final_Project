"""Frozen ImageNet backbones (penultimate-layer features) with a small trainable classification head."""
from __future__ import annotations

import hashlib

import keras
import numpy as np
from keras import layers, ops

# "ResNet100" in the assignment has no Keras implementation; ResNet101 is the standard
# architecture of that depth (He et al., 2016) and is used instead.
ARCHITECTURES = {
    "ResNet50": dict(constructor=keras.applications.ResNet50, preprocessing="caffe"),
    "ResNet101": dict(constructor=keras.applications.ResNet101, preprocessing="caffe"),
    # Keras' EfficientNet contains its own Rescaling + Normalization layers and expects raw
    # [0, 255] pixels (its preprocess_input is a no-op), so no external preprocessing is added.
    "EfficientNetB0": dict(constructor=keras.applications.EfficientNetB0, preprocessing="none"),
    "VGG16": dict(constructor=keras.applications.VGG16, preprocessing="caffe"),
}
IMAGENET_BGR_MEAN = (103.939, 116.779, 123.68)


@keras.saving.register_keras_serializable(package="dsci552")
class CaffePreprocess(layers.Layer):
    """Same transform as keras.applications.{resnet,vgg16}.preprocess_input ("caffe" mode):
    RGB in [0, 255] -> BGR, minus the ImageNet channel means, no scaling.

    Implemented as a layer (instead of a Lambda) so checkpoints load without unsafe deserialisation.
    """

    def call(self, x):
        x = ops.flip(x, axis=-1)
        return x - ops.convert_to_tensor(IMAGENET_BGR_MEAN, dtype=x.dtype)


def backbone_name(arch: str) -> str:
    return f"{arch}_backbone"


def build_feature_extractor(arch: str, input_size: int = 224) -> tuple[keras.Model, str]:
    """Original ImageNet classifier truncated at its penultimate layer.

    The complete pretrained network (include_top=True) is loaded and its final 1000-way
    "predictions" layer removed; the output is whatever fed that layer:
      ResNet50/101: avg_pool (2048), EfficientNetB0: top_dropout(avg_pool) (1280),
      VGG16: fc2 (4096), so VGG16 keeps its pretrained fully connected layers fc1 and fc2.
    """
    spec = ARCHITECTURES[arch]
    full = spec["constructor"](weights="imagenet", include_top=True, input_shape=(input_size, input_size, 3))
    if full.layers[-1].name != "predictions":
        raise RuntimeError(f"Unexpected final layer {full.layers[-1].name!r} in {arch}")
    penultimate = full.layers[-2]
    extractor = keras.Model(full.inputs, penultimate.output, name=backbone_name(arch))
    extractor.trainable = False  # freeze every pretrained parameter
    # Make the frozen extractor behave exactly as at inference whatever `training` flag reaches it:
    # - frozen BatchNormalization always uses its moving statistics in Keras 3 (training and trainable);
    # - EfficientNet's dropout / stochastic-depth layers are given rate 0 (they are identity at
    #   inference anyway). ResNet and VGG16 contain no dropout layers.
    for layer in extractor.layers:
        if isinstance(layer, layers.Dropout):
            layer.rate = 0.0
    return extractor, penultimate.name


def build_model(arch: str, cfg: dict) -> keras.Model:
    """image [0,255] -> preprocessing -> frozen backbone -> ReLU -> BN -> Dropout -> Dense(7, L2) -> softmax."""
    size, n_classes = cfg["data"]["image_size"], cfg["model"]["num_classes"]
    extractor, _ = build_feature_extractor(arch, size)

    inputs = keras.Input((size, size, 3), name="image")
    x = CaffePreprocess(name="caffe_preprocess")(inputs) if ARCHITECTURES[arch]["preprocessing"] == "caffe" else inputs
    # No explicit `training=False` here: in Keras 3 an explicit value is written into the call
    # context shared by the whole call tree and would also switch the head's BatchNormalization
    # and Dropout to inference mode during fit (observed in the smoke test). The extractor is
    # made training-flag-independent in build_feature_extractor instead.
    x = extractor(x)
    x = layers.ReLU(name="head_relu")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(cfg["model"]["dropout"], name="head_dropout")(x)
    x = layers.Dense(n_classes, kernel_regularizer=keras.regularizers.L2(cfg["model"]["l2"]), name="head_dense")(x)
    outputs = layers.Softmax(name="head_softmax")(x)
    model = keras.Model(inputs, outputs, name=arch)
    compile_model(model, cfg)
    return model


def compile_model(model: keras.Model, cfg: dict) -> None:
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg["training"]["learning_rate"]),
                  loss=keras.losses.CategoricalCrossentropy(),  # multinomial cross-entropy on one-hot labels
                  metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")])


def _count(weights) -> int:
    return int(sum(np.prod(w.shape) for w in weights))


def parameter_summary(model: keras.Model, arch: str) -> dict:
    backbone = model.get_layer(backbone_name(arch))
    head_layers = [model.get_layer(n) for n in ("head_bn", "head_dense")]
    return dict(
        model=arch,
        feature_dim=int(backbone.output.shape[-1]),
        total_params=_count(model.weights),
        trainable_params=_count(model.trainable_weights),
        non_trainable_params=_count(model.non_trainable_weights),
        backbone_params=_count(backbone.weights),
        backbone_trainable_params=_count(backbone.trainable_weights),
        head_trainable_params=_count(w for l in head_layers for w in l.trainable_weights),
        head_non_trainable_params=_count(w for l in head_layers for w in l.non_trainable_weights),
    )


def weights_fingerprint(layer: keras.layers.Layer) -> str:
    """SHA-256 over every weight tensor (trainable and BN moving statistics) in a fixed order."""
    h = hashlib.sha256()
    for w in layer.weights:
        arr = np.ascontiguousarray(keras.ops.convert_to_numpy(w))
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def load_trained_model(path) -> keras.Model:
    return keras.models.load_model(path, custom_objects={"CaffePreprocess": CaffePreprocess})
