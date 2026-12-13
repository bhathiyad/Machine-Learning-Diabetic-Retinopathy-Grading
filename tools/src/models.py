# src/models.py
# Rebuilds the two CMM704 Q1 architectures so the saved Kaggle weights can be loaded.
import tensorflow as tf

from src.preprocessing import tl_preprocess, cnn_preprocess


def build_efficientnet_b0(image_size=512):
    # weights=None: the saved file already holds every weight (ImageNet start + fine-tuning)
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights=None, pooling="avg")
    return tf.keras.Sequential([
        tf.keras.Input((image_size, image_size, 3)),
        tf.keras.layers.Lambda(tl_preprocess),
        base,
        tf.keras.layers.Dense(1, dtype="float32"),
    ], name="efficientnet_b0_dr")


def _conv_stage(x, filters):
    shortcut = x
    x = tf.keras.layers.Conv2D(filters, 3, 1, "same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Conv2D(filters, 3, 1, "same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    if shortcut.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv2D(filters, 1, 1, "same", use_bias=False)(shortcut)
        shortcut = tf.keras.layers.BatchNormalization()(shortcut)
    x = tf.keras.layers.Add()([x, shortcut])
    x = tf.keras.layers.ReLU()(x)
    return tf.keras.layers.MaxPool2D(2, 2)(x)


def build_custom_cnn(image_size=512, filters=(32, 64, 128, 256, 512), dropout=0.4):
    inp = tf.keras.Input((image_size, image_size, 3))
    x = tf.keras.layers.Lambda(cnn_preprocess)(inp)
    for f in filters:
        x = _conv_stage(x, f)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(1, dtype="float32")(x)
    return tf.keras.Model(inp, out, name="custom_cnn_dr")


def get_model(architecture, image_size=512):
    if architecture == "efficientnet_b0":
        return build_efficientnet_b0(image_size)
    if architecture == "custom_cnn":
        return build_custom_cnn(image_size)
    raise ValueError(f"Unknown architecture: {architecture}")


def load_trained_model(architecture, weights_path, image_size=512):
    model = get_model(architecture, image_size)
    model.load_weights(str(weights_path))
    return model
