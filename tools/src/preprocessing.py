# src/preprocessing.py
# Same image steps as the CMM704 Q1 notebook: resize to 512 px, then
# Ben Graham lighting correction (4*img - 4*blur + 128) inside the model.
import io

import numpy as np
import tensorflow as tf
from PIL import Image

BLUR_SIZE, BLUR_SIGMA = 41, 13.3          # blur scaled for 512 px input

_ax = tf.range(-(BLUR_SIZE // 2), BLUR_SIZE // 2 + 1, dtype=tf.float32)
_w = tf.exp(-(_ax ** 2) / (2.0 * BLUR_SIGMA ** 2))
_w = _w / tf.reduce_sum(_w)
_blur_down = tf.tile(tf.reshape(_w, [BLUR_SIZE, 1, 1, 1]), [1, 1, 3, 1])
_blur_across = tf.tile(tf.reshape(_w, [1, BLUR_SIZE, 1, 1]), [1, 1, 3, 1])


def even_out_lighting(images):
    images = tf.cast(images, tf.float32)
    blur = tf.nn.depthwise_conv2d(images, _blur_down, [1, 1, 1, 1], "SAME")
    blur = tf.nn.depthwise_conv2d(blur, _blur_across, [1, 1, 1, 1], "SAME")
    return tf.clip_by_value(4.0 * images - 4.0 * blur + 128.0, 0.0, 255.0)


def tl_preprocess(images):
    return tf.keras.applications.efficientnet.preprocess_input(even_out_lighting(images))


def cnn_preprocess(images):
    return even_out_lighting(images) / 255.0


def load_image(image_bytes, image_size=512):
    """Raw file bytes (jpeg/png) -> float32 array of shape (size, size, 3), values 0-255."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    arr = tf.convert_to_tensor(np.asarray(img), dtype=tf.float32)
    arr = tf.image.resize(arr, [image_size, image_size])      # bilinear, as in the notebook
    return arr.numpy()
