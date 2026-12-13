"""Convert the trained EfficientNet-B0 weights to one ONNX file that the web page can run.

The ONNX graph contains: 4 rotations of the photo -> lighting correction -> EfficientNet-B0 -> average score.
Input is one 512 x 512 x 3 image (float32, values 0-255). Output is one decimal severity score.

Usage (needs tensorflow, tf2onnx, onnx):
    python tools/convert_to_onnx.py model1_efficientnet.weights.h5 docs/model/model.onnx
"""
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tensorflow as tf
import tf2onnx
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from src.models import load_trained_model

weights_path, output_path = sys.argv[1], sys.argv[2]
model = load_trained_model("efficientnet_b0", weights_path, 512)


@tf.function(input_signature=[tf.TensorSpec([512, 512, 3], tf.float32, name="image")])
def grade_fn(image):
    views = tf.stack([tf.image.rot90(image, k) for k in range(4)])   # test-time averaging over 4 rotations
    scores = model(views, training=False)
    return tf.reshape(tf.reduce_mean(scores), [1])


# Freeze the constants (blur filters, normalisation values) into the graph so "image" is the only input
frozen = convert_variables_to_constants_v2(grade_fn.get_concrete_function())
tf2onnx.convert.from_graph_def(
    frozen.graph.as_graph_def(),
    input_names=[frozen.inputs[0].name],
    output_names=[frozen.outputs[0].name],
    opset=17,
    output_path=output_path,
)
print("saved", output_path, round(os.path.getsize(output_path) / 1e6, 1), "MB")
