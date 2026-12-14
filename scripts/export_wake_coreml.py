"""Package the existing float wake CNN for native iPhone inference."""
import json
from pathlib import Path

import coremltools as ct
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder
import numpy as np
import tensorflow as tf

from kws_features import compute_log_mel, load_pcm16

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "ios/VoiceKrishi"
cfg = json.loads((ROOT / "models/model_config.json").read_text())["wake"]
assert cfg["labels"] == ["wake", "other"]
interpreter = tf.lite.Interpreter(model_path=str(ROOT / "models/wake_float.tflite"),
                                  experimental_preserve_all_tensors=True)
interpreter.allocate_tensors()
builder = NeuralNetworkBuilder(
    [("features", datatypes.Array(1, cfg["n_frames"], cfg["n_mels"]))],
    [("scores", datatypes.Array(2))],
)
previous = "features"
for index, op in enumerate(interpreter._get_ops_details()):
    kind = op["op_name"]
    if kind in ("DELEGATE", "SHAPE", "STRIDED_SLICE", "PACK"):
        continue
    name = f"layer{index}"
    inputs = op["inputs"]
    if kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        w = interpreter.get_tensor(inputs[1])
        bias = interpreter.get_tensor(inputs[2])
        depthwise = kind == "DEPTHWISE_CONV_2D"
        w = w.transpose(1, 2, 0, 3) if depthwise else w.transpose(1, 2, 3, 0)
        h, width, channels, outputs = w.shape
        builder.add_convolution(name, channels, outputs, h, width, 1, 1, "same",
                                outputs if depthwise else 1, w, bias, True,
                                input_name=previous, output_name=name)
        builder.add_activation(name + "relu", "RELU", name, name + "relu")
        name += "relu"
    elif kind == "MAX_POOL_2D":
        builder.add_pooling(name, 2, 2, 2, 2, "MAX", "VALID", previous, name)
    elif kind == "RESHAPE":
        builder.add_flatten(name, 1, previous, name)  # TFLite dense expects HWC order.
    elif kind == "FULLY_CONNECTED":
        w = interpreter.get_tensor(inputs[1])
        builder.add_inner_product(name, w, interpreter.get_tensor(inputs[2]),
                                  w.shape[1], w.shape[0], True, previous, name)
    elif kind == "SOFTMAX":
        name = "scores"
        builder.add_softmax(name, previous, name)
    else:
        raise ValueError(f"Unsupported wake model operator {kind}")
    previous = name

model = ct.models.MLModel(builder.spec, compute_units=ct.ComputeUnit.CPU_ONLY)
paths = sorted((ROOT / "data/prepared/volunteers").glob("*/*/*.wav"))
if not paths:
    raise RuntimeError("No volunteer fixtures available for model conversion validation")
maximum = 0.0
for path in paths:
    features = compute_log_mel(load_pcm16(path), cfg["target_samples"], cfg["hop_samples"])
    features = (features - cfg["mean"]) / cfg["std"]
    # The iPhone uses the same native int8 feature extractor as the ESP32.
    q = np.clip(np.rint(features / cfg["input_scale"]) + cfg["input_zero_point"], -128, 127)
    features = ((q - cfg["input_zero_point"]) * cfg["input_scale"]).astype(np.float32)
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], features[None, ..., None])
    interpreter.invoke()
    expected = interpreter.get_tensor(interpreter.get_output_details()[0]["index"]).ravel()
    actual = np.asarray(model.predict({"features": features[None]})["scores"]).ravel()
    maximum = max(maximum, float(np.max(np.abs(expected - actual))))
    np.testing.assert_allclose(actual, expected, atol=0.0005)
model.save(str(APP / "Wake.mlmodel"))
(APP / "WakeConfig.json").write_text(json.dumps(cfg, indent=2) + "\n")
print(f"Core ML wake matches TFLite float on {len(paths)} clips, max score difference {maximum:.6f}")
