# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "onnxruntime>=1.20,<2", "safetensors>=0.5,<1"]
# ///
"""Translate a local Waylon tensor snapshot into a verified, standalone audio graph."""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load_file

from compact import cnn6, compact, linear
from detection import detections
from efficientnet import efficientnet
from frontend import frontend
from net2d import net2d


class Graph:
    def __init__(self, parameters):
        self.nodes = []
        self.initializers = []
        self.params = parameters
        self.used = set()

    def op(self, kind, *inputs, outputs=1, **attrs):
        names = [f"v{len(self.nodes)}_{i}" for i in range(outputs)]
        self.nodes.append(helper.make_node(kind, inputs, names, **attrs))
        return names if outputs > 1 else names[0]

    def const(self, data):
        name = f"c{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(data, name))
        return name

    def param(self, name):
        if name not in self.used:
            self.initializers.append(numpy_helper.from_array(self.params[name], name))
            self.used.add(name)
        return name

    def shape(self, name):
        return self.params[name].shape


def build(info):
    spec = info["model"]
    dims = info["shapes"]
    batch = "batch" if info["dynamic_batch"] else info["batch"]
    waveform = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [batch, info["samples"]])
    g = Graph(load_file("weights.safetensors"))
    x = frontend(g, "waveform", spec, info)
    arch = spec["architecture"]
    if arch.startswith("efficientnet-"):
        spatial, embedding, raw = efficientnet(g, x, spec)
    elif arch == "cnn6":
        spatial, embedding, raw = cnn6(g, x)
    elif arch == "net2d":
        spatial, embedding, raw = net2d(g, x, spec)
    else:
        spatial, embedding, raw = compact(g, x, spec, info)
    outputs = []

    def expose(name, value, dtype=TensorProto.FLOAT):
        g.nodes.append(helper.make_node("Identity", [value], [name]))
        outputs.append(helper.make_tensor_value_info(name, dtype, [batch, *dims[name]]))

    if spec["task"] == "detect":
        expose("dense", raw)
        for name, value in detections(g, raw, spec, info).items():
            expose(name, value, TensorProto.INT64 if name == "class_id" else TensorProto.FLOAT)
    elif spec["task"] != "embeddings":
        logits = raw if raw is not None else linear(g, embedding, "classifier")
        expose("label", logits)
        if spec["task"] == "classify":
            expose("scores", g.op("Softmax", logits, axis=1))
        else:
            expose("scores", g.op("Sigmoid", logits))
    expose("embedding", embedding)
    expose("spatial_embedding", spatial)
    expose("spectrogram", x)
    extra = set(g.params) - g.used
    if extra:
        raise ValueError(f"unmapped weights: {sorted(extra)[:10]}")
    graph = helper.make_graph(g.nodes, "Waylon", [waveform], outputs, g.initializers)
    model = helper.make_model(
        graph, producer_name="waylon", producer_version=info["version"],
        opset_imports=[helper.make_opsetid("", 17)], ir_version=9,
    )
    helper.set_model_props(model, {"waylon.spec": json.dumps(spec, ensure_ascii=False)})
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, "model.onnx")


def verify(info):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession("model.onnx", options, providers=["CPUExecutionProvider"])
    x = np.fromfile("waveform.f32", "<f4").reshape(info["batch"], info["samples"])
    errors = {}
    outputs = session.run(None, {"waveform": x})
    for output, actual in zip(session.get_outputs(), outputs):
        name = output.name
        if not np.isfinite(actual).all() or list(actual.shape) != [len(x), *info["shapes"][name]]:
            raise ValueError(f"unexpected {name} shape or non-finite output")
        path = Path(name + ".f32")
        if not path.exists():
            continue
        expected = np.fromfile(path, "<f4").reshape(actual.shape)
        errors[name] = float(np.max(np.abs(actual - expected)))
        # Allow FFT accumulation differences in dB and small propagation errors.
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=1e-3, err_msg=name)
    if info["dynamic_batch"]:
        test = np.repeat(x[:1], 2 if len(x) == 1 else 1, axis=0)
        again = session.run(["embedding"], {"waveform": test})[0]
        if len(again) != len(test):
            raise ValueError("dynamic batch test failed")
    Path("errors.json").write_text(json.dumps(errors), encoding="utf-8")


if __name__ == "__main__":
    settings = json.loads(Path("export.json").read_text(encoding="utf-8"))
    build(settings)
    verify(settings)
