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

from compact import cnn6, compact, frame_logits, linear
from deployment import check_values, deploy, mixed_precision, sha256, write_layout
from detection import detections
from efficientnet import efficientnet
from frontend import frontend
from net2d import net2d


class Graph:
    def __init__(self, parameters, opset=17):
        self.opset = opset
        self.nodes = []
        self.initializers = []
        self.params = parameters
        self.used = set()

    def op(self, kind, *inputs, outputs=1, **attrs):
        # Starting at opset 18 all reductions take axes as an input tensor.
        if self.opset >= 18 and kind.startswith("Reduce") and "axes" in attrs:
            inputs = (*inputs, self.const(np.asarray(attrs.pop("axes"), np.int64)))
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


def _model(graph, info):
    return helper.make_model(
        graph, producer_name="waylon", producer_version=info["version"],
        opset_imports=[helper.make_opsetid("", info.get("opset", 17))], ir_version=9,
    )


def build(info):
    spec = info["model"]
    dims = info["shapes"]
    batch = "batch" if info["dynamic_batch"] else info["batch"]
    waveform = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [batch, info["samples"]])
    g = Graph(load_file("weights.safetensors"), info.get("opset", 17))
    x = frontend(g, "waveform", spec, info)
    arch = spec["architecture"]
    if arch == "efficientnet-v2-s":
        from efficientnet_v2 import efficientnet_v2
        spatial, embedding, raw = efficientnet_v2(g, x, spec)
    elif arch == "efficientnet-dual":
        from efficientnet_dual import efficientnet_dual
        spatial, embedding, raw = efficientnet_dual(g, x, spec)
    elif arch.startswith("efficientnet-"):
        spatial, embedding, raw = efficientnet(g, x, spec)
    elif arch in ("ast-tiny", "ast-base"):
        from transformer import ast
        spatial, embedding, raw = ast(g, x, spec)
    elif arch == "cnn6":
        spatial, embedding, raw = cnn6(g, x)
    elif arch == "mobilenet-v1":
        from mobilenet import mobilenet
        spatial = mobilenet(g, x)
        embedding = g.op("ReduceMean", spatial, axes=[2, 3], keepdims=0)
        raw = None
    elif arch in ("fmn04", "fmn10", "mn04", "mn10"):
        from fmn import fmn
        spatial, embedding, raw = fmn(g, x, spec)
    elif arch == "net2d":
        spatial, embedding, raw = net2d(g, x, spec)
    elif arch in ("yolo11n", "yolo11s"):
        from yolo11 import yolo11
        spatial, embedding, raw = yolo11(g, x, info)
    else:
        spatial, embedding, raw = compact(g, x, spec, info)
    outputs = []

    def expose(name, value, dtype=TensorProto.FLOAT):
        g.nodes.append(helper.make_node("Identity", [value], [name]))
        outputs.append(helper.make_tensor_value_info(name, dtype, [batch, *dims[name]]))

    if spec["task"] == "detect":
        expose("dense", raw)
        # Reuse the exact decoder nodes for a controlled test, including when
        # the supplied weights only predict background on the random waveform.
        first_node, first_param = len(g.nodes), len(g.initializers)
        for name, value in detections(g, "dense", spec, info).items():
            expose(name, value, TensorProto.INT64 if name == "class_id" else TensorProto.FLOAT)
        probe = helper.make_graph(
            g.nodes[first_node:], "decoder", outputs[:1], outputs[1:], g.initializers[first_param:]
        )
        onnx.save(_model(probe, info), "decoder.onnx")
    elif spec["task"] != "embeddings":
        if spec["task"] == "segment" and raw is None:
            raw = frame_logits(g, g.op("ReduceMean", spatial, axes=[2], keepdims=0))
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
    if info["precision"] == "fp16":
        mixed_precision(graph, g.params)
    model = _model(graph, info)
    helper.set_model_props(model, {
        "waylon.spec": json.dumps(spec, ensure_ascii=False),
        "waylon.precision": info["precision"],
        "waylon.profile": info["profile"],
    })
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, "model.onnx")


def export(info):
    build(info)
    if info.get("simplify"):
        # Basic optimizations preserve standard operators. Avoid provider-
        # specific fusions so a CPU export remains usable on other backends.
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = "portable.onnx"
        ort.InferenceSession("model.onnx", options, providers=["CPUExecutionProvider"])
        model = onnx.load("portable.onnx")
        if any(node.domain not in ("", "ai.onnx") for node in model.graph.node):
            raise ValueError("optimization introduced a provider-specific operator")
        onnx.checker.check_model(model, full_check=True)
        Path("portable.onnx").replace("model.onnx")


def _peak_fixture(info):
    """Separated peaks with subcell offsets, clipping and weaker neighbors."""
    spec = info["model"]
    count = len(spec["class_names"])
    onset = spec["architecture"] == "net2d"
    batch = 2 if info["dynamic_batch"] else info["batch"]
    channels, h, w = info["shapes"]["dense"]
    dense = np.zeros((batch, channels, h, w), np.float32)
    if spec["architecture"] in ("yolo11n", "yolo11s"):
        dense.fill(-100)
        for i, grid in enumerate(dense):
            # Interior and clipped boxes from all three scales. Each edge has
            # two plausible distances to distinguish expectation from argmax.
            for j, cell in enumerate((0, 547, 1024, 1172, 1280, 1316, 1343)):
                grid[64 + (i + j) % count, 0, cell] = 3.0 - j * 0.65
                for side in range(4):
                    k = side * 16 + (j + side) % 4
                    grid[k:k + 2, 0, cell] = [0.0, 0.4 + side * 0.3]
            if count > 1:
                grid[64 + (i + 1) % count, 0, 0] = 2.7
            # A higher scoring zero-area candidate must not survive clipping.
            grid[64, 0, 1] = 4.0
            grid[:64:16, 0, 1] = 0.0
        return dense
    dense[:, :count] = -100
    for i, grid in enumerate(dense):
        anchors = [(0, 0), (h // 2, w // 2), (h - 1, w - 1)]
        for j, (row, col) in enumerate(anchors):
            label = (i + j) % count
            grid[label, row, col] = 2.5 - j + 0.1 * (i % 3)
            if onset:
                # The background logit is zero. Include a second contributing
                # class so that max class probability would give a wrong score.
                if count > 1:
                    grid[(label + 1) % count, row, col] = -0.5
                grid[-2:, row, col] = [3.25 + i % 2, 5.5]
            else:
                grid[-4:, row, col] = [-0.8, 0.9, 0.7, 0.45]
        # A weaker peak, within the local suppression radius of the first.
        grid[i % count, 0, 1] = 1.0
        if onset:
            grid[-2:, 0, 1] = [1.0, 2.0]
            grid[0, h // 4, w // 4] = 3.0
            grid[-2:, h // 4, w // 4] = [-1.0, 2.0]
            if count > 1:
                # Both adjacent foreground scores round to one. Keep both
                # onsets and choose the first class when logits are equal.
                row, col = 3 * h // 4, w // 2
                grid[:2, row, col:col + 2] = [[20.0, 18.5], [20.0, 20.0]]
                grid[-2:, row, col:col + 2] = 2.0
        elif count > 1:
            # Compact detectors suppress independently for each class.
            grid[(i + 1) % count, 0, 1] = 0.15
    return dense


def _stage_detections(name, info, dense, outputs):
    """Send observed maps and positive slots to the native Rust decoder check."""
    scores = outputs["scores"]
    labels = info["model"]["class_names"]
    if np.any(scores < 0) or np.any(scores > 1.00001) or np.any(np.diff(scores, axis=1) > 0):
        raise ValueError(f"{name} detection scores must be probabilities in descending order")
    if np.any(outputs["class_id"] < 0) or np.any(outputs["class_id"] >= len(labels)):
        raise ValueError(f"{name} produced an out-of-range class ID")
    windows = []
    for i, row in enumerate(scores):
        events = []
        for j in np.flatnonzero(row > 0):
            label = int(outputs["class_id"][i, j])
            event = dict(class_id=label, class_name=labels[label], confidence=float(row[j]))
            for key in ["start_time", "end_time", "low_freq", "high_freq"]:
                event[key] = float(outputs[key][i, j])
            events.append(event)
        windows.append(events)
    dense.astype("<f4", copy=False).tofile(name + ".f32")
    Path(name + ".json").write_text(json.dumps(windows, allow_nan=False), encoding="utf-8")


def verify(info):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession("model.onnx", options, providers=["CPUExecutionProvider"])
    x = np.fromfile("waveform.f32", "<f4").reshape(info["batch"], info["samples"])
    errors = {}
    outputs = session.run(None, {"waveform": x})
    for output, actual in zip(session.get_outputs(), outputs):
        name = output.name
        dtype = np.int64 if name == "class_id" else np.float32
        if actual.dtype != dtype or not np.isfinite(actual).all() or list(actual.shape) != [len(x), *info["shapes"][name]]:
            raise ValueError(f"unexpected {name} type, shape or non-finite output")
        path = Path(name + ".f32")
        if not path.exists():
            continue
        expected = np.fromfile(path, "<f4").reshape(actual.shape)
        errors[name] = float(np.max(np.abs(actual - expected)))
        # Allow FFT accumulation differences in dB and small propagation errors.
        check_values(info, name, actual, expected)
    if info["model"]["task"] == "detect":
        observed = {o.name: y for o, y in zip(session.get_outputs(), outputs, strict=True)}
        _stage_detections("observed", info, observed["dense"], observed)
        decoder = ort.InferenceSession("decoder.onnx", options, providers=["CPUExecutionProvider"])
        fixture = _peak_fixture(info)
        checked = decoder.run(None, {"dense": fixture})
        observed = {o.name: y for o, y in zip(decoder.get_outputs(), checked, strict=True)}
        _stage_detections("probe", info, fixture, observed)
    if info["dynamic_batch"]:
        test = np.repeat(x[:1], 2 if len(x) == 1 else 1, axis=0)
        again = session.run(None, {"waveform": test})
        for output, actual, previous in zip(session.get_outputs(), again, outputs, strict=True):
            if actual.shape != (len(test), *previous.shape[1:]) or not np.isfinite(actual).all():
                raise ValueError(f"dynamic batch test failed for {output.name}")
            # Decoded coordinates are matched independently above. Peak order
            # can change for exact ties when an execution kernel changes.
            if output.name in ("spectrogram", "embedding", "spatial_embedding", "dense", "label", "scores"):
                expected = np.repeat(previous[:1], len(test), axis=0)
                np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=1e-3, err_msg=output.name)
    Path("errors.json").write_text(json.dumps(errors), encoding="utf-8")
    return {o.name: y for o, y in zip(session.get_outputs(), outputs, strict=True)}


if __name__ == "__main__":
    settings = json.loads(Path("export.json").read_text(encoding="utf-8"))
    export(settings)
    expected = verify(settings)
    layout = deploy(settings, expected)
    if settings.get("reproducible"):
        first = sha256("model.onnx")
        export(settings)
        if deploy(settings, expected) != layout or first != sha256("model.onnx"):
            raise ValueError("repeated export did not produce identical graph and weight bytes")
    write_layout(layout)
