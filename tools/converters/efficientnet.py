# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "safetensors>=0.5,<1"]
# ///
"""Convert a single-channel EfficientNet with an optional spatial prototype head.

Accepts PyTorch SafeTensors or a time-first ONNX graph with expanded batch
normalization. Inputs are read as data. No model code is imported or executed.
"""

import sys
import tempfile
from itertools import pairwise
from pathlib import Path

import numpy as np
from google.protobuf.message import DecodeError
from safetensors import SafetensorError, safe_open

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import weights

# Apache-2.0 SafeTensors conversion of the released weights by matijama.
# https://huggingface.co/matijama/perch-v2-pytorch
RELEASE = (
    "https://huggingface.co/matijama/perch-v2-pytorch/"
    "resolve/f1171a27d83ee4a4871289daf3a846e46d6961d6/"
)
ENCODER = "1c79a4af7cd9df9e4142d79d6cb2023ce723a71a5e462b00808ff8979e2c091e"
MODEL = "5037ec18e98df023dbe6c570816f669ed99e7d41c1320772d934aeaf9188e097"
LABELS = "880e19f39355a5e7d50f9c043311fc141f1b113c364cd3379114dd7c4f1151f2"


def pretrained(root, task):
    """Skip the prototype head and class table for an embedding-only import."""
    encoder = task == "embeddings"
    if encoder:
        name, digest, limit = "encoder.safetensors", ENCODER, 44_000_000
    else:
        name, digest, limit = "model.safetensors", MODEL, 408_000_000
    path = root / name
    with path.open("xb") as output:
        weights.download(RELEASE + name, digest, output, limit)
    labels = []
    if not encoder:
        labels = weights.parse_labels(
            weights.fetch(RELEASE + "labels.csv", LABELS, 600_000), ".csv"
        )
    return path, labels


class TorchWeights:
    """Unfolded normalization, time-first kernels, and [output, input] linears."""

    def __init__(self, path):
        self.store = safe_open(path, framework="numpy")
        self.get = self.store.get_tensor
        self.labels = []
        tensor_names = self.store.keys()
        self.has_head = "classifier.prototypes" in tensor_names
        self.stem = self.get("encoder.stem.conv.weight").shape[0]

    def conv(self, name, stride):
        path = "encoder." + ("head" if name == "top" else name)
        yield self.get(path + ".conv.weight")
        for suffix in weights.TORCH_NORM:
            yield self.get(path + ".bn." + suffix)

    def dense(self, name):
        path = "encoder." + name.replace(".reduce", ".se.reduce").replace(".excite", ".se.expand")
        return self.get(path + ".weight").T, self.get(path + ".bias")

    def head(self):
        raw = self.store.get_slice("classifier.prototypes")
        classes, channels, count = raw.get_shape()
        scale = self.get("classifier.prototype_weights")
        if scale.shape != (classes, count) or not np.isfinite(scale).all():
            raise ValueError("expected one finite weight per class and prototype")
        weight = np.empty((channels, classes, count), dtype=np.float32)
        # Fold normalization once. Chunks avoid another model-sized allocation.
        for start in range(0, classes, 256):
            end = min(start + 256, classes)
            p = raw[start:end].astype(np.float32, copy=False)
            unit = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-5)
            weight[:, start:end] = unit.transpose(1, 0, 2)
        return (
            weight.reshape(channels, classes * count),
            np.maximum(scale, 0),
            self.get("classifier.bias"),
        )


class OnnxWeights(weights.OnnxGraph):
    """Read the unquantized Conv/Transpose/Mul/Add and MatMul/Add layout."""

    def __init__(self, path):
        import onnx

        if path.suffix.lower() == ".bq":
            self.labels, data = weights.read_bq(path)
        else:
            self.labels, data = [], path.read_bytes()
        graph = onnx.load_model_from_string(data).graph
        if len(graph.input) != 1:
            raise ValueError("expected one input with a batch dimension")
        dims = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
        if dims[1:] not in ([160000], [500, 128], [1, 500, 128]):
            raise ValueError("expected 160000 samples or a time-first 500 x 128 grid")
        self.grid = [500, 128]
        super().__init__(graph)
        # Skip waveform framing and mel projection. The first 3x3 convolution
        # with one input channel marks the start of the actual encoder.
        start = next(
            (
                i
                for i, n in enumerate(self.nodes)
                if n.op_type == "Conv"
                and len(n.input) >= 2
                and n.input[1] in self.params
                and list(self.params[n.input[1]].dims)[1:] == [1, 3, 3]
            ),
            None,
        )
        if start is None:
            raise ValueError("no single-channel 3x3 stem")
        self.stem = self.params[self.nodes[start].input[1]].dims[0]
        self.layers = iter(
            i for i in range(start, len(self.nodes)) if self.nodes[i].op_type in ("Conv", "MatMul")
        )
        self.has_head = any(n.op_type == "ReduceMax" for n in self.nodes[start:])

    def layer(self, *ops):
        i = next(self.layers, None)
        if i is None or [n.op_type for n in self.nodes[i : i + len(ops)]] != list(ops):
            raise ValueError(f"unsupported ONNX graph at node {i}, expected {ops}")
        chain = self.nodes[i : i + len(ops)]
        if any(a.output[0] not in b.input for a, b in pairwise(chain)):
            raise ValueError(f"disconnected ONNX nodes at {i}")
        return chain

    def constant(self, node):
        keys = [key for key in node.input if key in self.params]
        if len(keys) != 1:
            raise ValueError(f"expected one constant input to {node.name}")
        return self.array(keys[0])

    def conv(self, name, stride):
        conv, axis, mul, add = self.layer("Conv", "Transpose", "Mul", "Add")
        kernel = self.array(conv.input[1])
        depthwise = name.endswith("depthwise")
        groups = kernel.shape[0] if depthwise else 1
        k = kernel.shape[-1]
        if depthwise:
            # SAME_UPPER puts any odd padding sample at the end of the axis.
            grid = [(n + stride - 1) // stride for n in self.grid]
            total = [(m - 1) * stride + k - n for n, m in zip(self.grid, grid, strict=True)]
            pads = [p // 2 for p in total] + [(p + 1) // 2 for p in total]
        else:
            grid = [(n - k) // stride + 1 for n in self.grid]
            pads = [0] * 4
        options = weights.check_conv(conv, name, pads, stride, groups)
        if options.get("auto_pad", b"NOTSET") != b"NOTSET" or weights.attrs(axis).get("perm") != [
            0,
            2,
            3,
            1,
        ]:
            raise ValueError(f"incompatible convolution at {name}")
        self.grid = grid
        if len(conv.input) != 3:
            raise ValueError(f"expected folded mean at {name}")
        # The graph computes (conv(x) + bias) * gain + offset. Reconstruct
        # inference-equivalent BN statistics with sqrt(variance + epsilon) = 1.
        bias = self.array(conv.input[2])
        return (
            kernel,
            self.constant(mul),
            self.constant(add),
            -bias,
            np.full_like(bias, 1 - 1e-5),
        )

    def dense(self, name):
        matmul, add = self.layer("MatMul", "Add")
        return self.constant(matmul), self.constant(add).ravel()

    def head(self):
        mm, reshape, peaks, mul, mix, add = self.layer(
            "MatMul", "Reshape", "ReduceMax", "Mul", "ReduceSum", "Add"
        )
        mixture = self.constant(mul).squeeze(0)
        if (
            self.constant(reshape).tolist() != [-1, *self.grid, *mixture.shape]
            or self.constant(peaks).tolist() != [1, 2]
            or self.constant(mix).tolist() != [2]
        ):
            raise ValueError("expected spatial prototype maxima and per-class mixtures")
        return (
            self.constant(mm),
            mixture,
            self.constant(add).ravel(),
        )


def convert(reader, task, labels, scale, bias):
    """Both source layouts use [time, frequency]. Waylon stores [frequency, time]."""
    layouts = {
        32: (
            "efficientnet-b0",
            1280,
            [16, 24, 40, 80, 112, 192, 320],
            [1, 2, 2, 3, 3, 4, 1],
        ),
        40: (
            "efficientnet-b3",
            1536,
            [24, 32, 48, 96, 136, 232, 384],
            [2, 3, 3, 5, 5, 6, 2],
        ),
    }
    if reader.stem not in layouts:
        raise ValueError(f"unsupported stem width {reader.stem}")
    architecture, channels, widths, repeats = layouts[reader.stem]
    root = "encoder.efficientnet."
    out = {}

    def put(name, value, *shape):
        out[name] = weights.checked_tensor(name, np.asarray(value, dtype=np.float32), shape)

    def conv(name, cin, cout, k=1, stride=1):
        weight, *stats = reader.conv(name, stride)
        put(root + name + ".conv.weight", weight.swapaxes(2, 3), cout, cin, k, k)
        for suffix, value in zip(weights.NORM_FIELDS, stats, strict=True):
            put(root + name + ".bn." + suffix, value.ravel(), cout)

    def dense(name, cin, cout):
        weight, offset = reader.dense(name)
        put(root + name + ".weight", weight, cin, cout)
        put(root + name + ".bias", offset, cout)

    width = reader.stem
    conv("stem", 1, width, 3, 2)
    index = 0
    for stage, count in enumerate(repeats):
        for repeat in range(count):
            path = f"blocks.{index}."
            stride = 2 if not repeat and stage in (1, 2, 3, 5) else 1
            expanded = width * (6 if stage else 1)
            if stage:
                conv(path + "expand", width, expanded)
            conv(path + "depthwise", 1, expanded, [3, 3, 5, 3, 5, 5, 3][stage], stride)
            dense(path + "reduce", expanded, width // 4)
            dense(path + "excite", width // 4, expanded)
            width = widths[stage]
            conv(path + "project", expanded, width)
            index += 1
    conv("top", width, channels)

    spec = {"architecture": architecture, "task": task, "class_names": []}
    if isinstance(reader, OnnxWeights):
        spec["folded_batch_norm"] = True
    if task != "embeddings":
        if not reader.has_head:
            raise ValueError("the checkpoint contains no supported prototype head")
        if not labels:
            raise ValueError("pass --labels with the ordered class names")
        weight, mixture, intercept = reader.head()
        classes, count = mixture.shape
        if classes != len(labels) or not count:
            raise ValueError("label count must match the prototype head")
        put("prototypes.weight", weight, channels, classes * count)
        put("prototypes.scale", mixture * scale, classes, count)
        put("prototypes.bias", intercept * scale + bias, classes)
        spec.update(class_names=labels, prototypes=count)
    return out, spec


def main():
    parser = weights.ImportParser(
        __doc__,
        "local .safetensors, .onnx or .bq file",
        pretrained="fetch the pinned B3 checkpoint",
    )
    parser.add_argument("--task", choices=("classify", "tag", "embeddings"))
    parser.add_argument(
        "--logit-scale",
        type=float,
        default=1.0,
        help="multiply class logits before activation",
    )
    parser.add_argument("--logit-bias", type=float, default=0.0, help="add after scaling logits")
    args, labels = parser.parse_import()
    if not 0 < args.logit_scale < float("inf") or not np.isfinite(args.logit_bias):
        parser.error("logit scale must be finite and positive and bias must be finite")
    if args.pretrained:
        with tempfile.TemporaryDirectory() as staging:
            source, labels = pretrained(Path(staging), args.task)
            write(args, source, labels)
    else:
        write(args, args.source, labels)


def write(args, source, labels):
    readers = {".safetensors": TorchWeights, ".bq": OnnxWeights, ".onnx": OnnxWeights}
    kind = source.suffix.lower()
    if kind not in readers:
        raise ValueError("expected a .safetensors, .bq, or .onnx file")
    reader = readers[kind](source)
    task = args.task or ("classify" if reader.has_head else "embeddings")
    if task == "embeddings" and (args.logit_scale != 1 or args.logit_bias != 0):
        raise ValueError("logit calibration needs a classification or tagging head")
    state, spec = convert(reader, task, labels or reader.labels, args.logit_scale, args.logit_bias)
    weights.save_import(args.output, state, spec)


if __name__ == "__main__":
    weights.run(main, "EfficientNet", SafetensorError, DecodeError)
