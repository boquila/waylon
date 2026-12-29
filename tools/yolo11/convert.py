# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "safetensors>=0.5,<1"]
# ///
"""Import a fused Ultralytics YOLO11n/s ONNX detector for spectrograms."""

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weights import (
    add_label_options,
    checked_labels,
    fetch,
    local_labels,
    save_import,
    verify,
)

# BirdBox v2.2.2, AGPL-3.0. Only fetched on explicit request.
URL = "https://github.com/birdnet-team/BirdBox/releases/download/v2.2.2/Just-Bird_fp16.onnx"
SHA256 = "6d2e614b7d0eb8069c3108033a4c8876018e8d7085e1034d6e49a39f15401a97"


def names(text):
    """Ultralytics stores a Python literal keyed by zero-based class ID."""
    if not text:
        raise ValueError("no class names in ONNX metadata, pass --labels")
    labels = ast.literal_eval(text)
    if isinstance(labels, dict):
        order = list(range(len(labels)))
        if all(isinstance(k, str) for k in labels):
            order = [str(i) for i in order]
        elif any(type(k) is not int for k in labels):
            raise ValueError("expected integer class IDs")
        if set(labels) != set(order):
            raise ValueError("expected contiguous zero-based class IDs")
        labels = [labels[i] for i in order]
    return checked_labels(labels)


def attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def key(node):
    """Use the source parameter path or the legacy torch.onnx node scope."""
    weight = node.input[1]
    if weight.startswith("model.") and weight.endswith(".weight"):
        return weight[6:-7]
    parts = node.name.strip("/").split("/")[:-1]
    path = [
        p
        for i, p in enumerate(parts)
        if i + 1 == len(parts) or not parts[i + 1].startswith(p + ".")
    ]
    return ".".join(path).removeprefix("model.")


class Graph:
    """Walk the actual connections. Exported heads interleave with the neck."""

    def __init__(self, graph, classes):
        if len(graph.input) != 1 or len(graph.output) != 1:
            raise ValueError("expected a single RGB input and one detection output")
        image = graph.input[0].type.tensor_type
        if image.elem_type not in (TensorProto.FLOAT, TensorProto.FLOAT16):
            raise ValueError("expected FP32 or FP16 input")
        dims = [d.dim_value for d in image.shape.dim]
        if len(dims) != 4 or dims[1] != 3 or any(n % 32 for n in dims[2:]):
            raise ValueError("expected an RGB YOLO11 graph with stride-32 input")
        output = [d.dim_value for d in graph.output[0].type.tensor_type.shape.dim]
        anchors = sum((dims[2] // s) * (dims[3] // s) for s in (8, 16, 32))
        if (
            len(output) != 3
            or output[1] not in (0, classes + 4)
            or (anchors and output[2] not in (0, anchors))
        ):
            raise ValueError(
                "expected output [batch, 4 + classes, anchors]. Check --labels"
            )
        self.params = {t.name: t for t in graph.initializer}
        if len(self.params) != len(graph.initializer):
            raise ValueError("duplicate ONNX initializer")
        self.convs = {}
        self.nodes = graph.node
        self.state = {}
        for node in self.nodes:
            if node.domain not in ("", "ai.onnx"):
                raise ValueError("expected standard ONNX operators")
            if node.op_type in ("TopK", "NonMaxSuppression"):
                raise ValueError("export the detector without NMS")
            if node.op_type == "Constant" and "value" in (a := attrs(node)):
                self.params[node.output[0]] = a["value"]
            if node.op_type == "Conv":
                name = key(node)
                if name in self.convs:
                    raise ValueError(f"duplicate convolution {name}")
                self.convs[name] = node
        if any(
            t.external_data or t.data_location == TensorProto.EXTERNAL
            for t in self.params.values()
        ):
            raise ValueError("expected inline ONNX tensors")
        self.image = graph.input[0].name
        for node in self.nodes:
            if node.op_type == "Cast" and node.input[0] == self.image:
                self.image = node.output[0]

    def op(self, kind, *inputs):
        matches = [
            n
            for n in self.nodes
            if n.op_type == kind
            and (
                tuple(n.input[: len(inputs)]) == inputs
                or (
                    kind in ("Add", "Mul")
                    and tuple(reversed(n.input))[: len(inputs)] == inputs
                )
            )
        ]
        if len(matches) != 1:
            raise ValueError(f"expected a single {kind} after {inputs[0]}")
        return matches[0]

    def const(self, name):
        if name not in self.params:
            raise ValueError(f"expected constant {name}")
        return numpy_helper.to_array(self.params[name])

    def tensor(self, name, shape):
        t = self.params.get(name)
        if t is None or t.data_type not in (TensorProto.FLOAT, TensorProto.FLOAT16):
            raise ValueError(f"expected FP32 or FP16 weights at {name}")
        if tuple(t.dims) != shape:
            raise ValueError(f"{name} expected {shape}, got {list(t.dims)}")
        x = self.const(name).astype(np.float32, copy=False)
        if not np.isfinite(x).all():
            raise ValueError(f"non-finite weights at {name}")
        return x

    def conv(
        self, name, x, width, k=1, stride=1, *, depthwise=False, act=True, dst=None
    ):
        # act=None denotes a biased prediction layer with no normalization.
        src = name if act is None else name + ".conv"
        node = self.convs.pop(src, None)
        if node is None or len(node.input) != 3 or node.input[0] != x[0]:
            raise ValueError(f"expected a connected, fused YOLO11 convolution at {src}")
        a = attrs(node)
        groups = width if depthwise else 1
        if (
            a.get("group", 1) != groups
            or a.get("pads", [0] * 4) != [k // 2] * 4
            or a.get("kernel_shape", [k, k]) != [k, k]
            or a.get("dilations", [1, 1]) != [1, 1]
            or a.get("strides", [1, 1]) != [stride] * 2
            or a.get("auto_pad", b"NOTSET") != b"NOTSET"
        ):
            raise ValueError(f"unsupported convolution layout at {src}")
        weight = self.tensor(node.input[1], (width, x[1] // groups, k, k))
        bias = self.tensor(node.input[2], (width,))
        if dst is None:
            dst = name.replace(".m.0.", "." if name.startswith("10.") else ".m.", 1)
        path = "encoder.yolo11.model_" + dst
        if act is None:
            self.state[path + ".weight"] = weight
            self.state[path + ".bias"] = bias
        else:
            # Unit gain and zero center on both inference and transfer graphs.
            self.state[path + ".conv.weight"] = weight
            self.state[path + ".bn.gamma"] = np.ones_like(bias)
            self.state[path + ".bn.beta"] = bias
            self.state[path + ".bn.running_mean"] = np.zeros_like(bias)
            self.state[path + ".bn.running_var"] = np.full_like(bias, 1 - 0.001)
        value = node.output[0]
        if act:
            sigmoid = self.op("Sigmoid", value).output[0]
            value = self.op("Mul", value, sigmoid).output[0]
        return value, width

    def split(self, x, widths, axis=1):
        node = self.op("Split", x)
        a = attrs(node)
        values = (
            self.const(node.input[1]).tolist()
            if len(node.input) > 1
            else a.get("split")
        )
        if (
            a.get("axis", 0) != axis
            or values != widths
            or len(node.output) != len(widths)
        ):
            raise ValueError(f"unexpected channel split at {x}")
        return list(zip(node.output, widths))

    def cat(self, *parts):
        node = self.op("Concat", *(x for x, _ in parts))
        if len(node.input) != len(parts) or attrs(node)["axis"] != 1:
            raise ValueError("expected channel concatenation")
        return node.output[0], sum(n for _, n in parts)

    def add(self, x, y):
        return self.op("Add", x[0], y[0]).output[0], x[1]

    def bottle(self, name, x, hidden):
        y = self.conv(name + ".cv1", x, hidden, 3)
        return self.add(x, self.conv(name + ".cv2", y, x[1], 3))

    def c3k2(self, name, x, width):
        c = width // (4 if name in ("2", "4") else 2)
        left, right = self.split(self.conv(name + ".cv1", x, 2 * c)[0], [c, c])
        block = name + ".m.0"
        if name in ("6", "8", "22"):
            y = self.conv(block + ".cv1", right, c // 2)
            for i in range(2):
                y = self.bottle(f"{block}.m.{i}", y, c // 2)
            skip = self.conv(block + ".cv2", right, c // 2)
            y = self.conv(block + ".cv3", self.cat(y, skip), c)
        else:
            y = self.bottle(block, right, c // 2)
        return self.conv(name + ".cv2", self.cat(left, right, y), width)

    def sppf(self, x):
        parts = [self.conv("9.cv1", x, x[1] // 2, act=False)]
        if any(
            n.op_type == "Sigmoid" and n.input[0] == parts[0][0] for n in self.nodes
        ):
            raise ValueError(
                "legacy SPPF SiLU is unsupported. Use a YOLO11 checkpoint with linear SPPF cv1"
            )
        for _ in range(3):
            node = self.op("MaxPool", parts[-1][0])
            a = attrs(node)
            if (
                a["kernel_shape"] != [5, 5]
                or a.get("strides", [1, 1]) != [1, 1]
                or a.get("pads") != [2] * 4
            ):
                raise ValueError("expected three padded 5x5 SPPF pools")
            parts.append((node.output[0], parts[0][1]))
        return self.conv("9.cv2", self.cat(*parts), x[1])

    def psa(self, x):
        c = x[1] // 2
        left, right = self.split(self.conv("10.cv1", x, 2 * c)[0], [c, c])
        p = "10.m.0.attn."
        qkv = self.conv(p + "qkv", right, 2 * c, act=False)
        packed = self.op("Reshape", qkv[0])
        if packed.input[1] in self.params:
            shape = self.const(packed.input[1]).tolist()
            if len(shape) != 4 or shape[1:3] != [c // 64, 128]:
                raise ValueError("unexpected attention head layout")
        q, k, v = self.split(packed.output[0], [32, 32, 64], 2)

        def scale(value):
            mul = self.op("Mul", value)
            factor = mul.input[1] if mul.input[0] == value else mul.input[0]
            if not np.isclose(self.const(factor).item(), 32**-0.5, rtol=1e-3):
                raise ValueError("unexpected attention scale")
            return mul.output[0]

        def transpose(value):
            node = self.op("Transpose", value)
            if attrs(node)["perm"] != [0, 1, 3, 2]:
                raise ValueError("expected attention transpose")
            return node.output[0]

        # Ultralytics exports either (Q * s)ᵀ K or (Qᵀ K) * s.
        pre = any(n.op_type == "Mul" and q[0] in n.input for n in self.nodes)
        query = scale(q[0]) if pre else q[0]
        scores = self.op("MatMul", transpose(query), k[0]).output[0]
        if not pre:
            scores = scale(scores)
        weights = self.op("Softmax", scores)
        if attrs(weights).get("axis", -1) not in (-1, 3):
            raise ValueError("attention softmax must normalize keys")
        context = self.op("MatMul", v[0], transpose(weights.output[0])).output[0]
        y = self.op("Reshape", context).output[0], c
        values = self.op("Reshape", v[0]).output[0], c
        pe = self.conv(p + "pe", values, c, 3, depthwise=True, act=False)
        y = self.conv(p + "proj", self.add(y, pe), c, act=False)
        y = self.add(right, y)
        z = self.conv("10.m.0.ffn.0", y, 2 * c)
        z = self.conv("10.m.0.ffn.1", z, c, act=False)
        return self.conv("10.cv2", self.cat(left, self.add(y, z)), 2 * c)

    def up(self, x):
        node = self.op("Resize", x[0])
        a = attrs(node)
        if (
            a.get("mode") != b"nearest"
            or len(node.input) < 3
            or self.const(node.input[2]).tolist() != [1, 1, 2, 2]
        ):
            raise ValueError("expected nearest-neighbor upsampling by two")
        return node.output[0], x[1]

    def head(self, levels, classes):
        hidden = max(levels[0][1], min(classes, 100))
        for i, level in enumerate(levels):
            stem = f"23.{i}."
            b = level
            c = level
            for j in range(2):
                b = self.conv(f"23.cv2.{i}.{j}", b, 64, 3, dst=stem + f"box_conv.{j}")
                c = self.conv(
                    f"23.cv3.{i}.{j}.0",
                    c,
                    c[1],
                    3,
                    depthwise=True,
                    dst=stem + f"cls_conv.{2 * j}",
                )
                c = self.conv(
                    f"23.cv3.{i}.{j}.1", c, hidden, dst=stem + f"cls_conv.{2 * j + 1}"
                )
            self.conv(f"23.cv2.{i}.2", b, 64, act=None, dst=stem + "bbox")
            self.conv(f"23.cv3.{i}.2", c, classes, act=None, dst=stem + "classifier")
        dfl = self.convs.pop("23.dfl.conv", None)
        if (
            dfl is None
            or self.convs
            or not np.array_equal(
                self.tensor(dfl.input[1], (1, 16, 1, 1)).reshape(-1), np.arange(16)
            )
        ):
            raise ValueError("expected YOLO11 detection head with reg_max=16")


def convert(model, labels):
    metadata = {p.key: p.value for p in model.metadata_props}
    if (
        metadata.get("task", "detect") != "detect"
        or metadata.get("end2end", "false").lower() != "false"
    ):
        raise ValueError("expected a YOLO11 detection graph without NMS")
    labels = checked_labels(labels) if labels else names(metadata.get("names"))
    g = Graph(model.graph, len(labels))
    stem = g.convs.get("0.conv")
    if stem is None:
        raise ValueError("missing YOLO11 stem")
    w = g.params[stem.input[1]].dims[0]
    if w not in (16, 32):
        raise ValueError("only YOLO11n and YOLO11s are supported")
    x = g.conv("0", (g.image, 3), w, 3, 2)
    x = g.c3k2("2", g.conv("1", x, 2 * w, 3, 2), 4 * w)
    low = g.c3k2("4", g.conv("3", x, 4 * w, 3, 2), 8 * w)
    mid = g.c3k2("6", g.conv("5", low, 8 * w, 3, 2), 8 * w)
    high = g.c3k2("8", g.conv("7", mid, 16 * w, 3, 2), 16 * w)
    high = g.psa(g.sppf(high))
    mid = g.c3k2("13", g.cat(g.up(high), mid), 8 * w)
    p3 = g.c3k2("16", g.cat(g.up(mid), low), 4 * w)
    p4 = g.c3k2("19", g.cat(g.conv("17", p3, 4 * w, 3, 2), mid), 8 * w)
    p5 = g.c3k2("22", g.cat(g.conv("20", p4, 8 * w, 3, 2), high), 16 * w)
    g.head((p3, p4, p5), len(labels))
    return g.state, {
        "architecture": "yolo11n" if w == 16 else "yolo11s",
        "task": "detect",
        "class_names": labels,
        "folded_batch_norm": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="fused YOLO11n/s .onnx detector")
    source.add_argument(
        "--pretrained",
        action="store_true",
        help="download the verified YOLO11s detector",
    )
    parser.add_argument("--sha256", help="expected SHA-256 of source")
    parser.add_argument("--task", choices=("detect",))
    parser.add_argument("--output", type=Path, required=True)
    add_label_options(parser)
    args = parser.parse_args()
    if (
        args.output.suffix != ".safetensors"
        or args.output.exists()
        or args.output.with_suffix(".json").exists()
    ):
        parser.error("choose new .safetensors and .json output paths")
    labels = local_labels(args)
    if args.pretrained:
        if args.labels or args.sha256:
            parser.error("--pretrained supplies its own labels and checksum")
        data = fetch(URL, SHA256, 20_000_000)
    else:
        verify(args.source, args.sha256)
        data = args.source.read_bytes()
    state, spec = convert(onnx.load_model_from_string(data), labels)
    save_import(args.output, state, spec)


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        DecodeError,
        ValueError,
        TypeError,
        SyntaxError,
        KeyError,
        IndexError,
    ) as err:
        raise SystemExit(f"YOLO11 conversion failed. {err}") from err
