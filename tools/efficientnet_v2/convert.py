# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "safetensors>=0.5,<1"]
# ///
"""Import an FP32 EfficientNetV2-S audio ONNX graph with three GeM heads.

Reads inline tensors without executing the graph. Use --task embeddings
to retain the backbone and global GeM pool alone.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
from google.protobuf.message import DecodeError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weights import checked_labels, encoder_args, fetch, parse_labels, save_import

# Published FP32 graph with its matching index. The converter reads data only.
# https://github.com/birdnet-team/birdnet-V3.0-dev/blob/main/MODEL_LICENSE.md
RELEASE = "https://zenodo.org/records/24362980/files/BirdNET%2B_V3.0_Global_12K_"
GRAPH = "1486452fd754cbddca267f1ef6f15bd244178f117fd1461a4fbc0b14a8dca223"
LABELS = "88d976477fac81127ac8ac4c215c37749d0a6537944112ea606d321317cb7640"


def published(task):
    labels = []
    if task != "embeddings":
        labels = parse_labels(
            fetch(RELEASE + "Labels.csv?download=1", LABELS, 8_007_144),
            ".csv",
            label_column="common_name",
            index_column="ix",
        )
    return fetch(RELEASE + "FP32.onnx?download=1", GRAPH, 345_363_389), labels


def attrs(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


class Source:
    """Read the folded convolution and attention layout of a waveform graph."""

    def __init__(self, graph):
        if (
            len(graph.input) != 1
            or graph.input[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT
            or len(graph.input[0].type.tensor_type.shape.dim) != 2
        ):
            raise ValueError("expected a batch of mono waveforms")
        self.graph = graph
        self.params = {p.name: p for p in graph.initializer}
        if any(
            p.external_data or p.data_location == onnx.TensorProto.EXTERNAL
            for p in graph.initializer
        ):
            raise ValueError("expected inline ONNX tensors")
        self.producers = {k: n for n in graph.node for k in n.output}
        self.convs = {n.input[1]: n for n in graph.node if n.op_type == "Conv"}
        for key, expected in (("mean", [0.5, 0.4, 0.3]), ("std", [0.5, 0.3, 0.1])):
            actual = self.tensor("preprocess." + key, 1, 3, 1, 1)
            if not np.array_equal(actual.ravel(), np.array(expected, np.float32)):
                raise ValueError(f"unexpected image channel {key}")
        if not np.allclose(
            self.tensor("preprocess.window", 2048), np.hanning(2049)[:-1], atol=1e-7
        ):
            raise ValueError("expected a 2048-sample periodic Hann window")

    def tensor(self, key, *shape):
        if key not in self.params:
            raise ValueError(f"missing inline tensor {key}")
        p = self.params[key]
        if p.data_type != onnx.TensorProto.FLOAT or tuple(p.dims) != shape:
            raise ValueError(
                f"expected FP32 {shape} at {key}, got type {p.data_type} and shape {tuple(p.dims)}"
            )
        data = onnx.numpy_helper.to_array(p)
        if not np.isfinite(data).all():
            raise ValueError(f"non-finite values in {key}")
        return data

    def producer(self, key, kind):
        node = self.producers.get(key)
        if node is None or node.op_type != kind:
            raise ValueError(f"expected {kind} producing {key}")
        return node

    def convolution(self, path, shape, stride, groups):
        key = path + ".weight"
        n = self.convs.get(key)
        if n is None or len(n.input) != 3:
            raise ValueError(f"missing folded convolution {path}")
        options = attrs(n)
        padding = shape[-1] // 2 if stride == 1 else 0
        if (
            options.get("strides", [1, 1]) != [stride] * 2
            or options.get("pads", [0] * 4) != [padding] * 4
            or options.get("group", 1) != groups
            or options.get("dilations", [1, 1]) != [1, 1]
        ):
            raise ValueError(f"unexpected convolution at {path}")
        if stride == 2:
            self.producer(n.input[0], "Pad")
        return self.tensor(key, *shape), self.tensor(n.input[2], shape[0])

    def powers(self):
        # Find mean(exp(log(ratio) * p)) by its reduction axes. Exporters
        # replace the clamped exponent names with generated constants.
        result = {}
        for node in self.graph.node:
            if node.op_type != "ReduceMean":
                continue
            exp = self.producers.get(node.input[0])
            if exp is None or exp.op_type != "Exp":
                continue
            mul = self.producer(exp.input[0], "Mul")
            self.producer(mul.input[0], "Log")
            p = self.tensor(mul.input[1], 1)
            axes = tuple(
                onnx.numpy_helper.to_array(self.params[node.input[1]]).ravel().tolist()
            )
            limit = 7.4 if axes == (2, 3) else 5.0
            if (
                axes not in ((2, 3), (2,), (3,))
                or axes in result
                or not 1 <= p.item() <= np.float32(limit)
            ):
                raise ValueError(f"invalid GeM exponent on axes {axes}")
            result[axes] = p
        if (2, 3) not in result:
            raise ValueError("missing global GeM embedding pool")
        return result

    def projection(self, name):
        bias = name + ".bias"
        matches = [n for n in self.graph.node if n.op_type == "Add" and bias in n.input]
        if len(matches) != 1:
            raise ValueError(f"missing attention projection {name}")
        feature = next((k for k in matches[0].input if k != bias), None)
        mm = self.producer(feature, "MatMul")
        return self.tensor(mm.input[1], 1280, 1024), self.tensor(bias, 1024)

    def check_attention(self, key, block):
        pooled = self.producer(key, "ReduceSum")
        product = self.producer(pooled.input[0], "Mul")
        weights = self.producer(product.input[0], "Softmax")
        logits = self.producer(product.input[1], "Conv")
        clip = self.producer(weights.input[0], "Clip")
        attention = self.producer(clip.input[0], "Conv")
        if (
            attrs(weights).get("axis", -1) not in (-1, 2)
            or onnx.numpy_helper.to_array(self.params[pooled.input[1]]).tolist() != [2]
            or self.tensor(clip.input[1]).item() != -10
            or self.tensor(clip.input[2]).item() != 10
            or attention.input[0] != logits.input[0]
            or attention.input[1] != block + ".att.weight"
            or logits.input[1] != block + ".cla.weight"
        ):
            raise ValueError(f"unexpected attention layout in {block}")

    def check_heads(self):
        # The source combines the three logits and applies sigmoid once.
        if not np.allclose(self.tensor("_avg_kernel", 1280, 1, 3), 1 / 3):
            raise ValueError("expected a width-three local average")
        outputs = [
            out
            for out in self.graph.output
            if self.producers[out.name].op_type == "Sigmoid"
        ]
        if len(outputs) != 1:
            raise ValueError("expected a single sigmoid over the mixed logits")
        sigmoid = self.producer(outputs[0].name, "Sigmoid")
        pair, frequency = self.producer(sigmoid.input[0], "Add").input
        global_head, time = self.producer(pair, "Add").input
        for name, mix, block in (
            (global_head, 0.4, None),
            (time, 0.35, "att_block"),
            (frequency, 0.25, "att_block2"),
        ):
            mul = self.producer(name, "Mul")
            if not np.isclose(self.tensor(mul.input[1]).item(), mix):
                raise ValueError("unexpected three-head logit weights")
            if block:
                self.check_attention(mul.input[0], block)


def convert(graph, labels, task):
    source = Source(graph)
    powers = source.powers()
    root = "encoder.efficientnet_v2."
    out = {}

    def conv(src, dst, cin, cout, k=1, stride=1, groups=1):
        weight, bias = source.convolution(
            "encoder." + src, (cout, cin // groups, k, k), stride, groups
        )
        # The source has already folded BN into W and b. Restore an equivalent
        # trainable affine normalization with sqrt(running_var + eps) = 1.
        path = root + dst
        out[path + ".conv.weight"] = weight
        out[path + ".bn.gamma"] = np.ones_like(bias)
        out[path + ".bn.beta"] = bias
        out[path + ".bn.running_mean"] = np.zeros_like(bias)
        out[path + ".bn.running_var"] = np.full_like(bias, 1 - 1e-5)

    def linear(src, dst, cin, cout, dims=0):
        # Collapse 1x1 Conv2d or Conv1d filters into [input, output] matrices.
        w = source.tensor(src + ".weight", cout, cin, *([1] * dims))
        out[dst + ".weight"] = np.ascontiguousarray(w.reshape(cout, cin).T)
        out[dst + ".bias"] = source.tensor(src + ".bias", cout)

    conv("conv_stem", "stem", 3, 24, 3, 2)
    width = 24
    widths = (24, 48, 64, 128, 160, 256)
    repeats = (2, 4, 4, 6, 9, 15)
    expansion = (1, 4, 4, 4, 6, 6)
    for stage, cout in enumerate(widths):
        for i in range(repeats[stage]):
            src = f"blocks.{stage}.{i}."
            stride = 2 if not i and stage in (1, 2, 3, 5) else 1
            expanded = width * expansion[stage]
            if stage < 3:
                dst = f"fused.{sum(repeats[:stage]) + i}."
                name = "conv_exp" if stage else "conv"
                conv(src + name, dst + "spatial", width, expanded, 3, stride)
            else:
                dst = f"blocks.{sum(repeats[3:stage]) + i}."
                conv(src + "conv_pw", dst + "expand", width, expanded)
                conv(
                    src + "conv_dw",
                    dst + "depthwise",
                    expanded,
                    expanded,
                    3,
                    stride,
                    expanded,
                )
                linear(
                    "encoder." + src + "se.conv_reduce",
                    root + dst + "reduce",
                    expanded,
                    width // 4,
                    2,
                )
                linear(
                    "encoder." + src + "se.conv_expand",
                    root + dst + "excite",
                    width // 4,
                    expanded,
                    2,
                )
            if stage:
                conv(src + "conv_pwl", dst + "project", expanded, cout)
            width = cout
    conv("conv_head", "top", width, 1280)
    out[root + "pool.power"] = powers[(2, 3)]

    spec = {
        "architecture": "efficientnet-v2-s",
        "task": task,
        "class_names": [],
        "folded_batch_norm": True,
    }
    if task != "embeddings":
        spec["class_names"] = checked_labels(labels)
        classes = len(labels)
        source.check_heads()
        linear("head", "multihead.global", 1280, classes)
        for name, axis, proj, block in (
            ("time_pool", 3, "fc1", "att_block"),
            ("frequency_pool", 2, "fc2", "att_block2"),
        ):
            dst = "multihead." + name + "."
            out[dst + "pool.power"] = powers[(axis,)]
            out[dst + "projection.weight"], out[dst + "projection.bias"] = (
                source.projection(proj)
            )
            linear(block + ".att", dst + "attention", 1024, classes, 1)
            linear(block + ".cla", dst + "classifier", 1024, classes, 1)
    return out, spec


def main():
    args, labels = encoder_args(
        __doc__, "local FP32 ONNX graph", official_help="download the verified FP32 release"
    )
    if args.official:
        raw, labels = published(args.task)
    else:
        if args.source.suffix.lower() != ".onnx":
            raise ValueError("use an .onnx source")
        raw = args.source.read_bytes()
    graph = onnx.load_model_from_string(raw).graph
    del raw
    state, spec = convert(graph, labels, args.task)
    save_import(args.output, state, spec)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, DecodeError) as err:
        raise SystemExit(f"EfficientNetV2 conversion failed. {err}") from err
