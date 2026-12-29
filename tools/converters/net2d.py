# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "safetensors>=0.5,<1"]
# ///
"""Extract Net2d parameters from a waveform ONNX graph or BQ container.

The supported graph is a three-stage frequency-coordinate U-Net with a
256-channel temporal attention bottleneck and classifier/size heads. Reading
the graph as data does not execute any ONNX kernels or checkpoint code.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from google.protobuf.message import DecodeError

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import weights

# Boquila's conversion of BatDetect2 UK (Mac Aodha et al., CC BY-NC 4.0).
# https://github.com/macaodha/batdetect2/blob/main/LICENSE.md
URL = (
    "https://huggingface.co/boquila/batdetect/resolve/"
    "6b7b3177ae64592218003c67107d3b205f9e31bb/batdetect2-uk.bq"
)
SHA256 = "6a2843100fdea94cbcddce68fbc53440ac5c49f857662f2e6e7910655c2c884f"


def pretrained():
    """Verify the complete graph and embedded labels before parsing either."""
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "detector.bq"
        with path.open("xb") as output:
            weights.download(URL, SHA256, output, 8_672_596)
        return weights.read_bq(path)


def only(items, description):
    items = list(items)
    if len(items) != 1:
        raise ValueError(f"expected exactly one {description}, found {len(items)}")
    return items[0]


def convert(graph, labels):
    labels = weights.checked_labels(labels)
    waveform = only(graph.input, "waveform input").type.tensor_type
    if (
        waveform.elem_type != onnx.TensorProto.FLOAT
        or len(waveform.shape.dim) != 2
        or waveform.shape.dim[1].dim_value != 128000
    ):
        raise ValueError("expected a batch of fp32 128000-sample waveforms")
    source = weights.OnnxGraph(graph)
    array, producer = source.array, source.producer
    state = {}

    def consumer(node, kind):
        matches = (n for n in graph.node if n.op_type == kind and node.output[0] in n.input)
        return only(matches, f"{kind} using {node.output[0]}")

    def put(name, value, *shape):
        state["encoder.net2d." + name] = weights.checked_tensor(name, value, shape)

    stft = only((n for n in graph.node if n.op_type == "STFT"), "STFT")
    pads = [
        n for n in graph.node if n.op_type == "Pad" and weights.attrs(n).get("mode") == b"reflect"
    ]
    reflect = only(pads, "reflection pad")
    if list(array(reflect.input[1])) != [0, 0, 256, 0, 0, 256]:
        raise ValueError("expected reflection by 256 samples on both sides")
    if array(stft.input[1]).item() != 128 or array(stft.input[3]).item() != 512:
        raise ValueError("expected hop length 128 and FFT length 512")
    if not np.allclose(array(stft.input[2]), np.hanning(513)[:-1], atol=5e-7):
        raise ValueError("expected a periodic Hann window")
    magnitude = consumer(consumer(stft, "Transpose"), "ReduceL2")
    crop = consumer(magnitude, "Slice")
    if tuple(array(k).item() for k in crop.input[1:4]) != (20, 240, -2):
        raise ValueError("unsupported FFT frequency crop")
    gain = consumer(crop, "Mul")
    if array(gain.input[1]).item() != 2**31:
        raise ValueError("expected PCEN on full-scale 32-bit magnitudes")
    smooth = only(
        (
            n
            for n in graph.node
            if n.op_type == "Mul" and n.input[0] == gain.output[0] and n.input[1] in source.params
        ),
        "PCEN smoothing coefficient",
    )
    if not np.isclose(array(smooth.input[1]).item(), 0.048765622):
        raise ValueError("unsupported PCEN smoothing coefficient")
    # Check the two divisors in the log-domain PCEN calculation before
    # replacing that subgraph with the native streaming recurrence.
    divisors = []
    for node in graph.node:
        if node.op_type == "Resize":
            break
        if node.op_type == "Div":
            divisors.append(array(node.input[1]).item())
    if len(divisors) != 2 or not np.allclose(divisors, [1e-6, 2.0], atol=0):
        raise ValueError("unsupported PCEN epsilon or bias")
    resizes = [n for n in graph.node if n.op_type == "Resize"]
    sizes = [(1, 128, 500), (256, 32, 126), (64, 64, 252), (32, 128, 504)]
    for node, size in zip(resizes, sizes, strict=True):
        options = weights.attrs(node)
        if (
            options.get("mode") != b"linear"
            or options.get("coordinate_transformation_mode", b"half_pixel") != b"half_pixel"
            or len(node.input) < 4
            or tuple(array(node.input[3])[1:]) != size
        ):
            raise ValueError(f"expected half-pixel bilinear resize to {size}")

    convs = [n for n in graph.node if n.op_type == "Conv"]
    if len(convs) != 11:
        raise ValueError("expected 11 convolutions and folded decoder normalizations")

    def conv(node, name, cin, cout, kernel=(3, 3), coords=False):
        weight = array(node.input[1])
        padding = [1] * 4 if kernel == (3, 3) else [0] * 4
        weights.check_conv(node, name, padding)
        if coords:
            # Some runtimes align channel counts to four with a zero-pad.
            features = node.input[0]
            if weight.shape[1] > cin:
                pad = producer(features, "Pad")
                extra = weight.shape[1] - cin
                if (
                    list(array(pad.input[1])) != [0, 0, 0, 0, 0, extra, 0, 0]
                    or weight[:, cin:].any()
                ):
                    raise ValueError(f"nonzero or unsupported channel padding in {name}")
                weight = weight[:, :cin]
                features = pad.input[0]
            concat = producer(features, "Concat")
            grid = array(concat.input[1])
            expected = np.linspace(-1, 1, grid.shape[2], dtype=np.float32)[None, None, :, None]
            if weights.attrs(concat).get("axis") != 1 or not np.allclose(grid, expected, atol=1e-6):
                raise ValueError(f"unsupported frequency coordinates in {name}")
        put(name + ".weight", weight, cout, cin, *kernel)
        put(name + ".bias", array(node.input[2]), cout)

    for i, (cin, cout) in enumerate([(2, 32), (33, 64), (65, 128)]):
        conv(convs[i], f"down.{i}.conv", cin, cout, coords=True)
        pool = consumer(convs[i], "MaxPool")
        options = weights.attrs(pool)
        if options.get("kernel_shape") != [2, 2] or options.get("strides") != [2, 2]:
            raise ValueError("expected stride-two max pooling")
        bn = consumer(pool, "BatchNormalization")
        if abs(weights.attrs(bn).get("epsilon", 1e-5) - 1e-5) > 1e-10:
            raise ValueError("unsupported encoder normalization epsilon")
        for field, key in zip(weights.NORM_FIELDS, bn.input[1:], strict=True):
            put(f"down.{i}.norm.{field}", array(key), cout)
    conv(convs[3], "context", 128, 256)
    conv(convs[4], "vertical", 256, 256, (16, 1))

    # Follow the attention edges rather than relying on query/key node order.
    def linear(add, name):
        matmul = producer(add.input[0], "MatMul")
        put(f"attention.{name}.weight", array(matmul.input[1]), 256, 256)
        put(f"attention.{name}.bias", array(add.input[1]).ravel(), 256)

    def softmax_after(kind):
        return (
            n
            for n in graph.node
            if n.op_type == "Softmax" and source.producers[n.input[0]].op_type == kind
        )

    attention = only(softmax_after("Div"), "scaled attention softmax")
    scale = producer(attention.input[0], "Div")
    if array(scale.input[1]).item() != 256 or weights.attrs(attention).get("axis") != 1:
        raise ValueError("expected key-axis softmax with scale 1/256")
    dot = producer(scale.input[0], "MatMul")
    linear(producer(dot.input[0], "Add"), "key")
    linear(producer(producer(dot.input[1], "Transpose").input[0], "Add"), "query")
    mix = consumer(attention, "MatMul")
    linear(producer(producer(mix.input[0], "Transpose").input[0], "Add"), "value")
    projected = consumer(consumer(mix, "Transpose"), "MatMul")
    linear(consumer(projected, "Add"), "project")

    for i, (cin, cout) in enumerate([(257, 64), (65, 32), (33, 32)]):
        conv(convs[5 + i], f"up.{i}", cin, cout, coords=True)
    conv(convs[8], "refine", 32, 32)
    classes = only(softmax_after("Conv"), "classification head")
    classifier = producer(classes.input[0], "Conv")
    size = only((n for n in convs[9:] if n != classifier), "size head")
    if (
        classifier.input[0] != size.input[0]
        or weights.attrs(consumer(classifier, "Softmax")).get("axis") != 1
    ):
        raise ValueError("expected shared features and a per-cell class softmax")
    conv(classifier, "classifier", 32, len(labels) + 1, (1, 1))
    conv(size, "size", 32, 2, (1, 1))
    return state, {"architecture": "net2d", "task": "detect", "class_names": labels}


def main():
    parser = weights.ImportParser(
        __doc__,
        "local .onnx or .bq graph",
        pretrained="download the verified Boquila conversion of BatDetect2 UK (CC BY-NC 4.0)",
    )
    args, override = parser.parse_import()
    if args.pretrained:
        labels, data = pretrained()
    elif args.source.suffix.lower() == ".bq":
        labels, data = weights.read_bq(args.source)
    elif args.source.suffix.lower() == ".onnx":
        labels, data = [], args.source.read_bytes()
    else:
        parser.error("provide a .bq or .onnx file")
    model = onnx.load_model_from_string(data)
    onnx.checker.check_model(model)
    props = {p.key: p.value for p in model.metadata_props}
    labels = override or labels
    if not labels and "class_names" in props:
        labels = weights.checked_labels(json.loads(props["class_names"]))
    if not labels:
        parser.error("provide an ordered --labels file for graphs without embedded labels")
    for key, expected in {
        "samplerate": 256000,
        "input_num_samples": 128000,
        "input_duration_seconds": 0.5,
        "max_detections": 50,
        "min_freq_hz": 10000,
        "max_freq_hz": 120000,
        "num_classes": len(labels),
    }.items():
        if key in props and float(props[key]) != expected:
            parser.error(f"incompatible graph metadata for {key}, expected {expected}")
    state, spec = convert(model.graph, labels)
    weights.save_import(args.output, state, spec)


if __name__ == "__main__":
    weights.run(main, "Net2d", DecodeError, onnx.checker.ValidationError)
