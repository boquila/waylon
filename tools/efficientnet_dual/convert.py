# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["h5py>=3.11,<4", "numpy>=1.26,<3", "safetensors>=0.5,<1", "tflite==2.18.0"]
# ///
"""Convert FP32 dual-band weights without executing the source graph.

Use the Keras HDF5 checkpoint for fine-tuning. TFLite has already folded
normalization into its convolution kernels. See https://zenodo.org/records/15050749.
"""

import io
import json
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from lite import Lite

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weights import checked_labels, encoder_args, fetch, parse_labels, save_import

# CC BY-NC-SA 4.0. Read only the acoustic model and its matching label order.
RELEASE = "https://zenodo.org/records/15050749/files/BirdNET_v2.4_keras.zip?download=1"
DIGEST = "893469ec2780d74f1f2bed5957071c97db26e75c97d9f55e6f664973b99e88ce"


def published(task):
    with zipfile.ZipFile(io.BytesIO(fetch(RELEASE, DIGEST, 123_874_754))) as archive:
        labels = []
        if task != "embeddings":
            labels = parse_labels(archive.read("labels/en_us.txt"), ".txt")
        return io.BytesIO(archive.read("audio-model.h5")), labels


@dataclass(frozen=True)
class Conv:
    name: str
    path: str
    inputs: int
    outputs: int
    norm: str | None = None
    kernel: tuple[int, int] = (1, 1)
    stride: int = 1
    depthwise: bool = False
    bias: bool = False


def convolutions():
    """Convolutions in source graph order with their native parameter paths."""
    yield Conv("CONV_0", "stem", 2, 24, "BNORM_0", (4, 8), 2)
    yield Conv("POOL_0_CONV", "pool_mix", 48, 24, bias=True)
    index, inputs = 0, 24
    stages = [(36, 72, 3, 0), (72, 288, 4, 18), (108, 864, 5, 27), (192, 1536, 4, 48)]
    for stage, (outputs, width, repeats, squeeze) in enumerate(stages, 1):
        for repeat in range(1, repeats + 1):
            src = f"BLOCK_{stage}-{repeat}_"
            dst = f"blocks.{index}."
            yield Conv(src + "CONV_1", dst + "expand", inputs, width, src + "BN_1")
            yield Conv(
                src + "CONV_2",
                dst + "depthwise",
                width,
                width,
                src + "BN_2",
                (3, 3),
                2 if repeat == 1 else 1,
                depthwise=True,
            )
            if squeeze:
                yield Conv(src + "SE_CONV_1", dst + "se.reduce", width, squeeze)
                yield Conv(src + "SE_CONV_2", dst + "se.excite", squeeze, width)
            yield Conv(src + "CONV_3", dst + "project", width, outputs)
            inputs = outputs
            index += 1
    yield Conv("POST_CONV_1", "top", inputs, 1024, "POST_BN_1", (3, 3))


class Keras:
    """Read only numeric datasets. Never deserialize custom Keras layers."""

    def __init__(self, model):
        self.params = {}

        def visit(name, item):
            if isinstance(item, h5py.Dataset):
                self.params[name] = item

        if not isinstance(model.get("model_weights", getlink=True), h5py.HardLink):
            raise TypeError("expected inline model_weights")
        model["model_weights"].visititems(visit)
        if "model_config" in model.attrs:
            layers = json.loads(model.attrs["model_config"])["config"]["layers"]
            config = {layer["config"]["name"]: layer["config"] for layer in layers}
            for name, length, hop, low, high in [
                ("MEL_SPEC1", 2048, 278, 0, 3000),
                ("MEL_SPEC2", 1024, 280, 500, 15000),
            ]:
                keys = ["sample_rate", "frame_length", "frame_step", "fmin", "fmax"]
                if [config[name][k] for k in keys] != [48000, length, hop, low, high]:
                    raise ValueError(f"unsupported audio frontend in {name}")
            for layer in layers:
                if (
                    layer["class_name"] == "BatchNormalization"
                    and layer["config"]["epsilon"] != 0.001
                ):
                    raise ValueError("expected batch normalization epsilon 0.001")
            for c in convolutions():
                layer = config[c.name]
                if (
                    layer["strides"] != [c.stride, c.stride]
                    or layer["use_bias"] != c.bias
                    or layer["dilation_rate"] != [1, 1]
                ):
                    raise ValueError(f"unsupported convolution {c.name}")

    def get(self, layer, field, *shape):
        key = f"{layer}/{layer}/{field}:0"
        data = self.params.pop(key, None)
        if data is None or data.is_virtual or data.external:
            raise ValueError(f"expected inline tensor {key}")
        if data.dtype != np.float32 or data.shape != shape:
            raise ValueError(
                f"expected FP32 {shape} at {key}, got {data.dtype} {data.shape}"
            )
        value = data[()]
        if not np.isfinite(value).all():
            raise ValueError(f"non-finite values in {key}")
        return value

    def magnitude_scaling(self):
        return np.array([self.get(f"MEL_SPEC{i}", "magnitude_scaling") for i in (1, 2)])

    def norm(self, name, width):
        keys = ["gamma", "beta", "moving_mean", "moving_variance"]
        return [self.get(name, key, width) for key in keys]

    def conv(self, c):
        if c.depthwise:
            weight = self.get(c.name, "depthwise_kernel", *c.kernel, c.inputs, 1)
            weight = weight.transpose(2, 3, 0, 1)
        else:
            weight = self.get(c.name, "kernel", *c.kernel, c.inputs, c.outputs)
            weight = weight.transpose(3, 2, 0, 1)
        bias = self.get(c.name, "bias", c.outputs) if c.bias else None
        stats = self.norm(c.norm, c.outputs) if c.norm else None
        return weight, bias, stats

    def head(self):
        name = "CLASS_DENSE_LAYER"
        classes = self.params[f"{name}/{name}/bias:0"].size
        weight = self.get(name, "kernel", 1024, classes)
        bias = self.get(name, "bias", classes)
        if self.params:
            raise ValueError(f"unexpected tensor {next(iter(self.params))}")
        return weight, bias


def convert(source, labels, task):
    root = "encoder.efficientnet_dual."
    out = {}

    def add_norm(path, stats):
        if np.any(stats[3] < 0):
            raise ValueError(f"negative running variance at {path}")
        for key, value in zip(
            ("gamma", "beta", "running_mean", "running_var"), stats, strict=True
        ):
            out[root + path + "." + key] = value

    out[root + "magnitude_scaling"] = source.magnitude_scaling()
    add_norm("input_norm", source.norm("BNORM_SPEC_NOQUANT", 2))
    for c in convolutions():
        weight, bias, stats = source.conv(c)
        path = root + c.path
        if c.norm:
            add_norm(c.path + ".bn", stats)
            path += ".conv"
        out[path + ".weight"] = np.ascontiguousarray(weight)
        if c.bias:
            out[path + ".bias"] = bias
    add_norm("post_norm", source.norm("BNORM_POST_NOQUANT", 192))
    weight, bias = source.head()
    spec = {
        "architecture": "efficientnet-dual",
        "task": task,
        "class_names": [],
    }
    if isinstance(source, Lite):
        spec["folded_batch_norm"] = True
    if task != "embeddings":
        spec["class_names"] = checked_labels(labels)
        if len(labels) != len(bias):
            raise ValueError(f"expected {len(bias)} class names, got {len(labels)}")
        out["classifier.weight"] = np.ascontiguousarray(weight)
        out["classifier.bias"] = bias
    return out, spec


def main():
    args, labels = encoder_args(
        __doc__, "local .h5 or .tflite", official_help="download the verified Keras release"
    )
    if args.official:
        source, labels = published(args.task)
        suffix = ".h5"
    else:
        source = args.source
        suffix = source.suffix.lower()
    if suffix in (".h5", ".hdf5"):
        with h5py.File(source, "r") as model:
            state, spec = convert(Keras(model), labels, args.task)
    elif suffix == ".tflite":
        state, spec = convert(Lite(source.read_bytes()), labels, args.task)
    else:
        raise ValueError("expected a local .h5 or .tflite file")
    save_import(args.output, state, spec)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error) as err:
        raise SystemExit(f"Dual-band conversion failed. {err}") from err
