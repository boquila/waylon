# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["numpy>=1.26,<3", "h5py>=3.10,<4", "safetensors>=0.5,<1"]
# ///
"""Convert MobileNet V1 audio weights from Keras HDF5 to Waylon."""

import io
import sys
from pathlib import Path

import h5py
import numpy as np

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import weights

WEIGHTS = (
    "https://storage.googleapis.com/audioset/yamnet.h5",
    "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744",
)
LABELS = (
    (
        "https://raw.githubusercontent.com/tensorflow/models/"
        "c14bf9ad91962cf189f9f58db2132c06247fcd53/research/audioset/yamnet/yamnet_class_map.csv"
    ),
    "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2",
)


def convert(state, classes):
    """Transpose Keras kernels from [time, frequency, in, out] to [out, in, F, T]."""
    tensors = weights.KerasWeights(state, allow_cast=True)
    array = tensors.get
    out = {}

    def layer(index, path, width, kernel):
        target = f"encoder.mobilenet.layers.{index}"
        out[target + ".conv.weight"] = np.ascontiguousarray(kernel)
        # The reference batch normalization learns beta and has no gamma.
        out[target + ".bn.gamma"] = np.ones(width, np.float32)
        for key, name in (
            ("beta", "beta"),
            ("moving_mean", "running_mean"),
            ("moving_variance", "running_var"),
        ):
            out[f"{target}.bn.{name}"] = array(path + "/bn", key, width)

    stem = "layer1/conv"
    kernel = array(stem, "kernel", 3, 3, 1, 32)
    layer(0, stem, 32, kernel.transpose(3, 2, 1, 0))

    previous = 32
    widths = [64, 128, 128, 256, 256] + 6 * [512] + 2 * [1024]
    for i, width in enumerate(widths):
        depth = f"layer{i + 2}/depthwise_conv"
        point = f"layer{i + 2}/pointwise_conv"
        kernel = array(depth, "depthwise_kernel", 3, 3, previous, 1)
        layer(2 * i + 1, depth, previous, kernel.transpose(2, 3, 1, 0))
        kernel = array(point, "kernel", 1, 1, previous, width)
        layer(2 * i + 2, point, width, kernel.transpose(3, 2, 1, 0))
        previous = width
    if classes:
        out["classifier.weight"] = array("logits", "kernel", previous, classes)
        out["classifier.bias"] = array("logits", "bias", classes)
    else:
        # A head can be discarded when packing only the encoder.
        tensors.params.pop("logits/logits/kernel:0", None)
        tensors.params.pop("logits/logits/bias:0", None)
    if tensors.params:
        raise ValueError(f"unexpected tensor {next(iter(tensors.params))}")
    return out


def main():
    args, labels = weights.encoder_args(
        __doc__,
        "local Keras HDF5 weights",
        default_output="mobilenet-v1.safetensors",
        official_help="download and verify the AudioSet weights and labels",
    )
    if args.labels and args.task == "embeddings":
        raise ValueError("--labels cannot be used with --task embeddings")
    if args.official and args.task != "embeddings":
        labels = weights.parse_labels(weights.fetch(*LABELS), ".csv")
    path = io.BytesIO(weights.fetch(*WEIGHTS)) if args.official else args.source
    with h5py.File(path, "r") as state:
        tensors = convert(state, len(labels))
    spec = {"architecture": "mobilenet-v1", "task": args.task, "class_names": labels}
    weights.save_import(args.output, tensors, spec)


if __name__ == "__main__":
    weights.run(main, "MobileNet V1", RuntimeError)
