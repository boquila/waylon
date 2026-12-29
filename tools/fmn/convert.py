# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["torch==2.11.0", "numpy>=1.26,<3", "safetensors>=0.5,<1"]
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Convert an EfficientAT or frame-wise MobileNet V3 state dictionary."""

import argparse
import ast
import io
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weights import (
    add_label_options,
    checked_labels,
    fetch,
    local_labels,
    parse_labels,
    save_import,
    verify,
)

SED = "https://github.com/theMoro/EfficientSED/releases/download/v0.0.1/"
AT = "https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/"
CHECKPOINTS = {
    "fmn04": (
        SED + "fmn04_strong.pt",
        "f1b0b772a00c349f0f6ed5b570c91ab229aef53d9a0fe8bc66e6b9b9d3351f1b",
    ),
    "fmn10": (
        SED + "fmn10_strong.pt",
        "92a5c1dc5aa21620e262420c4cc657d2f699bdfa20a748de506c354a2fe2770a",
    ),
    "mn04": (
        AT + "mn04_as_mAP_432.pt",
        "899a8c6217063f6941793102a2780b3dd788ab11fce468d9cf5f0577c453321c",
    ),
    "mn10": (
        AT + "mn10_as_mAP_471.pt",
        "0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e",
    ),
}
STRONG_LABELS = (
    (
        "https://raw.githubusercontent.com/theMoro/EfficientSED/"
        "e3449bfd1f4922b81d82410ed842653f462bfca8/data_util/audioset_classes.py"
    ),
    "771adb63768b349171a1668b4b0c2f932f6db1b21e10450c7e9136c0397e076f",
)
TAG_LABELS = (
    (
        "https://raw.githubusercontent.com/fschmid56/EfficientAT/"
        "a425fdce92572e602a1d5634799bd9f1f2efa806/metadata/class_labels_indices.csv"
    ),
    "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429",
)


def resolve_task(architecture, task):
    if architecture not in CHECKPOINTS:
        raise ValueError(f"unknown architecture {architecture}")
    tasks = (
        ("segment", "embeddings")
        if architecture.startswith("fmn")
        else ("tag", "classify", "embeddings")
    )
    if task is None:
        return tasks[0]
    if task not in tasks:
        raise ValueError(f"{architecture} supports {', '.join(tasks)}")
    return task


def strong_labels(data):
    """The release uses the train class order for inference. Read only the literal."""
    for node in ast.parse(data).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "as_strong_train_classes"
            for t in node.targets
        ):
            labels = checked_labels(ast.literal_eval(node.value))
            if len(labels) == 447:
                return labels
    raise ValueError("expected 447 ordered AudioSet Strong labels")


def align(width):
    rounded = max(8, int(width + 4) // 8 * 8)
    return rounded + 8 if rounded < 0.9 * width else rounded


def load(source):
    import torch

    state = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
    ):
        raise ValueError("expected a MobileNet V3 state dictionary")
    return {k: v.detach().numpy() for k, v in state.items()}


def convert(state, architecture, labels, task=None):
    """Validate all tensors, including unused heads and BN counters."""
    task = resolve_task(architecture, task)
    framewise = architecture.startswith("fmn")
    supervised = task != "embeddings"
    state = dict(state)
    out = {}
    scale = 0.4 if architecture.endswith("04") else 1.0

    def width(base):
        return align(scale * base)

    def take(name, *shape):
        value = state.pop(name, None)
        if (
            not isinstance(value, np.ndarray)
            or value.dtype != np.float32
            or value.shape != shape
        ):
            raise ValueError(f"expected FP32 {shape} at {name}")
        if not np.isfinite(value).all() or (
            name.endswith("running_var") and (value < 0).any()
        ):
            raise ValueError(f"invalid values in {name}")
        return np.ascontiguousarray(value)

    def conv(src, dst, inputs, outputs, kernel=1):
        out[dst + ".conv.weight"] = take(
            src + ".0.weight", outputs, inputs, kernel, kernel
        )
        for key, name in (
            ("weight", "gamma"),
            ("bias", "beta"),
            ("running_mean", "running_mean"),
            ("running_var", "running_var"),
        ):
            out[dst + ".bn." + name] = take(src + ".1." + key, outputs)
        key = src + ".1.num_batches_tracked"
        count = state.pop(key, None)
        if (
            not isinstance(count, np.ndarray)
            or count.dtype != np.int64
            or count.ndim
            or count.item() < 0
        ):
            raise ValueError(f"invalid counter at {key}")

    def linear(src, dst, inputs, outputs):
        weight = take(src + ".weight", outputs, inputs)
        bias = take(src + ".bias", outputs)
        if dst is not None:
            out[dst + ".weight"] = np.ascontiguousarray(weight.T)
            out[dst + ".bias"] = bias

    previous = width(16)
    root = "net.model.features." if framewise else "features."
    conv(root + "0", "encoder.fmn.stem", 1, previous, 3)
    expansions = (16, 64, 72, 72, 120, 120, 240, 200, 184, 184, 480, 672, 672, 960, 960)
    outputs = (16, 24, 24, 40, 40, 40, 80, 80, 80, 80, 112, 112, 160, 160, 160)
    for i, (expansion, projection) in enumerate(zip(expansions, outputs, strict=True)):
        src = root + f"{i + 1}.block."
        dst = f"encoder.fmn.blocks.{i}."
        hidden, output = width(expansion), width(projection)
        j = 0
        if previous != hidden:
            conv(src + "0", dst + "expand", previous, hidden)
            j += 1
        kernel = 5 if 3 <= i <= 5 or i >= 12 else 3
        conv(src + str(j), dst + "depthwise", 1, hidden, kernel)
        j += 1
        if 3 <= i <= 5 or i >= 10:
            reduced = align(hidden // 4)
            gate = src + f"{j}.conc_se_layers.0."
            linear(gate + "fc1", dst + "se.reduce", hidden, reduced)
            linear(gate + "fc2", dst + "se.excite", reduced, hidden)
            j += 1
        conv(src + str(j), dst + "project", hidden, output)
        previous = output

    channels = 6 * previous
    conv(root + "16", "encoder.fmn.top", previous, channels)
    if supervised or labels:
        labels = checked_labels(labels)
        classes = len(labels)
    else:
        bias = state.get("net.strong_head.bias" if framewise else "classifier.5.bias")
        if not isinstance(bias, np.ndarray) or bias.ndim != 1 or not bias.size:
            raise ValueError("expected a classification head")
        classes = bias.size
    head = "classifier" if supervised else None
    if framewise:
        linear("net.strong_head", head, channels, classes)
        linear("net.weak_head", None, channels, classes)
    else:
        # EfficientAT returns the pooled feature map before both MLP layers.
        hidden = width(1280)
        linear(
            "classifier.2",
            "classifier_hidden" if supervised else None,
            channels,
            hidden,
        )
        linear("classifier.5", head, hidden, classes)
    if state:
        raise ValueError(f"unexpected tensor {next(iter(state))}")
    rate = 16000 if framewise else 32000
    return out, {
        "architecture": architecture,
        "task": task,
        "class_names": labels if supervised else [],
        "audio": {
            "sample_rate": rate,
            "window_size": 10.0,
            "stride": 10.0,
            "n_fft": 512 if framewise else 1024,
            "win_length": rate // 40,
            "hop_length": rate // 100,
            "n_bins": 128,
            "f_min": 0.0,
            "f_max": rate / 2 - 1000.0,
            "scale": "mel",
            "compression": "frame-mel" if framewise else "efficient-mel",
            "framing": "reflect",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=CHECKPOINTS, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="local .pt state dictionary")
    source.add_argument("--official", "--pretrained", action="store_true")
    parser.add_argument("--sha256", help="expected SHA-256 of source")
    add_label_options(parser)
    parser.add_argument(
        "--task",
        choices=("segment", "tag", "classify", "embeddings"),
        help="default is segment for FMN and tag for MN",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = resolve_task(args.architecture, args.task)
    if args.output.suffix != ".safetensors":
        parser.error("--output must end in .safetensors")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("choose new output files")
    labels = local_labels(args)
    if args.official:
        if args.labels or args.sha256:
            parser.error("--official supplies its own labels and checksum")
        if args.architecture.startswith("fmn"):
            labels = strong_labels(fetch(*STRONG_LABELS, limit=100_000))
        else:
            labels = parse_labels(fetch(*TAG_LABELS, limit=100_000), ".csv")
        source = io.BytesIO(fetch(*CHECKPOINTS[args.architecture]))
    else:
        source = args.source
        if task != "embeddings" and not labels:
            parser.error(f"provide --labels for {task} or select --task embeddings")
        verify(source, args.sha256)
    arrays, spec = convert(load(source), args.architecture, labels, task)
    save_import(args.output, arrays, spec)


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        RuntimeError,
        pickle.UnpicklingError,
    ) as err:
        raise SystemExit(f"MobileNet V3 conversion failed. {err}") from err
