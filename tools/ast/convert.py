# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["numpy>=1.26,<3", "safetensors>=0.5,<1"]
# ///
"""Convert local FP32 AST SafeTensors or the pinned MIT AudioSet release."""

import json
import sys
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load, load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weights import checked_labels, encoder_args, fetch, save_import

# https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593 (BSD-3-Clause)
RELEASE = (
    "https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/"
    "resolve/f826b80d28226b62986cc218e5cec390b1096902/"
)
CONFIG = "a93d525511d77e8ecc933d09674b85099815bbbb417c228a4edd655e252fb9ff"
WEIGHTS = "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d"
ROOT = "audio_spectrogram_transformer."


def convert(state, labels, task):
    """Preserve the frequency-major patch sequence and fuse query, key, value."""
    state = dict(state)
    out = {}

    def take(name, *shape):
        value = state.pop(name, None)
        if value is None or value.dtype != np.float32 or value.shape != shape:
            raise ValueError(f"expected FP32 {shape} at {name}")
        if not np.isfinite(value).all():
            raise ValueError(f"non-finite values in {name}")
        return value

    def norm(src, dst):
        out[dst + ".gamma"] = take(src + ".weight", width)
        out[dst + ".beta"] = take(src + ".bias", width)

    def linear(src, dst, inputs, outputs):
        out[dst + ".weight"] = np.ascontiguousarray(
            take(src + ".weight", outputs, inputs).T
        )
        out[dst + ".bias"] = take(src + ".bias", outputs)

    src = ROOT + "embeddings."
    dst = "encoder.ast."
    width = state[src + "cls_token"].shape[-1]
    if width == 768:
        architecture, positions = "ast-base", 12 * 101
    elif width == 192:
        architecture, positions = "ast-tiny", 5 * 12
    else:
        raise ValueError(f"unsupported AST hidden width {width}")
    for key in ("cls_token", "distillation_token"):
        out[dst + key] = take(src + key, 1, 1, width)
    out[dst + "position_embeddings"] = take(
        src + "position_embeddings", 1, 2 + positions, width
    )
    patch = src + "patch_embeddings.projection."
    out[dst + "patch.weight"] = take(patch + "weight", width, 1, 16, 16)
    out[dst + "patch.bias"] = take(patch + "bias", width)

    for i in range(12):
        src = ROOT + f"encoder.layer.{i}."
        block = dst + f"blocks.{i}."
        norm(src + "layernorm_before", block + "norm1")
        qkv = [
            src + "attention.attention." + name for name in ("query", "key", "value")
        ]
        weights = [take(path + ".weight", width, width) for path in qkv]
        out[block + "qkv.weight"] = np.ascontiguousarray(np.concatenate(weights).T)
        out[block + "qkv.bias"] = np.concatenate(
            [take(path + ".bias", width) for path in qkv]
        )
        linear(src + "attention.output.dense", block + "projection", width, width)
        norm(src + "layernorm_after", block + "norm2")
        linear(src + "intermediate.dense", block + "fc1", width, 4 * width)
        linear(src + "output.dense", block + "fc2", 4 * width, width)
    norm(ROOT + "layernorm", dst + "norm")

    if task == "embeddings":
        labels = []
        for layer in ("layernorm", "dense"):
            for field in ("weight", "bias"):
                state.pop(f"classifier.{layer}.{field}", None)
    else:
        labels = checked_labels(labels)
        norm("classifier.layernorm", "classifier_norm")
        linear("classifier.dense", "classifier", width, len(labels))
    if state:
        raise ValueError(f"unexpected tensor {next(iter(state))}")
    return out, {"architecture": architecture, "task": task, "class_names": labels}


def main():
    args, labels = encoder_args(
        __doc__,
        "local Hugging Face model.safetensors",
        default_output="ast-base.safetensors",
        official_help="download and verify the MIT AudioSet checkpoint and labels",
    )
    if args.official:
        table = json.loads(fetch(RELEASE + "config.json", CONFIG))["id2label"]
        labels = [table[str(i)] for i in range(len(table))]
        source = load(fetch(RELEASE + "model.safetensors", WEIGHTS, limit=350_000_000))
    else:
        source = load_file(args.source)
    state, spec = convert(source, labels, args.task)
    save_import(args.output, state, spec)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, SafetensorError) as err:
        raise SystemExit(f"AST conversion failed. {err}") from err
