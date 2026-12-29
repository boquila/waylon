# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["torch==2.11.0", "safetensors>=0.5,<1", "numpy>=1.26,<3"]
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Convert a PANNs CNN6 state dictionary and its ordered labels for Waylon."""

import io
import pickle
import sys
from pathlib import Path

import torch

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import weights

WEIGHTS = (
    "https://zenodo.org/records/3987831/files/Cnn6_mAP=0.343.pth?download=1",
    "8a17541944f2623a2a0164e072ac2f915dcedca99968083cc44bfbc7eb682275",
)
LABELS = (
    (
        "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/"
        "b28b633fa531467e99811d3da6b27f6b505f9b69/metadata/class_labels_indices.csv"
    ),
    "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429",
)


def convert(checkpoint, classes):
    """Map PyTorch [T,F] kernels and [out,in] linears to Waylon [F,T] and [in,out]."""
    try:
        raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError) as err:
        raise ValueError("expected a readable, tensor-only PyTorch checkpoint") from err
    if not isinstance(raw, dict):
        raise TypeError("expected a PyTorch state dictionary")
    state = raw.get("model", raw.get("state_dict", raw))
    if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
        raise ValueError("expected named tensors under model or state_dict")
    if all(key.startswith("module.") for key in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    out = {}

    def tensor(key, *shape):
        if key not in state:
            raise ValueError(f"missing tensor {key}")
        v = state[key]
        if not isinstance(v, torch.Tensor) or tuple(v.shape) != shape:
            raise ValueError(f"expected tensor {key} with shape {shape}")
        v = v.detach().float()
        if not torch.isfinite(v).all() or (key.endswith("running_var") and (v < 0).any()):
            raise ValueError(f"invalid values in {key}")
        return v.contiguous()

    def norm(src, dst, width):
        for name, target in weights.TORCH_NORM.items():
            out[dst + "." + target] = tensor(src + "." + name, width)

    norm("bn0", "encoder.cnn6.mel_norm", 64)
    previous = 1
    for i, width in enumerate((64, 128, 256, 512)):
        src, dst = f"conv_block{i + 1}", f"encoder.cnn6.blocks.{i}"
        kernel = tensor(src + ".conv1.weight", width, previous, 5, 5)
        out[dst + ".conv.weight"] = kernel.transpose(2, 3).contiguous()
        norm(src + ".bn1", dst + ".norm", width)
        previous = width
    for src, dst, width in (
        ("fc1", "encoder.cnn6.dense", 512),
        ("fc_audioset", "classifier", classes),
    ):
        out[dst + ".weight"] = tensor(src + ".weight", width, 512).T.contiguous()
        out[dst + ".bias"] = tensor(src + ".bias", width)
    return out


def main():
    parser = weights.ImportParser(
        __doc__,
        "local CNN6 PyTorch state dictionary",
        official="download and verify the AudioSet weights and labels",
        output="cnn6.safetensors",
    )
    args, labels = parser.parse_import(require_labels=True)
    checkpoint = args.source
    if args.official:
        labels = weights.parse_labels(weights.fetch(*LABELS), ".csv")
        checkpoint = io.BytesIO(weights.fetch(*WEIGHTS))
    tensors = convert(checkpoint, len(labels))
    spec = {"architecture": "cnn6", "task": "tag", "class_names": labels}
    weights.save_import(args.output, {k: v.numpy() for k, v in tensors.items()}, spec)


if __name__ == "__main__":
    weights.run(main, "CNN6", RuntimeError)
