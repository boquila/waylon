# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch==2.11.0", "torchaudio==2.11.0", "torchvision==0.26.0", "numpy>=1.26,<3"]
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# torchaudio = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# torchvision = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Compare native FMN features and frame scores with a trusted EfficientSED checkout."""

import argparse
import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from convert import strong_labels

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_pretrained import compare, fixture, run


@torch.inference_mode()
def reference(directory, checkpoint, architecture, samples):
    """Run the original frontend, encoder and linear AudioSet Strong head."""
    wrapper = directory / "models/efficient_cnns/fmn/fmn_wrapper.py"
    if not wrapper.is_file():
        raise ValueError(f"missing reference module {wrapper}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sys.path.insert(0, str(directory.resolve()))
    from models.efficient_cnns.fmn.fmn_wrapper import FrameMNWrapper

    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with redirect_stdout(io.StringIO()):
        encoder = FrameMNWrapper(0.4 if architecture == "fmn04" else 1.0).eval()
    encoder.fmn.load_state_dict(
        {
            k.removeprefix("net.model."): v
            for k, v in weights.items()
            if k.startswith("net.model.")
        },
        strict=True,
    )
    sequence = encoder(encoder.mel_forward(torch.from_numpy(samples)))
    # These two checkpoints use an identity sequence model. Avoid importing
    # the unrelated Mamba and attention dependencies in PredictionsWrapper.
    logits = torch.nn.functional.linear(
        sequence, weights["net.strong_head.weight"], weights["net.strong_head.bias"]
    )
    spatial = sequence.transpose(1, 2).unsqueeze(2)
    return (
        spatial.numpy(),
        sequence.mean(1).numpy(),
        logits.sigmoid().flatten(0, 1).numpy(),
    )


def verify(args, path):
    spec = run(args, "info")
    if spec["architecture"] not in ("fmn04", "fmn10") or spec["task"] not in (
        "segment",
        "embeddings",
    ):
        raise ValueError("use an FMN segmentation or embedding Burnpack")
    samples = fixture(path, 10, rate=16_000)
    grid, pooled, scores = reference(
        args.reference, args.checkpoint, spec["architecture"], samples
    )
    flags = ["--source", path, "--batch", "2", "--device", args.device]
    result = run(args, "predict", *flags, "--patch-embeddings")
    windows = result["windows"]
    patches = [w["patch_embeddings"] for w in windows]
    compare(
        "spatial", [np.reshape(p["values"], p["shape"]) for p in patches], grid, 2e-3
    )
    compare("embedding", [w["embedding"] for w in windows], pooled, 1e-4)
    compare("recording mean", result["audio_embedding"], pooled.mean(0), 1e-4)
    if spec["task"] == "embeddings":
        return

    result = run(args, "predict", *flags, "--scores")
    names = strong_labels(
        (args.reference / "data_util/audioset_classes.py").read_bytes()
    )
    if result["class_names"] != names or spec["class_names"] != names:
        raise ValueError("AudioSet Strong class order differs from reference")
    rows = result["windows"]
    compare("scores", [w["scores"] for w in rows], scores, 3e-5)
    times = np.arange(len(scores) + 1, dtype=np.float64) * 0.04
    compare("start_time", [w["start_time"] for w in rows], times[:-1], 5e-6)
    compare("end_time", [w["end_time"] for w in rows], times[1:], 5e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Waylon Burnpack")
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="trusted local EfficientSED source directory",
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="original *_strong.pt file"
    )
    parser.add_argument("--waylon", default="waylon", help="path to a release binary")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    with tempfile.TemporaryDirectory() as work:
        verify(parser.parse_args(), Path(work) / "fixture.wav")
