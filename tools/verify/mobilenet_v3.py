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
"""Compare MobileNet V3 features and scores with EfficientAT or EfficientSED."""

import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import parity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "converters"))
from fmn import resolve_task, strong_labels
from weights import labels_from_file


def efficientat(directory, weights, width, samples):
    # Upstream helpers.utils reads metadata/class_labels_indices.csv on import.
    cwd = Path.cwd()
    try:
        os.chdir(directory)
        from models.mn.model import get_model
        from models.preprocess import AugmentMelSTFT
    finally:
        os.chdir(cwd)

    with redirect_stdout(io.StringIO()):
        model = get_model(width_mult=width).eval()
        mel = AugmentMelSTFT().eval()
    model.load_state_dict(weights, strict=True)
    spectrogram = mel(torch.from_numpy(samples)).unsqueeze(1)
    patches = []
    with model.features[-1].register_forward_hook(lambda _, __, x: patches.append(x)):
        logits, pooled = model(spectrogram)
    return patches[0].numpy(), pooled.numpy(), logits.numpy()


@torch.inference_mode()
def reference(directory, checkpoint, architecture, samples):
    """Run the original frontend, encoder and prediction head."""
    framewise = architecture.startswith("fmn")
    wrapper = directory / (
        "models/efficient_cnns/fmn/fmn_wrapper.py" if framewise else "models/mn/model.py"
    )
    if not wrapper.is_file():
        raise ValueError(f"missing reference module {wrapper}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sys.path.insert(0, str(directory.resolve()))
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    width = 0.4 if architecture.endswith("04") else 1.0
    if not framewise:
        return efficientat(directory, weights, width, samples)

    from models.efficient_cnns.fmn.fmn_wrapper import FrameMNWrapper

    with redirect_stdout(io.StringIO()):
        encoder = FrameMNWrapper(width).eval()
    encoder.fmn.load_state_dict(
        {k.removeprefix("net.model."): v for k, v in weights.items() if k.startswith("net.model.")},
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


def check(args, path, spec, predict):
    architecture = spec["architecture"]
    resolve_task(architecture, spec["task"])
    framewise = architecture.startswith("fmn")
    samples = parity.fixture(path, 10, rate=16_000 if framewise else 32_000)
    grid, pooled, scores = reference(args.reference, args.checkpoint, architecture, samples)
    if not framewise:
        names = labels_from_file(args.reference / "metadata/class_labels_indices.csv")
        if spec["task"] != "embeddings" and spec["class_names"] != names:
            raise ValueError("AudioSet class order differs from reference")
        parity.check_predictions(predict, spec, 10, grid, pooled, scores, 2e-3, 1e-4)
        return
    parity.check_embeddings(predict, grid, pooled, grid_tol=2e-3, tol=1e-4)
    if spec["task"] == "embeddings":
        return

    result = predict("--scores")
    names = strong_labels((args.reference / "data_util/audioset_classes.py").read_bytes())
    if result["class_names"] != names or spec["class_names"] != names:
        raise ValueError("AudioSet Strong class order differs from reference")
    rows = result["windows"]
    parity.compare("scores", [w["scores"] for w in rows], scores, 3e-5)
    times = np.arange(len(scores) + 1, dtype=np.float64) * 0.04
    parity.compare("start_time", [w["start_time"] for w in rows], times[:-1], 5e-6)
    parity.compare("end_time", [w["end_time"] for w in rows], times[1:], 5e-6)


if __name__ == "__main__":
    parser = parity.parser(__doc__, "trusted local EfficientAT or EfficientSED source directory")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="original .pt state dictionary"
    )
    parity.verify(parser, check)
