# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch==2.11.0", "torchaudio==2.11.0", "transformers==4.57.6", "numpy>=1.26,<3"]
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# torchaudio = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Compare native AST patches, pooled vectors and scores with a local HF release."""

import argparse
import sys
import tempfile
from pathlib import Path

import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_pretrained import check_predictions, fixture, run


@torch.inference_mode()
def reference(directory, samples):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    processor = ASTFeatureExtractor.from_pretrained(directory, local_files_only=True)
    model = ASTForAudioClassification.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()
    x = processor(samples, sampling_rate=16_000, return_tensors="pt").input_values
    encoded = model.audio_spectrogram_transformer(x)
    embedding = encoded.pooler_output
    logits = model.classifier(embedding)
    patches = encoded.last_hidden_state[:, 2:].transpose(1, 2)
    rows = (x.shape[2] - 16) // 10 + 1
    patches = patches.reshape(len(samples), model.config.hidden_size, rows, -1)
    return x.transpose(1, 2).numpy(), patches.numpy(), embedding.numpy(), logits.numpy()


def verify(args, path):
    spec = run(args, "info")
    if spec["architecture"] not in ("ast-base", "ast-tiny"):
        raise ValueError("use an AST Burnpack")
    seconds = 10 if spec["architecture"] == "ast-base" else 1
    samples = fixture(path, seconds, rate=16_000)
    _, *outputs = reference(args.reference, samples)
    # Local patch extremes are more sensitive to FFT rounding than pooled tokens.
    check_predictions(args, path, seconds, spec, *outputs, grid_tol=2e-3, tol=1e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Waylon Burnpack")
    parser.add_argument(
        "--reference", type=Path, required=True, help="local HF checkpoint directory"
    )
    parser.add_argument("--waylon", default="waylon", help="path to a release binary")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    with tempfile.TemporaryDirectory() as work:
        verify(parser.parse_args(), Path(work) / "fixture.wav")
