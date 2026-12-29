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

import sys
from pathlib import Path

import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import parity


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
    return patches.numpy(), embedding.numpy(), logits.numpy()


def check(args, path, spec, predict):
    if spec["architecture"] not in ("ast-base", "ast-tiny"):
        raise ValueError("use an AST Burnpack")
    seconds = 10 if spec["architecture"] == "ast-base" else 1
    samples = parity.fixture(path, seconds, rate=16_000)
    outputs = reference(args.reference, samples)
    # Local patch extremes are more sensitive to FFT rounding than pooled tokens.
    parity.check_predictions(predict, spec, seconds, *outputs, grid_tol=2e-3, tol=1e-4)


if __name__ == "__main__":
    parity.verify(parity.parser(__doc__, "local HF checkpoint directory"), check)
