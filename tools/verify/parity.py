"""Compare Waylon CLI output with independent, local waveform references."""

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np


def parser(description, reference_help, *, device=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", type=Path, required=True, help="Waylon Burnpack")
    parser.add_argument("--reference", type=Path, required=True, help=reference_help)
    parser.add_argument("--waylon", default="waylon", help="path to a release binary")
    if device:
        parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    return parser


def run(args, command, *flags):
    cmd = [args.waylon, command, "--model", args.model, "--json", *flags]
    return json.loads(subprocess.check_output(cmd))


def verify(parser, check, *, batch=2):
    args = parser.parse_args()
    spec = run(args, "info")
    with tempfile.TemporaryDirectory() as work:
        audio = Path(work) / "fixture.wav"
        flags = ["--source", audio, "--batch", str(batch), "--device", args.device]

        def predict(*options):
            return run(args, "predict", *flags, *options)

        check(args, audio, spec, predict)


def write_wav(path, rate, pcm):
    """Give the CLI and the reference the same quantized mono PCM."""
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, pcm.size, "NONE", ""))
        stream.writeframes(pcm.tobytes())
    return pcm.astype(np.float32) / 32768


def fixture(path, seconds, rate=32_000):
    """Two windows in one WAV. A swept tone in noise exercises both axes."""
    t = np.arange(rate * seconds) / rate
    sweep = 0.1 * np.sin(2 * np.pi * (380 * t + 523 * t**2)) * np.sin(0.7 * t) ** 2
    sweep += 0.003 * np.random.default_rng(42).standard_normal(t.size)
    pcm = np.rint(np.stack([sweep, np.zeros_like(sweep)]) * 32768).astype("<i2")
    return write_wav(path, rate, pcm)


def compare(name, actual, expected, tolerance):
    actual = np.asarray(actual, dtype=np.float32)
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise ValueError(
            f"{name} must be finite and have shape {expected.shape}, got {actual.shape}"
        )
    delta = np.abs(actual - expected)
    print(f"{name} {expected.shape}  max abs {delta.max():.6g}  RMS {np.mean(delta**2) ** 0.5:.6g}")
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


def check_embeddings(predict, spatial, embedding, grid_tol, tol):
    result = predict("--patch-embeddings")
    windows = result["windows"]
    patches = [w["patch_embeddings"] for w in windows]
    maps = [np.reshape(p["values"], p["shape"]) for p in patches]
    compare("spatial", maps, spatial, grid_tol)
    compare("embedding", [w["embedding"] for w in windows], embedding, tol)
    compare("recording mean", result["audio_embedding"], embedding.mean(0), tol)
    return [(w["start_time"], w["end_time"]) for w in windows]


def check_scores(predict, spec, expected, times, tol):
    """Check every ranked class against its window, class name and probability."""
    rows = predict("--confidence", "0", "--top-k", str(expected.shape[1]))
    indices = {span: i for i, span in enumerate(times)}
    actual = np.full_like(expected, np.nan)
    for row in rows:
        span = row["start_time"], row["end_time"]
        if span not in indices:
            raise ValueError("wrong window boundaries")
        i, k = indices[span], row["class_id"]
        if (
            not 0 <= k < expected.shape[1]
            or row["class_name"] != spec["class_names"][k]
            or np.isfinite(actual[i, k])
        ):
            raise ValueError("class table or duplicate prediction error")
        actual[i, k] = row["confidence"]
    compare("scores", actual, expected, tol)
    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))


def check_predictions(predict, spec, seconds, spatial, embedding, logits, grid_tol, tol):
    """Check non-overlapping windows with a classification or tagging head."""
    check_embeddings(predict, spatial, embedding, grid_tol, tol)
    if spec["task"] == "embeddings":
        return
    if spec["task"] == "classify":
        exp = np.exp(logits - logits.max(1, keepdims=True))
        expected = exp / exp.sum(1, keepdims=True)
    else:
        expected = 1.0 / (1.0 + np.exp(-logits))
    times = [(i * seconds, (i + 1) * seconds) for i in range(len(expected))]
    check_scores(predict, spec, expected, times, 2e-5)
