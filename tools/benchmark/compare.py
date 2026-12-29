# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["numpy>=1.26,<3", "onnxruntime>=1.20,<2"]
# ///
"""Compare waveform inference, including preprocessing and host scores."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from backends import onnx, tensorflow, torch

BACKENDS = {
    "onnx": (onnx, ()),
    "torch": (torch, ("config.json", "preprocessor_config.json", "model.safetensors")),
    "tensorflow": (tensorflow, ("yamnet.h5", "params.py", "yamnet.py", "features.py")),
}


def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Waylon Burnpack")
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="waveform ONNX, local AST checkpoint or trusted YAMNet directory",
    )
    parser.add_argument("--backend", choices=BACKENDS, default="onnx")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--fp16", action="store_true", help="AST Base mixed WGPU vs CUDA half")
    parser.add_argument("--batch", type=positive, nargs="+", default=[1, 4])
    parser.add_argument("--threads", type=positive, default=1, help="CPU threads for both runtimes")
    parser.add_argument("--warmup", type=positive, default=3)
    parser.add_argument("--runs", type=positive, default=20)
    parser.add_argument("--runner", type=Path, default="target/release/examples/benchmark")
    parser.add_argument("--save", type=Path, help="new report with all measurements")
    args = parser.parse_args()
    if args.fp16 and (args.device != "gpu" or args.backend != "torch"):
        parser.error("--fp16 requires --device gpu --backend torch")
    if args.save and args.save.exists():
        parser.error("choose a new report path")
    return args


def native(args, batch, path):
    import numpy as np

    command = [args.runner, "--model", args.model, "--pcm", path, "--batch", str(batch)]
    for option in ("device", "threads", "warmup", "runs"):
        command.extend((f"--{option}", str(getattr(args, option))))
    if args.fp16:
        command.append("--fp16")
    report = json.loads(subprocess.check_output(command))
    if report.get("precision", "fp32") != ("fp16" if args.fp16 else "fp32"):
        raise ValueError("precision mismatch in the native benchmark")
    samples = np.fromfile(path, dtype="<f4").reshape(batch, report["samples"])
    return report, samples


def summarize(times):
    return {
        "median_ms": statistics.median(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "timings_ms": times,
    }


def checksums(args, names):
    files = [args.reference / name for name in names] or [args.reference]
    result = {}
    for path in [args.model, *files]:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result[str(path)] = digest.hexdigest()
    return result


def compare(args, run, synchronize, report, samples):
    import numpy as np

    # Both programs warm up on the same host samples. The complete score
    # vector must survive readback before the clock stops, even on accelerators.
    expected = run(samples)
    synchronize()
    actual = np.asarray(report.pop("scores"), dtype=np.float32)
    if (
        actual.shape != expected.shape
        or expected.dtype != np.float32
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise ValueError(
            f"expected matching finite FP32 scores, got {actual.shape} and {expected.shape} {expected.dtype}"
        )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.01 if args.fp16 else 5e-5)
    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
    error = float(np.max(abs(actual - expected)))
    for _ in range(1, args.warmup):
        run(samples)
    times = []
    for _ in range(args.runs):
        synchronize()
        start = time.perf_counter_ns()
        scores = run(samples)
        synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
        del scores
    rust = summarize(report.pop("timings_ms"))
    python = summarize(times)
    frontend = summarize(report.pop("frontend_serial_ms"))
    print(
        f"batch {len(samples)}   median / p95 ms   "
        f"Waylon {rust['median_ms']:.3f} / {rust['p95_ms']:.3f}   "
        f"Python {python['median_ms']:.3f} / {python['p95_ms']:.3f}   "
        f"max score error {error:.3g}",
        flush=True,
    )
    return {
        "batch": len(samples),
        "pcm_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
        "max_score_error": error,
        "waylon": {**report, **rust, "serial_frontend": frontend},
        "python": python,
    }


def main():
    args = arguments()
    # Set worker limits before importing NumPy or initializing the backends.
    for name in (
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ[name] = str(args.threads)

    with tempfile.TemporaryDirectory() as work:
        cases = [native(args, batch, Path(work) / f"{i}.f32") for i, batch in enumerate(args.batch)]
    spec = cases[0][0]
    backend, names = BACKENDS[args.backend]
    run, synchronize, engine = backend(args, spec)
    print(f"{spec['architecture']}   {engine}   {args.threads} threads", flush=True)
    results = [compare(args, run, synchronize, report, samples) for report, samples in cases]
    if args.save:
        payload = {
            "settings": vars(args),
            "system": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
            "engine": engine,
            "sha256": checksums(args, names),
            "results": results,
        }
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("x", encoding="utf-8") as file:
            json.dump(payload, file, default=str, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    main()
