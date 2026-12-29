# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "onnxruntime>=1.20,<2"]
# ///
"""Compare Net2d CPU inference with a local waveform ONNX graph."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import onnx_reference
import parity

BOUNDS = ("start_time", "end_time", "low_freq", "high_freq")


def fixture(path):
    """Short descending sweeps at different frequencies in low-level noise."""
    rate = 256_000
    samples = np.random.default_rng(0).standard_normal(rate // 2) * 0.004
    for i in range(10):
        duration = 0.003 + 0.001 * (i % 4)
        start = round((0.012 + 0.05 * i) * rate)
        t = np.arange(round(rate * duration)) / rate
        high, low = (85 - 3 * i) * 1000, (25 + 2 * i) * 1000
        phase = high * t - (high - low) * t**2 / (2 * duration)
        samples[start : start + len(t)] += 0.4 * np.sin(2 * np.pi * phase) * np.hanning(len(t))
    pcm = np.rint(samples * 32768).astype("<i2")
    return parity.write_wav(path, rate, pcm[None])


def reference(path, waveform):
    model = onnx.load_model_from_string(onnx_reference.read_graph(path))
    graph = model.graph
    heads = [n for n in graph.node if n.op_type == "Conv"][-2:]
    if len(heads) != 2 or heads[0].input[0] != heads[1].input[0]:
        raise ValueError("expected two convolution heads sharing a spatial feature map")
    spatial = onnx_reference.expose(graph, heads[0].input[0])
    options = rt.SessionOptions()
    options.log_severity_level = 3
    fields = [spatial, "class_id", "scores", *BOUNDS]
    patches, *output = onnx_reference.run(model.SerializeToString(), waveform, fields, options)
    rows = []
    for label, score, start, end, low, high in zip(*(y[0] for y in output), strict=True):
        end, high = min(end, 0.5), min(high, 120_000.0)
        if score >= 0.25 and start < end and low < high:
            rows.append([label, score, start, end, low, high])
    return patches[0], sorted(rows, key=lambda row: (row[2], row[0]))


def main():
    parser = parity.parser(__doc__, "original .onnx or .bq graph", device=False)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as working:
        path = Path(working) / "sweeps.wav"
        patches, rows = reference(args.reference, fixture(path))
        result = parity.run(args, "predict", "--source", path, "--patch-embeddings")
        events = parity.run(args, "predict", "--source", path, "--confidence", "0.25", "--iou", "1")
    (window,) = result["windows"]
    grid = window["patch_embeddings"]
    actual = np.asarray(grid["values"], np.float32).reshape(grid["shape"])
    np.testing.assert_allclose(actual, patches, atol=2e-4, rtol=2e-5)
    np.testing.assert_allclose(window["embedding"], patches.mean(axis=(1, 2)), atol=5e-5)
    if len(events) != len(rows):
        raise AssertionError(f"expected {len(rows)} events, received {len(events)}")
    fields = ["class_id", "confidence", *BOUNDS]
    tolerances = [0, 5e-5, 1e-6, 1e-6, 1, 1]
    for event, expected in zip(events, rows, strict=True):
        for key, value, tolerance in zip(fields, expected, tolerances, strict=True):
            np.testing.assert_allclose(event[key], value, atol=tolerance, rtol=0, err_msg=key)
    print(
        f"Matched {patches.size:,} spatial features, {len(window['embedding'])} "
        f"pooled values and {len(rows)} detections"
    )


if __name__ == "__main__":
    main()
