"""Per-clip dB above the 20th percentile, ignoring frames of digital silence."""

import numpy as np
from onnx import TensorProto


def _project(g, power, bank, integers, floats):
    # Consecutive triangular filters touch only a small slice of the FFT.
    # Grouping them avoids shipping a mostly-zero 1025 × 256 matrix.
    parts = []
    for rows in np.array_split(bank, min(16, len(bank))):
        used = np.flatnonzero(rows.any(axis=0))
        lo, hi = (used[0], used[-1] + 1) if used.size else (0, 1)
        region = g.op("Slice", power, integers([lo]), integers([hi]), integers([2]))
        weights = g.op("Cast", floats(rows[:, lo:hi].T), to=TensorProto.DOUBLE)
        parts.append(g.op("MatMul", region, weights))
    return g.op("Concat", *parts, axis=2)


def log_floor(g, x, config, info, integers, floats):
    def double(value):
        return g.const(np.asarray(value, np.float64))

    left, right = info["padding"]
    count = info["spectral_frames"]
    size, hop = config["n_fft"], config["hop_length"]
    if config["framing"] == "clip":
        end = config["sample_rate"] // 2
        prefix = g.op("Slice", x, integers([end - left]), integers([end]), integers([1]))
        x = g.op("Concat", prefix, x, axis=1)
    else:
        mode = "reflect" if config["framing"] == "reflect" else "constant"
        x = g.op("Pad", x, integers([0, left, 0, right]), mode=mode)

    signal = g.op("Cast", g.op("Unsqueeze", x, integers([2])), to=TensorProto.DOUBLE)
    window = np.asarray(info["window"], np.float32).astype(np.float64) * 2**31
    dft = g.op("STFT", signal, integers(hop), double(window), integers(size), onesided=1)
    power = g.op("ReduceSumSquare", dft, axes=[-1], keepdims=0)
    bank = np.asarray(info["filterbank"], np.float32).reshape(config["n_bins"], -1)
    mel = _project(g, power, bank, integers, floats)
    db = g.op("Mul", g.op("Log", g.op("Max", mel, double(1e-10))), double(10 / np.log(10.0)))

    # Each batch item has its own number of non-silent frames. TopK only
    # needs the first fifth and the next sample for linear interpolation.
    sound = g.op("Greater", g.op("ReduceMax", mel, axes=[2], keepdims=1), double(0))
    valid = g.op("ReduceSum", g.op("Cast", sound, to=TensorProto.INT64), integers([1]), keepdims=1)
    sound = g.op("Or", sound, g.op("Equal", valid, integers(0)))
    last = g.op("Max", g.op("Sub", valid, integers(1)), integers(0))
    lower = g.op("Div", last, integers(5))
    upper = g.op("Min", g.op("Add", lower, integers(1)), last)
    k = min(count, (count - 1) // 5 + 2)
    values, _ = g.op(
        "TopK", g.op("Where", sound, db, double(1e30)), integers([k]),
        axis=1, largest=0, sorted=1, outputs=2,
    )
    lo = g.op("GatherND", values, lower, batch_dims=1)
    hi = g.op("GatherND", values, upper, batch_dims=1)
    rem = g.op("Cast", g.op("Mod", last, integers(5)), to=TensorProto.DOUBLE)
    extra = g.op("Div", g.op("Mul", g.op("Sub", hi, lo), rem), double(5))
    relative = g.op("Sub", db, g.op("Add", lo, extra))
    image = g.op("Div", g.op("Add", relative, double(3)), double(48))
    image = g.op("Cast", g.op("Clip", image, double(0), double(1)), to=TensorProto.FLOAT)
    width = info["frames"]
    if width != count:
        columns = (2 * np.arange(width) + 1) * count // (2 * width)
        image = g.op("Gather", image, integers(columns), axis=1)
    return g.op("Unsqueeze", g.op("Transpose", image, perm=[0, 2, 1]), integers([1]))
