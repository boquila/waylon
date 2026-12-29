"""ONNX opset 17 waveform frontend with window and filters from the Rust model."""

import numpy as np
from onnx import TensorProto, helper, numpy_helper


def _pcen(g, bands, bins, coefficient, denoise=False):
    """Scan over time with independent state for each batch item and frequency."""

    def frame(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [None, bins])

    body = helper.make_graph(
        [
            helper.make_node("Sub", ["current", "previous"], ["delta"]),
            helper.make_node("Mul", ["delta", "coefficient"], ["step"]),
            helper.make_node("Add", ["previous", "step"], ["updated"]),
            helper.make_node("Identity", ["updated"], ["smoothed"]),
        ],
        "exponential_average",
        [frame("previous"), frame("current")],
        [frame("updated"), frame("smoothed")],
        [numpy_helper.from_array(np.asarray(coefficient, np.float32), "coefficient")],
    )
    if denoise:
        bands = g.op("Mul", bands, g.f32(2**31))
    initial = g.op("Gather", bands, g.i64(0), axis=1)
    if denoise:
        initial = g.op("Mul", initial, g.f32(0.0))
    _, smooth = g.op(
        "Scan",
        initial,
        bands,
        outputs=2,
        body=body,
        num_scan_inputs=1,
        scan_input_axes=[1],
        scan_output_axes=[1],
    )
    denom = g.op("Pow", g.op("Add", smooth, g.f32(1e-6)), g.f32(0.98))
    normalized = g.op("Div", bands, denom)
    response = g.op("Sqrt", g.op("Add", normalized, g.f32(2.0)))
    response = g.op("Sub", response, g.f32(np.sqrt(2.0)))
    if denoise:
        mean = g.op("ReduceMean", response, axes=[1], keepdims=1)
        response = g.op("Relu", g.op("Sub", response, mean))
    return response


def _frames(g, x, count, length, hop):
    starts = g.i64(np.arange(count)[:, None] * hop)
    indices = g.op("Add", starts, g.i64(np.arange(length)))
    return g.op("Gather", x, indices, axis=1)


def _dft(g, frames):
    signal = g.op("Cast", g.op("Unsqueeze", frames, g.i64([3])), to=TensorProto.DOUBLE)
    return g.op("DFT", signal, axis=2, onesided=1)


def _filterbank(g, spectrum, filters, bins):
    bank = np.asarray(filters, np.float32).reshape(bins, -1)
    return g.op("MatMul", spectrum, g.f32(bank.T))


def _dual_power(g, x, config, info):
    """Normalize each clip, then project the real FFT before squaring."""
    x = g.op("Sub", x, g.op("ReduceMin", x, axes=[1], keepdims=1))
    span = g.op("Add", g.op("ReduceMax", x, axes=[1], keepdims=1), g.f32(1e-6))
    x = g.op("Mul", g.op("Sub", g.op("Div", x, span), g.f32(0.5)), g.f32(2))
    bands = [
        (info["window"], config["hop_length"], info["filterbank"]),
        info["secondary_band"],
    ]
    features = []
    for window, hop, filters in bands:
        # Match the native f32 window product followed by a double FFT.
        # Tiny real residuals near zero become visible after fractional powers.
        frames = _frames(g, x, info["frames"], len(window), hop)
        spectrum = _dft(g, g.op("Mul", frames, g.f32(window)))
        real = g.op("Cast", g.op("Gather", spectrum, g.i64(0), axis=-1), to=TensorProto.FLOAT)
        projected = _filterbank(g, real, filters, config["n_bins"] // 2)
        features.append(g.op("Mul", projected, projected))
    return g.op("Concat", *features, axis=2)


def _ast_fbank(g, x, config, info):
    """Kaldi log filterbanks for the Audio Spectrogram Transformer."""
    length, hop = config["win_length"], config["hop_length"]
    count = 1 + (info["samples"] - length) // hop
    frames = _frames(g, x, count, length, hop)
    centered = g.op("Sub", frames, g.op("ReduceMean", frames, axes=[2], keepdims=1))
    previous = g.op("Gather", centered, g.i64(np.maximum(np.arange(length) - 1, 0)), axis=2)
    emphasized = g.op("Sub", centered, g.op("Mul", previous, g.f32(0.97)))
    windowed = g.op("Mul", emphasized, g.f32(info["window"][:length]))
    padded = g.op("Pad", windowed, g.i64([0, 0, 0, 0, 0, config["n_fft"] - length]))
    dft = g.op("Cast", _dft(g, padded), to=TensorProto.FLOAT)
    power = g.op("ReduceSumSquare", dft, axes=[-1], keepdims=0)
    mel = _filterbank(g, power, info["filterbank"], config["n_bins"])
    features = g.op("Log", g.op("Max", mel, g.f32(np.finfo(np.float32).eps)))
    padding = info["frames"] - count
    if padding:
        features = g.op("Pad", features, g.i64([0, 0, 0, 0, padding, 0]))
    return g.op("Div", g.op("Add", features, g.f32(4.2677393)), g.f32(2 * 4.5689974))


def _sparse_filterbank(g, power, bank):
    # Consecutive triangular filters touch only a small slice of the FFT.
    # Grouping them avoids shipping a mostly-zero 1025 × 256 matrix.
    parts = []
    for rows in np.array_split(bank, min(16, len(bank))):
        used = np.flatnonzero(rows.any(axis=0))
        lo, hi = (used[0], used[-1] + 1) if used.size else (0, 1)
        region = g.slice(power, lo, hi, axis=2)
        weights = g.op("Cast", g.f32(rows[:, lo:hi].T), to=TensorProto.DOUBLE)
        parts.append(g.op("MatMul", region, weights))
    return g.op("Concat", *parts, axis=2)


def _log_floor(g, x, config, info):
    """Per-clip dB above the 20th percentile, ignoring frames of digital silence."""

    def double(value):
        return g.const(np.asarray(value, np.float64))

    left, right = info["padding"]
    count = info["spectral_frames"]
    size, hop = config["n_fft"], config["hop_length"]
    if config["framing"] == "clip":
        end = config["sample_rate"] // 2
        prefix = g.slice(x, end - left, end, axis=1)
        x = g.op("Concat", prefix, x, axis=1)
    else:
        mode = "reflect" if config["framing"] == "reflect" else "constant"
        x = g.op("Pad", x, g.i64([0, left, 0, right]), mode=mode)

    signal = g.op("Cast", g.op("Unsqueeze", x, g.i64([2])), to=TensorProto.DOUBLE)
    window = np.asarray(info["window"], np.float32).astype(np.float64) * 2**31
    dft = g.op("STFT", signal, g.i64(hop), double(window), g.i64(size), onesided=1)
    power = g.op("ReduceSumSquare", dft, axes=[-1], keepdims=0)
    bank = np.asarray(info["filterbank"], np.float32).reshape(config["n_bins"], -1)
    mel = _sparse_filterbank(g, power, bank)
    db = g.op("Mul", g.op("Log", g.op("Max", mel, double(1e-10))), double(10 / np.log(10.0)))

    # Each batch item has its own number of non-silent frames. TopK only
    # needs the first fifth and the next sample for linear interpolation.
    sound = g.op("Greater", g.op("ReduceMax", mel, axes=[2], keepdims=1), double(0))
    valid = g.op("ReduceSum", g.op("Cast", sound, to=TensorProto.INT64), g.i64([1]), keepdims=1)
    sound = g.op("Or", sound, g.op("Equal", valid, g.i64(0)))
    last = g.op("Max", g.op("Sub", valid, g.i64(1)), g.i64(0))
    lower = g.op("Div", last, g.i64(5))
    upper = g.op("Min", g.op("Add", lower, g.i64(1)), last)
    k = min(count, (count - 1) // 5 + 2)
    values, _ = g.op(
        "TopK",
        g.op("Where", sound, db, double(1e30)),
        g.i64([k]),
        axis=1,
        largest=0,
        sorted=1,
        outputs=2,
    )
    lo = g.op("GatherND", values, lower, batch_dims=1)
    hi = g.op("GatherND", values, upper, batch_dims=1)
    rem = g.op("Cast", g.op("Mod", last, g.i64(5)), to=TensorProto.DOUBLE)
    extra = g.op("Div", g.op("Mul", g.op("Sub", hi, lo), rem), double(5))
    relative = g.op("Sub", db, g.op("Add", lo, extra))
    image = g.op("Div", g.op("Add", relative, double(3)), double(48))
    image = g.op("Cast", g.op("Clip", image, double(0), double(1)), to=TensorProto.FLOAT)
    width = info["frames"]
    if width != count:
        columns = (2 * np.arange(width) + 1) * count // (2 * width)
        image = g.op("Gather", image, g.i64(columns), axis=1)
    return image


def _db_image(g, bands):
    """Convert per-frame mel powers into normalized dB images."""

    def reduce(op, data):
        return g.op(op, data, axes=[1, 2], keepdims=1)

    log_power = g.op("Log", g.op("Max", bands, g.f32(1e-10)))
    db = g.op("Mul", g.op("Div", log_power, g.f32(np.log(10.0))), g.f32(10.0))
    floor = g.op("Sub", reduce("ReduceMax", db), g.f32(100.0))
    clipped = g.op("Max", db, floor)
    # [batch, frames, mel] with one low and two high edge bands removed.
    cropped = g.slice(clipped, 1, -2, axis=2)
    low = reduce("ReduceMin", cropped)
    high = reduce("ReduceMax", cropped)
    spread = g.op("Max", g.op("Sub", high, low), g.f32(1e-10))
    return g.op("Div", g.op("Sub", high, cropped), spread)


def _features(g, x, config, info):
    """All frontends return time-major features [N, T, F]."""
    compression = config["compression"]
    if compression == "dual-power":
        return _dual_power(g, x, config, info)
    if compression == "kaldi":
        return _ast_fbank(g, x, config, info)
    if compression == "log-floor":
        return _log_floor(g, x, config, info)

    mobile = compression in ("frame-mel", "efficient-mel")
    if mobile:
        # Valid pre-emphasis is applied once, before the centered STFT.
        signal = g.op("Unsqueeze", x, g.i64([1]))
        signal = g.op("Conv", signal, g.f32([[[-0.97, 1.0]]]))
        x = g.op("Squeeze", signal, g.i64([1]))
    left, right = info["padding"]
    mode = "reflect" if config["framing"] == "reflect" else "constant"
    x = g.op("Pad", x, g.i64([0, left, 0, right]), mode=mode)
    x = g.op("Unsqueeze", x, g.i64([2]))
    stft = g.op(
        "STFT",
        x,
        g.i64(config["hop_length"]),
        g.f32(info["window"]),
        g.i64(config["n_fft"]),
        onesided=1,
    )
    reduce = "ReduceSumSquare" if mobile or compression in ("decibels", "db-image") else "ReduceL2"
    spectrum = g.op(reduce, stft, axes=[-1], keepdims=0)
    if compression == "pcen-denoise":
        # PCEN runs on contiguous FFT bins before resizing to the detector grid.
        start, end = [
            round(config[key] * config["n_fft"] / config["sample_rate"])
            for key in ("f_min", "f_max")
        ]
        bands = g.slice(spectrum, start, end, axis=2)
        return _pcen(g, bands, end - start, info["pcen_coefficient"], denoise=True)

    bins = 128 if compression == "db-image" else config["n_bins"]
    bands = _filterbank(g, spectrum, info["filterbank"], bins)
    if compression == "db-image":
        return _db_image(g, bands)
    if compression == "pcen":
        return _pcen(g, bands, bins, info["pcen_coefficient"])
    if compression == "log-offset":
        return g.op("Log", g.op("Add", bands, g.f32(0.001)))
    if mobile:
        op, offset = ("Add", 1e-5) if compression == "efficient-mel" else ("Max", 1e-7)
        logarithm = g.op("Log", g.op(op, bands, g.f32(offset)))
        return g.op("Div", g.op("Add", logarithm, g.f32(4.5)), g.f32(5.0))
    floor, factor = (1e-10, 10.0 / np.log(10.0)) if compression == "decibels" else (1e-5, 0.1)
    logarithm = g.op("Log", g.op("Max", bands, g.f32(floor)))
    return g.op("Mul", logarithm, g.f32(factor))


def frontend(g, x, spec, info):
    """Map a batch of mono waveform windows [N, samples] to [N, 1, F, T]."""
    config = spec["audio"]
    features = _features(g, x, config, info)
    features = g.op("Transpose", features, perm=[0, 2, 1])
    features = g.op("Unsqueeze", features, g.i64([1]))
    if config["compression"] in ("db-image", "pcen-denoise"):
        prefix = g.op("Shape", features, start=0, end=2)
        grid = g.i64([config["n_bins"], info["frames"]])
        sizes = g.op("Concat", prefix, grid, axis=0)
        features = g.op(
            "Resize",
            features,
            "",
            "",
            sizes,
            mode="linear",
            coordinate_transformation_mode="half_pixel",
        )
    return features
