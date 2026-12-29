"""ONNX opset 17 waveform frontend with window and filters from the Rust model."""

import numpy as np
from onnx import TensorProto, helper, numpy_helper


def _pcen(g, bands, bins, coefficient, denoise=False):
    """Scan over time with independent state for each batch item and frequency."""

    def frame(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [None, bins])

    def scalar(value):
        return g.const(np.asarray(value, np.float32))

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
        bands = g.op("Mul", bands, scalar(2**31))
    initial = g.op("Gather", bands, g.const(np.array(0, np.int64)), axis=1)
    if denoise:
        initial = g.op("Mul", initial, scalar(0.0))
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
    denom = g.op("Pow", g.op("Add", smooth, scalar(1e-6)), scalar(0.98))
    normalized = g.op("Div", bands, denom)
    response = g.op("Sqrt", g.op("Add", normalized, scalar(2.0)))
    response = g.op("Sub", response, scalar(np.sqrt(2.0)))
    if denoise:
        mean = g.op("ReduceMean", response, axes=[1], keepdims=1)
        response = g.op("Relu", g.op("Sub", response, mean))
    return response


def frontend(g, x, spec, info):
    """Map a batch of mono waveform windows [N, samples] to [N, 1, F, T]."""
    config = spec["audio"]
    compression = config["compression"]
    denoise = compression == "pcen-denoise"

    def integers(values):
        return g.const(np.asarray(values, np.int64))

    def floats(values):
        return g.const(np.asarray(values, np.float32))

    left, right = info["padding"]
    mode = "reflect" if config["framing"] == "reflect" else "constant"
    x = g.op("Pad", x, integers([0, left, 0, right]), mode=mode)
    x = g.op("Unsqueeze", x, integers([2]))
    stft = g.op(
        "STFT",
        x,
        integers(config["hop_length"]),
        floats(info["window"]),
        integers(config["n_fft"]),
        onesided=1,
    )
    reduce = "ReduceSumSquare" if compression in ("decibels", "db-image") else "ReduceL2"
    spectrum = g.op(reduce, stft, axes=[-1], keepdims=0)
    if denoise:
        # PCEN runs on contiguous FFT bins before resizing to the detector grid.
        start, end = [
            round(config[key] * config["n_fft"] / config["sample_rate"])
            for key in ("f_min", "f_max")
        ]
        bins = end - start
        bands = g.op("Slice", spectrum, integers([start]), integers([end]), integers([2]))
    else:
        bins = 128 if compression == "db-image" else config["n_bins"]
        filters = np.asarray(info["filterbank"], np.float32).reshape(bins, -1)
        bands = g.op("MatMul", spectrum, floats(filters.T))
    if compression == "db-image":
        from frontend_v2 import db_image
        return db_image(g, bands, spec, info)
    if compression == "pcen" or denoise:
        features = _pcen(g, bands, bins, info["pcen_coefficient"], denoise)
    else:
        floor, factor = (1e-10, 10.0 / np.log(10.0)) if compression == "decibels" else (1e-5, 0.1)
        logarithm = g.op("Log", g.op("Max", bands, floats(floor)))
        features = g.op("Mul", logarithm, floats(factor))
    features = g.op("Transpose", features, perm=[0, 2, 1])
    features = g.op("Unsqueeze", features, integers([1]))
    if denoise:
        prefix = g.op("Shape", features, start=0, end=2)
        grid = integers([config["n_bins"], info["frames"]])
        sizes = g.op("Concat", prefix, grid, axis=0)
        features = g.op(
            "Resize", features, "", "", sizes, mode="linear", coordinate_transformation_mode="half_pixel"
        )
    return features
