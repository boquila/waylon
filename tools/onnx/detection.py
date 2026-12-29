"""Single-window peak detection for ONNX opset 17, before recording-level NMS."""

import numpy as np


def _frequency_edges(g, cells, height, config):
    """Convert vertical cell edges to Hz like AudioConfig.unit_to_hz."""

    low = config["f_min"]
    high = config["f_max"] or config["sample_rate"] / 2
    ratio = g.op("Div", cells, g.f32(height))
    ratio = g.op("Clip", ratio, g.f32(0), g.f32(1))

    def interval(start, end):
        return g.op("Add", g.f32(start), g.op("Mul", ratio, g.f32(end - start)))

    if config["scale"] == "linear":
        hz = interval(low, high)
    elif config["scale"] == "mel":
        mel = interval(np.log1p(low / 700), np.log1p(high / 700))
        hz = g.op("Mul", g.f32(700), g.op("Sub", g.op("Exp", mel), g.f32(1)))
    elif config["scale"] == "slaney":
        step = np.log(6.4) / 27

        def slaney(f):
            return 0.015 * f if f <= 1000 else 15 + np.log(f / 1000) / step

        mel = interval(slaney(low), slaney(high))
        linear = g.op("Div", mel, g.f32(0.015))
        exponent = g.op("Mul", g.op("Sub", mel, g.f32(15)), g.f32(step))
        logarithmic = g.op("Mul", g.f32(1000), g.op("Exp", exponent))
        hz = g.op("Where", g.op("LessOrEqual", mel, g.f32(15)), linear, logarithmic)
    else:
        raise ValueError(f"unknown frequency scale {config['scale']}")
    return g.op("Clip", hz, g.f32(low), g.f32(high))


def _yolo11(g, dense, spec, info):
    """Decode 16-bin distance distributions around the three anchor grids."""
    config = spec["audio"]
    classes = len(spec["class_names"])
    duration = info["samples"] / config["sample_rate"]

    # Ascending raster indices start in the upper left (high frequencies).
    grids = []
    for stride in (8, 16, 32):
        side = 256 // stride
        y, x = np.indices((side, side), dtype=np.float32).reshape(2, -1)
        grids.append(np.stack((x + 0.5, y + 0.5, np.full_like(x, stride)), axis=1))
    anchors = np.concatenate(grids)
    count = min(300, len(anchors) * classes)
    boxes, logits = g.op("Split", dense, g.i64([64, classes]), axis=1, outputs=2)
    values = g.op("Flatten", g.op("Sigmoid", logits), axis=1)
    scores, ids = g.op("TopK", values, g.i64([count]), axis=1, outputs=2)
    labels = g.op("Div", ids, g.i64(len(anchors)))
    cells = g.op("Mod", ids, g.i64(len(anchors)))
    picked = g.op("Gather", g.f32(anchors), cells, axis=0)
    x, y, stride = [g.op("Gather", picked, g.i64(axis), axis=2) for axis in range(3)]

    # Evaluate the four distance distributions only for the selected anchors.
    indices = g.op("Expand", g.op("Unsqueeze", cells, g.i64([1, 2])), g.i64([1, 64, 1, count]))
    boxes = g.op("GatherElements", boxes, indices, axis=3)
    boxes = g.op("Reshape", boxes, g.i64([0, 4, 16, -1]))
    bins = g.f32(np.arange(16).reshape(1, 1, 16, 1))
    weighted = g.op("Mul", g.op("Softmax", boxes, axis=2), bins)
    distances = g.op("ReduceSum", weighted, g.i64([2]), keepdims=0)

    def edge(center, side):
        distance = g.op("Gather", distances, g.i64(side), axis=1)
        position = g.op("Sub" if side < 2 else "Add", center, distance)
        return g.op("Clip", g.op("Mul", position, stride), g.f32(0), g.f32(256))

    start = g.op("Mul", edge(x, 0), g.f32(duration / 256))
    end = g.op("Mul", edge(x, 2), g.f32(duration / 256))
    low = _frequency_edges(g, g.op("Sub", g.f32(256), edge(y, 3)), 256, config)
    high = _frequency_edges(g, g.op("Sub", g.f32(256), edge(y, 1)), 256, config)
    return count, scores, labels, start, end, low, high


def _peaks(g, dense, spec, info):
    config = spec["audio"]
    onset = spec["architecture"] == "net2d"
    classes = len(spec["class_names"])
    duration = info["samples"] / config["sample_rate"]
    stride = 1 if onset else 2
    h, w = config["n_bins"] // stride, info["frames"] // stride
    plane = h * w
    count = min(50, plane) if onset else min(300, plane * classes)

    logits = g.slice(dense, 0, classes, axis=1)
    if onset:
        # Match Net2d's single division. Summing rounded class probabilities
        # breaks ties on saturated foreground peaks in the same 9x9 grid.
        background = g.op("Gather", dense, g.i64([classes]), axis=1)
        maximum = g.op("Max", g.op("ReduceMax", logits, axes=[1], keepdims=1), background)
        foreground = g.op("Exp", g.op("Sub", logits, maximum))
        mass = g.op("ReduceSum", foreground, g.i64([1]), keepdims=1)
        noise = g.op("Exp", g.op("Sub", background, maximum))
        score = g.op("Div", mass, g.op("Add", mass, noise))
        pooled = g.op("MaxPool", score, kernel_shape=[9, 9], pads=[4] * 4)
        keep = g.op("Equal", pooled, score)
    else:
        score = g.op("Sigmoid", logits)
        # Compare indices in raw logit space. On a plateau the first maximum
        # in row-major order wins, even if sigmoid saturates at adjacent cells.
        _, maxima = g.op("MaxPool", logits, kernel_shape=[3, 3], pads=[1] * 4, outputs=2)
        cells = g.op("Range", g.i64(0), g.i64(plane), g.i64(1))
        grid = g.op("Reshape", cells, g.i64([1, 1, h, w]))
        keep = g.op("Equal", g.op("Mod", maxima, g.i64(plane)), grid)
    peaks = g.op("Where", keep, score, g.f32(0))
    scores, indices = g.op(
        "TopK", g.op("Flatten", peaks, axis=1), g.i64([count]), axis=1, outputs=2
    )
    cells = indices if onset else g.op("Mod", indices, g.i64(plane))
    col = g.op("Cast", g.op("Mod", cells, g.i64(w)), to=1)
    row = g.op("Cast", g.op("Div", cells, g.i64(w)), to=1)

    def gather(v):
        return g.op("GatherElements", g.op("Flatten", v, axis=1), cells, axis=1)

    def param(offset):
        return gather(g.op("Gather", dense, g.i64(classes + offset), axis=1))

    if onset:
        labels = gather(g.op("ArgMax", logits, axis=1, keepdims=0))
        base, limit = config["f_min"], config["f_max"]
        span = limit - base
        start = g.op("Mul", g.op("Div", col, g.f32(w)), g.f32(duration))
        low = g.op("Add", g.op("Mul", g.op("Div", row, g.f32(h)), g.f32(span)), g.f32(base))
        dt = g.op("Div", g.op("Relu", param(1)), g.f32(w / duration))
        df = g.op("Div", g.op("Relu", param(2)), g.f32(h / span))
        end = g.op("Min", g.op("Add", start, dt), g.f32(duration))
        high = g.op("Min", g.op("Add", low, df), g.f32(limit))
    else:
        labels = g.op("Div", indices, g.i64(plane))

        def extent(offset):
            size = g.op("Clip", param(offset), g.f32(-10), g.f32(10))
            return g.op("Mul", g.op("Exp", size), g.f32(0.5))

        t = g.op("Add", col, g.op("Sigmoid", param(0)))
        y = g.op("Add", row, g.op("Sigmoid", param(1)))
        dt, df = extent(2), extent(3)
        start = g.op("Max", g.op("Mul", g.op("Sub", t, dt), g.f32(duration / w)), g.f32(0))
        end = g.op("Min", g.op("Mul", g.op("Add", t, dt), g.f32(duration / w)), g.f32(duration))
        low = _frequency_edges(g, g.op("Sub", y, df), h, config)
        high = _frequency_edges(g, g.op("Add", y, df), h, config)

    return count, scores, labels, start, end, low, high


def detections(g, dense, spec, info):
    """Return fixed-size [N, K] outputs in score order. Ignore zero-score slots."""
    decode = _yolo11 if spec["architecture"] in ("yolo11n", "yolo11s") else _peaks
    count, scores, labels, start, end, low, high = decode(g, dense, spec, info)

    # Apply the window limit before rejecting empty boxes, as in native inference.
    valid = g.op("And", g.op("Less", start, end), g.op("Less", low, high))
    scores = g.op("Where", valid, scores, g.f32(0))
    scores, order = g.op("TopK", scores, g.i64([count]), axis=1, outputs=2)
    outputs = {"scores": scores}
    for name, value in (
        ("class_id", labels),
        ("start_time", start),
        ("end_time", end),
        ("low_freq", low),
        ("high_freq", high),
    ):
        outputs[name] = g.op("GatherElements", value, order, axis=1)
    return outputs
