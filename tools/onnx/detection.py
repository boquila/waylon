"""Single-window peak detection for ONNX opset 17, before recording-level NMS."""

import numpy as np


def _frequency_edges(g, cells, height, config):
    """Convert vertical cell edges to Hz like AudioConfig.unit_to_hz."""

    def const(x):
        return g.const(np.asarray(x, np.float32))

    low = config["f_min"]
    high = config["f_max"] or config["sample_rate"] / 2
    ratio = g.op("Div", cells, const(height))
    ratio = g.op("Clip", ratio, const(0), const(1))

    def interval(start, end):
        return g.op("Add", const(start), g.op("Mul", ratio, const(end - start)))

    if config["scale"] == "linear":
        hz = interval(low, high)
    elif config["scale"] == "mel":
        mel = interval(np.log1p(low / 700), np.log1p(high / 700))
        hz = g.op("Mul", const(700), g.op("Sub", g.op("Exp", mel), const(1)))
    elif config["scale"] == "slaney":
        step = np.log(6.4) / 27

        def slaney(f):
            return 0.015 * f if f <= 1000 else 15 + np.log(f / 1000) / step

        mel = interval(slaney(low), slaney(high))
        linear = g.op("Div", mel, const(0.015))
        exponent = g.op("Mul", g.op("Sub", mel, const(15)), const(step))
        logarithmic = g.op("Mul", const(1000), g.op("Exp", exponent))
        hz = g.op("Where", g.op("LessOrEqual", mel, const(15)), linear, logarithmic)
    else:
        raise ValueError(f"unknown frequency scale {config['scale']}")
    return g.op("Clip", hz, const(low), const(high))


def detections(g, dense, spec, info):
    """Return fixed-size [N, K] outputs in score order. Ignore zero-score slots."""
    config = spec["audio"]
    onset = spec["architecture"] == "net2d"
    classes = len(spec["class_names"])
    duration = info["samples"] / config["sample_rate"]
    stride = 1 if onset else 2
    h, w = config["n_bins"] // stride, info["frames"] // stride
    plane = h * w
    count = min(50, plane) if onset else min(300, plane * classes)

    def i(x):
        return g.const(np.asarray(x, np.int64))

    def f(x):
        return g.const(np.asarray(x, np.float32))

    def prefix(v, n):
        return g.op("Slice", v, i([0]), i([n]), i([1]))

    def topk(v):
        return g.op("TopK", v, i([count]), axis=1, largest=1, sorted=1, outputs=2)

    if onset:
        logits = prefix(dense, classes + 1)
        foreground = prefix(g.op("Softmax", logits, axis=1), classes)
        score = g.op("ReduceSum", foreground, i([1]), keepdims=1)
        pooled = g.op("MaxPool", score, kernel_shape=[9, 9], pads=[4] * 4)
        keep = g.op("Equal", pooled, score)
    else:
        logits = prefix(dense, classes)
        score = g.op("Sigmoid", logits)
        # Compare indices in raw logit space. On a plateau the first maximum
        # in row-major order wins, even if sigmoid saturates at adjacent cells.
        _, maxima = g.op("MaxPool", logits, kernel_shape=[3, 3], pads=[1] * 4, outputs=2)
        cells = g.op("Range", i(0), i(plane), i(1))
        grid = g.op("Reshape", cells, i([1, 1, h, w]))
        keep = g.op("Equal", g.op("Mod", maxima, i(plane)), grid)
    peaks = g.op("Where", keep, score, f(0))
    scores, indices = topk(g.op("Flatten", peaks, axis=1))
    cells = indices if onset else g.op("Mod", indices, i(plane))
    col = g.op("Cast", g.op("Mod", cells, i(w)), to=1)
    row = g.op("Cast", g.op("Div", cells, i(w)), to=1)

    def gather(v):
        return g.op("GatherElements", g.op("Flatten", v, axis=1), cells, axis=1)

    def param(offset):
        return gather(g.op("Gather", dense, i(classes + offset), axis=1))

    if onset:
        labels = gather(g.op("ArgMax", foreground, axis=1, keepdims=0))
        base, limit = config["f_min"], config["f_max"]
        span = limit - base
        start = g.op("Mul", g.op("Div", col, f(w)), f(duration))
        low = g.op("Add", g.op("Mul", g.op("Div", row, f(h)), f(span)), f(base))
        dt = g.op("Div", g.op("Relu", param(1)), f(w / duration))
        df = g.op("Div", g.op("Relu", param(2)), f(h / span))
        end = g.op("Min", g.op("Add", start, dt), f(duration))
        high = g.op("Min", g.op("Add", low, df), f(limit))
    else:
        labels = g.op("Div", indices, i(plane))

        def extent(offset):
            size = g.op("Clip", param(offset), f(-10), f(10))
            return g.op("Mul", g.op("Exp", size), f(0.5))

        t = g.op("Add", col, g.op("Sigmoid", param(0)))
        y = g.op("Add", row, g.op("Sigmoid", param(1)))
        dt, df = extent(2), extent(3)
        start = g.op("Max", g.op("Mul", g.op("Sub", t, dt), f(duration / w)), f(0))
        end = g.op("Min", g.op("Mul", g.op("Add", t, dt), f(duration / w)), f(duration))
        low = _frequency_edges(g, g.op("Sub", y, df), h, config)
        high = _frequency_edges(g, g.op("Add", y, df), h, config)

    # Apply the peak limit before rejecting empty boxes, as in native inference.
    valid = g.op("And", g.op("Less", start, end), g.op("Less", low, high))
    scores, order = topk(g.op("Where", valid, scores, f(0)))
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
