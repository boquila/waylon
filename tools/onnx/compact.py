"""ONNX operators for compact audio backbones, center maps and CNN6."""

import numpy as np


def norm(g, x, path, epsilon=1e-5):
    stats = [
        g.param(path + "." + name)
        for name in ("gamma", "beta", "running_mean", "running_var")
    ]
    return g.op("BatchNormalization", x, *stats, epsilon=epsilon)


def block(g, x, path, groups=1, activate=True):
    x = g.op("Conv", x, g.param(path + ".conv.weight"), auto_pad="SAME_UPPER", group=groups)
    x = norm(g, x, path + ".norm")
    return g.op("Relu", x) if activate else x


def linear(g, x, path):
    return g.op("Add", g.op("MatMul", x, g.param(path + ".weight")), g.param(path + ".bias"))


def frame_logits(g, grid):
    """Flatten channel and pooled frequency, preserving batch and time."""
    width = g.shape("classifier.weight")[0]
    sequence = g.op("Reshape", grid, g.const(np.array([0, width, -1], np.int64)))
    return linear(g, g.op("Transpose", sequence, perm=[0, 2, 1]), "classifier")


def halve(g, x):
    return g.op("AveragePool", x, kernel_shape=[2, 2], strides=[2, 2])


def compact(g, x, spec, info):
    arch = spec["architecture"]
    pyramid = []
    for index in range(3):
        prefix = f"encoder.compact.stages.{index}."
        if arch == "ds-cnn" and index:
            groups = g.shape(prefix + "depthwise.conv.weight")[0]
            x = block(g, x, prefix + "depthwise", groups)
        x = halve(g, block(g, x, prefix + "project"))
        if arch == "resnet":
            y = block(g, x, prefix + "residual.first")
            y = block(g, y, prefix + "residual.second", activate=False)
            x = g.op("Relu", g.op("Add", x, y))
        pyramid.append(x)

    # Reproduce adaptive frequency pooling on odd grids. Segment keeps time.
    temporal = spec["task"] == "segment"
    bands = spec["audio"]["n_bins"] // 8
    rows = []
    for i in range(4):
        start, stop = i * bands // 4, ((i + 1) * bands + 3) // 4
        args = [g.const(np.array([j], np.int64)) for j in (start, stop, 2)]
        part = g.op("Slice", x, *args)
        rows.append(g.op("ReduceMean", part, axes=[2] if temporal else [2, 3], keepdims=1))
    pooled = g.op("Concat", *rows, axis=2)
    if temporal:
        embedding = g.op("Flatten", g.op("ReduceMean", pooled, axes=[3], keepdims=0), axis=1)
        return x, embedding, frame_logits(g, pooled)
    embedding = g.op("Flatten", pooled, axis=1)
    if spec["task"] != "detect":
        return x, embedding, None

    y = x
    for name, skip in zip(("up_mid", "up_fine"), reversed(pyramid[:-1])):
        prefix = g.op("Shape", y, start=0, end=2)
        grid = g.op("Shape", skip, start=2)
        sizes = g.op("Concat", prefix, grid, axis=0)
        y = g.op(
            "Resize", y, "", "", sizes, mode="nearest",
            coordinate_transformation_mode="asymmetric", nearest_mode="floor",
        )
        y = block(g, g.op("Concat", y, skip, axis=1), "detector." + name)
    y = block(g, y, "detector.refine")
    heads = [
        g.op("Conv", y, g.param(f"detector.{name}.weight"), g.param(f"detector.{name}.bias"))
        for name in ("heat", "size")
    ]
    return x, embedding, g.op("Concat", *heads, axis=1)


def cnn6(g, x):
    x = g.op("Transpose", x, perm=[0, 2, 1, 3])
    x = norm(g, x, "encoder.cnn6.mel_norm")
    x = g.op("Transpose", x, perm=[0, 2, 1, 3])
    for i in range(4):
        x = halve(g, block(g, x, f"encoder.cnn6.blocks.{i}"))
    y = g.op("ReduceMean", x, axes=[2], keepdims=0)
    y = g.op("Add", *[g.op(op, y, axes=[2], keepdims=0) for op in ("ReduceMean", "ReduceMax")])
    return x, g.op("Relu", linear(g, y, "encoder.cnn6.dense")), None
