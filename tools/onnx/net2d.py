"""ONNX opset 17 graph for Net2d, including the dense raw prediction maps."""

import numpy as np


def net2d(g, x, spec):
    """Return NCHW features, pooled embeddings and the two concatenated heads."""
    root = "encoder.net2d."
    bins = spec["audio"]["n_bins"]

    def ints(values):
        return g.const(np.asarray(values, np.int64))

    def conv(v, name, same=True):
        path = root + name + "."
        return g.op(
            "Conv",
            v,
            g.param(path + "weight"),
            g.param(path + "bias"),
            pads=[int(same)] * 4,
        )

    def coordinates(v, height):
        grid = np.linspace(-1, 1, height, dtype=np.float32)[None, None, :, None]
        batch = g.op("Shape", v, end=1)
        spatial = g.op("Shape", v, start=2)
        shape = g.op("Concat", batch, ints([1]), spatial, axis=0)
        coord = g.op("Expand", g.const(grid), shape)
        return g.op("Concat", v, coord, axis=1)

    def linear(v, name):
        path = root + "attention." + name + "."
        y = g.op("MatMul", v, g.param(path + "weight"))
        return g.op("Add", y, g.param(path + "bias"))

    def transpose(v):
        return g.op("Transpose", v, perm=[0, 2, 1])

    # Net2d uses a fixed 128 by 500 grid. Time is padded to 504 for pooling.
    x = g.op("Pad", x, ints([0, 0, 0, 0, 0, 0, 0, 4]))
    skips = []
    for i in range(3):
        name = f"down.{i}."
        x = conv(coordinates(x, bins >> i), name + "conv")
        x = g.op("MaxPool", x, kernel_shape=[2, 2], strides=[2, 2])
        stats = [
            g.param(root + name + "norm." + field)
            for field in ("gamma", "beta", "running_mean", "running_var")
        ]
        x = g.op("Relu", g.op("BatchNormalization", x, *stats, epsilon=1e-5))
        if i < 2:
            skips.append(x)

    x = g.op("Relu", conv(x, "context"))
    vertical = g.op("Relu", conv(x, "vertical", same=False))
    sequence = transpose(g.op("Squeeze", vertical, ints([2])))
    key = linear(sequence, "key")
    query = linear(sequence, "query")
    value = linear(sequence, "value")
    logits = g.op("MatMul", key, transpose(query))
    scaled = g.op("Div", logits, g.const(np.asarray(256.0, np.float32)))
    weights = g.op("Softmax", scaled, axis=1)
    mixed = transpose(g.op("MatMul", transpose(value), weights))
    context = transpose(linear(mixed, "project"))
    x = g.op("Add", x, g.op("Unsqueeze", context, ints([2])))

    scale = g.const(np.asarray([1, 1, 2, 2], np.float32))
    for i in range(3):
        if i:
            x = g.op("Add", x, skips.pop())
        x = g.op("Resize", x, "", scale, mode="linear", coordinate_transformation_mode="half_pixel")
        x = g.op("Relu", conv(coordinates(x, bins >> (2 - i)), f"up.{i}"))

    x = g.op("Relu", conv(x, "refine"))
    spatial = g.op("Slice", x, ints([0]), ints([500]), ints([3]))
    embedding = g.op("ReduceMean", spatial, axes=[2, 3], keepdims=0)
    logits = conv(spatial, "classifier", same=False)
    size = conv(spatial, "size", same=False)
    return spatial, embedding, g.op("Concat", logits, size, axis=1)
