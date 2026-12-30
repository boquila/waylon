"""ONNX opset 17 graph for Net2d, including the dense raw prediction maps."""

import numpy as np


def net2d(g, x, spec):
    """Return NCHW features, pooled embeddings and the two concatenated heads."""
    root = "encoder.net2d."
    bins = spec["audio"]["n_bins"]

    def conv(v, name, same=True):
        return g.conv_bias(v, root + name, pads=[int(same)] * 4)

    def coordinates(v, height):
        grid = np.linspace(-1, 1, height, dtype=np.float32)[None, None, :, None]
        batch = g.op("Shape", v, end=1)
        spatial = g.op("Shape", v, start=2)
        shape = g.op("Concat", batch, g.i64([1]), spatial, axis=0)
        coord = g.op("Expand", g.const(grid), shape)
        return g.op("Concat", v, coord, axis=1)

    def transpose(v):
        return g.op("Transpose", v, perm=[0, 2, 1])

    # Net2d uses a fixed 128 by 500 grid. Time is padded to 504 for pooling.
    x = g.op("Pad", x, g.i64([0, 0, 0, 0, 0, 0, 0, 4]))
    skips = []
    for i in range(3):
        name = f"down.{i}."
        x = conv(coordinates(x, bins >> i), name + "conv")
        x = g.op("MaxPool", x, kernel_shape=[2, 2], strides=[2, 2])
        x = g.op("Relu", g.batch_norm(x, root + name + "norm"))
        if i < 2:
            skips.append(x)

    x = g.op("Relu", conv(x, "context"))
    vertical = g.op("Relu", conv(x, "vertical", same=False))
    sequence = transpose(g.op("Squeeze", vertical, g.i64([2])))
    attention = root + "attention."
    key = g.linear(sequence, attention + "key")
    query = g.linear(sequence, attention + "query")
    value = g.linear(sequence, attention + "value")
    logits = g.op("MatMul", key, transpose(query))
    scaled = g.op("Div", logits, g.f32(256.0))
    weights = g.op("Softmax", scaled, axis=1)
    mixed = transpose(g.op("MatMul", transpose(value), weights))
    context = transpose(g.linear(mixed, attention + "project"))
    x = g.op("Add", x, g.op("Unsqueeze", context, g.i64([2])))

    scale = g.f32([1, 1, 2, 2])
    for i in range(3):
        if i:
            x = g.op("Add", x, skips.pop())
        x = g.op("Resize", x, "", scale, mode="linear", coordinate_transformation_mode="half_pixel")
        x = g.op("Relu", conv(coordinates(x, bins >> (2 - i)), f"up.{i}"))

    x = g.op("Relu", conv(x, "refine"))
    spatial = g.slice(x, 0, 500, axis=3)
    embedding = g.spatial_mean(spatial)
    logits = conv(spatial, "classifier", same=False)
    size = conv(spatial, "size", same=False)
    return spatial, embedding, g.op("Concat", logits, size, axis=1)
