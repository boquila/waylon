"""ONNX network for two stacked 96 × 511 spectrograms."""

import numpy as np


def _normalized(g, x, path, **options):
    x = g.op("Conv", x, g.param(path + ".conv.weight"), **options)
    return g.batch_norm(x, path + ".bn", epsilon=0.001)


def efficientnet_dual(g, x):
    root = "encoder.efficientnet_dual."
    x = g.op("Reshape", x, g.i64([0, 2, 96, 511]))
    exponents = g.op("Sigmoid", g.op("Neg", g.param(root + "magnitude_scaling")))
    exponents = g.op("Reshape", exponents, g.i64([1, 2, 1, 1]))
    x = g.op("Pow", x, exponents)
    x = g.op("Gather", x, g.i64(np.arange(95, -1, -1)), axis=2)
    x = g.batch_norm(x, root + "input_norm", epsilon=0.001)
    x = _normalized(g, x, root + "stem", strides=[2, 2], auto_pad="SAME_UPPER")
    x = g.op("Relu", x)
    maximum = g.op("MaxPool", x, kernel_shape=[1, 2], strides=[1, 2])
    average = g.op("AveragePool", x, kernel_shape=[1, 2], strides=[1, 2])
    x = g.conv_bias(g.op("Concat", maximum, average, axis=1), root + "pool_mix")
    index = 0
    for stage, count in enumerate([3, 4, 5, 4]):
        for repeat in range(count):
            path = root + f"blocks.{index}."
            previous = x
            x = g.silu(_normalized(g, x, path + "expand"))
            x = _normalized(
                g,
                x,
                path + "depthwise",
                strides=[1 if repeat else 2] * 2,
                pads=[1] * 4,
                group=g.shape(path + "depthwise.conv.weight")[0],
            )
            x = g.silu(x)
            if stage:
                gate = g.op("ReduceMean", x, axes=[2, 3], keepdims=1)
                gate = g.silu(g.op("Conv", gate, g.param(path + "se.reduce.weight")))
                gate = g.op("Conv", gate, g.param(path + "se.excite.weight"))
                x = g.op("Mul", x, g.op("Sigmoid", gate))
            x = g.op("Conv", x, g.param(path + "project.weight"))
            if repeat:
                x = g.op("Add", x, previous)
            index += 1
    x = g.op("Relu", g.batch_norm(x, root + "post_norm", epsilon=0.001))
    spatial = g.op("Relu", _normalized(g, x, root + "top"))
    pooled = g.spatial_mean(spatial)
    return spatial, pooled, None
