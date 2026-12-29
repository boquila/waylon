"""ONNX network for two stacked 96 × 511 spectrograms."""

import numpy as np
from compact import norm
from efficientnet import _silu


def _normalized(g, x, path, **options):
    x = g.op("Conv", x, g.param(path + ".conv.weight"), **options)
    return norm(g, x, path + ".bn", epsilon=0.001)


def efficientnet_dual(g, x, spec):
    root = "encoder.efficientnet_dual."
    x = g.op("Reshape", x, g.const(np.array([0, 2, 96, 511], np.int64)))
    exponents = g.op("Sigmoid", g.op("Neg", g.param(root + "magnitude_scaling")))
    exponents = g.op("Reshape", exponents, g.const(np.array([1, 2, 1, 1], np.int64)))
    x = g.op("Pow", x, exponents)
    x = g.op("Gather", x, g.const(np.arange(95, -1, -1, dtype=np.int64)), axis=2)
    x = norm(g, x, root + "input_norm", epsilon=0.001)
    x = _normalized(g, x, root + "stem", strides=[2, 2], auto_pad="SAME_UPPER")
    x = g.op("Relu", x)
    maximum = g.op("MaxPool", x, kernel_shape=[1, 2], strides=[1, 2])
    average = g.op("AveragePool", x, kernel_shape=[1, 2], strides=[1, 2])
    x = g.op(
        "Conv",
        g.op("Concat", maximum, average, axis=1),
        g.param(root + "pool_mix.weight"),
        g.param(root + "pool_mix.bias"),
    )
    index = 0
    for stage, count in enumerate([3, 4, 5, 4]):
        for repeat in range(count):
            path = root + f"blocks.{index}."
            previous = x
            x = _silu(g, _normalized(g, x, path + "expand"))
            x = _normalized(
                g,
                x,
                path + "depthwise",
                strides=[1 if repeat else 2] * 2,
                pads=[1] * 4,
                group=g.shape(path + "depthwise.conv.weight")[0],
            )
            x = _silu(g, x)
            if stage:
                gate = g.op("ReduceMean", x, axes=[2, 3], keepdims=1)
                gate = _silu(g, g.op("Conv", gate, g.param(path + "se.reduce.weight")))
                gate = g.op("Conv", gate, g.param(path + "se.excite.weight"))
                x = g.op("Mul", x, g.op("Sigmoid", gate))
            x = g.op("Conv", x, g.param(path + "project.weight"))
            if repeat:
                x = g.op("Add", x, previous)
            index += 1
    x = g.op("Relu", norm(g, x, root + "post_norm", epsilon=0.001))
    spatial = g.op("Relu", _normalized(g, x, root + "top"))
    pooled = g.op("ReduceMean", spatial, axes=[2, 3], keepdims=0)
    return spatial, pooled, None
