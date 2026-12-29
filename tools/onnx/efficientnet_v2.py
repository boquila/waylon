"""ONNX opset 17 export of EfficientNetV2-S and its three pooling heads."""

import numpy as np
from compact import linear
from efficientnet import conv_norm, mbconv


def _flip_frequency(g, x):
    args = [
        g.const(np.array([v], np.int64)) for v in (-1, np.iinfo(np.int64).min, 2, -1)
    ]
    return g.op("Slice", x, *args)


def _scalar(g, value):
    return g.const(np.array(value, np.float32))


def _gem(g, x, path, axes):
    limit, peak = (7.4, 3.5) if len(axes) == 2 else (5.0, 10.0)
    one = _scalar(g, 1)
    tiny = _scalar(g, 2**-14)
    power = g.op("Clip", g.param(path + ".power"), one, _scalar(g, limit))
    x = g.op("Clip", x, _scalar(g, 1e-6), _scalar(g, peak))
    maximum = g.op("ReduceMax", x, axes=axes, keepdims=1)
    maximum = g.op("Max", maximum, tiny)
    ratio = g.op("Clip", g.op("Div", x, maximum), tiny, one)
    values = g.op("Exp", g.op("Mul", g.op("Log", ratio), power))
    mean = g.op("ReduceMean", values, axes=axes, keepdims=1)
    return g.op("Mul", maximum, g.op("Exp", g.op("Div", g.op("Log", mean), power)))


def _attention(g, x, path, axis):
    y = _gem(g, x, path + ".pool", [axis])
    y = g.op("Squeeze", y, g.const(np.array([axis], np.int64)))
    attrs = {"kernel_shape": [3], "strides": [1], "pads": [1, 1]}
    maximum = g.op("MaxPool", y, **attrs)
    average = g.op("AveragePool", y, count_include_pad=1, **attrs)
    y = g.op("Transpose", g.op("Add", maximum, average), perm=[0, 2, 1])
    y = g.op("Relu", linear(g, y, path + ".projection"))
    scores = linear(g, y, path + ".attention")
    scores = g.op("Clip", scores, _scalar(g, -10), _scalar(g, 10))
    weights = g.op("Softmax", scores, axis=1)
    logits = linear(g, y, path + ".classifier")
    return g.op(
        "ReduceSum",
        g.op("Mul", weights, logits),
        g.const(np.array([1], np.int64)),
        keepdims=0,
    )


def efficientnet_v2(g, x, spec):
    """Map the ascending single-channel image to spatial, global and task outputs."""
    root = "encoder.efficientnet_v2."
    mean = g.const(np.array([0.5, 0.4, 0.3], np.float32).reshape(1, 3, 1, 1))
    std = g.const(np.array([0.5, 0.3, 0.1], np.float32).reshape(1, 3, 1, 1))
    x = g.op("Div", g.op("Sub", _flip_frequency(g, x), mean), std)
    x = conv_norm(g, x, root + "stem", stride=2, same=True)
    for i in range(10):
        path = root + f"fused.{i}"
        old = x
        x = conv_norm(
            g, x, path + ".spatial", stride=2 if i in (2, 6) else 1, same=True
        )
        if i >= 2:
            x = conv_norm(g, x, path + ".project", activate=False)
        if i not in (2, 6):
            x = g.op("Add", x, old)
    for i in range(30):
        stride = 2 if i in (0, 15) else 1
        x = mbconv(g, x, root + f"blocks.{i}", stride, True, i not in (0, 6, 15))
    spatial = _flip_frequency(g, conv_norm(g, x, root + "top"))
    embedding = g.op("Flatten", _gem(g, spatial, root + "pool", [2, 3]), axis=1)
    if spec["task"] not in ("tag", "classify"):
        return spatial, embedding, None
    global_logits = linear(g, embedding, "multihead.global")
    time = _attention(g, spatial, "multihead.time_pool", 3)
    frequency = _attention(g, spatial, "multihead.frequency_pool", 2)
    logits = g.op("Mul", global_logits, _scalar(g, 0.4))
    for values, weight in [(time, 0.35), (frequency, 0.25)]:
        logits = g.op("Add", logits, g.op("Mul", values, _scalar(g, weight)))
    return spatial, embedding, logits
