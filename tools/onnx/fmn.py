"""MobileNetV3 encoders and the EfficientAT clip classifier."""

import numpy as np
from compact import linear, norm


def _conv(g, x, path, stride=(1, 1), depthwise=False):
    key = path + ".conv.weight"
    out, _, kernel, _ = g.shape(key)
    x = g.op(
        "Conv",
        x,
        g.param(key),
        strides=list(stride),
        pads=[kernel // 2] * 4,
        group=out if depthwise else 1,
    )
    return norm(g, x, path + ".bn", epsilon=0.001)


def fmn(g, x, spec):
    efficient_at = spec["architecture"] in ("mn04", "mn10")
    root = "encoder.fmn."
    x = g.op("HardSwish", _conv(g, x, root + "stem", (2, 2)))
    channels = g.shape(root + "stem.conv.weight")[0]
    for i in range(15):
        path = root + f"blocks.{i}."
        activate = "Relu" if i < 6 else "HardSwish"
        previous = x
        if i:
            x = g.op(activate, _conv(g, x, path + "expand"))
        if efficient_at:
            stride = (2, 2) if i in (1, 3, 6, 12) else (1, 1)
        else:
            stride = (2 if i in (1, 2, 5, 7, 10, 14) else 1, 2 if i == 1 else 1)
        x = g.op(activate, _conv(g, x, path + "depthwise", stride, depthwise=True))
        if 3 <= i <= 5 or i >= 10:
            pooled = g.op("ReduceMean", x, axes=[2, 3], keepdims=0)
            gate = g.op("Relu", linear(g, pooled, path + "se.reduce"))
            gate = g.op("Sigmoid", linear(g, gate, path + "se.excite"))
            gate = g.op("Unsqueeze", gate, g.const(np.array([2, 3], np.int64)))
            x = g.op("Mul", x, gate)
        x = _conv(g, x, path + "project")
        output = g.shape(path + "project.conv.weight")[0]
        if stride == (1, 1) and output == channels:
            x = g.op("Add", previous, x)
        channels = output
    spatial = g.op("HardSwish", _conv(g, x, root + "top"))
    pooled = g.op("ReduceMean", spatial, axes=[2, 3], keepdims=0)
    raw = None
    if efficient_at and spec["task"] in ("tag", "classify"):
        hidden = g.op("HardSwish", linear(g, pooled, "classifier_hidden"))
        raw = linear(g, hidden, "classifier")
    return spatial, pooled, raw
