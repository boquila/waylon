"""ONNX opset 17 graph for the single-channel MBConv encoders."""

import numpy as np


def efficientnet(g, x, spec):
    """Return NCHW features, pooled embeddings and optional prototype logits."""
    repeats = {
        "efficientnet-b0": [1, 2, 2, 3, 3, 4, 1],
        "efficientnet-b3": [2, 3, 3, 5, 5, 6, 2],
    }[spec["architecture"]]
    root = "encoder.efficientnet."

    def silu(v):
        return g.op("Mul", v, g.op("Sigmoid", v))

    def conv(v, name, stride=1, depthwise=False, activate=True):
        path = root + name + "."
        weight = path + "conv.weight"
        groups = g.shape(weight)[0] if depthwise else 1
        v = g.op(
            "Conv",
            v,
            g.param(weight),
            strides=[stride, stride],
            auto_pad="SAME_UPPER" if depthwise else "VALID",
            group=groups,
        )
        stats = [
            g.param(path + "bn." + suffix)
            for suffix in ("gamma", "beta", "running_mean", "running_var")
        ]
        v = g.op("BatchNormalization", v, *stats, epsilon=1e-5)
        return silu(v) if activate else v

    def linear(v, name):
        path = root + name + "."
        y = g.op("MatMul", v, g.param(path + "weight"))
        return g.op("Add", y, g.param(path + "bias"))

    x = conv(x, "stem", stride=2)
    index = 0
    for stage, count in enumerate(repeats):
        for repeat in range(count):
            prefix = f"blocks.{index}."
            old = x
            stride = 2 if not repeat and stage in (1, 2, 3, 5) else 1
            if stage:
                x = conv(x, prefix + "expand")
            x = conv(x, prefix + "depthwise", stride=stride, depthwise=True)
            pooled = g.op("ReduceMean", x, axes=[2, 3], keepdims=0)
            gate = silu(linear(pooled, prefix + "reduce"))
            gate = g.op("Sigmoid", linear(gate, prefix + "excite"))
            gate = g.op("Unsqueeze", gate, g.const(np.array([2, 3], np.int64)))
            x = conv(g.op("Mul", x, gate), prefix + "project", activate=False)
            if repeat:
                x = g.op("Add", x, old)
            index += 1

    spatial = conv(x, "top")
    embedding = g.op("ReduceMean", spatial, axes=[2, 3], keepdims=0)
    logits = _prototype_logits(g, spatial) if spec.get("prototypes") else None
    return spatial, embedding, logits


def _prototype_logits(g, spatial):
    """Reduce over locations first, then mix prototypes within each class."""
    axes = g.const(np.array([2], np.int64))
    channels, _ = g.shape("prototypes.weight")
    classes, count = g.shape("prototypes.scale")
    y = g.op("Transpose", spatial, perm=[0, 2, 3, 1])
    y = g.op("Reshape", y, g.const(np.array([0, -1, channels], np.int64)))
    norm2 = g.op("ReduceSum", g.op("Mul", y, y), axes, keepdims=1)
    norm2 = g.op("Max", norm2, g.const(np.array(1e-24, np.float32)))
    norm = g.op("Add", g.op("Sqrt", norm2), g.const(np.array(1e-5, np.float32)))
    y = g.op("MatMul", g.op("Div", y, norm), g.param("prototypes.weight"))
    peaks = g.op("ReduceMax", y, axes=[1], keepdims=0)
    peaks = g.op("Reshape", peaks, g.const(np.array([0, classes, count], np.int64)))
    mix = g.op("Mul", peaks, g.param("prototypes.scale"))
    return g.op(
        "Add", g.op("ReduceSum", mix, axes, keepdims=0), g.param("prototypes.bias")
    )
