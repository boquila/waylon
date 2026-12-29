"""ONNX opset 17 graph for the single-channel MBConv encoders."""

import numpy as np
from compact import linear, norm


def _silu(g, x):
    return g.op("Mul", x, g.op("Sigmoid", x))


def conv_norm(g, x, path, stride=1, same=False, depthwise=False, activate=True):
    """Convolution and normalization shared by both EfficientNet generations."""
    weight = path + ".conv.weight"
    x = g.op(
        "Conv",
        x,
        g.param(weight),
        strides=[stride, stride],
        auto_pad="SAME_UPPER" if same or depthwise else "VALID",
        group=g.shape(weight)[0] if depthwise else 1,
    )
    x = norm(g, x, path + ".bn")
    return _silu(g, x) if activate else x


def mbconv(g, x, path, stride, expand, residual):
    """Inverted bottleneck with squeeze-and-excitation."""
    old = x
    if expand:
        x = conv_norm(g, x, path + ".expand")
    x = conv_norm(g, x, path + ".depthwise", stride=stride, depthwise=True)
    pooled = g.op("ReduceMean", x, axes=[2, 3], keepdims=0)
    gate = _silu(g, linear(g, pooled, path + ".reduce"))
    gate = g.op("Sigmoid", linear(g, gate, path + ".excite"))
    gate = g.op("Unsqueeze", gate, g.const(np.array([2, 3], np.int64)))
    x = conv_norm(g, g.op("Mul", x, gate), path + ".project", activate=False)
    return g.op("Add", x, old) if residual else x


def efficientnet(g, x, spec):
    """Return NCHW features, pooled embeddings and optional prototype logits."""
    repeats = {
        "efficientnet-b0": [1, 2, 2, 3, 3, 4, 1],
        "efficientnet-b3": [2, 3, 3, 5, 5, 6, 2],
    }[spec["architecture"]]
    root = "encoder.efficientnet."

    x = conv_norm(g, x, root + "stem", stride=2)
    index = 0
    for stage, count in enumerate(repeats):
        for repeat in range(count):
            stride = 2 if not repeat and stage in (1, 2, 3, 5) else 1
            x = mbconv(g, x, root + f"blocks.{index}", stride, stage > 0, repeat > 0)
            index += 1

    spatial = conv_norm(g, x, root + "top")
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
