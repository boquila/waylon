"""EfficientNet B0, B3 and V2-S encoders and pooling heads."""

import numpy as np


def _conv_norm(g, x, path, stride=1, same=False, depthwise=False, activate=True):
    """Convolution and normalization shared by both EfficientNet generations."""
    padding = "SAME_UPPER" if same or depthwise else "VALID"
    x = g.conv_bn(x, path, [stride, stride], depthwise=depthwise, auto_pad=padding, epsilon=1e-5)
    return g.silu(x) if activate else x


def _mbconv(g, x, path, stride, expand, residual):
    """Inverted bottleneck with squeeze-and-excitation."""
    old = x
    if expand:
        x = _conv_norm(g, x, path + ".expand")
    x = _conv_norm(g, x, path + ".depthwise", stride=stride, depthwise=True)
    pooled = g.spatial_mean(x)
    gate = g.silu(g.linear(pooled, path + ".reduce"))
    gate = g.op("Sigmoid", g.linear(gate, path + ".excite"))
    gate = g.op("Unsqueeze", gate, g.i64([2, 3]))
    x = _conv_norm(g, g.op("Mul", x, gate), path + ".project", activate=False)
    return g.op("Add", x, old) if residual else x


def efficientnet(g, x, spec):
    """Return NCHW features, pooled embeddings and optional prototype logits."""
    repeats = {
        "efficientnet-b0": [1, 2, 2, 3, 3, 4, 1],
        "efficientnet-b3": [2, 3, 3, 5, 5, 6, 2],
    }[spec["architecture"]]
    root = "encoder.efficientnet."

    x = _conv_norm(g, x, root + "stem", stride=2)
    index = 0
    for stage, count in enumerate(repeats):
        for repeat in range(count):
            stride = 2 if not repeat and stage in (1, 2, 3, 5) else 1
            x = _mbconv(g, x, root + f"blocks.{index}", stride, stage > 0, repeat > 0)
            index += 1

    spatial = _conv_norm(g, x, root + "top")
    embedding = g.spatial_mean(spatial)
    logits = _prototype_logits(g, spatial) if spec.get("prototypes") else None
    return spatial, embedding, logits


def _prototype_logits(g, spatial):
    """Reduce over locations first, then mix prototypes within each class."""
    axes = g.i64([2])
    channels, _ = g.shape("prototypes.weight")
    classes, count = g.shape("prototypes.scale")
    y = g.op("Transpose", spatial, perm=[0, 2, 3, 1])
    y = g.op("Reshape", y, g.i64([0, -1, channels]))
    norm2 = g.op("ReduceSum", g.op("Mul", y, y), axes, keepdims=1)
    norm2 = g.op("Max", norm2, g.f32(1e-24))
    norm = g.op("Add", g.op("Sqrt", norm2), g.f32(1e-5))
    y = g.op("MatMul", g.op("Div", y, norm), g.param("prototypes.weight"))
    peaks = g.op("ReduceMax", y, axes=[1], keepdims=0)
    peaks = g.op("Reshape", peaks, g.i64([0, classes, count]))
    mix = g.op("Mul", peaks, g.param("prototypes.scale"))
    return g.op("Add", g.op("ReduceSum", mix, axes, keepdims=0), g.param("prototypes.bias"))


def _flip_frequency(g, x):
    args = [g.i64([v]) for v in (-1, np.iinfo(np.int64).min, 2, -1)]
    return g.op("Slice", x, *args)


def _gem(g, x, path, axes):
    limit, peak = (7.4, 3.5) if len(axes) == 2 else (5.0, 10.0)
    one = g.f32(1)
    tiny = g.f32(2**-14)
    power = g.op("Clip", g.param(path + ".power"), one, g.f32(limit))
    x = g.op("Clip", x, g.f32(1e-6), g.f32(peak))
    maximum = g.op("ReduceMax", x, axes=axes, keepdims=1)
    maximum = g.op("Max", maximum, tiny)
    ratio = g.op("Clip", g.op("Div", x, maximum), tiny, one)
    values = g.op("Exp", g.op("Mul", g.op("Log", ratio), power))
    mean = g.op("ReduceMean", values, axes=axes, keepdims=1)
    return g.op("Mul", maximum, g.op("Exp", g.op("Div", g.op("Log", mean), power)))


def _attention(g, x, path, axis):
    y = _gem(g, x, path + ".pool", [axis])
    y = g.op("Squeeze", y, g.i64([axis]))
    attrs = {"kernel_shape": [3], "strides": [1], "pads": [1, 1]}
    maximum = g.op("MaxPool", y, **attrs)
    average = g.op("AveragePool", y, count_include_pad=1, **attrs)
    y = g.op("Transpose", g.op("Add", maximum, average), perm=[0, 2, 1])
    y = g.op("Relu", g.linear(y, path + ".projection"))
    scores = g.linear(y, path + ".attention")
    scores = g.op("Clip", scores, g.f32(-10), g.f32(10))
    weights = g.op("Softmax", scores, axis=1)
    logits = g.linear(y, path + ".classifier")
    return g.op("ReduceSum", g.op("Mul", weights, logits), g.i64([1]), keepdims=0)


def efficientnet_v2(g, x, spec):
    """Map the ascending single-channel image to spatial, global and task outputs."""
    root = "encoder.efficientnet_v2."
    mean = g.const(np.array([0.5, 0.4, 0.3], np.float32).reshape(1, 3, 1, 1))
    std = g.const(np.array([0.5, 0.3, 0.1], np.float32).reshape(1, 3, 1, 1))
    x = g.op("Div", g.op("Sub", _flip_frequency(g, x), mean), std)
    x = _conv_norm(g, x, root + "stem", stride=2, same=True)
    for i in range(10):
        path = root + f"fused.{i}"
        old = x
        x = _conv_norm(g, x, path + ".spatial", stride=2 if i in (2, 6) else 1, same=True)
        if i >= 2:
            x = _conv_norm(g, x, path + ".project", activate=False)
        if i not in (2, 6):
            x = g.op("Add", x, old)
    for i in range(30):
        stride = 2 if i in (0, 15) else 1
        x = _mbconv(g, x, root + f"blocks.{i}", stride, True, i not in (0, 6, 15))
    spatial = _flip_frequency(g, _conv_norm(g, x, root + "top"))
    embedding = g.op("Flatten", _gem(g, spatial, root + "pool", [2, 3]), axis=1)
    if spec["task"] not in ("tag", "classify"):
        return spatial, embedding, None
    global_logits = g.linear(embedding, "multihead.global")
    time = _attention(g, spatial, "multihead.time_pool", 3)
    frequency = _attention(g, spatial, "multihead.frequency_pool", 2)
    logits = g.op("Mul", global_logits, g.f32(0.4))
    for values, weight in [(time, 0.35), (frequency, 0.25)]:
        logits = g.op("Add", logits, g.op("Mul", values, g.f32(weight)))
    return spatial, embedding, logits
