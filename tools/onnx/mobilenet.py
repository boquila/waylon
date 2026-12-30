"""MobileNet V1, frame-wise MobileNet V3 and EfficientAT encoders."""


def mobilenet(g, x):
    for i in range(27):
        path = f"encoder.mobilenet.layers.{i}"
        # Stem and first depthwise layer in each widening stage (128 ... 1024).
        stride = 2 if i in (0, 3, 7, 11, 23) else 1
        x = g.conv_bn(
            x, path, [stride, stride], depthwise=i % 2 == 1, auto_pad="SAME_UPPER", epsilon=1e-4
        )
        x = g.op("Relu", x)
    return x, g.spatial_mean(x), None


def fmn(g, x, spec):
    efficient_at = spec["architecture"] in ("mn04", "mn10")
    root = "encoder.fmn."
    x = g.op("HardSwish", g.conv_bn(x, root + "stem", (2, 2)))
    channels = g.shape(root + "stem.conv.weight")[0]
    for i in range(15):
        path = root + f"blocks.{i}."
        activate = "Relu" if i < 6 else "HardSwish"
        previous = x
        if i:
            x = g.op(activate, g.conv_bn(x, path + "expand"))
        if efficient_at:
            stride = (2, 2) if i in (1, 3, 6, 12) else (1, 1)
        else:
            stride = (2 if i in (1, 2, 5, 7, 10, 14) else 1, 2 if i == 1 else 1)
        x = g.op(activate, g.conv_bn(x, path + "depthwise", stride, depthwise=True))
        if 3 <= i <= 5 or i >= 10:
            pooled = g.spatial_mean(x)
            gate = g.op("Relu", g.linear(pooled, path + "se.reduce"))
            gate = g.op("Sigmoid", g.linear(gate, path + "se.excite"))
            gate = g.op("Unsqueeze", gate, g.i64([2, 3]))
            x = g.op("Mul", x, gate)
        x = g.conv_bn(x, path + "project")
        output = g.shape(path + "project.conv.weight")[0]
        if stride == (1, 1) and output == channels:
            x = g.op("Add", previous, x)
        channels = output
    spatial = g.op("HardSwish", g.conv_bn(x, root + "top"))
    pooled = g.spatial_mean(spatial)
    raw = None
    if efficient_at and spec["task"] in ("tag", "classify"):
        hidden = g.op("HardSwish", g.linear(pooled, "classifier_hidden"))
        raw = g.linear(hidden, "classifier")
    return spatial, pooled, raw
