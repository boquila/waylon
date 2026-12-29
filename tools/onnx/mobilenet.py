"""MobileNet V1 with TensorFlow SAME padding and shifted batch normalization."""

from compact import norm


def mobilenet(g, x):
    for i in range(27):
        path = f"encoder.mobilenet.layers.{i}"
        weight = path + ".conv.weight"
        # Stem and first depthwise layer in each widening stage (128 ... 1024).
        stride = 2 if i in (0, 3, 7, 11, 23) else 1
        groups = g.shape(weight)[0] if i % 2 else 1
        x = g.op(
            "Conv",
            x,
            g.param(weight),
            strides=[stride, stride],
            auto_pad="SAME_UPPER",
            group=groups,
        )
        x = g.op("Relu", norm(g, x, path + ".bn", epsilon=1e-4))
    return x
