"""YOLO11 n/s spectrogram graph. Layer numbers follow Ultralytics' yolo11.yaml."""

import numpy as np

from compact import norm


def yolo11(g, x, info):
    root = "encoder.yolo11."

    def ints(values):
        return g.const(np.asarray(values, np.int64))

    def floats(values):
        return g.const(np.asarray(values, np.float32))

    def conv(v, name, stride=1, *, depthwise=False, activate=True):
        path = root + name
        weight = path + ".conv.weight"
        channels, _, kernel, _ = g.shape(weight)
        y = g.op(
            "Conv", v, g.param(weight), strides=[stride] * 2, pads=[kernel // 2] * 4,
            group=channels if depthwise else 1,
        )
        y = norm(g, y, path + ".bn", epsilon=0.001)
        return g.op("Mul", y, g.op("Sigmoid", y)) if activate else y

    def split(v, path):
        width = g.shape(root + path + ".cv1.conv.weight")[0] // 2
        return g.op("Split", conv(v, path + ".cv1"), ints([width, width]), axis=1, outputs=2)

    def cat(*values):
        return g.op("Concat", *values, axis=1)

    def bottleneck(v, path):
        y = conv(conv(v, path + ".cv1"), path + ".cv2")
        return g.op("Add", v, y)

    def c3k2(v, layer):
        path = f"model_{layer}"
        a, b = split(v, path)
        m = path + ".m"
        if layer in (6, 8, 22):
            y = conv(b, m + ".cv1")
            for j in range(2):
                y = bottleneck(y, f"{m}.m.{j}")
            y = conv(cat(y, conv(b, m + ".cv2")), m + ".cv3")
        else:
            y = bottleneck(b, m)
        return conv(cat(a, b, y), path + ".cv2")

    def attention(v):
        # C2PSA applies attention to half of the 8x8 backbone grid.
        a, b = split(v, "model_10")
        width = g.shape(root + "model_10.attn.pe.conv.weight")[0]
        qkv = conv(b, "model_10.attn.qkv", activate=False)
        qkv = g.op("Reshape", qkv, ints([0, width // 64, 128, 64]))
        q, k, value = g.op("Split", qkv, ints([32, 32, 64]), axis=2, outputs=3)
        q = g.op("Mul", q, floats(32 ** -0.5))
        scores = g.op("MatMul", g.op("Transpose", q, perm=[0, 1, 3, 2]), k)
        weights = g.op("Softmax", scores, axis=-1)
        mixed = g.op("MatMul", value, g.op("Transpose", weights, perm=[0, 1, 3, 2]))
        grid = ints([0, width, 8, 8])
        pe = conv(g.op("Reshape", value, grid), "model_10.attn.pe", depthwise=True, activate=False)
        y = g.op("Add", g.op("Reshape", mixed, grid), pe)
        b = g.op("Add", b, conv(y, "model_10.attn.proj", activate=False))
        y = conv(conv(b, "model_10.ffn.0"), "model_10.ffn.1", activate=False)
        return conv(cat(a, g.op("Add", b, y)), "model_10.cv2")

    def up(v):
        return g.op(
            "Resize", v, "", floats([1, 1, 2, 2]), mode="nearest",
            coordinate_transformation_mode="asymmetric", nearest_mode="floor",
        )

    def head(v, level):
        path = f"model_23.{level}."

        def output(y, name):
            prefix = root + path + name
            return g.op("Conv", y, g.param(prefix + ".weight"), g.param(prefix + ".bias"))

        box = conv(conv(v, path + "box_conv.0"), path + "box_conv.1")
        labels = v
        for j in range(4):
            labels = conv(labels, path + f"cls_conv.{j}", depthwise=j % 2 == 0)
        raw = cat(output(box, "bbox"), output(labels, "classifier"))
        return g.op("Reshape", raw, ints([0, 0, 1, -1]))

    # The detector sees high frequencies at the top. Casting clipped values
    # to integers gives the exact floor index, including 255 at full scale.
    x = g.op("Squeeze", x, ints([1]))
    x = g.op("Gather", x, ints(np.arange(255, -1, -1)), axis=1)
    indices = g.op("Clip", g.op("Mul", x, floats(256)), floats(0), floats(255))
    colors = np.asarray(info["inferno"], np.float32) / np.float32(255)
    image = g.op("Gather", floats(colors), g.op("Cast", indices, to=7), axis=0)
    x = g.op("Transpose", image, perm=[0, 3, 1, 2])

    x = conv(conv(x, "model_0", 2), "model_1", 2)
    p3 = c3k2(conv(c3k2(x, 2), "model_3", 2), 4)
    p4 = c3k2(conv(p3, "model_5", 2), 6)
    p5 = c3k2(conv(p4, "model_7", 2), 8)
    # SPPF in the released graph has no activation before max pooling.
    pools = [conv(p5, "model_9.cv1", activate=False)]
    for _ in range(3):
        pools.append(g.op("MaxPool", pools[-1], kernel_shape=[5, 5], pads=[2] * 4))
    p5 = attention(conv(cat(*pools), "model_9.cv2"))
    spatial = g.op("Gather", p5, ints(np.arange(7, -1, -1)), axis=2)
    embedding = g.op("ReduceMean", spatial, axes=[2, 3], keepdims=0)

    mid = c3k2(cat(up(p5), p4), 13)
    fine = c3k2(cat(up(mid), p3), 16)
    medium = c3k2(cat(conv(fine, "model_17", 2), mid), 19)
    coarse = c3k2(cat(conv(medium, "model_20", 2), p5), 22)
    levels = [head(v, level) for level, v in enumerate([fine, medium, coarse])]
    return spatial, embedding, g.op("Concat", *levels, axis=3)
