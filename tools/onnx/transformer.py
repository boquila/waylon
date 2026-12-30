"""Audio Spectrogram Transformer with two pooled tokens and a patch grid."""

import numpy as np


def _norm(g, x, path):
    return g.op(
        "LayerNormalization",
        x,
        g.param(path + ".gamma"),
        g.param(path + ".beta"),
        axis=-1,
        epsilon=1e-12,
    )


def _attention(g, x, path, width):
    heads = width // 64
    qkv = g.linear(x, path + "qkv")
    qkv = g.op("Reshape", qkv, g.i64([0, 0, 3, heads, 64]))
    qkv = g.op("Transpose", qkv, perm=[2, 0, 3, 1, 4])
    q, k, v = [g.op("Gather", qkv, g.i64(i), axis=0) for i in range(3)]
    weights = g.op("MatMul", q, g.op("Transpose", k, perm=[0, 1, 3, 2]))
    weights = g.op("Mul", weights, g.f32(0.125))
    mixed = g.op("MatMul", g.op("Softmax", weights, axis=-1), v)
    mixed = g.op("Transpose", mixed, perm=[0, 2, 1, 3])
    mixed = g.op("Reshape", mixed, g.i64([0, 0, width]))
    return g.linear(mixed, path + "projection")


def _gelu(g, x):
    scaled = g.op("Div", x, g.f32(np.sqrt(2)))
    cdf = g.op("Add", g.op("Erf", scaled), g.f32(1.0))
    return g.op("Mul", g.op("Mul", x, cdf), g.f32(0.5))


def ast(g, x, spec):
    root = "encoder.ast."
    width = g.shape(root + "cls_token")[-1]
    rows = (spec["audio"]["n_bins"] - 16) // 10 + 1
    positions = g.shape(root + "position_embeddings")[1] - 2
    columns = positions // rows
    x = g.conv_bias(x, root + "patch", strides=[10, 10])
    x = g.op("Reshape", x, g.i64([0, width, -1]))
    x = g.op("Transpose", x, perm=[0, 2, 1])
    tokens = g.op(
        "Concat",
        g.param(root + "cls_token"),
        g.param(root + "distillation_token"),
        axis=1,
    )
    batch = g.op("Shape", x, start=0, end=1)
    shape = g.op("Concat", batch, g.i64([2, width]), axis=0)
    x = g.op("Concat", g.op("Expand", tokens, shape), x, axis=1)
    x = g.op("Add", x, g.param(root + "position_embeddings"))
    for i in range(12):
        path = root + f"blocks.{i}."
        y = _attention(g, _norm(g, x, path + "norm1"), path, width)
        x = g.op("Add", x, y)
        y = _gelu(g, g.linear(_norm(g, x, path + "norm2"), path + "fc1"))
        x = g.op("Add", x, g.linear(y, path + "fc2"))
    x = _norm(g, x, root + "norm")
    special, patches = g.op("Split", x, g.i64([2, positions]), axis=1, outputs=2)
    embedding = g.op("ReduceMean", special, axes=[1], keepdims=0)
    patches = g.op("Transpose", patches, perm=[0, 2, 1])
    spatial = g.op("Reshape", patches, g.i64([0, width, rows, columns]))
    raw = None
    if spec["task"] in ("tag", "classify"):
        raw = g.linear(_norm(g, embedding, "classifier_norm"), "classifier")
    return spatial, embedding, raw
