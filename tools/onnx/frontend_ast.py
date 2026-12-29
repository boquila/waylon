"""Kaldi log filterbanks for the Audio Spectrogram Transformer."""

import numpy as np
from onnx import TensorProto


def ast_fbank(g, x, config, info, integers, floats):
    length, hop = config["win_length"], config["hop_length"]
    count = 1 + (info["samples"] - length) // hop
    starts = integers(np.arange(count)[:, None] * hop)
    indices = g.op("Add", starts, integers(np.arange(length)))
    frames = g.op("Gather", x, indices, axis=1)
    centered = g.op("Sub", frames, g.op("ReduceMean", frames, axes=[2], keepdims=1))
    previous = g.op(
        "Gather", centered, integers(np.maximum(np.arange(length) - 1, 0)), axis=2
    )
    emphasized = g.op("Sub", centered, g.op("Mul", previous, floats(0.97)))
    windowed = g.op("Mul", emphasized, floats(info["window"][:length]))
    padded = g.op("Pad", windowed, integers([0, 0, 0, 0, 0, config["n_fft"] - length]))
    signal = g.op(
        "Cast", g.op("Unsqueeze", padded, integers([3])), to=TensorProto.DOUBLE
    )
    dft = g.op("Cast", g.op("DFT", signal, axis=2, onesided=1), to=TensorProto.FLOAT)
    power = g.op("ReduceSumSquare", dft, axes=[-1], keepdims=0)
    bank = np.asarray(info["filterbank"], np.float32).reshape(config["n_bins"], -1)
    mel = g.op("MatMul", power, floats(bank.T))
    features = g.op("Log", g.op("Max", mel, floats(np.finfo(np.float32).eps)))
    padding = info["frames"] - count
    if padding:
        features = g.op("Pad", features, integers([0, 0, 0, 0, padding, 0]))
    features = g.op(
        "Div", g.op("Add", features, floats(4.2677393)), floats(2 * 4.5689974)
    )
    return g.op("Unsqueeze", g.op("Transpose", features, perm=[0, 2, 1]), integers([1]))
