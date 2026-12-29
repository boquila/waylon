"""Read the folded FP32 v2.4 TFLite graph without loading an interpreter."""

import numpy as np
import tflite as tf

Op = tf.BuiltinOperator


def affine(gamma, beta):
    """A normalized affine transform with sqrt(variance + epsilon) = 1."""
    return gamma, beta, np.zeros_like(beta), np.full_like(beta, 1 - 0.001)


class Lite:
    def __init__(self, data):
        if len(data) < 8 or data[4:8] != b"TFL3":
            raise ValueError("expected a TFLite FlatBuffer")
        self.model = tf.Model.GetRootAsModel(data, 0)
        if self.model.SubgraphsLength() != 1:
            raise ValueError("expected a single TFLite graph")
        self.graph = g = self.model.Subgraphs(0)
        if (
            g.InputsLength() != 1
            or g.OutputsLength() != 1
            or g.OperatorsLength() != 376
        ):
            raise ValueError("unsupported dual-band TFLite graph")
        samples = g.Tensors(g.Inputs(0))
        if samples.Type() != tf.TensorType.FLOAT32 or tuple(samples.ShapeAsNumpy()) != (
            1,
            144000,
        ):
            raise ValueError("expected 144000 mono FP32 samples")
        self.ops = [g.Operators(i) for i in range(g.OperatorsLength())]
        self.codes = [
            self.model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() for op in self.ops
        ]
        self.kernels = iter(
            i
            for i, code in enumerate(self.codes)
            if code in (Op.CONV_2D, Op.DEPTHWISE_CONV_2D)
        )

    def op(self, index, code):
        if self.codes[index] != code:
            raise ValueError(f"unexpected TFLite operation {index}")
        return self.ops[index]

    def read(self, op, slot, *shape, integer=False):
        if slot >= op.InputsLength() or op.Inputs(slot) < 0:
            raise ValueError(f"missing TFLite input {slot}")
        tensor = self.graph.Tensors(op.Inputs(slot))
        buffer = self.model.Buffers(tensor.Buffer())
        kind = tf.TensorType.INT32 if integer else tf.TensorType.FLOAT32
        if (
            tensor.Type() != kind
            or tuple(tensor.ShapeAsNumpy()) != shape
            or not buffer.DataLength()
        ):
            raise ValueError(
                f"invalid inline TFLite tensor {tensor.Name()!r}, expected {shape}"
            )
        value = np.frombuffer(
            buffer.DataAsNumpy(), "<i4" if integer else "<f4"
        ).reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError(f"non-finite TFLite tensor {tensor.Name()!r}")
        return value

    def magnitude_scaling(self):
        scales = []
        for index, code, target in [
            (3, Op.ADD, 1e-6),
            (5, Op.SUB, 0.5),
            (6, Op.MUL, 2),
        ]:
            if self.read(self.op(index, code), 1) != np.float32(target):
                raise ValueError("unsupported waveform normalization")
        # Each STFT branch spans the same 41 operations in this export.
        for start, n, hop, low, high in [
            (19, 2048, 278, 0, 3000),
            (60, 1024, 280, 500, 15000),
        ]:
            step = self.read(self.op(start, Op.FLOOR_DIV), 1, integer=True)
            window = self.read(self.op(start + 12, Op.MUL), 1, n)
            bank = self.read(self.op(start + 25, Op.FULLY_CONNECTED), 1, 96, n // 2 + 1)
            bins = np.log1p(np.arange(n // 2 + 1) * 48000 / n / 700)
            edges = np.linspace(np.log1p(low / 700), np.log1p(high / 700), 98)[:, None]
            up = (bins - edges[:-2]) / (edges[1:-1] - edges[:-2])
            down = (edges[2:] - bins) / (edges[2:] - edges[1:-1])
            if step != hop or not np.allclose(
                window, np.hanning(n + 1)[:-1], atol=3e-7
            ):
                raise ValueError("unsupported TFLite framing")
            if not np.allclose(bank, np.maximum(0, np.minimum(up, down)), atol=2e-5):
                raise ValueError("unsupported TFLite filter bank")
            p = float(self.read(self.op(start + 28, Op.POW), 1))
            if not 0 < p < 1:
                raise ValueError("invalid spectrogram exponent")
            # Recover the learned parameter from p = sigmoid(-scale).
            scales.append(np.log1p(-p) - np.log(p))
        return np.asarray(scales, dtype=np.float32)

    def norm(self, name, width):
        index = {"BNORM_SPEC_NOQUANT": 93, "BNORM_POST_NOQUANT": 371}[name]
        scale = self.read(self.op(index, Op.MUL), 1, width)
        offset = self.read(self.op(index + 1, Op.ADD), 1, width)
        return affine(scale, offset)

    def conv(self, c):
        index = next(self.kernels, None)
        if index is None:
            raise ValueError(f"missing TFLite convolution {c.name}")
        op = self.op(index, Op.DEPTHWISE_CONV_2D if c.depthwise else Op.CONV_2D)
        options = tf.DepthwiseConv2DOptions() if c.depthwise else tf.Conv2DOptions()
        attributes = op.BuiltinOptions()
        if attributes is None:
            raise ValueError(f"missing convolution attributes for {c.name}")
        options.Init(attributes.Bytes, attributes.Pos)
        valid = c.path in ("pool_mix", "top") or (c.depthwise and c.stride == 2)
        if (
            f"/{c.name}/".encode()
            not in (self.graph.Tensors(op.Outputs(0)).Name() or b"")
            or (options.StrideH(), options.StrideW()) != (c.stride, c.stride)
            or (options.DilationHFactor(), options.DilationWFactor()) != (1, 1)
            or (c.depthwise and options.DepthMultiplier() != 1)
            or options.Padding() != (tf.Padding.VALID if valid else tf.Padding.SAME)
            or options.FusedActivationFunction() != int(c.path in ("stem", "top"))
        ):
            raise ValueError(f"unexpected TFLite convolution {c.name}")
        if c.depthwise and valid:
            pad = self.read(self.op(index - 1, Op.PAD), 1, 4, 2, integer=True)
            if not np.array_equal(pad, [[0, 0], [1, 1], [1, 1], [0, 0]]):
                raise ValueError(f"unexpected padding before {c.name}")
        dim = 1 if c.depthwise else c.outputs
        kernel = self.read(op, 1, dim, *c.kernel, c.inputs)
        weight = (
            kernel.transpose(3, 0, 1, 2)
            if c.depthwise
            else kernel.transpose(0, 3, 1, 2)
        )
        bias = self.read(op, 2, c.outputs)
        if c.norm:
            return weight, None, affine(np.ones_like(bias), bias)
        if not c.bias and np.any(bias):
            raise ValueError(f"unexpected bias in {c.name}")
        return weight, bias, None

    def head(self):
        op = self.op(375, Op.FULLY_CONNECTED)
        output = self.graph.Outputs(0)
        if next(self.kernels, None) is not None or op.Outputs(0) != output:
            raise ValueError("unexpected TFLite head")
        classes = self.graph.Tensors(output).Shape(1)
        return self.read(op, 1, classes, 1024).T, self.read(op, 2, classes)
