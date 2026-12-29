# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "safetensors>=0.5,<1"]
# ///
"""Small synthetic conversion checks. No pretrained weights are needed."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from convert import ENCODER, MODEL, OnnxWeights, TorchWeights, pretrained
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import save_file
from weights import fetch, parse_labels, read_bq, verify


def stem():
    def tensor(key, *shape):
        x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        return numpy_helper.from_array(x, key)

    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "weight", "bias"], ["y"], strides=[2, 2]),
            helper.make_node("Transpose", ["y"], ["z"], perm=[0, 2, 3, 1]),
            helper.make_node("Mul", ["z", "gain"], ["scaled"]),
            helper.make_node("Add", ["scaled", "offset"], ["out"]),
        ],
        "stem",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 1, 500, 128])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["N", 249, 63, 32])],
        [
            tensor("weight", 32, 1, 3, 3),
            tensor("bias", 32),
            tensor("gain", 32),
            tensor("offset", 32),
        ],
    )
    return helper.make_model(graph)


class Conversion(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_preset_skips_head_and_labels_for_embeddings(self):
        with patch("convert.download") as transfer, patch("convert.fetch") as table:
            path, labels = pretrained(self.root, "embeddings")
            self.assertEqual((path.name, labels), ("encoder.safetensors", []))
            self.assertEqual(transfer.call_args.args[1], ENCODER)
            table.assert_not_called()
            table.return_value = b"index,label\n0,click\n"
            path, labels = pretrained(self.root, "tag")
            self.assertEqual((path.name, labels), ("model.safetensors", ["click"]))
            self.assertEqual(transfer.call_args.args[1], MODEL)

    def test_download_size_and_digest_checks(self):
        raw = b"abc" * 400_000
        sha = hashlib.sha256(raw).hexdigest()
        with patch("weights.urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            self.assertEqual(fetch("mock", sha, len(raw)), raw)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                fetch("mock", sha, len(raw) - 1)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fetch("mock", "0" * 64, len(raw))

    def test_folded_normalization(self):
        path = self.root / "source.onnx"
        path.write_bytes(stem().SerializeToString())
        reader = OnnxWeights(path)
        _, gamma, beta, mean, var = reader.conv("stem", 2)
        self.assertEqual(reader.grid, [249, 63])
        x = np.full(32, 0.5, dtype=np.float32)
        indices = np.arange(32)
        actual = (x - mean) / np.sqrt(var + 1e-5) * gamma + beta
        np.testing.assert_array_equal(actual, (x + indices) * indices + indices)

    def test_unsupported_onnx_layouts(self):
        path = self.root / "source.onnx"
        model = stem()
        model.graph.node[0].attribute.append(helper.make_attribute("pads", [1] * 4))
        path.write_bytes(model.SerializeToString())
        with self.assertRaisesRegex(ValueError, "incompatible convolution"):
            OnnxWeights(path).conv("stem", 2)
        model.graph.initializer[0].data_location = TensorProto.EXTERNAL
        path.write_bytes(model.SerializeToString())
        with self.assertRaisesRegex(ValueError, "inline ONNX"):
            OnnxWeights(path)

    def test_prototype_directions_cross_chunk_boundary(self):
        path = self.root / "source.safetensors"
        p = np.zeros((257, 2, 2), dtype=np.float32)
        p[:, :, 0] = [3, 4]
        p[256, :, 1] = [0, -1]
        save_file(
            {
                "encoder.stem.conv.weight": np.zeros((32, 1, 3, 3), dtype=np.float32),
                "classifier.prototypes": p,
                "classifier.prototype_weights": np.tile(
                    np.array([2, -1], dtype=np.float32), (257, 1)
                ),
                "classifier.bias": np.zeros(257, dtype=np.float32),
            },
            path,
        )
        weight, scale, _ = TorchWeights(path).head()
        self.assertEqual(weight.shape, (2, 514))
        np.testing.assert_allclose(weight[:, -2], np.array([3, 4]) / 5.00001)
        np.testing.assert_allclose(weight[:, -1], np.array([0, -1]) / 1.00001)
        np.testing.assert_array_equal(weight[:, 1], [0, 0])
        np.testing.assert_array_equal(scale[-1], [2, 0])

    def test_classes_and_bq_integrity(self):
        names = parse_labels(b'index,display_name\n0,"a, b"\n1,c\n', ".csv")
        self.assertEqual(names, ["a, b", "c"])
        for data in [b"0,a\n2,b", b"0,a\n1,a", b"0,a,b", b"0, "]:
            with self.assertRaises(ValueError):
                parse_labels(b"index,label\n" + data, ".csv")

        def part(data):
            return len(data).to_bytes(4, "little") + data

        path = self.root / "source.bq"
        raw = b"BQMODEL\x01" + part(b'{"classes":["a", "b"]}') + part(b"graph")
        path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        verify(path, digest)
        self.assertEqual(read_bq(path), (["a", "b"], b"graph"))
        path.write_bytes(raw[:-1])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify(path, digest)
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_bq(path)

    def test_equal_tensor_size_can_have_wrong_class_order(self):
        path = self.root / "source.safetensors"
        save_file(
            {
                "encoder.stem.conv.weight": np.zeros((32, 1, 3, 3), dtype=np.float32),
                "classifier.prototypes": np.zeros((2, 4, 3), dtype=np.float32),
                "classifier.prototype_weights": np.zeros((3, 2), dtype=np.float32),
            },
            path,
        )
        with self.assertRaisesRegex(ValueError, "one finite weight per class"):
            TorchWeights(path).head()


if __name__ == "__main__":
    unittest.main()
