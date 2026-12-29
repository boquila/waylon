# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "safetensors>=0.5,<1"]
# ///
"""Small synthetic fragments of the fused graph. No network or checkpoints."""

import unittest

import numpy as np
from convert import Graph, convert, key, names
from onnx import TensorProto, helper, numpy_helper


def graph(path="0.conv", shape=(4, 3, 3, 3), dtype=np.float16):
    weight = numpy_helper.from_array(np.ones(shape, dtype), f"model.{path}.weight")
    bias = numpy_helper.from_array(np.arange(shape[0], dtype=dtype), "bias")
    p = shape[2] // 2
    return helper.make_graph(
        [
            helper.make_node("Conv", ["x", weight.name, "bias"], ["z"], pads=[p] * 4),
            helper.make_node("Sigmoid", ["z"], ["gate"]),
            helper.make_node("Mul", ["z", "gate"], ["out"]),
        ],
        "detector",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 256, 256])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 5, 1344])],
        [weight, bias],
    )


class Conversion(unittest.TestCase):
    def test_metadata_uses_ids_and_never_executes_code(self):
        self.assertEqual(names("{1:'b', 0:'a'}"), ["a", "b"])
        self.assertEqual(names('{"1":"b","0":"a"}'), ["a", "b"])
        self.assertEqual(names("['a', 'b']"), ["a", "b"])
        for value in (None, "{1:'a'}", "{0:'a',1:'a'}", "{'00':'a'}", "print('x')"):
            with self.assertRaises(ValueError):
                names(value)

    def test_fused_affine_and_nested_bottleneck_keys(self):
        for dtype in (np.float16, np.float32):
            source = Graph(graph("6.m.0.m.1.cv1.conv", dtype=dtype), 1)
            self.assertEqual(source.conv("6.m.0.m.1.cv1", ("x", 3), 4, 3), ("out", 4))
            root = "encoder.yolo11.model_6.m.m.1.cv1."
            self.assertEqual(source.state[root + "conv.weight"].dtype, np.float32)
            bn = root + "bn."
            x = np.arange(4, dtype=np.float32)
            scale = source.state[bn + "gamma"] / np.sqrt(
                source.state[bn + "running_var"] + 0.001
            )
            y = (x - source.state[bn + "running_mean"]) * scale + source.state[
                bn + "beta"
            ]
            np.testing.assert_array_equal(y, x * 2)

    def test_legacy_torch_scope_names(self):
        for scope, expected in (
            ("model.6/m.0/m/m.1/cv2/conv", "6.m.0.m.1.cv2.conv"),
            ("model.23/cv3.0/cv3.0.1/cv3.0.1.0/conv", "23.cv3.0.1.0.conv"),
        ):
            node = helper.make_node(
                "Conv", ["x", "onnx::Conv_207"], ["y"], name=f"/{scope}/Conv"
            )
            self.assertEqual(key(node), expected)

    def test_rejects_legacy_sppf_activation(self):
        source = Graph(graph("9.cv1.conv", (4, 8, 1, 1)), 1)
        with self.assertRaisesRegex(ValueError, "legacy SPPF SiLU"):
            source.sppf(("x", 8))

    def test_rejects_invalid_tensors_and_connections(self):
        invalid = graph()
        invalid.initializer[0].data_location = TensorProto.EXTERNAL
        with self.assertRaisesRegex(ValueError, "inline"):
            Graph(invalid, 1)
        invalid = graph()
        invalid.initializer[1].CopyFrom(
            numpy_helper.from_array(np.full(4, np.nan, np.float32), "bias")
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            Graph(invalid, 1).conv("0", ("x", 3), 4, 3)
        with self.assertRaisesRegex(ValueError, "fused"):
            Graph(graph(), 1).conv("0", ("unrelated", 3), 4, 3)
        with self.assertRaisesRegex(ValueError, "layout"):
            Graph(graph(), 1).conv("0", ("x", 3), 4, 3, 2)
        with self.assertRaisesRegex(ValueError, "FP32 or FP16"):
            Graph(graph(dtype=np.int8), 1).conv("0", ("x", 3), 4, 3)

    def test_rejects_mismatched_labels_and_other_tasks(self):
        model = helper.make_model(graph())
        with self.assertRaisesRegex(ValueError, "labels"):
            convert(model, ["low", "high"])
        helper.set_model_props(model, {"task": "segment", "names": "{0:'low'}"})
        with self.assertRaisesRegex(ValueError, "detection"):
            convert(model, [])


if __name__ == "__main__":
    unittest.main()
