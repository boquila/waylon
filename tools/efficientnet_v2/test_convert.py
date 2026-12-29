# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "safetensors>=0.5,<1"]
# ///
"""Exercise the waveform graph reader without external weights or downloads."""

import unittest
from unittest.mock import patch

import numpy as np
from convert import GRAPH, LABELS, Source, published
from onnx import TensorProto, helper, numpy_helper
from weights import parse_labels


def graph():
    return helper.make_graph(
        [],
        "waveform",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", "L"])],
        [],
        [
            numpy_helper.from_array(np.array(x, np.float32).reshape(1, 3, 1, 1), name)
            for name, x in (
                ("preprocess.mean", [0.5, 0.4, 0.3]),
                ("preprocess.std", [0.5, 0.3, 0.1]),
            )
        ]
        + [
            numpy_helper.from_array(
                np.hanning(2049)[:-1].astype(np.float32), "preprocess.window"
            )
        ],
    )


def add_pool(g, name, axes, power):
    g.initializer.extend(
        [
            numpy_helper.from_array(np.array(axes, np.int64), name + ".axes"),
            numpy_helper.from_array(np.array([power], np.float32), name + ".p"),
        ]
    )
    g.node.extend(
        [
            helper.make_node("Log", ["ratios"], [name + ".log"]),
            helper.make_node("Mul", [name + ".log", name + ".p"], [name + ".scaled"]),
            helper.make_node("Exp", [name + ".scaled"], [name + ".exp"]),
            helper.make_node("ReduceMean", [name + ".exp", name + ".axes"], [name]),
        ]
    )


class Conversion(unittest.TestCase):
    def test_published_labels_match_output_order(self):
        labels = b"ix,common_name,other\n0,First,A\n1,Second,B\n"
        with patch("convert.fetch", side_effect=[labels, b"waveform"]) as fetch:
            self.assertEqual(published("tag"), (b"waveform", ["First", "Second"]))
            self.assertEqual([c.args[1] for c in fetch.call_args_list], [LABELS, GRAPH])
        with patch("convert.fetch", return_value=b"waveform") as fetch:
            self.assertEqual(published("embeddings"), (b"waveform", []))
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(fetch.call_args.args[1], GRAPH)

    def test_pool_order_follows_reduced_axis(self):
        g = graph()
        add_pool(g, "first", [3], 1)
        add_pool(g, "second", [2], 1.25)
        add_pool(g, "third", [2, 3], 6.5)
        actual = {k: v.item() for k, v in Source(g).powers().items()}
        self.assertEqual(actual, {(2, 3): 6.5, (3,): 1, (2,): 1.25})
        add_pool(g, "extra", [2], 1.5)
        with self.assertRaisesRegex(ValueError, "GeM exponent"):
            Source(g).powers()

    def test_rejects_bad_powers(self):
        for axes, p in (([1], 1), ([2, 3], 7.5), ([3], 5.1), ([2], 0.9)):
            g = graph()
            add_pool(g, "bad", axes, p)
            with self.assertRaisesRegex(ValueError, "GeM exponent"):
                Source(g).powers()

    def test_attention_softmax_is_over_positions(self):
        g = graph()
        g.initializer.extend(
            [
                numpy_helper.from_array(np.array(-10, np.float32), "low"),
                numpy_helper.from_array(np.array(10, np.float32), "high"),
                numpy_helper.from_array(np.array([2], np.int64), "axes"),
            ]
        )
        g.node.extend(
            [
                helper.make_node("Conv", ["x", "block.att.weight"], ["att"]),
                helper.make_node("Conv", ["x", "block.cla.weight"], ["logits"]),
                helper.make_node("Clip", ["att", "low", "high"], ["clipped"]),
                helper.make_node("Softmax", ["clipped"], ["weights"], axis=-1),
                helper.make_node("Mul", ["weights", "logits"], ["weighted"]),
                helper.make_node("ReduceSum", ["weighted", "axes"], ["out"]),
            ]
        )
        Source(g).check_attention("out", "block")
        g.node[3].attribute[0].i = 1
        with self.assertRaisesRegex(ValueError, "attention layout"):
            Source(g).check_attention("out", "block")

    def test_rejects_incompatible_frontend_and_external_data(self):
        g = graph()
        g.initializer[-1].CopyFrom(
            numpy_helper.from_array(
                np.hanning(2048).astype(np.float32), "preprocess.window"
            )
        )
        with self.assertRaisesRegex(ValueError, "periodic Hann"):
            Source(g)
        g.initializer[0].data_location = TensorProto.EXTERNAL
        with self.assertRaisesRegex(ValueError, "inline ONNX"):
            Source(g)

    def test_csv_columns_preserve_declared_order(self):
        def labels(rows):
            return parse_labels(
                b"id,title,lang\n" + rows,
                ".csv",
                label_column="title",
                index_column="id",
            )

        self.assertEqual(labels(b'0,"a, b",en\n1,c,es'), ["a, b", "c"])
        for rows in (b"1,b,en\n0,a,en", b"0,b,en\n1,b,es", b"0,,en"):
            with self.assertRaises(ValueError):
                labels(rows)


if __name__ == "__main__":
    unittest.main()
