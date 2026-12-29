# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["numpy>=1.26,<3", "safetensors>=0.5,<1"]
# ///
"""Exercise AST weight layout on a synthetic tiny checkpoint."""

import unittest

import numpy as np
from convert import ROOT, convert


def fixture():
    state = {}

    def add(key, *shape):
        state[key] = np.zeros(shape, np.float32)

    def norm(name):
        add(name + ".weight", 192)
        add(name + ".bias", 192)

    def dense(name, inputs, outputs):
        add(name + ".weight", outputs, inputs)
        add(name + ".bias", outputs)

    for name in ("cls_token", "distillation_token"):
        add(ROOT + "embeddings." + name, 1, 1, 192)
    add(ROOT + "embeddings.position_embeddings", 1, 62, 192)
    add(ROOT + "embeddings.patch_embeddings.projection.weight", 192, 1, 16, 16)
    add(ROOT + "embeddings.patch_embeddings.projection.bias", 192)
    for i in range(12):
        src = ROOT + f"encoder.layer.{i}."
        for name in ("query", "key", "value"):
            dense(src + "attention.attention." + name, 192, 192)
        dense(src + "attention.output.dense", 192, 192)
        norm(src + "layernorm_before")
        norm(src + "layernorm_after")
        dense(src + "intermediate.dense", 192, 768)
        dense(src + "output.dense", 768, 192)
    norm(ROOT + "layernorm")
    norm("classifier.layernorm")
    dense("classifier.dense", 192, 2)
    return state


class Conversion(unittest.TestCase):
    def test_patch_order_and_qkv(self):
        state = fixture()
        state[ROOT + "embeddings.patch_embeddings.projection.weight"][4, 0, 3, 5] = 7
        src = ROOT + "encoder.layer.11.attention.attention."
        for value, name in enumerate(("query", "key", "value"), 1):
            state[src + name + ".weight"][4, 7] = value
            state[src + name + ".bias"][4] = -value
        state["classifier.layernorm.weight"][4] = 9
        state["classifier.dense.weight"][1, 4] = 2
        out, meta = convert(state, ["low", "high"], "tag")
        self.assertEqual(len(out), 155)
        self.assertEqual(meta["architecture"], "ast-tiny")
        self.assertEqual(meta["class_names"], ["low", "high"])
        self.assertEqual(out["encoder.ast.patch.weight"][4, 0, 3, 5], 7)
        prefix = "encoder.ast.blocks.11.qkv."
        np.testing.assert_array_equal(out[prefix + "weight"][7, 4::192], [1, 2, 3])
        np.testing.assert_array_equal(out[prefix + "bias"][4::192], [-1, -2, -3])
        self.assertEqual(out["classifier_norm.gamma"][4], 9)
        self.assertEqual(out["classifier.weight"][4, 1], 2)

    def test_embeddings_exclude_both_head_layers(self):
        out, meta = convert(fixture(), [], "embeddings")
        self.assertEqual(len(out), 151)
        self.assertEqual(meta["class_names"], [])
        self.assertTrue(all(k.startswith("encoder.ast.") for k in out))
        self.assertIn("encoder.ast.norm.gamma", out)

    def test_rejects_mismatched_labels_extra_and_invalid_tensors(self):
        state = fixture()
        with self.assertRaisesRegex(ValueError, "classifier.dense.weight"):
            convert(state, ["one"], "tag")
        state["extra"] = np.ones(1, np.float32)
        with self.assertRaisesRegex(ValueError, "unexpected tensor"):
            convert(state, [], "embeddings")
        state[ROOT + "embeddings.position_embeddings"][0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            convert(state, [], "embeddings")


if __name__ == "__main__":
    unittest.main()
