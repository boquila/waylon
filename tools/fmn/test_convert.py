# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["numpy>=1.26,<3"]
# ///
"""Validate both MobileNet V3 layouts without downloading checkpoints."""

import unittest

import numpy as np
from convert import convert, strong_labels


def fixture(*, framewise=True):
    state = {}

    def add(key, *shape):
        state[key] = np.zeros(shape, np.float32)

    def conv(name, inputs, outputs, kernel=1):
        add(name + ".0.weight", outputs, inputs, kernel, kernel)
        for key in ("weight", "bias", "running_mean", "running_var"):
            add(name + ".1." + key, outputs)
        state[name + ".1.num_batches_tracked"] = np.array(0, np.int64)

    def linear(name, inputs, outputs):
        add(name + ".weight", outputs, inputs)
        add(name + ".bias", outputs)

    root = "net.model.features." if framewise else "features."
    conv(root + "0", 1, 8, 3)
    widths = (8, 24, 32, 32, 48, 48, 96, 80, 72, 72, 192, 272, 272, 384, 384)
    outputs = (8, 16, 16, 16, 16, 16, 32, 32, 32, 32, 48, 48, 64, 64, 64)
    se = (0, 0, 0, 8, 16, 16, 0, 0, 0, 0, 48, 72, 72, 96, 96)
    for i, hidden in enumerate(widths):
        name = root + f"{i + 1}.block."
        if i:
            conv(name + "0", outputs[i - 1], hidden)
        conv(
            name + ("1" if i else "0"),
            1,
            hidden,
            5 if i in (3, 4, 5, 12, 13, 14) else 3,
        )
        if se[i]:
            linear(name + "2.conc_se_layers.0.fc1", hidden, se[i])
            linear(name + "2.conc_se_layers.0.fc2", se[i], hidden)
        conv(name + ("3" if se[i] else "2" if i else "1"), hidden, outputs[i])
    conv(root + "16", 64, 384)
    if framewise:
        linear("net.strong_head", 384, 2)
        linear("net.weak_head", 384, 2)
    else:
        linear("classifier.2", 384, 512)
        linear("classifier.5", 512, 2)
    return state


class Conversion(unittest.TestCase):
    def test_strong_head_and_se_layout(self):
        state = fixture()
        state["net.model.features.12.block.2.conc_se_layers.0.fc1.weight"][70, 260] = 4
        state["net.strong_head.weight"][1, 3] = 9
        state["net.weak_head.weight"][1, 3] = -9
        out, meta = convert(state, "fmn04", ["rain", "traffic"])
        self.assertEqual(len(out), 264)
        self.assertEqual(meta["class_names"], ["rain", "traffic"])
        self.assertEqual(meta["task"], "segment")
        self.assertEqual(meta["audio"]["compression"], "frame-mel")
        self.assertEqual(meta["audio"]["sample_rate"], 16_000)
        self.assertEqual(out["classifier.weight"][3, 1], 9)
        self.assertEqual(out["encoder.fmn.blocks.11.se.reduce.weight"][260, 70], 4)
        encoder, meta = convert(state, "fmn04", [], "embeddings")
        self.assertEqual(meta["class_names"], [])
        self.assertEqual(
            set(out) - set(encoder), {"classifier.weight", "classifier.bias"}
        )

    def test_efficientat_mlp_and_pooling_boundary(self):
        state = fixture(framewise=False)
        state["classifier.2.weight"][511, 20] = 4
        state["classifier.5.weight"][1, 511] = -9
        labels = ["rain", "traffic"]
        out, meta = convert(state, "mn04", labels)
        self.assertEqual(meta["task"], "tag")
        self.assertEqual(meta["class_names"], labels)
        self.assertEqual(meta["audio"]["compression"], "efficient-mel")
        self.assertEqual(meta["audio"]["sample_rate"], 32_000)
        self.assertEqual(meta["audio"]["f_max"], 15_000)
        self.assertEqual(out["classifier_hidden.weight"][20, 511], 4)
        self.assertEqual(out["classifier.weight"][511, 1], -9)
        classified, meta = convert(state, "mn04", labels, "classify")
        self.assertEqual(meta["task"], "classify")
        self.assertEqual(set(classified), set(out))
        encoder, meta = convert(state, "mn04", [], "embeddings")
        self.assertEqual(meta["class_names"], [])
        self.assertEqual(
            set(out) - set(encoder),
            {
                "classifier_hidden.weight",
                "classifier_hidden.bias",
                "classifier.weight",
                "classifier.bias",
            },
        )

    def test_mismatched_tasks_and_efficientat_heads(self):
        with self.assertRaisesRegex(ValueError, "mn04 supports"):
            convert({}, "mn04", [], "segment")
        with self.assertRaisesRegex(ValueError, "fmn04 supports"):
            convert({}, "fmn04", [], "tag")
        state = fixture(framewise=False)
        with self.assertRaisesRegex(ValueError, "classifier.5.weight"):
            convert(state, "mn04", ["rain"])
        state["classifier.2.weight"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "classifier.2.weight"):
            convert(state, "mn04", [], "embeddings")

    def test_rejects_bad_inputs_even_for_unused_heads(self):
        state = fixture()
        with self.assertRaisesRegex(ValueError, "strong_head.weight"):
            convert(state, "fmn04", ["one"])
        with self.assertRaisesRegex(ValueError, "features.0.0.weight"):
            convert(state, "fmn10", [], "embeddings")
        for key, invalid in (
            ("other", np.zeros(2)),
            ("net.weak_head.bias", np.array([0, np.inf], dtype=np.float32)),
            ("net.model.features.0.1.running_var", -np.ones(8, np.float32)),
            ("net.model.features.0.1.num_batches_tracked", np.array(-1, np.int64)),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                convert({**state, key: invalid}, "fmn04", [], "embeddings")

    def test_class_list_is_read_as_data(self):
        names = [str(i) for i in reversed(range(447))]
        source = f"as_strong_train_classes = {names!r}\nraise RuntimeError()"
        self.assertEqual(strong_labels(source), names)
        with self.assertRaises(ValueError):
            strong_labels("as_strong_train_classes = list(range(447))")


if __name__ == "__main__":
    unittest.main()
