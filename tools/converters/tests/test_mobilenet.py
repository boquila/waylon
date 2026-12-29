"""Exercise Keras HDF5 conversion with synthetic weights in memory."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from mobilenet import convert


class Conversion(unittest.TestCase):
    def setUp(self):
        f = self.weights = h5py.File("test.h5", "w", driver="core", backing_store=False)
        self.addCleanup(f.close)

        def layer(path, shape, width):
            key = "depthwise_kernel" if "depthwise" in path else "kernel"
            f.create_dataset(f"{path}/{path}/{key}:0", shape, np.float32)
            for name in ("beta", "moving_mean", "moving_variance"):
                f.create_dataset(f"{path}/bn/{path}/bn/{name}:0", (width,), np.float32)

        layer("layer1/conv", (3, 3, 1, 32), 32)
        previous = 32
        for i, width in enumerate([64, 128, 128, 256, 256] + [512] * 6 + [1024] * 2, 2):
            layer(f"layer{i}/depthwise_conv", (3, 3, previous, 1), previous)
            layer(f"layer{i}/pointwise_conv", (1, 1, previous, width), width)
            previous = width
        f["logits/logits/kernel:0"] = np.zeros((1024, 2), np.float32)
        f["logits/logits/bias:0"] = np.array([3, -1], np.float32)

    def test_axes_and_shift_only_normalization(self):
        stem, depth = "layer1/conv", "layer2/depthwise_conv"
        self.weights[f"{stem}/{stem}/kernel:0"][1, 2, 0, 9] = 4
        self.weights[f"{depth}/{depth}/depthwise_kernel:0"][2, 0, 17, 0] = 7
        out = convert(self.weights, 2)
        self.assertEqual(len(out), 137)
        prefix = "encoder.mobilenet.layers."
        self.assertEqual(out[prefix + "0.conv.weight"][9, 0, 2, 1], 4)
        self.assertEqual(out[prefix + "1.conv.weight"][17, 0, 0, 2], 7)
        np.testing.assert_array_equal(out[prefix + "26.bn.gamma"], np.ones(1024))
        np.testing.assert_array_equal(out["classifier.bias"], [3, -1])
        self.assertEqual(len(convert(self.weights, 0)), 135)

    def test_incompatible_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            convert(self.weights, 3)
        prefix = "layer1/conv/bn/layer1/conv/bn/"
        self.weights[prefix + "gamma:0"] = np.ones(32, np.float32)
        with self.assertRaisesRegex(ValueError, "unexpected tensor"):
            convert(self.weights, 2)
        self.weights[prefix + "moving_variance:0"][0] = -1
        with self.assertRaisesRegex(ValueError, "invalid values"):
            convert(self.weights, 2)

    def test_requires_inline_weights(self):
        key = "logits/logits/bias:0"
        del self.weights[key]
        self.weights.create_dataset(key, (2,), np.float32, external=[("other.bin", 0, 8)])
        with self.assertRaisesRegex(ValueError, "inline tensor"):
            convert(self.weights, 2)

    @unittest.skipUnless(os.environ.get("WAYLON_BIN"), "set WAYLON_BIN to test the CLI")
    def test_installed_converter(self):
        executable = Path(os.environ["WAYLON_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.weights.flush()
            (root / "test.h5").write_bytes(self.weights.id.get_file_image())
            (root / "classes.csv").write_text("id,name\n0,one\n1,two\n", encoding="utf-8")

            def run(*args):
                env = dict(os.environ, PYTHONSAFEPATH="1")
                return json.loads(
                    subprocess.check_output([executable, *args, "--json"], cwd=root, env=env)
                )

            report = run(
                "pack-weights",
                "--architecture",
                "mobilenet-v1",
                "--source",
                "test.h5",
                "--labels",
                "classes.csv",
                "--index-column",
                "id",
                "--label-column",
                "name",
                "--python",
                sys.executable,
            )
            self.assertEqual(report["tensors"], 137)
            self.assertEqual(report["output"], "mobilenet-v1.bpk")
            spec = run("info", "--model", report["output"])
            self.assertEqual(spec["class_names"], ["one", "two"])
            self.assertEqual(spec["task"], "tag")
            self.assertEqual(len(list(root.iterdir())), 3)
