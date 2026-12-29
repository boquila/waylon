# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["h5py>=3.11,<4", "numpy>=1.26,<3", "safetensors>=0.5,<1", "tflite==2.18.0"]
# ///
"""Exercise dual-band conversions without external weights."""

import io
import unittest
import zipfile
from unittest.mock import patch

import h5py
import numpy as np
from convert import DIGEST, RELEASE, Keras, convert, published
from lite import Lite, affine


def fixture(model):
    """Small two-class HDF5 layout. Empty datasets need no kernel payload."""
    weights = model.create_group("model_weights")

    def add(name, key, *shape):
        return weights.create_dataset(f"{name}/{name}/{key}:0", shape, np.float32)

    def norm(name, channels):
        for key in ("gamma", "beta", "moving_mean", "moving_variance"):
            add(name, key, channels)

    add("MEL_SPEC1", "magnitude_scaling")[()] = np.log(3)
    add("MEL_SPEC2", "magnitude_scaling")[()] = 0
    norm("BNORM_SPEC_NOQUANT", 2)
    add("CONV_0", "kernel", 4, 8, 2, 24)[1, 3, 0, 7] = 4
    norm("BNORM_0", 24)
    add("POOL_0_CONV", "kernel", 1, 1, 48, 24)
    add("POOL_0_CONV", "bias", 24)
    inputs = 24
    for stage, repeats in enumerate((3, 4, 5, 4), 1):
        output = [36, 72, 108, 192][stage - 1]
        width = output * [2, 4, 8, 8][stage - 1]
        for repeat in range(1, repeats + 1):
            src = f"BLOCK_{stage}-{repeat}_"
            add(src + "CONV_1", "kernel", 1, 1, inputs, width)
            norm(src + "BN_1", width)
            add(src + "CONV_2", "depthwise_kernel", 3, 3, width, 1)[2, 1, 5, 0] = 7
            norm(src + "BN_2", width)
            if stage > 1:
                add(src + "SE_CONV_1", "kernel", 1, 1, width, output // 4)
                add(src + "SE_CONV_2", "kernel", 1, 1, output // 4, width)
            add(src + "CONV_3", "kernel", 1, 1, width, output)
            inputs = output
    norm("BNORM_POST_NOQUANT", inputs)
    add("POST_CONV_1", "kernel", 3, 3, inputs, 1024)
    norm("POST_BN_1", 1024)
    add("CLASS_DENSE_LAYER", "kernel", 1024, 2)[13, 1] = -1
    add("CLASS_DENSE_LAYER", "bias", 2)


class Conversion(unittest.TestCase):
    def setUp(self):
        self.model = h5py.File("test.h5", "w", driver="core", backing_store=False)
        self.addCleanup(self.model.close)
        fixture(self.model)

    def test_release_uses_audio_graph_and_matching_class_order(self):
        release = io.BytesIO()
        with zipfile.ZipFile(release, "w") as archive:
            archive.writestr("meta-model.h5", b"unrelated")
            archive.writestr("audio-model.h5", b"audio")
            archive.writestr("labels/en_us.txt", b"high\nlow\n")
        with patch("convert.fetch", return_value=release.getvalue()) as fetch:
            source, labels = published("tag")
            fetch.assert_called_once_with(RELEASE, DIGEST, 123_874_754)
            self.assertEqual(source.read(), b"audio")
            self.assertEqual(labels, ["high", "low"])
            self.assertEqual(published("embeddings")[1], [])

    def test_native_axes_and_learned_exponents(self):
        out, meta = convert(Keras(self.model), ["high", "low"], "tag")
        self.assertEqual(len(out), 225)
        self.assertEqual(meta["class_names"], ["high", "low"])
        root = "encoder.efficientnet_dual."
        np.testing.assert_allclose(out[root + "magnitude_scaling"], [np.log(3), 0])
        self.assertEqual(out[root + "stem.conv.weight"][7, 0, 1, 3], 4)
        self.assertEqual(out[root + "blocks.15.depthwise.conv.weight"][5, 0, 2, 1], 7)
        self.assertEqual(out[root + "blocks.3.se.reduce.weight"].shape, (18, 288, 1, 1))
        self.assertEqual(out["classifier.weight"][13, 1], -1)
        out, meta = convert(Keras(self.model), [], "embeddings")
        self.assertEqual(len(out), 223)
        self.assertEqual(meta["class_names"], [])
        self.assertNotIn("classifier.bias", out)

    def test_rejects_bad_labels_and_variance(self):
        with self.assertRaisesRegex(ValueError, "class names"):
            convert(Keras(self.model), ["only"], "classify")
        self.model["model_weights/BNORM_0/BNORM_0/moving_variance:0"][0] = -1
        with self.assertRaisesRegex(ValueError, "negative running variance"):
            convert(Keras(self.model), [], "embeddings")

    def test_rejects_bad_payload(self):
        self.model["model_weights/CONV_0/CONV_0/kernel:0"][1, 3, 0, 7] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            convert(Keras(self.model), [], "embeddings")
        with self.assertRaisesRegex(ValueError, "TFLite"):
            Lite(b"wrong file")


class Folded(unittest.TestCase):
    def test_affine_inference(self):
        x = np.array([3, -2], np.float32)
        scale = np.array([-1, 4], np.float32)
        shift = np.array([0.25, 1.5], np.float32)
        gamma, beta, mean, var = affine(scale, shift)
        actual = (x - mean) / np.sqrt(var + np.float32(0.001)) * gamma + beta
        np.testing.assert_array_equal(actual, x * scale + shift)


if __name__ == "__main__":
    unittest.main()
