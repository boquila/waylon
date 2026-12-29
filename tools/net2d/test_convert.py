# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnx>=1.17,<2", "safetensors>=0.5,<1"]
# ///
"""Offline tests of the Net2d download and label contract."""

import hashlib
import io
import unittest
from unittest.mock import patch

from convert import URL, pretrained


def section(data):
    return len(data).to_bytes(4, "little") + data


class Download(unittest.TestCase):
    def test_graph_and_ordered_labels_share_one_checksum(self):
        labels = section(b'{"classes":["second","first"]}')
        raw = b"BQMODEL\x01" + labels + section(b"graph")
        with patch("convert.SHA256", hashlib.sha256(raw).hexdigest()):
            with patch("weights.urlopen", return_value=io.BytesIO(raw)) as get:
                self.assertEqual(pretrained(), (["second", "first"], b"graph"))
                self.assertEqual(get.call_args.args[0], URL)
            for corrupted in (raw.replace(b"first", b"other"), raw[:-1]):
                with patch("weights.urlopen", return_value=io.BytesIO(corrupted)):
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        pretrained()

    def test_invalid_container_is_rejected_after_verification(self):
        raw = b"BQMODEL\x01" + section(b'{"classes":["a","a"]}') + section(b"graph")
        with patch("convert.SHA256", hashlib.sha256(raw).hexdigest()):
            with patch("weights.urlopen", return_value=io.BytesIO(raw)):
                with self.assertRaisesRegex(ValueError, "unique"):
                    pretrained()


if __name__ == "__main__":
    unittest.main()
