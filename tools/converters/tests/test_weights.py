"""Shared converter inputs and Net2d's checksummed BQ download."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from net2d import URL, pretrained
from weights import fetch, parse_labels, read_bq, verify


def bq(*classes):
    def section(data):
        return len(data).to_bytes(4, "little") + data

    metadata = json.dumps({"classes": classes}).encode()
    return b"BQMODEL\x01" + section(metadata) + section(b"graph")


class Inputs(unittest.TestCase):
    def test_default_csv_columns(self):
        names = parse_labels(b'index,display_name\n0,"a, b"\n1,c\n', ".csv")
        self.assertEqual(names, ["a, b", "c"])
        for data in [b"0,a\n2,b", b"0,a\n1,a", b"0,a,b", b"0, "]:
            with self.assertRaises(ValueError):
                parse_labels(b"index,label\n" + data, ".csv")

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

    def test_bq_integrity(self):
        raw = bq("a", "b")
        digest = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.bq"
            path.write_bytes(raw)
            verify(path, digest)
            self.assertEqual(read_bq(path), (["a", "b"], b"graph"))
            path.write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                verify(path, digest)
            with self.assertRaisesRegex(ValueError, "truncated"):
                read_bq(path)

    def test_download_size_and_digest_checks(self):
        raw = b"abc" * 400_000
        sha = hashlib.sha256(raw).hexdigest()
        with patch("weights.urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            self.assertEqual(fetch("mock", sha, len(raw)), raw)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                fetch("mock", sha, len(raw) - 1)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fetch("mock", "0" * 64, len(raw))

    def test_graph_and_ordered_labels_share_one_checksum(self):
        raw = bq("second", "first")
        with patch("net2d.SHA256", hashlib.sha256(raw).hexdigest()):
            with patch("weights.urlopen", return_value=io.BytesIO(raw)) as get:
                self.assertEqual(pretrained(), (["second", "first"], b"graph"))
                self.assertEqual(get.call_args.args[0], URL)
            for corrupted in (raw.replace(b"first", b"other"), raw[:-1]):
                with (
                    patch("weights.urlopen", return_value=io.BytesIO(corrupted)),
                    self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
                ):
                    pretrained()

    def test_invalid_container_is_rejected_after_verification(self):
        raw = bq("a", "a")
        with (
            patch("net2d.SHA256", hashlib.sha256(raw).hexdigest()),
            patch("weights.urlopen", return_value=io.BytesIO(raw)),
            self.assertRaisesRegex(ValueError, "unique"),
        ):
            pretrained()
