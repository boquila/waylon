"""Shared input checks and CLI for offline weight conversion."""

import argparse
import csv
import hashlib
import io
import json
import string
from pathlib import Path
from urllib.request import urlopen


def download(url, digest, output, limit):
    """Stream a size-limited public checkpoint into a private staging file."""
    hasher = hashlib.sha256()
    remaining = limit
    with urlopen(url, timeout=90) as response:
        while block := response.read(min(1024 * 1024, remaining + 1)):
            remaining -= len(block)
            if remaining < 0:
                raise ValueError(f"download exceeds {limit} bytes for {url}")
            hasher.update(block)
            output.write(block)
    if hasher.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {url}")


def fetch(url, digest, limit=25_000_000):
    """Return a size-limited, checksum-verified checkpoint or label table."""
    output = io.BytesIO()
    download(url, digest, output, limit)
    return output.getvalue()


def verify(path, expected):
    """Verify an optional SHA-256 digest before parsing model inputs."""
    if expected is None:
        return
    if len(expected) != 64 or not all(c in string.hexdigits for c in expected):
        raise ValueError("expected a SHA-256 digest of 64 hexadecimal characters")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path}")


def checked_labels(labels):
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(s, str) for s in labels)
    ):
        raise ValueError("expected an ordered list of class names")
    labels = [s.strip() for s in labels]
    if "" in labels or len(set(labels)) != len(labels):
        raise ValueError("class names must be nonempty and unique")
    return labels


def parse_labels(raw, suffix, *, label_column=None, index_column="index"):
    """Decode a class table, preserving the original index order."""
    text = raw.decode("utf-8-sig")
    if suffix.lower() != ".csv" and (
        label_column is not None or index_column != "index"
    ):
        raise ValueError("column selection requires a CSV label file")
    if suffix.lower() == ".json":
        labels = json.loads(text)
        if isinstance(labels, dict):
            labels = labels.get("classes", labels.get("class_names"))
    elif suffix.lower() == ".csv":
        rows = csv.DictReader(io.StringIO(text))
        fields = rows.fieldnames or []
        key = label_column or ("label" if "label" in fields else "display_name")
        if index_column not in fields or key not in fields:
            raise ValueError(
                f"CSV needs columns {index_column} and {label_column or 'label or display_name'}"
            )
        labels = []
        for i, row in enumerate(rows):
            if None in row:
                raise ValueError(
                    f"extra CSV fields at label {i}, quote names containing commas"
                )
            index = row[index_column] or ""
            if not index.isdecimal() or int(index) != i:
                raise ValueError(f"expected label index {i}, got {index}")
            labels.append(row[key])
    else:
        labels = text.splitlines()
    return checked_labels(labels)


def labels_from_file(path, *, label_column=None, index_column="index"):
    """Read ordered labels from CSV, JSON, or one name per line."""
    return parse_labels(
        path.read_bytes(),
        path.suffix,
        label_column=label_column,
        index_column=index_column,
    )


def add_label_options(parser):
    parser.add_argument(
        "--labels", type=Path, help="ordered class names in CSV, JSON or text"
    )
    parser.add_argument("--labels-sha256", help="expected SHA-256 of labels")
    parser.add_argument("--label-column", help="CSV column for class names")
    parser.add_argument(
        "--index-column", default="index", help="zero-based CSV index column"
    )


def local_labels(args):
    if not args.labels:
        if args.labels_sha256 or args.label_column or args.index_column != "index":
            raise ValueError("label options require --labels")
        return []
    verify(args.labels, args.labels_sha256)
    return labels_from_file(
        args.labels, label_column=args.label_column, index_column=args.index_column
    )


def encoder_args(description, source_help, *, default_output=None, official_help=None):
    """Parse local tag, classification or embedding imports with an optional official preset."""
    parser = argparse.ArgumentParser(description=description)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help=source_help)
    if official_help:
        source.add_argument("--official", action="store_true", help=official_help)
    parser.add_argument("--sha256", help="expected SHA-256 of source")
    add_label_options(parser)
    parser.add_argument(
        "--task", choices=("tag", "classify", "embeddings"), default="tag"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=default_output is None,
        default=default_output,
        help="new .safetensors file",
    )
    args = parser.parse_args()
    metadata = args.output.with_suffix(".json")
    if args.output.suffix != ".safetensors":
        parser.error("--output must end in .safetensors")
    if args.output.exists() or metadata.exists():
        parser.error(
            f"choose new output files, {args.output} or {metadata} already exists"
        )
    labels = local_labels(args)
    if args.source is None:
        if args.labels or args.sha256:
            parser.error("--official supplies its own labels and checksum")
        return args, []
    if not args.labels and args.task != "embeddings":
        parser.error(
            "provide --labels for classification or tagging, or select --task embeddings"
        )
    verify(args.source, args.sha256)
    return args, labels


def save_import(output, state, spec):
    """Write a SafeTensors state and its sibling JSON model specification."""
    from safetensors.numpy import save_file

    output.parent.mkdir(exist_ok=True, parents=True)
    save_file(state, output)
    output.with_suffix(".json").write_text(
        json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f'waylon pack-weights --architecture {spec["architecture"]} --state "{output}"'
    )


def read_bq(path):
    """Return the ordered class names and ONNX bytes from a BQ v1 file."""
    size = path.stat().st_size
    with path.open("rb") as stream:

        def part():
            length = int.from_bytes(stream.read(4), "little")
            if not length or length > size - stream.tell():
                raise ValueError("missing or truncated BQ section")
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("missing or truncated BQ section")
            return data

        if stream.read(8) != b"BQMODEL\x01":
            raise ValueError("expected a BQ model version 1")
        metadata = json.loads(part())
        if not isinstance(metadata, dict):
            raise TypeError("expected a BQ metadata object")
        labels = metadata.get("classes", [])
        return (checked_labels(labels) if labels != [] else []), part()
