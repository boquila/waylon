"""Shared, dependency-free input checks for the offline weight converters."""

import csv
import hashlib
import io
import json
import string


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
