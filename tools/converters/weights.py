"""Shared input checks and CLI for offline weight conversion."""

import argparse
import csv
import hashlib
import io
import json
import string
from pathlib import Path
from urllib.request import urlopen

import numpy as np

NORM_FIELDS = ("gamma", "beta", "running_mean", "running_var")
TORCH_NORM = dict(zip(("weight", "bias", "running_mean", "running_var"), NORM_FIELDS, strict=True))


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
    if not isinstance(labels, list) or not labels or not all(isinstance(s, str) for s in labels):
        raise ValueError("expected an ordered list of class names")
    labels = [s.strip() for s in labels]
    if "" in labels or len(set(labels)) != len(labels):
        raise ValueError("class names must be nonempty and unique")
    return labels


def parse_labels(raw, suffix, *, label_column=None, index_column="index"):
    """Decode a class table, preserving the original index order."""
    text = raw.decode("utf-8-sig")
    suffix = suffix.lower()
    if suffix != ".csv" and (label_column is not None or index_column != "index"):
        raise ValueError("column selection requires a CSV label file")
    if suffix == ".json":
        labels = json.loads(text)
        if isinstance(labels, dict):
            labels = labels.get("classes", labels.get("class_names"))
    elif suffix == ".csv":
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
                raise ValueError(f"extra CSV fields at label {i}, quote names containing commas")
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


class ImportParser(argparse.ArgumentParser):
    """Local or pinned input, optional class table and a new pair of output files."""

    def __init__(self, description, source_help, *, official=None, pretrained=None, output=None):
        super().__init__(description=description)
        source = self.add_mutually_exclusive_group(required=True)
        source.add_argument("--source", type=Path, help=source_help)
        if official:
            source.add_argument("--official", action="store_true", help=official)
        if pretrained:
            source.add_argument("--pretrained", action="store_true", help=pretrained)
        self.add_argument("--sha256", help="expected SHA-256 of source")
        self.add_argument("--labels", type=Path, help="ordered classes in CSV, JSON or text")
        self.add_argument("--labels-sha256", help="expected SHA-256 of labels")
        self.add_argument("--label-column", help="CSV column for class names")
        self.add_argument("--index-column", default="index", help="zero-based CSV index column")
        self.add_argument(
            "--output",
            type=Path,
            required=output is None,
            default=output,
            help="new .safetensors file and sibling .json",
        )

    def parse_import(self, *, require_labels=False):
        args = self.parse_args()
        if args.output.suffix != ".safetensors":
            self.error("--output must end in .safetensors")
        metadata = args.output.with_suffix(".json")
        if args.output.exists() or metadata.exists():
            self.error(f"choose new output files, {args.output} or {metadata} already exists")
        if not args.labels and (
            args.labels_sha256 or args.label_column or args.index_column != "index"
        ):
            self.error("label options require --labels")
        if args.source is None:
            if args.labels or args.sha256:
                self.error("downloads supply their own labels and checksum")
            return args, []
        if require_labels and not args.labels and getattr(args, "task", None) != "embeddings":
            self.error("provide --labels for supervised imports")
        verify(args.source, args.sha256)
        labels = []
        if args.labels:
            verify(args.labels, args.labels_sha256)
            labels = labels_from_file(
                args.labels,
                label_column=args.label_column,
                index_column=args.index_column,
            )
        return args, labels


def encoder_args(description, source_help, *, official_help, default_output=None):
    parser = ImportParser(description, source_help, official=official_help, output=default_output)
    parser.add_argument("--task", choices=("tag", "classify", "embeddings"), default="tag")
    return parser.parse_import(require_labels=True)


def run(main, model, *format_errors):
    """Show a short diagnostic for malformed input in the installed CLI."""
    errors = (OSError, ValueError, TypeError, KeyError, IndexError, *format_errors)
    try:
        main()
    except errors as err:
        raise SystemExit(f"{model} conversion failed. {err}") from err


def save_import(output, state, spec):
    """Write a SafeTensors state and its sibling JSON model specification."""
    from safetensors.numpy import save_file

    output.parent.mkdir(exist_ok=True, parents=True)
    save_file(state, output)
    output.with_suffix(".json").write_text(
        json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f'waylon pack-weights --architecture {spec["architecture"]} --state "{output}"')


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


def checked_tensor(name, value, shape):
    """Validate a native FP32 parameter before packing it."""
    if not isinstance(value, np.ndarray) or value.dtype != np.float32 or value.shape != shape:
        raise ValueError(f"expected FP32 tensor {name} with shape {shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"non-finite values in {name}")
    if name.endswith("running_var") and (value < 0).any():
        raise ValueError(f"negative variance in {name}")
    return np.ascontiguousarray(value) if shape else value


class KerasWeights:
    """Consume only inline numeric HDF5 datasets, without loading model code."""

    def __init__(self, group, *, allow_cast=False):
        import h5py

        self.allow_cast = allow_cast
        self.params = {}

        def visit(name, item):
            if isinstance(item, h5py.Dataset):
                self.params[name] = item

        group.visititems(visit)

    def get(self, layer, field, *shape):
        name = f"{layer}/{layer}/{field}:0"
        data = self.params.pop(name, None)
        if data is None or data.is_virtual or data.external:
            raise ValueError(f"expected inline tensor {name}")
        if (
            data.shape != shape
            or data.dtype.kind != "f"
            or (not self.allow_cast and data.dtype != np.float32)
        ):
            raise ValueError(f"expected float tensor {name} with shape {shape}")
        value = np.asarray(data, dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"non-finite values in {name}")
        if field == "moving_variance" and (value < 0).any():
            raise ValueError(f"invalid values in {name}, negative running variance")
        return value


def attrs(node):
    from onnx.helper import get_attribute_value

    return {a.name: get_attribute_value(a) for a in node.attribute}


def check_conv(node, name, pads, stride=1, groups=1):
    """Check ONNX defaults before reading family-specific attributes."""
    options = attrs(node)
    if (
        options.get("strides", [1, 1]) != [stride] * 2
        or options.get("group", 1) != groups
        or options.get("dilations", [1, 1]) != [1, 1]
        or options.get("pads", [0] * 4) != pads
    ):
        raise ValueError(f"incompatible convolution layout at {name}")
    return options


class OnnxGraph:
    """Index inline tensors and edges without running the source graph."""

    def __init__(self, graph, *, constants=False, allow_half=False):
        from onnx import TensorProto

        self.nodes = graph.node
        self.producers = {k: node for node in self.nodes for k in node.output}
        self.allow_half = allow_half
        self.params = {p.name: p for p in graph.initializer}
        if len(self.params) != len(graph.initializer):
            raise ValueError("duplicate ONNX initializer")
        if constants:
            for node in self.nodes:
                if node.op_type == "Constant" and "value" in (a := attrs(node)):
                    self.params[node.output[0]] = a["value"]
        if any(
            p.external_data or p.data_location == TensorProto.EXTERNAL for p in self.params.values()
        ):
            raise ValueError("expected inline ONNX tensors")

    def producer(self, key, kind):
        node = self.producers.get(key)
        if node is None or node.op_type != kind:
            raise ValueError(f"expected {kind} producing {key}")
        return node

    def array(self, key):
        from onnx.numpy_helper import to_array

        if key not in self.params:
            raise ValueError(f"missing inline tensor {key}")
        return to_array(self.params[key])

    def tensor(self, key, *shape):
        from onnx import TensorProto

        value = self.params.get(key)
        if value is None or tuple(value.dims) != shape:
            raise ValueError(f"expected tensor {key} with shape {shape}")
        if self.allow_half and value.data_type == TensorProto.FLOAT16:
            data = self.array(key).astype(np.float32)
        elif value.data_type == TensorProto.FLOAT:
            data = self.array(key)
        else:
            expected = "FP32 or FP16" if self.allow_half else "FP32"
            raise ValueError(f"expected {expected} weights at {key}")
        return checked_tensor(key, data, shape)


def folded_conv(state, path, weight, bias, epsilon):
    """Restore a folded convolution with unit gain and the original bias."""
    state[path + ".conv.weight"] = weight
    state[path + ".bn.gamma"] = np.ones_like(bias)
    state[path + ".bn.beta"] = bias
    state[path + ".bn.running_mean"] = np.zeros_like(bias)
    state[path + ".bn.running_var"] = np.full_like(bias, 1 - epsilon)
