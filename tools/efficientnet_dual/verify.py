# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["ai-edge-litert==2.5.0", "numpy>=1.26,<3"]
# ///
"""Compare native embeddings and scores with a local FP32 TFLite release."""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_pretrained import check_predictions, fixture, run


def reference(path, samples):
    # Disabling delegates keeps both intermediate activations observable.
    runtime = Interpreter(
        model_path=str(path),
        num_threads=2,
        experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    runtime.allocate_tensors()
    (source,) = runtime.get_input_details()
    (result,) = runtime.get_output_details()
    tensors = runtime.get_tensor_details()

    def find(prefix):
        matches = [t["index"] for t in tensors if t["name"].startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"expected a single {prefix} tensor")
        return matches[0]

    grid = find("model/POST_ACT_1/Relu")
    pooled = find("model/GLOBAL_AVG_POOL/Mean")
    outputs = []
    for sample in samples:
        runtime.set_tensor(source["index"], sample[None])
        runtime.invoke()
        outputs.append([runtime.get_tensor(k) for k in (grid, pooled, result["index"])])
    patches, embeddings, logits = [
        np.concatenate(v) for v in zip(*outputs, strict=True)
    ]
    return patches.transpose(0, 3, 1, 2), embeddings, logits


def verify(args, path):
    spec = run(args, "info")
    if spec["architecture"] != "efficientnet-dual":
        raise ValueError("use an efficientnet-dual artifact")
    samples = fixture(path, 3, rate=48_000)
    outputs = reference(args.reference, samples)
    check_predictions(args, path, 3, spec, *outputs, grid_tol=3e-4, tol=1.5e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Waylon Burnpack")
    parser.add_argument(
        "--reference", type=Path, required=True, help="original .tflite"
    )
    parser.add_argument("--waylon", default="waylon", help="path to a release binary")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    with tempfile.TemporaryDirectory() as work:
        verify(parser.parse_args(), Path(work) / "fixture.wav")
