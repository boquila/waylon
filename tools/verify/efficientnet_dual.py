# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["ai-edge-litert==2.5.0", "numpy>=1.26,<3"]
# ///
"""Compare native embeddings and scores with a local FP32 TFLite release."""

import sys
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import parity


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
    patches, embeddings, logits = [np.concatenate(v) for v in zip(*outputs, strict=True)]
    return patches.transpose(0, 3, 1, 2), embeddings, logits


def check(args, path, spec, predict):
    if spec["architecture"] != "efficientnet-dual":
        raise ValueError("use an efficientnet-dual artifact")
    samples = parity.fixture(path, 3, rate=48_000)
    outputs = reference(args.reference, samples)
    parity.check_predictions(predict, spec, 3, *outputs, grid_tol=3e-4, tol=1.5e-4)


if __name__ == "__main__":
    parity.verify(parity.parser(__doc__, "original .tflite"), check)
