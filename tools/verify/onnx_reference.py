"""Run independent waveform ONNX graphs and expose their intermediate outputs."""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from converters.weights import read_bq


def read_graph(path):
    return read_bq(path)[1] if path.suffix.lower() == ".bq" else path.read_bytes()


def run(data, samples, names, options=None):
    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    return session.run(names, {session.get_inputs()[0].name: samples})


def expose(graph, name):
    graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    return name


def time_first(path, samples, with_logits):
    names = ["spatial_embedding", "embedding"] + (["label"] if with_logits else [])
    out = run(read_graph(path), samples, names)
    return out[0].transpose(0, 3, 2, 1), out[1], out[2] if with_logits else None


def efficientnet_v2(path, samples, with_logits):
    """Tap spatial features and mixed logits in the original waveform graph."""
    model = onnx.load_model_from_string(path.read_bytes())
    graph = model.graph
    if any(
        t.external_data or t.data_location == onnx.TensorProto.EXTERNAL for t in graph.initializer
    ):
        raise ValueError("expected an ONNX file with inline tensors")

    def output(kind, key):
        matches = [n for n in graph.node if n.op_type == kind and key in n.input]
        if len(matches) != 1:
            raise ValueError(f"expected a single {kind} consuming {key}")
        return matches[0].output[0]

    # The source keeps frequency in descending order inside the image encoder.
    top = output("Conv", "encoder.conv_head.weight")
    names = [expose(graph, output("Mul", top)), "embeddings"]
    if with_logits:
        final = next((n for n in graph.node if "predictions" in n.output), None)
        if final is None or final.op_type != "Sigmoid":
            raise ValueError("expected sigmoid predictions")
        names.append(expose(graph, final.input[0]))
    out = run(model.SerializeToString(), samples, names)
    return np.flip(out[0], axis=2), out[1], out[2] if with_logits else None
