"""Tap spatial features and mixed logits in the original waveform ONNX graph."""

import numpy as np
import onnx
import onnxruntime as ort


def reference(path, samples, with_logits):
    model = onnx.load_model_from_string(path.read_bytes())
    graph = model.graph
    if any(
        t.external_data or t.data_location == onnx.TensorProto.EXTERNAL
        for t in graph.initializer
    ):
        raise ValueError("expected an ONNX file with inline tensors")

    def output(kind, key):
        matches = [n for n in graph.node if n.op_type == kind and key in n.input]
        if len(matches) != 1:
            raise ValueError(f"expected a single {kind} consuming {key}")
        return matches[0].output[0]

    def expose(name):
        graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
        )
        return name

    # The source keeps frequency in descending order inside the image encoder.
    top = output("Conv", "encoder.conv_head.weight")
    names = [expose(output("Mul", top)), "embeddings"]
    if with_logits:
        final = next((n for n in graph.node if "predictions" in n.output), None)
        if final is None or final.op_type != "Sigmoid":
            raise ValueError("expected sigmoid predictions")
        names.append(expose(final.input[0]))
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    out = session.run(names, {session.get_inputs()[0].name: samples})
    return np.flip(out[0], axis=2), out[1], out[2] if with_logits else None
