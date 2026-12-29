"""Select public outputs, remove unused branches and verify the saved graph."""

import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def session(path="model.onnx", *, optimize_to=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    if optimize_to:
        # Basic optimizations avoid provider-specific fusions.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = optimize_to
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def run(model, **inputs):
    names = (output.name for output in model.get_outputs())
    return dict(zip(names, model.run(None, inputs), strict=True))


def simplify():
    session(optimize_to="portable.onnx")
    model = onnx.load("portable.onnx")
    if any(node.domain not in ("", "ai.onnx") for node in model.graph.node):
        raise ValueError("optimization introduced a provider-specific operator")
    onnx.checker.check_model(model, full_check=True)
    Path("portable.onnx").replace("model.onnx")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mixed_precision(graph, parameters):
    """Use FP16 for learned convolution and linear ops.

    Keep the frontend, normalization, attention, probabilities, decoder and
    public API in FP32. In particular, never quantize STFT filter matrices.
    """
    # Quantizing the first two FMN stages can move frame scores by more
    # than 0.01. Keeping the stem and these two stages in FP32
    # adds under 0.3% to either released compact graph.
    prefix = ("encoder.fmn.stem.", *(f"encoder.fmn.blocks.{i}." for i in range(3)))
    parameters = {name for name in parameters if not name.startswith(prefix)}
    learned = set()
    nodes = []
    for i, node in enumerate(graph.node):
        if node.op_type in {"Conv", "MatMul"} and node.input[1] in parameters:
            learned.add(node.input[1])
            for j in (0, *range(2, len(node.input))):
                name = f"fp16_in_{i}_{j}"
                nodes.append(
                    helper.make_node("Cast", [node.input[j]], [name], to=TensorProto.FLOAT16)
                )
                node.input[j] = name
            result = node.output[0]
            node.output[0] = f"fp16_out_{i}"
            nodes.append(node)
            nodes.append(helper.make_node("Cast", [node.output[0]], [result], to=TensorProto.FLOAT))
        else:
            nodes.append(node)
    if not learned:
        raise ValueError("no learned FP16 operators")
    del graph.node[:]
    graph.node.extend(nodes)
    for tensor in graph.initializer:
        if tensor.name in learned:
            with np.errstate(over="raise", invalid="raise"):
                array = numpy_helper.to_array(tensor).astype(np.float16)
            tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))


def check_values(name, actual, expected, precision="fp32"):
    if precision == "fp32" or name == "spectrogram":
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=1e-3, err_msg=name)
        return
    # FP16 error accumulates across layers. Check aggregate and worst-case
    # error separately, with an absolute 1 percentage point cap for scores.
    delta = actual.astype(np.float64) - expected
    rms = np.sqrt(np.mean(np.square(delta)))
    scale = np.sqrt(np.mean(np.square(expected.astype(np.float64))))
    worst = np.max(np.abs(delta))
    limit = 0.01 if name == "scores" else 0.02 * max(1.0, float(np.max(np.abs(expected))))
    if rms > 0.001 + 0.02 * scale or worst > limit:
        raise ValueError(
            f"{name} FP16 drift too large (RMS {rms:.5g}, max {worst:.5g}). Try --precision fp32"
        )


def prune(graph, outputs):
    required = set(outputs)
    nodes = []
    for node in reversed(graph.node):
        if required.intersection(node.output):
            nodes.append(node)
            required.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(nodes))
    for field, names in [
        (graph.output, outputs),
        (graph.initializer, required),
        (graph.value_info, required),
    ]:
        keep = [item for item in field if item.name in names]
        del field[:]
        field.extend(keep)


def split_weights(model):
    # The data filename must be relative to the graph and unique to its
    # contents. Avoid publishing new bytes under an existing graph's name.
    temp = Path("weights.bin")
    onnx.save_model(
        model,
        "model.onnx",
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=temp.name,
        size_threshold=1024,
    )
    digest = sha256(temp)
    name = f"waylon-{digest}.data"
    temp.replace(name)
    refs = onnx.load("model.onnx", load_external_data=False)
    for tensor in refs.graph.initializer:
        for entry in tensor.external_data:
            if entry.key == "location":
                entry.value = name
    onnx.save(refs, "model.onnx")
    return digest


def deploy(info, waveform, expected):
    profile, policy = info["profile"], info["external_data"]
    task = info["model"]["task"]
    outputs = list(expected)
    if profile == "embeddings" or (profile == "compact" and task == "embeddings"):
        outputs = ["embedding"]
    elif profile == "compact":
        outputs = ["scores"]
        if task == "detect":
            outputs.extend(["class_id", "start_time", "end_time", "low_freq", "high_freq"])
    if policy == "never" and profile == "portable":
        return {"outputs": outputs, "data_sha256": None}
    model = onnx.load("model.onnx")
    if profile != "portable":
        prune(model.graph, outputs)
    external = policy == "always" or (policy == "auto" and model.ByteSize() > 2**30)
    digest = None
    if external:
        digest = split_weights(model)
    else:
        onnx.save(model, "model.onnx")
    del model
    onnx.checker.check_model("model.onnx", full_check=True)
    # Check the final bytes independently of the unpruned comparison graph.
    deployed = run(session(), waveform=waveform)
    if deployed.keys() != set(outputs):
        raise ValueError(f"unexpected deployment outputs {list(deployed)}")
    for name, actual in deployed.items():
        if actual.dtype != expected[name].dtype:
            raise ValueError(f"unexpected deployment dtype for {name}")
        check_values(name, actual, expected[name])
    return {"outputs": list(deployed), "data_sha256": digest}
