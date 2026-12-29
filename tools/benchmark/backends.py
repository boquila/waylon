"""Reference models. Every call starts and ends with host float32 arrays."""

import sys


def _host():
    # NumPy outputs from synchronous ONNX Runtime and TensorFlow calls already
    # include all device-to-host copies.
    pass


def onnx(args, spec):
    import onnxruntime as ort

    provider = (
        "CUDAExecutionProvider" if args.device == "gpu" else "CPUExecutionProvider"
    )
    if provider not in ort.get_available_providers():
        raise ValueError(f"{provider} is unavailable")
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    providers = [(provider, {"use_tf32": 0})] if args.device == "gpu" else [provider]
    model = ort.InferenceSession(str(args.reference), options, providers=providers)
    model.disable_fallback()
    if model.get_providers()[0] != provider:
        raise ValueError(f"failed to start {provider}")
    metadata = model.get_modelmeta().custom_metadata_map
    if metadata.get("waylon.precision", "fp32") != "fp32":
        raise ValueError("export with --precision fp32 for a matched comparison")
    if not any(output.name == "scores" for output in model.get_outputs()):
        raise ValueError("use a waveform ONNX graph with a scores output")
    (waveform,) = model.get_inputs()

    def run(samples):
        if isinstance(waveform.shape[0], int) and waveform.shape[0] != len(samples):
            raise ValueError("use a matching --batch or export with --dynamic-batch")
        return model.run(["scores"], {waveform.name: samples})[0]

    return run, _host, f"ONNX Runtime {ort.__version__} {provider}"


def torch(args, spec):
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification, __version__
    from transformers.utils import is_speech_available

    if spec["architecture"] not in ("ast-base", "ast-tiny"):
        raise ValueError("the PyTorch reference expects an AST checkpoint")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = "cuda" if args.device == "gpu" else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch installation")
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    processor = ASTFeatureExtractor.from_pretrained(
        args.reference, local_files_only=True
    )
    model = (
        ASTForAudioClassification.from_pretrained(
            args.reference, local_files_only=True, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    if args.fp16:
        # Convert once, outside measurement. The waveform frontend and
        # score postprocessing use the same FP32 interface on both sides.
        model.half()

    @torch.inference_mode()
    def run(samples):
        inputs = processor(
            samples, sampling_rate=spec["sample_rate"], return_tensors="pt"
        )
        features = inputs.input_values.to(device, dtype=model.dtype)
        logits = model(features).logits.float()
        scores = logits.sigmoid() if spec["task"] == "tag" else logits.softmax(dim=-1)
        return scores.cpu().numpy()

    frontend = "torchaudio" if is_speech_available() else "NumPy"
    name = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    engine = f"PyTorch {torch.__version__} Transformers {__version__} {frontend} {name}"
    if args.fp16:
        engine += " FP16"
    return run, torch.cuda.synchronize if device == "cuda" else _host, engine


def tensorflow(args, spec):
    import tensorflow as tf
    import tf_keras

    if spec["architecture"] != "mobilenet-v1":
        raise ValueError("the TensorFlow reference expects a MobileNet V1 checkpoint")
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    if args.device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    elif not tf.config.list_physical_devices("GPU"):
        raise ValueError("TensorFlow has no GPU device")
    else:
        tf.config.experimental.enable_tensor_float_32_execution(False)
        tf.config.experimental.set_synchronous_execution(True)

    # These are the trusted upstream tensorflow/models/research/audioset/yamnet files.
    sys.path.insert(0, str(args.reference.resolve()))
    import params
    import yamnet

    import features

    cfg = params.Params(
        classifier_activation="sigmoid" if spec["task"] == "tag" else "softmax"
    )
    x = tf_keras.Input(shape=(cfg.patch_frames, cfg.patch_bands))
    scores, _ = yamnet.yamnet(x, cfg)
    model = tf_keras.Model(x, scores)
    model.load_weights(str(args.reference / "yamnet.h5"))

    @tf.function(autograph=False)
    def predict(samples):
        # The original frontend accepts one waveform. Form one complete patch
        # per clip, then run all clips through the same batched Keras model.
        clips = [
            features.waveform_to_log_mel_spectrogram_patches(clip, cfg)[1][0]
            for clip in tf.unstack(samples)
        ]
        return model(tf.stack(clips), training=False)

    def run(samples):
        return predict(tf.convert_to_tensor(samples)).numpy()

    return run, _host, f"TensorFlow {tf.__version__} YAMNet {args.device}"
