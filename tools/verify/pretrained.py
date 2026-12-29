# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["torch==2.11.0", "numpy>=1.26,<3", "safetensors>=0.5,<1", "onnxruntime>=1.20,<2", "onnx>=1.17,<2"]
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Compare a packed model against an independent reference using local files.

The test exercises decoding, the frontend, the complete encoder, pooling, the
optional classifier and the JSON interface. It never fetches model weights.
"""

import sys
from pathlib import Path

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import parity


def batch_norm(x, state, prefix):
    import torch.nn.functional as F

    return F.batch_norm(
        x,
        state[prefix + ".running_mean"],
        state[prefix + ".running_var"],
        state[prefix + ".weight"],
        state[prefix + ".bias"],
    )


def cnn6(path, samples):
    """Use the original checkpoint's DFT kernels and mel matrix as an oracle."""
    import torch
    import torch.nn.functional as F

    raw = torch.load(path, map_location="cpu", weights_only=True)
    state = raw.get("model", raw.get("state_dict", raw))
    state = {k.removeprefix("module."): v for k, v in state.items()}
    signal = F.pad(torch.from_numpy(samples[:, None]), (512, 512), mode="reflect")

    def power(name):
        filt = state[f"spectrogram_extractor.stft.conv_{name}.weight"]
        return F.conv1d(signal, filt, stride=320).square()

    spec = (power("real") + power("imag")).transpose(1, 2)
    mel = 10 * torch.log10((spec @ state["logmel_extractor.melW"]).clamp(min=1e-10))
    x = batch_norm(mel[:, None].transpose(1, 3), state, "bn0").transpose(1, 3)
    for i in range(1, 5):
        name = f"conv_block{i}"
        x = F.conv2d(x, state[name + ".conv1.weight"], padding=2)
        x = F.avg_pool2d(F.relu(batch_norm(x, state, name + ".bn1")), 2)
    temporal = x.mean(dim=3)
    pooled = temporal.amax(dim=2) + temporal.mean(dim=2)
    emb = F.relu(F.linear(pooled, state["fc1.weight"], state["fc1.bias"]))
    logits = F.linear(emb, state["fc_audioset.weight"], state["fc_audioset.bias"])
    return x.transpose(2, 3).numpy(), emb.numpy(), logits.numpy()


def efficientnet(path, samples, with_logits):
    """Use unmodified PyTorch SafeTensors and the original [time, frequency] layout."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    state = load_file(path)
    frames = F.pad(torch.from_numpy(samples), (160, 160)).unfold(-1, 640, 320)
    window = torch.hann_window(640, periodic=False)
    spectrum = torch.fft.rfft(frames * (window / window.sum()), n=1024).abs()

    def mel(hz):
        return 1127.0 * torch.log1p(torch.as_tensor(hz) / 700.0)

    bins = mel(torch.linspace(0, 16000, 513))[:, None]
    edges = torch.linspace(mel(60), mel(16000), 130)
    lower = (bins - edges[:-2]) / (edges[1:-1] - edges[:-2])
    upper = (edges[2:] - bins) / (edges[2:] - edges[1:-1])
    bands = spectrum @ torch.minimum(lower, upper).clamp(min=0)

    def conv(x, name, stride=1):
        key = "encoder." + name
        weight = state[key + ".conv.weight"]
        groups = weight.shape[0] if name.endswith(".depthwise") else 1
        pad = weight.shape[-1] // 2
        if pad and name != "stem":
            left = pad - int(stride == 2 and x.shape[-1] % 2 == 0)
            top = pad - int(stride == 2 and x.shape[-2] % 2 == 0)
            x = F.pad(x, (left, pad, top, pad))
        y = F.conv2d(x, weight, stride=stride, groups=groups)
        y = batch_norm(y, state, key + ".bn")
        return y if name.endswith(".project") else F.silu(y)

    def dense(x, key):
        return F.linear(x, state[key + ".weight"], state[key + ".bias"])

    x = conv(0.1 * bands.clamp(min=1e-5).log()[:, None], "stem", 2)
    downsample = {2, 5, 8, 18} if x.shape[1] == 40 else {1, 3, 5, 11}
    for i in range(26 if x.shape[1] == 40 else 16):
        block = f"blocks.{i}."
        y = conv(x, block + "expand") if "encoder." + block + "expand.conv.weight" in state else x
        y = conv(y, block + "depthwise", 2 if i in downsample else 1)
        key = "encoder." + block + "se."
        reduced = F.silu(dense(y.mean((2, 3)), key + "reduce"))
        gate = torch.sigmoid(dense(reduced, key + "expand"))
        y = conv(y * gate[:, :, None, None], block + "project")
        x = y + x if y.shape == x.shape else y
    spatial = conv(x, "head")
    logits = None
    if with_logits:

        def unit(v, dim):
            return v / (torch.linalg.vector_norm(v, dim=dim, keepdim=True) + 1e-5)

        positions = unit(spatial.flatten(2).transpose(1, 2), 2)
        peaks = []
        for p in state["classifier.prototypes"].split(512):
            sims = torch.einsum("ntd,cdp->ntcp", positions, unit(p, 1))
            peaks.append(sims.amax(1))
        scale = state["classifier.prototype_weights"].relu()
        logits = ((torch.cat(peaks, 1) * scale).sum(2) + state["classifier.bias"]).numpy()
    return spatial.transpose(2, 3).numpy(), spatial.mean((2, 3)).numpy(), logits


def check(args, audio, spec, predict):
    architecture = spec["architecture"]
    durations = {
        "cnn6": 10,
        "efficientnet-b0": 5,
        "efficientnet-b3": 5,
        "efficientnet-v2-s": 3,
    }
    if architecture not in durations:
        raise ValueError("use a CNN6, EfficientNet B0/B3 or EfficientNetV2-S artifact")
    seconds = durations[architecture]
    samples = parity.fixture(audio, seconds)
    is_v2 = architecture == "efficientnet-v2-s"
    with_logits = spec["task"] != "embeddings"
    if is_v2 or args.reference.suffix.lower() in (".bq", ".onnx"):
        from onnx_reference import efficientnet_v2, time_first

        reference = efficientnet_v2 if is_v2 else time_first
        spatial, embedding, logits = reference(args.reference, samples, with_logits)
    else:
        import torch

        torch.set_num_threads(min(torch.get_num_threads(), 8))
        if architecture == "cnn6":
            spatial, embedding, logits = cnn6(args.reference, samples)
        else:
            spatial, embedding, logits = efficientnet(args.reference, samples, with_logits)

    # V2's high-order GeM is sensitive to small changes in the largest cells.
    tolerances = (6e-4, 1.5e-4) if is_v2 else (2e-4, 2e-5)
    if with_logits:
        logits = logits * args.logit_scale + args.logit_bias
    parity.check_predictions(predict, spec, seconds, spatial, embedding, logits, *tolerances)


if __name__ == "__main__":
    parser = parity.parser(__doc__, "original .pth, .safetensors, .onnx or .bq")
    parser.add_argument("--logit-scale", type=float, default=1.0)
    parser.add_argument("--logit-bias", type=float, default=0.0)
    parity.verify(parser, check)
