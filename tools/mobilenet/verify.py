# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["tensorflow==2.19.1", "tf-keras==2.19.0"]
# ///
"""Compare a packed MobileNet V1 against the upstream Keras waveform model."""

import argparse
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_pretrained import compare


def reference(directory, samples, spec):
    """Run a trusted local copy of tensorflow/models/research/audioset/yamnet."""
    for filename in ["yamnet.py", "features.py", "params.py", "yamnet.h5"]:
        if not (directory / filename).is_file():
            raise FileNotFoundError(directory / filename)
    import tf_keras

    sys.path.insert(0, str(directory.resolve()))
    import params
    import yamnet

    config = params.Params(
        classifier_activation="softmax" if spec["task"] == "classify" else "sigmoid",
        num_classes=len(spec["class_names"]) or params.Params().num_classes,
    )
    model = yamnet.yamnet_frames_model(config)
    model.load_weights(str(directory / "yamnet.h5"))
    spatial = model.get_layer("layer14/pointwise_conv/relu").output
    probe = tf_keras.Model(model.input, [*model.outputs[:2], spatial])
    scores, embedding, spatial = probe(samples, training=False)
    return scores.numpy(), embedding.numpy(), spatial.numpy().transpose(0, 3, 2, 1)


def verify(args, path):
    # First patch entirely silent, then overlapping noise with a padded tail.
    pcm = np.random.default_rng(42).integers(-8000, 8000, 34_329, dtype="<i2")
    pcm[:15_600] = 0
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16_000, 0, "NONE", ""))
        audio.writeframes(pcm.tobytes())

    def run(command, *flags):
        return json.loads(
            subprocess.check_output(
                [args.waylon, command, "--model", args.model, "--json", *flags]
            )
        )

    spec = run("info")
    if spec["architecture"] != "mobilenet-v1":
        raise ValueError("use a MobileNet V1 artifact")
    scores, pooled, patches = reference(
        args.reference, pcm.astype(np.float32) / 32768, spec
    )
    flags = ["--source", path, "--batch", "3", "--device", args.device]
    result = run("predict", *flags, "--patch-embeddings")
    windows = result["windows"]
    starts = np.arange(len(pooled)) * 0.48
    expected = np.stack([starts, np.minimum(starts + 0.975, len(pcm) / 16_000)], axis=1)
    times = [[w["start_time"], w["end_time"]] for w in windows]
    compare("times", times, expected, 1e-6)
    maps = [w["patch_embeddings"] for w in windows]
    compare(
        "patches", [np.reshape(m["values"], m["shape"]) for m in maps], patches, 3e-4
    )
    compare("embedding", [w["embedding"] for w in windows], pooled, 2e-4)
    compare("mean", result["audio_embedding"], pooled.mean(0), 2e-4)
    if spec["task"] == "embeddings":
        return
    rows = run("predict", *flags, "--confidence", "0", "--top-k", str(scores.shape[1]))
    actual = np.full_like(scores, np.nan)
    for row in rows:
        index = round(row["start_time"] / 0.48)
        k = row["class_id"]
        if row["class_name"] != spec["class_names"][k] or np.isfinite(actual[index, k]):
            raise ValueError("class table or duplicate prediction error")
        actual[index, k] = row["confidence"]
    compare("scores", actual, scores, 3e-5)
    np.testing.assert_array_equal(actual.argmax(1), scores.argmax(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Waylon Burnpack")
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="trusted upstream directory containing yamnet.py, features.py, params.py and yamnet.h5",
    )
    parser.add_argument("--waylon", default="waylon")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    with tempfile.TemporaryDirectory() as work:
        verify(parser.parse_args(), Path(work) / "fixture.wav")
