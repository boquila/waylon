# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["tensorflow==2.19.1", "tf-keras==2.19.0"]
# ///
"""Compare a packed MobileNet V1 against the upstream Keras waveform model."""

import sys
from pathlib import Path

import numpy as np

if getattr(sys.flags, "safe_path", sys.flags.isolated):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import parity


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


def check(args, path, spec, predict):
    if spec["architecture"] != "mobilenet-v1":
        raise ValueError("use a MobileNet V1 artifact")
    # First patch entirely silent, then overlapping noise with a padded tail.
    pcm = np.random.default_rng(42).integers(-8000, 8000, 34_329, dtype="<i2")
    pcm[:15_600] = 0
    samples = parity.write_wav(path, 16_000, pcm)
    scores, pooled, patches = reference(args.reference, samples, spec)
    times = parity.check_embeddings(predict, patches, pooled, grid_tol=3e-4, tol=2e-4)
    starts = np.arange(len(pooled)) * 0.48
    expected = np.stack([starts, np.minimum(starts + 0.975, len(pcm) / 16_000)], axis=1)
    parity.compare("times", times, expected, 1e-6)
    if spec["task"] != "embeddings":
        parity.check_scores(predict, spec, scores, times, 3e-5)


if __name__ == "__main__":
    parser = parity.parser(
        __doc__,
        "trusted upstream directory containing yamnet.py, features.py, params.py and yamnet.h5",
    )
    parity.verify(parser, check, batch=3)
