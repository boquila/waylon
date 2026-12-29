# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Prepare a speaker-disjoint Waylon classifier from Free Spoken Digit Dataset v1.0.10."""

import argparse
import csv
import hashlib
import io
import itertools
import random
import tempfile
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "d6938f9bf1545aa66d8489fc9f1385a7abd64282"
URL = f"https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/{COMMIT}"
SHA256 = "0d768862a67744adaa5aa2dc5ca04520dde6e64d6f124eccec882ad739ae655f"
SPEAKERS = {
    "train": ("george", "jackson", "lucas", "nicolas"),
    "val": ("theo",),
    "test": ("yweweler",),
}

MANIFEST = """task: classify
path: .
train: train.csv
val: val.csv
test: test.csv
names: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
audio:
  sample_rate: 8000
  window_size: 0.8
  stride: 0.8
  n_fft: 256
  win_length: 200
  hop_length: 80
  n_bins: 32
"""

ATTRIBUTION = f"""# Free Spoken Digit Dataset (FSDD) v1.0.10

Zohar Jackson and [the FSDD contributors](https://github.com/Jakobovski/free-spoken-digit-dataset/graphs/contributors).
The recordings by george, jackson, lucas, nicolas, theo and yweweler are
unchanged from [the release](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/{COMMIT}).
Waylon adds speaker-disjoint splits, a training manifest and file checksums.
The dataset is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Source ZIP SHA-256: `{SHA256}`
"""


def prepare(source, directory):
    """Check the ZIP before reading only the expected WAV files."""
    data = source.read(32 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"FSDD archive checksum mismatch. Expected SHA-256 {SHA256}")

    (directory / "recordings").mkdir()
    checksums = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for split, speakers in SPEAKERS.items():
            path = directory / f"{split}.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(("path", "label", "group"))
                for speaker, digit, index in itertools.product(speakers, range(10), range(50)):
                    wav = f"recordings/{digit}_{speaker}_{index}.wav"
                    audio = archive.read(f"free-spoken-digit-dataset-{COMMIT}/{wav}")
                    (directory / wav).write_bytes(audio)
                    checksums.append(f"{hashlib.sha256(audio).hexdigest()}  {wav}\n")
                    writer.writerow((wav, digit, speaker))

    (directory / "checksums.sha256").write_bytes("".join(checksums).encode())
    (directory / "data.yaml").write_bytes(MANIFEST.encode())
    (directory / "ATTRIBUTION.md").write_bytes(ATTRIBUTION.encode())


def subset(directory, seed):
    """Keep one randomly chosen example per training speaker and digit."""
    rng = random.Random(seed)
    table = directory / f"few-{seed}.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("path", "label", "group"))
        for speaker, digit in itertools.product(SPEAKERS["train"], range(10)):
            index = rng.randrange(50)
            writer.writerow((f"recordings/{digit}_{speaker}_{index}.wav", digit, speaker))
    table.with_suffix(".yaml").write_bytes(MANIFEST.replace("train.csv", table.name).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="New dataset directory")
    parser.add_argument("--archive", type=Path, help="Use a local copy of the pinned ZIP offline")
    parser.add_argument(
        "--few-shot", type=int, nargs="+", metavar="SEED", default=[],
        help="Also make few-SEED.yaml with one example per training speaker and digit",
    )
    args = parser.parse_args()
    output = args.out_dir
    if output.exists() or output.is_symlink():
        parser.error(f"{output} already exists. Choose a new directory.")

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp) / "dataset"
            stage.mkdir()
            if args.archive:
                source = args.archive.open("rb")
            else:
                source = urllib.request.urlopen(URL, timeout=60)
            with source:
                prepare(source, stage)
            for seed in args.few_shot:
                subset(stage, seed)
            stage.rename(output)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Prepared {output / 'data.yaml'} with 2,000 training, 500 validation and 500 test WAVs")
    for seed in args.few_shot:
        print(f"Prepared {output / f'few-{seed}.yaml'} with 40 training WAVs")
    print(f"FSDD v1.0.10, CC BY-SA 4.0. See {output / 'ATTRIBUTION.md'} for credit.")


if __name__ == "__main__":
    main()
