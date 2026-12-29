# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Prepare day-disjoint Powdermill boxes and species intervals.

Chronister et al. (2021), https://doi.org/10.1002/ecy.3329
CC0 recordings and annotations, https://zenodo.org/records/4656848
"""

import argparse
import csv
import hashlib
import io
import re
import shutil
import tempfile
import urllib.request
import wave
import zipfile
from pathlib import Path

FILES = {
    "README.txt": (7943, "12e5ccb780449efcef50f0ff9c591ec9385e11e4ad12de4c1cade00c34e80f4a"),
    "annotation_Files.zip": (
        434265,
        "7edf8a0e66c3cc2dba7290f510a6452df339927b752497422113a7acaf1044cb",
    ),
    "wav_Files.zip": (
        1428295296,
        "8216cd495b0d28d75a794180c806d9629057d5c622f8a750b1b3c61f6629e76d",
    ),
}
# Day 3 has only five annotated minutes. Keep it with day 1 for training.
DAYS = {
    "train": [(1, "2018-04-27", 36), (3, "2018-05-28", 1)],
    "val": [(2, "2018-05-08", 14)],
    "test": [(4, "2018-07-16", 26)],
}
SPLITS = "train: train.csv\nval: val.csv\ntest: test.csv\n"
DETECT = """task: detect
names: [call]
audio:
  sample_rate: 32000
  window_size: 5.0
  stride: 2.5
  n_fft: 1024
  win_length: 800
  hop_length: 320
  n_bins: 96
"""


def sources(root, stage):
    """Reuse verified archives in --out-dir, including offline copies."""
    for name, (size, digest) in FILES.items():
        path = root / name
        source = path if path.exists() else stage / name
        if source != path:
            print(f"Downloading {name}", flush=True)
            url = f"https://zenodo.org/api/records/4656848/files/{name}/content"
            with urllib.request.urlopen(url, timeout=90) as response, source.open("xb") as out:
                while data := response.read(1024 * 1024):
                    if out.tell() + len(data) > size:
                        raise ValueError(f"Oversized download for {name}")
                    out.write(data)
        with source.open("rb") as stream:
            if (
                source.stat().st_size != size
                or hashlib.file_digest(stream, "sha256").hexdigest() != digest
            ):
                raise ValueError(f"Checksum mismatch for {source}")
        if source != path:
            source.rename(path)


def selections(tables, name):
    """Raven source coordinates in seconds and Hz, validated against the original WAVs."""
    fields = ("Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)")
    with tables.open(f"{name}.Table.1.selections.txt") as stream:
        rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t")
        for row in rows:
            start, end, low, high = (float(row[key]) for key in fields)
            code = row["Species"]
            if not re.fullmatch("[A-Z]{4}", code):
                raise ValueError(f"Invalid species code in {name}, line {rows.line_num}")
            if not (0 <= start < end <= 300 and 0 <= low < high <= 22050):
                raise ValueError(f"Invalid event in {name}, line {rows.line_num}")
            yield code, start, end, low, high


def segments(split):
    # Construct only known member names. Never use ZIP paths as output paths.
    for day, date, count in DAYS[split]:
        for index in range(1, count + 1):
            stem = f"Recording_{day}_Segment_{index:02}"
            yield f"Recording_{day}/{stem}", f"recordings/{stem}.wav", date


def recordings(root, out):
    """Extract and validate the 77 known recordings once for all tasks."""
    (out / "recordings").mkdir(parents=True)
    records = {}
    with (
        zipfile.ZipFile(root / "wav_Files.zip") as audio,
        zipfile.ZipFile(root / "annotation_Files.zip") as tables,
    ):
        names = {path.lower(): path for path in audio.namelist()}  # Both .WAV and .wav
        for split in DAYS:
            records[split] = []
            for member, path, date in segments(split):
                name = names[f"{member}.wav".lower()]
                with audio.open(name) as source, (out / path).open("xb") as dest:
                    shutil.copyfileobj(source, dest)
                # The distributed WAVs are 44.1 kHz despite the recorder's 32 kHz setting.
                with wave.open(str(out / path)) as wav:
                    if wav.getparams()[:4] != (1, 2, 44100, 300 * 44100):
                        raise ValueError(f"Unexpected audio format for {member}")
                records[split].append((path, date, list(selections(tables, member))))
            total = sum(len(events) for _, _, events in records[split])
            print(f"{split}  {len(records[split])} recordings, {total} calls")
    return records


def write_split(stage, split, records, species):
    with (
        (stage / "detect" / f"{split}.csv").open("w", newline="", encoding="utf-8") as boxes,
        (stage / "segment" / f"{split}.csv").open("w", newline="", encoding="utf-8") as intervals,
    ):
        detect = csv.writer(boxes, lineterminator="\n")
        segment = csv.writer(intervals, lineterminator="\n")
        detect.writerow(
            ("path", "label", "start_time", "end_time", "low_freq", "high_freq", "group")
        )
        segment.writerow(("path", "label", "start_time", "end_time", "group"))
        ignored = 0
        for path, date, events in records:
            for _, *bounds in events:
                detect.writerow((path, "call", *bounds, date))
            if not events:
                detect.writerow((path, "", "", "", "", "", date))

            # Keep negatives, including recordings with only unseen species.
            labels = [(code, a, b) for code, a, b, *_ in events if code in species]
            ignored += len(events) - len(labels)
            for label in labels or [("", "", "")]:
                segment.writerow((f"../detect/{path}", *label, date))
        print(f"{split}  {ignored} events outside training vocabulary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", required=True, type=Path, help="Archive cache and dataset root"
    )
    root = parser.parse_args().out_dir
    manifests = {"detect": DETECT, "segment": "task: segment\n"}
    for task in manifests:
        if (root / task).exists() or (root / task).is_symlink():
            parser.error(f"{root / task} already exists. Choose a new directory.")
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        sources(root, stage)
        records = recordings(root, stage / "detect")
        (stage / "segment").mkdir()
        species = {event[0] for _, _, events in records["train"] for event in events}
        for split, items in records.items():
            write_split(stage, split, items, species)
        for task, manifest in manifests.items():
            (stage / task / "data.yaml").write_text(manifest + SPLITS, encoding="utf-8")
        for task in manifests:
            (stage / task).rename(root / task)
            print(root / task / "data.yaml")


if __name__ == "__main__":
    main()
