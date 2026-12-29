# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Prepare day-disjoint Powdermill boxes, species intervals and three-second tags.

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


def clips(stage, path, date, events):
    with wave.open(str(stage / "detect" / path)) as wav:
        for start in range(0, 300, 3):
            clip = f"clips/{Path(path).stem}_{start:03}.wav"
            with wave.open(str(stage / "tag" / clip), "wb") as target:
                target.setparams(wav.getparams())
                target.writeframes(wav.readframes(3 * wav.getframerate()))
            # Positive overlap with [start, start + 3). Keep empty clips as negatives.
            labels = {code for code, a, b, _, _ in events if a < start + 3 and b > start}
            for label in sorted(labels) or [""]:
                yield clip, label, date


def write_split(stage, task, split, records):
    columns = {
        "detect": ("start_time", "end_time", "low_freq", "high_freq"),
        "segment": ("start_time", "end_time"),
        "tag": (),
    }[task]
    with (stage / task / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("path", "label", *columns, "group"))
        for path, date, events in records:
            if task == "tag":
                writer.writerows(clips(stage, path, date, events))
            elif task == "segment":
                audio = f"../detect/{path}"
                for code, start, end, *_ in events:
                    writer.writerow((audio, code, start, end, date))
                if not events:
                    writer.writerow((audio, "", "", "", date))
            else:
                for _, *bounds in events:
                    writer.writerow((path, "call", *bounds, date))
                if not events:
                    writer.writerow((path, "", "", "", "", "", date))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", required=True, type=Path, help="Archive cache and dataset root"
    )
    parser.add_argument("--tags", action="store_true", help="Add tag/data.yaml and 3-second WAVs")
    parser.add_argument("--segments", action="store_true", help="Add species intervals in segment/")
    args = parser.parse_args()
    root = args.out_dir
    optional = (("segment", args.segments), ("tag", args.tags))
    species_tasks = [task for task, enabled in optional if enabled]
    tasks = ["detect", *species_tasks]
    for name in tasks:
        if (root / name).exists() or (root / name).is_symlink():
            parser.error(f"{root / name} already exists. Choose a new directory.")
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        sources(root, stage)
        records = recordings(root, stage / "detect")
        for task in tasks:
            (stage / task).mkdir(exist_ok=True)
            manifest = DETECT if task == "detect" else f"task: {task}\n"
            (stage / task / "data.yaml").write_text(manifest + SPLITS, encoding="utf-8")
        if args.tags:
            (stage / "tag/clips").mkdir()
        vocabulary = {event[0] for _, _, events in records["train"] for event in events}
        for split, items in records.items():
            write_split(stage, "detect", split, items)
            if not species_tasks:
                continue
            filtered = []
            ignored = 0
            for path, date, events in items:
                kept = [event for event in events if event[0] in vocabulary]
                ignored += len(events) - len(kept)
                filtered.append((path, date, kept))
            print(f"{split}  {ignored} events outside training vocabulary")
            for task in species_tasks:
                write_split(stage, task, split, filtered)
        for task in tasks:
            (stage / task).rename(root / task)
            print(root / task / "data.yaml")


if __name__ == "__main__":
    main()
