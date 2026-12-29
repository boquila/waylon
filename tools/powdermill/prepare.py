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
    "annotation_Files.zip": (434265, "7edf8a0e66c3cc2dba7290f510a6452df339927b752497422113a7acaf1044cb"),
    "wav_Files.zip": (1428295296, "8216cd495b0d28d75a794180c806d9629057d5c622f8a750b1b3c61f6629e76d"),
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
            if source.stat().st_size != size or hashlib.file_digest(stream, "sha256").hexdigest() != digest:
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


def detection(root, out):
    (out / "recordings").mkdir(parents=True)
    records = {}
    with (
        zipfile.ZipFile(root / "wav_Files.zip") as audio,
        zipfile.ZipFile(root / "annotation_Files.zip") as tables,
    ):
        names = {path.lower(): path for path in audio.namelist()}  # Both .WAV and .wav
        for split in DAYS:
            records[split] = []
            with (out / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(("path", "label", "start_time", "end_time", "low_freq", "high_freq", "group"))
                for member, path, date in segments(split):
                    name = names[f"{member}.wav".lower()]
                    with audio.open(name) as source, (out / path).open("xb") as dest:
                        shutil.copyfileobj(source, dest)
                    # The distributed WAVs are 44.1 kHz despite the recorder's 32 kHz setting.
                    with wave.open(str(out / path)) as wav:
                        if wav.getparams()[:4] != (1, 2, 44100, 300 * 44100):
                            raise ValueError(f"Unexpected audio format for {member}")
                    events = list(selections(tables, member))
                    records[split].append((path, date, events))
                    if not events:
                        writer.writerow((path, "", "", "", "", "", date))
                    for _, *bounds in events:
                        writer.writerow((path, "call", *bounds, date))
            total = sum(len(events) for _, _, events in records[split])
            print(f"{split}  {len(records[split])} recordings, {total} calls")
    (out / "data.yaml").write_text(DETECT + SPLITS, encoding="utf-8")
    return records


def intervals(records, vocabulary, out):
    """Keep the original recordings and the species names seen during training."""
    out.mkdir()
    for split, recordings in records.items():
        ignored = 0
        with (out / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("path", "label", "start_time", "end_time", "group"))
            for path, date, events in recordings:
                audio = f"../detect/{path}"
                kept = [e for e in events if e[0] in vocabulary]
                ignored += len(events) - len(kept)
                for code, start, end, *_ in kept:
                    writer.writerow((audio, code, start, end, date))
                if not kept:
                    writer.writerow((audio, "", "", "", date))
        print(f"{split}  {len(recordings)} recordings, {ignored} events outside training vocabulary")
    (out / "data.yaml").write_text("task: segment\n" + SPLITS, encoding="utf-8")


def tags(source, records, vocabulary, out):
    (out / "clips").mkdir(parents=True)
    print(f"Tagging {len(vocabulary)} classes observed in training")
    for split, recordings in records.items():
        ignored = 0
        with (out / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("path", "label", "group"))
            for path, date, events in recordings:
                ignored += sum(event[0] not in vocabulary for event in events)
                with wave.open(str(source / path)) as wav:
                    for start in range(0, 300, 3):
                        clip = f"clips/{Path(path).stem}_{start:03}.wav"
                        with wave.open(str(out / clip), "wb") as target:
                            target.setparams(wav.getparams())
                            target.writeframes(wav.readframes(3 * wav.getframerate()))
                        # Positive overlap with [start, start + 3). Keep empty clips as negatives.
                        labels = {code for code, a, b, _, _ in events if a < start + 3 and b > start}
                        for label in sorted(labels & vocabulary) or [""]:
                            writer.writerow((clip, label, date))
        print(f"{split}  {len(recordings) * 100} clips, {ignored} events outside training vocabulary")
    (out / "data.yaml").write_text("task: tag\n" + SPLITS, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path, help="Cache archives and create detect/data.yaml")
    parser.add_argument("--tags", action="store_true", help="Also create tag/data.yaml with 3-second WAVs")
    parser.add_argument("--segments", action="store_true", help="Also create segment/data.yaml with species intervals")
    args = parser.parse_args()
    root = args.out_dir
    for name, enabled in (("detect", True), ("tag", args.tags), ("segment", args.segments)):
        if not enabled:
            continue
        if (root / name).exists() or (root / name).is_symlink():
            parser.error(f"{root / name} already exists. Choose a new directory.")
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        sources(root, stage)
        records = detection(root, stage / "detect")
        (stage / "detect").rename(root / "detect")
        print(root / "detect/data.yaml", flush=True)
        vocabulary = {event[0] for _, _, events in records["train"] for event in events}
        if args.segments:
            intervals(records, vocabulary, stage / "segment")
            (stage / "segment").rename(root / "segment")
            print(root / "segment/data.yaml")
        if args.tags:
            tags(root / "detect", records, vocabulary, stage / "tag")
            (stage / "tag").rename(root / "tag")
            print(root / "tag/data.yaml")


if __name__ == "__main__":
    main()
