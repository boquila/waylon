# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Measure Powdermill validation precision at 20 with training clips as queries."""

import argparse
import csv
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import mean


def clips(table):
    # Keep CSV order for reproducible sampling, including blank negatives.
    labels = {}
    with table.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            tags = labels.setdefault(table.parent / row["path"], set())
            if row["tag"]:
                tags.add(row["tag"])
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="tag directory from waylon data convert")
    parser.add_argument("--waylon", default="waylon", help="Waylon executable")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--pretrained", default="efficientnet-b3", help="Defaults to %(default)s")
    weights.add_argument("--model", type=Path, help="Local Burnpack")
    args = parser.parse_args()
    executable = shutil.which(args.waylon)
    if not executable:
        parser.error("Install waylon or pass --waylon PATH")
    cli = [executable, "--threads", "4"]
    model = ["--model", args.model] if args.model else ["--pretrained", args.pretrained]

    root = args.data.resolve()
    train = clips(root / "train.csv")
    val = clips(root / "val.csv")
    species = sorted(set().union(*val.values()))
    pools = {s: [p for p, labels in train.items() if labels == {s}] for s in species}
    pools = {s: paths for s, paths in pools.items() if len(paths) >= 4}
    empty = [p for p, labels in train.items() if not labels]
    if train.keys() & val.keys() or len(pools) != 9 or len(empty) < 4:
        parser.error("Expected the Powdermill three-second tag splits")

    def run(command, *options):
        cmd = [*cli, command, *model, "--batch", "16", "--json", *options]
        try:
            return json.loads(subprocess.check_output(cmd))
        except subprocess.CalledProcessError:
            raise SystemExit(f"waylon {command} failed") from None

    with tempfile.TemporaryDirectory() as tmp:
        print(f"Indexing {len(val)} validation clips", flush=True)
        index = Path(tmp) / "val.wli"
        run("index", "--output", index, "--source", root / "val.csv")
        search = ["--index", index, "--top-k", "20", "--per-recording", "1"]
        print("P@20     1 query   4 queries   4 queries + 4 background", flush=True)
        seeds = (42, 7, 123)
        queries = []
        for seed in seeds:
            rng = random.Random(seed)
            for pool in pools.values():
                positive = rng.sample(pool, 4)
                negative = rng.sample(empty, 4)
                queries.extend(
                    [
                        {"positive": positive[:1]},
                        {"positive": positive},
                        {"positive": positive, "negative": negative},
                    ]
                )
        manifest = Path(tmp) / "queries.json"
        manifest.write_text(json.dumps(queries, default=str), encoding="utf-8")
        results = iter(run("search", *search, "--queries", manifest))
        rows = []
        for seed in seeds:
            totals = [0, 0, 0]
            for label in pools:
                for i in range(3):
                    paths = {Path(hit["source"]) for hit in next(results)}
                    if len(paths) != 20:
                        raise ValueError("Expected 20 distinct validation clips")
                    totals[i] += sum(label in val[path] for path in paths)
            scores = [total / (20 * len(pools)) for total in totals]
            rows.append(scores)
            print(f"{seed:>4}", *(f"{score:10.4f}" for score in scores), flush=True)
        print("Mean", *(f"{mean(column):10.4f}" for column in zip(*rows)))


if __name__ == "__main__":
    main()
