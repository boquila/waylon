# [Powdermill](https://doi.org/10.1002/ecy.3329)

```console
uv run tools/powdermill/prepare.py --out-dir .waylon-local/field
```

77 recordings, four days, 1.4 GB download (CC0). Train on days 1 and 3, validate on day 2, test on day 4. Tags and intervals use the 27 training species. Detection counts all calls.

## Make clips for search and tagging

The three-second WAVs use 4.1 GB.

```console
waylon data convert --path .waylon-local/field/segment --to tag --window-size 3 --out-dir .waylon-local/field/tag
```

## Find similar calls

```console
uv run tools/powdermill/search.py .waylon-local/field/tag
```

Compare validation precision at 20 for nine species with one query, four queries or four queries plus four background clips.

## Tag three-second clips

```console
waylon train --config tools/powdermill/probe.yaml --device gpu --name probe
waylon train --config tools/powdermill/tune.yaml --device gpu --name tuned
waylon val --model runs/tuned/exports/best.bpk --data .waylon-local/field/tag --split test --best-f1
```

## Detect calls

```console
waylon data convert --path .waylon-local/field/detect --to detect --architecture yolo11n --out-dir .waylon-local/field/fitted
waylon train --config tools/powdermill/detect.yaml --device gpu --name boxes
waylon val --model runs/boxes/exports/best.bpk --data .waylon-local/field/fitted --split test --best-f1
```

## Time each species

```console
waylon train --config tools/powdermill/segment.yaml --device gpu --name intervals
waylon val --model runs/intervals/exports/best.bpk --data .waylon-local/field/segment --split test --hysteresis 0.75 --confidence 0.9
```

One run with seed 42. Thresholds chosen on validation.

| Task | Metric | Validation | Test |
| --- | --- | ---: | ---: |
| Tag | mAP | 62.9% | 48.3% |
| Detect | AP50 | 39.2% | 38.7% |
| Segment | Event F1 | 25.7% | 20.5% |
