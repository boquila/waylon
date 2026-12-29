# Classify spoken digits

Train a small classifier to recognize English digits from zero to nine, then
evaluate it on a voice it has never heard. This example uses the
[Free Spoken Digit Dataset (FSDD) v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/d6938f9bf1545aa66d8489fc9f1385a7abd64282)
by Zohar Jackson and the [FSDD contributors](https://github.com/Jakobovski/free-spoken-digit-dataset/graphs/contributors).
The recordings use the [CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/).

## Prepare the recordings

Run these commands from the repository root with Python 3.10+ and the Waylon CLI
available. The optional preparation script uses only the standard library.

```console
uv run tools/spoken_digits/prepare.py --out-dir .waylon-local/digits
waylon data --path .waylon-local/digits/data.yaml --verify-audio --check
```

You can replace `uv run` with `python`. The script downloads a 16 MB ZIP
pinned to the release commit, checks its
SHA-256 and copies the original WAVs into a new directory. It also writes
`data.yaml`, three CSVs, a per-file `checksums.sha256` and `ATTRIBUTION.md`.
Keep the attribution with the recordings. Choose a new output directory
for each preparation.

To prepare offline, save the [pinned ZIP](https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/d6938f9bf1545aa66d8489fc9f1385a7abd64282)
in advance and add `--archive fsdd.zip` to the Python command. Its SHA-256 is
`0d768862a67744adaa5aa2dc5ca04520dde6e64d6f124eccec882ad739ae655f`.

## What the split measures

Each speaker recorded each digit 50 times. The CSVs use the speaker ID as
the [recording group](DATASETS.md#keep-splits-independent). This gives every
digit the same number of examples in each split.

| Split | Speakers | Recordings | Per digit |
|---|---|---:|---:|
| Train | george, jackson, lucas, nicolas | 2,000 | 200 |
| Validation | theo | 500 | 50 |
| Test | yweweler | 500 | 50 |

The [official FSDD split](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/d6938f9bf1545aa66d8489fc9f1385a7abd64282#usage)
reserves recordings 0 through 4 from each speaker for testing. This example
instead holds out whole speakers. Compare scores only across runs with the
same split. Each evaluation set contains a single voice, so the results tell
you little about generalization across a broad population.

## Train and evaluate

The manifest keeps the original 8 kHz sample rate and produces 32 log-mel
bands by 80 frames per 0.8 s window. It uses a 25 ms Hann window, a 256-point
FFT and a 10 ms hop. Waylon pads shorter clips and combines predictions
across windows for longer ones.

```console
waylon train --architecture tiny-cnn --data .waylon-local/digits/data.yaml --epochs 30 --batch 32 --workers 6 --seed 42 --learning-rate 0.003 --cosine --name digits
waylon val --model runs/digits/exports/best.bpk --data .waylon-local/digits/data.yaml --batch 32
```

Use the run directory printed during training if `runs/digits` already
existed. Use validation to choose the model and keep the test set for
the final [evaluation](METRICS.md).

```console
waylon val --model runs/digits/exports/best.bpk --data .waylon-local/digits/data.yaml --split test --batch 32 --json
waylon predict --model runs/digits/exports/best.bpk --source .waylon-local/digits/recordings/7_yweweler_0.wav --top-k 3
```

Read `top1` as the fraction of complete recordings classified correctly.
Always guessing the same digit gives 10% on this balanced test set.
Inspect per-class recall to see which digits the model misses most often.

## Example results

We ran the command above and trained a second model with
`--architecture resnet --device gpu --name digits-resnet` in a GPU build.
Each run selected its checkpoint by validation top-1 accuracy. Both test
evaluations used the CPU with `--batch 32`.

| Model | Training device | Selected epoch | Validation top-1 | Test top-1 | Test top-5 | Test macro F1 |
|---|---|---:|---:|---:|---:|---:|
| `tiny-cnn` | CPU | 26 | 48.4% | 84.8% | 99.4% | 0.8397 |
| `resnet` | GPU | 29 | 78.2% | 85.4% | 99.8% | 0.8441 |

These are single runs with seed 42. The models differed by only three
correct answers on the 500 test clips. The larger gap on the validation
speaker shows how sensitive the result is to the choice of held-out voice.
For a stronger comparison, rotate the held-out speakers and repeat each
configuration with several seeds.
