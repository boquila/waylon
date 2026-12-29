<div align="center">

# Waylon

Native audio classification, tagging, event detection and embeddings in Rust with [Burn](https://burn.dev)

<h3>

[Quickstart](#quickstart) | [Model support](#supported-models) | [Rust API](#rust-api)

</h3>

[![CI](https://github.com/boquila/waylon/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/boquila/waylon/actions/workflows/ci.yml?query=event%3Apull_request)
[![License: AGPL-3.0-only](https://img.shields.io/badge/license-AGPL--3.0--only-33da72)](LICENSE)

</div>

---

Waylon is a Rust library and CLI for learning from sound.

- Classify clips, tag overlapping sounds or locate events in seconds and hertz.
- Learn embeddings from unlabeled recordings and fine-tune them on your own classes.
- Train and run models on CPU or GPU with validation and resumable checkpoints.
- Deploy a single Burnpack or export a waveform model to ONNX.

Native training and inference run without Python, PyTorch or ONNX Runtime.

## Quickstart

From a Waylon checkout with stable Rust, train a two-class model on generated audio.
The demo creates 24 training clips and eight validation clips locally.

```console
cargo install --path . --locked
waylon data demo --out-dir demo
waylon train --architecture tiny-cnn --data demo/data.yaml --epochs 30 --learning-rate 0.003 --name demo
waylon predict --model runs/demo/exports/best.bpk --source demo/val/low/000.wav --top-k 1 --json
```

Look for the label `low` and a window from 0 to 0.32 seconds. The `.bpk` file contains
the weights, class names and [audio settings](docs/AUDIO.md). These examples assume
fresh output paths. Waylon adds a numeric suffix to an existing run name.

Next, try [classifying 3,000 spoken digits split by speaker](docs/SPOKEN_DIGITS.md).

## Supported models

| Model | `--architecture` | Tasks |
| --- | --- | --- |
| Tiny CNN | `tiny-cnn` | Classify, tag, detect, embeddings |
| Depthwise separable CNN | `ds-cnn` | Classify, tag, detect, embeddings |
| Compact ResNet | `resnet` | Classify, tag, detect, embeddings |
| [CNN6](docs/CNN6.md) | `cnn6` | Classify, tag, embeddings |
| [EfficientNet](docs/EFFICIENTNET.md) | `efficientnet-b0`, `efficientnet-b3` | Classify, tag, embeddings |
| [Net2d](docs/NET2D.md) | `net2d` | Detect |

Start with Tiny CNN for a fast CPU experiment. For pretrained features, the
[EfficientNet-B3 guide](docs/EFFICIENTNET.md) covers the Perch 2.0 encoder and spatial
prototype classifier. Try [CNN6](docs/CNN6.md) for general audio tags or [Net2d](docs/NET2D.md)
for short ultrasonic events between 10 and 120 kHz. The guides cover weight conversion
and `waylon pack-weights`. Pretrained weights are separate downloads.

The dataset selects the training task. Use `--embeddings` to extract features from any model.
See the [architecture notes](docs/RESEARCH.md) for the design choices and references.

## Rust API

Use `waylon = { path = "../waylon" }` in the `[dependencies]` of a sibling crate.
The example reads the quickstart files from the current directory.

```rust,no_run
use waylon::Model;

fn main() -> waylon::Result<()> {
    let model = Model::new("runs/demo/exports/best.bpk")?;
    let prediction = model.inference("demo/val/low/000.wav")?;

    for item in prediction.classifications().expect("classification model") {
        println!("{}  {:.1}%", item.class_name, item.confidence * 100.0);
    }
    Ok(())
}
```

`Model::inference` accepts a path, encoded bytes or mono `Audio`. Use `tags()`, `detections()`
or `embeddings()` for the other tasks. For long recordings, `visit_scores` and
`visit_embeddings` pass results to a callback one window at a time.

## Inference

```console
waylon info --model runs/demo/exports/best.bpk
waylon predict --model runs/demo/exports/best.bpk --source demo/val/high --batch 4 --output predictions
waylon predict --model runs/demo/exports/best.bpk --source demo/val/low/000.wav --embeddings --output features.json
waylon bench --model runs/demo/exports/best.bpk
```

`--batch` counts windows per forward pass. `--stride` sets their spacing in seconds.
For a folder, `--output` writes one JSON file per recording and `--json` prints one record per line.
`bench` measures first and steady-state inference on in-memory audio, including spectrogram extraction.

For GPU support, install with `cargo install --path . --locked --features gpu`, run
`waylon check-gpu`, then add `--device gpu` to training, validation, prediction or benchmarking.

## Datasets

Use class folders like `sounds/train/click/` for one label per clip, or CSV and YAML for
multiple tags and event boundaries. Split by session or site before cutting audio into clips.

```console
waylon data inspect --path demo/data.yaml --verify-audio --check
waylon data split --path demo/train --val 0.2 --test 0.1 --seed 42 --out-dir splits
waylon data demo --task detect --out-dir events
waylon data convert --path events/data.yaml --to tag --out-dir tags
```

Preview a split or conversion with `--dry-run`. See the [dataset guide](docs/DATASETS.md)
for label formats, background examples, grouping and conversion options.

## Train

Train a detector on the events above, then a tagger on the same recordings.

```console
waylon train --architecture tiny-cnn --data events/data.yaml --epochs 60 --learning-rate 0.003 --name detector
waylon predict --model runs/detector/exports/best.bpk --source events/val/002.wav
waylon train --architecture resnet --data tags/data.yaml --epochs 30 --batch 8 --name tags
```

The detector can separate sounds that overlap in time. One CPU run produced these two events.

```text
0.059–0.239 s  343.4–1034.6 Hz   83.68%  low
0.104–0.205 s  2445.5–4861.5 Hz  78.39%  high
```

Training applies random gain, time shifts, noise and time/frequency masking. Use
`--augment settings.yaml` to change them or `--no-augment` to disable them.
Classification and tagging also support `--mixup`. See the [training guide](docs/TRAINING.md).

Each run writes `results.csv`, `results.svg` and, with validation, `validation.jsonl`.
Find `best.bpk` and `last.bpk` in `exports/` and resumable checkpoints in `checkpoints/`.

## Pretraining and distillation

`pretrain` ignores labels and learns from two augmented views of each window. Fit a new
classifier on the frozen encoder, then extend that run to 40 total epochs.

```console
waylon pretrain --architecture tiny-cnn --data demo/data.yaml --batch 8 --epochs 30 --name features
waylon train --model runs/features/exports/best.bpk --data demo/data.yaml --train-backbone frozen --epochs 30 --name linear
waylon train --resume runs/linear/checkpoints/last --epochs 40
```

Omit `--train-backbone frozen` to fine-tune the entire model. To teach a different
architecture from the demo classifier's scores, add `--teacher`.

```console
waylon train --architecture ds-cnn --teacher runs/demo/exports/best.bpk --data demo/data.yaml --epochs 30 --name distilled
```

See [distillation](docs/DISTILLATION.md) for transferring embeddings without labels.

## Validation

```console
waylon val --model runs/demo/exports/best.bpk --data demo/data.yaml --json
waylon val --checkpoint runs/demo/checkpoints/best
```

Use `--split test` for a held-out test set. See [validation metrics](docs/METRICS.md)
for how Waylon combines windows across a recording.

## Export ONNX

```console
waylon export --model runs/demo/exports/best.bpk --format onnx --dynamic-batch
```

The exporter checks the graph against native predictions with ONNX Runtime before
writing `runs/demo/exports/best.onnx`. Use [uv](https://docs.astral.sh/uv/) or supply an
existing interpreter with `--python`. See the [ONNX guide](docs/ONNX.md).

## Develop

```console
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

The default build includes training and ONNX export. Use `--no-default-features`
for inference only. See the [verification guide](AGENTS.md#verification) for GPU and
export checks and the [model bring-up guide](docs/MODEL_BRINGUP.md) for new architectures.

## License

Waylon is [AGPL-3.0-only](LICENSE). Upstream weights and recordings have their own licenses.
