# Waylon

[Datasets](DATASETS.md) · [Training](TRAINING.md) · [Pretrained weights](WEIGHTS.md)

## Run the [quickstart](../README.md#quickstart) detector

```console
waylon predict --model runs/detector/exports/best.bpk --source events/val --plot plots --output results
waylon val --model runs/detector/exports/best.bpk --data events
```

Choose new output paths. Open `plots/002.wav.svg` or read `results/002.wav.json` (seconds and Hz).

## Rust

Add `waylon = { path = "../waylon" }` under `[dependencies]` in a sibling crate.

[Train a model](../examples/train.rs), then [search for similar sounds](../examples/search.rs).

```console
cargo run --release --example train
cargo run --release --example search -- --model target/waylon-example/train/exports/best.bpk --query target/waylon-example/clips/val/low/000.wav --source target/waylon-example/train/sequence.wav --top-k 3
```

Pass mono PCM with `model.inference((samples, 16_000))?`. Stream long files with `visit_scores` or `visit_embeddings`.

## ONNX

```console
waylon export --model runs/detector/exports/best.bpk --dynamic-batch
```

Export uses `uv` and ONNX Runtime for verification. Input `waveform` takes mono float32 `[batch, samples]` at the model’s sample rate. Zero-pad the last window.

For detections, discard zero scores, add window offsets, clip to real audio and suppress duplicate boxes per class.

## Speed

```console
waylon bench --model runs/detector/exports/best.bpk --batch 1,4 --save baseline.json
waylon bench --compare baseline.json --fail-on-regression 5
waylon bench train --architecture tiny-cnn,ds-cnn --steps 2
```

Compare windows per second on identical hardware. The check fails if throughput drops more than 5%.
