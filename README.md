<div align="center">

<picture>
  <img alt="Waylon" src="docs/logo.svg" width="44%">
</picture>

Audio classification, tagging, detection, segmentation and embeddings in Rust with Burn

[![CI](https://github.com/boquila/waylon/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/boquila/waylon/actions/workflows/ci.yml?query=event%3Apull_request)
[![License: AGPL-3.0-only](https://img.shields.io/badge/license-AGPL--3.0--only-33da72)](LICENSE)

**[Documentation](docs/README.md)**

</div>

![Two overlapping sounds detected in a spectrogram](docs/detection.png)

## Quickstart

From a checkout with stable Rust, train a detector on generated audio and plot its predictions.

```console
cargo install --path . --locked
waylon data demo --task detect --out-dir events
waylon train --architecture tiny-cnn --data events/data.yaml --epochs 60 --learning-rate 0.003 --name detector
waylon predict --model runs/detector/exports/best.bpk --source events/val/002.wav --plot detection.svg
```

## Backends

| Training and inference | Add to `cargo install` | Select at runtime |
| --- | --- | --- |
| CPU (default) | — | `--device cpu` |
| WGPU | `--features gpu` | `--device gpu` |
| CUDA + WGPU | `--features cuda` | `--device cuda` or `--device gpu` |

CUDA needs the NVIDIA toolkit on Linux or Windows. `--device auto` tries hardware WGPU, then CPU.

## Rust API

```rust,no_run
use waylon::Model;

fn main() -> waylon::Result<()> {
    let model = Model::new("runs/detector/exports/best.bpk")?;
    let prediction = model.inference("events/val/002.wav")?;
    for event in prediction.detections().expect("detector") {
        println!("{}  {:.3}–{:.3} s", event.class_name, event.start_time, event.end_time);
    }
    Ok(())
}
```

## Supported models

| Architecture | Training tasks |
| --- | --- |
| `tiny-cnn`, `ds-cnn`, `resnet` | Classify, tag, detect, segment, embeddings |
| `cnn6`, `mobilenet-v1`, `mn04`, `mn10`, `fmn04`, `fmn10` | Classify, tag, segment, embeddings |
| `ast-tiny`, `ast-base` | Classify, tag, segment, embeddings |
| `efficientnet-b0`, `efficientnet-b3`, `efficientnet-v2-s`, `efficientnet-dual` | Classify, tag, segment, embeddings |
| `net2d`, `yolo11n`, `yolo11s` | Detect |
