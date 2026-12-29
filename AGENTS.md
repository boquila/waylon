# Waylon agent guide

## Documentation

Keep the README and docs extremely short and simple. Use the fewest words possible.

- Lead with a working command or example. Add only what the reader needs to run it.
- Keep the README to the logo, example image, quickstart, backend table, short Rust example and model table.
  Link to the docs once.
- Keep each guide short enough to skim. Delete repetition. Leave flag lists in `--help`,
  API details in rustdoc and implementation notes beside the code.
- Use plain English and links sparingly. Check the examples before committing.

## Workspace

This directory is the active Rust/Burn crate. Work from the repository root unless a task
explicitly targets a sibling project. Use `target/` for disposable build and test output.
Store local worktrees, datasets, fixtures, benchmark results, and review drafts that must survive
`cargo clean` in the gitignored `.waylon-local/` directory. User-facing Burnpacks use the
short `<model>.bpk` name in the repository root and are gitignored.

For ongoing performance work in this checkout, start with `.waylon-local/HANDOFF.md` when present.

## Code reuse

Before fixing a bug or optimizing an operation, trace its callers across model families, scales,
and tasks. Make the change in the shared implementation. If several callers duplicate the affected
logic, route them through one implementation so they all receive the fix. Keep family-specific
math explicit where the architecture or checkpoint requires it.

## Repository map

- `src/models/` contains the backbone, pooling and head graphs.
  See [Supported models](README.md#supported-models) for families, scales, and tasks.
- `src/catalog.rs` names architectures and tasks. `src/artifact.rs` holds the shared model
  specification, graph initialization, strict tensor import and versioned Burnpack loaders.
- `src/audio.rs` handles recording formats, mono conversion, resampling, windows and source times.
  `src/features.rs` holds the analysis grid, STFT, filter banks and compression.
- `src/dataset/` and `src/dataset.rs` handle manifests, annotations, generated demos and splits.
  `src/metrics.rs` and `src/validation.rs` evaluate predictions in the source coordinate system.
- `src/augmentation.rs` contains training-only waveform and spectrogram transforms.
- `src/training/` implements native optimization, validation, transfer, checkpoints and reports.
- `src/lib.rs` exposes the public API. `src/predictor.rs`, `src/postprocess.rs` and `src/results.rs`
  implement shared inference, window aggregation and typed outputs.
- `src/main.rs` dispatches the CLI to `src/*_cli.rs`. `src/export.rs` stages and verifies ONNX.
- `src/bench_cli.rs` records and replays benchmarks. `src/plot.rs` draws spectrograms.
  `src/autobatch.rs` probes training batch sizes in isolated processes.
- `tools/` contains conversion, reference and ONNX utilities. Standalone scripts declare Python
  dependencies inline for `uv run`. The ONNX exporter embeds its Python sources at compile time.

Keep graph code independent of CLI, filesystems, rendering and audio decoding. Keep `ModelId`, CLI
names, loaders and documentation synchronized. Describe models by architecture, scale and task.
Add new tasks to the existing model family and use its task dispatch. In the README, append only
the task name to that family's existing Tasks cell. Avoid species lists, hard-coded taxonomies and
artifact-specific downloads in the runtime.

## Common workflows

From the repository root, build a release binary and try a small offline round trip.

```console
cargo build --release --locked
target/release/waylon data demo --out-dir target/demo
target/release/waylon train --architecture tiny-cnn --data target/demo/data.yaml --epochs 2 --project target/runs
target/release/waylon predict --model target/runs/train/exports/best.bpk --source target/demo/val/low/000.wav
```

Use Python for [conversion](docs/WEIGHTS.md), export and reference checks.
Inference and training run in Rust/Burn.

## New models

1. Check the paper, original implementation and released weights. Record the input shape,
   normalization and output semantics beside the relevant code.
2. Register the model, implement the shared task interfaces and verify tensor shapes.
3. If weights exist, compare intermediate features and final outputs with the original model.
4. Run training, resume, inference and export checks. Update the model table.

## Verification

CI runs on pull requests and pushes to main. Keep local checks focused. Before handing off a
change, run the following from the root.

```console
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

Training and ONNX export are in the default build. For changes to feature gates, optional
dependencies or library re-exports, check minimal and all-feature builds.

```console
cargo clippy --locked --no-default-features --all-targets -- -D warnings
cargo clippy --locked --all-features --all-targets -- -D warnings
cargo test --locked --no-default-features
```

CI installs current stable Rust. A Linux lint job runs formatting, Clippy and rustdoc with
warnings as errors. Tests run on Linux, Windows and macOS. Linux also checks the large encoders,
ONNX conversion and WGPU training with a software Vulkan driver.

Tests pin their device with `Device::flex()`. Keep default tests small and self-contained.
Mark tests that need a GPU, Python or large graphs `#[ignore]` and give them a CI step.
Keep external checkpoints out of the default suite. When working on the corresponding boundaries,
run the checks below.

```console
cargo test --locked --release --lib models:: -- --include-ignored --test-threads 1
cargo test --locked --release --test mobile -- --include-ignored --test-threads 1
cargo test --locked --release --test workflows two_phase -- --ignored --test-threads 1
cargo test --locked --release --test onnx -- --ignored --test-threads 1
cargo test --locked --release --features gpu --test workflows wgpu_ -- --ignored --test-threads 1
cargo test --locked --release --features gpu --lib wgpu_ -- --ignored --test-threads 1
```

On NVIDIA hardware with the CUDA toolkit, also run
`cargo test --locked --release --features cuda --test workflows cuda_ -- --ignored --test-threads 1`.
CUDA can use TF32 for FP32 matrix products. Compare changing windows before timing graph replay.

Real training, hardware smoke tests and latency measurements use `--release`. Single-recording
latency tests use `--test-threads 1` to avoid CPU contention. When touching a runtime/backend
boundary, compare CPU and GPU predictions on the same mono samples.

## Inference contracts

- Decode and resample to the artifact's rate before analysis. Keep the original duration and
  Nyquist bound. Tail padding must never extend a public event into synthetic silence.
- Model inputs use float32 in `[batch, 1, frequency, time]` order, with ascending frequency.
  The frontend is part of the checkpoint. Preserve framing, window, filter normalization,
  compression, PCEN state initialization and axis order in all implementations.
- Public detections use continuous source seconds and hertz. Keep start before end and low
  frequency below high frequency. Apply class-aware suppression across overlapping windows.
- Segments have time bounds only. Stitch frames before thresholding, join contiguous
  activations by class and preserve real tail bounds. Validate frame mAP and event F1 separately.
- Compact detectors emit class centers, two offsets and two log extents. Net2d uses foreground
  maxima, an onset and low-frequency corner, and positive extents. YOLO11 predicts four edge
  distributions at three scales on a high-frequency-first image. Keep these decoders distinct.
- Runtime artifacts are native `.bpk` files. Upstream ONNX, PyTorch and SafeTensors files are
  conversion and parity inputs. Validate the complete tensor set when packing.

Checkpoint behavior wins over current upstream source. For example, EfficientNet's VALID stem,
asymmetric striding and spatial prototype reductions matter for parity. Golden tensor tests and
comparisons to the actual reference graph are the authority for these details.

## Classification, tagging and embeddings

- Single-label classification uses softmax. Multi-label tags use independent sigmoids.
  Keep score vectors in artifact class order. Rank ties by class ID.
- Pooled embeddings precede the task head. Return per-window features and their recording mean.
  Preserve the channel, frequency and time axes of optional patch embeddings.
- Validate predictions against label names, including datasets with a different class ordering.
  Keep split boundaries at the recording level and group related recordings when possible.

## Augmentation and training

- Speed, gain, translation, overlay and noise operate on mono PCM. Move labels with the audio.
  Overlay retains both sources' events. Exclude padding from segmentation loss. Apply masks and
  mixup to features.
- Native seeded output is a Waylon contract. For cross-language parity use injected parameters
  or traces. Equal seeds alone cannot establish numerical parity.
- Training uses the `training` feature, enabled by default. Keep inference-only builds usable.
  Use an explicit inference device and enable autodiff inside the training boundary.
- Losses consume raw logits. Keep the contrastive projector out of exported representations.
  Freeze both backbone parameters and normalization updates during linear probing.
- Assignment may synchronize detached values to the host, but loss totals must remain connected to
  the model graph and empty target batches must stay finite.
- Resume checkpoints are full precision and include model, optimizer, schedule settings, progress,
  model specification, ordered class names and payload hashes. Use inference Burnpacks to start
  a fresh run or for deployment. Resume only from a training checkpoint directory.

## Licensing

Waylon is AGPL-3.0-only. Keep the repository `LICENSE` and user-facing licensing statements current.
Check separate terms for upstream code, recordings, labels and weights before redistribution.
