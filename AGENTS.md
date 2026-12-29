# Waylon

Use stable Rust from the crate root. CPU is the default.
For benchmarks, read `.waylon-local/HANDOFF.md` if present.

## Pull requests

- Start a topic branch from up-to-date `main`. Run the local checks below, commit the work, push the branch and open a PR against `main`.
- Watch CI through completion. Investigate failures and push fixes to the same branch.
- Once CI passes, have fresh agents who did not implement the changes review the full PR diff against its base.
- Verify findings and fix confirmed issues. Repeat CI and fresh review after each update. Report the PR link, checks and any remaining risks.

## Disk use

- Never put important files in `target/`. Keep runs in `runs/` and essential private files in `.waylon-local/`.
- Check free space before large jobs. Reuse build caches, environments, datasets and weights across agents.
- Remove your scratch files and duplicate downloads before finishing. Verify what remains and its size. Preserve user files.

## Where to start

| Change | Under `src/` |
| --- | --- |
| CLI and API | `main.rs`, `*_cli.rs`, `lib.rs` |
| Models | `catalog.rs` names and tasks, `models/mod.rs` families and heads |
| Weights | `artifact.rs` Burnpacks, `import.rs` conversion, `export.rs` ONNX |
| Input | `audio.rs` windows, `features.rs` spectrograms, `dataset/` labels and splits |
| Training | In `training/`, follow `runtime.rs` → `data.rs` → `loss.rs`. Resume in `checkpoint.rs` |
| Inference | `predictor.rs` batching, `predictor/` scores, `postprocess.rs` boxes |
| Evaluation | `validation.rs`, `metrics.rs`, `bench_cli.rs` |

## Editing

- Trace callers. Fix shared behavior once. Use enums for mutually exclusive states.
- Breaking changes are fine during development. Update callers and docs together and skip compatibility shims.
- Keep graphs in Rust/Burn. For new models, verify features, shapes and outputs against upstream weights. Test training, resume and export.
- Preserve catalog names, class order and frontend settings. Burn field names are tensor paths.
- Use mono PCM and float32 `[batch, 1, frequency, time]`. Bound events by real duration and source Nyquist.
- Split by recording or group. Move labels with audio. Keep seeded sampling reproducible.
- Train on logits. Freeze normalization with weights. Resume from full checkpoints.
- Use softmax for classes and sigmoid for tags. Stitch frames before thresholding. Suppress boxes per class across windows.
- Keep docs tiny. Show a tested command. Leave flags in `--help` and API details in rustdoc. Keep the README layout and one docs link.
- Preserve AGPL-3.0-only. Check redistribution terms for data and weights.

## Verify

```console
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

Run converter tests with `uv run --locked --project tools python -m unittest discover tools/converters`.
Set `WAYLON_BIN` to a built CLI to include the installed import check.
Keep Python tools in the repository. Verify `cargo package --list --locked` contains no `tools/` entries or Python files. Independent references live in `tools/verify`.

Use `Device::flex()` for offline tests. See [CI](.github/workflows/ci.yml) for feature, model, ONNX and WGPU checks.
For CUDA, compare changing windows with CPU in release mode.

```console
cargo test --locked --release --features cuda --test workflows cuda_ -- --ignored --test-threads 1
```
