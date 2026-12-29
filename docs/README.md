# Waylon

[Datasets](DATASETS.md) · [Training](TRAINING.md) · [Pretrained weights](WEIGHTS.md)

## Run the [quickstart](../README.md#quickstart) detector

```console
waylon predict --model runs/detector/exports/best.bpk --source events/val --plot plots --output results
waylon predict --model runs/detector/exports/best.bpk --source events/val --csv events.csv --quiet
waylon val --model runs/detector/exports/best.bpk --data events
```

Open `plots/002.wav.svg` or `results/002.wav.json` (seconds and Hz). Use `-o calls.jsonl` for one file.

Filter with `--class low`. For overlapping windows, try `--trim-overlap` to reduce duplicate detections. For classes and tags, `--aggregate` ranks the whole recording.

## Find similar sounds

```console
waylon index --model best.bpk --source recordings -o audio.wli
waylon search --model best.bpk --query clip.wav --index audio.wli
```

Try `--query a.wav b.wav --negative wind.wav --per-recording 1`. For a single search, replace `--index audio.wli` with `--source recordings`.

For independent searches in one index scan, replace `--query clip.wav` with `--queries queries.json`. Use a JSON array like `[{"positive":["a.wav"]},{"positive":["b.wav"],"negative":["wind.wav"]}]`.

## Rust

Run `cargo add waylon` in your project. In this checkout, [training](../examples/train.rs) and [search](../examples/search.rs) share `runs/waylon-example/`.

```console
cargo run --release --example train
cargo run --release --example search
```

Use `Model::pretrained(ModelId::MobileNetV1)?` or `Model::new("best.bpk")?`. Pass mono PCM with `model.inference((samples, 16_000))?`. For live input, use `waylon stream --help` or [feed microphone buffers](../examples/live.rs).

## GPU

The first run compiles kernels. Check the installed [backends](../README.md#backends).

```console
waylon check-gpu
waylon check-gpu --device cuda
```

## ONNX

```console
waylon export --model runs/detector/exports/best.bpk --dynamic-batch --profile compact
```

Export verifies outputs with `uv` and ONNX Runtime. Try `--precision fp16` for smaller weights or `--profile embeddings` to drop the task head.

Feed `waveform` mono float32 `[batch, samples]` at the model’s sample rate. Zero-pad the last window.

For detections, discard zero scores, add window offsets, clip to real audio and suppress duplicate boxes per class.

## Speed

```console
waylon bench --model runs/detector/exports/best.bpk --batch 1,4 --threads 1,4,8 --save baseline.json
waylon bench --compare baseline.json --fail-on-regression 5
waylon bench train --architecture tiny-cnn,ds-cnn --steps 2
```

Compare windows per second on identical hardware. The check fails if throughput drops more than 5%.

On Vulkan or CUDA, try `--graph` for repeated batches. Add `--fp16` for AST Base or large EfficientNet heads.
