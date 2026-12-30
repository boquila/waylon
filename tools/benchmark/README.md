# Compare inference

```console
cargo build --release --locked --example benchmark
uv run tools/benchmark/compare.py --model ast-base.bpk --reference ast-base.onnx --batch 1 --threads 4
```

For upstream models, activate a virtual environment with NumPy. Include PyTorch and Transformers for AST, or TensorFlow and tf-keras for YAMNet.

```console
uv run --no-project python tools/benchmark/compare.py --backend torch --model ast-base.bpk --reference ast/
uv run --no-project python tools/benchmark/compare.py --backend tensorflow --model mobilenet-v1.bpk --reference yamnet/
```

Use a local Hugging Face checkpoint or a trusted YAMNet directory containing its Python files and weights.
For GPU, build with `--features gpu` and pass `--device gpu`. On AST Base, `--fp16` compares mixed WGPU inference with a half-precision CUDA model.

Both runtimes process the same mono samples through score readback. Timings exclude loading and warmup.
`--save results.json` records every batch time and input checksum.
