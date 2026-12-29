# Audio EfficientNet and spatial prototypes

Use the encoder alone for a reusable description of each sound window.
Choose the full checkpoint for class scores as well. Both options run on
native Burn after a one-time conversion.

Waylon implements single-channel [EfficientNet](https://arxiv.org/abs/1905.11946)
backbones and a configurable prototype classifier. The B3 configuration
matches the inference architecture of [Perch 2.0](https://arxiv.org/html/2508.04665v1#S2.SS2).
The class names, prototype count and learned weights come from the input
checkpoint. No taxonomy or pretrained weights ship with the crate.

## Try a pretrained encoder

The [PyTorch conversion](https://huggingface.co/matijama/perch-v2-pytorch/tree/f1171a27d83ee4a4871289daf3a846e46d6961d6)
of [Google's model](https://www.kaggle.com/models/google/bird-vocalization-classifier)
provides a 43 MB encoder and a 407 MB full model. The conversion is
maintained by a third party. Its model card lists Apache-2.0. Preserve the
upstream attribution and notices when redistributing converted weights.

Download [encoder.safetensors](https://huggingface.co/matijama/perch-v2-pytorch/resolve/f1171a27d83ee4a4871289daf3a846e46d6961d6/encoder.safetensors)
and keep that filename. From the repository root with
[uv](https://docs.astral.sh/uv/) and `waylon` on your path, run

```console
uv run tools/efficientnet/convert.py --source encoder.safetensors --sha256 1c79a4af7cd9df9e4142d79d6cb2023ce723a71a5e462b00808ff8979e2c091e --output features.safetensors
waylon pack-weights --architecture efficientnet-b3 --state features.safetensors --output features.bpk
waylon predict --model features.bpk --source recording.wav --output features-results.json
```

Replace `recording.wav` with a local recording. The result contains one
1,536-value embedding per window and a mean across the recording. Add
`--stride 2.5` for 50% overlap. Add `--patch-embeddings` to keep the full
spatial map for every window. Large recordings produce large JSON files.

## Try the classifier

Download [model.safetensors](https://huggingface.co/matijama/perch-v2-pytorch/resolve/f1171a27d83ee4a4871289daf3a846e46d6961d6/model.safetensors)
and [labels.csv](https://huggingface.co/matijama/perch-v2-pytorch/resolve/f1171a27d83ee4a4871289daf3a846e46d6961d6/labels.csv)
from the same revision. The following command checks both SHA-256 digests.

```console
uv run tools/efficientnet/convert.py --source model.safetensors --labels labels.csv --sha256 5037ec18e98df023dbe6c570816f669ed99e7d41c1320772d934aeaf9188e097 --labels-sha256 880e19f39355a5e7d50f9c043311fc141f1b113c364cd3379114dd7c4f1151f2 --output full.safetensors
waylon pack-weights --architecture efficientnet-b3 --state full.safetensors --output full.bpk
waylon predict --model full.bpk --source recording.wav --top-k 5 --json
waylon predict --model full.bpk --source recording.wav --embeddings --output embeddings.json
```

Each converter invocation writes a new tensor file and a sibling JSON
manifest. `pack-weights` reads that manifest automatically and stores
everything required for prediction in the Burnpack. Use `--task embeddings`
during conversion to drop the classifier from a full checkpoint.

### Interpret scores

The upstream graph returns raw logits. By default, the converter selects
`classify`, so Waylon applies softmax over all classes in each window.
This follows the [training objective](https://arxiv.org/html/2508.04665v1#S2.SS3)
and the softmax setting in the tested BQ metadata. Softmax scores compete
with one another. Even silence will return a top-ranked label.

To experiment with independent scores, use `--task tag`. The
[Google Hoplite settings](https://github.com/google-research/perch-hoplite/blob/75fd8a4a3cd4c33c4ccd34ddbf748d8c0027184e/perch_hoplite/zoo/model_configs.py#L331-L337)
and [PyTorch prediction helper](https://github.com/matijama/perch-v2-pytorch/blob/70830fb6770a72f582689cbf0fd9174f319ccbed/perchv2_pytorch/model.py)
apply an affine transform to the logits. The flags below fold that transform
into the prototype mixture and bias. The tag predictor then applies sigmoid.
This gives `sigmoid(0.97 * logit - 10)` without an extra inference step.

```console
uv run tools/efficientnet/convert.py --source model.safetensors --labels labels.csv --task tag --logit-scale 0.97 --logit-bias -10 --output tags.safetensors
waylon pack-weights --architecture efficientnet-b3 --state tags.safetensors --output tags.bpk
waylon predict --model tags.bpk --source recording.wav --confidence 0 --top-k 5 --json
```

The transform alone does not reproduce every wrapper. For example, the
Hoplite ONNX preset also rescales input peaks. Waylon preserves PCM gain.
The [official model card](https://www.kaggle.com/models/google/bird-vocalization-classifier)
warns that scores can be unreliable, especially for rare labels. Treat the
scores as rankings until you assess thresholds using local positive and
negative examples held out by site or recording.

## Convert a matching ONNX graph

The converter also accepts a local BQ v1 file with an embedded ONNX graph
and class table, or a standalone ONNX graph with an ordered label file.
Use only files from a trusted source. Neither command fetches a model.

```console
uv run tools/efficientnet/convert.py --source model.bq --output from-bq.safetensors
waylon pack-weights --architecture efficientnet-b3 --state from-bq.safetensors --output from-bq.bpk
uv run tools/efficientnet/convert.py --source model.onnx --labels labels.csv --output from-onnx.safetensors
waylon pack-weights --architecture efficientnet-b3 --state from-onnx.safetensors --output from-onnx.bpk
```

This importer expects a single-channel export with 160,000 waveform
samples or a 500 × 128 time-first spectrogram per example. It reads inline
float tensors, a `Conv → Transpose → Mul → Add` normalization sequence,
`MatMul → Add` squeeze layers and a spatial prototype head. It is specific
to that graph layout. Re-exported, quantized or optimized graphs can
change those patterns. The imported affine normalization is equivalent
for inference. Choose PyTorch SafeTensors for fine-tuning when available
because they preserve the original batch normalization statistics.

## Architecture

Each 5-second window is 160,000 mono samples at 32 kHz. The
[audio frontend](AUDIO.md) produces 128 mel bands and 500 frames. Its
640-sample symmetric, normalized Hann window uses 320-sample hops with
160 samples of zero padding at both ends. The 1,024-point FFT magnitude
feeds HTK mel triangles from 60 Hz to 16 kHz. Compression is
`0.1 * ln(max(magnitude, 1e-5))`.

| Model | Stem channels | Channels per stage | Blocks per stage | Embedding |
| --- | ---: | --- | --- | ---: |
| `efficientnet-b0` | 32 | 16, 24, 40, 80, 112, 192, 320 | 1, 2, 2, 3, 3, 4, 1 | 1,280 |
| `efficientnet-b3` | 40 | 24, 32, 48, 96, 136, 232, 384 | 2, 3, 3, 5, 5, 6, 2 | 1,536 |

The valid 3 × 3 stem has stride 2. Each stage contains mobile inverted
bottlenecks with depthwise convolution and squeeze-and-excitation. Stage
kernels are 3, 3, 5, 3, 5, 5, 3. The first block in stages 2, 3, 4 and 6
halves the grid with `SAME_UPPER` padding. The first stage preserves the
internal width and later stages expand sixfold. The gate bottleneck width
is one quarter of the block's input channels. Repeated blocks add the input
via a residual connection. The final 1 × 1 projection yields the spatial map.

The [reference architecture](https://github.com/google-research/perch/blob/26322eeab8c2359f6cd6929b240d51a6385b2f8a/chirp/models/perch_2.py)
and [MBConv implementation](https://github.com/google-research/perch/blob/26322eeab8c2359f6cd6929b240d51a6385b2f8a/chirp/models/efficientnet.py)
describe this family. For the released B3 checkpoint the ONNX graph and
[PyTorch implementation](https://github.com/matijama/perch-v2-pytorch/blob/70830fb6770a72f582689cbf0fd9174f319ccbed/perchv2_pytorch/model.py)
agree on SiLU activations, batch normalization epsilon `1e-5`, and the
16 × 4 time-frequency output grid. The paper describes a different grid.
Waylon transposes imported kernels once and stores spatial features as
`[channels, frequency, time]`, yielding `[1536, 4, 16]` per B3 window.

The mean of all spatial features gives the embedding. The optional
[prototype classifier](https://github.com/google-research/perch/blob/26322eeab8c2359f6cd6929b240d51a6385b2f8a/chirp/models/heads.py#L104-L160)
normalizes each feature vector, scores its dot product with each normalized
prototype and takes the strongest location for each prototype. A weighted
sum across that class's prototypes plus a bias gives the logit. The full
checkpoint has four prototypes per class and 14,795 classes. Its 90.9 million
prototype coefficients account for most of the artifact size.

For training, `--prototypes 4` requests a prototype classifier. Training
uses normalized directions and nonnegative mixing weights. The
orthogonality penalty encourages distinct prototypes within a class.
The inference copy folds the normalization and sign constraint into
its parameters. Conversion discards the original prototype lengths and
clips negative mixing weights to zero. Use a converted artifact to start
a new run. Keep resumable checkpoints to preserve unconstrained parameters
and optimizer state. The source paper additionally describes a separate
source-prediction head and two phases of self-distillation. The released
inference weights contain the encoder and the prototype head.

## Verify the conversion

Run small synthetic conversion tests without downloading any model.

```console
uv run tools/efficientnet/test_convert.py
```

Compare the public CLI with independent PyTorch operations using the
**original** SafeTensors file or with ONNX Runtime using the **source** BQ
or ONNX waveform graph. Verification generates one PCM file with a frequency
sweep in noise followed by silence. It checks every spatial feature,
window embedding, recording mean and class score, plus each top class.

```console
uv run tools/verify_pretrained.py --model features.bpk --reference encoder.safetensors
uv run tools/verify_pretrained.py --model full.bpk --reference model.safetensors
uv run tools/verify_pretrained.py --model tags.bpk --reference model.safetensors --logit-scale 0.97 --logit-bias -10
uv run tools/verify_pretrained.py --model from-bq.bpk --reference model.bq
```

Use `--waylon target/release/waylon` or the Windows `.exe` path to test a
local binary. Use `--device gpu` with a GPU build. The larger Rust-only
checks run with the following command.

```console
cargo test --release --lib models::efficientnet::tests -- --include-ignored
```
