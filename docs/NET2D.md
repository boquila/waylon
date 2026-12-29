# Net2d onset detector

Net2d detects short ultrasonic events between 10 and 120 kHz. Each event
has a label, confidence, start and end in seconds, and a frequency range
in Hz. The architecture follows the
[Net2DFast approach](https://www.biorxiv.org/content/10.1101/2022.12.14.520490v2.full)
with a frequency-aware U-Net and temporal attention. Waylon takes class
names from your dataset or checkpoint.

Use full-speed recordings. A 256 kHz recording covers the model's entire
band. A phone recording at 48 kHz carries frequencies up to 24 kHz. For
lower-frequency events, start with a compact detector and a matching
[audio configuration](AUDIO.md).

## Import a local model

Use a waveform ONNX graph with the supported layout below, or a BQ v1
container holding that graph and its labels. From a Waylon checkout with
`uv` and the `waylon` CLI installed, run the following commands.

```console
uv run tools/net2d/convert.py --source detector.onnx --output net2d.safetensors
waylon pack-weights --architecture net2d --state net2d.safetensors
waylon info --model net2d.bpk
waylon predict --model net2d.bpk --source recording.wav --stride 0.25 --confidence 0.25 --json
```

The converter writes 42 tensors and a sibling `net2d.json`. Packing stores
the weights, frontend and class table in `net2d.bpk`. Inference runs in
Rust with this file alone. Use a fresh output name on each conversion.

- Use `--source detector.bq` for a BQ container.
- The converter reads the container's ordered labels or the ONNX metadata
  field `class_names`. To supply missing labels or override display names,
  add `--labels classes.json`. A JSON array of strings, an object containing
  `classes` or `class_names`, a text file with one name per line, or a CSV
  with `index,label` all work. Preserve the original order and omit background.
- Use `--sha256` and `--labels-sha256` to check local files against known
  digests. Waylon ships the converter without third-party weights or labels.

Verify a converted model against its original graph using a generated
half-second WAV with ten descending sweeps in noise.

```console
uv run tools/net2d/verify.py --model net2d.bpk --reference detector.onnx
```

The check compares 2,048,000 spatial features, 32 pooled values and the
decoded detections at confidence 0.25. It runs ONNX Runtime on the original
graph and the Waylon CLI on the same mono PCM. Use a trusted graph with
`scores`, `class_id`, `start_time`, `end_time`, `low_freq` and `high_freq` outputs.
Add `--waylon target/release/waylon` to select a local build. Compare equal
input rates when checking other software because resampling filters differ.
Check accuracy and choose a threshold on held-out recordings from your site.

## Train on your labels

Use the [event CSV format](DATASETS.md#detect-events). Leave out the
`audio` block in your dataset YAML to select the Net2d preset.

```yaml
task: detect
train: events-train.csv
val: events-val.csv
names: [click, sweep]
```

```csv
path,label,start_time,end_time,low_freq,high_freq,group
train/001.wav,sweep,0.082,0.087,31000,71000,site-a
train/001.wav,click,0.212,0.216,19000,85000,site-a
train/002.wav,,,,,,site-a
```

Run a single training step to check labels and memory requirements. The
second command fits the classification and size heads of a converted model.

```console
waylon train --architecture net2d --data data.yaml --batch 1 --dry-run
waylon train --model net2d.bpk --data data.yaml --train-backbone frozen --batch 2 --epochs 10
```

Transfer copies the size head, background row and classifier rows whose
names match. New labels start with fresh rows. A new model trained from
scratch starts with a 1% total foreground prior at zero features.
[Onset targets](https://github.com/macaodha/batdetect2/blob/1920373c8cf2153580a97ef2a0cd47529764a1c9/src/batdetect2/train/losses.py)
use a Gaussian with a standard deviation of two cells. The objective combines
foreground focal loss, twice the class focal loss and 0.1 times the masked
absolute error of the two extents. At most one size pair fits at a given
onset and lower frequency.

The source graph retains three batch normalizations directly after pooling.
It folds the other normalizations into convolution weights and biases. Those
folded layers stay convolutions during fine-tuning, so training from this
artifact cannot recover the original normalization statistics, optimizer
state or training trajectory. Save a Waylon checkpoint to resume training.

## Model layout

1. A window spans 128,000 samples at 256 kHz. Center a periodic 512-sample
   Hann using reflection padding and compute magnitudes every 128 samples.
   Keep FFT bins 20 through 239 in ascending order. Scale magnitudes by
   2³¹, run PCEN with zero initial state and smoothing coefficient 0.048765622,
   subtract each row's time mean and apply ReLU. Half-pixel bilinear
   interpolation maps 220 × 1001 values to 128 × 500.
2. The [backbone](https://github.com/macaodha/batdetect2/blob/1920373c8cf2153580a97ef2a0cd47529764a1c9/src/batdetect2/models/backbones.py)
   appends four silent time columns. Each of three stages concatenates a
   frequency coordinate from −1 to 1, applies a 3 × 3 convolution, 2 × 2
   max pooling, batch normalization and ReLU. Output widths are 32, 64
   and 128 channels.
3. A 256-channel context layer feeds a 16 × 1 convolution that collapses
   frequency. Self-attention across 63 time steps divides dot products by
   256. The projected context is added back across all frequency rows.
4. Three bilinear upsampling stages use frequency coordinates and additive
   skips. A final refinement convolution and crop give 32 × 128 × 500
   spatial features. Two 1 × 1 heads produce `C + 1` logits with background
   last and two raw sizes in grid cells.
5. Sum the foreground softmax probabilities for event confidence. Take
   the highest-scoring foreground class at each 9 × 9 local maximum and
   retain at most 50 peaks per window. Each cell represents the event's
   start and lowest frequency. Time advances by 1 ms per cell and frequency
   by 859.375 Hz. Clamp negative extents to zero and discard empty boxes.
   The predictor clips results to real audio and suppresses overlapping
   detections of the same class across windows.
