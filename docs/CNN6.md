# Pretrained CNN6

CNN6 is a small general audio tagger from the [PANNs paper](https://arxiv.org/abs/1912.10211).
It assigns independent scores to 527 AudioSet classes. A single 10-second
window can contain several sounds. The model also produces a 512-value
embedding per window, useful for similarity search or a new classifier.

## Get a working model

Run these commands from the Waylon checkout with
[uv](https://docs.astral.sh/uv/) and the `waylon` CLI installed. Replace
`recording.wav` with a local recording.

```console
uv run tools/cnn6/convert.py --official --output cnn6.safetensors
waylon pack-weights --architecture cnn6 --state cnn6.safetensors
waylon predict --model cnn6.bpk --source recording.wav --confidence 0 --top-k 5 --json
waylon predict --model cnn6.bpk --source recording.wav --embeddings --output features.json
```

`--official` downloads the [CNN6 checkpoint from Zenodo](https://zenodo.org/records/3987831)
and the [ordered label CSV](https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/b28b633fa531467e99811d3da6b27f6b505f9b69/metadata/class_labels_indices.csv).
The converter verifies both SHA-256 digests before loading the state
dictionary. It writes `cnn6.safetensors` and `cnn6.json`. Packing embeds the
weights, class table and audio settings in `cnn6.bpk`. Only the Burnpack is
needed for Rust inference. Use fresh output filenames for repeated conversions.

The converter uses CPU PyTorch 2.11 with `weights_only=True` for the
original 2019 checkpoint format. The download is about 24 MB plus Python
dependencies on the first run. Normal inference needs no Python environment.

## Use local files

For a reproducible check or an offline conversion, keep the original files.
The following links are pinned to the same inputs as `--official`.

| Input | SHA-256 |
| --- | --- |
| [cnn6.pth](https://zenodo.org/records/3987831/files/Cnn6_mAP=0.343.pth?download=1) | `8a17541944f2623a2a0164e072ac2f915dcedca99968083cc44bfbc7eb682275` |
| [labels.csv](https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/b28b633fa531467e99811d3da6b27f6b505f9b69/metadata/class_labels_indices.csv) | `cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429` |

```console
uv run tools/cnn6/convert.py --source cnn6.pth --labels labels.csv --output local.safetensors
waylon pack-weights --architecture cnn6 --state local.safetensors --output local.bpk
uv run tools/verify_pretrained.py --model local.bpk --reference cnn6.pth
```

For custom models, supply a matching CNN6 PyTorch state dictionary directly
or under `model` or `state_dict`. The classifier key is `fc_audioset` and its
row count must match the label count. Labels can be an indexed CSV with
`display_name` or `label`, a JSON array, or a text file with one name per
line in class order. Only use checkpoints from trusted sources.

## Inference contract

The default preset matches the [upstream CNN6 architecture](https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/pytorch/models.py#L399-L481).
Use weights trained with the same frontend. Waylon recreates the analysis
filters in Rust and ignores the frozen Fourier and mel tensors during import.

1. A mono window at 32 kHz contains 320,000 samples. A 1024-sample periodic
   Hann, 320-sample hop and reflection padding produce 1,001 frames.
   The [frontend](AUDIO.md) computes power in decibels in 64 Slaney mel
   bands spanning 50 Hz to 14 kHz.
2. The network normalizes each mel band and applies four 5 × 5 convolution
   blocks with batch normalization, ReLU and 2 × 2 average pooling. The
   widths are 64, 128, 256 and 512 channels. The converter swaps the time
   and frequency axes of each source kernel for Waylon's frequency-first
   tensors.
3. The final feature map has shape `[512, 4, 62]` per window. Frequency
   averaging followed by the sum of temporal mean and maximum feeds a
   512-unit dense layer and ReLU. A linear layer projects this embedding
   to logits. Each tag gets its own sigmoid score.

The verification command uses deterministic PCM with a swept tone in noise
and silence in separate windows. It checks every spatial feature, window
embedding, recording mean and class score against independent PyTorch
operations using the original checkpoint's DFT and mel weights. Add
`--waylon target/release/waylon` or the Windows `.exe` path to test a local
binary. These checks measure numerical agreement. Evaluate tag thresholds
on held-out recordings from the target environment.

## Attribution

The [Zenodo release](https://doi.org/10.5281/zenodo.3987831) by Qiuqiang Kong,
Yin Cao, Turab Iqbal, Yuxuan Wang, Wenwu Wang and Mark Plumbley lists
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the pretrained
weights. Credit the release and describe the tensor layout conversion when
redistributing a converted model. Waylon ships the converter without the
weights or class list.
