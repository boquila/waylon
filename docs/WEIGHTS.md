# Import pretrained weights

Run from the checkout with `uv`. Inference needs only the `.bpk` file. Preserve upstream licenses and attribution.

## EfficientNet-B3 · 5 s at 32 kHz

Download `encoder.safetensors` from the [PyTorch port](https://huggingface.co/matijama/perch-v2-pytorch/tree/f1171a27d83ee4a4871289daf3a846e46d6961d6) of [Perch 2.0](https://github.com/google-research/perch/blob/main/chirp/models/perch_2.py) (Apache-2.0).

```console
uv run tools/efficientnet/convert.py --source encoder.safetensors --output features.safetensors
waylon pack-weights --architecture efficientnet-b3 --state features.safetensors
waylon predict --model efficientnet-b3.bpk --source recording.wav --embeddings
```

For classification, convert `--source model.safetensors --labels labels.csv` from that revision or a labeled `.bq`. Predict without `--embeddings`.

Softmax picks a class even in silence. For tags add `--task tag --logit-scale 0.97 --logit-bias -10` during conversion. Test thresholds locally.

## EfficientNetV2-S · 3 s at 32 kHz

Save the [BirdNET+ V3](https://zenodo.org/records/24362980) [three-head model](https://github.com/birdnet-team/birdnet-V3.0-dev/blob/main/docs/model.md) (full FP32) and labels as `model.onnx` and `labels.csv` (Apache-2.0).

```console
uv run tools/efficientnet_v2/convert.py --source model.onnx --labels labels.csv --label-column common_name --index-column ix --output tags.safetensors
waylon pack-weights --architecture efficientnet-v2-s --state tags.safetensors
waylon predict --model efficientnet-v2-s.bpk --source recording.wav --top-k 5 --confidence 0
```

Start with `--train-backbone frozen` for transfer. Convolutions already include batch normalization.

## EfficientNet Dual · 3 s at 48 kHz

Extract the [BirdNET 2.4 Keras archive](https://zenodo.org/records/15050749) ([CC BY-NC-SA 4.0](https://birdnet-team.github.io/BirdNET-Analyzer/stable/models.html#licenses)). Fine-tune on your own class folders.

```console
uv run tools/efficientnet_dual/convert.py --source audio-model.h5 --labels labels/en_us.txt --output dual.safetensors
waylon pack-weights --architecture efficientnet-dual --state dual.safetensors
waylon train --model efficientnet-dual.bpk --data sounds --learning-rate 0.0001 --epochs 10
```

## AudioSet tags

Choose [AST Base](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) (BSD-3-Clause), [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) or [PANNs CNN6 by Kong et al.](https://doi.org/10.5281/zenodo.3987831) (CC BY 4.0).

```console
uv run tools/ast/convert.py --official
waylon pack-weights --architecture ast-base --state ast-base.safetensors

uv run tools/mobilenet/convert.py --official
waylon pack-weights --architecture mobilenet-v1 --state mobilenet-v1.safetensors

uv run tools/cnn6/convert.py --official
waylon pack-weights --architecture cnn6 --state cnn6.safetensors
```

## Net2d · 0.5 s at 256 kHz

Use a [BatDetect2](https://github.com/macaodha/batdetect2) Net2DFast waveform graph or matching `.bq` with full-speed ultrasonic recordings (10–120 kHz). Supply missing labels with `--labels classes.json`.

```console
uv run tools/net2d/convert.py --source detector.onnx --output net2d.safetensors
waylon pack-weights --architecture net2d --state net2d.safetensors
waylon predict --model net2d.bpk --source recording.wav --stride 0.25
```

## Verify conversions

```console
uv run tools/verify_pretrained.py --model efficientnet-b3.bpk --reference encoder.safetensors
uv run tools/verify_pretrained.py --model efficientnet-v2-s.bpk --reference model.onnx
uv run tools/net2d/verify.py --model net2d.bpk --reference detector.onnx
```

Measure accuracy separately with `waylon val`.
