# Pretrained weights

[Set up the Python tools](README.md#python-tools) before converting weights. Commands like `predict --pretrained` cache verified weights for offline use. Set `WAYLON_CACHE` to change the location. Check each model's license.

## AudioSet

```console
waylon models --pretrained
waylon predict --pretrained mobilenet-v1 --source recording.wav
```

Try [EfficientAT](https://github.com/fschmid56/EfficientAT) for ten-second tags (`mn04` or `mn10`).
For times use [frame-wise MobileNet](https://github.com/theMoro/EfficientSED). Try `--hysteresis 0.75` to extend events to quieter edges.

```console
waylon predict --pretrained fmn04 --source recording.wav --confidence 0.5 --median-frames 9
```

## EfficientNet-B3

Use `pack-weights` for a standalone `.bpk` or to choose a task.

```console
waylon pack-weights --architecture efficientnet-b3 --pretrained --task embeddings
waylon train --model efficientnet-b3.bpk --data sounds --train-backbone frozen --no-augment
```

Uses the [Perch 2.0 PyTorch port](https://huggingface.co/matijama/perch-v2-pytorch). Omit `--task embeddings` to include the classifier. For tags use `--task tag --logit-scale 0.97 --logit-bias -10`. Calibrate thresholds locally.

## EfficientNet Dual

Fine-tune [BirdNET 2.4](https://zenodo.org/records/15050749) ([CC BY-NC-SA 4.0](https://birdnet-team.github.io/BirdNET-Analyzer/stable/models.html#licenses)) on your own recordings.

```console
waylon train --pretrained efficientnet-dual --data sounds --learning-rate 0.0001 --epochs 10
```

## EfficientNetV2-S

Uses the full FP32 [BirdNET+ V3](https://zenodo.org/records/24362980) graph and class table.

```console
waylon predict --pretrained efficientnet-v2-s --source recording.wav --top-k 5 --confidence 0
```

## Net2d

Use full-speed ultrasound. The [Boquila conversion](https://huggingface.co/boquila/batdetect) uses BatDetect2 UK weights ([CC BY-NC 4.0](https://github.com/macaodha/batdetect2/blob/main/LICENSE.md)).

```console
waylon predict --pretrained net2d --source recording.wav --stride 0.25
```

## YOLO11s

```console
waylon predict --pretrained yolo11s --source recording.wav --rolling-floor --confidence 0.15
```

Uses [BirdBox weights](https://github.com/birdnet-team/BirdBox/releases/tag/v2.2.2) with Waylon’s overlap suppression. `--rolling-floor` estimates noise over the last minute. ONNX uses each three-second clip.
