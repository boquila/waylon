# Pretrained weights

Install `uv` for conversion. Inference needs only the `.bpk`. Check the upstream license before sharing weights.

## AudioSet

```console
waylon pack-weights --architecture mobilenet-v1 --official
waylon predict --model mobilenet-v1.bpk --source recording.wav
```

Choose [MobileNet V1](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet), [CNN6](https://doi.org/10.5281/zenodo.3987831) or [AST Base](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) with `waylon models --official`.

## EfficientNet-B3

Get `encoder.safetensors` from the [Perch 2.0 PyTorch port](https://huggingface.co/matijama/perch-v2-pytorch/tree/f1171a27d83ee4a4871289daf3a846e46d6961d6).

```console
waylon pack-weights --architecture efficientnet-b3 --source encoder.safetensors
waylon predict --model efficientnet-b3.bpk --source recording.wav --embeddings
```

For classification use `--source model.safetensors --labels labels.csv` or a labeled `.bq`. For simultaneous tags add `--task tag --logit-scale 0.97 --logit-bias -10`. Calibrate thresholds locally.

## EfficientNet Dual

Extract the [BirdNET 2.4 Keras archive](https://zenodo.org/records/15050749) ([CC BY-NC-SA 4.0](https://birdnet-team.github.io/BirdNET-Analyzer/stable/models.html#licenses)). Fine-tune on your own class folders.

```console
waylon pack-weights --architecture efficientnet-dual --source audio-model.h5 --labels labels/en_us.txt
waylon train --model efficientnet-dual.bpk --data sounds --learning-rate 0.0001 --epochs 10
```

## EfficientNetV2-S

Use the full FP32 three-head [BirdNET+ V3](https://zenodo.org/records/24362980) graph and class table.

```console
waylon pack-weights --architecture efficientnet-v2-s --source model.onnx --labels labels.csv --label-column common_name --index-column ix
waylon predict --model efficientnet-v2-s.bpk --source recording.wav --top-k 5 --confidence 0
```

## Net2d

Use a [BatDetect2](https://github.com/macaodha/batdetect2) Net2DFast waveform graph or matching `.bq` with full-speed ultrasonic recordings. Supply missing labels with `--labels classes.json`.

```console
waylon pack-weights --architecture net2d --source detector.onnx
waylon predict --model net2d.bpk --source recording.wav --stride 0.25
```
