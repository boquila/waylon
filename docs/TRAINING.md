# Train a classifier

```console
waylon data demo --out-dir demo
waylon train --architecture tiny-cnn --data demo --epochs 30 --learning-rate 0.003 --name demo
waylon predict --model runs/demo/exports/best.bpk --source demo/val/low/000.wav --top-k 1
waylon train --resume runs/demo/checkpoints/last --epochs 40
```

Expect `low`. Resume to 40 total epochs. `--batch -1` selects a batch size automatically.

`best.bpk` includes labels, audio settings and weights. Waylon selects it by top-1 accuracy, tag mAP or detection mAP50–95. Without validation, it uses training loss.

## Augmentation

Override defaults with `--augment settings.yaml`. Try `--background ambient.wav` for recorded noise or `--no-augment` for a baseline.

```yaml
gain_db: 4
shift: 0.05
noise_snr_db: 20
time_mask: 0.08
frequency_mask: 0.06
mixup: 0
```

Shifts move event labels too. [SpecAugment](https://arxiv.org/abs/1904.08779) masks time and frequency. [Mixup](https://arxiv.org/abs/1710.09412) blends examples and labels for classification or tagging.

## Unlabeled audio

```console
waylon pretrain --architecture ds-cnn --data recordings --batch 8 --epochs 30 --name features
waylon train --model runs/features/exports/best.bpk --data sounds --train-backbone frozen --epochs 20
```

[SimCLR](https://arxiv.org/abs/2002.05709) needs two or more windows. On [labeled folders](DATASETS.md), `--train-backbone` accepts `frozen`, a count of final stages, or `all` (default).

## Distillation

```console
waylon train --architecture ds-cnn --data demo --teacher runs/demo/exports/best.bpk --epochs 30
waylon distill --teacher runs/demo/exports/best.bpk --student ds-cnn --iterations 20
waylon train --architecture efficientnet-b3 --data sounds --self-distill-after 20 --epochs 40
```

- `--teacher` needs matching audio settings and all student classes. With `pretrain`, it transfers similarities without labels.
- `distill` synthesizes spectrograms without a dataset. Check accuracy on real audio.
- [Perch 2.0](https://arxiv.org/html/2508.04665v1#S2) learns classes and recording identity from mixtures. After epoch 20, prototypes teach a linear classifier. Export keeps the encoder and prototypes.

## Spoken digits

```console
uv run tools/spoken_digits/prepare.py --out-dir digits
waylon train --architecture tiny-cnn --data digits --epochs 30 --batch 32 --workers 6 --seed 42 --learning-rate 0.003 --cosine --name digits
waylon val --model runs/digits/exports/best.bpk --data digits --split test --batch 32
```

[Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) (CC BY-SA 4.0). Four training speakers. Validation and test use different speakers, 500 clips each.

| Single run | Validation top-1 | Test top-1 |
| --- | ---: | ---: |
| Tiny CNN, CPU | 48.4% | 84.8% |
| ResNet, GPU | 78.2% | 85.4% |
