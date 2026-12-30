# Train a classifier

```console
waylon data demo --out-dir demo
waylon train --architecture tiny-cnn --data demo --epochs 30 --learning-rate 0.003 --name demo
waylon predict --model runs/demo/exports/best.bpk --source demo/val/low/000.wav --top-k 1
waylon train --resume runs/demo/checkpoints/last --epochs 40
```

Expect `low`. Resume to 40 total epochs. Add `--name copy` to preserve the original run.

Use `--batch -1` for AutoBatch or `--json` for live metrics.

For rare classes try `--balance 0.5`. For sparse tags or segments try `--asymmetric`.

Use `--select best-f1` to pick the epoch by validation F1. Reuse its cutoff and event settings with `predict --best-f1` or `val --split test --best-f1`.

Segmentation validation sorts frame scores in 32 MiB chunks and uses temporary disk for larger splits. Use `val --events-only` to skip frame AP.

For scratch training, try `--window-size 2 --n-bins 96 --compression pcen`. Pretrained models keep their audio settings.

`best.bpk` includes labels, audio settings and weights. To repeat a run from scratch, use `waylon train --config runs/demo/args.yaml`.

For long recordings, single-crop classification and tagging cache up to 1 GiB of decoded audio on temporary disk after RAM fills. Set `--crop-cache-mb 0` to disable it.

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

`--speed 0.1` varies playback by ±10% and moves event labels. Masks hide times and frequencies.

`--overlay 0.3` mixes audio 30% of the time and keeps both sets of tags or events. `--mixup` blends features and labels for classification or tagging.

## Unlabeled audio

```console
waylon pretrain --architecture ds-cnn --data recordings --batch 8 --epochs 30 --name features
waylon train --model runs/features/exports/best.bpk --data sounds --train-backbone frozen --epochs 20
```

Pretraining uses SimCLR by default. Try `--objective byol` for small batches. Both need two or more windows per batch.

Tune `all` stages or just the last few with `--train-backbone 2`. Use `--train-backbone frozen --no-augment` to cache fixed features.

## Distillation

```console
waylon train --architecture ds-cnn --data demo --teacher runs/demo/exports/best.bpk --epochs 30
waylon distill --teacher runs/demo/exports/best.bpk --student ds-cnn --iterations 20
waylon train --architecture efficientnet-b3 --data sounds --self-distill-after 20 --epochs 40
```

- `--teacher` needs matching audio settings and all student classes. With `pretrain`, it transfers similarities without labels.
- `distill` synthesizes spectrograms without a dataset. Check accuracy on real audio.
- [Perch 2.0](https://arxiv.org/html/2508.04665v1#S2) learns classes and recording identity from mixtures. After epoch 20, prototypes teach a linear classifier. Export keeps the encoder and prototypes.

## Field recordings

[Train on Powdermill](https://github.com/boquila/waylon/blob/main/tools/powdermill/README.md) to tag, detect or time bird calls.

## Spoken digits

Run from the root of a [Waylon checkout](https://github.com/boquila/waylon).

```console
uv run tools/spoken_digits/prepare.py --out-dir digits
waylon train --architecture resnet --data digits --epochs 30 --batch 32 --workers 6 --seed 42 --learning-rate 0.003 --cosine --speed 0.1 --gain-db 24 --name digits --device gpu
waylon val --model runs/digits/exports/best.bpk --data digits --split test --batch 32
```

[Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) (CC BY-SA 4.0). Four training speakers. Validation and test use different speakers, 500 clips each.

Mean top-1 across seeds 42, 7 and 123 was **97.0% validation** and **93.0% test**. Omit `--device gpu` for CPU training. [Try 40 labels](https://github.com/boquila/waylon/blob/main/tools/spoken_digits/README.md).
