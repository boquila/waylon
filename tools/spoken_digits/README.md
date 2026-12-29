# Learn from 40 labels

```console
uv run tools/spoken_digits/prepare.py --out-dir digits --few-shot 42 7 123
waylon --threads 4 pretrain --architecture tiny-cnn --data digits --objective simclr --batch 32 --epochs 20 --seed 42 --speed 0.1 --gain-db 24 --cosine --name features
waylon --threads 4 train --model runs/features/exports/best.bpk --data digits/few-42.yaml --seed 42 --batch 8 --epochs 40 --learning-rate 0.003 --speed 0.1 --gain-db 24 --cosine --no-val --name few
waylon val --model runs/few/exports/last.bpk --data digits --split test
```

[Spoken digits](../../docs/TRAINING.md#spoken-digits). Pretrain on 2,000 clips without labels. Fine-tune on one clip per digit per training speaker. Match `few-42.yaml` and `--seed 42` when changing seeds.

| TinyCNN | Mean test accuracy |
| --- | ---: |
| From scratch | 24.4% |
| BYOL | 42.6% |
| SimCLR | 42.9% |

Three labeled subsets, one test speaker. Each pretrained encoder was reused across subsets.
