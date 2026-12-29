# Distill a smaller audio model

Use a larger model as a frozen teacher while training a compact student.
The teacher sees the same augmented spectrograms as the student. The
optimizer updates only the student. You can deploy its Burnpack on its own.

| Student task | Teacher task | Knowledge transferred |
| --- | --- | --- |
| `classify` | `classify` | Relative probabilities of the student's classes |
| `tag` | `tag` | Independent probabilities of the student's tags |
| `embeddings` | `embeddings`, `classify` or `tag` | Similarities between audio windows |

Use embedding pretraining if your recordings are unlabeled or your class
names differ from those in the teacher. Detection is currently unsupported.

## Try it locally

Run these commands in a fresh directory with a training build of Waylon.
The [synthetic demo](DATASETS.md) generates all the required audio.

```console
waylon data demo --out-dir demo
waylon train --architecture resnet --data demo/data.yaml --batch 4 --epochs 12 --name teacher
waylon train --architecture tiny-cnn --data demo/data.yaml --batch 4 --epochs 12 --name student --teacher runs/teacher/exports/best.bpk --teacher-weight 0.5 --teacher-temperature 2
waylon val --model runs/student/exports/best.bpk --data demo/data.yaml
```

The demo exercises the full training and export path. To measure the value
of distillation, train the same student without `--teacher` and its options.
Compare both on recordings held out by site or session. A teacher that
confuses your sounds can reduce student accuracy.

## Transfer an encoder to new labels

Start with a local [EfficientNet-B3 encoder](EFFICIENTNET.md) called
`features.bpk` or another compatible Burnpack. Put your training audio in
`recordings/` and save this manifest as `unlabeled.yaml`.

```yaml
task: embeddings
train: recordings
```

Use at least two training windows. Larger batches give the model more
examples to compare. For a first check, add `--dry-run` to test one batch.

```console
waylon pretrain --architecture ds-cnn --data unlabeled.yaml --teacher features.bpk --batch 2 --epochs 2 --name compact
waylon train --model runs/compact/exports/best.bpk --data local.yaml --batch 2 --epochs 2 --name local
```

Replace `local.yaml` with a [labeled dataset](DATASETS.md). The second
command starts from the student encoder and learns a new task head.
Increase the batch size and epoch count for real experiments.

When starting from scratch, omit `audio` in the dataset to inherit the
teacher's [frontend](AUDIO.md). With `--model`, the student retains its own
audio settings. Both need the same sample rate, window duration, framing,
FFT, frequency bands and compression. The stride between windows can differ.

## Tune the objective

The loss is `(1 - w) * task_loss + w * distillation_loss`. Set `w` using
`--teacher-weight`, strictly between zero and one. The default is 0.5.

**Classification and tagging.** Every student label must appear in the
teacher's class table with the same spelling and case. Waylon selects and
reorders linear or prototype weights once at load time. Extra teacher
classes are dropped. With classification, softmax renormalizes over the
selected subset. A teacher can therefore give high relative confidence to
one selected class even when it prefers an excluded class overall.

Waylon divides both sets of logits by `--teacher-temperature` (default 2).
Higher values soften predictions. It computes the KL divergence from
teacher to student and multiplies by the squared temperature, following
[Hinton, Vinyals and Dean](https://arxiv.org/abs/1503.02531).
Classification uses one categorical distribution per window. Tagging uses
one Bernoulli distribution per tag and averages the divergences. This gives
the same student gradients as soft-target binary cross-entropy at the same
temperature and scaling. [EfficientAT](https://arxiv.org/abs/2211.04772)
illustrates distillation for multi-label audio tagging.

**Embedding pretraining.** The teacher head is discarded. For each
microbatch, both encoders compute cosine similarities between every pair
of augmented views using pooled embeddings. Waylon minimizes the mean
squared difference between the two similarity matrices, excluding the
diagonal. This adapts the idea of [similarity-preserving distillation](https://arxiv.org/abs/1907.09682)
to audio. The embeddings can have different widths. The ordinary contrastive
loss still uses the student's projector and `--temperature`. Teacher
temperature has no effect on similarities.

[Perch 2.0](https://arxiv.org/html/2508.04665v1#S2.SS3) uses a prototype
head to teach a linear head on a shared encoder during a second training
phase. Waylon uses a fixed external model, which allows the two encoders
to have different architectures.

## Resume and deploy

Keep the teacher file at the saved path when resuming. Waylon checks its
SHA-256 digest. The exported student contains its own weights, class names
and frontend. For the demo above, extend the run by one epoch with

```console
waylon train --resume runs/student/checkpoints/last --epochs 13
```

In Rust, the corresponding fields are `TrainOptions::teacher`,
`teacher_weight` and `teacher_temperature`. For a custom training loop,
`training::distill::validate` checks two manifests before allocation.
Construct `training::distill::Teacher` once with `Teacher::load` and pass
the augmented input and raw student output to `Teacher::loss`. Add the
weighted result to the training objective before calling `backward()`.
