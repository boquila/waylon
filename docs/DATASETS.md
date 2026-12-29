# Prepare audio

## One label per clip

Keep each speaker or site in one split.

```text
sounds/
  train/click/a.wav
  train/sweep/b.flac
  val/click/c.wav
  val/sweep/d.wav
```

```console
waylon data inspect --path sounds --check-duplicates --check
waylon train --architecture tiny-cnn --data sounds --epochs 30
```

For pretraining, put unlabeled recordings in a folder. A `data.yaml` file overrides inferred splits and labels.

Reserve `val` and `test` for evaluation. Pass `--data val` or `--data val.csv` to evaluate one split.

## Timed events

Save as `data.yaml`. Omit `audio` for model defaults.

```yaml
task: detect
train: train.csv
val: val.csv
names: [click, sweep]
audio: {sample_rate: 32000, window_size: 1.0, stride: 0.5}
```

Set both sample rates (recorder and model) to at least twice the highest frequency.

One row per event, in seconds and Hz. Paths resolve from each YAML or CSV file.

```csv
path,label,start_time,end_time,low_freq,high_freq,group
train/a.wav,click,0.12,0.18,8200,11200,site-a
train/a.wav,sweep,0.14,0.31,1600,5400,site-a
train/b.wav,,,,,,site-b
```

Blank labels mark background. `group` keeps recordings together during splits.

For `task: segment`, omit both frequency columns. DCASE TSV files with `filename, onset, offset, event_label` also work.

For Raven, run `waylon predict --model best.bpk --source audio --format raven --output tables`.
Review `Label`, then use `train: {audio: audio, raven: tables}` in `data.yaml`.

For `task: tag`, keep `path,label,group`. Repeat paths for multiple tags. Training samples one crop per recording. Try `--bag-size 4` to learn each tag from its strongest of four windows.

## Split or convert

```console
waylon data split --path raw --val 0.2 --test 0.1 --seed 42 --out-dir splits
waylon data convert --path events --to classify --padding 0.02 --out-dir clips
waylon data convert --path events --to tag --window-size 3 --out-dir tags
waylon data convert --path events --to detect --architecture yolo11n --out-dir fitted
waylon data resample --path events --sample-rate 32000 --out-dir mono
```

`classify` crops events. `tag` labels clips by overlap. `detect` clips boxes to the frequency range. Preview with `--dry-run`.

Use a reviewed CSV or TSV directly with `--data` or `--path`. For example, `waylon data split --path labels.csv --out-dir splits`.
