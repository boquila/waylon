# Audio datasets

## Try a complete dataset locally

```console
waylon data demo --out-dir demo
waylon data --path demo/data.yaml
waylon data inspect --path demo/data.yaml --verify-audio --check
```

The demo writes 24 training and eight validation WAV files. Each is a 0.32 s
clip at 16 kHz. A rising low-frequency sweep and a pulsed high-frequency sweep
give the two classes different time and frequency patterns. Use the same
command with a new directory and `--task tag`, `--task detect` or
`--task embeddings` to try overlapping sounds, background clips or unlabeled
pretraining. The synthetic clips make a quick end-to-end check. Measure field
performance on independently recorded audio.

For a small real-world example, [classify spoken digits](SPOKEN_DIGITS.md)
with 3,000 recordings split by speaker.

| What the labels mean | Task | Input |
|---|---|---|
| Exactly one class per clip | `classify` | Class folders or a CSV |
| Any number of classes per clip | `tag` | CSV, or class folders for one label per file |
| A time range and a frequency range per event | `detect` | CSV with one row per event |
| No labels | `embeddings` | Audio directories, audio files or a CSV |

## Start with class folders

For a first classifier, put clips in folders by split and class. Subfolders
inside a class can hold different sessions. Each clip inherits the name of
the first directory under the split.

```text
sounds/
  train/
    click/session-a/001.wav
    sweep/002.flac
  val/
    click/003.wav
    sweep/004.wav
```

`waylon data --path sounds` discovers this layout directly. Passing the directory
also works with `waylon train --architecture tiny-cnn --data sounds`. For
different folder names, a particular class order or custom preprocessing,
add `sounds/data.yaml`.

```yaml
task: classify
path: .
train: train
val: val
names: [click, sweep]
audio:
  sample_rate: 16000
  window_size: 1.0
  stride: 0.5
```

Waylon looks for `data.yaml` or `data.yml` before using folder defaults.
You can also pass a YAML file by any name. A directory without a manifest
or `train` subfolder is treated as a collection of class folders for training.

- `task` defaults to `classify`. `train` is required. `val` and `test` are optional.
- Relative `path` starts at the manifest directory. Split paths start at
  `path`. A split can combine several sources, such as
  `train: [session-a.csv, session-b.csv]`.
- The order of `names` defines class IDs. An integer map such as
  `names: {0: click, 1: sweep}` also works. Keys must start at zero and be
  contiguous and unique. Integer names such as `names: [0, 1]` become text
  labels. Quote names with leading zeros to preserve their spelling.
  If you include `nc`, it must match the class count.
  Without `names`, Waylon sorts class names found in the training split.
  Validation and test labels must belong to this class table.
- Leave out `audio` to use the model's settings. Within an `audio` block,
  omitted fields take the standard defaults. See [Audio and spectrograms](AUDIO.md)
  for supported file formats, window geometry and high-frequency examples.

For classification and tagging, use short clips where a random window will
usually contain the labeled sounds. Training takes one crop per recording
per epoch. For sparse sounds in long recordings, mark event times and use
detection or [convert the events to clips](#reuse-event-annotations).

## Tagging

Use a CSV if a clip can contain multiple classes or none at all.

```yaml
task: tag
train: train.csv
val: val.csv
names: [click, sweep]
```

The example `train.csv` below has three recordings. The first contains both
classes, the second is a positive for one class, and the third is an explicit
negative. Use the same columns in `val.csv`.

```csv
path,label,group
train/001.wav,click,site-a
train/001.wav,sweep,site-a
train/002.wav,click,site-a
train/003.wav,,site-b
```

CSV paths resolve against the CSV's own directory. Quote values containing
commas. Use exactly one label column.

| Header | Example | Behavior |
|---|---|---|
| `label` | `short click` | Exact name, including spaces. Repeat the path for another tag. |
| `labels` | `click\|sweep` | Several names in one field, separated by a vertical bar. |
| `class_id` | `0` | Index into an explicit `names` table. |

Rows for the same file are combined. Repeated tags count once. A blank
label means that **all** listed classes are absent. Avoid using unchecked
or partially reviewed audio as negative training data. Classification CSVs
use the same format with exactly one class per file.

## Detect events

```yaml
task: detect
train: events-train.csv
val: events-val.csv
names: [click, sweep]
audio:
  sample_rate: 32000
  window_size: 1.0
  stride: 0.5
  n_fft: 512
  hop_length: 128
  n_bins: 96
  scale: linear
```

```csv
path,label,start_time,end_time,low_freq,high_freq,group
train/001.wav,click,0.12,0.18,8200,11200,session-17
train/001.wav,sweep,0.14,0.31,1600,5400,session-17
train/002.wav,,,,,,session-18
```

Use seconds from the start of the full recording and hertz measured at the
source. Times and frequencies are continuous edges. An end exactly at the
recording duration is valid. Overlapping events have separate rows. Identical
rows count once. Leave the label and all four coordinates empty for background.

Every event needs finite coordinates with
`0 <= start_time < end_time` and `0 <= low_freq < high_freq`.
The highest frequency must fit below or at half the original sample rate.
The model's configured frequency range must also cover the annotation.
Use `--verify-audio` to check duration and frequency bounds.

## Unlabeled pretraining

```yaml
task: embeddings
train: [recordings/site-a, recordings/site-b]
val: recordings/site-c
```

Every supported file under these directories becomes an unlabeled example.
Leave out `names`. To select individual recordings or specify groups, use
a CSV with `path` and optional `group` columns.

## Keep splits independent

Split by recording, session or site **before** creating crops or overlapping
windows. A shared recorder or background can otherwise make validation look
better than deployment on new sites.

The optional CSV `group` identifies related recordings. Put clips from the same
source recording in one group, or group whole sites when measuring transfer
to new locations. Training rejects canonical file paths and group values
shared by different splits. Copies saved under other paths need a common group
for this check to catch them. Use a single group per file across all rows.

### Make a reproducible split

Start with a directory such as `raw/click/*.wav` and `raw/sweep/*.wav`, or
pass a manifest with a `train` split. The same command works for all four tasks.

```console
waylon data split --path raw --val 0.2 --test 0.1 --seed 42 --out-dir splits --dry-run
waylon data split --path raw --val 0.2 --test 0.1 --seed 42 --out-dir splits
waylon data --path splits/data.yaml --verify-audio --check
```

By default, the new CSVs reference the original recordings using relative
paths. Keep the referenced files in place. Add `--copy` to create a standalone
dataset, including when writing to another drive. Existing outputs are refused.

Fractions apply to the **training** recordings only. Any existing validation
and test recordings stay in their respective splits. The defaults reserve
20% for validation and zero for testing. Set `--val 0` to reserve a test set
only. The seed determines how equal choices are shuffled.

Waylon keeps each group together, treating ungrouped recordings individually.
It first keeps training coverage for every observed class, then assigns larger
groups first while balancing recording counts and class frequencies. Each class
counts once per recording. Background clips also participate in balancing.
The realized counts can differ from target fractions when groups are large or
a class occurs only once. If there are too few independent groups for the
requested held-out splits, collect more data or request fewer splits.

### Check a dataset

```console
waylon data inspect --path sounds/data.yaml --verify-audio --workers 2 --check --json
```

Inspection lists file counts, storage, background examples, class support,
label counts and split overlap. `--json` includes the full class table and
issue list. `--verify-audio` additionally decodes every
file, reports source rates and duration, and checks event bounds. Each worker
streams one recording at a time without retaining its entire waveform.
`--check` returns a failing status if the report contains issues. Invalid
manifests, paths and malformed annotations always fail during indexing.
`data --path` is a shortcut for inspection. `info` aliases `inspect` and
`--data` aliases `--path`.

## Reuse event annotations

```console
waylon data demo --task detect --out-dir events
waylon data convert --path events/data.yaml --to classify --padding 0.02 --out-dir clips --dry-run
waylon data convert --path events/data.yaml --to classify --padding 0.02 --out-dir clips
waylon data convert --path events/data.yaml --to tag --out-dir tags
waylon data convert --path events/data.yaml --to embeddings --out-dir unlabeled
```

- `--to classify` crops one mono float WAV per event at the original rate.
  Padding adds context in seconds on both sides, clipped to the recording.
  The crop retains all frequencies and may contain concurrent sounds.
  Background-only files yield no crops.
- `--to tag` copies the original files from a detection or classification
  dataset. Each output file carries its distinct labels, including an empty
  label for background.
- `--to embeddings` copies any labeled dataset and drops the labels.

Use a new output directory outside any input split being scanned. A dry run
reports planned counts without decoding or writing audio. A completed
conversion contains `data.yaml`, split CSVs and `sources.jsonl` with source
paths and half-open sample ranges for crops. Paths in that log are relative to
the original dataset root. Sources outside the root appear by file name only.
Numbered file names keep arbitrary class names out of filesystem paths.
Each output stays in its source split and retains its CSV group. Crops of the
same recording automatically receive a common group when none was supplied.
