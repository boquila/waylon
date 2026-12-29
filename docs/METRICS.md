# Validation

Measure performance on independent recordings with the same model and
[audio preprocessing](AUDIO.md) used for inference.

```console
waylon val --model best.bpk --data sounds/data.yaml --json
waylon val --model best.bpk --data sounds/data.yaml --split test --json
```

Use the validation split to choose a checkpoint and confidence threshold.
Keep the test split for a final check. The [dataset guide](DATASETS.md)
describes recording groups and leakage checks.

| Task | How Waylon combines windows from a recording | Score used by `fitness()` |
|---|---|---|
| `classify` | Average class probabilities weighted by each window's real duration | Top-1 accuracy |
| `tag` | Maximum probability per class across all windows | Mean average precision |
| `detect` | Combine boxes in source seconds and hertz, then suppress overlapping detections per class | mAP50–95 |

Validation uses the frontend and stride saved in the Burnpack. The final
window's padding contributes no duration to the classification average.
Overlapping windows each contribute their full real duration. A tag can come
from a single short event, so a strong window can determine the score for
the whole file. Long recordings give a model more opportunities to trigger
on background. Review false alarms on clips of realistic duration.

Class names match exactly, including case. The manifest may reorder classes
or select a subset. For classification, Waylon ranks every model class,
so predicting a class outside the subset still counts as a mistake.
For tagging and detection, only classes named in the dataset are scored.
Include a class explicitly if its absence should count as a negative.
An unknown dataset class is an error.

## Read a report

All metrics are fractions from 0 to 1. In JSON, `classes` reports the number
of true labels (`support`), predictions, true positives, precision, recall and
F1 for each class. Class IDs use model order for classification and dataset
order for tagging and detection.

- **Precision** measures how many reported positives were correct.
- **Recall** measures how many labeled positives were found.
- **F1** is their harmonic mean. An undefined ratio contributes zero.
  Micro scores combine counts across classes. `macro_f1` averages class
  F1 scores over classes with a true label or a prediction.
- **Top-1** and **top-5** count the fraction of recordings whose true class
  ranks first or among the first five. Lower class IDs win score ties.
  Top-5 always reaches 1.0 when the model has at most five classes.
- **Average precision** (AP) measures how well the scores rank positive
  examples across thresholds. Mean AP (mAP) gives each class with positive
  support equal weight. A class with zero support has no AP. False alarms
  still affect precision and F1. When the entire split lacks positives, the
  report omits AP fields, displays `n/a` and returns zero fitness.

For tags and events, `confidence` is the minimum score included in
precision, recall and F1. Raising it usually reduces both false alarms and
recall. AP uses the full set of supplied scores. During detector validation,
the candidate threshold is the smaller of 0.001 and `confidence` to preserve
low-scoring candidates for the AP curve.

## How AP is computed

For tagging, `map` averages the per-class `ap` values. At each distinct
probability, Waylon multiplies precision by the increase in recall and sums
the contributions. Identical scores form one threshold. This matches the
[scikit-learn AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

For detection, intersection over union (IoU) is the area shared by two
time-frequency boxes divided by their union area, in seconds times hertz.
Matching runs independently for each recording, class and IoU threshold.
Detections are processed by decreasing confidence. Each takes the remaining
target with the largest qualifying IoU. Equal scores retain input order.
Equal overlaps favor the earliest target. A duplicate prediction counts
as a false positive if no qualifying target remains.

The [COCO-style metric](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
samples the precision envelope at 101 recall levels. `map50` uses IoU 0.50.
`map50_95` averages over 0.50 through 0.95 in steps of 0.05. Operating-point
precision and recall use IoU 0.50. The `iou` option controls suppression of
overlapping predictions before evaluation. It leaves these matching thresholds
fixed.

Waylon uses exact recall bins `k / 100`, as in Montgomery. A reference
implementation that forms the thresholds by floating-point multiplication
can differ by one recall sample at a boundary. Waylon evaluates all supplied
events without a per-recording COCO cap, crowd flags or area categories.

## Rust API

```rust,no_run
use waylon::{Model, dataset::Dataset, validation::{validate, ValidationOptions}};

fn main() -> waylon::Result<()> {
    let model = Model::new("best.bpk")?;
    let data = Dataset::load("sounds/data.yaml")?;
    let options = ValidationOptions { batch: 4, ..Default::default() };
    let report = validate(&model, &data, options)?;
    println!("{report}");
    Ok(())
}
```

For custom evaluation, create `waylon::metrics::Metrics` and call
`update_scores` or `update_detections` once per complete recording. Include
negative recordings, even when both detections and targets are empty.
`Predictor::visit_scores` passes each time range and a borrowed slice of
class probabilities to a callback, so you can reduce windows without
keeping all their output vectors.
