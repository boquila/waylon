//! Recording-level validation for classification, tagging, segmentation and detection.
//!
//! Compute AP from all supplied scores. The confidence threshold only controls
//! precision, recall and F1. For detection, perform NMS and combine overlapping
//! windows before calling [`Metrics::update_detections`].

use crate::{Detection, ModelTask, Result, dataset::Event, event_iou, postprocess::ranked};
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BinaryHeap, HashSet},
    fmt,
};

mod frame_ap;
mod segment;

const IOUS: [f32; 10] = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95];

/// Per-class counts and ratios at the configured confidence. Detections
/// use IoU 0.50. Segments use onset and offset tolerances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassMetrics {
    pub class_id: usize,
    pub class_name: String,
    pub support: usize,
    pub predictions: usize,
    pub true_positives: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    /// Tag AP over recordings or segment AP over frames. Undefined without positives.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ap: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ap50: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ap50_95: Option<f64>,
}

/// Task-specific validation summary. All metrics are fractions in [0, 1].
/// Absent classes are excluded from mean AP and listed with zero support.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValidationMetrics {
    pub task: ModelTask,
    pub recordings: usize,
    pub confidence: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top1: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top5: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub macro_f1: Option<f64>,
    /// Mean AP across classes, using recording scores for tags and frame scores for segments.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub map: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub map50: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub map50_95: Option<f64>,
    /// Micro-averaged over all classes at the configured confidence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precision: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recall: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f1: Option<f64>,
    /// Highest validation micro F1. Detection uses IoU 0.50. Segmentation
    /// re-decodes events at 0.05, 0.10, …, 0.95 and the configured cutoff.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_f1: Option<f64>,
    /// Highest inclusive cutoff attaining `best_f1`. Omitted without a true positive.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_confidence: Option<f32>,
    pub classes: Vec<ClassMetrics>,
}

impl ValidationMetrics {
    /// Checkpoint selection uses top-1 accuracy, tag or frame mAP, or detection
    /// mAP50–95. A split with no positive examples receives zero fitness.
    pub fn fitness(&self) -> f64 {
        self.top1.or(self.map).or(self.map50_95).unwrap_or(0.0)
    }
}

impl fmt::Display for ValidationMetrics {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let score = |value: Option<f64>| value.map_or_else(|| "n/a".into(), |v| format!("{v:.4}"));
        write!(out, "{}  {} recordings", self.task, self.recordings)?;
        match self.task {
            ModelTask::Classify => {
                return write!(
                    out,
                    "  top1 {}  top5 {}  macro F1 {}",
                    score(self.top1),
                    score(self.top5),
                    score(self.macro_f1)
                );
            }
            ModelTask::Tag => write!(out, "  mAP {}", score(self.map))?,
            ModelTask::Segment => write!(
                out,
                "  frame mAP {}  macro F1 {}",
                score(self.map),
                score(self.macro_f1)
            )?,
            ModelTask::Detect => write!(
                out,
                "  mAP50 {}  mAP50-95 {}",
                score(self.map50),
                score(self.map50_95)
            )?,
            ModelTask::Embeddings => return Ok(()),
        }
        let segment = self.task == ModelTask::Segment;
        let label = if segment { "event F1" } else { "F1" };
        write!(
            out,
            "  precision {}  recall {}  {label} {}",
            score(self.precision),
            score(self.recall),
            score(self.f1)
        )?;
        if let (Some(f1), Some(confidence)) = (self.best_f1, self.best_confidence) {
            write!(out, "  best {label} {f1:.4} at --confidence {confidence}")?;
            if segment {
                write!(out, " (0.05 grid + configured cutoff)")?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Counts {
    positives: usize,
    predicted: usize,
    correct: usize,
}

impl Counts {
    fn scores(&self) -> (f64, f64, f64) {
        (
            ratio(self.correct, self.predicted),
            ratio(self.correct, self.positives),
            ratio(2 * self.correct, self.predicted + self.positives),
        )
    }
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    numerator as f64 / denominator.max(1) as f64
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = values.fold((0.0, 0usize), |(sum, n), x| (sum + x, n + 1));
    if n == 0 { None } else { Some(sum / n as f64) }
}

struct Score {
    confidence: f32,
    // Bit k records a match at IOUS[k]. Tags and frames use the first bit.
    hits: u16,
}

#[derive(Default)]
struct Class {
    counts: Counts,
    scores: Vec<Score>,
}

impl Class {
    fn push(&mut self, score: Score, threshold: f32) {
        if score.confidence >= threshold {
            self.counts.predicted += 1;
            self.counts.correct += usize::from(score.hits & 1);
        }
        self.scores.push(score);
    }

    fn finish(
        &mut self,
        class_id: usize,
        class_name: String,
        task: ModelTask,
        tune: bool,
    ) -> ClassMetrics {
        let (precision, recall, f1) = self.counts.scores();
        let support = self.counts.positives;
        let mut result = ClassMetrics {
            class_id,
            class_name,
            support,
            predictions: self.counts.predicted,
            true_positives: self.counts.correct,
            precision,
            recall,
            f1,
            ap: None,
            ap50: None,
            ap50_95: None,
        };
        if support > 0 || tune {
            // Stable ties retain recording order, then prediction order.
            self.scores
                .sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        }
        if support > 0 {
            if task == ModelTask::Tag {
                let mut ap = AveragePrecision::default();
                for score in &self.scores {
                    ap.push(score.confidence, score.hits != 0);
                }
                result.ap = ap.finish();
            } else if task == ModelTask::Detect {
                let ap = std::array::from_fn::<_, { IOUS.len() }, _>(|i| {
                    detection_ap(&self.scores, support, i)
                });
                result.ap50 = Some(ap[0]);
                result.ap50_95 = mean(ap.into_iter());
            }
        }
        result
    }
}

/// Incrementally consume one recording per update. No audio or boxes are
/// retained after the update. AP keeps one score and match mask per prediction.
pub struct Metrics {
    task: ModelTask,
    class_names: Vec<String>,
    confidence: f32,
    recordings: usize,
    top5: usize,
    classes: Vec<Class>,
    segment_grid: Option<segment::Grid>,
    frame_ap: Option<frame_ap::FrameAp>,
}

impl Metrics {
    /// Construct a supervised evaluator. Label indices refer to `class_names`.
    pub fn new(task: ModelTask, class_names: Vec<String>, confidence: f32) -> Result<Self> {
        ensure!(
            task != ModelTask::Embeddings,
            "supervised metrics require a labeled task"
        );
        ensure!(
            (0.0..=1.0).contains(&confidence),
            "confidence must be between 0 and 1"
        );
        let mut seen = HashSet::new();
        ensure!(
            !class_names.is_empty()
                && class_names
                    .iter()
                    .all(|n| !n.trim().is_empty() && seen.insert(n)),
            "expected a nonempty table of unique class names"
        );
        Ok(Self {
            task,
            frame_ap: (task == ModelTask::Segment).then(frame_ap::FrameAp::default),
            segment_grid: (task == ModelTask::Segment).then(|| segment::Grid::new(confidence)),
            classes: class_names.iter().map(|_| Class::default()).collect(),
            class_names,
            confidence,
            recordings: 0,
            top5: 0,
        })
    }

    fn check_scores(&self, scores: &[f32]) -> Result<()> {
        ensure!(
            scores.len() == self.classes.len(),
            "one probability per class is required"
        );
        ensure!(
            scores.iter().all(|s| (0.0..=1.0).contains(s)),
            "probabilities must be finite and between 0 and 1"
        );
        Ok(())
    }

    /// Supply every class probability in class-table order. For classification,
    /// pass one true ID. Tagging accepts any set of IDs, including an empty set.
    pub fn update_scores(&mut self, truth: &[usize], scores: &[f32]) -> Result<()> {
        ensure!(
            self.task.is_clip_classifier(),
            "update_scores requires classification or tagging"
        );
        self.check_scores(scores)?;
        ensure!(
            truth.iter().all(|&id| id < self.classes.len()),
            "unknown ground-truth class ID"
        );
        if self.task == ModelTask::Classify {
            ensure!(
                truth.len() == 1,
                "classification requires exactly one ground-truth class"
            );
            let top = ranked(scores, 5, 0.0, None);
            self.classes[truth[0]].counts.positives += 1;
            self.classes[top[0]].counts.predicted += 1;
            self.classes[top[0]].counts.correct += usize::from(top[0] == truth[0]);
            self.top5 += usize::from(top.contains(&truth[0]));
        } else {
            let mut positive = vec![false; self.classes.len()];
            for &id in truth {
                ensure!(!positive[id], "duplicate ground-truth class ID {id}");
                positive[id] = true;
            }
            for (id, &confidence) in scores.iter().enumerate() {
                let class = &mut self.classes[id];
                class.counts.positives += usize::from(positive[id]);
                class.push(
                    Score {
                        confidence,
                        hits: u16::from(positive[id]),
                    },
                    self.confidence,
                );
            }
        }
        self.recordings += 1;
        Ok(())
    }

    /// Match predictions to targets in this recording only. Each target can
    /// be claimed once at each IoU threshold, by a detection of the same class.
    pub fn update_detections(&mut self, truth: &[Event], predictions: &[Detection]) -> Result<()> {
        ensure!(
            self.task == ModelTask::Detect,
            "update_detections requires a detector"
        );
        // Validate first so a malformed recording never partially updates the report.
        for event in truth
            .iter()
            .copied()
            .chain(predictions.iter().map(Detection::event))
        {
            ensure!(
                event.class_id < self.classes.len(),
                "unknown event class ID {}",
                event.class_id
            );
            event.validate()?;
        }
        ensure!(
            predictions
                .iter()
                .all(|p| (0.0..=1.0).contains(&p.confidence)),
            "detection confidence must be finite and between 0 and 1"
        );
        let mut targets: Vec<Vec<Target>> = self.classes.iter().map(|_| Vec::new()).collect();
        for &event in truth {
            self.classes[event.class_id].counts.positives += 1;
            targets[event.class_id].push(Target {
                event,
                latest_end: 0.0,
                claimed: 0,
            });
        }
        for class in &mut targets {
            class.sort_by(|a, b| a.event.start_time.total_cmp(&b.event.start_time));
            let mut latest = 0.0_f32;
            for target in class {
                latest = latest.max(target.event.end_time);
                target.latest_end = latest;
            }
        }
        let mut order: Vec<_> = predictions.iter().collect();
        order.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        for prediction in order {
            let id = prediction.class_id;
            let hits = match_event(&mut targets[id], &prediction.event());
            self.classes[id].push(
                Score {
                    confidence: prediction.confidence,
                    hits,
                },
                self.confidence,
            );
        }
        self.recordings += 1;
        Ok(())
    }

    /// Finalize class-specific curves, macro averages and micro counts.
    pub fn finish(self) -> Result<ValidationMetrics> {
        self.finish_inner(false)
    }

    /// Find a shared validation cutoff for tags, detections or time segments.
    /// Segment event F1 uses a 0.05 grid plus the configured confidence,
    /// respecting [`Self::with_hysteresis`] at each cutoff.
    /// Use [`Self::finish`] on test data to keep the operating point fixed.
    pub fn finish_validation(self) -> Result<ValidationMetrics> {
        self.finish_inner(true)
    }

    fn finish_inner(mut self, tune: bool) -> Result<ValidationMetrics> {
        ensure!(self.recordings > 0, "cannot evaluate an empty split");
        let classify = self.task == ModelTask::Classify;
        let rank = tune
            && matches!(self.task, ModelTask::Tag | ModelTask::Detect)
            && self.classes.iter().any(|c| c.counts.positives != 0);
        let mut total = Counts::default();
        let mut classes = Vec::with_capacity(self.classes.len());
        for (id, (state, name)) in self.classes.iter_mut().zip(self.class_names).enumerate() {
            total.positives += state.counts.positives;
            total.predicted += state.counts.predicted;
            total.correct += state.counts.correct;
            classes.push(state.finish(id, name, self.task, rank));
        }
        if let Some(ap) = self.frame_ap {
            ap.finish(&mut classes)?;
        }
        let (precision, recall, f1) = total.scores();
        let best = if rank {
            best_f1(&self.classes, total.positives)
        } else if tune {
            self.segment_grid.and_then(|grid| grid.best())
        } else {
            None
        };
        Ok(ValidationMetrics {
            task: self.task,
            recordings: self.recordings,
            confidence: self.confidence,
            top1: classify.then(|| ratio(total.correct, self.recordings)),
            top5: classify.then(|| ratio(self.top5, self.recordings)),
            macro_f1: mean(
                classes
                    .iter()
                    .filter(|c| c.support > 0 || c.predictions > 0)
                    .map(|c| c.f1),
            ),
            map: mean(classes.iter().filter_map(|c| c.ap)),
            map50: mean(classes.iter().filter_map(|c| c.ap50)),
            map50_95: mean(classes.iter().filter_map(|c| c.ap50_95)),
            precision: (!classify).then_some(precision),
            recall: (!classify).then_some(recall),
            f1: (!classify).then_some(f1),
            best_f1: best.map(|(score, _)| score),
            best_confidence: best.map(|(_, cutoff)| cutoff),
            classes,
        })
    }
}

// Merge AP's sorted lists with one cursor per class. Classes with no labels
// still contribute false positives. Probabilities are finite and nonnegative,
// so their bits sort numerically after unifying the two representations of zero.
fn best_f1(classes: &[Class], positives: usize) -> Option<(f64, f32)> {
    let cursor = |id: usize, at: usize| {
        classes[id]
            .scores
            .get(at)
            .map(|s| (s.confidence.abs().to_bits(), id, at))
    };
    let mut heap: BinaryHeap<_> = (0..classes.len()).filter_map(|id| cursor(id, 0)).collect();
    let (mut predicted, mut correct) = (0, 0);
    let mut best = (0.0, 0.0);
    while let Some((key, id, at)) = heap.pop() {
        predicted += 1;
        correct += usize::from(classes[id].scores[at].hits & 1);
        if let Some(next) = cursor(id, at + 1) {
            heap.push(next);
        }
        // A cutoff includes every prediction tied at that confidence.
        if heap.peek().is_some_and(|next| next.0 == key) {
            continue;
        }
        let f1 = ratio(2 * correct, positives + predicted);
        if f1 > best.0 {
            best = (f1, f32::from_bits(key));
        }
        if correct == positives {
            break;
        }
    }
    (best.0 > 0.0).then_some(best)
}

struct Target {
    event: Event,
    /// Latest end among this and all earlier targets, sorted by start.
    latest_end: f32,
    claimed: u16,
}

fn match_event(targets: &mut [Target], prediction: &Event) -> u16 {
    // Restrict work to the part of a potentially long recording where overlap
    // is possible, including long events that started before the prediction.
    let lo = targets.partition_point(|t| t.latest_end <= prediction.start_time);
    let hi = targets.partition_point(|t| t.event.start_time < prediction.end_time);
    let mut best = [0.0; IOUS.len()];
    let mut selected = [None; IOUS.len()];
    for (index, target) in targets[lo..hi].iter().enumerate() {
        let overlap = event_iou(&target.event, prediction);
        for (i, &threshold) in IOUS.iter().enumerate() {
            if overlap < threshold {
                break;
            }
            if target.claimed & (1 << i) == 0 && overlap > best[i] {
                best[i] = overlap;
                selected[i] = Some(lo + index);
            }
        }
    }
    let mut hits = 0;
    for (i, index) in selected.into_iter().enumerate() {
        if let Some(index) = index {
            targets[index].claimed |= 1 << i;
            hits |= 1 << i;
        }
    }
    hits
}

// Each distinct score is one precision-recall threshold. Grouping ties avoids
// an artificial ranking between recordings with identical probabilities.
// Tags and frames share the same precision integral, including tied scores.
#[derive(Default)]
struct AveragePrecision {
    confidence: f32,
    seen: usize,
    hits: usize,
    gain: usize,
    sum: f64,
}

impl AveragePrecision {
    fn push(&mut self, confidence: f32, hit: bool) {
        if self.confidence != confidence {
            self.flush();
            self.confidence = confidence;
        }
        self.seen += 1;
        self.hits += usize::from(hit);
        self.gain += usize::from(hit);
    }

    fn flush(&mut self) {
        self.sum += self.gain as f64 * ratio(self.hits, self.seen);
        self.gain = 0;
    }

    fn finish(mut self) -> Option<f64> {
        self.flush();
        if self.hits == 0 {
            None
        } else {
            Some(self.sum / self.hits as f64)
        }
    }
}

// COCO-style precision envelope sampled at recall 0, 0.01, ..., 1. Only a
// true positive can increase recall or improve precision at a given recall.
fn detection_ap(scores: &[Score], support: usize, iou_index: usize) -> f64 {
    let mut precision = [0.0_f64; 101];
    let mut hits = 0;
    for (i, score) in scores.iter().enumerate() {
        if score.hits & (1 << iou_index) != 0 {
            hits += 1;
            let bin = hits * 100 / support;
            precision[bin] = precision[bin].max(ratio(hits, i + 1));
        }
    }
    for i in (0..100).rev() {
        precision[i] = precision[i].max(precision[i + 1]);
    }
    precision.iter().sum::<f64>() / 101.0
}
