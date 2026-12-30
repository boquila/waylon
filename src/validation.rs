//! Evaluate supervised models on complete held-out recordings.

use crate::{
    AudioInfo, ModelTask, PredictOptions, Prediction, Predictor, Result, WindowOptions,
    dataset::{Dataset, Recording, recording_id},
    metrics::{Metrics, ValidationMetrics},
    predictor::{RecordingScores, ScoreVisitor},
};
use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fmt};

/// Only held-out splits are selectable for evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    #[default]
    Val,
    Test,
}

impl fmt::Display for Split {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::Val => "val",
            Self::Test => "test",
        })
    }
}

impl Split {
    /// Require a nonempty split without repeated or shared recordings.
    /// [`Dataset::load`] also checks source groups when reading a manifest.
    pub fn recordings(self, dataset: &Dataset) -> Result<&[Recording]> {
        let (held_out, other) = match self {
            Self::Val => (&dataset.val, &dataset.test),
            Self::Test => (&dataset.test, &dataset.val),
        };
        ensure!(!held_out.is_empty(), "{self} split contains no recordings");
        let mut paths = HashSet::with_capacity(held_out.len());
        for recording in held_out {
            ensure!(
                paths.insert(recording_id(&recording.path)?),
                "duplicate {self} recording {}",
                recording.path.display()
            );
        }
        for recording in dataset.train.iter().chain(other) {
            ensure!(
                !paths.contains(&recording_id(&recording.path)?),
                "split leakage at {}",
                recording.path.display()
            );
        }
        Ok(held_out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ValidationOptions {
    /// Windows per forward pass, including windows from different recordings.
    pub batch: usize,
    /// Window spacing in seconds. Defaults to the artifact's stride.
    pub stride: Option<f32>,
    /// Operating point for tagging and detection precision, recall and F1.
    pub confidence: f32,
    /// Odd-width median over stitched frames before scoring temporal events.
    pub median_frames: usize,
    /// Low-to-high threshold ratio for temporal events, in (0, 1].
    pub hysteresis: f32,
    /// IoU for class-aware suppression of overlapping detection candidates.
    pub iou: f32,
    /// Limit detections per recording after class-aware suppression.
    pub max_detections: Option<usize>,
    /// Use the previous minute of audio to estimate the log-floor background.
    pub rolling_floor: bool,
    /// Keep detections from the window nearest their time center before suppression.
    pub trim_overlap: bool,
    /// Score segmentation events without computing frame average precision.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub events_only: bool,
    pub split: Split,
}

impl Default for ValidationOptions {
    fn default() -> Self {
        let thresholds = PredictOptions::default();
        let windows = WindowOptions::default();
        Self {
            batch: windows.batch,
            stride: windows.stride,
            confidence: thresholds.confidence,
            median_frames: windows.median_frames,
            hysteresis: windows.hysteresis,
            iou: thresholds.iou,
            max_detections: windows.max_detections,
            rolling_floor: windows.rolling_floor,
            trim_overlap: windows.trim_overlap,
            events_only: false,
            split: Split::Val,
        }
    }
}

impl ValidationOptions {
    pub(crate) fn thresholds(self) -> PredictOptions {
        PredictOptions {
            confidence: self.confidence,
            iou: self.iou,
        }
    }

    /// The saved operating point is independent of validation batch size and input stride.
    pub(crate) fn postprocessing(self) -> WindowOptions {
        WindowOptions {
            max_detections: self.max_detections,
            median_frames: self.median_frames,
            hysteresis: self.hysteresis,
            trim_overlap: self.trim_overlap,
            ..Default::default()
        }
    }

    pub(crate) fn check(&self, task: ModelTask) -> Result<()> {
        ensure!(self.batch > 0, "validation batch size must be positive");
        ensure!(
            !self.events_only || task == ModelTask::Segment,
            "--events-only requires segmentation"
        );
        self.thresholds().validate()?;
        crate::predictor::validate_median(task, self.median_frames)?;
        crate::predictor::validate_hysteresis(task, self.hysteresis)?;
        ensure!(
            self.max_detections != Some(0),
            "max-detections must be positive"
        );
        ensure!(
            self.max_detections.is_none() || task == ModelTask::Detect,
            "--max-detections requires detection output"
        );
        ensure!(
            !self.trim_overlap || task == ModelTask::Detect,
            "--trim-overlap requires detection output"
        );
        Ok(())
    }
}

/// Validate a supervised model with its saved frontend.
///
/// Class names must match exactly, though the orders may differ. Classification
/// ranks all model outputs. Tagging and detection evaluate only the classes
/// annotated by the dataset. Scores are combined once per source recording.
/// Only the validation split reports a suggested confidence cutoff.
pub fn validate(
    predictor: &Predictor,
    dataset: &Dataset,
    options: ValidationOptions,
) -> Result<ValidationMetrics> {
    validate_by(predictor, dataset, options, |group, windows, visit| {
        predictor.scores_with_info(group.iter().map(|r| (&r.path).into()), windows, visit)
    })
}

/// Keep all window aggregation, class mapping and metrics identical when a
/// frozen training run can replay validation features instead of decoding PCM.
pub(crate) fn validate_by(
    predictor: &Predictor,
    dataset: &Dataset,
    options: ValidationOptions,
    mut scores: impl FnMut(&[Recording], WindowOptions, &mut ScoreVisitor<'_>) -> Result<Vec<AudioInfo>>,
) -> Result<ValidationMetrics> {
    let task = predictor.task();
    options.check(task)?;
    ensure!(
        task == dataset.task,
        "{task} model cannot evaluate a {} dataset",
        dataset.task
    );
    ensure!(
        task != ModelTask::Embeddings,
        "validation metrics require a supervised model"
    );
    let recordings = options.split.recordings(dataset)?;
    let model_ids = predictor.class_ids(&dataset.class_names)?;
    let names = if task == ModelTask::Classify {
        predictor.class_names()
    } else {
        &dataset.class_names
    };
    let mut metrics = Metrics::new(task, names.to_vec(), options.confidence)?;
    if options.split == Split::Test {
        metrics.skip_segment_sweep();
    }
    if options.events_only {
        metrics.skip_frame_ap();
    }
    if options.hysteresis != 1. {
        metrics = metrics.with_hysteresis(options.hysteresis)?;
    }
    let windows = WindowOptions {
        batch: options.batch,
        stride: options.stride,
        rolling_floor: options.rolling_floor,
        ..options.postprocessing()
    };

    // Bound summaries and unsuppressed detections to one group. Inference
    // can still fill batches across file boundaries within the group.
    let groups = recordings.chunks(options.batch);
    match task {
        ModelTask::Classify | ModelTask::Tag => {
            let subset = (task == ModelTask::Tag).then_some(model_ids.as_slice());
            for group in groups {
                let mut pooled = vec![RecordingScores::new(task)?; group.len()];
                scores(group, windows, &mut |i, start, end, row| {
                    pooled[i].add(start, end, row, subset);
                    Ok(())
                })?;
                for (recording, summary) in group.iter().zip(pooled) {
                    let row = summary.finish()?;
                    if task == ModelTask::Tag {
                        metrics.update_scores(&recording.labels, &row)?;
                        continue;
                    }
                    let [label] = recording.labels.as_slice() else {
                        bail!("{} must have exactly one class", recording.path.display());
                    };
                    let id = *model_ids
                        .get(*label)
                        .context("unknown classification label")?;
                    metrics.update_scores(&[id], &row)?;
                }
            }
        }
        ModelTask::Segment => {
            for group in groups {
                // Score visitors deliver each recording in order, even when
                // two recordings share one forward pass. Keep one sweep live.
                let mut current = 0;
                let mut track = metrics.segment_recording(&group[0].intervals)?;
                let mut row = vec![0.; model_ids.len()];
                let info = scores(group, windows, &mut |id, start, end, scores| {
                    if id != current {
                        ensure!(id == current + 1, "missing or unordered recording");
                        let next = metrics.segment_recording(&group[id].intervals)?;
                        std::mem::replace(&mut track, next).finish(&mut metrics)?;
                        current = id;
                    }
                    for (dst, &i) in row.iter_mut().zip(&model_ids) {
                        *dst = scores[i];
                    }
                    track.push(&mut metrics, start, end, &row)
                })?;
                ensure!(current + 1 == group.len(), "missing recording");
                track.finish(&mut metrics)?;
                for (recording, info) in group.iter().zip(info) {
                    recording.validate_info(info, predictor.audio_config())?;
                }
            }
        }
        ModelTask::Detect => {
            let mut dataset_ids = vec![None; predictor.class_names().len()];
            for (dataset_id, &model_id) in model_ids.iter().enumerate() {
                dataset_ids[model_id] = Some(dataset_id);
            }
            // AP and threshold tuning need the complete ranking, but only
            // annotated classes may consume detection slots.
            let detector = predictor
                .with_thresholds(PredictOptions {
                    confidence: 0.0,
                    iou: options.iou,
                })?
                .with_class_ids(&model_ids);
            for group in groups {
                let paths = group.iter().map(|recording| &recording.path);
                let results = detector.inference_batch_with_info(paths, windows)?;
                for (recording, (prediction, info)) in group.iter().zip(results) {
                    recording.validate_info(info, predictor.audio_config())?;
                    let Prediction::Detections(mut predictions) = prediction else {
                        bail!("detector returned an unexpected prediction type");
                    };
                    for prediction in &mut predictions {
                        prediction.class_id = dataset_ids[prediction.class_id]
                            .context("detector returned an unannotated class")?;
                    }
                    metrics.update_detections(&recording.events, &predictions)?;
                }
            }
        }
        ModelTask::Embeddings => unreachable!(),
    }
    match options.split {
        Split::Val => metrics.finish_validation(),
        Split::Test => metrics.finish(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Audio, AudioConfig, Device, ModelId, ModelSpec, dataset::Event};
    use burn::{module::Param, tensor::Tensor};
    use tempfile::{TempDir, tempdir};

    fn fixture(task: ModelTask) -> Result<(TempDir, Dataset, Predictor)> {
        let dir = tempdir()?;
        let path = dir.path().join("held-out.wav");
        let mut samples = vec![0.0; 12800];
        samples[5520..7200].fill(0.1);
        Audio::new(samples, 16_000)?.write_wav(&path)?;
        let record = Recording {
            path,
            labels: vec![0],
            intervals: Vec::new(),
            events: Vec::new(),
        };
        let dataset = Dataset {
            task,
            class_names: vec!["a".into(), "b".into()],
            audio: None,
            train: Vec::new(),
            val: vec![record],
            test: Vec::new(),
        };
        let mut spec = ModelSpec::new(
            ModelId::TinyCnn,
            task,
            vec!["b".into(), "a".into(), "extra".into()],
        );
        spec.audio = AudioConfig {
            window_size: 0.32,
            stride: 0.32,
            n_bins: 32,
            ..Default::default()
        };
        let device = Device::flex();
        let mut net = spec.init(&device)?;
        if let Some(head) = &mut net.classifier {
            head.weight = Param::from_tensor(Tensor::zeros(head.weight.dims(), &device));
            head.bias = Some(Param::from_data([-8.0, 2.0, 1.5], &device));
        }
        let predictor = Predictor::from_parts(
            spec,
            net,
            PredictOptions {
                confidence: 1.0,
                iou: 0.45,
            },
            device,
        )?;
        Ok((dir, dataset, predictor))
    }

    #[test]
    fn classification_uses_model_order_and_ranks_omitted_outputs() -> Result<()> {
        let (_dir, mut data, model) = fixture(ModelTask::Classify)?;
        let result = validate(&model, &data, ValidationOptions::default())?;
        assert_eq!(result.recordings, 1);
        assert_eq!(result.top1, Some(1.0));
        assert_eq!(result.classes[1].class_name, "a");
        assert_eq!(result.classes[1].support, 1);
        data.class_names = vec!["b".into()];
        let result = validate(&model, &data, ValidationOptions::default())?;
        assert_eq!(result.top1, Some(0.0));
        Ok(())
    }

    #[test]
    fn tags_pool_once_for_the_selected_recording_and_annotated_classes() -> Result<()> {
        let (_dir, mut data, model) = fixture(ModelTask::Tag)?;
        let val = validate(
            &model,
            &data,
            ValidationOptions {
                confidence: 1.0,
                ..Default::default()
            },
        )?;
        assert_eq!(val.f1, Some(0.0));
        assert_eq!(val.best_f1, Some(1.0));
        assert!(val.best_confidence.is_some_and(|p| p > 0.8 && p < 0.9));
        data.test = std::mem::take(&mut data.val);
        let result = validate(
            &model,
            &data,
            ValidationOptions {
                split: Split::Test,
                batch: 2,
                confidence: 0.7,
                ..Default::default()
            },
        )?;
        assert_eq!(result.recordings, 1);
        assert_eq!(result.classes.len(), 2);
        assert_eq!(result.classes[0].class_name, "a");
        assert_eq!(result.classes[0].true_positives, 1);
        assert_eq!(result.f1, Some(1.0));
        assert_eq!(result.map, Some(1.0));
        assert!(result.best_f1.is_none() && result.best_confidence.is_none());
        assert!(!result.to_string().contains("best F1"));
        let json = serde_json::to_value(result)?;
        assert!(json.get("best_f1").is_none() && json.get("best_confidence").is_none());
        Ok(())
    }

    #[test]
    fn trim_overlap_requires_detections_and_preserves_non_overlapping_windows() -> Result<()> {
        let options = ValidationOptions {
            trim_overlap: true,
            ..Default::default()
        };
        for task in [ModelTask::Classify, ModelTask::Tag] {
            let (_dir, data, model) = fixture(task)?;
            let error = validate(&model, &data, options).unwrap_err();
            assert!(error.to_string().contains("--trim-overlap"));
            let windows = WindowOptions {
                trim_overlap: true,
                ..Default::default()
            };
            assert!(model.inference_with(&data.val[0].path, windows).is_err());
        }
        let (_dir, data, model) = fixture(ModelTask::Detect)?;
        assert_eq!(
            validate(&model, &data, options)?,
            validate(&model, &data, ValidationOptions::default())?
        );
        Ok(())
    }

    #[test]
    fn detection_checks_source_bounds_and_reorders_predictions() -> Result<()> {
        let (_dir, mut data, model) = fixture(ModelTask::Detect)?;
        data.val[0].events.push(Event {
            class_id: 0,
            start_time: 0.1,
            end_time: 1.0,
            low_freq: 40.0,
            high_freq: 500.0,
        });
        assert!(validate(&model, &data, ValidationOptions::default()).is_err());
        data.val[0].events[0].end_time = 0.6;
        let options = ValidationOptions {
            confidence: 0.0,
            ..Default::default()
        };
        let actual = validate(&model, &data, options)?;
        let reference = model
            .with_thresholds(PredictOptions {
                confidence: 0.0,
                iou: options.iou,
            })?
            .predict(&Audio::from_file(&data.val[0].path)?)?;
        assert_eq!(actual.classes.len(), 2);
        for class in &actual.classes {
            assert_eq!(
                class.predictions,
                reference
                    .iter()
                    .filter(|d| d.class_name == class.class_name)
                    .count()
            );
        }
        assert_eq!(actual.classes[0].support, 1);
        Ok(())
    }

    #[test]
    fn low_scoring_detections_keep_the_same_ap_at_any_operating_point() -> Result<()> {
        let (_dir, mut data, mut model) = fixture(ModelTask::Detect)?;
        let head = model.net.detector.as_mut().unwrap();
        head.heat.weight =
            Param::from_tensor(Tensor::zeros(head.heat.weight.dims(), &Device::flex()));
        head.heat.bias = Some(Param::from_data([-10.0, -8.0, -10.0], &Device::flex()));
        let mut target = model
            .with_thresholds(PredictOptions {
                confidence: 0.0,
                ..Default::default()
            })?
            .predict(&Audio::from_file(&data.val[0].path)?)?
            .into_iter()
            .find(|d| d.class_name == "a")
            .unwrap()
            .event();
        target.class_id = 0;
        data.val[0].events.push(target);
        let options = ValidationOptions {
            max_detections: Some(1),
            ..Default::default()
        };
        let high = validate(&model, &data, options)?;
        let low = validate(
            &model,
            &data,
            ValidationOptions {
                confidence: 0.0001,
                ..options
            },
        )?;
        assert_eq!(low.f1, Some(1.0));
        assert_eq!(high.f1, Some(0.0));
        assert_eq!(high.map50_95, Some(1.0));
        assert_eq!(high.map50_95, low.map50_95);
        assert_eq!(high.best_confidence, low.best_confidence);
        assert_eq!(high.best_f1, Some(1.0));
        Ok(())
    }

    #[test]
    fn unannotated_classes_cannot_take_the_last_detection_slot() -> Result<()> {
        let (_dir, mut data, mut model) = fixture(ModelTask::Detect)?;
        let device = Device::flex();
        let head = model.net.detector.as_mut().unwrap();
        head.heat.weight = Param::from_tensor(Tensor::zeros(head.heat.weight.dims(), &device));
        // The unannotated class "extra" wins, then "a", then "b".
        head.heat.bias = Some(Param::from_data([1.0, 2.0, 3.0], &device));
        let audio = Audio::from_file(&data.val[0].path)?;
        let mut target = model
            .with_thresholds(PredictOptions::default())?
            .predict(&audio)?
            .into_iter()
            .find(|d| d.class_name == "a")
            .unwrap()
            .event();
        target.class_id = 0; // "a" is first in the dataset and second in the model.
        data.val[0].events.push(target);
        let options = ValidationOptions {
            max_detections: Some(1),
            ..Default::default()
        };
        let metrics = validate(&model, &data, options)?;
        assert_eq!(metrics.map50, Some(1.0));
        assert_eq!(metrics.f1, Some(1.0));
        assert_eq!(metrics.classes[0].true_positives, 1);
        assert_eq!(metrics.classes[1].predictions, 0);
        assert_eq!(
            validate(&model.with_classes(["b"])?, &data, options)?,
            metrics
        );
        Ok(())
    }

    #[test]
    fn batches_preserve_metrics_on_short_and_multi_window_recordings() -> Result<()> {
        for task in [
            ModelTask::Classify,
            ModelTask::Tag,
            ModelTask::Detect,
            ModelTask::Segment,
        ] {
            let (dir, mut data, mut model) = fixture(task)?;
            for (i, (rate, samples)) in [(8_000, 960), (16_000, 33_001), (16_000, 3200)]
                .into_iter()
                .enumerate()
            {
                let path = dir.path().join(format!("{i}.wav"));
                Audio::new(vec![0.1; samples], rate)?.write_wav(&path)?;
                data.val.push(Recording {
                    path,
                    labels: vec![1 - i % 2],
                    intervals: Vec::new(),
                    events: Vec::new(),
                });
            }
            if let Some(head) = &mut model.net.detector {
                // One peak per class per window, with a higher score for "a".
                let device = Device::flex();
                head.heat.weight =
                    Param::from_tensor(Tensor::zeros(head.heat.weight.dims(), &device));
                head.heat.bias = Some(Param::from_data([-8.0, 2.0, 1.5], &device));
                data.val[1].events.push(Event {
                    class_id: 1,
                    start_time: 0.01,
                    end_time: 0.10,
                    low_freq: 40.0,
                    high_freq: 3_900.0,
                });
            }
            let options = ValidationOptions::default();
            let expected = validate(&model, &data, options)?;
            assert_eq!(expected.recordings, 4);
            assert_eq!(
                validate(&model.with_classes(["extra"])?, &data, options)?,
                expected
            );
            for batch in [2, 3, 8] {
                assert_eq!(
                    validate(&model, &data, ValidationOptions { batch, ..options })?,
                    expected,
                );
            }
            if task == ModelTask::Detect {
                data.val[1].events[0].high_freq = 4_100.0;
                let error = validate(
                    &model,
                    &data,
                    ValidationOptions {
                        batch: 3,
                        ..options
                    },
                )
                .unwrap_err();
                assert!(error.to_string().contains("Nyquist"));
            }
        }
        Ok(())
    }

    #[test]
    fn recording_scores_ignore_prediction_filters() -> Result<()> {
        for task in [ModelTask::Classify, ModelTask::Tag] {
            let (_dir, data, model) = fixture(task)?;
            let source = &data.val[0].path;
            let options = WindowOptions {
                batch: 2,
                top_k: Some(1),
                ..Default::default()
            };
            // This fixture emits the same three scores in every window.
            let expected = model.predict_scores(source, options)?;
            let filtered = model.with_classes(["extra"])?;
            assert_eq!(
                filtered.predict_recording_scores(source, options)?,
                expected[0].scores
            );
        }
        Ok(())
    }

    #[test]
    fn score_visitor_clips_tail_and_propagates_callback_errors() -> Result<()> {
        let (_dir, data, model) = fixture(ModelTask::Classify)?;
        let source = &data.val[0].path;
        let options = WindowOptions {
            batch: 2,
            ..Default::default()
        };
        let scores = model.predict_scores(source, options)?;
        assert_eq!(scores.len(), 3);
        assert_eq!(scores[2].end_time, 0.8);
        let mut visited = 0;
        let error = model
            .visit_scores(source, options, |start, end, row| {
                let expected = &scores[visited];
                assert_eq!((start, end), (expected.start_time, expected.end_time));
                assert_eq!(row, expected.scores);
                visited += 1;
                ensure!(visited < 2, "stop");
                Ok(())
            })
            .unwrap_err();
        assert_eq!(error.root_cause().to_string(), "stop");
        assert_eq!(visited, 2);
        Ok(())
    }

    #[test]
    fn validation_rejects_mismatches_empty_splits_and_leakage() -> Result<()> {
        let (_dir, mut data, model) = fixture(ModelTask::Classify)?;
        let mut options = ValidationOptions {
            split: Split::Test,
            ..Default::default()
        };
        assert!(validate(&model, &data, options).is_err());
        options.split = Split::Val;
        options.batch = 0;
        assert!(validate(&model, &data, options).is_err());
        options.batch = 1;
        data.task = ModelTask::Tag;
        assert!(validate(&model, &data, options).is_err());
        data.task = ModelTask::Classify;
        data.class_names[0] = "unknown".into();
        assert!(validate(&model, &data, options).is_err());
        data.class_names[0] = "a".into();
        data.train = data.val.clone();
        assert!(validate(&model, &data, options).is_err());
        Ok(())
    }
}
