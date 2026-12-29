//! Evaluate supervised models on complete held-out recordings.

use crate::{
    ModelTask, PredictOptions, Prediction, Predictor, Result, WindowOptions,
    dataset::{Dataset, Recording},
    metrics::{Metrics, ValidationMetrics},
};
use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fmt,
};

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
    /// Require a nonempty split without repeated or shared recording paths.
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
                paths.insert(&recording.path),
                "duplicate {self} recording {}",
                recording.path.display()
            );
        }
        for recording in dataset.train.iter().chain(other) {
            ensure!(
                !paths.contains(&recording.path),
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
    /// Windows per model forward. Recordings are evaluated independently.
    pub batch: usize,
    /// Operating point for tagging and detection precision, recall and F1.
    pub confidence: f32,
    /// IoU for class-aware suppression of overlapping detection candidates.
    pub iou: f32,
    pub split: Split,
}

impl Default for ValidationOptions {
    fn default() -> Self {
        let options = PredictOptions::default();
        Self {
            batch: 1,
            confidence: options.confidence,
            iou: options.iou,
            split: Split::Val,
        }
    }
}

/// Validate a classifier, tagger or detector with the model's saved frontend.
///
/// Class names must match exactly, though the orders may differ. Classification
/// ranks all model outputs. Tagging and detection evaluate only the classes
/// annotated by the dataset. Scores are combined once per source recording.
pub fn validate(
    predictor: &Predictor,
    dataset: &Dataset,
    options: ValidationOptions,
) -> Result<ValidationMetrics> {
    ensure!(options.batch > 0, "validation batch size must be positive");
    PredictOptions {
        confidence: options.confidence,
        iou: options.iou,
    }
    .validate()?;
    let task = predictor.task();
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
    let model_ids = model_class_ids(predictor.class_names(), &dataset.class_names)?;
    let names = if task == ModelTask::Classify {
        predictor.class_names()
    } else {
        &dataset.class_names
    };
    let mut metrics = Metrics::new(task, names.to_vec(), options.confidence)?;
    let windows = WindowOptions {
        batch: options.batch,
        ..Default::default()
    };

    // Keep low-scoring candidates for the AP curves, even when the caller
    // selected a high operating threshold for reporting precision and recall.
    let mut dataset_ids = vec![None; predictor.class_names().len()];
    let detector;
    let predictor = if task == ModelTask::Detect {
        for (dataset_id, &model_id) in model_ids.iter().enumerate() {
            dataset_ids[model_id] = Some(dataset_id);
        }
        detector = predictor.with_thresholds(PredictOptions {
            confidence: options.confidence.min(0.001),
            iou: options.iou,
        })?;
        &detector
    } else {
        predictor
    };
    for recording in recordings {
        match task {
            ModelTask::Classify => {
                let [label] = recording.labels.as_slice() else {
                    bail!("{} must have exactly one class", recording.path.display());
                };
                let id = *model_ids
                    .get(*label)
                    .context("unknown classification label")?;
                let scores = mean_scores(predictor, &recording.path, windows)?;
                metrics.update_scores(&[id], &scores)?;
            }
            ModelTask::Tag => {
                let mut maxima = vec![0.0_f32; model_ids.len()];
                predictor.visit_scores(&recording.path, windows, |_, _, scores| {
                    for (maximum, &id) in maxima.iter_mut().zip(&model_ids) {
                        *maximum = maximum.max(scores[id]);
                    }
                    Ok(())
                })?;
                metrics.update_scores(&recording.labels, &maxima)?;
            }
            ModelTask::Detect => {
                let (prediction, info) = predictor.inference_with_info(&recording.path, windows)?;
                recording.validate_info(info, predictor.audio_config())?;
                let Prediction::Detections(mut predictions) = prediction else {
                    bail!("detector returned an unexpected prediction type");
                };
                predictions.retain_mut(|p| {
                    if let Some(id) = dataset_ids[p.class_id] {
                        p.class_id = id;
                        true
                    } else {
                        false
                    }
                });
                metrics.update_detections(&recording.events, &predictions)?;
            }
            ModelTask::Embeddings => unreachable!(),
        }
    }
    metrics.finish()
}

fn model_class_ids(model: &[String], dataset: &[String]) -> Result<Vec<usize>> {
    let ids: HashMap<_, _> = model
        .iter()
        .enumerate()
        .map(|(i, name)| (name, i))
        .collect();
    let mut seen = HashSet::new();
    ensure!(
        !dataset.is_empty(),
        "the dataset must declare at least one class"
    );
    dataset
        .iter()
        .map(|name| {
            ensure!(seen.insert(name), "duplicate dataset class {name:?}");
            ids.get(name)
                .copied()
                .with_context(|| format!("dataset class {name:?} is absent from the model"))
        })
        .collect()
}

fn mean_scores(
    predictor: &Predictor,
    path: &std::path::Path,
    options: WindowOptions,
) -> Result<Vec<f32>> {
    let mut weighted = vec![0.0_f64; predictor.class_names().len()];
    let mut total = 0.0;
    predictor.visit_scores(path, options, |start, end, scores| {
        // A padded final window contributes only its real duration.
        let weight = f64::from(end) - f64::from(start);
        total += weight;
        for (sum, &score) in weighted.iter_mut().zip(scores) {
            *sum += f64::from(score) * weight;
        }
        Ok(())
    })?;
    ensure!(total > 0.0, "no audio available to score");
    Ok(weighted.into_iter().map(|v| (v / total) as f32).collect())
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
