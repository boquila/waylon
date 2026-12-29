//! Validation batches belong to a single training run. The data, frontend,
//! encoder, validation order and batch size are fixed for the life of this cache.

use super::{Predictor, Span, values};
use crate::{
    Result,
    dataset::Dataset,
    metrics::ValidationMetrics,
    validation::{ScoreVisitor, ValidationOptions, validate_by},
};
use burn::tensor::{Tensor, TensorData};

struct Batch {
    spans: Vec<Span>,
    features: TensorData,
}

pub(crate) struct ValidationCache {
    remaining: usize,
    groups: Vec<Vec<Batch>>,
}

impl ValidationCache {
    pub(crate) fn new(bytes: usize) -> Option<Self> {
        (bytes > 0).then(|| Self {
            remaining: bytes,
            groups: Vec::new(),
        })
    }

    /// Cache whole recording groups during the first pass, up to the shared
    /// host memory budget. A partial group falls back to streaming next time.
    pub(crate) fn evaluate(
        &mut self,
        predictor: &Predictor,
        dataset: &Dataset,
        options: ValidationOptions,
    ) -> Result<ValidationMetrics> {
        let mut group_index = 0;
        validate_by(predictor, dataset, options, |group, windows, visit| {
            let index = group_index;
            group_index += 1;
            if let Some(batches) = self.groups.get(index) {
                for batch in batches {
                    let features = Tensor::from_data(batch.features.clone(), &predictor.device);
                    classify(predictor, &batch.spans, features, visit)?;
                }
                return Ok(());
            }
            let paths = group.iter().map(|r| &r.path);
            if self.remaining == 0 {
                return predictor.visit_scores_batch(paths, windows, visit);
            }
            let mut batches = Vec::new();
            let mut fits = true;
            predictor.visit(paths.map(Into::into), windows, |spans, input| {
                let features = predictor.net.frozen_features(input);
                let shape = features.dims();
                let bytes = shape.iter().product::<usize>() * size_of::<f32>() + size_of_val(spans);
                if bytes <= self.remaining {
                    self.remaining -= bytes;
                    batches.push(Batch {
                        spans: spans.to_vec(),
                        features: TensorData::new(values(features.clone())?, shape),
                    });
                } else {
                    self.remaining = 0;
                    fits = false;
                    batches.clear();
                }
                classify(predictor, spans, features, visit)
            })?;
            if fits {
                self.groups.push(batches);
            }
            Ok(())
        })
    }
}

fn classify(
    predictor: &Predictor,
    spans: &[Span],
    features: Tensor<4>,
    visit: &mut ScoreVisitor<'_>,
) -> Result<()> {
    let scores = predictor.probabilities(predictor.net.forward_frozen(features))?;
    for (span, row) in spans
        .iter()
        .zip(scores.chunks_exact(predictor.class_names().len()))
    {
        visit(span.recording, span.start, span.end, row)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Audio, Device, ModelId, ModelSpec, ModelTask, dataset, validation};
    use burn::module::Param;

    #[test]
    fn replay_uses_the_current_head_and_streams_groups_outside_the_budget() -> Result<()> {
        for task in [ModelTask::Classify, ModelTask::Tag] {
            let root = tempfile::tempdir()?;
            let dir = root.path().join("audio");
            dataset::demo(&dir, task)?;
            let dataset = Dataset::load(&dir)?;
            let mut spec = ModelSpec::new(ModelId::TinyCnn, task, dataset.class_names.clone());
            spec.audio = dataset.audio.clone().unwrap();
            let device = Device::flex();
            let mut predictor = Predictor::from_parts(
                spec.clone(),
                spec.init(&device)?.for_inference(),
                Default::default(),
                device.clone(),
            )?;
            let first = &dataset.val[0].path;
            let mut pcm = Audio::from_file(first)?;
            pcm.samples.extend_from_within(..);
            pcm.write_wav(first)?;
            let options = ValidationOptions {
                batch: 3,
                ..Default::default()
            };
            // First group has four windows, two in its first recording. The
            // budget fits only this group and one more window.
            let row = spec.architecture.embedding_dim() * size_of::<f32>() + size_of::<Span>();
            let mut cache = ValidationCache::new(5 * row).unwrap();
            let result = cache.evaluate(&predictor, &dataset, options)?;
            assert_eq!(cache.groups.len(), 1);
            assert_eq!(cache.groups[0].len(), 2);
            assert_eq!(
                serde_json::to_value(result)?,
                serde_json::to_value(validation::validate(&predictor, &dataset, options)?)?
            );
            let bias = (0..spec.class_names.len())
                .map(|i| 100. * i as f32 - 50.)
                .collect::<Vec<_>>();
            predictor.net.classifier.as_mut().unwrap().bias = Some(Param::from_tensor(
                Tensor::from_data(TensorData::new(bias, [spec.class_names.len()]), &device),
            ));
            let expected = validation::validate(&predictor, &dataset, options)?;
            // Prove the first group is replayed without opening the audio.
            std::fs::write(first, b"unreadable")?;
            let replayed = cache.evaluate(&predictor, &dataset, options)?;
            assert_eq!(
                serde_json::to_value(replayed)?,
                serde_json::to_value(expected)?
            );
            std::fs::write(&dataset.val[3].path, b"unreadable")?;
            assert!(cache.evaluate(&predictor, &dataset, options).is_err());
        }
        Ok(())
    }
}
