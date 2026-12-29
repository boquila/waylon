//! Validation batches belong to a single training run. The data, frontend,
//! encoder, validation order and batch size are fixed for the life of this cache.

use super::{Predictor, Span, segment::ScoreStream, values};
use crate::{
    AudioInfo, Result,
    dataset::Dataset,
    metrics::ValidationMetrics,
    validation::{ValidationOptions, validate_by},
};
use burn::tensor::{Tensor, TensorData};

struct Batch {
    spans: Vec<Span>,
    features: TensorData,
}

struct Group {
    batches: Vec<Batch>,
    info: Vec<AudioInfo>,
}

pub(crate) struct ValidationCache {
    remaining: usize,
    groups: Vec<Group>,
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
            let paths = group.iter().map(|r| (&r.path).into());
            if let Some(group) = self.groups.get(index) {
                let mut stream =
                    ScoreStream::new(predictor, windows, predictor.class_names().len(), visit)?;
                for batch in &group.batches {
                    let features = Tensor::from_data(batch.features.clone(), &predictor.device);
                    stream.frozen(&batch.spans, features)?;
                }
                stream.finish()?;
                return Ok(group.info.clone());
            }
            if self.remaining == 0 {
                return predictor.scores_with_info(paths, windows, visit);
            }
            let mut stream =
                ScoreStream::new(predictor, windows, predictor.class_names().len(), visit)?;
            let mut batches = Vec::new();
            let mut fits = true;
            let info = predictor.visit(paths, windows, |spans, input| {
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
                stream.frozen(spans, features)
            })?;
            stream.finish()?;
            if fits {
                self.groups.push(Group {
                    batches,
                    info: info.clone(),
                });
            }
            Ok(info)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Audio, Device, ModelId, ModelSpec, ModelTask, dataset, validation};
    use burn::module::Param;

    #[test]
    fn replay_uses_the_current_head_and_streams_groups_outside_the_budget() -> Result<()> {
        for task in [ModelTask::Classify, ModelTask::Tag, ModelTask::Segment] {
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
            let steps = if task == ModelTask::Segment {
                spec.audio.frames() / 8
            } else {
                1
            };
            let row =
                spec.architecture.embedding_dim() * steps * size_of::<f32>() + size_of::<Span>();
            let mut cache = ValidationCache::new(5 * row).unwrap();
            let result = cache.evaluate(&predictor, &dataset, options)?;
            assert_eq!(cache.groups.len(), 1);
            assert_eq!(cache.groups[0].batches.len(), 2);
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
