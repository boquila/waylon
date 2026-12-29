use super::{TrainOptions, data::Loader};
use crate::{
    AudioConfig, AudioSource, ModelTask, Predictor, Result,
    dataset::Dataset,
    metrics::ValidationMetrics,
    predictor::values,
    validation::{self, ValidationOptions},
};
use anyhow::ensure;
use burn::tensor::Tensor;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ValidationSummary {
    Supervised(ValidationMetrics),
    Embeddings {
        task: ModelTask,
        pairs: usize,
        batch: usize,
        retrieval_top1: f64,
        mean_pair_cosine: f64,
    },
}

impl ValidationSummary {
    pub fn fitness(&self) -> f64 {
        match self {
            Self::Supervised(metrics) => metrics.fitness(),
            Self::Embeddings { retrieval_top1, .. } => *retrieval_top1,
        }
    }
}

impl fmt::Display for ValidationSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Supervised(metrics) => metrics.fmt(f),
            Self::Embeddings {
                pairs,
                batch,
                retrieval_top1,
                mean_pair_cosine,
                ..
            } => write!(
                f,
                "{pairs} pairs  batch {batch}  retrieval top1 {retrieval_top1:.4}  cosine {mean_pair_cosine:.4}"
            ),
        }
    }
}

/// The comparison set defines the metric independently of the compute batch.
pub(super) const RETRIEVAL_GROUP: usize = 8;

/// One recording can cover several windows. Stop as soon as the first
/// window overflows, without spooling a long recording or retaining PCM.
pub(super) fn single_validation_window(dataset: &Dataset, audio: &AudioConfig) -> Result<bool> {
    let [recording] = dataset.val.as_slice() else {
        return Ok(false);
    };
    let size = audio.window_samples();
    let mut seen = 0;
    let probe = AudioSource::from(&recording.path).visit_samples(audio.sample_rate, |block| {
        seen += block.len();
        ensure!(seen <= size, "window probe complete");
        Ok(())
    });
    if seen > size {
        return Ok(false);
    }
    probe?;
    Ok(true)
}

/// For self-supervision, retrieve each view's partner in a fixed group of
/// eight shuffled pairs. A final singleton joins the preceding group.
/// The compute batch controls only how many pairs the encoder sees at once.
pub fn evaluate(
    predictor: &Predictor,
    dataset: &Dataset,
    options: ValidationOptions,
) -> Result<ValidationSummary> {
    evaluate_with_cache(predictor, dataset, options, usize::MAX)
}

pub(super) fn evaluate_with_cache(
    predictor: &Predictor,
    dataset: &Dataset,
    options: ValidationOptions,
    remaining_pcm_mb: usize,
) -> Result<ValidationSummary> {
    if predictor.task() != ModelTask::Embeddings {
        return validation::validate(predictor, dataset, options)
            .map(ValidationSummary::Supervised);
    }
    ensure!(!options.trim_overlap, "trim-overlap requires a detector");
    ensure!(
        options.max_detections.is_none(),
        "max-detections requires a detector"
    );
    crate::predictor::validate_median(predictor.task(), options.median_frames)?;
    ensure!(
        !options.rolling_floor,
        "embedding validation uses independent crops"
    );
    ensure!(options.batch > 0, "batch must be positive");
    let records = options.split.recordings(dataset)?;
    let mut config = TrainOptions {
        seed: 1627,
        batch_size: options.batch,
        ..Default::default()
    };
    config.cache_mb = config.cache_mb.min(remaining_pcm_mb);
    let mut overridden;
    let spec = if let Some(stride) = options.stride {
        overridden = predictor.spec().clone();
        overridden.audio.stride = stride;
        &overridden
    } else {
        predictor.spec()
    };
    let loader = Loader::new(records, spec, &config)?;
    ensure!(
        loader.len() >= 2,
        "{} split needs at least two held-out windows for embedding retrieval",
        options.split
    );
    retrieval(&loader.order(0), options.batch, |ids| {
        let batch = loader.prepare(ids, 0)?.into_device(&predictor.device);
        Ok(predictor.net.encoder.forward(batch.input))
    })
}

fn retrieval(
    order: &[usize],
    batch: usize,
    mut encode: impl FnMut(&[usize]) -> Result<Tensor<2>>,
) -> Result<ValidationSummary> {
    let mut scores = PairScores::default();
    let mut pending = Vec::new();
    let mut queued = 0;
    for ids in order.chunks(batch) {
        let views = encode(ids)?;
        // A forward pass may straddle several groups. Keep only the parts
        // of the current group, with adjacent rows for each positive pair.
        let mut start = 0;
        while start < ids.len() {
            let left = order.len() - scores.pairs;
            let size = if left > RETRIEVAL_GROUP + 1 {
                RETRIEVAL_GROUP
            } else {
                left
            };
            let end = (start + size - queued).min(ids.len());
            pending.push(views.clone().slice_dim(0, 2 * start..2 * end));
            queued += end - start;
            start = end;
            if queued == size {
                let group = if pending.len() == 1 {
                    pending.pop().unwrap()
                } else {
                    Tensor::cat(std::mem::take(&mut pending), 0)
                };
                scores.add(group)?;
                queued = 0;
            }
        }
    }
    ensure!(
        scores.pairs == order.len() && scores.pairs > 0,
        "incomplete retrieval groups"
    );
    let rows = (2 * scores.pairs) as f64;
    Ok(ValidationSummary::Embeddings {
        task: ModelTask::Embeddings,
        pairs: scores.pairs,
        batch,
        retrieval_top1: scores.correct as f64 / rows,
        mean_pair_cosine: scores.sum / rows,
    })
}

#[derive(Default)]
struct PairScores {
    pairs: usize,
    correct: usize,
    sum: f64,
}

impl PairScores {
    fn add(&mut self, z: Tensor<2>) -> Result<()> {
        let norm = z.clone().square().sum_dim(1).clamp_min(1e-12).sqrt();
        let emb = z / norm;
        let n = emb.dims()[0];
        let similarities = values(emb.clone().matmul(emb.transpose()))?;
        for (i, row) in similarities.chunks_exact(n).enumerate() {
            let pair = i ^ 1;
            let value = row[pair];
            // Tied negatives count against retrieval, so identical collapsed
            // vectors cannot score as correct by their place in the batch.
            if row
                .iter()
                .enumerate()
                .all(|(j, &v)| j == i || j == pair || v < value)
            {
                self.correct += 1;
            }
            self.sum += f64::from(value);
        }
        self.pairs += n / 2;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use burn::tensor::TensorData;

    #[test]
    fn retrieval_compares_the_same_pairs_across_compute_batches() -> Result<()> {
        let device = Device::flex();
        let order: Vec<_> = (0..17).collect();
        for batch in [1, 2, 3, 7, 8, 9, 15, 17, 32] {
            let mut visits = Vec::new();
            let summary = retrieval(&order, batch, |ids| {
                visits.push(ids.to_vec());
                // Eight orthogonal pairs per group. Pair 16 joins the second
                // group, tying pair 8. Neither can claim a top-one hit.
                let mut values = vec![0f32; ids.len() * 2 * 8];
                for (pair, &id) in values.as_chunks_mut::<16>().0.iter_mut().zip(ids) {
                    pair[id % 8] = 1.;
                    pair[8 + id % 8] = 1.;
                }
                Ok(Tensor::from_data(
                    TensorData::new(values, [ids.len() * 2, 8]),
                    &device,
                ))
            })?;
            assert!(visits.iter().map(Vec::as_slice).eq(order.chunks(batch)));
            let ValidationSummary::Embeddings {
                pairs,
                batch: reported,
                retrieval_top1,
                mean_pair_cosine,
                ..
            } = summary
            else {
                unreachable!()
            };
            assert_eq!(pairs, order.len());
            assert_eq!(reported, batch);
            assert_eq!(retrieval_top1, 15. / 17.);
            assert_eq!(mean_pair_cosine, 1.);
        }
        Ok(())
    }
}
