use super::{TrainOptions, data::Loader};
use crate::{
    ModelTask, Predictor, Result,
    dataset::Dataset,
    metrics::ValidationMetrics,
    predictor::values,
    validation::{self, ValidationOptions},
};
use anyhow::ensure;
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

/// For self-supervision, find each view's partner among other views in the
/// same held-out batch. Use a fixed order and seed at every epoch.
pub fn evaluate(
    predictor: &Predictor,
    dataset: &Dataset,
    options: ValidationOptions,
) -> Result<ValidationSummary> {
    if predictor.task() != ModelTask::Embeddings {
        return validation::validate(predictor, dataset, options)
            .map(ValidationSummary::Supervised);
    }
    ensure!(options.batch > 0, "batch must be positive");
    let records = options.split.recordings(dataset)?;
    let config = TrainOptions {
        seed: 1627,
        batch_size: options.batch.max(2),
        ..Default::default()
    };
    let loader = Loader::new(records, predictor.spec(), &config)?;
    let mut correct = 0;
    let mut rows = 0;
    let mut sum = 0.;
    let order = loader.order(0);
    for chunk in order.chunks(config.batch_size) {
        if chunk.len() < 2 {
            continue;
        }
        let batch = loader.prepare(chunk, 0)?.into_device(&predictor.device);
        let z = predictor.net.encoder.forward(batch.input);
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
                correct += 1;
            }
            rows += 1;
            sum += f64::from(value);
        }
    }
    ensure!(rows > 0, "no pairs in validation split");
    Ok(ValidationSummary::Embeddings {
        task: ModelTask::Embeddings,
        pairs: rows / 2,
        batch: config.batch_size,
        retrieval_top1: correct as f64 / rows as f64,
        mean_pair_cosine: sum / rows as f64,
    })
}
