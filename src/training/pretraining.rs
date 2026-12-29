//! Two-phase supervised pretraining with a shared encoder.
//!
//! The spatial prototype classifier sees a detached feature map. Its
//! predictions can teach a linear readout without optimizing the backbone
//! directly for prototype matching. A low-rank source head is used only
//! during warmup. See docs/TRAINING.md for the recipe and references.

use super::data::{Batch, Targets};
use crate::{
    Device, ModelSpec, ModelTask, Result,
    models::{AudioNet, efficientnet::PrototypeHead},
};
use anyhow::{Context, ensure};
use burn::{
    module::Module,
    nn::{DropoutConfig, Linear, LinearConfig},
    tensor::{
        Int, Tensor, TensorData,
        activation::{log_softmax, softmax},
    },
};
use rand::{Rng, distr::Open01, seq::index};

/// Ratio of the two learning rates in Appendix A.1 of the Perch 2.0 paper.
pub(super) const SECOND_PHASE_RATE: f64 = 3.20e-6 / 6.41e-4;

#[derive(Module, Debug)]
pub(crate) struct AuxiliaryHeads {
    linear: Linear,
    projection: Linear,
    source: Linear,
}

impl AuxiliaryHeads {
    pub(super) fn new(spec: &ModelSpec, recordings: usize, device: &Device) -> Result<Self> {
        ensure!(
            spec.prototypes > 0 && spec.task == ModelTask::Classify,
            "self-distillation requires a prototype classifier"
        );
        let dim = spec.architecture.embedding_dim();
        // Keep the source table at or below 64 million float32 coefficients
        // even on corpora with millions of distinct recordings.
        ensure!(
            (2..=64 * 1024 * 1024).contains(&recordings),
            "self-distillation needs at least two training recordings and at most 67108864"
        );
        let rank = 512.min(dim).min(64 * 1024 * 1024 / recordings);
        Ok(Self {
            linear: LinearConfig::new(dim, spec.class_names.len()).init(device),
            projection: LinearConfig::new(dim, rank).init(device),
            source: LinearConfig::new(rank, recordings).init(device),
        })
    }

    pub(super) fn loss(&self, net: &AudioNet, batch: Batch) -> Result<Tensor<1>> {
        let (labels, warmup_sources) = match batch.targets {
            Targets::Warmup { labels, sources } => (labels, Some(sources)),
            Targets::Labels(labels) => (labels, None),
            _ => anyhow::bail!("self-distillation requires classification labels"),
        };
        let head = net
            .prototypes
            .as_ref()
            .context("missing prototype classifier")?;
        let (spatial, pooled) = net.encoder.encode(batch.input);
        self.head_loss(head, spatial, pooled, labels, warmup_sources.as_deref())
    }

    fn head_loss(
        &self,
        head: &PrototypeHead,
        spatial: Tensor<4>,
        pooled: Tensor<2>,
        labels: Vec<f32>,
        warmup_sources: Option<&[Vec<usize>]>,
    ) -> Result<Tensor<1>> {
        let teacher = head.forward(spatial.detach());
        let features = if warmup_sources.is_some() {
            DropoutConfig::new(0.49).init().forward(pooled)
        } else {
            pooled
        };
        let logits = self.linear.forward(features.clone());
        let targets = Tensor::from_data(TensorData::new(labels, logits.dims()), &logits.device());
        let normalized = targets.clone() / targets.sum_dim(1).clamp_min(1.);
        let log_probs = log_softmax(logits, 1);
        let hard = -(normalized * (log_probs.clone() + log_softmax(teacher.clone(), 1)))
            .sum_dim(1)
            .mean();
        let other = if let Some(sources) = warmup_sources {
            let prediction = self.source.forward(self.projection.forward(features));
            recording_loss(prediction, sources)? * 0.11
        } else {
            let targets = softmax(teacher.detach(), 1);
            -(targets * log_probs).sum_dim(1).mean() * 4.22
        };
        Ok(hard + other + head.orthogonality_loss())
    }
}

/// Multi-source cross-entropy using sparse IDs. Avoid allocating a second
/// batch by corpus-size tensor for a target with at most three positives.
fn recording_loss(logits: Tensor<2>, ids: &[Vec<usize>]) -> Result<Tensor<1>> {
    let [batch, classes] = logits.dims();
    ensure!(ids.len() == batch, "missing source IDs");
    let mut index = vec![0i64; batch * 3];
    let mut weight = vec![0f32; batch * 3];
    for (row, items) in ids.iter().enumerate() {
        ensure!((1..=3).contains(&items.len()), "invalid source count");
        for (i, &id) in items.iter().enumerate() {
            ensure!(id < classes, "out-of-range source ID");
            index[row * 3 + i] = id as i64;
            weight[row * 3 + i] = 1. / items.len() as f32;
        }
    }
    let indices = Tensor::<2, Int>::from_data(TensorData::new(index, [batch, 3]), &logits.device());
    let weights = Tensor::<2>::from_data(TensorData::new(weight, [batch, 3]), &logits.device());
    Ok(-(log_softmax(logits, 1).gather(1, indices) * weights)
        .sum_dim(1)
        .mean())
}

/// Draw 1 + BetaBinomial(2, 91.3, 100) distinct recording IDs. The exact
/// probabilities for n=2 need no beta sampler. Independent exponentials
/// divided by their sum give Dirichlet(1) proportions. The common divisor
/// cancels when normalizing by L2 norm to preserve expected mixture power.
pub(super) fn mixture(primary: usize, recordings: usize, rng: &mut impl Rng) -> Vec<(usize, f32)> {
    let (a, b) = (91.3, 100.);
    let draw = rng.random::<f64>() * (a + b) * (a + b + 1.);
    let last = b * (b + 1.);
    let extra = if draw < last {
        0
    } else if draw < last + 2. * a * b {
        1
    } else {
        2
    };
    let extra = extra.min(recordings - 1);
    if extra == 0 {
        return vec![(primary, 1.)];
    }
    let mut ids = vec![primary];
    for id in index::sample(rng, recordings - 1, extra) {
        ids.push(if id >= primary { id + 1 } else { id });
    }
    let mut weights: Vec<_> = ids
        .into_iter()
        .map(|id| (id, -rng.sample::<f64, _>(Open01).ln()))
        .collect();
    let denominator = weights.iter().map(|(_, x)| x * x).sum::<f64>().sqrt();
    weights
        .drain(..)
        .map(|(id, x)| (id, (x / denominator) as f32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn only_the_student_and_warmup_source_head_train_the_encoder() -> Result<()> {
        let d = Device::flex().autodiff();
        let heads = AuxiliaryHeads {
            linear: LinearConfig::new(2, 2).init(&d),
            projection: LinearConfig::new(2, 2).init(&d),
            source: LinearConfig::new(2, 3).init(&d),
        };
        let prototypes = PrototypeHead::new(2, 2, 2, &d);
        for warmup in [true, false] {
            let grid = Tensor::from_data([[[[1., 0.]], [[0., 1.]]]], &d).require_grad();
            // Separate leaf tensors let us check the two paths into the encoder.
            let pooled = Tensor::from_data([[0.7, 0.4]], &d).require_grad();
            let teacher = softmax(prototypes.forward(grid.clone()), 1);
            let expected = teacher.into_data().try_to_vec::<f32>()?;
            let loss = heads.head_loss(
                &prototypes,
                grid.clone(),
                pooled.clone(),
                vec![1., 0.],
                warmup.then_some(&[vec![0, 2]]),
            )?;
            let gradients = loss.backward();
            assert!(grid.grad(&gradients).is_none());
            assert!(pooled.grad(&gradients).is_some());
            assert!(heads.linear.weight.val().grad(&gradients).is_some());
            for weight in [&heads.source.weight, &heads.projection.weight] {
                assert_eq!(weight.val().grad(&gradients).is_some(), warmup);
            }
            // The soft-target loss must never update its own teacher.
            let bias = prototypes
                .bias
                .val()
                .grad(&gradients)
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()?;
            assert!((bias[0] - (expected[0] - 1.)).abs() < 1e-6);
            assert!((bias[1] - expected[1]).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn mixture_has_distinct_sources_and_unit_power() {
        let mut rng = ChaCha8Rng::seed_from_u64(8);
        let mut counts = [0usize; 3];
        for _ in 0..10_000 {
            let parts = mixture(1, 4, &mut rng);
            assert_eq!(parts[0].0, 1);
            let mut used = std::collections::HashSet::new();
            for &(id, w) in &parts {
                assert!(id < 4 && used.insert(id) && w > 0.);
            }
            assert!((parts.iter().map(|(_, w)| w * w).sum::<f32>() - 1.).abs() < 1e-5);
            counts[parts.len() - 1] += 1;
        }
        assert!((2600..3000).contains(&counts[0]));
        assert!((4750..5200).contains(&counts[1]));
        assert!((2050..2500).contains(&counts[2]));
    }

    #[test]
    fn sparse_recording_loss_matches_dense_targets() {
        let device = Device::flex().autodiff();
        let logits = Tensor::from_data([[2., 1., 0.], [1., 0., 1.]], &device).require_grad();
        let labels = Tensor::from_data([[0.5, 0., 0.5], [0., 1., 0.]], &device);
        let expected = -(log_softmax(logits.clone(), 1) * labels).sum_dim(1).mean();
        let loss = recording_loss(logits.clone(), &[vec![0, 2], vec![1]]).unwrap();
        assert!((loss.clone() - expected).into_scalar::<f32>().abs() < 1e-6);
        assert!(logits.grad(&loss.backward()).is_some());
    }
}
