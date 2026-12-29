//! Bootstrap Your Own Latent, [Grill et al., Algorithm 1](https://arxiv.org/abs/2006.07733).
//! Use a compact head and the fixed target decay from
//! [BYOL-A](https://github.com/nttcslab/byol-a/blob/master/config.yaml).

use super::ema;
use crate::{Device, Result, models::AudioNet};
use anyhow::{Context, ensure};
use burn::{
    module::Module,
    nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig},
    tensor::{Tensor, activation::relu},
};

const HIDDEN: usize = 512;
const OUTPUT: usize = 128;
const DECAY: f32 = 0.99;

#[derive(Module, Debug)]
struct Mlp {
    hidden: Linear,
    norm: BatchNorm,
    output: Linear,
}

impl Mlp {
    fn new(input: usize, device: &Device) -> Self {
        Self {
            hidden: LinearConfig::new(input, HIDDEN).init(device),
            norm: BatchNormConfig::new(HIDDEN).init(device),
            output: LinearConfig::new(HIDDEN, OUTPUT)
                .with_bias(false)
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let hidden = self.norm.forward(self.hidden.forward(x));
        self.output.forward(relu(hidden))
    }
}

#[derive(Module, Debug)]
pub(crate) struct Heads {
    projector: Box<Mlp>,
    predictor: Option<Box<Mlp>>,
}

impl Heads {
    pub(crate) fn new(dim: usize, device: &Device) -> Self {
        Self {
            projector: Box::new(Mlp::new(dim, device)),
            predictor: Some(Box::new(Mlp::new(OUTPUT, device))),
        }
    }
}

pub(super) struct Target(pub AudioNet);

impl Target {
    pub(super) fn new(online: &AudioNet) -> Self {
        // A plain clone would share running statistics. Restore the training
        // flags for the unfrozen stages, with all target gradients disabled.
        let mut target = online.valid();
        if let Some(heads) = &mut target.bootstrap {
            heads.predictor = None;
        }
        Self(target.train().no_grad())
    }

    /// Blend once after each optimizer step, including with accumulation.
    pub(super) fn update(&mut self, online: &AudioNet) -> Result<()> {
        let target_heads = self.0.bootstrap.as_mut().context("missing BYOL target")?;
        let heads = online.bootstrap.as_ref().context("missing BYOL heads")?;
        ema::update_trainable(&mut self.0.encoder, &online.encoder, DECAY)?;
        ema::update_trainable(&mut target_heads.projector, &heads.projector, DECAY)
    }

    pub(super) fn loss(&self, online: &AudioNet, input: Tensor<4>) -> Result<Tensor<1>> {
        let heads = online.bootstrap.as_ref().context("missing BYOL heads")?;
        let predictor = heads.predictor.as_ref().context("missing BYOL predictor")?;
        let target = self.0.bootstrap.as_ref().context("missing BYOL target")?;
        let [rows, channels, bins, frames] = input.dims();
        ensure!(
            rows >= 4 && rows.is_multiple_of(2),
            "BYOL requires at least two pairs"
        );
        // Adjacent rows form a pair. Run each view separately so batch
        // normalization sees independent examples in both networks.
        let pairs = input.reshape([rows / 2, 2, channels, bins, frames]);
        let forward = |index: usize| {
            let view = pairs
                .clone()
                .slice_dim(1, index..index + 1)
                .squeeze_dim::<4>(1);
            let z = target
                .projector
                .forward(self.0.encoder.forward(view.clone().set_require_grad(false)));
            let projected = heads.projector.forward(online.encoder.forward(view));
            (predictor.forward(projected), z)
        };
        Ok(symmetric_loss(forward(0), forward(1)))
    }
}

fn symmetric_loss((p1, z1): (Tensor<2>, Tensor<2>), (p2, z2): (Tensor<2>, Tensor<2>)) -> Tensor<1> {
    // Sum both directions per pair. The squared distance also handles zero
    // vectors, for which the unit-vector cosine identity does not hold.
    let normalize = |x: Tensor<2>| x.clone() / x.square().sum_dim(1).clamp_min(1e-12).sqrt();
    let distance = |p, z: Tensor<2>| {
        (normalize(p) - normalize(z.set_require_grad(false)))
            .square()
            .sum_dim(1)
    };
    (distance(p1, z2) + distance(p2, z1)).mean()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelId, ModelTask, predictor::values};
    use burn::{
        module::{Flag, ModuleVisitor, Param},
        optim::GradientsParams,
        tensor::Distribution,
    };

    fn model(device: &Device) -> Result<AudioNet> {
        let id = ModelId::TinyCnn;
        let mut net = AudioNet::new(id, ModelTask::Embeddings, 0, [32, 16], 0, device)?;
        net.enable_byol(id.embedding_dim(), device);
        net.encoder.freeze_before_last(id, 1)?;
        Ok(net)
    }

    #[test]
    fn cross_view_regression_sums_directions_and_stops_target_gradients() -> Result<()> {
        let d = Device::flex().autodiff();
        let p1 = Tensor::from_data([[2., 0.], [-1., 0.]], &d).require_grad();
        let p2 = Tensor::from_data([[0., 4.], [0., -1.]], &d).require_grad();
        let z1 = Tensor::from_data([[3., 0.], [0., -4.]], &d).require_grad();
        let z2 = Tensor::from_data([[0., 3.], [-1., 0.]], &d).require_grad();
        let loss = symmetric_loss((p1.clone(), z1.clone()), (p2.clone(), z2.clone()));
        // The first pair has two orthogonal directions, the second is aligned.
        assert!((loss.clone().into_scalar::<f32>() - 2.).abs() < 1e-6);
        let grads = loss.backward();
        assert_eq!(values(p1.grad(&grads).unwrap())?, [0., -0.5, 0., 0.]);
        assert_eq!(values(p2.grad(&grads).unwrap())?, [-0.25, 0., 0., 0.]);
        assert!(z1.grad(&grads).is_none() && z2.grad(&grads).is_none());
        let zero = Tensor::<2>::zeros([2, 2], &d).require_grad();
        let pair = (zero.clone(), zero.clone());
        let loss = symmetric_loss(pair.clone(), pair);
        assert_eq!(loss.clone().into_scalar::<f32>(), 0.);
        assert_eq!(values(zero.grad(&loss.backward()).unwrap())?, [0.; 4]);
        Ok(())
    }

    #[test]
    fn target_tracks_weights_but_owns_its_statistics() -> Result<()> {
        let d = Device::flex().autodiff();
        let mut online = model(&d)?;
        let mut target = Target::new(&online);
        let heads = target.0.bootstrap.as_ref().unwrap();
        assert!(heads.predictor.is_none());
        let norm = &heads.projector.norm;
        assert!(!norm.gamma.val().is_require_grad());
        let _ = norm.forward(Tensor::<2>::ones([3, HIDDEN], &d));
        let mean = |n: &BatchNorm| n.running_mean.value_sync().mean().into_scalar::<f32>();
        assert!((mean(norm) - 0.1).abs() < 1e-5);
        let live = &mut online.bootstrap.as_mut().unwrap().projector.norm;
        assert_eq!(norm.gamma.id, live.gamma.id);
        assert_eq!(mean(live), 0.);
        live.gamma = live
            .gamma
            .clone()
            .map(|_| Tensor::full([HIDDEN], 3., &d).require_grad());
        target.update(&online)?;
        let norm = &target.0.bootstrap.as_ref().unwrap().projector.norm;
        assert!((mean(norm) - 0.1).abs() < 1e-5);
        assert!((norm.gamma.val().mean().into_scalar::<f32>() - 1.02).abs() < 1e-5);
        assert!(!norm.gamma.val().is_require_grad());
        assert!(target.update(&model(&d)?).is_err());
        Ok(())
    }

    #[test]
    fn interleaved_pairs_train_online_heads_and_respect_frozen_stages() -> Result<()> {
        let d = Device::flex().autodiff();
        let online = model(&d)?;
        let target = Target::new(&online);
        #[derive(Default)]
        struct Flags(Vec<bool>);
        impl ModuleVisitor for Flags {
            fn visit_flag(&mut self, flag: &Param<Flag>) {
                self.0.push(flag.is_enabled());
            }
        }
        let mut flags = Flags::default();
        target.0.encoder.visit(&mut flags);
        assert_eq!(flags.0, [false, false, true]);
        let view = || Tensor::<4>::random([3, 1, 32, 16], Distribution::Default, &d);
        let (a, b) = (view(), view());
        let input = Tensor::stack::<5>(vec![a.clone(), b.clone()], 1).reshape([6, 1, 32, 16]);
        let loss = target.loss(&online, input)?;
        let heads = online.bootstrap.as_ref().unwrap();
        let predictor = heads.predictor.as_ref().unwrap();
        let reference = |x: Tensor<4>| {
            let z = heads.projector.forward(online.encoder.forward(x));
            (predictor.forward(z.clone()), z)
        };
        // At initialization the target is an exact copy of the online projector and encoder.
        let expected = symmetric_loss(reference(a), reference(b)).into_scalar::<f32>();
        assert!((loss.clone().into_scalar::<f32>() - expected).abs() < 1e-5);
        let mut grads = loss.backward();
        for weight in [&heads.projector.output.weight, &predictor.output.weight] {
            let grad = values(weight.val().grad(&grads).unwrap())?;
            assert!(grad.iter().all(|v| v.is_finite()) && grad.iter().any(|&v| v != 0.));
        }
        assert!(!GradientsParams::from_module(&mut grads, &online.encoder).is_empty());
        Ok(())
    }
}
