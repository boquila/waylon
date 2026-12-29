//! Collapse bias-free convolution followed by BatchNorm in a prediction graph.

use super::AudioNet;
use burn::{
    module::Param,
    nn::{BatchNorm, conv::Conv2d},
    tensor::Tensor,
};

impl AudioNet {
    /// Only call on the predictor's own inference graph. Training, teacher and
    /// export graphs require the original parameters and normalization buffers.
    pub(crate) fn prepare_for_inference(&mut self) {
        self.encoder.compact.fold();
        self.encoder.mobilenet.fold();
        self.encoder.efficientnet.fold();
        self.encoder.efficientnet_v2.fold();
        self.encoder.efficientnet_dual.fold();
        self.detector.fold();
    }
}

// Both supported pairs are constructed without convolution bias. Only the
// prepared graph has a bias, so repeated preparation cannot apply BN twice.
pub(super) fn fold_conv(conv: &mut Conv2d, bn: &BatchNorm) {
    if conv.bias.is_some() {
        return;
    }
    let scale = bn.gamma.val() / (bn.running_var.value() + bn.epsilon).sqrt();
    let bias = bn.beta.val() - bn.running_mean.value() * scale.clone();
    let [channels] = scale.dims();
    conv.weight = conv
        .weight
        .clone()
        .map(|w| w * scale.reshape([channels, 1, 1, 1]));
    conv.bias = Some(Param::from_tensor(bias));
}

pub(super) fn forward(conv: &Conv2d, bn: &BatchNorm, input: Tensor<4>) -> Tensor<4> {
    let x = conv.forward(input);
    if conv.bias.is_some() {
        x
    } else {
        super::batch_norm(bn, x)
    }
}

pub(super) trait Fold {
    fn fold(&mut self);
}

impl<T: Fold> Fold for Option<T> {
    fn fold(&mut self) {
        if let Some(inner) = self {
            inner.fold();
        }
    }
}

impl<T: Fold> Fold for Vec<T> {
    fn fold(&mut self) {
        self.iter_mut().for_each(Fold::fold);
    }
}

impl<T: Fold> Fold for Box<T> {
    fn fold(&mut self) {
        (**self).fold();
    }
}

// Each model lists the branches containing adjacent Conv+BN pairs.
macro_rules! layers {
    ($model:ty => $($field:ident),+) => {
        impl $crate::models::fold::Fold for $model {
            fn fold(&mut self) {
                $($crate::models::fold::Fold::fold(&mut self.$field);)+
            }
        }
    };
}
pub(super) use layers;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, ModelId, ModelTask, Result, models::Output};
    use burn::{
        module::Module,
        nn::{BatchNormConfig, conv::Conv2dConfig},
        tensor::Distribution,
    };

    #[test]
    fn grouped_and_depthwise_filters_fold_once_with_the_layer_epsilon() {
        let d = Device::flex();
        let mut bn = BatchNormConfig::new(4).with_epsilon(0.001).init(&d);
        bn.gamma = Param::from_data([0.75, -1.5, 0., 0.25], &d);
        bn.beta = Param::from_data([1., 0., 2., -2.], &d);
        bn.running_mean
            .update(Tensor::from_data([-0.25, 1., 2., -1.], &d));
        bn.running_var
            .update(Tensor::from_data([0.25, 2., 1., 0.1], &d));
        let bn = bn.valid();
        for groups in [1, 2, 4] {
            let mut conv = Conv2dConfig::new([4, 4], [3, 3])
                .with_groups(groups)
                .with_bias(false)
                .init(&d);
            let x = Tensor::random([2, 4, 8, 11], Distribution::Default, &d);
            let expected = bn.forward(conv.forward(x.clone()));
            let id = conv.weight.id;
            fold_conv(&mut conv, &bn);
            fold_conv(&mut conv, &bn);
            assert_eq!(conv.weight.id, id);
            let delta = (forward(&conv, &bn, x) - expected).abs().max();
            assert!(delta.into_scalar::<f32>() < 1e-5);
        }
    }

    #[test]
    fn preparing_a_detector_leaves_the_original_graph_intact() -> Result<()> {
        let d = Device::flex();
        let net = AudioNet::new(ModelId::ResNet, ModelTask::Detect, 2, [32, 32], 0, &d)?;
        let x = Tensor::random([1, 1, 32, 32], Distribution::Default, &d);
        let run = |model: &AudioNet| match model.forward(x.clone()) {
            Output::Dense(y) => y,
            _ => unreachable!(),
        };
        let expected = run(&net);
        let mut prepared = net.clone();
        prepared.prepare_for_inference();
        assert!(prepared.num_params() > net.num_params());
        assert_eq!(run(&net).into_data(), expected.clone().into_data());
        let delta = (run(&prepared) - expected).abs().max();
        assert!(delta.into_scalar::<f32>() < 1e-5);
        Ok(())
    }
}
