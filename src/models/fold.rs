//! Collapse bias-free convolution followed by BatchNorm in a prediction graph.

mod depthwise;

use super::AudioNet;
use burn::{
    module::{Module, Param, ParamGroup},
    nn::{BatchNorm, conv::Conv2d},
    tensor::Tensor,
};

impl AudioNet {
    /// Reconstructed normalizations must keep their affine transform even
    /// on the training device. Only disable the BatchNorm training flags.
    pub(crate) fn with_fixed_batch_stats(self) -> Self {
        self.freeze_group(ParamGroup::from_any_predicates(vec![
            ".bn.training",
            ".input_norm.training",
            ".post_norm.training",
        ]))
    }

    /// Only call on the predictor's own inference graph. Training, teacher and
    /// export graphs require the original parameters and normalization buffers.
    pub(crate) fn prepare_for_inference(&mut self) {
        self.encoder.ast.fold();
        self.encoder.compact.fold();
        self.encoder.mobilenet.fold();
        self.encoder.fmn.fold();
        self.encoder.efficientnet.fold();
        self.encoder.efficientnet_v2.fold();
        self.encoder.efficientnet_dual.fold();
        self.encoder.yolo11.fold();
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
    if conv.bias.is_none() {
        return super::batch_norm(bn, conv.forward(input));
    }
    let prepared = match conv.kernel_size {
        // The native AVX-512 kernel is faster with all filters together.
        #[cfg(target_arch = "x86_64")]
        [1, 1]
            if std::arch::is_x86_feature_detected!("avx2")
                && !std::arch::is_x86_feature_detected!("avx512f") =>
        {
            split_pointwise(conv, &input)
        }
        [3, 3] if conv.groups > 1 => depthwise::forward(conv, &input),
        _ => None,
    };
    prepared.unwrap_or_else(|| conv.forward(input))
}

// Flex 0.23 parallelizes a single 1x1 GEMM at 192³ products, but independent
// batched GEMMs already run in parallel at 128³. Split only the output filters
// in that gap, leaving every dot product and the channel order intact.
#[cfg(target_arch = "x86_64")]
fn split_pointwise(conv: &Conv2d, x: &Tensor<4>) -> Option<Tensor<4>> {
    use burn::{nn::PaddingConfig2d, tensor::Device};
    if conv.stride != [1, 1]
        || conv.groups != 1
        || !matches!(conv.padding, PaddingConfig2d::Valid | PaddingConfig2d::Same)
    {
        return None;
    }
    let [1, inputs, h, w] = x.dims() else {
        return None;
    };
    let outputs = conv.weight.dims()[0];
    let pixels = h * w;
    let products = outputs.saturating_mul(inputs).saturating_mul(pixels);
    // Narrow final feature maps benefit from larger chunks of filters.
    let chunks = if pixels < 16 { 4 } else { 8 };
    if inputs.min(outputs) < 128
        || !(128_usize.pow(3)..192_usize.pow(3)).contains(&products)
        || !outputs.is_multiple_of(chunks)
        || x.device() != Device::flex()
        || rayon::current_num_threads() < 2
    {
        return None;
    }
    let bias = conv.bias.as_ref()?.val().reshape([outputs, 1]);
    let weights = conv
        .weight
        .val()
        .reshape([chunks, outputs / chunks, inputs]);
    let y = weights.matmul(x.clone().reshape([1, inputs, pixels]));
    Some((y.reshape([outputs, pixels]) + bias).reshape([1, outputs, h, w]))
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
        nn::{BatchNormConfig, conv::Conv2dConfig},
        tensor::Distribution,
    };

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn split_filters_match_pointwise_convolution_for_one_clip() -> Result<()> {
        let d = Device::flex();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        pool.install(|| {
            for [channels, h, w] in [[256, 8, 12], [1024, 2, 3]] {
                let mut conv = Conv2dConfig::new([channels; 2], [1, 1]).init(&d);
                conv.bias = Some(Param::from_tensor(Tensor::random(
                    [channels],
                    Distribution::Default,
                    &d,
                )));
                let x = Tensor::random([1, channels, h, w], Distribution::Default, &d);
                let actual = split_pointwise(&conv, &x).unwrap();
                let expected = conv.forward(x.clone());
                assert!((actual - expected).abs().max().into_scalar::<f32>() < 1e-5);
                assert!(split_pointwise(&conv, &x.repeat_dim(0, 2)).is_none());
            }
        });
        Ok(())
    }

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
