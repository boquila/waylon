//! Single-channel EfficientNet encoders for log spectrograms.
//!
//! Input and spatial output use [batch, channels, frequency, time]. A valid
//! stride-two stem is followed by seven MBConv stages with SAME_UPPER padding.
//! Keep the spatial map until after the task head has chosen its pooling.
//! See the [B3 reference](https://github.com/google-research/perch/blob/main/chirp/models/perch_2.py)
//! and [prototype head](https://github.com/google-research/perch/blob/main/chirp/models/heads.py).

use burn::{
    module::{Module, Param},
    nn::{
        BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Initializer, Linear, LinearConfig,
        PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{
        DType, Device, Tensor,
        activation::{sigmoid, silu},
    },
};

mod cpu;

/// Width and depth presets. Both accept one spectrogram channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    B0,
    B3,
}

impl Variant {
    /// Channels per spatial location and dimensions per mean-pooled embedding.
    pub const fn channels(self) -> usize {
        match self {
            Self::B0 => 1280,
            Self::B3 => 1536,
        }
    }

    pub(super) fn stages(self) -> (usize, [(usize, usize); 7]) {
        // Stem width, then (output channels, repetitions) for each stage.
        match self {
            Self::B0 => (
                32,
                [
                    (16, 1),
                    (24, 2),
                    (40, 2),
                    (80, 3),
                    (112, 3),
                    (192, 4),
                    (320, 1),
                ],
            ),
            Self::B3 => (
                40,
                [
                    (24, 2),
                    (32, 3),
                    (48, 3),
                    (96, 5),
                    (136, 5),
                    (232, 6),
                    (384, 2),
                ],
            ),
        }
    }
}

#[derive(Module, Debug)]
pub(super) struct ConvNorm {
    conv: Conv2d,
    pub(super) bn: BatchNorm,
}

impl super::fold::Fold for ConvNorm {
    fn fold(&mut self) {
        super::fold::fold_conv(&mut self.conv, &self.bn);
    }
}

super::fold::layers!(MbConv => expand, depthwise, project);
super::fold::layers!(EfficientNet => stem, blocks, top);

impl ConvNorm {
    pub(super) fn new(config: Conv2dConfig, device: &Device) -> Self {
        let out = config.channels[1];
        Self::with_bn(config, BatchNormConfig::new(out), device)
    }

    pub(super) fn with_bn(config: Conv2dConfig, norm: BatchNormConfig, device: &Device) -> Self {
        Self {
            conv: config.with_bias(false).init(device),
            bn: norm.init(device),
        }
    }

    pub(super) fn pointwise(input: usize, output: usize, device: &Device) -> Self {
        Self::new(Conv2dConfig::new([input, output], [1, 1]), device)
    }

    pub(super) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        super::fold::forward(&self.conv, &self.bn, x)
    }
}

#[derive(Module, Debug)]
pub(super) struct MbConv {
    expand: Option<ConvNorm>,
    depthwise: ConvNorm,
    reduce: Linear,
    excite: Linear,
    project: ConvNorm,
    residual: bool,
    drop_path: Dropout,
}

impl MbConv {
    pub(super) fn new(
        input: usize,
        output: usize,
        expanded: usize,
        kernel: usize,
        stride: usize,
        drop_rate: f64,
        device: &Device,
    ) -> Self {
        let depthwise = Conv2dConfig::new([expanded, expanded], [kernel, kernel])
            .with_groups(expanded)
            .with_stride([stride, stride])
            .with_padding(PaddingConfig2d::Same);
        let squeeze = input / 4;
        Self {
            expand: (expanded != input).then(|| ConvNorm::pointwise(input, expanded, device)),
            depthwise: ConvNorm::new(depthwise, device),
            reduce: LinearConfig::new(expanded, squeeze).init(device),
            excite: LinearConfig::new(squeeze, expanded).init(device),
            project: ConvNorm::pointwise(expanded, output, device),
            residual: stride == 1 && input == output,
            drop_path: DropoutConfig::new(drop_rate).init(),
        }
    }

    pub(super) fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let mut x = input.clone();
        if let Some(expand) = &self.expand {
            x = silu(expand.forward(x));
        }
        x = silu(self.depthwise.forward(x));

        x = self
            .project
            .forward(squeeze_excite(x, &self.reduce, &self.excite, silu));

        if self.residual {
            x = stochastic_depth(x, &self.drop_path) + input;
        }
        x
    }
}

// Keep one spatial reduction, including for non-square feature grids.
pub(super) fn squeeze_excite(
    x: Tensor<4>,
    reduce: &Linear,
    excite: &Linear,
    activate: impl FnOnce(Tensor<2>) -> Tensor<2>,
) -> Tensor<4> {
    let [batch, channels, bins, frames] = x.dims();
    let pooled = x
        .clone()
        .reshape([batch, channels, bins * frames])
        .mean_dim(2)
        .reshape([batch, channels]);
    let hidden = activate(reduce.forward(pooled));
    let gate = sigmoid(excite.forward(hidden));
    x * gate.reshape([batch, channels, 1, 1])
}

/// Drop an entire residual branch separately for each clip.
pub(super) fn stochastic_depth(x: Tensor<4>, drop_path: &Dropout) -> Tensor<4> {
    if drop_path.prob > 0. && x.device().is_autodiff() && drop_path.training.is_enabled() {
        let keep = drop_path.forward(Tensor::<4>::ones([x.dims()[0], 1, 1, 1], &x.device()));
        x * keep
    } else {
        x
    }
}

/// EfficientNet-B0 or B3 with a single-channel stem and no classifier.
#[derive(Module, Debug)]
pub struct EfficientNet {
    #[cfg(feature = "training")]
    #[module(skip)]
    variant: Variant,
    stem: ConvNorm,
    blocks: Vec<MbConv>,
    top: ConvNorm,
}

impl EfficientNet {
    #[cfg(feature = "training")]
    pub(super) fn freeze_first(&mut self, count: usize) {
        let (_, stages) = self.variant.stages();
        let blocks = stages[..count].iter().map(|stage| stage.1).sum();
        super::tuning::freeze(&mut self.stem);
        super::tuning::freeze_first(&mut self.blocks, blocks);
    }

    /// Construct a trainable encoder on the given Burn device.
    pub fn new(variant: Variant, device: &Device) -> Self {
        let (mut channels, stages) = variant.stages();
        let stem = ConvNorm::new(
            Conv2dConfig::new([1, channels], [3, 3]).with_stride([2, 2]),
            device,
        );
        let count = stages.iter().map(|stage| stage.1).sum::<usize>();
        let mut blocks = Vec::with_capacity(count);
        for (stage, (output, repeats)) in stages.into_iter().enumerate() {
            let kernel = [3, 3, 5, 3, 5, 5, 3][stage];
            for repeat in 0..repeats {
                let stride = if repeat == 0 && matches!(stage, 1 | 2 | 3 | 5) {
                    2
                } else {
                    1
                };
                let expanded = if stage == 0 { channels } else { channels * 6 };
                blocks.push(MbConv::new(
                    channels, output, expanded, kernel, stride, 0.2, device,
                ));
                channels = output;
            }
        }
        Self {
            #[cfg(feature = "training")]
            variant,
            stem,
            blocks,
            top: ConvNorm::pointwise(channels, variant.channels(), device),
        }
    }

    /// Compute spatial embeddings. The 128 × 500 frontend gives a 4 × 16 grid.
    ///
    /// # Panics
    /// Requires one channel and at least three bins and three frames.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [_, channels, freq, time] = x.dims();
        assert!(
            channels == 1 && freq >= 3 && time >= 3,
            "expected [N, 1, F >= 3, T >= 3]"
        );
        let mut x = silu(self.stem.forward(x));
        for block in &self.blocks {
            x = block.forward(x);
        }
        silu(self.top.forward(x))
    }
}

/// Spatial prototype classifier. Each prototype can match a different location.
/// The returned values are class logits, before softmax or sigmoid.
#[derive(Module, Debug)]
pub struct PrototypeHead {
    /// One column per prototype in class-major order.
    pub weight: Param<Tensor<2>>,
    /// Contribution of each prototype to its class logit.
    pub scale: Param<Tensor<2>>,
    /// Per-class offset.
    pub bias: Param<Tensor<1>>,
}

impl PrototypeHead {
    /// Build a head with the given number of prototypes per class.
    pub fn new(channels: usize, classes: usize, prototypes: usize, device: &Device) -> Self {
        assert!(channels > 0 && classes > 0 && prototypes > 0);
        Self {
            weight: Initializer::Normal {
                mean: 0.0,
                std: 1.0 / (channels as f64).sqrt(),
            }
            .init([channels, classes * prototypes], device),
            scale: Initializer::Constant { value: 2.0 }.init([classes, prototypes], device),
            bias: Initializer::Constant { value: -2.0 }.init([classes], device),
        }
    }

    fn normalize(x: Tensor<2>, axis: usize) -> Tensor<2> {
        // A nonzero floor keeps the derivative of sqrt finite for silent cells.
        let norm = x.clone().square().sum_dim(axis).clamp_min(1e-24).sqrt();
        x / (norm + 1e-5)
    }

    /// Mean squared deviation of each class's normalized prototype Gram
    /// matrix from identity. Add this to a classification loss during training
    /// to discourage all prototypes in a class matching the same feature.
    pub fn orthogonality_loss(&self) -> Tensor<1> {
        let [classes, prototypes] = self.scale.dims();
        let channels = self.weight.dims()[0];
        let vectors = Self::normalize(self.weight.val(), 0)
            .reshape([channels, classes, prototypes])
            .swap_dims(0, 1);
        let identity =
            Tensor::<2>::eye(prototypes, &vectors.device()).reshape([1, prototypes, prototypes]);
        let gram = vectors.clone().swap_dims(1, 2).matmul(vectors);
        (gram - identity).square().mean()
    }

    /// Fold the learned directions and mixture scales into a validation or
    /// inference copy. Call once after converting a training model to
    /// [`Module::valid`]. Imported inference weights are already folded.
    pub fn prepare_for_inference(&mut self) {
        self.weight = self.weight.clone().map(|w| Self::normalize(w, 0));
        self.scale = self.scale.clone().map(|s| s.clamp_min(0.0));
    }

    /// Match normalized spatial features independently against all prototype
    /// vectors, then pool and combine the strongest matches for each class.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        let [batch, channels, freq, time] = x.dims();
        let [classes, prototypes] = self.scale.dims();
        let features = x
            .permute([0, 2, 3, 1])
            .reshape([batch * freq * time, channels]);
        let (weight, scale) = if features.device().is_autodiff() {
            (
                Self::normalize(self.weight.val(), 0),
                self.scale.val().clamp_min(0.0),
            )
        } else {
            (self.weight.val(), self.scale.val())
        };
        let scores = Self::normalize(features, 1)
            .cast(weight.dtype())
            .matmul(weight)
            .reshape([batch, freq * time, classes * prototypes]);
        let peaks = cpu::spatial_max(&scores)
            .unwrap_or_else(|| scores.max_dim(1))
            .cast(DType::F32)
            .reshape([batch, classes, prototypes]);
        let logits = (peaks * scale.reshape([1, classes, prototypes]))
            .sum_dim(2)
            .reshape([batch, classes]);
        logits + self.bias.val().reshape([1, classes])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "training")]
    #[test]
    fn folded_stem_keeps_its_transform_and_trains_weights_and_affine() -> crate::Result<()> {
        use crate::{ModelId, ModelSpec, ModelTask};
        let d = Device::flex().autodiff();
        let mut spec = ModelSpec::new(ModelId::EfficientNetB0, ModelTask::Embeddings, vec![]);
        spec.folded_batch_norm = true;
        let model = spec.init(&d)?;
        let crate::models::Encoder::efficientnet(encoder) = model.encoder else {
            panic!("expected EfficientNet");
        };
        let mut stem = encoder.stem;
        stem.conv.weight = Param::from_tensor(Tensor::ones(stem.conv.weight.dims(), &d));
        let input = Tensor::ones([2, 1, 5, 5], &d);
        let reference = stem.valid().forward(input.clone().without_autodiff());
        let output = stem.forward(input);
        let delta = output.clone().without_autodiff() - reference;
        assert!(delta.abs().max().into_scalar::<f32>() < 1e-5);
        let gradients = output.sum().backward();
        for grad in [
            stem.conv.weight.val().grad(&gradients).unwrap().abs().sum(),
            stem.bn.gamma.val().grad(&gradients).unwrap().abs().sum(),
            stem.bn.beta.val().grad(&gradients).unwrap().abs().sum(),
        ] {
            assert!(grad.into_scalar::<f32>() > 0.);
        }
        assert_eq!(
            stem.bn
                .running_mean
                .value_sync()
                .abs()
                .sum()
                .into_scalar::<f32>(),
            0.
        );
        Ok(())
    }

    #[test]
    fn prototypes_can_peak_at_different_locations() {
        let d = Device::flex();
        let head = PrototypeHead {
            weight: Param::from_data([[1., 0., -1., 0.], [0., 1., 0., -1.]], &d),
            scale: Param::from_data([[2., 3.], [4., 5.]], &d),
            bias: Param::from_data([-1., 0.5], &d),
        };
        let x = Tensor::from_data([[[[1., 0.]], [[0., 1.]]]], &d);
        let logits = head.forward(x).into_data().try_to_vec::<f32>().unwrap();
        assert!((logits[0] - (5.0 / 1.00001 - 1.0)).abs() < 1e-6);
        assert_eq!(logits[1], 0.5);
        assert!(head.orthogonality_loss().into_scalar::<f32>() < 1e-8);
    }

    #[cfg(feature = "training")]
    #[test]
    fn prototype_training_handles_silence_and_folds_into_inference() {
        let d = Device::flex().autodiff();
        let mut head = PrototypeHead::new(2, 1, 2, &d);
        head.weight = Param::from_data([[4., 1.], [0., 2.]], &d);
        head.scale = Param::from_data([[3., -2.]], &d);
        let data = [[[[1., 0., 0.]], [[1., 2., 0.]]]];
        let x = Tensor::from_data(data, &d).require_grad();
        let logits = head.forward(x.clone());
        let loss = logits.clone().sum() + head.orthogonality_loss();
        let grads = loss.backward();
        for grad in [
            x.grad(&grads).unwrap().into_data(),
            head.weight.val().grad(&grads).unwrap().into_data(),
            head.scale.val().grad(&grads).unwrap().into_data(),
        ] {
            assert!(
                grad.try_to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
        let mut copy = head.valid();
        copy.prepare_for_inference();
        let y = copy.forward(Tensor::from_data(data, &Device::flex()));
        assert!((logits.into_scalar::<f32>() - y.into_scalar::<f32>()).abs() < 1e-6);
    }

    #[test]
    #[ignore = "builds both full encoders at the 5 second reference size"]
    fn full_size_spatial_embeddings() {
        let d = Device::flex();
        for (variant, layers) in [(Variant::B0, 16), (Variant::B3, 26)] {
            let encoder = EfficientNet::new(variant, &d);
            assert_eq!(encoder.blocks.len(), layers);
            let y = encoder.forward(Tensor::zeros([1, 1, 128, 500], &d));
            assert_eq!(y.dims(), [1, variant.channels(), 4, 16]);
            assert!(y.mean().into_scalar::<f32>().is_finite());
        }
    }

    #[cfg(feature = "training")]
    #[test]
    #[ignore = "backpropagates through a full encoder"]
    fn efficientnet_backward() {
        let d = Device::flex().autodiff();
        let encoder = EfficientNet::new(Variant::B3, &d);
        let x = Tensor::random([2, 1, 34, 35], burn::tensor::Distribution::Default, &d);
        let loss = encoder.forward(x).square().mean();
        let grads = loss.backward();
        let values = encoder
            .stem
            .conv
            .weight
            .val()
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
        assert!(values.iter().any(|&v| v != 0.0));
    }
}
