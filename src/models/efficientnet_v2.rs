//! Audio EfficientNetV2-S with three complementary pooling heads.
//!
//! The public feature grid has ascending frequencies. Internally the encoder
//! uses the image orientation and three affine channels of the source model.
//! [Reference layout](https://github.com/birdnet-team/birdnet-V3.0-dev/blob/main/docs/model.md)

use super::efficientnet::{ConvNorm, MbConv};
use burn::{
    module::{Module, Param},
    nn::{
        Dropout, DropoutConfig, Initializer, Linear, LinearConfig, PaddingConfig1d,
        PaddingConfig2d,
        conv::Conv2dConfig,
        pool::{AvgPool1d, AvgPool1dConfig, MaxPool1d, MaxPool1dConfig},
    },
    tensor::{
        DType, Device, Tensor,
        activation::{relu, silu, softmax},
    },
};

/// Spatial depth and dimension of the global embedding.
pub const CHANNELS: usize = 1280;
pub(super) const HIDDEN: usize = 1024;
const MIN_RATIO: f32 = 1. / 16384.;
pub(super) const FUSED: [(usize, usize, usize); 3] = [(24, 2, 1), (48, 4, 4), (64, 4, 4)];
pub(super) const STAGES: [(usize, usize, usize, usize); 3] =
    [(128, 6, 4, 2), (160, 9, 6, 1), (256, 15, 6, 2)];

super::fold::layers!(FusedBlock => spatial, project);
super::fold::layers!(EfficientNetV2 => stem, fused, blocks, top);

fn conv3(input: usize, output: usize, stride: usize, device: &Device) -> ConvNorm {
    let cfg = Conv2dConfig::new([input, output], [3, 3])
        .with_stride([stride; 2])
        .with_padding(PaddingConfig2d::Same);
    ConvNorm::new(cfg, device)
}

/// The first three stages fuse expansion and spatial filtering. In the
/// first stage the 3 × 3 convolution alone forms the residual branch.
#[derive(Module, Debug)]
struct FusedBlock {
    spatial: ConvNorm,
    project: Option<ConvNorm>,
    residual: bool,
}

impl FusedBlock {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut y = silu(self.spatial.forward(x.clone()));
        if let Some(project) = &self.project {
            y = project.forward(y);
        }
        if self.residual { y + x } else { y }
    }
}

/// Generalized mean pooling with a learned exponent. Normalizing by the
/// maximum keeps the exponentiation well conditioned on quiet inputs.
#[derive(Module, Debug)]
struct GeM {
    power: Param<Tensor<1>>,
}

impl GeM {
    fn new(device: &Device) -> Self {
        Self {
            power: Initializer::Constant { value: 3. }.init([1], device),
        }
    }

    fn forward(&self, x: Tensor<4>, axes: &[usize]) -> Tensor<4> {
        let (limit, peak) = if axes.len() == 2 {
            (7.4, 3.5)
        } else {
            (5., 10.)
        };
        let p = self.power.val().clamp(1., limit).reshape([1, 1, 1, 1]);
        let x = x.clamp(1e-6, peak);
        let mut maximum = x.clone();
        for &axis in axes {
            maximum = maximum.max_dim(axis);
        }
        let maximum = maximum.clamp_min(MIN_RATIO);
        let ratio = (x / maximum.clone()).clamp(MIN_RATIO, 1.);
        let mean = (ratio.log() * p.clone()).exp().mean_dims(axes);
        maximum * (mean.log() / p).exp()
    }
}

/// Six-stage EfficientNetV2-S with a trainable global GeM embedding pool.
#[derive(Module, Debug)]
pub struct EfficientNetV2 {
    stem: ConvNorm,
    fused: Vec<FusedBlock>,
    blocks: Vec<MbConv>,
    top: ConvNorm,
    pool: GeM,
}

impl EfficientNetV2 {
    #[cfg(feature = "training")]
    pub(super) fn freeze_first(&mut self, count: usize) {
        let fused = FUSED.iter().take(count).map(|stage| stage.1).sum();
        let blocks = STAGES
            .iter()
            .take(count.saturating_sub(FUSED.len()))
            .map(|stage| stage.1)
            .sum();
        super::tuning::freeze(&mut self.stem);
        super::tuning::freeze_first(&mut self.fused, fused);
        super::tuning::freeze_first(&mut self.blocks, blocks);
    }

    /// Create a new encoder. All stride-two convolutions use SAME_UPPER.
    pub fn new(device: &Device) -> Self {
        let stem = conv3(3, 24, 2, device);
        let mut input = 24;
        let mut fused = Vec::with_capacity(10);
        for (output, repeats, factor) in FUSED {
            for block in 0..repeats {
                let stride = if block == 0 && factor > 1 { 2 } else { 1 };
                let expanded = factor * input;
                fused.push(FusedBlock {
                    spatial: conv3(input, expanded, stride, device),
                    project: (factor > 1).then(|| ConvNorm::pointwise(expanded, output, device)),
                    residual: stride == 1 && input == output,
                });
                input = output;
            }
        }
        let mut blocks = Vec::with_capacity(30);
        for (output, repeats, factor, first_stride) in STAGES {
            for block in 0..repeats {
                let stride = if block == 0 { first_stride } else { 1 };
                blocks.push(MbConv::new(
                    input,
                    output,
                    input * factor,
                    3,
                    stride,
                    0.,
                    device,
                ));
                input = output;
            }
        }
        Self {
            stem,
            fused,
            blocks,
            top: ConvNorm::pointwise(input, CHANNELS, device),
            pool: GeM::new(device),
        }
    }

    /// Encode a batch of normalized single-channel spectrogram images.
    /// The default 224 × 281 input produces 1280 × 7 × 9 features.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = x.flip([2]);
        let x = Tensor::cat(
            vec![
                (x.clone() - 0.5) / 0.5,
                (x.clone() - 0.4) / 0.3,
                (x - 0.3) / 0.1,
            ],
            1,
        );
        let mut x = silu(self.stem.forward(x));
        for block in &self.fused {
            x = block.forward(x);
        }
        for block in &self.blocks {
            x = block.forward(x);
        }
        silu(self.top.forward(x)).flip([2])
    }

    /// Pool the spatial grid into the same representation used by the global classifier.
    pub fn pool(&self, spatial: Tensor<4>) -> Tensor<2> {
        self.pool.forward(spatial, &[2, 3]).flatten(1, 3)
    }
}

/// Pool away one axis and attend independently for each class on the other.
#[derive(Module, Debug)]
struct AxisHead {
    pool: GeM,
    maximum: MaxPool1d,
    average: AvgPool1d,
    dropout: Dropout,
    projection: Linear,
    attention: Linear,
    classifier: Linear,
}

impl AxisHead {
    fn new(channels: usize, hidden: usize, classes: usize, device: &Device) -> Self {
        Self {
            pool: GeM::new(device),
            maximum: MaxPool1dConfig::new(3)
                .with_stride(1)
                .with_padding(PaddingConfig1d::Same)
                .init(),
            average: AvgPool1dConfig::new(3)
                .with_stride(1)
                .with_padding(PaddingConfig1d::Same)
                .with_count_include_pad(true)
                .init(),
            dropout: DropoutConfig::new(0.4).init(),
            projection: LinearConfig::new(channels, hidden).init(device),
            attention: LinearConfig::new(hidden, classes).init(device),
            classifier: LinearConfig::new(hidden, classes).init(device),
        }
    }

    fn forward(&self, spatial: Tensor<4>, axis: usize) -> Tensor<2> {
        let pooled = self.pool.forward(spatial, &[axis]).flatten(2, 3);
        let context = self.maximum.forward(pooled.clone()) + self.average.forward(pooled);
        let x = self.dropout.forward(context).swap_dims(1, 2);
        let x = x.cast(self.projection.weight.lazy_dtype());
        let x = self.dropout.forward(relu(self.projection.forward(x)));
        let weights = softmax(
            self.attention
                .forward(x.clone())
                .cast(DType::F32)
                .clamp(-10., 10.),
            1,
        );
        (weights * self.classifier.forward(x).cast(DType::F32))
            .sum_dim(1)
            .squeeze_dim(1)
    }
}

/// A global classifier and two class-specific attention classifiers.
#[derive(Module, Debug)]
pub struct MultiHead {
    global: Linear,
    dropouts: Vec<Dropout>,
    time_pool: AxisHead,
    frequency_pool: AxisHead,
}

impl MultiHead {
    #[cfg(feature = "gpu")]
    pub(super) fn prepare_fp16(&mut self) {
        use super::mixed::half;
        half(&mut self.global);
        for layer in [&mut self.time_pool, &mut self.frequency_pool] {
            half(&mut layer.projection);
            half(&mut layer.attention);
            half(&mut layer.classifier);
        }
    }

    /// Create three classifiers with the same label order.
    pub fn new(classes: usize, device: &Device) -> Self {
        Self::with_widths(CHANNELS, HIDDEN, classes, device)
    }

    fn with_widths(channels: usize, hidden: usize, classes: usize, device: &Device) -> Self {
        Self {
            global: LinearConfig::new(channels, classes).init(device),
            dropouts: [0.1, 0.2, 0.3, 0.4, 0.5]
                .map(|p| DropoutConfig::new(p).init())
                .into(),
            time_pool: AxisHead::new(channels, hidden, classes, device),
            frequency_pool: AxisHead::new(channels, hidden, classes, device),
        }
    }

    /// Raw logits in global, time-pooled and frequency-pooled order.
    pub fn branches(&self, spatial: Tensor<4>, embedding: Tensor<2>) -> [Tensor<2>; 3] {
        // The global linear layer is shared across all dropout samples, so
        // averaging its inputs costs just one large matrix multiplication.
        let x = if embedding.device().is_autodiff() && self.dropouts[0].training.is_enabled() {
            let mut sum = embedding.zeros_like();
            for dropout in &self.dropouts {
                sum = sum + dropout.forward(embedding.clone());
            }
            sum / self.dropouts.len() as f32
        } else {
            embedding
        };
        [
            self.global
                .forward(x.cast(self.global.weight.lazy_dtype()))
                .cast(DType::F32),
            self.time_pool.forward(spatial.clone(), 3),
            self.frequency_pool.forward(spatial, 2),
        ]
    }

    /// Combine logits before applying the task activation.
    pub fn combine([global, time, frequency]: [Tensor<2>; 3]) -> Tensor<2> {
        global * 0.40 + time * 0.35 + frequency * 0.25
    }

    /// Score a feature grid and the corresponding global embedding.
    pub fn forward(&self, spatial: Tensor<4>, embedding: Tensor<2>) -> Tensor<2> {
        Self::combine(self.branches(spatial, embedding))
    }

    #[cfg(feature = "training")]
    pub(crate) fn transfer_from(
        &mut self,
        source: &Self,
        ids: &[Option<usize>],
    ) -> crate::Result<()> {
        use crate::training::transfer_linear;
        transfer_linear(&mut self.global, &source.global, ids)?;
        for (dst, src) in [
            (&mut self.time_pool, &source.time_pool),
            (&mut self.frequency_pool, &source.frequency_pool),
        ] {
            dst.pool = src.pool.clone();
            dst.projection = src.projection.clone();
            transfer_linear(&mut dst.attention, &src.attention, ids)?;
            transfer_linear(&mut dst.classifier, &src.classifier, ids)?;
        }
        Ok(())
    }

    #[cfg(any(feature = "training", test))]
    pub(super) fn select_classes(&mut self, order: &[usize]) {
        super::select::linear(
            [
                &mut self.global,
                &mut self.time_pool.attention,
                &mut self.time_pool.classifier,
                &mut self.frequency_pool.attention,
                &mut self.frequency_pool.classifier,
            ],
            order,
        );
    }
}

#[cfg(all(test, feature = "gpu"))]
#[test]
#[ignore = "requires a WGPU device"]
fn wgpu_mixed_classifiers_keep_reductions_and_logits_in_fp32() -> crate::Result<()> {
    use super::{efficientnet::PrototypeHead, mixed::half};
    use burn::tensor::Distribution;
    let (device, _) = crate::try_wgpu_device()?;
    if !device.supports_dtype(DType::F16) {
        return Ok(());
    }
    let grid = Tensor::random([2, 32, 4, 5], Distribution::Default, &device);
    let pooled = grid.clone().mean_dims(&[2, 3]).flatten(1, 3);
    let mut head = MultiHead::with_widths(32, 16, 23, &device);
    let mut prototypes = PrototypeHead::new(32, 23, 4, &device);
    prototypes.prepare_for_inference();
    let order = [22, 4, 0];
    let ids = Tensor::from_data([22, 4, 0], &device);
    let a = head
        .forward(grid.clone(), pooled.clone())
        .select(1, ids.clone());
    let b = prototypes.forward(grid.clone()).select(1, ids);
    head.select_classes(&order);
    prototypes.select_classes(&order);
    head.prepare_fp16();
    half(&mut prototypes.weight);
    for (reference, actual) in [
        (a, head.forward(grid.clone(), pooled)),
        (b, prototypes.forward(grid)),
    ] {
        assert_eq!(actual.dtype(), DType::F32);
        let error = (reference - actual).abs().max().into_scalar::<f32>();
        assert!(error < 0.02, "{error}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generalized_means_bound_activations_and_exponents() {
        let d = Device::flex();
        let mut pool = GeM::new(&d);
        pool.power = Param::from_data([0.1], &d);
        let x = Tensor::from_data([[[[1., 2., 3., 20.]]]], &d);
        let global = pool.forward(x.clone(), &[2, 3]).into_scalar::<f32>();
        let axis = pool.forward(x, &[3]).into_scalar::<f32>();
        assert!((global - 2.375).abs() < 1e-6);
        assert!((axis - 4.).abs() < 1e-6);
        pool.power = Param::from_data([10.], &d);
        let silence = pool.forward(Tensor::zeros([1, 1, 2, 3], &d), &[2, 3]);
        assert!((silence.into_scalar::<f32>() - 1e-6).abs() < 1e-10);
    }

    #[test]
    fn attention_respects_axes_clipping_and_padded_averages() {
        let d = Device::flex();
        let mut head = AxisHead::new(1, 1, 1, &d);
        head.pool.power = Param::from_data([1.], &d);
        let linear = |weight: f32| Linear {
            weight: Param::from_data([[weight]], &d),
            bias: None,
        };
        head.projection = linear(1.);
        head.attention = linear(100.); // All positive positions saturate, giving equal weights.
        head.classifier = linear(1.);
        let x = Tensor::from_data([[[[1., 2., 3.], [2., 4., 6.]]]], &d);
        // Removing time leaves [2, 4], whose three-wide max + mean is [6, 6].
        assert!((head.forward(x.clone(), 3).into_scalar::<f32>() - 6.).abs() < 1e-5);
        // Removing frequency leaves [1.5, 3, 4.5], then [4.5, 7.5, 7].
        assert!((head.forward(x, 2).into_scalar::<f32>() - 19. / 3.).abs() < 1e-5);
    }

    #[test]
    fn mix_logits_in_pooling_order() {
        let d = Device::flex();
        let logits = MultiHead::combine([
            Tensor::from_data([[1., 0., 0.]], &d),
            Tensor::from_data([[0., 1., 0.]], &d),
            Tensor::from_data([[0., 0., 1.]], &d),
        ]);
        assert_eq!(
            logits.into_data().try_to_vec::<f32>().unwrap(),
            [0.4, 0.35, 0.25]
        );
    }

    #[cfg(feature = "training")]
    #[test]
    fn transfer_and_teacher_selection_preserve_all_three_branches() -> crate::Result<()> {
        let d = Device::flex();
        let source = MultiHead::with_widths(2, 3, 3, &d);
        let mut dest = MultiHead::with_widths(2, 3, 3, &d);
        dest.transfer_from(&source, &[Some(2), None, Some(0)])?;
        dest.select_classes(&[0, 2]);
        let spatial = Tensor::from_data([[[[1., 2.], [3., 4.]], [[2., 5.], [1., 0.]]]], &d);
        let embedding = Tensor::from_data([[1., 2.]], &d);
        let expected = source.branches(spatial.clone(), embedding.clone());
        for (old, new) in expected.into_iter().zip(dest.branches(spatial, embedding)) {
            let selected = old.select(1, Tensor::from_data([2, 0], &d));
            assert!((selected - new).abs().max().into_scalar::<f32>() < 1e-5);
        }
        Ok(())
    }

    #[cfg(feature = "training")]
    #[test]
    fn learned_pooling_has_finite_gradients_on_silent_and_active_grids() {
        let d = Device::flex().autodiff();
        let pool = GeM::new(&d);
        let x = Tensor::from_data([[[[0., 0.]]], [[[0.5, 2.]]]], &d).require_grad();
        let grads = pool.forward(x.clone(), &[2, 3]).sum().backward();
        let dx = x
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(dx.iter().all(|v| v.is_finite()));
        assert!(dx[3] > 0.);
        let dp = pool.power.val().grad(&grads).unwrap().into_scalar::<f32>();
        assert!(dp.is_finite() && dp > 0.);
    }

    #[test]
    #[ignore = "builds all 40 blocks and the three heads at the full input size"]
    fn full_size_spatial_embeddings() {
        let d = Device::flex();
        let encoder = EfficientNetV2::new(&d);
        let head = MultiHead::new(3, &d);
        let spatial = encoder.forward(Tensor::zeros([1, 1, 224, 281], &d));
        assert_eq!(spatial.dims(), [1, CHANNELS, 7, 9]);
        let embedding = encoder.pool(spatial.clone());
        assert_eq!(embedding.dims(), [1, CHANNELS]);
        let logits = head.forward(spatial, embedding);
        assert_eq!(logits.dims(), [1, 3]);
        assert!(logits.mean().into_scalar::<f32>().is_finite());
    }
}
