//! Two-resolution EfficientNet from the [v2.4 graph](https://zenodo.org/records/15050749).
//!
//! A 3 s clip at 48 kHz gives two 96 × 511 spectrograms. The frontend stacks
//! low then high in ascending frequency. The encoder reads each in reverse.

use super::efficientnet::{ConvNorm, stochastic_depth};
use burn::{
    module::{Module, Param},
    nn::{
        BatchNorm, BatchNormConfig, Dropout, DropoutConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
        pool::{AvgPool2dConfig, MaxPool2dConfig},
    },
    tensor::{
        Device, Tensor,
        activation::{relu, sigmoid, silu},
    },
};

/// Width of a patch and of the mean-pooled embedding.
pub const CHANNELS: usize = 1024;
pub(super) const STAGES: [(usize, usize, usize, usize); 4] = [
    (36, 72, 3, 0),
    (72, 288, 4, 18),
    (108, 864, 5, 27),
    (192, 1536, 4, 48),
];

super::fold::layers!(Block => expand, depthwise);
super::fold::layers!(EfficientNetDual => stem, blocks, top);

fn norm(width: usize, momentum: f64) -> BatchNormConfig {
    // Burn weights the current batch, Keras weights the previous estimate.
    BatchNormConfig::new(width)
        .with_epsilon(0.001)
        .with_momentum(momentum)
}

#[derive(Module, Debug)]
struct Excitation {
    reduce: Conv2d,
    excite: Conv2d,
}

#[derive(Module, Debug)]
struct Block {
    expand: ConvNorm,
    depthwise: ConvNorm,
    se: Option<Excitation>,
    project: Conv2d,
    residual: bool,
    drop_path: Dropout,
}

impl Block {
    fn new(input: usize, output: usize, width: usize, squeeze: usize, device: &Device) -> Self {
        let residual = input == output;
        let stride = if residual { 1 } else { 2 };
        let pointwise = |i, o| Conv2dConfig::new([i, o], [1, 1]).with_bias(false);
        let normalized = |config| ConvNorm::with_bn(config, norm(width, 0.001), device);
        Self {
            expand: normalized(pointwise(input, width)),
            // Strided blocks keep the leading row and column of padding.
            depthwise: normalized(
                Conv2dConfig::new([width, width], [3, 3])
                    .with_groups(width)
                    .with_stride([stride; 2])
                    .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
            ),
            se: (squeeze > 0).then(|| Excitation {
                reduce: pointwise(width, squeeze).init(device),
                excite: pointwise(squeeze, width).init(device),
            }),
            project: pointwise(width, output).init(device),
            residual,
            drop_path: DropoutConfig::new(0.1).init(),
        }
    }

    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = silu(self.expand.forward(input.clone()));
        let mut x = silu(self.depthwise.forward(x));
        if let Some(se) = &self.se {
            let pooled = x.clone().mean_dims(&[2, 3]);
            let hidden = silu(se.reduce.forward(pooled));
            x = x * sigmoid(se.excite.forward(hidden));
        }
        let x = self.project.forward(x);
        if self.residual {
            stochastic_depth(x, &self.drop_path) + input
        } else {
            x
        }
    }
}

/// Four stages with linear projections and optional squeeze-and-excitation.
#[derive(Module, Debug)]
pub struct EfficientNetDual {
    magnitude_scaling: Param<Tensor<1>>,
    input_norm: BatchNorm,
    stem: ConvNorm,
    pool_mix: Conv2d,
    blocks: Vec<Block>,
    post_norm: BatchNorm,
    top: ConvNorm,
    dropout: Dropout,
}

impl EfficientNetDual {
    #[cfg(feature = "training")]
    pub(super) fn freeze_first(&mut self, count: usize) {
        let blocks = STAGES[..count].iter().map(|stage| stage.2).sum();
        super::tuning::freeze(&mut self.magnitude_scaling);
        super::tuning::freeze(&mut self.input_norm);
        super::tuning::freeze(&mut self.stem);
        super::tuning::freeze(&mut self.pool_mix);
        super::tuning::freeze_first(&mut self.blocks, blocks);
    }

    /// Build a trainable encoder on the given Burn device.
    pub fn new(device: &Device) -> Self {
        let mut blocks = Vec::with_capacity(16);
        let mut input = 24;
        for (output, width, repeats, squeeze) in STAGES {
            for _ in 0..repeats {
                blocks.push(Block::new(input, output, width, squeeze, device));
                input = output;
            }
        }
        Self {
            magnitude_scaling: Param::from_data([1.23_f32; 2], device),
            input_norm: norm(2, 0.01).init(device),
            stem: ConvNorm::with_bn(
                Conv2dConfig::new([2, 24], [4, 8])
                    .with_stride([2; 2])
                    .with_padding(PaddingConfig2d::Same),
                norm(24, 0.01),
                device,
            ),
            pool_mix: Conv2dConfig::new([48, 24], [1, 1]).init(device),
            blocks,
            post_norm: norm(input, 0.01).init(device),
            top: ConvNorm::with_bn(
                Conv2dConfig::new([input, CHANNELS], [3, 3]),
                norm(CHANNELS, 0.01),
                device,
            ),
            dropout: DropoutConfig::new(0.25).init(),
        }
    }

    /// Convert a [batch, 1, 192, 511] feature grid to [batch, 1024, 1, 6].
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [batch, channels, rows, frames] = x.dims();
        assert_eq!([channels, rows, frames], [1, 192, 511]);
        let x = compress(
            x.reshape([batch, 2, 96, frames]),
            self.magnitude_scaling.val(),
        )
        .flip([2]);
        let x = relu(self.stem.forward(super::batch_norm(&self.input_norm, x)));
        let maximum = MaxPool2dConfig::new([1, 2]).init().forward(x.clone());
        let average = AvgPool2dConfig::new([1, 2]).init().forward(x);
        let mut x = self
            .pool_mix
            .forward(Tensor::cat(vec![maximum, average], 1));
        for block in &self.blocks {
            x = block.forward(x);
        }
        relu(
            self.top
                .forward(relu(super::batch_norm(&self.post_norm, x))),
        )
    }

    /// Mean-pool spatial patches with dropout during training.
    pub fn pool(&self, spatial: Tensor<4>) -> Tensor<2> {
        self.dropout
            .forward(spatial.mean_dims(&[2, 3]).flatten(1, 3))
    }
}

// Each mel projection has its own learned power in (0, 1). Masking silent
// bins on both sides of Pow avoids log(0) in the derivative w.r.t. power.
fn compress(x: Tensor<4>, scales: Tensor<1>) -> Tensor<4> {
    let power = sigmoid(-scales).reshape([1, 2, 1, 1]);
    let silent = x.clone().lower_equal_elem(0.);
    x.mask_fill(silent.clone(), 1.)
        .powf(power)
        .mask_fill(silent, 0.)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "training")]
    fn both_band_powers_have_finite_gradients_including_silence() {
        let device = Device::flex().autodiff();
        let x = Tensor::from_data([[[[0., 4.]], [[0., 0.25]]]], &device);
        let scales = Tensor::zeros([2], &device).require_grad();
        let y = compress(x, scales.clone());
        assert_eq!(
            y.clone().into_data().try_to_vec::<f32>().unwrap(),
            vec![0., 2., 0., 0.5]
        );
        let gradients = y.sum().backward();
        let ds = scales
            .grad(&gradients)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!((ds[0] + std::f32::consts::LN_2).abs() < 1e-6);
        assert!((ds[1] - std::f32::consts::LN_2 / 4.).abs() < 1e-6);
    }

    #[test]
    #[ignore = "builds the full dual-band encoder"]
    fn full_size_spatial_embeddings() {
        let device = Device::flex();
        let encoder = EfficientNetDual::new(&device);
        let grid = encoder.forward(Tensor::zeros([1, 1, 192, 511], &device));
        assert_eq!(grid.dims(), [1, CHANNELS, 1, 6]);
        let pooled = encoder.pool(grid);
        assert_eq!(pooled.dims(), [1, CHANNELS]);
        assert!(pooled.mean().into_scalar::<f32>().is_finite());
    }

    #[cfg(feature = "training")]
    #[test]
    fn strided_block_gradients() {
        let device = Device::flex().autodiff();
        let block = Block::new(3, 4, 8, 2, &device);
        let x = Tensor::random([2, 3, 8, 9], burn::tensor::Distribution::Default, &device)
            .require_grad();
        let y = block.forward(x.clone());
        assert_eq!(y.dims(), [2, 4, 4, 5]);
        let grads = y.square().mean().backward();
        let values = x
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
        assert!(values.iter().any(|&v| v != 0.0));
    }
}
