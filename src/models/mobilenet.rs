//! Single-channel [MobileNet V1](https://arxiv.org/abs/1704.04861) for log-mel patches.
//!
//! The [reference encoder](https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/yamnet.py)
//! uses ReLU and batch normalization with a learned shift and fixed unit scale.
//! The default patch is `[N, 1, 64, 96]`. Average the final `[N, 1024, 2, 3]`
//! feature grid over frequency and time before the classifier.

use super::efficientnet::ConvNorm;
use burn::{
    module::Module,
    nn::{BatchNormConfig, PaddingConfig2d, conv::Conv2dConfig},
    tensor::{Device, Tensor, activation::relu},
};

/// Size of the mean-pooled representation.
pub const CHANNELS: usize = 1024;
pub(super) const STAGES: [(usize, usize); 5] =
    [(64, 1), (128, 2), (256, 2), (512, 6), (CHANNELS, 2)];

super::fold::layers!(MobileNetV1 => layers);

#[derive(Module, Debug)]
pub struct MobileNetV1 {
    layers: Vec<ConvNorm>,
}

impl MobileNetV1 {
    #[cfg(feature = "training")]
    pub(super) fn freeze_first(&mut self, count: usize) {
        let pairs = STAGES[..count].iter().map(|stage| stage.1).sum::<usize>();
        super::tuning::freeze_first(&mut self.layers, 1 + pairs * 2);
    }

    pub fn new(device: &Device) -> Self {
        let conv = |input, output, kernel, stride, groups| {
            let config = Conv2dConfig::new([input, output], [kernel; 2])
                .with_groups(groups)
                .with_stride([stride; 2])
                .with_padding(PaddingConfig2d::Same);
            // Keras momentum weights old statistics. Burn weights new ones.
            let norm = BatchNormConfig::new(output)
                .with_epsilon(1e-4)
                .with_momentum(0.01);
            let mut layer = ConvNorm::with_bn(config, norm, device);
            layer.bn.gamma = layer.bn.gamma.set_require_grad(false);
            layer
        };

        let mut layers = vec![conv(1, 32, 3, 2, 1)];
        let mut input = 32;
        // A depthwise 3x3 and pointwise 1x1 pair at each step. Downsample
        // only on entry into a new resolution.
        for (output, repeats) in STAGES {
            for i in 0..repeats {
                let stride = if i == 0 && output != 64 { 2 } else { 1 };
                layers.push(conv(input, input, 3, stride, input));
                layers.push(conv(input, output, 1, 1, 1));
                input = output;
            }
        }
        Self { layers }
    }

    /// Encode a batch of frequency-major patches, preserving spatial axes.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.layers
            .iter()
            .fold(x, |x, layer| relu(layer.forward(x)))
    }
}
