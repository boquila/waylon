//! [Frame-wise MobileNet V3](https://arxiv.org/abs/2503.11373).
//!
//! The [reference encoder](https://github.com/theMoro/EfficientSED/tree/e3449bfd1f4922b81d82410ed842653f462bfca8/models/efficient_cnns/fmn)
//! reduces 128 mel bins to one, keeping a 40 ms prediction grid. Its basic
//! checkpoints use a linear classifier at each frame without a sequence model.

use super::efficientnet::ConvNorm;
use crate::ModelId;
use burn::{
    module::Module,
    nn::{BatchNormConfig, Initializer, Linear, PaddingConfig2d, conv::Conv2dConfig},
    tensor::{
        Device, Tensor,
        activation::{hard_swish, relu, sigmoid},
    },
};

// Output channels and expansion widths for each stage at width 1.0.
const PLAN: [(usize, &[usize]); 6] = [
    (16, &[16]),
    (24, &[64, 72]),
    (40, &[72, 120, 120]),
    (80, &[240, 200, 184, 184]),
    (112, &[480, 672]),
    (160, &[672, 960, 960]),
];

#[cfg(feature = "training")]
pub(super) const STAGES: usize = PLAN.len();

/// Width of a single frame and of the mean-pooled embedding.
pub fn channels(id: ModelId) -> usize {
    match id {
        ModelId::Fmn04 => 384,
        ModelId::Fmn10 => 960,
        _ => unreachable!("expected a frame-wise MobileNet"),
    }
}

// Round to multiples of eight without reducing width by more than 10%.
fn align(width: f64) -> usize {
    let n = ((width + 4.0) as usize / 8).max(1) * 8;
    if (n as f64) < 0.9 * width { n + 8 } else { n }
}

fn conv(
    input: usize,
    output: usize,
    kernel: usize,
    stride: [usize; 2],
    groups: usize,
    device: &Device,
) -> ConvNorm {
    let pad = kernel / 2;
    let padding = if pad == 0 {
        PaddingConfig2d::Valid
    } else {
        // PyTorch's strided convolutions always pad both sides equally.
        PaddingConfig2d::Explicit(pad, pad, pad, pad)
    };
    let config = Conv2dConfig::new([input, output], [kernel; 2])
        .with_groups(groups)
        .with_stride(stride)
        .with_padding(padding)
        // The reference fan-out includes all groups, even for depthwise kernels.
        .with_initializer(Initializer::Normal {
            mean: 0.0,
            std: (2.0 / (output * kernel * kernel) as f64).sqrt(),
        });
    let bn = BatchNormConfig::new(output)
        .with_epsilon(0.001)
        .with_momentum(0.01);
    ConvNorm::with_bn(config, bn, device)
}

#[derive(Module, Debug)]
struct Excitation {
    reduce: Linear,
    excite: Linear,
}

impl Excitation {
    fn new(width: usize, device: &Device) -> Self {
        let hidden = align((width / 4) as f64);
        let linear = |i, o| Linear {
            weight: Initializer::Normal {
                mean: 0.0,
                std: 0.01,
            }
            .init([i, o], device),
            bias: Some(Initializer::Zeros.init([o], device)),
        };
        Self {
            reduce: linear(width, hidden),
            excite: linear(hidden, width),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [batch, channels, bins, frames] = x.dims();
        let pooled = x
            .clone()
            .reshape([batch, channels, bins * frames])
            .mean_dim(2)
            .reshape([batch, channels]);
        let hidden = relu(self.reduce.forward(pooled));
        let gate = sigmoid(self.excite.forward(hidden));
        x * gate.reshape([batch, channels, 1, 1])
    }
}

#[derive(Module, Debug)]
struct Block {
    expand: Option<ConvNorm>,
    depthwise: ConvNorm,
    se: Option<Excitation>,
    project: ConvNorm,
    residual: bool,
    swish: bool,
}

super::fold::layers!(Block => expand, depthwise, project);
super::fold::layers!(FrameMobileNet => stem, blocks, top);

impl Block {
    fn new(i: usize, input: usize, width: usize, output: usize, device: &Device) -> Self {
        let kernel = if matches!(i, 3..=5 | 12..=14) { 5 } else { 3 };
        let stride = match i {
            1 => [2, 2],
            2 | 5 | 7 | 10 | 14 => [2, 1],
            _ => [1, 1],
        };
        Self {
            expand: (input != width).then(|| conv(input, width, 1, [1, 1], 1, device)),
            depthwise: conv(width, width, kernel, stride, width, device),
            se: matches!(i, 3..=5 | 10..=14).then(|| Excitation::new(width, device)),
            project: conv(width, output, 1, [1, 1], 1, device),
            residual: stride == [1, 1] && input == output,
            swish: i >= 6,
        }
    }

    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let activate = |x| if self.swish { hard_swish(x) } else { relu(x) };
        let mut x = input.clone();
        if let Some(expand) = &self.expand {
            x = activate(expand.forward(x));
        }
        x = activate(self.depthwise.forward(x));
        if let Some(se) = &self.se {
            x = se.forward(x);
        }
        let x = self.project.forward(x);
        if self.residual { x + input } else { x }
    }
}

/// Single-channel encoder with frequency-first downsampling.
#[derive(Module, Debug)]
pub struct FrameMobileNet {
    stem: ConvNorm,
    blocks: Vec<Block>,
    top: ConvNorm,
}

impl FrameMobileNet {
    #[cfg(feature = "training")]
    pub(super) fn freeze_first(&mut self, count: usize) {
        let blocks = PLAN[..count].iter().map(|(_, widths)| widths.len()).sum();
        super::tuning::freeze(&mut self.stem);
        super::tuning::freeze_first(&mut self.blocks, blocks);
    }

    /// Build the 0.4× or 1.0× width variant.
    pub fn new(id: ModelId, device: &Device) -> Self {
        let scale = channels(id) as f64 / 960.0;
        let width = |base: usize| align(base as f64 * scale);
        let mut input = width(16);
        let stem = conv(1, input, 3, [2, 2], 1, device);
        let mut blocks = Vec::with_capacity(15);
        for (out, expansions) in PLAN {
            let output = width(out);
            for &expand in expansions {
                blocks.push(Block::new(
                    blocks.len(),
                    input,
                    width(expand),
                    output,
                    device,
                ));
                input = output;
            }
        }
        let top = conv(input, channels(id), 1, [1, 1], 1, device);
        Self { stem, blocks, top }
    }

    /// Map `[batch, 1, 128, 1000]` log-mel inputs to `[batch, channels, 1, 250]`.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = hard_swish(self.stem.forward(x));
        let x = self.blocks.iter().fold(x, |x, block| block.forward(x));
        hard_swish(self.top.forward(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::fold::Fold;

    #[test]
    fn width_rounding_changes_the_fourth_skip_connection() {
        let device = Device::flex();
        for (id, channels, skip) in [(ModelId::Fmn04, 384, true), (ModelId::Fmn10, 960, false)] {
            let mut net = FrameMobileNet::new(id, &device);
            assert_eq!(net.blocks[3].residual, skip);
            assert_eq!(
                net.blocks[11].se.as_ref().unwrap().reduce.weight.dims()[1],
                if skip { 72 } else { 168 }
            );
            net.fold();
            let x = Tensor::zeros([1, 1, 128, 20], &device);
            assert_eq!(net.forward(x).dims(), [1, channels, 1, 5]);
        }
    }
}
