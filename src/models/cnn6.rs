//! CNN6 encoder from the [PANNs](https://arxiv.org/abs/1912.10211) audio tagging family.
//!
//! The converter transposes the time/frequency axes of the reference kernels
//! so all Waylon encoders share an ascending frequency × time input.

use super::compact::{ConvBn, halve};
use burn::{
    module::Module,
    nn::{BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Linear, LinearConfig},
    tensor::{Device, Tensor, activation::relu},
};

pub(super) const CHANNELS: usize = 512;
pub(super) const BLOCKS: [(usize, usize); 4] = [(1, 64), (64, 128), (128, 256), (256, CHANNELS)];

#[derive(Module, Debug)]
pub struct Cnn6 {
    mel_norm: BatchNorm,
    blocks: Vec<ConvBn>,
    dense: Linear,
    dropout: Vec<Dropout>,
    final_dropout: Dropout,
}

impl Cnn6 {
    #[cfg(feature = "training")]
    pub(super) fn freeze_first(&mut self, count: usize) {
        super::tuning::freeze(&mut self.mel_norm);
        super::tuning::freeze_first(&mut self.blocks, count);
        super::tuning::freeze_first(&mut self.dropout, count);
    }

    pub fn new(bins: usize, device: &Device) -> Self {
        let blocks = BLOCKS
            .into_iter()
            .map(|(input, output)| ConvBn::new(input, output, 5, 1, device))
            .collect();
        Self {
            mel_norm: BatchNormConfig::new(bins).init(device),
            blocks,
            dense: LinearConfig::new(CHANNELS, CHANNELS).init(device),
            dropout: (0..BLOCKS.len())
                .map(|_| DropoutConfig::new(0.2).init())
                .collect(),
            final_dropout: DropoutConfig::new(0.5).init(),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut x = super::batch_norm(&self.mel_norm, x.swap_dims(1, 2)).swap_dims(1, 2);
        for (block, dropout) in self.blocks.iter().zip(&self.dropout) {
            x = dropout.forward(halve(block.forward(x)));
        }
        x
    }

    pub fn pool(&self, x: Tensor<4>) -> Tensor<2> {
        let x: Tensor<3> = x.mean_dim(2).squeeze_dim(2);
        let stats = (x.clone().max_dim(2) + x.mean_dim(2)).squeeze_dim(2);
        relu(self.dense.forward(self.final_dropout.forward(stats)))
    }
}
