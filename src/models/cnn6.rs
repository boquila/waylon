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

#[derive(Module, Debug)]
pub struct Cnn6 {
    mel_norm: BatchNorm,
    blocks: Vec<ConvBn>,
    dense: Linear,
    dropout: Dropout,
    final_dropout: Dropout,
}

impl Cnn6 {
    pub fn new(bins: usize, device: &Device) -> Self {
        let blocks = [(1, 64), (64, 128), (128, 256), (256, 512)]
            .into_iter()
            .map(|(input, output)| ConvBn::new(input, output, 5, 1, device))
            .collect();
        Self {
            mel_norm: BatchNormConfig::new(bins).init(device),
            blocks,
            dense: LinearConfig::new(512, 512).init(device),
            dropout: DropoutConfig::new(0.2).init(),
            final_dropout: DropoutConfig::new(0.5).init(),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut x = self.mel_norm.forward(x.swap_dims(1, 2)).swap_dims(1, 2);
        for block in &self.blocks {
            x = self.dropout.forward(halve(block.forward(x)));
        }
        x
    }

    pub fn pool(&self, x: Tensor<4>) -> Tensor<2> {
        let x: Tensor<3> = x.mean_dim(2).squeeze_dim(2);
        let stats = (x.clone().max_dim(2) + x.mean_dim(2)).squeeze_dim(2);
        relu(self.dense.forward(self.final_dropout.forward(stats)))
    }
}
