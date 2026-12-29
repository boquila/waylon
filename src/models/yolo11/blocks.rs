//! YOLO11n/s blocks shared by the encoder and the feature pyramid.

use super::{ConvNorm, fold};
use burn::{
    module::Module,
    nn::{BatchNormConfig, PaddingConfig2d, conv::Conv2dConfig, pool::MaxPool2dConfig},
    tensor::{
        Device, Tensor,
        activation::{silu, softmax},
    },
};

fn normalized(cfg: Conv2dConfig, device: &Device) -> ConvNorm {
    let norm = BatchNormConfig::new(cfg.channels[1])
        .with_epsilon(0.001)
        .with_momentum(0.03);
    ConvNorm::with_bn(cfg, norm, device)
}

pub(super) fn conv(
    input: usize,
    output: usize,
    k: usize,
    stride: usize,
    device: &Device,
) -> ConvNorm {
    // Ultralytics pads both sides equally even at stride two.
    let p = k / 2;
    normalized(
        Conv2dConfig::new([input, output], [k; 2])
            .with_stride([stride; 2])
            .with_padding(PaddingConfig2d::Explicit(p, p, p, p)),
        device,
    )
}

pub(super) fn depthwise(channels: usize, device: &Device) -> ConvNorm {
    normalized(
        Conv2dConfig::new([channels; 2], [3; 2])
            .with_groups(channels)
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
        device,
    )
}

fn split(x: Tensor<4>) -> [Tensor<4>; 2] {
    let half = x.dims()[1] / 2;
    [x.clone().slice_dim(1, ..half), x.slice_dim(1, half..)]
}

fn residual(x: Tensor<4>, cv1: &ConvNorm, cv2: &ConvNorm) -> Tensor<4> {
    let y = silu(cv1.forward(x.clone()));
    x + silu(cv2.forward(y))
}

#[derive(Module, Debug)]
struct Bottleneck {
    cv1: ConvNorm,
    cv2: ConvNorm,
}

/// One bottleneck or a C3k branch with two full-width residual blocks.
#[derive(Module, Debug)]
struct Branch {
    cv1: ConvNorm,
    cv2: ConvNorm,
    m: Vec<Bottleneck>,
    cv3: Option<ConvNorm>,
}

impl Branch {
    fn new(width: usize, c3k: bool, device: &Device) -> Self {
        let half = width / 2;
        if !c3k {
            return Self {
                cv1: conv(width, half, 3, 1, device),
                cv2: conv(half, width, 3, 1, device),
                m: vec![],
                cv3: None,
            };
        }
        Self {
            cv1: conv(width, half, 1, 1, device),
            cv2: conv(width, half, 1, 1, device),
            m: (0..2)
                .map(|_| Bottleneck {
                    cv1: conv(half, half, 3, 1, device),
                    cv2: conv(half, half, 3, 1, device),
                })
                .collect(),
            cv3: Some(conv(width, width, 1, 1, device)),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let Some(cv3) = &self.cv3 else {
            return residual(x, &self.cv1, &self.cv2);
        };
        let mut y = silu(self.cv1.forward(x.clone()));
        for block in &self.m {
            y = residual(y, &block.cv1, &block.cv2);
        }
        let skip = silu(self.cv2.forward(x));
        silu(cv3.forward(Tensor::cat(vec![y, skip], 1)))
    }
}

#[derive(Module, Debug)]
pub(super) struct C3k2 {
    cv1: ConvNorm,
    m: Branch,
    cv2: ConvNorm,
}

impl C3k2 {
    pub(super) fn new(
        input: usize,
        output: usize,
        divisor: usize,
        c3k: bool,
        device: &Device,
    ) -> Self {
        let hidden = output / divisor;
        Self {
            cv1: conv(input, 2 * hidden, 1, 1, device),
            m: Branch::new(hidden, c3k, device),
            cv2: conv(3 * hidden, output, 1, 1, device),
        }
    }

    pub(super) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [a, b] = split(silu(self.cv1.forward(x)));
        let y = self.m.forward(b.clone());
        silu(self.cv2.forward(Tensor::cat(vec![a, b, y], 1)))
    }
}

#[derive(Module, Debug)]
pub(super) struct Sppf {
    cv1: ConvNorm,
    cv2: ConvNorm,
}

impl Sppf {
    pub(super) fn new(c: usize, device: &Device) -> Self {
        Self {
            cv1: conv(c, c / 2, 1, 1, device),
            cv2: conv(2 * c, c, 1, 1, device),
        }
    }

    pub(super) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        // v8.4.84 exports a linear cv1 feeding all three max pools.
        let x = self.cv1.forward(x);
        let pool = MaxPool2dConfig::new([5; 2])
            .with_strides([1; 2])
            .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2))
            .init();
        let a = pool.forward(x.clone());
        let b = pool.forward(a.clone());
        let c = pool.forward(b.clone());
        silu(self.cv2.forward(Tensor::cat(vec![x, a, b, c], 1)))
    }
}

#[derive(Module, Debug)]
struct Attention {
    qkv: ConvNorm,
    pe: ConvNorm,
    proj: ConvNorm,
}

impl Attention {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [n, c, h, w] = x.dims();
        // Q, K and V are interleaved by head, with widths 32, 32 and 64.
        let qkv = self.qkv.forward(x).reshape([n, c / 64, 128, h * w]);
        let q = qkv.clone().slice_dim(2, ..32) * 32_f32.sqrt().recip();
        let k = qkv.clone().slice_dim(2, 32..64);
        let v = qkv.slice_dim(2, 64..);
        let weights = softmax(q.transpose().matmul(k), 3);
        let context = v.clone().matmul(weights.transpose()).reshape([n, c, h, w]);
        let position = self.pe.forward(v.reshape([n, c, h, w]));
        self.proj.forward(context + position)
    }
}

#[derive(Module, Debug)]
pub(super) struct C2Psa {
    cv1: ConvNorm,
    attn: Attention,
    ffn: Vec<ConvNorm>,
    cv2: ConvNorm,
}

impl C2Psa {
    pub(super) fn new(c: usize, device: &Device) -> Self {
        let half = c / 2;
        Self {
            cv1: conv(c, c, 1, 1, device),
            attn: Attention {
                qkv: conv(half, c, 1, 1, device),
                pe: depthwise(half, device),
                proj: conv(half, half, 1, 1, device),
            },
            ffn: vec![conv(half, c, 1, 1, device), conv(c, half, 1, 1, device)],
            cv2: conv(c, c, 1, 1, device),
        }
    }

    pub(super) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [a, b] = split(silu(self.cv1.forward(x)));
        let b = b.clone() + self.attn.forward(b);
        let hidden = silu(self.ffn[0].forward(b.clone()));
        let b = b + self.ffn[1].forward(hidden);
        silu(self.cv2.forward(Tensor::cat(vec![a, b], 1)))
    }
}

fold::layers!(Bottleneck => cv1, cv2);
fold::layers!(Branch => cv1, cv2, m, cv3);
fold::layers!(C3k2 => cv1, m, cv2);
fold::layers!(Sppf => cv1, cv2);
fold::layers!(Attention => qkv, pe, proj);
fold::layers!(C2Psa => cv1, attn, ffn, cv2);
