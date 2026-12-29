//! Small spectrogram encoders and a shared two-level skip decoder.

use crate::ModelId;
use burn::{
    module::{Module, Param},
    nn::{
        BatchNorm, BatchNormConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
        interpolate::Interpolate2dConfig,
        pool::AvgPool2dConfig,
    },
    tensor::{Device, Tensor, activation::relu, module::adaptive_avg_pool2d},
};

#[derive(Module, Debug)]
pub(super) struct ConvBn {
    conv: Conv2d,
    norm: BatchNorm,
}

impl super::fold::Fold for ConvBn {
    fn fold(&mut self) {
        super::fold::fold_conv(&mut self.conv, &self.norm);
    }
}

super::fold::layers!(Residual => first, second);
super::fold::layers!(Stage => depthwise, project, residual);
super::fold::layers!(Compact => stages);
super::fold::layers!(Detector => up_mid, up_fine, refine);

impl ConvBn {
    pub(super) fn new(
        input: usize,
        output: usize,
        k: usize,
        groups: usize,
        device: &Device,
    ) -> Self {
        Self {
            conv: Conv2dConfig::new([input, output], [k, k])
                .with_groups(groups)
                .with_bias(false)
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            norm: BatchNormConfig::new(output).init(device),
        }
    }

    fn linear(&self, x: Tensor<4>) -> Tensor<4> {
        super::fold::forward(&self.conv, &self.norm, x)
    }

    pub(super) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        relu(self.linear(x))
    }
}

pub(super) fn halve(x: Tensor<4>) -> Tensor<4> {
    AvgPool2dConfig::new([2, 2])
        .with_strides([2, 2])
        .init()
        .forward(x)
}

#[derive(Module, Debug)]
struct Residual {
    first: ConvBn,
    second: ConvBn,
}

#[derive(Module, Debug)]
struct Stage {
    depthwise: Option<ConvBn>,
    project: ConvBn,
    residual: Option<Residual>,
}

impl Stage {
    fn new(id: ModelId, input: usize, output: usize, device: &Device) -> Self {
        let separable = id == ModelId::DsCnn && input > 1;
        Self {
            depthwise: separable.then(|| ConvBn::new(input, input, 3, input, device)),
            project: ConvBn::new(input, output, if separable { 1 } else { 3 }, 1, device),
            residual: (id == ModelId::ResNet).then(|| Residual {
                first: ConvBn::new(output, output, 3, 1, device),
                second: ConvBn::new(output, output, 3, 1, device),
            }),
        }
    }

    fn forward(&self, mut x: Tensor<4>) -> Tensor<4> {
        if let Some(depthwise) = &self.depthwise {
            x = depthwise.forward(x);
        }
        let x = halve(self.project.forward(x));
        if let Some(r) = &self.residual {
            let branch = r.second.linear(r.first.forward(x.clone()));
            relu(x + branch)
        } else {
            x
        }
    }
}

/// Spatial resolutions are 1/2, 1/4 and 1/8 of the input.
#[derive(Module, Debug)]
pub struct Compact {
    stages: Vec<Stage>,
}

impl Compact {
    pub(super) const BANDS: usize = 4;

    #[cfg(feature = "training")]
    pub(super) fn freeze_first(&mut self, count: usize) {
        super::tuning::freeze_first(&mut self.stages, count);
    }

    pub(super) fn widths(id: ModelId) -> [usize; 3] {
        match id {
            ModelId::TinyCnn => [8, 16, 32],
            ModelId::DsCnn => [16, 32, 96],
            ModelId::ResNet => [16, 32, 64],
            _ => unreachable!("compact encoder family"),
        }
    }

    pub(super) fn new(id: ModelId, device: &Device) -> Self {
        let [a, b, c] = Self::widths(id);
        Self {
            stages: [(1, a), (a, b), (b, c)]
                .into_iter()
                .map(|(i, o)| Stage::new(id, i, o, device))
                .collect(),
        }
    }

    pub(super) fn pyramid(&self, x: Tensor<4>) -> [Tensor<4>; 3] {
        let fine = self.stages[0].forward(x);
        let mid = self.stages[1].forward(fine.clone());
        let coarse = self.stages[2].forward(mid.clone());
        [fine, mid, coarse]
    }

    pub(super) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.stages.iter().fold(x, |x, stage| stage.forward(x))
    }

    // Global frequency pooling erases absolute pitch. Retain four frequency
    // bands while integrating over arbitrary recording lengths.
    pub(super) fn pool(x: Tensor<4>) -> Tensor<2> {
        adaptive_avg_pool2d(x, [Self::BANDS, 1]).flatten(1, 3)
    }
}

/// Anchor-free class heatmaps and center offsets / log extents in grid cells.
#[derive(Module, Debug)]
pub(crate) struct Detector {
    up_mid: ConvBn,
    up_fine: ConvBn,
    refine: ConvBn,
    pub(crate) heat: Conv2d,
    size: Conv2d,
}

impl Detector {
    pub(super) fn new(id: ModelId, classes: usize, device: &Device) -> Self {
        let [a, b, c] = Compact::widths(id);
        let mut heat = Conv2dConfig::new([16, classes], [1, 1]).init(device);
        // Initial center prior ≈ 0.1. Background cells greatly outnumber centers.
        heat.bias = Some(Param::from_tensor(Tensor::full([classes], -2.19, device)));
        Self {
            up_mid: ConvBn::new(c + b, b, 3, 1, device),
            up_fine: ConvBn::new(b + a, 16, 3, 1, device),
            refine: ConvBn::new(16, 16, 3, 1, device),
            heat,
            size: Conv2dConfig::new([16, 4], [1, 1]).init(device),
        }
    }

    pub(super) fn forward(&self, [fine, mid, coarse]: [Tensor<4>; 3]) -> Tensor<4> {
        let x = self.up_mid.forward(fuse(coarse, mid));
        let x = self.up_fine.forward(fuse(x, fine));
        let x = self.refine.forward(x);
        Tensor::cat(vec![self.heat.forward(x.clone()), self.size.forward(x)], 1)
    }
}

pub(super) fn fuse(x: Tensor<4>, skip: Tensor<4>) -> Tensor<4> {
    let [_, _, f, t] = skip.dims();
    let up = Interpolate2dConfig::new()
        .with_output_size(Some([f, t]))
        .init()
        .forward(x);
    Tensor::cat(vec![up, skip], 1)
}
