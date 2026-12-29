//! [YOLO11n/s](https://github.com/ultralytics/ultralytics/blob/v8.4.84/ultralytics/cfg/models/11/yolo11.yaml)
//! on 256 × 256 spectrograms. Layer indices match the fused detection graph.

mod blocks;
#[cfg(test)]
mod tests;

use super::{compact::fuse, efficientnet::ConvNorm, fold};
use crate::{ModelId, features::INFERNO};
use blocks::{C2Psa, C3k2, Sppf, conv, depthwise};
use burn::{
    module::{Module, Param},
    nn::conv::{Conv2d, Conv2dConfig},
    tensor::{Device, Tensor, activation::silu},
};

/// Five stride stages followed by the feature pyramid. The detection head
/// always trains, even when the complete backbone is frozen.
#[cfg(feature = "training")]
pub(crate) const STAGES: usize = 6;

pub(super) fn channels(id: ModelId) -> usize {
    match id {
        ModelId::Yolo11n => 256,
        ModelId::Yolo11s => 512,
        _ => unreachable!("YOLO11 scale"),
    }
}

fn palette(device: &Device) -> Tensor<2> {
    let table = INFERNO.map(|pixel| pixel.map(|byte| f32::from(byte) / 255.));
    Tensor::from_data(table, device)
}

fn colorize(x: Tensor<4>, colors: Tensor<2>) -> Tensor<4> {
    let [n, _, h, w] = x.dims();
    let indices = (x.flip([2]) * 256.).floor().clamp(0., 255.).int();
    colors
        .select(0, indices.flatten(0, 3))
        .reshape([n, h, w, 3])
        .permute([0, 3, 1, 2])
}

#[derive(Module, Debug)]
struct Detect {
    box_conv: Vec<ConvNorm>,
    bbox: Conv2d,
    cls_conv: Vec<ConvNorm>,
    classifier: Conv2d,
}

impl Detect {
    fn new(input: usize, first: usize, classes: usize, stride: usize, device: &Device) -> Self {
        // All pyramid levels share the hidden widths derived from P3.
        let boxes = 64.max(first / 4);
        let hidden = first.max(classes.min(100));
        let output = |input, width, bias: f32| {
            let mut conv = Conv2dConfig::new([input, width], [1; 2]).init(device);
            conv.bias = Some(Param::from_tensor(Tensor::full([width], bias, device)));
            conv
        };
        // Ultralytics Detect.bias_init uses a 640-pixel reference grid.
        let prior = (5. / classes as f32 / (640. / stride as f32).powi(2)).ln();
        Self {
            box_conv: vec![
                conv(input, boxes, 3, 1, device),
                conv(boxes, boxes, 3, 1, device),
            ],
            bbox: output(boxes, 64, 2.),
            cls_conv: vec![
                depthwise(input, device),
                conv(input, hidden, 1, 1, device),
                depthwise(hidden, device),
                conv(hidden, hidden, 1, 1, device),
            ],
            classifier: output(hidden, classes, prior),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let branch = |layers: &[ConvNorm], out: &Conv2d| {
            let y = layers
                .iter()
                .fold(x.clone(), |x, layer| silu(layer.forward(x)));
            out.forward(y).flatten::<3>(2, 3).unsqueeze_dim(2)
        };
        Tensor::cat(
            vec![
                branch(&self.box_conv, &self.bbox),
                branch(&self.cls_conv, &self.classifier),
            ],
            1,
        )
    }
}

/// The two small variants have one repeat per C3k2 / C2PSA stage.
#[derive(Module, Debug)]
pub(crate) struct Yolo11 {
    // A constant device tensor, outside checkpoint parameters. Upload once
    // so the forward pass can be captured without any host reads or writes.
    colors: Tensor<2>,
    model_0: ConvNorm,
    model_1: ConvNorm,
    model_2: Box<C3k2>,
    model_3: ConvNorm,
    model_4: Box<C3k2>,
    model_5: ConvNorm,
    model_6: Box<C3k2>,
    model_7: ConvNorm,
    model_8: Box<C3k2>,
    model_9: Box<Sppf>,
    model_10: Box<C2Psa>,
    model_13: Box<C3k2>,
    model_16: Box<C3k2>,
    model_17: ConvNorm,
    model_19: Box<C3k2>,
    model_20: ConvNorm,
    model_22: Box<C3k2>,
    model_23: Vec<Detect>,
}

impl Yolo11 {
    pub(crate) fn new(id: ModelId, classes: usize, device: &Device) -> Self {
        // The last backbone stage has 16 times the stem width.
        let w = channels(id) / 16;
        let down = |input, output| conv(input, output, 3, 2, device);
        let stage = |input: usize, output: usize, divisor, c3k| {
            Box::new(C3k2::new(input * w, output * w, divisor, c3k, device))
        };
        Self {
            colors: palette(device),
            model_0: down(3, w),
            model_1: down(w, 2 * w),
            model_2: stage(2, 4, 4, false),
            model_3: down(4 * w, 4 * w),
            model_4: stage(4, 8, 4, false),
            model_5: down(8 * w, 8 * w),
            model_6: stage(8, 8, 2, true),
            model_7: down(8 * w, 16 * w),
            model_8: stage(16, 16, 2, true),
            model_9: Box::new(Sppf::new(16 * w, device)),
            model_10: Box::new(C2Psa::new(16 * w, device)),
            model_13: stage(24, 8, 2, false),
            model_16: stage(16, 4, 2, false),
            model_17: down(4 * w, 4 * w),
            model_19: stage(12, 8, 2, false),
            model_20: down(8 * w, 8 * w),
            model_22: stage(24, 16, 2, true),
            model_23: [8, 16, 32]
                .into_iter()
                .map(|stride| Detect::new(stride * w / 2, 4 * w, classes, stride, device))
                .collect(),
        }
    }

    fn backbone(&self, input: Tensor<4>) -> [Tensor<4>; 3] {
        let x = silu(self.model_0.forward(colorize(input, self.colors.clone())));
        let x = self.model_2.forward(silu(self.model_1.forward(x)));
        let p3 = self.model_4.forward(silu(self.model_3.forward(x)));
        let p4 = self.model_6.forward(silu(self.model_5.forward(p3.clone())));
        let p5 = self.model_8.forward(silu(self.model_7.forward(p4.clone())));
        let p5 = self.model_10.forward(self.model_9.forward(p5));
        [p3, p4, p5]
    }

    pub(crate) fn spatial(&self, input: Tensor<4>) -> Tensor<4> {
        let [_, _, high] = self.backbone(input);
        high.flip([2])
    }

    /// DFL left/top/right/bottom logits followed by class logits. Concatenate
    /// stride 8, 16, 32 grids in upper-left raster order, then expose the
    /// backbone grid separately in ascending frequency for embeddings.
    pub(crate) fn forward(&self, input: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let [low, mid, high] = self.backbone(input);
        let lateral = self.model_13.forward(fuse(high.clone(), mid));
        let p3 = self.model_16.forward(fuse(lateral.clone(), low));
        let x = silu(self.model_17.forward(p3.clone()));
        let p4 = self.model_19.forward(Tensor::cat(vec![x, lateral], 1));
        let x = silu(self.model_20.forward(p4.clone()));
        let p5 = self.model_22.forward(Tensor::cat(vec![x, high.clone()], 1));
        let levels = self
            .model_23
            .iter()
            .zip([p3, p4, p5])
            .map(|(head, x)| head.forward(x))
            .collect();
        (Tensor::cat(levels, 3), high.flip([2]))
    }

    #[cfg(feature = "training")]
    pub(crate) fn freeze_first(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        let end = [0, 2, 4, 6, 10, 22][count - 1];
        let paths = (0..=end).map(|i| format!("model_{i}.")).collect::<Vec<_>>();
        *self = self
            .clone()
            .freeze_group(burn::module::ParamGroup::from_any_predicates(paths));
    }

    #[cfg(feature = "training")]
    pub(crate) fn transfer_from(
        &mut self,
        mut source: Self,
        ids: &[Option<usize>],
    ) -> crate::Result<()> {
        for (new, old) in self.model_23.iter_mut().zip(&mut source.model_23) {
            if new.classifier.weight.dims()[1] == old.classifier.weight.dims()[1] {
                crate::training::transfer::conv(&mut new.classifier, &old.classifier, ids)?;
            } else {
                // Changing the number of labels can change the n-scale hidden
                // width. Only the input depthwise layer still has the same basis.
                std::mem::swap(&mut new.cls_conv[0], &mut old.cls_conv[0]);
                std::mem::swap(&mut new.cls_conv, &mut old.cls_conv);
            }
            std::mem::swap(&mut new.classifier, &mut old.classifier);
        }
        *self = source;
        Ok(())
    }
}

fold::layers!(Detect => box_conv, cls_conv);
fold::layers!(Yolo11 => model_0, model_1, model_2, model_3, model_4, model_5, model_6,
    model_7, model_8, model_9, model_10, model_13, model_16, model_17, model_19, model_20, model_22, model_23);
