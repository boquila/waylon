//! Burn graphs operating on tensors in [batch, 1, frequency, time] order.
//! All trainable outputs are raw logits. Decoding lives outside the graph.

pub mod ast;
pub mod cnn6;
mod compact;
pub mod efficientnet;
pub mod efficientnet_dual;
pub mod efficientnet_v2;
pub mod fmn;
mod fold;
#[cfg(feature = "gpu")]
mod mixed;
pub mod mobilenet;
pub mod net2d;
#[cfg(any(feature = "training", test))]
mod select;
#[cfg(feature = "training")]
mod tuning;
pub(crate) mod yolo11;

use crate::{ModelId, ModelTask, Result};
use anyhow::ensure;
use burn::{
    module::Module,
    nn::{Dropout, DropoutConfig, LayerNorm, Linear, LinearConfig},
    tensor::{
        Device, Tensor,
        activation::{hard_swish, relu},
    },
};
use cnn6::Cnn6;
use compact::{Compact, Detector};
use efficientnet::{EfficientNet, PrototypeHead, Variant};
use efficientnet_v2::{EfficientNetV2, MultiHead};

fn batch_norm(norm: &burn::nn::BatchNorm, input: Tensor<4>) -> Tensor<4> {
    #[cfg(feature = "training")]
    crate::training::distill::observe(norm, &input);
    norm.forward(input)
}

/// Graph shared by one or more catalog entries. Carry the scale when the
/// implementation has a typed variant.
pub(crate) enum Family {
    Compact,
    Ast(ast::Variant),
    Cnn6,
    MobileNetV1,
    MobileNetV3,
    Net2d,
    Yolo11,
    EfficientNet(Variant),
    EfficientNetV2S,
    EfficientNetDual,
}

impl ModelId {
    pub(crate) const fn family(self) -> Family {
        match self {
            Self::TinyCnn | Self::DsCnn | Self::ResNet => Family::Compact,
            Self::AstTiny => Family::Ast(ast::Variant::Tiny),
            Self::AstBase => Family::Ast(ast::Variant::Base),
            Self::Cnn6 => Family::Cnn6,
            Self::MobileNetV1 => Family::MobileNetV1,
            Self::Mn04 | Self::Mn10 | Self::Fmn04 | Self::Fmn10 => Family::MobileNetV3,
            Self::Net2d => Family::Net2d,
            Self::Yolo11n | Self::Yolo11s => Family::Yolo11,
            Self::EfficientNetB0 => Family::EfficientNet(Variant::B0),
            Self::EfficientNetB3 => Family::EfficientNet(Variant::B3),
            Self::EfficientNetV2S => Family::EfficientNetV2S,
            Self::EfficientNetDual => Family::EfficientNetDual,
        }
    }

    /// Number of floats in the representation of one audio window.
    pub fn embedding_dim(self) -> usize {
        match self.family() {
            Family::Compact => Compact::widths(self)[2] * Compact::BANDS,
            Family::Ast(variant) => variant.channels(),
            Family::Cnn6 => cnn6::CHANNELS,
            Family::MobileNetV1 => mobilenet::CHANNELS,
            Family::MobileNetV3 => fmn::channels(self),
            Family::Net2d => 32,
            Family::Yolo11 => yolo11::channels(self),
            Family::EfficientNet(variant) => variant.channels(),
            Family::EfficientNetV2S => efficientnet_v2::CHANNELS,
            Family::EfficientNetDual => efficientnet_dual::CHANNELS,
        }
    }

    /// Width before the output layer of the EfficientAT clip classifier.
    fn hidden_width(self, task: ModelTask) -> Option<usize> {
        (self.is_efficient_at() && task.is_clip_classifier()).then(|| self.embedding_dim() * 4 / 3)
    }

    pub(crate) fn check_head(
        self,
        task: ModelTask,
        classes: usize,
        prototypes: usize,
    ) -> Result<()> {
        ensure!(self.supports(task), "{self} does not support {task}");
        ensure!(
            (classes > 0) == (task != ModelTask::Embeddings),
            "supervised tasks need class names. Embeddings use an empty class table"
        );
        ensure!(
            prototypes == 0
                || (task.is_clip_classifier() && matches!(self.family(), Family::EfficientNet(_))),
            "spatial prototypes require efficientnet-b0 or efficientnet-b3 for classification or tagging"
        );
        let dim = if self == Self::EfficientNetV2S {
            // Each axis head has a classifier and an attention projection.
            self.embedding_dim() + 4 * efficientnet_v2::HIDDEN
        } else {
            self.hidden_width(task)
                .unwrap_or_else(|| self.embedding_dim())
        };
        ensure!(
            classes
                .saturating_mul(prototypes.max(1))
                .saturating_mul(dim)
                <= 256 * 1024 * 1024,
            "requested output head is too large"
        );
        Ok(())
    }

    pub(crate) fn check_shape(self, bins: usize, frames: usize) -> Result<()> {
        let minimum = |min_bins, min_frames| -> Result<()> {
            ensure!(
                bins >= min_bins && frames >= min_frames,
                "{self} needs at least {min_bins} frequency bins and {min_frames} frames, got {bins} × {frames}"
            );
            Ok(())
        };
        let grid = [bins, frames];
        match self.family() {
            Family::Ast(_) => {
                ensure!(
                    bins >= ast::PATCH && frames >= ast::PATCH,
                    "{self} requires at least one 16 × 16 patch"
                );
                // Unfused attention allocates a square map per head and window.
                let patches = ast::patch_count(bins).saturating_mul(ast::patch_count(frames));
                ensure!(
                    patches <= 4096,
                    "{self} grid exceeds 4096 patches. Shorten the analysis window"
                );
            }
            Family::EfficientNetDual => ensure!(
                grid == [192, 511],
                "{self} expects 192 frequency bins × 511 frames"
            ),
            Family::MobileNetV3 => ensure!(
                grid == [128, 1000],
                "{self} expects 128 mel bands × 1000 frames"
            ),
            Family::Yolo11 => {
                ensure!(grid == [256, 256], "{self} expects a 256 × 256 spectrogram")
            }
            Family::Net2d => ensure!(
                grid == [128, 500],
                "{self} expects 128 frequency bins × 500 frames"
            ),
            Family::EfficientNetV2S => {
                ensure!(bins == 224, "{self} expects 224 rows");
                minimum(32, 8)?;
            }
            Family::Cnn6 => minimum(16, 16)?,
            Family::MobileNetV1 => minimum(1, 1)?,
            Family::EfficientNet(_) => minimum(3, 3)?,
            Family::Compact => minimum(32, 8)?,
        }
        Ok(())
    }
}

/// A spatial encoder and its architecture-specific pooling operation.
// Burn field names are tensor paths. Set just one family and keep the rest
// pointer-sized so training, EMA and resume fit on the stack.
#[derive(Module, Debug)]
pub struct Encoder {
    ast: Option<Box<ast::Ast>>,
    compact: Option<Box<Compact>>,
    cnn6: Option<Box<Cnn6>>,
    mobilenet: Option<Box<mobilenet::MobileNetV1>>,
    fmn: Option<Box<fmn::FrameMobileNet>>,
    efficientnet: Option<Box<EfficientNet>>,
    efficientnet_dual: Option<Box<efficientnet_dual::EfficientNetDual>>,
    efficientnet_v2: Option<Box<EfficientNetV2>>,
    pub(crate) net2d: Option<Box<net2d::Net2d>>,
    pub(crate) yolo11: Option<Box<yolo11::Yolo11>>,
}

impl Encoder {
    fn new(id: ModelId, [bins, frames]: [usize; 2], classes: usize, device: &Device) -> Self {
        let mut encoder = Self {
            ast: None,
            compact: None,
            cnn6: None,
            mobilenet: None,
            fmn: None,
            efficientnet: None,
            efficientnet_dual: None,
            efficientnet_v2: None,
            net2d: None,
            yolo11: None,
        };
        match id.family() {
            Family::Compact => encoder.compact = Some(Box::new(Compact::new(id, device))),
            Family::Ast(variant) => {
                encoder.ast = Some(Box::new(ast::Ast::new(variant, bins, frames, device)))
            }
            Family::Cnn6 => encoder.cnn6 = Some(Box::new(Cnn6::new(bins, device))),
            Family::MobileNetV1 => {
                encoder.mobilenet = Some(Box::new(mobilenet::MobileNetV1::new(device)))
            }
            Family::MobileNetV3 => {
                encoder.fmn = Some(Box::new(fmn::FrameMobileNet::new(id, device)))
            }
            Family::Net2d => encoder.net2d = Some(Box::new(net2d::Net2d::new(classes, device))),
            Family::Yolo11 => {
                encoder.yolo11 = Some(Box::new(yolo11::Yolo11::new(id, classes, device)))
            }
            Family::EfficientNet(variant) => {
                encoder.efficientnet = Some(Box::new(EfficientNet::new(variant, device)))
            }
            Family::EfficientNetV2S => {
                encoder.efficientnet_v2 = Some(Box::new(EfficientNetV2::new(device)))
            }
            Family::EfficientNetDual => {
                encoder.efficientnet_dual =
                    Some(Box::new(efficientnet_dual::EfficientNetDual::new(device)))
            }
        }
        encoder
    }

    pub fn spatial(&self, x: Tensor<4>) -> Tensor<4> {
        if let Some(model) = &self.ast {
            return model.encode(x).0;
        }
        if let Some(model) = &self.efficientnet_dual {
            return model.forward(x);
        }
        if let Some(model) = &self.mobilenet {
            return model.forward(x);
        }
        if let Some(model) = &self.fmn {
            return model.forward(x);
        }
        if let Some(model) = &self.efficientnet_v2 {
            return model.forward(x);
        }
        if let Some(net) = &self.net2d {
            return net.spatial(x);
        }
        if let Some(net) = &self.yolo11 {
            return net.spatial(x);
        }
        if let Some(cnn) = &self.compact {
            return cnn.forward(x);
        }
        if let Some(cnn) = &self.cnn6 {
            return cnn.forward(x);
        }
        self.efficientnet
            .as_ref()
            .expect("encoder variant")
            .forward(x)
    }

    /// Return the patch grid and pooled embedding in one forward pass.
    /// Transformers pool the special tokens separately from patch tokens.
    pub fn encode(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<2>) {
        if let Some(model) = &self.ast {
            return model.encode(x);
        }
        let spatial = self.spatial(x);
        let embedding = self.pool(spatial.clone());
        (spatial, embedding)
    }

    pub(crate) fn pool(&self, spatial: Tensor<4>) -> Tensor<2> {
        if let Some(model) = &self.efficientnet_dual {
            return model.pool(spatial);
        }
        if let Some(model) = &self.efficientnet_v2 {
            return model.pool(spatial);
        }
        if let Some(cnn) = &self.cnn6 {
            return cnn.pool(spatial);
        }
        if self.compact.is_some() {
            return Compact::pool(spatial);
        }
        spatial.mean_dims(&[2, 3]).flatten(1, 3)
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        if let Some(model) = &self.ast {
            return model.pooled(x);
        }
        self.pool(self.spatial(x))
    }
}

/// A two-layer projection used only by the contrastive objective.
/// Inference returns the representation *before* this operation.
#[derive(Module, Debug)]
struct Projection {
    hidden: Linear,
    output: Linear,
}

/// A reusable audio backbone with a single task-specific head.
#[derive(Module, Debug)]
pub struct AudioNet {
    #[cfg(feature = "training")]
    pub(crate) auxiliary: Option<crate::training::pretraining::AuxiliaryHeads>,
    #[cfg(feature = "training")]
    pub(crate) bootstrap: Option<crate::training::byol::Heads>,
    pub encoder: Encoder,
    pub(crate) classifier_norm: Option<LayerNorm>,
    pub(crate) classifier_hidden: Option<Linear>,
    classifier_dropout: Option<Dropout>,
    pub(crate) classifier: Option<Linear>,
    temporal: bool,
    pub(crate) prototypes: Option<PrototypeHead>,
    pub(crate) multihead: Option<MultiHead>,
    pub(crate) detector: Option<Detector>,
    projection: Option<Projection>,
}

/// The graph boundary before activation functions, ranking or NMS.
#[derive(Clone)]
pub enum Output {
    Logits(Tensor<2>),
    /// Independent class logits shaped [batch, time steps, classes].
    Frames(Tensor<3>),
    Dense(Tensor<4>),
    Embeddings(Tensor<2>),
}

impl AudioNet {
    #[cfg(feature = "training")]
    pub(crate) fn enable_byol(&mut self, dim: usize, device: &Device) {
        self.projection = None;
        self.bootstrap = Some(crate::training::byol::Heads::new(dim, device));
    }

    /// Omit the self-supervised projector from deployable representations.
    pub(crate) fn for_inference(mut self) -> Self {
        #[cfg(feature = "training")]
        {
            self.auxiliary = None;
            self.bootstrap = None;
        }
        self.projection = None;
        self
    }

    // Burn stores the head weights under these field names.
    fn encoder_only(encoder: Encoder) -> Self {
        Self {
            #[cfg(feature = "training")]
            auxiliary: None,
            #[cfg(feature = "training")]
            bootstrap: None,
            encoder,
            classifier_norm: None,
            classifier_hidden: None,
            classifier_dropout: None,
            classifier: None,
            temporal: false,
            prototypes: None,
            multihead: None,
            detector: None,
            projection: None,
        }
    }

    /// Keep just the encoder of an inference graph with a separate task head.
    pub(crate) fn into_embeddings(self) -> Self {
        Self::encoder_only(self.encoder)
    }

    #[cfg(feature = "training")]
    pub(crate) fn inference_snapshot(&self) -> Self {
        let mut net = self.valid().for_inference();
        if let Some(head) = &mut net.prototypes {
            head.prepare_for_inference();
        }
        net
    }

    /// Construct a graph for the supplied architecture and task.
    /// Input dimensions are checked here, before any tensors are allocated.
    pub fn new(
        id: ModelId,
        task: ModelTask,
        classes: usize,
        input: [usize; 2],
        prototypes: usize,
        device: &Device,
    ) -> Result<Self> {
        id.check_shape(input[0], input[1])?;
        id.check_head(task, classes, prototypes)?;
        let dim = id.embedding_dim();
        let mut net = Self::encoder_only(Encoder::new(id, input, classes, device));
        let linear = || LinearConfig::new(dim, classes).init(device);
        match task {
            ModelTask::Classify | ModelTask::Tag => {
                if prototypes != 0 {
                    net.prototypes = Some(PrototypeHead::new(dim, classes, prototypes, device));
                } else if id == ModelId::EfficientNetV2S {
                    net.multihead = Some(MultiHead::new(classes, device));
                } else if let Some(width) = id.hidden_width(task) {
                    net.classifier_hidden = Some(fmn::linear(dim, width, device));
                    net.classifier_dropout = Some(DropoutConfig::new(0.2).init());
                    net.classifier = Some(fmn::linear(width, classes, device));
                } else {
                    if net.encoder.ast.is_some() {
                        net.classifier_norm = Some(ast::norm(dim, device));
                    }
                    net.classifier = Some(linear());
                }
            }
            ModelTask::Segment => {
                net.temporal = true;
                net.classifier = Some(linear());
            }
            ModelTask::Detect => {
                // Net2d and YOLO11 include their own detection heads.
                if net.encoder.compact.is_some() {
                    net.detector = Some(Detector::new(id, classes, device));
                }
            }
            ModelTask::Embeddings => {
                net.projection = Some(Projection {
                    hidden: LinearConfig::new(dim, dim).init(device),
                    output: LinearConfig::new(dim, 128).init(device),
                });
            }
        }
        Ok(net)
    }

    /// Run the task head without retaining intermediate features.
    pub fn forward(&self, input: Tensor<4>) -> Output {
        self.run(input, None)
    }

    /// Return the task output, spatial grid and pooled vector in one pass.
    pub fn forward_with_features(&self, input: Tensor<4>) -> (Output, Tensor<4>, Tensor<2>) {
        let mut features = None;
        let output = self.run(input, Some(&mut |x, pooled| features = Some((x, pooled))));
        let (grid, embedding) = features.expect("all encoders expose features");
        (output, grid, embedding)
    }

    fn run(
        &self,
        input: Tensor<4>,
        mut capture: Option<&mut dyn FnMut(Tensor<4>, Tensor<2>)>,
    ) -> Output {
        let mut spatial_only = |x: &Tensor<4>| {
            if let Some(capture) = capture.as_deref_mut() {
                capture(x.clone(), self.encoder.pool(x.clone()));
            }
        };
        if let Some(model) = &self.encoder.net2d {
            let grid = model.spatial(input);
            spatial_only(&grid);
            return Output::Dense(model.head(grid));
        }
        if let Some(model) = &self.encoder.yolo11 {
            let (raw, grid) = model.forward(input);
            spatial_only(&grid);
            return Output::Dense(raw);
        }
        if let Some(head) = &self.detector {
            let pyramid = self
                .encoder
                .compact
                .as_ref()
                .expect("dense backbone")
                .pyramid(input);
            spatial_only(&pyramid[2]);
            return Output::Dense(head.forward(pyramid));
        }
        if let Some(head) = &self.prototypes {
            let grid = self.encoder.spatial(input);
            spatial_only(&grid);
            return Output::Logits(head.forward(grid));
        }
        if self.temporal {
            if let Some(capture) = capture {
                let (grid, embedding) = self.encoder.encode(input);
                capture(grid.clone(), embedding);
                return self.frame_logits(self.frame_features(grid));
            }
            return self.frame_logits(self.frame_features(self.encoder.spatial(input)));
        }
        if self.multihead.is_none() && capture.is_none() {
            return self.forward_embedding(self.encoder.forward(input));
        }
        let (grid, embedding) = self.encoder.encode(input);
        if let Some(capture) = capture {
            capture(grid.clone(), embedding.clone());
        }
        match &self.multihead {
            Some(head) => Output::Logits(head.forward(grid, embedding)),
            None => self.forward_embedding(embedding),
        }
    }

    pub(crate) fn forward_embedding(&self, mut embedding: Tensor<2>) -> Output {
        if let Some(norm) = &self.classifier_norm {
            embedding = norm.forward(embedding);
        }
        if let (Some(hidden), Some(dropout)) = (&self.classifier_hidden, &self.classifier_dropout) {
            embedding = dropout.forward(hard_swish(hidden.forward(embedding)));
        }
        match &self.classifier {
            Some(head) => Output::Logits(head.forward(embedding)),
            None => Output::Embeddings(embedding),
        }
    }

    fn frame_features(&self, grid: Tensor<4>) -> Tensor<4> {
        // Keep the compact encoders' four frequency bands at every time step.
        // Other backbones project one vector per column of the feature grid.
        let [_, _, bins, frames] = grid.dims();
        if self.encoder.compact.is_some() {
            burn::tensor::module::adaptive_avg_pool2d(grid, [Compact::BANDS, frames])
        } else if bins == 1 {
            grid
        } else {
            grid.mean_dim(2)
        }
    }

    fn frame_logits(&self, grid: Tensor<4>) -> Output {
        let x = grid.flatten::<3>(1, 2).swap_dims(1, 2);
        Output::Frames(self.classifier.as_ref().expect("frame head").forward(x))
    }

    /// Retain the smallest frozen representation the trainable head needs.
    #[cfg(feature = "training")]
    pub(crate) fn frozen_features(&self, input: Tensor<4>) -> Tensor<4> {
        if self.temporal {
            self.frame_features(self.encoder.spatial(input))
        } else if self.multihead.is_some() || self.prototypes.is_some() {
            self.encoder.spatial(input)
        } else {
            self.encoder
                .forward(input)
                .unsqueeze_dim::<3>(2)
                .unsqueeze_dim(3)
        }
    }

    #[cfg(feature = "training")]
    pub(crate) fn forward_frozen(&self, features: Tensor<4>) -> Output {
        if self.temporal {
            return self.frame_logits(features);
        }
        if let Some(head) = &self.prototypes {
            return Output::Logits(head.forward(features));
        }
        if let Some(head) = &self.multihead {
            let pooled = self.encoder.pool(features.clone());
            return Output::Logits(head.forward(features, pooled));
        }
        self.forward_embedding(features.flatten(1, 3))
    }

    /// Apply the projection used by self-supervised training.
    pub fn project(&self, embeddings: Tensor<2>) -> Result<Tensor<2>> {
        let head = self
            .projection
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("model has no projection head"))?;
        Ok(head.output.forward(relu(head.hidden.forward(embeddings))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::ValueEnum;

    #[test]
    fn small_graphs_support_odd_window_shapes() {
        let device = Device::flex();
        for id in [ModelId::TinyCnn, ModelId::DsCnn, ModelId::ResNet] {
            for &task in ModelTask::value_variants() {
                let classes = if task == ModelTask::Embeddings { 0 } else { 3 };
                let net = AudioNet::new(id, task, classes, [33, 37], 0, &device).unwrap();
                let input = Tensor::zeros([2, 1, 33, 37], &device);
                let (output, grid, embedding) = net.forward_with_features(input);
                assert_eq!(grid.dims(), [2, id.embedding_dim() / 4, 4, 4]);
                assert_eq!(embedding.dims(), [2, id.embedding_dim()]);
                match output {
                    Output::Logits(x) => assert_eq!(x.dims(), [2, 3]),
                    Output::Frames(x) => assert_eq!(x.dims(), [2, 4, 3]),
                    Output::Dense(x) => assert_eq!(x.dims(), [2, 7, 16, 18]),
                    Output::Embeddings(x) => {
                        assert_eq!(x.dims(), [2, id.embedding_dim()]);
                        assert_eq!(net.project(x).unwrap().dims(), [2, 128]);
                    }
                }
            }
        }
    }
}
