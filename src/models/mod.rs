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
mod select;
#[cfg(feature = "training")]
mod tuning;
pub(crate) mod yolo11;

use crate::{ModelId, ModelTask, Result};
use anyhow::ensure;
use ast::Ast;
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
use efficientnet_dual::EfficientNetDual;
use efficientnet_v2::{EfficientNetV2, MultiHead};
use fmn::FrameMobileNet;
use mobilenet::MobileNetV1;
use net2d::Net2d;
use yolo11::Yolo11;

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
        let [min_bins, min_frames] = match self.family() {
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
                return Ok(());
            }
            Family::EfficientNetDual | Family::MobileNetV3 | Family::Yolo11 | Family::Net2d => {
                let [rows, cols] = self.default_input_size();
                ensure!(
                    [bins, frames] == [rows, cols],
                    "{self} expects a {rows} × {cols} spectrogram, got {bins} × {frames}"
                );
                return Ok(());
            }
            Family::EfficientNetV2S => {
                let rows = self.audio_config().n_bins;
                ensure!(bins == rows, "{self} expects {rows} rows");
                [32, 8]
            }
            Family::Cnn6 => [16, 16],
            Family::MobileNetV1 => [1, 1],
            Family::EfficientNet(_) => [3, 3],
            Family::Compact => [32, 8],
        };
        ensure!(
            bins >= min_bins && frames >= min_frames,
            "{self} needs at least {min_bins} frequency bins and {min_frames} frames, got {bins} × {frames}"
        );
        Ok(())
    }
}

// Each family chooses a checkpoint path, constructor and spatial forward method.
macro_rules! encoders {
    (
        new($id:ident, [$bins:ident, $frames:ident], $classes:ident, $device:ident);
        $($family:pat => $key:ident: $model:ident($($arg:expr),*).$spatial:ident;)+
    ) => {
        /// A spatial encoder and its architecture-specific pooling operation.
        /// Construct through [`AudioNet::new`] to check the input and head together.
        #[derive(Module, Debug)]
        #[non_exhaustive]
        #[allow(non_camel_case_types, reason = "Burn uses variant names as checkpoint paths")]
        pub enum Encoder {
            $(#[doc(hidden)] #[non_exhaustive] $key(Box<$model>),)+
        }

        impl Encoder {
            fn new($id: ModelId, [$bins, $frames]: [usize; 2], $classes: usize, $device: &Device) -> Self {
                match $id.family() {
                    $($family => Self::$key(Box::new($model::new($($arg),*))),)+
                }
            }

            pub fn spatial(&self, x: Tensor<4>) -> Tensor<4> {
                match self { $(Self::$key(model) => model.$spatial(x),)+ }
            }

            #[cfg(feature = "training")]
            fn freeze_first(&mut self, count: usize) {
                match self { $(Self::$key(model) => model.freeze_first(count),)+ }
            }
        }

        impl fold::Fold for Encoder {
            fn fold(&mut self) {
                match self { $(Self::$key(model) => model.fold(),)+ }
            }
        }
    };
}

encoders! {
    new(id, [bins, frames], classes, device);
    Family::Compact => compact: Compact(id, device).forward;
    Family::Ast(v) => ast: Ast(v, bins, frames, device).spatial;
    Family::Cnn6 => cnn6: Cnn6(bins, device).forward;
    Family::MobileNetV1 => mobilenet: MobileNetV1(device).forward;
    Family::MobileNetV3 => fmn: FrameMobileNet(id, device).forward;
    Family::Net2d => net2d: Net2d(classes, device).spatial;
    Family::Yolo11 => yolo11: Yolo11(id, classes, device).spatial;
    Family::EfficientNet(v) => efficientnet: EfficientNet(v, device).forward;
    Family::EfficientNetV2S => efficientnet_v2: EfficientNetV2(device).forward;
    Family::EfficientNetDual => efficientnet_dual: EfficientNetDual(device).forward;
}

impl Encoder {
    /// Return the patch grid and pooled embedding in one forward pass.
    /// Transformers pool the special tokens separately from patch tokens.
    pub fn encode(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<2>) {
        if let Self::ast(model) = self {
            return model.encode(x);
        }
        let spatial = self.spatial(x);
        let embedding = self.pool(spatial.clone());
        (spatial, embedding)
    }

    pub(crate) fn pool(&self, spatial: Tensor<4>) -> Tensor<2> {
        match self {
            Self::compact(_) => Compact::pool(spatial),
            Self::cnn6(model) => model.pool(spatial),
            Self::efficientnet_dual(model) => model.pool(spatial),
            Self::efficientnet_v2(model) => model.pool(spatial),
            _ => spatial.mean_dims(&[2, 3]).flatten(1, 3),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        match self {
            Self::ast(model) => model.pooled(x),
            _ => self.pool(self.spatial(x)),
        }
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

type Encoded = (Tensor<4>, Tensor<2>);

// A borrowed view keeps Burn's parameter paths independent of dispatch.
// Dense detectors own their feature pyramids and bypass these readouts.
#[derive(Clone, Copy)]
enum Head<'a> {
    Pooled,
    Frames,
    Prototypes(&'a PrototypeHead),
    Attention(&'a MultiHead),
}

impl Head<'_> {
    /// Smallest representation needed by this head, also used for frozen training.
    fn features(self, net: &AudioNet, input: Tensor<4>) -> Tensor<4> {
        match self {
            Self::Frames => net.frame_features(net.encoder.spatial(input)),
            Self::Prototypes(_) | Self::Attention(_) => net.encoder.spatial(input),
            Self::Pooled => net.encoder.forward(input).unsqueeze_dims(&[2, 3]),
        }
    }

    fn forward(self, net: &AudioNet, features: Tensor<4>, pooled: Option<Tensor<2>>) -> Output {
        match self {
            Self::Frames => net.frame_logits(features),
            Self::Prototypes(head) => Output::Logits(head.forward(features)),
            Self::Attention(head) => {
                let embedding = pooled.unwrap_or_else(|| net.encoder.pool(features.clone()));
                Output::Logits(head.forward(features, embedding))
            }
            Self::Pooled => net.forward_embedding(pooled.unwrap_or_else(|| features.flatten(1, 3))),
        }
    }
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
                    if matches!(net.encoder, Encoder::ast(_)) {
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
                if matches!(net.encoder, Encoder::compact(_)) {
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
        self.run(input, false).1
    }

    /// Return the task output, spatial grid and pooled vector in one pass.
    pub fn forward_with_features(&self, input: Tensor<4>) -> (Output, Tensor<4>, Tensor<2>) {
        let (features, output) = self.run(input, true);
        let (grid, embedding) = features.expect("all encoders expose features");
        (output, grid, embedding)
    }

    fn run(&self, input: Tensor<4>, capture: bool) -> (Option<Encoded>, Output) {
        // Dense heads use only the grid. Pool it only when features were requested.
        let spatial = |x: &Tensor<4>| capture.then(|| (x.clone(), self.encoder.pool(x.clone())));
        match (&self.encoder, &self.detector) {
            (Encoder::net2d(model), _) => {
                let grid = model.spatial(input);
                (spatial(&grid), Output::Dense(model.head(grid)))
            }
            (Encoder::yolo11(model), _) => {
                let (raw, grid) = model.forward(input);
                (spatial(&grid), Output::Dense(raw))
            }
            (Encoder::compact(model), Some(head)) => {
                let pyramid = model.pyramid(input);
                (spatial(&pyramid[2]), Output::Dense(head.forward(pyramid)))
            }
            _ => {
                let head = self.head();
                if capture {
                    let (grid, embedding) = self.encoder.encode(input);
                    let features = if matches!(head, Head::Frames) {
                        self.frame_features(grid.clone())
                    } else {
                        grid.clone()
                    };
                    let output = head.forward(self, features, Some(embedding.clone()));
                    (Some((grid, embedding)), output)
                } else if matches!(head, Head::Pooled) {
                    (None, self.forward_embedding(self.encoder.forward(input)))
                } else {
                    (None, head.forward(self, head.features(self, input), None))
                }
            }
        }
    }

    fn head(&self) -> Head<'_> {
        match (self.temporal, &self.prototypes, &self.multihead) {
            (true, None, None) => Head::Frames,
            (false, Some(head), None) => Head::Prototypes(head),
            (false, None, Some(head)) => Head::Attention(head),
            (false, None, None) => Head::Pooled,
            _ => unreachable!("conflicting model heads"),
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
        if matches!(self.encoder, Encoder::compact(_)) {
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
        self.head().features(self, input)
    }

    #[cfg(feature = "training")]
    pub(crate) fn forward_frozen(&self, features: Tensor<4>) -> Output {
        self.head().forward(self, features, None)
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
    fn encoder_checkpoint_paths_round_trip() -> Result<()> {
        use ModelTask::{Detect, Tag};
        use burn_store::{BurnpackStore, ModuleSnapshot};

        // Select one historical tensor per family, leaving large weights lazy.
        for &id in ModelId::value_variants() {
            let key = match id.family() {
                Family::Compact => "compact.stages.0.project.conv.weight",
                Family::Ast(_) => "ast.cls_token",
                Family::Cnn6 => "cnn6.mel_norm.gamma",
                Family::MobileNetV1 => "mobilenet.layers.0.conv.weight",
                Family::MobileNetV3 => "fmn.stem.conv.weight",
                Family::Net2d => "net2d.down.0.conv.weight",
                Family::Yolo11 => "yolo11.model_0.conv.weight",
                Family::EfficientNet(_) => "efficientnet.stem.conv.weight",
                Family::EfficientNetV2S => "efficientnet_v2.stem.conv.weight",
                Family::EfficientNetDual => "efficientnet_dual.magnitude_scaling",
            };
            let path = format!("encoder.{key}");
            let task = if id.supports(Tag) { Tag } else { Detect };
            let model = || AudioNet::new(id, task, 2, id.default_input_size(), 0, &Device::flex());
            let mut store = BurnpackStore::from_bytes(None).with_full_path(&path);
            model()?.save_into(&mut store)?;
            assert_eq!(model()?.load_from(&mut store)?.applied, [path], "{id}");
        }
        Ok(())
    }

    #[cfg(feature = "training")]
    #[test]
    fn captured_and_cached_features_reproduce_normal_outputs() -> Result<()> {
        use burn::tensor::Distribution;
        let device = Device::flex();
        for task in [ModelTask::Tag, ModelTask::Segment, ModelTask::Embeddings] {
            let classes = if task == ModelTask::Embeddings { 0 } else { 3 };
            let net = AudioNet::new(ModelId::TinyCnn, task, classes, [33, 37], 0, &device)?;
            let input = Tensor::random([2, 1, 33, 37], Distribution::Default, &device);
            let values = |output| crate::predictor::activated_data(output);
            let expected = values(net.forward(input.clone()))?;
            assert_eq!(
                values(net.forward_with_features(input.clone()).0)?,
                expected
            );
            assert_eq!(
                values(net.forward_frozen(net.frozen_features(input)))?,
                expected
            );
        }
        Ok(())
    }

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
                match (task, output) {
                    (ModelTask::Classify | ModelTask::Tag, Output::Logits(x)) => {
                        assert_eq!(x.dims(), [2, 3])
                    }
                    (ModelTask::Segment, Output::Frames(x)) => assert_eq!(x.dims(), [2, 4, 3]),
                    (ModelTask::Detect, Output::Dense(x)) => assert_eq!(x.dims(), [2, 7, 16, 18]),
                    (ModelTask::Embeddings, Output::Embeddings(x)) => {
                        assert_eq!(x.dims(), [2, id.embedding_dim()]);
                        assert_eq!(net.project(x).unwrap().dims(), [2, 128]);
                    }
                    _ => panic!("{id} returned the wrong output for {task}"),
                }
            }
        }
    }
}
