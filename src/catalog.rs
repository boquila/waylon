//! Public names are shared by the CLI, dataset manifests and saved models.

use crate::{
    AudioConfig,
    models::{
        Family,
        ast::Variant::{Base, Tiny},
        efficientnet::Variant::{B0, B3},
    },
};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::fmt;

// Keep each spelling in one place, including irregular names such as "resnet".
macro_rules! catalog_enum {
    ($(#[$doc:meta])* pub enum $name:ident {
        $($(#[$help:meta])* $variant:ident = $text:literal,)+
    }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
        pub enum $name {
            $(
                $(#[$help])*
                #[serde(rename = $text)]
                #[value(name = $text)]
                $variant,
            )+
        }

        impl $name {
            /// Stable CLI and artifact spelling.
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $text,)+ }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl std::str::FromStr for $name {
            type Err = String;

            fn from_str(name: &str) -> Result<Self, Self::Err> {
                <Self as ValueEnum>::from_str(name, false)
            }
        }
    };
}

catalog_enum! {
    /// The prediction contract of a trained model.
    pub enum ModelTask {
        /// One mutually exclusive class per window.
        Classify = "classify",
        /// Independent, potentially simultaneous labels per window.
        Tag = "tag",
        /// Localize sound events in time and frequency.
        Detect = "detect",
        /// Label time intervals, including simultaneous sounds.
        Segment = "segment",
        /// Learn or extract a representation for each window.
        Embeddings = "embeddings",
    }
}

impl ModelTask {
    /// One class score vector per window, for classification or tagging.
    pub const fn is_clip_classifier(self) -> bool {
        matches!(self, Self::Classify | Self::Tag)
    }

    /// Validation can select a confidence cutoff by F1 for this task.
    pub const fn supports_threshold_tuning(self) -> bool {
        matches!(self, Self::Tag | Self::Detect | Self::Segment)
    }
}

// A checkpoint's source and available heads are one decision.
enum Download {
    Unavailable,
    Official(&'static [ModelTask]),
    Converted(&'static [ModelTask]),
}

macro_rules! model_catalog {
    ($($(#[$help:meta])* $id:ident = $name:literal => $family:expr, $preset:ident, $download:expr;)+) => {
        catalog_enum! {
            /// A reusable audio backbone. The task is selected by the dataset or the artifact.
            pub enum ModelId { $($(#[$help])* $id = $name,)+ }
        }

        impl ModelId {
            pub(crate) const fn family(self) -> Family {
                match self { $(Self::$id => $family,)+ }
            }

            /// Architecture defaults for training and packing a checkpoint.
            pub fn audio_config(self) -> AudioConfig {
                match self { $(Self::$id => AudioConfig::$preset(),)+ }
            }

            const fn download(self) -> Download {
                match self { $(Self::$id => $download,)+ }
            }
        }
    };
}

use Download::{Converted, Official, Unavailable};
use ModelTask::{Classify, Detect, Embeddings, Segment, Tag};
const CLIP: Download = Official(&[Tag, Classify, Embeddings]);
const FRAME: Download = Official(&[Segment, Embeddings]);
const CLASSIFIER: Download = Converted(&[Classify, Tag, Embeddings]);

model_catalog! {
    /// Three small convolutional stages for fast experiments.
    TinyCnn = "tiny-cnn" => Family::Compact, default, Unavailable;
    /// Depthwise separable convolutions with pointwise channel mixing.
    DsCnn = "ds-cnn" => Family::Compact, default, Unavailable;
    /// A small residual network.
    ResNet = "resnet" => Family::Compact, default, Unavailable;
    /// Audio Spectrogram Transformer with three attention heads per block.
    AstTiny = "ast-tiny" => Family::Ast(Tiny), ast_tiny, Unavailable;
    /// Audio Spectrogram Transformer with twelve attention heads per block.
    AstBase = "ast-base" => Family::Ast(Base), ast, CLIP;
    /// Four 5×5 convolution blocks, temporal max + mean and a dense embedding.
    Cnn6 = "cnn6" => Family::Cnn6, cnn6, Official(&[Tag]);
    /// Depthwise MobileNet V1 audio encoder with global average pooling.
    MobileNetV1 = "mobilenet-v1" => Family::MobileNetV1, mobilenet_v1, CLIP;
    /// EfficientAT MobileNetV3 at 0.4 width for compact audio tagging.
    Mn04 = "mn04" => Family::MobileNetV3, efficient_mel, CLIP;
    /// Full-width EfficientAT MobileNetV3 with a 1,280-unit hidden layer.
    Mn10 = "mn10" => Family::MobileNetV3, efficient_mel, CLIP;
    /// Frame-wise MobileNetV3 at 0.4 width with a 40 ms output step.
    Fmn04 = "fmn04" => Family::MobileNetV3, frame_mel, FRAME;
    /// Frame-wise MobileNetV3 at full width with a 40 ms output step.
    Fmn10 = "fmn10" => Family::MobileNetV3, frame_mel, FRAME;
    /// Coordinate convolutions, temporal self-attention and a skip decoder.
    Net2d = "net2d" => Family::Net2d, net2d, Converted(&[Detect]);
    /// Nano three-scale detector on log-floor mel spectrograms.
    Yolo11n = "yolo11n" => Family::Yolo11, yolo11, Unavailable;
    /// Small three-scale detector on log-floor mel spectrograms.
    Yolo11s = "yolo11s" => Family::Yolo11, yolo11, Converted(&[Detect]);
    /// EfficientNet-B0 with a single input channel.
    EfficientNetB0 = "efficientnet-b0" => Family::EfficientNet(B0), efficientnet_b3, Unavailable;
    /// EfficientNet-B3 with a single input channel.
    EfficientNetB3 = "efficientnet-b3" => Family::EfficientNet(B3), efficientnet_b3, CLASSIFIER;
    /// EfficientNetV2-S with generalized mean pooling and two attention heads.
    EfficientNetV2S = "efficientnet-v2-s" => Family::EfficientNetV2S, efficientnet_v2_s, CLIP;
    /// Two-resolution mel input, inverted bottlenecks and a pooled 1024-D vector.
    EfficientNetDual = "efficientnet-dual" => Family::EfficientNetDual, efficientnet_dual, CLIP;
}

impl ModelId {
    /// The authors' checkpoint and class table are available for download.
    pub const fn has_official_weights(self) -> bool {
        matches!(self.download(), Download::Official(_))
    }

    /// A verified download is available, directly or via a format conversion.
    pub const fn has_pretrained_weights(self) -> bool {
        !self.pretrained_tasks().is_empty()
    }

    /// Downloadable tasks, with the converter default first.
    pub const fn pretrained_tasks(self) -> &'static [ModelTask] {
        match self.download() {
            Download::Official(tasks) | Download::Converted(tasks) => tasks,
            Download::Unavailable => &[],
        }
    }

    /// Default filename for a native model.
    pub fn artifact_filename(self) -> String {
        format!("{self}.bpk")
    }

    pub(crate) const fn is_efficient_at(self) -> bool {
        matches!(self, Self::Mn04 | Self::Mn10)
    }

    pub(crate) const fn is_yolo11(self) -> bool {
        matches!(self.family(), Family::Yolo11)
    }

    /// Architectures with mixed-precision GPU inference. EfficientNet
    /// requires a prototype or multi-head classifier in the loaded model.
    pub const fn supports_fp16(self) -> bool {
        matches!(
            self.family(),
            Family::Ast(Base) | Family::EfficientNet(_) | Family::EfficientNetV2S
        )
    }

    /// Can this architecture train a new head for the task?
    pub const fn supports(self, task: ModelTask) -> bool {
        match self.family() {
            Family::Net2d | Family::Yolo11 => matches!(task, ModelTask::Detect),
            Family::Compact => true,
            _ => !matches!(task, ModelTask::Detect),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_heads_are_supported_by_the_architecture() {
        for &id in ModelId::value_variants() {
            assert!(!id.has_official_weights() || id.has_pretrained_weights());
            for &task in id.pretrained_tasks() {
                assert!(id.supports(task), "{id} cannot run its {task} checkpoint");
            }
        }
    }

    #[test]
    fn cli_and_serialization_names_agree() {
        for &id in ModelId::value_variants() {
            assert_eq!(id.as_str().parse::<ModelId>(), Ok(id));
            assert_eq!(id.to_possible_value().unwrap().get_name(), id.as_str());
            assert_eq!(serde_json::to_value(id).unwrap(), id.as_str());
        }
        for &task in ModelTask::value_variants() {
            assert_eq!(task.as_str().parse::<ModelTask>(), Ok(task));
            assert_eq!(task.to_possible_value().unwrap().get_name(), task.as_str());
            assert_eq!(serde_json::to_value(task).unwrap(), task.as_str());
        }
    }
}
