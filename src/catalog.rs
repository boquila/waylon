use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::fmt;

/// The prediction contract of a trained model.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum ModelTask {
    /// One mutually exclusive class per window.
    Classify,
    /// Independent, potentially simultaneous labels per window.
    Tag,
    /// Localize sound events in time and frequency.
    Detect,
    /// Label time intervals, including simultaneous sounds.
    Segment,
    /// Learn or extract a representation for each window.
    Embeddings,
}

impl fmt::Display for ModelTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ModelTask {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        <Self as ValueEnum>::from_str(name, false)
    }
}

impl ModelTask {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Classify => "classify",
            Self::Tag => "tag",
            Self::Detect => "detect",
            Self::Segment => "segment",
            Self::Embeddings => "embeddings",
        }
    }
}

/// A reusable audio backbone. The task is selected by the dataset or the artifact.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum ModelId {
    /// Three small convolutional stages for fast experiments.
    TinyCnn,
    /// Depthwise separable convolutions with pointwise channel mixing.
    DsCnn,
    /// A small residual network.
    #[serde(rename = "resnet")]
    #[value(name = "resnet")]
    ResNet,
    /// Audio Spectrogram Transformer with three attention heads per block.
    AstTiny,
    /// Audio Spectrogram Transformer with twelve attention heads per block.
    AstBase,
    /// Four 5×5 convolution blocks, temporal max + mean and a dense embedding.
    Cnn6,
    /// Depthwise MobileNet V1 audio encoder with global average pooling.
    #[serde(rename = "mobilenet-v1")]
    #[value(name = "mobilenet-v1")]
    MobileNetV1,
    /// EfficientAT MobileNetV3 at 0.4 width for compact audio tagging.
    Mn04,
    /// Full-width EfficientAT MobileNetV3 with a 1,280-unit hidden layer.
    Mn10,
    /// Frame-wise MobileNetV3 at 0.4 width with a 40 ms output step.
    Fmn04,
    /// Frame-wise MobileNetV3 at full width with a 40 ms output step.
    Fmn10,
    /// Coordinate convolutions, temporal self-attention and a skip decoder.
    Net2d,
    /// Nano three-scale detector on log-floor mel spectrograms.
    #[serde(rename = "yolo11n")]
    #[value(name = "yolo11n")]
    Yolo11n,
    /// Small three-scale detector on log-floor mel spectrograms.
    #[serde(rename = "yolo11s")]
    #[value(name = "yolo11s")]
    Yolo11s,
    /// EfficientNet-B0 with a single input channel.
    #[serde(rename = "efficientnet-b0")]
    #[value(name = "efficientnet-b0")]
    EfficientNetB0,
    /// EfficientNet-B3 with a single input channel.
    #[serde(rename = "efficientnet-b3")]
    #[value(name = "efficientnet-b3")]
    EfficientNetB3,
    /// EfficientNetV2-S with generalized mean pooling and two attention heads.
    #[serde(rename = "efficientnet-v2-s")]
    #[value(name = "efficientnet-v2-s")]
    EfficientNetV2S,
    /// Two-resolution mel input, inverted bottlenecks and a pooled 1024-D vector.
    #[serde(rename = "efficientnet-dual")]
    #[value(name = "efficientnet-dual")]
    EfficientNetDual,
}

impl ModelId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TinyCnn => "tiny-cnn",
            Self::DsCnn => "ds-cnn",
            Self::ResNet => "resnet",
            Self::AstTiny => "ast-tiny",
            Self::AstBase => "ast-base",
            Self::Cnn6 => "cnn6",
            Self::MobileNetV1 => "mobilenet-v1",
            Self::Mn04 => "mn04",
            Self::Mn10 => "mn10",
            Self::Fmn04 => "fmn04",
            Self::Fmn10 => "fmn10",
            Self::Net2d => "net2d",
            Self::Yolo11n => "yolo11n",
            Self::Yolo11s => "yolo11s",
            Self::EfficientNetB0 => "efficientnet-b0",
            Self::EfficientNetB3 => "efficientnet-b3",
            Self::EfficientNetV2S => "efficientnet-v2-s",
            Self::EfficientNetDual => "efficientnet-dual",
        }
    }

    pub fn artifact_filename(self) -> String {
        format!("{self}.bpk")
    }

    pub(crate) const fn is_efficient_at(self) -> bool {
        matches!(self, Self::Mn04 | Self::Mn10)
    }

    pub(crate) const fn is_mobile_v3(self) -> bool {
        self.is_efficient_at() || matches!(self, Self::Fmn04 | Self::Fmn10)
    }

    pub(crate) const fn is_yolo11(self) -> bool {
        matches!(self, Self::Yolo11n | Self::Yolo11s)
    }

    /// Architectures with mixed-precision WGPU inference. EfficientNet
    /// requires a prototype or multi-head classifier in the loaded model.
    pub const fn supports_fp16(self) -> bool {
        matches!(
            self,
            Self::AstBase | Self::EfficientNetB0 | Self::EfficientNetB3 | Self::EfficientNetV2S
        )
    }

    pub const fn supports(self, task: ModelTask) -> bool {
        match self {
            Self::Net2d | Self::Yolo11n | Self::Yolo11s => matches!(task, ModelTask::Detect),
            Self::TinyCnn | Self::DsCnn | Self::ResNet => true,
            _ => !matches!(task, ModelTask::Detect),
        }
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ModelId {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        <Self as ValueEnum>::from_str(name, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
