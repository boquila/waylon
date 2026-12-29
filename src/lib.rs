//! Waylon is a native Rust/Burn toolkit for learning from audio recordings.
//!
//! The same artifact carries the feature extractor, model architecture, ordered
//! output labels and tensor values through training, validation and inference.

pub use anyhow::Result;
pub use burn::tensor::Device;

mod catalog;
pub use catalog::{ModelId, ModelTask};
pub mod audio;
pub use audio::{Audio, AudioInfo, AudioSource, StreamWindow};
pub mod features;
pub mod models;
pub use features::{AudioConfig, Frontend};
mod artifact;
pub use artifact::{ModelSpec, PackedWeights, pack_weights, pack_weights_to};
#[cfg(feature = "onnx")]
pub mod export;
#[cfg(feature = "onnx")]
pub use export::{OnnxExport, OnnxExportOptions, export_onnx};
#[cfg(feature = "training")]
pub mod augmentation;
pub mod dataset;
pub mod metrics;
pub mod plot;
mod results;
#[cfg(feature = "training")]
pub mod training;
pub mod validation;
pub use results::{
    Classification, Detection, Embeddings, PatchEmbeddings, Prediction, WindowEmbedding, event_iou,
};
mod benchmark;
mod postprocess;
pub use benchmark::{BenchmarkOptions, InferenceBenchmark};
mod predictor;
pub use predictor::{Model, PredictOptions, Predictor, WindowOptions, WindowScores};

/// Open the default WGPU device explicitly. CPU constructors always select Flex.
#[cfg(feature = "gpu")]
pub fn default_wgpu_device() -> (Device, String) {
    let device = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    let name = format!("{device:?}");
    (device, name)
}
