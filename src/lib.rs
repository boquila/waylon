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
mod import;
mod python;
pub use artifact::{ModelSpec, PackedWeights, pack_weights, pack_weights_to};
pub use import::{ImportOptions, WeightSource, import_weights};
#[cfg(feature = "onnx")]
pub mod export;
#[cfg(feature = "onnx")]
pub use export::{
    ExternalDataPolicy, OnnxData, OnnxExport, OnnxExportOptions, OnnxPrecision, OnnxProfile,
    export_onnx,
};
#[cfg(feature = "training")]
pub mod augmentation;
pub mod dataset;
pub mod metrics;
pub mod plot;
mod results;
pub mod tables;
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
mod live;
pub use live::{LiveStream, WindowPrediction};
mod search;
pub use search::{SearchIndex, SearchMatch, SearchOptions, recording_paths};

#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
pub use gpu::{GpuInfo, default_wgpu_device, try_wgpu_device};
