//! Waylon is a native Rust/Burn toolkit for learning from audio recordings.
//!
//! The same artifact carries the feature extractor, model architecture, ordered
//! output labels and tensor values through training, validation and inference.
//!
//! ```no_run
//! use waylon::Model;
//!
//! # fn main() -> waylon::Result<()> {
//! let model = Model::new("best.bpk")?;
//! let prediction = model.inference("recording.wav")?;
//! for event in prediction.detections().unwrap_or_default() {
//!     println!("{:.3} s  {}", event.start_time, event.class_name);
//! }
//! # Ok(()) }
//! ```
//!
//! [`Predictor`] also accepts mono samples and encoded audio through [`AudioSource`].
//! Use [`Predictor::stream`] for live input and [`Predictor::index`] for repeated searches.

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
mod paths;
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
    Classification, Detection, Embeddings, PatchEmbeddings, Prediction, Segment, WindowEmbedding,
    event_iou,
};
mod benchmark;
mod postprocess;
pub use benchmark::{BenchmarkOptions, InferenceBenchmark};
mod predictor;
pub use predictor::{Model, PredictOptions, Predictor, WindowOptions, WindowScores};
mod live;
pub use live::{LiveStream, WindowPrediction};
mod search;
pub use search::{SearchIndex, SearchMatch, SearchOptions, SearchQuery, recording_paths};

#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
pub use gpu::{GpuInfo, default_wgpu_device, try_cuda_device, try_wgpu_device};
