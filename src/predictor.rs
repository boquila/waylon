use crate::{
    Audio, AudioConfig, AudioInfo, AudioSource, Detection, Device, Embeddings, Frontend, ModelId,
    ModelSpec, ModelTask, PatchEmbeddings, Prediction, Result, WindowEmbedding, artifact,
    features::{FeatureBatch, Framing, RollingFloor},
    models::{AudioNet, Output},
    postprocess::{self, Overlap, Span},
};
use anyhow::{Context, ensure};
use burn::module::Module;
use burn::tensor::{
    Tensor, TensorData,
    activation::{sigmoid, softmax},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    ops::Deref,
    path::{Path, PathBuf},
};

mod aggregate;
mod labels;
mod median;
mod segment;
pub(crate) use aggregate::RecordingScores;
pub(crate) use median::validate_median;
#[cfg(test)]
pub(crate) use segment::Segments;
pub(crate) use segment::{ScoreVisitor, validate_hysteresis};

#[cfg(feature = "training")]
mod validation_cache;
#[cfg(feature = "training")]
pub(crate) use validation_cache::ValidationCache;

/// Thresholds for tags, events and class-aware non-maximum suppression.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictOptions {
    pub confidence: f32,
    pub iou: f32,
}
impl Default for PredictOptions {
    fn default() -> Self {
        Self {
            confidence: 0.25,
            iou: 0.45,
        }
    }
}
impl PredictOptions {
    pub fn validate(self) -> Result<Self> {
        ensure!(
            (0.0..=1.0).contains(&self.confidence),
            "confidence must be in [0,1]"
        );
        ensure!((0.0..=1.0).contains(&self.iou), "IoU must be in [0,1]");
        Ok(self)
    }
}

/// Controls windowing and presentation. The trained sample rate and analysis
/// window are immutable. An inference stride may increase the overlap.
#[derive(Clone, Copy, Debug)]
pub struct WindowOptions {
    /// Maximum number of windows per model forward.
    pub batch: usize,
    /// Window spacing in seconds. Defaults to the artifact's stride.
    pub stride: Option<f32>,
    /// Class results per window. Defaults to five for classification and
    /// all tags above the confidence threshold for multi-label models.
    pub top_k: Option<usize>,
    /// Minimum score to report. Defaults to zero for classification and
    /// the predictor's confidence threshold for tags, events and segments.
    /// Does not filter raw probabilities returned by [`Predictor::visit_scores`].
    pub confidence: Option<f32>,
    /// Smooth each class's stitched segmentation scores with an odd-width
    /// median filter, including for raw score visitors. One disables it.
    pub median_frames: usize,
    /// Extend a segment to adjacent frames at this fraction of the confidence
    /// threshold. One disables hysteresis. Raw scores are unaffected.
    pub hysteresis: f32,
    /// Rank once per recording. Average class scores by window duration or
    /// take the maximum tag scores before applying class and result limits.
    pub aggregate: bool,
    /// Estimate each band's noise floor over the last minute of the source.
    /// Only available with clip framing on the log-floor frontend.
    pub rolling_floor: bool,
    /// Keep up to this many strongest detections per recording after suppression.
    pub max_detections: Option<usize>,
    /// Keep a detection only in the window nearest its time center, before NMS.
    /// Applies to complete recordings, including their first and last windows.
    pub trim_overlap: bool,
    /// Request embeddings regardless of the model's training task.
    pub embeddings: bool,
    /// Include spatial features as well as a pooled embedding.
    pub patch_embeddings: bool,
}
impl WindowOptions {
    fn output_task(self, trained: ModelTask) -> ModelTask {
        if self.embeddings || self.patch_embeddings {
            ModelTask::Embeddings
        } else {
            trained
        }
    }
}

impl Default for WindowOptions {
    fn default() -> Self {
        Self {
            batch: 1,
            stride: None,
            top_k: None,
            confidence: None,
            median_frames: 1,
            hysteresis: 1.,
            aggregate: false,
            rolling_floor: false,
            max_detections: None,
            trim_overlap: false,
            embeddings: false,
            patch_embeddings: false,
        }
    }
}

/// Full class probabilities for an analysis window or a stitched time frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowScores {
    pub start_time: f32,
    pub end_time: f32,
    pub scores: Vec<f32>,
}

/// Convenient CPU entry point. Dereferences to [`Predictor`].
pub struct Model(Predictor);
impl Model {
    pub fn new(checkpoint: impl Into<PathBuf>) -> Result<Self> {
        Predictor::new(checkpoint).map(Self)
    }
    pub fn with_options(checkpoint: impl Into<PathBuf>, options: PredictOptions) -> Result<Self> {
        Predictor::with_options(checkpoint, options).map(Self)
    }
    pub fn new_from_bytes(artifact: impl AsRef<[u8]>) -> Result<Self> {
        Predictor::new_from_bytes(artifact).map(Self)
    }
    pub fn into_predictor(self) -> Predictor {
        self.0
    }
}
impl Deref for Model {
    type Target = Predictor;
    fn deref(&self) -> &Predictor {
        &self.0
    }
}

/// A loaded network, device and reusable feature extractor.
pub struct Predictor {
    pub(crate) net: AudioNet,
    pub(crate) spec: ModelSpec,
    pub(crate) frontend: Frontend,
    pub(crate) device: Device,
    options: PredictOptions,
    report: Report,
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
    graph: Option<std::sync::Arc<crate::gpu::graph::Session>>,
}

// Only independent sigmoid columns can be removed before the forward pass.
// Raw score visitors, embeddings and validation always use the full network.
#[derive(Clone)]
enum Report {
    All,
    Mask(Vec<bool>),
    Columns { ids: Vec<usize>, model: Projection },
}

#[derive(Clone)]
enum Projection {
    Eager(Box<AudioNet>),
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
    Graph(std::sync::Arc<crate::gpu::graph::Session>),
}

impl Report {
    fn mask(&self) -> Option<&[bool]> {
        match self {
            Self::Mask(mask) => Some(mask),
            _ => None,
        }
    }

    fn ids(&self) -> Option<&[usize]> {
        match self {
            Self::Columns { ids, .. } => Some(ids),
            _ => None,
        }
    }
}

/// Live inputs present a sequence of one-window sources that share history.
/// File inputs start a new history for each recording.
enum ReadMode<'a, 'p> {
    Strict,
    Recover,
    Live(&'a mut RollingFloor<'p>, usize),
}

impl Predictor {
    pub fn new(checkpoint: impl Into<PathBuf>) -> Result<Self> {
        Self::with_options(checkpoint, PredictOptions::default())
    }
    pub fn with_options(checkpoint: impl Into<PathBuf>, options: PredictOptions) -> Result<Self> {
        Self::with_options_on_device(checkpoint, Device::flex(), options)
    }
    pub fn new_on_device(checkpoint: impl Into<PathBuf>, device: Device) -> Result<Self> {
        Self::with_options_on_device(checkpoint, device, PredictOptions::default())
    }
    #[cfg(feature = "gpu")]
    pub fn new_on_gpu(checkpoint: impl Into<PathBuf>) -> Result<Self> {
        Self::with_gpu_options(checkpoint, PredictOptions::default())
    }

    #[cfg(feature = "gpu")]
    pub fn with_gpu_options(
        checkpoint: impl Into<PathBuf>,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::with_options_on_device(checkpoint, crate::try_wgpu_device()?.0, options)
    }

    /// Validate model metadata and initialize the default WGPU device.
    #[cfg(feature = "gpu")]
    pub fn prepare_gpu(checkpoint: impl AsRef<Path>) -> Result<String> {
        ModelSpec::from_burnpack(checkpoint)?;
        Ok(crate::try_wgpu_device()?.1.to_string())
    }
    pub fn with_options_on_device(
        checkpoint: impl Into<PathBuf>,
        device: Device,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::load(device, options, |cpu| {
            artifact::load(&checkpoint.into(), cpu)
        })
    }

    /// Load a Burnpack for [embeddings](Self::predict_embeddings) or [search](Self::search).
    /// Validate the complete graph, then discard separate task heads before
    /// device transfer. The resulting task is embeddings. Net2d and YOLO11
    /// keep their integrated detection heads and original task.
    pub fn for_embeddings_on_device(
        checkpoint: impl Into<PathBuf>,
        device: Device,
    ) -> Result<Self> {
        Self::load(device, PredictOptions::default(), |cpu| {
            artifact::load_for(&checkpoint.into(), cpu, artifact::LoadTarget::Embeddings)
        })
    }

    /// Load a Burnpack on CPU, requiring the specified architecture.
    pub fn from_checkpoint(
        model_id: ModelId,
        checkpoint: impl Into<PathBuf>,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::from_checkpoint_on_device(model_id, checkpoint, Device::flex(), options)
    }

    /// Load a Burnpack on an explicit device, rejecting a mismatched architecture.
    pub fn from_checkpoint_on_device(
        model_id: ModelId,
        checkpoint: impl Into<PathBuf>,
        device: Device,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::load(device, options, |cpu| {
            artifact::load_for(
                &checkpoint.into(),
                cpu,
                artifact::LoadTarget::Require(model_id),
            )
        })
    }

    /// Load an exported training artifact, including its labels and frontend.
    pub fn from_trained_artifact(
        model_id: ModelId,
        checkpoint: impl Into<PathBuf>,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::from_checkpoint(model_id, checkpoint, options)
    }

    /// Explicit-device variant of [`Self::from_trained_artifact`].
    pub fn from_trained_artifact_on_device(
        model_id: ModelId,
        checkpoint: impl Into<PathBuf>,
        device: Device,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::from_checkpoint_on_device(model_id, checkpoint, device, options)
    }
    pub fn new_from_bytes(artifact: impl AsRef<[u8]>) -> Result<Self> {
        Self::with_options_from_bytes(artifact, PredictOptions::default())
    }
    pub fn with_options_from_bytes(
        artifact: impl AsRef<[u8]>,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::with_options_from_bytes_on_device(artifact, Device::flex(), options)
    }
    pub fn with_options_from_bytes_on_device(
        artifact: impl AsRef<[u8]>,
        device: Device,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::load(device, options, |cpu| {
            artifact::load_bytes(artifact.as_ref(), cpu)
        })
    }

    fn load(
        device: Device,
        options: PredictOptions,
        read: impl FnOnce(&Device) -> Result<(ModelSpec, AudioNet)>,
    ) -> Result<Self> {
        options.validate()?;
        // Prepare weights on the host before transfer to avoid compiling GPU
        // kernels just to fold each normalization layer once at startup.
        let cpu = Device::flex();
        let (spec, net) = read(&cpu)?;
        let mut predictor = Self::from_parts(spec, net, options, device)?;
        if predictor.device != cpu {
            predictor.net = predictor.net.to_device(&predictor.device);
        }
        Ok(predictor)
    }

    pub(crate) fn from_parts(
        spec: ModelSpec,
        net: AudioNet,
        options: PredictOptions,
        device: Device,
    ) -> Result<Self> {
        let mut predictor = Self::raw(spec, net, options, device)?;
        predictor.net.prepare_for_inference();
        Ok(predictor)
    }

    /// Keep the original module structure when exporting named tensors.
    #[cfg(feature = "onnx")]
    pub(crate) fn for_export(path: &Path) -> Result<Self> {
        let device = Device::flex();
        let (spec, net) = artifact::load(path, &device)?;
        Self::raw(spec, net, PredictOptions::default(), device)
    }

    fn raw(
        spec: ModelSpec,
        net: AudioNet,
        options: PredictOptions,
        device: Device,
    ) -> Result<Self> {
        ensure!(
            !device.is_autodiff(),
            "prediction requires an inference device"
        );
        let frontend = Frontend::new(spec.audio.clone())?;
        Ok(Self {
            net,
            spec,
            frontend,
            options: options.validate()?,
            report: Report::All,
            #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
            graph: None,
            device,
        })
    }

    pub fn model_id(&self) -> ModelId {
        self.spec.architecture
    }

    /// Open the shared, isolated Vulkan device used by [graph replay](Self::with_gpu_graph).
    /// Optional. The first graph session also initializes it on demand.
    pub fn prepare_gpu_graph() -> Result<()> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
        return crate::gpu::graph::prepare();
        #[cfg(not(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm")))))]
        anyhow::bail!("GPU graph replay requires a Vulkan build with --features gpu")
    }

    /// Run repeated batches on a private Vulkan queue. Start with a CPU predictor.
    /// The second consecutive batch of a given shape records its execution graph.
    /// One-off shapes, unsupported captures and patch embeddings use eager WGPU.
    /// Enable mixed precision with `fp16` on [supported models](ModelId::supports_fp16).
    ///
    /// ```no_run
    /// # fn main() -> waylon::Result<()> {
    /// let predictor = waylon::Predictor::new("best.bpk")?.with_gpu_graph(false)?;
    /// let detections = predictor.inference("recording.wav")?;
    /// # Ok(()) }
    /// ```
    pub fn with_gpu_graph(self, fp16: bool) -> Result<Self> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
        return self.start_graph(fp16, crate::gpu::graph::Session::new);
        #[cfg(not(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm")))))]
        {
            let _ = fp16;
            anyhow::bail!("GPU graph replay requires a Vulkan build with --features gpu")
        }
    }

    /// CUDA replay for the single-model CLI. Use normal CUDA inference for
    /// applications that also share the device with other GPU work.
    ///
    /// # Safety
    /// The caller must guarantee exclusive use of the first visible CUDA
    /// device within this process, from entry until this predictor and all
    /// predictors sharing its session have been dropped. There must be no
    /// pending submissions on entry or concurrent use by other CUDA clients.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    #[doc(hidden)]
    pub unsafe fn with_exclusive_cuda_graph(self, fp16: bool) -> Result<Self> {
        self.start_graph(fp16, |net, fp16| {
            // SAFETY: the caller guarantees exclusivity for the session lifetime.
            unsafe { crate::gpu::graph::Session::new_cuda(net, fp16) }
        })
    }

    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
    fn start_graph(
        mut self,
        fp16: bool,
        create: impl FnOnce(&AudioNet, bool) -> Result<crate::gpu::graph::Session>,
    ) -> Result<Self> {
        ensure!(
            !fp16 || self.model_id().supports_fp16(),
            "FP16 inference is unavailable for {}",
            self.model_id()
        );
        ensure!(
            self.device == Device::flex() && self.graph.is_none(),
            "start GPU graph replay from a CPU predictor"
        );
        self.graph = Some(std::sync::Arc::new(create(&self.net, fp16)?));
        if let Some(ids) = self.report.ids() {
            self.report = self.project(ids.to_vec());
        }
        Ok(self)
    }

    // Graph sessions retain the host model but can change the encoder's
    // precision on upload. Inspect the same parameters that produce embeddings.
    pub(crate) fn with_encoder<R>(&self, inspect: impl FnOnce(&crate::models::Encoder) -> R) -> R {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
        if let Some(graph) = &self.graph {
            return graph.with_encoder(inspect);
        }
        inspect(&self.net.encoder)
    }

    /// Successful executions of the captured GPU graph, shared across threshold changes.
    pub fn graph_replays(&self) -> u64 {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
        if let Some(graph) = &self.graph {
            let projected = match &self.report {
                Report::Columns {
                    model: Projection::Graph(session),
                    ..
                } => session.replays(),
                _ => 0,
            };
            return graph.replays() + projected;
        }
        0
    }

    /// Use FP16 for AST-Base attention and projections, or the large
    /// EfficientNet prototype and multi-head classifiers. Convolutions,
    /// normalization, residuals and public outputs stay in FP32.
    /// Requires WGPU or CUDA with FP16 arithmetic. The Burnpack is unchanged.
    pub fn with_fp16(self) -> Result<Self> {
        ensure!(
            self.model_id().supports_fp16(),
            "FP16 inference is unavailable for {}",
            self.model_id()
        );
        #[cfg(not(feature = "gpu"))]
        anyhow::bail!("FP16 inference requires WGPU, build with --features gpu");
        #[cfg(feature = "gpu")]
        {
            #[cfg(not(any(target_os = "macos", target_family = "wasm")))]
            ensure!(
                self.graph.is_none(),
                "choose mixed precision with with_gpu_graph(true)"
            );
            let mut predictor = self;
            predictor.net.prepare_fp16(&predictor.device)?;
            if let Some(ids) = predictor.report.ids() {
                predictor.report = predictor.project(ids.to_vec());
            }
            Ok(predictor)
        }
    }

    /// Thresholds used for tagging and detection.
    pub const fn options(&self) -> PredictOptions {
        self.options
    }
    /// Reuse the operating point chosen on the validation split. Tags use the
    /// maximum over all windows. The batch size remains under caller control.
    ///
    /// ```no_run
    /// # fn main() -> waylon::Result<()> {
    /// let model = waylon::Model::new("best.bpk")?;
    /// let (predictor, windows) = model.at_best_f1()?;
    /// let prediction = predictor.inference_with("recording.wav", windows)?;
    /// # Ok(()) }
    /// ```
    pub fn at_best_f1(&self) -> Result<(Self, WindowOptions)> {
        let settings = self.spec.best_f1_settings()?;
        let predictor = self.with_thresholds(settings.thresholds())?;
        let windows = WindowOptions {
            aggregate: self.task() == ModelTask::Tag,
            ..settings.postprocessing()
        };
        Ok((predictor, windows))
    }
    /// Share the loaded tensors while changing postprocessing thresholds.
    pub fn with_thresholds(&self, options: PredictOptions) -> Result<Self> {
        Ok(Self {
            spec: self.spec.clone(),
            frontend: self.frontend.clone(),
            net: self.net.clone(),
            options: options.validate()?,
            report: self.report.clone(),
            #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
            graph: self.graph.clone(),
            device: self.device.clone(),
        })
    }

    /// Report only these exact names before ranking or limiting detections.
    /// Replaces any previous selection and keeps the original class IDs.
    /// Tags and segments compute only the selected outputs. Floating-point
    /// rounding may differ slightly from the full-width projection.
    /// Raw scores, embeddings and validation are unaffected.
    pub fn with_classes(&self, names: impl IntoIterator<Item = impl AsRef<str>>) -> Result<Self> {
        ensure!(
            self.task() != ModelTask::Embeddings,
            "embedding models have no classes"
        );
        let ids = self.class_ids(names)?;
        Ok(self.with_thresholds(self.options)?.with_class_ids(&ids))
    }

    /// Replace the selection using IDs already checked by [`Self::class_ids`].
    pub(crate) fn with_class_ids(mut self, ids: &[usize]) -> Self {
        if ids.len() == self.class_names().len() {
            return self.all_classes();
        }
        if matches!(self.task(), ModelTask::Tag | ModelTask::Segment) {
            let mut ids = ids.to_vec();
            ids.sort_unstable(); // Original IDs break score ties.
            self.report = self.project(ids);
            return self;
        }
        let mut selected = vec![false; self.class_names().len()];
        for &id in ids {
            selected[id] = true;
        }
        self.report = Report::Mask(selected);
        self
    }

    fn project(&self, ids: Vec<usize>) -> Report {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
        if let Some(graph) = &self.graph {
            let model = Projection::Graph(std::sync::Arc::new(graph.select_classes(&ids)));
            return Report::Columns { ids, model };
        }
        let mut net = self.net.clone();
        net.select_classes(&ids);
        Report::Columns {
            ids,
            model: Projection::Eager(Box::new(net)),
        }
    }

    /// Clear the selection made by [`Self::with_classes`].
    pub fn all_classes(mut self) -> Self {
        self.report = Report::All;
        self
    }

    pub(crate) fn class_ids(
        &self,
        names: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<Vec<usize>> {
        let lookup = artifact::class_indices(&self.spec.class_names);
        let mut seen = HashSet::new();
        let mut ids = Vec::new();
        for name in names {
            let name = name.as_ref();
            let &id = lookup
                .get(name)
                .with_context(|| format!("unknown class {name:?}"))?;
            ensure!(seen.insert(id), "duplicate class {name:?}");
            ids.push(id);
        }
        ensure!(!ids.is_empty(), "provide at least one class name");
        Ok(ids)
    }

    pub fn task(&self) -> ModelTask {
        self.spec.task
    }
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    pub fn audio_config(&self) -> &AudioConfig {
        &self.spec.audio
    }
    pub fn class_names(&self) -> &[String] {
        &self.spec.class_names
    }
    pub fn input_size(&self) -> [usize; 2] {
        [self.spec.audio.n_bins, self.spec.audio.frames()]
    }

    /// Accept a path, encoded bytes, or borrowed/owned mono [`Audio`].
    pub fn inference<'a>(&self, source: impl Into<AudioSource<'a>>) -> Result<Prediction> {
        self.inference_with(source, WindowOptions::default())
    }

    pub fn inference_with<'a>(
        &self,
        source: impl Into<AudioSource<'a>>,
        options: WindowOptions,
    ) -> Result<Prediction> {
        Ok(self.inference_with_info(source, options)?.0)
    }

    /// Predict while retaining the source sample counts from the same decode.
    pub fn inference_with_info<'a>(
        &self,
        source: impl Into<AudioSource<'a>>,
        options: WindowOptions,
    ) -> Result<(Prediction, AudioInfo)> {
        self.inference_batch_with_info([source], options)?
            .pop()
            .context("missing prediction for recording")
    }

    /// Predict in input order. A forward pass can combine up to
    /// [`WindowOptions::batch`] windows from different recordings.
    pub fn inference_batch<'a, I>(
        &self,
        sources: I,
        options: WindowOptions,
    ) -> Result<Vec<Prediction>>
    where
        I: IntoIterator<IntoIter: ExactSizeIterator, Item: Into<AudioSource<'a>>>,
    {
        Ok(self
            .inference_batch_with_info(sources, options)?
            .into_iter()
            .map(|(prediction, _)| prediction)
            .collect())
    }

    /// Like [`Self::inference_batch`], retaining each source's original rate
    /// and sample count. Suppression and embedding means are per recording.
    pub fn inference_batch_with_info<'a, I>(
        &self,
        sources: I,
        options: WindowOptions,
    ) -> Result<Vec<(Prediction, AudioInfo)>>
    where
        I: IntoIterator<IntoIter: ExactSizeIterator, Item: Into<AudioSource<'a>>>,
    {
        self.infer_batch(
            sources.into_iter().map(Into::into),
            options,
            ReadMode::Strict,
        )?
        .into_iter()
        .collect()
    }

    /// Return one result per input, keeping the other recordings when a
    /// source cannot be opened, decoded or resampled. Invalid options and
    /// model errors still fail the batch. Each recording is read only once.
    pub fn inference_batch_results<'a, I>(
        &self,
        sources: I,
        options: WindowOptions,
    ) -> Result<Vec<Result<(Prediction, AudioInfo)>>>
    where
        I: IntoIterator<IntoIter: ExactSizeIterator, Item: Into<AudioSource<'a>>>,
    {
        self.infer_batch(
            sources.into_iter().map(Into::into),
            options,
            ReadMode::Recover,
        )
    }

    pub(crate) fn stream_batch<'a, 'p>(
        &'p self,
        sources: impl ExactSizeIterator<Item = AudioSource<'a>>,
        options: WindowOptions,
        floor: Option<&mut RollingFloor<'p>>,
        start: usize,
    ) -> Result<Vec<Prediction>> {
        let mode = floor.map_or(ReadMode::Strict, |floor| ReadMode::Live(floor, start));
        self.infer_batch(sources, options, mode)?
            .into_iter()
            .map(|row| row.map(|(prediction, _)| prediction))
            .collect()
    }

    fn infer_batch<'a, 'p>(
        &'p self,
        sources: impl ExactSizeIterator<Item = AudioSource<'a>>,
        options: WindowOptions,
        read_mode: ReadMode<'_, 'p>,
    ) -> Result<BatchPredictions> {
        let task = options.output_task(self.task());
        ensure!(
            !options.aggregate || task.is_clip_classifier(),
            "aggregation requires classification or tagging scores"
        );
        ensure!(
            options.confidence.is_none() || task != ModelTask::Embeddings,
            "embeddings have no confidence scores"
        );
        match task {
            ModelTask::Classify | ModelTask::Tag => self.infer_labels(sources, options, read_mode),
            ModelTask::Segment => self.infer_segments(sources, options, read_mode),
            ModelTask::Embeddings => {
                let mut windows = vec![Vec::new(); sources.len()];
                let info =
                    self.visit_embedding_sources(sources, options, read_mode, |id, window| {
                        windows[id].push(window);
                        Ok(())
                    })?;
                finish_batch(info, windows, |windows, _| {
                    Ok(Prediction::Embeddings(Embeddings::from_windows(windows)))
                })
            }
            ModelTask::Detect => {
                let mut events = vec![Vec::new(); sources.len()];
                let threshold = options.confidence.unwrap_or(self.options.confidence);
                let info = self.visit_sources(sources, options, read_mode, |batch, tensor| {
                    let raw = self.forward_data(tensor, task)?;
                    let [_, c, h, w]: [usize; 4] = raw.shape().as_slice().try_into()?;
                    let data = data_values(raw)?;
                    for (span, map) in batch.iter().zip(data.chunks_exact(c * h * w)) {
                        events[span.recording].extend(postprocess::decode_window(
                            map,
                            [h, w],
                            &self.spec,
                            threshold,
                            self.report.mask(),
                            Some(*span),
                        ));
                    }
                    Ok(())
                })?;
                finish_batch(info, events, |events, _| {
                    Ok(Prediction::Detections(postprocess::nms(
                        events,
                        self.options.iou,
                        self.spec.audio.window_size,
                        options.max_detections,
                    )))
                })
            }
        }
    }

    fn embedding_batch(
        &self,
        batch: &[Span],
        tensor: TensorData,
        patches: bool,
        mut visit: impl FnMut(usize, WindowEmbedding) -> Result<()>,
    ) -> Result<()> {
        let (features, patches) = if patches {
            let (spatial, features) = self.patches_data(tensor)?;
            let [_, c, h, w]: [usize; 4] = spatial.shape().as_slice().try_into()?;
            (features, Some(([c, h, w], data_values(spatial)?)))
        } else {
            (self.forward_data(tensor, ModelTask::Embeddings)?, None)
        };
        let dim = features.shape()[1];
        let data = data_values(features)?;
        for (i, (span, row)) in batch.iter().zip(data.chunks_exact(dim)).enumerate() {
            let patch_embeddings = patches.as_ref().map(|(shape, all)| {
                let size = shape.iter().product::<usize>();
                PatchEmbeddings {
                    shape: *shape,
                    values: all[i * size..(i + 1) * size].to_vec(),
                }
            });
            visit(
                span.recording,
                WindowEmbedding {
                    start_time: span.start,
                    end_time: span.end,
                    embedding: row.to_vec(),
                    patch_embeddings,
                },
            )?;
        }
        Ok(())
    }

    /// Visit each pooled embedding, optionally with its spatial feature map.
    /// Memory usage stays bounded by the batch size when the callback consumes
    /// each result immediately. Any model can supply embeddings.
    pub fn visit_embeddings<'a>(
        &self,
        source: impl Into<AudioSource<'a>>,
        options: WindowOptions,
        mut visit: impl FnMut(WindowEmbedding) -> Result<()>,
    ) -> Result<AudioInfo> {
        self.visit_embeddings_batch([source], options, |_, window| visit(window))
            .map(|info| info[0])
    }

    /// Like [`Self::visit_embeddings`], filling batches across recordings.
    /// The callback receives the source index and a window in source time.
    /// Both visits and returned metadata follow the input order.
    pub fn visit_embeddings_batch<'a, I>(
        &self,
        sources: I,
        options: WindowOptions,
        visit: impl FnMut(usize, WindowEmbedding) -> Result<()>,
    ) -> Result<Vec<AudioInfo>>
    where
        I: IntoIterator<IntoIter: ExactSizeIterator, Item: Into<AudioSource<'a>>>,
    {
        self.visit_embedding_sources(
            sources.into_iter().map(Into::into),
            options,
            ReadMode::Strict,
            visit,
        )?
        .into_iter()
        .collect()
    }

    /// Like [`Self::visit_embeddings_batch`], but isolate source decoding errors.
    /// Discard windows already visited for any failed source. Model and callback
    /// errors still stop the entire batch.
    pub fn visit_embeddings_batch_results<'a, I>(
        &self,
        sources: I,
        options: WindowOptions,
        visit: impl FnMut(usize, WindowEmbedding) -> Result<()>,
    ) -> Result<Vec<Result<AudioInfo>>>
    where
        I: IntoIterator<IntoIter: ExactSizeIterator, Item: Into<AudioSource<'a>>>,
    {
        self.visit_embedding_sources(
            sources.into_iter().map(Into::into),
            options,
            ReadMode::Recover,
            visit,
        )
    }

    fn visit_embedding_sources<'a, 'p>(
        &'p self,
        sources: impl ExactSizeIterator<Item = AudioSource<'a>>,
        mut options: WindowOptions,
        mode: ReadMode<'_, 'p>,
        mut visit: impl FnMut(usize, WindowEmbedding) -> Result<()>,
    ) -> Result<Vec<Result<AudioInfo>>> {
        options.embeddings = true;
        self.visit_sources(sources, options, mode, |batch, tensor| {
            self.embedding_batch(batch, tensor, options.patch_embeddings, &mut visit)
        })
    }

    /// Return every class score, without top-k or confidence filtering.
    pub fn predict_scores<'a>(
        &self,
        source: impl Into<AudioSource<'a>>,
        options: WindowOptions,
    ) -> Result<Vec<WindowScores>> {
        let mut rows = Vec::new();
        self.visit_scores(source, options, |start_time, end_time, scores| {
            rows.push(WindowScores {
                start_time,
                end_time,
                scores: scores.to_vec(),
            });
            Ok(())
        })?;
        Ok(rows)
    }

    /// Visit classification windows, tagging windows or time segmentation frames
    /// in chronological order. Overlapping segment windows split at the midpoint.
    ///
    /// The callback receives the real start and end times in seconds and a
    /// slice of all probabilities in [`Self::class_names`] order. The slice
    /// borrows the current batch, so long recordings need no history of
    /// window outputs. A callback error stops inference immediately.
    pub fn visit_scores<'a>(
        &self,
        source: impl Into<AudioSource<'a>>,
        options: WindowOptions,
        mut visit: impl FnMut(f32, f32, &[f32]) -> Result<()>,
    ) -> Result<()> {
        self.visit_scores_batch([source], options, |_, start, end, row| {
            visit(start, end, row)
        })
    }

    /// Like [`Self::visit_scores`], streaming windows across recordings.
    /// The callback also receives each source's zero-based input index.
    /// Windows arrive in input order, then chronological order within each source.
    pub fn visit_scores_batch<'a, I>(
        &self,
        sources: I,
        options: WindowOptions,
        visit: impl FnMut(usize, f32, f32, &[f32]) -> Result<()>,
    ) -> Result<()>
    where
        I: IntoIterator<IntoIter: ExactSizeIterator, Item: Into<AudioSource<'a>>>,
    {
        self.visit_score_sources(
            &Report::All,
            sources.into_iter().map(Into::into),
            options,
            ReadMode::Strict,
            visit,
        )
        .map(drop)
    }

    /// Like [`Self::visit_scores_batch`], but isolate source decoding errors.
    /// Discard rows already visited for any failed source. Model and callback
    /// errors still stop the entire batch.
    pub fn visit_scores_batch_results<'a, I>(
        &self,
        sources: I,
        options: WindowOptions,
        visit: impl FnMut(usize, f32, f32, &[f32]) -> Result<()>,
    ) -> Result<Vec<Result<AudioInfo>>>
    where
        I: IntoIterator<IntoIter: ExactSizeIterator, Item: Into<AudioSource<'a>>>,
    {
        self.visit_score_sources(
            &Report::All,
            sources.into_iter().map(Into::into),
            options,
            ReadMode::Recover,
            visit,
        )
    }

    fn forward_data(&self, input: TensorData, task: ModelTask) -> Result<TensorData> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
        if let Some(graph) = &self.graph {
            return graph.forward(input, task);
        }
        let tensor = Tensor::from_data(input, &self.device);
        activated_data(forward_activated(&self.net, tensor, task))
    }

    // Retrieval uses the same precision and graph as embedding inference.
    // Eager WGPU can keep the vectors on device for the similarity matrix.
    #[cfg(feature = "training")]
    pub(crate) fn embedding_tensor(&self, input: TensorData) -> Result<Tensor<2>> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
        if let Some(graph) = &self.graph {
            let features = graph.forward(input, ModelTask::Embeddings)?;
            return Ok(Tensor::from_data(features, &self.device));
        }
        Ok(self
            .net
            .encoder
            .forward(Tensor::from_data(input, &self.device)))
    }

    fn patches_data(&self, input: TensorData) -> Result<(TensorData, TensorData)> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
        if let Some(graph) = &self.graph {
            return graph.patches(input);
        }
        let (spatial, pooled) = self
            .net
            .encoder
            .encode(Tensor::from_data(input, &self.device));
        Ok((spatial.try_into_data()?, pooled.try_into_data()?))
    }

    pub fn predict_embeddings<'a>(
        &self,
        source: impl Into<AudioSource<'a>>,
        patch_embeddings: bool,
    ) -> Result<Embeddings> {
        let Prediction::Embeddings(e) = self.inference_with(
            source,
            WindowOptions {
                embeddings: true,
                patch_embeddings,
                ..Default::default()
            },
        )?
        else {
            unreachable!()
        };
        Ok(e)
    }

    pub fn predict(&self, audio: &Audio) -> Result<Vec<Detection>> {
        match self.inference(audio)? {
            Prediction::Detections(list) => Ok(list),
            _ => anyhow::bail!("expected an event detector"),
        }
    }

    /// Batch as many windows per forward pass as there are recordings.
    /// Use [`Self::inference_batch`] to specify a different batch size.
    pub fn predict_batch(&self, recordings: &[Audio]) -> Result<Vec<Vec<Detection>>> {
        ensure!(
            recordings.is_empty() || self.task() == ModelTask::Detect,
            "expected an event detector"
        );
        self.typed_batch(recordings, |prediction| match prediction {
            Prediction::Detections(events) => events,
            _ => unreachable!("checked detector task"),
        })
    }

    fn typed_batch<T>(
        &self,
        recordings: &[Audio],
        unpack: impl Fn(Prediction) -> Vec<T>,
    ) -> Result<Vec<Vec<T>>> {
        let options = WindowOptions {
            batch: recordings.len().max(1),
            ..Default::default()
        };
        Ok(self
            .inference_batch(recordings, options)?
            .into_iter()
            .map(unpack)
            .collect())
    }

    pub fn predict_path(&self, path: impl AsRef<Path>) -> Result<(Audio, Vec<Detection>)> {
        let audio = Audio::from_file(path)?;
        let result = self.predict(&audio)?;
        Ok((audio, result))
    }

    pub(crate) fn window_stride(&self, options: WindowOptions) -> Result<usize> {
        let task = options.output_task(self.task());
        validate_median(task, options.median_frames)?;
        validate_hysteresis(task, options.hysteresis)?;
        ensure!(
            options
                .confidence
                .is_none_or(|value| (0.0..=1.0).contains(&value)),
            "confidence threshold must be between 0 and 1"
        );
        ensure!(
            options.batch > 0 && options.top_k != Some(0) && options.max_detections != Some(0),
            "batch size, top-k and max-detections must be positive"
        );
        ensure!(
            !options.trim_overlap || task == ModelTask::Detect,
            "--trim-overlap requires detection output"
        );
        let cfg = self.audio_config();
        let stride = options
            .stride
            .map(|s| (f64::from(s) * f64::from(cfg.sample_rate)).round() as usize)
            .unwrap_or_else(|| cfg.stride_samples());
        crate::audio::validate_window(cfg.window_samples(), stride)?;
        if options.rolling_floor {
            ensure!(
                cfg.framing == Framing::Clip,
                "a rolling noise floor requires the log-floor clip preset"
            );
            ensure!(
                stride.is_multiple_of(cfg.hop_length),
                "the rolling noise floor needs a stride aligned to the spectrogram hop. Try 1.5 seconds"
            );
        }
        Ok(stride)
    }

    #[cfg(any(feature = "training", test))]
    fn visit<'a>(
        &self,
        sources: impl ExactSizeIterator<Item = AudioSource<'a>>,
        options: WindowOptions,
        mut action: impl FnMut(&[Span], Tensor<4>) -> Result<()>,
    ) -> Result<Vec<AudioInfo>> {
        self.visit_sources(sources, options, ReadMode::Strict, |spans, input| {
            action(spans, Tensor::from_data(input, &self.device))
        })?
        .into_iter()
        .collect()
    }

    fn visit_sources<'a, 'p>(
        &'p self,
        sources: impl ExactSizeIterator<Item = AudioSource<'a>>,
        options: WindowOptions,
        mut mode: ReadMode<'_, 'p>,
        mut action: impl FnMut(&[Span], TensorData) -> Result<()>,
    ) -> Result<Vec<Result<AudioInfo>>> {
        let stride = self.window_stride(options)?;
        let cfg = self.audio_config();
        let shared = cfg.window_samples() - stride;
        let overlap = match self.task() {
            ModelTask::Segment => Overlap::Frames(shared),
            ModelTask::Detect if options.trim_overlap => Overlap::Centers(shared),
            _ => Overlap::Keep,
        };
        let mut spans = Vec::new();
        let mut features = FeatureBatch::new(&self.frontend, options.batch);
        let mut flush = |spans: &mut Vec<Span>, features: &mut FeatureBatch<'_>| -> Result<()> {
            if !spans.is_empty() {
                action(spans, features.take()?)?;
                spans.clear();
            }
            Ok(())
        };
        let grouped = sources.len() > 1;
        let mut infos = Vec::with_capacity(sources.len());
        for (recording, source) in sources.enumerate() {
            let mut local;
            let (mut floor, offset) = match &mut mode {
                ReadMode::Live(floor, start) => (Some(&mut **floor), *start + recording * stride),
                _ if options.rolling_floor => {
                    local = self.frontend.rolling_floor()?;
                    (Some(&mut local), 0)
                }
                _ => (None, 0),
            };
            // A callback can process windows from several sources. Only an
            // error from the individual decoder can be isolated safely.
            let mut in_callback = false;
            let info =
                source.visit_windows(cfg.sample_rate, cfg.window_samples(), stride, |window| {
                    in_callback = true;
                    if let Some(floor) = &mut floor {
                        features.push_features(
                            floor.extract(offset + window.start_sample, window.samples)?,
                        )?;
                    } else {
                        features.push(window.samples)?;
                    }
                    spans.push(Span::new(recording, window, cfg, overlap));
                    if spans.len() == options.batch {
                        flush(&mut spans, &mut features)?;
                    }
                    in_callback = false;
                    Ok(())
                });
            let info = if grouped {
                info.with_context(|| format!("processing recording {}", recording + 1))
            } else {
                info
            };
            if matches!(mode, ReadMode::Recover) && !in_callback {
                infos.push(info);
            } else {
                infos.push(Ok(info?));
            }
        }
        flush(&mut spans, &mut features)?;
        Ok(infos)
    }
}

type BatchPredictions = Vec<Result<(Prediction, AudioInfo)>>;

// Only finalize successful recordings. A late decoder error can leave
// partial windows in a row, but they must never escape as a prediction.
fn finish_batch<T>(
    info: Vec<Result<AudioInfo>>,
    rows: Vec<T>,
    finish: impl Fn(T, AudioInfo) -> Result<Prediction>,
) -> Result<BatchPredictions> {
    debug_assert_eq!(info.len(), rows.len());
    let mut predictions = Vec::with_capacity(rows.len());
    for (info, row) in info.into_iter().zip(rows) {
        predictions.push(match info {
            Ok(info) => Ok((finish(row, info)?, info)),
            Err(error) => Err(error),
        });
    }
    Ok(predictions)
}

pub(crate) fn forward_activated(net: &AudioNet, input: Tensor<4>, task: ModelTask) -> Output {
    if task == ModelTask::Embeddings {
        Output::Embeddings(net.encoder.forward(input))
    } else {
        activate(net.forward(input), task)
    }
}

impl ModelTask {
    /// Clip and frame logits use the same activation in inference and ONNX verification.
    pub(crate) fn probabilities<const D: usize>(self, logits: Tensor<D>) -> Tensor<D> {
        match self {
            Self::Classify => softmax(logits, 1),
            Self::Tag | Self::Segment => sigmoid(logits),
            Self::Detect | Self::Embeddings => unreachable!("expected label logits"),
        }
    }
}

fn activate(output: Output, task: ModelTask) -> Output {
    match output {
        Output::Logits(x) => Output::Logits(task.probabilities(x)),
        Output::Frames(x) => Output::Frames(task.probabilities(x)),
        other => other,
    }
}

pub(crate) fn activated_data(output: Output) -> Result<TensorData> {
    Ok(match output {
        Output::Logits(x) | Output::Embeddings(x) => x.try_into_data()?,
        Output::Frames(x) => x.try_into_data()?,
        Output::Dense(x) => x.try_into_data()?,
    })
}

#[cfg(any(feature = "training", feature = "onnx"))]
pub(crate) fn values<const D: usize>(x: Tensor<D>) -> Result<Vec<f32>> {
    data_values(x.try_into_data()?)
}

fn data_values(data: TensorData) -> Result<Vec<f32>> {
    let values = data
        .try_into_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("reading model output: {e:?}"))?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "non-finite model output"
    );
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_sigmoid_heads_are_narrow_and_keep_original_ids() -> Result<()> {
        use burn::module::Param;
        for task in [ModelTask::Tag, ModelTask::Segment] {
            let device = Device::flex();
            let spec = ModelSpec::new(
                ModelId::TinyCnn,
                task,
                ["a", "b", "c", "d"].map(String::from).to_vec(),
            );
            let mut net = spec.init(&device)?;
            let head = net.classifier.as_mut().unwrap();
            head.weight = Param::from_tensor(Tensor::zeros(head.weight.dims(), &device));
            head.bias = Some(Param::from_data([1., 0., 1., 0.], &device));
            let full = Predictor::from_parts(spec, net, Default::default(), device)?;
            let selected = full.with_classes(["a"])?.with_classes(["d", "b"])?;
            let Report::Columns {
                ids,
                model: Projection::Eager(model),
            } = &selected.report
            else {
                panic!("expected a projected head")
            };
            assert_eq!(ids, &[1, 3]);
            assert_eq!(model.classifier.as_ref().unwrap().weight.dims()[1], 2);
            let audio = Audio::new(vec![0.; 20_000], 16_000)?;
            let options = WindowOptions {
                confidence: Some(0.5),
                aggregate: task == ModelTask::Tag,
                median_frames: if task == ModelTask::Segment { 3 } else { 1 },
                ..Default::default()
            };
            let reported: Vec<_> = match selected.inference_with(&audio, options)? {
                Prediction::Tags(rows) => rows.into_iter().map(|r| r.class_id).collect(),
                Prediction::Segments(rows) => rows.into_iter().map(|r| r.class_id).collect(),
                _ => unreachable!(),
            };
            assert_eq!(reported, [1, 3]);
            assert_eq!(
                selected.predict_scores(&audio, options)?,
                full.predict_scores(&audio, options)?
            );
        }
        Ok(())
    }

    #[test]
    fn trim_overlap_assigns_ties_to_the_later_window_and_keeps_real_edges() -> Result<()> {
        let spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Detect, vec!["a".into()]);
        let device = Device::flex();
        let net = spec.init(&device)?;
        let predictor = Predictor::from_parts(spec, net, PredictOptions::default(), device)?;
        let options = WindowOptions {
            stride: Some(0.5),
            batch: 2,
            trim_overlap: true,
            ..Default::default()
        };
        assert!(predictor.stream(options).is_err());
        let pcm = vec![0.; 24_001];
        let source = |n| AudioSource::mono(&pcm[..n], 16_000);
        assert!(
            predictor
                .visit_embeddings(source(16_000), options, |_| Ok(()))
                .is_err()
        );
        let collect = |options| -> Result<_> {
            let mut rows = std::array::from_fn::<_, 3, _>(|_| Vec::new());
            // End exactly on a single window, on two windows, and one sample later.
            let input = [source(16_000), source(24_000), source(24_001)];
            predictor.visit(input.into_iter(), options, |spans, _| {
                for &span in spans {
                    let hit = |id, start_time, end_time| Detection {
                        class_id: 10 * (span.start * 2.) as usize + id,
                        class_name: String::new(),
                        confidence: 1.,
                        start_time,
                        end_time,
                        low_freq: 1.,
                        high_freq: 2.,
                    };
                    let mut hits = vec![
                        hit(0, 0., 0.125),
                        hit(1, 0.125, 0.375),
                        hit(2, 0.625, 0.875),
                        hit(3, 0.875, 1.),
                    ];
                    hits.retain_mut(|hit| span.place(hit));
                    rows[span.recording].extend(hits);
                }
                Ok(())
            })?;
            Ok(rows.map(|r| r.into_iter().map(|d| d.class_id).collect::<Vec<_>>()))
        };
        let trimmed = collect(options)?;
        assert_eq!(trimmed[0], [0, 1, 2, 3]);
        assert_eq!(trimmed[1], [0, 1, 11, 12, 13]);
        assert_eq!(trimmed[2], [0, 1, 11, 21]);
        assert_eq!(
            trimmed,
            collect(WindowOptions {
                batch: 1,
                ..options
            })?
        );
        let all = collect(WindowOptions {
            trim_overlap: false,
            ..options
        })?;
        assert_eq!(all[1], [0, 1, 2, 3, 10, 11, 12, 13]);
        let adjacent = WindowOptions {
            stride: Some(1.),
            ..options
        };
        assert_eq!(
            collect(adjacent)?,
            collect(WindowOptions {
                trim_overlap: false,
                ..adjacent
            })?
        );
        Ok(())
    }

    #[test]
    fn rolling_floor_survives_live_chunks_and_resets_between_recordings() -> Result<()> {
        let device = Device::flex();
        let mut spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Embeddings, vec![]);
        spec.audio = AudioConfig::yolo11();
        let rate = spec.audio.sample_rate;
        let net = spec.init(&device)?;
        let predictor = Predictor::from_parts(spec, net, PredictOptions::default(), device)?;
        let options = WindowOptions {
            rolling_floor: true,
            batch: 2,
            ..Default::default()
        };
        assert!(
            predictor
                .stream(WindowOptions {
                    stride: Some(0.8),
                    ..options
                })
                .is_err()
        );
        // Quiet opening, abrupt gain change, and a final partial window.
        let samples: Vec<_> = (0..168_101u32)
            .map(|i| {
                let noise = i.wrapping_mul(3_073_515_841) as i32 as f32 / i32::MAX as f32;
                noise * if i < 96_000 { 0.001 } else { 0.8 }
            })
            .collect();
        let first = &samples[..96_000];
        let references = predictor.inference_batch(
            [
                AudioSource::mono(&samples, rate),
                AudioSource::mono(first, rate),
            ],
            options,
        )?;
        let expected = &references[0].embeddings().unwrap().windows;
        let close = |a: &WindowEmbedding, b: &WindowEmbedding| {
            assert_eq!((a.start_time, a.end_time), (b.start_time, b.end_time));
            for (x, y) in a.embedding.iter().zip(&b.embedding) {
                assert!((x - y).abs() < 1e-5, "{x} vs {y}");
            }
        };
        assert_eq!(expected.len(), 3);
        close(
            &expected[0],
            &references[1].embeddings().unwrap().windows[0],
        );
        for size in [701, 150_000] {
            let mut stream = predictor.stream(options)?;
            let mut actual = Vec::new();
            for block in samples.chunks(size) {
                actual.extend(stream.push(block)?);
            }
            actual.extend(stream.finish()?);
            assert_eq!(actual.len(), expected.len());
            for (window, reference) in actual.iter().zip(expected) {
                close(
                    &window.prediction.embeddings().unwrap().windows[0],
                    reference,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fp16_requires_a_supported_architecture_and_wgpu() -> Result<()> {
        for (id, message) in [
            (ModelId::TinyCnn, "tiny-cnn"),
            (ModelId::AstBase, "WGPU"),
            (ModelId::EfficientNetB3, "WGPU"),
        ] {
            let device = Device::flex();
            let spec = ModelSpec::new(id, ModelTask::Embeddings, vec![]);
            let net = spec.init(&device)?;
            let predictor = Predictor::from_parts(spec, net, PredictOptions::default(), device)?;
            let error = predictor.with_fp16().err().expect("CPU must stay in FP32");
            assert!(error.to_string().contains(message));
        }
        Ok(())
    }

    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
    #[test]
    #[ignore = "requires Vulkan graph capture"]
    fn wgpu_graph_isolates_predictors_and_shares_threshold_changes() -> Result<()> {
        let workers = [
            ModelTask::Classify,
            ModelTask::Tag,
            ModelTask::Detect,
            ModelTask::Segment,
            ModelTask::Embeddings,
        ]
        .map(|task| {
            std::thread::spawn(move || -> Result<()> {
                let device = Device::flex();
                let names = if task == ModelTask::Embeddings {
                    Vec::new()
                } else {
                    vec!["a".into(), "b".into()]
                };
                let mut spec = ModelSpec::new(ModelId::TinyCnn, task, names);
                spec.audio.window_size = 0.32;
                spec.audio.stride = 0.32;
                spec.audio.n_bins = 32;
                let net = spec.init(&device)?.for_inference();
                let cpu = Predictor::from_parts(spec, net, Default::default(), device)?;
                let gpu = cpu.with_thresholds(cpu.options())?.with_gpu_graph(false)?;
                let adjusted = gpu.with_thresholds(PredictOptions {
                    confidence: 0.8,
                    ..gpu.options()
                })?;
                assert!(
                    gpu.with_thresholds(cpu.options())?
                        .with_gpu_graph(false)
                        .is_err()
                );
                let [f, t] = cpu.input_size();
                for (i, model) in [&gpu, &adjusted, &gpu].into_iter().enumerate() {
                    let samples = (0..f * t)
                        .map(|j| ((j + i * 7) % 31) as f32 / 31.)
                        .collect::<Vec<_>>();
                    let input = TensorData::new(samples, [1, 1, f, t]);
                    let expected = data_values(cpu.forward_data(input.clone(), task)?)?;
                    let actual = data_values(model.forward_data(input, task)?)?;
                    assert_eq!(expected.len(), actual.len());
                    for (x, y) in expected.into_iter().zip(actual) {
                        assert!((x - y).abs() < 2e-4, "{task} expected {x}, got {y}");
                    }
                    assert_eq!(gpu.graph_replays(), i as u64);
                }
                drop(gpu);
                let samples = vec![0.; cpu.audio_config().window_samples()];
                adjusted.inference((samples.as_slice(), cpu.audio_config().sample_rate))?;
                assert_eq!(adjusted.graph_replays(), 3);
                if matches!(task, ModelTask::Tag | ModelTask::Segment) {
                    let selected = adjusted.with_classes(["b"])?;
                    let options = WindowOptions {
                        confidence: Some(0.),
                        ..Default::default()
                    };
                    let clip = (samples.as_slice(), cpu.audio_config().sample_rate);
                    for _ in 0..3 {
                        let prediction = selected.inference_with(clip, options)?;
                        assert_eq!(prediction.len(), 1);
                    }
                    assert_eq!(selected.graph_replays(), 5);
                    assert_eq!(adjusted.inference_with(clip, options)?.len(), 2);
                }
                Ok(())
            })
        });
        for worker in workers {
            worker.join().expect("graph worker panicked")?;
        }
        Ok(())
    }

    #[test]
    fn forwards_fill_across_recordings_and_flush_once() -> Result<()> {
        let device = Device::flex();
        let spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Embeddings, vec![]);
        let count = spec.audio.window_samples();
        let rate = spec.audio.sample_rate;
        let net = spec.init(&device)?;
        let predictor = Predictor::from_parts(spec, net, PredictOptions::default(), device)?;
        let sources = [1, 2, 1, 1].map(|n| Audio::new(vec![0.; n * count], rate).unwrap().into());
        let options = WindowOptions {
            batch: 2,
            stride: Some(predictor.audio_config().window_size),
            ..Default::default()
        };
        let mut forwards = Vec::new();
        predictor.visit(sources.into_iter(), options, |spans, inputs| {
            assert_eq!(spans.len(), inputs.dims()[0]);
            forwards.push(spans.iter().map(|s| s.recording).collect::<Vec<_>>());
            Ok(())
        })?;
        assert_eq!(forwards, [vec![0, 1], vec![1, 2], vec![3]]);
        Ok(())
    }
}
