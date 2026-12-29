//! Native supervised learning, self-supervised pretraining and transfer learning.
//!
//! A training checkpoint retains the unfused model and the optimizer. Deployment
//! artifacts can initialize a new training run with a different class table.

pub(crate) mod byol;
mod checkpoint;
mod config;
mod data;
pub mod distill;
mod ema;
mod evaluate;
mod events;
mod input;
mod loss;
pub(crate) mod pretraining;
mod report;
pub mod runtime;
pub(crate) mod transfer;
pub use checkpoint::Epoch;
pub use distill::{DistillOptions, Method as DistillMethod, distill};
pub use evaluate::{SelectionMetric, ValidationSummary, evaluate};
pub use events::TrainingEvent;
pub use input::AudioOverrides;
pub use runtime::{
    ValidationSource, checkpoint_best_f1_settings, checkpoint_validation_options,
    checkpoint_validation_settings, export, train, train_on_device, train_with, validate,
    validate_with_options,
};
pub(crate) use transfer::linear as transfer_linear;

use crate::{ModelId, ModelTask, Result, augmentation::AugmentConfig};
use anyhow::ensure;
use burn::tensor::Tensor;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

// Training and retrieval use the same zero-safe cosine convention.
fn normalize(x: Tensor<2>) -> Tensor<2> {
    x.clone() / x.square().sum_dim(1).clamp_min(1e-12).sqrt()
}

fn cosine_similarities(x: Tensor<2>) -> Tensor<2> {
    let rows = normalize(x);
    rows.clone().matmul(rows.transpose())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TrainingInitialization {
    Scratch(ModelId),
    Pretrained(PathBuf),
    /// Download the default weights when training starts, then reuse the local artifact.
    Preset(ModelId),
    Resume(PathBuf),
}

impl TrainingInitialization {
    /// Resolve a warm start to a Burnpack path, downloading a preset if necessary.
    pub fn pretrained_path(&self) -> Result<PathBuf> {
        match self {
            Self::Pretrained(path) => Ok(path.clone()),
            Self::Preset(id) => id.pretrained_weights(),
            _ => anyhow::bail!("only a warm start has a pretrained model"),
        }
    }
}

/// Freezing disables both gradients and training behavior in the backbone,
/// including dropout, stochastic depth and normalization updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackboneTuning {
    Frozen,
    /// Train this many final encoder stages, including the output projection.
    /// See [`ModelId::backbone_stages`] for each architecture's limit.
    Last(usize),
    #[default]
    All,
}

impl std::str::FromStr for BackboneTuning {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "frozen" => Ok(Self::Frozen),
            "all" => Ok(Self::All),
            _ => value
                .parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .map(Self::Last)
                .ok_or_else(|| {
                    "expected all, frozen or a positive number of trailing stages".into()
                }),
        }
    }
}

/// How paired augmented windows teach a shared audio encoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
#[value(rename_all = "lower")]
pub enum PretrainObjective {
    /// Contrast each pair with other examples in its batch (NT-Xent).
    #[default]
    #[value(alias = "nt-xent")]
    SimClr,
    /// Predict the opposite view's representation from a moving target encoder.
    Byol,
}

/// Reproducible training settings saved with every resumable checkpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrainOptions {
    /// Settings to override on the architecture or dataset's audio frontend.
    #[serde(skip_serializing_if = "AudioOverrides::is_empty")]
    pub audio: AudioOverrides,
    pub epochs: usize,
    pub batch_size: usize,
    /// Windows per weakly tagged recording. With multiple windows, each tag
    /// trains on its highest scoring window. The batch size counts recordings.
    pub bag_size: usize,
    /// Fraction of a classification or tagging epoch sampled uniformly by class.
    /// Background clips form their own group. Zero keeps the original shuffle.
    pub balance: f32,
    pub accumulation: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    /// Downweight easy negatives in multi-label tagging and time segmentation.
    pub asymmetric: bool,
    /// Use an exponential moving average for validation and deployment.
    pub ema: bool,
    pub cosine: bool,
    pub workers: usize,
    /// Maximum number of CPU batches to prepare ahead. Zero is synchronous.
    pub prefetch: usize,
    pub cache_mb: usize,
    /// Temporary disk budget in MiB for one random crop per recording.
    pub crop_cache_mb: usize,
    pub seed: u64,
    pub train_backbone: BackboneTuning,
    pub prototypes: Option<usize>,
    pub augment: AugmentConfig,
    pub background: Option<PathBuf>,
    pub pretrain: bool,
    /// Embedding objective. Defaults to SimCLR.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub objective: Option<PretrainObjective>,
    pub temperature: f32,
    /// Optional frozen model providing a second objective.
    pub teacher: Option<PathBuf>,
    /// Fraction of the objective assigned to the teacher.
    pub teacher_weight: f32,
    /// Softening temperature for classification or tagging distillation.
    pub teacher_temperature: f32,
    /// Train a shared prototype teacher and linear student, switching to
    /// self-distillation after this many supervised warmup epochs.
    pub self_distill_after: Option<usize>,
    pub validation_enabled: bool,
    /// Metric to maximize when choosing a checkpoint and measuring patience.
    pub select: SelectionMetric,
    pub val_confidence: f32,
    /// Median width for validation of temporal segments. One disables smoothing.
    pub median_frames: usize,
    /// Lower confidence ratio for validation segments. One disables hysteresis.
    pub hysteresis: f32,
    pub val_iou: f32,
    pub max_detections: Option<usize>,
    /// Only score event centers in the nearest window during validation.
    pub trim_overlap: bool,
    pub export_artifacts: bool,
    pub checkpoint_interval: usize,
    /// Epochs without a strictly better validation score or, without
    /// validation, lower training loss. Zero disables early stopping.
    pub patience: usize,
}

impl Default for TrainOptions {
    fn default() -> Self {
        let validation = crate::validation::ValidationOptions::default();
        Self {
            audio: AudioOverrides::default(),
            epochs: 100,
            batch_size: 8,
            bag_size: 1,
            balance: 0.,
            accumulation: 1,
            learning_rate: 1e-3,
            weight_decay: 1e-4,
            asymmetric: false,
            ema: false,
            cosine: false,
            workers: crate::dataset::default_workers(),
            prefetch: 2,
            cache_mb: 256,
            crop_cache_mb: 1024,
            seed: 0,
            train_backbone: BackboneTuning::All,
            prototypes: None,
            augment: AugmentConfig::default(),
            background: None,
            pretrain: false,
            objective: None,
            temperature: 0.2,
            teacher: None,
            teacher_weight: 0.5,
            teacher_temperature: 2.,
            self_distill_after: None,
            validation_enabled: true,
            select: SelectionMetric::Auto,
            val_confidence: validation.confidence,
            median_frames: validation.median_frames,
            hysteresis: validation.hysteresis,
            val_iou: validation.iou,
            max_detections: validation.max_detections,
            trim_overlap: validation.trim_overlap,
            export_artifacts: true,
            checkpoint_interval: 10,
            patience: 0,
        }
    }
}

// Adam and AdamW apply their scalar updates to float32 model tensors.
fn validate_learning_rate(rate: f64) -> Result<()> {
    let rate = rate as f32;
    ensure!(
        rate.is_finite() && rate > 0.,
        "learning rate must be finite and positive in float32"
    );
    Ok(())
}

impl TrainOptions {
    fn byol(&self) -> bool {
        self.objective == Some(PretrainObjective::Byol)
    }

    // Training and checkpoint restore must build the same auxiliary modules.
    fn init_model(
        &self,
        spec: &crate::ModelSpec,
        sources: usize,
        device: &crate::Device,
    ) -> Result<crate::models::AudioNet> {
        let mut net = spec.init(device)?;
        if self.byol() {
            net.enable_byol(spec.architecture.embedding_dim(), device);
        } else if self.self_distill_after.is_some() {
            net.auxiliary = Some(pretraining::AuxiliaryHeads::new(spec, sources, device)?);
        }
        Ok(net)
    }

    /// Smallest usable microbatch. Mixup pairs recordings in the batch.
    /// Both self-supervised objectives need at least two source windows.
    pub fn minimum_batch_size(&self, task: ModelTask) -> usize {
        if task == ModelTask::Embeddings || self.augment.mixup > 0. {
            2
        } else {
            1
        }
    }

    /// Validate settings against the training split and return the effective task.
    pub fn validate_dataset(&self, dataset: &crate::dataset::Dataset) -> Result<ModelTask> {
        let task = if self.pretrain {
            ModelTask::Embeddings
        } else {
            dataset.task
        };
        self.validate(task)?;
        ensure!(!dataset.train.is_empty(), "no training recordings");
        ensure!(
            self.augment.mixup == 0. || dataset.train.len() >= 2,
            "mixup requires at least two training recordings"
        );
        Ok(task)
    }

    pub fn validate(&self, task: ModelTask) -> Result<()> {
        self.select.validate(task)?;
        ensure!(
            self.validation_enabled || self.select == SelectionMetric::Auto,
            "a custom selection metric requires validation"
        );
        ensure!(
            self.epochs > 0
                && self.batch_size > 0
                && self.accumulation > 0
                && self.checkpoint_interval > 0,
            "epochs, batch size, accumulation and save period must be positive"
        );
        ensure!(
            self.batch_size.checked_mul(self.accumulation).is_some(),
            "batch size times accumulation overflows"
        );
        ensure!(self.bag_size > 0, "bag-size must be positive");
        ensure!(
            self.bag_size == 1 || task == ModelTask::Tag,
            "bag-size requires a tag dataset with recording-level labels"
        );
        ensure!(
            !self.asymmetric || matches!(task, ModelTask::Tag | ModelTask::Segment),
            "asymmetric loss requires a tag or segment dataset"
        );
        ensure!(
            (0.0..=1.0).contains(&self.balance),
            "balance must be a fraction in [0,1]"
        );
        ensure!(
            self.balance == 0. || task.is_clip_classifier(),
            "class balancing requires classification or tagging"
        );
        ensure!(
            self.batch_size.checked_mul(self.bag_size).is_some(),
            "batch size times bag-size overflows"
        );
        validate_learning_rate(self.learning_rate)?;
        ensure!(
            self.weight_decay.is_finite() && self.weight_decay >= 0.,
            "weight decay must be finite and non-negative"
        );
        ensure!(self.workers > 0, "workers must be positive");
        ensure!(
            self.temperature.is_finite() && self.temperature > 0.,
            "temperature must be finite and positive"
        );
        let defaults = Self::default();
        ensure!(
            task == ModelTask::Embeddings || self.objective.is_none(),
            "--objective requires embedding training. Use 'waylon pretrain'"
        );
        ensure!(
            !self.byol() || self.teacher.is_none(),
            "BYOL maintains its own target encoder. Omit --teacher"
        );
        ensure!(
            (task == ModelTask::Embeddings && !self.byol())
                || self.temperature == defaults.temperature,
            "--temperature requires SimCLR pretraining"
        );
        ensure!(
            task == ModelTask::Detect || self.val_iou == defaults.val_iou,
            "--val-iou requires a detection dataset"
        );
        ensure!(
            task.supports_threshold_tuning() || self.val_confidence == defaults.val_confidence,
            "--val-confidence requires tagging, segmentation or detection"
        );
        ensure!(
            self.train_backbone != BackboneTuning::Last(0),
            "train-backbone requires a positive stage count"
        );
        ensure!(
            task != ModelTask::Embeddings || self.train_backbone != BackboneTuning::Frozen,
            "embedding training requires a trainable backbone"
        );
        ensure!(
            self.teacher_weight > 0. && self.teacher_weight < 1.,
            "teacher weight must be strictly between zero and one"
        );
        ensure!(
            self.teacher_temperature > 0. && self.teacher_temperature.is_finite(),
            "teacher temperature must be finite and positive"
        );
        self.augment.validate(task)?;
        ensure!(
            self.batch_size >= self.minimum_batch_size(task),
            "{} requires batch >= 2",
            if task == ModelTask::Embeddings {
                "embedding training"
            } else {
                "mixup"
            }
        );
        self.validation_options().check(task)?;
        if let Some(after) = self.self_distill_after {
            ensure!(
                after > 0,
                "self-distillation needs at least one warmup epoch"
            );
            ensure!(
                task == ModelTask::Classify && self.train_backbone != BackboneTuning::Frozen,
                "self-distillation requires classification with a trainable backbone"
            );
            ensure!(
                self.teacher.is_none() && !self.cosine && self.augment.mixup == 0.,
                "self-distillation has its own teacher, two-phase schedule and waveform mixing"
            );
            ensure!(
                self.prototypes != Some(0),
                "self-distillation needs at least one prototype per class"
            );
        }
        ensure!(
            self.background.is_none() || self.augment.noise_snr_db.is_some(),
            "background noise needs a configured SNR"
        );
        Ok(())
    }
}

/// Loader and output settings that may change without resetting the optimizer.
/// Unspecified values keep the run's saved configuration.
#[derive(Clone, Copy, Debug, Default, clap::Args)]
pub struct RuntimeOverrides {
    /// Number of CPU preprocessing threads.
    #[arg(long, hide_short_help = true, help_heading = "Data loading")]
    pub workers: Option<usize>,
    /// CPU batches to prepare ahead of training. Use 0 to disable (default 2).
    #[arg(long, hide_short_help = true, help_heading = "Data loading")]
    pub prefetch: Option<usize>,
    /// MiB for PCM or fixed frozen features. Set 0 to disable the memory cache.
    #[arg(long, hide_short_help = true, help_heading = "Data loading")]
    pub cache_mb: Option<usize>,
    /// MiB of temporary disk for single-crop classification and tagging (default 1024, 0 disables).
    #[arg(long, hide_short_help = true, help_heading = "Data loading")]
    pub crop_cache_mb: Option<usize>,
    /// Skip validation and select by training loss.
    #[arg(long, hide_short_help = true, help_heading = "Validation")]
    pub no_val: bool,
    /// Keep training checkpoints without deployment artifacts.
    #[arg(long, hide_short_help = true, help_heading = "Reporting")]
    pub no_export: bool,
    /// Save a resumable checkpoint every N epochs, plus improvements and final.
    #[arg(long, hide_short_help = true, help_heading = "Reporting")]
    pub save_period: Option<usize>,
}

impl RuntimeOverrides {
    pub fn apply(self, options: &mut TrainOptions) {
        options.workers = self.workers.unwrap_or(options.workers);
        options.prefetch = self.prefetch.unwrap_or(options.prefetch);
        options.cache_mb = self.cache_mb.unwrap_or(options.cache_mb);
        options.crop_cache_mb = self.crop_cache_mb.unwrap_or(options.crop_cache_mb);
        if self.no_val {
            options.validation_enabled = false;
            options.select = SelectionMetric::Auto;
        }
        options.export_artifacts &= !self.no_export;
        options.checkpoint_interval = self.save_period.unwrap_or(options.checkpoint_interval);
    }
}

/// A scratch run, warm start, or resume. New runs get their own directory.
#[derive(Clone, Debug)]
pub struct TrainingRequest {
    pub initialization: TrainingInitialization,
    pub data: Option<PathBuf>,
    pub options: TrainOptions,
    pub run_root: PathBuf,
    pub name: String,
    pub dry_run: bool,
    /// Continue a `last` checkpoint in its original directory. Set this to
    /// false to resume under `run_root/name` and leave the old run untouched.
    /// Resuming any earlier checkpoint always creates a new run.
    pub resume_in_place: bool,
    /// Optional total epoch count to extend a resumed run.
    pub resume_epochs: Option<usize>,
    /// Runtime adjustments applied to the saved settings on resume.
    pub resume_overrides: RuntimeOverrides,
}

impl TrainingRequest {
    pub fn new(initialization: TrainingInitialization, data: impl Into<PathBuf>) -> Self {
        Self::with_data(initialization, Some(data.into()))
    }

    pub fn resume(checkpoint: impl Into<PathBuf>) -> Self {
        Self::with_data(TrainingInitialization::Resume(checkpoint.into()), None)
    }

    fn with_data(initialization: TrainingInitialization, data: Option<PathBuf>) -> Self {
        Self {
            resume_in_place: data.is_none(),
            initialization,
            data,
            options: TrainOptions::default(),
            run_root: "runs".into(),
            name: "train".into(),
            dry_run: false,
            resume_epochs: None,
            resume_overrides: RuntimeOverrides::default(),
        }
    }
}
