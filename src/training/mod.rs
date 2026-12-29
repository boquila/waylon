//! Native supervised learning, contrastive pretraining and transfer learning.
//!
//! A training checkpoint retains the unfused model and the optimizer. Deployment
//! artifacts can initialize a new training run with a different class table.

mod checkpoint;
mod data;
pub mod distill;
mod evaluate;
mod loss;
pub(crate) mod pretraining;
mod report;
pub mod runtime;
mod transfer;
pub use checkpoint::Epoch;
pub use evaluate::{ValidationSummary, evaluate};
pub use runtime::{export, train, train_on_device, validate, validate_with_options};
pub(crate) use transfer::linear as transfer_linear;

use crate::{ModelId, ModelTask, Result, augmentation::AugmentConfig};
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TrainingInitialization {
    Scratch(ModelId),
    Pretrained(PathBuf),
    Resume(PathBuf),
}

/// Freezing disables both gradients and training behavior in the backbone,
/// including dropout, stochastic depth and normalization updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum BackboneTuning {
    Frozen,
    #[default]
    All,
}

/// Reproducible training settings saved with every resumable checkpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrainOptions {
    pub epochs: usize,
    pub batch_size: usize,
    pub accumulation: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    pub cosine: bool,
    pub workers: usize,
    pub cache_mb: usize,
    pub seed: u64,
    pub train_backbone: BackboneTuning,
    pub prototypes: Option<usize>,
    pub augment: AugmentConfig,
    pub background: Option<PathBuf>,
    pub pretrain: bool,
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
    pub val_confidence: f32,
    pub val_iou: f32,
    pub export_artifacts: bool,
    pub checkpoint_interval: usize,
    pub patience: usize,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            epochs: 100,
            batch_size: 8,
            accumulation: 1,
            learning_rate: 1e-3,
            weight_decay: 1e-4,
            cosine: false,
            workers: crate::dataset::default_workers(),
            cache_mb: 256,
            seed: 0,
            train_backbone: BackboneTuning::All,
            prototypes: None,
            augment: AugmentConfig::default(),
            background: None,
            pretrain: false,
            temperature: 0.2,
            teacher: None,
            teacher_weight: 0.5,
            teacher_temperature: 2.,
            self_distill_after: None,
            validation_enabled: true,
            val_confidence: 0.25,
            val_iou: 0.45,
            export_artifacts: true,
            checkpoint_interval: 10,
            patience: 0,
        }
    }
}

impl TrainOptions {
    pub fn validate(&self, task: ModelTask) -> Result<()> {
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
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate > 0.,
            "learning rate must be finite and positive"
        );
        ensure!(
            self.weight_decay.is_finite() && self.weight_decay >= 0.,
            "weight decay must be finite and non-negative"
        );
        ensure!(self.workers > 0, "workers must be positive");
        ensure!(
            self.temperature.is_finite() && self.temperature > 0.,
            "temperature must be finite and positive"
        );
        ensure!(
            task != ModelTask::Embeddings || self.batch_size >= 2,
            "contrastive learning requires batch >= 2"
        );
        ensure!(
            task != ModelTask::Embeddings || self.train_backbone != BackboneTuning::Frozen,
            "contrastive learning requires a trainable backbone"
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
        if let Some(after) = self.self_distill_after {
            ensure!(
                after > 0,
                "self-distillation needs at least one warmup epoch"
            );
            ensure!(
                task == ModelTask::Classify && self.train_backbone == BackboneTuning::All,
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
        crate::PredictOptions {
            confidence: self.val_confidence,
            iou: self.val_iou,
        }
        .validate()?;
        Ok(())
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
    /// Optional total epoch count to extend a resumed run.
    pub resume_epochs: Option<usize>,
}

impl TrainingRequest {
    pub fn new(initialization: TrainingInitialization, data: impl Into<PathBuf>) -> Self {
        Self {
            initialization,
            data: Some(data.into()),
            options: TrainOptions::default(),
            run_root: "runs".into(),
            name: "train".into(),
            dry_run: false,
            resume_epochs: None,
        }
    }

    pub fn resume(checkpoint: impl Into<PathBuf>) -> Self {
        Self {
            initialization: TrainingInitialization::Resume(checkpoint.into()),
            data: None,
            options: TrainOptions::default(),
            run_root: "runs".into(),
            name: "train".into(),
            dry_run: false,
            resume_epochs: None,
        }
    }
}
