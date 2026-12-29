use crate::DeviceSelection;
use anyhow::{Context, ensure};
use clap::{ArgGroup, Args};
use std::path::PathBuf;
use waylon::{
    ModelId, Result,
    augmentation::AugmentConfig,
    training::{
        BackboneTuning, TrainOptions, TrainingInitialization, TrainingRequest,
        runtime::{self, ValidationSource},
    },
    validation::{Split, ValidationOptions},
};

#[derive(Debug, Args)]
#[command(group(ArgGroup::new("initialization").required(true).multiple(false)
    .args(["architecture","model","resume"])))]
pub struct TrainArgs {
    /// Initialize an architecture from scratch. The dataset selects the task.
    #[arg(long)]
    architecture: Option<ModelId>,
    /// Transfer a pretrained Burnpack onto a new task or label set.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Continue a full checkpoint, e.g. runs/train/checkpoints/last.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Dataset YAML, class folders or unlabeled audio for pretraining.
    #[arg(long, required_unless_present = "resume", conflicts_with = "resume")]
    data: Option<PathBuf>,
    /// Total epochs. A larger total extends a resumed constant-rate run.
    #[arg(long)]
    epochs: Option<usize>,
    /// Run one forward and backward pass without writing artifacts.
    #[arg(long)]
    dry_run: bool,
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceSelection,
    /// Parent of the run directory.
    #[arg(long, default_value = "runs")]
    project: PathBuf,
    /// A numeric suffix is added when this name is taken.
    #[arg(long, default_value = "train")]
    name: String,
    #[command(flatten)]
    settings: Settings,
}

#[derive(Debug, Args)]
#[group(id = "settings", multiple = true, conflicts_with = "resume")]
struct Settings {
    /// Examples per microbatch. Use -1 to probe training memory on the selected device.
    #[arg(long, allow_hyphen_values = true)]
    batch: Option<i64>,
    /// Number of microbatches per optimizer update.
    #[arg(long)]
    accumulation: Option<usize>,
    /// Number of CPU preprocessing threads.
    #[arg(long)]
    workers: Option<usize>,
    /// CPU batches to prepare ahead of training. Use 0 to disable (default 2).
    #[arg(long)]
    prefetch: Option<usize>,
    /// Maximum mono PCM cache in MiB. Long overflow recordings use temporary storage.
    #[arg(long)]
    cache_mb: Option<usize>,
    #[arg(long)]
    seed: Option<u64>,
    /// Starting AdamW rate, default 0.001.
    #[arg(long)]
    learning_rate: Option<f64>,
    #[arg(long)]
    weight_decay: Option<f32>,
    /// Validate and export an exponential moving average of model weights.
    #[arg(long)]
    ema: bool,
    /// Decay the learning rate to 1% with a cosine schedule.
    #[arg(long)]
    cosine: bool,
    /// Train all weights (default), just the head (frozen), or the last N encoder stages and head.
    #[arg(long, value_name = "all|frozen|N")]
    train_backbone: Option<BackboneTuning>,
    /// Spatial prototypes per class for EfficientNet. Zero selects a linear head.
    #[arg(long)]
    prototypes: Option<usize>,
    /// Temperature of the self-supervised contrastive objective.
    #[arg(long)]
    temperature: Option<f32>,
    /// Distill class scores or embedding similarities from this frozen Burnpack.
    #[arg(long)]
    teacher: Option<PathBuf>,
    /// Fraction of loss assigned to the teacher, default 0.5.
    #[arg(long, requires = "teacher")]
    teacher_weight: Option<f32>,
    /// Teacher softening temperature for classification and tagging, default 2.
    #[arg(long, requires = "teacher")]
    teacher_temperature: Option<f32>,
    /// Supervised EfficientNet pretraining. Switch from source prediction
    /// to prototype self-distillation after N epochs (default four prototypes).
    #[arg(long,conflicts_with_all=["teacher","cosine","mixup"])]
    self_distill_after: Option<usize>,
    /// Disable random waveform and spectrogram changes.
    #[arg(long,conflicts_with_all=["augment","background"])]
    no_augment: bool,
    /// YAML/JSON file with AugmentConfig overrides.
    #[arg(long)]
    augment: Option<PathBuf>,
    /// Recorded ambient noise used in place of generated white noise.
    #[arg(long)]
    background: Option<PathBuf>,
    /// Probability of paired feature and soft-label mixup.
    #[arg(long, conflicts_with = "no_augment")]
    mixup: Option<f32>,
    /// Stop after this many epochs without improvement. Zero disables.
    #[arg(long)]
    patience: Option<usize>,
    #[arg(long)]
    val_confidence: Option<f32>,
    #[arg(long)]
    val_iou: Option<f32>,
    /// Maximum detections kept per validation recording after suppression.
    #[arg(long)]
    max_detections: Option<usize>,
    /// Skip validation and select by training loss.
    #[arg(long)]
    no_val: bool,
    /// Keep training checkpoints without deployment artifacts.
    #[arg(long)]
    no_export: bool,
    /// Save a resumable checkpoint every N epochs, plus improvements and final.
    #[arg(long)]
    save_period: Option<usize>,
}

impl TrainArgs {
    pub fn run(self, pretrain: bool) -> Result<()> {
        let mut request = if let Some(path) = self.resume {
            let mut request = TrainingRequest::resume(path);
            request.resume_epochs = self.epochs;
            request.options.pretrain = pretrain;
            request
        } else {
            let s = self.settings;
            let data = self.data.context("missing --data")?;
            let initialization = if let Some(id) = self.architecture {
                TrainingInitialization::Scratch(id)
            } else {
                TrainingInitialization::Pretrained(self.model.context("missing --model")?)
            };
            let mut augment = if s.no_augment {
                AugmentConfig::disabled()
            } else if let Some(path) = s.augment {
                serde_yaml::from_slice(&std::fs::read(path)?)?
            } else {
                AugmentConfig::default()
            };
            if let Some(prob) = s.mixup {
                augment.mixup = prob;
            }
            let mut options = TrainOptions {
                pretrain,
                self_distill_after: s.self_distill_after,
                augment,
                background: s.background,
                teacher: s.teacher,
                ema: s.ema,
                cosine: s.cosine,
                prototypes: s.prototypes,
                max_detections: s.max_detections,
                validation_enabled: !s.no_val,
                export_artifacts: !s.no_export,
                ..Default::default()
            };
            if options.self_distill_after.is_some() {
                options.learning_rate = 6.41e-4;
                options.weight_decay = 0.;
            }
            macro_rules! assign {
                ($($field:ident),*)=>{$(if let Some(v)=s.$field {options.$field=v;})*}
            }
            assign!(
                accumulation,
                workers,
                prefetch,
                cache_mb,
                seed,
                learning_rate,
                weight_decay,
                train_backbone,
                temperature,
                teacher_weight,
                teacher_temperature,
                patience,
                val_confidence,
                val_iou
            );
            if let Some(period) = s.save_period {
                options.checkpoint_interval = period;
            }
            if let Some(epochs) = self.epochs {
                options.epochs = epochs;
            }
            let mut request = TrainingRequest::new(initialization, data);
            if let Some(batch) = s.batch
                && batch != -1
            {
                ensure!(batch > 0, "batch must be a positive integer or -1");
                options.batch_size = usize::try_from(batch)?;
            }
            request.options = options;
            if s.batch == Some(-1) {
                request.options.batch_size = crate::autobatch::select(&request, self.device)?;
            }
            request
        };
        request.dry_run = self.dry_run;
        request.run_root = self.project;
        request.name = self.name;
        let root = runtime::train_on_device(request, self.device.resolve()?)?;
        if !self.dry_run {
            println!("Results saved to {}", root.display());
        }
        Ok(())
    }
}

#[derive(Debug, Args)]
#[command(group(ArgGroup::new("source").required(true).multiple(false).args(["model","checkpoint"])))]
pub struct ValArgs {
    #[arg(long, requires = "data")]
    model: Option<PathBuf>,
    #[arg(long, requires = "model")]
    data: Option<PathBuf>,
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceSelection,
    /// Defaults to the checkpoint setting or 8 for an inference artifact.
    #[arg(long)]
    batch: Option<usize>,
    #[arg(long, value_enum, default_value = "val")]
    split: Split,
    /// Defaults to the checkpoint setting or 0.25 for an inference artifact.
    #[arg(long)]
    confidence: Option<f32>,
    /// Defaults to the checkpoint setting or 0.45 for an inference artifact.
    #[arg(long)]
    iou: Option<f32>,
    /// Maximum detections kept per recording after suppression.
    #[arg(long)]
    max_detections: Option<usize>,
    #[arg(long)]
    json: bool,
}

impl ValArgs {
    pub fn run(self) -> Result<()> {
        let defaults = self
            .checkpoint
            .as_ref()
            .map(runtime::checkpoint_validation_options)
            .transpose()?
            .unwrap_or(ValidationOptions {
                batch: 8,
                ..Default::default()
            });
        let source = if let Some(path) = self.checkpoint {
            ValidationSource::Checkpoint(path)
        } else {
            ValidationSource::Model {
                model: self.model.unwrap(),
                data: self.data.unwrap(),
            }
        };
        let result = runtime::validate_with_options(
            source,
            self.device.resolve()?,
            ValidationOptions {
                confidence: self.confidence.unwrap_or(defaults.confidence),
                iou: self.iou.unwrap_or(defaults.iou),
                max_detections: self.max_detections.or(defaults.max_detections),
                batch: self.batch.unwrap_or(defaults.batch),
                split: self.split,
            },
        )?;
        if self.json {
            println!("{}", serde_json::to_string_pretty(&result)?);
        } else {
            println!("{result}");
        }
        Ok(())
    }
}
