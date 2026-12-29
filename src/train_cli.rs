use crate::DeviceSelection;
use anyhow::{Context, ensure};
use clap::{ArgGroup, Args};
use std::path::PathBuf;
use waylon::{
    ModelId, Result,
    augmentation::AugmentConfig,
    training::{
        BackboneTuning, RuntimeOverrides, TrainOptions, TrainingInitialization, TrainingRequest,
        runtime::{self, ValidationSource},
    },
    validation::{Split, ValidationOptions},
};

mod progress;

#[derive(Debug, Args)]
#[command(group(ArgGroup::new("initialization").required(true).multiple(false)
    .args(["architecture","model","resume","config"])))]
pub struct TrainArgs {
    /// Train from scratch. See 'waylon models' for names.
    #[arg(long, hide_possible_values = true)]
    architecture: Option<ModelId>,
    /// Transfer a pretrained Burnpack onto a new task or label set.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Start a fresh run from YAML or a saved args.yaml. CLI settings take precedence.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Continue a full checkpoint, e.g. runs/train/checkpoints/last.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Dataset YAML, class folders or unlabeled audio for pretraining.
    #[arg(long, required_unless_present_any = ["resume", "config"], conflicts_with = "resume")]
    data: Option<PathBuf>,
    /// Total epochs. A larger total extends a resumed constant-rate run.
    #[arg(long)]
    epochs: Option<usize>,
    /// Run one forward and backward pass without writing artifacts.
    #[arg(long)]
    dry_run: bool,
    /// Emit one JSON line at startup, per epoch and on completion.
    #[arg(long, conflicts_with = "quiet")]
    json: bool,
    /// Print only the best model path, or the run directory with --no-export.
    #[arg(short, long)]
    quiet: bool,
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
    #[command(flatten)]
    runtime: RuntimeOverrides,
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
    #[arg(long)]
    teacher_weight: Option<f32>,
    /// Teacher softening temperature for classification and tagging, default 2.
    #[arg(long)]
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
    /// Random speed and pitch change. Use 0.1 for 90–110% playback speed.
    #[arg(long, conflicts_with = "no_augment")]
    speed: Option<f32>,
    /// Maximum random gain change in dB. Default 4.
    #[arg(long, conflicts_with = "no_augment")]
    gain_db: Option<f32>,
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
}

impl Settings {
    fn apply(self, options: &mut TrainOptions) -> Result<()> {
        if self.no_augment {
            options.augment = AugmentConfig::disabled();
            options.background = None;
        } else if let Some(path) = self.augment {
            options.augment = serde_yaml::from_slice(
                &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
            )
            .with_context(|| format!("invalid augmentation settings in {}", path.display()))?;
        }
        if let Some(prob) = self.mixup {
            options.augment.mixup = prob;
        }
        if let Some(fraction) = self.speed {
            options.augment.speed = fraction;
        }
        if let Some(db) = self.gain_db {
            options.augment.gain_db = db;
        }
        if self.self_distill_after.is_some() && options.self_distill_after.is_none() {
            options.learning_rate = 6.41e-4;
            options.weight_decay = 0.;
        }
        options.self_distill_after = self.self_distill_after.or(options.self_distill_after);
        options.teacher = self.teacher.or(options.teacher.take());
        ensure!(
            options.teacher.is_some()
                || (self.teacher_weight.is_none() && self.teacher_temperature.is_none()),
            "teacher settings require --teacher"
        );
        options.background = self.background.or(options.background.take());
        options.prototypes = self.prototypes.or(options.prototypes);
        options.max_detections = self.max_detections.or(options.max_detections);
        options.ema |= self.ema;
        options.cosine |= self.cosine;
        if let Some(batch) = self.batch
            && batch != -1
        {
            ensure!(batch > 0, "batch must be a positive integer or -1");
            options.batch_size = usize::try_from(batch)?;
        }
        macro_rules! assign {
            ($($field:ident),*)=>{$(if let Some(v)=self.$field {options.$field=v;})*}
        }
        assign!(
            accumulation,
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
        Ok(())
    }
}

impl TrainArgs {
    pub fn run(self, pretrain: bool) -> Result<()> {
        let mut request = if let Some(path) = self.resume {
            let mut request = TrainingRequest::resume(path);
            request.resume_epochs = self.epochs;
            request.resume_overrides = self.runtime;
            request.options.pretrain = pretrain;
            request
        } else {
            let mut request = if let Some(config) = self.config {
                let mut request = TrainingRequest::from_config(config)?;
                if let Some(data) = self.data {
                    request.data = Some(data);
                }
                request
            } else {
                let init = if let Some(id) = self.architecture {
                    TrainingInitialization::Scratch(id)
                } else {
                    TrainingInitialization::Pretrained(self.model.context("missing --model")?)
                };
                TrainingRequest::new(init, self.data.context("missing --data")?)
            };
            let auto = self.settings.batch == Some(-1);
            request.options.pretrain |= pretrain;
            self.settings.apply(&mut request.options)?;
            self.runtime.apply(&mut request.options);
            if let Some(epochs) = self.epochs {
                request.options.epochs = epochs;
            }
            if auto {
                request.options.batch_size =
                    crate::autobatch::select(&request, self.device, !self.quiet && !self.json)?;
            }
            request
        };
        request.dry_run = self.dry_run;
        request.run_root = self.project;
        request.name = self.name;
        let device = self.device.resolve()?;
        let mut output = progress::Output::new(self.json, self.quiet, self.device);
        runtime::train_with(request, device, |event| output.update(event))?;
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
