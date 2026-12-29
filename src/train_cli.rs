use crate::DeviceSelection;
use anyhow::{Context, ensure};
use clap::{ArgGroup, Args};
use std::path::PathBuf;
use waylon::{
    ModelId, ModelSpec, ModelTask, Result,
    augmentation::AugmentConfig,
    training::{
        AudioOverrides, BackboneTuning, PretrainObjective, RuntimeOverrides, SelectionMetric,
        TrainOptions, TrainingInitialization, TrainingRequest,
        runtime::{self, ValidationSource},
    },
    validation::{Split, ValidationOptions},
};

mod progress;

#[derive(Debug, Args)]
#[command(group(ArgGroup::new("initialization").required(true).multiple(false)
    .args(["architecture","model","pretrained","resume","config"])))]
pub struct TrainArgs {
    /// Train from scratch. See 'waylon models' for names.
    #[arg(long, hide_possible_values = true)]
    architecture: Option<ModelId>,
    /// Fine-tune pretrained weights.
    #[arg(long, value_name = "FILE")]
    model: Option<PathBuf>,
    /// Fine-tune a downloadable model. See 'waylon models --pretrained'.
    #[arg(long, value_name = "NAME", hide_possible_values = true)]
    pretrained: Option<ModelId>,
    /// Use YAML or a saved args.yaml. CLI flags take precedence.
    #[arg(long, value_name = "YAML")]
    config: Option<PathBuf>,
    /// Resume last in place, or set --name or --project to start a new run.
    #[arg(long, value_name = "DIR", conflicts_with = "audio_input")]
    resume: Option<PathBuf>,
    /// Dataset YAML or audio folders.
    #[arg(long, required_unless_present_any = ["resume", "config"], conflicts_with = "resume")]
    data: Option<PathBuf>,
    /// Total epochs, including any resumed epochs.
    #[arg(long)]
    epochs: Option<usize>,
    /// Run one forward and backward pass without saving a training run.
    #[arg(long)]
    dry_run: bool,
    /// Emit one JSON line at startup, per epoch and on completion.
    #[arg(
        long,
        conflicts_with = "quiet",
        hide_short_help = true,
        help_heading = "Reporting"
    )]
    json: bool,
    /// Print only the best model path, or the run directory with --no-export.
    #[arg(short, long, hide_short_help = true, help_heading = "Reporting")]
    quiet: bool,
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceSelection,
    /// Parent of the run directory. Defaults to runs.
    #[arg(long, hide_short_help = true, help_heading = "Reporting")]
    project: Option<PathBuf>,
    /// Run name. Defaults to train. Existing names receive a numeric suffix.
    #[arg(long, hide_short_help = true, help_heading = "Reporting")]
    name: Option<String>,
    #[command(flatten)]
    settings: Settings,
    #[command(flatten)]
    runtime: RuntimeOverrides,
    #[command(flatten, next_help_heading = "Audio input")]
    audio: AudioOverrides,
}

#[derive(Debug, Args)]
#[group(id = "settings", multiple = true, conflicts_with = "resume")]
struct Settings {
    /// Windows per batch. Use -1 for AutoBatch.
    #[arg(long, allow_hyphen_values = true)]
    batch: Option<i64>,
    /// Sample N windows per tagged recording. Train each tag on its strongest window.
    /// The batch size counts recordings. Defaults to one random crop.
    #[arg(
        long,
        hide_short_help = true,
        value_name = "N",
        help_heading = "Data loading"
    )]
    bag_size: Option<usize>,
    /// Sample this fraction of each epoch evenly across classes (classification or tagging).
    /// Try 0.5 for rare labels. Background clips form their own group.
    #[arg(
        long,
        hide_short_help = true,
        value_name = "FRACTION",
        help_heading = "Data loading"
    )]
    balance: Option<f32>,
    /// Number of microbatches per optimizer update.
    #[arg(long, hide_short_help = true, help_heading = "Optimization")]
    accumulation: Option<usize>,
    /// Shuffle, weight initialization and augmentation seed.
    #[arg(long, hide_short_help = true, help_heading = "Optimization")]
    seed: Option<u64>,
    /// Starting AdamW rate, default 0.001.
    #[arg(long)]
    learning_rate: Option<f64>,
    /// AdamW weight decay, default 0.0001.
    #[arg(long, hide_short_help = true, help_heading = "Optimization")]
    weight_decay: Option<f32>,
    /// Downweight easy negatives for sparse tags or time segments.
    #[arg(long, hide_short_help = true, help_heading = "Optimization")]
    asymmetric: bool,
    /// Validate and export an exponential moving average of model weights.
    #[arg(long, hide_short_help = true, help_heading = "Optimization")]
    ema: bool,
    /// Decay the learning rate to 1% with a cosine schedule.
    #[arg(long, hide_short_help = true, help_heading = "Optimization")]
    cosine: bool,
    /// Train all layers, just the head, or the last N stages.
    #[arg(long, value_name = "all|frozen|N")]
    train_backbone: Option<BackboneTuning>,
    /// Spatial prototypes per class for EfficientNet. Zero selects a linear head.
    #[arg(
        long,
        hide_short_help = true,
        help_heading = "Transfer and pretraining"
    )]
    prototypes: Option<usize>,
    /// Unlabeled embedding objective. Defaults to simclr.
    #[arg(
        long,
        value_enum,
        hide_short_help = true,
        help_heading = "Transfer and pretraining"
    )]
    objective: Option<PretrainObjective>,
    /// Temperature of the SimCLR objective.
    #[arg(
        long,
        hide_short_help = true,
        help_heading = "Transfer and pretraining"
    )]
    temperature: Option<f32>,
    /// Distill class scores or embedding similarities from this frozen Burnpack.
    #[arg(
        long,
        hide_short_help = true,
        help_heading = "Transfer and pretraining"
    )]
    teacher: Option<PathBuf>,
    /// Fraction of loss assigned to the teacher, default 0.5.
    #[arg(
        long,
        hide_short_help = true,
        help_heading = "Transfer and pretraining"
    )]
    teacher_weight: Option<f32>,
    /// Teacher softening temperature for classification and tagging, default 2.
    #[arg(
        long,
        hide_short_help = true,
        help_heading = "Transfer and pretraining"
    )]
    teacher_temperature: Option<f32>,
    /// Supervised EfficientNet pretraining. Switch from source prediction
    /// to prototype self-distillation after N epochs (default four prototypes).
    #[arg(long,conflicts_with_all=["teacher","cosine","mixup"], hide_short_help = true, help_heading = "Transfer and pretraining")]
    self_distill_after: Option<usize>,
    /// Disable random waveform and spectrogram changes.
    #[arg(long,conflicts_with_all=["augment","background"], hide_short_help = true, help_heading = "Augmentation")]
    no_augment: bool,
    /// YAML/JSON file with AugmentConfig overrides.
    #[arg(long, hide_short_help = true, help_heading = "Augmentation")]
    augment: Option<PathBuf>,
    /// Recorded ambient noise used in place of generated white noise.
    #[arg(long, hide_short_help = true, help_heading = "Augmentation")]
    background: Option<PathBuf>,
    /// Probability of paired feature and soft-label mixup.
    #[arg(
        long,
        conflicts_with = "no_augment",
        hide_short_help = true,
        help_heading = "Augmentation"
    )]
    mixup: Option<f32>,
    /// Probability of mixing another recording and keeping both sets of tags or events.
    #[arg(
        long,
        conflicts_with = "no_augment",
        hide_short_help = true,
        help_heading = "Augmentation"
    )]
    overlay: Option<f32>,
    /// Random speed and pitch change. Use 0.1 for 90–110% playback speed.
    #[arg(
        long,
        conflicts_with = "no_augment",
        hide_short_help = true,
        help_heading = "Augmentation"
    )]
    speed: Option<f32>,
    /// Maximum random gain change in dB. Default 4.
    #[arg(
        long,
        conflicts_with = "no_augment",
        hide_short_help = true,
        help_heading = "Augmentation"
    )]
    gain_db: Option<f32>,
    /// Stop after N epochs without a better validation score (or lower loss with --no-val). Zero disables.
    #[arg(long, hide_short_help = true, help_heading = "Validation")]
    patience: Option<usize>,
    /// Choose checkpoints and measure patience using this validation score.
    /// best-f1 tunes the cutoff on validation. f1 uses --val-confidence.
    #[arg(
        long,
        value_enum,
        conflicts_with = "no_val",
        hide_short_help = true,
        help_heading = "Validation"
    )]
    select: Option<SelectionMetric>,
    /// Confidence threshold for tags, active frames and detections.
    #[arg(long, hide_short_help = true, help_heading = "Validation")]
    val_confidence: Option<f32>,
    /// Smooth validation segment scores with an odd median width (1–255 frames).
    #[arg(long, hide_short_help = true, help_heading = "Validation")]
    median_frames: Option<usize>,
    /// Extend validation segments down to this fraction of the confidence threshold.
    #[arg(long, hide_short_help = true, help_heading = "Validation")]
    hysteresis: Option<f32>,
    /// Overlap threshold for suppressing duplicate detections.
    #[arg(long, hide_short_help = true, help_heading = "Validation")]
    val_iou: Option<f32>,
    /// Maximum detections kept per validation recording after suppression.
    #[arg(long, hide_short_help = true, help_heading = "Validation")]
    max_detections: Option<usize>,
    /// During validation, assign each overlapping interval to the nearest window center.
    #[arg(long, hide_short_help = true, help_heading = "Validation")]
    trim_overlap: bool,
}

impl Settings {
    fn apply(self, options: &mut TrainOptions) -> Result<()> {
        if self.no_augment {
            options.augment = AugmentConfig::disabled();
            options.background = None;
        } else if let Some(path) = self.augment {
            let bytes =
                std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            // Only replace keys supplied by this file. In particular, absent
            // noise_snr_db inherits the run's value while an explicit null disables it.
            let mut merged = serde_yaml::to_value(&options.augment)?;
            let update: serde_yaml::Mapping = serde_yaml::from_slice(&bytes)
                .with_context(|| format!("invalid augmentation settings in {}", path.display()))?;
            merged
                .as_mapping_mut()
                .context("expected augmentation settings")?
                .extend(update);
            options.augment = serde_yaml::from_value(merged)
                .with_context(|| format!("invalid augmentation settings in {}", path.display()))?;
        }
        if let Some(prob) = self.mixup {
            options.augment.mixup = prob;
        }
        if let Some(prob) = self.overlay {
            options.augment.overlay = prob;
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
        options.trim_overlap |= self.trim_overlap;
        options.objective = self.objective.or(options.objective);
        options.asymmetric |= self.asymmetric;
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
            bag_size,
            balance,
            accumulation,
            seed,
            learning_rate,
            weight_decay,
            train_backbone,
            temperature,
            teacher_weight,
            teacher_temperature,
            patience,
            select,
            val_confidence,
            median_frames,
            hysteresis,
            val_iou
        );
        ensure!(
            self.temperature.is_none() || options.objective != Some(PretrainObjective::Byol),
            "--temperature requires SimCLR pretraining"
        );
        Ok(())
    }
}

impl TrainArgs {
    pub fn run(self, pretrain: bool) -> Result<()> {
        if let Some(data) = &self.data {
            crate::require_input(data, "dataset")?;
        }
        let mut request = if let Some(path) = self.resume {
            let mut request = TrainingRequest::resume(path);
            request.resume_in_place = self.project.is_none() && self.name.is_none();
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
                    let weights = crate::Weights {
                        model: self.model,
                        pretrained: self.pretrained,
                    };
                    TrainingInitialization::Pretrained(weights.resolve(!self.quiet && !self.json)?)
                };
                TrainingRequest::new(init, self.data.context("missing --data")?)
            };
            let auto = self.settings.batch == Some(-1);
            request.options.pretrain |= pretrain;
            request.options.audio.update(self.audio);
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
        if let Some(project) = self.project {
            request.run_root = project;
        }
        if let Some(name) = self.name {
            request.name = name;
        }
        let selected = self.device.selected();
        let device = selected.resolve()?;
        let mut output = progress::Output::new(self.json, self.quiet, selected);
        runtime::train_with(request, device, |event| output.update(event))?;
        Ok(())
    }
}

#[derive(Debug, Args)]
#[command(group(ArgGroup::new("source").required(true).multiple(false).args(["model","pretrained","checkpoint"])))]
pub struct ValArgs {
    /// Inference Burnpack to evaluate with --data.
    #[arg(long, requires = "data")]
    model: Option<PathBuf>,
    /// Evaluate a downloadable model. See 'waylon models --pretrained'.
    #[arg(
        long,
        value_name = "NAME",
        hide_possible_values = true,
        requires = "data"
    )]
    pretrained: Option<ModelId>,
    /// Dataset YAML, dataset directory, or a standalone val or test folder, CSV or TSV.
    #[arg(long, conflicts_with = "checkpoint")]
    data: Option<PathBuf>,
    /// Training checkpoint directory. Uses its saved dataset and defaults.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceSelection,
    /// Defaults to the checkpoint setting or 8 for an inference artifact.
    #[arg(long)]
    batch: Option<usize>,
    /// Window spacing in seconds, just like predict. Defaults to the model stride.
    #[arg(long)]
    stride: Option<f32>,
    /// Dataset split to evaluate.
    #[arg(long, value_enum, default_value = "val")]
    split: Split,
    /// Tag or event threshold for precision and recall. Defaults to the checkpoint or 0.25.
    #[arg(long)]
    confidence: Option<f32>,
    /// Reuse this epoch's validation cutoff and event settings, including on --split test.
    #[arg(long, conflicts_with_all = [
        "confidence", "stride", "iou", "median_frames", "hysteresis", "max_detections", "trim_overlap",
        "rolling_floor",
    ])]
    best_f1: bool,
    /// Smooth segmentation scores with an odd median width (1–255 frames).
    #[arg(long, hide_short_help = true)]
    median_frames: Option<usize>,
    /// Extend segments down to this fraction of the confidence threshold (0 < ratio <= 1).
    #[arg(long, hide_short_help = true)]
    hysteresis: Option<f32>,
    /// Detection suppression IoU. Defaults to the checkpoint or 0.45.
    #[arg(long)]
    iou: Option<f32>,
    /// Maximum detections kept per recording after suppression.
    #[arg(long)]
    max_detections: Option<usize>,
    /// Use the previous minute of audio to estimate the log-floor background on YOLO11.
    #[arg(long, hide_short_help = true)]
    rolling_floor: bool,
    /// Keep detections from the nearest window center in overlapping regions.
    #[arg(long, hide_short_help = true)]
    trim_overlap: bool,
    /// Print metrics as JSON.
    #[arg(long)]
    json: bool,
}

impl ValArgs {
    pub fn run(self) -> Result<()> {
        let (source, task, defaults) = if let Some(path) = self.checkpoint {
            let (task, defaults) = if self.best_f1 {
                runtime::checkpoint_best_f1_settings(&path)?
            } else {
                runtime::checkpoint_validation_settings(&path)?
            };
            (ValidationSource::Checkpoint(path), task, defaults)
        } else {
            let data = self.data.context("missing --data")?;
            crate::require_input(&data, "dataset")?;
            let model = crate::Weights {
                model: self.model,
                pretrained: self.pretrained,
            }
            .resolve(!self.json)?;
            let spec = ModelSpec::from_burnpack(&model)?;
            let defaults = if self.best_f1 {
                spec.best_f1_settings()?
            } else {
                ValidationOptions::default()
            };
            (
                ValidationSource::Model { model, data },
                spec.task,
                ValidationOptions {
                    batch: 8,
                    ..defaults
                },
            )
        };
        ensure!(
            self.confidence.is_none()
                || matches!(
                    task,
                    ModelTask::Tag | ModelTask::Detect | ModelTask::Segment
                ),
            "--confidence requires a tagger or detector, or a time segmentation model"
        );
        ensure!(
            task == ModelTask::Detect || (self.iou.is_none() && self.max_detections.is_none()),
            "--iou and --max-detections require a detector"
        );
        let result = runtime::validate_with_options(
            source,
            self.device.resolve()?,
            ValidationOptions {
                confidence: self.confidence.unwrap_or(defaults.confidence),
                median_frames: self.median_frames.unwrap_or(defaults.median_frames),
                hysteresis: self.hysteresis.unwrap_or(defaults.hysteresis),
                iou: self.iou.unwrap_or(defaults.iou),
                max_detections: self.max_detections.or(defaults.max_detections),
                rolling_floor: self.rolling_floor,
                trim_overlap: self.trim_overlap || defaults.trim_overlap,
                batch: self.batch.unwrap_or(defaults.batch),
                stride: self.stride.or(defaults.stride),
                split: self.split,
            },
        )?;
        if self.json {
            crate::print_pretty_json(&result)?;
        } else {
            crate::stdout(|out| writeln!(out, "{result}"))?;
        }
        Ok(())
    }
}
