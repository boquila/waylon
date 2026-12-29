use crate::{InferenceDevice, Weights};
use anyhow::{Context, ensure};
use clap::{Args, ValueEnum};
use std::{
    io::{self, IsTerminal, Read},
    num::{NonZeroU32, NonZeroUsize},
};
use waylon::{LiveStream, ModelTask, PredictOptions, Result, WindowOptions, WindowPrediction};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Format {
    S16le,
    F32le,
}

#[derive(Debug, Args)]
#[command(
    after_help = "Use the model rate shown by 'waylon info'. Times start at the first sample.
Overlapping windows can repeat events.

  ffmpeg -v error -i recording.wav -ac 1 -ar 16000 -f s16le - | waylon stream --pretrained mobilenet-v1"
)]
pub struct StreamArgs {
    #[command(flatten)]
    weights: Weights,
    /// Headerless little-endian mono PCM, signed 16-bit or float32.
    #[arg(long, value_enum, default_value = "s16le")]
    format: Format,
    /// Check that the input rate matches the model. No resampling.
    #[arg(long, value_name = "HZ")]
    sample_rate: Option<NonZeroU32>,
    #[command(flatten)]
    compute: InferenceDevice,
    /// Maximum windows per forward pass. Never wait for a full batch.
    #[arg(long, default_value = "1")]
    batch: NonZeroUsize,
    /// Window spacing in seconds.
    #[arg(long)]
    stride: Option<f32>,
    /// Minimum probability to report.
    #[arg(long)]
    confidence: Option<f32>,
    /// Limit classes or tags per window.
    #[arg(long)]
    top_k: Option<NonZeroUsize>,
    /// Report this exact class name. Repeat for more classes.
    #[arg(long, value_name = "NAME", conflicts_with_all = ["embeddings", "patch_embeddings"])]
    class: Vec<String>,
    /// Limit detections per window after suppression.
    #[arg(long, value_name = "N", hide_short_help = true)]
    max_detections: Option<NonZeroUsize>,
    /// Overlap threshold for detection suppression.
    #[arg(long, hide_short_help = true)]
    iou: Option<f32>,
    /// Estimate the YOLO11 noise floor from the previous minute.
    #[arg(long, hide_short_help = true)]
    rolling_floor: bool,
    /// Smooth segmentation scores within each window (odd width, 1–255).
    #[arg(long, default_value_t = 1, hide_short_help = true)]
    median_frames: usize,
    /// Extend segments down to this fraction of the confidence threshold.
    #[arg(long, default_value_t = 1., hide_short_help = true)]
    hysteresis: f32,
    /// Return embeddings instead of labels.
    #[arg(long)]
    embeddings: bool,
    /// Include spatial features and shape. Implies --embeddings.
    #[arg(long, hide_short_help = true)]
    patch_embeddings: bool,
}

impl StreamArgs {
    pub fn run(self, auto_threads: bool) -> Result<()> {
        ensure!(
            !io::stdin().is_terminal(),
            "pipe raw mono PCM to stdin. See 'waylon stream --help'"
        );
        let embeddings = self.embeddings || self.patch_embeddings;
        let mut options = PredictOptions::default();
        if let Some(iou) = self.iou {
            options.iou = iou;
        }
        let mut model = self.compute.load(
            self.weights.resolve(false)?,
            options,
            embeddings,
            auto_threads,
        )?;
        let task = if embeddings {
            ModelTask::Embeddings
        } else {
            model.task()
        };
        ensure!(
            self.iou.is_none() && self.max_detections.is_none() || task == ModelTask::Detect,
            "--iou and --max-detections require detection output"
        );
        ensure!(
            self.top_k.is_none() || matches!(task, ModelTask::Classify | ModelTask::Tag),
            "--top-k requires classification or tagging"
        );
        ensure!(
            self.confidence.is_none() || task != ModelTask::Embeddings,
            "embeddings have no confidence scores. Omit --confidence"
        );
        if !self.class.is_empty() {
            model = model.with_classes(self.class)?;
        }
        let mut audio = model.audio_config().clone();
        ensure!(
            self.sample_rate
                .is_none_or(|hz| hz.get() == audio.sample_rate),
            "{} expects {} Hz mono PCM. Use ffmpeg -ar {}",
            model.model_id(),
            audio.sample_rate,
            audio.sample_rate
        );
        let windows = WindowOptions {
            batch: self.batch.get(),
            stride: self.stride,
            top_k: self.top_k.map(NonZeroUsize::get),
            confidence: self.confidence,
            max_detections: self.max_detections.map(NonZeroUsize::get),
            rolling_floor: self.rolling_floor,
            median_frames: self.median_frames,
            hysteresis: self.hysteresis,
            embeddings,
            patch_embeddings: self.patch_embeddings,
            ..Default::default()
        };
        let stream = model.stream(windows)?;
        // Bound each push to one batch of output, even at very short strides.
        audio.stride = self.stride.unwrap_or(audio.stride);
        let samples = audio
            .stride_samples()
            .saturating_mul(windows.batch)
            .min(262_144);
        self.format.read(io::stdin().lock(), stream, samples)
    }
}

fn emit(row: &WindowPrediction) -> Result<bool> {
    crate::stdout(|out| {
        serde_json::to_writer(&mut *out, row)?;
        writeln!(out)
    })
}

impl Format {
    fn read(self, mut input: impl Read, mut stream: LiveStream<'_>, block: usize) -> Result<()> {
        let width = match self {
            Self::S16le => 2,
            Self::F32le => 4,
        };
        let mut bytes = vec![0; block * width];
        let mut pcm = Vec::with_capacity(block);
        let mut carry = 0;
        let mut empty = true;
        loop {
            // A pipe can split a sample across reads. Never wait for a whole
            // block when complete windows are already available.
            let n = match input.read(&mut bytes[carry..]) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                result => result.context("reading PCM from stdin")?,
            };
            if n == 0 {
                break;
            }
            empty = false;
            let count = carry + n;
            pcm.clear();
            match self {
                Self::S16le => pcm.extend(
                    bytes[..count]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.),
                ),
                Self::F32le => pcm.extend(
                    bytes[..count]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b)),
                ),
            }
            carry = count % width;
            bytes.copy_within(count - carry..count, 0);
            for row in stream.push(&pcm)? {
                if !emit(&row)? {
                    return Ok(());
                }
            }
        }
        ensure!(
            carry == 0,
            "incomplete {width}-byte PCM sample at end of stdin"
        );
        ensure!(!empty, "no PCM samples on stdin");
        if let Some(row) = stream.finish()? {
            emit(&row)?;
        }
        Ok(())
    }
}
