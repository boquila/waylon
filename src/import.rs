//! Convert a supported upstream checkpoint to a self-contained Burnpack.
//! Local input is the default. Downloads require an explicit preset.

mod cache;

use crate::{ModelId, ModelTask, PackedWeights, Result, models::Family, pack_weights_to, python};
use anyhow::{Context, bail, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Source of the upstream checkpoint.
#[derive(Clone, Debug)]
pub enum WeightSource {
    /// A local checkpoint or waveform graph.
    File(PathBuf),
    /// A pinned, SHA-256 verified checkpoint, including published format conversions.
    Pretrained,
    /// A pinned, SHA-256 verified checkpoint and labels from the model authors.
    Official,
}

/// Options for upstream checkpoint conversion. The model determines the input format.
#[derive(Clone, Debug, Default, clap::Args)]
#[group(id = "import_options", multiple = true)]
pub struct ImportOptions {
    /// Local ordered class names in text, CSV or JSON.
    #[arg(long)]
    pub labels: Option<PathBuf>,
    /// CSV column containing the class names.
    #[arg(
        long,
        requires = "labels",
        hide_short_help = true,
        help_heading = "Conversion"
    )]
    pub label_column: Option<String>,
    /// CSV column containing zero-based class indices.
    #[arg(
        long,
        requires = "labels",
        hide_short_help = true,
        help_heading = "Conversion"
    )]
    pub index_column: Option<String>,
    /// Override the converted task. See 'waylon models --pretrained' for download options.
    #[arg(long)]
    pub task: Option<ModelTask>,
    /// Multiply EfficientNet-B0/B3 logits by this positive factor.
    #[arg(long, hide_short_help = true, help_heading = "Conversion")]
    pub logit_scale: Option<f32>,
    /// Add to EfficientNet-B0/B3 logits after scaling.
    #[arg(
        long,
        allow_hyphen_values = true,
        hide_short_help = true,
        help_heading = "Conversion"
    )]
    pub logit_bias: Option<f32>,
    /// Python executable with converter dependencies. Defaults to WAYLON_PYTHON or uv.
    #[arg(long, hide_short_help = true, help_heading = "Conversion")]
    pub python: Option<PathBuf>,
}

impl ModelId {
    fn converter_files(self) -> Result<impl Iterator<Item = (&'static str, &'static str)>> {
        let script = match self.family() {
            Family::Ast(_) => include_str!("../tools/converters/transformer.py"),
            Family::Cnn6 => include_str!("../tools/converters/cnn6.py"),
            Family::MobileNetV1 => include_str!("../tools/converters/mobilenet.py"),
            Family::MobileNetV3 => include_str!("../tools/converters/fmn.py"),
            Family::EfficientNet(_) => include_str!("../tools/converters/efficientnet.py"),
            Family::EfficientNetDual => include_str!("../tools/converters/efficientnet_dual.py"),
            Family::EfficientNetV2S => include_str!("../tools/converters/efficientnet_v2.py"),
            Family::Net2d => include_str!("../tools/converters/net2d.py"),
            Family::Yolo11 => include_str!("../tools/converters/yolo11.py"),
            Family::Compact => {
                bail!("{self} has no upstream converter. Use --state for a native tensor snapshot")
            }
        };
        let files = [
            ("convert.py", script),
            ("weights.py", include_str!("../tools/converters/weights.py")),
        ];
        let lite = (self == Self::EfficientNetDual)
            .then_some(("lite.py", include_str!("../tools/converters/lite.py")));
        Ok(files.into_iter().chain(lite))
    }
}

/// Convert the selected checkpoint, then validate every tensor against a native
/// graph. Intermediate files are private to the conversion and removed on exit.
/// The destination must be new. Pass a Python interpreter or install `uv`.
pub fn import_weights(
    architecture: ModelId,
    source: WeightSource,
    output: impl AsRef<Path>,
    options: ImportOptions,
) -> Result<PackedWeights> {
    let output = output.as_ref();
    ensure!(!output.try_exists()?, "{} already exists", output.display());
    let staging = tempfile::Builder::new()
        .prefix("waylon-weights-")
        .tempdir()?;
    let dir = staging.path();
    for (name, code) in architecture.converter_files()? {
        fs::write(dir.join(name), code)?;
    }
    let entry = dir.join("convert.py");
    let mut command = python::script(options.python.as_deref(), &entry)?;
    if matches!(architecture.family(), Family::MobileNetV3) {
        command.arg("--architecture").arg(architecture.as_str());
    }
    match source {
        WeightSource::Official | WeightSource::Pretrained => {
            ensure!(
                !matches!(source, WeightSource::Official) || architecture.has_official_weights(),
                "no official download for {architecture}. Run 'waylon models --pretrained' for downloads"
            );
            ensure!(
                architecture.has_pretrained_weights(),
                "no download for {architecture}. Use --source with local weights or run 'waylon models --pretrained'"
            );
            if let Some(task) = options.task {
                ensure!(
                    architecture.pretrained_tasks().contains(&task),
                    "no {task} download for {architecture}. Run 'waylon models --pretrained --task {task}'"
                );
            }
            ensure!(
                options.labels.is_none(),
                "pretrained downloads supply their own labels"
            );
            command.arg(if architecture.has_official_weights() {
                "--official"
            } else {
                "--pretrained"
            });
        }
        WeightSource::File(path) => {
            ensure!(path.is_file(), "missing source file {}", path.display());
            command.arg("--source").arg(std::path::absolute(path)?);
        }
    }
    if let Some(labels) = options.labels {
        ensure!(labels.is_file(), "missing class table {}", labels.display());
        command.arg("--labels").arg(std::path::absolute(labels)?);
    }
    for (flag, value) in [
        ("--label-column", options.label_column),
        ("--index-column", options.index_column),
    ] {
        if let Some(value) = value {
            command.arg(flag).arg(value);
        }
    }
    if let Some(task) = options.task {
        ensure!(
            architecture.supports(task),
            "{architecture} does not support {task}"
        );
        match architecture.family() {
            Family::Net2d | Family::Yolo11 => {}
            Family::MobileNetV3 if !architecture.is_efficient_at() => {
                ensure!(
                    matches!(task, ModelTask::Segment | ModelTask::Embeddings),
                    "frame-wise MobileNet imports support segment or embeddings"
                );
                command.arg("--task").arg(task.as_str());
            }
            Family::MobileNetV3 if task == ModelTask::Segment => {
                bail!("EfficientAT imports support tag, classify or embeddings")
            }
            Family::Cnn6 => ensure!(
                task == ModelTask::Tag,
                "the CNN6 converter imports an AudioSet tagger"
            ),
            _ => {
                command.arg("--task").arg(task.as_str());
            }
        }
    }
    for (flag, value) in [
        ("--logit-scale", options.logit_scale),
        ("--logit-bias", options.logit_bias),
    ] {
        if let Some(value) = value {
            ensure!(
                matches!(architecture.family(), Family::EfficientNet(_)),
                "{flag} requires efficientnet-b0 or efficientnet-b3"
            );
            command.arg(flag).arg(value.to_string());
        }
    }
    let state = dir.join("converted.safetensors");
    command.arg("--output").arg(&state);
    python::run(command, "weight conversion")?;
    pack_weights_to(architecture, &state, state.with_extension("json"), output)
        .with_context(|| format!("packing converted {architecture} tensors"))
}
