//! Versioned, self-describing native Burnpack artifacts.

use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

use crate::{
    AudioConfig, Device, ModelId, ModelTask, Result,
    features::{Compression, Framing},
    models::AudioNet,
};
use anyhow::{Context, ensure};
use burn_pack::{Bytes, Reader, Writer};
use burn_store::{ApplyResult, BurnpackStore, ModuleSnapshot, SafetensorsStore};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const FORMAT: &str = "waylon-v1";

pub(crate) fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(
        &mut fs::File::open(path).with_context(|| format!("opening {}", path.display()))?,
        &mut hash,
    )?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Everything needed to turn a waveform into a prediction, except the weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    pub architecture: ModelId,
    pub task: ModelTask,
    pub class_names: Vec<String>,
    pub audio: AudioConfig,
    /// Number of learned spatial prototypes per class. Zero uses a linear head.
    #[serde(default)]
    pub prototypes: usize,
    /// The imported encoder reconstructs BatchNorm from folded inference
    /// weights. Its stored moments are affine constants, not training data.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub folded_batch_norm: bool,
}

impl ModelId {
    /// Architecture defaults for training and packing a checkpoint.
    pub fn audio_config(self) -> AudioConfig {
        match self {
            Self::AstTiny => AudioConfig::ast_tiny(),
            Self::AstBase => AudioConfig::ast(),
            Self::Cnn6 => AudioConfig::cnn6(),
            Self::MobileNetV1 => AudioConfig::mobilenet_v1(),
            Self::Fmn04 | Self::Fmn10 => AudioConfig::frame_mel(),
            Self::Net2d => AudioConfig::net2d(),
            Self::Yolo11n | Self::Yolo11s => AudioConfig::yolo11(),
            Self::EfficientNetV2S => AudioConfig::efficientnet_v2_s(),
            Self::EfficientNetDual => AudioConfig::efficientnet_dual(),
            Self::EfficientNetB0 | Self::EfficientNetB3 => AudioConfig::efficientnet_b3(),
            _ => AudioConfig::default(),
        }
    }

    pub fn from_burnpack(path: impl AsRef<Path>) -> Result<Self> {
        Ok(ModelSpec::from_burnpack(path)?.architecture)
    }

    /// Default input grid as `[frequency bins, time frames]`.
    pub fn default_input_size(self) -> [usize; 2] {
        let audio = self.audio_config();
        [audio.n_bins, audio.frames()]
    }

    fn check_frontend(self, audio: &AudioConfig) -> Result<()> {
        let required = match self {
            Self::EfficientNetDual if audio.compression != Compression::DualPower => "dual-power",
            Self::EfficientNetV2S if audio.compression != Compression::DbImage => "normalized dB",
            Self::Net2d if audio.compression != Compression::PcenDenoise => "PCEN denoising",
            Self::Fmn04 | Self::Fmn10 if audio.compression != Compression::FrameMel => "frame-mel",
            Self::Yolo11n | Self::Yolo11s if audio.framing != Framing::Clip => "log-floor clip",
            _ => return Ok(()),
        };
        anyhow::bail!("{self} requires its {required} frontend")
    }

    /// Use the dataset's audio settings for scratch training unless the
    /// architecture requires a particular frontend. CLI overrides apply last.
    #[cfg(feature = "training")]
    pub fn training_audio(self, preferred: Option<&AudioConfig>) -> AudioConfig {
        preferred
            .filter(|audio| self.check_frontend(audio).is_ok())
            .cloned()
            .unwrap_or_else(|| self.audio_config())
    }
}

impl ModelSpec {
    pub fn new(architecture: ModelId, task: ModelTask, class_names: Vec<String>) -> Self {
        Self {
            architecture,
            task,
            class_names,
            audio: architecture.audio_config(),
            prototypes: 0,
            folded_batch_norm: false,
        }
    }

    /// Reject mismatched class tables, tasks and spectrogram dimensions.
    pub fn validate(&self) -> Result<()> {
        self.audio.validate()?;
        self.architecture.check_frontend(&self.audio)?;
        ensure!(
            self.task != ModelTask::Detect || self.audio.compression != Compression::DualPower,
            "event detection needs a single continuous frequency axis"
        );
        self.architecture
            .check_shape(self.audio.n_bins, self.audio.frames())?;
        let mut names = HashSet::new();
        for name in &self.class_names {
            ensure!(
                !name.trim().is_empty() && names.insert(name),
                "blank or duplicate class name {name:?}"
            );
        }
        self.architecture
            .check_head(self.task, self.class_names.len(), self.prototypes)
    }

    /// Read the manifest without materializing model tensors.
    pub fn from_burnpack(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let reader =
            Reader::from_file_exact(path).with_context(|| format!("opening {}", path.display()))?;
        Self::read(&reader)
    }

    fn read(reader: &Reader) -> Result<Self> {
        let meta = reader.metadata();
        ensure!(
            meta.get("waylon.format").is_some_and(|s| s == FORMAT),
            "expected a {FORMAT} Burnpack"
        );
        let text = meta
            .get("waylon.spec")
            .context("missing model specification")?;
        let spec: Self = serde_json::from_str(text).context("invalid model specification")?;
        spec.validate()?;
        Ok(spec)
    }

    pub fn init(&self, device: &Device) -> Result<AudioNet> {
        self.validate()?;
        let net = AudioNet::new(
            self.architecture,
            self.task,
            self.class_names.len(),
            [self.audio.n_bins, self.audio.frames()],
            self.prototypes,
            device,
        )?;
        Ok(if self.folded_batch_norm {
            net.with_fixed_batch_stats()
        } else {
            net
        })
    }
}

pub(crate) fn check_applied(result: ApplyResult) -> Result<()> {
    ensure!(
        result.errors.is_empty()
            && result.missing.is_empty()
            && result.unused.is_empty()
            && result.skipped.is_empty()
            && !result.applied.is_empty(),
        "weights do not match the requested model:\n{result}"
    );
    Ok(())
}

pub(crate) fn load(path: &Path, device: &Device) -> Result<(ModelSpec, AudioNet)> {
    load_for(path, device, None)
}

pub(crate) fn load_for(
    path: &Path,
    device: &Device,
    expected: Option<ModelId>,
) -> Result<(ModelSpec, AudioNet)> {
    // A live file-backed tensor on Windows blocks replacing last.bpk while
    // a predictor is using the previous epoch. Keep an owned snapshot there.
    #[cfg(windows)]
    let reader = Reader::from_bytes(Bytes::from_bytes_vec(
        fs::read(path).with_context(|| format!("reading {}", path.display()))?,
    ))?;
    #[cfg(not(windows))]
    let reader =
        Reader::from_file_exact(path).with_context(|| format!("opening {}", path.display()))?;
    load_reader(reader, device, expected)
}

pub(crate) fn load_bytes(data: &[u8], device: &Device) -> Result<(ModelSpec, AudioNet)> {
    load_reader(
        Reader::from_bytes(Bytes::from_bytes_vec(data.to_vec()))?,
        device,
        None,
    )
}

fn load_reader(
    reader: Reader,
    device: &Device,
    expected: Option<ModelId>,
) -> Result<(ModelSpec, AudioNet)> {
    // Read metadata and all tensors from the same generation, even if a
    // training process atomically replaces the artifact during this load.
    let spec = ModelSpec::read(&reader)?;
    if let Some(id) = expected {
        ensure!(
            id == spec.architecture,
            "Burnpack architecture is {}, but {id} was requested",
            spec.architecture
        );
    }
    let mut net = spec.init(device)?.for_inference();
    check_applied(net.apply(reader.into_tensors()?, None, None, false))?;
    Ok((spec, net))
}

pub(crate) fn save(net: &AudioNet, spec: &ModelSpec, path: &Path, replace: bool) -> Result<()> {
    spec.validate()?;
    if !replace {
        ensure!(!path.try_exists()?, "{} already exists", path.display());
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    // Optimizer identities are random and only belong in resumable checkpoints.
    // Omitting them makes identical inference snapshots byte-for-byte identical
    // and lets two independent fine-tunes allocate fresh parameter identities.
    let mut tensors = net.collect(None, None, false);
    for tensor in &mut tensors {
        tensor.param_id = None;
    }
    let mut writer = Writer::new(tensors);
    for (key, value) in BurnpackStore::default_metadata() {
        writer = writer.with_metadata(&key, &value);
    }
    // Burnpack stages the complete file before publishing it atomically.
    writer
        .auto_extension(false)
        .overwrite(replace)
        .with_metadata("waylon.format", FORMAT)
        .with_metadata("waylon.spec", &serde_json::to_string(spec)?)
        .write_to_file(path)
        .with_context(|| format!("saving {}", path.display()))?;
    Ok(())
}

/// Result of a successful, strict weight import.
#[derive(Debug, Clone, Serialize)]
pub struct PackedWeights {
    pub output: PathBuf,
    pub architecture: ModelId,
    pub task: ModelTask,
    pub tensors: usize,
    pub bytes: u64,
    pub sha256: String,
}

pub fn pack_weights(model_id: ModelId, input: impl AsRef<Path>) -> Result<PackedWeights> {
    let input = input.as_ref();
    pack_weights_to(
        model_id,
        input,
        input.with_extension("json"),
        model_id.artifact_filename(),
    )
}

/// Import a tensor-only SafeTensors state and a JSON manifest. Missing audio
/// fields use the architecture preset. An existing output is never replaced.
pub fn pack_weights_to(
    model_id: ModelId,
    input: impl AsRef<Path>,
    metadata: impl AsRef<Path>,
    output: impl AsRef<Path>,
) -> Result<PackedWeights> {
    let metadata = metadata.as_ref();
    let data = fs::read(metadata).with_context(|| format!("reading {}", metadata.display()))?;
    let mut json: serde_json::Value = serde_json::from_slice(&data)?;
    if let Some(obj) = json.as_object_mut() {
        let mut preset = serde_json::to_value(model_id.audio_config())?;
        if let Some(fields) = obj.get("audio") {
            let fields = fields.as_object().context("audio must be a JSON object")?;
            preset.as_object_mut().unwrap().extend(fields.clone());
        }
        obj.insert("audio".into(), preset);
    }
    let spec: ModelSpec = serde_json::from_value(json)?;
    ensure!(
        spec.architecture == model_id,
        "metadata architecture {} differs from {model_id}",
        spec.architecture
    );
    let mut net = spec.init(&Device::flex())?.for_inference();
    let mut store = SafetensorsStore::from_file(input.as_ref());
    let result = net.load_from(&mut store)?;
    let tensors = result.applied.len();
    check_applied(result)?;
    let output = output.as_ref().to_owned();
    save(&net, &spec, &output, false)?;
    Ok(PackedWeights {
        bytes: fs::metadata(&output)?.len(),
        sha256: digest(&output)?,
        output,
        architecture: model_id,
        task: spec.task,
        tensors,
    })
}
