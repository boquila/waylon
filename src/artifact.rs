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
    validation::{Split, ValidationOptions},
};
use anyhow::{Context, ensure};
use burn_pack::{Bytes, Reader, Writer};
use burn_store::{
    ApplyResult, BurnpackStore, ModuleAdapter, ModuleContext, ModuleSnapshot, SafetensorsStore,
    StoreTensor,
};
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

// Diagnose common mix-ups only on failure. A successful load opens one
// generation, even if a training process rotates the artifact concurrently.
fn open_pack(path: &Path) -> Result<Reader> {
    let error = match Reader::from_file_exact(path) {
        Ok(reader) => return Ok(reader),
        Err(error) => error,
    };
    if path.is_dir() {
        let checkpoint = path.join("manifest.json").is_file() && path.join("model.bpk").is_file();
        if checkpoint {
            anyhow::bail!(
                "{} is a training checkpoint. Use exports/best.bpk or run 'waylon export-checkpoint --checkpoint \"{}\" --output model.bpk'",
                path.display(),
                path.display()
            );
        }
        for file in [
            "exports/best.bpk",
            "exports/last.bpk",
            "best.bpk",
            "last.bpk",
        ] {
            let model = path.join(file);
            if model.is_file() {
                anyhow::bail!(
                    "{} is a directory. Try --model \"{}\"",
                    path.display(),
                    model.display()
                );
            }
        }
        anyhow::bail!(
            "{} is a directory. Choose an exported .bpk file",
            path.display()
        );
    }
    if !path.exists()
        && let Some(id) = path.to_str().and_then(|v| v.parse::<ModelId>().ok())
    {
        if id.has_pretrained_weights() {
            anyhow::bail!(
                "--model needs a .bpk file. Use --pretrained {id} to download or --architecture {id} to train from scratch"
            );
        }
        anyhow::bail!("--model needs a .bpk file. Use --architecture {id} to train from scratch");
    }
    if path.is_file()
        && path.extension().and_then(|v| v.to_str()).is_some_and(|v| {
            ["onnx", "pt", "pth", "tflite", "keras", "h5", "safetensors"]
                .iter()
                .any(|ext| ext.eq_ignore_ascii_case(v))
        })
    {
        anyhow::bail!(
            "{} needs conversion to .bpk. See 'waylon pack-weights --help' for supported inputs",
            path.display()
        );
    }
    Err(error).with_context(|| format!("opening {}", path.display()))
}

/// Everything needed to turn a waveform into a prediction, except the weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    pub architecture: ModelId,
    pub task: ModelTask,
    pub class_names: Vec<String>,
    pub audio: AudioConfig,
    /// Number of learned spatial prototypes per class. Zero uses the architecture's standard head.
    #[serde(default)]
    pub prototypes: usize,
    /// The imported encoder reconstructs BatchNorm from folded inference
    /// weights. Its stored moments are affine constants, not training data.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub folded_batch_norm: bool,
    /// Settings for this epoch's highest validation F1. Absent without a true
    /// positive or for checkpoints packed without validation. Always opt-in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_f1_settings: Option<ValidationOptions>,
}

impl ModelId {
    /// Architecture defaults for training and packing a checkpoint.
    pub fn audio_config(self) -> AudioConfig {
        match self {
            Self::AstTiny => AudioConfig::ast_tiny(),
            Self::AstBase => AudioConfig::ast(),
            Self::Cnn6 => AudioConfig::cnn6(),
            Self::MobileNetV1 => AudioConfig::mobilenet_v1(),
            Self::Mn04 | Self::Mn10 => AudioConfig::efficient_mel(),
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
            Self::Mn04 | Self::Mn10 if audio.compression != Compression::EfficientMel => {
                "efficient-mel"
            }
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
            best_f1_settings: None,
        }
    }

    /// Reject mismatched class tables, tasks and spectrogram dimensions.
    pub fn validate(&self) -> Result<()> {
        self.audio.validate()?;
        if let Some(settings) = self.best_f1_settings {
            ensure!(
                matches!(
                    self.task,
                    ModelTask::Tag | ModelTask::Detect | ModelTask::Segment
                ) && settings.split == Split::Val
                    && settings.stride.is_none()
                    && !settings.rolling_floor,
                "expected validation settings at the model's training stride"
            );
            settings.check(self.task)?;
        }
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

    /// Read the threshold, smoothing and suppression settings selected on
    /// validation. Set [`ValidationOptions::split`] to [`Split::Test`] to
    /// measure held-out accuracy without tuning again.
    pub fn best_f1_settings(&self) -> Result<ValidationOptions> {
        self.best_f1_settings.context(
            "no validation cutoff saved for this model. Use --confidence with an explicit value",
        )
    }

    /// Read the manifest without materializing model tensors.
    pub fn from_burnpack(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::read(&open_pack(path)?)
    }

    fn read(reader: &Reader) -> Result<Self> {
        let meta = reader.metadata();
        if matches!(
            meta.get("waylon.format").map(String::as_str),
            Some("waylon-training-v1" | "waylon-ema-v1" | "waylon-target-v1")
        ) {
            anyhow::bail!(
                "training weights need their checkpoint directory. Use exports/best.bpk or 'waylon export-checkpoint --checkpoint DIR --output model.bpk'"
            );
        }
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
    load_for(path, device, LoadTarget::Full)
}

pub(crate) enum LoadTarget {
    Full,
    Require(ModelId),
    Embeddings,
}

pub(crate) fn load_for(
    path: &Path,
    device: &Device,
    target: LoadTarget,
) -> Result<(ModelSpec, AudioNet)> {
    load_reader(open_pack(path)?, device, target)
}

pub(crate) fn load_bytes(data: &[u8], device: &Device) -> Result<(ModelSpec, AudioNet)> {
    let bytes = read_aligned(data, data.len())?;
    load_reader(Reader::from_bytes(bytes)?, device, LoadTarget::Full)
}

// Read directly into Burn's tensor storage. Bytes::from_bytes_vec would
// allocate a second copy of the entire payload to align it.
pub(crate) fn read_aligned(mut source: impl std::io::Read, len: usize) -> Result<Bytes> {
    let mut bytes = Bytes::zeroed_aligned(len, burn_pack::TENSOR_ALIGNMENT as usize)
        .map_err(|_| anyhow::anyhow!("could not allocate {len} bytes for Burnpack"))?;
    source.read_exact(&mut bytes)?;
    Ok(bytes.into_shared())
}

// Live file-backed tensors block replacement of last.bpk on Windows.
// Read only validated tensor ranges from the original open file.
#[cfg(windows)]
fn detach_tensor(tensor: burn_pack::Tensor) -> Result<burn_pack::Tensor> {
    use std::io::{Seek, SeekFrom};

    let (name, dtype, shape, param_id, bytes) = tensor.into_parts()?;
    let bytes = if let Some(window) = bytes.file_window() {
        let (mut file, offset, len) = window?;
        file.seek(SeekFrom::Start(offset))?;
        read_aligned(file, usize::try_from(len)?)?
    } else {
        bytes
    };
    Ok(burn_pack::Tensor::new(name, dtype, shape, param_id, bytes))
}

fn load_reader(
    reader: Reader,
    device: &Device,
    target: LoadTarget,
) -> Result<(ModelSpec, AudioNet)> {
    // Read metadata and all tensors from the same generation, even if a
    // training process atomically replaces the artifact during this load.
    let mut spec = ModelSpec::read(&reader)?;
    if let LoadTarget::Require(id) = target {
        ensure!(
            id == spec.architecture,
            "Burnpack architecture is {}, but {id} was requested",
            spec.architecture
        );
    }
    // Apply the original graph so missing, extra or malformed head tensors
    // still fail strict validation. Flex keeps their file windows lazy until
    // we drop the head, before folding or transferring the encoder to WGPU.
    let encoder_only = matches!(target, LoadTarget::Embeddings)
        && spec.architecture.supports(ModelTask::Embeddings);
    let mut net = spec.init(device)?.for_inference();
    let tensors = reader.into_tensors()?;
    #[cfg(windows)]
    let tensors = tensors
        .into_iter()
        .map(|tensor| {
            if encoder_only && !tensor.name.starts_with("encoder.") {
                Ok(tensor)
            } else {
                detach_tensor(tensor)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    check_applied(net.apply(tensors, None, None, false))?;
    if encoder_only {
        net = net.into_embeddings();
        spec.task = ModelTask::Embeddings;
        spec.best_f1_settings = None;
        spec.class_names = Vec::new();
        spec.prototypes = 0;
    }
    Ok((spec, net))
}

/// Check each weight during the writer's existing readback, before it publishes the file.
pub(crate) struct FiniteWeights;

impl ModuleAdapter for FiniteWeights {
    fn adapt(&self, tensor: StoreTensor, _: ModuleContext<'_>) -> StoreTensor {
        if tensor.dtype() != burn_pack::DType::F32 {
            return tensor;
        }
        let tensor = tensor.into_pack();
        burn_pack::Tensor::deferred(
            tensor.name.clone(),
            tensor.dtype,
            tensor.shape.clone(),
            tensor.param_id,
            tensor.byte_len(),
            move || {
                let bytes = tensor.to_bytes()?;
                let finite = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .fold(true, |ok, &word| ok & f32::from_le_bytes(word).is_finite());
                if !finite {
                    return Err(burn_pack::Error::ValidationError(
                        "non-finite model weight".into(),
                    ));
                }
                Ok(bytes)
            },
        )
        .into()
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(Self)
    }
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
    let mut tensors = net.collect(None, Some(Box::new(FiniteWeights)), false);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_reads_share_storage_and_reject_invalid_lengths() -> Result<()> {
        let data = b"abc";
        let bytes = read_aligned(&data[..], data.len())?;
        assert_eq!(&bytes[..], data);
        assert!(bytes.align() >= burn_pack::TENSOR_ALIGNMENT as usize);
        assert_eq!(bytes.as_ptr(), bytes.clone().as_ptr());
        assert!(read_aligned(std::io::empty(), 0)?.is_empty());
        assert!(read_aligned(&data[..], data.len() + 1).is_err());
        assert!(read_aligned(std::io::empty(), usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn embedding_load_rejects_mismatched_and_missing_heads() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.bpk");
        let device = Device::flex();
        let mut spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Classify, vec!["a".into()]);
        let mut net = spec.init(&device)?.for_inference();
        spec.class_names.push("b".into());
        for missing in [false, true] {
            if missing {
                net.classifier = None;
            }
            save(&net, &spec, &path, true)?;
            let error = load_for(&path, &device, LoadTarget::Embeddings).unwrap_err();
            assert!(error.to_string().contains("classifier."), "{error}");
        }
        Ok(())
    }

    #[test]
    fn live_model_survives_atomic_replacement() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("last.bpk");
        let device = Device::flex();
        let mut spec = ModelSpec::new(
            ModelId::TinyCnn,
            ModelTask::Classify,
            vec!["a".into(), "b".into()],
        );
        save(&spec.init(&device)?.for_inference(), &spec, &path, false)?;
        let original = digest(&path)?;
        let (old_spec, old_net) = load(&path, &device)?;
        let (encoder_spec, encoder) = load_for(&path, &device, LoadTarget::Embeddings)?;
        let mut invalid = old_net.clone();
        let head = invalid.classifier.as_mut().unwrap();
        head.weight = head.weight.clone().map(|w| w.mul_scalar(f32::NAN));
        let error = save(&invalid, &old_spec, &path, true).unwrap_err();
        assert!(format!("{error:#}").contains("non-finite model weight"));
        assert_eq!(digest(&path)?, original);

        spec.class_names.push("c".into());
        save(&spec.init(&device)?.for_inference(), &spec, &path, true)?;
        assert_eq!(ModelSpec::from_burnpack(&path)?, spec);
        let snapshot = dir.path().join("old.bpk");
        save(&old_net, &old_spec, &snapshot, false)?;
        assert_eq!(digest(&snapshot)?, original);
        assert!(encoder.classifier.is_none());
        save(&encoder, &encoder_spec, &snapshot, true)?;
        assert_eq!(load(&snapshot, &device)?.0.task, ModelTask::Embeddings);
        Ok(())
    }
}
