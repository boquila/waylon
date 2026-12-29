//! Translate an inference artifact to a checked standalone waveform graph.
//!
//! Only the export step invokes Python. A local Python interpreter may be
//! specified to use an existing environment without network access.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, ensure};
use burn::tensor::{
    Tensor, TensorData,
    activation::{sigmoid, softmax},
};
use burn_store::{ModuleSnapshot, SafetensorsStore};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

use crate::{ModelId, ModelTask, Predictor, Result, models::Output, predictor::values};

mod detection;
mod format;
pub use format::{ExternalDataPolicy, OnnxData, OnnxPrecision, OnnxProfile};

#[derive(Debug, Clone, clap::Args)]
pub struct OnnxExportOptions {
    /// Batch dimension used for verification and for static exports.
    #[arg(long, default_value_t = 1)]
    pub batch: usize,
    /// Preserve a symbolic batch dimension. Window duration stays fixed.
    #[arg(long)]
    pub dynamic_batch: bool,
    /// Full outputs, only the task outputs, or just pooled embeddings.
    #[arg(long, default_value = "portable")]
    pub profile: OnnxProfile,
    /// Use mixed FP16 for learned convolutions and matrices. Waveforms and outputs stay FP32.
    /// Near ties can change class rankings and detection peaks.
    #[arg(long, default_value = "fp32")]
    pub precision: OnnxPrecision,
    /// Store large tensors beside the graph. Auto splits graphs above 1 GiB.
    #[arg(long, default_value = "never")]
    pub external_data: ExternalDataPolicy,
    /// ONNX operator set version (17–19).
    #[arg(long, default_value_t = 17, value_parser = clap::value_parser!(u32).range(17..=19))]
    pub opset: u32,
    /// Apply portable ONNX Runtime graph optimizations before verification.
    #[arg(long)]
    pub simplify: bool,
    /// Rebuild the graph and require identical serialized bytes.
    #[arg(long)]
    pub reproducible: bool,
    /// Preserve the tensor snapshot, scripts and reference outputs for inspection.
    #[arg(long)]
    pub keep_intermediate: bool,
    /// Existing interpreter with numpy, onnx, onnxruntime and safetensors.
    /// When absent, try WAYLON_PYTHON, then uv with inline dependencies.
    #[arg(long)]
    pub python: Option<PathBuf>,
    /// Replace the target only after all numerical checks pass.
    #[arg(long)]
    pub force: bool,
}

impl Default for OnnxExportOptions {
    fn default() -> Self {
        Self {
            batch: 1,
            dynamic_batch: false,
            profile: OnnxProfile::Portable,
            precision: OnnxPrecision::Fp32,
            external_data: ExternalDataPolicy::Never,
            opset: 17,
            simplify: false,
            reproducible: false,
            keep_intermediate: false,
            python: None,
            force: false,
        }
    }
}

/// A verified export and its maximum absolute deviation per checked tensor.
/// Detection fields compare the Rust and ONNX decoders on the same dense
/// scores, in seconds and Hz. Precision changes in the encoder can move peaks.
#[derive(Debug, Clone, Serialize)]
pub struct OnnxExport {
    pub output: PathBuf,
    pub batch: usize,
    pub dynamic_batch: bool,
    pub profile: OnnxProfile,
    pub precision: OnnxPrecision,
    /// Tensors exposed by the deployed graph, in order.
    pub outputs: Vec<String>,
    /// Keep this file next to the graph if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_data: Option<OnnxData>,
    pub opset: u32,
    pub bytes: u64,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intermediate: Option<PathBuf>,
    pub max_absolute_errors: BTreeMap<String, f32>,
}

fn write_floats(path: &Path, data: &[f32]) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    for x in data {
        file.write_all(&x.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

type Shapes = BTreeMap<&'static str, Vec<usize>>;

fn record<const D: usize>(
    dir: &Path,
    shapes: &mut Shapes,
    name: &'static str,
    tensor: Tensor<D>,
) -> Result<()> {
    shapes.insert(name, tensor.dims()[1..].to_vec());
    write_floats(&dir.join(format!("{name}.f32")), &values(tensor)?)
}

/// Build the numerical reference using the same Flex network as prediction.
/// Different examples catch accidental broadcasting across the batch axis.
fn snapshot(
    dir: &Path,
    predictor: &Predictor,
    options: &OnnxExportOptions,
) -> Result<Option<detection::Verifier>> {
    let cfg = predictor.audio_config();
    let batch = options.batch;
    let [bins, frames] = predictor.input_size();
    let samples = cfg.window_samples();
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut wave = Vec::new();
    wave.try_reserve_exact(
        samples
            .checked_mul(batch)
            .context("waveform batch too large")?,
    )?;
    let mut features = Vec::new();
    features.try_reserve_exact(
        (bins * frames)
            .checked_mul(batch)
            .context("feature batch too large")?,
    )?;
    for _ in 0..batch {
        let start = wave.len();
        wave.extend((0..samples).map(|_| rng.random_range(-0.15f32..0.15)));
        features.extend(predictor.frontend.extract(&wave[start..])?);
    }
    write_floats(&dir.join("waveform.f32"), &wave)?;
    let x = Tensor::from_data(
        TensorData::new(features, [batch, 1, bins, frames]),
        &predictor.device,
    );
    let mut shapes = Shapes::new();
    let mut detector = None;
    record(dir, &mut shapes, "spectrogram", x.clone())?;
    let net = &predictor.net;
    let (output, spatial, embedding) = net.forward_with_features(x);
    record(dir, &mut shapes, "spatial_embedding", spatial)?;
    record(dir, &mut shapes, "embedding", embedding)?;
    if predictor.task() != ModelTask::Embeddings {
        match output {
            Output::Logits(logits) => {
                record(dir, &mut shapes, "label", logits.clone())?;
                let scores = if predictor.task() == ModelTask::Classify {
                    softmax(logits, 1)
                } else {
                    sigmoid(logits)
                };
                record(dir, &mut shapes, "scores", scores)?;
            }
            Output::Frames(logits) => {
                // Preserve every time step. Interval stitching spans windows
                // and belongs to the caller of the waveform graph.
                record(dir, &mut shapes, "label", logits.clone())?;
                record(dir, &mut shapes, "scores", sigmoid(logits))?;
            }
            Output::Dense(raw) => {
                let [_, c, h, w] = raw.dims();
                let count = if predictor.model_id() == ModelId::Net2d {
                    50.min(h * w)
                } else {
                    crate::postprocess::WINDOW_LIMIT.min(h * w * predictor.class_names().len())
                };
                for name in [
                    "scores",
                    "class_id",
                    "start_time",
                    "end_time",
                    "low_freq",
                    "high_freq",
                ] {
                    shapes.insert(name, vec![count]);
                }
                detector = Some(detection::Verifier {
                    spec: predictor.spec().clone(),
                    shape: [c, h, w],
                    count,
                });
                record(dir, &mut shapes, "dense", raw)?;
            }
            Output::Embeddings(_) => anyhow::bail!("missing task head"),
        }
    }

    net.save_into(&mut SafetensorsStore::from_file(
        dir.join("weights.safetensors"),
    ))?;
    let metadata = serde_json::json!({
        "version":env!("CARGO_PKG_VERSION"), "model":predictor.spec(), "batch":batch,
        "opset":options.opset, "simplify":options.simplify, "reproducible":options.reproducible,
        "profile":options.profile, "precision":options.precision, "external_data":options.external_data,
        "dynamic_batch":options.dynamic_batch, "frames":frames, "samples":samples,
        "window":predictor.frontend.window(), "filterbank":predictor.frontend.filterbank(),
        "secondary_band":predictor.frontend.secondary_band(),
        "spectral_frames": cfg.stft_frames(),
        "inferno": predictor.model_id().is_yolo11().then_some(crate::features::INFERNO.as_slice()),
        "padding":cfg.padding(), "pcen_coefficient":cfg.pcen_coefficient(), "shapes":shapes,
    });
    fs::write(dir.join("export.json"), serde_json::to_vec(&metadata)?)?;
    Ok(detector)
}

fn convert(dir: &Path, python: Option<&Path>) -> Result<()> {
    for (name, script) in [
        ("convert.py", include_str!("../tools/onnx/convert.py")),
        ("deployment.py", include_str!("../tools/onnx/deployment.py")),
        ("frontend.py", include_str!("../tools/onnx/frontend.py")),
        (
            "frontend_floor.py",
            include_str!("../tools/onnx/frontend_floor.py"),
        ),
        (
            "frontend_ast.py",
            include_str!("../tools/onnx/frontend_ast.py"),
        ),
        (
            "frontend_v2.py",
            include_str!("../tools/onnx/frontend_v2.py"),
        ),
        ("compact.py", include_str!("../tools/onnx/compact.py")),
        ("mobilenet.py", include_str!("../tools/onnx/mobilenet.py")),
        ("fmn.py", include_str!("../tools/onnx/fmn.py")),
        (
            "transformer.py",
            include_str!("../tools/onnx/transformer.py"),
        ),
        (
            "efficientnet_dual.py",
            include_str!("../tools/onnx/efficientnet_dual.py"),
        ),
        (
            "efficientnet.py",
            include_str!("../tools/onnx/efficientnet.py"),
        ),
        ("net2d.py", include_str!("../tools/onnx/net2d.py")),
        ("yolo11.py", include_str!("../tools/onnx/yolo11.py")),
        (
            "efficientnet_v2.py",
            include_str!("../tools/onnx/efficientnet_v2.py"),
        ),
        ("detection.py", include_str!("../tools/onnx/detection.py")),
    ] {
        fs::write(dir.join(name), script)?;
    }
    let script = crate::python::script(python, &dir.join("convert.py"))?;
    crate::python::run(script, "ONNX conversion or verification")
}

/// Export a complete waveform model. The checked graph is staged beside
/// the destination so a failure leaves any previous export untouched.
pub fn export_onnx(
    model: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: OnnxExportOptions,
) -> Result<OnnxExport> {
    let output = output.as_ref();
    ensure!(options.batch > 0, "batch must be positive");
    ensure!(
        (17..=19).contains(&options.opset),
        "opset must be between 17 and 19"
    );
    ensure!(
        output
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx")),
        "expected an .onnx output path"
    );
    ensure!(
        options.force || !output.try_exists()?,
        "{} already exists. Use --force to replace it",
        output.display()
    );
    if output.try_exists()? {
        ensure!(
            fs::canonicalize(model.as_ref())? != fs::canonicalize(output)?,
            "output would replace the input model"
        );
    }
    let predictor = Predictor::for_export(model.as_ref())?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut staging = tempfile::Builder::new()
        .prefix(".waylon-export-")
        .tempdir_in(parent)?;
    if options.keep_intermediate {
        staging.disable_cleanup(true);
        eprintln!("Keeping intermediate files in {}", staging.path().display());
    }
    let dir = staging.path();
    let detector = snapshot(dir, &predictor, &options)?;
    drop(predictor);
    convert(dir, options.python.as_deref())?;
    let mut errors = serde_json::from_slice(&fs::read(dir.join("errors.json"))?)?;
    if let Some(detector) = detector {
        detector.verify(dir, &options, &mut errors)?;
    }
    let graph = tempfile::TempPath::try_from_path(dir.join("model.onnx"))?;
    let bytes = fs::metadata(&graph)?.len();
    let sha256 = crate::artifact::digest(&graph)?;
    let (outputs, external_data) = format::deploy(dir, parent, &options)?;
    if options.force {
        graph.persist(output)?;
    } else {
        graph.persist_noclobber(output)?;
    }
    Ok(OnnxExport {
        output: output.to_path_buf(),
        batch: options.batch,
        dynamic_batch: options.dynamic_batch,
        profile: options.profile,
        precision: options.precision,
        outputs,
        external_data,
        opset: options.opset,
        bytes,
        sha256,
        intermediate: options.keep_intermediate.then(|| dir.to_owned()),
        max_absolute_errors: errors,
    })
}
