//! Translate an inference artifact to a checked standalone waveform graph.
//!
//! Only the export step invokes Python. A local Python interpreter may be
//! specified to use an existing environment without network access.

use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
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

#[derive(Debug, Clone)]
pub struct OnnxExportOptions {
    /// Batch dimension used for verification and for static exports.
    pub batch: usize,
    /// Preserve a symbolic batch dimension. Window duration stays fixed.
    pub dynamic_batch: bool,
    /// Existing interpreter with numpy, onnx, onnxruntime and safetensors.
    /// When absent, try WAYLON_PYTHON, then uv with inline dependencies.
    pub python: Option<PathBuf>,
    /// Replace the target only after all numerical checks pass.
    pub force: bool,
}

impl Default for OnnxExportOptions {
    fn default() -> Self {
        Self {
            batch: 1,
            dynamic_batch: false,
            python: None,
            force: false,
        }
    }
}

/// A verified export and its maximum absolute deviation per checked tensor.
/// Detection fields compare matched peaks on the waveform and controlled
/// dense inputs. Their coordinates use seconds and Hz, as in prediction.
#[derive(Debug, Clone, Serialize)]
pub struct OnnxExport {
    pub output: PathBuf,
    pub batch: usize,
    pub dynamic_batch: bool,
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
    let spatial = net.encoder.spatial(x.clone());
    record(dir, &mut shapes, "spatial_embedding", spatial.clone())?;
    record(dir, &mut shapes, "embedding", net.encoder.pool(spatial))?;
    if predictor.task() != ModelTask::Embeddings {
        match net.forward(x) {
            Output::Logits(logits) => {
                record(dir, &mut shapes, "label", logits.clone())?;
                let scores = if predictor.task() == ModelTask::Classify {
                    softmax(logits, 1)
                } else {
                    sigmoid(logits)
                };
                record(dir, &mut shapes, "scores", scores)?;
            }
            Output::Dense(raw) => {
                let [_, c, h, w] = raw.dims();
                let count = if predictor.model_id() == ModelId::Net2d {
                    50.min(h * w)
                } else {
                    300.min(h * w * predictor.class_names().len())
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
        "dynamic_batch":options.dynamic_batch, "frames":frames, "samples":samples,
        "window":predictor.frontend.window(), "filterbank":predictor.frontend.filterbank(),
        "secondary_band":predictor.frontend.secondary_band(),
        "padding":cfg.padding(), "pcen_coefficient":cfg.pcen_coefficient(), "shapes":shapes,
    });
    fs::write(dir.join("export.json"), serde_json::to_vec(&metadata)?)?;
    Ok(detector)
}

fn convert(dir: &Path, python: Option<&Path>) -> Result<()> {
    for (name, script) in [
        ("convert.py", include_str!("../tools/onnx/convert.py")),
        ("frontend.py", include_str!("../tools/onnx/frontend.py")),
        (
            "frontend_v2.py",
            include_str!("../tools/onnx/frontend_v2.py"),
        ),
        ("compact.py", include_str!("../tools/onnx/compact.py")),
        ("mobilenet.py", include_str!("../tools/onnx/mobilenet.py")),
        (
            "efficientnet_dual.py",
            include_str!("../tools/onnx/efficientnet_dual.py"),
        ),
        (
            "efficientnet.py",
            include_str!("../tools/onnx/efficientnet.py"),
        ),
        ("net2d.py", include_str!("../tools/onnx/net2d.py")),
        (
            "efficientnet_v2.py",
            include_str!("../tools/onnx/efficientnet_v2.py"),
        ),
        ("detection.py", include_str!("../tools/onnx/detection.py")),
    ] {
        fs::write(dir.join(name), script)?;
    }
    let interpreter = python
        .map(OsString::from)
        .or_else(|| std::env::var_os("WAYLON_PYTHON"));
    let mut command = if let Some(python) = interpreter {
        let path = Path::new(&python);
        // Keep venv symlinks intact when resolving a path relative to the caller.
        let executable = if path.components().count() > 1 {
            std::path::absolute(path)?
        } else {
            path.to_path_buf()
        };
        Command::new(executable)
    } else {
        let mut uv = Command::new("uv");
        uv.args(["run", "--no-project", "--script"]);
        uv
    };
    let result = command
        .arg("convert.py")
        .current_dir(dir)
        .output()
        .context("starting the ONNX exporter (install uv or pass --python PATH)")?;
    ensure!(
        result.status.success(),
        "ONNX conversion or verification failed ({}):\n{}{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(())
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
    let predictor = Predictor::new(model.as_ref())?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".waylon-export-")
        .tempdir_in(parent)?;
    let dir = staging.path();
    let detector = snapshot(dir, &predictor, &options)?;
    drop(predictor);
    convert(dir, options.python.as_deref())?;
    let mut errors = serde_json::from_slice(&fs::read(dir.join("errors.json"))?)?;
    if let Some(detector) = detector {
        detector.verify(dir, &options, &mut errors)?;
    }
    let mut graph = tempfile::NamedTempFile::new_in(parent)?;
    std::io::copy(&mut File::open(dir.join("model.onnx"))?, &mut graph)?;
    graph.flush()?;
    if options.force {
        graph.persist(output)?;
    } else {
        graph.persist_noclobber(output)?;
    }
    Ok(OnnxExport {
        output: output.to_path_buf(),
        batch: options.batch,
        dynamic_batch: options.dynamic_batch,
        max_absolute_errors: errors,
    })
}
