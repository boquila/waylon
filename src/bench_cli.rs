//! Replayable benchmark workloads. A sweep isolates each case in a fresh process.

use crate::predict_cli::save_json;
use crate::{DeviceSelection, InferenceDevice};
use anyhow::{Context, ensure};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
use waylon::{
    Audio, AudioSource, BenchmarkOptions, InferenceBenchmark, ModelId, ModelSpec, ModelTask,
    Predictor, Result,
};

#[cfg(feature = "training")]
use waylon::training::runtime::{
    TrainingBenchmark, TrainingInitialization, TrainingRequest, benchmark_fingerprint,
    benchmark_training,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Predict,
    Train,
}

#[derive(Debug, Args)]
#[command(after_help = "Examples:
  waylon bench --model best.bpk --batch 1,4 --threads 1,4,8 --save predict.json
  waylon bench train --architecture tiny-cnn --data sounds/data.yaml
  waylon bench train --suite --save training.json
  waylon bench --compare training.json --fail-on-regression 5")]
pub struct BenchArgs {
    /// Predict with a Burnpack (default) or benchmark native training.
    #[arg(value_enum)]
    mode: Option<Mode>,
    /// Burnpacks or directories of .bpk files. Repeat or separate with commas.
    #[arg(long, value_delimiter = ',', conflicts_with = "architecture")]
    model: Vec<PathBuf>,
    /// Download once and reuse. Repeat or separate names with commas.
    #[arg(long, value_name = "NAME", value_delimiter = ',', hide_possible_values = true, conflicts_with_all = ["architecture", "suite", "compare"])]
    pretrained: Vec<ModelId>,
    /// Predict on the first batch of a recording, looping short input.
    /// Decoding and resampling are untimed. Defaults to a chirp with quiet noise.
    #[arg(long, value_name = "FILE")]
    source: Option<PathBuf>,
    /// Train from scratch. See 'waylon models'. Defaults to tiny-cnn.
    #[arg(long, value_delimiter = ',', hide_possible_values = true)]
    architecture: Vec<ModelId>,
    /// Sweep the three compact encoders and all training tasks.
    #[arg(long, conflicts_with_all = ["model", "architecture", "data", "task"])]
    suite: bool,
    #[command(flatten)]
    compute: InferenceDevice,
    /// Batch sizes to sweep. Defaults to 1 for prediction and 4 for training.
    #[arg(long, value_delimiter = ',')]
    batch: Vec<usize>,
    /// Training data. Detector probes prefer densely labeled windows.
    /// Omit for local, deterministic benchmark audio.
    #[arg(long, conflicts_with = "task")]
    data: Option<PathBuf>,
    /// Task for generated training data.
    #[arg(long)]
    task: Option<ModelTask>,
    /// Maximum optimizer steps per benchmark epoch (default 16).
    #[arg(long)]
    steps: Option<usize>,
    /// CPU data loading workers for training (default 4).
    #[arg(long)]
    workers: Option<usize>,
    /// CPU batches to prepare ahead of training. Use 0 to disable (default 2).
    #[arg(long)]
    prefetch: Option<usize>,
    /// Untimed prediction batches (default 3) or training epochs (default 2).
    #[arg(long)]
    warmup: Option<usize>,
    /// Timed prediction batches (default 20) or training epochs (default 5).
    #[arg(long, alias = "iterations")]
    runs: Option<usize>,
    /// Print machine-readable results to stdout.
    #[arg(long)]
    json: bool,
    /// Write a replayable report with input paths relative to the new file.
    #[arg(long, value_name = "FILE")]
    save: Option<PathBuf>,
    /// Replay the workloads saved in FILE and compare throughput.
    #[arg(
        long,
        value_name = "FILE",
        conflicts_with_all = [
            "mode", "model", "source", "architecture", "suite", "device", "fp16", "graph", "batch",
            "data", "task", "steps", "workers", "prefetch", "warmup", "runs"
        ]
    )]
    compare: Option<PathBuf>,
    /// Exit with code 1 if throughput drops by more than this percentage.
    #[arg(long, requires = "compare", value_name = "PERCENT")]
    fail_on_regression: Option<f64>,
    #[arg(long, hide = true)]
    worker: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    mode: Mode,
    model: ModelId,
    weights: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<PathBuf>,
    device: DeviceSelection,
    #[serde(default)]
    fp16: bool,
    #[serde(default)]
    graph: bool,
    #[serde(default)]
    threads: Option<NonZeroUsize>,
    batch: usize,
    warmup: usize,
    runs: usize,
    data: Option<PathBuf>,
    generated_task: Option<ModelTask>,
    steps: usize,
    workers: usize,
    // Older reports always ran synchronously.
    #[serde(default)]
    prefetch: usize,
}

impl Case {
    fn thread_count(&self) -> usize {
        self.threads
            .map_or_else(rayon::current_num_threads, NonZeroUsize::get)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            !self.graph || (self.mode == Mode::Predict && self.device == DeviceSelection::Gpu),
            "--graph requires GPU prediction"
        );
        ensure!(
            !self.fp16
                || (self.mode == Mode::Predict
                    && self.device == DeviceSelection::Gpu
                    && self.model.supports_fp16()),
            "--fp16 requires GPU prediction with a supported model"
        );
        ensure!(
            self.device != DeviceSelection::Auto,
            "a saved benchmark must specify the measured CPU or GPU device"
        );
        ensure!(
            self.batch > 0
                && self.runs > 0
                && self.steps > 0
                && self.workers > 0
                && self.warmup.checked_add(self.runs).is_some(),
            "batch, runs, steps and workers must be positive and the run count must fit"
        );
        ensure!(
            self.device != DeviceSelection::Gpu || cfg!(feature = "gpu"),
            "GPU benchmarks require --features gpu"
        );
        match self.mode {
            Mode::Predict => ensure!(
                self.weights.is_some() && self.data.is_none() && self.generated_task.is_none(),
                "prediction needs --model"
            ),
            Mode::Train => {
                ensure!(self.source.is_none(), "--source is for prediction only");
                ensure!(
                    cfg!(feature = "training"),
                    "training benchmarks require --features training"
                );
                ensure!(
                    self.generated_task.is_some() != self.data.is_some(),
                    "choose a dataset or generated task"
                );
                if let Some(task) = self.generated_task {
                    ensure!(
                        self.model.supports(task),
                        "{} does not support {task}",
                        self.model
                    );
                    ensure!(
                        task != ModelTask::Embeddings || self.batch >= 2,
                        "contrastive learning requires batch >= 2"
                    );
                }
            }
        }
        Ok(())
    }
}

fn model_files(path: &Path) -> Result<Vec<PathBuf>> {
    if !path.is_dir() {
        return Ok(vec![path.to_owned()]);
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(path)? {
        let p = entry?.path();
        if p.is_file()
            && p.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("bpk"))
        {
            files.push(p);
        }
    }
    ensure!(!files.is_empty(), "no .bpk files in {}", path.display());
    files.sort();
    Ok(files)
}

impl BenchArgs {
    fn cases(&self, mut threads: Vec<NonZeroUsize>) -> Result<Vec<Case>> {
        let mode = self.mode.unwrap_or(Mode::Predict);
        let training = mode == Mode::Train;
        ensure!(
            training
                || !(self.suite
                    || !self.architecture.is_empty()
                    || self.data.is_some()
                    || self.task.is_some()
                    || self.steps.is_some()
                    || self.workers.is_some()
                    || self.prefetch.is_some()),
            "use 'waylon bench train' for training options"
        );
        let mut models = Vec::new();
        if self.suite {
            for id in [ModelId::TinyCnn, ModelId::DsCnn, ModelId::ResNet] {
                for &task in ModelTask::value_variants() {
                    models.push((id, None, task));
                }
            }
        }
        for &id in &self.architecture {
            let default = if id.supports(ModelTask::Classify) {
                ModelTask::Classify
            } else {
                ModelTask::Detect
            };
            models.push((id, None, self.task.unwrap_or(default)));
        }
        if !self.pretrained.is_empty() {
            if let Some(path) = &self.data {
                crate::require_input(path, "dataset")?;
            }
            if let Some(path) = &self.source {
                crate::require_input(path, "recording")?;
            }
            for path in &self.model {
                crate::require_input(path, "model or folder")?;
            }
        }
        let downloads = self
            .pretrained
            .iter()
            .map(|&id| crate::Weights::preset(id, !self.json))
            .collect::<Result<Vec<_>>>()?;
        for path in self.model.iter().chain(&downloads) {
            for weights in model_files(path)? {
                let spec = ModelSpec::from_burnpack(&weights)?;
                models.push((
                    spec.architecture,
                    Some(weights),
                    self.task.unwrap_or(spec.task),
                ));
            }
        }
        if models.is_empty() {
            ensure!(
                training,
                "provide --model FILE.bpk or --pretrained NAME for inference, or run 'waylon bench train'"
            );
            models.push((
                ModelId::TinyCnn,
                None,
                self.task.unwrap_or(ModelTask::Classify),
            ));
        }
        let default = [if training { 4 } else { 1 }];
        let batches = if self.batch.is_empty() {
            default.as_slice()
        } else {
            &self.batch
        };
        if threads.is_empty() && (training || !crate::auto_threads(&threads)) {
            threads.push(NonZeroUsize::new(rayon::current_num_threads()).unwrap());
        }
        let device = self.compute.selected();
        let mut cases = Vec::new();
        for (model, weights, task) in models {
            let automatic;
            let threads = if threads.is_empty() {
                automatic = [crate::inference_threads(model, device)];
                automatic.as_slice()
            } else {
                &threads
            };
            for &batch in batches {
                cases.extend(threads.iter().map(|&count| Case {
                    mode,
                    model,
                    weights: weights.clone(),
                    source: self.source.clone(),
                    device,
                    fp16: self.compute.fp16,
                    graph: self.compute.graph,
                    threads: Some(count),
                    batch,
                    warmup: self.warmup.unwrap_or(if training { 2 } else { 3 }),
                    runs: self.runs.unwrap_or(if training { 5 } else { 20 }),
                    data: self.data.clone(),
                    generated_task: (training && self.data.is_none()).then_some(task),
                    steps: self.steps.unwrap_or(16),
                    workers: self.workers.unwrap_or(4),
                    prefetch: self.prefetch.unwrap_or(if training { 2 } else { 0 }),
                }));
            }
        }
        Ok(cases)
    }
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum PredictionInput {
    Fixture(String),
    PcmSha256(String),
}

#[derive(Serialize, Deserialize)]
struct PredictionTiming {
    model: ModelId,
    task: ModelTask,
    device: DeviceSelection,
    #[serde(default)]
    fp16: bool,
    #[serde(default)]
    graph: bool,
    #[serde(default)]
    threads: usize,
    #[serde(default)]
    graph_replays: u64,
    batch: usize,
    input_size: [usize; 2],
    sample_rate: u32,
    window_samples: usize,
    // Prediction reports predating this field timed silence.
    #[serde(default)]
    input: Option<PredictionInput>,
    device_setup_ms: f64,
    model_load_host_ms: f64,
    cold_start_ms: f64,
    #[serde(flatten)]
    inference: InferenceBenchmark,
}

// Fingerprint all decoded mono samples at the model rate, independently of
// the container and packet boundaries. Retain at most one batch in memory.
fn source_audio(path: &Path, rate: u32, limit: usize) -> Result<(Audio, PredictionInput)> {
    let mut samples = Vec::new();
    let mut hash = Sha256::new();
    hash.update(rate.to_le_bytes());
    AudioSource::from(path)
        .visit_samples(rate, |block| {
            for sample in block {
                hash.update(sample.to_le_bytes());
            }
            let take = block.len().min(limit - samples.len());
            samples.try_reserve(take)?;
            samples.extend_from_slice(&block[..take]);
            Ok(())
        })
        .with_context(|| format!("reading benchmark source {}", path.display()))?;
    let input = PredictionInput::PcmSha256(format!("{:x}", hash.finalize()));
    Ok((Audio::new(samples, rate)?, input))
}

fn predict(case: &Case) -> Result<PredictionTiming> {
    let path = case.weights.as_ref().context("missing model")?;
    let started = Instant::now();
    let compute = InferenceDevice {
        device: Some(case.device),
        fp16: case.fp16,
        graph: case.graph,
    };
    let device = compute.prepare()?;
    let device_setup_ms = started.elapsed().as_secs_f64() * 1000.;
    let load = Instant::now();
    let predictor = compute.load_prepared(path.clone(), device, Default::default(), false)?;
    let model_load_host_ms = load.elapsed().as_secs_f64() * 1000.;
    ensure!(
        predictor.model_id() == case.model,
        "model architecture changed"
    );
    let cfg = predictor.audio_config();
    let options = BenchmarkOptions {
        warmup_runs: case.warmup,
        timed_runs: case.runs,
    };
    let (inference, input) = if let Some(path) = &case.source {
        let limit = cfg
            .window_samples()
            .checked_mul(case.batch)
            .context("batch is too large")?;
        let (audio, input) = source_audio(path, cfg.sample_rate, limit)?;
        (
            predictor.benchmark_audio(&audio, options, case.batch)?,
            input,
        )
    } else {
        (
            predictor.benchmark_batch(options, case.batch)?,
            PredictionInput::Fixture(Predictor::BENCHMARK_FIXTURE.into()),
        )
    };
    Ok(PredictionTiming {
        model: case.model,
        task: predictor.task(),
        device: case.device,
        fp16: case.fp16,
        graph: case.graph,
        graph_replays: predictor.graph_replays(),
        threads: rayon::current_num_threads(),
        batch: case.batch,
        input_size: predictor.input_size(),
        sample_rate: cfg.sample_rate,
        window_samples: cfg.window_samples(),
        input: Some(input),
        device_setup_ms,
        model_load_host_ms,
        cold_start_ms: device_setup_ms + model_load_host_ms + inference.first_inference_ms,
        inference,
    })
}

#[cfg(feature = "training")]
fn generated(root: &Path, case: &Case, task: ModelTask) -> Result<PathBuf> {
    use rand::{Rng, SeedableRng};
    let spec = case
        .weights
        .as_ref()
        .map(ModelSpec::from_burnpack)
        .transpose()?;
    let cfg = spec
        .as_ref()
        .map_or_else(|| case.model.audio_config(), |s| s.audio.clone());
    let names = match spec {
        _ if task == ModelTask::Embeddings => Vec::new(),
        Some(s) if s.task == task => s.class_names,
        _ => vec!["low".to_owned(), "high".to_owned()],
    };
    let count = case
        .batch
        .checked_mul(case.steps)
        .context("generated window count overflow")?;
    ensure!(
        count <= 100_000 && count.saturating_mul(cfg.window_samples()) <= 1 << 28,
        "generated benchmark exceeds 100,000 clips or 1 GiB of PCM. Reduce --steps or provide --data"
    );
    let mut csv = csv::Writer::from_path(root.join("train.csv"))?;
    csv.write_record(match task {
        ModelTask::Detect => vec![
            "path",
            "class_id",
            "start_time",
            "end_time",
            "low_freq",
            "high_freq",
        ],
        ModelTask::Segment => vec!["path", "class_id", "start_time", "end_time"],
        ModelTask::Embeddings => vec!["path"],
        _ => vec!["path", "class_id"],
    })?;
    // One window per file at the native sample rate. The fixture exercises the
    // loader and task losses without relying on third-party recordings.
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    for i in 0..count {
        let name = format!("{i:06}.wav");
        let samples = (0..cfg.window_samples())
            .map(|_| rng.random_range(-0.15f32..0.15))
            .collect();
        waylon::Audio::new(samples, cfg.sample_rate)?.write_wav(root.join(&name))?;
        let label = i % names.len().max(1);
        match task {
            ModelTask::Detect => csv.serialize((
                name,
                label,
                0.2 * cfg.window_size,
                0.6 * cfg.window_size,
                cfg.unit_to_hz(0.25),
                cfg.unit_to_hz(0.65),
            ))?,
            ModelTask::Segment => {
                csv.serialize((name, label, 0.2 * cfg.window_size, 0.6 * cfg.window_size))?
            }
            ModelTask::Embeddings => csv.serialize((name,))?,
            _ => csv.serialize((name, label))?,
        }
    }
    csv.flush()?;
    let manifest = root.join("data.yaml");
    fs::write(
        &manifest,
        serde_yaml::to_string(
            &serde_json::json!({"task":task,"names":names,"train":"train.csv","audio":cfg}),
        )?,
    )?;
    Ok(manifest)
}

#[cfg(feature = "training")]
fn train(case: &Case) -> Result<Measurement> {
    let workspace = tempfile::tempdir()?;
    let data = match &case.data {
        Some(path) => path.clone(),
        None => generated(
            workspace.path(),
            case,
            case.generated_task.context("missing generated task")?,
        )?,
    };
    let init = match case.weights.clone() {
        Some(weights) => TrainingInitialization::Pretrained(weights),
        None => TrainingInitialization::Scratch(case.model),
    };
    let dataset_fingerprint = benchmark_fingerprint(&data)?;
    let mut request = TrainingRequest::new(init, data);
    request.options.batch_size = case.batch;
    request.options.epochs = case.warmup + case.runs;
    request.options.workers = case.workers;
    request.options.prefetch = case.prefetch;
    request.options.validation_enabled = false;
    let stats = benchmark_training(request, case.device.resolve()?, case.steps)?;
    ensure!(
        stats.model == case.model
            && stats.epoch_ms.len() == case.warmup + case.runs
            && stats.losses.iter().all(|l| l.is_finite()),
        "training benchmark did not complete as expected"
    );
    Ok(Measurement::Train {
        dataset_fingerprint,
        stats,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Measurement {
    Predict(PredictionTiming),
    #[cfg(feature = "training")]
    Train {
        dataset_fingerprint: String,
        #[serde(flatten)]
        stats: TrainingBenchmark,
    },
}

#[derive(Serialize, Deserialize)]
struct Row {
    case: Case,
    weights_sha256: Option<String>,
    measurement: Measurement,
    windows_per_second: f64,
    audio_seconds_per_second: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    change_percent: Option<f64>,
}

#[derive(Serialize, Deserialize)]
struct Failure {
    case: Case,
    error: String,
}

#[derive(Serialize, Deserialize)]
struct Report {
    schema: u32,
    release: bool,
    version: String,
    platform: String,
    // Older reports and unsaved stdout use the caller's working directory.
    #[serde(default)]
    paths_relative_to_report: bool,
    rows: Vec<Row>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    failures: Vec<Failure>,
}

impl Report {
    fn inputs(&mut self) -> impl Iterator<Item = &mut PathBuf> {
        self.rows
            .iter_mut()
            .map(|r| &mut r.case)
            .chain(self.failures.iter_mut().map(|f| &mut f.case))
            .flat_map(|case| [&mut case.weights, &mut case.source, &mut case.data])
            .flatten()
    }

    fn save(&mut self, path: &Path) -> Result<()> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let directory = parent.canonicalize()?;
        for input in self.inputs() {
            *input = relative_input(&directory, input)?;
        }
        self.paths_relative_to_report = true;
        save_json(path, self)
    }
}

fn relative_input(directory: &Path, input: &Path) -> Result<PathBuf> {
    // Failed cases may name missing inputs. Keep those paths in the report too.
    let absolute = input
        .canonicalize()
        .or_else(|_| std::path::absolute(input))?;
    let mut relative = PathBuf::new();
    for ancestor in directory.ancestors() {
        if let Ok(rest) = absolute.strip_prefix(ancestor) {
            relative.push(rest);
            if relative.as_os_str().is_empty() {
                return Ok(PathBuf::from("."));
            }
            #[cfg(windows)]
            let relative = PathBuf::from(
                relative
                    .to_str()
                    .context("benchmark paths must be UTF-8")?
                    .replace('\\', "/"),
            );
            return Ok(relative);
        }
        relative.push("..");
    }
    // Windows paths on different drives have no common ancestor.
    Ok(absolute)
}

#[cfg(feature = "training")]
fn median_ms(times: &[f64]) -> f64 {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) * 0.5
}

fn measure(case: Case, fingerprint: bool) -> Result<Row> {
    case.validate()?;
    let measurement = match case.mode {
        Mode::Predict => Measurement::Predict(predict(&case)?),
        #[cfg(feature = "training")]
        Mode::Train => train(&case)?,
        #[cfg(not(feature = "training"))]
        Mode::Train => anyhow::bail!("training benchmarks require --features training"),
    };
    ensure!(
        case.thread_count() == rayon::current_num_threads(),
        "benchmark worker did not use the requested thread count"
    );
    let (speed, real_time) = match &measurement {
        Measurement::Predict(p) => (
            p.inference.inferences_per_second,
            p.inference.audio_seconds_per_second,
        ),
        #[cfg(feature = "training")]
        Measurement::Train { stats: t, .. } => {
            let speed = t.windows_per_epoch as f64 * 1000. / median_ms(&t.epoch_ms[case.warmup..]);
            (
                speed,
                speed * t.window_samples as f64 / t.sample_rate as f64,
            )
        }
    };
    ensure!(
        speed.is_finite() && speed > 0. && real_time.is_finite(),
        "invalid benchmark timing"
    );
    let weights_sha256 = if let Some(path) = case.weights.as_ref().filter(|_| fingerprint) {
        let mut hash = Sha256::new();
        io::copy(&mut fs::File::open(path)?, &mut hash)?;
        Some(format!("{:x}", hash.finalize()))
    } else {
        None
    };
    Ok(Row {
        case,
        weights_sha256,
        measurement,
        windows_per_second: speed,
        audio_seconds_per_second: real_time,
        change_percent: None,
    })
}

fn isolated(case: &Case) -> Result<Row> {
    let mut child = Command::new(std::env::current_exe()?)
        .args(["bench", "--worker"])
        .env("RAYON_NUM_THREADS", case.thread_count().to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().context("missing worker input")?, case)?;
    let output = child.wait_with_output()?;
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    ensure!(
        output.status.success(),
        "{} batch {} threads {} failed ({}) {}",
        case.model,
        case.batch,
        case.thread_count(),
        output.status,
        diagnostics.trim()
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

impl Row {
    fn compare(&mut self, old: &Self) -> Result<()> {
        let same = match (&self.measurement, &old.measurement) {
            (Measurement::Predict(p), Measurement::Predict(b)) => {
                ensure!(
                    p.input == b.input,
                    "{} benchmark source audio or fixture version differs from the baseline",
                    self.case.model
                );
                p.model == b.model
                    && p.task == b.task
                    && p.input_size == b.input_size
                    && p.sample_rate == b.sample_rate
                    && p.window_samples == b.window_samples
                    && p.inference.warmup_runs == b.inference.warmup_runs
                    && p.inference.timed_runs == b.inference.timed_runs
                    && p.batch == b.batch
                    && (b.threads == 0 || p.threads == b.threads)
                    && p.device == b.device
                    && p.fp16 == b.fp16
                    && p.graph == b.graph
                    && p.graph_replays == b.graph_replays
            }
            #[cfg(feature = "training")]
            (
                Measurement::Train {
                    dataset_fingerprint,
                    stats: t,
                },
                Measurement::Train {
                    dataset_fingerprint: previous,
                    stats: b,
                },
            ) => {
                t.model == b.model
                    && t.task == b.task
                    && t.input_size == b.input_size
                    && t.sample_rate == b.sample_rate
                    && t.window_samples == b.window_samples
                    && t.epoch_ms.len() == b.epoch_ms.len()
                    && dataset_fingerprint == previous
                    && t.batch_size == b.batch_size
                    && t.windows_per_epoch == b.windows_per_epoch
                    && t.optimizer_steps_per_epoch == b.optimizer_steps_per_epoch
            }
            #[cfg(feature = "training")]
            _ => false,
        };
        ensure!(
            same && self.weights_sha256 == old.weights_sha256 && old.windows_per_second > 0.,
            "{} baseline weights, data or workload differ, or baseline speed is invalid",
            self.case.model
        );
        let delta = (self.windows_per_second / old.windows_per_second - 1.) * 100.;
        ensure!(delta.is_finite(), "invalid baseline speed");
        self.change_percent = Some(delta);
        Ok(())
    }

    fn display(&self) -> Result<bool> {
        let detail = match &self.measurement {
            Measurement::Predict(p) => format!(
                "{}{}{}  cold {:.2} ms  first {:.2} ms  mean {:.2} ms  p50 {:.2} ms  p95 {:.2} ms",
                p.task,
                if p.fp16 { " FP16" } else { "" },
                if p.graph {
                    format!("  {} graph replays", p.graph_replays)
                } else {
                    String::new()
                },
                p.cold_start_ms,
                p.inference.first_inference_ms,
                p.inference.mean_ms,
                p.inference.p50_ms,
                p.inference.p95_ms
            ),
            #[cfg(feature = "training")]
            Measurement::Train { stats: t, .. } => format!(
                "{}  windows/epoch {}  steps/epoch {}  median {:.2} ms/epoch",
                t.task,
                t.windows_per_epoch,
                t.optimizer_steps_per_epoch,
                median_ms(&t.epoch_ms[self.case.warmup..])
            ),
        };
        let delta = self
            .change_percent
            .map(|d| format!("  {d:+.2}%"))
            .unwrap_or_default();
        crate::stdout(|out| {
            writeln!(
                out,
                "{}  {}  batch {}  threads {}  {detail}\n  {:.1} windows/s  {:.1}× real time{delta}",
                self.case.model,
                self.case.device.label(),
                self.case.batch,
                self.case.thread_count(),
                self.windows_per_second,
                self.audio_seconds_per_second
            )
        })
    }
}

impl BenchArgs {
    pub fn run(self, threads: Vec<NonZeroUsize>) -> Result<()> {
        ensure!(
            self.compare.is_none() || threads.is_empty(),
            "--compare uses saved thread counts. Omit --threads"
        );
        if self.worker {
            ensure!(threads.is_empty(), "--worker cannot override --threads");
            let case = serde_json::from_reader(io::stdin().lock())?;
            serde_json::to_writer(io::stdout().lock(), &measure(case, true)?)?;
            return Ok(());
        }
        if let Some(p) = self.fail_on_regression {
            ensure!(
                (0.0..=100.0).contains(&p),
                "--fail-on-regression expects a percentage from 0 to 100"
            );
        }
        if let Some(path) = &self.save {
            ensure!(
                !path.try_exists()?,
                "{} already exists. Choose a new --save file",
                path.display()
            );
        }
        let mut report = Report {
            schema: 1,
            release: !cfg!(debug_assertions),
            version: env!("CARGO_PKG_VERSION").into(),
            platform: format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH),
            paths_relative_to_report: false,
            rows: Vec::new(),
            failures: Vec::new(),
        };
        let baseline = if let Some(path) = &self.compare {
            let mut old: Report = serde_json::from_slice(&fs::read(path)?)
                .context("reading a saved Waylon benchmark")?;
            ensure!(
                old.failures.is_empty(),
                "baseline has failed cases. Save a complete run before comparing"
            );
            ensure!(
                old.schema == report.schema
                    && old.release == report.release
                    && !old.rows.is_empty(),
                "comparison requires a nonempty report of the same format and build profile"
            );
            ensure!(
                !old.rows.iter().any(|row| matches!(
                    &row.measurement,
                    Measurement::Predict(p) if p.input.is_none()
                )),
                "legacy prediction baseline has no audio fingerprint. Save a new baseline with --save"
            );
            if old.paths_relative_to_report {
                let directory = path
                    .parent()
                    .context("missing benchmark report directory")?;
                for input in old.inputs() {
                    *input = directory.join(&*input);
                }
            }
            Some(old)
        } else {
            None
        };
        let auto_threads = crate::auto_threads(&threads);
        let cases = match &baseline {
            Some(old) => old.rows.iter().map(|r| r.case.clone()).collect(),
            None => self.cases(threads)?,
        };
        for case in &cases {
            case.validate()?;
        }
        if !report.release {
            eprintln!("Debug build. Use --release for performance measurements.");
        }
        if baseline.is_none()
            && self.save.is_none()
            && let [case] = cases.as_slice()
            && case.mode == Mode::Predict
        {
            if auto_threads {
                crate::set_threads(case.threads.context("missing inference thread count")?)?;
            }
            if self.json {
                crate::print_pretty_json(&predict(case)?)?;
            } else {
                measure(case.clone(), false)?.display()?;
            }
            return Ok(());
        }
        let mut regression = false;
        let mut print_rows = !self.json;
        for (i, c) in cases.iter().enumerate() {
            let old = baseline.as_ref().map(|b| &b.rows[i]);
            let result = isolated(c).and_then(|mut row| {
                if let Some(old) = old {
                    row.compare(old)?;
                }
                Ok(row)
            });
            match result {
                Ok(row) => {
                    if print_rows {
                        print_rows = row.display()?;
                    }
                    if let Some((delta, limit)) = row.change_percent.zip(self.fail_on_regression)
                        && delta < -limit
                    {
                        eprintln!(
                            "{} batch {} threads {} throughput fell {:.2}% (limit {limit}%)",
                            c.model,
                            c.batch,
                            c.thread_count(),
                            -delta
                        );
                        regression = true;
                    }
                    report.rows.push(row);
                }
                Err(error) => {
                    eprintln!("{error:#}");
                    report.failures.push(Failure {
                        case: c.clone(),
                        error: format!("{error:#}"),
                    });
                }
            }
        }
        if let Some(path) = self.save {
            report.save(&path)?;
        }
        if self.json {
            crate::print_pretty_json(&report)?;
        }
        ensure!(
            report.failures.is_empty(),
            "{} benchmark case(s) failed",
            report.failures.len()
        );
        ensure!(
            !regression,
            "benchmark throughput regression exceeded threshold"
        );
        Ok(())
    }
}
