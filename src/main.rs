use clap::{Parser, Subcommand};
use std::{
    io::{self, IsTerminal, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{self, ExitCode, Stdio},
};
use waylon::{ModelId, ModelSpec, ModelTask, Predictor, Result};

// Keep the Windows CLI's allocation-heavy Flex convolutions off the process heap.
// Library users retain the allocator selected by their application.
#[cfg(windows)]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "training")]
mod autobatch;
mod bench_cli;
mod catalog_cli;
mod data_cli;
#[cfg(feature = "training")]
mod distill_cli;
#[cfg(all(feature = "gpu", not(target_family = "wasm")))]
mod gpu_cache;
mod pack_cli;
mod paths;
mod predict_cli;
mod search_cli;
mod stream_cli;
#[cfg(feature = "training")]
mod train_cli;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
enum DeviceSelection {
    Cpu,
    Gpu,
    Cuda,
    Auto,
}

#[derive(Debug, clap::Args)]
#[group(required = true, multiple = false)]
struct Weights {
    /// Self-contained inference artifact.
    #[arg(long, value_name = "FILE")]
    model: Option<PathBuf>,
    /// Download once and reuse. See 'waylon models --pretrained'.
    #[arg(long, value_name = "NAME", hide_possible_values = true)]
    pretrained: Option<ModelId>,
}

impl Weights {
    fn resolve(self, progress: bool) -> Result<PathBuf> {
        match (self.model, self.pretrained) {
            (Some(path), None) => Ok(path),
            (None, Some(id)) => Self::preset(id, progress),
            _ => anyhow::bail!("choose either --model or --pretrained"),
        }
    }

    fn preset(id: ModelId, progress: bool) -> Result<PathBuf> {
        if progress && id.has_pretrained_weights() && io::stderr().is_terminal() {
            eprintln!("Loading {id} (first use downloads weights)…");
        }
        id.pretrained_weights()
    }
}

// Check local inputs before starting a potentially large model download.
fn require_input(path: &Path, description: &str) -> Result<()> {
    anyhow::ensure!(
        path.try_exists()?,
        "missing {description} {}",
        path.display()
    );
    Ok(())
}

#[derive(Debug, clap::Args)]
struct InferenceDevice {
    /// Defaults to CPU. Use gpu for WGPU or cuda for NVIDIA. Auto tries hardware WGPU.
    #[arg(long, value_parser = DeviceSelection::parser())]
    device: Option<DeviceSelection>,
    /// Use FP16 on GPU for AST Base or an EfficientNet prototype or multi-head classifier.
    #[arg(long, alias = "half", hide_short_help = true)]
    fp16: bool,
    /// Replay repeated batches on Vulkan or CUDA. Best for long recordings and large folders.
    #[arg(long, hide_short_help = true)]
    graph: bool,
}

// Choose the actual backend once. Benchmarks persist this choice for replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct InferenceRuntime {
    device: DeviceSelection,
    #[serde(default)]
    fp16: bool,
    #[serde(default)]
    graph: bool,
}

fn set_threads(count: NonZeroUsize) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(count.get())
        .build_global()?;
    Ok(())
}

// A sweep or memory probe needs its own Rayon pool and device state.
fn run_worker(
    args: &[&str],
    threads: usize,
    request: &impl serde::Serialize,
) -> Result<process::Output> {
    let input = serde_json::to_vec(request)?;
    let mut child = process::Command::new(std::env::current_exe()?)
        .args(args)
        .env("RAYON_NUM_THREADS", threads.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let sent = child
        .stdin
        .take()
        .expect("piped worker stdin")
        .write_all(&input);
    let output = child.wait_with_output()?;
    // Keep diagnostics from a worker that failed before reading the request.
    if output.status.success() {
        sent?;
    }
    Ok(output)
}

fn auto_threads(threads: &[NonZeroUsize]) -> bool {
    threads.is_empty() && std::env::var_os("RAYON_NUM_THREADS").is_none()
}

// Small convolutions and STFTs spend more time synchronizing than computing on
// very wide pools. AST's large CPU matrix products can use more cores.
fn inference_threads(model: ModelId, device: DeviceSelection) -> NonZeroUsize {
    let limit = match (model, device) {
        (ModelId::AstBase, DeviceSelection::Cpu) => 16,
        (ModelId::Net2d, DeviceSelection::Cpu) => 6,
        _ => 4,
    };
    std::thread::available_parallelism()
        .unwrap_or(NonZeroUsize::MIN)
        .min(NonZeroUsize::new(limit).unwrap())
}

impl InferenceDevice {
    fn selected(&self) -> InferenceRuntime {
        let default = if self.fp16 || self.graph {
            DeviceSelection::Gpu
        } else {
            DeviceSelection::Cpu
        };
        InferenceRuntime {
            device: self.device.unwrap_or(default).selected(),
            fp16: self.fp16,
            graph: self.graph,
        }
    }

    // With FP16, the loaded head can differ from the requested output.
    fn load(
        self,
        path: PathBuf,
        iou: Option<f32>,
        embeddings: bool,
        auto_threads: bool,
    ) -> Result<(Predictor, ModelTask)> {
        let model = auto_threads
            .then(|| ModelId::from_burnpack(&path))
            .transpose()?;
        let runtime = self.selected();
        let device = runtime.prepare(model)?;
        let mut options = waylon::PredictOptions::default();
        if let Some(iou) = iou {
            options.iou = iou;
        }
        let model = runtime.load_prepared(path, device, options, embeddings)?;
        let task = if embeddings {
            ModelTask::Embeddings
        } else {
            model.task()
        };
        Ok((model, task))
    }
}

impl InferenceRuntime {
    fn prepare(self, auto_threads: Option<ModelId>) -> Result<waylon::Device> {
        // A replayed device also needs this process's GPU cache configuration.
        let device = self.device.selected();
        if let Some(model) = auto_threads {
            set_threads(inference_threads(model, device))?;
        }
        anyhow::ensure!(
            !self.fp16 || device.is_gpu(),
            "--fp16 requires a GPU. Use --device gpu"
        );
        if self.graph {
            anyhow::ensure!(
                device.is_gpu(),
                "--graph requires a GPU. Use --device gpu or --device cuda"
            );
            if device == DeviceSelection::Cuda {
                device.resolve()?;
            } else {
                Predictor::prepare_gpu_graph()?;
            }
            return Ok(waylon::Device::flex());
        }
        device.resolve()
    }

    fn load_prepared(
        self,
        path: PathBuf,
        device: waylon::Device,
        options: waylon::PredictOptions,
        embeddings: bool,
    ) -> Result<Predictor> {
        // Explicit FP16 requests keep the original graph. Eligible layers
        // and precision checks depend on the trained head.
        let model = if embeddings && !self.fp16 {
            options.validate()?;
            Predictor::for_embeddings_on_device(path, device)?
        } else {
            Predictor::with_options_on_device(path, device, options)?
        };
        self.configure(model)
    }

    fn configure(self, model: Predictor) -> Result<Predictor> {
        if self.graph {
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            if self.device == DeviceSelection::Cuda {
                // SAFETY: this command owns the process. It loads a CPU model
                // and submits all CUDA work through its single graph session.
                // Benchmark cases run sequentially or in child processes.
                return unsafe { model.with_exclusive_cuda_graph(self.fp16) };
            }
            model.with_gpu_graph(self.fp16)
        } else if self.fp16 {
            model.with_fp16()
        } else {
            Ok(model)
        }
    }
}

impl DeviceSelection {
    // Reject a missing backend before resolving a potentially large preset.
    fn parser() -> impl clap::builder::TypedValueParser<Value = Self> {
        use clap::builder::{EnumValueParser, TypedValueParser};
        EnumValueParser::<Self>::new().try_map(Self::check_build)
    }

    fn check_build(self) -> Result<Self> {
        match self {
            Self::Gpu if !cfg!(feature = "gpu") => anyhow::bail!(
                "GPU support requires --features gpu. From a checkout run 'cargo install --path . --locked --features gpu'"
            ),
            Self::Cuda
                if !cfg!(all(
                    feature = "cuda",
                    any(target_os = "linux", target_os = "windows")
                )) =>
            {
                anyhow::bail!(
                    "CUDA requires Linux or Windows and --features cuda. From a checkout run 'cargo install --path . --locked --features cuda'"
                )
            }
            _ => Ok(self),
        }
    }

    fn selected(self) -> Self {
        #[cfg(all(feature = "gpu", not(target_family = "wasm")))]
        if self != Self::Cpu {
            gpu_cache::configure();
        }
        if self != Self::Auto {
            return self;
        }
        #[cfg(feature = "gpu")]
        if let Ok((_, info)) = waylon::try_wgpu_device()
            && !info.software
        {
            return Self::Gpu;
        }
        Self::Cpu
    }

    fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Gpu => "WGPU",
            Self::Cuda => "CUDA",
            Self::Auto => "auto",
        }
    }

    fn is_gpu(self) -> bool {
        matches!(self, Self::Gpu | Self::Cuda)
    }

    #[cfg(feature = "gpu")]
    fn adapter(self) -> Result<(waylon::Device, waylon::GpuInfo)> {
        match self {
            Self::Gpu => waylon::try_wgpu_device(),
            Self::Cuda => waylon::try_cuda_device(),
            _ => anyhow::bail!("choose --device gpu or --device cuda"),
        }
    }

    fn resolve(self) -> Result<waylon::Device> {
        match self.selected().check_build()? {
            Self::Cpu => Ok(waylon::Device::flex()),
            Self::Auto => unreachable!(),
            #[cfg(feature = "gpu")]
            device @ (Self::Gpu | Self::Cuda) => Ok(device.adapter()?.0),
            #[cfg(not(feature = "gpu"))]
            Self::Gpu | Self::Cuda => unreachable!("checked GPU build"),
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "waylon",
    version,
    about = "Audio inference and training in Rust with Burn",
    after_help = "Try Waylon:
  waylon models
  waylon data demo --out-dir sounds
  waylon train --architecture tiny-cnn --data sounds --epochs 10
  waylon predict --model runs/train/exports/best.bpk --source sounds/val"
)]
struct Args {
    /// CPU threads. Defaults to RAYON_NUM_THREADS, then a model-specific limit for inference.
    /// With bench, sweep counts using --threads 1,4,8.
    #[arg(
        long,
        global = true,
        value_delimiter = ',',
        hide_short_help = true,
        value_name = "N"
    )]
    threads: Vec<NonZeroUsize>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// List architectures, input sizes and supported tasks.
    Models {
        /// Filter training tasks, or download tasks with --pretrained.
        #[arg(long)]
        task: Option<ModelTask>,
        /// Show downloadable tasks with the default first.
        #[arg(long)]
        pretrained: bool,
        #[arg(long, hide = true, conflicts_with = "pretrained")]
        official: bool,
        #[arg(long)]
        json: bool,
    },
    #[cfg(feature = "training")]
    #[command(name = "__batch-probe", hide = true)]
    BatchProbe,
    /// Train from scratch, fine-tune weights, or resume a checkpoint.
    #[cfg(feature = "training")]
    #[command(after_help = "Examples:
  waylon train --architecture tiny-cnn --data sounds --epochs 20
  waylon train --pretrained mobilenet-v1 --data sounds --train-backbone frozen --no-augment
  waylon train --resume runs/train/checkpoints/last --epochs 40")]
    Train(train_cli::TrainArgs),
    /// Learn embeddings from two augmented views of each unlabeled window.
    #[cfg(feature = "training")]
    #[command(after_help = "Examples:
  waylon pretrain --architecture ds-cnn --data recordings --batch 8 --epochs 30
  waylon pretrain --architecture resnet --data recordings --objective byol")]
    Pretrain(train_cli::TrainArgs),
    /// Train a classifier or tagger from a frozen teacher without a dataset.
    #[cfg(feature = "training")]
    Distill(distill_cli::DistillArgs),
    /// Evaluate held-out recordings from a dataset or checkpoint.
    #[cfg(feature = "training")]
    Val(train_cli::ValArgs),
    /// Convert a resumable checkpoint into an inference Burnpack.
    #[cfg(feature = "training")]
    ExportCheckpoint {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Export a waveform ONNX graph and check its outputs against Rust.
    #[cfg(feature = "onnx")]
    Export {
        #[command(flatten)]
        weights: Weights,
        #[arg(long, default_value="onnx", value_parser=["onnx"])]
        format: String,
        /// Defaults to <model>.onnx beside local weights or in the current directory for downloads.
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[command(flatten)]
        options: waylon::OnnxExportOptions,
        #[arg(long)]
        json: bool,
    },
    /// Run a model on a recording, folder or CSV/TSV table.
    #[command(after_help = "Examples:
  waylon predict --model best.bpk --source recording.wav --plot results.svg
  waylon predict --pretrained mobilenet-v1 --source recording.wav
  waylon predict --model best.bpk --source recordings --batch 8 --json")]
    Predict(predict_cli::PredictArgs),
    /// Predict from raw mono PCM on stdin and emit one JSON line per window.
    Stream(stream_cli::StreamArgs),
    /// Save window embeddings for repeated searches.
    #[command(after_help = "Example:
  waylon index --model best.bpk --source recordings --output audio.wli")]
    Index(search_cli::IndexArgs),
    /// Find windows that sound like a query clip.
    #[command(after_help = "Examples:
  waylon search --model best.bpk --query clip.wav --source recordings --top-k 5
  waylon search --model best.bpk --query clip.wav --index audio.wli")]
    Search(search_cli::SearchArgs),
    /// Measure inference or training speed and compare with a saved run.
    Bench(bench_cli::BenchArgs),
    /// Test GPU computation and identify the selected adapter.
    CheckGpu {
        /// Check WGPU (gpu) or NVIDIA CUDA (cuda).
        #[arg(long, value_parser = DeviceSelection::parser(), default_value = "gpu", hide_possible_values = true)]
        device: DeviceSelection,
        #[arg(long)]
        json: bool,
    },
    /// Inspect, create or convert an audio dataset.
    Data(data_cli::DataArgs),
    /// Convert a checkpoint or fetch pretrained weights into one Burnpack.
    #[command(visible_alias = "import")]
    PackWeights(pack_cli::PackArgs),
    /// Read the model's task, frontend and class table without running inference.
    Info {
        #[command(flatten)]
        weights: Weights,
        /// List exact class names, optionally matching a case-insensitive substring.
        #[arg(long, num_args = 0..=1, default_missing_value = "", value_name = "SUBSTRING")]
        classes: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

/// False means a consumer such as `head` has enough output. Only stdout
/// writes belong here. File writes, checks and child processes must still fail.
fn stdout(write: impl FnOnce(&mut dyn Write) -> io::Result<()>) -> Result<bool> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    match write(&mut out).and_then(|_| out.flush()) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn print_pretty_json(value: &impl serde::Serialize) -> Result<()> {
    stdout(|out| {
        serde_json::to_writer_pretty(&mut *out, value)?;
        writeln!(out)
    })
    .map(drop)
}

fn print_json_line(value: &impl serde::Serialize) -> Result<bool> {
    stdout(|out| {
        serde_json::to_writer(&mut *out, value)?;
        writeln!(out)
    })
}

fn print_report(
    json: bool,
    value: &impl serde::Serialize,
    summary: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> Result<()> {
    if json {
        print_pretty_json(value)
    } else {
        stdout(summary).map(drop)
    }
}

fn run(Args { command, threads }: Args) -> Result<()> {
    anyhow::ensure!(
        threads.len() <= 1 || matches!(command, Command::Bench(_)),
        "multiple --threads values require 'waylon bench'"
    );
    let auto_threads = auto_threads(&threads);
    if let [count] = threads.as_slice() {
        set_threads(*count)?;
    }
    match command {
        Command::Models {
            task,
            pretrained,
            official,
            json,
        } => catalog_cli::models(task, pretrained, official, json),
        #[cfg(feature = "training")]
        Command::BatchProbe => autobatch::run_probe(),
        #[cfg(feature = "training")]
        Command::Train(args) => args.run(false),
        #[cfg(feature = "training")]
        Command::Pretrain(args) => args.run(true),
        #[cfg(feature = "training")]
        Command::Distill(args) => args.run(),
        #[cfg(feature = "training")]
        Command::Val(args) => args.run(auto_threads),
        #[cfg(feature = "training")]
        Command::ExportCheckpoint { checkpoint, output } => {
            let path = waylon::training::export(checkpoint, output)?;
            stdout(|out| writeln!(out, "Exported {}", path.display())).map(drop)
        }
        #[cfg(feature = "onnx")]
        Command::Export {
            weights,
            format: _,
            output,
            options,
            json,
        } => {
            let id = weights.pretrained;
            let model = weights.resolve(!json)?;
            let mut output = output.unwrap_or_else(|| match id {
                Some(id) => format!("{id}.onnx").into(),
                None => model.with_extension("onnx"),
            });
            if output.extension().is_none() {
                output.set_extension("onnx");
            }
            let report = waylon::export_onnx(&model, output, options)?;
            print_report(json, &report, |out| {
                writeln!(
                    out,
                    "Saved {} verified outputs to {}",
                    report.outputs.len(),
                    report.output.display()
                )?;
                if let Some(data) = &report.external_data {
                    writeln!(out, "Keep {} beside the graph", data.path.display())?;
                }
                Ok(())
            })
        }
        Command::Predict(args) => args.run(auto_threads),
        Command::Stream(args) => args.run(auto_threads),
        Command::Index(args) => args.run(auto_threads),
        Command::Search(args) => args.run(auto_threads),
        Command::Bench(args) => args.run(&threads),
        Command::CheckGpu { device, json } => catalog_cli::check_gpu(device.selected(), json),
        Command::Data(args) => data_cli::run(args),
        Command::PackWeights(args) => args.run(),
        Command::Info {
            weights,
            classes,
            json,
        } => {
            let spec = ModelSpec::from_burnpack(weights.resolve(!json)?)?;
            if let Some(filter) = classes {
                return catalog_cli::classes(&spec.class_names, &filter, json);
            }
            print_report(json, &spec, |out| {
                writeln!(
                    out,
                    "{}  {}  {} classes  {}-D embedding",
                    spec.architecture,
                    spec.task,
                    spec.class_names.len(),
                    spec.architecture.embedding_dim()
                )?;
                writeln!(
                    out,
                    "{} Hz  {} s window  {} s stride  {} bands × {} frames",
                    spec.audio.sample_rate,
                    spec.audio.window_size,
                    spec.audio.stride,
                    spec.audio.n_bins,
                    spec.audio.frames()
                )?;
                if let Some(settings) = &spec.best_f1_settings {
                    writeln!(
                        out,
                        "Validation cutoff  {}  (use --best-f1)",
                        settings.confidence
                    )?;
                }
                Ok(())
            })
        }
    }
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cli_contracts_are_consistent() {
        use clap::CommandFactory;
        Args::command().debug_assert();
    }
}
