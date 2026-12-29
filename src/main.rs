use clap::{Parser, Subcommand};
use std::{path::PathBuf, process::ExitCode};
use waylon::{ModelId, ModelSpec, Result};

#[cfg(feature = "training")]
mod autobatch;
mod bench_cli;
mod data_cli;
#[cfg(feature = "training")]
mod distill_cli;
mod predict_cli;
#[cfg(feature = "training")]
mod train_cli;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
enum DeviceSelection {
    Cpu,
    Gpu,
}

impl DeviceSelection {
    fn resolve(self) -> Result<waylon::Device> {
        match self {
            Self::Cpu => Ok(waylon::Device::flex()),
            #[cfg(feature = "gpu")]
            Self::Gpu => Ok(waylon::default_wgpu_device().0),
            #[cfg(not(feature = "gpu"))]
            Self::Gpu => anyhow::bail!("GPU support requires --features gpu"),
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "waylon",
    version,
    about = "Audio inference and training in Rust with Burn"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    #[cfg(feature = "training")]
    #[command(name = "__batch-probe", hide = true)]
    BatchProbe,
    /// Train from scratch, fine-tune weights, or resume a checkpoint.
    #[cfg(feature = "training")]
    Train(train_cli::TrainArgs),
    /// Learn embeddings from two augmented views of each unlabeled window.
    #[cfg(feature = "training")]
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
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value="onnx", value_parser=["onnx"])]
        format: String,
        /// Defaults to the model path with an .onnx extension. A missing suffix is added.
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[command(flatten)]
        options: waylon::OnnxExportOptions,
        #[arg(long)]
        json: bool,
    },
    /// Run a model's task on a recording or directory.
    Predict(predict_cli::PredictArgs),
    /// Measure inference or training speed and compare with a saved run.
    Bench(bench_cli::BenchArgs),
    /// Test the configured WGPU backend.
    CheckGpu,
    /// Inspect, create or convert an audio dataset.
    Data(data_cli::DataArgs),
    /// Import a tensor-only SafeTensors state into a native Burnpack.
    PackWeights {
        #[arg(long)]
        architecture: ModelId,
        #[arg(long)]
        state: PathBuf,
        /// Defaults to the state file with a .json extension.
        #[arg(long)]
        metadata: Option<PathBuf>,
        /// Defaults to <architecture>.bpk. Never replaces existing weights.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Print the artifact path, size and digest as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Read the model's task, frontend and class table without running inference.
    Info {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

fn run(cmd: Command) -> Result<()> {
    match cmd {
        #[cfg(feature = "training")]
        Command::BatchProbe => autobatch::run_probe()?,
        #[cfg(feature = "training")]
        Command::Train(args) => args.run(false)?,
        #[cfg(feature = "training")]
        Command::Pretrain(args) => args.run(true)?,
        #[cfg(feature = "training")]
        Command::Distill(args) => args.run()?,
        #[cfg(feature = "training")]
        Command::Val(args) => args.run()?,
        #[cfg(feature = "training")]
        Command::ExportCheckpoint { checkpoint, output } => {
            let path = waylon::training::export(checkpoint, output)?;
            println!("Exported {}", path.display());
        }
        #[cfg(feature = "onnx")]
        Command::Export {
            model,
            format: _,
            output,
            options,
            json,
        } => {
            let mut output = output.unwrap_or_else(|| model.with_extension("onnx"));
            if output.extension().is_none() {
                output.set_extension("onnx");
            }
            let report = waylon::export_onnx(&model, output, options)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Verified {} outputs and saved {}",
                    report.max_absolute_errors.len(),
                    report.output.display()
                );
            }
        }
        Command::Predict(args) => args.run()?,
        Command::Bench(args) => args.run()?,
        Command::CheckGpu => {
            let device = DeviceSelection::Gpu.resolve()?;
            let x: f32 = burn::tensor::Tensor::<1>::ones([16], &device)
                .sum()
                .into_scalar();
            anyhow::ensure!(x == 16.0, "GPU test reduction failed");
            println!("{device:?} passed");
        }
        Command::Data(args) => data_cli::run(args)?,
        Command::PackWeights {
            architecture,
            state,
            metadata,
            output,
            json,
        } => {
            let metadata = metadata.unwrap_or_else(|| state.with_extension("json"));
            let output = output.unwrap_or_else(|| architecture.artifact_filename().into());
            let result = waylon::pack_weights_to(architecture, state, metadata, output)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                println!(
                    "Packed {} {} tensors into {} ({} bytes, SHA-256 {})",
                    result.tensors,
                    architecture,
                    result.output.display(),
                    result.bytes,
                    result.sha256,
                );
            }
        }
        Command::Info { model, json } => {
            let spec = ModelSpec::from_burnpack(&model)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&spec)?);
            } else {
                println!(
                    "{}  {}  {} classes  {}-D embedding",
                    spec.architecture,
                    spec.task,
                    spec.class_names.len(),
                    spec.architecture.embedding_dim()
                );
                println!(
                    "{} Hz  {} s window  {} s stride  {} bands × {} frames",
                    spec.audio.sample_rate,
                    spec.audio.window_size,
                    spec.audio.stride,
                    spec.audio.n_bins,
                    spec.audio.frames()
                );
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Args::parse().command) {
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
