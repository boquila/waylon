//! Dataset commands operate without initializing a model or GPU.
use anyhow::{Context, ensure};
use clap::{Args, Subcommand};
use std::path::PathBuf;
use waylon::{ModelTask, Result, dataset};

#[derive(Debug, Args)]
#[command(after_help = "Examples:
  waylon data demo --out-dir demo
  waylon data --path demo/data.yaml
  waylon data inspect --path sounds/data.yaml --verify-audio --check
  waylon data split --path clips --val 0.2 --test 0.1 --out-dir splits
  waylon data convert --path events/data.yaml --to classify --out-dir clips")]
pub struct DataArgs {
    /// Dataset YAML or a directory with class folders.
    #[arg(long, visible_alias = "data", global = true, value_name = "DATASET")]
    path: Option<PathBuf>,
    /// Print machine-readable results.
    #[arg(long, global = true)]
    json: bool,
    /// Decode sources, check event bounds, and report duration and sample rates.
    #[arg(long, global = true, help_heading = "Inspection options")]
    verify_audio: bool,
    /// Fail if inspection finds invalid recordings or shared files/groups.
    #[arg(long, global = true, help_heading = "Inspection options")]
    check: bool,
    /// Parallel readers. Defaults to available cores capped at four.
    #[arg(long, global = true, help_heading = "Inspection options")]
    workers: Option<usize>,
    #[command(subcommand)]
    command: Option<DataCommand>,
}

#[derive(Debug, Subcommand)]
enum DataCommand {
    /// Inspect files, labels, backgrounds and possible train/validation leakage.
    #[command(visible_alias = "info")]
    Inspect,
    /// Generate a small offline audio dataset with training and validation splits.
    Demo {
        /// A new directory for the WAV files and data.yaml.
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, value_enum, default_value = "classify")]
        task: ModelTask,
    },
    /// Partition training recordings by class and group, preserving existing held-out files.
    Split {
        /// New directory for split CSVs and data.yaml.
        #[arg(long)]
        out_dir: PathBuf,
        /// Fraction of training recordings to reserve for validation.
        #[arg(long, default_value_t = 0.2)]
        val: f64,
        /// Fraction of training recordings to reserve for testing.
        #[arg(long, default_value_t = 0.0)]
        test: f64,
        /// Seed for shuffling groups with equal priority.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Copy the audio files. By default the CSVs reference the originals.
        #[arg(long)]
        copy: bool,
        /// Preview the resulting split sizes without writing any files.
        #[arg(long)]
        dry_run: bool,
    },
    /// Crop events for classification, aggregate tags, or remove labels for pretraining.
    Convert {
        /// Supported targets are classify, tag and embeddings.
        #[arg(
            long,
            value_enum,
            hide_possible_values = true,
            value_name = "classify|tag|embeddings"
        )]
        to: ModelTask,
        /// New self-contained dataset directory.
        #[arg(long)]
        out_dir: PathBuf,
        /// Seconds of context to add on both sides of classification clips.
        #[arg(long, default_value_t = 0.0)]
        padding: f32,
        /// Compute output counts without decoding or writing recordings.
        #[arg(long)]
        dry_run: bool,
    },
}

pub fn run(args: DataArgs) -> Result<()> {
    let path = || {
        args.path
            .as_ref()
            .context("set --path DATASET.yaml or run waylon data demo --out-dir demo")
    };
    let command = args.command.unwrap_or(DataCommand::Inspect);
    ensure!(
        matches!(command, DataCommand::Inspect)
            || (!args.verify_audio && !args.check && args.workers.is_none()),
        "--verify-audio, --check and --workers apply to inspection only"
    );
    match command {
        DataCommand::Inspect => {
            let report = dataset::inspect(
                path()?,
                args.verify_audio,
                args.workers.unwrap_or_else(dataset::default_workers),
            )?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", report.text());
            }
            ensure!(
                !args.check || report.issues.is_empty(),
                "dataset check failed"
            );
        }
        DataCommand::Demo { out_dir, task } => {
            ensure!(
                args.path.is_none(),
                "omit --path when creating a demo dataset"
            );
            let manifest = dataset::demo(out_dir, task)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::json!({"manifest": manifest, "task": task})
                );
            } else {
                println!("Generated {task} demo at {}", manifest.display());
                println!(
                    "waylon data inspect --path \"{}\" --verify-audio --check",
                    manifest.display()
                );
            }
        }
        DataCommand::Split {
            out_dir,
            val,
            test,
            seed,
            copy,
            dry_run,
        } => {
            let options = dataset::SplitOptions {
                val,
                test,
                seed,
                copy,
                dry_run,
            };
            let report = dataset::split(path()?, out_dir, options)?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "{} {} training, {} validation and {} test recordings",
                    if dry_run { "Preview" } else { "Split" },
                    report.train,
                    report.val,
                    report.test,
                );
                println!("{}", report.manifest.display());
            }
        }
        DataCommand::Convert {
            to,
            out_dir,
            padding,
            dry_run,
        } => {
            let report = dataset::convert(path()?, to, out_dir, padding, dry_run)?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "{} {} input recordings, {} output recordings, {} labels, {} backgrounds skipped",
                    if dry_run { "Preview" } else { "Converted" },
                    report.input_recordings,
                    report.output_recordings,
                    report.output_labels,
                    report.skipped_backgrounds,
                );
                println!("{}", report.manifest.display());
            }
        }
    }
    Ok(())
}
