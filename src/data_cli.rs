//! Dataset commands operate without initializing a model or GPU.
use anyhow::{Context, ensure};
use clap::{Args, Subcommand};
use std::path::PathBuf;
use waylon::{ModelId, ModelTask, Result, dataset};

#[derive(Debug, Args)]
#[command(after_help = "Examples:
  waylon data demo --out-dir demo
  waylon data inspect --path demo --verify-audio --check
  waylon data split --path labels.csv --out-dir splits")]
pub struct DataArgs {
    /// Print machine-readable results.
    #[arg(long, global = true)]
    json: bool,
    #[command(flatten)]
    source: Source,
    #[command(flatten)]
    inspection: Inspection,
    #[command(subcommand)]
    command: Option<DataCommand>,
}

#[derive(Debug, Args, Default)]
struct Source {
    /// Dataset YAML, folder, CSV or TSV.
    #[arg(long, visible_alias = "data", value_name = "DATASET")]
    path: Option<PathBuf>,
}

#[derive(Debug, Args, Default)]
struct Inspection {
    /// Override the inferred task for a standalone CSV or TSV.
    #[arg(long, value_enum, help_heading = "Inspection options")]
    task: Option<ModelTask>,
    /// Decode sources, check event bounds, and report duration and sample rates.
    #[arg(long, help_heading = "Inspection options")]
    verify_audio: bool,
    /// Also find exact copies across splits by decoded mono samples and rate. Implies --verify-audio.
    #[arg(long, help_heading = "Inspection options")]
    check_duplicates: bool,
    /// Fail if inspection finds invalid recordings or split leaks.
    #[arg(long, help_heading = "Inspection options")]
    check: bool,
    /// Parallel readers. Defaults to available cores capped at four.
    #[arg(long, help_heading = "Inspection options")]
    workers: Option<usize>,
}

#[derive(Debug, Subcommand)]
enum DataCommand {
    /// Inspect files, labels, backgrounds and possible train/validation leakage.
    #[command(visible_alias = "info")]
    Inspect {
        #[command(flatten)]
        source: Source,
        #[command(flatten)]
        inspection: Inspection,
    },
    /// Generate a small offline audio dataset with training and validation splits.
    Demo {
        /// A new directory for the WAV files and data.yaml.
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, value_enum, default_value = "classify")]
        task: ModelTask,
    },
    /// Partition training recordings by class and group, preserving existing held-out files.
    #[command(after_help = "Example:
  waylon data split --path clips --val 0.2 --test 0.1 --out-dir splits")]
    Split {
        #[command(flatten)]
        source: Source,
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
    /// Resample every recording to mono WAV while keeping labels and splits.
    #[command(after_help = "Example:
  waylon data resample --path clips --sample-rate 32000 --out-dir mono")]
    Resample {
        #[command(flatten)]
        source: Source,
        /// Recording rate in Hz. The model frontend is unchanged.
        #[arg(long, value_name = "HZ")]
        sample_rate: u32,
        /// New self-contained dataset directory.
        #[arg(long)]
        out_dir: PathBuf,
        /// Decode and check all annotations without writing files.
        #[arg(long)]
        dry_run: bool,
    },
    /// Crop events, keep their times, aggregate tags, fit bands or remove labels.
    #[command(after_help = "Examples:
  waylon data convert --path events.csv --to classify --out-dir clips
  waylon data convert --path events --to segment --out-dir intervals
  waylon data convert --path events --to tag --window-size 3 --out-dir tags
  waylon data convert --path events --to detect --architecture yolo11n --out-dir fitted")]
    Convert {
        #[command(flatten)]
        source: Source,
        /// Target task.
        #[arg(long, value_enum)]
        to: ModelTask,
        /// For --to detect, clip events to this detector's default frequency range.
        #[arg(long, hide_possible_values = true)]
        architecture: Option<ModelId>,
        /// New dataset directory. Detect and segment reference the source recordings.
        #[arg(long)]
        out_dir: PathBuf,
        /// Seconds of context to add on both sides of classification clips.
        #[arg(long, default_value_t = 0.0)]
        padding: f32,
        /// Split timed events into non-overlapping tag clips of this many seconds.
        #[arg(long, value_name = "SECONDS")]
        window_size: Option<f32>,
        /// Preview counts without writing files.
        #[arg(long)]
        dry_run: bool,
    },
}

pub fn run(args: DataArgs) -> Result<()> {
    // Both `data --path ... inspect` and `data inspect --path ...` are valid.
    // Keep inspection flags out of the help for commands that cannot use them.
    let path = |source: Source| {
        ensure!(
            args.source.path.is_none() || source.path.is_none(),
            "specify --path only once"
        );
        source
            .path
            .or_else(|| args.source.path.clone())
            .context("set --path to a dataset or run waylon data demo --out-dir demo")
    };
    let command = args.command.unwrap_or(DataCommand::Inspect {
        source: Source::default(),
        inspection: Inspection::default(),
    });
    let base = args.inspection;
    ensure!(
        matches!(command, DataCommand::Inspect { .. })
            || (base.task.is_none()
                && !base.verify_audio
                && !base.check_duplicates
                && !base.check
                && base.workers.is_none()),
        "use inspection options with waylon data inspect"
    );
    match command {
        DataCommand::Inspect { source, inspection } => {
            ensure!(
                base.task.is_none() || inspection.task.is_none(),
                "specify --task only once"
            );
            let report = dataset::inspect_with_options(
                path(source)?,
                dataset::InspectOptions {
                    task: inspection.task.or(base.task),
                    verify_audio: base.verify_audio || inspection.verify_audio,
                    check_duplicates: base.check_duplicates || inspection.check_duplicates,
                    workers: inspection
                        .workers
                        .or(base.workers)
                        .unwrap_or_else(dataset::default_workers),
                },
            )?;
            if args.json {
                crate::print_pretty_json(&report)?;
            } else {
                crate::stdout(|out| write!(out, "{}", report.text()))?;
            }
            ensure!(
                !(base.check || inspection.check) || report.issues.is_empty(),
                "dataset check failed"
            );
        }
        DataCommand::Demo { out_dir, task } => {
            ensure!(
                args.source.path.is_none(),
                "omit --path when creating a demo dataset"
            );
            let manifest = dataset::demo(out_dir, task)?;
            crate::stdout(|out| {
                if args.json {
                    let result = serde_json::json!({"manifest": manifest, "task": task});
                    return writeln!(out, "{result}");
                }
                writeln!(out, "Generated {task} demo at {}", manifest.display())?;
                writeln!(
                    out,
                    "waylon data inspect --path \"{}\" --verify-audio --check",
                    manifest.display()
                )
            })?;
        }
        DataCommand::Split {
            source,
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
            let report = dataset::split(path(source)?, out_dir, options)?;
            if args.json {
                crate::print_pretty_json(&report)?;
            } else {
                crate::stdout(|out| {
                    writeln!(
                        out,
                        "{} {} training, {} validation and {} test recordings",
                        if dry_run { "Preview" } else { "Split" },
                        report.train,
                        report.val,
                        report.test,
                    )?;
                    writeln!(out, "{}", report.manifest.display())
                })?;
            }
        }
        DataCommand::Resample {
            source,
            sample_rate,
            out_dir,
            dry_run,
        } => {
            let report = dataset::resample(path(source)?, out_dir, sample_rate, dry_run)?;
            if args.json {
                crate::print_pretty_json(&report)?;
            } else {
                crate::stdout(|out| {
                    writeln!(
                        out,
                        "{} {} recordings at {sample_rate} Hz, mono WAV",
                        if dry_run { "Preview" } else { "Resampled" },
                        report.recordings,
                    )?;
                    if report.downsampled > 0 {
                        writeln!(
                            out,
                            "{} recordings lose frequencies above {} Hz",
                            report.downsampled, report.nyquist_hz
                        )?;
                    }
                    if let Some(rate) = report
                        .frontend_sample_rate
                        .filter(|&rate| rate != sample_rate)
                    {
                        writeln!(out, "Model frontend stays at {rate} Hz")?;
                    }
                    for issue in report.issues.iter().take(5) {
                        writeln!(out, "  {}", issue.message)?;
                    }
                    if report.issues.len() > 5 {
                        writeln!(out, "Use --json for all issues.")?;
                    }
                    if report.issues.is_empty() {
                        writeln!(out, "{}", report.manifest.display())?;
                    }
                    Ok(())
                })?;
            }
            ensure!(
                report.issues.is_empty(),
                "{} recordings cannot be resampled",
                report.issues.len()
            );
        }
        DataCommand::Convert {
            source,
            to,
            architecture,
            out_dir,
            padding,
            window_size,
            dry_run,
        } => {
            let options = dataset::ConvertOptions {
                padding,
                window_size,
                architecture,
                dry_run,
            };
            let report = dataset::convert_with_options(path(source)?, to, out_dir, options)?;
            if args.json {
                crate::print_pretty_json(&report)?;
            } else {
                crate::stdout(|out| {
                    let action = if dry_run { "Preview" } else { "Converted" };
                    if let Some(model) = architecture {
                        let audio = model.audio_config();
                        let plural = |n| if n == 1 { "" } else { "s" };
                        writeln!(
                            out,
                            "{action} {} recording{}, {} output event{}, {} input event{} clipped to {}..{} Hz ({model})",
                            report.output_recordings,
                            plural(report.output_recordings),
                            report.output_labels,
                            plural(report.output_labels),
                            report.clipped_events,
                            plural(report.clipped_events),
                            audio.f_min,
                            audio.max_hz(),
                        )?;
                    } else {
                        writeln!(
                            out,
                            "{action} {} input recordings, {} output recordings, {} labels, {} backgrounds skipped",
                            report.input_recordings,
                            report.output_recordings,
                            report.output_labels,
                            report.skipped_backgrounds,
                        )?;
                    }
                    writeln!(out, "{}", report.manifest.display())
                })?;
            }
        }
    }
    Ok(())
}
