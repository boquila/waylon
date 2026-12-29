use crate::InferenceDevice;
use anyhow::{Context, ensure};
use clap::Args;
use serde::Serialize;
use std::{
    fs,
    io::{self, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
};
use waylon::{
    ModelTask, PredictOptions, Prediction, Result, WindowOptions, recording_paths,
    tables::RAVEN_SUFFIX,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, clap::ValueEnum)]
enum Format {
    #[default]
    Json,
    Csv,
    Raven,
}

#[derive(Debug, Args)]
pub struct PredictArgs {
    /// Self-contained inference artifact.
    #[arg(long)]
    model: PathBuf,
    /// Recording or folder of recordings. Subdirectories are included.
    #[arg(long)]
    source: PathBuf,
    #[command(flatten)]
    compute: InferenceDevice,
    /// Number of windows per model forward.
    #[arg(long, default_value = "1")]
    batch: NonZeroUsize,
    /// Override the window stride in seconds.
    #[arg(long, hide_short_help = true, help_heading = "Windowing")]
    stride: Option<f32>,
    /// Results per window. Defaults to five classes or all above-threshold tags.
    #[arg(long)]
    top_k: Option<NonZeroUsize>,
    /// Rank once per recording using mean class scores or maximum tag scores.
    #[arg(long, conflicts_with_all = ["embeddings", "patch_embeddings"])]
    aggregate: bool,
    /// Report this exact name before result limits. Repeat for more classes.
    #[arg(long, value_name = "NAME", conflicts_with_all = ["classes", "embeddings", "patch_embeddings"])]
    class: Vec<String>,
    /// Read one exact name per line. List names with waylon info --model <MODEL> --classes.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["embeddings", "patch_embeddings"])]
    classes: Option<PathBuf>,
    /// Keep the strongest N detections across each recording after suppression.
    #[arg(long, hide_short_help = true, help_heading = "Detections")]
    max_detections: Option<NonZeroUsize>,
    /// Minimum confidence for multi-label tags or detections.
    #[arg(long, default_value_t = 0.25)]
    confidence: f32,
    /// Class-aware detection suppression threshold in time × frequency.
    #[arg(
        long,
        default_value_t = 0.45,
        hide_short_help = true,
        help_heading = "Detections"
    )]
    iou: f32,
    /// Return window and recording embeddings instead of labels.
    #[arg(long)]
    embeddings: bool,
    /// Include spatial features and shape. Implies --embeddings.
    #[arg(long, hide_short_help = true, help_heading = "Embeddings")]
    patch_embeddings: bool,
    /// Write a new file, or a directory of per-source files for a folder.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// File format for --output. Defaults to JSON. Raven requires detections.
    #[arg(long, value_enum, requires = "output")]
    format: Option<Format>,
    /// Save an annotated spectrogram as SVG. For a folder, supply a directory.
    #[arg(long)]
    plot: Option<PathBuf>,
    /// Skip files already written under --output or --plot, by name only.
    #[arg(long, hide_short_help = true, help_heading = "Folders")]
    skip_existing: bool,
    /// Warn on unreadable recordings and continue with the rest of the folder.
    #[arg(long, hide_short_help = true, help_heading = "Folders")]
    skip_errors: bool,
    /// Write results or plots without printing each prediction.
    #[arg(long, hide_short_help = true, conflicts_with = "json")]
    quiet: bool,
    /// Print JSON. A folder produces one record per line in filename order.
    #[arg(long)]
    json: bool,
}

impl PredictArgs {
    pub fn run(self) -> Result<()> {
        let options = PredictOptions {
            confidence: self.confidence,
            iou: self.iou,
        };
        let names = match self.classes {
            Some(path) => {
                let text = fs::read_to_string(&path)
                    .with_context(|| format!("reading classes from {}", path.display()))?;
                let names: Vec<_> = text
                    .trim_start_matches('\u{feff}')
                    .lines()
                    .filter(|line| !line.trim().is_empty())
                    .map(str::to_owned)
                    .collect();
                ensure!(
                    !names.is_empty(),
                    "{} contains no class names",
                    path.display()
                );
                names
            }
            None => self.class,
        };
        let mut predictor = self.compute.load(self.model, options)?;
        if !names.is_empty() {
            predictor = predictor.with_classes(names).context(
                "selecting classes (list names with waylon info --model <MODEL> --classes)",
            )?;
        }
        let format = self.format.unwrap_or_default();
        if format != Format::Json {
            ensure!(
                !self.embeddings
                    && !self.patch_embeddings
                    && predictor.task() != ModelTask::Embeddings,
                "use JSON for embeddings"
            );
            ensure!(
                format != Format::Raven || predictor.task() == ModelTask::Detect,
                "Raven requires detection results"
            );
        }
        let windows = WindowOptions {
            batch: self.batch.get(),
            stride: self.stride,
            top_k: self.top_k.map(NonZeroUsize::get),
            aggregate: self.aggregate,
            max_detections: self.max_detections.map(NonZeroUsize::get),
            embeddings: self.embeddings,
            patch_embeddings: self.patch_embeddings,
        };
        let folder = self.source.is_dir();
        ensure!(
            folder || !(self.skip_errors || self.skip_existing),
            "--skip-errors and --skip-existing require a source folder"
        );
        ensure!(
            !(self.skip_existing || self.quiet) || self.output.is_some() || self.plot.is_some(),
            "--skip-existing and --quiet require --output or --plot"
        );
        if !folder && let (Some(output), Some(svg)) = (&self.output, &self.plot) {
            ensure!(output != svg, "--output and --plot need separate files");
        }
        let extension = match format {
            Format::Json => ".json",
            Format::Csv => ".csv",
            Format::Raven => RAVEN_SUFFIX,
        };
        let paths = recording_paths(&self.source)?;
        let mut jobs = Vec::new();
        for path in &paths {
            let target = |dest: Option<&Path>, suffix: &str| -> Result<Option<PathBuf>> {
                let Some(dest) = dest else { return Ok(None) };
                let target = if folder {
                    let mut name = path.strip_prefix(&self.source)?.as_os_str().to_os_string();
                    name.push(suffix);
                    dest.join(name)
                } else {
                    dest.to_owned()
                };
                if self.skip_existing && target.is_file() {
                    return Ok(None);
                }
                ensure!(
                    !target.try_exists()?,
                    "creating new file {} failed, path already exists",
                    target.display()
                );
                Ok(Some(target))
            };
            let output = target(self.output.as_deref(), extension)?;
            let plot = target(self.plot.as_deref(), ".svg")?;
            if !self.skip_existing || output.is_some() || plot.is_some() {
                jobs.push((path, output, plot));
            }
        }
        let mut failed = 0;
        for chunk in jobs.chunks(windows.batch) {
            let sources = chunk.iter().map(|(path, _, _)| *path);
            let results = if self.skip_errors {
                predictor.inference_batch_results(sources, windows)?
            } else {
                predictor
                    .inference_batch_with_info(sources, windows)?
                    .into_iter()
                    .map(Ok)
                    .collect()
            };
            for ((path, output, plot), result) in chunk.iter().zip(results) {
                let path = path.as_path();
                let (prediction, info) = match result {
                    Ok(pair) => pair,
                    Err(error) => {
                        eprintln!("warning: skipping {} ({error:#})", path.display());
                        failed += 1;
                        continue;
                    }
                };
                if let Some(svg_path) = plot {
                    let svg = waylon::plot::plot_svg(path, info, &prediction)?;
                    save(svg_path, |writer| {
                        writer.write_all(svg.as_bytes())?;
                        Ok(())
                    })?;
                }
                if let Some(output) = output {
                    match format {
                        Format::Json => save_json(output, &Payload(&prediction))?,
                        Format::Csv => save(output, |writer| {
                            prediction.write_csv(std::path::absolute(path)?, writer)
                        })?,
                        Format::Raven => save(output, |writer| prediction.write_raven(writer))?,
                    }
                }
                if self.json {
                    let mut out = io::BufWriter::new(io::stdout().lock());
                    if folder {
                        #[derive(Serialize)]
                        struct Row<'a> {
                            source: &'a Path,
                            prediction: Payload<'a>,
                        }
                        serde_json::to_writer(
                            &mut out,
                            &Row {
                                source: path,
                                prediction: Payload(&prediction),
                            },
                        )?;
                    } else {
                        serde_json::to_writer_pretty(&mut out, &Payload(&prediction))?;
                    }
                    writeln!(out)?;
                    out.flush()?;
                } else if !self.quiet {
                    show(path, prediction);
                }
            }
        }
        ensure!(
            failed == 0 || failed < jobs.len(),
            "could not read any of the {failed} remaining recordings"
        );
        Ok(())
    }
}

// Keep the CLI's untagged JSON while allowing large spatial embeddings to
// stream directly to the sink without a second heap tree or f64 conversion.
struct Payload<'a>(&'a Prediction);
impl Serialize for Payload<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match self.0 {
            Prediction::Classifications(v) | Prediction::Tags(v) => v.serialize(serializer),
            Prediction::Detections(v) => v.serialize(serializer),
            Prediction::Embeddings(e) => e.serialize(serializer),
        }
    }
}

fn save(path: &Path, write: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = io::BufWriter::new(&mut file);
        write(&mut writer)?;
        writer.flush()?;
    }
    file.persist_noclobber(path)
        .with_context(|| format!("creating new file {}", path.display()))?;
    Ok(())
}

pub(crate) fn save_json(path: &Path, data: &impl Serialize) -> Result<()> {
    save(path, |writer| {
        serde_json::to_writer_pretty(&mut *writer, data)?;
        writeln!(writer)?;
        Ok(())
    })
}

fn show(path: &Path, prediction: Prediction) {
    println!("{}", path.display());
    if prediction.is_empty() {
        println!("  No results");
    }
    match prediction {
        Prediction::Classifications(items) | Prediction::Tags(items) => {
            for p in items {
                println!(
                    "  {:8.3}–{:.3} s  {:6.2}%  {}",
                    p.start_time,
                    p.end_time,
                    100. * p.confidence,
                    p.class_name
                );
            }
        }
        Prediction::Detections(items) => {
            for p in items {
                println!(
                    "  {:8.3}–{:.3} s  {:.1}–{:.1} Hz  {:6.2}%  {}",
                    p.start_time,
                    p.end_time,
                    p.low_freq,
                    p.high_freq,
                    100. * p.confidence,
                    p.class_name
                );
            }
        }
        Prediction::Embeddings(e) => println!(
            "  {} windows, {}-dimensional embedding",
            e.windows.len(),
            e.audio_embedding.len()
        ),
    }
}
