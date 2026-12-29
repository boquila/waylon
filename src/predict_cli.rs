use crate::{InferenceDevice, paths::stage_file as stage};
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
    AudioInfo, ModelTask, Prediction, Result, WindowOptions, recording_paths, tables::PredictionCsv,
};

mod output;
mod windows;
use output::{Console, Destination, JsonOutput, Source};

#[derive(Clone, Copy, Debug, Default, PartialEq, clap::ValueEnum)]
enum Format {
    #[default]
    Json,
    Csv,
    Raven,
}

#[derive(Debug, Args)]
pub struct PredictArgs {
    #[command(flatten)]
    weights: crate::Weights,
    /// Recording, folder (recursive) or CSV/TSV table with a path column.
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
    /// Estimate the noise floor from up to 60 seconds of preceding audio on YOLO11.
    #[arg(long, hide_short_help = true, help_heading = "Windowing")]
    rolling_floor: bool,
    /// Limit classes or tags per window (per recording with --aggregate).
    #[arg(long)]
    top_k: Option<NonZeroUsize>,
    /// Rank once per recording using mean class scores or maximum tag scores.
    /// CSV omits times. Add --top-k 1 for a classification dataset.
    #[arg(long, conflicts_with_all = ["embeddings", "patch_embeddings"])]
    aggregate: bool,
    /// Report this exact name before result limits. Repeat for more classes.
    #[arg(long, value_name = "NAME", conflicts_with_all = ["classes", "embeddings", "patch_embeddings"])]
    class: Vec<String>,
    /// Read one exact name per line. List names with waylon info --model <MODEL> --classes.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["embeddings", "patch_embeddings"])]
    classes: Option<PathBuf>,
    /// Keep the strongest N detections across each recording after suppression.
    #[arg(long, value_name = "N")]
    max_detections: Option<NonZeroUsize>,
    /// Minimum probability to report. Defaults to 0 for classes and 0.25 for tags and events.
    #[arg(long)]
    confidence: Option<f32>,
    /// Use the model's best validation F1 cutoff and matching aggregation or event settings.
    #[arg(long, conflicts_with_all = [
        "confidence", "stride", "iou", "median_frames", "hysteresis", "max_detections", "trim_overlap",
        "rolling_floor", "scores", "embeddings", "patch_embeddings",
    ])]
    best_f1: bool,
    /// Smooth stitched segmentation scores with an odd median width (1–255 frames).
    #[arg(
        long,
        default_value_t = 1,
        hide_short_help = true,
        help_heading = "Windowing"
    )]
    median_frames: usize,
    /// Extend segments down to this fraction of the confidence threshold (0 < ratio <= 1).
    #[arg(
        long,
        default_value_t = 1.,
        conflicts_with = "scores",
        hide_short_help = true,
        help_heading = "Windowing"
    )]
    hysteresis: f32,
    /// Export all class probabilities per window or segment frame as JSON.
    #[arg(long, conflicts_with_all = [
        "class", "classes", "embeddings", "patch_embeddings", "top_k", "aggregate",
        "confidence", "iou", "max_detections", "trim_overlap", "csv", "include_empty", "plot",
    ])]
    scores: bool,
    /// Suppress detections overlapping in time × frequency. Default IoU is 0.45.
    #[arg(long, hide_short_help = true, help_heading = "Detections")]
    iou: Option<f32>,
    /// Keep each detection in the window nearest its time center before suppression.
    #[arg(long, hide_short_help = true, help_heading = "Detections")]
    trim_overlap: bool,
    /// Return window and recording embeddings as JSON.
    #[arg(long)]
    embeddings: bool,
    /// Include spatial features and shape. Implies --embeddings.
    #[arg(long, hide_short_help = true, help_heading = "Embeddings")]
    patch_embeddings: bool,
    #[command(flatten)]
    files: FileArgs,
    /// Skip files already written under --output or --plot, by name only.
    #[arg(long, hide_short_help = true, help_heading = "Folders")]
    skip_existing: bool,
    /// Warn on unreadable recordings and continue with the rest of the folder or table.
    #[arg(long, hide_short_help = true, help_heading = "Folders")]
    skip_errors: bool,
    /// Write results or plots without printing each prediction.
    #[arg(long, hide_short_help = true, conflicts_with = "json")]
    quiet: bool,
    /// Print JSON. Folders and tables produce one line per recording in source order.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
#[group(skip)]
struct FileArgs {
    /// Save a report (.json, .jsonl, .csv), a plot (.svg) or a Raven table (.selections.txt).
    /// For a folder or table, use a report or a directory of per-recording files.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Override the output format. Default JSON. Raven requires detections.
    #[arg(long, value_enum, requires = "output")]
    format: Option<Format>,
    /// Write one new CSV for all recordings, with one row per result.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["output", "format", "skip_existing", "embeddings", "patch_embeddings"])]
    csv: Option<PathBuf>,
    /// Include recordings with no results in CSV as a path and blank fields.
    #[arg(long, hide_short_help = true, help_heading = "Folders")]
    include_empty: bool,
    /// Save an annotated spectrogram as SVG. For a folder or table, supply a directory.
    #[arg(long)]
    plot: Option<PathBuf>,
}

struct Job {
    path: PathBuf,
    output: Option<PathBuf>,
    plot: Option<PathBuf>,
}

#[derive(Clone, Copy)]
struct FileOptions {
    format: Format,
    aggregate: bool,
    include_empty: bool,
}

impl FileOptions {
    fn csv(self, writer: &mut dyn Write) -> PredictionCsv<&mut dyn Write> {
        PredictionCsv::new(writer)
            .recording_labels(self.aggregate)
            .include_empty(self.include_empty)
    }
}

impl Job {
    fn save_files(
        &self,
        prediction: &Prediction,
        info: AudioInfo,
        files: FileOptions,
    ) -> Result<()> {
        if let Some(plot) = &self.plot {
            let svg = waylon::plot::plot_svg(&self.path, info, prediction)?;
            save(plot, |writer| Ok(writer.write_all(svg.as_bytes())?))?;
        }
        if let Some(output) = &self.output {
            match files.format {
                Format::Json
                    if output
                        .extension()
                        .is_some_and(|s| s.eq_ignore_ascii_case("jsonl")) =>
                {
                    save(output, |out| {
                        serde_json::to_writer(&mut *out, &Payload(prediction))?;
                        writeln!(out)?;
                        Ok(())
                    })?
                }
                Format::Json => save_json(output, &Payload(prediction))?,
                Format::Csv => save(output, |writer| {
                    let mut table = files.csv(writer);
                    table.write(std::path::absolute(&self.path)?, prediction)?;
                    table.finish()?;
                    Ok(())
                })?,
                Format::Raven => save(output, |writer| prediction.write_raven(writer))?,
            }
        }
        Ok(())
    }
}

impl PredictArgs {
    pub fn run(self, auto_threads: bool) -> Result<()> {
        let source = Source::from_path(&self.source);
        let collection = source.is_collection();
        let (destination, plot) = self.files.resolve(collection, self.skip_existing)?;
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
        crate::require_input(&self.source, "recording, folder or CSV/TSV table")?;
        let paths = recording_paths(&self.source)?;
        let (mut predictor, task) = self.compute.load(
            self.weights.resolve(!self.quiet && !self.json)?,
            self.iou,
            self.embeddings || self.patch_embeddings,
            auto_threads,
        )?;
        ensure!(
            !self.trim_overlap || task == ModelTask::Detect,
            "--trim-overlap requires detection output"
        );
        ensure!(
            self.iou.is_none() || task == ModelTask::Detect,
            "--iou requires detection output"
        );
        ensure!(
            self.confidence.is_none() || task != ModelTask::Embeddings,
            "embeddings have no confidence scores. Omit --confidence"
        );
        match task {
            ModelTask::Detect => ensure!(
                self.top_k.is_none() && !self.aggregate,
                "use --max-detections to limit detections per recording. --top-k and --aggregate rank classes or tags"
            ),
            ModelTask::Segment => ensure!(
                self.top_k.is_none() && self.max_detections.is_none() && !self.aggregate,
                "use --class and --confidence to filter time segments"
            ),
            ModelTask::Classify | ModelTask::Tag => ensure!(
                self.max_detections.is_none(),
                "use --top-k to limit classes or tags. --max-detections requires a detector"
            ),
            ModelTask::Embeddings => ensure!(
                self.top_k.is_none() && self.max_detections.is_none() && !self.aggregate,
                "embeddings have no labels to rank. Omit --top-k, --max-detections and --aggregate"
            ),
        }
        if !names.is_empty() {
            predictor = predictor.with_classes(names).context(
                "selecting classes (list names with waylon info --model <MODEL> --classes)",
            )?;
        }
        let format = destination.format();
        if self.scores {
            ensure!(
                task.is_clip_classifier() || task == ModelTask::Segment,
                "--scores requires a classification, tagging or segmentation model"
            );
            ensure!(
                format == Format::Json && plot.is_none(),
                "--scores requires JSON output"
            );
        }
        ensure!(
            !self.files.include_empty || format == Format::Csv,
            "--include-empty requires CSV output"
        );
        if format != Format::Json {
            ensure!(task != ModelTask::Embeddings, "use JSON for embeddings");
            ensure!(
                format != Format::Raven || task == ModelTask::Detect,
                "Raven requires detection results"
            );
        }
        let defaults = if self.best_f1 {
            let (selected, windows) = predictor.at_best_f1()?;
            predictor = selected;
            windows
        } else {
            WindowOptions {
                stride: self.stride,
                confidence: self.confidence,
                median_frames: self.median_frames,
                hysteresis: self.hysteresis,
                aggregate: self.aggregate,
                rolling_floor: self.rolling_floor,
                max_detections: self.max_detections.map(NonZeroUsize::get),
                trim_overlap: self.trim_overlap,
                embeddings: self.embeddings,
                patch_embeddings: self.patch_embeddings,
                ..Default::default()
            }
        };
        let windows = WindowOptions {
            batch: self.batch.get(),
            top_k: self.top_k.map(NonZeroUsize::get),
            ..defaults
        };
        ensure!(
            collection || !(self.skip_errors || self.skip_existing),
            "--skip-errors and --skip-existing require a source folder or table"
        );
        let writes_files = !matches!(destination, Destination::None) || plot.is_some();
        ensure!(
            writes_files || !(self.skip_existing || self.quiet),
            "--skip-existing and --quiet require file output"
        );
        let jobs = source.jobs(paths, destination, plot, self.skip_existing)?;
        let console = if self.quiet {
            Console::Quiet
        } else if self.json || (!writes_files && (self.scores || task == ModelTask::Embeddings)) {
            Console::Json
        } else {
            Console::Text
        };
        let mut json = JsonOutput::new(collection, console, destination)?;
        if self.scores {
            windows::scores(&predictor, windows, &jobs, self.skip_errors, &mut json)?;
            return json.finish();
        }
        if task == ModelTask::Embeddings {
            windows::embeddings(&predictor, windows, &jobs, self.skip_errors, &mut json)?;
            return json.finish();
        }
        let files = FileOptions {
            format,
            aggregate: windows.aggregate,
            include_empty: self.files.include_empty,
        };
        let mut run = |writer: Option<&mut dyn Write>| -> Result<()> {
            let mut table = writer.map(|w| files.csv(w));
            visit_predictions(
                &jobs,
                windows.batch,
                |chunk| {
                    let sources = chunk.iter().map(|job| &job.path);
                    if self.skip_errors {
                        predictor.inference_batch_results(sources, windows)
                    } else {
                        Ok(predictor
                            .inference_batch_with_info(sources, windows)?
                            .into_iter()
                            .map(Ok)
                            .collect())
                    }
                },
                |job, (prediction, info)| {
                    if let Some(table) = &mut table {
                        table.write(std::path::absolute(&job.path)?, &prediction)?;
                    }
                    job.save_files(&prediction, info, files)?;
                    let open = json.write(
                        &job.path,
                        |out| {
                            if collection {
                                serde_json::to_writer(out, &Payload(&prediction))?;
                            } else {
                                serde_json::to_writer_pretty(out, &Payload(&prediction))?;
                            }
                            Ok(())
                        },
                        |out| show(out, &job.path, &prediction),
                    )?;
                    Ok(open || table.is_some())
                },
            )?;
            if let Some(table) = table {
                table.finish()?;
            }
            Ok(())
        };
        match destination {
            Destination::CsvReport(path) => save(path, |writer| run(Some(writer))),
            _ => run(None),
        }?;
        json.finish()
    }
}

fn visit_predictions<T>(
    jobs: &[Job],
    batch: usize,
    mut predict: impl FnMut(&[Job]) -> Result<Vec<Result<T>>>,
    mut visit: impl FnMut(&Job, T) -> Result<bool>,
) -> Result<()> {
    let mut failed = 0;
    for chunk in jobs.chunks(batch) {
        for (job, result) in chunk.iter().zip(predict(chunk)?) {
            match result {
                Ok(prediction) => {
                    // A closed pipe ends a stream. Finish requested files even
                    // when the consumer stops reading their console summaries.
                    if !visit(job, prediction)? && job.output.is_none() && job.plot.is_none() {
                        return Ok(());
                    }
                }
                Err(error) => {
                    eprintln!("warning: skipping {} ({error:#})", job.path.display());
                    failed += 1;
                }
            }
        }
    }
    ensure!(
        failed == 0 || failed < jobs.len(),
        "could not read any of the {failed} remaining recordings"
    );
    Ok(())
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
            Prediction::Segments(v) => v.serialize(serializer),
            Prediction::Embeddings(e) => e.serialize(serializer),
        }
    }
}

fn persist(file: tempfile::NamedTempFile, path: &Path) -> Result<fs::File> {
    file.persist_noclobber(path)
        .with_context(|| format!("creating new file {}", path.display()))
}

fn save(path: &Path, write: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<()> {
    let mut file = stage(path)?;
    {
        let mut writer = io::BufWriter::new(&mut file);
        write(&mut writer)?;
        writer.flush()?;
    }
    persist(file, path)?;
    Ok(())
}

pub(crate) fn save_json(path: &Path, data: &impl Serialize) -> Result<()> {
    save(path, |writer| {
        serde_json::to_writer_pretty(&mut *writer, data)?;
        writeln!(writer)?;
        Ok(())
    })
}

fn show(out: &mut dyn Write, path: &Path, prediction: &Prediction) -> io::Result<()> {
    writeln!(out, "{}", path.display())?;
    if prediction.is_empty() {
        writeln!(out, "  No results")?;
    }
    let mut timed = |start: f32, end: f32, confidence: f32, name: &str| {
        writeln!(
            out,
            "  {start:8.3}–{end:.3} s  {:6.2}%  {name}",
            100. * confidence
        )
    };
    match prediction {
        Prediction::Classifications(items) | Prediction::Tags(items) => {
            for p in items {
                timed(p.start_time, p.end_time, p.confidence, &p.class_name)?;
            }
        }
        Prediction::Segments(items) => {
            for p in items {
                timed(p.start_time, p.end_time, p.confidence, &p.class_name)?;
            }
        }
        Prediction::Detections(items) => {
            for p in items {
                writeln!(
                    out,
                    "  {:8.3}–{:.3} s  {:.1}–{:.1} Hz  {:6.2}%  {}",
                    p.start_time,
                    p.end_time,
                    p.low_freq,
                    p.high_freq,
                    100. * p.confidence,
                    p.class_name
                )?;
            }
        }
        Prediction::Embeddings(e) => {
            show_embeddings(out, e.windows.len(), e.audio_embedding.len())?
        }
    }
    Ok(())
}

fn show_embeddings(out: &mut dyn Write, count: usize, dimension: usize) -> io::Result<()> {
    let plural = if count == 1 { "" } else { "s" };
    writeln!(
        out,
        "  {count} window{plural}, {dimension}-dimensional embedding"
    )
}
