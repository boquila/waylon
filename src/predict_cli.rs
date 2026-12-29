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
    AudioInfo, ModelTask, PredictOptions, Prediction, Result, WindowOptions, recording_paths,
    tables::{PredictionCsv, RAVEN_SUFFIX},
};

mod windows;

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
        "confidence", "stride", "iou", "median_frames", "max_detections", "trim_overlap",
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
    /// Return window and recording embeddings instead of labels.
    #[arg(long)]
    embeddings: bool,
    /// Include spatial features and shape. Implies --embeddings.
    #[arg(long, hide_short_help = true, help_heading = "Embeddings")]
    patch_embeddings: bool,
    /// Save a file (.json, .csv, .selections.txt or .svg) or a directory for a folder.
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
    pub fn run(mut self) -> Result<()> {
        let folder = self.source.is_dir();
        if !folder && let Some(file) = self.output.as_ref().and_then(|p| p.file_name()) {
            let file = file.to_ascii_lowercase();
            let name = file.to_string_lossy();
            if name.ends_with(".svg") {
                ensure!(
                    self.format.is_none() && self.plot.is_none(),
                    "use --plot for the SVG and --output for a separate results file"
                );
                self.plot = self.output.take();
            } else if self.format.is_none() {
                if name.ends_with(".csv") {
                    self.format = Some(Format::Csv);
                } else if name.ends_with(RAVEN_SUFFIX) {
                    self.format = Some(Format::Raven);
                }
            }
        }
        let mut options = PredictOptions::default();
        if let Some(iou) = self.iou {
            options.iou = iou;
        }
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
        crate::require_input(&self.source, "recording or folder")?;
        let embeddings = self.embeddings || self.patch_embeddings;
        let mut predictor = self.compute.load(
            self.weights.resolve(!self.quiet && !self.json)?,
            options,
            embeddings,
        )?;
        let task = if embeddings {
            ModelTask::Embeddings
        } else {
            predictor.task()
        };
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
        let format = self.format.unwrap_or_default();
        if self.scores {
            ensure!(
                matches!(
                    task,
                    ModelTask::Classify | ModelTask::Tag | ModelTask::Segment
                ),
                "--scores requires a classification, tagging or segmentation model"
            );
            ensure!(
                format == Format::Json && self.plot.is_none(),
                "--scores requires JSON output"
            );
        }
        ensure!(
            !self.include_empty || self.csv.is_some() || format == Format::Csv,
            "--include-empty requires CSV output"
        );
        if self.csv.is_some() || format != Format::Json {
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
            folder || !(self.skip_errors || self.skip_existing),
            "--skip-errors and --skip-existing require a source folder"
        );
        ensure!(
            !(self.skip_existing || self.quiet)
                || self.output.is_some()
                || self.plot.is_some()
                || self.csv.is_some(),
            "--skip-existing and --quiet require file output"
        );
        if let Some(csv) = &self.csv {
            require_new(csv)?;
        }
        let extension = match format {
            Format::Json => ".json",
            Format::Csv => ".csv",
            Format::Raven => RAVEN_SUFFIX,
        };
        let single = if folder {
            self.csv.as_deref()
        } else {
            self.csv.as_deref().or(self.output.as_deref())
        };
        let result_key = single
            .filter(|_| self.plot.is_some())
            .map(output_key)
            .transpose()?;
        let mut jobs = Vec::new();
        for path in recording_paths(&self.source)? {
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
                require_new(&target)?;
                Ok(Some(target))
            };
            let output = target(self.output.as_deref(), extension)?;
            let plot = target(self.plot.as_deref(), ".svg")?;
            if let (Some(result), Some(svg)) = (&result_key, &plot) {
                let plot_key = output_key(svg)?;
                ensure!(
                    !result.starts_with(&plot_key) && !plot_key.starts_with(result),
                    "results and --plot need separate files"
                );
            }
            if !self.skip_existing || output.is_some() || plot.is_some() {
                jobs.push(Job { path, output, plot });
            }
        }
        if self.scores {
            return windows::scores(
                &predictor,
                windows,
                &jobs,
                self.skip_errors,
                folder,
                self.json || self.output.is_none(),
                self.quiet,
            );
        }
        if task == ModelTask::Embeddings {
            return windows::embeddings(
                &predictor,
                windows,
                &jobs,
                self.skip_errors,
                folder,
                self.json,
                self.quiet,
            );
        }
        let files = FileOptions {
            format,
            aggregate: windows.aggregate,
            include_empty: self.include_empty,
        };
        let run = |writer: Option<&mut dyn Write>| -> Result<()> {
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
                    let open = if self.json {
                        print_json(&job.path, folder, |out| {
                            if folder {
                                serde_json::to_writer(out, &Payload(&prediction))?;
                            } else {
                                serde_json::to_writer_pretty(out, &Payload(&prediction))?;
                            }
                            Ok(())
                        })?
                    } else if !self.quiet {
                        crate::stdout(|out| show(out, &job.path, prediction))?
                    } else {
                        true
                    };
                    Ok(open || table.is_some())
                },
            )?;
            if let Some(table) = table {
                table.finish()?;
            }
            Ok(())
        };
        match self.csv {
            Some(path) => save(&path, |writer| run(Some(writer))),
            None => run(None),
        }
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

fn require_new(target: &Path) -> Result<()> {
    ensure!(
        !target.try_exists()?,
        "creating new file {} failed, path already exists",
        target.display()
    );
    Ok(())
}

// Resolve existing symlinks before comparing output files that do not yet exist.
fn output_key(path: &Path) -> Result<PathBuf> {
    let path = std::path::absolute(path)?;
    let parent = path
        .ancestors()
        .find(|p| p.exists())
        .context("missing output root")?;
    let mut key = parent.canonicalize()?;
    for part in path.strip_prefix(parent)?.components() {
        if part == std::path::Component::ParentDir {
            key.pop();
        } else {
            key.push(part);
        }
    }
    #[cfg(windows)]
    key.as_mut_os_string().make_ascii_lowercase();
    Ok(key)
}

fn print_json(
    source: &Path,
    folder: bool,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> Result<bool> {
    crate::stdout(|out| {
        if folder {
            out.write_all(br#"{"source":"#)?;
            serde_json::to_writer(&mut *out, source)?;
            out.write_all(br#","prediction":"#)?;
        }
        write(out)?;
        if folder {
            out.write_all(b"}")?;
        }
        writeln!(out)
    })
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

fn stage(path: &Path) -> Result<tempfile::NamedTempFile> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    Ok(tempfile::NamedTempFile::new_in(parent)?)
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

fn show(out: &mut dyn Write, path: &Path, prediction: Prediction) -> io::Result<()> {
    writeln!(out, "{}", path.display())?;
    if prediction.is_empty() {
        writeln!(out, "  No results")?;
    }
    match prediction {
        Prediction::Classifications(items) | Prediction::Tags(items) => {
            for p in items {
                writeln!(
                    out,
                    "  {:8.3}–{:.3} s  {:6.2}%  {}",
                    p.start_time,
                    p.end_time,
                    100. * p.confidence,
                    p.class_name
                )?;
            }
        }
        Prediction::Segments(items) => {
            for p in items {
                writeln!(
                    out,
                    "  {:8.3}–{:.3} s  {:6.2}%  {}",
                    p.start_time,
                    p.end_time,
                    100. * p.confidence,
                    p.class_name
                )?;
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
