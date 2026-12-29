//! Choose file and folder destinations before loading a model. Combined
//! reports are staged in the destination directory and committed only on success.

use super::{FileArgs, FileOptions, Format, Job, Payload, persist, show, stage};
use anyhow::{Context, ensure};
use std::{
    collections::HashSet,
    io::{self, BufWriter, Write},
    path::{Component, Path, PathBuf},
};
use tempfile::NamedTempFile;
use waylon::{
    AudioInfo, Prediction, Result,
    audio::is_audio_path,
    dataset::is_recording_table,
    tables::{PredictionCsv, RAVEN_SUFFIX},
};

fn suffix(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase()
}

fn image(name: &str) -> bool {
    [".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".bmp"]
        .iter()
        .any(|ext| name.ends_with(ext))
}

/// A report combines recordings. A directory keeps one file per recording.
#[derive(Clone, Copy)]
pub(super) enum Destination<'a> {
    None,
    PerRecording(&'a Path, Format),
    CsvReport(&'a Path),
    JsonReport(&'a Path),
}

impl Destination<'_> {
    pub(super) fn format(self) -> Format {
        match self {
            Self::None | Self::JsonReport(_) => Format::Json,
            Self::CsvReport(_) => Format::Csv,
            Self::PerRecording(_, format) => format,
        }
    }
}

impl FileArgs {
    pub(super) fn resolve(
        &self,
        collection: bool,
        skip_existing: bool,
    ) -> Result<(Destination<'_>, Option<&Path>)> {
        let (destination, plot) = self.destination(collection)?;
        if let Some(plot) = plot.filter(|p| !p.is_dir()) {
            let name = suffix(plot);
            if collection {
                ensure!(
                    !image(&name) && !name.ends_with(".svg") && !is_audio_path(plot),
                    "--plot needs a directory for a source folder. Try --plot plots"
                );
            } else {
                ensure!(
                    plot.extension().is_none() || name.ends_with(".svg"),
                    "--plot writes SVG. Try --plot plot.svg"
                );
            }
        }
        if let Destination::CsvReport(file) | Destination::JsonReport(file) = destination {
            ensure!(
                !skip_existing,
                "--skip-existing needs per-recording output. Choose a directory"
            );
            ensure!(!is_audio_path(file), "choose a .csv file for the table");
            require_new(file)?;
        }
        Ok((destination, plot))
    }

    fn destination(&self, collection: bool) -> Result<(Destination<'_>, Option<&Path>)> {
        use Destination::{CsvReport, JsonReport, PerRecording};
        let plot = self.plot.as_deref();
        let Some(path) = self.output.as_deref() else {
            return Ok((
                self.csv.as_deref().map_or(Destination::None, CsvReport),
                plot,
            ));
        };
        let files = |format| PerRecording(path, self.format.unwrap_or(format));
        if collection && path.is_dir() {
            return Ok((files(Format::Json), plot));
        }

        let name = suffix(path);
        ensure!(
            !is_audio_path(path),
            "--output writes predictions. Choose .json, .csv or .svg"
        );
        ensure!(!image(&name), "plots use SVG. Try --plot plot.svg");
        let target = if collection {
            match self.format {
                None | Some(Format::Csv) if name.ends_with(".csv") => CsvReport(path),
                None | Some(Format::Json)
                    if name.ends_with(".json") || name.ends_with(".jsonl") =>
                {
                    JsonReport(path)
                }
                _ => {
                    ensure!(
                        !name.ends_with(".svg") && !name.ends_with(RAVEN_SUFFIX),
                        "use a directory for per-recording files. Try --plot plots or --format raven -o tables"
                    );
                    files(Format::Json)
                }
            }
        } else if name.ends_with(".svg") {
            ensure!(
                self.format.is_none() && plot.is_none(),
                "use --plot for the SVG and --output for a separate results file"
            );
            return Ok((Destination::None, Some(path)));
        } else if name.ends_with(".csv") {
            files(Format::Csv)
        } else if name.ends_with(RAVEN_SUFFIX) {
            files(Format::Raven)
        } else {
            files(Format::Json)
        };
        Ok((target, plot))
    }
}

#[derive(Clone, Copy)]
pub(super) enum Source<'a> {
    Recording,
    Folder(&'a Path),
    Table(&'a Path),
}

impl<'a> Source<'a> {
    pub(super) fn from_path(path: &'a Path) -> Self {
        if path.is_dir() {
            Self::Folder(path)
        } else if is_recording_table(path) {
            Self::Table(path)
        } else {
            Self::Recording
        }
    }

    pub(super) fn is_collection(self) -> bool {
        !matches!(self, Self::Recording)
    }

    fn target<'p>(self, path: &'p Path, suffix: &'static str) -> Result<Target<'p>> {
        let table_root = match self {
            Self::Table(_) => Some(output_key(path)?),
            _ => None,
        };
        Ok(Target {
            path,
            suffix,
            table_root,
        })
    }

    pub(super) fn jobs(
        self,
        paths: Vec<PathBuf>,
        destination: Destination<'_>,
        plot: Option<&Path>,
        skip_existing: bool,
    ) -> Result<Vec<Job>> {
        let (files, single) = match destination {
            Destination::None => (None, None),
            Destination::CsvReport(path) | Destination::JsonReport(path) => (None, Some(path)),
            Destination::PerRecording(path, _) => {
                (Some(path), (!self.is_collection()).then_some(path))
            }
        };
        let extension = match destination.format() {
            Format::Json => "json",
            Format::Csv => "csv",
            Format::Raven => RAVEN_SUFFIX.trim_start_matches('.'),
        };
        let result_key = single
            .filter(|_| plot.is_some())
            .map(output_key)
            .transpose()?;
        let files = files.map(|dir| self.target(dir, extension)).transpose()?;
        let plot = plot.map(|dir| self.target(dir, "svg")).transpose()?;
        let mut jobs = Vec::with_capacity(paths.len());
        let mut targets = HashSet::new();
        for path in paths {
            let mut resolve = |target: &Option<Target<'_>>| -> Result<Option<PathBuf>> {
                let Some(target) = target else {
                    return Ok(None);
                };
                let file = match self {
                    Self::Recording => target.path.to_owned(),
                    Self::Folder(root) => target.child(path.strip_prefix(root)?),
                    Self::Table(table) => target.child(&table_output_name(table, &path)?),
                };
                if let Some(root) = &target.table_root {
                    let key = output_key(&file)?;
                    ensure!(
                        key.starts_with(root),
                        "output {} escapes {}",
                        file.display(),
                        target.path.display()
                    );
                    ensure!(targets.insert(key), "duplicate output {}", file.display());
                }
                if skip_existing && file.is_file() {
                    return Ok(None);
                }
                require_new(&file)?;
                Ok(Some(file))
            };
            let output = resolve(&files)?;
            let plot = resolve(&plot)?;
            if let (Some(result), Some(svg)) = (&result_key, &plot) {
                let plot_key = output_key(svg)?;
                ensure!(
                    !result.starts_with(&plot_key) && !plot_key.starts_with(result),
                    "results and --plot need separate files"
                );
            }
            if !skip_existing || output.is_some() || plot.is_some() {
                jobs.push(Job { path, output, plot });
            }
        }
        Ok(jobs)
    }
}

struct Target<'a> {
    path: &'a Path,
    suffix: &'static str,
    // Table entries can point outside the source tree. Check every file against this root.
    table_root: Option<PathBuf>,
}

impl Target<'_> {
    fn child(&self, relative: &Path) -> PathBuf {
        self.path.join(relative).with_added_extension(self.suffix)
    }
}

fn require_new(target: &Path) -> Result<()> {
    ensure!(
        !target.try_exists()?,
        "creating new file {} failed, path already exists",
        target.display()
    );
    Ok(())
}

// Mirror recordings under the table directory. Other directories get a
// stable identifier so equal basenames stay distinct without copying "..".
fn table_output_name(table: &Path, path: &Path) -> Result<PathBuf> {
    use sha2::{Digest, Sha256};
    let root = std::path::absolute(table)?;
    let path = std::path::absolute(path)?;
    if let Ok(relative) = path.strip_prefix(root.parent().context("missing table directory")?)
        && relative
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Ok(relative.to_owned());
    }
    let parent = path.parent().context("missing recording directory")?;
    let hash = Sha256::digest(parent.as_os_str().as_encoded_bytes());
    Ok(Path::new("_external")
        .join(&format!("{hash:x}")[..16])
        .join(path.file_name().context("missing recording name")?))
}

fn output_key(path: &Path) -> Result<PathBuf> {
    let mut key = crate::paths::resolve_output(path)?;
    if cfg!(windows) {
        key.as_mut_os_string().make_ascii_lowercase();
    }
    Ok(key)
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Console {
    Text,
    Json,
    Quiet,
}

enum Report {
    Csv(Box<PredictionCsv<NamedTempFile>>),
    Json {
        file: BufWriter<NamedTempFile>,
        array: bool,
        first: bool,
    },
}

pub(super) struct Output<'a> {
    report: Option<(&'a Path, Report)>,
    collection: bool,
    console: Console,
    files: FileOptions,
}

impl<'a> Output<'a> {
    pub(super) fn new(
        collection: bool,
        console: Console,
        destination: Destination<'a>,
        files: FileOptions,
    ) -> Result<Self> {
        let report = match destination {
            Destination::CsvReport(path) => {
                let table = files.csv(stage(path)?);
                Some((path, Report::Csv(Box::new(table))))
            }
            Destination::JsonReport(path) => {
                let mut file = BufWriter::new(stage(path)?);
                let array = suffix(path).ends_with(".json");
                if array {
                    file.write_all(b"[")?;
                }
                Some((
                    path,
                    Report::Json {
                        file,
                        array,
                        first: true,
                    },
                ))
            }
            _ => None,
        };
        Ok(Self {
            report,
            collection,
            console,
            files,
        })
    }

    pub(super) fn needs_json(&self) -> bool {
        self.console == Console::Json || matches!(self.report, Some((_, Report::Json { .. })))
    }

    pub(super) fn prediction(
        &mut self,
        job: &Job,
        prediction: &Prediction,
        info: AudioInfo,
    ) -> Result<bool> {
        if let Some((_, Report::Csv(table))) = &mut self.report {
            table.write(std::path::absolute(&job.path)?, prediction)?;
        }
        job.save_files(prediction, info, self.files)?;
        let payload = Payload(prediction);
        let collection = self.collection;
        self.write(
            &job.path,
            |out| {
                if collection {
                    serde_json::to_writer(out, &payload)?;
                } else {
                    serde_json::to_writer_pretty(out, &payload)?;
                }
                Ok(())
            },
            |out| show(out, &job.path, prediction),
        )
    }

    pub(super) fn write(
        &mut self,
        source: &Path,
        mut payload: impl FnMut(&mut dyn Write) -> io::Result<()>,
        summary: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> Result<bool> {
        let mut write = |out: &mut dyn Write| -> io::Result<()> {
            if self.collection {
                out.write_all(br#"{"source":"#)?;
                serde_json::to_writer(&mut *out, source)?;
                out.write_all(br#","prediction":"#)?;
            }
            payload(out)?;
            if self.collection {
                out.write_all(b"}")?;
            }
            writeln!(out)
        };
        if let Some((_, Report::Json { file, array, first })) = &mut self.report {
            if *array && !*first {
                file.write_all(b",")?;
            }
            write(file)?;
            *first = false;
        }
        if self.console == Console::Json {
            Ok(crate::stdout(write)? || self.report.is_some())
        } else {
            self.summary(summary)
        }
    }

    pub(super) fn summary(
        &self,
        show: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> Result<bool> {
        Ok(self.console == Console::Quiet || crate::stdout(show)? || self.report.is_some())
    }

    pub(super) fn finish(self) -> Result<()> {
        if let Some((path, report)) = self.report {
            let file = match report {
                Report::Csv(table) => table.finish()?,
                Report::Json {
                    mut file, array, ..
                } => {
                    if array {
                        file.write_all(b"]\n")?;
                    }
                    file.into_inner().map_err(|e| e.into_error())?
                }
            };
            persist(file, path)?;
        }
        Ok(())
    }
}
