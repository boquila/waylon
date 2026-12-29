//! Choose file and folder destinations before loading a model. Combined JSON
//! reports are staged in the destination directory and committed only on success.

use super::{Format, PredictArgs, RAVEN_SUFFIX, persist, require_new, stage};
use anyhow::ensure;
use std::{
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;
use waylon::{Result, audio::is_audio_path};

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

impl PredictArgs {
    /// A named report combines a folder's predictions. A directory keeps
    /// individual result files, even when its existing name ends in .json.
    pub(super) fn destinations(&mut self, folder: bool) -> Result<Option<PathBuf>> {
        let mut report = None;
        if let Some(path) = self.output.as_deref().filter(|p| !folder || !p.is_dir()) {
            let name = suffix(path);
            ensure!(
                !is_audio_path(path),
                "--output writes predictions. Choose .json, .csv or .svg"
            );
            ensure!(!image(&name), "plots use SVG. Try --plot plot.svg");
            if folder {
                if name.ends_with(".csv") && self.format.is_none_or(|f| f == Format::Csv) {
                    self.csv = self.output.take();
                } else if (name.ends_with(".json") || name.ends_with(".jsonl"))
                    && self.format.is_none_or(|f| f == Format::Json)
                {
                    report = self.output.take();
                } else {
                    ensure!(
                        !name.ends_with(".svg") && !name.ends_with(RAVEN_SUFFIX),
                        "use a directory for per-recording files. Try --plot plots or --format raven -o tables"
                    );
                }
            } else if name.ends_with(".svg") {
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
        if let Some(plot) = self.plot.as_deref().filter(|p| !p.is_dir()) {
            let name = suffix(plot);
            if folder {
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
        if let Some(file) = self.csv.as_deref().or(report.as_deref()) {
            ensure!(
                !self.skip_existing,
                "--skip-existing needs per-recording output. Choose a directory"
            );
            ensure!(!is_audio_path(file), "choose a .csv file for the table");
            require_new(file)?;
        }
        Ok(report)
    }
}

struct Report {
    file: BufWriter<NamedTempFile>,
    path: PathBuf,
    array: bool,
    first: bool,
}

pub(super) struct JsonOutput {
    report: Option<Report>,
    folder: bool,
    stdout: bool,
    quiet: bool,
}

impl JsonOutput {
    pub(super) fn new(
        folder: bool,
        stdout: bool,
        quiet: bool,
        path: Option<PathBuf>,
    ) -> Result<Self> {
        let report = if let Some(path) = path {
            let mut file = BufWriter::new(stage(&path)?);
            let array = suffix(&path).ends_with(".json");
            if array {
                file.write_all(b"[")?;
            }
            Some(Report {
                file,
                path,
                array,
                first: true,
            })
        } else {
            None
        };
        Ok(Self {
            report,
            folder,
            stdout,
            quiet,
        })
    }

    pub(super) fn requested(&self) -> bool {
        self.stdout || self.report.is_some()
    }

    pub(super) fn write(
        &mut self,
        source: &Path,
        mut payload: impl FnMut(&mut dyn Write) -> io::Result<()>,
        summary: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> Result<bool> {
        let mut write = |out: &mut dyn Write| -> io::Result<()> {
            if self.folder {
                out.write_all(br#"{"source":"#)?;
                serde_json::to_writer(&mut *out, source)?;
                out.write_all(br#","prediction":"#)?;
            }
            payload(out)?;
            if self.folder {
                out.write_all(b"}")?;
            }
            writeln!(out)
        };
        if let Some(report) = &mut self.report {
            if report.array && !report.first {
                report.file.write_all(b",")?;
            }
            write(&mut report.file)?;
            report.first = false;
        }
        if self.stdout {
            Ok(crate::stdout(write)? || self.report.is_some())
        } else {
            self.summary(summary)
        }
    }

    pub(super) fn summary(
        &self,
        show: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> Result<bool> {
        Ok(self.quiet || crate::stdout(show)? || self.report.is_some())
    }

    pub(super) fn finish(self) -> Result<()> {
        if let Some(mut report) = self.report {
            if report.array {
                report.file.write_all(b"]\n")?;
            }
            let file = report.file.into_inner().map_err(|e| e.into_error())?;
            persist(file, &report.path)?;
        }
        Ok(())
    }
}
