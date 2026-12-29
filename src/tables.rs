//! Write prediction tables with [`Prediction::write_csv`] or [`Prediction::write_raven`].

use crate::{ModelTask, Prediction, Result};
use anyhow::{Context, ensure};
use std::{io::Write, path::Path};

/// Suffix appended to each recording's filename in a Raven export directory.
pub const RAVEN_SUFFIX: &str = ".selections.txt";

// Raven requires the default fields first and a constant number of tabs per line.
// https://www.ravensoundsoftware.com/knowledge-base/error-opening-selection-table/
const RAVEN: [&str; 9] = [
    "Selection",
    "View",
    "Channel",
    "Begin Time (s)",
    "End Time (s)",
    "Low Freq (Hz)",
    "High Freq (Hz)",
    "Label",
    "Confidence",
];

// Dataset rows prefix these fields with path and optional group.
// Prediction rows prefix them with path and append confidence.
const CLASS: &[&str] = &["label"];
const TAG: &[&str] = &["tag"];
const INTERVAL: &[&str] = &["label", "start_time", "end_time"];
const EVENT: &[&str] = &["label", "start_time", "end_time", "low_freq", "high_freq"];

impl ModelTask {
    pub(crate) fn label_columns(self) -> &'static [&'static str] {
        match self {
            Self::Classify => CLASS,
            Self::Tag => TAG,
            Self::Segment => INTERVAL,
            Self::Detect => EVENT,
            Self::Embeddings => &[],
        }
    }
}

/// Stream predictions from multiple recordings into one CSV table.
/// Call [`Self::finish`] to flush the writer and check for errors.
pub struct PredictionCsv<W: Write> {
    out: csv::Writer<W>,
    labels: Option<&'static [&'static str]>,
    include_empty: bool,
    recording_labels: bool,
}

impl<W: Write> PredictionCsv<W> {
    pub fn new(writer: W) -> Self {
        Self {
            out: csv::Writer::from_writer(writer),
            labels: None,
            include_empty: false,
            recording_labels: false,
        }
    }

    /// Keep a path and blank fields for each recording with no predictions.
    /// This preserves negatives in reviewed tag, detection or segmentation data.
    pub fn include_empty(mut self, enabled: bool) -> Self {
        self.include_empty = enabled;
        self
    }

    /// Write `path,label,confidence` for classes or `path,tag,confidence` for tags.
    /// Set [`crate::WindowOptions::aggregate`] when predicting. This writer
    /// only omits the window times and never discards event coordinates.
    pub fn recording_labels(mut self, enabled: bool) -> Self {
        self.recording_labels = enabled;
        self
    }

    fn header(&mut self, columns: &'static [&'static str]) -> Result<()> {
        if let Some(labels) = self.labels {
            ensure!(
                labels == columns,
                "use separate CSVs for different prediction columns"
            );
        } else {
            self.out
                .write_record(["path"].iter().chain(columns).chain(["confidence"].iter()))?;
            self.labels = Some(columns);
        }
        Ok(())
    }

    /// Append one recording. The first prediction sets the columns, even if empty.
    pub fn write(&mut self, source: impl AsRef<Path>, prediction: &Prediction) -> Result<()> {
        let path = source
            .as_ref()
            .to_str()
            .context("CSV source paths must be UTF-8")?;
        // Window scores and segments are distinct result types with the same CSV layout.
        macro_rules! timed_rows {
            ($rows:expr) => {{
                self.header(INTERVAL)?;
                for row in $rows {
                    self.out.serialize((
                        path,
                        &row.class_name,
                        row.start_time,
                        row.end_time,
                        row.confidence,
                    ))?;
                }
            }};
        }
        match prediction {
            Prediction::Classifications(rows) | Prediction::Tags(rows) if self.recording_labels => {
                // The header preserves the task even with a single tag per recording.
                self.header(if matches!(prediction, Prediction::Tags(_)) {
                    TAG
                } else {
                    CLASS
                })?;
                for row in rows {
                    self.out
                        .serialize((path, &row.class_name, row.confidence))?;
                }
            }
            Prediction::Classifications(rows) | Prediction::Tags(rows) => timed_rows!(rows),
            Prediction::Segments(rows) => timed_rows!(rows),
            Prediction::Detections(rows) => {
                self.header(EVENT)?;
                for row in rows {
                    self.out.serialize((
                        path,
                        &row.class_name,
                        row.start_time,
                        row.end_time,
                        row.low_freq,
                        row.high_freq,
                        row.confidence,
                    ))?;
                }
            }
            Prediction::Embeddings(_) => anyhow::bail!("use JSON for embeddings"),
        }
        if self.include_empty
            && prediction.is_empty()
            && let Some(labels) = self.labels
        {
            self.out.write_record(
                std::iter::once(path).chain(std::iter::repeat_n("", labels.len() + 1)),
            )?;
        }
        Ok(())
    }

    /// Flush buffered rows and return the underlying writer.
    pub fn finish(self) -> Result<W> {
        self.out
            .into_inner()
            .map_err(|error| error.into_error().into())
    }
}

impl Prediction {
    /// Write one CSV row per prediction. The source path is stored as supplied.
    /// Times are in seconds and detection frequencies in Hz.
    pub fn write_csv(&self, source: impl AsRef<Path>, writer: impl Write) -> Result<()> {
        self.write_csv_with_empty(source, writer, false)
    }

    /// Like [`Self::write_csv`], optionally keeping an empty recording as a path-only row.
    pub fn write_csv_with_empty(
        &self,
        source: impl AsRef<Path>,
        writer: impl Write,
        include_empty: bool,
    ) -> Result<()> {
        let mut table = PredictionCsv::new(writer).include_empty(include_empty);
        table.write(source, self)?;
        table.finish()?;
        Ok(())
    }

    /// Write one Raven selection table for a mono recording. Labels may contain
    /// literal quotes and commas. Tabs and line breaks would split the table.
    pub fn write_raven(&self, writer: impl Write) -> Result<()> {
        let rows = self
            .detections()
            .context("Raven requires detection results")?;
        let mut out = csv::WriterBuilder::new()
            .delimiter(b'\t')
            .quote_style(csv::QuoteStyle::Never)
            .from_writer(writer);
        out.write_record(RAVEN)?;
        for (i, row) in rows.iter().enumerate() {
            row.event().validate()?;
            ensure!(
                (0.0..=1.0).contains(&row.confidence),
                "invalid detection confidence"
            );
            ensure!(
                !row.class_name.trim().is_empty() && !row.class_name.contains(['\t', '\n', '\r']),
                "Raven labels must be nonempty and contain no tabs or line breaks"
            );
            out.serialize((
                i + 1,
                "Spectrogram 1",
                1,
                row.start_time,
                row.end_time,
                row.low_freq,
                row.high_freq,
                &row.class_name,
                row.confidence,
            ))?;
        }
        out.flush()?;
        Ok(())
    }
}

pub(crate) fn read_raven(
    path: &Path,
    mut event: impl FnMut(&str, [f32; 4]) -> Result<()>,
) -> Result<()> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .quoting(false)
        .from_path(path)
        .with_context(|| format!("opening {}", path.display()))?;
    let headers = reader.headers()?;
    let field = |name| {
        headers
            .iter()
            .position(|h| h == name)
            .with_context(|| format!("missing {name} column in {}", path.display()))
    };
    let edges = [
        field(RAVEN[3])?,
        field(RAVEN[4])?,
        field(RAVEN[5])?,
        field(RAVEN[6])?,
    ];
    let label = ["Label", "Annotation", "Species"]
        .into_iter()
        .find_map(|name| headers.iter().position(|h| h == name))
        .with_context(|| format!("missing Label, Annotation or Species in {}", path.display()))?;
    for row in reader.records() {
        let row = row.with_context(|| format!("reading {}", path.display()))?;
        let line = row.position().map_or(0, |p| p.line());
        let here = || format!("{}:{line}", path.display());
        let mut bounds = [0.; 4];
        for (v, column) in bounds.iter_mut().zip(edges) {
            *v = row[column].parse().with_context(here)?;
        }
        event(&row[label], bounds).with_context(here)?;
    }
    Ok(())
}
