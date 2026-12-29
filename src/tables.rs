//! Write prediction tables with [`Prediction::write_csv`] or [`Prediction::write_raven`].

use crate::{Prediction, Result};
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

impl Prediction {
    /// Write one CSV row per classification, tag or detection. The source path
    /// is stored as supplied. Times are in seconds and frequencies in Hz.
    pub fn write_csv(&self, source: impl AsRef<Path>, writer: impl Write) -> Result<()> {
        let path = source
            .as_ref()
            .to_str()
            .context("CSV source paths must be UTF-8")?;
        let mut out = csv::Writer::from_writer(writer);
        match self {
            Self::Classifications(rows) | Self::Tags(rows) => {
                out.write_record(["path", "label", "start_time", "end_time", "confidence"])?;
                for row in rows {
                    out.serialize((
                        path,
                        &row.class_name,
                        row.start_time,
                        row.end_time,
                        row.confidence,
                    ))?;
                }
            }
            Self::Detections(rows) => {
                out.write_record([
                    "path",
                    "label",
                    "start_time",
                    "end_time",
                    "low_freq",
                    "high_freq",
                    "confidence",
                ])?;
                for row in rows {
                    out.serialize((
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
            Self::Embeddings(_) => anyhow::bail!("use JSON for embeddings"),
        }
        out.flush()?;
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
    let label = headers
        .iter()
        .position(|h| h == "Label")
        .or_else(|| headers.iter().position(|h| h == "Annotation"))
        .with_context(|| format!("missing Label or Annotation column in {}", path.display()))?;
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
