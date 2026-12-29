use super::{Dataset, Recording, manifest};
use crate::{AudioSource, ModelTask, Result};
use anyhow::ensure;
use rayon::prelude::*;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};

/// Bound simultaneous audio decoders on large machines.
pub fn default_workers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
}

/// An invalid recording or a file/group that occurs in more than one split.
#[derive(Debug, Serialize)]
pub struct Issue {
    pub path: PathBuf,
    pub message: String,
}

/// A recording contributes once per class present, even when it has many events.
#[derive(Debug, Clone, Serialize)]
pub struct ClassCount {
    pub id: usize,
    pub name: String,
    pub recordings: usize,
    pub labels: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct SplitReport {
    pub recordings: usize,
    /// Boxes or intervals for timed tasks, distinct file/class pairs otherwise.
    pub labels: usize,
    pub background_recordings: usize,
    pub audio_bytes: u64,
    /// Sum over successfully decoded recordings when verification was requested.
    pub duration_seconds: Option<f64>,
    pub classes: Vec<ClassCount>,
}

impl SplitReport {
    fn new(dataset: &Dataset, verify: bool) -> Self {
        Self {
            recordings: 0,
            labels: 0,
            background_recordings: 0,
            audio_bytes: 0,
            duration_seconds: verify.then_some(0.0),
            classes: dataset
                .class_names
                .iter()
                .enumerate()
                .map(|(id, name)| ClassCount {
                    id,
                    name: name.clone(),
                    recordings: 0,
                    labels: 0,
                })
                .collect(),
        }
    }

    fn count(&mut self, recording: &Recording, bytes: u64, seconds: f64) {
        self.recordings += 1;
        self.audio_bytes += bytes;
        if let Some(duration) = &mut self.duration_seconds {
            *duration += seconds;
        }
        if recording.labels.is_empty() && !self.classes.is_empty() {
            self.background_recordings += 1;
        }
        for &id in &recording.labels {
            self.classes[id].recordings += 1;
            if recording.events.is_empty() && recording.intervals.is_empty() {
                self.classes[id].labels += 1;
                self.labels += 1;
            }
        }
        for event in recording.occurrences() {
            self.classes[event.class_id].labels += 1;
            self.labels += 1;
        }
    }
}

/// Counts include each split membership, even when leakage is reported.
#[derive(Debug, Serialize)]
pub struct DatasetReport {
    pub path: PathBuf,
    pub task: ModelTask,
    #[serde(flatten)]
    pub totals: SplitReport,
    pub splits: BTreeMap<String, SplitReport>,
    pub verified_audio: bool,
    /// Source sample rate in Hz to recording count. Empty without verification.
    pub sample_rates: BTreeMap<u32, usize>,
    pub split_leaks: usize,
    pub invalid_audio: usize,
    pub issues: Vec<Issue>,
}

impl DatasetReport {
    /// Compact human-readable summary. Serialize the report for the full issue list.
    pub fn text(&self) -> String {
        let all = &self.totals;
        let mut out = format!(
            "{} ({})\n{} recordings, {} labels, {:.2} MiB\n",
            self.path.display(),
            self.task,
            all.recordings,
            all.labels,
            all.audio_bytes as f64 / 1_048_576.0
        );
        if let Some(seconds) = all.duration_seconds {
            let rates = self
                .sample_rates
                .iter()
                .map(|(rate, count)| format!("{rate} Hz ({count})"))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(out, "{seconds:.2} seconds  {rates}");
        }
        out.push_str("\nSplit    Recordings    Labels    Backgrounds\n");
        for name in ["train", "val", "test"] {
            if let Some(split) = self.splits.get(name) {
                let _ = writeln!(
                    out,
                    "{name:<8} {:>10} {:>9} {:>14}",
                    split.recordings, split.labels, split.background_recordings
                );
            }
        }
        if !all.classes.is_empty() {
            out.push_str("\nID    Class                     Recordings    Labels\n");
            for class in all.classes.iter().take(50) {
                let _ = writeln!(
                    out,
                    "{:<5} {:<25} {:>10} {:>9}",
                    class.id, class.name, class.recordings, class.labels
                );
            }
            if all.classes.len() > 50 {
                let _ = writeln!(out, "Use --json for all {} classes.", all.classes.len());
            }
        }
        if !self.issues.is_empty() {
            let _ = writeln!(
                out,
                "\n{} split leaks, {} invalid recordings",
                self.split_leaks, self.invalid_audio
            );
            for issue in self.issues.iter().take(20) {
                let _ = writeln!(out, "  {}  {}", issue.path.display(), issue.message);
            }
            if self.issues.len() > 20 {
                out.push_str("Use --json for all issues.\n");
            }
        }
        out
    }
}

/// Resolve the same labels as [`Dataset::load`]. Report leakage so users can
/// identify all affected files. Verification additionally decodes the audio,
/// checks event bounds and computes a sample-rate histogram and total duration.
pub fn inspect(
    path: impl AsRef<Path>,
    verify_audio: bool,
    workers: usize,
) -> Result<DatasetReport> {
    ensure!(
        (1..=256).contains(&workers),
        "workers must be between 1 and 256"
    );
    let path = path.as_ref();
    let manifest::Index {
        dataset, overlaps, ..
    } = manifest::load(path)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let mut report = DatasetReport {
        path: path.to_owned(),
        task: dataset.task,
        totals: SplitReport::new(&dataset, verify_audio),
        splits: BTreeMap::new(),
        verified_audio: verify_audio,
        sample_rates: BTreeMap::new(),
        split_leaks: overlaps.len(),
        invalid_audio: 0,
        issues: overlaps,
    };
    for (name, records) in dataset.splits() {
        if records.is_empty() {
            continue;
        }
        let verify = |recording: &Recording| -> Result<_> {
            let bytes = fs::metadata(&recording.path)?.len();
            if !verify_audio {
                return Ok((bytes, None, 0.0));
            }
            let info = AudioSource::from(&recording.path).inspect()?;
            recording.check_bounds(
                info.source_samples,
                info.source_rate,
                dataset.audio.as_ref(),
            )?;
            Ok((bytes, Some(info.source_rate), info.duration()))
        };
        let results = pool.install(|| records.par_iter().map(verify).collect::<Vec<_>>());
        let mut split = SplitReport::new(&dataset, verify_audio);
        for (recording, result) in records.iter().zip(results) {
            let (bytes, rate, seconds) = result.unwrap_or_else(|error| {
                report.invalid_audio += 1;
                report.issues.push(Issue {
                    path: recording.path.clone(),
                    message: format!("{error:#}"),
                });
                (
                    fs::metadata(&recording.path).map_or(0, |m| m.len()),
                    None,
                    0.0,
                )
            });
            if let Some(rate) = rate {
                *report.sample_rates.entry(rate).or_default() += 1;
            }
            split.count(recording, bytes, seconds);
            report.totals.count(recording, bytes, seconds);
        }
        report.splits.insert(name.to_owned(), split);
    }
    Ok(report)
}
