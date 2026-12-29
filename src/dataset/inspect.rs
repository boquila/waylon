use super::{Dataset, Recording, manifest};
use crate::{AudioInfo, AudioSource, ModelTask, Result};
use anyhow::ensure;
use rayon::prelude::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};

/// Bound simultaneous audio decoders on large machines.
pub fn default_workers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
}

/// Controls the checks performed by [`inspect_with_options`].
#[derive(Clone, Copy, Debug)]
pub struct InspectOptions {
    /// Interpret a standalone CSV or TSV as this task. Defaults to inference from its columns.
    pub task: Option<ModelTask>,
    /// Decode each recording and validate annotations against its bounds.
    pub verify_audio: bool,
    /// Also find identical mono audio across splits. Implies audio verification.
    pub check_duplicates: bool,
    /// Parallel readers. Defaults to [`default_workers`].
    pub workers: usize,
}

impl Default for InspectOptions {
    fn default() -> Self {
        Self {
            task: None,
            verify_audio: false,
            check_duplicates: false,
            workers: default_workers(),
        }
    }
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
    /// Copies across splits, included in `split_leaks`. Omitted unless requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_audio: Option<usize>,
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
        if let Some(count) = self.duplicate_audio {
            let _ = writeln!(out, "Audio copies across splits  {count}");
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
                "\nSplit leaks  {}  Invalid recordings  {}",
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

/// Inspect a dataset or one split table. Standalone `val` and `test` CSVs and
/// TSVs keep their split. Other table names count as training data.
/// Verification decodes the audio and checks event bounds.
pub fn inspect(
    path: impl AsRef<Path>,
    verify_audio: bool,
    workers: usize,
) -> Result<DatasetReport> {
    inspect_with_options(
        path,
        InspectOptions {
            task: None,
            verify_audio,
            check_duplicates: false,
            workers,
        },
    )
}

// Hash native-rate samples in blocks, independently of codec packet boundaries.
fn fingerprint(source: AudioSource<'_>) -> Result<(AudioInfo, [u8; 32])> {
    let mut hash = Sha256::new();
    let mut bytes = [[0u8; 4]; 1024];
    let info = source.stream(None, |block, _| {
        for chunk in block.chunks(bytes.len()) {
            for (dst, sample) in bytes.iter_mut().zip(chunk) {
                // Positive and negative zeros are the same audio.
                *dst = if *sample == 0. {
                    [0; 4]
                } else {
                    sample.to_le_bytes()
                };
            }
            hash.update(bytes[..chunk.len()].as_flattened());
        }
        Ok(())
    })?;
    hash.update(info.source_rate.to_le_bytes());
    Ok((info, hash.finalize().into()))
}

/// Like [`inspect`], optionally comparing decoded audio across splits in the
/// same pass. File metadata and container differences do not affect a match.
pub fn inspect_with_options(
    path: impl AsRef<Path>,
    options: InspectOptions,
) -> Result<DatasetReport> {
    let workers = options.workers;
    let verify_audio = options.verify_audio || options.check_duplicates;
    ensure!(
        (1..=256).contains(&workers),
        "workers must be between 1 and 256"
    );
    let path = path.as_ref();
    let manifest::Index {
        dataset, overlaps, ..
    } = manifest::load_with_mode(path, manifest::Mode::Inspect(options.task))?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    // Physical duplicates (including hard links) are already reported by the
    // manifest. Only recheck file identities on datasets with known overlaps.
    let disjoint = overlaps.is_empty();
    let mut seen_files = HashSet::new();
    let mut seen_audio = HashMap::new();
    let mut report = DatasetReport {
        path: path.to_owned(),
        task: dataset.task,
        totals: SplitReport::new(&dataset, verify_audio),
        splits: BTreeMap::new(),
        verified_audio: verify_audio,
        sample_rates: BTreeMap::new(),
        split_leaks: overlaps.len(),
        duplicate_audio: options.check_duplicates.then_some(0),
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
                return Ok((bytes, None, 0.0, None));
            }
            let source = AudioSource::from(&recording.path);
            let (info, digest) = if options.check_duplicates {
                let (info, digest) = fingerprint(source)?;
                (info, Some(digest))
            } else {
                (source.inspect()?, None)
            };
            recording.check_bounds(
                info.source_samples,
                info.source_rate,
                dataset.audio.as_ref(),
            )?;
            Ok((bytes, Some(info.source_rate), info.duration(), digest))
        };
        let results = pool.install(|| records.par_iter().map(verify).collect::<Vec<_>>());
        let mut split = SplitReport::new(&dataset, verify_audio);
        for (recording, result) in records.iter().zip(results) {
            let (bytes, rate, seconds, digest) = result.unwrap_or_else(|error| {
                report.invalid_audio += 1;
                report.issues.push(Issue {
                    path: recording.path.clone(),
                    message: format!("{error:#}"),
                });
                (
                    fs::metadata(&recording.path).map_or(0, |m| m.len()),
                    None,
                    0.0,
                    None,
                )
            });
            if let Some(rate) = rate {
                *report.sample_rates.entry(rate).or_default() += 1;
            }
            if let (Some(digest), Some(count)) = (digest, &mut report.duplicate_audio)
                && (disjoint || seen_files.insert(super::recording_id(&recording.path)?))
            {
                let (first_split, first_path) =
                    *seen_audio.entry(digest).or_insert((name, &recording.path));
                if first_split != name {
                    *count += 1;
                    report.split_leaks += 1;
                    report.issues.push(Issue {
                        path: recording.path.clone(),
                        message: format!(
                            "{name} audio matches {first_split} recording {}",
                            first_path.display()
                        ),
                    });
                }
            }
            split.count(recording, bytes, seconds);
            report.totals.count(recording, bytes, seconds);
        }
        report.splits.insert(name.to_owned(), split);
    }
    Ok(report)
}
