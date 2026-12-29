//! Audio datasets shared by training, validation and the offline `waylon data` commands.
//!
//! Times are seconds in the original recording. Detection adds bounds in Hz.

mod demo;
mod inspect;
mod manifest;
mod resample;
mod split;
mod transform;

pub use demo::demo;
pub use inspect::{
    ClassCount, DatasetReport, InspectOptions, Issue, SplitReport, default_workers, inspect,
    inspect_with_options,
};
pub(crate) use manifest::table_paths;
pub use resample::{ResampleReport, resample};
pub use split::{PartitionReport, SplitOptions, split};
pub use transform::{ConvertOptions, TransformReport, convert, convert_with_options};

use crate::{
    ModelTask, Result,
    audio::{Audio, AudioInfo},
    features::AudioConfig,
};
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Whether a path has a CSV or TSV recording table extension.
pub fn is_recording_table(path: impl AsRef<Path>) -> bool {
    manifest::delimiter(path.as_ref()).is_some()
}

/// Compare physical recordings across split and background checks. Keeping
/// only the file ID avoids holding an open descriptor for each recording.
pub(crate) fn recording_id(path: &Path) -> Result<impl Ord + std::hash::Hash + use<>> {
    let context = || format!("identifying recording {}", path.display());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let info = path.metadata().with_context(context)?;
        Ok((info.dev(), info.ino()))
    }
    #[cfg(windows)]
    {
        let file = std::fs::File::open(path).with_context(context)?;
        let info = winapi_util::file::information(&file).with_context(context)?;
        Ok((info.volume_serial_number(), info.file_index()))
    }
    #[cfg(not(any(unix, windows)))]
    {
        path.canonicalize().with_context(context)
    }
}

/// One time-only annotation in source seconds, including the start and excluding the end.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    pub class_id: usize,
    pub start_time: f32,
    pub end_time: f32,
}

impl Interval {
    pub fn validate(&self) -> Result<()> {
        check_times(self.start_time, self.end_time)
    }

    fn sort_unique(intervals: &mut Vec<Self>) {
        intervals.sort_by(|a, b| {
            a.start_time
                .total_cmp(&b.start_time)
                .then_with(|| a.end_time.total_cmp(&b.end_time))
                .then_with(|| a.class_id.cmp(&b.class_id))
        });
        intervals.dedup();
    }
}

impl From<Event> for Interval {
    fn from(event: Event) -> Self {
        Self {
            class_id: event.class_id,
            start_time: event.start_time,
            end_time: event.end_time,
        }
    }
}

fn check_times(start: f32, end: f32) -> Result<()> {
    ensure!(
        0.0 <= start && start < end && end.is_finite(),
        "expected finite coordinates with 0 <= start_time < end_time"
    );
    Ok(())
}

/// One annotated time-frequency rectangle, with zero-based class ID.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub class_id: usize,
    /// Inclusive start in seconds.
    pub start_time: f32,
    /// Exclusive end in seconds.
    pub end_time: f32,
    /// Lower edge in Hz.
    pub low_freq: f32,
    /// Upper edge in Hz.
    pub high_freq: f32,
}

impl Event {
    /// Validate finite, nonnegative coordinates and strictly positive area.
    pub fn validate(&self) -> Result<()> {
        check_coordinates([
            self.start_time,
            self.end_time,
            self.low_freq,
            self.high_freq,
        ])
    }

    fn sort_unique(events: &mut Vec<Self>) {
        events.sort_by(|a, b| {
            a.start_time
                .total_cmp(&b.start_time)
                .then_with(|| a.end_time.total_cmp(&b.end_time))
                .then_with(|| a.low_freq.total_cmp(&b.low_freq))
                .then_with(|| a.high_freq.total_cmp(&b.high_freq))
                .then_with(|| a.class_id.cmp(&b.class_id))
        });
        events.dedup();
    }
}

fn check_coordinates([start, end, low, high]: [f32; 4]) -> Result<()> {
    check_times(start, end)?;
    ensure!(
        0.0 <= low && low < high && high.is_finite(),
        "expected finite coordinates with 0 <= low_freq < high_freq"
    );
    Ok(())
}

/// A source file and all its labels. Empty labels are valid for negative
/// examples in tagging, segmentation and detection, and for unlabeled pretraining.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recording {
    /// Canonical path. Repeated CSV rows for this file form one recording.
    pub path: PathBuf,
    /// Sorted, distinct class IDs, including the classes of all events.
    pub labels: Vec<usize>,
    pub events: Vec<Event>,
    /// Time-only annotations for segmentation. Different classes can overlap.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intervals: Vec<Interval>,
}

impl Recording {
    /// Ordered occurrences for crops and label counts. The dataset has
    /// either time-only intervals or time-frequency boxes.
    pub(crate) fn occurrences(&self) -> impl Iterator<Item = Interval> + '_ {
        self.intervals
            .iter()
            .copied()
            .chain(self.events.iter().copied().map(Interval::from))
    }

    /// Check bounds against the decoded source **before** resampling, and
    /// against the model's passband. No annotations are silently truncated.
    pub fn validate_audio(&self, audio: &Audio, config: &AudioConfig) -> Result<()> {
        self.check_bounds(audio.samples.len(), audio.sample_rate, Some(config))
    }

    /// Validate annotations against the original sample rate and duration
    /// returned by a complete streaming decode, even after resampling.
    pub fn validate_info(&self, info: AudioInfo, config: &AudioConfig) -> Result<()> {
        self.check_bounds(info.source_samples, info.source_rate, Some(config))
    }

    fn check_bounds(&self, samples: usize, rate: u32, config: Option<&AudioConfig>) -> Result<()> {
        ensure!(
            samples > 0 && rate > 0,
            "missing source audio for {}",
            self.path.display()
        );
        let duration = (samples as f64 / f64::from(rate)) as f32;
        let nyquist = rate as f32 * 0.5;
        let check_end = |end: f32| -> Result<()> {
            ensure!(
                end <= duration,
                "{} has an event ending at {end} s beyond the recording duration of {duration} s",
                self.path.display()
            );
            Ok(())
        };
        for interval in &self.intervals {
            interval.validate()?;
            check_end(interval.end_time)?;
        }
        for event in &self.events {
            event.validate()?;
            check_end(event.end_time)?;
            ensure!(
                event.high_freq <= nyquist,
                "{} has an event up to {} Hz above the recording's Nyquist frequency of {nyquist} Hz",
                self.path.display(),
                event.high_freq
            );
            if let Some(config) = config {
                ensure!(
                    event.low_freq >= config.f_min && event.high_freq <= config.max_hz(),
                    "{} has an event at {}..{} Hz outside the configured band of {}..{} Hz",
                    self.path.display(),
                    event.low_freq,
                    event.high_freq,
                    config.f_min,
                    config.max_hz()
                );
            }
        }
        Ok(())
    }
}

/// An indexed dataset. Audio is decoded on demand.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dataset {
    pub task: ModelTask,
    pub class_names: Vec<String>,
    /// Present only when the manifest explicitly requests a frontend.
    pub audio: Option<AudioConfig>,
    pub train: Vec<Recording>,
    pub val: Vec<Recording>,
    pub test: Vec<Recording>,
}

impl Dataset {
    /// Resolve a manifest, training CSV or TSV, class folders or unlabeled audio.
    /// Reject files or recording groups shared by different splits.
    ///
    /// Table columns and distinct labels per recording determine the task.
    /// Use a YAML manifest to specify the task or class order explicitly.
    /// Use [`inspect`] with `verify_audio = true` to also decode every file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Ok(manifest::load(path.as_ref())?.disjoint()?.dataset)
    }

    /// Load a dataset for evaluation. A manifest may omit `train`. A standalone
    /// `val` or `test` class folder, CSV or TSV uses the supplied model task.
    /// Files and groups must still be disjoint across the supplied splits.
    pub fn for_validation(path: impl AsRef<Path>, task: ModelTask) -> Result<Self> {
        Ok(
            manifest::load_with_mode(path.as_ref(), manifest::Mode::Validate(task))?
                .disjoint()?
                .dataset,
        )
    }

    /// Load data as the trainer does. For pretraining, treat nested folders
    /// as unlabeled collections. Explicit manifests keep their declared task.
    #[cfg(feature = "training")]
    pub fn for_training(path: impl AsRef<Path>, pretrain: bool) -> Result<Self> {
        let path = path.as_ref();
        let mode = manifest::Mode::Train { pretrain };
        let dataset = manifest::load_with_mode(path, mode)?.disjoint()?.dataset;
        // Implicit inputs must not silently switch a supervised run to pretraining.
        if !pretrain && dataset.task == ModelTask::Embeddings {
            let path = path.canonicalize()?;
            if path.is_file() {
                ensure!(
                    manifest::delimiter(&path).is_none(),
                    "unlabeled table. Add a label column or use pretrain"
                );
            } else {
                ensure!(
                    manifest::directory_manifest(&path).is_some(),
                    "found audio outside class folders. Move it into a class folder or use pretrain for unlabeled audio"
                );
            }
        }
        Ok(dataset)
    }

    /// Split order is always train, val, test. Empty splits are included.
    pub fn splits(&self) -> [(&'static str, &[Recording]); 3] {
        [
            ("train", &self.train),
            ("val", &self.val),
            ("test", &self.test),
        ]
    }
}
