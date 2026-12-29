//! Pick a real, busy training tile for dry runs, AutoBatch and timed probes.
//! Ranking uses only annotations, before opening any audio files.

use super::Recording;
use crate::AudioConfig;
use std::{cmp::Reverse, ops::Range};

pub(super) struct Probe {
    pub recording: usize,
    busy: usize,
    count: usize,
    last: usize,
}

impl Probe {
    fn new(recording: usize, record: &Recording, cfg: &AudioConfig) -> Self {
        let rate = f64::from(cfg.sample_rate);
        let size = cfg.window_samples();
        let stride = cfg.stride_samples();
        let mut centers = Vec::with_capacity(record.events.len() + record.intervals.len());
        let mut length = 0;
        for event in record.occurrences() {
            let mid = (f64::from(event.start_time) + f64::from(event.end_time)) * 0.5;
            centers.push((mid * rate) as usize);
            // The last label is a lower bound on recording length. Allow for
            // f32 time rounding at an exact stride boundary.
            length = length.max((f64::from(event.end_time.next_down()) * rate).ceil() as usize);
        }
        let last = length.saturating_sub(size).div_ceil(stride);
        let mut probe = Self {
            recording,
            busy: 0,
            count: 0,
            last,
        };
        centers.sort_unstable();
        // Sweep aligned windows containing each event center. Favor the
        // middle of a tied interval to leave room for time shifts.
        let mut left = 0;
        for (right, &center) in centers.iter().enumerate() {
            let earliest = center
                .saturating_add(1)
                .saturating_sub(size)
                .div_ceil(stride)
                .min(last);
            while centers[left] < earliest.saturating_mul(stride) {
                left += 1;
            }
            let count = right + 1 - left;
            if count > probe.count {
                let latest = (centers[left] / stride).min(last);
                probe.busy = earliest + (latest - earliest) / 2;
                probe.count = count;
            }
        }
        probe
    }

    pub fn samples(&self, cfg: &AudioConfig, windows: usize) -> Range<usize> {
        // Back up near the tail so a full batch still fits if one is available.
        let ahead = windows - 1;
        let first = self
            .busy
            .saturating_sub(windows / 2)
            .min(self.last.saturating_sub(ahead));
        let start = first * cfg.stride_samples();
        let len = ahead
            .saturating_mul(cfg.stride_samples())
            .saturating_add(cfg.window_samples());
        start..start.saturating_add(len)
    }
}

pub(super) fn rank(records: &[Recording], cfg: &AudioConfig) -> Vec<Probe> {
    let mut probes: Vec<_> = records
        .iter()
        .enumerate()
        .map(|(i, rec)| Probe::new(i, rec, cfg))
        .collect();
    probes.sort_by_key(|probe| Reverse(probe.count));
    probes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Audio, ModelId, ModelSpec, ModelTask, Result,
        augmentation::AugmentConfig,
        dataset::Event,
        training::{
            TrainOptions,
            data::{Loader, Storage},
        },
    };
    use std::path::PathBuf;

    fn setup() -> (ModelSpec, TrainOptions) {
        let mut spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Detect, vec!["a".into()]);
        spec.audio.sample_rate = 8000;
        spec.audio.stride = 0.5;
        let options = TrainOptions {
            augment: AugmentConfig::disabled(),
            workers: 1,
            cache_mb: 1,
            ..Default::default()
        };
        (spec, options)
    }

    fn recording(path: PathBuf, starts: &[f32]) -> Recording {
        let events = starts
            .iter()
            .map(|&start_time| Event {
                class_id: 0,
                start_time,
                end_time: start_time + 0.1,
                low_freq: 300.,
                high_freq: 1000.,
            })
            .collect();
        Recording {
            path,
            labels: if starts.is_empty() { vec![] } else { vec![0] },
            intervals: Vec::new(),
            events,
        }
    }

    #[test]
    fn selected_tail_matches_the_full_epoch_and_skips_unneeded_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (spec, options) = setup();
        let early = recording(dir.path().join("early.wav"), &[0.1]);
        let late = recording(dir.path().join("late.wav"), &[0.5, 17.6, 17.8, 18.0]);
        let pcm = (0..145_000).map(|i| (i as f32 * 0.023).sin()).collect();
        Audio::new(pcm, 8000)?.write_wav(&late.path)?;
        let records = [early, late];
        // The probe can select the busy, padded last tile before early.wav exists.
        let probe = Loader::with_limit(&records, &spec, &options, 1)?;
        let sample = probe.example(0, 1)?;
        assert_eq!(sample.events.len(), 3);
        assert_eq!(probe.spans, [(1, 140_000)]);
        assert!(matches!(&probe.storage[0], Storage::Memory(pcm) if pcm.len() == 5000));
        Audio::new(vec![0.; 8000], 8000)?.write_wav(&records[0].path)?;
        let full = Loader::new(&records, &spec, &options)?;
        assert_eq!(full.len(), 37);
        assert!(full.spans.is_empty());
        assert_eq!(full.example(0, 1)?.events.len(), 1);
        let tail = full.example(full.len() - 1, 1)?;
        assert_eq!(sample.features, tail.features);
        assert_eq!(sample.events, tail.events);
        let batch = Loader::with_limit(&records, &spec, &options, 4)?;
        assert_eq!(batch.len(), 4);
        assert_eq!(batch.example(3, 1)?.events, tail.events);
        Ok(())
    }

    #[test]
    fn all_negative_probe_keeps_only_the_requested_span() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (spec, mut options) = setup();
        let records = [recording(dir.path().join("silence.wav"), &[])];
        Audio::new(vec![0.; 320_000], 8000)?.write_wav(&records[0].path)?;
        let probe = Loader::with_limit(&records, &spec, &options, 3)?;
        assert_eq!(probe.len(), 3);
        assert!(probe.example(2, 1)?.events.is_empty());
        assert!(matches!(&probe.storage[0], Storage::Memory(pcm) if pcm.len() == 16_000));
        options.cache_mb = 0;
        let probe = Loader::with_limit(&records, &spec, &options, 3)?;
        let Storage::Disk(path, _) = &probe.storage[0] else {
            panic!("expected disk cache")
        };
        assert_eq!(std::fs::metadata(path)?.len(), 16_000 * 4);
        assert!(probe.example(0, 1)?.events.is_empty());
        Ok(())
    }
}
