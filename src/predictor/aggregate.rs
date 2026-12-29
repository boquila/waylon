use super::{Predictor, WindowOptions};
use crate::{AudioSource, ModelTask, Result};

impl Predictor {
    /// Return one probability per class in [`Self::class_names`] order.
    /// Classification averages windows by real duration. Tags use the highest
    /// probability in any window. Ranking, thresholds and class filters are ignored.
    pub fn predict_recording_scores<'a>(
        &self,
        source: impl Into<AudioSource<'a>>,
        options: WindowOptions,
    ) -> Result<Vec<f32>> {
        let mut recording = RecordingScores::new(self.task())?;
        self.visit_scores(source, options, |start, end, row| {
            recording.add(start, end, row, None);
            Ok(())
        })?;
        recording.finish()
    }
}

/// Choose the reduction once per recording. A padded tail has no weight.
#[derive(Clone)]
pub(crate) enum RecordingScores {
    Mean { sums: Vec<f64>, seconds: f64 },
    Peaks(Vec<f32>),
}

impl RecordingScores {
    pub(crate) fn new(task: ModelTask) -> Result<Self> {
        match task {
            ModelTask::Classify => Ok(Self::Mean {
                sums: Vec::new(),
                seconds: 0.,
            }),
            ModelTask::Tag => Ok(Self::Peaks(Vec::new())),
            _ => anyhow::bail!("recording scores require a classifier or tagger"),
        }
    }

    pub(crate) fn add(&mut self, start: f32, end: f32, row: &[f32], subset_ids: Option<&[usize]>) {
        // Tag validation may score only a few columns of a large vocabulary.
        let count = subset_ids.map_or(row.len(), <[usize]>::len);
        let score = |i: usize| row[subset_ids.map_or(i, |ids| ids[i])];
        match self {
            Self::Mean { sums, seconds } => {
                let weight = f64::from(end) - f64::from(start);
                *seconds += weight;
                sums.resize(count, 0.);
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum += f64::from(score(i)) * weight;
                }
            }
            Self::Peaks(peaks) => {
                peaks.resize(count, 0.);
                for (i, peak) in peaks.iter_mut().enumerate() {
                    *peak = peak.max(score(i));
                }
            }
        }
    }

    pub(crate) fn finish(self) -> Result<Vec<f32>> {
        match self {
            Self::Peaks(peaks) if !peaks.is_empty() => Ok(peaks),
            Self::Mean { sums, seconds } if seconds > 0. => {
                Ok(sums.into_iter().map(|sum| (sum / seconds) as f32).collect())
            }
            _ => anyhow::bail!("no audio available to score"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_tail_uses_only_real_duration() -> Result<()> {
        let mut mean = RecordingScores::new(ModelTask::Classify)?;
        mean.add(0.0, 1.0, &[1.0, 0.0], None);
        mean.add(1.0, 1.25, &[0.0, 1.0], None);
        assert_eq!(mean.finish()?, [0.8, 0.2]);
        Ok(())
    }

    #[test]
    fn tag_peaks_include_short_windows_and_keep_dataset_order() -> Result<()> {
        let mut tags = RecordingScores::new(ModelTask::Tag)?;
        let ids = [2, 0];
        tags.add(0.0, 1.0, &[0.1, 0.9, 0.7], Some(&ids));
        tags.add(1.0, 1.25, &[0.8, 0.4, 0.2], Some(&ids));
        assert_eq!(tags.finish()?, [0.7, 0.8]);
        Ok(())
    }
}
