use super::{Predictor, WindowOptions};
use crate::{AudioSource, ModelTask, Result};
use anyhow::ensure;

impl Predictor {
    /// Return one probability per class in [`Self::class_names`] order.
    /// Classification averages windows by real duration. Tags use the highest
    /// probability in any window. Ranking, thresholds and class filters are ignored.
    pub fn predict_recording_scores<'a>(
        &self,
        source: impl Into<AudioSource<'a>>,
        options: WindowOptions,
    ) -> Result<Vec<f32>> {
        ensure!(
            matches!(self.task(), ModelTask::Classify | ModelTask::Tag),
            "recording scores require a classifier or tagger"
        );
        let mut recording = RecordingScores::default();
        self.visit_scores(source, options, |start, end, row| {
            recording.add(self.task(), start, end, row, None);
            Ok(())
        })?;
        recording.finish()
    }
}

/// One accumulator per source. Only the active task's vector is allocated.
#[derive(Clone, Default)]
pub(crate) struct RecordingScores {
    weighted: Vec<f64>,
    seconds: f64,
    maxima: Vec<f32>,
}

impl RecordingScores {
    pub(crate) fn add(
        &mut self,
        task: ModelTask,
        start: f32,
        end: f32,
        row: &[f32],
        subset_ids: Option<&[usize]>,
    ) {
        // Tag validation may score only a few columns of a large vocabulary.
        let count = subset_ids.map_or(row.len(), <[usize]>::len);
        let score = |i: usize| row[subset_ids.map_or(i, |ids| ids[i])];
        match task {
            ModelTask::Classify => {
                // Padding in the final window contributes no weight.
                let weight = f64::from(end) - f64::from(start);
                self.seconds += weight;
                self.weighted.resize(count, 0.0);
                for (i, sum) in self.weighted.iter_mut().enumerate() {
                    *sum += f64::from(score(i)) * weight;
                }
            }
            ModelTask::Tag => {
                self.maxima.resize(count, 0.0);
                for (i, peak) in self.maxima.iter_mut().enumerate() {
                    *peak = peak.max(score(i));
                }
            }
            _ => unreachable!("only classification and tagging support aggregation"),
        }
    }

    pub(crate) fn finish(self) -> Result<Vec<f32>> {
        if !self.maxima.is_empty() {
            return Ok(self.maxima);
        }
        ensure!(self.seconds > 0.0, "no audio available to score");
        Ok(self
            .weighted
            .into_iter()
            .map(|sum| (sum / self.seconds) as f32)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_tail_uses_only_real_duration() -> Result<()> {
        let mut mean = RecordingScores::default();
        mean.add(ModelTask::Classify, 0.0, 1.0, &[1.0, 0.0], None);
        mean.add(ModelTask::Classify, 1.0, 1.25, &[0.0, 1.0], None);
        assert_eq!(mean.finish()?, [0.8, 0.2]);
        Ok(())
    }

    #[test]
    fn tag_peaks_include_short_windows_and_keep_dataset_order() -> Result<()> {
        let mut tags = RecordingScores::default();
        let ids = [2, 0];
        tags.add(ModelTask::Tag, 0.0, 1.0, &[0.1, 0.9, 0.7], Some(&ids));
        tags.add(ModelTask::Tag, 1.0, 1.25, &[0.8, 0.4, 0.2], Some(&ids));
        assert_eq!(tags.finish()?, [0.7, 0.8]);
        Ok(())
    }
}
