use super::{BatchPredictions, Predictor, ReadMode, RecordingScores, finish_batch};
use crate::{
    Audio, AudioSource, Classification, ModelTask, Prediction, Result, WindowOptions, postprocess,
};
use anyhow::{Context, ensure};
use std::path::Path;

impl Predictor {
    /// Return up to five classes or all tags meeting the confidence threshold per window.
    pub fn predict_classification(&self, audio: &Audio) -> Result<Vec<Classification>> {
        self.predict_classification_batch(std::slice::from_ref(audio))?
            .pop()
            .context("missing prediction for recording")
    }

    /// Return ranked classes or tags per recording, in input order. The window
    /// batch size equals the recording count. Use [`Self::inference_batch`]
    /// to choose a different batch size or stride.
    pub fn predict_classification_batch(
        &self,
        recordings: &[Audio],
    ) -> Result<Vec<Vec<Classification>>> {
        ensure!(
            self.task().is_clip_classifier(),
            "expected a classification or tagging model"
        );
        self.typed_batch(recordings, |prediction| match prediction {
            Prediction::Classifications(labels) | Prediction::Tags(labels) => labels,
            _ => unreachable!("checked classification or tagging task"),
        })
    }

    /// Decode a file and return the original mono audio alongside its classes or tags.
    pub fn predict_classification_path(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(Audio, Vec<Classification>)> {
        let audio = Audio::from_file(path)?;
        let labels = self.predict_classification(&audio)?;
        Ok((audio, labels))
    }

    /// Return independent tags meeting the confidence threshold for each window.
    pub fn predict_tagging(&self, audio: &Audio) -> Result<Vec<Classification>> {
        self.tagging_model()?.predict_classification(audio)
    }

    /// Return one tag list per recording, in input order.
    pub fn predict_tagging_batch(&self, recordings: &[Audio]) -> Result<Vec<Vec<Classification>>> {
        self.tagging_model()?
            .predict_classification_batch(recordings)
    }

    /// Decode a file and return the original mono audio alongside its tags.
    pub fn predict_tagging_path(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(Audio, Vec<Classification>)> {
        self.tagging_model()?.predict_classification_path(path)
    }

    pub(super) fn infer_labels<'a, 'p>(
        &'p self,
        sources: impl ExactSizeIterator<Item = AudioSource<'a>>,
        options: WindowOptions,
        read_mode: ReadMode<'_, 'p>,
    ) -> Result<BatchPredictions> {
        let wrap = if self.task() == ModelTask::Tag {
            Prediction::Tags
        } else {
            Prediction::Classifications
        };
        if options.aggregate {
            let mut pooled = vec![RecordingScores::new(self.task())?; sources.len()];
            let info = self.visit_score_sources(
                &self.report,
                sources,
                options,
                read_mode,
                |id, start, end, row| {
                    pooled[id].add(start, end, row, None);
                    Ok(())
                },
            )?;
            finish_batch(info, pooled, |scores, info| {
                let mut labels = Vec::new();
                self.rank(
                    &mut labels,
                    &scores.finish()?,
                    options,
                    0.,
                    info.duration() as f32,
                );
                Ok(wrap(labels))
            })
        } else {
            let mut labels = vec![Vec::new(); sources.len()];
            let info = self.visit_score_sources(
                &self.report,
                sources,
                options,
                read_mode,
                |id, start, end, row| {
                    self.rank(&mut labels[id], row, options, start, end);
                    Ok(())
                },
            )?;
            finish_batch(info, labels, |labels, _| Ok(wrap(labels)))
        }
    }

    fn rank(
        &self,
        out: &mut Vec<Classification>,
        row: &[f32],
        options: WindowOptions,
        start: f32,
        end: f32,
    ) {
        let tagging = self.task() == ModelTask::Tag;
        let limit = options
            .top_k
            .unwrap_or(if tagging { usize::MAX } else { 5 });
        let threshold =
            options
                .confidence
                .unwrap_or(if tagging { self.options.confidence } else { 0. });
        for column in postprocess::ranked(row, limit, threshold, self.report.mask()) {
            let class_id = self.report.ids().map_or(column, |ids| ids[column]);
            out.push(Classification {
                class_id,
                class_name: self.class_names()[class_id].clone(),
                confidence: row[column],
                start_time: start,
                end_time: end,
            });
        }
    }

    fn tagging_model(&self) -> Result<&Self> {
        ensure!(self.task() == ModelTask::Tag, "expected a tagging model");
        Ok(self)
    }
}
