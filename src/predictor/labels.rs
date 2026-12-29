use super::Predictor;
use crate::{Audio, Classification, ModelTask, Prediction, Result, WindowOptions};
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
            matches!(self.task(), ModelTask::Classify | ModelTask::Tag),
            "expected a classification or tagging model"
        );
        let options = WindowOptions {
            batch: recordings.len().max(1),
            ..Default::default()
        };
        Ok(self
            .inference_batch(recordings, options)?
            .into_iter()
            .map(|prediction| match prediction {
                Prediction::Classifications(labels) | Prediction::Tags(labels) => labels,
                _ => unreachable!("checked classification or tagging task"),
            })
            .collect())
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

    fn tagging_model(&self) -> Result<&Self> {
        ensure!(self.task() == ModelTask::Tag, "expected a tagging model");
        Ok(self)
    }
}
