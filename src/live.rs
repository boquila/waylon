use crate::{AudioSource, Prediction, Predictor, Result, WindowOptions};
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};

/// One live window. All timestamps, including those inside the prediction,
/// are relative to the beginning of the stream. Padding is excluded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowPrediction {
    pub start_sample: usize,
    pub valid_samples: usize,
    pub start_time: f32,
    pub end_time: f32,
    pub prediction: Prediction,
}

/// A rolling buffer of mono PCM for a borrowed predictor.
pub struct LiveStream<'a> {
    model: &'a Predictor,
    floor: Option<crate::features::RollingFloor<'a>>,
    options: WindowOptions,
    window: usize,
    stride: usize,
    start: usize,
    pending: Vec<f32>,
}

impl Predictor {
    /// Start a stream at the model's sample rate. Pass arbitrary PCM blocks to
    /// [`LiveStream::push`], then call [`LiveStream::finish`] once.
    ///
    /// Detection suppression, detection limits, segment smoothing and embedding
    /// means apply per window. Overlaps can repeat events. A rolling floor, if enabled,
    /// uses the stream's preceding audio across calls.
    pub fn stream(&self, options: WindowOptions) -> Result<LiveStream<'_>> {
        ensure!(!options.aggregate, "live streams emit individual windows");
        ensure!(
            !options.trim_overlap,
            "--trim-overlap requires a complete recording"
        );
        Ok(LiveStream {
            model: self,
            options,
            window: self.audio_config().window_samples(),
            stride: self.window_stride(options)?,
            floor: options
                .rolling_floor
                .then(|| self.frontend.rolling_floor())
                .transpose()?,
            start: 0,
            pending: Vec::new(),
        })
    }
}

impl LiveStream<'_> {
    /// Immediately score all complete windows in order, batching within this
    /// call. Empty blocks are fine. Only the unfinished window is retained.
    /// Inference is synchronous, so call from a worker outside the audio callback.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<WindowPrediction>> {
        ensure!(
            samples.iter().all(|x| x.is_finite()),
            "audio contains a non-finite sample"
        );
        let prior = self.pending.len();
        let total = prior
            .checked_add(samples.len())
            .context("stream too long")?;
        self.start.checked_add(total).context("stream too long")?;
        if total < self.window {
            self.pending.extend_from_slice(samples);
            return Ok(Vec::new());
        }

        // Copy only the prefix needed for windows crossing the block boundary.
        // Every later window can borrow the caller's samples directly.
        if prior > 0 {
            self.pending
                .extend_from_slice(&samples[..samples.len().min(self.window - 1)]);
        }
        let count = 1 + (total - self.window) / self.stride;
        let rate = self.model.audio_config().sample_rate;
        let sources = (0..count).map(|i| {
            let at = i * self.stride;
            let block = if at < prior {
                &self.pending[at..]
            } else {
                &samples[at - prior..]
            };
            AudioSource::mono(&block[..self.window], rate)
        });
        let predictions =
            self.model
                .stream_batch(sources, self.options, self.floor.as_mut(), self.start);
        self.pending.truncate(prior);
        let rows = predictions?
            .into_iter()
            .enumerate()
            .map(|(i, prediction)| {
                self.stamp(prediction, self.start + i * self.stride, self.window)
            })
            .collect();

        let used = count * self.stride;
        self.pending.drain(..used.min(prior));
        self.pending
            .extend_from_slice(&samples[used.saturating_sub(prior)..]);
        self.start += used;
        Ok(rows)
    }

    /// Score a padded tail only if it includes previously uncovered samples.
    pub fn finish(mut self) -> Result<Option<WindowPrediction>> {
        let overlap = if self.start == 0 {
            0
        } else {
            self.window - self.stride
        };
        if self.pending.len() <= overlap {
            return Ok(None);
        }
        let source = AudioSource::mono(&self.pending, self.model.audio_config().sample_rate);
        let prediction = self
            .model
            .stream_batch(
                [source].into_iter(),
                self.options,
                self.floor.as_mut(),
                self.start,
            )?
            .pop()
            .context("missing prediction for final window")?;
        Ok(Some(self.stamp(prediction, self.start, self.pending.len())))
    }

    fn stamp(
        &self,
        mut prediction: Prediction,
        start_sample: usize,
        valid_samples: usize,
    ) -> WindowPrediction {
        let rate = self.model.audio_config().sample_rate as f32;
        let start_time = start_sample as f32 / rate;
        let end_time = (start_sample + valid_samples) as f32 / rate;
        match &mut prediction {
            Prediction::Classifications(rows) | Prediction::Tags(rows) => {
                for row in rows {
                    row.start_time = start_time;
                    row.end_time = end_time;
                }
            }
            Prediction::Embeddings(e) => {
                e.windows[0].start_time = start_time;
                e.windows[0].end_time = end_time;
            }
            Prediction::Segments(rows) => {
                rows.retain_mut(|event| {
                    event.start_time += start_time;
                    event.end_time = (event.end_time + start_time).min(end_time);
                    event.start_time < event.end_time
                });
            }
            Prediction::Detections(rows) => {
                rows.retain_mut(|event| {
                    event.start_time += start_time;
                    event.end_time = (event.end_time + start_time).min(end_time);
                    event.start_time < event.end_time
                });
            }
        }
        WindowPrediction {
            start_sample,
            valid_samples,
            start_time,
            end_time,
            prediction,
        }
    }
}
