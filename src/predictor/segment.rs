//! Stitch overlapping frame predictions before applying class thresholds.
//! At most one window needs to wait for the following window's start time.

use super::{Predictor, ReadMode, Span, data_values, median::Median};
use crate::{Audio, AudioInfo, AudioSource, ModelTask, Prediction, Result, Segment, WindowOptions};
use anyhow::{Context, ensure};
use burn::tensor::TensorData;
use std::path::Path;

pub(crate) fn validate_hysteresis(task: ModelTask, ratio: f32) -> Result<()> {
    ensure!(
        task == ModelTask::Segment || ratio == 1.,
        "--hysteresis requires time segmentation"
    );
    ensure!(
        ratio > 0. && ratio <= 1.,
        "--hysteresis must be greater than 0 and at most 1"
    );
    Ok(())
}

#[derive(Clone, Copy)]
struct Run {
    start: f32,
    event: Option<usize>,
}

/// A contiguous run at the lower threshold becomes an event only when its
/// peak reaches the higher threshold. Keep just its onset until then.
/// See [Cances et al., section 2](https://arxiv.org/abs/1906.06909).
pub(crate) struct Segments {
    active: Vec<Option<Run>>,
    events: Vec<Segment>,
    high: f32,
    low: f32,
    end: f32,
}

impl Segments {
    pub fn new(threshold: f32, ratio: f32) -> Self {
        Self {
            active: Vec::new(),
            events: Vec::new(),
            high: threshold,
            low: threshold * ratio,
            end: 0.,
        }
    }

    pub fn push(
        &mut self,
        names: &[String],
        selected: Option<&[bool]>,
        start: f32,
        end: f32,
        scores: &[f32],
    ) {
        self.active.resize(names.len(), None);
        if self.end != start {
            self.active.fill(None);
        }
        self.end = end;
        for (id, (&confidence, current)) in scores.iter().zip(&mut self.active).enumerate() {
            if confidence < self.low || selected.is_some_and(|mask| !mask[id]) {
                *current = None;
                continue;
            }
            let run = current.get_or_insert(Run { start, event: None });
            if let Some(i) = run.event {
                self.events[i].end_time = end;
                self.events[i].confidence = self.events[i].confidence.max(confidence);
            } else if confidence >= self.high {
                run.event = Some(self.events.len());
                self.events.push(Segment {
                    class_id: id,
                    class_name: names[id].clone(),
                    confidence,
                    start_time: run.start,
                    end_time: end,
                });
            }
        }
    }

    pub fn finish(mut self) -> Vec<Segment> {
        if self.low < self.high {
            // Different classes can reach the high threshold out of onset order.
            self.events.sort_unstable_by(|a, b| {
                a.start_time
                    .total_cmp(&b.start_time)
                    .then(a.class_id.cmp(&b.class_id))
            });
        }
        self.events
    }
}

pub(crate) type ScoreVisitor<'a> = dyn FnMut(usize, f32, f32, &[f32]) -> Result<()> + 'a;

/// Common output path for the full model and a replayed frozen encoder.
pub(super) struct ScoreStream<'a, 'b> {
    predictor: &'a Predictor,
    overlap: bool,
    window_samples: f64,
    sample_rate: f64,
    classes: usize,
    visit: &'a mut ScoreVisitor<'b>,
    median: Option<Median>,
    previous: Option<Span>,
    scores: Vec<f32>,
    left: f32,
}

impl<'a, 'b> ScoreStream<'a, 'b> {
    pub(super) fn new(
        predictor: &'a Predictor,
        options: WindowOptions,
        visit: &'a mut ScoreVisitor<'b>,
    ) -> Result<Self> {
        if predictor.task() == ModelTask::Segment {
            ensure!(
                options.top_k.is_none() && options.max_detections.is_none() && !options.aggregate,
                "time segmentation uses a confidence cutoff without ranking"
            );
        } else {
            ensure!(
                matches!(predictor.task(), ModelTask::Classify | ModelTask::Tag),
                "model has no classification head"
            );
        }
        let cfg = predictor.audio_config();
        Ok(Self {
            predictor,
            overlap: predictor.window_stride(options)? < cfg.window_samples(),
            window_samples: cfg.window_samples() as f64,
            sample_rate: f64::from(cfg.sample_rate),
            classes: predictor.class_names().len(),
            visit,
            median: (options.median_frames > 1)
                .then(|| Median::new(options.median_frames, predictor.class_names().len())),
            previous: None,
            scores: Vec::new(),
            left: 0.,
        })
    }

    #[cfg(feature = "training")]
    pub(super) fn frozen(
        &mut self,
        spans: &[Span],
        features: burn::tensor::Tensor<4>,
    ) -> Result<()> {
        let output = self.predictor.net.forward_frozen(features);
        self.batch(
            spans,
            super::activated_data(super::activate(output, self.predictor.task()))?,
        )
    }

    pub(super) fn batch(&mut self, spans: &[Span], output: TensorData) -> Result<()> {
        if self.predictor.task() == ModelTask::Segment {
            let frames = output.shape()[1];
            let scores = data_values(output)?;
            for (&span, row) in spans.iter().zip(scores.chunks_exact(frames * self.classes)) {
                self.push(span, row)?;
            }
        } else {
            let scores = data_values(output)?;
            for (span, row) in spans.iter().zip(scores.chunks_exact(self.classes)) {
                (self.visit)(span.recording, span.start, span.end, row)?;
            }
        }
        Ok(())
    }

    fn push(&mut self, span: Span, scores: &[f32]) -> Result<()> {
        let mut left = span.start;
        if let Some(prev) = self.previous.take() {
            let right = if prev.recording == span.recording {
                // Derive both cuts and frame edges from absolute samples.
                // Adding rounded timestamps can create a spurious short
                // frame where the split coincides with a frame edge.
                let split =
                    (prev.start_sample as f64 + self.window_samples + span.start_sample as f64)
                        / (2. * self.sample_rate);
                left = (split as f32).min(prev.end);
                left
            } else {
                prev.end
            };
            let previous = std::mem::take(&mut self.scores);
            self.emit(prev, self.left, right, &previous)?;
            self.scores = previous;
        }
        if self.overlap {
            self.previous = Some(span);
            self.scores.clear();
            self.scores.extend_from_slice(scores);
            self.left = left;
            Ok(())
        } else {
            self.emit(span, left, span.end, scores)
        }
    }

    fn emit(&mut self, span: Span, mut left: f32, right: f32, scores: &[f32]) -> Result<()> {
        let frames = scores.len() / self.classes;
        for (i, row) in scores.chunks_exact(self.classes).enumerate() {
            if left >= right {
                break;
            }
            let end = if i + 1 == frames {
                right
            } else {
                let sample =
                    span.start_sample as f64 + self.window_samples * (i + 1) as f64 / frames as f64;
                ((sample / self.sample_rate) as f32).min(right)
            };
            if end > left {
                if let Some(filter) = &mut self.median {
                    filter.push(span.recording, left, end, row, self.visit)?;
                } else {
                    (self.visit)(span.recording, left, end, row)?;
                }
                left = end;
            }
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<()> {
        if let Some(prev) = self.previous.take() {
            let previous = std::mem::take(&mut self.scores);
            self.emit(prev, self.left, prev.end, &previous)?;
        }
        if let Some(filter) = &mut self.median {
            filter.finish(self.visit)?;
        }
        Ok(())
    }
}

impl Predictor {
    /// Return contiguous time segments in seconds from the start of the recording.
    pub fn predict_segmentation(&self, audio: &Audio) -> Result<Vec<Segment>> {
        self.predict_segmentation_batch(std::slice::from_ref(audio))?
            .pop()
            .context("missing prediction for recording")
    }

    /// Return one segment list per recording, in input order. The window
    /// batch size equals the recording count. Use [`Self::inference_batch`]
    /// to choose a different batch size or stride.
    pub fn predict_segmentation_batch(&self, recordings: &[Audio]) -> Result<Vec<Vec<Segment>>> {
        ensure!(
            self.task() == ModelTask::Segment,
            "expected a time segmentation model"
        );
        let options = WindowOptions {
            batch: recordings.len().max(1),
            ..Default::default()
        };
        Ok(self
            .inference_batch(recordings, options)?
            .into_iter()
            .map(|prediction| {
                let Prediction::Segments(segments) = prediction else {
                    unreachable!("checked segmentation task")
                };
                segments
            })
            .collect())
    }

    /// Decode a file and return the original mono audio alongside its segments.
    pub fn predict_segmentation_path(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(Audio, Vec<Segment>)> {
        let audio = Audio::from_file(path)?;
        let segments = self.predict_segmentation(&audio)?;
        Ok((audio, segments))
    }

    pub(super) fn infer_segments<'a, 'p>(
        &'p self,
        sources: impl ExactSizeIterator<Item = AudioSource<'a>>,
        options: WindowOptions,
        read_mode: ReadMode<'_, 'p>,
    ) -> Result<Vec<Result<(Prediction, AudioInfo)>>> {
        let mut tracks = Vec::new();
        let high = options.confidence.unwrap_or(self.options.confidence);
        tracks.resize_with(sources.len(), || Segments::new(high, options.hysteresis));
        let info =
            self.visit_score_sources(sources, options, read_mode, |id, start, end, scores| {
                tracks[id].push(
                    self.class_names(),
                    self.report_classes.as_deref(),
                    start,
                    end,
                    scores,
                );
                Ok(())
            })?;
        Ok(info
            .into_iter()
            .zip(tracks)
            .map(|(info, track)| info.map(|info| (Prediction::Segments(track.finish()), info)))
            .collect())
    }

    pub(crate) fn scores_with_info<'a>(
        &self,
        sources: impl ExactSizeIterator<Item = AudioSource<'a>>,
        options: WindowOptions,
        visit: &mut ScoreVisitor<'_>,
    ) -> Result<Vec<AudioInfo>> {
        self.visit_score_sources(sources, options, ReadMode::Strict, visit)?
            .into_iter()
            .collect()
    }

    pub(super) fn visit_score_sources<'a, 'p>(
        &'p self,
        sources: impl ExactSizeIterator<Item = AudioSource<'a>>,
        options: WindowOptions,
        read_mode: ReadMode<'_, 'p>,
        mut visit: impl FnMut(usize, f32, f32, &[f32]) -> Result<()>,
    ) -> Result<Vec<Result<AudioInfo>>> {
        let mut stream = ScoreStream::new(self, options, &mut visit)?;
        let info = self.visit_sources(sources, options, read_mode, |batch, tensor| {
            stream.batch(batch, self.forward_data(tensor, self.task())?)
        })?;
        stream.finish()?;
        Ok(info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, ModelId, ModelSpec, ModelTask, PredictOptions};
    use burn::{module::Param, tensor::Tensor};

    #[test]
    fn hysteresis_retains_shoulders_and_orders_by_true_onset() {
        let names = ["early", "late", "quiet"].map(String::from);
        let mut events = Segments::new(0.8, 0.75);
        let rows = [
            [0.6, 0.0, 0.79],
            [0.7, 0.9, 0.79],
            [0.8, 0.6, 0.79],
            [0.95, 0.0, 0.79],
            [0.6, 0.7, 0.79],
        ];
        for (i, row) in rows.iter().enumerate() {
            events.push(&names, None, i as f32, (i + 1) as f32, row);
        }
        // The gap ends the active event and discards the next pending onset.
        events.push(&names, Some(&[false, true, true]), 6., 7., &[1., 0.8, 0.8]);
        let actual = events
            .finish()
            .into_iter()
            .map(|s| (s.class_id, s.start_time, s.end_time, s.confidence))
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            [
                (0, 0., 5., 0.95),
                (1, 1., 3., 0.9),
                (1, 6., 7., 0.8),
                (2, 6., 7., 0.8)
            ]
        );
    }

    #[test]
    fn aligned_overlap_has_no_extra_frames_at_the_cut() -> Result<()> {
        let device = Device::flex();
        let mut spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Segment, vec!["a".into()]);
        spec.audio.window_size = 0.32;
        spec.audio.stride = 0.16;
        spec.audio.n_bins = 32;
        let net = spec.init(&device)?;
        let model = Predictor::from_parts(spec, net, PredictOptions::default(), device)?;
        // Four 80 ms frames per window. Every cut lies exactly on a frame
        // edge, even where 1.2 s cannot be represented exactly in f32.
        let audio = Audio::new(vec![0.; 32_137], 16_000)?;
        let options = WindowOptions {
            batch: 3,
            median_frames: 3,
            ..Default::default()
        };
        let rows = model.predict_scores(&audio, options)?;
        assert_eq!(rows.len(), 26);
        for (i, row) in rows.iter().enumerate() {
            let edge = |j: usize| (j * 1280).min(audio.samples.len()) as f32 / 16_000.;
            assert_eq!((row.start_time, row.end_time), (edge(i), edge(i + 1)));
        }
        Ok(())
    }

    #[test]
    fn unaligned_windows_form_one_timeline_with_independent_simultaneous_events() -> Result<()> {
        let device = Device::flex();
        let names = ["left", "right", "absent"].map(str::to_string).to_vec();
        let spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Segment, names);
        let mut net = spec.init(&device)?;
        let head = net.classifier.as_mut().unwrap();
        head.weight = Param::from_tensor(Tensor::zeros(head.weight.dims(), &device));
        head.bias = Some(Param::from_data([0., 2., -2.], &device));
        let model = Predictor::from_parts(
            spec,
            net,
            PredictOptions {
                confidence: 0.5,
                ..Default::default()
            },
            device,
        )?;
        let input = Audio::new(vec![0.; 29_873], 11_025)?;
        let tail = Audio::new(vec![0.; 185], 16_000)?;
        let options = WindowOptions {
            stride: Some(0.315),
            batch: 4,
            ..Default::default()
        };
        assert!(model.predict_recording_scores(&input, options).is_err());
        let results = model.inference_batch([&input, &tail], options)?;
        for (result, clip) in results.iter().zip([&input, &tail]) {
            let events = result.segments().unwrap();
            assert_eq!(events.len(), 2);
            assert_eq!(events[0].confidence, 0.5);
            for event in events {
                assert_eq!(event.start_time, 0.);
                assert_eq!(event.end_time, clip.duration() as f32);
            }
            let rows = model.predict_scores(clip, options)?;
            assert_eq!(rows[0].start_time, 0.);
            assert_eq!(rows.last().unwrap().end_time, clip.duration() as f32);
            assert!(
                rows.windows(2)
                    .all(|pair| pair[0].end_time == pair[1].start_time)
            );
            assert!(rows.iter().all(|row| row.start_time < row.end_time));
        }
        let selected = model.with_classes(["right"])?;
        assert_eq!(
            selected
                .inference_with(&input, options)?
                .segments()
                .unwrap(),
            &results[0].segments().unwrap()[1..]
        );
        let mut stream = model.stream(WindowOptions::default())?;
        let mut windows = stream.push(&vec![0.; 18_321])?;
        windows.extend(stream.finish()?);
        assert_eq!(windows.len(), 2);
        for window in windows {
            let intervals = window.prediction.segments().unwrap();
            assert_eq!(intervals[0].start_time, window.start_time);
            assert_eq!(intervals[0].end_time, window.end_time);
        }
        Ok(())
    }
}
