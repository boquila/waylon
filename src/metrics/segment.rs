use super::{Counts, Metrics};
use crate::{ModelTask, Result, Segment, WindowScores, dataset::Interval};
use anyhow::ensure;

impl Metrics {
    /// Apply hysteresis to the segment validation sweep. A run at or above
    /// `cutoff * ratio` must reach `cutoff` at least once. The default is 1.
    /// Configure this before the first recording. Fixed-cutoff metrics still
    /// use the events supplied to [`Self::update_segments`].
    pub fn with_hysteresis(mut self, ratio: f32) -> Result<Self> {
        crate::predictor::validate_hysteresis(self.task, ratio)?;
        ensure!(
            self.recordings == 0,
            "set hysteresis before scoring recordings"
        );
        if let Some(grid) = &mut self.segment_grid {
            for trial in &mut grid.trials {
                trial.low = trial.cutoff * ratio;
            }
        }
        Ok(self)
    }

    pub(crate) fn skip_segment_sweep(&mut self) {
        if let Some(grid) = &mut self.segment_grid {
            grid.trials.retain(|t| t.cutoff == self.confidence);
        }
    }

    /// Score one recording with segments decoded at the configured confidence
    /// and all its nonoverlapping frames in chronological order. Each frame
    /// supplies one probability per class in the evaluator's class order.
    ///
    /// F1 uses one-to-one event matching within each class. Allow 200 ms
    /// onset error and the greater of 200 ms or 20% of the reference duration
    /// for the offset. AP uses every frame overlapping a reference as positive.
    /// A temporary file error during AP accumulation invalidates the evaluator.
    pub fn update_segments(
        &mut self,
        truth: &[Interval],
        predictions: &[Segment],
        frames: &[WindowScores],
    ) -> Result<()> {
        ensure!(
            self.task == ModelTask::Segment,
            "update_segments requires segmentation"
        );
        ensure!(!frames.is_empty(), "expected at least one frame");
        let mut last_end = 0.0;
        for frame in frames {
            ensure!(
                last_end <= frame.start_time
                    && frame.start_time < frame.end_time
                    && frame.end_time.is_finite(),
                "frames must be finite, ordered, nonnegative and nonoverlapping"
            );
            self.check_scores(&frame.scores)?;
            last_end = frame.end_time;
        }

        let mut recording = self.segment_recording(truth)?;
        // Validate every event before modifying the split-level accumulator.
        let mut supplied: Vec<Matcher> = (0..self.classes.len())
            .map(|_| Matcher::default())
            .collect();
        for prediction in predictions {
            let event = prediction.interval();
            event.validate()?;
            ensure!(event.class_id < supplied.len(), "unknown segment class ID");
            ensure!(
                (0.0..=1.0).contains(&prediction.confidence),
                "invalid segment confidence"
            );
            if prediction.confidence >= self.confidence {
                supplied[event.class_id].add(&recording.tracks[event.class_id].targets, event);
            }
        }
        for frame in frames {
            recording.push(self, frame.start_time, frame.end_time, &frame.scores)?;
        }
        recording.finish_with(self, Some(&supplied))
    }

    pub(crate) fn skip_frame_ap(&mut self) {
        self.frame_ap = None;
    }

    pub(crate) fn segment_recording(&self, truth: &[Interval]) -> Result<SegmentRecording> {
        if let Some(ap) = &self.frame_ap {
            ap.check()?;
        }
        let template = self.segment_grid.as_ref().expect("segment evaluator");
        let mut tracks: Vec<_> = (0..self.classes.len())
            .map(|_| Track {
                targets: Vec::new(),
                first: 0,
                grid: Grid {
                    trials: template
                        .trials
                        .iter()
                        .map(|trial| Trial {
                            cutoff: trial.cutoff,
                            low: trial.low,
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                },
            })
            .collect();
        for &event in truth {
            event.validate()?;
            ensure!(event.class_id < tracks.len(), "unknown reference class ID");
            tracks[event.class_id].targets.push(event);
        }
        for track in &mut tracks {
            track
                .targets
                .sort_unstable_by(|a, b| a.start_time.total_cmp(&b.start_time));
        }
        Ok(SegmentRecording { tracks, end: 0. })
    }
}

struct Track {
    targets: Vec<Interval>,
    first: usize,
    grid: Grid,
}

pub(crate) struct SegmentRecording {
    tracks: Vec<Track>,
    end: f32,
}

impl SegmentRecording {
    pub(crate) fn push(
        &mut self,
        metrics: &mut Metrics,
        start: f32,
        end: f32,
        scores: &[f32],
    ) -> Result<()> {
        ensure!(
            self.end <= start && start < end && end.is_finite(),
            "invalid frame bounds"
        );
        metrics.check_scores(scores)?;
        self.end = end;
        for (id, (track, &score)) in self.tracks.iter_mut().zip(scores).enumerate() {
            track.grid.push(&track.targets, start, end, score);
            if let Some(ap) = &mut metrics.frame_ap {
                // Earliest unexpired reference, including nested events.
                while track
                    .targets
                    .get(track.first)
                    .is_some_and(|t| t.end_time <= start)
                {
                    track.first += 1;
                }
                let hit = track
                    .targets
                    .get(track.first)
                    .is_some_and(|t| t.start_time < end);
                ap.push(id, score, hit)?;
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self, metrics: &mut Metrics) -> Result<()> {
        self.finish_with(metrics, None)
    }

    fn finish_with(self, metrics: &mut Metrics, supplied: Option<&[Matcher]>) -> Result<()> {
        ensure!(self.end > 0., "expected at least one frame");
        let grid = metrics.segment_grid.as_mut().expect("segment evaluator");
        for (id, mut track) in self.tracks.into_iter().enumerate() {
            track.grid.close(&track.targets, 0);
            for (trial, total) in track.grid.trials.iter().zip(&mut grid.trials) {
                trial
                    .matcher
                    .accumulate(track.targets.len(), &mut total.counts);
                if trial.cutoff == metrics.confidence {
                    let fixed = supplied.map_or(&trial.matcher, |events| &events[id]);
                    fixed.accumulate(track.targets.len(), &mut metrics.classes[id].counts);
                }
            }
        }
        metrics.recordings += 1;
        Ok(())
    }
}

// Changing a cutoff can split or join events. Re-decode the stitched frames
// in one pass, recording only crossings of the sorted confidence thresholds.
#[derive(Default)]
pub(super) struct Grid {
    trials: Vec<Trial>,
    // Both thresholds are monotonic. A run that reached its high cutoff
    // also qualifies every lower trial, whose run began at least as early.
    active: usize,
    qualified: usize,
    end: f32,
}

#[derive(Default)]
struct Trial {
    cutoff: f32,
    low: f32,
    counts: Counts,
    start: f32,
    matcher: Matcher,
}

impl Grid {
    pub(super) fn new(confidence: f32) -> Self {
        let mut trials: Vec<_> = (1..=19)
            .map(|step| step as f32 / 20.)
            .chain([confidence])
            .map(|cutoff| Trial {
                cutoff,
                low: cutoff,
                ..Default::default()
            })
            .collect();
        trials.sort_unstable_by(|a, b| a.cutoff.total_cmp(&b.cutoff));
        trials.dedup_by(|a, b| a.cutoff == b.cutoff);
        Self {
            trials,
            ..Default::default()
        }
    }

    fn push(&mut self, targets: &[Interval], start: f32, end: f32, score: f32) {
        if self.active == 0 && score < self.trials[0].low {
            return;
        }
        if start != self.end {
            self.close(targets, 0);
        }
        let next = self.trials.partition_point(|trial| trial.low <= score);
        if next < self.active {
            self.close(targets, next);
        } else {
            for trial in &mut self.trials[self.active..next] {
                trial.start = start;
            }
            self.active = next;
        }
        // A peak can arrive after several low frames. Keep the original onset.
        let pending = &self.trials[self.qualified..next];
        self.qualified += pending.partition_point(|trial| trial.cutoff <= score);
        self.end = end;
    }

    fn close(&mut self, targets: &[Interval], keep: usize) {
        let retained = keep.min(self.qualified);
        for trial in &mut self.trials[retained..self.qualified] {
            trial.matcher.add(
                targets,
                Interval {
                    class_id: 0,
                    start_time: trial.start,
                    end_time: self.end,
                },
            );
        }
        self.qualified = retained;
        self.active = keep;
    }

    pub(super) fn best(self) -> Option<(f64, f32)> {
        // max_by retains the last (highest) cutoff on an exact tie.
        self.trials
            .into_iter()
            .filter(|t| t.counts.correct > 0)
            .map(|t| (t.counts.scores().2, t.cutoff))
            .max_by(|a, b| a.0.total_cmp(&b.0))
    }
}

// DCASE Task 4 event collars with sed_eval's optimal matching mode.
// https://dcase.community/challenge2023/task-sound-event-detection-with-weak-labels-and-synthetic-soundscapes
const COLLAR: f32 = 0.2;

// Grow a maximum matching as estimates arrive. Only matched estimates
// can participate in a later augmenting path. Storage depends on the
// number of references, even if a noisy threshold fires on every other frame.
#[derive(Default)]
struct Matcher {
    predicted: usize,
    correct: usize,
    slots: Vec<Slot>,
    queue: Vec<(Interval, Option<usize>)>,
}

#[derive(Default)]
struct Slot {
    owner: Option<Interval>,
    seen: usize,
    parent: usize,
}

impl Matcher {
    fn accumulate(&self, positives: usize, counts: &mut Counts) {
        counts.positives += positives;
        counts.predicted += self.predicted;
        counts.correct += self.correct;
    }

    fn add(&mut self, targets: &[Interval], estimate: Interval) {
        self.predicted += 1;
        if self.correct == targets.len() {
            return;
        }
        self.queue.clear();
        self.queue.push((estimate, None));
        let mut cursor = 0;
        while let Some(&(event, _)) = self.queue.get(cursor) {
            let first = targets.partition_point(|t| t.start_time + COLLAR < event.start_time);
            for (index, target) in targets.iter().enumerate().skip(first) {
                if target.start_time > event.start_time + COLLAR {
                    break;
                }
                let offset = COLLAR.max(0.2 * (target.end_time - target.start_time));
                if event.end_time + offset < target.end_time
                    || target.end_time + offset < event.end_time
                {
                    continue;
                }
                if self.slots.is_empty() {
                    self.slots.resize_with(targets.len(), Slot::default);
                }
                let slot = &mut self.slots[index];
                if slot.seen == self.predicted {
                    continue;
                }
                slot.seen = self.predicted;
                slot.parent = cursor;
                if let Some(displaced) = slot.owner {
                    self.queue.push((displaced, Some(index)));
                } else {
                    let mut current = Some(index);
                    while let Some(i) = current {
                        let slot = &mut self.slots[i];
                        let (owner, previous) = self.queue[slot.parent];
                        slot.owner = Some(owner);
                        current = previous;
                    }
                    self.correct += 1;
                    return;
                }
            }
            cursor += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predictor::Segments;

    #[test]
    fn crossings_match_independent_decodes_at_every_threshold() -> Result<()> {
        let names = ["left", "right", "absent"].map(String::from).to_vec();
        let interval = |class_id, start_time, end_time| Interval {
            class_id,
            start_time,
            end_time,
        };
        let truth = [
            interval(0, 0., 0.5),
            interval(0, 0.4, 0.9),
            interval(1, 0.3, 0.9),
            interval(1, 1.5, 1.55),
        ];
        let frame = |start_time, end_time, scores: [f32; 3]| WindowScores {
            start_time,
            end_time,
            scores: scores.to_vec(),
        };
        let frames = [
            frame(0., 0.3, [0.8, 0., 0.1]),
            frame(0.3, 0.5, [0.31, 0.95, 0.1]),
            frame(0.5, 0.9, [0.8, 0.95, 0.3]),
            // Same scores across a gap must start new events.
            frame(1.2, 1.5, [0.8, 0.95, 0.3]),
            frame(1.5, 1.55, [0., 1., 0.]),
        ];
        let decode = |cutoff, ratio| {
            let mut output = Segments::new(cutoff, ratio);
            for f in &frames {
                output.push(&names, None, f.start_time, f.end_time, &f.scores);
            }
            output.finish()
        };
        for ratio in [1., 0.75, 0.4, 0.01] {
            for configured in [0., 0.33, 0.95, 1.] {
                let recordings = [&truth[..], &[]];
                let mut sweep = Metrics::new(ModelTask::Segment, names.clone(), configured)?;
                if ratio != 1. {
                    sweep = sweep.with_hysteresis(ratio)?;
                }
                for labels in recordings {
                    sweep.update_segments(labels, &decode(configured, ratio), &frames)?;
                }
                let trials = sweep.segment_grid.unwrap().trials;
                assert_eq!(trials.len(), if configured == 0.95 { 19 } else { 20 });
                for trial in trials {
                    let mut oracle = Metrics::new(ModelTask::Segment, names.clone(), trial.cutoff)?;
                    oracle.skip_segment_sweep();
                    for labels in recordings {
                        oracle.update_segments(labels, &decode(trial.cutoff, ratio), &frames)?;
                    }
                    let report = oracle.finish()?;
                    let totals = report.classes.iter().fold([0; 3], |[n, p, tp], class| {
                        [
                            n + class.support,
                            p + class.predictions,
                            tp + class.true_positives,
                        ]
                    });
                    assert_eq!(
                        [
                            trial.counts.positives,
                            trial.counts.predicted,
                            trial.counts.correct
                        ],
                        totals,
                        "ratio {ratio} cutoff {}",
                        trial.cutoff
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hysteresis_only_changes_the_validation_sweep() -> Result<()> {
        let make = |task| Metrics::new(task, vec!["call".into()], 0.8);
        for ratio in [0., -0.5, 1.1, f32::NAN] {
            assert!(make(ModelTask::Segment)?.with_hysteresis(ratio).is_err());
        }
        assert!(make(ModelTask::Tag)?.with_hysteresis(0.75).is_err());
        let truth = [Interval {
            class_id: 0,
            start_time: 0.,
            end_time: 1.5,
        }];
        let frames = [0.6, 0.8, 0.6]
            .into_iter()
            .enumerate()
            .map(|(i, score)| WindowScores {
                start_time: i as f32 * 0.5,
                end_time: (i + 1) as f32 * 0.5,
                scores: vec![score],
            })
            .collect::<Vec<_>>();
        let score = |ratio| -> Result<_> {
            let mut metrics = make(ModelTask::Segment)?.with_hysteresis(ratio)?;
            // Deliberately omit the caller's fixed-cutoff events.
            metrics.update_segments(&truth, &[], &frames)?;
            Ok(metrics)
        };
        assert!(score(1.)?.with_hysteresis(0.75).is_err());
        let single = score(1.)?.finish_validation()?;
        let dual = score(0.75)?.finish_validation()?;
        assert_eq!(single.best_confidence, Some(0.6));
        assert_eq!(dual.best_confidence, Some(0.8));
        assert_eq!(dual.best_f1, Some(1.));
        assert_eq!(dual.f1, Some(0.));
        assert_eq!(dual.map, single.map);
        Ok(())
    }
}
