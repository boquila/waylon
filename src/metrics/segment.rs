use super::{Counts, Metrics, Score};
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
        self.segment_grid = None;
    }

    /// Score one recording with segments decoded at the configured confidence
    /// and all its nonoverlapping frames in chronological order. Each frame
    /// supplies one probability per class in the evaluator's class order.
    ///
    /// F1 uses one-to-one event matching within each class. Allow 200 ms
    /// onset error and the greater of 200 ms or 20% of the reference duration
    /// for the offset. AP uses every frame overlapping a reference as positive.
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

        let mut groups = vec![(Vec::new(), Vec::new()); self.classes.len()];
        for &event in truth {
            event.validate()?;
            ensure!(event.class_id < groups.len(), "unknown reference class ID");
            groups[event.class_id].0.push(event);
        }
        for prediction in predictions {
            let event = prediction.interval();
            event.validate()?;
            ensure!(event.class_id < groups.len(), "unknown segment class ID");
            ensure!(
                (0.0..=1.0).contains(&prediction.confidence),
                "invalid segment confidence"
            );
            if prediction.confidence >= self.confidence {
                groups[event.class_id].1.push(event);
            }
        }

        for (id, (mut targets, mut estimates)) in groups.into_iter().enumerate() {
            let by_onset = |a: &Interval, b: &Interval| a.start_time.total_cmp(&b.start_time);
            targets.sort_unstable_by(by_onset);
            estimates.sort_unstable_by(by_onset);
            let class = &mut self.classes[id];
            class.counts.positives += targets.len();
            class.counts.predicted += estimates.len();
            class.counts.correct += matches(&targets, &estimates);

            // The first unexpired reference starts earliest, even when
            // same-class events overlap or nest. Frame intervals are half-open.
            let mut active = targets.as_slice();
            class.scores.reserve(frames.len());
            for frame in frames {
                if let Some(grid) = &mut self.segment_grid {
                    grid.push(id, frame);
                }
                while active
                    .first()
                    .is_some_and(|t| t.end_time <= frame.start_time)
                {
                    active = &active[1..];
                }
                let hit = active
                    .first()
                    .is_some_and(|t| t.start_time < frame.end_time);
                class.scores.push(Score {
                    confidence: frame.scores[id],
                    hits: u16::from(hit),
                });
            }
            if let Some(grid) = &mut self.segment_grid {
                grid.finish_class(id, &targets);
            }
        }
        self.recordings += 1;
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
    // Scratch space for a single class in a single recording.
    events: Vec<Interval>,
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

    fn push(&mut self, id: usize, frame: &WindowScores) {
        let score = frame.scores[id];
        if self.active == 0 && score < self.trials[0].low {
            return;
        }
        if frame.start_time != self.end {
            self.close(id, 0);
        }
        let next = self.trials.partition_point(|trial| trial.low <= score);
        if next < self.active {
            self.close(id, next);
        } else {
            for trial in &mut self.trials[self.active..next] {
                trial.start = frame.start_time;
            }
            self.active = next;
        }
        // A peak can arrive after several low frames. Keep the original onset.
        let pending = &self.trials[self.qualified..next];
        self.qualified += pending.partition_point(|trial| trial.cutoff <= score);
        self.end = frame.end_time;
    }

    fn close(&mut self, id: usize, keep: usize) {
        let retained = keep.min(self.qualified);
        for trial in &mut self.trials[retained..self.qualified] {
            trial.events.push(Interval {
                class_id: id,
                start_time: trial.start,
                end_time: self.end,
            });
        }
        self.qualified = retained;
        self.active = keep;
    }

    fn finish_class(&mut self, id: usize, targets: &[Interval]) {
        self.close(id, 0);
        for trial in &mut self.trials {
            trial.counts.positives += targets.len();
            trial.counts.predicted += trial.events.len();
            trial.counts.correct += matches(targets, &trial.events);
            trial.events.clear();
        }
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

/// Maximum bipartite matching without a recording-length adjacency matrix.
/// Find an augmenting path for each reference, revisiting earlier assignments
/// when needed. Both lists are sorted by onset.
fn matches(targets: &[Interval], estimates: &[Interval]) -> usize {
    if targets.is_empty() || estimates.is_empty() {
        return 0;
    }
    let mut owner = vec![None; estimates.len()];
    let mut seen = vec![usize::MAX; estimates.len()];
    let mut previous = vec![None; targets.len()];
    let mut queue = Vec::new();
    let mut count = 0;
    for root in 0..targets.len() {
        if count == estimates.len() {
            break;
        }
        queue.clear();
        queue.push(root);
        let mut cursor = 0;
        'search: while let Some(&current) = queue.get(cursor) {
            cursor += 1;
            let event = targets[current];
            let offset = COLLAR.max(0.2 * (event.end_time - event.start_time));
            let first = estimates.partition_point(|e| e.start_time + COLLAR < event.start_time);
            for slot in first..estimates.len() {
                let estimate = estimates[slot];
                if estimate.start_time > event.start_time + COLLAR {
                    break;
                }
                if seen[slot] == root
                    || estimate.end_time + offset < event.end_time
                    || event.end_time + offset < estimate.end_time
                {
                    continue;
                }
                seen[slot] = root;
                if let Some(displaced) = owner[slot] {
                    previous[displaced] = Some((current, slot));
                    queue.push(displaced);
                } else {
                    owner[slot] = Some(current);
                    let mut index = current;
                    while let Some((parent, occupied)) = previous[index] {
                        owner[occupied] = Some(parent);
                        index = parent;
                    }
                    count += 1;
                    break 'search;
                }
            }
        }
    }
    count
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
