//! Centered per-class median over a stitched sequence, with reflected edges.
//! Keep only the current neighborhood. No scores cross recording boundaries.

use super::{ScoreVisitor, WindowScores};
use crate::{ModelTask, Result};
use anyhow::ensure;
use std::collections::VecDeque;

pub(crate) fn validate_median(task: ModelTask, width: usize) -> Result<()> {
    ensure!(
        width == 1 || task == ModelTask::Segment,
        "--median-frames requires time segmentation"
    );
    ensure!(
        width <= 255 && width % 2 == 1,
        "--median-frames must be odd and between 1 and 255"
    );
    Ok(())
}

pub(super) struct Median {
    width: usize,
    recording: usize,
    rows: VecDeque<WindowScores>,
    next: usize,
    indices: Vec<usize>,
    scratch: Vec<f32>,
    result: Vec<f32>,
}

impl Median {
    pub(super) fn new(width: usize, classes: usize) -> Self {
        Self {
            width,
            recording: 0,
            rows: VecDeque::with_capacity(width),
            next: 0,
            indices: vec![0; width],
            scratch: vec![0.; width],
            result: vec![0.; classes],
        }
    }

    pub(super) fn push(
        &mut self,
        recording: usize,
        start_time: f32,
        end_time: f32,
        scores: &[f32],
        visit: &mut ScoreVisitor<'_>,
    ) -> Result<()> {
        if self.recording != recording {
            self.finish(visit)?;
            self.recording = recording;
        }
        let mut row = if self.rows.len() == self.width {
            self.next -= 1;
            self.rows.pop_front().unwrap()
        } else {
            WindowScores {
                start_time,
                end_time,
                scores: vec![0.; scores.len()],
            }
        };
        row.start_time = start_time;
        row.end_time = end_time;
        row.scores.copy_from_slice(scores);
        self.rows.push_back(row);
        if self.rows.len() > self.next + self.width / 2 {
            self.emit(visit)?;
        }
        Ok(())
    }

    fn emit(&mut self, visit: &mut ScoreVisitor<'_>) -> Result<()> {
        let middle = self.width / 2;
        let n = self.rows.len();
        // Half-sample symmetry, including recordings shorter than the radius.
        // For four rows, the extended sequence is dcba | abcd | dcba.
        for (i, index) in self.indices.iter_mut().enumerate() {
            let at = (self.next + i) as isize - middle as isize;
            let position = at.rem_euclid(2 * n as isize) as usize;
            *index = position.min(2 * n - 1 - position);
        }
        for (label, score) in self.result.iter_mut().enumerate() {
            for (slot, &index) in self.scratch.iter_mut().zip(&self.indices) {
                *slot = self.rows[index].scores[label];
            }
            *score = *self
                .scratch
                .select_nth_unstable_by(middle, f32::total_cmp)
                .1;
        }
        let row = &self.rows[self.next];
        self.next += 1;
        visit(self.recording, row.start_time, row.end_time, &self.result)
    }

    pub(super) fn finish(&mut self, visit: &mut ScoreVisitor<'_>) -> Result<()> {
        while self.next < self.rows.len() {
            self.emit(visit)?;
        }
        self.rows.clear();
        self.next = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_median_matches_full_reflection_with_short_tails_and_batch_boundaries() -> Result<()>
    {
        for width in [3, 5, 9, 15, 255] {
            let mut smoother = Median::new(width, 2);
            let mut result = Vec::new();
            let mut expected = Vec::new();
            let mut visit = |id, start, end, scores: &[f32]| {
                result.push((id, start, end, scores.to_vec()));
                Ok(())
            };
            for (id, count) in [1, 4, 36, 2, 315, 3].into_iter().enumerate() {
                let rows: Vec<_> = (0..count)
                    .map(|i| [(i * 3 % 17) as f32, ((i + id) % 5) as f32])
                    .collect();
                for (i, row) in rows.iter().enumerate() {
                    let start = i as f32 * 0.1;
                    let end = start + 0.1;
                    smoother.push(id, start, end, row, &mut visit)?;
                    assert!(smoother.rows.len() <= width);
                    let mut filtered = vec![];
                    for class in 0..2 {
                        let mut full: Vec<f32> = rows
                            .iter()
                            .chain(rows.iter().rev())
                            .cycle()
                            .skip((i + 2 * count * width - width / 2) % (2 * count))
                            .take(width)
                            .map(|row| row[class])
                            .collect();
                        full.sort_by(f32::total_cmp);
                        filtered.push(full[width / 2]);
                    }
                    expected.push((id, start, end, filtered));
                }
            }
            smoother.finish(&mut visit)?;
            assert_eq!(result, expected);
        }
        Ok(())
    }
}
