//! Exact frame AP. Pack (class, probability, hit) into one sortable word.
//! Probabilities are finite and nonnegative. Merge ties across run boundaries.
use super::{AveragePrecision, ClassMetrics};
use crate::Result;
use std::{
    collections::BinaryHeap,
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, Write},
};

const CHUNK: usize = 4 * 1024 * 1024; // 32 MiB of scores
const FAN_IN: usize = 8;

#[derive(Default)]
pub(super) struct FrameAp {
    scores: Vec<u64>,
    runs: Vec<Run>,
    failed: bool,
}

struct Run {
    file: BufReader<File>,
    left: usize,
    level: usize,
}

impl Run {
    fn new(mut file: File, left: usize, level: usize) -> Result<Self> {
        file.rewind()?;
        Ok(Self {
            file: BufReader::new(file),
            left,
            level,
        })
    }
}

// One cursor per run. Larger probabilities come first within a class.
fn merge(mut runs: Vec<Run>, mut emit: impl FnMut(u64) -> Result<()>) -> Result<()> {
    let mut heap = BinaryHeap::new();
    let count = runs.len();
    let mut advance = |i: usize, heap: &mut BinaryHeap<(u64, usize)>| -> Result<()> {
        let run = &mut runs[i];
        if run.left != 0 {
            let mut bytes = [0; 8];
            run.file.read_exact(&mut bytes)?;
            run.left -= 1;
            heap.push((u64::from_ne_bytes(bytes), i));
        }
        Ok(())
    };
    for i in 0..count {
        advance(i, &mut heap)?;
    }
    while let Some((score, i)) = heap.pop() {
        emit(score)?;
        advance(i, &mut heap)?;
    }
    Ok(())
}

impl FrameAp {
    pub(super) fn push(&mut self, id: usize, score: f32, hit: bool) -> Result<()> {
        if self.scores.len() == CHUNK {
            self.spill()?;
        }
        let bits = u64::from(score.abs().to_bits());
        self.scores
            .push(((id as u64) << 32) | (bits << 1) | u64::from(hit));
        Ok(())
    }

    pub(super) fn check(&self) -> Result<()> {
        anyhow::ensure!(
            !self.failed,
            "frame AP is incomplete after a temporary file error"
        );
        Ok(())
    }

    fn spill(&mut self) -> Result<()> {
        // An I/O error can leave part of the current recording in memory or
        // consume runs during compaction. Never report that partial ranking.
        self.failed = true;
        self.scores.sort_unstable_by(|a, b| b.cmp(a));
        let mut file = tempfile::tempfile()?;
        file.write_all(bytemuck::cast_slice(&self.scores))?;
        self.runs.push(Run::new(file, self.scores.len(), 0)?);
        self.scores.clear();
        // Compact equal-sized runs so even very long jobs keep few files open.
        while let Some(start) = self.runs.len().checked_sub(FAN_IN) {
            let level = self.runs[start].level;
            if self.runs.last().unwrap().level != level {
                break;
            }
            let runs = self.runs.split_off(start);
            let len = runs.iter().map(|r| r.left).sum();
            let mut writer = BufWriter::new(tempfile::tempfile()?);
            merge(runs, |score| Ok(writer.write_all(&score.to_ne_bytes())?))?;
            self.runs.push(Run::new(
                writer.into_inner().map_err(|e| e.into_error())?,
                len,
                level + 1,
            )?);
        }
        self.failed = false;
        Ok(())
    }

    pub(super) fn finish(mut self, classes: &mut [ClassMetrics]) -> Result<()> {
        self.check()?;
        let mut totals: Vec<_> = (0..classes.len())
            .map(|_| AveragePrecision::default())
            .collect();
        let mut score = |word: u64| -> Result<()> {
            let id = (word >> 32) as usize;
            totals[id].push(f32::from_bits((word as u32) >> 1), word & 1 != 0);
            Ok(())
        };
        if self.runs.is_empty() {
            self.scores.sort_unstable();
            self.scores.into_iter().rev().try_for_each(score)?;
        } else {
            if !self.scores.is_empty() {
                self.spill()?;
            }
            merge(self.runs, &mut score)?;
        }
        for (class, ap) in classes.iter_mut().zip(totals) {
            class.ap = ap.finish();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelTask, metrics::Metrics};

    #[test]
    fn truncated_run_invalidates_the_incremental_report() -> Result<()> {
        let mut metrics = Metrics::new(ModelTask::Segment, vec!["a".into()], 0.5)?;
        let frames = [crate::WindowScores {
            start_time: 0.,
            end_time: 1.,
            scores: vec![0.9],
        }];
        metrics.update_segments(&[], &[], &frames)?;
        let ap = metrics.frame_ap.as_mut().unwrap();
        // Force compaction to read a truncated run without changing TMPDIR.
        ap.runs.push(Run::new(tempfile::tempfile()?, 1, 0)?);
        for _ in 2..FAN_IN {
            ap.spill()?;
            ap.push(0, 0.5, true)?;
        }
        assert!(ap.spill().is_err());
        assert!(metrics.update_segments(&[], &[], &frames).is_err());
        assert!(metrics.finish().is_err());
        Ok(())
    }

    #[test]
    fn external_merge_keeps_ties_and_class_boundaries() -> Result<()> {
        let mut metrics = Metrics::new(ModelTask::Segment, vec!["a".into(), "b".into()], 0.5)?;
        metrics.recordings = 1;
        let ap = metrics.frame_ap.as_mut().unwrap();
        for _ in 0..FAN_IN + 1 {
            ap.push(0, 0.8, true)?;
            ap.push(1, -0.0, false)?;
            ap.spill()?;
            ap.push(0, 0.8, false)?;
            ap.push(0, 0.2, true)?;
            ap.push(1, 0., true)?;
        }
        let report = metrics.finish()?;
        assert!((report.classes[0].ap.unwrap() - 7. / 12.).abs() < 1e-12);
        assert_eq!(report.classes[1].ap, Some(0.5));
        Ok(())
    }
}
