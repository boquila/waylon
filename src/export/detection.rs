//! Verify the exported peak decoder independently of encoder roundoff.

use std::{collections::BTreeMap, fs, io::Read, path::Path};

use anyhow::{Context, ensure};

use super::OnnxExportOptions;
use crate::{Detection, ModelId, ModelSpec, Result, models::net2d, postprocess};

const SCORE_EPS: f32 = 5e-6;
pub(super) const FIELDS: [&str; 6] = [
    "scores",
    "class_id",
    "start_time",
    "end_time",
    "low_freq",
    "high_freq",
];

pub(super) struct Verifier {
    pub spec: ModelSpec,
    pub shape: [usize; 3],
    pub count: usize,
}

impl Verifier {
    pub fn verify(
        &self,
        dir: &Path,
        options: &OnnxExportOptions,
        errors: &mut BTreeMap<String, f32>,
    ) -> Result<()> {
        let probe_batch = if options.dynamic_batch {
            2
        } else {
            options.batch
        };
        let elements: usize = self.shape.iter().product();
        let mut bytes = vec![0; elements * size_of::<f32>()];
        let mut dense = Vec::with_capacity(elements);
        let mut max_errors = [0.0; 6];
        for (case, batch) in [("observed", options.batch), ("probe", probe_batch)] {
            let windows: Vec<Vec<Detection>> =
                serde_json::from_slice(&fs::read(dir.join(format!("{case}.json")))?)?;
            let mut input = fs::File::open(dir.join(format!("{case}.f32")))?;
            ensure!(
                windows.len() == batch && input.metadata()?.len() == (bytes.len() * batch) as u64,
                "unexpected {case} detection batch size"
            );
            for (index, actual) in windows.into_iter().enumerate() {
                input.read_exact(&mut bytes)?;
                dense.clear();
                dense.extend(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&x| f32::from_le_bytes(x)),
                );
                self.compare(&dense, actual, case == "probe", &mut max_errors)
                    .with_context(|| {
                        format!("checking {case} ONNX detections in window {index}")
                    })?;
            }
        }
        errors.extend(FIELDS.map(String::from).into_iter().zip(max_errors));
        Ok(())
    }

    fn compare(
        &self,
        dense: &[f32],
        mut actual: Vec<Detection>,
        probe: bool,
        max_errors: &mut [f32; 6],
    ) -> Result<()> {
        let cfg = &self.spec.audio;
        let duration = cfg.window_samples() as f32 / cfg.sample_rate as f32;
        // The inverse mel transform uses f64 in Rust and f32 in ONNX.
        let time_tol = 2e-6 * duration;
        let freq_tol = 2e-6 * cfg.max_hz() + 2e-4;
        let tolerance = [SCORE_EPS, 0.0, time_tol, time_tol, freq_tol, freq_tol];
        let [_, h, w] = self.shape;
        let mut expected = postprocess::decode(dense, [h, w], &self.spec, 0.0, None);
        let cutoff = if expected.len() == self.count {
            expected[self.count - 1].confidence
        } else {
            0.0
        };
        // A single, unpadded window needs the same clipping as Predictor, but
        // recording-level NMS and application confidence thresholds come later.
        expected.retain_mut(|d| {
            d.start_time = d.start_time.max(0.0);
            d.end_time = d.end_time.min(duration);
            d.high_freq = d.high_freq.min(cfg.max_hz());
            d.start_time < d.end_time && d.low_freq < d.high_freq && d.confidence > SCORE_EPS
        });
        ensure!(
            !probe || !expected.is_empty(),
            "decoder probe produced no usable peaks"
        );
        for d in &actual {
            ensure!(
                d.start_time >= 0.0
                    && d.start_time < d.end_time
                    && d.end_time <= duration + time_tol
                    && d.low_freq >= cfg.f_min
                    && d.low_freq < d.high_freq
                    && d.high_freq <= cfg.max_hz() + freq_tol,
                "invalid ONNX event bounds {d:?}"
            );
        }
        actual.retain(|d| d.confidence > SCORE_EPS);

        // Match each peak once. Equal scores can be returned in either order.
        // Only the waveform pass can contain accidental ties at the top-k
        // boundary, local maxima, or boxes that round to zero width/height.
        let ambiguous = |d: &Detection| {
            !probe
                && ((d.confidence - cutoff).abs() <= SCORE_EPS
                    || d.end_time - d.start_time <= time_tol
                    || d.high_freq - d.low_freq <= freq_tol
                    || self.nearby_tie(dense, d))
        };
        for reference in expected {
            let found = actual.iter().enumerate().find_map(|(i, d)| {
                let delta = [
                    (reference.confidence - d.confidence).abs(),
                    reference.class_id.abs_diff(d.class_id) as f32,
                    (reference.start_time - d.start_time).abs(),
                    (reference.end_time - d.end_time).abs(),
                    (reference.low_freq - d.low_freq).abs(),
                    (reference.high_freq - d.high_freq).abs(),
                ];
                delta
                    .into_iter()
                    .zip(tolerance)
                    .all(|(a, b)| a <= b)
                    .then_some((i, delta))
            });
            if let Some((i, delta)) = found {
                actual.swap_remove(i);
                for (error, value) in max_errors.iter_mut().zip(delta) {
                    *error = error.max(value);
                }
            } else {
                ensure!(ambiguous(&reference), "missing ONNX peak {reference:?}");
            }
        }
        for extra in actual {
            ensure!(ambiguous(&extra), "unexpected ONNX peak {extra:?}");
        }
        Ok(())
    }

    /// A few ulps can change a Net2d maximum because the reference sums
    /// foreground softmax outputs. Check for a real competitor in its 9x9 grid.
    fn nearby_tie(&self, dense: &[f32], event: &Detection) -> bool {
        if self.spec.architecture != ModelId::Net2d {
            return false;
        }
        let [_, h, w] = self.shape;
        let cfg = &self.spec.audio;
        let row = (cfg.hz_to_unit(event.low_freq) * h as f32).round() as usize;
        let col = (event.start_time / cfg.window_size * w as f32).round() as usize;
        if row >= h || col >= w {
            return false;
        }
        let classes = self.spec.class_names.len();
        let cell = row * w + col;
        let score = |i| net2d::foreground(dense, classes, h * w, i);
        let (p, label) = score(cell);
        if (p - event.confidence).abs() > SCORE_EPS {
            return false;
        }
        let logit = |c: usize| dense[c * h * w + cell];
        if (0..classes).any(|c| c != label && (logit(label) - logit(c)).abs() <= SCORE_EPS) {
            return true;
        }
        (row.saturating_sub(4)..=(row + 4).min(h - 1)).any(|y| {
            (col.saturating_sub(4)..=(col + 4).min(w - 1)).any(|x| {
                let i = y * w + x;
                i != cell && (score(i).0 - p).abs() <= SCORE_EPS
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelTask;

    #[test]
    fn decoder_check_pairs_equal_scores_and_rejects_bad_boxes_or_labels() {
        let verifier = Verifier {
            spec: ModelSpec::new(
                ModelId::TinyCnn,
                ModelTask::Detect,
                vec!["a".into(), "b".into()],
            ),
            shape: [6, 4, 8],
            count: 64,
        };
        let mut dense = vec![0.0; 6 * 32];
        dense[..64].fill(-100.0);
        dense[9] = 4.0;
        dense[32 + 21] = 4.0;
        let mut events = postprocess::decode(&dense, [4, 8], &verifier.spec, 0.1, None);
        assert_eq!(events.len(), 2);
        events.reverse();
        let check = |events| verifier.compare(&dense, events, false, &mut [0.0; 6]);
        assert!(check(events.clone()).is_ok());
        let mut wrong = events.clone();
        wrong[0].class_id = 0;
        assert!(check(wrong).is_err());
        let mut wrong = events.clone();
        wrong[0].low_freq += 10.0;
        assert!(check(wrong).is_err());
        let mut wrong = events.clone();
        wrong[0].end_time += 0.01;
        assert!(check(wrong).is_err());
        let mut wrong = events.clone();
        wrong[0].confidence -= 0.01;
        assert!(check(wrong).is_err());
        assert!(check(vec![events[0].clone()]).is_err());
        assert!(check(vec![events[0].clone(), events[0].clone()]).is_err());
    }

    #[test]
    fn only_observed_peaks_allow_a_saturated_local_tie() {
        let verifier = Verifier {
            spec: ModelSpec::new(ModelId::Net2d, ModelTask::Detect, vec!["a".into()]),
            shape: [4, 128, 500],
            count: 50,
        };
        let plane = 128 * 500;
        let mut dense = vec![0.0; 4 * plane];
        dense[..plane].fill(-100.0);
        dense[2 * plane..].fill(1.0);
        dense[5] = 30.0;
        dense[6] = 40.0;
        let mut events = postprocess::decode(&dense, [128, 500], &verifier.spec, 0.1, None);
        assert_eq!(events.len(), 2);
        events.pop();
        assert!(
            verifier
                .compare(&dense, events.clone(), false, &mut [0.0; 6])
                .is_ok()
        );
        assert!(
            verifier
                .compare(&dense, events, true, &mut [0.0; 6])
                .is_err()
        );
    }
}
