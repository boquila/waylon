//! YOLO11's three grids run down from high to low pitch. Keep that convention
//! through assignment and decoding, then convert to the recording's axis.

use super::{WINDOW_LIMIT, sigmoid};
use crate::{Detection, ModelSpec};

pub(crate) const EDGE: f32 = 256.;
pub(crate) const ANCHORS: usize = 32 * 32 + 16 * 16 + 8 * 8;
pub(crate) const BINS: usize = 16;
pub(crate) const BOX_CHANNELS: usize = 4 * BINS;

#[derive(Clone, Copy)]
pub(crate) struct Anchor {
    pub x: f32,
    pub y: f32,
    pub stride: f32,
}

impl Anchor {
    /// Flat output indices concatenate strides 8, 16 and 32 in row-major order.
    pub fn at(index: usize) -> Self {
        let (i, width) = match index {
            0..1024 => (index, 32),
            1024..1280 => (index - 1024, 16),
            _ => (index - 1280, 8),
        };
        let stride = EDGE / width as f32;
        Self {
            x: (i % width) as f32 * stride + 0.5 * stride,
            y: (i / width) as f32 * stride + 0.5 * stride,
            stride,
        }
    }

    /// Left, top, right, bottom distances in cells to unbounded image edges.
    pub fn bounds(self, [l, t, r, b]: [f32; 4]) -> [f32; 4] {
        [
            self.x - l * self.stride,
            self.y - t * self.stride,
            self.x + r * self.stride,
            self.y + b * self.stride,
        ]
    }
}

/// Expectation under the predicted categorical edge distribution, evaluated
/// only for the surviving anchors. Subtract the max before exponentiation.
fn extent(raw: &[f32], index: usize, side: usize) -> f32 {
    let logit = |bin: usize| raw[(side * BINS + bin) * ANCHORS + index];
    let max = (0..BINS).map(logit).fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.;
    let mut moment = 0.;
    for bin in 0..BINS {
        let p = (logit(bin) - max).exp();
        total += p;
        moment += bin as f32 * p;
    }
    moment / total
}

pub(super) fn decode(
    raw: &[f32],
    spec: &ModelSpec,
    threshold: f32,
    selected: Option<&[bool]>,
) -> Vec<Detection> {
    let cfg = &spec.audio;
    let classes = raw[BOX_CHANNELS * ANCHORS..].as_chunks::<ANCHORS>().0;
    let mut candidates = Vec::new();
    for (class, scores) in classes.iter().enumerate() {
        if selected.is_some_and(|mask| !mask[class]) {
            continue;
        }
        for (i, &logit) in scores.iter().enumerate() {
            let score = sigmoid(logit);
            if score >= threshold {
                candidates.push((score, class, i));
            }
        }
    }
    let order = |a: &(f32, usize, usize), b: &(f32, usize, usize)| {
        b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
    };
    if candidates.len() > WINDOW_LIMIT {
        candidates.select_nth_unstable_by(WINDOW_LIMIT, order);
        candidates.truncate(WINDOW_LIMIT);
    }
    candidates.sort_unstable_by(order);
    candidates
        .into_iter()
        .map(|(confidence, class_id, i)| {
            let anchor = Anchor::at(i);
            let [left, top, right, bottom] = anchor
                .bounds(std::array::from_fn(|side| extent(raw, i, side)))
                .map(|edge| edge.clamp(0., EDGE));
            Detection {
                confidence,
                class_id,
                class_name: spec.class_names[class_id].clone(),
                start_time: left / EDGE * cfg.window_size,
                end_time: right / EDGE * cfg.window_size,
                low_freq: cfg.unit_to_hz(1. - bottom / EDGE),
                high_freq: cfg.unit_to_hz(1. - top / EDGE),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelId, ModelTask};

    #[test]
    fn distributions_cover_three_grids_and_invert_the_pitch_axis() {
        let spec = ModelSpec::new(
            ModelId::Yolo11s,
            ModelTask::Detect,
            vec!["a".into(), "b".into()],
        );
        let mut raw = vec![-1000.; (BOX_CHANNELS + 2) * ANCHORS];
        for i in [0, 1024, 1280, ANCHORS - 1] {
            raw[(BOX_CHANNELS + 1) * ANCHORS + i] = 4.;
            for side in 0..4 {
                raw[(side * BINS + 1) * ANCHORS + i] = 1000.;
            }
        }
        raw[BOX_CHANNELS * ANCHORS..(BOX_CHANNELS + 1) * ANCHORS].fill(5.);
        let chosen = decode(&raw, &spec, 0.5, Some(&[false, true]));
        assert_eq!(chosen.len(), 4);
        for (hit, stride) in chosen.iter().zip([8., 16., 32.]) {
            assert_eq!(hit.class_id, 1);
            let edge = 1.5 * stride / EDGE;
            assert_eq!(hit.start_time, 0.);
            assert_eq!(hit.end_time, edge * spec.audio.window_size);
            assert_eq!(hit.high_freq, spec.audio.max_hz());
            assert_eq!(hit.low_freq, spec.audio.unit_to_hz(1. - edge));
        }
        assert_eq!(chosen[3].low_freq, spec.audio.f_min);
        assert_eq!(chosen[3].end_time, spec.audio.window_size);
        let all = decode(&raw, &spec, 0.5, None);
        assert_eq!(all.len(), WINDOW_LIMIT);
        assert!(all.iter().all(|d| d.class_id == 0));
        assert_eq!(extent(&raw, 1, 0), 7.5);
    }
}
