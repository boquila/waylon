use crate::{AudioConfig, Detection, ModelSpec, StreamWindow, event_iou};
use std::{cmp::Ordering, collections::HashMap, ops::Range};

pub(crate) mod yolo11;

pub(crate) const WINDOW_LIMIT: usize = 300;

/// How to assign the samples shared by two adjacent windows.
#[derive(Clone, Copy)]
pub(crate) enum Overlap {
    Keep,
    Frames(usize),
    Centers(usize),
}

impl Overlap {
    fn bounds(self, window: Range<usize>, last: bool, rate: u32) -> Option<[f32; 2]> {
        let shared = match self {
            Self::Keep => return None,
            Self::Frames(n) | Self::Centers(n) => n,
        };
        let start = window.start;
        if shared == 0 || (start == 0 && last) {
            return None;
        }
        // Both neighbors derive their cut from the same absolute sample.
        // Adding rounded timestamps can create a spurious short frame.
        let cut = |next: usize| {
            let t = ((next as f64 + 0.5 * shared as f64) / f64::from(rate)) as f32;
            // Keep frames inside the earlier window even if its f32 end
            // rounds down on a long recording.
            if matches!(self, Self::Frames(_)) {
                t.min((next + shared) as f32 / rate as f32)
            } else {
                t
            }
        };
        let left = if start == 0 { 0. } else { cut(start) };
        let right = if last {
            f32::INFINITY
        } else {
            cut(window.end - shared)
        };
        Some([left, right])
    }
}

/// Position of a model window and its share of any overlap. Frame scores
/// and detection centers use the same cuts in the original sample grid.
#[derive(Clone, Copy)]
pub(crate) struct Span {
    pub recording: usize,
    pub start_sample: usize,
    pub start: f32,
    pub end: f32,
    max_hz: f32,
    overlap_bounds: Option<[f32; 2]>,
    restricted: bool,
}

impl Span {
    pub fn new(
        recording: usize,
        window: StreamWindow<'_>,
        cfg: &AudioConfig,
        overlap: Overlap,
    ) -> Self {
        let start = window.start_sample;
        let end = start + window.valid_samples;
        let overlap_bounds = overlap.bounds(start..end, window.is_last, cfg.sample_rate);
        let nyquist = window.source_rate as f32 * 0.5;
        let partial = window.is_last
            && (window.valid_samples < window.samples.len()
                || window.end_time < end as f32 / cfg.sample_rate as f32);
        Self {
            recording,
            start_sample: start,
            start: window.start_time,
            end: window.end_time,
            max_hz: nyquist.min(cfg.max_hz()),
            overlap_bounds,
            restricted: partial || nyquist < cfg.max_hz() || overlap_bounds.is_some(),
        }
    }

    pub fn frame_bounds(&self) -> [f32; 2] {
        let [left, right] = self.overlap_bounds.unwrap_or([self.start, self.end]);
        [left, right.min(self.end)]
    }

    pub fn place(&self, event: &mut Detection) -> bool {
        event.start_time = (event.start_time + self.start).max(self.start);
        event.end_time = (event.end_time + self.start).min(self.end);
        event.high_freq = event.high_freq.min(self.max_hz);
        event.start_time < event.end_time
            && event.low_freq < event.high_freq
            && self.overlap_bounds.is_none_or(|[left, right]| {
                let center = (event.start_time + event.end_time) * 0.5;
                left <= center && center < right
            })
    }
}

/// Keep the same top-k as the exported single-window graph on a full input.
/// For cropped input, replace unusable peaks with the next eligible scores.
/// Only compute geometry as needed and allocate names for retained events.
pub(crate) fn ranked_peaks<K: Copy>(
    peaks: &mut [K],
    order: impl Fn(&K, &K) -> Ordering + Copy,
    names: &[String],
    limit: usize,
    span: Option<Span>,
    decode: impl Fn(K) -> Detection,
) -> Vec<Detection> {
    let count = peaks.len().min(limit);
    if peaks.len() > count {
        peaks.select_nth_unstable_by(count, order);
    }
    let (top, remaining) = peaks.split_at_mut(count);
    top.sort_unstable_by(order);
    let candidate = |&key: &K| {
        let mut event = decode(key);
        if span.is_some_and(|s| !s.place(&mut event)) {
            return None;
        }
        event.class_name = names[event.class_id].clone();
        Some(event)
    };
    let mut kept = Vec::with_capacity(count);
    kept.extend(top.iter().filter_map(candidate));
    if !remaining.is_empty() && kept.len() < limit && span.is_some_and(|s| s.restricted) {
        remaining.sort_unstable_by(order);
        kept.extend(
            remaining
                .iter()
                .filter_map(candidate)
                .take(limit - kept.len()),
        );
    }
    kept
}

/// Preserve ranking ties by class ID so CPU and GPU agree on all-zero logits.
pub(crate) fn ranked(
    scores: &[f32],
    limit: usize,
    threshold: f32,
    selected: Option<&[bool]>,
) -> Vec<usize> {
    let mut ids: Vec<_> = (0..scores.len())
        .filter(|&i| scores[i] >= threshold && selected.is_none_or(|mask| mask[i]))
        .collect();
    let cmp = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
    if ids.len() > limit {
        ids.select_nth_unstable_by(limit, cmp);
        ids.truncate(limit);
    }
    ids.sort_unstable_by(cmp);
    ids
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Raw window decoder for parity with the exported graph.
#[cfg(any(feature = "onnx", test))]
pub(crate) fn decode(
    data: &[f32],
    grid: [usize; 2],
    spec: &ModelSpec,
    threshold: f32,
    selected: Option<&[bool]>,
) -> Vec<Detection> {
    decode_window(data, grid, spec, threshold, selected, None)
}

pub(crate) fn decode_window(
    data: &[f32],
    grid: [usize; 2],
    spec: &ModelSpec,
    threshold: f32,
    selected: Option<&[bool]>,
    span: Option<Span>,
) -> Vec<Detection> {
    if spec.architecture.is_yolo11() {
        return yolo11::decode(data, spec, threshold, selected, span);
    }
    if spec.architecture == crate::ModelId::Net2d {
        return crate::models::net2d::decode_selected(
            data,
            &spec.class_names,
            &spec.audio,
            threshold,
            selected,
            span,
        );
    }
    // Stride-two center map. Offsets locate the center within a cell.
    // Width and height are predicted in log cell units.
    let [height, width] = grid;
    let plane = width * height;
    let classes = spec.class_names.len();
    let mut peaks = Vec::new();
    for class in 0..classes {
        if selected.is_some_and(|mask| !mask[class]) {
            continue;
        }
        let map = &data[class * plane..(class + 1) * plane];
        for (index, &logit) in map.iter().enumerate() {
            let confidence = sigmoid(logit);
            if confidence < threshold {
                continue;
            }
            let col = index % width;
            let row = index / width;
            let local_peak = (row.saturating_sub(1)..=(row + 1).min(height - 1)).all(|r| {
                (col.saturating_sub(1)..=(col + 1).min(width - 1)).all(|c| {
                    let neighbor = r * width + c;
                    map[neighbor] < logit || (map[neighbor] == logit && neighbor >= index)
                })
            });
            if local_peak {
                peaks.push((confidence, class, index));
            }
        }
    }
    let cfg = &spec.audio;
    let time_step = cfg.window_samples() as f32 / cfg.sample_rate as f32 / width as f32;
    let to_hz = |f: f32| cfg.unit_to_hz(f / height as f32);
    ranked_peaks(
        &mut peaks,
        |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)),
        &spec.class_names,
        WINDOW_LIMIT,
        span,
        |(confidence, class_id, index)| {
            let param = |channel: usize| data[(classes + channel) * plane + index];
            let t = (index % width) as f32 + sigmoid(param(0));
            let f = (index / width) as f32 + sigmoid(param(1));
            let dt = 0.5 * param(2).clamp(-10., 10.).exp();
            let df = 0.5 * param(3).clamp(-10., 10.).exp();
            Detection {
                confidence,
                class_id,
                class_name: String::new(),
                start_time: (t - dt) * time_step,
                end_time: (t + dt) * time_step,
                low_freq: to_hz(f - df),
                high_freq: to_hz(f + df),
            }
        },
    )
}

/// Only nearby windows can overlap. Bucket by class and start time to avoid
/// quadratic work in the length of a field recording.
pub(crate) fn nms(
    mut candidates: Vec<Detection>,
    threshold: f32,
    duration: f32,
    limit: Option<usize>,
) -> Vec<Detection> {
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Detection> = Vec::new();
    let mut buckets: HashMap<(usize, i64), Vec<usize>> = HashMap::new();
    for candidate in candidates {
        let slot = (candidate.start_time / duration).floor() as i64;
        let suppressed = (slot - 1..=slot + 1).any(|s| {
            buckets.get(&(candidate.class_id, s)).is_some_and(|ids| {
                ids.iter()
                    .any(|&i| event_iou(&candidate.event(), &kept[i].event()) > threshold)
            })
        });
        if !suppressed {
            buckets
                .entry((candidate.class_id, slot))
                .or_default()
                .push(kept.len());
            kept.push(candidate);
            if Some(kept.len()) == limit {
                break;
            }
        }
    }
    kept.sort_by(|a, b| {
        a.start_time
            .total_cmp(&b.start_time)
            .then(a.class_id.cmp(&b.class_id))
    });
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelId, ModelTask};

    fn span(cfg: &AudioConfig, source_rate: u32, valid: usize, trim: usize) -> Span {
        let samples = vec![0.; cfg.window_samples()];
        let window = StreamWindow {
            samples: &samples,
            start_sample: 0,
            valid_samples: valid,
            is_last: trim == 0,
            start_time: 0.,
            end_time: valid as f32 / cfg.sample_rate as f32,
            source_rate,
        };
        Span::new(0, window, cfg, Overlap::Centers(trim))
    }

    #[test]
    fn neighboring_frames_share_one_cut_when_the_end_rounds_down() {
        // Past 2^24, a one-sample overlap can have a midpoint that
        // rounds above the earlier window's f32 end timestamp.
        let overlap = Overlap::Frames(1);
        let start = 16_831_272;
        let end = start + 1;
        let before = overlap.bounds(end - 5120..end, false, 16_000).unwrap();
        let after = overlap.bounds(start..start + 5120, true, 16_000).unwrap();
        assert_eq!(before[1], end as f32 / 16_000.);
        assert_eq!(before[1], after[0]);
    }

    #[test]
    fn padded_tail_fits_at_the_sample_limit() {
        let cfg = AudioConfig::net2d();
        let samples = vec![0.; cfg.window_samples()];
        let valid = usize::MAX % samples.len();
        let start = usize::MAX - valid;
        let window = StreamWindow {
            samples: &samples,
            start_sample: start,
            valid_samples: valid,
            is_last: true,
            start_time: start as f32 / cfg.sample_rate as f32,
            end_time: usize::MAX as f32 / cfg.sample_rate as f32,
            source_rate: cfg.sample_rate,
        };
        assert!(Span::new(0, window, &cfg, Overlap::Keep).restricted);
    }

    #[test]
    fn peaks_in_padding_do_not_hide_quieter_real_audio() {
        let spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Detect, vec!["a".into()]);
        let mut logits = vec![0.; 5 * 1200];
        logits[..1200].fill(-20.);
        for i in (600..1200).step_by(2) {
            logits[i] = 8.;
        }
        logits[42] = 5.;
        let full = decode(&logits, [1, 1200], &spec, 0.2, None);
        assert_eq!(full.len(), WINDOW_LIMIT);
        assert!(full.iter().all(|hit| hit.confidence == sigmoid(8.)));
        let tail = span(&spec.audio, 16_000, 4_000, 0);
        let visible = decode_window(&logits, [1, 1200], &spec, 0.2, None, Some(tail));
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].confidence, sigmoid(5.));
        assert!(visible[0].end_time < tail.end);
    }

    #[test]
    fn net2d_ignores_out_of_band_peaks_and_keeps_grid_order_on_ties() {
        let spec = ModelSpec::new(ModelId::Net2d, ModelTask::Detect, vec!["a".into()]);
        let cfg = &spec.audio;
        let width = cfg.frames();
        let grid = [cfg.n_bins, width];
        let plane = cfg.n_bins * width;
        let mut raw = vec![0.; 4 * plane];
        raw[..plane].fill(-20.);
        raw[90 * width..90 * width + 51].fill(8.);
        raw[3 * width + 200] = 5.;
        raw[3 * width + 300] = 5.;
        raw[2 * plane..].fill(1.);
        let full = decode(&raw, grid, &spec, 0.2, None);
        assert_eq!(full.len(), 50);
        let low = span(cfg, 44_100, cfg.window_samples(), 0);
        assert!(full.iter().all(|hit| hit.low_freq >= low.max_hz));
        let visible = decode_window(&raw, grid, &spec, 0.2, None, Some(low));
        assert_eq!(visible.len(), 2);
        assert!(visible[0].start_time < visible[1].start_time);
        assert!(visible.iter().all(|hit| hit.high_freq <= low.max_hz));

        // Full-band inputs use the same cap as ONNX, even for zero extents.
        raw[2 * plane + 90 * width..2 * plane + 90 * width + 51].fill(0.);
        let full = span(cfg, cfg.sample_rate, cfg.window_samples(), 0);
        assert!(decode_window(&raw, grid, &spec, 0.2, None, Some(full)).is_empty());
    }

    #[test]
    fn yolo11_limits_each_window_after_assigning_its_overlap() {
        use yolo11::{ANCHORS, BINS, BOX_CHANNELS};
        let spec = ModelSpec::new(ModelId::Yolo11n, ModelTask::Detect, vec!["a".into()]);
        let cfg = &spec.audio;
        let mut raw = vec![-1000.; (BOX_CHANNELS + 1) * ANCHORS];
        for side in 0..4 {
            let first = (side * BINS + 1) * ANCHORS;
            raw[first..first + ANCHORS].fill(0.);
        }
        let scores = &mut raw[BOX_CHANNELS * ANCHORS..];
        for row in 0..32 {
            // 384 high-scoring anchors belong to the following window.
            scores[row * 32 + 20..row * 32 + 32].fill(8.);
        }
        scores[12] = 5.;
        let size = cfg.window_samples();
        let first = span(cfg, cfg.sample_rate, size, size * 3 / 4);
        let hits = decode_window(&raw, [1, ANCHORS], &spec, 0.2, None, Some(first));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].confidence, sigmoid(5.));
    }

    #[test]
    fn center_geometry_and_overlap() {
        let spec = ModelSpec::new(
            ModelId::TinyCnn,
            ModelTask::Detect,
            vec!["one".into(), "two".into()],
        );
        let mut logits = vec![0.0; 6 * 8];
        logits[..16].fill(-20.);
        logits[1] = 8.;
        logits[2] = 7.;
        logits[9] = 6.;
        let mut hits = decode(&logits, [2, 4], &spec, 0.2, None);
        assert_eq!(hits.len(), 2);
        let hit = hits[0].clone();
        assert_eq!((hit.start_time, hit.end_time), (0.25, 0.5));
        assert_eq!(hit.high_freq, spec.audio.unit_to_hz(0.5));
        assert_eq!(hit.low_freq, 0.);
        hits.push(hit);
        let hits = nms(hits, 0.4, 1., None);
        assert_eq!(hits.len(), 2);
        assert_ne!(hits[0].class_id, hits[1].class_id);
    }

    #[test]
    fn selected_peaks_compete_for_the_entire_window_limit() {
        let spec = ModelSpec::new(
            ModelId::TinyCnn,
            ModelTask::Detect,
            vec!["a".into(), "b".into()],
        );
        let mut logits = vec![0.0; 6 * 600];
        logits[..1200].fill(-20.);
        for i in (0..600).step_by(2) {
            logits[i] = 8.;
        }
        logits[610] = 6.;
        let events = decode(&logits, [1, 600], &spec, 0.2, Some(&[false, true]));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].class_id, 1);
        assert_eq!(events[0].confidence, sigmoid(6.));
    }

    #[test]
    fn ranked_ties_keep_lowest_id() {
        assert_eq!(ranked(&[0.4, 0.6, 0.4, 0.4], 2, 0.2, None), vec![1, 0]);
    }
}
