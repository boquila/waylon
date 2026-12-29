use crate::{Detection, ModelSpec, event_iou};
use std::collections::HashMap;

pub(crate) mod yolo11;

pub(crate) const WINDOW_LIMIT: usize = 300;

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

/// Decode one stride-two center map. The two offsets locate the center within
/// a cell. Width and height are predicted in log cell units.
pub(crate) fn decode(
    data: &[f32],
    grid: [usize; 2],
    spec: &ModelSpec,
    threshold: f32,
    selected: Option<&[bool]>,
) -> Vec<Detection> {
    if spec.architecture.is_yolo11() {
        return yolo11::decode(data, spec, threshold, selected);
    }
    if spec.architecture == crate::ModelId::Net2d {
        return crate::models::net2d::decode_selected(
            data,
            &spec.class_names,
            &spec.audio,
            threshold,
            selected,
        );
    }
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
    peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
    let cfg = &spec.audio;
    let time_step = cfg.window_samples() as f32 / cfg.sample_rate as f32 / width as f32;
    let to_hz = |f: f32| cfg.unit_to_hz(f / height as f32);
    peaks
        .into_iter()
        .take(WINDOW_LIMIT)
        .map(|(confidence, class_id, index)| {
            let param = |channel: usize| data[(classes + channel) * plane + index];
            let t = (index % width) as f32 + sigmoid(param(0));
            let f = (index / width) as f32 + sigmoid(param(1));
            let dt = 0.5 * param(2).clamp(-10., 10.).exp();
            let df = 0.5 * param(3).clamp(-10., 10.).exp();
            Detection {
                confidence,
                class_id,
                class_name: spec.class_names[class_id].clone(),
                start_time: (t - dt) * time_step,
                end_time: (t + dt) * time_step,
                low_freq: to_hz(f - df),
                high_freq: to_hz(f + df),
            }
        })
        .collect()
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
