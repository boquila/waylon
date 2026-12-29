//! Task-aligned assignment, complete IoU and distribution focal loss.
//! Matches Montgomery's YOLO11 objective on a fixed three-level audio grid.
//! See the [assigner](https://github.com/ultralytics/ultralytics/blob/v8.4.84/ultralytics/utils/tal.py)
//! and [loss](https://github.com/ultralytics/ultralytics/blob/v8.4.84/ultralytics/utils/loss.py).

use crate::{
    ModelSpec, Result,
    dataset::Event,
    postprocess::yolo11::{ANCHORS, Anchor, BINS, BOX_CHANNELS, EDGE},
    predictor::values,
};
use anyhow::ensure;
use burn::tensor::{
    Device, Int, Tensor, TensorData,
    activation::{log_sigmoid, log_softmax, sigmoid, softmax},
};

const TOP_K: usize = 10;
const ANGLE_WEIGHT: f64 = 4. / (std::f64::consts::PI * std::f64::consts::PI);

#[derive(Clone, Copy)]
struct Target {
    class: usize,
    bounds: [f32; 4],
    /// Channel in the detached predictions. Only annotated classes cross to the host.
    channel: usize,
}

impl Target {
    fn new(event: &Event, spec: &ModelSpec, classes: &[usize]) -> Self {
        let cfg = &spec.audio;
        Self {
            class: event.class_id,
            bounds: [
                event.start_time / cfg.window_size * EDGE,
                (1. - cfg.hz_to_unit(event.high_freq)) * EDGE,
                event.end_time / cfg.window_size * EDGE,
                (1. - cfg.hz_to_unit(event.low_freq)) * EDGE,
            ],
            channel: 4 + classes
                .binary_search(&event.class_id)
                .expect("annotated class"),
        }
    }

    /// Enlarge sub-stride *candidate regions* only. The regression target
    /// stays at its original width and height, even for brief chirps.
    fn contains(self, a: Anchor) -> bool {
        let [l, t, r, b] = self.bounds;
        let inside = |start: f32, end: f32, point: f32| {
            let width = if end - start < 8. { 16. } else { end - start };
            (2. * point - start - end).abs() < width
        };
        inside(l, r, a.x) && inside(t, b, a.y)
    }

    fn distances(self, a: Anchor) -> [f32; 4] {
        let [l, t, r, b] = self.bounds;
        [a.x - l, a.y - t, r - a.x, b - a.y].map(|d| d / a.stride)
    }

    fn overlap(self, [x, y, u, v]: [f32; 4]) -> f32 {
        let [l, t, r, b] = self.bounds;
        let area = (u.min(r) - x.max(l)).max(0.) * (v.min(b) - y.max(t)).max(0.);
        let (w, h) = (u - x, v - y + 1e-7);
        let (tw, th) = (r - l, b - t + 1e-7);
        let iou = area / (w * h + tw * th - area + 1e-7);
        let delta = ((x + u - l - r).powi(2) + (y + v - t - b).powi(2)) * 0.25;
        let diagonal = (u.max(r) - x.min(l)).powi(2) + (v.max(b) - y.min(t)).powi(2) + 1e-7;
        let angle = ANGLE_WEIGHT as f32 * ((tw / th).atan() - (w / h).atan()).powi(2);
        (iou - delta / diagonal - angle * angle / (1. - iou + angle + 1e-7)).max(0.)
    }
}

#[derive(Clone, Copy)]
struct Match {
    index: usize,
    label: usize,
    score: f32,
    overlap: f32,
}

fn assign(targets: &[Target], predictions: &[f32]) -> Vec<Match> {
    let candidate = |label: usize, index: usize| {
        let a = Anchor::at(index);
        let target = targets[label];
        if !target.contains(a) {
            return None;
        }
        let channel = |k| predictions[k * ANCHORS + index];
        let overlap = target.overlap(a.bounds(std::array::from_fn(channel)));
        let score = channel(target.channel).sqrt() * overlap.powi(6);
        (score > 0.).then_some(Match {
            index,
            label,
            score,
            overlap,
        })
    };
    let mut matches = Vec::new();
    let mut top = Vec::<Match>::with_capacity(TOP_K);
    for label in 0..targets.len() {
        for m in (0..ANCHORS).filter_map(|i| candidate(label, i)) {
            let pos = top.partition_point(|other| other.score >= m.score);
            if pos < TOP_K {
                if top.len() == TOP_K {
                    top.pop();
                }
                top.insert(pos, m);
            }
        }
        matches.append(&mut top);
    }
    // At contested anchors the largest overlap wins, even when the anchor
    // fell outside that target's original top ten.
    matches.sort_unstable_by_key(|m| m.index);
    for group in matches.chunk_by_mut(|a, b| a.index == b.index) {
        if group.len() > 1 {
            let index = group[0].index;
            for m in (0..targets.len()).filter_map(|id| candidate(id, index)) {
                if m.overlap > group[0].overlap
                    || (m.overlap == group[0].overlap && m.label < group[0].label)
                {
                    group[0] = m;
                }
            }
        }
    }
    matches.dedup_by_key(|m| m.index);
    let mut maxima = vec![(0f32, 0f32); targets.len()];
    for m in &matches {
        let (score, overlap) = &mut maxima[m.label];
        *score = score.max(m.score);
        *overlap = overlap.max(m.overlap);
    }
    for m in &mut matches {
        let (score, overlap) = maxima[m.label];
        m.score *= overlap / (score + 1e-9);
    }
    matches
}

fn indices(v: Vec<i64>, device: &Device) -> Tensor<1, Int> {
    let n = v.len();
    Tensor::from_data(TensorData::new(v, [n]), device)
}

pub(super) fn loss(raw: Tensor<4>, events: &[Vec<Event>], spec: &ModelSpec) -> Result<Tensor<1>> {
    let batch = events.len();
    let classes = spec.class_names.len();
    let width = BOX_CHANNELS + classes;
    ensure!(
        raw.dims() == [batch, width, 1, ANCHORS],
        "invalid YOLO11 detector output"
    );
    let device = raw.device();
    let raw = raw.reshape([batch, width, ANCHORS]);
    let scores = raw.clone().narrow(1, BOX_CHANNELS, classes);
    let negative_loss = -log_sigmoid(-scores.clone()).sum();
    let mut active: Vec<_> = events.iter().flatten().map(|e| e.class_id).collect();
    if active.is_empty() {
        return Ok(negative_loss * 0.5);
    }
    active.sort_unstable();
    active.dedup();

    let logits = raw.narrow(1, 0, BOX_CHANNELS);
    let bins = Tensor::<1>::from_data(std::array::from_fn::<_, BINS, _>(|i| i as f32), &device);
    let distribution = softmax(logits.clone().reshape([batch, 4, BINS, ANCHORS]), 2);
    let distances = (distribution * bins.reshape([1, 1, BINS, 1]))
        .sum_dim(2)
        .reshape([batch, 4, ANCHORS]);
    let selected = indices(active.iter().map(|&i| i as i64).collect(), &device);
    let probs = sigmoid(scores.clone().detach().select(1, selected));
    let host = values(Tensor::cat(vec![distances.clone().detach(), probs], 1))?;

    let mut anchors = Vec::new();
    let mut positives = Vec::new();
    let mut weights = Vec::new();
    let mut offsets = Vec::new();
    let mut dfl = Vec::new();
    let row = (4 + active.len()) * ANCHORS;
    for (b, (events, predictions)) in events.iter().zip(host.chunks_exact(row)).enumerate() {
        let targets = events
            .iter()
            .map(|e| Target::new(e, spec, &active))
            .collect::<Vec<_>>();
        for matched in assign(&targets, predictions) {
            let target = targets[matched.label];
            let i = matched.index;
            anchors.push((b * ANCHORS + i) as i64);
            positives.push(((b * classes + target.class) * ANCHORS + i) as i64);
            weights.push(matched.score);
            for distance in target.distances(Anchor::at(i)) {
                offsets.push(distance);
                // Distribute each continuous edge target between its neighboring bins.
                let d = distance.clamp(0., BINS as f32 - 1.01);
                let mut distribution = [0f32; BINS];
                distribution[d as usize] = 1. - d.fract();
                distribution[d as usize + 1] = d.fract();
                dfl.extend(distribution);
            }
        }
    }
    let count = anchors.len();
    if count == 0 {
        return Ok(negative_loss * 0.5);
    }
    let sum = weights.iter().sum::<f32>().max(1.);
    let weights = Tensor::<1>::from_data(TensorData::new(weights, [count]), &device);
    // BCE(z,t) = softplus(z) - t*z. Avoid a dense batch × class × anchor target.
    let matched = scores
        .reshape([batch * classes * ANCHORS])
        .select(0, indices(positives, &device));
    let bce = negative_loss - (matched * weights.clone()).sum();
    let ix = indices(anchors, &device);
    let gather = |v: Tensor<3>, c| {
        v.swap_dims(1, 2)
            .reshape([batch * ANCHORS, c])
            .select(0, ix.clone())
    };
    let pred = gather(distances, 4);
    let truth = Tensor::from_data(TensorData::new(offsets, [count, 4]), &device);
    let loc = ((-complete_iou(pred, truth) + 1.) * weights.clone()).sum();
    let shape = [count, 4, BINS];
    let logits = gather(logits, BOX_CHANNELS).reshape(shape);
    let target = Tensor::from_data(TensorData::new(dfl, shape), &device);
    let dfl = -(log_softmax(logits, 2) * target * weights.reshape([count, 1, 1])).sum() * 0.25;
    Ok((bce * 0.5 + loc * 7.5 + dfl * 1.5) / sum)
}

/// Both tensors hold [left, top, right, bottom] distances from the same
/// anchor. Express intersection and enclosure through absolute differences
/// to split gradients equally at coincident edges, matching PyTorch.
fn complete_iou(pred: Tensor<2>, truth: Tensor<2>) -> Tensor<1> {
    let split = |v: Tensor<2>| (v.clone().narrow(1, 0, 2), v.narrow(1, 2, 2));
    let (a, b) = split(pred);
    let (c, d) = split(truth);
    let left = a.clone() - c.clone();
    let right = b.clone() - d.clone();
    let center = (left.clone() - right.clone()) * 0.5;
    let gaps = left.abs() + right.abs();
    let p = a + b;
    let t = c + d;
    let total = p.clone() + t.clone();
    let size = ((total.clone() - gaps.clone()) * 0.5).clamp_min(0.);
    let area = size.clone().narrow(1, 0, 1) * size.narrow(1, 1, 1);
    let dimensions = |v: Tensor<2>| (v.clone().narrow(1, 0, 1), v.narrow(1, 1, 1) + 1e-7);
    let (w, h) = dimensions(p);
    let (tw, th) = dimensions(t);
    let iou = area.clone() / (w.clone() * h.clone() + tw.clone() * th.clone() - area + 1e-7);
    let diagonal = ((total + gaps) * 0.5).square().sum_dim(1) + 1e-7;
    let angle = (tw.atan2(th) - w.atan2(h)).square() * ANGLE_WEIGHT;
    let alpha = (angle.clone() / (-iou.clone() + 1. + angle.clone() + 1e-7)).detach();
    (iou - center.square().sum_dim(1) / diagonal - alpha * angle).flatten(0, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelId, ModelTask};

    fn spec() -> ModelSpec {
        ModelSpec::new(
            ModelId::Yolo11n,
            ModelTask::Detect,
            vec!["a".into(), "b".into(), "c".into()],
        )
    }

    fn check_loss(device: Device) -> Result<()> {
        // Ultralytics 8.4.117 v8DetectionLoss with gains 7.5, 0.5, 1.5.
        // Compare its normalized loss (before the batch multiplier) and
        // gradients on overlapping boxes, an edge, a thin call and silence.
        let spec = spec();
        let event = |class_id, [l, t, r, b]: [f32; 4]| Event {
            class_id,
            start_time: l / EDGE * spec.audio.window_size,
            end_time: r / EDGE * spec.audio.window_size,
            low_freq: spec.audio.unit_to_hz(1. - b / EDGE),
            high_freq: spec.audio.unit_to_hz(1. - t / EDGE),
        };
        let events = [
            vec![
                event(2, [64., 80., 144., 137.]),
                event(0, [81., 94., 175., 153.]),
            ],
            vec![
                event(2, [0., 16., 36., 64.]),
                event(2, [128., 134., 224., 140.]),
            ],
            vec![],
        ];
        let width = BOX_CHANNELS + 3;
        let data = (0..3 * width * ANCHORS)
            .map(|i| {
                let ch = i / ANCHORS % width;
                let bias = if ch < BOX_CHANNELS {
                    (ch % BINS) as f32 * 0.25
                } else {
                    4.
                };
                ((i * 73 + 19) % 199) as f32 / 50. - 2. - bias
            })
            .collect::<Vec<_>>();
        let x = Tensor::from_data(
            TensorData::new(data, [3, width, 1, ANCHORS]),
            &device.autodiff(),
        )
        .require_grad();
        let value = loss(x.clone(), &events, &spec)?;
        let actual = value.clone().into_scalar::<f32>();
        assert!((actual - 47.550_663).abs() < 5e-4, "{actual}");
        let gradient = values(x.grad(&value.backward()).unwrap())?;
        assert!(gradient.iter().all(|v| v.is_finite()));
        for (b, i, expected) in [
            (
                0,
                461,
                [
                    0.06699709,
                    -0.04912852,
                    -0.05537208,
                    -0.037217025,
                    0.00614037,
                    -0.07580309,
                ],
            ),
            (
                1,
                96,
                [
                    -0.03052672,
                    -0.02468096,
                    0.05989528,
                    -0.005046911,
                    0.00274367,
                    -0.04796904,
                ],
            ),
            (2, 177, [0., 0., 0., 0., 0.00025507, 0.00031137]),
        ] {
            for (ch, target) in [0, 16, 32, 49, 64, 66].into_iter().zip(expected) {
                let observed = gradient[(b * width + ch) * ANCHORS + i];
                assert!(
                    (observed - target).abs() < 1e-5,
                    "batch {b} anchor {i} channel {ch}, {observed} vs {target}"
                );
            }
        }
        let norm = gradient
            .iter()
            .map(|x| f64::from(*x).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 0.62767547).abs() < 1e-5, "{norm}");
        Ok(())
    }

    #[test]
    fn objective_and_gradients_match_pytorch() -> Result<()> {
        check_loss(Device::flex())
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_objective_and_gradients_match_pytorch() -> Result<()> {
        check_loss(crate::default_wgpu_device().0)
    }

    #[test]
    fn background_updates_only_class_scores() -> Result<()> {
        let ad = Device::flex().autodiff();
        let x = Tensor::<4>::full([1, BOX_CHANNELS + 3, 1, ANCHORS], 20., &ad).require_grad();
        let grad = x
            .grad(&loss(x.clone(), &[vec![]], &spec())?.backward())
            .unwrap();
        let gradient = values(grad)?;
        let (boxes, classes) = gradient.split_at(BOX_CHANNELS * ANCHORS);
        assert!(boxes.iter().all(|&x| x == 0.));
        assert!(classes.iter().all(|&x| (x - 0.5).abs() < 1e-6));
        Ok(())
    }
}
