use super::{
    TrainOptions,
    checkpoint::Trainer,
    data::{Batch, FrameLabels, Targets},
    distill::Teacher,
};
use crate::{ModelId, ModelSpec, ModelTask, Result, dataset::Event, models::Output};
use anyhow::{Context, ensure};
use burn::tensor::{
    Tensor, TensorData,
    activation::{log_sigmoid, log_softmax, sigmoid},
};

mod yolo11;

pub(super) fn loss(
    trainer: &Trainer,
    batch: Batch,
    spec: &ModelSpec,
    options: &TrainOptions,
    teacher: Option<&Teacher>,
) -> Result<Tensor<1>> {
    let net = &trainer.model;
    if let Some(target) = &trainer.target {
        return target.loss(net, batch.input);
    }
    if options.self_distill_after.is_some() {
        let aux = net
            .auxiliary
            .as_ref()
            .context("missing auxiliary training heads")?;
        return aux.loss(net, batch);
    }
    let teacher_input = teacher.map(|model| (model, batch.input.clone()));
    // Attention heads each need their own supervision. Fuse the logits once
    // for the teacher and deployment, while keeping each branch in the graph.
    let (output, branches) = if let Some(head) = &net.multihead {
        let (spatial, embedding) = if batch.encoded {
            let pooled = net.encoder.pool(batch.input.clone());
            (batch.input, pooled)
        } else {
            net.encoder.encode(batch.input)
        };
        let parts = head.branches(spatial, embedding);
        let logits = crate::models::efficientnet_v2::MultiHead::combine(parts.clone());
        (Output::Logits(logits), Some(parts))
    } else if batch.encoded {
        (net.forward_frozen(batch.input), None)
    } else {
        (net.forward(batch.input), None)
    };
    let additional = if let Some((teacher, input)) = teacher_input {
        let (Output::Logits(v) | Output::Embeddings(v)) = &output else {
            anyhow::bail!("distillation does not support dense outputs");
        };
        Some(teacher.loss(input, v.clone())?)
    } else {
        None
    };
    let objective = match (output, batch.targets) {
        (Output::Logits(logits), Targets::Labels(values)) => {
            let [windows, classes] = logits.dims();
            let target = Tensor::from_data(
                TensorData::new(values, [windows / options.bag_size, classes]),
                &logits.device(),
            );
            let criterion = |logits: Tensor<2>| {
                let logits = pool_bags(logits, options.bag_size);
                match spec.task {
                    ModelTask::Classify => {
                        -(target.clone() * log_softmax(logits, 1)).sum_dim(1).mean()
                    }
                    ModelTask::Tag if net.multihead.is_some() && !options.asymmetric => {
                        bce_focal(logits, target.clone())
                    }
                    ModelTask::Tag => {
                        binary_loss(logits, target.clone(), options.asymmetric).mean()
                    }
                    _ => unreachable!(),
                }
            };
            let mut value = if let Some(parts) = branches {
                let [a, b, c] = parts.map(criterion);
                (a + b + c) / 3.
            } else {
                criterion(logits)
            };
            if let Some(head) = &net.prototypes {
                value = value + head.orthogonality_loss();
            }
            Ok(value)
        }
        (Output::Frames(raw), Targets::Frames(frames)) => {
            let duration = spec.audio.window_samples() as f64 / f64::from(spec.audio.sample_rate);
            frame_loss(raw, &frames, duration, options.asymmetric)
        }
        (Output::Dense(raw), Targets::Events(events)) => match spec.architecture {
            ModelId::Net2d => onset(raw, &events, spec),
            id if id.is_yolo11() => yolo11::loss(raw, &events, spec),
            _ => dense(raw, &events, spec),
        },
        (Output::Embeddings(embedding), Targets::Pairs) => {
            contrastive(net.project(embedding)?, options.temperature)
        }
        _ => anyhow::bail!("training targets do not match {} output", spec.task),
    }?;
    Ok(if let Some(kd) = additional {
        let weight = options.teacher_weight;
        objective * (1. - weight) + kd * weight
    } else {
        objective
    })
}

// Each frame receives every label it intersects. The two partition points
// keep half-open edge ties identical to those used in frame AP.
fn frame_loss(
    logits: Tensor<3>,
    rows: &[FrameLabels],
    duration: f64,
    asymmetric: bool,
) -> Result<Tensor<1>> {
    let [batch, frames, classes] = logits.dims();
    ensure!(
        rows.len() == batch,
        "one interval list per training window is required"
    );
    let steps = batch * frames;
    let mut targets = vec![0f32; steps * classes];
    let mut mask = vec![0f32; steps];
    let edges: Vec<_> = (0..=frames)
        .map(|i| (duration * i as f64 / frames as f64) as f32)
        .collect();
    let mut count = 0;
    for (row, labels) in rows.iter().enumerate() {
        let [start, end] = labels.valid;
        if start >= end {
            continue;
        }
        let range = |start: f32, end: f32| {
            let first = edges[1..].partition_point(|&right| right <= start);
            let last = edges[..frames].partition_point(|&left| left < end);
            row * frames + first..row * frames + last
        };
        let valid = range(start, end);
        count += valid.len();
        mask[valid].fill(1.);
        for event in &labels.intervals {
            ensure!(event.class_id < classes, "unknown interval class ID");
            for step in range(event.start_time, event.end_time) {
                targets[step * classes + event.class_id] = 1.;
            }
        }
    }
    let device = logits.device();
    let y = Tensor::from_data(TensorData::new(targets, [steps, classes]), &device);
    let mask = Tensor::<2>::from_data(TensorData::new(mask, [steps, 1]), &device);
    let x = logits.reshape([steps, classes]);
    Ok((binary_loss(x, y, asymmetric) * mask).sum() / (count.max(1) * classes) as f32)
}

// Max pooling matches recording-level tag validation. Apply it in logit
// space to preserve stable BCE even when a sigmoid would round to 0 or 1.
// See [Wang et al.](https://arxiv.org/abs/1810.09050) for other pooling rules.
fn pool_bags(logits: Tensor<2>, size: usize) -> Tensor<2> {
    if size == 1 {
        return logits;
    }
    let [windows, classes] = logits.dims();
    let bags = windows / size;
    logits
        .reshape([bags, size, classes])
        .max_dim(1)
        .reshape([bags, classes])
}

/// Per-label loss before frame masking or reduction.
fn binary_loss(x: Tensor<2>, y: Tensor<2>, asymmetric: bool) -> Tensor<2> {
    if !asymmetric {
        return -(y.clone() * log_sigmoid(x.clone()) + (y.ones_like() - y) * log_sigmoid(-x));
    }

    // ASL (https://arxiv.org/abs/2009.14119). Shift easy negatives to
    // probability one. As in the authors' AsymmetricLoss, only differentiate
    // the log likelihood. Mixup interpolates both confidence and exponent.
    let p = sigmoid(x);
    let q = (1f32 - p.clone() + 0.05).clamp_max(1.);
    let negative = 1f32 - y.clone();
    let confidence = p.clone().detach() * y.clone() + q.clone().detach() * negative.clone();
    let gamma = y.clone() + negative.clone() * 4.;
    let weight = (1f32 - confidence).clamp_min(0.).powf(gamma);
    -(y * p.clamp_min(1e-8).log() + negative * q.log()) * weight
}

/// BCE plus sigmoid focal loss (gamma two). Weight the positive and negative
/// terms separately so a mixed label interpolates the two hard-label losses.
fn bce_focal(x: Tensor<2>, y: Tensor<2>) -> Tensor<1> {
    let p = sigmoid(x.clone());
    let pos = y.clone() * log_sigmoid(x.clone()) * ((p.ones_like() - p.clone()).square() + 1.);
    let neg = (y.ones_like() - y) * log_sigmoid(-x) * (p.square() + 1.);
    -(pos + neg).mean()
}

/// Normalized temperature-scaled cross entropy over 2N views. The paired
/// view has index i XOR 1. Remove only self-similarity from the denominator.
fn contrastive(z: Tensor<2>, temperature: f32) -> Result<Tensor<1>> {
    let n = z.dims()[0];
    ensure!(
        n >= 4 && n.is_multiple_of(2),
        "contrastive batches require at least two pairs"
    );
    let device = z.device();
    let scores = super::cosine_similarities(z) / temperature - Tensor::eye(n, &device) * 1e6;
    let mut pairs = vec![0f32; n * n];
    for i in 0..n {
        pairs[n * i + (i ^ 1)] = 1.;
    }
    let target = Tensor::from_data(TensorData::new(pairs, [n, n]), &device);
    Ok(-(target * log_softmax(scores, 1)).sum_dim(1).mean())
}

/// Place unit-valued peaks at integer target locations. The soft shoulders
/// reduce the penalty for near misses but are not extra positives.
fn gaussian(map: &mut [f32], grid: [usize; 2], center: [usize; 2], sigma: [f32; 2]) {
    draw_gaussian(map, grid, center, sigma, |_, _| {});
}

fn draw_gaussian(
    map: &mut [f32],
    [h, w]: [usize; 2],
    [f, t]: [usize; 2],
    [sf, st]: [f32; 2],
    mut visit: impl FnMut(usize, f32),
) {
    let rf = (3. * sf).ceil() as usize;
    let rt = (3. * st).ceil() as usize;
    for y in f.saturating_sub(rf)..=(f + rf).min(h - 1) {
        for x in t.saturating_sub(rt)..=(t + rt).min(w - 1) {
            let df = f.abs_diff(y) as f32 / sf;
            let dt = t.abs_diff(x) as f32 / st;
            let p = (-0.5 * (df * df + dt * dt)).exp();
            let i = y * w + x;
            map[i] = map[i].max(p);
            visit(i, p);
        }
    }
}

fn dense(raw: Tensor<4>, events: &[Vec<Event>], spec: &ModelSpec) -> Result<Tensor<1>> {
    let [batch, channels, h, w] = raw.dims();
    let classes = spec.class_names.len();
    let cfg = &spec.audio;
    ensure!(
        channels == classes + 4 && events.len() == batch,
        "invalid detection output"
    );
    let plane = h * w;
    let mut heat = vec![0f32; batch * classes * plane];
    let mut geometry = vec![0f32; batch * 4 * plane];
    let mut weights = vec![0f32; batch * 2 * plane];
    let mut owner = vec![0; plane];
    let mut centers = 0usize;
    for (b, labels) in events.iter().enumerate() {
        if labels.is_empty() {
            continue;
        }
        let target = &mut geometry[b * 4 * plane..(b + 1) * 4 * plane];
        let (offsets, sizes) = weights[b * 2 * plane..(b + 1) * 2 * plane].split_at_mut(plane);
        for (id, e) in labels.iter().enumerate() {
            let t0 = e.start_time / cfg.window_size * w as f32;
            let t1 = e.end_time / cfg.window_size * w as f32;
            let f0 = cfg.hz_to_unit(e.low_freq) * h as f32;
            let f1 = cfg.hz_to_unit(e.high_freq) * h as f32;
            let t = (t0 + t1) * 0.5;
            let f = (f0 + f1) * 0.5;
            let col = (t as usize).min(w - 1);
            let row = (f as usize).min(h - 1);
            let i = row * w + col;
            let base = (b * classes + e.class_id) * plane;
            let dt = (t1 - t0).max(0.01);
            let df = (f1 - f0).max(0.01);
            let [log_dt, log_df] = [dt.ln(), df.ln()];
            // CenterNet's dense_wh extends size supervision to nearby peaks.
            // https://github.com/xingyizhou/CenterNet/blob/master/src/lib/datasets/sample/ctdet.py#L115-L123
            // All classes share geometry. Preserve the first annotation on ties.
            let free = offsets[i] == 0.;
            draw_gaussian(
                &mut heat[base..base + plane],
                [h, w],
                [row, col],
                [(df / 6.).max(0.5), (dt / 6.).max(0.5)],
                |j, weight| {
                    if free && weight > sizes[j] {
                        sizes[j] = weight;
                        owner[j] = id;
                        target[2 * plane + j] = log_dt;
                        target[3 * plane + j] = log_df;
                    }
                },
            );
            // Fractional offsets locate a center only inside its own cell.
            if free {
                centers += 1;
                offsets[i] = 1.;
                target[i] = t - col as f32;
                target[plane + i] = f - row as f32;
            }
        }
        // Each event contributes one unit of size weight after overlap and
        // boundary clipping, regardless of its duration or bandwidth.
        let mut mass = vec![0f32; labels.len()];
        for (j, &weight) in sizes.iter().enumerate() {
            if weight > 0. {
                mass[owner[j]] += weight;
            }
        }
        for (j, weight) in sizes.iter_mut().enumerate() {
            if *weight > 0. {
                *weight /= mass[owner[j]];
            }
        }
    }
    let count = heat.iter().filter(|&&v| v == 1.).count().max(1) as f32;
    let device = raw.device();
    let target: Tensor<4> =
        Tensor::from_data(TensorData::new(heat, [batch, classes, h, w]), &device);
    // Broadcast each weight over its pair of time/frequency channels.
    let weights: Tensor<4> =
        Tensor::from_data(TensorData::new(weights, [batch, 2, 1, plane]), &device);
    let geometry: Tensor<4> =
        Tensor::from_data(TensorData::new(geometry, [batch, 4, h, w]), &device);
    let logits = raw.clone().narrow(1, 0, classes);
    let pos = target.clone().equal_elem(1.).float();
    let neg = (target.ones_like() - target).square().square();
    let p = sigmoid(logits.clone());
    let positives = pos * (p.ones_like() - p.clone()).square() * log_sigmoid(logits.clone());
    let negatives = neg * p.square() * log_sigmoid(-logits);
    let focal = -(positives + negatives).sum() / count;
    let offsets = sigmoid(raw.clone().narrow(1, classes, 2));
    let sizes = raw.narrow(1, classes + 2, 2);
    let distance = (Tensor::cat(vec![offsets, sizes], 1) - geometry).abs();
    let regression =
        (weights * distance.reshape([batch, 2, 2, plane])).sum() / centers.max(1) as f32;
    Ok(focal + regression)
}

/// Net2d uses a lower-left anchor, foreground/background softmax and raw
/// extents. Applying the compact center decoder here would shift every box.
fn onset(raw: Tensor<4>, events: &[Vec<Event>], spec: &ModelSpec) -> Result<Tensor<1>> {
    let [batch, channels, h, w] = raw.dims();
    let classes = spec.class_names.len();
    let cfg = &spec.audio;
    ensure!(
        channels == classes + 3 && events.len() == batch,
        "invalid onset output"
    );
    let plane = h * w;
    let mut heat = vec![0f32; batch * classes * plane];
    let mut size = vec![0f32; batch * 2 * plane];
    for (b, labels) in events.iter().enumerate() {
        for e in labels {
            let t = (e.start_time * w as f32 / cfg.window_size) as usize;
            let f = (cfg.hz_to_unit(e.low_freq) * h as f32) as usize;
            let [row, col] = [f.min(h - 1), t.min(w - 1)];
            let base = (b * classes + e.class_id) * plane;
            gaussian(&mut heat[base..base + plane], [h, w], [row, col], [2., 2.]);
            let i = b * 2 * plane + row * w + col;
            size[i] = (e.end_time - e.start_time) * w as f32 / cfg.window_size;
            size[i + plane] = (e.high_freq - e.low_freq) * h as f32 / (cfg.max_hz() - cfg.f_min);
        }
    }
    let device = raw.device();
    let target: Tensor<4> =
        Tensor::from_data(TensorData::new(heat, [batch, classes, h, w]), &device);
    let sizes: Tensor<4> = Tensor::from_data(TensorData::new(size, [batch, 2, h, w]), &device);
    let fg = burn::tensor::activation::softmax(raw.clone().narrow(1, 0, classes + 1), 1)
        .narrow(1, 0, classes);
    let object_target = target.clone().max_dim(1);
    let valid = object_target.clone().greater_elem(0.).float();
    let focal = |p: Tensor<4>, y: Tensor<4>, mask: Option<Tensor<4>>| {
        let pos = y.clone().equal_elem(1.).float();
        let count = pos.clone().sum().clamp_min(1.);
        let remain = p.ones_like() - p.clone();
        let neg = (y.ones_like() - y).square().square();
        let loglike = (p.clone() + 1e-5).log() * remain.clone().square() * pos
            + (remain + 1e-5).log() * p.square() * neg;
        let loglike = match mask {
            Some(m) => loglike * m,
            None => loglike,
        };
        -loglike.sum() / count
    };
    let objectness = focal(fg.clone().sum_dim(1).clamp(0., 1.), object_target, None);
    let class = focal(fg, target, Some(valid));
    let mask = sizes.clone().greater_elem(0.).float();
    let regression = ((raw.narrow(1, classes + 1, 2) - sizes).abs() * mask.clone()).sum()
        / mask.sum().clamp_min(1.);
    Ok(objectness + class * 2. + regression * 0.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn temporal_targets_preserve_overlaps_and_ignore_padding() -> Result<()> {
        use crate::dataset::Interval;
        let device = Device::flex().autodiff();
        let rows = [FrameLabels {
            valid: [0.2, 0.79],
            intervals: vec![
                Interval {
                    class_id: 0,
                    start_time: 0.2,
                    end_time: 0.6,
                },
                Interval {
                    class_id: 1,
                    start_time: 0.55,
                    end_time: 0.79,
                },
            ],
        }];
        for (asymmetric, expected, pos, neg) in [
            (false, std::f32::consts::LN_2, -1. / 12., 1. / 12.),
            (true, 0.2392207, -1. / 24., 0.003106534),
        ] {
            let logits = Tensor::<3>::zeros([1, 5, 2], &device).require_grad();
            let loss = frame_loss(logits.clone(), &rows, 1., asymmetric)?;
            assert!((loss.clone().into_scalar::<f32>() - expected).abs() < 1e-6);
            let grad = crate::predictor::values(logits.grad(&loss.backward()).unwrap())?;
            let target = [0., 0., pos, neg, pos, pos, neg, pos, 0., 0.];
            for (&value, want) in grad.iter().zip(target) {
                assert!((value - want).abs() < 1e-6, "{grad:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn asymmetric_loss_matches_pytorch_on_hard_soft_and_saturated_tags() -> Result<()> {
        // Alibaba-MIIL/ASL@8c9e0bd AsymmetricLoss() divided by the label count.
        let dev = Device::flex().autodiff();
        let logits = Tensor::from_data([[-4., -0.5, 1.3, 1.7], [-0.3, 2., -100., 100.]], &dev)
            .require_grad();
        let targets = Tensor::from_data([[0., 1., 0., 1.], [0.2, 0.7, 1., 0.]], &dev);
        let loss = binary_loss(logits.clone(), targets, true).mean();
        assert!((loss.clone().into_scalar::<f32>() - 2.748458).abs() < 1e-6);
        let grad = crate::predictor::values(logits.grad(&loss.backward()).unwrap())?;
        let expected = [
            0.,
            -0.04843195,
            0.02334728,
            -0.002982437,
            0.001249627,
            0.001586323,
            0.,
            0.,
        ];
        for (&actual, want) in grad.iter().zip(expected) {
            assert!((actual - want).abs() < 1e-6, "{grad:?}");
        }
        Ok(())
    }

    #[test]
    fn weak_labels_choose_independent_peaks_per_tag_and_recording() -> Result<()> {
        let device = Device::flex().autodiff();
        for asymmetric in [false, true] {
            let x = Tensor::from_data([[2., -1.], [-3., 1.], [1., -2.], [4., -4.]], &device)
                .require_grad();
            let pooled = pool_bags(x.clone(), 2);
            assert_eq!(crate::predictor::values(pooled.clone())?, [2., 1., 4., -2.]);
            let target = Tensor::from_data([[1., 1.], [0., 0.]], &device);
            let loss = binary_loss(pooled, target, asymmetric).mean();
            let grad = crate::predictor::values(x.grad(&loss.backward()).unwrap())?;
            assert!(grad[0] < 0. && grad[3] < 0. && grad[5] > 0. && grad[6] > 0.);
            assert_eq!([grad[1], grad[2], grad[4], grad[7]], [0.; 4]);
        }
        Ok(())
    }

    #[test]
    fn pairs_beat_mismatched_negatives() {
        let d = Device::flex();
        let a = [1., 0.];
        let b = [0., 1.];
        let good = contrastive(Tensor::from_data([a, a, b, b], &d), 0.2)
            .unwrap()
            .into_scalar::<f32>();
        let bad = contrastive(Tensor::from_data([a, b, a, b], &d), 0.2)
            .unwrap()
            .into_scalar::<f32>();
        assert!(good < 0.02 && bad > 5.);
    }

    #[test]
    fn empty_and_positive_dense_targets_backpropagate() {
        let d = Device::flex().autodiff();
        let spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Detect, vec!["pulse".into()]);
        let e = Event {
            class_id: 0,
            start_time: 0.,
            end_time: 0.25,
            low_freq: 0.,
            high_freq: 1000.,
        };
        for events in [vec![], vec![e]] {
            let x = Tensor::zeros([1, 5, 4, 8], &d).require_grad();
            let loss = dense(x.clone(), &[events], &spec).unwrap();
            assert!(loss.clone().into_scalar::<f32>().is_finite());
            let grad = x.grad(&loss.backward()).unwrap();
            let values = crate::predictor::values(grad).unwrap();
            assert!(values.iter().all(|v| v.is_finite()));
            assert!(values.iter().any(|&v| v != 0.));
        }
    }

    // At 16 cells/s and 1 kHz/cell, this peak lies at (1.25, 1.25).
    const SMALL: Event = Event {
        class_id: 0,
        start_time: 0.,
        end_time: 2.5 / 16.,
        low_freq: 0.,
        high_freq: 2500.,
    };
    const PLANE: usize = 8 * 16;

    fn dense_gradient(events: Vec<Event>) -> Vec<f32> {
        let d = Device::flex().autodiff();
        let mut spec = ModelSpec::new(
            ModelId::TinyCnn,
            ModelTask::Detect,
            vec!["a".into(), "b".into()],
        );
        spec.audio.scale = crate::features::FrequencyScale::Linear;
        let x = Tensor::zeros([1, 6, 8, 16], &d).require_grad();
        let value = dense(x.clone(), &[events], &spec).unwrap();
        crate::predictor::values(x.grad(&value.backward()).unwrap()).unwrap()
    }

    #[test]
    fn dense_sizes_balance_clipped_and_wide_kernels_with_sparse_offsets() {
        let large = Event {
            class_id: 1,
            start_time: 8. / 16.,
            end_time: 14.5 / 16.,
            low_freq: 1000.,
            high_freq: 7500.,
        };
        let grad = dense_gradient(vec![SMALL, large]);
        let small = 16 + 1;
        let big = 4 * 16 + 11;
        for offset in grad[2 * PLANE..4 * PLANE].as_chunks::<PLANE>().0 {
            assert_eq!(offset.iter().filter(|&&v| v != 0.).count(), 2);
            for i in [small, big] {
                assert!((offset[i] - 0.125).abs() < 1e-6);
            }
        }
        for size in grad[4 * PLANE..].as_chunks::<PLANE>().0 {
            // Both widths and heights exceed one cell, so their gradients are negative.
            let (mut left, mut right) = (0f32, 0f32);
            for row in size.as_chunks::<16>().0 {
                left -= row[..4].iter().sum::<f32>();
                right -= row[4..].iter().sum::<f32>();
            }
            assert!((left - 0.5).abs() < 1e-5 && (right - 0.5).abs() < 1e-5);
            assert!(size[small] < size[small + 1] && size[small + 1] < 0.);
            assert!(size[big] < size[big + 1] && size[big + 1] < 0.);
        }
    }

    #[test]
    fn strongest_kernel_owns_geometry_and_first_wins_ties_across_classes() {
        let narrow = Event {
            class_id: 1,
            start_time: 3. / 16.,
            end_time: 3.5 / 16.,
            ..SMALL
        };
        let grad = dense_gradient(vec![SMALL, narrow]);
        let width = &grad[4 * PLANE..5 * PLANE];
        // Equal sigmas. Cell 2 is equidistant, cell 3 belongs to the narrow event.
        assert!(width[16 + 2] < 0. && width[16 + 3] > 0.);

        let collision = Event {
            start_time: 1. / 16.,
            end_time: 1.5 / 16.,
            ..narrow
        };
        let both = dense_gradient(vec![SMALL, collision]);
        let single = dense_gradient(vec![SMALL]);
        assert!(both[PLANE + 17] < 0. && single[PLANE + 17] > 0.);
        assert_eq!(&both[2 * PLANE..], &single[2 * PLANE..]);
    }
}
