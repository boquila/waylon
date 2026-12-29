use super::{TrainOptions, data::Batch, distill::Teacher};
use crate::{
    ModelSpec, ModelTask, Result,
    dataset::Event,
    models::{AudioNet, Output},
};
use anyhow::ensure;
use burn::tensor::{
    Tensor, TensorData,
    activation::{log_sigmoid, log_softmax, sigmoid},
};

pub(super) fn loss(
    net: &AudioNet,
    batch: Batch,
    spec: &ModelSpec,
    options: &TrainOptions,
    teacher: Option<&Teacher>,
    epoch: usize,
) -> Result<Tensor<1>> {
    if let Some(warmup) = options.self_distill_after {
        let aux = net
            .auxiliary
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing auxiliary training heads"))?;
        return aux.loss(net, batch, epoch <= warmup);
    }
    let teacher_input = teacher.map(|_| batch.input.clone());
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
        let output = if let Some(head) = &net.prototypes {
            Output::Logits(head.forward(batch.input))
        } else {
            net.forward_embedding(batch.input.flatten(1, 3))
        };
        (output, None)
    } else {
        (net.forward(batch.input), None)
    };
    let additional = if let (Some(teacher), Some(input)) = (teacher, teacher_input) {
        let (Output::Logits(v) | Output::Embeddings(v)) = &output else {
            anyhow::bail!("distillation does not support detection");
        };
        Some(teacher.loss(input, v.clone())?)
    } else {
        None
    };
    let objective = match output {
        Output::Logits(logits) => {
            let target = Tensor::from_data(
                TensorData::new(batch.labels, logits.dims()),
                &logits.device(),
            );
            let criterion = |logits: Tensor<2>| match spec.task {
                ModelTask::Classify => -(target.clone() * log_softmax(logits, 1)).sum_dim(1).mean(),
                ModelTask::Tag if net.multihead.is_some() => bce_focal(logits, target.clone()),
                ModelTask::Tag => bce(logits, target.clone()),
                _ => unreachable!(),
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
        Output::Dense(raw) if spec.architecture == crate::ModelId::Net2d => {
            onset(raw, &batch.events, spec)
        }
        Output::Dense(raw) => dense(raw, &batch.events, spec),
        Output::Embeddings(embedding) => contrastive(net.project(embedding)?, options.temperature),
    }?;
    Ok(if let Some(kd) = additional {
        let weight = options.teacher_weight;
        objective * (1. - weight) + kd * weight
    } else {
        objective
    })
}

/// BCE with logits, stable at both extremes and valid for soft mixup labels.
fn bce(x: Tensor<2>, y: Tensor<2>) -> Tensor<1> {
    -(y.clone() * log_sigmoid(x.clone()) + (y.ones_like() - y) * log_sigmoid(-x)).mean()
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
    let norm = z.clone().square().sum_dim(1).clamp_min(1e-12).sqrt();
    let z = z / norm;
    let scores = z.clone().matmul(z.transpose()) / temperature - Tensor::eye(n, &device) * 1e6;
    let mut pairs = vec![0f32; n * n];
    for i in 0..n {
        pairs[n * i + (i ^ 1)] = 1.;
    }
    let target = Tensor::from_data(TensorData::new(pairs, [n, n]), &device);
    Ok(-(target * log_softmax(scores, 1)).sum_dim(1).mean())
}

/// Place unit-valued peaks at integer target locations. The soft shoulders
/// reduce the penalty for near misses but are not extra positives.
fn gaussian(map: &mut [f32], [h, w]: [usize; 2], [f, t]: [usize; 2], [sf, st]: [f32; 2]) {
    let rf = (3. * sf).ceil() as usize;
    let rt = (3. * st).ceil() as usize;
    for y in f.saturating_sub(rf)..=(f + rf).min(h - 1) {
        for x in t.saturating_sub(rt)..=(t + rt).min(w - 1) {
            let df = f.abs_diff(y) as f32 / sf;
            let dt = t.abs_diff(x) as f32 / st;
            let p = (-0.5 * (df * df + dt * dt)).exp();
            map[y * w + x] = map[y * w + x].max(p);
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
    let mut mask = vec![0f32; batch * plane];
    for (b, labels) in events.iter().enumerate() {
        for e in labels {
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
            gaussian(
                &mut heat[base..base + plane],
                [h, w],
                [row, col],
                [(df / 6.).max(0.5), (dt / 6.).max(0.5)],
            );
            // A shared regression vector at each center. Preserve the first
            // annotation on a collision rather than averaging unrelated boxes.
            if mask[b * plane + i] != 0. {
                continue;
            }
            mask[b * plane + i] = 1.;
            for (ch, value) in [t - col as f32, f - row as f32, dt.ln(), df.ln()]
                .into_iter()
                .enumerate()
            {
                geometry[(b * 4 + ch) * plane + i] = value;
            }
        }
    }
    let centers = mask.iter().sum::<f32>().max(1.);
    let count = heat.iter().filter(|&&v| v == 1.).count().max(1) as f32;
    let device = raw.device();
    let target: Tensor<4> =
        Tensor::from_data(TensorData::new(heat, [batch, classes, h, w]), &device);
    let valid: Tensor<4> = Tensor::from_data(TensorData::new(mask, [batch, 1, h, w]), &device);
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
    let regression = (valid * distance).sum() / centers;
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
    use crate::{Device, ModelId};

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
            assert!(values.iter().any(|&v| v != 0.));
        }
    }
}
