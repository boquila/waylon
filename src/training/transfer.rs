use super::BackboneTuning;
use crate::{ModelId, ModelSpec, Result, models::AudioNet, predictor::values};
use burn::{
    module::{Module, Param},
    nn::{Linear, conv::Conv2d},
    tensor::{Tensor, TensorData},
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// New class initialization is invariant to class order and to adding labels.
pub(super) fn seed_classifier(net: &mut AudioNet, spec: &ModelSpec, seed: u64) {
    let Some(head) = &mut net.classifier else {
        return;
    };
    let [dim, n] = head.weight.dims();
    let bound = (dim as f32).sqrt().recip();
    let mut weights = vec![0f32; dim * n];
    let mut bias = vec![0f32; n];
    for (column, label) in spec.class_names.iter().enumerate() {
        let hash = Sha256::new()
            .chain_update(seed.to_le_bytes())
            .chain_update(label.as_bytes())
            .finalize();
        let mut rng = ChaCha8Rng::from_seed(hash.into());
        for row in 0..dim {
            weights[row * n + column] = rng.random_range(-bound..bound);
        }
        bias[column] = rng.random_range(-bound..bound);
    }
    let device = head.weight.device();
    head.weight = Param::from_data(TensorData::new(weights, [dim, n]), &device);
    head.bias = Some(Param::from_data(TensorData::new(bias, [n]), &device));
}

fn remap<const D: usize>(
    dst: &mut Param<Tensor<D>>,
    src: &Param<Tensor<D>>,
    axis: usize,
    ids: &[Option<usize>],
) -> Result<()> {
    let shape = dst.dims();
    let old_shape = src.dims();
    let mut data = values(dst.val())?;
    let old = values(src.val())?;
    let stride: usize = shape[axis + 1..].iter().product();
    let group = shape[axis] * stride;
    let old_group = old_shape[axis] * stride;
    for (new_row, old_row) in data
        .chunks_exact_mut(group)
        .zip(old.chunks_exact(old_group))
    {
        for (i, id) in ids.iter().enumerate() {
            if let Some(j) = *id {
                new_row[i * stride..(i + 1) * stride]
                    .copy_from_slice(&old_row[j * stride..(j + 1) * stride]);
            }
        }
    }
    *dst = Param::from_data(TensorData::new(data, shape), &dst.device());
    Ok(())
}

pub(crate) fn linear(dst: &mut Linear, src: &Linear, ids: &[Option<usize>]) -> Result<()> {
    remap(&mut dst.weight, &src.weight, 1, ids)?;
    remap(
        dst.bias.as_mut().unwrap(),
        src.bias.as_ref().unwrap(),
        0,
        ids,
    )
}

pub(crate) fn conv(dst: &mut Conv2d, src: &Conv2d, ids: &[Option<usize>]) -> Result<()> {
    remap(&mut dst.weight, &src.weight, 0, ids)?;
    remap(
        dst.bias.as_mut().unwrap(),
        src.bias.as_ref().unwrap(),
        0,
        ids,
    )
}

/// Match by exact class name, never by the old integer index alone.
pub(super) fn transfer(
    net: &mut AudioNet,
    spec: &ModelSpec,
    source: AudioNet,
    old: &ModelSpec,
) -> Result<()> {
    let old_ids: HashMap<_, _> = old
        .class_names
        .iter()
        .enumerate()
        .map(|(i, name)| (name, i))
        .collect();
    let mut ids: Vec<_> = spec
        .class_names
        .iter()
        .map(|name| old_ids.get(name).copied())
        .collect();
    if let (Some(new), Some(prev)) = (&mut net.classifier, &source.classifier) {
        linear(new, prev, &ids)?;
        if net.classifier_norm.is_some() && source.classifier_norm.is_some() {
            net.classifier_norm = source.classifier_norm;
        }
    }
    if let (Some(new), Some(prev)) = (&mut net.multihead, &source.multihead) {
        new.transfer_from(prev, &ids)?;
    }
    if spec.prototypes == old.prototypes
        && let (Some(new), Some(prev)) = (&mut net.prototypes, &source.prototypes)
    {
        let p = spec.prototypes;
        let columns: Vec<_> = ids
            .iter()
            .flat_map(|id| (0..p).map(move |k| id.map(|i| i * p + k)))
            .collect();
        remap(&mut new.weight, &prev.weight, 1, &columns)?;
        remap(&mut new.scale, &prev.scale, 0, &ids)?;
        remap(&mut new.bias, &prev.bias, 0, &ids)?;
    }
    if let (Some(new), Some(mut prev)) = (&mut net.detector, source.detector) {
        conv(&mut new.heat, &prev.heat, &ids)?;
        std::mem::swap(&mut new.heat, &mut prev.heat);
        *new = prev;
    }
    let mut encoder = source.encoder;
    if let (Some(new), Some(previous)) = (&mut net.encoder.yolo11, encoder.yolo11.take()) {
        return new.transfer_from(*previous, &ids);
    }
    if let (Some(new), Some(prev)) = (&mut net.encoder.net2d, &mut encoder.net2d) {
        ids.push(Some(old.class_names.len())); // background
        conv(&mut new.classifier, &prev.classifier, &ids)?;
        std::mem::swap(&mut new.classifier, &mut prev.classifier);
    }
    net.encoder = encoder;
    Ok(())
}

pub(super) fn tune(net: &mut AudioNet, id: ModelId, mode: BackboneTuning) -> Result<()> {
    match mode {
        BackboneTuning::All => {}
        BackboneTuning::Last(n) => net.encoder.freeze_before_last(id, n)?,
        BackboneTuning::Frozen => {
            if let Some(model) = &mut net.encoder.yolo11 {
                model.freeze_first(id.backbone_stages());
                return Ok(());
            }
            net.encoder = net.encoder.clone().freeze();
            if let Some(model) = &mut net.encoder.net2d {
                model.classifier = model.classifier.clone().unfreeze();
                model.size = model.size.clone().unfreeze();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, ModelId, ModelTask};

    #[test]
    fn old_columns_follow_names_and_new_columns_depend_only_on_name_and_seed() {
        let build = |names: &[&str], seed| {
            let spec = ModelSpec::new(
                ModelId::TinyCnn,
                ModelTask::Classify,
                names.iter().map(|s| s.to_string()).collect(),
            );
            let mut net = spec.init(&Device::flex().autodiff()).unwrap();
            seed_classifier(&mut net, &spec, seed);
            (net, spec)
        };
        let (old, old_spec) = build(&["a", "b"], 12);
        let (mut new, new_spec) = build(&["b", "c", "a"], 34);
        let (single, _) = build(&["c"], 34);
        let column = |net: &AudioNet, i| {
            values(
                net.classifier
                    .as_ref()
                    .unwrap()
                    .weight
                    .val()
                    .narrow(1, i, 1),
            )
            .unwrap()
        };
        let a = column(&old, 0);
        let b = column(&old, 1);
        transfer(&mut new, &new_spec, old, &old_spec).unwrap();
        assert_eq!(column(&new, 0), b);
        assert_eq!(column(&new, 1), column(&single, 0));
        assert_eq!(column(&new, 2), a);
    }
}
