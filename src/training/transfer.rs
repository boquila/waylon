use super::BackboneTuning;
use crate::{ModelId, ModelSpec, Result, models::AudioNet};
use anyhow::ensure;
use burn::{
    module::{Module, ModuleVisitor, Param},
    nn::{Linear, conv::Conv2d},
    tensor::{IndexingUpdateOp, Int, Tensor, TensorData},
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
    let [dim, n] = head.weight.lazy_shape().dims();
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
    let device = head.weight.lazy_device();
    head.weight = Param::from_data(TensorData::new(weights, [dim, n]), &device);
    head.bias = Some(Param::from_data(TensorData::new(bias, [n]), &device));
}

fn remap<const D: usize>(
    dst: &mut Param<Tensor<D>>,
    src: &Param<Tensor<D>>,
    axis: usize,
    ids: &[Option<usize>],
) -> Result<()> {
    let shared = ids.iter().flatten().count();
    if shared == 0 {
        return Ok(());
    }
    // Validate before indexing. Some device kernels omit bounds checks.
    let mut shape = src.lazy_shape();
    let width = shape[axis];
    shape[axis] = ids.len();
    ensure!(
        shape == dst.lazy_shape() && ids.iter().flatten().all(|&i| i < width),
        "incompatible output head for class transfer"
    );
    // Gather only the shared classes on the device. Source prototype tables
    // can be hundreds of MB even when the new classifier has just two labels.
    let device = dst.lazy_device();
    let index = |v: Vec<i64>| Tensor::<1, Int>::from_data(TensorData::new(v, [shared]), &device);
    let mut weights = src.val();
    if !ids.iter().flatten().copied().eq(0..width) {
        let take = index(ids.iter().flatten().map(|&id| id as i64).collect());
        weights = weights.select(axis, take);
    }
    if shared != ids.len() {
        let put = index(
            ids.iter()
                .enumerate()
                .filter_map(|(i, id)| id.map(|_| i as i64))
                .collect(),
        );
        weights = dst
            .val()
            .select_assign(axis, put, weights, IndexingUpdateOp::Assign);
    }
    *dst = Param::from_tensor(weights.detach());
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
    // A temporal head takes channel vectors directly. It shares no dense
    // weights with an EfficientAT clip head, even when class names overlap.
    if net.classifier_hidden.is_some() == source.classifier_hidden.is_some()
        && let (Some(new), Some(prev)) = (&mut net.classifier, &source.classifier)
    {
        net.classifier_hidden = source.classifier_hidden;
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
            // Preparing a frozen cache calls valid(), which materializes lazy
            // weights. Initialize the random heads under the same seed even
            // when the cache is disabled or too small for this dataset.
            struct Initialize;
            impl ModuleVisitor for Initialize {
                fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                    if !param.is_initialized() {
                        drop(param.val());
                    }
                }
            }
            net.classifier_hidden.visit(&mut Initialize);
            net.prototypes.visit(&mut Initialize);
            net.multihead.visit(&mut Initialize);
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
    use crate::{Device, ModelId, ModelTask, predictor::values};

    #[test]
    fn unrelated_prototypes_stay_lazy_until_frozen_setup() -> Result<()> {
        let d = Device::flex().autodiff();
        let build = |name: &str| -> Result<_> {
            let mut spec =
                ModelSpec::new(ModelId::EfficientNetB0, ModelTask::Tag, vec![name.into()]);
            spec.prototypes = 4;
            Ok((spec.init(&d)?, spec))
        };
        let (old, before) = build("old")?;
        let original = old.prototypes.as_ref().unwrap().weight.clone();
        let (mut new, after) = build("new")?;
        transfer(&mut new, &after, old, &before)?;
        assert!(!original.is_initialized());
        assert!(!new.prototypes.as_ref().unwrap().weight.is_initialized());
        tune(&mut new, after.architecture, BackboneTuning::Frozen)?;
        assert!(new.prototypes.unwrap().weight.is_initialized());
        Ok(())
    }

    #[test]
    fn sparse_columns_remain_trainable_and_detached_from_source() -> Result<()> {
        let d = Device::flex().autodiff();
        let src = Param::<Tensor<2>>::from_data([[1., 2., 3., 4.], [5., 6., 7., 8.]], &d);
        let mut dst = Param::from_data([[10., 11., 12.], [13., 14., 15.]], &d);
        remap(&mut dst, &src, 1, &[Some(3), None, Some(1)])?;
        assert_eq!(values(dst.val())?, [4., 11., 2., 8., 14., 6.]);
        let grads = dst.val().sum().backward();
        assert_eq!(values(dst.val().grad(&grads).unwrap())?, [1.; 6]);
        assert!(src.val().grad(&grads).is_none());
        remap(&mut dst, &src, 1, &[Some(2), Some(3), Some(1)])?;
        assert_eq!(values(dst.val())?, [3., 4., 2., 7., 8., 6.]);
        assert!(remap(&mut dst, &src, 1, &[Some(4), None, None]).is_err());
        Ok(())
    }

    #[test]
    fn net2d_always_transfers_its_background_row() -> Result<()> {
        let d = Device::flex().autodiff();
        let old_spec = ModelSpec::new(ModelId::Net2d, ModelTask::Detect, vec!["old".into()]);
        let mut old = old_spec.init(&d)?;
        let classifier = &mut old.encoder.net2d.as_mut().unwrap().classifier;
        classifier.bias = Some(Param::from_data([-3., 5.], &d));
        let new_spec = ModelSpec::new(
            ModelId::Net2d,
            ModelTask::Detect,
            vec!["first".into(), "second".into()],
        );
        let mut new = new_spec.init(&d)?;
        transfer(&mut new, &new_spec, old, &old_spec)?;
        let classifier = &new.encoder.net2d.unwrap().classifier;
        assert_eq!(
            values(classifier.bias.as_ref().unwrap().val())?,
            [0., 0., 5.]
        );
        Ok(())
    }

    #[test]
    fn efficient_at_reuses_hidden_weights_only_between_compatible_heads() -> Result<()> {
        let device = Device::flex().autodiff();
        let create = |task, labels: [&str; 2]| -> Result<_> {
            let spec = ModelSpec::new(ModelId::Mn04, task, labels.map(String::from).to_vec());
            let mut net = spec.init(&device)?;
            seed_classifier(&mut net, &spec, 42);
            Ok((net, spec))
        };
        let (mut original, old) = create(ModelTask::Tag, ["low", "high"])?;
        original.classifier_hidden.as_mut().unwrap().bias =
            Some(Param::from_data([0.75; 512], &device));
        original.classifier.as_mut().unwrap().bias = Some(Param::from_data([-3., 5.], &device));
        let (mut net, new) = create(ModelTask::Classify, ["high", "low"])?;
        transfer(&mut net, &new, original, &old)?;
        let bias =
            |head: &Option<Linear>| values(head.as_ref().unwrap().bias.as_ref().unwrap().val());
        assert_eq!(bias(&net.classifier)?, [5., -3.]);
        assert_eq!(bias(&net.classifier_hidden)?, [0.75; 512]);

        let (mut frames, segment) = create(ModelTask::Segment, ["low", "high"])?;
        let initial = bias(&frames.classifier)?;
        transfer(&mut frames, &segment, net, &new)?;
        assert!(frames.classifier_hidden.is_none());
        assert_eq!(bias(&frames.classifier)?, initial);

        let (mut tagger, tag) = create(ModelTask::Tag, ["low", "high"])?;
        transfer(&mut tagger, &tag, frames, &segment)?;
        tune(&mut tagger, tag.architecture, BackboneTuning::Frozen)?;
        assert!(tagger.classifier_hidden.unwrap().weight.is_initialized());
        Ok(())
    }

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
