use super::*;
use burn::tensor::Distribution;

#[test]
fn inferno_uses_upper_left_high_frequency_and_clips_both_ends() {
    let input = Tensor::from_data(
        [[[[0.5, 0.499, -0.1], [1., 1.1, 1. / 256.]]]],
        &Device::flex(),
    );
    let pixels = colorize(input, palette(&Device::flex()));
    assert_eq!(pixels.dims(), [1, 3, 2, 3]);
    let rgb = pixels.permute([0, 2, 3, 1]).into_data();
    let expected = [255, 255, 1, 128, 127, 0]
        .into_iter()
        .flat_map(|i| INFERNO[i].map(|v| f32::from(v) / 255.))
        .collect::<Vec<_>>();
    assert_eq!(rgb.try_to_vec::<f32>().unwrap(), expected);
}

#[test]
fn head_preserves_dfl_channels_then_unactivated_classes() {
    let d = Device::flex();
    let mut head = Detect::new(8, 8, 2, 8, &d);
    head.classifier.bias = Some(Param::from_data([-3., 4.], &d));
    let out = head.forward(Tensor::zeros([2, 8, 3, 4], &d));
    assert_eq!(out.dims(), [2, 66, 1, 12]);
    let scores = out.into_data().try_to_vec::<f32>().unwrap();
    for row in scores.as_chunks::<{ 66 * 12 }>().0 {
        assert!(row[..64 * 12].iter().all(|&x| x == 2.));
        assert_eq!(row[64 * 12..65 * 12], [-3.; 12]);
        assert_eq!(row[65 * 12..], [4.; 12]);
    }
}

#[cfg(feature = "training")]
#[test]
fn both_detection_branches_receive_gradients() {
    let d = Device::flex().autodiff();
    let head = Detect::new(8, 8, 2, 8, &d);
    let x = Tensor::random([2, 8, 4, 4], Distribution::Default, &d).require_grad();
    let grads = head.forward(x.clone()).square().mean().backward();
    for tensor in [x, head.bbox.weight.val(), head.classifier.weight.val()] {
        let value = tensor
            .grad(&grads)
            .unwrap()
            .abs()
            .sum()
            .into_scalar::<f32>();
        assert!(value.is_finite() && value > 0.);
    }
}

#[cfg(feature = "training")]
#[test]
fn transfer_matches_labels_and_preserves_every_compatible_stage() -> crate::Result<()> {
    let d = Device::flex().autodiff();
    let mut source = Yolo11::new(ModelId::Yolo11n, 2, &d);
    for head in &mut source.model_23 {
        head.classifier.bias = Some(Param::from_data([1., 2.], &d));
    }
    let mut model = Yolo11::new(ModelId::Yolo11n, 3, &d);
    model.transfer_from(source, &[Some(1), None, Some(0)])?;
    for head in &model.model_23 {
        let bias = head.classifier.bias.as_ref().unwrap().val().into_data();
        let values = bias.as_slice::<f32>().unwrap();
        assert_eq!([values[0], values[2]], [2., 1.]);
        assert!(values[1] < 0.);
    }

    // At 80 classes the n scale needs a wider classification tower.
    let mut target = Yolo11::new(ModelId::Yolo11n, 80, &d);
    let backbone = model.model_0.bn.gamma.id;
    let regressor = model.model_23[1].bbox.weight.id;
    let depthwise = model.model_23[1].cls_conv[0].bn.gamma.id;
    target.transfer_from(model, &[None; 80])?;
    assert_eq!(target.model_0.bn.gamma.id, backbone);
    assert_eq!(target.model_23[1].bbox.weight.id, regressor);
    assert_eq!(target.model_23[1].cls_conv[0].bn.gamma.id, depthwise);
    assert_eq!(target.model_23[1].classifier.weight.dims(), [80, 80, 1, 1]);
    target.freeze_first(STAGES - 1);
    assert!(!target.model_0.bn.training.is_enabled());
    assert!(target.model_17.bn.training.is_enabled());
    target.freeze_first(STAGES);
    assert!(!target.model_17.bn.training.is_enabled());
    assert!(target.model_23[1].bbox.weight.is_require_grad());
    assert!(target.model_23[1].cls_conv[0].bn.training.is_enabled());
    Ok(())
}

#[test]
#[ignore = "runs both full 256 x 256 detection graphs"]
fn full_spectrogram_grids_and_folded_predictions() {
    use super::fold::Fold;
    let d = Device::flex();
    let x = Tensor::random([1, 1, 256, 256], Distribution::Default, &d);
    for id in [ModelId::Yolo11n, ModelId::Yolo11s] {
        let mut model = Yolo11::new(id, 3, &d);
        let (raw, grid) = model.forward(x.clone());
        assert_eq!(raw.dims(), [1, 67, 1, 1344]);
        assert_eq!(grid.dims(), [1, id.embedding_dim(), 8, 8]);
        model.fold();
        let (folded, features) = model.forward(x.clone());
        assert!((raw - folded).abs().max().into_scalar::<f32>() < 1e-4);
        assert!((grid - features).abs().max().into_scalar::<f32>() < 1e-4);
    }
}
