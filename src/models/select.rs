//! Project independent output columns once, before repeated inference.

use super::{AudioNet, PrototypeHead};
use burn::{
    nn::Linear,
    tensor::{Device, Int, Tensor, TensorData},
};

fn indices(order: &[usize], width: usize, device: &Device) -> Tensor<1, Int> {
    // Some GPU gather kernels assume valid indices.
    assert!(!order.is_empty() && order.iter().all(|&id| id < width));
    let ids = order.iter().map(|&id| id as i64).collect();
    Tensor::from_data(TensorData::new(ids, [order.len()]), device)
}

pub(super) fn linear<const N: usize>(layers: [&mut Linear; N], order: &[usize]) {
    let weight = &layers[0].weight;
    let ids = indices(order, weight.lazy_shape()[1], &weight.lazy_device());
    for head in layers {
        head.weight = head.weight.clone().map(|w| w.select(1, ids.clone()));
        head.bias = head
            .bias
            .take()
            .map(|b| b.map(|x| x.select(0, ids.clone())));
    }
}

impl PrototypeHead {
    pub(super) fn select_classes(&mut self, order: &[usize]) {
        let [classes, count] = self.scale.dims();
        let channels = self.weight.dims()[0];
        let ids = indices(order, classes, &self.weight.lazy_device());
        // All directions belonging to one class occupy adjacent columns.
        self.weight = self.weight.clone().map(|w| {
            w.reshape([channels, classes, count])
                .select(1, ids.clone())
                .reshape([channels, order.len() * count])
        });
        self.scale = self.scale.clone().map(|x| x.select(0, ids.clone()));
        self.bias = self.bias.clone().map(|x| x.select(0, ids));
    }
}

impl AudioNet {
    /// Keep the requested logits in order. A smaller softmax changes the
    /// denominator, so only teachers may project a classification head.
    pub(crate) fn select_classes(&mut self, order: &[usize]) {
        if let Some(head) = &mut self.classifier {
            linear([head], order);
        } else if let Some(head) = &mut self.prototypes {
            head.select_classes(order);
        } else if let Some(head) = &mut self.multihead {
            head.select_classes(order);
        } else {
            unreachable!("class selection requires a clip or frame classifier");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelId, ModelTask, Result, models::Output};
    use burn::{module::Param, tensor::Distribution};

    fn check(full: Tensor<2>, selected: Tensor<2>) {
        let ids = Tensor::from_data([2, 0], &full.device());
        let expected = full.select(1, ids);
        assert_eq!(selected.dims(), expected.dims());
        let error = (expected - selected).abs().max().into_scalar::<f32>();
        assert!(error < 1e-5, "{error}");
    }

    #[test]
    fn linear_preserves_normalized_and_hidden_logits() -> Result<()> {
        let d = Device::flex();
        for id in [ModelId::TinyCnn, ModelId::AstTiny, ModelId::Mn04] {
            let mut net = AudioNet::new(id, ModelTask::Tag, 3, id.default_input_size(), 0, &d)?;
            let x = Tensor::random([2, id.embedding_dim()], Distribution::Default, &d);
            let logits = |model: &AudioNet| match model.forward_embedding(x.clone()) {
                Output::Logits(x) => x,
                _ => panic!("missing classifier"),
            };
            let full = logits(&net);
            net.select_classes(&[2, 0]);
            check(full, logits(&net));
        }
        Ok(())
    }

    #[test]
    fn temporal_projection_preserves_every_frame() -> Result<()> {
        let d = Device::flex();
        let id = ModelId::TinyCnn;
        let mut net = AudioNet::new(id, ModelTask::Segment, 3, [32, 32], 0, &d)?;
        let grid = Tensor::random([2, id.embedding_dim() / 4, 4, 5], Distribution::Default, &d);
        let logits = |model: &AudioNet| match model.frame_logits(grid.clone()) {
            Output::Frames(x) => x.flatten(0, 1),
            _ => panic!("missing frame head"),
        };
        let full = logits(&net);
        net.select_classes(&[2, 0]);
        check(full, logits(&net));
        Ok(())
    }

    #[test]
    fn remapping_keeps_each_class_prototypes_together() -> Result<()> {
        let d = Device::flex();
        let id = ModelId::EfficientNetB0;
        let mut model = AudioNet::new(id, ModelTask::Tag, 3, id.default_input_size(), 2, &d)?;
        let head = model.prototypes.as_mut().unwrap();
        let channels = id.embedding_dim();
        let mut columns = vec![0f32; channels * 6];
        for (i, value) in columns[..12].iter_mut().enumerate() {
            *value = i as f32;
        }
        head.weight = Param::from_data(TensorData::new(columns, [channels, 6]), &d);
        head.scale = Param::from_data([[1., 2.], [3., 4.], [5., 6.]], &d);
        head.bias = Param::from_data([7., 8., 9.], &d);
        let grid = Tensor::random([2, channels, 2, 3], Distribution::Default, &d);
        let full = head.forward(grid.clone());
        model.select_classes(&[2, 0]);
        let head = model.prototypes.unwrap();
        check(full, head.forward(grid));
        assert_eq!(head.weight.dims(), [channels, 4]);
        let rows = head.weight.val().narrow(0, 0, 2).into_data();
        assert_eq!(
            rows.try_to_vec::<f32>().unwrap(),
            [4., 5., 0., 1., 10., 11., 6., 7.]
        );
        assert_eq!(
            head.scale.val().into_data().try_to_vec::<f32>().unwrap(),
            [5., 6., 1., 2.]
        );
        assert_eq!(
            head.bias.val().into_data().try_to_vec::<f32>().unwrap(),
            [9., 7.]
        );
        Ok(())
    }
}
