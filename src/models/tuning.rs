//! Freeze complete stages so normalization and dropout follow their weights.

use super::{Encoder, Variant, cnn6, efficientnet_dual, efficientnet_v2, mobilenet};
use crate::{ModelId, Result};
use anyhow::ensure;
use burn::module::Module;

impl ModelId {
    /// Number of encoder stages selectable by [`crate::training::BackboneTuning::Last`].
    /// Input normalization and the stem belong to the first stage. The last stage
    /// includes any final projection and pooling. Task heads always train.
    pub fn backbone_stages(self) -> usize {
        match self {
            Self::AstTiny | Self::AstBase => super::ast::DEPTH,
            Self::TinyCnn | Self::DsCnn | Self::ResNet => 3,
            Self::Cnn6 => cnn6::BLOCKS.len(),
            Self::MobileNetV1 => mobilenet::STAGES.len(),
            Self::Mn04 | Self::Mn10 | Self::Fmn04 | Self::Fmn10 => super::fmn::STAGES,
            Self::EfficientNetB0 | Self::EfficientNetB3 => Variant::B0.stages().1.len(),
            Self::EfficientNetV2S => efficientnet_v2::FUSED.len() + efficientnet_v2::STAGES.len(),
            Self::EfficientNetDual => efficientnet_dual::STAGES.len(),
            Self::Net2d => 7, // Three reductions, temporal context, three expansions.
            Self::Yolo11n | Self::Yolo11s => super::yolo11::STAGES,
        }
    }
}

impl Encoder {
    pub(crate) fn freeze_before_last(&mut self, id: ModelId, n: usize) -> Result<()> {
        let total = id.backbone_stages();
        ensure!(
            (1..=total).contains(&n),
            "{id} supports 1 to {total} trailing stages"
        );
        let count = total - n;
        if count == 0 {
            return Ok(());
        }
        // Freeze the prefix only. Unfreezing the tail would enable intentionally
        // fixed parameters such as MobileNet's batch normalization scale.
        if let Some(model) = &mut self.ast {
            model.freeze_first(count);
        } else if let Some(model) = &mut self.compact {
            model.freeze_first(count);
        } else if let Some(model) = &mut self.cnn6 {
            model.freeze_first(count);
        } else if let Some(model) = &mut self.fmn {
            model.freeze_first(count);
        } else if let Some(model) = &mut self.mobilenet {
            model.freeze_first(count);
        } else if let Some(model) = &mut self.efficientnet {
            let variant = if id == ModelId::EfficientNetB3 {
                Variant::B3
            } else {
                Variant::B0
            };
            model.freeze_first(variant, count);
        } else if let Some(model) = &mut self.efficientnet_v2 {
            model.freeze_first(count);
        } else if let Some(model) = &mut self.efficientnet_dual {
            model.freeze_first(count);
        } else if let Some(model) = &mut self.net2d {
            model.freeze_first(count);
        } else if let Some(model) = &mut self.yolo11 {
            model.freeze_first(count);
        }
        Ok(())
    }
}

pub(super) fn freeze<M: Module>(module: &mut M) {
    *module = module.clone().freeze();
}

pub(super) fn freeze_first<M: Module>(blocks: &mut [M], count: usize) {
    blocks[..count].iter_mut().for_each(freeze);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use burn::module::{Flag, ModuleVisitor, Param};

    #[derive(Default)]
    struct Flags {
        enabled: usize,
        disabled: usize,
    }

    impl ModuleVisitor for Flags {
        fn visit_flag(&mut self, flag: &Param<Flag>) {
            if flag.is_enabled() {
                self.enabled += 1;
            } else {
                self.disabled += 1;
            }
        }
    }

    #[test]
    fn folded_batch_norm_preserves_dropout_and_survives_reload() -> Result<()> {
        use crate::{ModelSpec, ModelTask};
        let ad = Device::flex().autodiff();
        for (id, norms, dropout) in [
            (ModelId::EfficientNetB0, 49, 16),
            (ModelId::EfficientNetB3, 78, 26),
            (ModelId::EfficientNetDual, 36, 17),
            (ModelId::EfficientNetV2S, 110, 30),
        ] {
            let mut spec = ModelSpec::new(id, ModelTask::Embeddings, vec![]);
            let legacy = serde_json::to_value(&spec)?;
            assert!(legacy.get("folded_batch_norm").is_none());
            assert_eq!(serde_json::from_value::<ModelSpec>(legacy)?, spec);
            spec.folded_batch_norm = true;
            let saved = serde_json::to_vec(&spec)?;
            let restored: ModelSpec = serde_json::from_slice(&saved)?;
            let mut flags = Flags::default();
            restored.init(&ad)?.encoder.visit(&mut flags);
            assert_eq!(flags.disabled, norms, "{id}");
            assert_eq!(flags.enabled, dropout, "{id}");
        }
        Ok(())
    }

    #[test]
    fn last_stage_only_keeps_its_normalizations_and_dropout_enabled() -> Result<()> {
        // Visit flags without materializing the large convolution kernels.
        let ad = Device::flex().autodiff();
        for (id, enabled) in [
            (ModelId::TinyCnn, 1),
            (ModelId::DsCnn, 2),
            (ModelId::ResNet, 3),
            (ModelId::Cnn6, 3), // Last BN, the block's dropout and the final dropout.
            (ModelId::MobileNetV1, 4),
            (ModelId::EfficientNetB0, 5),
            (ModelId::EfficientNetB3, 9),
            (ModelId::EfficientNetV2S, 61),
            (ModelId::EfficientNetDual, 15),
            (ModelId::Net2d, 0), // Only the three downsampling layers contain BN.
        ] {
            let mut encoder = Encoder::new(id, [64, 96], 2, &ad);
            assert!(encoder.freeze_before_last(id, 0).is_err());
            assert!(
                encoder
                    .freeze_before_last(id, id.backbone_stages() + 1)
                    .is_err()
            );
            encoder.freeze_before_last(id, 1)?;
            let mut flags = Flags::default();
            encoder.visit(&mut flags);
            assert_eq!(flags.enabled, enabled, "{id}");
            assert!(flags.disabled > 0, "{id}");
        }
        Ok(())
    }
}
