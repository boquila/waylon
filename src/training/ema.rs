//! On-device moving averages for deployment and self-supervision.

use crate::{Result, models::AudioNet};
use anyhow::ensure;
use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    optim::GradientsParams,
    tensor::Tensor,
};

pub(super) struct Ema(pub AudioNet);

impl Ema {
    /// Take the initial copy after lazy parameter initialization. The validation
    /// view flushes running statistics into independent, non-autodiff buffers.
    /// Keep prototype directions unfused until the inference snapshot.
    pub fn new(model: &AudioNet) -> Self {
        Self(model.valid().for_inference())
    }

    /// One update per optimizer step, including after gradient accumulation.
    /// The checkpoint's optimizer step count also resumes the decay schedule.
    pub fn update(&mut self, model: &AudioNet, step: usize) -> Result<()> {
        let previous = std::mem::replace(self, Self::new(model));
        let decay = (0.9999 * (1. - (-(step as f64) / 2000.).exp())) as f32;
        self.0 = blend(previous.0, &self.0, decay, false)?;
        Ok(())
    }
}

pub(super) fn snapshot(model: &AudioNet, ema: Option<&Ema>) -> AudioNet {
    ema.map_or(model, |average| &average.0).inference_snapshot()
}

/// Self-supervised targets estimate their own normalization statistics.
pub(super) fn update_trainable<M: Module>(target: &mut M, online: &M, decay: f32) -> Result<()> {
    *target = blend(target.clone(), online, decay, true)?;
    Ok(())
}

fn blend<M: Module>(previous: M, online: &M, decay: f32, trainable_only: bool) -> Result<M> {
    let mut blend = Blend {
        current: GradientsParams::new(),
        decay,
        trainable_only,
        mismatch: false,
    };
    online.visit(&mut blend);
    let result = previous.map(&mut blend);
    ensure!(
        !blend.mismatch && blend.current.is_empty(),
        "EMA parameter identities or shapes differ from the live model"
    );
    Ok(result)
}

// Pair weights by Burn parameter ID, including batch normalization buffers.
// GradientsParams stores tensors of different ranks without copying to the CPU.
struct Blend {
    current: GradientsParams,
    decay: f32,
    trainable_only: bool,
    mismatch: bool,
}

impl ModuleVisitor for Blend {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.current.register(param.id, param.val());
    }
}

impl ModuleMapper for Blend {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(now) = self.current.remove::<D>(param.id) else {
            self.mismatch = true;
            return param;
        };
        if now.dims() != param.dims() {
            self.mismatch = true;
            return param;
        }
        if self.trainable_only {
            if !now.is_require_grad() {
                return param;
            }
            let now = now.set_require_grad(false);
            return param.map(|old| old.clone() + (now - old) * (1. - self.decay));
        }
        // The difference is exactly zero for frozen parameters.
        param.map(|old| now.clone() + (old - now) * self.decay)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, ModelId, ModelTask};

    #[test]
    fn warm_decay_blends_on_the_inference_device() -> Result<()> {
        let ad = Device::flex().autodiff();
        let mut model = AudioNet::new(ModelId::TinyCnn, ModelTask::Classify, 2, [64, 100], 0, &ad)?;
        let head = model.classifier.as_mut().unwrap();
        head.weight = head.weight.clone().map(|w| w.zeros_like());
        let mut average = Ema::new(&model);
        let head = model.classifier.as_mut().unwrap();
        head.weight = head.weight.clone().map(|w| w.ones_like());

        average.update(&model, 2000)?;
        let weight = average.0.classifier.unwrap().weight.val();
        assert!(!weight.device().is_autodiff());
        let expected = 1. - 0.9999 * (1. - (-1_f64).exp());
        assert!((weight.mean().into_scalar::<f64>() - expected).abs() < 1e-5);
        Ok(())
    }
}
