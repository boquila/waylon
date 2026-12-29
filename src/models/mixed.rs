//! Mixed-precision inference. Only learned projections and selected encoder
//! blocks change dtype. Keep normalization, public features and scores in FP32.

use super::{AudioNet, Encoder};
use crate::Result;
use anyhow::{bail, ensure};
use burn::{
    module::{Module, ModuleMapper, Param},
    tensor::{DType, Device, Tensor},
};

pub(super) fn half<M: Module>(module: &mut M) {
    struct Cast;
    impl ModuleMapper for Cast {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            param.map(|x| x.cast(DType::F16))
        }
    }
    *module = module.clone().map(&mut Cast);
}

impl AudioNet {
    pub(crate) fn prepare_fp16(&mut self, device: &Device) -> Result<()> {
        ensure!(
            crate::gpu::backend(device).is_some(),
            "FP16 inference requires WGPU or CUDA"
        );
        ensure!(
            device.supports_dtype(DType::F16),
            "this GPU does not support FP16 arithmetic"
        );
        match (&mut self.encoder, &mut self.prototypes, &mut self.multihead) {
            (Encoder::ast(model), _, _) => model.prepare_fp16()?,
            // Directions were normalized in FP32 when preparing inference.
            (_, Some(head), _) => half(&mut head.weight),
            (_, _, Some(head)) => head.prepare_fp16(),
            _ => bail!("FP16 EfficientNet inference requires a prototype or multi-head classifier"),
        }
        Ok(())
    }
}
