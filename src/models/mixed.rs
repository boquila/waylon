//! Mixed-precision inference. Only learned projections and selected encoder
//! blocks change dtype. Keep normalization, public features and scores in FP32.

use super::AudioNet;
use crate::Result;
use anyhow::ensure;
use burn::{
    backend::{CubeDevice, DispatchDevice},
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
            matches!(
                device.as_dispatch(),
                DispatchDevice::Cube(CubeDevice::Wgpu(_))
            ),
            "FP16 inference requires WGPU"
        );
        ensure!(
            device.supports_dtype(DType::F16),
            "this WGPU device does not support FP16 arithmetic"
        );
        if let Some(ast) = &mut self.encoder.ast {
            return ast.prepare_fp16();
        }
        ensure!(
            self.prototypes.is_some() || self.multihead.is_some(),
            "FP16 EfficientNet inference requires a prototype or multi-head classifier"
        );
        if let Some(head) = &mut self.prototypes {
            // Directions were normalized in FP32 when preparing inference.
            half(&mut head.weight);
        }
        if let Some(head) = &mut self.multihead {
            head.prepare_fp16();
        }
        Ok(())
    }
}
