use crate::{Device, Result};
use serde::Serialize;
use std::{fmt, sync::OnceLock};

/// Description from the active WGPU adapter.
#[derive(Clone, Debug, Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub software: bool,
}

impl fmt::Display for GpuInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = if self.software {
            "software adapter"
        } else {
            &self.device_type
        };
        write!(f, "{} ({}, {kind})", self.name, self.backend)
    }
}

/// Initialize the default adapter once. Software adapters are identified in
/// the result, so tests can run on a CPU Vulkan implementation.
pub fn try_wgpu_device() -> Result<(Device, GpuInfo)> {
    static DEVICE: OnceLock<std::result::Result<(Device, GpuInfo), String>> = OnceLock::new();
    DEVICE.get_or_init(open).clone().map_err(anyhow::Error::msg)
}

#[cfg(not(target_family = "wasm"))]
fn open() -> std::result::Result<(Device, GpuInfo), String> {
    use burn::tensor::wgpu::wgpu::DeviceType;
    let (device, setup) = Device::wgpu_options()
        .init_with_setup()
        .map_err(|e| format!("could not initialize WGPU adapter ({e:?})"))?;
    let info = setup.adapter.get_info();
    Ok((
        device,
        GpuInfo {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver,
            software: info.device_type == DeviceType::Cpu,
        },
    ))
}

#[cfg(target_family = "wasm")]
fn open() -> std::result::Result<(Device, GpuInfo), String> {
    let device = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    Ok((
        device,
        GpuInfo {
            name: "WebGPU".into(),
            backend: "WebGPU".into(),
            device_type: "Browser".into(),
            driver: String::new(),
            software: false,
        },
    ))
}

/// Open the default WGPU device explicitly. CPU constructors always select Flex.
pub fn default_wgpu_device() -> (Device, String) {
    match try_wgpu_device() {
        Ok((device, info)) => (device, info.to_string()),
        Err(_) => {
            let device = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
            let name = format!("{device:?}");
            (device, name)
        }
    }
}
