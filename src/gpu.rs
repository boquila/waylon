use crate::{Device, Result};
use serde::Serialize;
use std::{fmt, sync::OnceLock};

#[cfg(not(any(target_os = "macos", target_family = "wasm")))]
pub(crate) mod graph;

struct Adapter {
    device: Device,
    info: GpuInfo,
    #[cfg(not(any(target_os = "macos", target_family = "wasm")))]
    setup: burn::tensor::wgpu::WgpuSetup,
}

fn adapter() -> Result<&'static Adapter> {
    static DEVICE: OnceLock<Result<Adapter, String>> = OnceLock::new();
    DEVICE
        .get_or_init(open)
        .as_ref()
        .map_err(|e| anyhow::Error::msg(e.clone()))
}

#[cfg(not(any(target_os = "macos", target_family = "wasm")))]
fn setup() -> Result<burn::tensor::wgpu::WgpuSetup> {
    Ok(adapter()?.setup.clone())
}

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
    let adapter = adapter()?;
    Ok((adapter.device.clone(), adapter.info.clone()))
}

#[cfg(not(target_family = "wasm"))]
fn open() -> Result<Adapter, String> {
    use burn::tensor::wgpu::wgpu::DeviceType;
    let (device, setup) = Device::wgpu_options()
        .init_with_setup()
        .map_err(|e| format!("could not initialize WGPU adapter ({e:?})"))?;
    let info = setup.adapter.get_info();
    Ok(Adapter {
        device,
        #[cfg(not(target_os = "macos"))]
        setup,
        info: GpuInfo {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver,
            software: info.device_type == DeviceType::Cpu,
        },
    })
}

#[cfg(target_family = "wasm")]
fn open() -> Result<Adapter, String> {
    let device = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    Ok(Adapter {
        device,
        info: GpuInfo {
            name: "WebGPU".into(),
            backend: "WebGPU".into(),
            device_type: "Browser".into(),
            driver: String::new(),
            software: false,
        },
    })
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
