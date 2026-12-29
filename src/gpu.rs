use crate::{Device, Result};
use serde::Serialize;
use std::{fmt, sync::OnceLock};

#[cfg(not(any(target_os = "macos", target_family = "wasm")))]
pub(crate) mod graph;

/// GPU backends supported by Waylon's mixed-precision and patch operations.
pub(crate) fn backend(device: &Device) -> Option<&'static str> {
    use burn::backend::{CubeDevice, DispatchDevice};
    match device.as_dispatch() {
        DispatchDevice::Cube(CubeDevice::Wgpu(_)) => Some("burn-wgpu"),
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        DispatchDevice::Cube(CubeDevice::Cuda(_)) => Some("burn-cuda"),
        _ => None,
    }
}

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

/// Description from the active GPU adapter.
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

/// Initialize the first visible NVIDIA GPU. Use `CUDA_VISIBLE_DEVICES` to
/// select another device. Requires the `cuda` feature and the CUDA toolkit.
pub fn try_cuda_device() -> Result<(Device, GpuInfo)> {
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    {
        use anyhow::Context;

        // description() checks the driver and ordinal without creating a
        // compute server. CubeCL assumes a working driver once a kernel runs.
        let device = Device::cuda(0);
        let info = device
            .description()
            .context("no CUDA device found. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES")?;
        check_libdevice(std::env::var("CUDA_PATH").ok().as_deref())?;
        device
            .sync()
            .map_err(|e| anyhow::anyhow!("could not initialize CUDA ({e:?})"))?;
        Ok((
            device,
            GpuInfo {
                name: info.name,
                backend: "CUDA".into(),
                device_type: format!("{:?}", info.kind),
                driver: info.driver_version.unwrap_or_default(),
                software: false,
            },
        ))
    }
    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    anyhow::bail!("CUDA requires a Linux or Windows build with --features cuda")
}

// Mirror the NVPTX math linker in cubecl-llvm 0.12.0-pre.4. Check before
// starting expensive autotuning or asking a model to run its first kernel.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
fn check_libdevice(path: Option<&str>) -> Result<()> {
    use std::path::Path;
    let roots = ["/usr/local/cuda", "/opt/cuda", "/usr/lib/cuda", "/usr"];
    let root = path.map(Path::new).or_else(|| {
        roots
            .iter()
            .map(Path::new)
            .find(|p| p.join("nvvm/libdevice").is_dir())
    });
    anyhow::ensure!(
        root.is_some_and(|p| p.join("nvvm/libdevice/libdevice.10.bc").is_file()),
        "CUDA math library missing. Set CUDA_PATH to the toolkit containing nvvm/libdevice/libdevice.10.bc"
    );
    Ok(())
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
