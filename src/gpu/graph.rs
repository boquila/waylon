//! Replay a repeated audio batch on a private Vulkan queue or an exclusive CUDA device.

use std::sync::{Mutex, OnceLock};

use anyhow::{Context, ensure};
use burn::{
    backend::{Backend, BackendGraph, Dispatch},
    module::Module,
    tensor::{DType, Tensor, TensorData},
};
use burn_fusion::custom::StreamId;
// Both Burn backends use Fusion<CubeBackend> for the shared CubeCL dispatch.
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu as FusedCube};
use cubecl::prelude::AddressType;

use crate::{
    Device, ModelTask, Result,
    models::{AudioNet, Output},
    predictor::{activated_data, forward_activated},
};

// CubeCL retains registered devices. Keep a single stream per backend and
// serialize uploads, capture, replay, host readback and destruction.
struct Runtime {
    device: Device,
    stream: StreamId,
    fallback: OnceLock<StreamId>,
    lock: Mutex<()>,
}

pub(crate) fn prepare() -> Result<()> {
    Runtime::get().map(|_| ())
}

impl Runtime {
    fn get() -> Result<&'static Self> {
        static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();
        RUNTIME
            .get_or_init(|| {
                private_device()
                    .map(Self::new)
                    .map_err(|e| format!("{e:#}"))
            })
            .as_ref()
            .map_err(|e| anyhow::Error::msg(e.clone()))
    }

    fn new(device: Device) -> Self {
        Self {
            device,
            stream: StreamId::allocate(),
            fallback: OnceLock::new(),
            lock: Mutex::new(()),
        }
    }

    fn with<T>(&self, f: impl FnOnce(&Device) -> T) -> T {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.stream.executes(|| f(&self.device))
    }

    fn eager<T>(&self, f: impl FnOnce(&Device) -> T) -> T {
        self.fallback
            .get()
            .unwrap_or(&self.stream)
            .executes(|| f(&self.device))
    }
}

fn private_device() -> Result<Device> {
    use burn::tensor::wgpu::{WgpuSetup, wgpu};
    use cubecl::future::reader::read_sync;

    // Honor the caller's adapter selection without capturing any work from
    // the public WGPU device or queue.
    let setup = super::setup()?;
    ensure!(
        setup.backend == wgpu::Backend::Vulkan,
        "graph replay requires Vulkan"
    );
    let (device, queue) = read_sync(cubecl::wgpu::vulkan::try_request_vulkan_device(
        &setup.adapter,
    ))
    .map_err(|e| anyhow::anyhow!("{e:?}"))?
    .context("Vulkan device unavailable")?;
    Device::wgpu_options()
        .memory_config(burn_wgpu::MemoryConfiguration::ExclusivePages)
        .setup(WgpuSetup {
            device,
            queue,
            ..setup
        })
        .init()
        .map_err(|e| anyhow::anyhow!("{e:?}"))
}

pub(crate) struct Session {
    runtime: &'static Runtime,
    state: Mutex<Option<Box<State>>>,
}

struct State {
    recording: Option<Recording>,
    model: AudioNet,
    previous: Option<Key>,
    failed: Option<Key>,
    replays: u64,
}

impl Session {
    pub(crate) fn new(host: &AudioNet, fp16: bool) -> Result<Self> {
        Self::on(Runtime::get()?, host, fp16)
    }

    /// # Safety
    /// The caller must prevent all other work on this CUDA device in the same
    /// process until the session and every shared reference to it are dropped.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    pub(crate) unsafe fn new_cuda(host: &AudioNet, fp16: bool) -> Result<Self> {
        static RUNTIME: OnceLock<Runtime> = OnceLock::new();
        let (device, _) = super::try_cuda_device()?;
        Self::on(RUNTIME.get_or_init(|| Runtime::new(device)), host, fp16)
    }

    fn on(runtime: &'static Runtime, host: &AudioNet, fp16: bool) -> Result<Self> {
        let model = runtime.with(|device| -> Result<_> {
            let mut model = host.clone().to_device(device);
            if fp16 {
                model.prepare_fp16(device)?;
            }
            device.sync()?;
            Ok(model)
        })?;
        Ok(Self::from_model(runtime, model))
    }

    // Captured commands bind the output weights and shape. Give projected
    // columns their own capture while sharing the runtime and encoder tensors.
    pub(crate) fn select_classes(&self, ids: &[usize]) -> Self {
        self.with(|state| {
            let mut model = state.model.clone();
            model.select_classes(ids);
            Self::from_model(self.runtime, model)
        })
    }

    fn from_model(runtime: &'static Runtime, model: AudioNet) -> Self {
        Self {
            runtime,
            state: Mutex::new(Some(Box::new(State {
                recording: None,
                model,
                previous: None,
                failed: None,
                replays: 0,
            }))),
        }
    }

    fn with<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        self.runtime.with(|_| {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            f(state.as_deref_mut().expect("live GPU session"))
        })
    }

    pub(crate) fn forward(&self, input: TensorData, task: ModelTask) -> Result<TensorData> {
        let dims = dimensions(&input)?;
        self.with(|state| state.forward(self.runtime, input, Key { dims, task }))
    }

    pub(crate) fn patches(&self, input: TensorData) -> Result<(TensorData, TensorData)> {
        dimensions(&input)?;
        self.with(|state| {
            self.runtime.eager(|device| {
                let input = Tensor::from_data(input, device);
                let (spatial, features) = state.model.encoder.encode(input);
                Ok((spatial.try_into_data()?, features.try_into_data()?))
            })
        })
    }

    // Materialize any weight reads on the session's stream before unlocking.
    pub(crate) fn with_encoder<R>(&self, inspect: impl FnOnce(&crate::models::Encoder) -> R) -> R {
        self.with(|state| inspect(&state.model.encoder))
    }

    pub(crate) fn replays(&self) -> u64 {
        self.with(|state| state.replays)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.runtime.with(|device| {
            let _ = device.sync();
            let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
            drop(state.take());
            device.memory_cleanup();
            if let Some(stream) = self.runtime.fallback.get() {
                stream.executes(|| device.memory_cleanup());
            }
        });
    }
}

fn dimensions(input: &TensorData) -> Result<[usize; 4]> {
    let dims: [usize; 4] = input.shape().as_slice().try_into()?;
    ensure!(
        input.dtype() == DType::F32 && dims[1] == 1 && !dims.contains(&0),
        "expected float32 audio features [batch, 1, frequency, time]"
    );
    Ok(dims)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    dims: [usize; 4],
    task: ModelTask,
}

impl State {
    fn forward(
        &mut self,
        runtime: &Runtime,
        mut input: TensorData,
        key: Key,
    ) -> Result<TensorData> {
        let device = &runtime.device;
        // A single short tail batch must not displace the common batch size.
        let repeated = self.previous.replace(key) == Some(key);
        if let Some(recording) = &self.recording
            && recording.key == key
        {
            let (bytes, shape, dtype) = input.into_parts();
            let bytes = bytes.into_shared();
            let canvas = &recording.canvas;
            canvas.client.write(&canvas.handle, bytes.clone());
            if let Some(result) = recording.replay(device) {
                self.replays += 1;
                return Ok(result);
            }
            // Re-upload from host for eager fallback. A failed replay may have
            // partially executed and its output must never reach the caller.
            let sync = device.sync();
            self.recording = None;
            self.failed = Some(key);
            sync?;
            input = TensorData::try_from_bytes(bytes, shape, dtype)?;
        }

        if repeated && self.failed != Some(key) {
            self.recording = None;
            let tensor = canvas_input(input.clone(), key.dims, device)?;
            let forward = || forward_activated(&self.model, tensor.clone(), key.task);
            if let Some(recording) = Recording::new(device, key, tensor.clone(), forward) {
                // Recording does not execute the graph. The original feature
                // upload is already in its canvas for this first replay.
                if let Some(result) = recording.replay(device) {
                    self.recording = Some(recording);
                    self.replays += 1;
                    return Ok(result);
                }
                device.sync()?;
            }
            self.failed = Some(key);
            device.memory_cleanup();
        }
        // A rejected recording can invalidate CubeK's per-stream scratch
        // buffers. Isolate eager work only after a failure so normal operation
        // needs a single allocation pool, even for large batches.
        if self.failed == Some(key) {
            runtime.fallback.get_or_init(StreamId::allocate);
        }
        runtime.eager(|device| {
            let tensor = Tensor::from_data(input, device);
            activated_data(forward_activated(&self.model, tensor, key.task))
        })
    }
}

fn canvas_input(input: TensorData, dims: [usize; 4], device: &Device) -> Result<Tensor<4>> {
    // CUDA can pad every row to a pitch. Flatten before upload so a single
    // raw write can refresh the canvas. Recording::new verifies the layout.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    if super::backend(device) == Some("burn-cuda") {
        let (bytes, _, dtype) = input.into_parts();
        let flat = TensorData::try_from_bytes(bytes, [dims.iter().product::<usize>()], dtype)?;
        return Ok(Tensor::<1>::from_data(flat, device).reshape(dims));
    }
    debug_assert_eq!(input.shape().as_slice(), dims);
    Ok(Tensor::from_data(input, device))
}

struct Recording {
    graph: BackendGraph<Dispatch>,
    canvas: CubeTensor,
    output: Output,
    key: Key,
}

impl Recording {
    fn new(
        device: &Device,
        key: Key,
        input: Tensor<4>,
        forward: impl Fn() -> Output,
    ) -> Option<Self> {
        let x = input.try_into_primitive::<FusedCube>().ok()?;
        let mut canvas = x
            .client
            .clone()
            .resolve_tensor_float::<CubeBackend>(x)
            .ok()?;
        // Never issue a flat write across padded rows or tiled storage.
        if canvas.dtype != DType::F32
            || !canvas.is_contiguous()
            || canvas.meta.is_tiled()
            || !canvas.is_nonoverlapping()
            || canvas.required_address_type() != AddressType::U32
            || canvas.meta.shape().as_slice() != key.dims
        {
            return None;
        }
        // A flat CUDA upload can still carry alignment padding after the
        // final value. Limit the write handle to its contiguous payload.
        // Leave the full allocation and the graph's tensor views intact.
        if !canvas.is_contiguous_buffer() {
            if super::backend(device) != Some("burn-cuda") {
                return None;
            }
            let size = canvas
                .meta
                .shape()
                .num_elements()
                .checked_mul(size_of::<f32>())?;
            let padding = canvas.handle.size_in_used().checked_sub(size as u64)?;
            canvas.handle = canvas.handle.offset_end(padding);
        }
        let (graph, output) = capture(device, &forward)?;
        Some(Self {
            graph,
            canvas,
            output,
            key,
        })
    }

    fn replay(&self, device: &Device) -> Option<TensorData> {
        // SAFETY: Runtime::with owns the stream through synchronous readback.
        // Vulkan uses a private queue. Session::new_cuda requires exclusive
        // use of the CUDA device in this process. This recording pins the
        // input and output, the graph owns its intermediate pages, and State
        // keeps the same immutable weights live for the recording's lifetime.
        unsafe { Dispatch::graph_replay(device.as_dispatch(), &self.graph) }.ok()?;
        // CubeCL may defer the host copy until the first read of TensorData.
        // Own the result before releasing the stream lock. The next replay
        // writes the same output handle even when a caller kept this batch.
        let data = activated_data(self.output.clone()).ok()?;
        let shape = data.shape().clone();
        Some(TensorData::new(data.try_into_vec::<f32>().ok()?, shape))
    }
}

fn capture(
    device: &Device,
    forward: &impl Fn() -> Output,
) -> Option<(BackendGraph<Dispatch>, Output)> {
    // Always close a started plan, including on an unsupported operation.
    struct Close<'a>(Option<&'a Device>);
    impl Drop for Close<'_> {
        fn drop(&mut self) {
            if let Some(device) = self.0 {
                let _ = Dispatch::graph_stop_capture(device.as_dispatch());
            }
        }
    }
    let d = device.as_dispatch();
    Dispatch::graph_prepare(d).ok()?;
    let mut close = Close(Some(device));
    // Cold autotuning can change scratch allocations after the first plan.
    // WGPU reports that plan as settled even when capture needs another pass.
    let plan = || {
        // Keep the output live through the drain so fusion cannot elide it.
        let planned = forward();
        let result = Dispatch::graph_end_run(d);
        drop(planned);
        result.ok()
    };
    plan()?;
    Dispatch::graph_start_run(d).ok()?;
    if !plan()? {
        return None;
    }
    Dispatch::graph_start_capture(d).ok()?;
    let output = forward();
    close.0 = None;
    Some((Dispatch::graph_stop_capture(d).ok()?, output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ModelId,
        ModelTask::{Classify, Tag},
    };

    #[test]
    fn canvas_requires_mono_float_batches() {
        assert!(dimensions(&TensorData::new(vec![1f32; 4], [1, 1, 2, 2])).is_ok());
        assert!(dimensions(&TensorData::new(vec![1f32; 4], [1, 2, 2])).is_err());
        assert!(dimensions(&TensorData::new(vec![1f32; 4], [1, 2, 1, 2])).is_err());
        assert!(dimensions(&TensorData::new(vec![1i32; 4], [1, 1, 2, 2])).is_err());
    }

    fn check(actual: TensorData, expected: TensorData, case: usize) -> Result<()> {
        assert_eq!(actual.shape(), expected.shape());
        for (a, b) in actual
            .try_into_vec::<f32>()?
            .into_iter()
            .zip(expected.try_into_vec::<f32>()?)
        {
            assert!((a - b).abs() < 2e-4, "case {case} got {a}, expected {b}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan graph capture"]
    fn wgpu_capture_handles_first_use_allocation_changes() -> Result<()> {
        Runtime::get()?.with(|device| {
            let key = Key {
                dims: [1, 1, 37, 439],
                task: ModelTask::Embeddings,
            };
            let input = Tensor::<4>::ones(key.dims, device);
            device.sync()?;
            let cold = std::cell::Cell::new(true);
            let recording = Recording::new(device, key, input.clone(), || {
                // Simulate an autotuner changing from a view to an allocated result.
                let x = input.clone().reshape([1, 37 * 439]);
                Output::Embeddings(if cold.replace(false) { x } else { x + 1.0 })
            })
            .context("capture after kernel setup")?;
            let actual = recording.replay(device).context("first replay")?;
            check(
                actual,
                TensorData::new(vec![2f32; 37 * 439], [1, 37 * 439]),
                0,
            )
        })
    }

    #[test]
    #[ignore = "requires Vulkan graph capture"]
    fn wgpu_replay_respects_input_task_and_batch() -> Result<()> {
        let cpu = Device::flex();
        let mut net = AudioNet::new(ModelId::TinyCnn, Tag, 3, [32, 32], 0, &cpu)?.for_inference();
        net.prepare_for_inference();
        let session = Session::new(&net, false)?;
        let cases = [
            (1, Tag, false),
            (1, Tag, true),
            (1, Tag, true),
            (4, Tag, false),
            (1, Tag, true),
            (1, Classify, false),
            (1, Tag, true),
            (4, Tag, false),
            (4, Tag, true),
            (4, Tag, true),
            (8, Tag, false),
            (8, Tag, true),
            (8, Tag, true),
        ];
        let mut previous = None;
        for (i, (batch, task, replay)) in cases.into_iter().enumerate() {
            let amplitude = if i.is_multiple_of(2) { 0.25 } else { 1.75 };
            let features = (0..batch * 32 * 32)
                .map(|j| amplitude * (((j * 17 + i * 19) % 97) as f32 / 48.0 - 1.0))
                .collect::<Vec<_>>();
            let input = TensorData::new(features, [batch, 1, 32, 32]);
            let tensor = Tensor::from_data(input.clone(), &cpu);
            let before = session.replays();
            if i == 2 {
                let (grid, features) = net.encoder.encode(tensor.clone());
                let (patches, pooled) = session.patches(input.clone())?;
                check(patches, grid.try_into_data()?, i)?;
                check(pooled, features.try_into_data()?, i)?;
            }
            let expected = activated_data(forward_activated(&net, tensor, task))?;
            let actual = session.forward(input, task)?;
            assert_eq!(session.replays(), before + u64::from(replay), "case {i}");
            // Keep the earlier result unread until after its canvas is reused.
            if let Some((actual, expected, index)) = previous.replace((actual, expected, i)) {
                check(actual, expected, index)?;
            }
        }
        let (actual, expected, index) = previous.unwrap();
        check(actual, expected, index)
    }
}
