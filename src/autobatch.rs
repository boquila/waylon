//! Measure complete optimizer steps in subprocesses. Some backends abort the
//! process on an allocation failure, so an in-process retry is insufficient.

use crate::DeviceSelection;
use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
};
use waylon::{
    ModelId, ModelSpec, ModelTask, Result,
    dataset::Dataset,
    training::{
        TrainOptions, TrainingInitialization, TrainingRequest, runtime::benchmark_training,
    },
};

const MARKER: &str = "waylon batch size ";

#[derive(Serialize, Deserialize)]
struct Probe {
    initialization: TrainingInitialization,
    data: PathBuf,
    options: TrainOptions,
    device: DeviceSelection,
}

/// A probe never opens the destination directory or writes training reports.
pub fn run_probe() -> Result<()> {
    let probe: Probe = serde_json::from_reader(std::io::stdin().lock())?;
    let mut request = TrainingRequest::new(probe.initialization, probe.data);
    request.options = probe.options;
    request.options.epochs = 1;
    let report = benchmark_training(request, probe.device.resolve()?, 1)?;
    writeln!(std::io::stdout().lock(), "{MARKER}{}", report.batch_size)?;
    Ok(())
}

fn measure(probe: &Probe) -> Result<Option<usize>> {
    let mut child = Command::new(std::env::current_exe()?)
        .arg("__batch-probe")
        .env(
            "RAYON_NUM_THREADS",
            rayon::current_num_threads().to_string(),
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("starting a batch size probe")?;
    let write = child
        .stdin
        .take()
        .context("missing probe stdin")?
        .write_all(&serde_json::to_vec(probe)?);
    let output = child.wait_with_output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if output.status.success() {
        write?;
        let actual = stdout
            .lines()
            .rev()
            .find_map(|line| line.strip_prefix(MARKER))
            .context("missing measured batch size")?
            .parse()?;
        return Ok(Some(actual));
    }
    let message = format!("{stdout}\n{stderr}");
    let lower = message.to_ascii_lowercase();
    if [
        "out of memory",
        "out-of-memory",
        "outofmemory",
        "oom error",
        "memory allocation of",
        "failed to allocate",
        "memory allocation failed",
        "exceeded the memory budget",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return Ok(None);
    }
    bail!(
        "batch size probe {} failed ({}):\n{message}",
        probe.options.batch_size,
        output.status
    )
}

fn search(
    min: usize,
    max: usize,
    mut test: impl FnMut(usize) -> Result<Option<usize>>,
) -> Result<usize> {
    ensure!(
        max >= min,
        "too few training examples for the minimum batch size"
    );
    let mut high = max;
    let mut low = min;
    // The cap already accounts for input area, views and model family.
    // Probe it first, falling back to binary search only for capacity failures.
    let mut batch = high;
    let mut best = 0;
    while low <= high {
        if let Some(actual) = test(batch)? {
            ensure!(
                (min..=batch).contains(&actual),
                "invalid measured batch size {actual}"
            );
            best = best.max(actual);
            if actual < batch || batch == max {
                break;
            }
            low = batch + 1;
        } else {
            high = batch - 1;
        }
        batch = low + (high.saturating_sub(low)) / 2;
    }
    ensure!(
        best >= min,
        "even the minimum batch size {min} exceeded memory capacity"
    );
    let selected = (best * 4 / 5).max(min);
    if selected != best {
        ensure!(
            test(selected)? == Some(selected),
            "batch size {selected} failed its final verification"
        );
    }
    Ok(selected)
}

pub fn select(request: &TrainingRequest, device: DeviceSelection, verbose: bool) -> Result<usize> {
    let data = request.data.clone().context("missing dataset")?;
    let dataset = Dataset::for_training(&data, request.options.pretrain)?;
    let task = if request.options.pretrain {
        ModelTask::Embeddings
    } else {
        dataset.task
    };
    // Validate before resolving a download. --batch -1 replaces any batch
    // size from a config, so use the smallest possible probe.
    let minimum = request.options.minimum_batch_size(task);
    let mut options = request.options.clone();
    options.batch_size = minimum;
    options.validate_dataset(&dataset)?;
    if let Some(path) = &options.background {
        crate::require_input(path, "background recording")?;
    }
    let teacher = options
        .teacher
        .as_ref()
        .map(ModelSpec::from_burnpack)
        .transpose()?;
    let mut initialization = request.initialization.clone();
    let (id, config) = match &request.initialization {
        TrainingInitialization::Scratch(id) => {
            let preferred = dataset
                .audio
                .as_ref()
                .or_else(|| teacher.as_ref().map(|t| &t.audio));
            (*id, id.training_audio(preferred))
        }
        TrainingInitialization::Pretrained(_) | TrainingInitialization::Preset(_) => {
            let path = request.initialization.pretrained_path()?;
            let spec = ModelSpec::from_burnpack(&path)?;
            // Only probes reuse the resolved path. The real run retains the preset.
            initialization = TrainingInitialization::Pretrained(path);
            (spec.architecture, spec.audio)
        }
        TrainingInitialization::Resume(_) => bail!("resume retains the saved batch size"),
    };
    let config = request.options.audio.resolve(
        &config,
        matches!(initialization, TrainingInitialization::Pretrained(_)),
    )?;
    let views = match task {
        ModelTask::Tag => options.bag_size,
        ModelTask::Embeddings => 2,
        _ => 1,
    };
    let unit = if request.options.bag_size > 1 {
        "recordings"
    } else {
        "windows"
    };
    // Bound the initial request even on hosts where the OS kills processes
    // outright on memory exhaustion. Probe the actual graph on this device.
    let cells = match id {
        ModelId::TinyCnn | ModelId::DsCnn => 1_048_576,
        ModelId::ResNet => 524_288,
        _ => 262_144,
    };
    let mut cap = (cells / (config.n_bins * config.frames()) / views).clamp(minimum, 128);
    if matches!(task, ModelTask::Classify | ModelTask::Tag) {
        cap = cap.min(dataset.train.len());
    }
    let mut probe = Probe {
        initialization,
        data,
        options,
        device,
    };
    let selected = search(minimum, cap, |batch| {
        probe.options.batch_size = batch;
        if verbose {
            eprintln!("AutoBatch probing {batch} {unit}");
        }
        measure(&probe)
    })?;
    if verbose {
        eprintln!(
            "AutoBatch selected {selected} {unit} after reserving 20% headroom where possible"
        );
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn search_keeps_headroom_and_respects_the_actual_batch() {
        let fit = search(1, 128, |n| Ok((n <= 37).then_some(n))).unwrap();
        assert_eq!(fit, 29);
        assert_eq!(search(2, 128, |n| Ok(Some(n.min(13)))).unwrap(), 10);
        assert_eq!(search(2, 2, |_| Ok(Some(2))).unwrap(), 2);
        assert!(search(1, 8, |_| Ok(None)).is_err());
        assert!(
            search(1, 8, |_| bail!("bad labels"))
                .unwrap_err()
                .to_string()
                .contains("bad labels")
        );
    }
}
