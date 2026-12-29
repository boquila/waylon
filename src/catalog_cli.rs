use clap::ValueEnum;
use serde::Serialize;
use waylon::{ModelId, ModelTask, Result};

#[derive(Serialize)]
struct Entry {
    architecture: ModelId,
    sample_rate: u32,
    window_size: f32,
    input_size: [usize; 2],
    embedding_dim: usize,
    tasks: Vec<ModelTask>,
    official: bool,
}

pub fn models(task: Option<ModelTask>, official: bool, json: bool) -> Result<()> {
    let entries: Vec<_> = ModelId::value_variants()
        .iter()
        .copied()
        .filter(|model| !official || model.has_official_weights())
        .filter(|model| task.is_none_or(|t| model.supports(t)))
        .map(|architecture| {
            let audio = architecture.audio_config();
            Entry {
                architecture,
                sample_rate: audio.sample_rate,
                window_size: audio.window_size,
                input_size: [audio.n_bins, audio.frames()],
                embedding_dim: architecture.embedding_dim(),
                tasks: ModelTask::value_variants()
                    .iter()
                    .copied()
                    .filter(|&task| architecture.supports(task))
                    .collect(),
                official: architecture.has_official_weights(),
            }
        })
        .collect();

    if json {
        println!("{}", serde_json::to_string_pretty(&entries)?);
        return Ok(());
    }
    if entries.is_empty() {
        println!("No matching models. Run 'waylon models' to see every architecture.");
        return Ok(());
    }
    println!(
        "{:<20} {:>7} {:>7} {:>10}   Tasks",
        "Architecture", "Seconds", "Hz", "Input"
    );
    for entry in &entries {
        let [bins, frames] = entry.input_size;
        let size = format!("{bins}×{frames}");
        let name = format!(
            "{}{}",
            entry.architecture,
            if entry.official { "*" } else { "" }
        );
        let tasks = entry
            .tasks
            .iter()
            .map(|t| t.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "{name:<20} {:>7} {:>7} {size:>10}   {tasks}",
            entry.window_size, entry.sample_rate
        );
    }
    if entries.iter().any(|e| e.official) {
        println!(
            "\n* Pretrained weights available with 'waylon pack-weights --architecture <name> --official'"
        );
    }
    Ok(())
}

#[cfg(feature = "gpu")]
pub fn check_gpu(json: bool) -> Result<()> {
    use burn::tensor::Tensor;
    let (device, info) = waylon::try_wgpu_device()?;
    let result = Tensor::<1>::from_floats([2., -3.], &device)
        .square()
        .try_into_vec_as::<f32>()?;
    anyhow::ensure!(result == [4., 9.], "incorrect WGPU computation");
    if json {
        println!("{}", serde_json::to_string_pretty(&info)?);
    } else {
        println!("WGPU ready · {info}");
    }
    Ok(())
}

#[cfg(not(feature = "gpu"))]
pub fn check_gpu(_: bool) -> Result<()> {
    crate::DeviceSelection::Gpu.resolve().map(|_| ())
}
