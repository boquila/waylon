use clap::ValueEnum;
use serde::Serialize;
use waylon::{ModelId, ModelTask, Result};

pub fn classes(names: &[String], filter: &str, json: bool) -> Result<()> {
    #[derive(Serialize)]
    struct Class<'a> {
        class_id: usize,
        class_name: &'a str,
    }

    let query = filter.to_lowercase();
    let matches: Vec<_> = names
        .iter()
        .enumerate()
        .filter(|(_, name)| query.is_empty() || name.to_lowercase().contains(&query))
        .map(|(class_id, name)| Class {
            class_id,
            class_name: name,
        })
        .collect();
    if json {
        crate::print_pretty_json(&matches)?;
    } else if matches.is_empty() {
        eprintln!("No matching classes.");
    } else {
        crate::stdout(|out| {
            for class in matches {
                writeln!(out, "{}", class.class_name)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[derive(Serialize)]
struct Entry {
    architecture: ModelId,
    sample_rate: u32,
    window_size: f32,
    input_size: [usize; 2],
    embedding_dim: usize,
    tasks: Vec<ModelTask>,
    pretrained: bool,
    official: bool,
}

pub fn models(task: Option<ModelTask>, pretrained: bool, official: bool, json: bool) -> Result<()> {
    let downloads = pretrained || official;
    let entries: Vec<_> = ModelId::value_variants()
        .iter()
        .copied()
        .filter(|model| !pretrained || model.has_pretrained_weights())
        .filter(|model| !official || model.has_official_weights())
        .map(|architecture| {
            let audio = architecture.audio_config();
            Entry {
                architecture,
                sample_rate: audio.sample_rate,
                window_size: audio.window_size,
                input_size: [audio.n_bins, audio.frames()],
                embedding_dim: architecture.embedding_dim(),
                tasks: if downloads {
                    architecture.pretrained_tasks().to_vec()
                } else {
                    ModelTask::value_variants()
                        .iter()
                        .copied()
                        .filter(|&task| architecture.supports(task))
                        .collect()
                },
                official: architecture.has_official_weights(),
                pretrained: architecture.has_pretrained_weights(),
            }
        })
        .filter(|entry| task.is_none_or(|t| entry.tasks.contains(&t)))
        .collect();

    if json {
        return crate::print_pretty_json(&entries);
    }
    crate::stdout(|out| {
        if entries.is_empty() {
            return writeln!(
                out,
                "No matching models. Run 'waylon models' to see every architecture."
            );
        }
        let tasks = if downloads {
            "Download tasks (default first)"
        } else {
            "Training tasks"
        };
        writeln!(
            out,
            "{:<20} {:>7} {:>7} {:>10}   {tasks}",
            "Architecture", "Seconds", "Hz", "Input"
        )?;
        for entry in &entries {
            let [bins, frames] = entry.input_size;
            let size = format!("{bins}×{frames}");
            let name = format!(
                "{}{}",
                entry.architecture,
                if entry.pretrained { "*" } else { "" }
            );
            let tasks = entry
                .tasks
                .iter()
                .map(|t| t.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(
                out,
                "{name:<20} {:>7} {:>7} {size:>10}   {tasks}",
                entry.window_size, entry.sample_rate
            )?;
        }
        if entries.iter().any(|e| e.pretrained) {
            match (downloads, task) {
                (true, None) => writeln!(
                    out,
                    "\n* Try 'waylon predict --pretrained <name> --source recording.wav'"
                ),
                (true, Some(task)) => writeln!(
                    out,
                    "\n* Download with 'waylon pack-weights --architecture <name> --pretrained --task {task}'"
                ),
                (false, _) => writeln!(
                    out,
                    "\n* See 'waylon models --pretrained' for downloadable tasks."
                ),
            }?;
        }
        Ok(())
    })?;
    Ok(())
}

#[cfg(feature = "gpu")]
pub fn check_gpu(selection: crate::DeviceSelection, json: bool) -> Result<()> {
    use burn::tensor::Tensor;
    let (device, info) = selection.adapter()?;
    let result = Tensor::<1>::from_floats([2., -3.], &device)
        .square()
        .try_into_vec_as::<f32>()?;
    anyhow::ensure!(
        result == [4., 9.],
        "incorrect {} computation",
        selection.label()
    );
    if json {
        crate::print_pretty_json(&info)?;
    } else {
        crate::stdout(|out| writeln!(out, "{} ready · {info}", selection.label()))?;
    }
    Ok(())
}

#[cfg(not(feature = "gpu"))]
pub fn check_gpu(selection: crate::DeviceSelection, _: bool) -> Result<()> {
    anyhow::ensure!(selection.is_gpu(), "choose --device gpu or --device cuda");
    selection.resolve().map(|_| ())
}
