use super::{
    TrainingEvent,
    checkpoint::{self, Epoch, State},
    evaluate::ValidationSummary,
};
use crate::{Device, ModelId, ModelSpec, ModelTask, Result};
use anyhow::{Context, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

/// Replace a report on the same filesystem after writing all rows successfully.
fn replace(path: &Path, write: impl FnOnce(&mut fs::File) -> Result<()>) -> Result<()> {
    let mut temp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    write(temp.as_file_mut())?;
    temp.persist(path)?;
    Ok(())
}

pub(super) struct Report {
    events: BufWriter<fs::File>,
    columns: &'static [&'static str],
    // Store just the CSV columns, never the full per-class validation history.
    metrics: Vec<Vec<String>>,
}

pub(super) fn begin(
    root: &Path,
    previous: Option<&Path>,
    state: &State,
    device: &Device,
) -> Result<Report> {
    // Serialize the original f32 fields directly, keeping short user-entered
    // decimals. A one-key map for {last: N} works in JSON as well as YAML.
    #[derive(serde::Serialize)]
    struct Settings<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        architecture: Option<ModelId>,
        #[serde(skip_serializing_if = "Option::is_none")]
        model: Option<&'a Path>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pretrained: Option<ModelId>,
        data: &'a Path,
        #[serde(serialize_with = "serde_yaml::with::singleton_map_recursive::serialize")]
        training: &'a super::TrainOptions,
        spec: &'a ModelSpec,
    }
    let config = Settings {
        architecture: (state.pretrained.is_none() && state.preset.is_none())
            .then_some(state.spec.architecture),
        model: state.pretrained.as_deref(),
        pretrained: state.preset,
        data: &state.data,
        training: &state.options,
        spec: &state.spec,
    };
    replace(&root.join("args.yaml"), |file| {
        serde_yaml::to_writer(file, &config)?;
        Ok(())
    })?;
    let environment = json!({
        "format": "waylon-training-run-v1",
        "crate_version": env!("CARGO_PKG_VERSION"),
        "platform": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "release": !cfg!(debug_assertions),
        "threads": rayon::current_num_threads(),
        "backend": backend(device),
        "adapter": device.description(),
        "dataset_fingerprint": state.dataset_fingerprint,
        "resumed_after_epoch": state.history.len(),
    });
    replace(&root.join("environment.json"), |file| {
        serde_json::to_writer_pretty(file, &environment)?;
        Ok(())
    })?;
    let columns: &[&str] = match state.spec.task {
        ModelTask::Classify => &["top1", "top5", "macro_f1"],
        ModelTask::Embeddings => &["retrieval_top1", "mean_pair_cosine"],
        ModelTask::Tag | ModelTask::Segment => &[
            "map",
            "precision",
            "recall",
            "f1",
            "macro_f1",
            "confidence",
            "best_f1",
            "best_confidence",
        ],
        ModelTask::Detect => &[
            "map50",
            "map50_95",
            "precision",
            "recall",
            "f1",
            "macro_f1",
            "confidence",
            "best_f1",
            "best_confidence",
        ],
    };
    let mut metrics = vec![vec![String::new(); columns.len()]; state.history.len()];
    if let Some(previous) = previous {
        let last_step = state.history.last().map_or(0, |row| row.optimizer_steps);
        restore(
            previous,
            root,
            "events.jsonl",
            "optimizer_steps",
            last_step,
            |_, _| {},
        )?;
        restore(
            previous,
            root,
            "validation.jsonl",
            "epoch",
            metrics.len(),
            |epoch, row| {
                metrics[epoch - 1] = values(columns, &row["metrics"]);
            },
        )?;
    }
    let events = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(root.join("events.jsonl"))?;
    Ok(Report {
        events: BufWriter::new(events),
        columns,
        metrics,
    })
}

fn backend(device: &Device) -> &'static str {
    if device == &Device::flex() {
        return "burn-flex";
    }
    #[cfg(feature = "gpu")]
    if matches!(
        device.as_dispatch(),
        burn::backend::DispatchDevice::Cube(burn::backend::CubeDevice::Wgpu(_))
    ) {
        return "burn-wgpu";
    }
    "burn"
}

// Keep only complete entries through the restored checkpoint, even when
// branching from an older best or importing a checkpoint without logs.
fn restore(
    previous: &Path,
    root: &Path,
    name: &str,
    field: &str,
    limit: usize,
    mut keep: impl FnMut(usize, &Value),
) -> Result<()> {
    let path = previous.join(name);
    if !path.try_exists()? {
        return Ok(());
    }
    replace(&root.join(name), |file| {
        let mut output = BufWriter::new(file);
        let mut input = BufReader::new(fs::File::open(path)?);
        let mut line = Vec::new();
        let mut last = 0;
        while last < limit {
            line.clear();
            input.read_until(b'\n', &mut line)?;
            if !line.ends_with(b"\n") {
                break;
            }
            let row: Value =
                serde_json::from_slice(&line).with_context(|| format!("invalid {name} row"))?;
            let n = row[field]
                .as_u64()
                .with_context(|| format!("{name} row lacks {field}"))?;
            if n > limit as u64 {
                break;
            }
            ensure!(n > last as u64, "{name} has out-of-order {field}");
            last = n as usize;
            keep(last, &row);
            output.write_all(&line)?;
        }
        output.flush()?;
        Ok(())
    })
}

fn values(columns: &[&str], metrics: &Value) -> Vec<String> {
    columns
        .iter()
        .map(|&field| match metrics[field].as_f64() {
            // Confidence cutoffs are f32. Keep them directly reusable on the CLI.
            Some(v) if matches!(field, "confidence" | "best_confidence") => (v as f32).to_string(),
            Some(v) => v.to_string(),
            None => String::new(),
        })
        .collect()
}

impl Report {
    pub(super) fn step(&mut self, event: &TrainingEvent<'_>) -> Result<()> {
        serde_json::to_writer(&mut self.events, event)?;
        writeln!(self.events)?;
        Ok(())
    }

    pub(super) fn epoch(
        &mut self,
        root: &Path,
        state: &State,
        summary: Option<&ValidationSummary>,
    ) -> Result<()> {
        self.events.flush()?;
        let metrics = if let Some(summary) = summary {
            let file = fs::OpenOptions::new()
                .append(true)
                .create(true)
                .open(root.join("validation.jsonl"))?;
            let mut file = BufWriter::new(file);
            let row = json!({"epoch":state.history.len(),"metrics":summary});
            writeln!(file, "{row}")?;
            file.flush()?;
            values(self.columns, &row["metrics"])
        } else {
            vec![String::new(); self.columns.len()]
        };
        self.metrics.push(metrics);
        replace(&root.join("results.csv"), |file| {
            let mut writer = csv::WriterBuilder::new()
                .has_headers(false)
                .from_writer(file);
            let header = [
                "epoch",
                "optimizer_steps",
                "learning_rate",
                "loss",
                "fitness",
            ];
            writer.write_record(header.iter().chain(self.columns))?;
            for row in &state.history {
                writer.serialize((row, &self.metrics[row.epoch - 1]))?;
            }
            writer.flush()?;
            Ok(())
        })?;
        replace(&root.join("results.svg"), |file| {
            plot(file, &state.history, state.options.validation_enabled)
        })
    }

    pub(super) fn finish(&self, root: &Path, state: &State) -> Result<()> {
        let best = state.best_epoch - 1;
        let column = self
            .columns
            .iter()
            .position(|&name| name == "best_confidence");
        let settings = if column.is_some() && state.options.validation_enabled {
            checkpoint::best_f1_settings(&root.join("checkpoints/best"), state)?
        } else {
            None
        };
        // Legacy checkpoints predate the embedded threshold. Their original
        // validation log may still contain the value.
        let cutoff = settings
            .map(|s| s.confidence)
            .or_else(|| column.and_then(|i| self.metrics[best][i].parse::<f32>().ok()));
        // A resumed --no-export run can still contain stale weights.
        let exported = state.options.export_artifacts;
        let summary = json!({
            "format": "waylon-training-summary-v1",
            "architecture": state.spec.architecture,
            "task": state.spec.task,
            "epochs_completed": state.history.len(),
            "best_epoch": state.best_epoch,
            "selection_metric": state.options.selection_metric(state.spec.task),
            "best_fitness": state.history[best].fitness,
            "best_confidence": cutoff,
            "best_f1_settings": settings,
            "results": "results.csv",
            "plot": "results.svg",
            "best_checkpoint": "checkpoints/best",
            "last_checkpoint": "checkpoints/last",
            "best_weights": exported.then_some("exports/best.bpk"),
            "last_weights": exported.then_some("exports/last.bpk"),
        });
        replace(&root.join("summary.json"), |file| {
            serde_json::to_writer_pretty(file, &summary)?;
            Ok(())
        })
    }
}

fn plot(writer: &mut fs::File, rows: &[Epoch], has_validation: bool) -> Result<()> {
    use std::fmt::Write as _;
    let last = rows.last().context("missing epoch")?;
    writeln!(
        writer,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="300" viewBox="0 0 900 300">
    <rect width="900" height="300" rx="8" fill="#121d28"/>
    <g fill="#e1eaf2" font-family="system-ui,sans-serif" font-size="13">"##
    )?;
    type Series = (&'static str, fn(&Epoch) -> f64, &'static str);
    let fields: [Series; 2] = [
        ("Train loss", |r| r.loss, "#55dacf"),
        if has_validation {
            ("Validation fitness", |r| r.fitness, "#eebd61")
        } else {
            ("Learning rate", |r| r.learning_rate, "#eebd61")
        },
    ];
    for (index, (label, value, color)) in fields.iter().enumerate() {
        let left = 36 + index * 447;
        let max = rows.iter().map(value).fold(1e-12, f64::max);
        let mut path = String::new();
        let mut end = (left as f64, 0.);
        for (i, r) in rows.iter().enumerate() {
            end = (
                left as f64 + 375. * i as f64 / (rows.len() - 1).max(1) as f64,
                245. - 175. * value(r) / max,
            );
            write!(path, "{:.1},{:.1} ", end.0, end.1)?;
        }
        let (x, y) = end;
        let epoch = last.epoch;
        let current = value(last);
        writeln!(
            writer,
            r##"<text x="{left}" y="32" font-weight="600">{label}  {current:.5}</text>
        <path d="M{left},70h375M{left},157h375M{left},245h375" stroke="#304050"/>
        <text x="{left}" y="62">{max:.5}</text>
        <polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>
        <circle cx="{x}" cy="{y}" r="4" fill="{color}"/>
        <text x="{left}" y="270">Epoch 1 to {epoch}</text>"##
        )?;
    }
    writeln!(writer, "</g></svg>")?;
    Ok(())
}
