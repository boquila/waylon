use super::{Dataset, Recording, manifest};
use crate::{ModelTask, Result, audio::Audio};
use anyhow::{Context, bail, ensure};
use serde::Serialize;
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

/// Record counts and destination of a dataset conversion.
#[derive(Debug, Serialize)]
pub struct TransformReport {
    pub manifest: PathBuf,
    pub from: ModelTask,
    pub to: ModelTask,
    pub input_recordings: usize,
    pub output_recordings: usize,
    pub output_labels: usize,
    pub skipped_backgrounds: usize,
    pub dry_run: bool,
}

/// Convert detection events to individual labeled clips, collapse labels to
/// recording-level tags, or remove all labels for unlabeled pretraining.
///
/// Every recording and its derived clips stay in the original split. Temporal
/// padding is measured in seconds on each side of classification crops.
pub fn convert(
    path: impl AsRef<Path>,
    to: ModelTask,
    out_dir: impl AsRef<Path>,
    padding: f32,
    dry_run: bool,
) -> Result<TransformReport> {
    let index = manifest::load(path.as_ref())?.disjoint()?;
    let dataset = &index.dataset;
    let out_dir = out_dir.as_ref();
    ensure!(
        padding.is_finite() && padding >= 0.0,
        "padding must be nonnegative and finite"
    );
    ensure!(
        padding == 0.0 || to == ModelTask::Classify,
        "--padding only applies to event crops"
    );
    match (dataset.task, to) {
        (ModelTask::Detect, ModelTask::Classify | ModelTask::Tag)
        | (ModelTask::Classify, ModelTask::Tag)
        | (ModelTask::Detect | ModelTask::Classify | ModelTask::Tag, ModelTask::Embeddings) => {}
        (from, _) => bail!("cannot convert {from} to {to}"),
    }
    check_new_directory(out_dir)?;
    index.check_destination(out_dir)?;
    let mut report = TransformReport {
        manifest: out_dir.join("data.yaml"),
        from: dataset.task,
        to,
        input_recordings: 0,
        output_recordings: 0,
        output_labels: 0,
        skipped_backgrounds: 0,
        dry_run,
    };
    for (name, split) in dataset.splits() {
        let count = output_count(split, to);
        ensure!(
            name != "train" || count > 0,
            "conversion would leave the training split empty"
        );
        report.input_recordings += split.len();
        report.output_recordings += count;
        if to == ModelTask::Classify {
            report.output_labels += count;
            report.skipped_backgrounds += split.iter().filter(|r| r.events.is_empty()).count();
        } else if to == ModelTask::Tag {
            report.output_labels += split.iter().map(|r| r.labels.len()).sum::<usize>();
        }
    }
    if !dry_run {
        write_output(out_dir, |stage| {
            write_dataset(stage, &index, to, true, padding)
        })?;
    }
    Ok(report)
}

fn output_count(records: &[Recording], to: ModelTask) -> usize {
    if to == ModelTask::Classify {
        records.iter().map(|r| r.events.len()).sum()
    } else {
        records.len()
    }
}

pub(super) fn check_new_directory(path: &Path) -> Result<()> {
    ensure!(
        path.file_name().is_some() && !path.try_exists()? && !path.is_symlink(),
        "choose a new output directory. {} already exists or is invalid",
        path.display()
    );
    Ok(())
}

/// Stage alongside the destination so a decode or write failure cannot
/// leave a partially indexed dataset in the requested location.
pub(super) fn write_output(
    out_dir: &Path,
    write: impl FnOnce(&Path) -> Result<()>,
) -> Result<PathBuf> {
    check_new_directory(out_dir)?;
    let parent = out_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let stage = tempfile::Builder::new()
        .prefix(".waylon-")
        .tempdir_in(parent)?;
    write(stage.path())?;
    Dataset::load(stage.path().join("data.yaml")).context("invalid transformed dataset")?;
    check_new_directory(out_dir)?;
    fs::rename(stage.path(), out_dir)
        .with_context(|| format!("cannot write {}", out_dir.display()))?;
    Ok(out_dir.join("data.yaml"))
}

fn relative_path(directory: &Path, file: &Path) -> Result<String> {
    let shared = directory
        .components()
        .zip(file.components())
        .take_while(|(a, b)| a == b)
        .count();
    ensure!(
        shared > 0,
        "use --copy when writing a split on another drive"
    );
    let mut relative = PathBuf::new();
    for _ in directory.components().skip(shared) {
        relative.push("..");
    }
    relative.extend(file.components().skip(shared));
    let path = relative
        .to_str()
        .context("CSV references need UTF-8 filenames. Use --copy")?;
    Ok(if cfg!(windows) {
        path.replace('\\', "/")
    } else {
        path.to_owned()
    })
}

/// All conversions and new splits use the same CSV and file mapping. Keeping
/// split manifests beside the staged directory preserves relative references.
pub(super) fn write_dataset(
    stage: &Path,
    index: &manifest::Index,
    to: ModelTask,
    copy: bool,
    padding: f32,
) -> Result<()> {
    write_mapped(stage, index, to, padding, copy.then_some(copy_audio))
}

fn copy_audio(record: &Recording, stage: &Path, id: &str) -> Result<String> {
    let ext = record
        .path
        .extension()
        .and_then(|e| e.to_str())
        .context("missing audio extension")?;
    let file = format!("{id}.{ext}");
    fs::copy(&record.path, stage.join(&file))?;
    Ok(file)
}

/// Keep annotations, groups and provenance identical for copied and rewritten audio.
pub(super) fn write_mapped(
    stage: &Path,
    index: &manifest::Index,
    to: ModelTask,
    padding: f32,
    mut write_audio: Option<impl FnMut(&Recording, &Path, &str) -> Result<String>>,
) -> Result<()> {
    let dataset = &index.dataset;
    let stage = &fs::canonicalize(stage)?;
    let crop = dataset.task == ModelTask::Detect && to == ModelTask::Classify;
    let mut provenance = if write_audio.is_some() {
        Some(BufWriter::new(fs::File::create(
            stage.join("sources.jsonl"),
        )?))
    } else {
        None
    };
    for (split, records) in dataset.splits() {
        if records.is_empty() || (crop && output_count(records, to) == 0) {
            continue;
        }
        if write_audio.is_some() {
            fs::create_dir(stage.join(split))?;
        }
        let mut csv = csv::Writer::from_path(stage.join(format!("{split}.csv")))?;
        match to {
            ModelTask::Embeddings => csv.write_record(["path", "group"])?,
            ModelTask::Detect => csv.write_record([
                "path",
                "group",
                "label",
                "start_time",
                "end_time",
                "low_freq",
                "high_freq",
            ])?,
            _ => csv.write_record(["path", "group", "label"])?,
        }
        for (i, record) in records.iter().enumerate() {
            let id = format!("{split}/{i:06}");
            let group = index
                .groups
                .get(&record.path)
                .map(String::as_str)
                .unwrap_or(if crop { &id } else { "" });
            let mut source = |file: &str, samples: Option<[usize; 2]>| -> Result<()> {
                let Some(provenance) = &mut provenance else {
                    return Ok(());
                };
                let relative = record
                    .path
                    .strip_prefix(&index.root)
                    .unwrap_or_else(|_| Path::new(record.path.file_name().unwrap_or_default()));
                let row = serde_json::json!({
                    "file": file,
                    "source": relative.to_string_lossy(),
                    "samples": samples,
                });
                serde_json::to_writer(&mut *provenance, &row)?;
                writeln!(provenance)?;
                Ok(())
            };
            if crop {
                if record.events.is_empty() {
                    continue;
                }
                let audio = Audio::from_file(&record.path)?;
                record.check_bounds(
                    audio.samples.len(),
                    audio.sample_rate,
                    dataset.audio.as_ref(),
                )?;
                let rate = audio.sample_rate as f32;
                let n = audio.samples.len();
                for (j, event) in record.events.iter().enumerate() {
                    let start = (((event.start_time - padding) * rate).floor() as usize).min(n - 1);
                    let end =
                        (((event.end_time + padding) * rate).ceil() as usize).clamp(start + 1, n);
                    let file = format!("{id}-{j:05}.wav");
                    Audio::new(audio.samples[start..end].to_vec(), audio.sample_rate)?
                        .write_wav(stage.join(&file))?;
                    csv.write_record([file.as_str(), group, &dataset.class_names[event.class_id]])?;
                    source(&file, Some([start, end]))?;
                }
            } else {
                let file = if let Some(write) = &mut write_audio {
                    write(record, stage, &id)?
                } else {
                    relative_path(stage, &record.path)?
                };
                if to == ModelTask::Embeddings {
                    csv.write_record([file.as_str(), group])?;
                } else if to == ModelTask::Detect {
                    if record.events.is_empty() {
                        csv.write_record([file.as_str(), group, "", "", "", "", ""])?;
                    }
                    for event in &record.events {
                        csv.serialize((
                            &file,
                            group,
                            &dataset.class_names[event.class_id],
                            event.start_time,
                            event.end_time,
                            event.low_freq,
                            event.high_freq,
                        ))?;
                    }
                } else if record.labels.is_empty() {
                    csv.write_record([file.as_str(), group, ""])?;
                } else {
                    for &id in &record.labels {
                        csv.write_record([file.as_str(), group, &dataset.class_names[id]])?;
                    }
                }
                source(&file, None)?;
            }
        }
        csv.flush()?;
    }
    if let Some(writer) = &mut provenance {
        writer.flush()?;
    }
    let names = if to == ModelTask::Embeddings {
        &[][..]
    } else {
        &dataset.class_names
    };
    manifest::write(stage, to, names, dataset.audio.clone(), true)
}
