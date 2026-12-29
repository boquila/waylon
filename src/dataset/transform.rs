use super::{Dataset, Interval, Recording, manifest};
use crate::{
    ModelId, ModelTask, Result,
    audio::{Audio, AudioSource, MAX_WAV_SAMPLES},
    features::AudioConfig,
};
use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

/// Options for [`convert_with_options`]. By default tags span whole recordings.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConvertOptions {
    /// Seconds on each side of a classification event.
    pub padding: f32,
    /// Non-overlapping clip duration in seconds for timed events to tags.
    pub window_size: Option<f32>,
    /// Required for detection to detection. Use this model's default frontend.
    pub architecture: Option<ModelId>,
    /// Count outputs without writing files.
    pub dry_run: bool,
}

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
    /// Events intersected with the target passband, counted once per box.
    pub clipped_events: usize,
    pub dry_run: bool,
}

/// Keep detection times for segmentation, crop labeled events, collapse labels
/// to recording-level tags, or strip labels for unlabeled pretraining.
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
    convert_with_options(
        path,
        to,
        out_dir,
        ConvertOptions {
            padding,
            dry_run,
            ..Default::default()
        },
    )
}

/// Like [`convert`], optionally splitting timed events into native-rate tag clips.
/// A tag requires positive time overlap. Keep negatives and the unpadded tail.
///
/// With `to = ModelTask::Detect`, set [`ConvertOptions::architecture`] to fit
/// events to a detector's default band. The CSVs reference the original files.
/// A box with no overlap fails conversion. Dry runs check the same recordings.
pub fn convert_with_options(
    path: impl AsRef<Path>,
    to: ModelTask,
    out_dir: impl AsRef<Path>,
    options: ConvertOptions,
) -> Result<TransformReport> {
    let ConvertOptions {
        padding,
        window_size,
        architecture,
        dry_run,
    } = options;
    let mut index = manifest::load(path.as_ref())?.disjoint()?;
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
    if let Some(seconds) = window_size {
        ensure!(
            matches!(dataset.task, ModelTask::Detect | ModelTask::Segment) && to == ModelTask::Tag,
            "--window-size requires detect or segment data and --to tag"
        );
        ensure!(
            seconds.is_finite() && seconds > 0.0,
            "--window-size must be positive and finite"
        );
    }
    ensure!(
        architecture.is_none() || to == ModelTask::Detect,
        "--architecture only applies to --to detect"
    );
    match (dataset.task, to) {
        (ModelTask::Detect, ModelTask::Detect | ModelTask::Segment)
        | (ModelTask::Detect | ModelTask::Segment, ModelTask::Classify | ModelTask::Tag)
        | (ModelTask::Classify, ModelTask::Tag)
        | (
            ModelTask::Detect | ModelTask::Segment | ModelTask::Classify | ModelTask::Tag,
            ModelTask::Embeddings,
        ) => {}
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
        clipped_events: 0,
        dry_run,
    };
    if to == ModelTask::Detect {
        let model = architecture.context("--to detect requires --architecture")?;
        report.fit_band(&mut index.dataset, model)?;
    } else if to == ModelTask::Segment {
        let data = &mut index.dataset;
        for split in [&mut data.train, &mut data.val, &mut data.test] {
            for record in split {
                let info = AudioSource::from(&record.path).inspect()?;
                record.check_bounds(info.source_samples, info.source_rate, data.audio.as_ref())?;
                record.intervals = std::mem::take(&mut record.events)
                    .into_iter()
                    .map(Interval::from)
                    .collect();
                // Two bands can describe the same class at identical times.
                Interval::sort_unique(&mut record.intervals);
                report.output_labels += record.intervals.len();
            }
        }
    }
    let dataset = &index.dataset;
    for (name, split) in dataset.splits() {
        report.input_recordings += split.len();
        if let Some(seconds) = window_size {
            if dry_run {
                for record in split {
                    report.tag_windows(
                        record,
                        dataset.audio.as_ref(),
                        seconds,
                        |_, _, _| Ok(()),
                    )?;
                }
            }
            continue;
        }
        let count = output_count(split, to);
        ensure!(
            name != "train" || count > 0,
            "conversion would leave the training split empty"
        );
        report.output_recordings += count;
        if to == ModelTask::Classify {
            report.output_labels += count;
            report.skipped_backgrounds += split.iter().filter(|r| r.labels.is_empty()).count();
        } else if to == ModelTask::Tag {
            report.output_labels += split.iter().map(|r| r.labels.len()).sum::<usize>();
        }
    }
    if !dry_run {
        write_output(out_dir, |stage| {
            let clips = match window_size {
                Some(seconds) => Clips::Tags {
                    seconds,
                    report: &mut report,
                },
                None if to == ModelTask::Classify => Clips::Events(padding),
                None => Clips::Whole,
            };
            let copy = !matches!(to, ModelTask::Detect | ModelTask::Segment);
            write_dataset(stage, &index, to, copy, clips)
        })?;
    }
    Ok(report)
}

pub(super) enum Clips<'a> {
    Whole,
    Events(f32),
    Tags {
        seconds: f32,
        report: &'a mut TransformReport,
    },
}

impl TransformReport {
    fn fit_band(&mut self, data: &mut Dataset, model: ModelId) -> Result<()> {
        ensure!(
            model.supports(ModelTask::Detect),
            "{model} does not support detection"
        );
        let audio = model.audio_config();
        let (low, high) = (audio.f_min, audio.max_hz());
        for split in [&mut data.train, &mut data.val, &mut data.test] {
            for record in split {
                let info = AudioSource::from(&record.path).inspect()?;
                // Only replace the analysis band. Reject bad timestamps or
                // impossible source frequencies before clipping anything.
                record.check_bounds(info.source_samples, info.source_rate, None)?;
                for event in &mut record.events {
                    let (lo, hi) = (event.low_freq, event.high_freq);
                    ensure!(
                        lo < high && hi > low,
                        "{} at {}..{} s: {}..{} Hz event is wholly outside the {model} band of {low}..{high} Hz",
                        record.path.display(),
                        event.start_time,
                        event.end_time,
                        lo,
                        hi,
                    );
                    self.output_labels += 1;
                    if lo < low || hi > high {
                        event.low_freq = lo.max(low);
                        event.high_freq = hi.min(high);
                        self.clipped_events += 1;
                    }
                }
            }
        }
        data.audio = Some(audio);
        Ok(())
    }

    fn tag_windows(
        &mut self,
        record: &Recording,
        frontend: Option<&AudioConfig>,
        seconds: f32,
        mut visit: impl FnMut(&Audio, [usize; 2], &BTreeMap<usize, f32>) -> Result<()>,
    ) -> Result<()> {
        let mut start = 0usize;
        let mut events = record.occurrences().peekable();
        let mut active = BTreeMap::<usize, f32>::new();
        let mut emit = |clip: &Audio| -> Result<()> {
            let end = start
                .checked_add(clip.samples.len())
                .context("audio is too long")?;
            let time = |i: usize| (i as f64 / f64::from(clip.sample_rate)) as f32;
            // Events are sorted by onset. Keep the latest end per active class
            // so overlapping occurrences produce a single tag per clip.
            active.retain(|_, until| *until > time(start));
            while let Some(event) = events.next_if(|e| e.start_time < time(end)) {
                let until = active.entry(event.class_id).or_default();
                *until = until.max(event.end_time);
            }
            visit(clip, [start, end], &active)?;
            self.output_recordings += 1;
            self.output_labels += active.len();
            start = end;
            Ok(())
        };
        let mut clip = Audio {
            samples: Vec::new(),
            sample_rate: 0,
        };
        let mut width = 0;
        AudioSource::from(&record.path).decode_chunks(|mut samples, rate| {
            if width == 0 {
                clip.sample_rate = rate;
                width = (f64::from(seconds) * f64::from(rate)).round() as usize;
                ensure!(
                    width > 0,
                    "--window-size must span at least one sample at {rate} Hz"
                );
                ensure!(
                    width <= MAX_WAV_SAMPLES && rate <= u32::MAX / 4,
                    "clip exceeds WAV size limit"
                );
            }
            while !samples.is_empty() {
                let count = samples.len().min(width - clip.samples.len());
                clip.samples.try_reserve(count)?;
                clip.samples.extend_from_slice(&samples[..count]);
                samples = &samples[count..];
                if clip.samples.len() == width {
                    emit(&clip)?;
                    clip.samples.clear();
                }
            }
            Ok(())
        })?;
        if !clip.samples.is_empty() {
            emit(&clip)?;
        }
        record.check_bounds(start, clip.sample_rate, frontend)
    }
}

fn output_count(records: &[Recording], to: ModelTask) -> usize {
    if to == ModelTask::Classify {
        records
            .iter()
            .map(|r| r.events.len() + r.intervals.len())
            .sum()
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
    clips: Clips<'_>,
) -> Result<()> {
    write_mapped(stage, index, to, clips, copy.then_some(copy_audio))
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
    mut clips: Clips<'_>,
    mut write_audio: Option<impl FnMut(&Recording, &Path, &str) -> Result<String>>,
) -> Result<()> {
    let dataset = &index.dataset;
    let stage = &fs::canonicalize(stage)?;
    let root = fs::canonicalize(&index.root)?;
    let crop = matches!(clips, Clips::Events(_));
    let mut groups = BTreeSet::new();
    if !matches!(clips, Clips::Whole) {
        groups.extend(index.groups.values());
    }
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
            ModelTask::Segment => {
                csv.write_record(["path", "group", "label", "start_time", "end_time"])?
            }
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
            // Generated recording groups must not alias an explicit group in any split.
            let mut fallback = String::new();
            if !matches!(clips, Clips::Whole) && !index.groups.contains_key(&record.path) {
                fallback.clone_from(&id);
                while groups.contains(&fallback) {
                    fallback.push('_');
                }
            }
            let group = index.groups.get(&record.path).unwrap_or(&fallback).as_str();
            // Referenced split CSVs can point outside the manifest directory.
            let original = relative_path(&root, &record.path).unwrap_or_else(|_| {
                record
                    .path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            });
            let mut source = |file: &str, samples: Option<[usize; 2]>| -> Result<()> {
                let Some(provenance) = &mut provenance else {
                    return Ok(());
                };
                let row = serde_json::json!({
                    "file": file,
                    "source": original,
                    "samples": samples,
                });
                serde_json::to_writer(&mut *provenance, &row)?;
                writeln!(provenance)?;
                Ok(())
            };
            if let Clips::Tags { seconds, report } = &mut clips {
                report.tag_windows(
                    record,
                    dataset.audio.as_ref(),
                    *seconds,
                    |audio, samples, labels| {
                        let file = format!("{id}-{:010}.wav", samples[0]);
                        audio.write_wav(stage.join(&file))?;
                        write_tags(&mut csv, &file, group, &dataset.class_names, labels.keys())?;
                        source(&file, Some(samples))
                    },
                )?;
            } else if let Clips::Events(padding) = clips {
                if record.labels.is_empty() {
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
                for (j, event) in record.occurrences().enumerate() {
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
                } else if to == ModelTask::Segment {
                    if record.intervals.is_empty() {
                        csv.write_record([file.as_str(), group, "", "", ""])?;
                    }
                    for interval in &record.intervals {
                        csv.serialize((
                            &file,
                            group,
                            &dataset.class_names[interval.class_id],
                            interval.start_time,
                            interval.end_time,
                        ))?;
                    }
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
                } else {
                    write_tags(
                        &mut csv,
                        &file,
                        group,
                        &dataset.class_names,
                        record.labels.iter(),
                    )?;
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

fn write_tags<'a>(
    csv: &mut csv::Writer<fs::File>,
    file: &str,
    group: &str,
    names: &[String],
    labels: impl ExactSizeIterator<Item = &'a usize>,
) -> Result<()> {
    if labels.len() == 0 {
        csv.write_record([file, group, ""])?;
    }
    for &id in labels {
        csv.write_record([file, group, &names[id]])?;
    }
    Ok(())
}
