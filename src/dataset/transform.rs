use super::{Dataset, Event, Interval, Recording, ResampleReport, manifest};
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

mod crops;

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
    /// Input boxes clipped to the target passband, before merging duplicates.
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
                check_source(record, data.audio.as_ref())?;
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
            if dry_run {
                for record in split {
                    crops::extract(record, dataset.audio.as_ref(), padding, None, |_, _, _| {
                        Ok(())
                    })?;
                }
            }
        } else if to == ModelTask::Tag {
            for record in split {
                if matches!(dataset.task, ModelTask::Detect | ModelTask::Segment) {
                    check_source(record, dataset.audio.as_ref())?;
                }
                report.output_labels += record.labels.len();
            }
        }
    }
    if !dry_run {
        write_output(out_dir, |stage| {
            let output = match (to, window_size) {
                (ModelTask::Tag, Some(seconds)) => AudioOutput::TagWindows {
                    seconds,
                    report: &mut report,
                },
                (ModelTask::Classify, _) => AudioOutput::Crops(padding),
                (ModelTask::Detect | ModelTask::Segment, _) => AudioOutput::Reference,
                _ => AudioOutput::Copy,
            };
            write_dataset(stage, &index, to, output)
        })?;
    }
    Ok(report)
}

fn check_source(record: &Recording, frontend: Option<&AudioConfig>) -> Result<()> {
    let info = AudioSource::from(&record.path).inspect()?;
    record.check_bounds(info.source_samples, info.source_rate, frontend)
}

/// One policy determines file creation, grouping and provenance for every split.
pub(super) enum AudioOutput<'a> {
    Reference,
    Copy,
    Resample(&'a mut ResampleReport),
    Crops(f32),
    TagWindows {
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
                // Only replace the analysis band. Reject bad timestamps or
                // impossible source frequencies before clipping anything.
                check_source(record, None)?;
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
                    if lo < low || hi > high {
                        event.low_freq = lo.max(low);
                        event.high_freq = hi.min(high);
                        self.clipped_events += 1;
                    }
                }
                Event::sort_unique(&mut record.events);
                self.output_labels += record.events.len();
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
    let parent = crate::paths::create_parent(out_dir)?;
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
    let relative = crate::paths::relative_to(directory, file)
        .context("use --copy when writing a split on another drive")?;
    let path = relative
        .to_str()
        .context("CSV references need UTF-8 filenames. Use --copy")?;
    Ok(if cfg!(windows) {
        path.replace('\\', "/")
    } else {
        path.to_owned()
    })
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

/// Split manifests beside the staged directory preserve relative references.
pub(super) fn write_dataset(
    stage: &Path,
    index: &manifest::Index,
    to: ModelTask,
    mut output: AudioOutput<'_>,
) -> Result<()> {
    let dataset = &index.dataset;
    let stage = &fs::canonicalize(stage)?;
    let crop = matches!(output, AudioOutput::Crops(_));
    let clips = crop || matches!(output, AudioOutput::TagWindows { .. });
    let mut groups = BTreeSet::new();
    if clips {
        groups.extend(index.groups.values());
    }
    let names = match to {
        ModelTask::Embeddings => &[][..],
        _ => dataset.class_names.as_slice(),
    };
    let mut provenance = (!matches!(output, AudioOutput::Reference))
        .then(|| fs::File::create(stage.join("sources.jsonl")))
        .transpose()?
        .map(BufWriter::new);
    for (split, records) in dataset.splits() {
        if records.is_empty() || (crop && output_count(records, to) == 0) {
            continue;
        }
        if provenance.is_some() {
            fs::create_dir(stage.join(split))?;
        }
        let mut csv = csv::Writer::from_path(stage.join(format!("{split}.csv")))?;
        csv.write_record(["path", "group"].iter().chain(to.label_columns()))?;
        for (i, record) in records.iter().enumerate() {
            let id = format!("{split}/{i:06}");
            // Generated recording groups must not alias an explicit group in any split.
            let mut generated;
            let group = match index.groups.get(&record.path) {
                Some(group) => group.as_str(),
                None if clips => {
                    generated = id.clone();
                    while groups.contains(&generated) {
                        generated.push('_');
                    }
                    &generated
                }
                None => "",
            };
            // Referenced split CSVs can point outside the manifest directory.
            let original = provenance.as_ref().map(|_| {
                relative_path(&index.root, &record.path).unwrap_or_else(|_| {
                    record
                        .path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned()
                })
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
            let file = match &mut output {
                AudioOutput::Reference => relative_path(stage, &record.path)?,
                AudioOutput::Copy => copy_audio(record, stage, &id)?,
                AudioOutput::Resample(report) => {
                    let file = format!("{id}.wav");
                    report.process(record, dataset.audio.as_ref(), Some(&stage.join(&file)))?;
                    file
                }
                AudioOutput::TagWindows { seconds, report } => {
                    report.tag_windows(
                        record,
                        dataset.audio.as_ref(),
                        *seconds,
                        |audio, samples, labels| {
                            let file = format!("{id}-{:010}.wav", samples[0]);
                            audio.write_wav(stage.join(&file))?;
                            write_tags(&mut csv, &[&file, group], names, labels.keys())?;
                            source(&file, Some(samples))
                        },
                    )?;
                    continue;
                }
                AudioOutput::Crops(padding) => {
                    crops::extract(
                        record,
                        dataset.audio.as_ref(),
                        *padding,
                        Some((stage, &id)),
                        |file, class_id, samples| {
                            csv.write_record([file, group, &names[class_id]])?;
                            source(file, Some(samples))
                        },
                    )?;
                    continue;
                }
            };
            record.write_labels(&mut csv, &[&file, group], to, names)?;
            source(&file, None)?;
        }
        csv.flush()?;
    }
    if let Some(writer) = &mut provenance {
        writer.flush()?;
    }
    manifest::write(stage, to, names, dataset.audio.clone(), true)
}

impl Recording {
    /// Demo tables start with the path. Transformed splits also include a group.
    pub(super) fn write_labels(
        &self,
        csv: &mut csv::Writer<fs::File>,
        key: &[&str],
        task: ModelTask,
        names: &[String],
    ) -> Result<()> {
        match task {
            ModelTask::Classify | ModelTask::Tag => {
                write_tags(csv, key, names, self.labels.iter())?
            }
            ModelTask::Embeddings => csv.write_record(key)?,
            _ if self.labels.is_empty() => {
                csv.write_record(
                    key.iter()
                        .copied()
                        .chain(std::iter::repeat_n("", task.label_columns().len())),
                )?;
            }
            ModelTask::Segment => {
                for e in &self.intervals {
                    csv.serialize((key, &names[e.class_id], e.start_time, e.end_time))?;
                }
            }
            ModelTask::Detect => {
                for e in &self.events {
                    csv.serialize((
                        key,
                        &names[e.class_id],
                        e.start_time,
                        e.end_time,
                        e.low_freq,
                        e.high_freq,
                    ))?;
                }
            }
        }
        Ok(())
    }
}

fn write_tags<'a>(
    csv: &mut csv::Writer<fs::File>,
    key: &[&str],
    names: &[String],
    labels: impl ExactSizeIterator<Item = &'a usize>,
) -> Result<()> {
    if labels.len() == 0 {
        csv.serialize((key, ""))?;
    }
    for &id in labels {
        csv.serialize((key, &names[id]))?;
    }
    Ok(())
}
