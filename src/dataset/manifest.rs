use super::{Dataset, Event, Interval, Issue, Recording};
use crate::{ModelTask, Result, audio::is_audio_path, features::AudioConfig, validation::Split};
use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
};

// Keep YAML's own duplicate-key checks before converting map IDs to integers.
// Deserializing straight into a BTreeMap silently overwrites duplicate IDs.
fn parse_names(value: serde_yaml::Value) -> Result<Vec<String>> {
    use serde_yaml::Value;
    let values = match value {
        Value::Sequence(values) => values,
        Value::Mapping(map) => {
            let mut ordered = BTreeMap::new();
            for (key, name) in map {
                let id = key
                    .as_u64()
                    .or_else(|| key.as_str()?.parse().ok())
                    .context("class IDs must be nonnegative integers")?;
                ensure!(
                    ordered.insert(id, name).is_none(),
                    "duplicate class ID {id}"
                );
            }
            ensure!(
                ordered.keys().copied().eq(0..ordered.len() as u64),
                "names must use contiguous class IDs starting at zero"
            );
            ordered.into_values().collect()
        }
        _ => bail!("names must be a list of classes or a map from class ID to name"),
    };
    let mut names = Vec::with_capacity(values.len());
    let mut seen = BTreeSet::new();
    for value in values {
        let name = match value {
            Value::String(name) => name,
            Value::Number(number) if number.is_u64() => number.to_string(),
            _ => bail!("class names must be strings or nonnegative integers"),
        };
        validate_name(&name)?;
        ensure!(seen.insert(name.clone()), "duplicate class name {name:?}");
        names.push(name);
    }
    Ok(names)
}

fn validate_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty() && name == name.trim() && !name.chars().any(char::is_control),
        "invalid class name {name:?}. Use non-empty names without surrounding whitespace or control characters"
    );
    Ok(())
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged, deny_unknown_fields)]
enum Sources {
    One(PathBuf),
    Many(Vec<PathBuf>),
    Raven { audio: PathBuf, raven: PathBuf },
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    #[serde(default = "classify")]
    task: ModelTask,
    #[serde(default)]
    path: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    train: Option<Sources>,
    #[serde(skip_serializing_if = "Option::is_none")]
    val: Option<Sources>,
    #[serde(skip_serializing_if = "Option::is_none")]
    test: Option<Sources>,
    #[serde(skip_serializing_if = "Option::is_none")]
    names: Option<serde_yaml::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nc: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio: Option<AudioConfig>,
}

fn classify() -> ModelTask {
    ModelTask::Classify
}

pub(super) fn write(
    directory: &Path,
    task: ModelTask,
    names: &[String],
    audio: Option<AudioConfig>,
    csv: bool,
) -> Result<()> {
    let source = |name: &str| {
        let path = if csv {
            format!("{name}.csv")
        } else {
            name.to_owned()
        };
        directory
            .join(&path)
            .exists()
            .then(|| Sources::One(path.into()))
    };
    let manifest = Manifest {
        task,
        path: ".".into(),
        train: Some(source("train").context("missing output training split")?),
        val: source("val"),
        test: source("test"),
        names: (!names.is_empty())
            .then(|| serde_yaml::to_value(names))
            .transpose()?,
        nc: None,
        audio,
    };
    fs::write(
        directory.join("data.yaml"),
        serde_yaml::to_string(&manifest)?,
    )?;
    Ok(())
}

// A recording at the top level has no class name. An implicit directory
// dataset containing such a recording is an unlabeled collection.
fn folder_task(directory: &Path) -> Result<ModelTask> {
    for item in fs::read_dir(directory)? {
        let item = item?;
        if is_audio_path(item.path()) && item.file_type()?.is_file() {
            return Ok(ModelTask::Embeddings);
        }
    }
    Ok(ModelTask::Classify)
}

pub(super) fn directory_manifest(path: &Path) -> Option<PathBuf> {
    ["data.yaml", "data.yml"]
        .map(|name| path.join(name))
        .into_iter()
        .find(|p| p.is_file())
}

#[derive(Clone, Copy)]
pub(super) enum Mode {
    Train { pretrain: bool },
    Inspect(Option<ModelTask>),
    Validate(ModelTask),
}

pub(super) fn delimiter(path: &Path) -> Option<u8> {
    let ext = path.extension()?;
    if ext.eq_ignore_ascii_case("csv") {
        Some(b',')
    } else if ext.eq_ignore_ascii_case("tsv") {
        Some(b'\t')
    } else {
        None
    }
}

fn held_out(name: &OsStr) -> Option<Split> {
    match name.to_str()?.to_ascii_lowercase().as_str() {
        "val" | "valid" | "validation" => Some(Split::Val),
        "test" | "testing" => Some(Split::Test),
        _ => None,
    }
}

// A symlink must not turn a held-out split into implicit training data.
fn standalone_split(
    requested: Option<&OsStr>,
    resolved: Option<&OsStr>,
    mode: Mode,
) -> Result<Option<Split>> {
    let name = requested.and_then(held_out);
    let target = resolved.and_then(held_out);
    ensure!(
        name.is_none() || target.is_none() || name == target,
        "conflicting split names. Specify splits in data.yaml"
    );
    let split = name.or(target);
    if let Some(split) = split {
        ensure!(
            !matches!(mode, Mode::Train { .. }),
            "{split} is a held-out split. Provide training data or data.yaml"
        );
    }
    Ok(split)
}

fn standalone(path: &Path, split: Option<Split>, task: ModelTask) -> Result<(PathBuf, Manifest)> {
    let source = || Sources::One(path.to_owned());
    let manifest = Manifest {
        task,
        path: ".".into(),
        train: split.is_none().then(source),
        val: (split == Some(Split::Val)).then(source),
        test: (split == Some(Split::Test)).then(source),
        names: None,
        nc: None,
        audio: None,
    };
    Ok((
        path.parent().context("missing split directory")?.into(),
        manifest,
    ))
}

// Ignore empty class folders and unrelated output directories beside held-out splits.
fn unassigned_audio(root: &Path) -> Result<bool> {
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                if dir == root && held_out(&entry.file_name()).is_some() {
                    continue;
                }
                pending.push(entry.path());
            } else if is_audio_path(entry.path()) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn folders(path: PathBuf, mode: Mode) -> Result<Index> {
    let (mut train, mut val, mut test) = (None, None, None);
    for entry in fs::read_dir(&path)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_file() {
            continue;
        }
        let name = entry.file_name();
        let slot = match held_out(&name) {
            Some(Split::Val) => &mut val,
            Some(Split::Test) => &mut test,
            None if name.eq_ignore_ascii_case("train") => &mut train,
            None => continue,
        };
        if entry.path().is_dir() {
            if kind.is_symlink() && name.eq_ignore_ascii_case("train") {
                ensure!(
                    entry
                        .path()
                        .canonicalize()?
                        .file_name()
                        .and_then(held_out)
                        .is_none(),
                    "train/ points to a held-out split. Specify splits in data.yaml"
                );
            }
            ensure!(
                slot.is_none(),
                "multiple directories for the same split. Specify data.yaml"
            );
            *slot = Some(entry.path());
        }
    }
    if train.is_none() {
        if val.is_none() && test.is_none() {
            train = Some(path.clone());
        } else {
            ensure!(
                !matches!(mode, Mode::Train { .. }) && !unassigned_audio(&path)?,
                "found held-out folders without train/. Put training recordings in train/ or specify splits in data.yaml"
            );
        }
    }
    let first = train
        .as_ref()
        .or(val.as_ref())
        .or(test.as_ref())
        .context("no dataset split")?;
    let task = match mode {
        Mode::Validate(task) if train.is_none() => task,
        // Sites, dates and speakers may differ between splits.
        Mode::Train { pretrain: true } | Mode::Validate(ModelTask::Embeddings) => {
            ModelTask::Embeddings
        }
        _ => folder_task(first)?,
    };
    let manifest = Manifest {
        task,
        path: ".".into(),
        train: train.map(Sources::One),
        val: val.map(Sources::One),
        test: test.map(Sources::One),
        names: None,
        nc: None,
        audio: None,
    };
    let mut source = index(path, manifest, mode)?;
    source.inferred_splits = true;
    Ok(source)
}

fn read(requested: &Path, path: PathBuf, mode: Mode) -> Result<Index> {
    let path = if path.is_dir() {
        if let Some(yaml) = directory_manifest(&path) {
            yaml
        } else if let Some(split) = standalone_split(requested.file_name(), path.file_name(), mode)?
        {
            let task = match mode {
                Mode::Validate(task) => task,
                _ => folder_task(&path)?,
            };
            let (root, manifest) = standalone(&path, Some(split), task)?;
            return index(root, manifest, mode);
        } else {
            return folders(path, mode);
        }
    } else {
        path
    };
    let bytes = fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
    let manifest: Manifest = serde_yaml::from_slice(&bytes)
        .with_context(|| format!("invalid dataset YAML {}", path.display()))?;
    let root = path
        .parent()
        .context("missing manifest directory")?
        .join(&manifest.path);
    ensure!(root.is_dir(), "invalid dataset root {}", root.display());
    index(root, manifest, mode)
}

/// Keep indexing metadata out of the hot training path. Dataset writes need
/// the same group information and directory roots used for leakage checks.
pub(super) struct Index {
    pub dataset: Dataset,
    pub overlaps: Vec<Issue>,
    pub root: PathBuf,
    pub groups: BTreeMap<PathBuf, String>,
    directories: Vec<PathBuf>,
    inferred_splits: bool,
}

impl Index {
    pub fn disjoint(self) -> Result<Self> {
        if let Some(issue) = self.overlaps.first() {
            bail!(
                "split leakage at {}: {}",
                issue.path.display(),
                issue.message
            );
        }
        Ok(self)
    }

    // Writing under a scanned source would change the next dataset load.
    // Resolve the closest existing ancestor to account for symlinks.
    pub fn check_destination(&self, output: &Path) -> Result<()> {
        let output = std::path::absolute(output)?;
        let parent = output
            .ancestors()
            .find(|p| p.exists())
            .context("missing output root")?;
        let mut destination = fs::canonicalize(parent)?;
        for component in output.strip_prefix(parent)?.components() {
            if component == std::path::Component::ParentDir {
                destination.pop();
            } else {
                destination.push(component);
            }
        }
        for directory in &self.directories {
            ensure!(
                !destination.starts_with(directory),
                "choose an output directory outside the source split {}",
                directory.display()
            );
        }
        // Even a new directory changes folder discovery if its first component
        // would become a split on the next load.
        if self.inferred_splits
            && let Ok(relative) = destination.strip_prefix(&self.root)
            && let Some(name) = relative.iter().next()
        {
            ensure!(
                !name.eq_ignore_ascii_case("train") && held_out(name).is_none(),
                "choose an output directory outside inferred dataset splits in {}",
                self.root.display()
            );
        }
        Ok(())
    }
}

pub(super) fn load(path: &Path) -> Result<Index> {
    load_with_mode(path, Mode::Train { pretrain: false })
}

pub(super) fn load_with_mode(requested: &Path, mode: Mode) -> Result<Index> {
    let path = fs::canonicalize(requested)
        .with_context(|| format!("cannot open dataset {}", requested.display()))?;
    if !path.is_file() || delimiter(&path).is_none() {
        ensure!(
            !matches!(mode, Mode::Inspect(Some(_))),
            "--task applies only to a standalone CSV or TSV"
        );
        return read(requested, path, mode);
    }

    // Never pass split rows to the YAML parser or treat training data as held out.
    let split = standalone_split(requested.file_stem(), path.file_stem(), mode)?;
    let task = match mode {
        Mode::Train { .. } | Mode::Inspect(None) => {
            infer_task(table_reader(&path, true)?.headers()?)
        }
        Mode::Inspect(Some(task)) => Some(task),
        Mode::Validate(task) if split.is_some() => Some(task),
        Mode::Validate(_) => bail!(
            "for validation pass data.yaml or a split named val.csv, test.csv, val.tsv or test.tsv"
        ),
    };
    // A singular label column can describe either task. Parse as tags so the
    // normal loader can group repeated rows before counting distinct labels.
    let (root, manifest) = standalone(&path, split, task.unwrap_or(ModelTask::Tag))?;
    let mut index = index(root, manifest, mode)?;
    if task.is_none()
        && index
            .dataset
            .splits()
            .into_iter()
            .flat_map(|(_, records)| records)
            .all(|record| record.labels.len() == 1)
    {
        index.dataset.task = ModelTask::Classify;
    }
    Ok(index)
}

fn index(root: PathBuf, manifest: Manifest, mode: Mode) -> Result<Index> {
    let task = manifest.task;
    if let Some(audio) = &manifest.audio {
        audio.validate()?;
    }
    let names = manifest.names.map(parse_names).transpose()?;
    let read_split = |sources| RawSplit::read(&root, sources, task, names.as_deref());
    let mut train = if let Some(source) = manifest.train {
        let split = read_split(source).context("invalid train split")?;
        ensure!(
            !split.records.is_empty(),
            "training split contains no supported audio"
        );
        split
    } else {
        ensure!(
            matches!(mode, Mode::Validate(_) | Mode::Inspect(_)),
            "dataset needs a train split"
        );
        RawSplit::default()
    };
    let mut val = manifest
        .val
        .map(read_split)
        .transpose()
        .context("invalid val split")?
        .unwrap_or_default();
    let mut test = manifest
        .test
        .map(read_split)
        .transpose()
        .context("invalid test split")?
        .unwrap_or_default();
    ensure!(
        !train.records.is_empty() || !val.records.is_empty() || !test.records.is_empty(),
        "dataset needs a nonempty train, val or test split"
    );
    let class_names = names.unwrap_or_else(|| {
        if train.records.is_empty() {
            val.classes.union(&test.classes).cloned().collect()
        } else {
            train.classes.iter().cloned().collect()
        }
    });
    if task == ModelTask::Embeddings {
        ensure!(
            class_names.is_empty(),
            "omit names for unlabeled embeddings data"
        );
    } else {
        ensure!(!class_names.is_empty(), "provide names or labeled data");
    }
    if let Some(nc) = manifest.nc {
        ensure!(
            nc == class_names.len(),
            "nc differs from the number of class names"
        );
    }
    let ids = class_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let overlaps = find_overlaps([("train", &train), ("val", &val), ("test", &test)])?;
    let mut directories = Vec::new();
    let mut groups = BTreeMap::new();
    for split in [&mut train, &mut val, &mut test] {
        directories.append(&mut split.directories);
        groups.append(&mut split.groups);
    }
    let dataset = Dataset {
        task,
        train: train.resolve(&ids)?,
        val: val.resolve(&ids)?,
        test: test.resolve(&ids)?,
        class_names,
        audio: manifest.audio,
    };
    Ok(Index {
        dataset,
        overlaps,
        groups,
        directories,
        inferred_splits: false,
        root: fs::canonicalize(root)?,
    })
}

#[derive(Default)]
struct RawSplit {
    records: BTreeMap<PathBuf, RawRecording>,
    classes: BTreeSet<String>,
    groups: BTreeMap<PathBuf, String>,
    directories: Vec<PathBuf>,
    // Dense event CSVs commonly contain thousands of adjacent rows per file.
    last_file: Option<(PathBuf, PathBuf)>,
}

#[derive(Default)]
struct RawRecording {
    labels: BTreeSet<String>,
    events: Vec<RawEvent>,
}

struct RawEvent {
    label: String,
    start_time: f32,
    end_time: f32,
    band: Option<[f32; 2]>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    #[serde(alias = "file", alias = "filename")]
    path: PathBuf,
    #[serde(
        alias = "class",
        alias = "class_name",
        alias = "event_label",
        alias = "tag"
    )]
    label: Option<String>,
    labels: Option<String>,
    class_id: Option<usize>,
    confidence: Option<f32>,
    #[serde(alias = "group_id")]
    group: Option<String>,
    #[serde(alias = "start", alias = "onset")]
    start_time: Option<f32>,
    #[serde(alias = "end", alias = "offset")]
    end_time: Option<f32>,
    #[serde(alias = "low_hz")]
    low_freq: Option<f32>,
    #[serde(alias = "high_hz")]
    high_freq: Option<f32>,
}

const LABELS: [&str; 7] = [
    "label",
    "tag",
    "class",
    "class_name",
    "event_label",
    "labels",
    "class_id",
];
const TIMES: [[&str; 3]; 2] = [
    ["start_time", "start", "onset"],
    ["end_time", "end", "offset"],
];
const BANDS: [[&str; 2]; 2] = [["low_freq", "low_hz"], ["high_freq", "high_hz"]];

fn infer_task(headers: &csv::StringRecord) -> Option<ModelTask> {
    let has = |names: &[&str]| headers.iter().any(|name| names.contains(&name));
    if BANDS.iter().any(|names| has(names)) {
        Some(ModelTask::Detect)
    } else if TIMES.iter().any(|names| has(names)) {
        Some(ModelTask::Segment)
    } else if has(&["tag", "labels"]) {
        Some(ModelTask::Tag)
    } else if has(&LABELS) {
        None
    } else {
        Some(ModelTask::Embeddings)
    }
}

fn table_reader(file: &Path, flexible: bool) -> Result<csv::Reader<fs::File>> {
    csv::ReaderBuilder::new()
        .delimiter(delimiter(file).context("expected a CSV or TSV split")?)
        .flexible(flexible)
        .trim(csv::Trim::All)
        .from_path(file)
        .with_context(|| format!("cannot open split table {}", file.display()))
}

fn table_rows(
    file: &Path,
    mut reader: csv::Reader<fs::File>,
    headers: &csv::StringRecord,
    mut visit: impl FnMut(&csv::StringRecord, PathBuf) -> Result<()>,
) -> Result<()> {
    let mut columns = headers
        .iter()
        .enumerate()
        .filter(|(_, h)| matches!(*h, "filename" | "file" | "path"));
    let (Some((column, _)), None) = (columns.next(), columns.next()) else {
        bail!(
            "{} needs exactly one path, file or filename column",
            file.display()
        );
    };
    let parent = file.parent().unwrap_or(Path::new("."));
    for record in reader.records() {
        let mut record = record.with_context(|| format!("invalid CSV {}", file.display()))?;
        let line = record.position().map_or(0, |p| p.line());
        let here = || format!("{}:{line}", file.display());
        // A negative DCASE row can contain only the filename. Never pad
        // a partial annotation or silently discard extra columns.
        if record.len() != headers.len() {
            ensure!(
                record.len() == 1 && column == 0,
                "{}: expected {} columns",
                here(),
                headers.len()
            );
            for _ in 1..headers.len() {
                record.push_field("");
            }
        }
        ensure!(
            !record[column].is_empty(),
            "{}: empty recording path",
            here()
        );
        visit(&record, parent.join(&record[column])).with_context(here)?;
    }
    Ok(())
}

// Inference needs only the recording column. Labels, times and model IDs
// in an annotation or prediction table never change the audio being read.
pub(crate) fn table_paths(file: &Path) -> Result<Vec<PathBuf>> {
    let mut reader = table_reader(file, true)?;
    let headers = reader.headers()?.clone();
    let mut seen = HashSet::new();
    let mut ids = HashSet::new();
    let mut paths = Vec::new();
    table_rows(file, reader, &headers, |_, path| {
        ensure!(
            is_audio_path(&path),
            "expected an audio file, got {}",
            path.display()
        );
        // Preserve unreadable paths so --skip-errors can report them.
        if seen.insert(path.clone())
            && super::recording_id(&path)
                .ok()
                .is_none_or(|id| ids.insert(id))
        {
            paths.push(path);
        }
        Ok(())
    })?;
    ensure!(!paths.is_empty(), "no recordings in {}", file.display());
    Ok(paths)
}

impl RawSplit {
    fn read(
        root: &Path,
        sources: Sources,
        task: ModelTask,
        names: Option<&[String]>,
    ) -> Result<Self> {
        let mut split = Self::default();
        let sources = match sources {
            Sources::One(path) => vec![path],
            Sources::Many(paths) => paths,
            Sources::Raven { audio, raven } => {
                ensure!(
                    task == ModelTask::Detect,
                    "Raven tables require task: detect"
                );
                let audio = root.join(audio);
                let tables = root.join(raven);
                let folder = audio.is_dir();
                ensure!(
                    folder || delimiter(&audio).is_none(),
                    "pair Raven tables with a recording or folder"
                );
                if folder {
                    split.directories.push(fs::canonicalize(&audio)?);
                }
                for path in crate::recording_paths(&audio)? {
                    let table = if folder {
                        let mut name = path.strip_prefix(&audio)?.as_os_str().to_owned();
                        name.push(crate::tables::RAVEN_SUFFIX);
                        tables.join(name)
                    } else {
                        tables.clone()
                    };
                    split.raven(path, &table)?;
                }
                return Ok(split);
            }
        };
        for source in sources {
            let path = root.join(source);
            if path.is_dir() {
                ensure!(
                    task != ModelTask::Detect,
                    "detection needs a CSV or paired audio and Raven tables"
                );
                ensure!(
                    task != ModelTask::Segment,
                    "segmentation needs a CSV or TSV with event times"
                );
                split.directories.push(fs::canonicalize(&path)?);
                split.directory(&path, task, None)?;
            } else if delimiter(&path).is_some() {
                split.csv(&path, task, names)?;
            } else if task == ModelTask::Embeddings && is_audio_path(&path) {
                split.add(
                    Row {
                        path,
                        ..Default::default()
                    },
                    task,
                    names,
                )?;
            } else {
                bail!(
                    "expected a split directory, CSV or TSV at {}",
                    path.display()
                );
            }
        }
        Ok(split)
    }

    fn directory(&mut self, dir: &Path, task: ModelTask, class: Option<&str>) -> Result<()> {
        for entry in fs::read_dir(dir).with_context(|| format!("cannot read {}", dir.display()))? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                if class.is_none() && task != ModelTask::Embeddings {
                    let name = entry
                        .file_name()
                        .into_string()
                        .map_err(|_| anyhow::anyhow!("class name must be UTF-8"))?;
                    if name.starts_with('.') {
                        continue;
                    }
                    validate_name(&name)?;
                    // Register a label only when add() sees audio. Otherwise
                    // a run directory created beside class folders changes
                    // the label table and invalidates the saved checkpoint.
                    self.directory(&path, task, Some(&name))?;
                } else {
                    self.directory(&path, task, class)?;
                }
            } else if is_audio_path(&path) {
                ensure!(
                    class.is_some() || task == ModelTask::Embeddings,
                    "put {} in a class directory or use a labeled CSV",
                    path.display()
                );
                self.add(
                    Row {
                        path,
                        label: class.map(str::to_owned),
                        ..Default::default()
                    },
                    task,
                    None,
                )?;
            }
        }
        Ok(())
    }

    fn raven(&mut self, path: PathBuf, table: &Path) -> Result<()> {
        // resolve() merges identical events from Raven's waveform and spectrogram views.
        let mut empty = true;
        crate::tables::read_raven(table, |label, [start, end, low, high]| {
            empty = false;
            self.add(
                Row {
                    path: path.clone(),
                    label: Some(label.to_owned()),
                    start_time: Some(start),
                    end_time: Some(end),
                    low_freq: Some(low),
                    high_freq: Some(high),
                    ..Default::default()
                },
                ModelTask::Detect,
                None,
            )
        })?;
        if empty {
            self.add(
                Row {
                    path,
                    ..Default::default()
                },
                ModelTask::Detect,
                None,
            )?;
        }
        Ok(())
    }

    fn csv(&mut self, file: &Path, task: ModelTask, names: Option<&[String]>) -> Result<()> {
        let mut reader = table_reader(file, task == ModelTask::Segment)?;
        let headers = reader.headers()?.clone();
        let labels = headers.iter().filter(|h| LABELS.contains(h)).count();
        ensure!(
            labels == usize::from(task != ModelTask::Embeddings),
            "{} must have exactly {} label column(s) for this task",
            file.display(),
            usize::from(task != ModelTask::Embeddings)
        );
        if headers.iter().any(|h| h == "class_id") {
            ensure!(
                names.is_some(),
                "{} uses class_id, which requires an explicit names table in data.yaml",
                file.display()
            );
        }
        if matches!(task, ModelTask::Segment | ModelTask::Detect) {
            for aliases in TIMES {
                ensure!(
                    headers.iter().any(|h| aliases.contains(&h)),
                    "missing {} column in {}",
                    aliases[0],
                    file.display()
                );
            }
            for [field, alias] in BANDS {
                let present = headers.iter().any(|h| h == field || h == alias);
                ensure!(
                    present == (task == ModelTask::Detect),
                    "{} {field} column in {}",
                    if present { "unexpected" } else { "missing" },
                    file.display()
                );
            }
        }
        table_rows(file, reader, &headers, |record, path| {
            let mut row: Row = record.deserialize(Some(&headers))?;
            row.path = path;
            self.add(row, task, names)
        })
    }

    fn add(&mut self, row: Row, task: ModelTask, names: Option<&[String]>) -> Result<()> {
        // A reviewed event CSV can retain its original model confidence.
        ensure!(
            row.confidence.is_none_or(|x| (0.0..=1.0).contains(&x)),
            "confidence must be in [0,1]"
        );
        let path = if let Some((source, canonical)) = &self.last_file
            && source == &row.path
        {
            canonical.clone()
        } else {
            ensure!(
                is_audio_path(&row.path) && row.path.is_file(),
                "missing or unsupported audio file {}",
                row.path.display()
            );
            let canonical = fs::canonicalize(&row.path)
                .with_context(|| format!("cannot resolve {}", row.path.display()))?;
            self.last_file = Some((row.path, canonical.clone()));
            canonical
        };
        let labels = if let Some(id) = row.class_id {
            vec![
                names
                    .and_then(|table| table.get(id))
                    .with_context(|| format!("unknown class_id {id}"))?
                    .clone(),
            ]
        } else if let Some(labels) = row.labels {
            labels.split('|').map(|s| s.trim().to_owned()).collect()
        } else {
            row.label.into_iter().collect::<Vec<_>>()
        };
        for name in &labels {
            validate_name(name)?;
        }
        ensure!(
            task != ModelTask::Classify || labels.len() == 1,
            "classification requires exactly one class per recording"
        );
        let bounds = [row.start_time, row.end_time, row.low_freq, row.high_freq];
        let event = if matches!(task, ModelTask::Detect | ModelTask::Segment) && !labels.is_empty()
        {
            ensure!(labels.len() == 1, "use one row per event");
            let [Some(start_time), Some(end_time), low, high] = bounds else {
                bail!("an event requires start_time,end_time");
            };
            let band = if task == ModelTask::Detect {
                let (Some(low), Some(high)) = (low, high) else {
                    bail!("a detection requires low_freq,high_freq");
                };
                super::check_coordinates([start_time, end_time, low, high])?;
                Some([low, high])
            } else {
                super::check_times(start_time, end_time)?;
                None
            };
            Some(RawEvent {
                label: labels[0].clone(),
                start_time,
                end_time,
                band,
            })
        } else {
            ensure!(
                bounds.iter().all(Option::is_none),
                "coordinates require a labeled event"
            );
            None
        };
        if let Some(group) = row.group {
            let previous = self
                .groups
                .entry(path.clone())
                .or_insert_with(|| group.clone());
            ensure!(
                *previous == group,
                "conflicting groups for {}",
                path.display()
            );
        }
        if let Some(previous) = self.records.get(&path) {
            ensure!(
                previous.labels.is_empty() == labels.is_empty(),
                "{} occurs as both labeled and background",
                path.display()
            );
            ensure!(
                task != ModelTask::Classify || previous.labels.contains(&labels[0]),
                "multiple classes for {}",
                path.display()
            );
        }
        self.classes.extend(labels.iter().cloned());
        let record = self.records.entry(path).or_default();
        record.labels.extend(labels);
        record.events.extend(event);
        Ok(())
    }

    fn resolve(self, ids: &HashMap<&str, usize>) -> Result<Vec<Recording>> {
        self.records
            .into_iter()
            .map(|(path, raw)| {
                let id = |name: &str| {
                    ids.get(name)
                        .copied()
                        .with_context(|| format!("unknown class {name:?} for {}", path.display()))
                };
                let mut labels = raw
                    .labels
                    .iter()
                    .map(|name| id(name))
                    .collect::<Result<Vec<_>>>()?;
                labels.sort_unstable();
                let mut events = Vec::new();
                let mut intervals = Vec::new();
                for RawEvent {
                    label,
                    start_time,
                    end_time,
                    band,
                } in raw.events
                {
                    let class_id = id(&label)?;
                    if let Some([low_freq, high_freq]) = band {
                        events.push(Event {
                            class_id,
                            start_time,
                            end_time,
                            low_freq,
                            high_freq,
                        });
                    } else {
                        intervals.push(Interval {
                            class_id,
                            start_time,
                            end_time,
                        });
                    }
                }
                Interval::sort_unique(&mut intervals);
                Event::sort_unique(&mut events);
                Ok(Recording {
                    path,
                    labels,
                    events,
                    intervals,
                })
            })
            .collect()
    }
}

fn find_overlaps(splits: [(&str, &RawSplit); 3]) -> Result<Vec<Issue>> {
    let mut files = BTreeMap::new();
    let mut groups = BTreeMap::new();
    let mut issues = Vec::new();
    for (name, split) in splits {
        for path in split.records.keys() {
            if let Some(other) = files.insert(super::recording_id(path)?, name) {
                issues.push(Issue {
                    path: path.clone(),
                    message: if other == name {
                        format!("duplicate recording in {name}")
                    } else {
                        format!("recording occurs in {other} and {name}")
                    },
                });
            }
        }
        for (path, group) in &split.groups {
            if let Some(other) = groups.insert(group, name)
                && other != name
            {
                issues.push(Issue {
                    path: path.clone(),
                    message: format!("group {group:?} occurs in {other} and {name}"),
                });
            }
        }
    }
    Ok(issues)
}
