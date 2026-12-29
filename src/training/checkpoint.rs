use super::{TrainOptions, byol::Target, ema::Ema, transfer};
use crate::{
    Device, ModelSpec, Result, artifact, dataset::Dataset, models::AudioNet,
    validation::ValidationOptions,
};
use anyhow::{Context, ensure};
use burn::{
    module::Module,
    optim::{AdamWConfig, ModuleOptimizer, OptimizerRecord},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

const VERSION: u32 = 1;
const MODEL: &str = "model.bpk";
const EMA: &str = "ema.bpk";
const TARGET: &str = "target.bpk";
const OPTIMIZER: &str = "optimizer.bpk";

/// A completed epoch. Keeping the measured history together with the model lets
/// a resumed run rebuild exactly the report that belongs to the restored epoch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Epoch {
    pub epoch: usize,
    pub optimizer_steps: usize,
    pub learning_rate: f64,
    pub loss: f64,
    pub fitness: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct State {
    pub spec: ModelSpec,
    pub data: PathBuf,
    /// Local warm start. Older checkpoints also stored resolved cache paths here.
    #[serde(default)]
    pub pretrained: Option<PathBuf>,
    /// Replay resolves the preset through the current cache. Resume only needs its own weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<crate::ModelId>,
    pub dataset_fingerprint: String,
    #[serde(default)]
    pub source_classes: usize,
    #[serde(default)]
    pub teacher_sha256: Option<String>,
    #[serde(default)]
    pub background_sha256: Option<String>,
    pub options: TrainOptions,
    pub history: Vec<Epoch>,
    pub best_epoch: usize,
    /// Validation cutoff for the model at this checkpoint, independent of the
    /// metric used to choose the winning epoch. Never comes from a test split.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epoch_confidence: Option<f32>,
    /// Strict gains reset patience. A less noisy epoch can also win a tie.
    #[serde(default)]
    pub last_gain_epoch: usize,
    /// Older embedding runs compared views within the compute batch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retrieval_group_size: Option<usize>,
}

impl State {
    fn epoch_f1_settings(&self) -> Option<ValidationOptions> {
        self.epoch_confidence.map(|confidence| ValidationOptions {
            confidence,
            ..self.options.validation_options()
        })
    }

    // Keep the training specification stable across checkpoint comparisons.
    pub(super) fn export_spec(&self) -> ModelSpec {
        let mut spec = self.spec.clone();
        spec.best_f1_settings = self.epoch_f1_settings();
        spec
    }
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    state: State,
    model_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ema_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    target_sha256: Option<String>,
    optimizer_sha256: String,
}

pub(super) fn fingerprint(dataset: &Dataset) -> Result<String> {
    // Same-size edits to audio are common. Include the encoded content along
    // with ordered annotations, splits and frontend settings.
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(dataset)?);
    for (_, records) in dataset.splits() {
        for record in records {
            hash_recording(&mut hash, &record.path)?;
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

// Validation and test audio never enter a benchmark. Relative names let the
// same workload replay in a different checkout or a fresh temporary folder.
pub(super) fn benchmark_fingerprint(dataset: &Dataset, data: &Path) -> Result<String> {
    let root = if data.is_dir() {
        data
    } else {
        data.parent().context("missing dataset root")?
    };
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(&(
        dataset.task,
        &dataset.class_names,
        &dataset.audio,
    ))?);
    for record in &dataset.train {
        let name = record
            .path
            .strip_prefix(root)
            .unwrap_or(&record.path)
            .to_string_lossy()
            .replace('\\', "/");
        hash.update(serde_json::to_vec(&(name, &record.labels, &record.events))?);
        if !record.intervals.is_empty() {
            hash.update(serde_json::to_vec(&record.intervals)?);
        }
        hash_recording(&mut hash, &record.path)?;
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn hash_recording(hash: &mut Sha256, path: &Path) -> Result<()> {
    let mut file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    hash.update(file.metadata()?.len().to_le_bytes());
    io::copy(&mut file, hash)?;
    Ok(())
}

pub(super) use crate::artifact::digest;

pub(super) fn optimizer(options: &TrainOptions) -> ModuleOptimizer {
    AdamWConfig::new()
        .with_epsilon(1e-8)
        .with_weight_decay(options.weight_decay)
        .init()
}

pub(super) fn save(
    root: &Path,
    also_best: bool,
    state: &State,
    net: &AudioNet,
    ema: Option<&Ema>,
    target: Option<&Target>,
    optimizer: &ModuleOptimizer,
) -> Result<()> {
    ensure!(state.options.ema == ema.is_some(), "inconsistent EMA state");
    ensure!(
        state.options.byol() == target.is_some(),
        "inconsistent BYOL target"
    );
    let dir = root.parent().context("missing checkpoint parent")?;
    fs::create_dir_all(dir)?;
    let stage = tempfile::Builder::new()
        .prefix(".staging-")
        .tempdir_in(dir)?;
    let model = stage.path().join(MODEL);
    let opt = stage.path().join(OPTIMIZER);
    // Raw parameters and optimizer slots use the same persistent Burn parameter IDs.
    let store = |path: &Path, format: &str| {
        BurnpackStore::from_file(path)
            .metadata("waylon.format", format)
            .with_to_adapter(artifact::FiniteWeights)
    };
    net.save_into(&mut store(&model, "waylon-training-v1"))?;
    let ema_sha256 = if let Some(average) = ema {
        let path = stage.path().join(EMA);
        average.0.save_into(&mut store(&path, "waylon-ema-v1"))?;
        Some(digest(&path)?)
    } else {
        None
    };
    let target_sha256 = if let Some(target) = target {
        let path = stage.path().join(TARGET);
        // Flush the target's independent normalization buffers.
        target
            .0
            .valid()
            .save_into(&mut store(&path, "waylon-target-v1"))?;
        Some(digest(&path)?)
    } else {
        None
    };
    optimizer.to_record().save(&opt)?;
    let manifest = Manifest {
        version: VERSION,
        state: state.clone(),
        model_sha256: digest(&model)?,
        ema_sha256,
        target_sha256,
        optimizer_sha256: digest(&opt)?,
    };
    fs::write(
        stage.path().join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    // Both names refer to this same epoch. Serialize, download device tensors
    // and hash each payload just once. Use independent files so a later edit
    // to "last" can never corrupt the retained best checkpoint.
    let best = if also_best {
        Some(stage_copy(stage.path(), dir, &state.options)?)
    } else {
        None
    };
    commit(root, stage)?;
    if let Some(best) = best {
        commit(&dir.join("best"), best)?;
    }
    Ok(())
}

fn stage_copy(source: &Path, parent: &Path, options: &TrainOptions) -> Result<tempfile::TempDir> {
    let stage = tempfile::Builder::new()
        .prefix(".staging-")
        .tempdir_in(parent)?;
    let files = [
        Some(MODEL),
        Some(OPTIMIZER),
        Some("manifest.json"),
        options.ema.then_some(EMA),
        options.byol().then_some(TARGET),
    ];
    for name in files.into_iter().flatten() {
        fs::copy(source.join(name), stage.path().join(name))?;
    }
    Ok(stage)
}

fn best_manifest(path: &Path, state: &State) -> Result<Manifest> {
    let manifest = read_manifest(path)?;
    ensure!(
        manifest.state.history == state.history[..state.best_epoch]
            && manifest.state.best_epoch == state.best_epoch
            && manifest.state.options.byol() == state.options.byol()
            && manifest.state.options.ema == state.options.ema
            && manifest.state.spec == state.spec
            && manifest.state.dataset_fingerprint == state.dataset_fingerprint,
        "best checkpoint does not match the resumed run"
    );
    Ok(manifest)
}

/// Recover a prior winner even when the validation log was not backed up.
pub(super) fn best_f1_settings(path: &Path, state: &State) -> Result<Option<ValidationOptions>> {
    if state.best_epoch == state.history.len() {
        return Ok(state.epoch_f1_settings());
    }
    Ok(best_manifest(path, state)?.state.epoch_f1_settings())
}

/// Verify an earlier winner in place or copy it to a new run. When last won,
/// it is also the recovery source for an interrupted promotion to best.
pub(super) fn retain_best(source: &Path, target: &Path, state: &State) -> Result<()> {
    let parent = target.parent().context("missing checkpoint parent")?;
    fs::create_dir_all(parent)?;
    let stage = (source != target)
        .then(|| stage_copy(source, parent, &state.options))
        .transpose()?;
    let path = stage.as_ref().map_or(source, |dir| dir.path());
    let manifest = best_manifest(path, state)?;
    for (name, hash) in [
        (MODEL, Some(manifest.model_sha256)),
        (OPTIMIZER, Some(manifest.optimizer_sha256)),
        (EMA, manifest.ema_sha256),
        (TARGET, manifest.target_sha256),
    ] {
        if let Some(hash) = hash {
            ensure!(
                digest(&path.join(name))? == hash,
                "best checkpoint has invalid {name}"
            );
        }
    }
    if let Some(stage) = stage {
        commit(target, stage)?;
    }
    Ok(())
}

fn commit(root: &Path, stage: tempfile::TempDir) -> Result<()> {
    // Stage every payload before moving a previous complete generation aside.
    let backup = stage.path().with_extension("previous");
    let had_previous = root.exists();
    if had_previous {
        ensure!(
            fs::symlink_metadata(root)?.is_dir(),
            "{} is not a checkpoint directory",
            root.display()
        );
        let previous: Manifest = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)
            .context("reading previous checkpoint manifest")?;
        ensure!(
            previous.version == VERSION,
            "unrecognized previous checkpoint version"
        );
        for item in fs::read_dir(root)? {
            let item = item?;
            let name = item.file_name();
            let known = matches!(name.to_str(), Some(MODEL | OPTIMIZER | "manifest.json"))
                || (name == EMA && previous.ema_sha256.is_some())
                || (name == TARGET && previous.target_sha256.is_some());
            ensure!(
                item.file_type()?.is_file() && known,
                "refusing to replace unrecognized checkpoint content {}",
                item.path().display()
            );
        }
        fs::rename(root, &backup).context("moving the previous checkpoint aside")?;
    }
    if let Err(e) = fs::rename(stage.path(), root) {
        if had_previous {
            fs::rename(&backup, root)?;
        }
        return Err(e.into());
    }
    if had_previous {
        fs::remove_dir_all(backup).context("retiring the previous checkpoint")?;
    }
    Ok(())
}

fn read_manifest(path: &Path) -> Result<Manifest> {
    let file = path.join("manifest.json");
    let manifest: Manifest = serde_json::from_slice(&fs::read(&file).with_context(|| {
        format!(
            "opening {}. Use a checkpoint directory for resume",
            file.display()
        )
    })?)?;
    ensure!(
        manifest.version == VERSION,
        "unsupported training checkpoint version"
    );
    let state = &manifest.state;
    if let Some(id) = state.preset {
        ensure!(
            state.pretrained.is_none() && id == state.spec.architecture,
            "inconsistent checkpoint initialization"
        );
    }
    ensure!(
        state.options.ema == manifest.ema_sha256.is_some(),
        "inconsistent checkpoint EMA state"
    );
    ensure!(
        state.options.byol() == manifest.target_sha256.is_some(),
        "inconsistent checkpoint BYOL target"
    );
    state.options.validate(state.spec.task)?;
    if state.epoch_confidence.is_some() {
        ensure!(
            state.options.validation_enabled,
            "unexpected validation cutoff"
        );
        state.export_spec().validate()?;
    }
    ensure!(
        !state.history.is_empty()
            && state.history.len() <= state.options.epochs
            && (1..=state.history.len()).contains(&state.best_epoch)
            && state.last_gain_epoch <= state.best_epoch
            && state
                .history
                .iter()
                .enumerate()
                .all(|(i, e)| e.epoch == i + 1),
        "inconsistent training progress"
    );
    Ok(manifest)
}

pub(super) fn read_validation(
    path: &Path,
    best_f1: bool,
) -> Result<(crate::ModelId, crate::ModelTask, ValidationOptions)> {
    let state = read_manifest(path)?.state;
    let options = if best_f1 {
        state.export_spec().best_f1_settings()?
    } else {
        state.options.validation_options()
    };
    Ok((state.spec.architecture, state.spec.task, options))
}

fn read_payload(path: &Path, expected: &str, name: &str) -> Result<burn_pack::Bytes> {
    // Keep file mappings out of the training graph. A Windows process cannot
    // reliably rename a checkpoint directory containing live mapped weights.
    let file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let len = file.metadata()?.len();
    ensure!(
        len <= burn_pack::MAX_FILE_SIZE,
        "{name} exceeds the Burnpack size limit"
    );
    let bytes = artifact::read_aligned(file, usize::try_from(len)?)
        .with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes[..])) == expected,
        "{name} checksum mismatch"
    );
    Ok(bytes)
}

fn load_raw(path: &Path, device: &Device, manifest: &Manifest) -> Result<AudioNet> {
    let state = &manifest.state;
    let bytes = read_payload(
        &path.join(MODEL),
        &manifest.model_sha256,
        "checkpoint model",
    )?;
    let mut net = state
        .options
        .init_model(&state.spec, state.source_classes, device)?;
    artifact::check_applied(net.load_from(&mut BurnpackStore::from_bytes(Some(bytes)))?)?;
    Ok(net)
}

fn load_average(path: &Path, hash: &str, net: &mut AudioNet) -> Result<()> {
    let bytes = read_payload(&path.join(EMA), hash, "EMA")?;
    artifact::check_applied(net.load_from(&mut BurnpackStore::from_bytes(Some(bytes)))?)
}

pub(super) struct Restored {
    pub state: State,
    pub model: AudioNet,
    pub ema: Option<Ema>,
    pub target: Option<Target>,
    pub optimizer: ModuleOptimizer,
}

pub(super) fn load(path: &Path, device: &Device) -> Result<Restored> {
    let manifest = read_manifest(path)?;
    let mut model = load_raw(path, device, &manifest)?;
    let state = &manifest.state;
    transfer::tune(
        &mut model,
        state.spec.architecture,
        state.options.train_backbone,
    )?;
    let target = if let Some(hash) = &manifest.target_sha256 {
        let bytes = read_payload(&path.join(TARGET), hash, "BYOL target")?;
        // Copy stage freezing and parameter IDs from the restored online model.
        let mut target = Target::new(&model);
        artifact::check_applied(
            target
                .0
                .load_from(&mut BurnpackStore::from_bytes(Some(bytes)))?,
        )?;
        Some(target)
    } else {
        None
    };
    let ema = if let Some(hash) = &manifest.ema_sha256 {
        // Clone the restored graph to keep running-buffer IDs in sync.
        let mut average = Ema::new(&model);
        load_average(path, hash, &mut average.0)?;
        Some(average)
    } else {
        None
    };
    let bytes = read_payload(
        &path.join(OPTIMIZER),
        &manifest.optimizer_sha256,
        "optimizer",
    )?;
    let record = OptimizerRecord::from_bytes(bytes)?;
    ensure!(!record.is_empty(), "checkpoint has no optimizer state");
    let optimizer = optimizer(&manifest.state.options).try_load_record(record)?;
    Ok(Restored {
        state: manifest.state,
        model,
        ema,
        target,
        optimizer,
    })
}

/// Read only the weights used for validation and deployment.
pub(super) fn load_for_inference(path: &Path, device: &Device) -> Result<(State, AudioNet)> {
    let manifest = read_manifest(path)?;
    let model = if let Some(hash) = &manifest.ema_sha256 {
        let mut net = manifest.state.spec.init(device)?.for_inference();
        load_average(path, hash, &mut net)?;
        net
    } else {
        load_raw(path, device, &manifest)?
    };
    Ok((manifest.state, model.inference_snapshot()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_preserves_presets_and_legacy_local_paths() -> Result<()> {
        use crate::training::{TrainingInitialization, TrainingRequest, report};
        use crate::{ModelId, ModelTask};

        let run = tempfile::tempdir()?;
        let mut manifest = serde_json::json!({
            "version": VERSION,
            "state": {
                "spec": ModelSpec::new(ModelId::Mn04, ModelTask::Tag, vec!["rain".into()]),
                "preset": "mn04",
                "data": "demo",
                "dataset_fingerprint": "",
                "options": {},
                "history": [{"epoch": 1, "optimizer_steps": 1, "learning_rate": 0.001,
                             "loss": 0.5, "fitness": 0.6}],
                "best_epoch": 1
            },
            "model_sha256": "",
            "optimizer_sha256": ""
        });
        let replay = |document: &serde_json::Value| -> Result<TrainingInitialization> {
            fs::write(
                run.path().join("manifest.json"),
                serde_json::to_vec(document)?,
            )?;
            let state = read_manifest(run.path())?.state;
            report::begin(run.path(), None, &state, &Device::flex())?;
            Ok(TrainingRequest::from_config(run.path().join("args.yaml"))?.initialization)
        };
        assert!(matches!(
            replay(&manifest)?,
            TrainingInitialization::Preset(ModelId::Mn04)
        ));
        manifest["state"]["preset"] = "mn10".into();
        assert!(replay(&manifest).is_err());
        manifest["state"]["preset"] = "mn04".into();
        manifest["state"]["pretrained"] = "original.bpk".into();
        assert!(replay(&manifest).is_err());
        manifest["state"].as_object_mut().unwrap().remove("preset");
        assert!(matches!(
            replay(&manifest)?,
            TrainingInitialization::Pretrained(path) if path == run.path().join("original.bpk")
        ));
        Ok(())
    }

    #[test]
    fn verified_payload_survives_checkpoint_rotation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let last = dir.path().join("last");
        fs::create_dir(&last)?;
        let path = last.join(OPTIMIZER);
        fs::write(&path, b"old")?;
        let hash = artifact::digest(&path)?;
        let bytes = read_payload(&path, &hash, "optimizer")?;
        fs::rename(&last, dir.path().join("previous"))?;
        fs::create_dir(&last)?;
        fs::write(&path, b"new")?;
        assert_eq!(&bytes[..], b"old");
        assert!(read_payload(&path, &hash, "optimizer").is_err());
        Ok(())
    }
}
