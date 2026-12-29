use super::TrainOptions;
use crate::{Device, ModelSpec, Result, artifact, dataset::Dataset, models::AudioNet};
use anyhow::{Context, ensure};
use burn::optim::{AdamWConfig, ModuleOptimizer, OptimizerRecord};
use burn_store::{BurnpackStore, ModuleSnapshot};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

const VERSION: u32 = 1;
const MODEL: &str = "model.bpk";
const OPTIMIZER: &str = "optimizer.bpk";

/// A completed epoch. Keeping the measured history together with the model lets
/// a resumed run rebuild exactly the report that belongs to the restored epoch.
#[derive(Clone, Debug, Serialize, Deserialize)]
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
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    state: State,
    model_sha256: String,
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

pub(super) fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    io::copy(
        &mut fs::File::open(path).with_context(|| format!("opening {}", path.display()))?,
        &mut hash,
    )?;
    Ok(format!("{:x}", hash.finalize()))
}

pub(super) fn optimizer(options: &TrainOptions) -> ModuleOptimizer {
    AdamWConfig::new()
        .with_epsilon(1e-8)
        .with_weight_decay(options.weight_decay)
        .init()
}

pub(super) fn save(
    root: &Path,
    state: &State,
    net: &AudioNet,
    optimizer: &ModuleOptimizer,
) -> Result<()> {
    let dir = root.parent().context("missing checkpoint parent")?;
    fs::create_dir_all(dir)?;
    let stage = tempfile::Builder::new()
        .prefix(".staging-")
        .tempdir_in(dir)?;
    let model = stage.path().join(MODEL);
    let opt = stage.path().join(OPTIMIZER);
    // Raw parameters and optimizer slots use the same persistent Burn parameter IDs.
    let mut store =
        BurnpackStore::from_file(&model).metadata("waylon.format", "waylon-training-v1");
    net.save_into(&mut store)?;
    optimizer.to_record().save(&opt)?;
    let manifest = Manifest {
        version: VERSION,
        state: state.clone(),
        model_sha256: digest(&model)?,
        optimizer_sha256: digest(&opt)?,
    };
    fs::write(
        stage.path().join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    // Stage both payloads before moving a previous complete generation aside.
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
            ensure!(
                item.file_type()?.is_file()
                    && matches!(
                        item.file_name().to_str(),
                        Some(MODEL | OPTIMIZER | "manifest.json")
                    ),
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
    Ok(manifest)
}

pub(super) fn read_options(path: &Path) -> Result<TrainOptions> {
    Ok(read_manifest(path)?.state.options)
}

pub(super) fn load(
    path: &Path,
    device: &Device,
    restore_optimizer: bool,
) -> Result<(State, AudioNet, Option<ModuleOptimizer>)> {
    let manifest = read_manifest(path)?;
    let state = manifest.state;
    state.options.validate(state.spec.task)?;
    ensure!(
        !state.history.is_empty()
            && state.history.len() <= state.options.epochs
            && (1..=state.history.len()).contains(&state.best_epoch)
            && state
                .history
                .iter()
                .enumerate()
                .all(|(i, e)| e.epoch == i + 1),
        "inconsistent training progress"
    );
    let model = path.join(MODEL);
    // Keep file mappings out of the training graph. A Windows process cannot
    // reliably rename a checkpoint directory containing live mapped weights.
    let bytes = fs::read(&model)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == manifest.model_sha256,
        "checkpoint model checksum mismatch"
    );
    let mut net = state.spec.init(device)?;
    if state.options.self_distill_after.is_some() {
        net.auxiliary = Some(super::pretraining::AuxiliaryHeads::new(
            &state.spec,
            state.source_classes,
            device,
        )?);
    }
    let mut store = BurnpackStore::from_bytes(Some(burn_pack::Bytes::from_bytes_vec(bytes)));
    let result = net.load_from(&mut store)?;
    artifact::check_applied(result)?;
    let opt = if restore_optimizer {
        let path = path.join(OPTIMIZER);
        let bytes = fs::read(path)?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == manifest.optimizer_sha256,
            "optimizer checksum mismatch"
        );
        let record = OptimizerRecord::from_bytes(burn_pack::Bytes::from_bytes_vec(bytes))?;
        ensure!(!record.is_empty(), "checkpoint has no optimizer state");
        Some(optimizer(&state.options).try_load_record(record)?)
    } else {
        None
    };
    Ok((state, net, opt))
}
