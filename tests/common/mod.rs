#![allow(
    dead_code,
    reason = "Each integration test uses its own subset of fixtures"
)]

use burn_store::{ModuleSnapshot, SafetensorsStore};
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};
use tempfile::TempDir;
use waylon::{
    Device, Model, ModelId, ModelSpec, ModelTask, PredictOptions, Predictor, Result,
    dataset::Dataset, pack_weights_to,
};

pub fn tiny_spec(task: ModelTask, names: &[&str], stride: f32) -> ModelSpec {
    let names = if task == ModelTask::Embeddings {
        &[][..]
    } else {
        names
    };
    let mut spec = ModelSpec::new(
        ModelId::TinyCnn,
        task,
        names.iter().map(|s| s.to_string()).collect(),
    );
    spec.audio.window_size = 0.32;
    spec.audio.stride = stride;
    spec.audio.n_bins = 32;
    spec
}

/// Exercise the same strict SafeTensors import used for external weights.
pub fn pack_model(path: &Path, spec: &ModelSpec) -> Result<waylon::PackedWeights> {
    let weights = path.with_extension("safetensors");
    let manifest = path.with_extension("json");
    let mut store = SafetensorsStore::from_file(&weights);
    if spec.task == ModelTask::Embeddings {
        // The training-only projection is absent from inference artifacts.
        store = store.with_regex(r"^encoder\.");
    }
    spec.init(&Device::flex())?.save_into(&mut store)?;
    fs::write(&manifest, serde_json::to_vec(spec)?)?;
    pack_weights_to(spec.architecture, weights, manifest, path)
}

pub fn overlapping_predictor(task: ModelTask, names: &[&str]) -> Result<Predictor> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.bpk");
    pack_model(&path, &tiny_spec(task, names, 0.16))?;
    Predictor::with_options_on_device(
        path,
        Device::flex(),
        PredictOptions {
            confidence: 0.,
            ..Default::default()
        },
    )
}

pub fn command(directory: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_waylon"));
    command.current_dir(directory).env("RAYON_NUM_THREADS", "2");
    command
}

/// Run each training job in a new process. Initialization and dropout seeds
/// belong to the backend and must be isolated from unrelated parallel tests.
pub struct Project(pub TempDir);

impl Project {
    pub fn demo(task: &str) -> Self {
        let project = Self(
            tempfile::Builder::new()
                .prefix("waylon test ")
                .tempdir()
                .unwrap(),
        );
        project.run(&["data", "demo", "--task", task, "--out-dir", "demo"]);
        project
    }

    pub fn demo_model(task: ModelTask) -> Result<(Self, Model)> {
        let project = Self::demo("classify");
        let dataset = Dataset::load(project.path().join("demo"))?;
        let mut spec = ModelSpec::new(ModelId::TinyCnn, task, dataset.class_names);
        spec.audio = dataset.audio.unwrap();
        let path = project.path().join("model.bpk");
        pack_model(&path, &spec)?;
        Ok((project, Model::new(path)?))
    }

    pub fn train(&self, architecture: &str, data: &str, options: &[&str]) -> String {
        let args = ["train", "--architecture", architecture, "--data", data];
        self.run(&[&args[..], options].concat())
    }

    pub fn pretrain(&self, architecture: &str, data: &str, options: &[&str]) -> String {
        let args = ["pretrain", "--architecture", architecture, "--data", data];
        self.run(&[&args[..], options].concat())
    }

    pub fn export_checkpoint(&self, checkpoint: &str, output: &str) {
        self.run(&[
            "export-checkpoint",
            "--checkpoint",
            checkpoint,
            "--output",
            output,
        ]);
    }

    pub fn path(&self) -> &Path {
        self.0.path()
    }

    pub fn command(&self, args: &[&str]) -> Command {
        let mut command = command(self.path());
        command.args(args);
        command
    }

    pub fn invoke(&self, args: &[&str]) -> Output {
        self.command(args).output().expect("start Waylon")
    }

    pub fn reject(&self, args: &[&str], expected: &str) {
        let output = self.invoke(args);
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "waylon {args:?} should fail");
        assert!(
            error.contains(expected) && !error.contains("panicked"),
            "{args:?} expected {expected:?}, got {error}"
        );
    }

    pub fn closed_stdout(&self, args: &[&str]) -> std::io::Result<Output> {
        let (reader, writer) = std::io::pipe()?;
        drop(reader);
        self.command(args).stdout(writer).output()
    }

    pub fn run(&self, args: &[&str]) -> String {
        let output = self.invoke(args);
        assert!(
            output.status.success(),
            "waylon {args:?} failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    }
}
