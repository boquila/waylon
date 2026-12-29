#![cfg(feature = "training")]

use burn_store::{ModuleSnapshot, SafetensorsStore};
use std::{fs, path::Path, process::Command};
use waylon::{
    Audio, Device, Model, ModelId, ModelSpec, ModelTask, Result, WindowOptions, pack_weights_to,
    training::{DistillMethod, DistillOptions, distill},
};

fn teacher(path: &Path, task: ModelTask) -> Result<ModelSpec> {
    let mut spec = ModelSpec::new(ModelId::TinyCnn, task, vec!["z".into(), "a".into()]);
    spec.audio.window_size = 0.32;
    spec.audio.stride = 0.16;
    spec.audio.n_bins = 32;
    let weights = path.with_extension("safetensors");
    let metadata = path.with_extension("json");
    fs::write(&metadata, serde_json::to_vec(&spec)?)?;
    spec.init(&Device::flex())?
        .save_into(&mut SafetensorsStore::from_file(&weights))?;
    pack_weights_to(spec.architecture, weights, metadata, path)?;
    Ok(spec)
}

#[test]
fn cli_trains_from_a_burnpack_alone_and_preserves_the_teacher() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("teacher.bpk");
    let spec = teacher(&source, ModelTask::Classify)?;
    let before = fs::read(&source)?;
    let invoke = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_waylon"))
            .current_dir(dir.path())
            .env("RAYON_NUM_THREADS", "2")
            .args([
                "distill",
                "--teacher",
                "teacher.bpk",
                "--student",
                "ds-cnn",
                "--steps",
                "2",
                "--inversion-steps",
                "1",
                "--batch",
                "2",
            ])
            .args(extra)
            .output()
    };
    let output = invoke(&[])?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let student = Model::new(dir.path().join("ds-cnn.bpk"))?;
    assert_eq!(
        student.spec(),
        &ModelSpec {
            architecture: ModelId::DsCnn,
            ..spec
        }
    );
    let audio = Audio::new(vec![0.; 5120], 16_000)?;
    let row = &student.predict_scores(&audio, WindowOptions::default())?[0];
    assert!((row.scores.iter().sum::<f32>() - 1.).abs() < 1e-5);
    assert!(!invoke(&[])?.status.success());
    assert!(invoke(&["--output", "repeat.bpk"])?.status.success());
    let repeat = Model::new(dir.path().join("repeat.bpk"))?;
    assert_eq!(
        &repeat.predict_scores(&audio, WindowOptions::default())?[0],
        row
    );
    assert_eq!(fs::read(source)?, before);
    Ok(())
}

#[test]
fn taggers_use_independent_targets_with_noise_or_inversion() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("teacher.bpk");
    let spec = teacher(&source, ModelTask::Tag)?;
    for method in [
        DistillMethod::Noise,
        DistillMethod::Inversion,
        DistillMethod::Adi,
    ] {
        let path = dir.path().join(format!("{method:?}.bpk"));
        let options = DistillOptions {
            method,
            batch: 2,
            inversion_steps: usize::from(method != DistillMethod::Noise),
            ..Default::default()
        };
        distill(&source, ModelId::TinyCnn, &path, options, Device::flex())?;
        let student = Model::new(path)?;
        assert_eq!(student.spec(), &spec);
        let audio = Audio::new(vec![0.; 5120], 16_000)?;
        let row = &student.predict_scores(&audio, WindowOptions::default())?[0];
        assert!(row.scores.iter().all(|p| (0.0..=1.0).contains(p)));
    }
    Ok(())
}

#[test]
fn rejects_incompatible_teacher_and_invalid_settings_before_writing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("detector.bpk");
    teacher(&source, ModelTask::Detect)?;
    let path = dir.path().join("student.bpk");
    let run = |options| distill(&source, ModelId::TinyCnn, &path, options, Device::flex());
    let defaults = DistillOptions::default();
    for (options, message) in [
        (
            DistillOptions {
                batch: 1,
                ..defaults
            },
            "batch",
        ),
        (
            DistillOptions {
                iterations: 0,
                ..defaults
            },
            "iterations",
        ),
        (
            DistillOptions {
                inversion_steps: 0,
                ..defaults
            },
            "inversion",
        ),
        (
            DistillOptions {
                learning_rate: f64::NAN,
                ..defaults
            },
            "learning rate",
        ),
        (defaults, "teacher"),
    ] {
        assert!(run(options).unwrap_err().to_string().contains(message));
    }
    assert!(!path.exists());
    Ok(())
}
