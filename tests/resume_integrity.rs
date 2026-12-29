#![cfg(feature = "training")]

mod common;

use common::Project;
use serde_json::Value;
use std::fs;
use waylon::{
    Device, ModelId, Result,
    training::{self, DistillOptions},
};

const LAST: &str = "runs/train/checkpoints/last";
const TRAIN: &[&str] = &["train", "--architecture", "tiny-cnn", "--data", "demo"];

fn reject(p: &Project, args: &[&str], expected: &str) {
    let output = p.invoke(args);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "waylon {args:?} should fail");
    assert!(
        error.contains(expected) && !error.contains("panicked"),
        "{error}"
    );
}

#[test]
fn resume_finishes_an_interrupted_promotion_and_repairs_stale_exports() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[TRAIN, &["--epochs", "1", "--ema", "--name", "old"]].concat());
    p.run(&[TRAIN, &["--epochs", "2", "--ema"]].concat());
    let root = p.path().join("runs/train");
    let old = p.path().join("runs/old");
    let previous = fs::read(old.join("exports/best.bpk"))?;
    let winner = fs::read(root.join("exports/last.bpk"))?;
    assert_ne!(previous, winner);

    // Simulate a stop after committing a winning last, before promoting best.
    // Make the second epoch unbeatable regardless of the host's numeric backend.
    let last = root.join("checkpoints/last/manifest.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&last)?)?;
    let state = &mut manifest["state"];
    state["best_epoch"] = 2.into();
    state["last_gain_epoch"] = 2.into();
    state["history"][1]["fitness"] = 1.0.into();
    state["history"][1]["loss"] = 0.0.into();
    let manifest = serde_json::to_vec(&manifest)?;
    fs::write(&last, &manifest)?;
    let best = root.join("checkpoints/best");
    fs::rename(&best, root.join("unused"))?;
    fs::rename(old.join("checkpoints/best"), &best)?;
    let export = root.join("exports/best.bpk");
    fs::write(&export, &previous)?;

    let resume = ["train", "--resume", LAST, "--epochs", "3"];
    p.run(&[&resume[..], &["--name", "branch"]].concat());
    assert_eq!(fs::read(&export)?, previous);
    assert_ne!(fs::read(best.join("manifest.json"))?, manifest);
    p.run(&resume);
    for run in [&root, &p.path().join("runs/branch")] {
        assert_eq!(
            fs::read(run.join("checkpoints/best/manifest.json"))?,
            manifest
        );
        assert_eq!(fs::read(run.join("exports/best.bpk"))?, winner);
    }

    // A later interruption can leave only the export behind.
    fs::write(&export, previous)?;
    p.run(&["train", "--resume", LAST, "--epochs", "4"]);
    assert_eq!(fs::read(export)?, winner);
    Ok(())
}

#[test]
fn missing_historical_winner_resets_the_baseline_even_if_export_fails() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[TRAIN, &["--epochs", "2"]].concat());
    let root = p.path().join("runs/train");
    let last = root.join("checkpoints/last/manifest.json");
    let mut saved: Value = serde_json::from_slice(&fs::read(&last)?)?;
    saved["state"]["best_epoch"] = 1.into();
    saved["state"]["last_gain_epoch"] = 1.into();
    fs::write(&last, serde_json::to_vec(&saved)?)?;
    fs::rename(root.join("checkpoints/best"), root.join("lost"))?;

    // Interrupt recovery between saving the baseline and starting another epoch.
    let export = root.join("exports/best.bpk");
    fs::remove_file(&export)?;
    fs::create_dir(&export)?;
    let args = ["train", "--resume", LAST, "--epochs", "3"];
    reject(&p, &args, "saving ");
    let fallback: Value = serde_json::from_slice(&fs::read(&last)?)?;
    assert_eq!(fallback["state"]["best_epoch"], 2);
    assert_eq!(
        fs::read(last)?,
        fs::read(root.join("checkpoints/best/manifest.json"))?
    );
    fs::remove_dir(&export)?;
    p.run(&args);
    assert!(export.is_file());
    Ok(())
}

#[test]
fn resume_and_validation_reject_reordered_checkpoint_labels() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[TRAIN, &["--epochs", "1"]].concat());
    let path = p.path().join(LAST).join("manifest.json");
    let mut saved: Value = serde_json::from_slice(&fs::read(&path)?)?;
    saved["state"]["spec"]["class_names"]
        .as_array_mut()
        .unwrap()
        .reverse();
    fs::write(path, serde_json::to_vec(&saved)?)?;
    for args in [
        &["train", "--resume", LAST, "--epochs", "2", "--dry-run"][..],
        &["val", "--checkpoint", LAST],
    ] {
        reject(&p, args, "class names or order");
    }
    Ok(())
}

#[test]
fn training_and_distillation_require_a_positive_finite_float32_rate() -> Result<()> {
    let p = Project::demo("classify");
    for rate in ["1e40", "1e-50"] {
        let expected = "learning rate must be finite and positive in float32";
        reject(
            &p,
            &[TRAIN, &["--learning-rate", rate, "--dry-run"]].concat(),
            expected,
        );
        let err = training::distill(
            "unused.bpk",
            ModelId::TinyCnn,
            p.path().join("student.bpk"),
            DistillOptions {
                learning_rate: rate.parse()?,
                ..Default::default()
            },
            Device::flex(),
        )
        .unwrap_err();
        assert!(err.to_string().contains(expected), "{err}");
    }
    Ok(())
}

#[test]
fn a_nonfinite_final_optimizer_step_cannot_publish_a_checkpoint() {
    let p = Project::demo("classify");
    // Both arguments fit f32 individually. Their product in AdamW overflows
    // after the only loss has already been checked.
    reject(
        &p,
        &[
            TRAIN,
            &[
                "--epochs",
                "1",
                "--no-val",
                "--batch",
                "24",
                "--learning-rate",
                "1e10",
                "--weight-decay",
                "1e30",
            ],
        ]
        .concat(),
        "non-finite model weight",
    );
    assert!(!p.path().join(LAST).exists());
    assert!(!p.path().join("runs/train/exports").exists());
}
