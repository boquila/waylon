#![cfg(feature = "training")]

mod common;

use common::Project;
use serde_json::Value;
use std::fs;
use waylon::{Model, ModelTask, Result};

const DATA: &str = "demo/data.yaml";
const CLIP: &str = "demo/val/low/000.wav";
const LAST: &str = "runs/train/checkpoints/last";
const MODEL: &str = "runs/train/exports/last.bpk";

#[test]
fn ema_resumes_per_optimizer_step_and_drives_validation_and_export() -> Result<()> {
    let p = Project::demo("classify");
    let train = |name, epochs, ema| {
        let mut args = vec![
            "train",
            "--architecture",
            "tiny-cnn",
            "--data",
            DATA,
            "--epochs",
            epochs,
            "--name",
            name,
            "--seed",
            "42",
            "--batch",
            "8",
            "--accumulation",
            "2",
            "--workers",
            "1",
        ];
        if ema {
            args.push("--ema");
        }
        p.run(&args);
    };
    train("train", "1", true);
    p.run(&["train", "--resume", LAST, "--epochs", "3"]);
    train("full", "3", true);
    train("plain", "3", false);

    for file in ["results.csv", "validation.jsonl"] {
        assert_eq!(
            fs::read(p.path().join("runs/train").join(file))?,
            fs::read(p.path().join("runs/full").join(file))?
        );
    }
    let manifest = |name| -> Result<Value> {
        Ok(serde_json::from_slice(&fs::read(
            p.path()
                .join("runs")
                .join(name)
                .join("checkpoints/last/manifest.json"),
        )?)?)
    };
    let average = manifest("train")?;
    let mut plain = manifest("plain")?;
    assert_eq!(average["state"]["options"]["ema"], true);
    assert_eq!(average["state"]["history"][2]["optimizer_steps"], 6);
    assert_eq!(average["ema_sha256"].as_str().unwrap().len(), 64);
    assert!(
        p.path()
            .join("runs/train/checkpoints/best/ema.bpk")
            .is_file()
    );
    assert!(plain.get("ema_sha256").is_none());
    // EMA must leave the live model and its optimizer trajectory unchanged.
    for i in 0..3 {
        assert_eq!(
            average["state"]["history"][i]["loss"],
            plain["state"]["history"][i]["loss"]
        );
    }
    let val = p.run(&["val", "--checkpoint", LAST, "--json"]);
    assert_eq!(
        val,
        p.run(&["val", "--model", MODEL, "--data", DATA, "--json"])
    );
    p.run(&[
        "export-checkpoint",
        "--checkpoint",
        LAST,
        "--output",
        "ema.bpk",
    ]);
    let predict = |model: &str| Model::new(p.path().join(model))?.inference(p.path().join(CLIP));
    let expected = predict("runs/full/exports/last.bpk")?;
    assert_eq!(predict(MODEL)?, expected);
    assert_eq!(predict("ema.bpk")?, expected);
    assert_ne!(predict("runs/plain/exports/last.bpk")?, expected);

    // Checkpoints written before EMA support did not specify the option.
    let legacy = "runs/plain/checkpoints/last";
    plain["state"]["options"]
        .as_object_mut()
        .unwrap()
        .remove("ema");
    fs::write(
        p.path().join(legacy).join("manifest.json"),
        serde_json::to_vec(&plain)?,
    )?;
    p.run(&["train", "--resume", legacy, "--epochs", "4", "--dry-run"]);

    fs::write(p.path().join(LAST).join("ema.bpk"), b"truncated")?;
    for args in [
        ["train", "--resume", LAST, "--epochs", "4"],
        [
            "export-checkpoint",
            "--checkpoint",
            LAST,
            "--output",
            "bad.bpk",
        ],
    ] {
        let output = p.invoke(&args);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("EMA checksum"));
    }
    assert!(!p.path().join("bad.bpk").exists());
    Ok(())
}

#[test]
fn ema_omits_the_contrastive_projector_and_preserves_a_frozen_encoder() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[
        "pretrain",
        "--architecture",
        "tiny-cnn",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--batch",
        "8",
        "--ema",
        "--no-export",
    ]);
    p.run(&[
        "export-checkpoint",
        "--checkpoint",
        LAST,
        "--output",
        "encoder.bpk",
    ]);
    let encoder = Model::new(p.path().join("encoder.bpk"))?;
    assert_eq!(encoder.task(), ModelTask::Embeddings);
    p.run(&[
        "train",
        "--model",
        "encoder.bpk",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--name",
        "probe",
        "--train-backbone",
        "frozen",
        "--ema",
    ]);
    let probe = Model::new(p.path().join("runs/probe/exports/last.bpk"))?;
    let clip = p.path().join(CLIP);
    assert_eq!(probe.task(), ModelTask::Classify);
    assert_eq!(
        probe.predict_embeddings(&clip, true)?,
        encoder.predict_embeddings(&clip, true)?
    );
    Ok(())
}
