#![cfg(feature = "training")]

mod common;

use common::Project;
use serde_json::Value;
use std::fs;
use waylon::{Predictor, Result, training::TrainingRequest};

#[test]
fn pooled_tag_training_preserves_recordings_on_disk_in_cache_and_on_resume() -> Result<()> {
    let p = Project::demo("tag");
    let run = |name, cache, epochs| {
        p.run(&[
            "train",
            "--architecture",
            "tiny-cnn",
            "--data",
            "demo",
            "--epochs",
            epochs,
            "--name",
            name,
            "--window-size",
            "0.08",
            "--batch",
            "5",
            "--bag-size",
            "3",
            "--balance",
            "0.5",
            "--cache-mb",
            cache,
            "--seed",
            "7",
            "--mixup",
            "0.3",
            "--asymmetric",
            "--overlay",
            "0.6",
            "--json",
        ])
    };
    run("direct", "1", "2");
    let output = run("spool", "0", "1");
    let start: Value = serde_json::from_str(output.lines().next().unwrap())?;
    assert_eq!(start["windows"], 72);
    assert_eq!(start["batch_size"], 5);
    p.run(&[
        "train",
        "--resume",
        "runs/spool/checkpoints/last",
        "--epochs",
        "2",
        "--workers",
        "1",
    ]);
    let report = |name: &str| p.path().join("runs").join(name).join("results.csv");
    assert_eq!(fs::read(report("direct"))?, fs::read(report("spool"))?);
    let config = TrainingRequest::from_config(p.path().join("runs/spool/args.yaml"))?;
    assert_eq!(config.options.bag_size, 3);
    assert_eq!(config.options.balance, 0.5);
    assert!(config.options.asymmetric);
    assert_eq!(config.options.augment.overlay, 0.6);

    let source = "runs/direct/exports/best.bpk";
    for (name, budget) in [("cached", "1"), ("online", "0")] {
        let result = p.invoke(&[
            "train",
            "--model",
            source,
            "--data",
            "demo",
            "--train-backbone",
            "frozen",
            "--no-augment",
            "--bag-size",
            "4",
            "--balance",
            "1",
            "--batch",
            "7",
            "--epochs",
            "2",
            "--name",
            name,
            "--cache-mb",
            budget,
        ]);
        let log = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{log}");
        assert_eq!(log.contains("Cached 96 frozen"), name == "cached");
    }
    let scores = |name: &str| -> Result<_> {
        let file = p.path().join("runs").join(name).join("exports/last.bpk");
        Predictor::new(file)?
            .predict_recording_scores(p.path().join("demo/val/002.wav"), Default::default())
    };
    for (a, b) in scores("cached")?.into_iter().zip(scores("online")?) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
    Ok(())
}

#[test]
fn bag_size_reaches_autobatch_and_is_exclusive_to_tags() {
    let command = [
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--bag-size",
        "3",
        "--batch",
        "-1",
        "--dry-run",
    ];
    let tags = Project::demo("tag");
    tags.run(&command);
    assert!(!tags.path().join("runs").exists());
    let other = Project::demo("classify");
    let output = other.invoke(&command);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("bag-size requires a tag dataset"));
}

#[test]
fn mixup_needs_two_recordings_even_with_bags_and_accumulation() -> Result<()> {
    let p = Project::demo("tag");
    let table = p.path().join("demo/small.csv");
    fs::write(
        p.path().join("demo/small.yaml"),
        "task: tag\nnames: [low, high]\ntrain: small.csv\n",
    )?;
    // AutoBatch must supersede the fixed size saved in the config.
    fs::write(
        p.path().join("train.yaml"),
        "architecture: tiny-cnn\ndata: demo/small.yaml\ntraining:\n  batch_size: 1\n",
    )?;
    let one = "path,label\ntrain/000.wav,low\n";
    fs::write(&table, one)?;
    let run = |batch| {
        p.invoke(&[
            "train",
            "--config",
            "train.yaml",
            "--dry-run",
            "--mixup",
            "1",
            "--batch",
            batch,
            "--bag-size",
            "3",
            "--accumulation",
            "2",
        ])
    };
    for batch in ["2", "-1"] {
        let output = run(batch);
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("mixup requires at least two training recordings")
        );
    }
    fs::write(&table, format!("{one}train/001.wav,high\n"))?;
    let output = run("1");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("mixup requires batch >= 2"));
    let output = run("-1");
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{log}");
    assert!(log.contains("AutoBatch selected 2 recordings"), "{log}");
    assert!(!p.path().join("runs").exists());
    Ok(())
}

#[test]
fn asymmetric_loss_is_reserved_for_multi_label_tasks() {
    let args = [
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--asymmetric",
        "--dry-run",
    ];
    let segments = Project::demo("segment");
    segments.run(&args);
    let other = Project::demo("classify");
    let output = other.invoke(&args);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("asymmetric loss requires"));
    assert!(!other.path().join("runs").exists());
}

#[test]
fn class_balance_checks_the_fraction_and_task() {
    let args = [
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--dry-run",
        "--balance",
    ];
    let classify = Project::demo("classify");
    classify.run(&[&args[..], &["0.5"]].concat());
    for fraction in ["1.1", "NaN"] {
        let out = classify.invoke(&[&args[..], &[fraction]].concat());
        assert!(String::from_utf8_lossy(&out.stderr).contains("balance must be a fraction"));
    }
    let segment = Project::demo("segment").invoke(&[&args[..], &["1"]].concat());
    assert!(String::from_utf8_lossy(&segment.stderr).contains("class balancing requires"));
}
