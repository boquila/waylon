#![cfg(feature = "training")]

mod common;

use common::Project;
use serde_json::Value;
use std::{fs, io::Write, path::Path};
use waylon::{
    Result,
    training::{Epoch, SelectionMetric, TrainingRequest},
};

fn rows(file: impl AsRef<Path>) -> Result<Vec<Value>> {
    fs::read_to_string(file)?
        .lines()
        .map(|s| Ok(serde_json::from_str(s)?))
        .collect()
}

#[test]
fn resume_trims_step_and_validation_logs_to_the_checkpoint() -> Result<()> {
    let p = Project::demo("tag");
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--val-confidence",
        "0.4",
        "--batch",
        "7",
        "--accumulation",
        "2",
    ]);
    let original = p.path().join("runs/train");
    let csv = fs::read(original.join("results.csv"))?;
    let environment: Value = serde_json::from_slice(&fs::read(original.join("environment.json"))?)?;
    assert_eq!(environment["backend"], "burn-flex");
    assert_eq!(environment["threads"], 2);
    assert_eq!(environment["resumed_after_epoch"], 0);
    let checkpoint: Value =
        serde_json::from_slice(&fs::read(original.join("checkpoints/last/manifest.json"))?)?;
    assert_eq!(
        environment["dataset_fingerprint"],
        checkpoint["state"]["dataset_fingerprint"]
    );
    // Both logs may have advanced past the saved epoch before an interruption.
    for name in ["events.jsonl", "validation.jsonl"] {
        let mut file = fs::OpenOptions::new()
            .append(true)
            .open(original.join(name))?;
        file.write_all(b"{\"epoch\":2,\"optimizer_steps\":3,\"stale\":true}\n{")?;
    }
    p.run(&[
        "train",
        "--resume",
        "runs/train/checkpoints/last",
        "--epochs",
        "2",
        "--name",
        "fork",
    ]);
    let fork = p.path().join("runs/fork");
    assert!(fs::read(fork.join("results.csv"))?.starts_with(&csv));
    assert!(fs::read(original.join("events.jsonl"))?.ends_with(b"{"));
    let events = rows(fork.join("events.jsonl"))?;
    assert_eq!(events.len(), 4);
    for (i, event) in events.iter().enumerate() {
        assert_eq!(event["event"], "step");
        assert_eq!(event["optimizer_steps"], i + 1);
        assert_eq!(event["epoch"], i / 2 + 1);
        assert!(event["loss"].is_number());
    }
    let validation = rows(fork.join("validation.jsonl"))?;
    assert_eq!(validation.len(), 2);
    let summary: Value = serde_json::from_slice(&fs::read(fork.join("summary.json"))?)?;
    let best = summary["best_epoch"].as_u64().unwrap() as usize - 1;
    assert_eq!(summary["epochs_completed"], 2);
    assert_eq!(summary["selection_metric"], "map");
    assert_eq!(summary["best_fitness"], validation[best]["metrics"]["map"]);
    assert_eq!(
        summary["best_confidence"],
        validation[best]["metrics"]["best_confidence"]
    );
    for key in ["best_weights", "last_weights", "results", "plot"] {
        assert!(fork.join(summary[key].as_str().unwrap()).is_file());
    }
    let mut table = csv::Reader::from_path(fork.join("results.csv"))?;
    let header = table.headers()?.clone();
    assert!(header.iter().any(|key| key == "map"));
    assert!(header.iter().any(|key| key == "best_confidence"));
    let records = table.records().collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(records.len(), 2);
    for (row, log) in records.iter().zip(validation) {
        let stats: Epoch = row.deserialize(Some(&header))?;
        let scores = &log["metrics"];
        assert_eq!(stats.fitness, scores["map"].as_f64().unwrap());
        for (key, value) in header.iter().zip(row).skip(5) {
            if key == "confidence" {
                assert_eq!(value, "0.4");
            } else if key == "best_confidence" && !value.is_empty() {
                assert_eq!(value.parse::<f32>()?, scores[key].as_f64().unwrap() as f32);
            } else {
                assert_eq!(value.parse::<f64>().ok(), scores[key].as_f64(), "{key}");
            }
        }
    }
    Ok(())
}

#[test]
fn selected_metric_tracks_one_training_trajectory_and_survives_resume() -> Result<()> {
    let p = Project::demo("segment");
    let run = |select: &str, name: &str, epochs: &str| {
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
            "--seed",
            "12",
            "--median-frames",
            "3",
            "--select",
            select,
            "--json",
        ])
    };
    run("auto", "default", "3");
    let log = run("best-f1", "events", "1");
    let start: Value = serde_json::from_str(log.lines().next().unwrap())?;
    assert_eq!(start["selection_metric"], "best_f1");
    let resumed = p.invoke(&[
        "train",
        "--resume",
        "runs/events/checkpoints/last",
        "--epochs",
        "3",
    ]);
    assert!(resumed.status.success());
    assert!(String::from_utf8_lossy(&resumed.stderr).contains("best event F1"));
    let root = p.path().join("runs/events");
    let config = TrainingRequest::from_config(root.join("args.yaml"))?;
    assert_eq!(config.options.select, SelectionMetric::BestF1);
    let validation = rows(root.join("validation.jsonl"))?;
    assert_eq!(validation.len(), 3);
    assert_eq!(
        validation,
        rows(p.path().join("runs/default/validation.jsonl"))?
    );
    let csv = csv::Reader::from_path(root.join("results.csv"))?
        .deserialize()
        .collect::<csv::Result<Vec<Epoch>>>()?;
    for (row, stats) in csv.iter().zip(&validation) {
        assert_eq!(
            row.fitness,
            stats["metrics"]["best_f1"].as_f64().unwrap_or(0.)
        );
    }
    let summary: Value = serde_json::from_slice(&fs::read(root.join("summary.json"))?)?;
    let best = summary["best_epoch"].as_u64().unwrap() as usize - 1;
    assert_eq!(summary["selection_metric"], "best_f1");
    assert!(csv.iter().all(|row| row.fitness <= csv[best].fitness));
    assert_eq!(summary["best_fitness"], csv[best].fitness);
    assert_eq!(
        summary["best_confidence"],
        validation[best]["metrics"]["best_confidence"]
    );
    let artifact = root.join("exports/best.bpk");
    let model = waylon::Model::new(&artifact)?;
    let (predictor, windows) = model.at_best_f1()?;
    assert_eq!(windows.median_frames, 3);
    assert_eq!(
        predictor.options().confidence,
        summary["best_confidence"].as_f64().unwrap() as f32
    );
    let exported = root.join("from-checkpoint.bpk");
    waylon::training::export(root.join("checkpoints/best"), &exported)?;
    assert_eq!(fs::read(&exported)?, fs::read(&artifact)?);
    let prediction = [
        "predict",
        "--model",
        "runs/events/exports/best.bpk",
        "--source",
        "demo/val",
        "--json",
    ];
    assert_eq!(
        p.run(&[&prediction[..], &["--best-f1"]].concat()),
        p.run(
            &[
                &prediction[..],
                &[
                    "--confidence",
                    &predictor.options().confidence.to_string(),
                    "--median-frames",
                    "3"
                ]
            ]
            .concat()
        )
    );
    p.run(&[
        "train",
        "--resume",
        "runs/events/checkpoints/last",
        "--epochs",
        "4",
        "--no-val",
    ]);
    let summary: Value = serde_json::from_slice(&fs::read(root.join("summary.json"))?)?;
    assert_eq!(summary["selection_metric"], "negative_loss");
    assert_eq!(summary["best_epoch"], 4);
    assert!(summary["best_confidence"].is_null());
    assert!(
        waylon::ModelSpec::from_burnpack(&artifact)?
            .best_f1_settings
            .is_none()
    );
    Ok(())
}

#[test]
fn custom_metrics_are_checked_before_training() -> Result<()> {
    let p = Project::demo("classify");
    let base = [
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--select",
    ];
    for suffix in [
        &["f1"][..],
        &["best-f1"],
        &["map50"],
        &["macro-f1", "--no-val"],
    ] {
        let output = p.invoke(&[&base[..], suffix].concat());
        assert!(!output.status.success());
        assert!(!p.path().join("runs").exists());
    }
    let out = p.run(&[&base[..], &["macro-f1", "--json"]].concat());
    let epoch = out
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|e| e["event"] == "epoch")
        .unwrap();
    assert_eq!(epoch["fitness"], epoch["metrics"]["macro_f1"]);
    let output = p.invoke(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo/train",
        "--select",
        "macro-f1",
        "--dry-run",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("validation split"));
    Ok(())
}

#[test]
fn checkpoint_only_resume_recovers_the_winning_validation_settings() -> Result<()> {
    let p = Project::demo("tag");
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--val-confidence",
        "0.9",
        "--batch",
        "7",
    ]);
    let run = p.path().join("restored");
    fs::create_dir(&run)?;
    fs::rename(
        p.path().join("runs/train/checkpoints"),
        run.join("checkpoints"),
    )?;
    let (_, settings) =
        waylon::training::checkpoint_best_f1_settings(run.join("checkpoints/best"))?;
    // Keep epoch one as the winner, even if training improves in epoch two.
    for name in ["best", "last"] {
        let manifest = run.join("checkpoints").join(name).join("manifest.json");
        let mut state: Value = serde_json::from_slice(&fs::read(&manifest)?)?;
        state["state"]["history"][0]["fitness"] = 1.0.into();
        state["state"]["history"][0]["loss"] = 0.0.into();
        fs::write(manifest, serde_json::to_vec(&state)?)?;
    }
    p.run(&[
        "train",
        "--resume",
        "restored/checkpoints/last",
        "--epochs",
        "2",
    ]);
    let summary: Value = serde_json::from_slice(&fs::read(run.join("summary.json"))?)?;
    assert_eq!(summary["best_epoch"], 1);
    assert_eq!(rows(run.join("validation.jsonl"))?[0]["epoch"], 2);
    assert_eq!(
        summary["best_confidence"],
        serde_json::to_value(settings.confidence)?
    );
    assert_eq!(summary["best_f1_settings"], serde_json::to_value(settings)?);
    assert_eq!(
        waylon::ModelSpec::from_burnpack(run.join("exports/best.bpk"))?.best_f1_settings,
        Some(settings)
    );
    Ok(())
}

#[test]
fn task_specific_training_flags_are_checked_on_config_and_resume() -> Result<()> {
    let p = Project::demo("classify");
    let train = [
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
    ];
    for (flag, value) in [
        ("--val-iou", "0.5"),
        ("--val-confidence", "0.4"),
        ("--temperature", "0.3"),
    ] {
        let output = p.invoke(&[&train[..], &[flag, value]].concat());
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains(flag));
    }
    fs::write(
        p.path().join("invalid.yaml"),
        "architecture: tiny-cnn\ndata: demo\ntraining:\n  val_iou: 0.6\n",
    )?;
    let output = p.invoke(&["train", "--config", "invalid.yaml", "--batch", "-1"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--val-iou"));
    assert!(!p.path().join("runs").exists());
    p.run(&[
        "pretrain",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--temperature",
        "0.3",
        "--dry-run",
    ]);
    p.run(
        &[
            &train[..],
            &[
                "--val-iou",
                "0.45",
                "--val-confidence",
                "0.25",
                "--temperature",
                "0.2",
            ],
        ]
        .concat(),
    );
    let checkpoint = "runs/train/checkpoints/last";
    let manifest = p.path().join(checkpoint).join("manifest.json");
    let mut state: Value = serde_json::from_slice(&fs::read(&manifest)?)?;
    state["state"]["options"]["temperature"] = 0.3.into();
    fs::write(manifest, serde_json::to_vec(&state)?)?;
    let output = p.invoke(&["train", "--resume", checkpoint, "--epochs", "2"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--temperature"));
    Ok(())
}

#[test]
fn checkpoint_only_resume_leaves_unobserved_metrics_empty() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
    ]);
    let run = p.path().join("runs/train");
    for name in ["events.jsonl", "validation.jsonl", "results.csv"] {
        fs::remove_file(run.join(name))?;
    }
    p.run(&[
        "train",
        "--resume",
        "runs/train/checkpoints/last",
        "--epochs",
        "2",
        "--no-export",
    ]);
    let summary: Value = serde_json::from_slice(&fs::read(run.join("summary.json"))?)?;
    assert!(summary["best_weights"].is_null() && summary["last_weights"].is_null());
    assert_eq!(rows(run.join("events.jsonl"))?[0]["epoch"], 2);
    let mut csv = csv::Reader::from_path(run.join("results.csv"))?;
    let top = csv.headers()?.iter().position(|key| key == "top1").unwrap();
    let records = csv.records().collect::<csv::Result<Vec<_>>>()?;
    assert!(records[0][top].is_empty());
    assert_eq!(
        records[1][top].parse::<f64>()?,
        records[1][4].parse::<f64>()?
    );
    Ok(())
}
