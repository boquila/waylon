#![cfg(feature = "training")]

mod common;

use common::Project;
use serde_json::Value;
use std::{fs, io::Write, path::Path};
use waylon::{Result, training::Epoch};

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
