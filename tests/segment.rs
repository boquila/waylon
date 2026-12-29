#![cfg(feature = "training")]

mod common;

use common::Project;
use std::fs;
use waylon::{Predictor, Result};

#[test]
fn overlapping_segments_resume_and_cache_with_source_time_labels() -> Result<()> {
    let p = Project::demo("segment");
    let train = |name, cache, epochs| {
        p.run(&[
            "train",
            "--architecture",
            "tiny-cnn",
            "--data",
            "demo",
            "--name",
            name,
            "--epochs",
            epochs,
            "--batch",
            "7",
            "--window-size",
            "0.16",
            "--stride",
            "0.087",
            "--seed",
            "7",
            "--speed",
            "0.1",
            "--overlay",
            "0.4",
            "--median-frames",
            "3",
            "--cache-mb",
            cache,
        ])
    };
    train("full", "8", "2");
    train("resume", "0", "1");
    let last = "runs/resume/checkpoints/last";
    p.run(&["train", "--resume", last, "--epochs", "2", "--workers", "1"]);
    assert_eq!(
        waylon::training::checkpoint_validation_options(p.path().join(last))?.median_frames,
        3
    );
    assert_eq!(
        p.run(&["val", "--checkpoint", last, "--json"]),
        p.run(&[
            "val",
            "--model",
            "runs/resume/exports/last.bpk",
            "--data",
            "demo",
            "--median-frames",
            "3",
            "--batch",
            "7",
            "--json",
        ])
    );
    assert_eq!(
        fs::read(p.path().join("runs/full/results.csv"))?,
        fs::read(p.path().join("runs/resume/results.csv"))?,
    );
    let spaced = p.run(&["val", "--checkpoint", last, "--stride", "0.16", "--json"]);
    assert_eq!(
        spaced,
        p.run(&[
            "val",
            "--model",
            "runs/resume/exports/last.bpk",
            "--data",
            "demo",
            "--stride",
            "0.16",
            "--median-frames",
            "3",
            "--batch",
            "7",
            "--json",
        ])
    );
    assert_ne!(spaced, p.run(&["val", "--checkpoint", last, "--json"]));
    for stride in ["0", "0.17", "NaN"] {
        let out = p.invoke(&["val", "--checkpoint", last, "--stride", stride]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("stride"));
    }
    for (name, budget) in [("cached", "8"), ("online", "0")] {
        let output = p.invoke(&[
            "train",
            "--model",
            "runs/full/exports/last.bpk",
            "--data",
            "demo",
            "--name",
            name,
            "--epochs",
            "2",
            "--batch",
            "7",
            "--train-backbone",
            "frozen",
            "--no-augment",
            "--median-frames",
            "3",
            "--cache-mb",
            budget,
        ]);
        let log = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{log}");
        assert_eq!(log.contains("Cached 72 frozen"), name == "cached", "{log}");
    }
    let scores = |name: &str| -> Result<_> {
        let path = p.path().join("runs").join(name).join("exports/last.bpk");
        Predictor::new(path)?.predict_scores(p.path().join("demo/val/002.wav"), Default::default())
    };
    let cached = scores("cached")?;
    let online = scores("online")?;
    assert_eq!(cached.len(), online.len());
    assert!(cached.len() > 2);
    for (a, b) in cached.iter().zip(online) {
        assert_eq!((a.start_time, a.end_time), (b.start_time, b.end_time));
        for (x, y) in a.scores.iter().zip(b.scores) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }

    let annotations = p.path().join("demo/train.csv");
    let original = fs::read_to_string(&annotations)?;
    let first = original.lines().nth(1).unwrap();
    let (path_label, _) = first.split_once(",low,").unwrap();
    fs::write(
        &annotations,
        original.replacen(first, &format!("{path_label},low,0,0.12"), 1),
    )?;
    let changed = p.invoke(&["train", "--resume", last, "--epochs", "3"]);
    assert!(!changed.status.success());
    let error = String::from_utf8_lossy(&changed.stderr);
    assert!(error.contains("training dataset has changed"), "{error}");
    Ok(())
}

#[test]
fn detector_options_fail_before_segmentation_starts() {
    let p = Project::demo("segment");
    let output = p.invoke(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--max-detections",
        "5",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("max-detections requires"));
    assert!(!p.path().join("runs").exists());
}
