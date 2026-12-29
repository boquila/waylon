#![cfg(feature = "training")]

mod common;

use common::Project;
use serde_json::Value;
use std::fs;
use waylon::{Audio, Model, ModelId, ModelTask, PredictOptions, Result, WindowOptions};

const CLASS: &str = "demo/val/low/000.wav";
const MODEL: &str = "runs/train/exports/last.bpk";
const CHECKPOINT: &str = "runs/train/checkpoints/last";
const DATA: &str = "demo/data.yaml";

fn json(text: String) -> Value {
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("invalid JSON {text:?}: {e}"))
}

fn reject(p: &Project, args: &[&str], expected: &str) {
    let output = p.invoke(args);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "waylon {args:?} should fail");
    assert!(
        error.contains(expected) && !error.contains("panicked"),
        "{args:?} expected {expected:?}, got {error}"
    );
}

#[test]
fn classification_resume_matches_uninterrupted_training() -> Result<()> {
    let p = Project::demo("classify");
    let run = |name, epochs| {
        p.run(&[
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
            "12",
            "--batch",
            "8",
            "--accumulation",
            "2",
            "--workers",
            "2",
            "--mixup",
            "0.5",
        ])
    };
    run("train", "1");
    p.run(&["train", "--resume", CHECKPOINT, "--epochs", "2"]);
    run("reference", "2");

    let results = fs::read_to_string(p.path().join("runs/train/results.csv"))?;
    assert_eq!(results.lines().count(), 3);
    assert!(results.lines().last().unwrap().starts_with("2,4,"));
    assert_eq!(
        results,
        fs::read_to_string(p.path().join("runs/reference/results.csv"))?
    );
    assert_eq!(
        fs::read_to_string(p.path().join("runs/train/validation.jsonl"))?
            .lines()
            .count(),
        2
    );
    for filename in [
        "args.yaml",
        "results.svg",
        "checkpoints/best/optimizer.bpk",
        "exports/best.bpk",
    ] {
        assert!(p.path().join("runs/train").join(filename).is_file());
    }
    let val = json(p.run(&["val", "--checkpoint", CHECKPOINT, "--json"]));
    assert_eq!(val["task"], "classify");
    assert_eq!(val["recordings"], 8);
    assert_eq!(
        val,
        json(p.run(&["val", "--model", MODEL, "--data", DATA, "--json"]))
    );
    p.run(&[
        "export-checkpoint",
        "--checkpoint",
        CHECKPOINT,
        "--output",
        "new.bpk",
    ]);
    let reference = Model::new(p.path().join("runs/reference/exports/last.bpk"))?;
    let clip = Audio::from_file(p.path().join(CLASS))?;
    let expected = reference.predict_scores(&clip, WindowOptions::default())?;
    for name in [MODEL, "new.bpk"] {
        let model = Model::new(p.path().join(name))?;
        assert_eq!(
            model.predict_scores(&clip, WindowOptions::default())?,
            expected
        );
    }
    reject(
        &p,
        &[
            "pretrain",
            "--resume",
            CHECKPOINT,
            "--epochs",
            "3",
            "--dry-run",
        ],
        "embedding checkpoint",
    );
    let source = p.path().join(CLASS);
    let bytes = fs::read(&source)?;
    let mut changed = bytes.clone();
    *changed.last_mut().unwrap() ^= 1;
    fs::write(&source, changed)?;
    reject(
        &p,
        &["val", "--checkpoint", CHECKPOINT],
        "dataset has changed",
    );
    fs::write(&source, bytes)?;
    let opt = p.path().join(CHECKPOINT).join("optimizer.bpk");
    fs::write(opt, b"truncated")?;
    reject(
        &p,
        &["train", "--resume", CHECKPOINT, "--epochs", "3"],
        "optimizer checksum",
    );
    fs::write(p.path().join(CHECKPOINT).join("model.bpk"), b"truncated")?;
    reject(
        &p,
        &[
            "export-checkpoint",
            "--checkpoint",
            CHECKPOINT,
            "--output",
            "broken.bpk",
        ],
        "model checksum",
    );
    assert!(!p.path().join("broken.bpk").exists());
    Ok(())
}

#[test]
fn inference_from_files_bytes_pcm_and_folders() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--workers",
        "1",
        "--cache-mb",
        "0",
    ]);
    let bytes = fs::read(p.path().join(MODEL))?;
    let model = Model::new_from_bytes(&bytes)?;
    assert_eq!(model.model_id(), ModelId::TinyCnn);
    assert_eq!(model.class_names(), ["low", "high"]);
    assert_eq!(model.input_size(), [32, 32]);
    let path = p.path().join(CLASS);
    let encoded = fs::read(&path)?;
    let pcm = Audio::from_bytes(&encoded)?;
    let predictions = model.inference(&path)?;
    assert_eq!(predictions, model.inference(encoded.as_slice())?);
    assert_eq!(predictions, model.inference(&pcm)?);
    let labels = predictions.classifications().unwrap();
    assert!(labels[0].confidence >= labels[1].confidence);
    assert!((labels.iter().map(|x| x.confidence).sum::<f32>() - 1.).abs() < 1e-6);
    let long = Audio::new(pcm.samples.repeat(3), pcm.sample_rate)?;
    let opts = WindowOptions {
        batch: 3,
        stride: Some(0.16),
        top_k: Some(1),
        ..Default::default()
    };
    let (results, info) = model.inference_with_info(&long, opts)?;
    assert_eq!(info.source_samples, long.samples.len());
    assert_eq!(results.len(), 5);
    assert!((results.classifications().unwrap().last().unwrap().end_time - 0.96).abs() < 1e-6);
    let mut streamed = Vec::new();
    model.visit_embeddings(
        &long,
        WindowOptions {
            patch_embeddings: true,
            ..opts
        },
        |e| {
            streamed.push(e);
            Ok(())
        },
    )?;
    assert_eq!(streamed.len(), 5);
    for embedding in streamed {
        assert_eq!(embedding.embedding.len(), model.model_id().embedding_dim());
        let patch = embedding.patch_embeddings.unwrap();
        assert_eq!(patch.values.len(), patch.shape.iter().product::<usize>());
    }
    assert!(
        model
            .inference_with(
                &pcm,
                WindowOptions {
                    stride: Some(f32::NAN),
                    ..opts
                }
            )
            .is_err()
    );
    assert!(
        model
            .visit_scores(&long, opts, |_, _, _| anyhow::bail!("stop"))
            .is_err()
    );
    assert!(Model::new_from_bytes(&bytes[..16]).is_err());
    let info = json(p.run(&["info", "--model", MODEL, "--json"]));
    assert_eq!(info["architecture"], "tiny-cnn");
    let text = p.run(&[
        "predict", "--model", MODEL, "--source", "demo/val", "--top-k", "1", "--json", "--output",
        "out",
    ]);
    let rows: Vec<Value> = text.lines().map(|s| json(s.into())).collect();
    assert_eq!(rows.len(), 8);
    assert!(
        rows.windows(2)
            .all(|r| r[0]["source"].as_str() < r[1]["source"].as_str())
    );
    assert_eq!(rows[0]["prediction"].as_array().unwrap().len(), 1);
    let saved = p.path().join("out/low/000.wav.json");
    let first = fs::read(&saved)?;
    reject(
        &p,
        &[
            "predict",
            "--model",
            MODEL,
            "--source",
            CLASS,
            "--output",
            "out/low/000.wav.json",
        ],
        "creating new file",
    );
    assert_eq!(fs::read(saved)?, first);
    let bench = json(p.run(&[
        "bench", "--model", MODEL, "--warmup", "0", "--runs", "2", "--json",
    ]));
    assert_eq!(bench["timed_runs"], 2);
    assert!(bench["mean_ms"].as_f64().unwrap() > 0.);
    Ok(())
}

#[test]
fn contrastive_pretraining_frozen_probe_and_distillation() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[
        "pretrain",
        "--architecture",
        "tiny-cnn",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--workers",
        "1",
        "--batch",
        "4",
    ]);
    let encoder = Model::new(p.path().join(MODEL))?;
    assert_eq!(encoder.task(), ModelTask::Embeddings);
    assert!(encoder.class_names().is_empty());
    let metrics = json(p.run(&["val", "--checkpoint", CHECKPOINT, "--json"]));
    assert_eq!(metrics["pairs"], 8);
    assert_eq!(metrics["batch"], 4);
    let clip = p.path().join(CLASS);
    let frozen = encoder.predict_embeddings(&clip, true)?;
    assert!(encoder.inference(&clip)?.embeddings().is_some());
    p.run(&[
        "train",
        "--model",
        MODEL,
        "--data",
        DATA,
        "--epochs",
        "1",
        "--name",
        "probe",
        "--train-backbone",
        "frozen",
    ]);
    let probe_path = "runs/probe/exports/last.bpk";
    let probe = Model::new(p.path().join(probe_path))?;
    assert_eq!(probe.task(), ModelTask::Classify);
    assert_eq!(probe.predict_embeddings(&clip, true)?, frozen);
    p.run(&[
        "train",
        "--teacher",
        probe_path,
        "--architecture",
        "ds-cnn",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--name",
        "student",
        "--teacher-weight",
        "0.4",
    ]);
    p.run(&[
        "pretrain",
        "--teacher",
        MODEL,
        "--architecture",
        "ds-cnn",
        "--data",
        DATA,
        "--dry-run",
        "--batch",
        "2",
    ]);
    drop(probe);
    fs::write(p.path().join(probe_path), b"changed")?;
    reject(
        &p,
        &[
            "train",
            "--resume",
            "runs/student/checkpoints/last",
            "--epochs",
            "2",
        ],
        "teacher has changed",
    );
    Ok(())
}

#[test]
fn independent_tags_and_checkpoint_operating_point() -> Result<()> {
    let p = Project::demo("tag");
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--val-confidence",
        "0.99",
        "--mixup",
        "1",
        "--workers",
        "1",
        "--background",
        "demo/train/000.wav",
    ]);
    let v = json(p.run(&["val", "--checkpoint", CHECKPOINT, "--json"]));
    assert_eq!(v["confidence"], 0.99);
    assert_eq!(
        json(p.run(&[
            "val",
            "--checkpoint",
            CHECKPOINT,
            "--confidence",
            "0.5",
            "--json"
        ]))["confidence"],
        0.5
    );
    let source = p.path().join("demo/val/002.wav");
    let all = Model::with_options(
        p.path().join(MODEL),
        PredictOptions {
            confidence: 0.,
            ..Default::default()
        },
    )?;
    assert_eq!(all.inference(&source)?.tags().unwrap().len(), 2);
    let none = all.with_thresholds(PredictOptions {
        confidence: 1.,
        ..Default::default()
    })?;
    assert!(none.inference(&source)?.is_empty());
    reject(
        &p,
        &[
            "train",
            "--architecture",
            "tiny-cnn",
            "--data",
            DATA,
            "--background",
            "demo/val/002.wav",
            "--dry-run",
        ],
        "validation or test",
    );
    Ok(())
}

#[test]
fn detection_bounds_dry_run_and_export_only_from_checkpoint() -> Result<()> {
    let p = Project::demo("detect");
    reject(
        &p,
        &[
            "train",
            "--architecture",
            "tiny-cnn",
            "--data",
            DATA,
            "--mixup",
            "0.5",
            "--dry-run",
        ],
        "mixup",
    );
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        DATA,
        "--batch",
        "2",
        "--dry-run",
    ]);
    assert!(!p.path().join("runs").exists());
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--batch",
        "8",
        "--no-export",
        "--cache-mb",
        "0",
    ]);
    assert!(!p.path().join(MODEL).exists());
    p.run(&[
        "export-checkpoint",
        "--checkpoint",
        CHECKPOINT,
        "--output",
        "events.bpk",
    ]);
    let model = Model::with_options(
        p.path().join("events.bpk"),
        PredictOptions {
            confidence: 0.,
            iou: 0.45,
        },
    )?;
    let source = Audio::new(vec![0.; 3201], 8000)?;
    let predictions = model.inference_with(
        &source,
        WindowOptions {
            batch: 2,
            stride: Some(0.16),
            ..Default::default()
        },
    )?;
    let events = predictions.detections().unwrap();
    assert!(!events.is_empty());
    for event in events {
        assert!(
            event.start_time >= 0.
                && event.start_time < event.end_time
                && event.end_time <= source.duration() as f32
        );
        assert!(
            event.low_freq >= 0. && event.low_freq < event.high_freq && event.high_freq <= 4000.
        );
    }
    Ok(())
}

#[test]
fn disk_spooling_and_uncached_crops_match_in_memory_training() -> Result<()> {
    let p = Project::demo("classify");
    let path = p.path().join("demo/train/low/000.wav");
    let clip = Audio::from_file(&path)?;
    // An odd length and a different rate exercise resampling and the padded
    // final window. Supervision crops randomly, pretraining tiles the file.
    let mut samples = clip.samples.repeat(5);
    samples.truncate(samples.len() - 67);
    Audio::new(samples, 22050)?.write_wav(&path)?;
    for mode in ["train", "pretrain"] {
        let train = |cache: &str| -> Result<_> {
            let name = format!("{mode}-{cache}");
            p.run(&[
                mode,
                "--architecture",
                "tiny-cnn",
                "--data",
                DATA,
                "--epochs",
                "1",
                "--no-val",
                "--no-export",
                "--batch",
                "8",
                "--workers",
                "2",
                "--cache-mb",
                cache,
                "--name",
                &name,
            ]);
            Ok(fs::read_to_string(
                p.path().join("runs").join(name).join("results.csv"),
            )?)
        };
        assert_eq!(train("0")?, train("32")?);
    }
    Ok(())
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses WGPU and a Vulkan or Metal device"]
fn wgpu_training_and_inference_match_cpu() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&["check-gpu"]);
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--device",
        "gpu",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--batch",
        "8",
        "--workers",
        "1",
        "--no-val",
    ]);
    let predict = |device| {
        json(p.run(&[
            "predict", "--model", MODEL, "--source", CLASS, "--json", "--device", device,
        ]))
    };
    let cpu = predict("cpu");
    let gpu = predict("gpu");
    assert_eq!(cpu.as_array().unwrap().len(), 2);
    for item in cpu.as_array().unwrap() {
        let other = gpu
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["class_id"] == item["class_id"])
            .unwrap();
        assert!(
            (other["confidence"].as_f64().unwrap() - item["confidence"].as_f64().unwrap()).abs()
                < 1e-4
        );
    }
    Ok(())
}
