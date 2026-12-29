#![cfg(feature = "training")]

mod common;

use common::Project;
use serde_json::Value;
use std::fs;
use waylon::{Audio, Model, ModelId, ModelTask, PredictOptions, Predictor, Result, WindowOptions};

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
            "--prefetch",
            if name == "reference" { "0" } else { "2" },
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
    p.run(&[
        "train",
        "--resume",
        CHECKPOINT,
        "--epochs",
        "2",
        "--workers",
        "1",
        "--prefetch",
        "1",
        "--cache-mb",
        "0",
        "--save-period",
        "3",
    ]);
    run("reference", "2");

    for (model, hint) in [
        ("runs/train", "best.bpk"),
        (CHECKPOINT, "waylon export-checkpoint"),
        (
            "runs/train/checkpoints/last/model.bpk",
            "waylon export-checkpoint",
        ),
        ("tiny-cnn", "--architecture tiny-cnn"),
        ("mobilenet-v1", "--pretrained mobilenet-v1"),
    ] {
        reject(&p, &["info", "--model", model], hint);
    }
    fs::write(p.path().join("foreign.onnx"), b"foreign format")?;
    reject(
        &p,
        &["info", "--model", "foreign.onnx"],
        "waylon pack-weights",
    );
    reject(
        &p,
        &["train", "--model", "tiny-cnn", "--data", DATA, "--dry-run"],
        "--architecture tiny-cnn",
    );

    let results = fs::read_to_string(p.path().join("runs/train/results.csv"))?;
    let args: serde_yaml::Value =
        serde_yaml::from_slice(&fs::read(p.path().join("runs/train/args.yaml"))?)?;
    let settings = &args["training"];
    assert_eq!(settings["workers"].as_u64(), Some(1));
    assert_eq!(settings["prefetch"].as_u64(), Some(1));
    assert_eq!(settings["cache_mb"].as_u64(), Some(0));
    assert_eq!(settings["checkpoint_interval"].as_u64(), Some(3));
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
    for flag in ["--fp16", "--graph"] {
        reject(
            &p,
            &["val", "--checkpoint", CHECKPOINT, "--device", "cpu", flag],
            flag,
        );
        reject(
            &p,
            &[
                "val", "--model", MODEL, "--data", DATA, "--device", "cpu", flag,
            ],
            flag,
        );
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
    let path = p.path().join("new.bpk");
    let options = PredictOptions {
        confidence: 0.6,
        iou: 0.3,
    };
    assert!(Predictor::from_checkpoint(ModelId::DsCnn, &path, options).is_err());
    let exported = Predictor::from_trained_artifact(ModelId::TinyCnn, &path, options)?;
    assert_eq!(exported.options(), options);
    assert_eq!(
        exported.predict_scores(&clip, WindowOptions::default())?,
        expected
    );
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
        "out", "--plot", "out", "--batch", "3",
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
    let plot = "out/low/000.wav.svg";
    let svg = fs::read_to_string(p.path().join(plot))?;
    assert!(svg.contains("<svg") && svg.contains("data:image/png;base64,"));
    reject(
        &p,
        &[
            "predict", "--model", MODEL, "--source", CLASS, "--plot", plot,
        ],
        "creating new file",
    );
    assert_eq!(fs::read_to_string(p.path().join(plot))?, svg);
    reject(
        &p,
        &[
            "predict", "--model", MODEL, "--source", CLASS, "--plot", "same", "--output", "same",
        ],
        "separate files",
    );
    assert!(!p.path().join("same").exists());
    let bench = json(p.run(&[
        "bench", "--model", MODEL, "--warmup", "0", "--runs", "2", "--json",
    ]));
    assert_eq!(bench["timed_runs"], 2);
    assert!(bench["mean_ms"].as_f64().unwrap() > 0.);
    Ok(())
}

#[test]
fn byol_resumes_both_networks_and_exports_only_the_encoder() -> Result<()> {
    let p = Project::demo("classify");
    let run = |name, epochs| {
        p.run(&[
            "pretrain",
            "--architecture",
            "tiny-cnn",
            "--objective",
            "byol",
            "--data",
            DATA,
            "--batch",
            "5",
            "--accumulation",
            "2",
            "--seed",
            "4",
            "--ema",
            "--epochs",
            epochs,
            "--name",
            name,
        ])
    };
    run("train", "1");
    p.run(&[
        "pretrain",
        "--resume",
        CHECKPOINT,
        "--epochs",
        "2",
        "--prefetch",
        "0",
    ]);
    run("reference", "2");
    let reports = |name| fs::read_to_string(p.path().join(format!("runs/{name}/results.csv")));
    assert_eq!(reports("train")?, reports("reference")?);
    let last = p.path().join(CHECKPOINT);
    let manifest: Value = serde_json::from_slice(&fs::read(last.join("manifest.json"))?)?;
    assert_eq!(manifest["state"]["options"]["objective"], "byol");
    assert_eq!(manifest["target_sha256"].as_str().unwrap().len(), 64);
    assert!(
        p.path()
            .join("runs/train/checkpoints/best/target.bpk")
            .is_file()
    );
    let deployment = p.path().join(MODEL);
    assert!(fs::metadata(&deployment)?.len() < fs::metadata(last.join("target.bpk"))?.len());
    let encoder = Model::new(&deployment)?;
    assert_eq!(encoder.task(), ModelTask::Embeddings);
    let clip = p.path().join(CLASS);
    let features = encoder.predict_embeddings(&clip, true)?;
    let reference = Model::new(p.path().join("runs/reference/exports/last.bpk"))?;
    assert_eq!(features, reference.predict_embeddings(&clip, true)?);
    let validation = json(p.run(&["val", "--checkpoint", CHECKPOINT, "--json"]));
    assert_eq!(validation["pairs"], 8);
    assert_eq!(
        validation,
        json(p.run(&[
            "val", "--model", MODEL, "--data", DATA, "--batch", "5", "--json"
        ]))
    );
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
        "--no-augment",
    ]);
    let probe = Model::new(p.path().join("runs/probe/exports/last.bpk"))?;
    assert_eq!(features, probe.predict_embeddings(&clip, true)?);
    fs::write(last.join("target.bpk"), b"broken")?;
    reject(
        &p,
        &["pretrain", "--resume", CHECKPOINT, "--epochs", "3"],
        "BYOL target checksum",
    );
    // Inference needs no training-only networks or optimizer slots.
    p.run(&[
        "export-checkpoint",
        "--checkpoint",
        CHECKPOINT,
        "--output",
        "encoder.bpk",
    ]);
    assert_eq!(
        features,
        Model::new(p.path().join("encoder.bpk"))?.predict_embeddings(&clip, true)?
    );
    Ok(())
}

#[test]
fn embedding_objectives_validate_their_inputs_before_training() -> Result<()> {
    let p = Project::demo("classify");
    let init = ["--architecture", "tiny-cnn", "--data", DATA, "--dry-run"];
    let command = |mode: &str, extra: &[&str]| p.invoke(&[&[mode][..], &init, extra].concat());
    for (mode, flags, error) in [
        ("train", &["--objective", "byol"][..], "--objective"),
        ("train", &["--objective", "simclr"], "--objective"),
        (
            "pretrain",
            &["--objective", "byol", "--temperature", "0.2"],
            "--temperature",
        ),
        (
            "pretrain",
            &["--objective", "byol", "--batch", "1"],
            "batch >= 2",
        ),
        (
            "pretrain",
            &["--objective", "byol", "--train-backbone", "frozen"],
            "trainable backbone",
        ),
    ] {
        let out = command(mode, flags);
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(error), "{stderr}");
    }
    let out = command(
        "pretrain",
        &["--objective", "simclr", "--temperature", "0.3"],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!p.path().join("runs").exists());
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
    for source in [
        &["--checkpoint", CHECKPOINT][..],
        &["--model", MODEL, "--data", DATA],
    ] {
        for flag in ["--confidence", "--iou", "--max-detections"] {
            reject(&p, &[&["val"][..], source, &[flag, "1"]].concat(), flag);
        }
    }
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
    reject(
        &p,
        &["val", "--model", probe_path, "--data", DATA, "--iou", "0.5"],
        "--iou",
    );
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
    let cutoff = v["best_confidence"].as_f64().unwrap() as f32;
    let report = p.run(&["val", "--checkpoint", CHECKPOINT]);
    assert!(report.contains(&format!("at --confidence {cutoff}")));
    let tuned = json(p.run(&[
        "val",
        "--checkpoint",
        CHECKPOINT,
        "--confidence",
        &cutoff.to_string(),
        "--json",
    ]));
    assert_eq!(tuned["f1"], v["best_f1"]);
    assert_eq!(tuned["map"], v["map"]);
    assert_eq!(
        tuned,
        json(p.run(&["val", "--checkpoint", CHECKPOINT, "--best-f1", "--json"]))
    );
    assert_eq!(
        tuned,
        json(p.run(&[
            "val",
            "--model",
            MODEL,
            "--data",
            DATA,
            "--best-f1",
            "--json"
        ]))
    );
    fs::write(
        p.path().join("demo/test.yaml"),
        "task: tag\nnames: [low, high]\ntest: val.csv\n",
    )?;
    let held = json(p.run(&[
        "val",
        "--model",
        MODEL,
        "--data",
        "demo/test.yaml",
        "--split",
        "test",
        "--best-f1",
        "--json",
    ]));
    assert_eq!(held["f1"], tuned["f1"]);
    assert_eq!(held["confidence"], tuned["confidence"]);
    assert!(held.get("best_f1").is_none() && held.get("best_confidence").is_none());
    let query = [
        "predict",
        "--model",
        MODEL,
        "--source",
        "demo/val/002.wav",
        "--json",
    ];
    assert_eq!(
        p.run(&[&query[..], &["--best-f1"]].concat()),
        p.run(
            &[
                &query[..],
                &["--confidence", &cutoff.to_string(), "--aggregate"]
            ]
            .concat()
        )
    );
    assert_eq!(
        p.invoke(&[&query[..], &["--best-f1", "--confidence", "0.1"]].concat())
            .status
            .code(),
        Some(2)
    );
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
    let (selected, windows) = all.at_best_f1()?;
    assert!(windows.aggregate);
    assert_eq!(windows.batch, WindowOptions::default().batch);
    assert_eq!(selected.options().confidence, cutoff);
    assert_eq!(all.options().confidence, 0.);
    assert_eq!(
        selected.inference_with(&source, windows)?,
        all.inference_with(
            &source,
            WindowOptions {
                confidence: Some(cutoff),
                aggregate: true,
                ..Default::default()
            }
        )?
    );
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
fn resuming_without_validation_starts_a_loss_baseline() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        DATA,
        "--epochs",
        "1",
    ]);
    let previous = fs::read(p.path().join(MODEL))?;
    reject(
        &p,
        &["predict", "--model", MODEL, "--source", CLASS, "--best-f1"],
        "no validation cutoff",
    );
    let validation = fs::read(p.path().join("runs/train/validation.jsonl"))?;
    reject(
        &p,
        &[
            "train",
            "--resume",
            CHECKPOINT,
            "--epochs",
            "2",
            "--save-period",
            "0",
        ],
        "save period",
    );
    p.run(&[
        "train",
        "--resume",
        CHECKPOINT,
        "--epochs",
        "2",
        "--no-val",
        "--no-export",
    ]);
    assert_eq!(fs::read(p.path().join(MODEL))?, previous);
    assert_eq!(
        fs::read(p.path().join("runs/train/validation.jsonl"))?,
        validation
    );
    let report = fs::read_to_string(p.path().join("runs/train/results.csv"))?;
    let last = report
        .lines()
        .last()
        .unwrap()
        .split(',')
        .collect::<Vec<_>>();
    assert_eq!(last[0], "2");
    assert_eq!(last[3].parse::<f64>()?, -last[4].parse::<f64>()?);
    let best = "runs/train/checkpoints/best";
    assert_eq!(
        json(p.run(&["val", "--checkpoint", CHECKPOINT, "--json"])),
        json(p.run(&["val", "--checkpoint", best, "--json"]))
    );
    Ok(())
}

#[test]
fn waveform_overlay_rejects_ambiguous_targets_or_settings_before_training() {
    let p = Project::demo("classify");
    for mode in ["train", "pretrain"] {
        let args = [
            mode,
            "--architecture",
            "tiny-cnn",
            "--data",
            DATA,
            "--dry-run",
            "--overlay",
        ];
        reject(&p, &[&args[..], &["0.5"]].concat(), "overlay requires");
        reject(&p, &[&args[..], &["1.2"]].concat(), "overlay probability");
        reject(
            &p,
            &[&args[..], &["0.5", "--no-augment"]].concat(),
            "--no-augment",
        );
    }
    assert!(!p.path().join("runs").exists());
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
        "--overlay",
        "0.6",
        "--speed",
        "0.05",
        "--max-detections",
        "2",
    ]);
    assert!(!p.path().join(MODEL).exists());
    assert_eq!(
        waylon::training::runtime::checkpoint_validation_options(p.path().join(CHECKPOINT))?
            .max_detections,
        Some(2)
    );
    p.run(&[
        "export-checkpoint",
        "--checkpoint",
        CHECKPOINT,
        "--output",
        "events.bpk",
    ]);
    reject(
        &p,
        &[
            "predict",
            "--model",
            "events.bpk",
            "--source",
            "demo/val/002.wav",
            "--top-k",
            "1",
        ],
        "use --max-detections",
    );
    let output = json(p.run(&[
        "predict",
        "--model",
        "events.bpk",
        "--source",
        "demo/val/002.wav",
        "--confidence",
        "0",
        "--max-detections",
        "1",
        "--json",
    ]));
    assert_eq!(output.as_array().unwrap().len(), 1);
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

#[test]
fn unlabeled_folder_needs_no_yaml_for_pretraining_or_resume() -> Result<()> {
    let p = Project::demo("classify");
    fs::copy(p.path().join(CLASS), p.path().join("demo/train/stray.wav"))?;
    reject(
        &p,
        &[
            "train",
            "--architecture",
            "tiny-cnn",
            "--data",
            "demo/train",
            "--dry-run",
        ],
        "audio outside class folders",
    );
    p.run(&[
        "pretrain",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo/train/low",
        "--epochs",
        "1",
        "--batch",
        "4",
        "--name",
        "train",
    ]);
    let model = Model::new(p.path().join(MODEL))?;
    assert_eq!(model.task(), ModelTask::Embeddings);
    assert!(model.class_names().is_empty());
    let old = model.inference(p.path().join(CLASS))?;
    p.run(&["pretrain", "--resume", CHECKPOINT, "--epochs", "2"]);
    assert_eq!(old, model.inference(p.path().join(CLASS))?);
    let updated = Model::new(p.path().join(MODEL))?;
    assert_ne!(old, updated.inference(p.path().join(CLASS))?);
    assert_eq!(
        fs::read_to_string(p.path().join("runs/train/results.csv"))?
            .lines()
            .count(),
        3
    );
    Ok(())
}

#[test]
fn evaluation_needs_only_an_explicit_held_out_split() -> Result<()> {
    for (task, val) in [
        ("classify", "val"),
        ("tag", "val.csv"),
        ("detect", "val.csv"),
        ("segment", "val.csv"),
        ("embeddings", "val"),
    ] {
        let p = Project::demo(task);
        let train = if task == "embeddings" {
            "pretrain"
        } else {
            "train"
        };
        p.run(&[
            train,
            "--architecture",
            "tiny-cnn",
            "--data",
            DATA,
            "--epochs",
            "1",
        ]);
        let validate = |data: &str, split: &str| {
            json(p.run(&[
                "val", "--model", MODEL, "--data", data, "--split", split, "--json",
            ]))
        };
        let path = format!("demo/{val}");
        let yaml = "demo/heldout.yaml";
        fs::write(p.path().join(yaml), format!("task: {task}\nval: {val}\n"))?;
        let expected = validate(yaml, "val");
        assert_eq!(expected, validate(&path, "val"), "{task}");
        // The same declared split can be inspected without training data.
        let report = json(p.run(&["data", "inspect", "--path", yaml, "--json"]));
        assert_eq!(report["recordings"], 8);
        reject(
            &p,
            &[
                train,
                "--architecture",
                "tiny-cnn",
                "--data",
                yaml,
                "--dry-run",
            ],
            "needs a train split",
        );
        reject(
            &p,
            &["val", "--model", MODEL, "--data", &path, "--split", "test"],
            "test split contains no recordings",
        );
        fs::write(p.path().join(yaml), format!("task: {task}\ntest: {val}\n"))?;
        let test = validate(yaml, "test");
        assert!(test.get("best_f1").is_none());
        assert!(test.get("best_confidence").is_none());
        if task == "classify" || task == "embeddings" {
            assert_eq!(test, expected);
        } else {
            assert_eq!(test["f1"], expected["f1"]);
        }
        fs::write(
            p.path().join(yaml),
            format!("task: {task}\nval: {val}\ntest: {val}\n"),
        )?;
        reject(
            &p,
            &["val", "--model", MODEL, "--data", yaml],
            "split leakage",
        );
        if task == "classify" {
            reject(
                &p,
                &["val", "--model", MODEL, "--data", "demo/train"],
                "val split contains no recordings",
            );
        }
    }
    Ok(())
}

#[test]
fn pretraining_allows_distinct_site_folders_in_each_split() -> Result<()> {
    let p = Project::demo("classify");
    let sites = p.path().join("sites");
    for (i, path) in ["train/a", "val/b", "test/c"].iter().enumerate() {
        let dir = sites.join(path);
        fs::create_dir_all(&dir)?;
        for j in 0..2 {
            let source = format!("demo/train/low/00{}.wav", 2 * i + j);
            fs::copy(p.path().join(source), dir.join(format!("{j}.wav")))?;
        }
    }
    let dataset = waylon::dataset::Dataset::for_training(&sites, true)?;
    assert_eq!(dataset.task, ModelTask::Embeddings);
    assert!(dataset.class_names.is_empty());
    assert!(waylon::dataset::Dataset::for_training(&sites, false).is_err());
    let manifest = sites.join("explicit.yaml");
    fs::write(&manifest, "train: train\nval: val\n")?;
    assert!(waylon::dataset::Dataset::for_training(&manifest, true).is_err());
    p.run(&[
        "pretrain",
        "--architecture",
        "tiny-cnn",
        "--data",
        "sites",
        "--epochs",
        "1",
        "--batch",
        "-1",
    ]);
    p.run(&["train", "--resume", CHECKPOINT, "--epochs", "2"]);
    for source in [
        &["--checkpoint", CHECKPOINT][..],
        &["--model", MODEL, "--data", "sites"][..],
    ] {
        let report = json(p.run(&[&["val", "--split", "test", "--json"], source].concat()));
        assert_eq!(report["pairs"], 2);
    }
    fs::copy(p.path().join(CLASS), sites.join("train/a/1.wav"))?;
    reject(
        &p,
        &["val", "--checkpoint", CHECKPOINT],
        "dataset has changed",
    );
    Ok(())
}

#[test]
fn pretraining_can_restore_a_legacy_class_folder_fingerprint() -> Result<()> {
    let p = Project::demo("classify");
    // Reproduce the class table that older implicit-folder loaders hashed.
    fs::write(p.path().join(DATA), "train: train\nval: val\n")?;
    p.run(&[
        "pretrain",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
    ]);
    fs::rename(p.path().join(DATA), p.path().join("demo/old.yaml"))?;
    p.run(&["pretrain", "--resume", CHECKPOINT, "--epochs", "2"]);
    p.run(&["val", "--checkpoint", CHECKPOINT]);
    Ok(())
}

#[test]
fn pretraining_counts_held_out_windows_after_resampling() -> Result<()> {
    let p = Project::demo("embeddings");
    let root = p.path().join("demo");
    let data = "task: embeddings\ntrain: [train/000.wav, train/001.wav]\nval: val/000.wav\ntest: val/001.wav\n";
    fs::write(root.join("single.yaml"), data)?;
    // At 16 kHz, val fits one 5120-sample window exactly. Test needs a tail.
    Audio::new(vec![0.1; 2561], 8000)?.write_wav(root.join("val/001.wav"))?;
    let train = [
        "pretrain",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo/single.yaml",
        "--epochs",
        "1",
        "--cache-mb",
        "0",
        "--json",
    ];
    let output = p.run(&[&train[..], &["--window-size", "0.32", "--stride", "0.16"]].concat());
    assert!(output.contains("Only one validation window"));
    let run = p.path().join("runs/train");
    let settings: Value = serde_yaml::from_slice(&fs::read(run.join("args.yaml"))?)?;
    assert_eq!(settings["training"]["validation_enabled"], false);
    assert!(!run.join("validation.jsonl").exists());
    p.run(&["pretrain", "--resume", CHECKPOINT, "--epochs", "2"]);
    reject(
        &p,
        &["val", "--checkpoint", CHECKPOINT],
        "val split needs at least two held-out windows",
    );
    let report = json(p.run(&[
        "val",
        "--checkpoint",
        CHECKPOINT,
        "--split",
        "test",
        "--json",
    ]));
    assert_eq!(report["pairs"], 2);

    // The shorter model window makes the original held-out clip scorable.
    p.run(&[&train[..], &["--window-size", "0.16", "--name", "short"]].concat());
    let log = fs::read_to_string(p.path().join("runs/short/validation.jsonl"))?;
    assert_eq!(json(log)["metrics"]["pairs"], 2);
    let overlap = json(p.run(&[
        "val",
        "--checkpoint",
        "runs/short/checkpoints/last",
        "--stride",
        "0.08",
        "--json",
    ]));
    assert_eq!(overlap["pairs"], 3);
    fs::write(
        root.join("single.yaml"),
        "task: embeddings\ntrain: train/000.wav\n",
    )?;
    reject(
        &p,
        &[&train[..], &["--dry-run"]].concat(),
        "two training windows",
    );
    Ok(())
}

#[test]
fn automatic_batch_probes_without_writing_to_the_run_directory() -> Result<()> {
    let p = Project::demo("classify");
    let args = [
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--batch",
        "-1",
    ];
    p.run(&[&args[..], &["--dry-run"]].concat());
    assert!(!p.path().join("runs").exists());
    p.run(&args);
    let doc: Value = serde_yaml::from_slice(&fs::read(p.path().join("runs/train/args.yaml"))?)?;
    assert_eq!(doc["training"]["batch_size"], 19);
    assert_eq!(fs::read_dir(p.path().join("runs"))?.count(), 1);
    Ok(())
}

#[test]
#[ignore = "trains and restores a full EfficientNet-B0 including optimizer state"]
fn two_phase_pretraining_resumes_with_auxiliary_heads() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[
        "train",
        "--architecture",
        "efficientnet-b0",
        "--self-distill-after",
        "1",
        "--data",
        DATA,
        "--epochs",
        "1",
        "--batch",
        "8",
        "--workers",
        "2",
    ]);
    p.run(&["train", "--resume", CHECKPOINT, "--epochs", "2"]);
    let mut reader = csv::Reader::from_path(p.path().join("runs/train/results.csv"))?;
    let rows = reader
        .deserialize::<waylon::training::Epoch>()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(rows.len(), 2);
    assert!((rows[0].learning_rate - 6.41e-4).abs() < 1e-10);
    assert!((rows[1].learning_rate - 3.20e-6).abs() < 1e-10);
    assert!(
        rows.iter()
            .all(|epoch| epoch.loss.is_finite() && epoch.loss > 0.)
    );
    let model = Model::new(p.path().join(MODEL))?;
    assert_eq!(model.spec().prototypes, 4);
    let expected = model.inference(p.path().join(CLASS))?;
    p.run(&[
        "export-checkpoint",
        "--checkpoint",
        CHECKPOINT,
        "--output",
        "classifier.bpk",
    ]);
    let exported = Model::new(p.path().join("classifier.bpk"))?;
    assert_eq!(expected, exported.inference(p.path().join(CLASS))?);

    // Keep and reorder every prototype group for a label permutation.
    fs::write(
        p.path().join("flipped.yaml"),
        "task: classify\ntrain: demo/train\nnames: [high, low]\n",
    )?;
    p.run(&[
        "train",
        "--model",
        "classifier.bpk",
        "--data",
        "flipped.yaml",
        "--epochs",
        "1",
        "--name",
        "flipped",
        "--train-backbone",
        "frozen",
        "--learning-rate",
        "1e-12",
    ]);
    let flipped = Model::new(p.path().join("runs/flipped/exports/last.bpk"))?;
    assert_eq!(flipped.class_names(), ["high", "low"]);
    assert_eq!(flipped.spec().prototypes, 4);
    let actual = flipped.inference(p.path().join(CLASS))?;
    for (before, after) in expected
        .classifications()
        .unwrap()
        .iter()
        .zip(actual.classifications().unwrap())
    {
        assert_eq!(before.class_name, after.class_name);
        assert!((before.confidence - after.confidence).abs() < 1e-4);
    }
    Ok(())
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses WGPU and a Vulkan or Metal device"]
fn wgpu_byol_targets_can_resume_on_cpu() -> Result<()> {
    let p = Project::demo("embeddings");
    p.run(&[
        "pretrain",
        "--architecture",
        "tiny-cnn",
        "--objective",
        "byol",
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
    p.run(&[
        "pretrain", "--resume", CHECKPOINT, "--device", "cpu", "--epochs", "2",
    ]);
    let last = p.path().join(CHECKPOINT);
    assert!(last.join("target.bpk").is_file());
    if waylon::try_wgpu_device()?.1.backend == "Vulkan" {
        use waylon::training::{ValidationSource, evaluate};
        let source = ValidationSource::Checkpoint(last);
        let (id, task, mut options) = source.settings(false)?;
        assert_eq!((id, task), (ModelId::TinyCnn, ModelTask::Embeddings));
        options.batch = 2;
        let (predictor, data) = source.load_on_device(waylon::Device::flex())?;
        let predictor = predictor.with_gpu_graph(false)?;
        let result = evaluate(&predictor, &data, options)?;
        assert!(predictor.graph_replays() > 0);
        let reported = json(p.run(&[
            "val", "--model", MODEL, "--data", DATA, "--batch", "2", "--graph", "--json",
        ]));
        let expected = serde_json::to_value(result)?;
        assert_eq!(expected["pairs"], reported["pairs"]);
        assert!(
            (expected["mean_pair_cosine"].as_f64().unwrap()
                - reported["mean_pair_cosine"].as_f64().unwrap())
            .abs()
                < 1e-4
        );
    }
    let model = Model::new(p.path().join(MODEL))?;
    assert_eq!(model.task(), ModelTask::Embeddings);
    Ok(())
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses WGPU and a Vulkan or Metal device"]
fn wgpu_training_and_inference_match_cpu() -> Result<()> {
    gpu_training_and_inference("gpu", waylon::try_wgpu_device()?.0, 1e-4)
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "uses the NVIDIA driver and CUDA toolkit"]
fn cuda_training_and_inference_match_cpu() -> Result<()> {
    // CUDA can use TF32 tensor cores on FP32 inputs.
    gpu_training_and_inference("cuda", waylon::try_cuda_device()?.0, 2e-3)
}

#[cfg(feature = "gpu")]
fn gpu_training_and_inference(backend: &str, device: waylon::Device, tolerance: f64) -> Result<()> {
    let p = Project::demo("classify");
    p.run(&["check-gpu", "--device", backend]);
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--device",
        backend,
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
    let gpu = predict(backend);
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    if backend == "cuda" {
        cuda_replay(&p)?;
    }
    let path = p.path().join(MODEL);
    let options = PredictOptions::default();
    let file =
        Predictor::from_checkpoint_on_device(ModelId::TinyCnn, &path, device.clone(), options)?;
    let bytes = Predictor::with_options_from_bytes_on_device(fs::read(path)?, device, options)?;
    let clip = p.path().join(CLASS);
    assert_eq!(file.inference(&clip)?, bytes.inference(&clip)?);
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
                < tolerance
        );
    }
    Ok(())
}

// The CLI owns its CUDA device. Keep replay isolated from the test process.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
fn cuda_replay(p: &Project) -> Result<()> {
    let report = json(p.run(&[
        "bench", "--model", MODEL, "--device", "cuda", "--graph", "--batch", "4", "--warmup", "1",
        "--runs", "3", "--json",
    ]));
    assert!(report["graph_replays"].as_u64().unwrap() >= 2);

    // Every batch must differ. A lazy read after reusing the output buffer
    // can repeat the previous window even when every top class is correct.
    let clip = Audio::from_file(p.path().join(CLASS))?;
    let samples = (1..=17)
        .flat_map(|i| clip.samples.iter().map(move |x| x * (i as f32 / 18.)))
        .collect();
    Audio::new(samples, clip.sample_rate)?.write_wav(p.path().join("sequence.wav"))?;
    for (flag, field) in [("--scores", "scores"), ("--embeddings", "embedding")] {
        let args = [
            "predict",
            "--model",
            MODEL,
            "--source",
            "sequence.wav",
            "--device",
            "cuda",
            "--batch",
            "4",
            "--json",
            flag,
        ];
        let eager = json(p.run(&args));
        let replay = json(p.run(&[&args[..], &["--graph"]].concat()));
        let rows = eager["windows"].as_array().unwrap();
        assert_eq!(rows.len(), 17);
        assert_ne!(rows[4][field], rows[8][field]);
        assert_eq!(eager, replay);
    }
    Ok(())
}
