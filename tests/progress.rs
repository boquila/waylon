#![cfg(feature = "training")]

mod common;

use common::Project;
use serde_json::Value;
use std::{fs, path::Path};
use waylon::{
    Device, ModelId, Result,
    training::{self, TrainingEvent, TrainingInitialization, TrainingRequest},
};

fn records(output: &str) -> Vec<Value> {
    output
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn closed_progress_pipe_keeps_checkpoints_and_benchmark_reports() -> Result<()> {
    let p = Project::demo("classify");
    let model = "runs/train/exports/best.bpk";
    let bench = ["bench", "--model", model, "--runs", "1", "--warmup", "0"];
    let save = [&bench[..], &["--batch", "1,2", "--save", "report.json"]].concat();
    for args in [
        &[
            "train",
            "--architecture",
            "tiny-cnn",
            "--data",
            "demo",
            "--epochs",
            "1",
            "--json",
        ][..],
        &["val", "--model", model, "--data", "demo", "--json"],
        &["val", "--model", model, "--data", "demo"],
        &[&bench[..], &["--json"]].concat(),
        &save,
    ] {
        let output = p.closed_stdout(args)?;
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let run = p.path().join("runs/train");
    assert!(run.join("checkpoints/last/manifest.json").is_file());
    let summary: Value = serde_json::from_slice(&fs::read(run.join("summary.json"))?)?;
    assert_eq!(summary["epochs_completed"], 1);
    let report: Value = serde_json::from_slice(&fs::read(p.path().join("report.json"))?)?;
    assert_eq!(report["rows"].as_array().unwrap().len(), 2);
    let failed = p.closed_stdout(&save)?;
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("already exists"));
    Ok(())
}

#[test]
fn fixed_frontends_can_train_from_an_ordinary_dataset_manifest() {
    let custom = waylon::AudioConfig {
        n_bins: 32,
        ..Default::default()
    };
    for id in [
        ModelId::Yolo11n,
        ModelId::Yolo11s,
        ModelId::Net2d,
        ModelId::EfficientNetDual,
        ModelId::EfficientNetV2S,
    ] {
        assert_eq!(id.training_audio(Some(&custom)), id.audio_config());
        let mut valid = id.audio_config();
        valid.stride /= 2.;
        assert_eq!(id.training_audio(Some(&valid)), valid);
    }
    assert_eq!(ModelId::ResNet.training_audio(Some(&custom)), custom);
}

#[test]
fn augmentation_overrides_only_replace_the_settings_given() -> Result<()> {
    let p = Project::demo("classify");
    fs::write(
        p.path().join("input.yaml"),
        "architecture: tiny-cnn\ndata: demo\ntraining:\n  epochs: 1\n  augment:\n    shift: 0.21\n    gain_db: 10\n    mixup: 0.2\n",
    )?;
    let changes = p.path().join("changes.yaml");
    fs::write(&changes, "speed: 0.1\nnoise_snr_db: null\ngain_db: 2\n")?;
    let command = [
        "train",
        "--config",
        "input.yaml",
        "--augment",
        "changes.yaml",
        "--gain-db",
        "7",
    ];
    p.run(&command);
    let settings = TrainingRequest::from_config(p.path().join("runs/train/args.yaml"))?
        .options
        .augment;
    assert_eq!(settings.shift, 0.21);
    assert_eq!(settings.mixup, 0.2);
    assert_eq!(settings.speed, 0.1);
    assert_eq!(settings.noise_snr_db, None);
    assert_eq!(settings.gain_db, 7.);
    fs::write(&changes, "speeed: 0.3\n")?;
    let result = p.invoke(&command);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("speeed"));
    Ok(())
}

#[test]
fn input_overrides_reach_autobatch_exports_replay_and_transfer() -> Result<()> {
    let p = Project::demo("classify");
    let config = p.path().join("input.yaml");
    fs::write(
        &config,
        "architecture: ds-cnn\ndata: demo\ntraining:\n  audio:\n    n_bins: 48\n    compression: pcen\n",
    )?;
    p.run(&[
        "train",
        "--config",
        "input.yaml",
        "--epochs",
        "1",
        "--sample-rate",
        "8000",
        "--window-size",
        "0.4",
        "--hop-length",
        "80",
        "--n-fft",
        "256",
        "--win-length",
        "200",
        "--batch",
        "-1",
        "--workers",
        "2",
    ]);
    let artifact = "runs/train/exports/best.bpk";
    let spec = waylon::ModelSpec::from_burnpack(p.path().join(artifact))?;
    assert_eq!(spec.audio.sample_rate, 8_000);
    assert_eq!(spec.audio.n_fft, 256);
    assert_eq!(spec.audio.win_length, Some(200));
    assert_eq!(spec.audio.frames(), 40);
    assert_eq!(spec.audio.n_bins, 48);
    assert_eq!(spec.audio.window_size, 0.4);
    assert_eq!(spec.audio.stride, 0.4);
    assert_eq!(spec.audio.compression, waylon::features::Compression::Pcen);
    p.run(&["train", "--config", "runs/train/args.yaml"]);
    assert_eq!(
        waylon::ModelSpec::from_burnpack(p.path().join("runs/train2/exports/best.bpk"))?,
        spec
    );
    let transfer = ["train", "--model", artifact, "--data", "demo", "--dry-run"];
    p.run(&[&transfer[..], &["--stride", "0.2"]].concat());
    let err = p.invoke(&[&transfer[..], &["--n-bins", "32"]].concat());
    assert!(!err.status.success());
    assert!(String::from_utf8_lossy(&err.stderr).contains("original audio settings"));
    let err = p.invoke(&[
        "train",
        "--resume",
        "runs/train/checkpoints/last",
        "--stride",
        "0.2",
    ]);
    assert_eq!(err.status.code(), Some(2));
    let err = p.invoke(&[
        "train",
        "--config",
        "input.yaml",
        "--n-bins",
        "0",
        "--batch",
        "-1",
    ]);
    assert!(!err.status.success());
    let error = String::from_utf8_lossy(&err.stderr);
    assert!(
        error.contains("n_bins") && !error.contains("panic"),
        "{error}"
    );
    Ok(())
}

#[test]
fn resuming_with_a_destination_preserves_the_original_and_earlier_best() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--ema",
    ]);
    let original = p.path().join("runs/train");
    let last = "runs/train/checkpoints/last";
    // Keep an unbeatable first epoch so that the retained best predates last.
    for kind in ["best", "last"] {
        let path = original
            .join("checkpoints")
            .join(kind)
            .join("manifest.json");
        let mut saved: Value = serde_json::from_slice(&fs::read(&path)?)?;
        let first = &mut saved["state"]["history"][0];
        first["fitness"] = 1.0.into();
        first["loss"] = 0.0.into();
        fs::write(&path, serde_json::to_vec(&saved)?)?;
    }
    // A checkpoints-only backup should regenerate best.bpk even if the
    // previous best wins again, preserving the original moving average.
    let best = original.join("exports/best.bpk");
    let saved = fs::read(&best)?;
    fs::remove_file(&best)?;
    p.run(&["train", "--resume", last, "--epochs", "2"]);
    assert_eq!(fs::read(best)?, saved);
    let manifest = original.join("checkpoints/last/manifest.json");
    let previous = fs::read(&manifest)?;
    let csv = fs::read(original.join("results.csv"))?;
    let resume = [
        "train",
        "--resume",
        last,
        "--epochs",
        "3",
        "--project",
        "more",
        "--name",
        "extra",
    ];
    p.run(&[&resume[..], &["--dry-run"]].concat());
    assert!(!p.path().join("more").exists());
    p.run(&resume);
    let fork = p.path().join("more/extra");
    assert_eq!(fs::read(manifest)?, previous);
    assert_eq!(fs::read(original.join("results.csv"))?, csv);
    assert!(fs::read(fork.join("results.csv"))?.starts_with(&csv));
    assert_eq!(
        fs::read_to_string(fork.join("validation.jsonl"))?
            .lines()
            .count(),
        3
    );
    for file in ["manifest.json", "model.bpk", "ema.bpk", "optimizer.bpk"] {
        let path = Path::new("checkpoints/best").join(file);
        assert_eq!(fs::read(fork.join(&path))?, fs::read(original.join(&path))?);
    }
    let predict = |model: &str| {
        p.run(&[
            "predict",
            "--model",
            model,
            "--source",
            "demo/val/low/000.wav",
            "--json",
        ])
    };
    assert_eq!(
        predict("more/extra/exports/best.bpk"),
        predict("runs/train/exports/best.bpk")
    );
    Ok(())
}

#[test]
fn legacy_embedding_resume_starts_a_comparable_retrieval_history() -> Result<()> {
    let p = Project::demo("embeddings");
    p.run(&[
        "pretrain",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--batch",
        "3",
    ]);
    let last = "runs/train/checkpoints/last";
    let path = p.path().join(last).join("manifest.json");
    let mut previous: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let state = previous["state"].as_object_mut().unwrap();
    assert_eq!(state.remove("retrieval_group_size").unwrap(), 8);
    state.remove("last_gain_epoch");
    fs::write(&path, serde_json::to_vec(&previous)?)?;
    let events = records(&p.run(&["train", "--resume", last, "--epochs", "2", "--json"]));
    assert_eq!(events[0]["event"], "notice");
    assert!(events[0]["message"].as_str().unwrap().contains("Retrieval"));
    let resumed: Value = serde_json::from_slice(&fs::read(path)?)?;
    assert_eq!(resumed["state"]["best_epoch"], 2);
    assert_eq!(resumed["state"]["last_gain_epoch"], 2);
    assert_eq!(resumed["state"]["retrieval_group_size"], 8);
    let next = records(&p.run(&["train", "--resume", last, "--epochs", "3", "--json"]));
    assert_eq!(next[0]["event"], "start");
    Ok(())
}

#[test]
fn validation_ties_do_not_reset_patience_across_resume() -> Result<()> {
    let p = Project::demo("classify");
    // Give the two classes identical validation audio. Every epoch must
    // score exactly 50%, even as the training objective improves.
    let val = p.path().join("demo/val");
    for path in waylon::recording_paths(val.join("low"))? {
        fs::copy(&path, val.join("high").join(path.file_name().unwrap()))?;
    }
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--no-augment",
        "--epochs",
        "2",
        "--patience",
        "3",
        "--json",
    ]);
    let events = records(&p.run(&[
        "train",
        "--resume",
        "runs/train/checkpoints/last",
        "--epochs",
        "8",
        "--json",
    ]));
    assert_eq!(events[1]["epoch"], 3);
    assert_eq!(events[2]["fitness"], 0.5);
    let finish = events.last().unwrap();
    assert_eq!(finish["early_stopped"], true);
    assert_eq!(finish["epochs"], 4);
    Ok(())
}

#[test]
fn config_replay_and_machine_output_are_reproducible() -> Result<()> {
    let p = Project::demo("classify");
    let config = p.path().join("settings/experiment.yaml");
    fs::create_dir(config.parent().unwrap())?;
    fs::write(
        &config,
        "architecture: tiny-cnn\ndata: ../demo\ntraining:\n  epochs: 99\n  seed: 11\n  augment:\n    speed: 0.1\n",
    )?;
    let events = records(&p.run(&[
        "train",
        "--config",
        "settings/experiment.yaml",
        "--epochs",
        "2",
        "--batch",
        "6",
        "--json",
    ]));
    let names = events
        .iter()
        .map(|event| event["event"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(names, ["start", "epoch", "epoch", "finish"]);
    assert_eq!(events[0]["batch_size"], 6);
    assert_eq!(events[0]["epochs"], 2);
    assert_eq!(events[1]["epoch"], 1);
    assert_eq!(events[1]["optimizer_steps"], 4);
    assert!(events[1]["windows_per_second"].as_f64().unwrap() > 0.);
    assert!(events[2]["metrics"]["top1"].is_number());
    assert_eq!(events[3]["early_stopped"], false);
    assert!(
        p.path()
            .join(events[3]["best_model"].as_str().unwrap())
            .is_file()
    );

    let saved = p.path().join("runs/train/args.yaml");
    let yaml = fs::read_to_string(&saved)?;
    assert!(yaml.lines().any(|line| line.trim() == "speed: 0.1"));
    let options = TrainingRequest::from_config(saved)?.options;
    assert_eq!(options.seed, 11);
    assert_eq!(options.augment.speed, 0.1);
    let output = p.invoke(&["train", "--config", "runs/train/args.yaml", "--quiet"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    assert_eq!(
        Path::new(String::from_utf8_lossy(&output.stdout).trim()),
        Path::new("runs/train2/exports/best.bpk")
    );
    let results = |dir: &str| fs::read(p.path().join("runs").join(dir).join("results.csv"));
    assert_eq!(results("train")?, results("train2")?);

    p.run(&[
        "train",
        "--model",
        "runs/train/exports/best.bpk",
        "--train-backbone",
        "1",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--name",
        "last_stage",
    ]);
    let replay = TrainingRequest::from_config(p.path().join("runs/last_stage/args.yaml"))?;
    assert_eq!(
        replay.options.train_backbone,
        training::BackboneTuning::Last(1)
    );

    let resumed = records(&p.run(&[
        "train",
        "--resume",
        "runs/train/checkpoints/last",
        "--epochs",
        "3",
        "--json",
    ]));
    assert_eq!(resumed[0]["completed"], 2);
    assert_eq!(resumed[1]["epoch"], 3);
    assert_eq!(resumed[2]["epochs"], 3);
    Ok(())
}

#[test]
fn cached_frozen_training_matches_online_training_and_replays_its_source() -> Result<()> {
    let p = Project::demo("classify");
    let source = p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--quiet",
    ]);
    for (name, budget) in [("cached", "1"), ("direct", "0")] {
        let output = p.invoke(&[
            "train",
            "--model",
            source.trim(),
            "--data",
            "demo",
            "--name",
            name,
            "--train-backbone",
            "frozen",
            "--no-augment",
            "--epochs",
            "3",
            "--cache-mb",
            budget,
            "--batch",
            "7",
            "--no-val",
        ]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert_eq!(stderr.contains("Cached 24 frozen"), name == "cached");
    }
    let predictions = |name: &str| -> Result<_> {
        let dir = p.path().join("runs").join(name);
        let predictor = waylon::Predictor::new(dir.join("exports/last.bpk"))?;
        predictor.predict_scores(p.path().join("demo/val/low/000.wav"), Default::default())
    };
    let actual = predictions("cached")?;
    let expected = predictions("direct")?;
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        for (&x, y) in a.scores.iter().zip(b.scores) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }
    let request = TrainingRequest::from_config(p.path().join("runs/cached/args.yaml"))?;
    let TrainingInitialization::Pretrained(path) = request.initialization else {
        panic!("lost transfer initialization");
    };
    assert_eq!(path, p.path().join(source.trim()).canonicalize()?);
    let output = p.invoke(&[
        "train",
        "--config",
        "runs/cached/args.yaml",
        "--epochs",
        "1",
        "--speed",
        "0.1",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!String::from_utf8_lossy(&output.stderr).contains("Cached"));
    // Every epoch must still sample its own crop of a long recording.
    let path = p.path().join("demo/train/low/000.wav");
    let mut audio = waylon::Audio::from_file(&path)?;
    audio.samples.extend_from_within(..);
    audio.write_wav(&path)?;
    let output = p.invoke(&[
        "train",
        "--config",
        "runs/cached/args.yaml",
        "--epochs",
        "1",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!String::from_utf8_lossy(&output.stderr).contains("Cached"));
    Ok(())
}

#[test]
fn last_and_best_have_independent_payloads() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--ema",
    ]);
    let run = p.path().join("runs/train");
    for (last, best) in [
        ("exports/last.bpk", "exports/best.bpk"),
        ("checkpoints/last/model.bpk", "checkpoints/best/model.bpk"),
        ("checkpoints/last/ema.bpk", "checkpoints/best/ema.bpk"),
        (
            "checkpoints/last/optimizer.bpk",
            "checkpoints/best/optimizer.bpk",
        ),
    ] {
        let initial = fs::read(run.join(best))?;
        assert_eq!(fs::read(run.join(last))?, initial);
        fs::write(run.join(last), b"corrupt last")?;
        assert_eq!(fs::read(run.join(best))?, initial);
    }
    training::validate(run.join("checkpoints/best"))?;
    Ok(())
}

#[test]
fn pretrained_download_waits_for_local_inputs() -> Result<()> {
    let dir = Project::demo("tag");
    let config = dir.path().join("model.yaml");
    fs::write(&config, "pretrained: efficientnet-dual\ndata: missing\n")?;
    let request = TrainingRequest::from_config(&config)?;
    assert!(matches!(
        request.initialization,
        TrainingInitialization::Preset(ModelId::EfficientNetDual)
    ));
    let cache = dir.path().join("cache");
    let preset = ["--pretrained", "mn04", "--data", "demo"];
    for (source, args) in [
        (&[][..], ["--config", "model.yaml"]),
        (&preset, ["--teacher", "missing.bpk"]),
        (&preset, ["--background", "missing.wav"]),
    ] {
        for extra in [&[][..], &["--batch", "-1"][..]] {
            let output = std::process::Command::new(env!("CARGO_BIN_EXE_waylon"))
                .current_dir(dir.path())
                .arg("train")
                .args(source)
                .args(args)
                .args(extra)
                .env("WAYLON_CACHE", &cache)
                .env("WAYLON_PYTHON", "absent")
                .output()?;
            assert_eq!(output.status.code(), Some(1), "{args:?} {extra:?}");
            assert!(!cache.exists(), "{args:?} {extra:?}");
        }
    }
    Ok(())
}

#[test]
fn dry_run_reports_loss_and_invalid_config_never_starts_training() -> Result<()> {
    let p = Project::demo("tag");
    let output = p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--dry-run",
        "--json",
    ]);
    let events = records(&output);
    assert_eq!(events.last().unwrap()["event"], "dry_run");
    assert!(events.last().unwrap()["loss"].as_f64().unwrap().is_finite());
    for (fields, message) in [
        (
            "architecture: tiny-cnn\ntraining:\n  batches: 8",
            "unknown field",
        ),
        ("model: bad.bpk\narchitecture: tiny-cnn", "exactly one"),
        ("pretrained: mobilenet-v1\nmodel: bad.bpk", "exactly one"),
        ("task: detect", "unknown field"),
    ] {
        fs::write(p.path().join("bad.yaml"), format!("data: demo\n{fields}\n"))?;
        let output = p.invoke(&["train", "--config", "bad.yaml"]);
        assert!(!output.status.success());
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(message), "{error}");
    }
    assert!(!p.path().join("runs").exists());
    Ok(())
}

#[test]
fn callback_can_stop_after_a_durable_checkpoint_and_resume() -> Result<()> {
    let p = Project::demo("classify");
    let mut request = TrainingRequest::new(
        TrainingInitialization::Scratch(ModelId::DsCnn),
        p.path().join("demo"),
    );
    request.run_root = p.path().join("jobs");
    request.options.epochs = 2;
    request.options.accumulation = 2;
    let checkpoint = request.run_root.join("train/checkpoints/last");
    let mut steps = vec![];
    let result = training::train_with(request, Device::flex(), |event| {
        match event {
            TrainingEvent::Step { seen, .. } => steps.push(seen),
            TrainingEvent::Epoch { .. } => {
                assert!(checkpoint.join("manifest.json").exists());
                anyhow::bail!("stop after one epoch");
            }
            _ => {}
        }
        Ok(())
    });
    assert_eq!(result.unwrap_err().to_string(), "stop after one epoch");
    assert_eq!(steps, [16, 24]);
    let root = training::train(TrainingRequest::resume(checkpoint))?;
    assert_eq!(
        fs::read_to_string(root.join("results.csv"))?
            .lines()
            .count(),
        3
    );
    Ok(())
}
