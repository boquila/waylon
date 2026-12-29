mod common;

use burn_store::{ModuleSnapshot, SafetensorsStore};
use common::Project;
use serde_json::Value;
use std::fs;
use waylon::{
    Audio, BenchmarkOptions, Device, ModelId, ModelSpec, ModelTask, Predictor, Result,
    pack_weights_to,
};

fn with_weights() -> Result<Project> {
    let p = Project::demo("classify");
    let id = ModelId::TinyCnn;
    let mut spec = ModelSpec::new(id, ModelTask::Classify, vec!["a".into(), "b".into()]);
    spec.audio.window_size = 0.32;
    spec.audio.stride = 0.32;
    spec.audio.n_bins = 32;
    let weights = p.path().join("model.safetensors");
    let manifest = weights.with_extension("json");
    fs::write(&manifest, serde_json::to_vec(&spec)?)?;
    spec.init(&Device::flex())?
        .save_into(&mut SafetensorsStore::from_file(&weights))?;
    pack_weights_to(id, &weights, &manifest, weights.with_extension("bpk"))?;
    Ok(p)
}

fn report(p: &Project, name: &str) -> Value {
    serde_json::from_slice(&fs::read(p.path().join(name)).unwrap()).unwrap()
}

#[test]
fn repacking_identical_tensors_preserves_the_benchmark_fingerprint() -> Result<()> {
    let p = with_weights()?;
    let original = fs::read(p.path().join("model.bpk"))?;
    p.run(&[
        "pack-weights",
        "--architecture",
        "tiny-cnn",
        "--state",
        "model.safetensors",
        "--output",
        "again.bpk",
    ]);
    assert!(original == fs::read(p.path().join("again.bpk"))?);
    let predictor = waylon::Predictor::new_from_bytes(&original)?;
    assert_eq!(predictor.graph_replays(), 0);
    #[cfg(not(feature = "gpu"))]
    assert!(
        predictor
            .with_thresholds(Default::default())?
            .with_gpu_graph(false)
            .is_err()
    );
    assert!(predictor.with_fp16().is_err());
    Ok(())
}

#[test]
fn automatic_threads_match_single_and_isolated_prediction() -> Result<()> {
    let p = with_weights()?;
    let args = [
        "bench",
        "--model",
        "model.bpk",
        "--runs",
        "1",
        "--warmup",
        "0",
        "--json",
    ];
    let run = |extra: &[&str]| -> Result<Value> {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_waylon"))
            .current_dir(p.path())
            .env_remove("RAYON_NUM_THREADS")
            .args(args)
            .args(extra)
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(serde_json::from_slice(&output.stdout)?)
    };
    let expected = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    assert_eq!(run(&[])?["threads"], expected);
    let sweep = run(&["--batch", "1,2"])?;
    for row in sweep["rows"].as_array().unwrap() {
        assert_eq!(row["case"]["threads"], expected);
        assert_eq!(row["measurement"]["predict"]["threads"], expected);
    }
    let from_environment: Value = serde_json::from_str(&p.run(&args))?;
    assert_eq!(from_environment["threads"], 2);
    Ok(())
}

#[test]
fn prediction_supports_single_runs_sweeps_and_regression_gates() -> Result<()> {
    let p = with_weights()?;
    let prediction: Value = serde_json::from_str(&p.run(&[
        "bench",
        "--model",
        "model.bpk",
        "--warmup",
        "0",
        "--iterations",
        "1",
        "--threads",
        "1",
        "--json",
    ]))?;
    assert_eq!(prediction["threads"], 1);
    assert!(prediction.get("rows").is_none());
    assert_eq!(prediction["timed_runs"], 1);
    assert_eq!(prediction["input"]["fixture"], Predictor::BENCHMARK_FIXTURE);
    assert_eq!(prediction["warmup_runs"], 0);
    assert!(prediction["mean_ms"].as_f64().unwrap() > 0.);
    assert_eq!(prediction["p95_ms"], prediction["mean_ms"]);

    let printed: Value = serde_json::from_str(&p.run(&[
        "bench",
        "predict",
        "--model",
        ".",
        "--batch",
        "1,2",
        "--threads",
        "1",
        "--warmup",
        "0",
        "--runs",
        "1",
        "--save",
        "base.json",
        "--json",
    ]))?;
    let mut base = report(&p, "base.json");
    assert_eq!(printed, base);
    let rows = base["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for (i, row) in rows.iter().enumerate() {
        let measurement = &row["measurement"]["predict"];
        assert_eq!(measurement["fp16"], false);
        assert_eq!(row["case"]["fp16"], false);
        assert_eq!(measurement["graph"], false);
        assert_eq!(measurement["graph_replays"], 0);
        assert_eq!(row["case"]["graph"], false);
        assert_eq!(row["case"]["threads"], 1);
        assert_eq!(measurement["threads"], 1);
        assert_eq!(measurement["batch"], i + 1);
        assert_eq!(
            measurement["inferences_per_second"],
            row["windows_per_second"]
        );
        assert!(row["audio_seconds_per_second"].as_f64().unwrap() > 0.);
        assert_eq!(row["weights_sha256"].as_str().unwrap().len(), 64);
    }
    assert!(
        !p.invoke(&["bench", "--compare", "base.json", "--save", "base.json"])
            .status
            .success()
    );
    assert_eq!(report(&p, "base.json"), base);

    // Force a regression independently of CPU load and timer resolution.
    base["rows"][0]["windows_per_second"] = 1e30.into();
    fs::write(p.path().join("fast.json"), serde_json::to_vec(&base)?)?;
    let output = p.invoke(&[
        "bench",
        "--compare",
        "fast.json",
        "--fail-on-regression",
        "10",
        "--save",
        "after.json",
        "--json",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let after = report(&p, "after.json");
    assert_eq!(after["rows"].as_array().unwrap().len(), 2);
    assert!(after["rows"][0]["change_percent"].as_f64().unwrap() < -10.);
    assert!(String::from_utf8_lossy(&output.stderr).contains("throughput regression"));

    base["rows"][0]["weights_sha256"] = "changed".into();
    fs::write(p.path().join("stale.json"), serde_json::to_vec(&base)?)?;
    let output = p.invoke(&["bench", "--compare", "stale.json", "--json"]);
    assert!(!output.status.success());
    let partial: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(partial["failures"].as_array().unwrap().len(), 1);
    assert_eq!(partial["rows"].as_array().unwrap().len(), 1);
    Ok(())
}

#[test]
fn thread_sweeps_pair_each_batch_with_each_count_and_replay_them() -> Result<()> {
    let p = with_weights()?;
    let output = p.run(&[
        "--threads",
        "1,3",
        "bench",
        "--model",
        "model.bpk",
        "--batch",
        "1,2",
        "--warmup",
        "0",
        "--runs",
        "1",
        "--save",
        "threads.json",
    ]);
    assert_eq!(output.matches("threads 1").count(), 2);
    assert_eq!(output.matches("threads 3").count(), 2);

    // The test runner sets RAYON_NUM_THREADS=2. Replay must override it per worker.
    let replay: Value =
        serde_json::from_str(&p.run(&["bench", "--compare", "threads.json", "--json"]))?;
    for data in [report(&p, "threads.json"), replay] {
        let rows = data["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        for (row, (batch, threads)) in rows.iter().zip([(1, 1), (1, 3), (2, 1), (2, 3)]) {
            assert_eq!(row["case"]["batch"], batch);
            assert_eq!(row["case"]["threads"], threads);
            assert_eq!(row["measurement"]["predict"]["threads"], threads);
        }
    }

    for args in [
        &["--threads", "1", "bench", "--compare", "threads.json"][..],
        &["bench", "--compare", "threads.json", "--threads", "1,3"],
        &["models", "--threads", "1,3"],
        &["bench", "--model", "model.bpk", "--threads", "1,0"],
    ] {
        let result = p.invoke(args);
        assert!(!result.status.success(), "{args:?}");
        assert!(String::from_utf8_lossy(&result.stderr).contains("--threads"));
    }
    Ok(())
}

#[test]
fn recording_benchmarks_resample_once_and_reject_changed_pcm() -> Result<()> {
    let p = with_weights()?;
    let model = Predictor::new_on_device(p.path().join("model.bpk"), Device::flex())?;
    let options = BenchmarkOptions {
        warmup_runs: 0,
        timed_runs: 1,
    };
    let mut source = Audio::new([-0.2, 0.1, 0.25, 0.0].repeat(200), 8_000)?;
    let path = p.path().join("example.wav");
    source.write_wav(&path)?;
    assert!(model.benchmark_audio(&source, options, 2).is_err());
    let audio = source.resample(model.audio_config().sample_rate)?;
    let timing = model.benchmark_audio(&audio, options, 2)?;
    assert!((timing.mean_ms * timing.inferences_per_second - 2_000.).abs() < 1e-8);

    p.run(&[
        "bench",
        "--model",
        "model.bpk",
        "--source",
        "example.wav",
        "--batch",
        "2",
        "--warmup",
        "0",
        "--runs",
        "1",
        "--save",
        "audio.json",
    ]);
    let saved = report(&p, "audio.json");
    let row = &saved["rows"][0];
    assert_eq!(row["case"]["source"], "example.wav");
    let input = &row["measurement"]["predict"]["input"];
    assert_eq!(input["pcm_sha256"].as_str().unwrap().len(), 64);
    p.run(&["bench", "--compare", "audio.json"]);

    source.samples[0] = 0.3;
    source.write_wav(path)?;
    let output = p.invoke(&["bench", "--compare", "audio.json", "--json"]);
    assert!(!output.status.success());
    let rejected: Value = serde_json::from_slice(&output.stdout)?;
    assert!(
        rejected["failures"][0]["error"]
            .as_str()
            .unwrap()
            .contains("source audio")
    );
    Ok(())
}

#[test]
fn report_inputs_follow_the_report_across_working_directories() -> Result<()> {
    let p = with_weights()?;
    p.run(&[
        "bench",
        "--model",
        "model.bpk",
        "--source",
        "demo/val/low/000.wav",
        "--warmup",
        "0",
        "--runs",
        "1",
        "--save",
        "reports/base.json",
    ]);
    let base = report(&p, "reports/base.json");
    let case = &base["rows"][0]["case"];
    assert_eq!(case["weights"], "../model.bpk");
    assert_eq!(case["source"], "../demo/val/low/000.wav");

    // Both the invoking directory and the destination change.
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_waylon"))
        .current_dir(p.path().join("demo"))
        .args([
            "bench",
            "--compare",
            "../reports/base.json",
            "--save",
            "../reports/replayed/after.json",
        ])
        .output()?;
    assert!(result.status.success(), "{result:?}");
    let after = report(&p, "reports/replayed/after.json");
    assert_eq!(after["rows"][0]["case"]["weights"], "../../model.bpk");
    assert_eq!(
        after["rows"][0]["weights_sha256"],
        base["rows"][0]["weights_sha256"]
    );
    p.run(&["bench", "--compare", "reports/replayed/after.json"]);

    // Existing reports resolve relative paths from the original invocation.
    let mut legacy = base;
    legacy
        .as_object_mut()
        .unwrap()
        .remove("paths_relative_to_report");
    legacy["rows"][0]["case"]["weights"] = "model.bpk".into();
    legacy["rows"][0]["case"]["source"] = "demo/val/low/000.wav".into();
    fs::write(
        p.path().join("reports/legacy.json"),
        serde_json::to_vec(&legacy)?,
    )?;
    p.run(&["bench", "--compare", "reports/legacy.json"]);
    Ok(())
}

#[test]
fn replay_rejects_legacy_silence_and_changed_fixture_versions() -> Result<()> {
    let p = with_weights()?;
    p.run(&[
        "bench",
        "--model",
        "model.bpk",
        "--warmup",
        "0",
        "--runs",
        "1",
        "--save",
        "base.json",
    ]);
    let mut base = report(&p, "base.json");
    base["rows"][0]["measurement"]["predict"]["input"]["fixture"] = "old-fixture".into();
    let path = p.path().join("old.json");
    fs::write(&path, serde_json::to_vec(&base)?)?;
    let output = p.invoke(&["bench", "--compare", "old.json"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("fixture version"));

    base["rows"][0]["measurement"]["predict"]
        .as_object_mut()
        .unwrap()
        .remove("input");
    fs::write(path, serde_json::to_vec(&base)?)?;
    let output = p.invoke(&["bench", "--compare", "old.json"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("no audio fingerprint"));
    Ok(())
}

#[test]
fn benchmark_rejects_ambiguous_or_empty_workloads() -> Result<()> {
    let p = with_weights()?;
    for args in [
        &["--compare", "base.json", "--model", "model.bpk"][..],
        &["--compare", "base.json", "--source", "demo/val/low/000.wav"],
        &["train", "--source", "demo/val/low/000.wav"],
        &["--compare", "base.json", "--fail-on-regression", "101"],
        &["--compare", "base.json", "--fp16"],
        &["--compare", "base.json", "--graph"],
        &["--model", "model.bpk", "--device", "cpu", "--graph"],
        &["train", "--graph"],
        &["--model", "model.bpk", "--device", "cpu", "--fp16"],
        &["train", "--fp16"],
        &["--fail-on-regression", "5"],
        &["--model", "model.bpk", "--runs", "0"],
        &["--model", "model.bpk", "--batch", "0"],
        &["--model", "model.bpk", "--steps", "2"],
        &["train", "--suite", "--architecture", "tiny-cnn"],
        &["train", "--task", "embeddings", "--batch", "1"],
    ] {
        let args = [&["bench"][..], args].concat();
        assert!(!p.invoke(&args).status.success(), "{args:?}");
    }
    Ok(())
}

#[cfg(feature = "training")]
#[test]
fn training_runs_real_updates_and_compares_training_data_only() -> Result<()> {
    let p = Project::demo("classify");
    p.run(&[
        "bench",
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo/data.yaml",
        "--steps",
        "1",
        "--workers",
        "1",
        "--prefetch",
        "3",
        "--warmup",
        "1",
        "--runs",
        "2",
        "--batch",
        "4",
        "--save",
        "reports/train.json",
    ]);
    let base = report(&p, "reports/train.json");
    let row = &base["rows"][0];
    assert_eq!(row["case"]["data"], "../demo/data.yaml");
    assert_eq!(row["case"]["prefetch"], 3);
    let timing = &row["measurement"]["train"];
    assert_eq!(timing["windows_per_epoch"], 4);
    assert_eq!(timing["optimizer_steps_per_epoch"], 1);
    let durations = timing["epoch_ms"].as_array().unwrap();
    assert_eq!(durations.len(), 3);
    let median = (durations[1].as_f64().unwrap() + durations[2].as_f64().unwrap()) / 2.;
    assert!((row["windows_per_second"].as_f64().unwrap() * median - 4_000.).abs() < 1e-8);
    assert!(
        timing["losses"]
            .as_array()
            .unwrap()
            .iter()
            .all(Value::is_number)
    );

    for split in ["val", "train"] {
        let path = p.path().join(format!("demo/{split}/low/000.wav"));
        let mut bytes = fs::read(&path)?;
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(path, bytes)?;
        let output = p.invoke(&["bench", "--compare", "reports/train.json"]);
        assert_eq!(output.status.success(), split == "val", "{output:?}");
    }
    assert!(!p.path().join("runs").exists());
    Ok(())
}

#[cfg(feature = "training")]
#[test]
fn generated_data_replays_from_a_fresh_directory() -> Result<()> {
    let p = Project::demo("detect");
    let output = p.run(&[
        "bench",
        "train",
        "--task",
        "detect",
        "--threads",
        "1,3",
        "--batch",
        "2",
        "--steps",
        "1",
        "--warmup",
        "0",
        "--runs",
        "1",
        "--save",
        "generated.json",
    ]);
    assert!(output.contains("threads 1"));
    assert!(output.contains("threads 3"));
    let replay: Value =
        serde_json::from_str(&p.run(&["bench", "--compare", "generated.json", "--json"]))?;
    assert_eq!(replay["rows"][0]["case"]["threads"], 1);
    assert_eq!(replay["rows"][1]["case"]["threads"], 3);
    assert!(replay["rows"][0]["change_percent"].is_number());
    assert_eq!(replay["rows"][0]["measurement"]["train"]["task"], "detect");
    assert!(!p.path().join("runs").exists());
    Ok(())
}

#[cfg(feature = "training")]
#[test]
fn probes_decode_only_the_windows_they_use() -> Result<()> {
    let p = Project::demo("classify");
    // Both classes have more than two recordings. Only a full epoch needs
    // to open the last file. The dataset reader still indexes its label.
    fs::write(p.path().join("demo/train/low/011.wav"), b"bad audio")?;
    let args = [
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--batch",
        "2",
    ];
    p.run(&[&args[..], &["--dry-run"]].concat());
    assert!(!p.path().join("runs").exists());
    let mut request = waylon::training::TrainingRequest::new(
        waylon::training::TrainingInitialization::Scratch(ModelId::TinyCnn),
        p.path().join("demo"),
    );
    request.options.batch_size = 2;
    request.options.epochs = 1;
    request.options.accumulation = 2;
    let probe = waylon::training::runtime::benchmark_training(request, Device::flex(), 1)?;
    assert_eq!(probe.windows_per_epoch, 4);
    assert_eq!(probe.optimizer_steps_per_epoch, 1);
    assert!(
        !p.invoke(&[&args[..], &["--epochs", "1"]].concat())
            .status
            .success()
    );
    Ok(())
}

#[cfg(feature = "training")]
#[test]
fn training_probe_counts_actual_batches_without_writing_a_run() -> Result<()> {
    use waylon::training::runtime::{TrainingInitialization, TrainingRequest, benchmark_training};

    let p = Project::demo("classify");
    let mut request = TrainingRequest::new(
        TrainingInitialization::Scratch(ModelId::TinyCnn),
        p.path().join("demo/data.yaml"),
    );
    let root = p.path().join("forbidden");
    request.run_root = root.clone();
    request.options.epochs = 1;
    request.options.batch_size = 32;
    assert!(benchmark_training(request.clone(), Device::flex(), 0).is_err());
    let probe = benchmark_training(request, Device::flex(), 1)?;
    assert_eq!(probe.batch_size, 24);
    assert_eq!(probe.windows_per_epoch, 24);
    assert_eq!(probe.optimizer_steps_per_epoch, 1);
    assert_eq!(probe.losses.len(), 1);
    assert!(!root.exists());
    Ok(())
}

#[cfg(not(feature = "training"))]
#[test]
fn inference_build_explains_how_to_enable_training_benchmarks() {
    let output = Project::demo("classify").invoke(&["bench", "train"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--features training"));
}
