use clap::ValueEnum;
use serde_json::Value;
use std::process::{Command, Output};
use waylon::{ModelId, ModelTask};

fn command(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_waylon"));
    command
        .args(args)
        .env("WAYLON_PYTHON", "nonexistent-interpreter");
    command
}

fn cli(args: &[&str]) -> Output {
    command(args).output().unwrap()
}

fn models(args: &[&str]) -> Vec<Value> {
    let output = cli(&[&["models", "--json"][..], args].concat());
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn gpu_checks_are_explicit_and_never_download_on_missing_backends() {
    assert!(!cli(&["check-gpu", "--device", "cpu"]).status.success());
    for (backend, enabled) in [
        ("gpu", cfg!(feature = "gpu")),
        (
            "cuda",
            cfg!(all(
                feature = "cuda",
                any(target_os = "linux", target_os = "windows")
            )),
        ),
    ] {
        if enabled {
            continue;
        }
        let output = cli(&[
            "predict",
            "--pretrained",
            "mn04",
            "--device",
            backend,
            "--source",
            "missing.wav",
        ]);
        assert!(!output.status.success());
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(err.contains(&format!("--features {backend}")), "{err}");
    }
}

#[test]
fn filters_use_the_same_catalog_as_the_model_loader() {
    let all = models(&[]);
    assert_eq!(all.len(), ModelId::value_variants().len());
    for (entry, &id) in all.iter().zip(ModelId::value_variants()) {
        let config = id.audio_config();
        assert_eq!(entry["architecture"], id.as_str());
        assert_eq!(entry["sample_rate"], config.sample_rate);
        assert_eq!(
            entry["input_size"],
            serde_json::json!([config.n_bins, config.frames()])
        );
        assert_eq!(entry["embedding_dim"], id.embedding_dim());
        assert_eq!(entry["official"], id.has_official_weights());
        assert_eq!(entry["pretrained"], id.has_pretrained_weights());
        for &task in ModelTask::value_variants() {
            assert_eq!(
                entry["tasks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|t| t == task.as_str()),
                id.supports(task)
            );
        }
    }
    let official = models(&["--official"]);
    assert!(!official.is_empty());
    assert!(official.iter().all(|e| e["official"] == true));
    let downloads = models(&["--pretrained"]);
    assert!(downloads.iter().all(|e| e["pretrained"] == true));
    assert!(
        downloads
            .iter()
            .any(|e| e["architecture"] == "efficientnet-b3" && e["official"] == false)
    );
    let detectors = models(&["--task", "detect"]);
    assert!(detectors.iter().any(|e| e["architecture"] == "net2d"));
    assert!(
        detectors
            .iter()
            .all(|e| e["tasks"].as_array().unwrap().iter().any(|t| t == "detect"))
    );
    assert!(models(&["--official", "--task", "detect"]).is_empty());
}

#[test]
fn download_tasks_follow_converter_defaults_and_options() {
    use ModelTask::{Classify, Detect, Embeddings, Segment, Tag};

    let downloads = models(&["--pretrained"]);
    for (model, tasks) in [
        (ModelId::Cnn6, &[Tag][..]),
        (ModelId::MobileNetV1, &[Tag, Classify, Embeddings]),
        (ModelId::AstBase, &[Tag, Classify, Embeddings]),
        (ModelId::EfficientNetB3, &[Classify, Tag, Embeddings]),
        (ModelId::EfficientNetDual, &[Tag, Classify, Embeddings]),
        (ModelId::EfficientNetV2S, &[Tag, Classify, Embeddings]),
        (ModelId::Net2d, &[Detect]),
        (ModelId::Yolo11s, &[Detect]),
        (ModelId::Mn04, &[Tag, Classify, Embeddings]),
        (ModelId::Mn10, &[Tag, Classify, Embeddings]),
        (ModelId::Fmn04, &[Segment, Embeddings]),
        (ModelId::Fmn10, &[Segment, Embeddings]),
    ] {
        let entry = downloads
            .iter()
            .find(|e| e["architecture"] == model.as_str())
            .unwrap();
        assert_eq!(entry["tasks"], serde_json::json!(tasks));
        assert_eq!(model.pretrained_tasks(), tasks);
    }

    for task in ["classify", "embeddings"] {
        let entries = models(&["--pretrained", "--task", task]);
        assert!(entries.iter().all(|e| e["architecture"] != "cnn6"));
        assert!(
            entries
                .iter()
                .any(|e| e["architecture"] == "efficientnet-b3")
        );
        let entries = models(&["--official", "--task", task]);
        assert_eq!(entries.len(), if task == "embeddings" { 8 } else { 6 });
        assert!(
            entries
                .iter()
                .any(|e| e["architecture"] == "efficientnet-dual")
        );
        assert!(entries.iter().all(|e| e["architecture"] != "cnn6"));
    }
    let tags = models(&["--pretrained", "--task", "tag"]);
    assert!(tags.iter().any(|e| e["architecture"] == "cnn6"));
    let list = cli(&["models", "--pretrained"]);
    assert!(
        String::from_utf8_lossy(&list.stdout)
            .contains("waylon predict --pretrained <name> --source recording.wav")
    );
    let list = cli(&["models", "--pretrained", "--task", "tag"]);
    assert!(
        String::from_utf8_lossy(&list.stdout)
            .contains("waylon pack-weights --architecture <name> --pretrained --task tag")
    );
}

#[test]
fn missing_local_inputs_are_reported_before_any_download() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("cache");
    std::fs::write(dir.path().join("query.wav"), b"preflight only").unwrap();
    let run = |args: &[&str]| {
        command(args)
            .current_dir(dir.path())
            .env("WAYLON_CACHE", &cache)
            .env_remove("WAYLON_TOOLS")
            .args(["--pretrained", "mobilenet-v1"])
            .output()
            .unwrap()
    };
    let mut cases = vec![
        vec!["predict", "--source", "absent"],
        vec!["index", "-o", "new.wli", "--source", ".", "absent"],
        vec!["search", "--query", "absent", "--source", "."],
        vec!["search", "--query", "query.wav", "--source", ".", "absent"],
        vec!["search", "--query", "query.wav", "--index", "absent"],
        vec!["bench", "--source", "absent"],
        vec!["bench", "--model", "absent"],
    ];
    if cfg!(feature = "training") {
        cases.extend([
            vec!["train", "--data", "absent"],
            vec!["pretrain", "--data", "absent"],
            vec!["val", "--data", "absent"],
            vec!["bench", "train", "--data", "absent"],
        ]);
    }
    for args in cases {
        let output = run(&args);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains("absent"), "{args:?}: {error}");
        assert!(!cache.exists(), "{args:?}");
    }
    // A cold cache requires explicit tools, even from a directory containing scripts.
    let tools = dir.path().join("tools");
    std::fs::create_dir_all(tools.join("converters")).unwrap();
    std::fs::write(tools.join("converters/mobilenet.py"), []).unwrap();
    let output = run(&["info"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("WAYLON_TOOLS"));

    let mut import = command(&["info", "--pretrained", "mobilenet-v1"]);
    import.current_dir(dir.path()).env("WAYLON_CACHE", cache);
    let output = import.env("WAYLON_TOOLS", "tools").output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("WAYLON_TOOLS"));
    let output = import.env("WAYLON_TOOLS", tools).output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("WAYLON_PYTHON"));
}

#[test]
fn presets_require_explicit_supported_downloads() {
    let mut commands = vec![
        vec!["info"],
        vec!["predict", "--source", "README.md"],
        vec!["index", "--source", ".", "--output", "ignored.wli"],
        vec!["search", "--query", "README.md", "--source", "."],
        vec!["bench"],
    ];
    if cfg!(feature = "training") {
        commands.extend([vec!["train", "--data", "."], vec!["val", "--data", "."]]);
    }
    if cfg!(feature = "onnx") {
        commands.push(vec!["export"]);
    }
    for mut args in commands {
        args.extend(["--pretrained", "tiny-cnn"]);
        let output = cli(&args);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(err.contains("no download for tiny-cnn"), "{args:?}: {err}");
        if args[0] != "bench" {
            args.extend(["--model", "local.bpk"]);
            assert_eq!(cli(&args).status.code(), Some(2), "{args:?}");
        }
    }
}

#[test]
fn incompatible_weight_inputs_fail_before_conversion() {
    let prefix = ["pack-weights", "--architecture", "mobilenet-v1"];
    for invalid in [
        &["--state", "a", "--source", "b"][..],
        &["--state", "a", "--labels", "b"],
        &["--official", "--labels", "b"],
        &["--source", "a", "--metadata", "b"],
        &["--official", "--source", "a"],
        &["--pretrained", "--source", "a"],
        &["--pretrained", "--labels", "b"],
        &["--pretrained", "--official"],
        &["--source", "a", "--index-column", "id"],
        &[],
    ] {
        let output = cli(&[&prefix[..], invalid].concat());
        assert_eq!(output.status.code(), Some(2), "{invalid:?}");
    }
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.bpk");
    let path = dest.to_str().unwrap();
    let args = [
        "import",
        "--architecture",
        "net2d",
        "--official",
        "--output",
        path,
    ];
    let output = cli(&args);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("no official download"));
    assert!(!dest.exists());

    let output = cli(&[
        "pack-weights",
        "--architecture",
        "cnn6",
        "--pretrained",
        "--task",
        "embeddings",
        "--output",
        path,
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("no embeddings download for cnn6"));
    assert!(!dest.exists());

    std::fs::write(&dest, b"preserve").unwrap();
    let output = cli(&args);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("already exists"));
    assert_eq!(std::fs::read(dest).unwrap(), b"preserve");
}
