use std::{fs, path::Path, process::Command};

use tempfile::tempdir;
use waylon::{
    Audio, AudioConfig, AudioSource, ModelTask, Result,
    dataset::{
        Dataset, InspectOptions, SplitOptions, convert, demo, inspect, inspect_with_options,
        resample, split,
    },
};

fn wav(path: &Path) -> Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let samples = (0..16000).map(|i| i as f32 / 16000.0).collect();
    Audio::new(samples, 16000)?.write_wav(path)
}

#[test]
fn flat_audio_is_unlabeled_and_explicit_manifests_take_precedence() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("train/a.WAV"))?;
    wav(&root.join("train/night/b.wav"))?;
    wav(&root.join("val/c.wav"))?;
    let data = Dataset::load(root)?;
    assert_eq!(data.task, ModelTask::Embeddings);
    assert_eq!((data.train.len(), data.val.len()), (2, 1));
    assert!(data.class_names.is_empty());
    assert_eq!(Dataset::load(root.join("train"))?.train, data.train);
    fs::write(root.join("data.yaml"), "task: classify\ntrain: train\n")?;
    let error = Dataset::load(root).unwrap_err();
    assert!(format!("{error:#}").contains("class directory"));
    Ok(())
}

#[test]
fn nested_class_folders_and_explicit_ids() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path().join("clips");
    wav(&root.join("train/clicks/night/session.WAV"))?;
    wav(&root.join("train/long sweeps/a.wav"))?;
    wav(&root.join("val/long sweeps/b.wav"))?;
    let inferred = Dataset::load(&root)?;
    assert_eq!(inferred.class_names, ["clicks", "long sweeps"]);
    assert_eq!(inferred.val[0].labels, [1]);
    assert!(inferred.audio.is_none());

    fs::write(
        tmp.path().join("data.yaml"),
        "path: clips\ntrain: train\nval: val\nnames: {1: clicks, 0: long sweeps}\nnc: 2\naudio: {n_bins: 32}\n",
    )?;
    let dataset = Dataset::load(tmp.path())?;
    assert_eq!(dataset.class_names, ["long sweeps", "clicks"]);
    assert_eq!(dataset.val[0].labels, [0]);
    assert_eq!(dataset.audio.unwrap().n_bins, 32);
    Ok(())
}

#[test]
fn training_outputs_beside_class_folders_do_not_change_inferred_labels() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("click/001.wav"))?;
    wav(&root.join("sweep/session/002.wav"))?;
    let before = Dataset::load(root)?;
    assert_eq!(before.class_names, ["click", "sweep"]);

    fs::create_dir_all(root.join("runs/train/checkpoints/last"))?;
    fs::write(
        root.join("runs/train/checkpoints/last/model.bpk"),
        b"weights",
    )?;
    fs::create_dir(root.join("empty"))?;
    assert_eq!(Dataset::load(root)?, before);
    Ok(())
}

#[test]
fn tags_are_unique_and_sources_resolve_against_their_csv() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("list/part, 1.wav"))?;
    wav(&root.join("list/rest.wav"))?;
    fs::write(
        root.join("list/all.csv"),
        "file,labels\n\"part, 1.wav\",short | long\n\"./part, 1.wav\",short\nrest.wav,\n",
    )?;
    fs::write(root.join("data.yaml"), "task: tag\ntrain: [list/all.csv]\n")?;
    let dataset = Dataset::load(root)?;
    assert_eq!(dataset.class_names, ["long", "short"]);
    assert_eq!(dataset.train.len(), 2);
    assert_eq!(dataset.train[0].labels, [0, 1]);
    assert!(dataset.train[1].labels.is_empty());
    let report = inspect(root, true, 2)?;
    assert_eq!(report.totals.background_recordings, 1);
    assert_eq!(report.totals.labels, 2);
    assert_eq!(report.totals.duration_seconds, Some(2.0));
    assert_eq!(report.sample_rates[&16000], 2);
    Ok(())
}

#[test]
fn detect_groups_events_and_distinguishes_labels_from_recordings() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("a.wav"))?;
    wav(&root.join("b.wav"))?;
    fs::write(
        root.join("train.csv"),
        "path,class_id,start,end,low_hz,high_hz\na.wav,0,0.5,1,0,8000\na.wav,0,0,0.2,0,2000\na.wav,0,0,0.2,0,2000\nb.wav,,,,,\n",
    )?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: train.csv\nnames: [pulse, silent]\n",
    )?;
    let dataset = Dataset::load(root)?;
    assert_eq!(dataset.train[0].events.len(), 2);
    assert_eq!(dataset.train[0].events[0].end_time, 0.2);
    assert_eq!(dataset.train[0].labels, [0]);
    assert!(dataset.train[1].events.is_empty());
    let report = inspect(root, true, 1)?;
    assert_eq!(report.invalid_audio, 0);
    assert_eq!(report.totals.classes[0].recordings, 1);
    assert_eq!(report.totals.classes[0].labels, 2);
    assert_eq!(report.totals.classes[1].labels, 0);
    Ok(())
}

#[test]
fn hard_links_cannot_cross_splits_or_disguise_held_out_backgrounds() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("a.wav"))?;
    wav(&root.join("b.wav"))?;
    fs::hard_link(root.join("a.wav"), root.join("alias.wav"))?;
    fs::write(root.join("train.csv"), "path,label\na.wav,pulse\n")?;
    fs::write(root.join("val.csv"), "path,label\nalias.wav,pulse\n")?;
    fs::write(root.join("data.yaml"), "train: train.csv\nval: val.csv\n")?;
    assert_eq!(inspect(root, false, 1)?.split_leaks, 1);
    let report = inspect_with_options(
        root,
        InspectOptions {
            check_duplicates: true,
            ..Default::default()
        },
    )?;
    assert_eq!((report.split_leaks, report.duplicate_audio), (1, Some(0)));
    assert!(
        Dataset::load(root)
            .unwrap_err()
            .to_string()
            .contains("leakage")
    );
    fs::write(root.join("train.csv"), "path,label\nb.wav,pulse\n")?;
    let mut dataset = Dataset::load(root)?;
    dataset.train[0].path = root.join("a.wav");
    assert!(waylon::validation::Split::Val.recordings(&dataset).is_err());
    #[cfg(feature = "training")]
    {
        let output = Command::new(env!("CARGO_BIN_EXE_waylon"))
            .args(["train", "--architecture", "tiny-cnn", "--data"])
            .arg(root)
            .arg("--background")
            .arg(root.join("a.wav"))
            .arg("--dry-run")
            .output()?;
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("background recording belongs"), "{stderr}");
    }
    Ok(())
}

#[test]
fn copied_audio_is_checked_across_splits_by_native_mono_samples_and_rate() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    for split in ["train", "val", "test"] {
        fs::create_dir(root.join(split))?;
    }
    let original = root.join("train/first.wav");
    let samples: Vec<_> = (0..4099).map(|i| (i % 5) as f32 * 0.25 - 0.5).collect();
    Audio::new(samples.clone(), 16000)?.write_wav(&original)?;
    fs::copy(&original, root.join("train/same-split.wav"))?;
    fs::copy(&original, root.join("val/renamed.wav"))?;
    Audio::new(samples.clone(), 8000)?.write_wav(root.join("val/different-rate.wav"))?;
    // Same mono waveform, different channels, bit depth and packet boundaries.
    let mut wav = hound::WavWriter::create(
        root.join("test/stereo.wav"),
        hound::WavSpec {
            channels: 2,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for sample in samples {
        let value = (sample * 32768.) as i16;
        wav.write_sample(value + 128)?;
        wav.write_sample(value - 128)?;
    }
    wav.finalize()?;
    let normal = inspect(root, true, 1)?;
    assert_eq!((normal.split_leaks, normal.duplicate_audio), (0, None));
    let run = |workers| {
        inspect_with_options(
            root,
            InspectOptions {
                check_duplicates: true,
                workers,
                ..Default::default()
            },
        )
    };
    let report = run(2)?;
    assert_eq!(report.text(), run(1)?.text());
    assert!(report.verified_audio);
    assert_eq!((report.split_leaks, report.duplicate_audio), (2, Some(2)));
    assert_eq!(report.sample_rates, normal.sample_rates);
    assert_eq!(
        report.totals.duration_seconds,
        normal.totals.duration_seconds
    );
    assert!(report.issues[0].path.ends_with("renamed.wav"));
    assert!(report.issues[1].path.ends_with("stereo.wav"));
    for (issue, split) in report.issues.iter().zip(["val", "test"]) {
        assert!(
            issue
                .message
                .contains(&format!("{split} audio matches train"))
        );
        assert!(issue.message.contains("first.wav"));
    }

    let exe = env!("CARGO_BIN_EXE_waylon");
    let output = Command::new(exe)
        .args(["data", "inspect", "--path"])
        .arg(root)
        .args(["--check-duplicates", "--check", "--json"])
        .output()?;
    assert!(!output.status.success());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&output.stdout)?,
        serde_json::to_value(report)?
    );
    let output = Command::new(exe)
        .args(["data", "--check-duplicates", "inspect", "--path"])
        .arg(root)
        .output()?;
    assert!(output.status.success());
    assert!(String::from_utf8(output.stdout)?.contains("val audio matches train"));
    Ok(())
}

#[test]
fn train_rejects_split_leakage_and_inspection_reports_it() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("a.wav"))?;
    wav(&root.join("b.wav"))?;
    fs::write(
        root.join("train.csv"),
        "path,label,group\na.wav,pulse,station1\n",
    )?;
    fs::write(
        root.join("val.csv"),
        "path,label,group\n./a.wav,pulse,\nb.wav,pulse,station1\n",
    )?;
    fs::write(root.join("data.yaml"), "train: train.csv\nval: val.csv\n")?;
    assert!(
        Dataset::load(root)
            .unwrap_err()
            .to_string()
            .contains("leakage")
    );
    let report = inspect(root, false, 1)?;
    assert_eq!(report.split_leaks, 2);
    assert!(report.totals.duration_seconds.is_none());
    let check = Command::new(env!("CARGO_BIN_EXE_waylon"))
        .args(["data", "--path"])
        .arg(root)
        .args(["inspect", "--check", "--json"])
        .output()?;
    assert!(!check.status.success());
    let json: serde_json::Value = serde_json::from_slice(&check.stdout)?;
    assert_eq!(json["split_leaks"], 2);
    Ok(())
}

#[test]
fn data_help_only_lists_supported_flags_and_both_path_positions_work() -> Result<()> {
    let exe = env!("CARGO_BIN_EXE_waylon");
    for subcommand in ["split", "convert", "demo", "inspect"] {
        let output = Command::new(exe)
            .args(["data", subcommand, "--help"])
            .output()?;
        assert!(output.status.success());
        let help = String::from_utf8(output.stdout)?;
        assert_eq!(help.contains("--verify-audio"), subcommand == "inspect");
        assert_eq!(help.contains("--check-duplicates"), subcommand == "inspect");
        assert_eq!(help.contains("--path"), subcommand != "demo");
    }

    let tmp = tempdir()?;
    let manifest = demo(tmp.path().join("demo"), ModelTask::Classify)?;
    let before = Command::new(exe)
        .args(["data", "--path"])
        .arg(&manifest)
        .args(["--verify-audio", "inspect", "--check", "--json"])
        .output()?;
    let after = Command::new(exe)
        .args(["data", "--json", "info", "--data"])
        .arg(&manifest)
        .args(["--verify-audio", "--check"])
        .output()?;
    assert!(before.status.success() && after.status.success());
    assert_eq!(before.stdout, after.stdout);
    Ok(())
}

#[test]
fn inspect_standalone_timed_tables_keeps_their_split_and_groups() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("a.wav"))?;
    wav(&root.join("b.wav"))?;
    let csv = root.join("val.csv");
    fs::write(
        &csv,
        "file,class_name,start,end,low_hz,high_hz,group_id\n\
         a.wav,click,0,0.2,200,500,north\n\
         ./a.wav,click,0,0.2,200,500,north\n\
         a.wav,click,0.4,0.6,400,700,north\n\
         b.wav,,,,,,south\n",
    )?;
    let output = Command::new(env!("CARGO_BIN_EXE_waylon"))
        .args(["data", "inspect", "--path"])
        .arg(&csv)
        .args(["--check", "--json"])
        .output()?;
    assert!(output.status.success(), "{output:?}");
    let report = inspect(&csv, false, 1)?;
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&output.stdout)?,
        serde_json::to_value(&report)?
    );
    assert_eq!(report.task, ModelTask::Detect);
    assert_eq!(report.splits.len(), 1);
    let split = &report.splits["val"];
    assert_eq!(
        (split.recordings, split.labels, split.background_recordings),
        (2, 2, 1)
    );
    assert_eq!(split.classes[0].name, "click");
    assert_eq!(Dataset::for_validation(&csv, report.task)?.val.len(), 2);

    let tsv = root.join("test.tsv");
    fs::write(
        &tsv,
        "filename\tonset\toffset\tevent_label\na.wav\t0\t1.5\tclick\nb.wav\n",
    )?;
    let output = Command::new(env!("CARGO_BIN_EXE_waylon"))
        .args(["data", "inspect", "--path"])
        .arg(&tsv)
        .args(["--check", "--verify-audio", "--json"])
        .output()?;
    assert!(!output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(report["task"], "segment");
    assert_eq!(report["splits"]["test"]["background_recordings"], 1);
    assert_eq!(report["invalid_audio"], 1);
    assert!(
        report["issues"][0]["message"]
            .as_str()
            .unwrap()
            .contains("duration")
    );

    fs::write(&csv, "path,label,group\na.wav,a,north\n./a.wav,b,south\n")?;
    let err = inspect(csv, false, 1).unwrap_err();
    assert!(format!("{err:#}").contains("conflicting groups"));
    Ok(())
}

#[test]
fn inspect_infers_clip_tasks_and_accepts_explicit_tags() -> Result<()> {
    let tmp = tempdir()?;
    let csv = tmp.path().join("train.csv");
    wav(&tmp.path().join("a.wav"))?;
    fs::write(&csv, "path,label\na.wav,click\na.wav,click\n")?;
    assert_eq!(inspect(&csv, false, 1)?.task, ModelTask::Classify);
    assert_eq!(Dataset::load(&csv)?.task, ModelTask::Classify);
    let output = Command::new(env!("CARGO_BIN_EXE_waylon"))
        .args(["data", "inspect", "--task", "tag", "--json", "--path"])
        .arg(&csv)
        .output()?;
    assert!(output.status.success(), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(report["task"], "tag");
    assert_eq!(report["splits"]["train"]["labels"], 1);

    fs::write(&csv, "path,label\na.wav,click\n./a.wav,sweep\n")?;
    let report = inspect(&csv, false, 1)?;
    assert_eq!(report.task, ModelTask::Tag);
    assert_eq!((report.totals.recordings, report.totals.labels), (1, 2));
    let data = Dataset::load(&csv)?;
    assert_eq!(data.task, ModelTask::Tag);
    assert_eq!(data.train[0].labels, [0, 1]);
    let options = InspectOptions {
        task: Some(ModelTask::Classify),
        ..Default::default()
    };
    assert!(inspect_with_options(&csv, options).is_err());
    for (column, task) in [
        ("labels", ModelTask::Tag),
        ("tag", ModelTask::Tag),
        ("class", ModelTask::Classify),
        ("event_label", ModelTask::Classify),
    ] {
        fs::write(&csv, format!("file,{column}\na.wav,click\n"))?;
        assert_eq!(inspect(&csv, false, 1)?.task, task);
        assert_eq!(Dataset::load(&csv)?.task, task);
    }
    fs::write(&csv, "path,label,tag\na.wav,click,click\n")?;
    assert!(Dataset::load(&csv).is_err());
    fs::write(&csv, "path,class_id\na.wav,0\n")?;
    assert!(format!("{:#}", Dataset::load(&csv).unwrap_err()).contains("names table in data.yaml"));
    Ok(())
}

#[test]
fn standalone_dcase_table_keeps_paths_groups_and_backgrounds() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    for name in ["a", "b", "c", "test"] {
        wav(&root.join(format!("{name}.wav")))?;
    }
    let list = root.join("annotations");
    fs::create_dir(&list)?;
    let tsv = list.join("events.TSV");
    fs::write(
        &tsv,
        "filename\tonset\toffset\tevent_label\tgroup\n\
         ../a.wav\t0.2\t0.5\tz\tnorth\n\
         ../a.wav\t0.1\t0.4\ta\tnorth\n\
         ../b.wav\t0.3\t0.6\ta\tnorth\n\
         ../c.wav\t0.1\t0.2\tz\tsouth\n\
         ../test.wav\n",
    )?;
    let data = Dataset::load(&tsv)?;
    assert_eq!(data.task, ModelTask::Segment);
    assert_eq!(data.class_names, ["a", "z"]);
    assert_eq!(data.train[0].intervals.len(), 2);
    assert!(data.train[3].labels.is_empty());
    fs::write(
        root.join("data.yaml"),
        "task: segment\ntrain: annotations/events.TSV\n",
    )?;
    assert_eq!(data, Dataset::load(root)?);
    #[cfg(feature = "training")]
    for pretrain in [false, true] {
        assert_eq!(data, Dataset::for_training(&tsv, pretrain)?);
    }
    let report = split(&tsv, root.join("split"), SplitOptions::default())?;
    let split = Dataset::load(report.manifest)?;
    assert_eq!(split.class_names, data.class_names);
    assert!(!split.val.is_empty());
    assert!(split.train.contains(&data.train[0]));
    assert!(split.train.contains(&data.train[1]));
    assert_eq!(split.train.len() + split.val.len(), 4);
    let crops = convert(&tsv, ModelTask::Classify, root.join("crops"), 0., false)?;
    assert_eq!((crops.output_recordings, crops.skipped_backgrounds), (4, 1));
    assert_eq!(Dataset::load(crops.manifest)?.class_names, data.class_names);
    Ok(())
}

#[test]
fn standalone_unlabeled_lists_require_explicit_pretraining() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("test.wav"))?;
    let csv = root.join("contest.csv");
    fs::write(&csv, "path,group\ntest.wav,site\n")?;
    let data = Dataset::load(&csv)?;
    assert_eq!(data.task, ModelTask::Embeddings);
    assert_eq!(data.train.len(), 1);
    #[cfg(feature = "training")]
    {
        assert_eq!(Dataset::for_training(&csv, true)?, data);
        assert!(
            Dataset::for_training(&csv, false)
                .unwrap_err()
                .to_string()
                .contains("pretrain")
        );
    }
    Ok(())
}

#[test]
fn held_out_folders_and_tables_are_never_implicit_training_data() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    let out = root.join("resplit");
    for (name, split_name) in [
        ("val", "val"),
        ("Valid", "val"),
        ("VALIDATION", "val"),
        ("test", "test"),
        ("Testing", "test"),
    ] {
        let folder = root.join(name);
        wav(&folder.join("call/a.wav"))?;
        let table = root.join(format!("{name}.CSV"));
        fs::write(&table, format!("path,label\n{name}/call/a.wav,call\n"))?;
        for path in [&folder, &table] {
            let report = inspect(path, false, 1)?;
            assert_eq!(report.splits[split_name].recordings, 1);
            let data = Dataset::for_validation(path, ModelTask::Tag)?;
            assert!(data.train.is_empty());
            assert_eq!(data.task, ModelTask::Tag);
            assert!(Dataset::load(path).is_err());
            assert!(split(path, &out, SplitOptions::default()).is_err());
            assert!(convert(path, ModelTask::Embeddings, &out, 0., false).is_err());
            #[cfg(feature = "training")]
            for pretrain in [false, true] {
                assert!(Dataset::for_training(path, pretrain).is_err());
            }
        }
    }
    assert!(!out.exists());
    Ok(())
}

#[cfg(unix)]
#[test]
fn held_out_split_names_survive_symlinks_in_both_directions() -> Result<()> {
    use std::os::unix::fs::symlink;
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("test/call/a.wav"))?;
    for (name, alias, split) in [
        ("events.csv", "val.csv", "val"),
        ("test.csv", "train.csv", "test"),
    ] {
        fs::write(root.join(name), "path,labels\ntest/call/a.wav,call\n")?;
        let link = root.join(alias);
        symlink(root.join(name), &link)?;
        assert_eq!(inspect(&link, false, 1)?.splits[split].recordings, 1);
        assert!(Dataset::load(&link).is_err());
        #[cfg(feature = "training")]
        {
            let output = Command::new(env!("CARGO_BIN_EXE_waylon"))
                .args(["train", "--architecture", "tiny-cnn", "--dry-run", "--data"])
                .arg(&link)
                .output()?;
            assert!(!output.status.success());
            assert!(String::from_utf8_lossy(&output.stderr).contains("held-out"));
        }
    }
    let nested = root.join("nested");
    fs::create_dir(&nested)?;
    symlink(root.join("test"), nested.join("train"))?;
    assert!(Dataset::load(&nested).is_err());
    assert!(Dataset::load(nested.join("train")).is_err());
    Ok(())
}

#[test]
fn roots_with_only_held_out_splits_keep_their_classes() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("val/low/a.wav"))?;
    wav(&root.join("test/high/b.wav"))?;
    fs::create_dir_all(root.join("runs/empty"))?;
    let data = Dataset::for_validation(root, ModelTask::Classify)?;
    assert!(data.train.is_empty());
    assert_eq!(data.class_names, ["high", "low"]);
    assert_eq!(data.val[0].labels, [1]);
    assert_eq!(data.test[0].labels, [0]);
    let report = inspect(root, false, 1)?;
    assert_eq!(report.splits.len(), 2);
    assert_eq!(report.splits["val"].recordings, 1);
    assert_eq!(report.splits["test"].recordings, 1);
    assert!(Dataset::load(root).is_err());
    assert!(split(root, root.join("resplit"), SplitOptions::default()).is_err());

    wav(&root.join("contest/new.wav"))?;
    for err in [
        Dataset::load(root).unwrap_err(),
        inspect(root, false, 1).unwrap_err(),
        Dataset::for_validation(root, ModelTask::Classify).unwrap_err(),
    ] {
        let message = err.to_string();
        assert!(
            message.contains("train/") && message.contains("data.yaml"),
            "{message}"
        );
    }
    // Explicit training data removes ambiguity. Split aliases stay held out.
    fs::rename(root.join("val"), root.join("validation"))?;
    wav(&root.join("train/high/c.wav"))?;
    wav(&root.join("train/low/d.wav"))?;
    let data = Dataset::load(root)?;
    assert_eq!(
        (data.train.len(), data.val.len(), data.test.len()),
        (2, 1, 1)
    );
    Ok(())
}

#[test]
fn dataset_loaders_never_quote_split_rows_as_yaml_errors() -> Result<()> {
    let tmp = tempdir()?;
    for (ext, sep) in [("csv", ","), ("tsv", "\t")] {
        let table = tmp.path().join(format!("train.{ext}"));
        fs::write(
            &table,
            format!("path{sep}label{sep}confidence\nprivate_recording.wav{sep}click{sep}2\n"),
        )?;
        for error in [
            Dataset::load(&table).unwrap_err(),
            Dataset::for_validation(&table, ModelTask::Classify).unwrap_err(),
            #[cfg(feature = "training")]
            Dataset::for_training(&table, false).unwrap_err(),
        ] {
            let message = format!("{error:#}");
            assert!(
                message.contains("data.yaml") || message.contains("confidence must be"),
                "{message}"
            );
            assert!(!message.contains("private_recording.wav"), "{message}");
            assert!(!message.contains("invalid dataset YAML"), "{message}");
        }
    }
    Ok(())
}

#[test]
fn invalid_annotations_have_actionable_context() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("a.wav"))?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: rows.csv\nnames: [pulse]\n",
    )?;
    for row in [
        "a.wav,pulse,0,0,10,20",
        "a.wav,pulse,0,1,30,20",
        "a.wav,pulse,-1,1,10,20",
        "a.wav,pulse,0,inf,10,20",
        "a.wav,pulse,0,1,NaN,20",
        "a.wav,pulse,0,1,10,",
        "a.wav,,0,1,10,20",
        "a.wav,pulse,0,1,10,20\na.wav,,,,,",
        "a.wav,pulse,0,1,10,20,unexpected",
    ] {
        fs::write(
            root.join("rows.csv"),
            format!("path,label,start_time,end_time,low_freq,high_freq\n{row}\n"),
        )?;
        let err = format!("{:#}", Dataset::load(root).unwrap_err());
        assert!(err.contains("rows.csv"), "{row} failed without path: {err}");
    }
    for yaml in [
        "names: {1: pulse}",
        "names: {0: other, 0: pulse}",
        "names: {0: other, '0': pulse}",
        "names: [pulse, pulse]",
        "names: [pulse]\nnc: 2",
        "names: [other]",
        "task: unsupported",
        "audio: {sample_rate: 0}",
        "audio: {unknown_key: 10}",
    ] {
        fs::write(root.join("data.yaml"), format!("train: rows.csv\n{yaml}\n"))?;
        fs::write(root.join("rows.csv"), "path,label\na.wav,pulse\n")?;
        assert!(Dataset::load(root).is_err(), "accepted {yaml}");
    }
    Ok(())
}

#[test]
fn streaming_validation_uses_original_duration_and_nyquist() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    let wav = root.join("source.wav");
    Audio::new(vec![0.0; 8001], 8000)?.write_wav(&wav)?;
    fs::write(root.join("data.yaml"), "task: detect\ntrain: train.csv\n")?;
    fs::write(
        root.join("train.csv"),
        "path,label,start,end,low_hz,high_hz\nsource.wav,pulse,0,1.000125,0,4000\n",
    )?;
    let mut record = Dataset::load(root)?.train.remove(0);
    let config = AudioConfig::default();
    let info = AudioSource::from(&wav).visit_samples(config.sample_rate, |_| Ok(()))?;
    record.validate_info(info, &config)?;
    record.events[0].high_freq = 4001.0;
    assert!(record.validate_info(info, &config).is_err());
    record.events[0].high_freq = 4000.0;
    record.events[0].end_time = 1.00013;
    let info = AudioSource::from(&wav).visit_samples(11025, |_| Ok(()))?;
    assert!(record.validate_info(info, &config).is_err());
    Ok(())
}

#[test]
fn verification_reports_decode_duration_nyquist_and_model_band_errors() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    for name in ["a.wav", "b.wav", "c.wav"] {
        wav(&root.join(name))?;
    }
    fs::write(root.join("d.wav"), b"broken")?;
    fs::write(
        root.join("train.csv"),
        "path,label,start,end,low_hz,high_hz\na.wav,p,0,1.1,10,20\nb.wav,p,0,1,10,8100\nc.wav,p,0,1,10,5000\nd.wav,,,,,\n",
    )?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: train.csv\naudio: {f_max: 4000}\n",
    )?;
    assert_eq!(inspect(root, false, 1)?.invalid_audio, 0);
    let report = inspect(root, true, 3)?;
    assert_eq!(report.invalid_audio, 4);
    for (issue, expected) in report
        .issues
        .iter()
        .zip(["duration", "Nyquist", "band", "d.wav"])
    {
        assert!(issue.message.contains(expected), "{issue:?}");
    }
    assert_eq!(report.text(), inspect(root, true, 1)?.text());
    Ok(())
}

#[test]
fn every_demo_is_small_complete_and_reproducible() -> Result<()> {
    let tmp = tempdir()?;
    for task in [
        ModelTask::Classify,
        ModelTask::Tag,
        ModelTask::Detect,
        ModelTask::Embeddings,
    ] {
        let out = tmp.path().join(task.as_str());
        let manifest = demo(&out, task)?;
        assert!(demo(&out, task).is_err());
        let dataset = Dataset::load(&manifest)?;
        assert_eq!(dataset.task, task);
        assert_eq!((dataset.train.len(), dataset.val.len()), (24, 8));
        let config = dataset.audio.unwrap();
        assert_eq!((config.n_bins, config.frames()), (32, 32));
        assert!(inspect(&manifest, true, 2)?.issues.is_empty());
        if matches!(task, ModelTask::Tag | ModelTask::Detect) {
            assert_eq!(dataset.val[2].labels, [0, 1]);
            assert!(dataset.val[3].labels.is_empty());
        }
    }
    let second = tmp.path().join("second");
    demo(&second, ModelTask::Classify)?;
    let first = tmp.path().join("classify");
    assert_eq!(
        fs::read(first.join("train/low/000.wav"))?,
        fs::read(second.join("train/low/000.wav"))?
    );
    assert_ne!(
        fs::read(first.join("train/low/000.wav"))?,
        fs::read(first.join("val/low/000.wav"))?
    );
    Ok(())
}

#[test]
fn conversion_preserves_membership_and_bounds_and_handles_unsafe_class_names() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    wav(&root.join("a.wav"))?;
    wav(&root.join("b.wav"))?;
    wav(&root.join("val.wav"))?;
    fs::write(
        root.join("train.csv"),
        "path,label,start,end,low_hz,high_hz\na.wav,../x,0.125,0.25,10,20\na.wav,../x,0.75,1,10,20\nb.wav,,,,,\n",
    )?;
    fs::write(
        root.join("val.csv"),
        "path,label,start,end,low_hz,high_hz\nval.wav,../x,0,1,10,20\n",
    )?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: train.csv\nval: val.csv\n",
    )?;
    let dest = root.join("crops");
    let preview = convert(root, ModelTask::Classify, &dest, 0.125, true)?;
    assert_eq!(preview.output_recordings, 3);
    assert_eq!(preview.skipped_backgrounds, 1);
    assert!(!dest.exists());
    let report = convert(root, ModelTask::Classify, &dest, 0.125, false)?;
    let crops = Dataset::load(report.manifest)?;
    assert_eq!(crops.class_names, ["../x"]);
    assert_eq!((crops.train.len(), crops.val.len()), (2, 1));
    assert_eq!(Audio::from_file(&crops.train[0].path)?.samples.len(), 6000);
    assert_eq!(Audio::from_file(&crops.train[1].path)?.samples.len(), 6000);
    assert_eq!(Audio::from_file(&crops.val[0].path)?.samples.len(), 16000);
    assert!(!root.join("x").exists());
    assert!(convert(root, ModelTask::Classify, &dest, 0.0, false).is_err());
    for to in [ModelTask::Tag, ModelTask::Embeddings] {
        let report = convert(root, to, root.join(to.as_str()), 0.0, false)?;
        let converted = Dataset::load(report.manifest)?;
        assert_eq!(
            converted.train[0].labels.len(),
            usize::from(to == ModelTask::Tag)
        );
        assert!(converted.train[1].labels.is_empty());
        assert_eq!(
            fs::read(&converted.val[0].path)?,
            fs::read(root.join("val.wav"))?
        );
    }
    Ok(())
}

#[test]
fn single_tag_csv_keeps_its_task_after_every_transform() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    let source = root.join("source");
    for label in ["call", "sweep"] {
        for i in 0..2 {
            wav(&source.join(label).join(format!("{i}.wav")))?;
        }
    }
    let tags = root.join("tags");
    let splits = root.join("splits");
    let mono = root.join("mono");
    convert(source, ModelTask::Tag, &tags, 0., false)?;
    split(&tags, &splits, SplitOptions::default())?;
    resample(&tags, &mono, 8000, false)?;
    for output in [tags, splits, mono] {
        let csv = output.join("train.csv");
        let table = Dataset::load(&csv)?;
        assert_eq!(table.task, ModelTask::Tag);
        assert_eq!(table.train, Dataset::load(output)?.train);
        #[cfg(feature = "training")]
        assert_eq!(Dataset::for_training(&csv, false)?.task, ModelTask::Tag);
    }
    Ok(())
}

#[test]
fn whole_recording_tags_reject_invalid_event_bounds_before_dropping_them() -> Result<()> {
    let tmp = tempdir()?;
    let input = tmp.path().join("events.csv");
    let output = tmp.path().join("tags");
    wav(&tmp.path().join("a.wav"))?;
    for (columns, bounds, reason) in [
        ("start,end", "1,2", "duration"),
        ("start,end,low_hz,high_hz", "1,2,100,200", "duration"),
        ("start,end,low_hz,high_hz", "0,1,100,8100", "Nyquist"),
    ] {
        fs::write(
            &input,
            format!("path,label,{columns}\na.wav,call,{bounds}\n"),
        )?;
        for dry_run in [true, false] {
            let error = convert(&input, ModelTask::Tag, &output, 0., dry_run).unwrap_err();
            assert!(format!("{error:#}").contains(reason), "{error:#}");
            assert!(!output.exists());
        }
    }
    Ok(())
}

#[test]
fn failed_transform_never_publishes_partial_data_or_writes_under_scanned_sources() -> Result<()> {
    let tmp = tempdir()?;
    let source = tmp.path().join("source");
    let manifest = demo(&source, ModelTask::Classify)?;
    let nested = source.join("train/generated");
    assert!(convert(manifest, ModelTask::Tag, &nested, 0.0, false).is_err());
    assert!(!nested.exists());
    let events = tmp.path().join("events");
    let manifest = demo(&events, ModelTask::Detect)?;
    fs::write(events.join("val/002.wav"), "corrupt")?;
    let dest = tmp.path().join("crops");
    assert!(convert(manifest, ModelTask::Classify, &dest, 0.0, false).is_err());
    assert!(!dest.exists());
    assert_eq!(fs::read_dir(tmp.path())?.count(), 2);
    Ok(())
}

#[test]
fn new_outputs_cannot_create_an_inferred_split() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path().join("sounds");
    wav(&root.join("train/a.wav"))?;
    wav(&root.join("train/b.wav"))?;
    let before = Dataset::load(&root)?;
    let options = SplitOptions {
        copy: true,
        ..Default::default()
    };
    for name in ["val", "Valid", "VALIDATION", "test", "Testing"] {
        let out = root.join(name);
        assert!(split(&root, &out, options).is_err());
        assert!(resample(&root, out.join("nested"), 8000, true).is_err());
        assert!(!out.exists());
    }
    split(&root, root.join("outputs/val"), options)?;
    assert_eq!(Dataset::load(&root)?, before);

    fs::write(root.join("data.yaml"), "task: embeddings\ntrain: train\n")?;
    split(&root, root.join("val"), options)?;
    assert_eq!(Dataset::load(&root)?, before);
    Ok(())
}

#[test]
fn split_from_unsorted_class_directories_is_reproducible_and_stratified() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path().join("sounds");
    for class in ["click", "long sweep"] {
        for i in 0..10 {
            wav(&root.join(class).join(format!("{i}.wav")))?;
        }
    }
    let options = SplitOptions {
        val: 0.2,
        test: 0.1,
        seed: 42,
        ..Default::default()
    };
    let output = tmp.path().join("splits");
    let preview = split(
        &root,
        &output,
        SplitOptions {
            dry_run: true,
            ..options
        },
    )?;
    assert!(!output.exists());
    assert_eq!((preview.train, preview.val, preview.test), (14, 4, 2));
    split(&root, &output, options)?;
    let dataset = Dataset::load(&output)?;
    assert_eq!(dataset.class_names, ["click", "long sweep"]);
    for (_, records) in dataset.splits() {
        assert_eq!(
            records.iter().filter(|r| r.labels == [0]).count(),
            records.len() / 2
        );
        assert!(
            records
                .iter()
                .all(|r| r.path.starts_with(root.canonicalize().unwrap()))
        );
    }
    assert!(!output.join("train").exists());
    let other = tmp.path().join("second");
    split(&root, &other, options)?;
    for file in ["train.csv", "val.csv", "test.csv"] {
        assert_eq!(fs::read(output.join(file))?, fs::read(other.join(file))?);
        let rows = fs::read_to_string(output.join(file))?;
        assert!(
            rows.lines()
                .skip(1)
                .all(|row| row.starts_with("../sounds/"))
        );
    }
    let changed = tmp.path().join("different");
    split(
        &root,
        &changed,
        SplitOptions {
            seed: 24,
            ..options
        },
    )?;
    assert_ne!(dataset.train, Dataset::load(changed)?.train);
    assert!(split(&root, &output, options).is_err());
    assert!(split(&root, root.join("nested"), options).is_err());
    Ok(())
}

#[test]
fn split_keeps_groups_intact_and_reuses_all_annotations() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path().join("raw");
    let mut csv = String::from("path,group,label,start,end,low_hz,high_hz\n");
    for group in 0..6 {
        for index in 0..2 {
            let file = format!("{group}-{index}.wav");
            wav(&root.join(&file))?;
            if index == 0 {
                csv.push_str(&format!(
                    "{file},s{group},a,0,0.2,400,700\n{file},s{group},b,0.1,0.3,800,900\n"
                ));
            } else {
                csv.push_str(&format!("{file},s{group},,,,,\n"));
            }
        }
    }
    fs::write(root.join("all.csv"), csv)?;
    fs::write(root.join("data.yaml"), "task: detect\ntrain: all.csv\n")?;
    let source = Dataset::load(&root)?;
    let out = tmp.path().join("partitions");
    split(
        &root,
        &out,
        SplitOptions {
            val: 0.2,
            test: 0.2,
            ..Default::default()
        },
    )?;
    let partitioned = Dataset::load(&out)?;
    for (_, records) in partitioned.splits() {
        assert!(!records.is_empty());
        for record in records {
            let original = source.train.iter().find(|r| r.path == record.path).unwrap();
            assert_eq!(record, original);
            let group = record
                .path
                .file_stem()
                .unwrap()
                .to_str()
                .unwrap()
                .split('-')
                .next()
                .unwrap();
            for i in 0..2 {
                assert!(
                    records
                        .iter()
                        .any(|r| r.path.ends_with(format!("{group}-{i}.wav")))
                );
            }
        }
    }
    let report = inspect(&out, true, 2)?;
    assert_eq!(report.totals.recordings, 12);
    assert_eq!(report.totals.labels, 12);
    assert_eq!(report.totals.background_recordings, 6);
    assert!(report.issues.is_empty());

    // Group information survives a second transform as well.
    let tags = tmp.path().join("tags");
    convert(&out, ModelTask::Tag, &tags, 0.0, false)?;
    for name in ["train", "val", "test"] {
        let csv = fs::read_to_string(tags.join(format!("{name}.csv")))?;
        assert!(csv.lines().skip(1).all(|row| row.contains(",s")));
    }
    Ok(())
}

#[test]
fn split_releases_redundant_groups_after_ensuring_training_coverage() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path().join("source");
    for file in ["0.wav", "1.wav", "2.wav"] {
        wav(&root.join(file))?;
    }
    fs::write(root.join("data.yaml"), "task: tag\ntrain: all.csv\n")?;
    fs::write(
        root.join("all.csv"),
        "path,labels,group\n0.wav,a|b,session1\n1.wav,a|c,session2\n2.wav,b|d,session3\n",
    )?;
    for seed in 0..6 {
        let out = tmp.path().join(format!("splits-{seed}"));
        let options = SplitOptions {
            val: 0.33,
            seed,
            ..Default::default()
        };
        split(&root, &out, options)?;
        let data = Dataset::load(out)?;
        assert_eq!(data.train.len(), 2);
        assert_eq!(data.val.len(), 1);
        assert_eq!(data.val[0].labels, [0, 1]);
        assert_eq!(data.train[0].labels, [0, 2]);
        assert_eq!(data.train[1].labels, [1, 3]);
    }
    Ok(())
}

#[test]
fn split_can_replace_multiple_reservations_to_free_two_groups() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    let table = root.join("all.csv");
    for i in 0..4 {
        wav(&root.join(format!("{i}.wav")))?;
    }
    fs::write(
        &table,
        "path,labels,group\n0.wav,a|b|c|d|e,s0\n1.wav,a|b|c|f,s1\n2.wav,a|b|c|g,s2\n3.wav,d|e|f,s3\n",
    )?;
    let options = SplitOptions {
        val: 0.25,
        test: 0.25,
        ..Default::default()
    };
    for seed in 0..4 {
        let out = root.join(format!("split-{seed}"));
        split(&table, &out, SplitOptions { seed, ..options })?;
        let data = Dataset::load(out)?;
        assert_eq!(
            (data.train.len(), data.val.len(), data.test.len()),
            (2, 1, 1)
        );
        assert_eq!(data.train[0].labels, [0, 1, 2, 6]);
        assert_eq!(data.train[1].labels, [3, 4, 5]);
    }

    // Each group is removable alone, but no pair preserves every class.
    fs::write(&table, "path,labels\n0.wav,a|b\n1.wav,a|c\n2.wav,b|c\n")?;
    assert!(split(&table, root.join("impossible"), options).is_err());
    Ok(())
}

#[test]
fn existing_held_out_files_stay_held_out_and_copy_mode_is_self_contained() -> Result<()> {
    let tmp = tempdir()?;
    let source = tmp.path().join("source");
    let manifest = demo(&source, ModelTask::Tag)?;
    let before = Dataset::load(&manifest)?;
    let out = tmp.path().join("new");
    split(&manifest, &out, SplitOptions::default())?;
    let after = Dataset::load(&out)?;
    assert!(before.val.iter().all(|r| after.val.contains(r)));
    assert_eq!(
        after.train.len() + after.val.len(),
        before.train.len() + before.val.len()
    );

    let copied = tmp.path().join("standalone");
    split(
        &manifest,
        &copied,
        SplitOptions {
            copy: true,
            ..Default::default()
        },
    )?;
    let checkpoint = Dataset::load(&copied)?;
    assert_eq!(checkpoint.train.len(), after.train.len());
    let copy_root = copied.canonicalize()?;
    for (_, records) in checkpoint.splits() {
        assert!(records.iter().all(|r| r.path.starts_with(&copy_root)));
    }
    for line in fs::read_to_string(copied.join("sources.jsonl"))?.lines() {
        let row: serde_json::Value = serde_json::from_str(line)?;
        let original = Path::new(row["source"].as_str().unwrap());
        assert!(original.is_relative());
        assert_eq!(
            fs::read(source.join(original))?,
            fs::read(copied.join(row["file"].as_str().unwrap()))?
        );
    }
    let check = Command::new(env!("CARGO_BIN_EXE_waylon"))
        .args(["data", "--path"])
        .arg(&copied)
        .args(["--verify-audio", "--workers", "2", "--check", "--json"])
        .output()?;
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&check.stdout)?;
    assert_eq!(report["recordings"], 32);
    assert_eq!(report["verified_audio"], true);
    Ok(())
}

#[test]
fn split_rejects_impossible_fractions_and_ambiguous_groups_before_writing() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path().join("source");
    wav(&root.join("a.wav"))?;
    wav(&root.join("b.wav"))?;
    fs::write(root.join("data.yaml"), "task: tag\ntrain: train.csv\n")?;
    fs::write(
        root.join("train.csv"),
        "path,label,group\na.wav,alarm,x\na.wav,pulse,y\n",
    )?;
    assert!(Dataset::load(&root).is_err());
    fs::write(
        root.join("train.csv"),
        "path,label,group\na.wav,alarm,x\nb.wav,pulse,y\n",
    )?;
    let output = tmp.path().join("output");
    assert!(split(&root, &output, SplitOptions::default()).is_err());
    fs::write(
        root.join("train.csv"),
        "path,label,group\na.wav,alarm,x\nb.wav,alarm,y\n",
    )?;
    for val in [-1.0, 0.0, 1.0, f64::NAN] {
        assert!(
            split(
                &root,
                &output,
                SplitOptions {
                    val,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    assert!(!output.exists());
    fs::write(
        root.join("train.csv"),
        "path,label,group\na.wav,,x\nb.wav,,y\n",
    )?;
    fs::write(
        root.join("data.yaml"),
        "task: tag\ntrain: train.csv\nnames: [alarm]\n",
    )?;
    let report = split(&root, &output, SplitOptions::default())?;
    assert_eq!((report.train, report.val), (1, 1));
    Ok(())
}
