mod common;

use common::Project;
use std::fs;
use waylon::{
    Audio, ModelTask, Result,
    dataset::{Dataset, demo, inspect, resample},
};

#[test]
fn mixed_rates_keep_the_frontend_events_groups_and_splits() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    for (name, rate) in [("a", 16_000), ("b", 12_000), ("c", 8_000), ("d", 16_000)] {
        let samples = (0..=rate / 10)
            .map(|i| (i as f32 * 0.1).cos() * 1.1)
            .collect();
        Audio::new(samples, rate)?.write_wav(root.join(format!("{name}.wav")))?;
    }
    let header = "path,group,label,start,end,low_hz,high_hz\n";
    fs::write(
        root.join("train.csv"),
        format!(
            "{header}a.wav,s1,high,0,0.1,3000,6000\na.wav,s1,low,0.01,0.03,200,600\nb.wav,s1,,,,,\n"
        ),
    )?;
    fs::write(
        root.join("val.csv"),
        format!("{header}c.wav,s2,low,0,0.05,10,20\n"),
    )?;
    fs::write(root.join("test.csv"), format!("{header}d.wav,s3,,,,,\n"))?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: train.csv\nval: val.csv\ntest: test.csv\nnames: [low, high]\naudio: {sample_rate: 16000}\n",
    )?;
    let source = Dataset::load(root)?;
    let out = root.join("new");
    let preview = resample(root, &out, 12_000, true)?;
    assert!(!out.exists());
    assert!(preview.issues.is_empty());
    assert_eq!(
        (preview.recordings, preview.downsampled, preview.upsampled),
        (4, 2, 1)
    );
    let report = resample(root, &out, 12_000, false)?;
    assert_eq!(report.source_rates, preview.source_rates);
    let result = Dataset::load(report.manifest)?;
    assert_eq!(result.task, source.task);
    assert_eq!(result.audio, source.audio);
    assert_eq!(result.class_names, source.class_names);
    for ((split, before), (_, after)) in source.splits().into_iter().zip(result.splits()) {
        assert_eq!(before.len(), after.len());
        for (original, copy) in before.iter().zip(after) {
            assert!(copy.path.starts_with(out.canonicalize()?.join(split)));
            assert_eq!(copy.events, original.events);
            assert_eq!(copy.labels, original.labels);
            let expected = Audio::from_file(&original.path)?.resample(12_000)?;
            assert_eq!(Audio::from_file(&copy.path)?, expected);
        }
    }
    assert_eq!(
        fs::read_to_string(out.join("train.csv"))?
            .matches(",s1,")
            .count(),
        3
    );
    assert_eq!(
        fs::read_to_string(out.join("sources.jsonl"))?
            .lines()
            .count(),
        4
    );
    assert!(inspect(&out, true, 1)?.issues.is_empty());
    assert!(resample(root, &out, 16_000, false).is_err());
    assert_eq!(Dataset::load(&out)?, result);
    Ok(())
}

#[test]
fn preview_reports_lost_bandwidth_and_rejects_unrepresentable_events() -> Result<()> {
    let p = Project::demo("detect");
    let mut args = vec![
        "data",
        "resample",
        "--data",
        "demo",
        "--sample-rate",
        "8000",
        "--out-dir",
        "result",
    ];
    let preview = p.invoke(&[&args[..], &["--dry-run", "--json"]].concat());
    assert!(!preview.status.success());
    let json: serde_json::Value = serde_json::from_slice(&preview.stdout)?;
    assert_eq!(json["downsampled"], 32);
    assert_eq!(json["nyquist_hz"], 4000.);
    assert!(json["issues"].as_array().unwrap().len() > 1);
    assert!(
        json["issues"][0]["message"]
            .as_str()
            .unwrap()
            .contains("Nyquist")
    );
    assert!(!p.path().join("result").exists());
    let blocked = p.invoke(&args);
    assert!(!blocked.status.success());
    assert!(String::from_utf8_lossy(&blocked.stderr).contains("Nyquist"));
    assert!(!p.path().join("result").exists());
    assert_eq!(fs::read_dir(p.path())?.count(), 1);
    args[5] = "12000";
    let text = p.run(&args);
    assert!(text.contains("above 6000 Hz"));
    let report = inspect(p.path().join("result"), true, 1)?;
    assert!(report.issues.is_empty());
    assert_eq!(report.sample_rates[&12_000], 32);
    Ok(())
}

#[test]
fn recording_labels_and_unlabeled_data_survive_without_writing_under_sources() -> Result<()> {
    for task in [ModelTask::Classify, ModelTask::Tag, ModelTask::Embeddings] {
        let temp = tempfile::tempdir()?;
        let data = temp.path().join("data");
        let manifest = demo(&data, task)?;
        let source = Dataset::load(&manifest)?;
        let out = temp.path().join("resampled");
        assert!(resample(&data, &out, 0, true).is_err());
        if task == ModelTask::Classify {
            assert!(resample(&data, data.join("train/new"), 16_000, false).is_err());
        }
        let result = Dataset::load(resample(&manifest, &out, 16_000, false)?.manifest)?;
        assert_eq!(result.task, task);
        assert_eq!(source.class_names, result.class_names);
        for ((_, before), (_, after)) in source.splits().into_iter().zip(result.splits()) {
            assert!(
                before
                    .iter()
                    .map(|r| &r.labels)
                    .eq(after.iter().map(|r| &r.labels))
            );
        }
        fs::write(&source.val[0].path, "corrupt")?;
        let failed = temp.path().join("partial");
        assert!(resample(&data, &failed, 16_000, false).is_err());
        assert!(!failed.exists());
    }
    Ok(())
}
