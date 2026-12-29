mod common;

use common::Project;
use serde_json::Value;
use std::fs;
use waylon::{
    Audio, AudioConfig, ModelId, ModelTask, Result,
    dataset::{ConvertOptions, Dataset, convert_with_options, inspect},
};

const HEADER: &str = "path,group,label,start,end,low_hz,high_hz\n";

fn detector(dry_run: bool) -> ConvertOptions {
    ConvertOptions {
        architecture: Some(ModelId::Yolo11n),
        dry_run,
        ..Default::default()
    }
}

#[test]
fn clips_only_frequency_edges_and_reuses_all_original_recordings() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    for file in ["a.wav", "b.wav", "c.wav", "d.wav"] {
        Audio::new(vec![0.; 12_000], 48_000)?.write_wav(root.join(file))?;
    }
    let rows = format!(
        "{HEADER}a.wav,south,call,0,0.12,12,100\n\
        a.wav,south,call,0.01,0.22,14900,17000\n\
        b.wav,north,,,,,\n"
    );
    fs::write(root.join("train.csv"), &rows)?;
    fs::write(
        root.join("val.csv"),
        format!("{HEADER}c.wav,west,sweep,0,0.2,50,15000\n"),
    )?;
    fs::write(
        root.join("test.csv"),
        format!("{HEADER}d.wav,east,call,0,0.25,0,23000\n"),
    )?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: train.csv\nval: val.csv\ntest: test.csv\nnames: [sweep, call]\n",
    )?;
    let original = Dataset::load(root)?;
    let output = root.join("fitted");
    let report = convert_with_options(root, ModelTask::Detect, &output, detector(false))?;
    assert_eq!(report.input_recordings, 4);
    assert_eq!(report.output_recordings, 4);
    assert_eq!(report.output_labels, 4);
    assert_eq!(report.clipped_events, 3);
    assert_eq!(report.skipped_backgrounds, 0);
    assert_eq!(fs::read_to_string(root.join("train.csv"))?, rows);
    assert_eq!(Dataset::load(root)?, original);

    let mut expected = original;
    expected.audio = Some(AudioConfig::yolo11());
    expected.train[0].events[0].low_freq = 50.;
    expected.train[0].events[1].high_freq = 15_000.;
    expected.test[0].events[0].low_freq = 50.;
    expected.test[0].events[0].high_freq = 15_000.;
    assert_eq!(Dataset::load(&report.manifest)?, expected);
    assert!(inspect(&output, true, 1)?.issues.is_empty());
    assert!(!output.join("train").exists());
    let csv = fs::read_to_string(output.join("train.csv"))?;
    assert!(csv.contains("../a.wav,south,call,"));
    assert!(csv.contains("../b.wav,north,,,,,"));
    let preview = convert_with_options(
        &output,
        ModelTask::Detect,
        root.join("next"),
        detector(true),
    )?;
    assert_eq!(preview.clipped_events, 0);
    Ok(())
}

#[test]
fn band_clipping_counts_only_distinct_output_boxes() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let file = root.join("train.csv");
    let out = root.join("fitted");
    Audio::new(vec![0.; 16_000], 16_000)?.write_wav(root.join("a.wav"))?;
    fs::write(
        &file,
        format!(
            "{HEADER}a.wav,site,call,0,1,0,500\na.wav,site,call,0,1,10,750\na.wav,site,call,0,1,30,500\n"
        ),
    )?;
    for dry_run in [true, false] {
        let report = convert_with_options(&file, ModelTask::Detect, &out, detector(dry_run))?;
        assert_eq!(report.clipped_events, 3);
        assert_eq!(report.output_labels, 2);
    }
    assert_eq!(
        fs::read_to_string(out.join("train.csv"))?.lines().count(),
        3
    );
    assert_eq!(inspect(&out, true, 1)?.totals.labels, 2);
    Ok(())
}

#[test]
fn rejects_disjoint_boxes_and_never_repairs_invalid_sources() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let out = root.join("fitted");
    let file = root.join("clip.wav");
    Audio::new(vec![0.; 16_000], 32_000)?.write_wav(&file)?;
    fs::write(root.join("data.yaml"), "task: detect\ntrain: train.csv\n")?;
    for (bounds, reason) in [
        ("0,0.2,10,50", "wholly outside"),
        ("0,0.2,15000,16000", "wholly outside"),
        ("0,0.2,14000,16001", "Nyquist"),
        ("0,0.51,10,500", "duration"),
        ("0,0.2,-1,500", "coordinates"),
        ("0,0.2,10,500", "reading"),
    ] {
        fs::write(
            root.join("train.csv"),
            format!("{HEADER}clip.wav,site,call,{bounds}\n"),
        )?;
        if reason == "reading" {
            fs::write(&file, "broken")?;
        }
        for dry_run in [true, false] {
            let err =
                convert_with_options(root, ModelTask::Detect, &out, detector(dry_run)).unwrap_err();
            assert!(format!("{err:#}").contains(reason), "{err:#}");
            assert!(!out.exists());
        }
    }
    Ok(())
}

#[test]
fn cli_requires_a_detector_and_previews_the_same_conversion() -> Result<()> {
    let p = Project::demo("detect");
    let base = [
        "data",
        "convert",
        "--path",
        "demo",
        "--out-dir",
        "fitted",
        "--to",
    ];
    for flags in [
        &["detect"][..],
        &["detect", "--architecture", "ast-base"],
        &["tag", "--architecture", "yolo11n"],
        &["detect", "--architecture", "yolo11n", "--window-size", "1"],
    ] {
        assert!(!p.invoke(&[&base[..], flags].concat()).status.success());
        assert!(!p.path().join("fitted").exists());
    }
    let args = [
        &base[..],
        &["detect", "--architecture", "yolo11n", "--json"],
    ]
    .concat();
    let mut preview: Value = serde_json::from_str(&p.run(&[&args[..], &["--dry-run"]].concat()))?;
    assert!(!p.path().join("fitted").exists());
    assert_eq!(preview["dry_run"], true);
    preview["dry_run"] = false.into();
    let actual: Value = serde_json::from_str(&p.run(&args))?;
    assert_eq!(preview, actual);
    assert_eq!(actual["clipped_events"], 0);
    assert!(!p.invoke(&args).status.success());
    Ok(())
}
