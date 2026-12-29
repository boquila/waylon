mod common;

use burn_store::{ModuleSnapshot, SafetensorsStore};
use common::Project;
use serde::Deserialize;
use std::{fs, path::PathBuf};
use waylon::{
    Audio, Device, Model, ModelId, ModelSpec, ModelTask, Result, WindowOptions, WindowScores,
    pack_weights_to,
};

const CLIP: &str = "demo/val/low/000.wav";

fn fixture(task: ModelTask) -> Result<(Project, Model)> {
    let project = Project::demo("classify");
    let root = project.path();
    let weights = root.join("weights.safetensors");
    let spec_file = root.join("spec.json");
    let model_file = root.join("model.bpk");
    let names = vec!["Z".into(), "Call, \"α\"".into(), "A".into()];
    let mut spec = ModelSpec::new(ModelId::TinyCnn, task, names);
    spec.audio.window_size = 0.32;
    spec.audio.stride = 0.32;
    spec.audio.n_bins = 32;
    spec.init(&Device::flex())?
        .save_into(&mut SafetensorsStore::from_file(&weights))?;
    fs::write(&spec_file, serde_json::to_vec(&spec)?)?;
    pack_weights_to(ModelId::TinyCnn, weights, spec_file, &model_file)?;
    Ok((project, Model::new(model_file)?))
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Scores {
    class_names: Vec<String>,
    windows: Vec<WindowScores>,
}

#[derive(Deserialize)]
struct Row {
    source: PathBuf,
    prediction: Scores,
}

#[test]
fn closed_stdout_ends_streams_but_preserves_files_and_errors() -> Result<()> {
    let (p, _) = fixture(ModelTask::Classify)?;
    for args in [
        &["models", "--json"][..],
        &["info", "--model", "model.bpk", "--classes"],
        &["data", "inspect", "--path", "demo"],
        &[
            "search",
            "--model",
            "model.bpk",
            "--query",
            CLIP,
            "--source",
            CLIP,
            "--json",
        ],
    ] {
        let output = p.closed_stdout(args)?;
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stderr.is_empty());
    }

    // The second file should only be needed when writing output files.
    let root = p.path();
    fs::create_dir(root.join("audio"))?;
    fs::copy(root.join(CLIP), root.join("audio/a.wav"))?;
    fs::write(root.join("audio/b.wav"), b"broken")?;
    let predict = ["predict", "--model", "model.bpk", "--source", "audio"];
    for flags in [&[][..], &["--json"], &["--scores"], &["--embeddings"]] {
        let output = p.closed_stdout(&[&predict[..], flags].concat())?;
        assert!(
            output.status.success(),
            "{flags:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stderr.is_empty());
    }
    let csv = [&predict[..], &["--csv", "rows.csv"]].concat();
    assert!(!p.closed_stdout(&csv)?.status.success());
    assert!(!root.join("rows.csv").exists());
    fs::copy(root.join(CLIP), root.join("audio/b.wav"))?;
    assert!(p.closed_stdout(&csv)?.status.success());
    let rows = fs::read_to_string(root.join("rows.csv"))?;
    assert!(rows.contains("a.wav") && rows.contains("b.wav"));
    let scores = [&predict[..], &["--scores", "--json", "-o", "out"]].concat();
    assert!(p.closed_stdout(&scores)?.status.success());
    assert!(root.join("out/b.wav.json").exists());
    fs::write(root.join(CLIP), b"broken")?;
    let check = p.closed_stdout(&[
        "data",
        "inspect",
        "--path",
        "demo",
        "--verify-audio",
        "--check",
    ])?;
    assert!(!check.status.success());
    assert!(String::from_utf8_lossy(&check.stderr).contains("dataset check failed"));
    Ok(())
}

#[test]
fn combined_predictions_stream_to_one_report_in_source_order() -> Result<()> {
    let (p, _) = fixture(ModelTask::Tag)?;
    let dir = p.path().join("audio");
    fs::create_dir_all(dir.join("nested"))?;
    fs::copy(p.path().join(CLIP), dir.join("a, α.wav"))?;
    fs::write(dir.join("broken.wav"), "invalid")?;
    fs::copy(p.path().join(CLIP), dir.join("nested/z.wav"))?;
    let predict = ["predict", "--model", "model.bpk", "--source", "audio"];
    for (i, flags) in [&[][..], &["--scores"], &["--patch-embeddings"]]
        .into_iter()
        .enumerate()
    {
        let lines = format!("rows-{i}.jsonl");
        let array = format!("rows-{i}.json");
        let args = [&predict[..], flags].concat();
        let strict = [&args[..], &["-o", &lines, "--quiet"]].concat();
        assert!(!p.invoke(&strict).status.success());
        assert!(!p.path().join(&lines).exists());

        let saved = [
            &args[..],
            &["-o", &lines, "--json", "--skip-errors", "--batch", "3"],
        ]
        .concat();
        let stdout = p.run(&saved);
        assert_eq!(stdout, fs::read_to_string(p.path().join(&lines))?);
        let rows = stdout
            .lines()
            .map(serde_json::from_str::<serde_json::Value>)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 2);
        for (row, path) in rows.iter().zip(["audio/a, α.wav", "audio/nested/z.wav"]) {
            assert_eq!(
                PathBuf::from(row["source"].as_str().unwrap()),
                PathBuf::from(path)
            );
            assert!(!row["prediction"].is_null());
        }
        let joined = [&args[..], &["-o", &array, "--skip-errors", "--batch", "3"]].concat();
        assert!(p.closed_stdout(&joined)?.status.success());
        let results: Vec<serde_json::Value> =
            serde_json::from_slice(&fs::read(p.path().join(&array))?)?;
        assert_eq!(rows, results);
        assert!(!p.invoke(&saved).status.success());
        assert_eq!(stdout, fs::read_to_string(p.path().join(&lines))?);
    }
    let table = p.run(
        &[
            &predict[..],
            &[
                "-o",
                "calls.csv",
                "--quiet",
                "--skip-errors",
                "--confidence",
                "0",
            ],
        ]
        .concat(),
    );
    assert!(table.is_empty());
    assert!(fs::read_to_string(p.path().join("calls.csv"))?.contains("nested"));
    for flags in [
        &["-o", "report.jsonl", "--skip-existing"][..],
        &["-o", "events.csv", "--skip-existing"],
        &["-o", "results.csv", "--scores"],
        &["--plot", "out.svg"],
    ] {
        let args = [&predict[..], flags, &["--skip-errors"]].concat();
        assert!(!p.invoke(&args).status.success());
        assert!(!p.path().join(flags[1]).exists());
    }
    Ok(())
}

#[test]
fn bad_output_suffixes_fail_before_loading_a_model() -> Result<()> {
    let (p, _) = fixture(ModelTask::Tag)?;
    for (flag, path, hint) in [
        ("--plot", "chart.png", "SVG"),
        ("-o", "chart.JPG", "SVG"),
        ("-o", "output.WAV", "predictions"),
        ("--csv", "table.flac", ".csv"),
    ] {
        let result = p.invoke(&[
            "predict",
            "--model",
            "missing.bpk",
            "--source",
            CLIP,
            flag,
            path,
        ]);
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains(hint));
        assert!(!p.path().join(path).exists());
    }
    let flags = [
        "predict",
        "--model",
        "model.bpk",
        "--source",
        CLIP,
        "-o",
        "one.jsonl",
        "--quiet",
    ];
    assert!(p.run(&flags).is_empty());
    let json = fs::read_to_string(p.path().join("one.jsonl"))?;
    assert_eq!(json.lines().count(), 1);
    assert!(serde_json::from_str::<serde_json::Value>(&json)?.is_array());
    Ok(())
}

#[test]
fn all_scores_match_the_api_in_artifact_order_including_stitched_frames() -> Result<()> {
    for task in [ModelTask::Classify, ModelTask::Tag, ModelTask::Segment] {
        let (p, model) = fixture(task)?;
        let source = p.path().join("input.wav");
        let clip = Audio::from_file(p.path().join(CLIP))?;
        let mut samples = clip.samples.repeat(3);
        samples.truncate(samples.len() - 527);
        let duration = samples.len() as f32 / clip.sample_rate as f32;
        Audio::new(samples, clip.sample_rate)?.write_wav(&source)?;
        let args = [
            "predict",
            "--model",
            "model.bpk",
            "--source",
            "input.wav",
            "--scores",
            "--stride",
            "0.173",
            "--batch",
            "3",
        ];
        let text = p.run(&[&args[..], &["--json", "-o", "scores.json"]].concat());
        assert_eq!(text, fs::read_to_string(p.path().join("scores.json"))?);
        let output: Scores = serde_json::from_str(&text)?;
        let options = WindowOptions {
            batch: 3,
            stride: Some(0.173),
            ..Default::default()
        };
        assert_eq!(output.class_names, model.class_names());
        assert_eq!(output.windows, model.predict_scores(&source, options)?);
        assert!(output.windows.iter().all(|w| w.scores.len() == 3));
        assert_eq!(output.windows[0].start_time, 0.);
        assert!((output.windows.last().unwrap().end_time - duration).abs() < 1e-6);
        if task == ModelTask::Segment {
            assert!(
                output
                    .windows
                    .windows(2)
                    .all(|p| p[0].end_time == p[1].start_time)
            );
            let smooth: Scores =
                serde_json::from_str(&p.run(&[&args[..], &["--median-frames", "3"]].concat()))?;
            let mut reference = output.windows.clone();
            for (i, row) in reference.iter_mut().enumerate() {
                for (id, value) in row.scores.iter_mut().enumerate() {
                    let mut three = [
                        i.saturating_sub(1),
                        i,
                        (i + 1).min(output.windows.len() - 1),
                    ]
                    .map(|k| output.windows[k].scores[id]);
                    three.sort_by(f32::total_cmp);
                    *value = three[1];
                }
            }
            assert_eq!(reference, smooth.windows);
            for width in ["0", "4", "257"] {
                let result = p.invoke(&[&args[..], &["--median-frames", width]].concat());
                assert!(!result.status.success());
                assert!(String::from_utf8_lossy(&result.stderr).contains("must be odd"));
            }
        } else {
            assert!(output.windows[0].end_time > output.windows[1].start_time);
            let result = p.invoke(&[&args[..], &["--median-frames", "3"]].concat());
            assert!(!result.status.success());
            assert!(String::from_utf8_lossy(&result.stderr).contains("requires time segmentation"));
        }
        assert_eq!(text, p.run(&args));
        if task == ModelTask::Tag {
            let quiet = p.run(&[&args[..], &["--quiet", "-o", "quiet.json"]].concat());
            assert!(quiet.is_empty());
            assert_eq!(fs::read_to_string(p.path().join("quiet.json"))?, text);
        }
        assert!(
            model
                .visit_scores_batch_results([&source], options, |_, _, _, _| {
                    anyhow::bail!("stop")
                })
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn folders_skip_failures_and_resume_without_overwriting_scores() -> Result<()> {
    let (p, model) = fixture(ModelTask::Segment)?;
    let root = p.path();
    fs::create_dir_all(root.join("audio/nested"))?;
    let first = root.join("audio/a.wav");
    let last = root.join("audio/nested/z.wav");
    let clip = Audio::from_file(root.join(CLIP))?;
    Audio::new(clip.samples.repeat(5), clip.sample_rate)?.write_wav(&first)?;
    Audio::new(clip.samples.repeat(2), clip.sample_rate)?.write_wav(&last)?;
    fs::write(root.join("audio/broken.wav"), "invalid")?;
    let args = [
        "predict",
        "--model",
        "model.bpk",
        "--source",
        "audio",
        "--scores",
        "--batch",
        "3",
        "--json",
        "-o",
        "results",
    ];
    let strict = p.invoke(&args);
    assert!(!strict.status.success());
    assert!(strict.stdout.is_empty());
    assert!(!root.join("results/a.wav.json").exists());
    let recover = [&args[..], &["--skip-errors"]].concat();
    let output = p.run(&recover);
    let rows = output
        .lines()
        .map(serde_json::from_str::<Row>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(rows.len(), 2);
    let mut expected = [Vec::new(), Vec::new()];
    model.visit_scores_batch(
        [&first, &last],
        WindowOptions {
            batch: 3,
            ..Default::default()
        },
        |id, start_time, end_time, scores| {
            expected[id].push(WindowScores {
                start_time,
                end_time,
                scores: scores.to_vec(),
            });
            Ok(())
        },
    )?;
    for ((row, source), scores) in rows.iter().zip([first, last]).zip(expected) {
        assert_eq!(root.join(&row.source), source);
        assert_eq!(row.prediction.class_names, model.class_names());
        assert_eq!(row.prediction.windows, scores);
        let dest = root
            .join("results")
            .join(row.source.strip_prefix("audio")?)
            .with_extension("wav.json");
        assert_eq!(
            serde_json::from_slice::<Scores>(&fs::read(dest)?)?,
            row.prediction
        );
    }
    assert!(!root.join("results/broken.wav.json").exists());
    assert!(!p.invoke(&recover).status.success());
    fs::copy(root.join(CLIP), root.join("audio/new.wav"))?;
    let resumed = p.run(&[&recover[..], &["--skip-existing"]].concat());
    let row: Row = serde_json::from_str(&resumed)?;
    assert_eq!(row.source, PathBuf::from("audio/new.wav"));
    Ok(())
}

#[test]
fn scores_reject_filters_and_incompatible_outputs() -> Result<()> {
    let (p, _) = fixture(ModelTask::Tag)?;
    let args = [
        "predict",
        "--model",
        "model.bpk",
        "--source",
        CLIP,
        "--scores",
    ];
    for flags in [
        &["--class", "Z"][..],
        &["--classes", "names.txt"],
        &["--top-k", "1"],
        &["--confidence", "0"],
        &["--aggregate"],
        &["--embeddings"],
        &["--patch-embeddings"],
        &["--csv", "scores.csv"],
        &["--plot", "out.svg"],
        &["-o", "out.svg"],
        &["-o", "out.csv"],
    ] {
        let result = p.invoke(&[&args[..], flags].concat());
        assert!(!result.status.success(), "{flags:?}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("--scores"),
            "{flags:?}"
        );
    }
    let (p, _) = fixture(ModelTask::Detect)?;
    assert!(!p.invoke(&args).status.success());
    Ok(())
}
