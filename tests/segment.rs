mod common;

#[cfg(feature = "training")]
use common::Project;
#[cfg(feature = "training")]
use std::fs;
use waylon::{Audio, ModelTask, Predictor, Result, WindowOptions};

fn predictor(task: ModelTask) -> Result<Predictor> {
    common::overlapping_predictor(task, &["a", "b"])
}

#[test]
fn typed_segments_match_stitched_predictions_and_original_audio() -> Result<()> {
    let model = predictor(ModelTask::Segment)?.with_classes(["b"])?;
    assert!(model.predict_segmentation_batch(&[])?.is_empty());
    // The third overlapping window shares a batch with a short recording.
    let clips = [
        Audio::new(vec![0.25; 4_003], 8_000)?,
        Audio::new(vec![-0.125; 185], 16_000)?,
    ];
    let batch = model.predict_segmentation_batch(&clips)?;
    let expected = model.inference_batch(
        &clips,
        WindowOptions {
            batch: clips.len(),
            ..Default::default()
        },
    )?;
    assert_eq!(batch.len(), clips.len());
    for ((events, prediction), clip) in batch.iter().zip(expected).zip(&clips) {
        assert_eq!(prediction.segments(), Some(events.as_slice()));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].class_name, "b");
        assert_eq!(events[0].start_time, 0.);
        assert_eq!(events[0].end_time, clip.duration() as f32);
        let single = model.predict_segmentation(clip)?;
        assert_eq!(model.inference(clip)?.segments(), Some(single.as_slice()));
        assert_eq!(single[0].interval(), events[0].interval());
        assert!((single[0].confidence - events[0].confidence).abs() < 1e-5);
    }

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("clip.wav");
    clips[0].write_wav(&path)?;
    let (audio, segments) = model.predict_segmentation_path(&path)?;
    assert_eq!(audio, clips[0]);
    assert_eq!(segments, model.predict_segmentation(&clips[0])?);
    Ok(())
}

#[test]
fn typed_segments_require_a_segmentation_model() -> Result<()> {
    let model = predictor(ModelTask::Classify)?;
    let clip = Audio::new(vec![0.; 185], 16_000)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("clip.wav");
    clip.write_wav(&path)?;
    for error in [
        model.predict_segmentation(&clip).unwrap_err(),
        model.predict_segmentation_batch(&[clip]).unwrap_err(),
        model.predict_segmentation_path(&path).unwrap_err(),
    ] {
        assert!(error.to_string().contains("segmentation"), "{error}");
    }
    Ok(())
}

#[cfg(feature = "training")]
#[test]
fn overlapping_segments_resume_and_cache_with_source_time_labels() -> Result<()> {
    let p = Project::demo("segment");
    let train = |name, cache, epochs| {
        p.train(
            "tiny-cnn",
            "demo",
            &[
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
                "--hysteresis",
                "0.75",
                "--cache-mb",
                cache,
            ],
        )
    };
    train("full", "8", "2");
    train("resume", "0", "1");
    let last = "runs/resume/checkpoints/last";
    p.run(&["train", "--resume", last, "--epochs", "2", "--workers", "1"]);
    let saved = waylon::training::checkpoint_validation_options(p.path().join(last))?;
    assert_eq!(saved.median_frames, 3);
    assert_eq!(saved.hysteresis, 0.75);
    for (setting, invalid) in [("hysteresis", "1.1"), ("stride", "0.17")] {
        for value in ["0", invalid, "NaN"] {
            p.reject(
                &["val", "--checkpoint", last, &format!("--{setting}"), value],
                setting,
            );
        }
    }
    assert_eq!(
        fs::read(p.path().join("runs/full/results.csv"))?,
        fs::read(p.path().join("runs/resume/results.csv"))?,
    );
    let validate = |options: &[&str]| {
        let checkpoint = ["val", "--checkpoint", last, "--json"];
        let model = [
            "val",
            "--model",
            "runs/resume/exports/last.bpk",
            "--data",
            "demo",
            "--median-frames",
            "3",
            "--hysteresis",
            "0.75",
            "--batch",
            "7",
            "--json",
        ];
        let saved = p.run(&[&checkpoint[..], options].concat());
        assert_eq!(saved, p.run(&[&model[..], options].concat()));
        saved
    };
    let full = validate(&[]);
    assert_ne!(full, validate(&["--stride", "0.16"]));
    let mut expected: serde_json::Value = serde_json::from_str(&full)?;
    assert!(expected.as_object_mut().unwrap().remove("map").is_some());
    for class in expected["classes"].as_array_mut().unwrap() {
        class.as_object_mut().unwrap().remove("ap");
    }
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&validate(&["--events-only"]))?,
        expected
    );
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
            "--hysteresis",
            "0.75",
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
    p.reject(
        &["train", "--resume", last, "--epochs", "3"],
        "training dataset has changed",
    );
    Ok(())
}

#[cfg(feature = "training")]
#[test]
fn detector_options_fail_before_segmentation_starts() {
    let p = Project::demo("segment");
    p.reject(
        &[
            "train",
            "--architecture",
            "tiny-cnn",
            "--data",
            "demo",
            "--epochs",
            "1",
            "--max-detections",
            "5",
        ],
        "max-detections requires",
    );
    assert!(!p.path().join("runs").exists());
}
