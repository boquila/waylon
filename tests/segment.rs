#[cfg(feature = "training")]
mod common;

use burn_store::{ModuleSnapshot, SafetensorsStore};
#[cfg(feature = "training")]
use common::Project;
use std::fs;
use waylon::{
    Audio, Device, ModelId, ModelSpec, ModelTask, PredictOptions, Predictor, Result, WindowOptions,
    pack_weights_to,
};

fn predictor(task: ModelTask) -> Result<Predictor> {
    let dir = tempfile::tempdir()?;
    let weights = dir.path().join("model.safetensors");
    let manifest = weights.with_extension("json");
    let model = weights.with_extension("bpk");
    let mut spec = ModelSpec::new(ModelId::TinyCnn, task, vec!["a".into(), "b".into()]);
    spec.audio.window_size = 0.32;
    spec.audio.stride = 0.16;
    spec.audio.n_bins = 32;
    let device = Device::flex();
    spec.init(&device)?
        .save_into(&mut SafetensorsStore::from_file(&weights))?;
    fs::write(&manifest, serde_json::to_vec(&spec)?)?;
    pack_weights_to(spec.architecture, weights, manifest, &model)?;
    Predictor::with_options_on_device(
        model,
        device,
        PredictOptions {
            confidence: 0.,
            ..Default::default()
        },
    )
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
        p.run(&[
            "train",
            "--architecture",
            "tiny-cnn",
            "--data",
            "demo",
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
        ])
    };
    train("full", "8", "2");
    train("resume", "0", "1");
    let last = "runs/resume/checkpoints/last";
    p.run(&["train", "--resume", last, "--epochs", "2", "--workers", "1"]);
    let saved = waylon::training::checkpoint_validation_options(p.path().join(last))?;
    assert_eq!(saved.median_frames, 3);
    assert_eq!(saved.hysteresis, 0.75);
    for ratio in ["0", "1.1", "NaN"] {
        let out = p.invoke(&["val", "--checkpoint", last, "--hysteresis", ratio]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("hysteresis"));
    }
    assert_eq!(
        p.run(&["val", "--checkpoint", last, "--json"]),
        p.run(&[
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
        ])
    );
    assert_eq!(
        fs::read(p.path().join("runs/full/results.csv"))?,
        fs::read(p.path().join("runs/resume/results.csv"))?,
    );
    let spaced = p.run(&["val", "--checkpoint", last, "--stride", "0.16", "--json"]);
    assert_eq!(
        spaced,
        p.run(&[
            "val",
            "--model",
            "runs/resume/exports/last.bpk",
            "--data",
            "demo",
            "--stride",
            "0.16",
            "--median-frames",
            "3",
            "--hysteresis",
            "0.75",
            "--batch",
            "7",
            "--json",
        ])
    );
    assert_ne!(spaced, p.run(&["val", "--checkpoint", last, "--json"]));
    for stride in ["0", "0.17", "NaN"] {
        let out = p.invoke(&["val", "--checkpoint", last, "--stride", stride]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("stride"));
    }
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
    let changed = p.invoke(&["train", "--resume", last, "--epochs", "3"]);
    assert!(!changed.status.success());
    let error = String::from_utf8_lossy(&changed.stderr);
    assert!(error.contains("training dataset has changed"), "{error}");
    Ok(())
}

#[cfg(feature = "training")]
#[test]
fn detector_options_fail_before_segmentation_starts() {
    let p = Project::demo("segment");
    let output = p.invoke(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        "demo",
        "--epochs",
        "1",
        "--max-detections",
        "5",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("max-detections requires"));
    assert!(!p.path().join("runs").exists());
}
