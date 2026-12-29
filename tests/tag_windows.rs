mod common;

use burn_store::{ModuleSnapshot, SafetensorsStore};
use common::Project;
use serde_json::Value;
use std::fs;
use waylon::{
    Audio, Device, ModelId, ModelSpec, ModelTask, PredictOptions, Predictor, Result, WindowOptions,
    dataset::{ConvertOptions, Dataset, convert, convert_with_options, inspect},
    pack_weights_to,
};

fn predictor(task: ModelTask) -> Result<Predictor> {
    let dir = tempfile::tempdir()?;
    let weights = dir.path().join("model.safetensors");
    let manifest = weights.with_extension("json");
    let model = weights.with_extension("bpk");
    let names = ('a'..='f').map(|c| c.to_string()).collect();
    let mut spec = ModelSpec::new(ModelId::TinyCnn, task, names);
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
fn typed_labels_keep_window_times_across_batches_and_files() -> Result<()> {
    let clips = [
        Audio::new(vec![0.25; 4_003], 8_000)?,
        Audio::new(vec![-0.125; 185], 16_000)?,
    ];
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("clip.wav");
    clips[0].write_wav(&path)?;
    for (task, count) in [(ModelTask::Classify, 5), (ModelTask::Tag, 6)] {
        let model = predictor(task)?;
        assert_eq!(model.predict_classification(&clips[1])?.len(), count);
        let model = model.with_classes(["f"])?;
        assert!(model.predict_classification_batch(&[])?.is_empty());
        let batch = model.predict_classification_batch(&clips)?;
        let expected = model.inference_batch(
            &clips,
            WindowOptions {
                batch: clips.len(),
                ..Default::default()
            },
        )?;
        assert_eq!(batch.len(), clips.len());
        assert_eq!(batch[0].len(), 3);
        assert_eq!(batch[0][1].start_time, 0.16);
        assert_eq!(batch[0][2].start_time, 0.32);
        assert_eq!(batch[1].len(), 1);
        for ((labels, prediction), clip) in batch.iter().zip(expected).zip(&clips) {
            assert_eq!(prediction.classifications(), Some(labels.as_slice()));
            assert_eq!(labels[0].start_time, 0.);
            assert_eq!(labels.last().unwrap().end_time, clip.duration() as f32);
            let single = model.predict_classification(clip)?;
            assert_eq!(single.len(), labels.len());
            for (a, b) in single.iter().zip(labels) {
                assert_eq!(a.class_name, "f");
                assert_eq!((a.start_time, a.end_time), (b.start_time, b.end_time));
                assert!((a.confidence - b.confidence).abs() < 1e-5);
            }
            if task == ModelTask::Tag {
                assert_eq!(model.predict_tagging(clip)?, single);
            }
        }
        let decoded = model.predict_classification_path(&path)?;
        assert_eq!(decoded.0, clips[0]);
        assert_eq!(decoded.1, model.predict_classification(&clips[0])?);
        if task == ModelTask::Tag {
            assert!(model.predict_tagging_batch(&[])?.is_empty());
            assert_eq!(model.predict_tagging_batch(&clips)?, batch);
            assert_eq!(model.predict_tagging_path(&path)?, decoded);
        }
    }
    Ok(())
}

#[test]
fn typed_labels_reject_incompatible_tasks_even_for_empty_batches() -> Result<()> {
    let clip = Audio::new(vec![0.; 185], 16_000)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("clip.wav");
    clip.write_wav(&path)?;
    let classifier = predictor(ModelTask::Classify)?;
    let segmenter = predictor(ModelTask::Segment)?;
    for error in [
        classifier.predict_tagging(&clip).unwrap_err(),
        classifier.predict_tagging_batch(&[]).unwrap_err(),
        classifier.predict_tagging_path(&path).unwrap_err(),
        segmenter.predict_classification(&clip).unwrap_err(),
        segmenter.predict_classification_batch(&[]).unwrap_err(),
        segmenter.predict_classification_path(&path).unwrap_err(),
    ] {
        assert!(error.to_string().contains("tagging model"), "{error}");
    }
    Ok(())
}

fn windows(seconds: f32) -> ConvertOptions {
    ConvertOptions {
        window_size: Some(seconds),
        ..Default::default()
    }
}

#[test]
fn clips_keep_only_overlapping_tags_and_preserve_every_sample() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("lists");
    fs::create_dir(&root)?;
    let header = "path,group,label,start,end,low_hz,high_hz\n";
    for (name, rate, count) in [("a", 8000, 72003), ("b", 11025, 66150), ("c", 16000, 2000)] {
        let samples = (0..count).map(|i| i as f32 / count as f32).collect();
        Audio::new(samples, rate)?.write_wav(tmp.path().join(format!("{name}.wav")))?;
    }
    fs::write(
        root.join("train.csv"),
        format!(
            "{header}\
        ../a.wav,day1,after,3,6,20,40\n\
        ../a.wav,day1,before,0,3,10,20\n\
        ../a.wav,day1,cross,2.8,3.2,5,50\n\
        ../a.wav,day1,cross,2.9,3.1,10,30\n\
        ../a.wav,day1,before,9,9.00025,10,20\n"
        ),
    )?;
    fs::write(root.join("val.csv"), format!("{header}../b.wav,,,,,,\n"))?;
    fs::write(
        root.join("test.csv"),
        // This user-supplied group also happens to be the default for b.wav.
        format!("{header}../c.wav,val/000000,cross,0,0.125,5,50\n"),
    )?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: train.csv\nval: val.csv\ntest: test.csv\nnames: [before, after, cross]\naudio: {n_bins: 32}\n",
    )?;

    let out = tmp.path().join("tags");
    let report = convert_with_options(&root, ModelTask::Tag, &out, windows(3.0))?;
    assert_eq!(
        (
            report.input_recordings,
            report.output_recordings,
            report.output_labels
        ),
        (3, 7, 6)
    );
    assert_eq!(report.skipped_backgrounds, 0);
    let tags = Dataset::load(&report.manifest)?;
    let source = Dataset::load(&root)?;
    assert_eq!(tags.class_names, source.class_names);
    assert_eq!(tags.audio, source.audio);
    assert_eq!(tags.train[0].labels, [0, 2]);
    assert_eq!(tags.train[1].labels, [1, 2]);
    assert!(tags.train[2].labels.is_empty());
    assert_eq!(tags.train[3].labels, [0]);
    assert!(tags.val.iter().all(|r| r.labels.is_empty()));
    assert_eq!(tags.test[0].labels, [2]);
    assert_eq!(inspect(&out, true, 1)?.totals.background_recordings, 3);

    let rows = fs::read_to_string(out.join("sources.jsonl"))?;
    let mut provenance = rows.lines();
    for ((split, records), (_, clips)) in source.splits().into_iter().zip(tags.splits()) {
        let original = Audio::from_file(&records[0].path)?;
        let mut start = 0;
        for clip in clips {
            let audio = Audio::from_file(&clip.path)?;
            let end = (start + 3 * original.sample_rate as usize).min(original.samples.len());
            assert_eq!(audio.sample_rate, original.sample_rate);
            assert_eq!(audio.samples, original.samples[start..end]);
            let row: Value = serde_json::from_str(provenance.next().unwrap())?;
            assert_eq!(row["samples"], serde_json::json!([start, end]));
            assert_eq!(
                root.join(row["source"].as_str().unwrap()).canonicalize()?,
                records[0].path
            );
            let file = row["file"].as_str().unwrap();
            assert!(file.starts_with(&format!("{split}/")));
            assert_eq!(out.join(file).canonicalize()?, clip.path);
            start = end;
        }
        assert_eq!(start, original.samples.len());
    }
    assert!(provenance.next().is_none());
    for (split, group, count) in [
        ("train", "day1", 6), // Five tags and one explicitly empty row.
        ("val", "val/000000_", 2),
        ("test", "val/000000", 1),
    ] {
        let csv = fs::read_to_string(out.join(format!("{split}.csv")))?;
        assert_eq!(csv.matches(&format!(",{group},")).count(), count);
    }
    Ok(())
}

#[test]
fn preview_matches_cli_output_and_unset_still_tags_entire_recordings() -> Result<()> {
    let p = Project::demo("detect");
    let args = [
        "data",
        "convert",
        "--data",
        "demo",
        "--to",
        "tag",
        "--window-size",
        "0.1",
        "--out-dir",
        "tags",
        "--json",
    ];
    let mut preview: Value = serde_json::from_str(&p.run(&[&args[..], &["--dry-run"]].concat()))?;
    assert!(!p.path().join("tags").exists());
    assert_eq!(preview["dry_run"], true);
    preview["dry_run"] = false.into();
    let actual: Value = serde_json::from_str(&p.run(&args))?;
    assert_eq!(preview, actual);
    let whole = convert(
        p.path().join("demo"),
        ModelTask::Tag,
        p.path().join("whole"),
        0.,
        false,
    )?;
    assert_eq!(whole.input_recordings, whole.output_recordings);
    assert!(actual["output_recordings"].as_u64().unwrap() > whole.output_recordings as u64);
    Ok(())
}

#[test]
fn invalid_windows_and_late_source_errors_never_publish() -> Result<()> {
    let p = Project::demo("detect");
    let input = p.path().join("demo");
    let out = p.path().join("tags");
    let run = |task, options| convert_with_options(&input, task, &out, options);
    for seconds in [-1., 0., 1e-8, f32::NAN, f32::INFINITY, f32::MAX] {
        assert!(run(ModelTask::Tag, windows(seconds)).is_err());
    }
    assert!(run(ModelTask::Classify, windows(1.)).is_err());
    assert!(
        run(
            ModelTask::Tag,
            ConvertOptions {
                padding: 0.1,
                ..windows(1.)
            }
        )
        .is_err()
    );
    let records = Dataset::load(&input)?;
    let last = records.val.iter().rfind(|r| !r.events.is_empty()).unwrap();
    Audio::new(vec![0.], 16_000)?.write_wav(&last.path)?;
    for dry_run in [true, false] {
        let err = run(
            ModelTask::Tag,
            ConvertOptions {
                dry_run,
                ..windows(0.1)
            },
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("duration"));
        assert!(!out.exists());
        assert_eq!(fs::read_dir(p.path())?.count(), 1);
    }
    Ok(())
}
