mod common;

use burn_store::{ModuleSnapshot, SafetensorsStore};
use std::{fs, path::Path};
use waylon::{
    Audio, AudioSource, Detection, Device, ModelId, ModelSpec, ModelTask, PredictOptions,
    Prediction, Predictor, Result, WindowOptions, WindowPrediction, pack_weights_to,
};

fn artifact(dir: &Path, task: ModelTask, names: &[&str]) -> Result<()> {
    let weights = dir.join("model.safetensors");
    let manifest = weights.with_extension("json");
    let pack = weights.with_extension("bpk");
    let id = ModelId::TinyCnn;
    let mut spec = ModelSpec::new(id, task, names.iter().map(|s| s.to_string()).collect());
    if task == ModelTask::Embeddings {
        spec.class_names.clear();
    }
    spec.audio.window_size = 0.32;
    spec.audio.stride = 0.32;
    spec.audio.n_bins = 32;
    fs::write(&manifest, serde_json::to_vec(&spec)?)?;
    let device = Device::flex();
    device.seed(42);
    let mut store = SafetensorsStore::from_file(&weights);
    if task == ModelTask::Embeddings {
        // The training-only projection is absent from inference artifacts.
        store = store.with_regex(r"^encoder\.");
    }
    spec.init(&device)?.save_into(&mut store)?;
    pack_weights_to(id, weights, manifest, &pack)?;
    Ok(())
}

fn predictor(task: ModelTask) -> Result<Predictor> {
    let dir = tempfile::tempdir()?;
    artifact(dir.path(), task, &["a", "b"])?;
    Predictor::with_options_from_bytes(
        fs::read(dir.path().join("model.bpk"))?,
        PredictOptions {
            confidence: 0.,
            ..Default::default()
        },
    )
}

#[test]
fn cli_finds_and_reuses_literal_names() -> Result<()> {
    let p = common::Project::demo("classify");
    let names = ["Noise", "Call, α", "Call, β"];
    artifact(p.path(), ModelTask::Classify, &names)?;
    let info = ["info", "--model", "model.bpk", "--classes"];
    assert_eq!(p.run(&info), "Noise\nCall, α\nCall, β\n");
    let list = p.run(&[&info[..], &["CALL"]].concat());
    assert_eq!(list, "Call, α\nCall, β\n");
    let json: serde_json::Value =
        serde_json::from_str(&p.run(&[&info[..], &["Β", "--json"]].concat()))?;
    assert_eq!(
        json,
        serde_json::json!([{"class_id":2, "class_name":"Call, β"}])
    );
    let path = p.path().join("names.txt");
    fs::write(&path, format!("\u{feff}{}\r\n", list.replace('\n', "\r\n")))?;
    let predict = [
        "predict",
        "--model",
        "model.bpk",
        "--source",
        "demo/val/low/000.wav",
        "--json",
    ];
    let selected = p.run(&[&predict[..], &["--classes", "names.txt"]].concat());
    let repeated = p.run(&[&predict[..], &["--class", names[2], "--class", names[1]]].concat());
    assert_eq!(selected, repeated);
    let mut ids = serde_json::from_str::<Vec<waylon::Classification>>(&selected)?
        .into_iter()
        .map(|row| row.class_id)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_eq!(ids, [1, 2]);
    for flags in [
        &["--confidence", "1"][..],
        &["--aggregate", "--confidence", "1"],
    ] {
        let filtered = p.run(&[&predict[..], flags].concat());
        assert_eq!(filtered.trim(), "[]");
    }
    fs::write(path, "  \n\n")?;
    for (flags, reason) in [
        (&["--classes", "names.txt"][..], "no class names"),
        (&["--max-detections", "1"], "use --top-k"),
        (&["--embeddings", "--top-k", "1"], "no labels to rank"),
        (&["--embeddings", "--confidence", "0.5"], "no confidence"),
        (&["--iou", "0.5"], "--iou requires detection"),
        (&["--confidence", "1.1"], "between 0 and 1"),
        (&["--class", "noise"], "unknown class"),
        (&["--class", "Noise", "--class", "Noise"], "duplicate class"),
        (
            &["--class", "Noise", "--classes", "names.txt"],
            "cannot be used with",
        ),
        (&["--class", "Noise", "--embeddings"], "cannot be used with"),
        (
            &["--classes", "names.txt", "--patch-embeddings"],
            "cannot be used with",
        ),
    ] {
        let output = p.invoke(&[&predict[..], flags].concat());
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(reason),
            "{flags:?}"
        );
    }
    Ok(())
}

// Changing the batch shape can change the reduction order of a matrix
// multiply. Keep source coordinates, class IDs and tensor shapes exact.
fn close(a: f32, b: f32) {
    let tolerance = 2e-6 * a.abs().max(b.abs()).max(1.);
    assert!((a - b).abs() <= tolerance, "{a} differs from {b}");
}

fn features(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        close(x, y);
    }
}

fn same_output(a: &Prediction, b: &Prediction) {
    assert_eq!(a.len(), b.len());
    match (a, b) {
        (Prediction::Tags(a), Prediction::Tags(b))
        | (Prediction::Classifications(a), Prediction::Classifications(b)) => {
            for (x, y) in a.iter().zip(b) {
                assert_eq!((x.start_time, x.end_time), (y.start_time, y.end_time));
                assert_eq!(x.class_id, y.class_id);
                assert_eq!(x.class_name, y.class_name);
                close(x.confidence, y.confidence);
            }
        }
        (Prediction::Embeddings(a), Prediction::Embeddings(b)) => {
            features(&a.audio_embedding, &b.audio_embedding);
            for (x, y) in a.windows.iter().zip(&b.windows) {
                assert_eq!((x.start_time, x.end_time), (y.start_time, y.end_time));
                let px = x.patch_embeddings.as_ref().unwrap();
                let py = y.patch_embeddings.as_ref().unwrap();
                assert_eq!(px.shape, py.shape);
                features(&px.values, &py.values);
                features(&x.embedding, &y.embedding);
            }
        }
        _ => panic!("expected matching score or embedding outputs"),
    }
}

fn same_events(a: &[Detection], b: &[Detection]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.class_id, y.class_id);
        assert_eq!(x.class_name, y.class_name);
        close(x.confidence, y.confidence);
        close(x.start_time, y.start_time);
        close(x.end_time, y.end_time);
        close(x.low_freq, y.low_freq);
        close(x.high_freq, y.high_freq);
    }
}

fn clips() -> Result<Vec<Audio>> {
    [(16_000, 5120), (8_000, 3201), (44_100, 31_001)]
        .into_iter()
        .map(|(rate, len)| {
            let samples = (0..len).map(|i| (i as f32 * 0.33).sin()).collect();
            Audio::new(samples, rate)
        })
        .collect()
}

#[test]
fn mixed_inputs_keep_source_times_scores_and_embedding_means() -> Result<()> {
    let clips = clips()?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("recording.wav");
    clips[1].write_wav(&path)?;
    let encoded = fs::read(&path)?;
    for task in [ModelTask::Classify, ModelTask::Tag] {
        let model = predictor(task)?;
        for patches in [false, true] {
            let options = WindowOptions {
                batch: 4,
                stride: Some(0.16),
                top_k: Some(1),
                patch_embeddings: patches,
                ..Default::default()
            };
            let sources: [AudioSource; 4] = [
                (&clips[0]).into(),
                (&path).into(),
                (&clips[2]).into(),
                (&encoded).into(),
            ];
            let predictions = model.inference_batch_with_info(sources, options)?;
            assert_eq!(predictions.len(), 4);
            assert_eq!(predictions[1].1, predictions[3].1);
            same_output(&predictions[1].0, &predictions[3].0);
            for (recording, (prediction, info)) in clips.iter().zip(&predictions) {
                assert_eq!(info.source_samples, recording.samples.len());
                assert_eq!(info.source_rate, recording.sample_rate);
                let expected = model.inference_with(
                    recording,
                    WindowOptions {
                        batch: 1,
                        ..options
                    },
                )?;
                same_output(prediction, &expected);
            }
        }
    }
    Ok(())
}

#[test]
fn score_rows_keep_input_and_window_order_across_forwards() -> Result<()> {
    let clips = clips()?;
    let options = WindowOptions {
        batch: 3,
        stride: Some(0.16),
        top_k: Some(1),
        ..Default::default()
    };
    for task in [ModelTask::Classify, ModelTask::Tag] {
        let model = predictor(task)?;
        let mut expected = Vec::new();
        for (i, clip) in clips.iter().enumerate() {
            let rows = model.predict_scores(
                clip,
                WindowOptions {
                    batch: 1,
                    ..options
                },
            )?;
            expected.extend(rows.into_iter().map(|row| (i, row)));
        }
        let mut expected = expected.into_iter();
        model.visit_scores_batch(&clips, options, |i, start, end, scores| {
            let (source, row) = expected.next().unwrap();
            assert_eq!((i, start, end), (source, row.start_time, row.end_time));
            assert_eq!(scores.len(), model.class_names().len());
            features(scores, &row.scores);
            Ok(())
        })?;
        assert!(expected.next().is_none());
    }
    Ok(())
}

#[test]
fn embedding_visits_keep_source_metadata_and_flush_a_partial_batch() -> Result<()> {
    let clips = clips()?;
    let model = predictor(ModelTask::Classify)?;
    let options = WindowOptions {
        batch: 3,
        stride: Some(0.16),
        patch_embeddings: true,
        ..Default::default()
    };
    let mut expected = Vec::new();
    for (i, clip) in clips.iter().enumerate() {
        let Prediction::Embeddings(e) = model.inference_with(
            clip,
            WindowOptions {
                batch: 1,
                ..options
            },
        )?
        else {
            unreachable!()
        };
        expected.extend(e.windows.into_iter().map(|row| (i, row)));
    }
    assert_eq!(expected.len(), 7);
    let mut expected = expected.into_iter();
    let info = model.visit_embeddings_batch(&clips, options, |id, actual| {
        let (source, row) = expected.next().unwrap();
        assert_eq!(id, source);
        assert_eq!(
            (actual.start_time, actual.end_time),
            (row.start_time, row.end_time)
        );
        features(&actual.embedding, &row.embedding);
        let a = actual.patch_embeddings.unwrap();
        let b = row.patch_embeddings.unwrap();
        assert_eq!(a.shape, b.shape);
        features(&a.values, &b.values);
        Ok(())
    })?;
    assert!(expected.next().is_none());
    assert_eq!(info.len(), clips.len());
    for (i, clip) in info.iter().zip(clips) {
        assert_eq!(i.source_samples, clip.samples.len());
        assert_eq!(i.source_rate, clip.sample_rate);
    }
    Ok(())
}

#[test]
fn nms_and_frequency_clipping_are_per_recording() -> Result<()> {
    let model = predictor(ModelTask::Detect)?;
    let mut clips = clips()?;
    clips.push(clips[0].clone());
    let detections = model.predict_batch(&clips)?;
    assert_eq!(detections.len(), clips.len());
    assert!(!detections[0].is_empty());
    same_events(&detections[0], &detections[3]);
    for (recording, events) in clips.iter().zip(&detections) {
        same_events(events, &model.predict(recording)?);
        for event in events {
            assert!(event.start_time >= 0. && event.end_time <= recording.duration() as f32);
            assert!(event.high_freq <= recording.sample_rate as f32 / 2.);
        }
    }
    let options = WindowOptions {
        batch: 3,
        stride: Some(0.16),
        ..Default::default()
    };
    let overlapping = model.inference_batch(&clips, options)?;
    let strongest = model.inference_batch(
        &clips,
        WindowOptions {
            max_detections: Some(1),
            ..options
        },
    )?;
    for ((recording, prediction), limited) in clips.iter().zip(overlapping).zip(strongest) {
        let expected = model.inference_with(recording, options)?;
        same_events(
            prediction.detections().unwrap(),
            expected.detections().unwrap(),
        );
        let best = prediction
            .detections()
            .unwrap()
            .iter()
            .map(|d| d.confidence)
            .max_by(f32::total_cmp);
        assert_eq!(limited.len(), usize::from(best.is_some()));
        assert_eq!(
            limited.detections().unwrap().first().map(|d| d.confidence),
            best
        );
    }
    Ok(())
}

#[test]
fn empty_batches_and_invalid_sources() -> Result<()> {
    let model = predictor(ModelTask::Classify)?;
    let empty: &[Audio] = &[];
    let options = WindowOptions::default();
    assert!(model.inference_batch(empty, options)?.is_empty());
    for bad in [
        WindowOptions {
            batch: 0,
            ..options
        },
        WindowOptions {
            stride: Some(f32::NAN),
            ..options
        },
        WindowOptions {
            top_k: Some(0),
            ..options
        },
        WindowOptions {
            max_detections: Some(0),
            ..options
        },
    ] {
        assert!(model.inference_batch(empty, bad).is_err());
        assert!(model.inference_batch_results(empty, bad).is_err());
        assert!(model.stream(bad).is_err());
    }
    let mut inputs = clips()?;
    inputs[1].samples[0] = f32::NAN;
    let err = model.inference_batch(&inputs, options).unwrap_err();
    assert!(format!("{err:#}").contains("recording 2"));
    let dir = tempfile::tempdir()?;
    let missing = dir.path().join("absent.wav");
    let err = model.inference_batch([&missing], options).unwrap_err();
    assert!(format!("{err:#}").contains("absent.wav"));
    let err = model
        .visit_scores(&inputs[0], options, |_, _, _| anyhow::bail!("stop"))
        .unwrap_err();
    assert_eq!(err.to_string(), "stop");
    Ok(())
}

#[test]
fn recording_ranking_keeps_good_sources_when_a_neighbor_fails() -> Result<()> {
    let audio = clips()?;
    let options = WindowOptions {
        batch: 3,
        top_k: Some(1),
        aggregate: true,
        ..Default::default()
    };
    for task in [ModelTask::Classify, ModelTask::Tag] {
        let model = predictor(task)?.with_classes(["b"])?;
        let inputs: [AudioSource; 3] = [
            (&audio[1]).into(),
            b"invalid encoded audio".into(),
            (&audio[2]).into(),
        ];
        let mut rows = model.inference_batch_results(inputs, options)?.into_iter();
        for i in [1, 2] {
            if i == 2 {
                let error = rows.next().unwrap().unwrap_err();
                assert!(format!("{error:#}").contains("recording 2"));
            }
            let (prediction, info) = rows.next().unwrap()?;
            let scores = model.predict_recording_scores(&audio[i], options)?;
            let [result] = prediction.classifications().unwrap() else {
                panic!("expected one result for the whole recording");
            };
            assert_eq!(result.class_id, 1);
            close(result.confidence, scores[1]);
            assert_eq!(result.start_time, 0.);
            assert_eq!(result.end_time, info.duration() as f32);
            assert_eq!(info.source_samples, audio[i].samples.len());
        }
        assert!(rows.next().is_none());
        assert!(model.stream(options).is_err());
        assert!(
            model
                .inference_with(
                    &audio[0],
                    WindowOptions {
                        embeddings: true,
                        ..options
                    }
                )
                .is_err()
        );
    }
    let detector = predictor(ModelTask::Detect)?;
    assert!(detector.inference_batch_results(&audio, options).is_err());
    Ok(())
}

#[test]
fn folder_resume_writes_missing_outputs_and_reports_bad_inputs() -> Result<()> {
    let p = common::Project::demo("classify");
    artifact(p.path(), ModelTask::Classify, &["first", "second"])?;
    let input = p.path().join("input");
    fs::create_dir(&input)?;
    let audio = clips()?;
    audio[1].write_wav(input.join("a.wav"))?;
    // A bad fmt rate must return a decoder error even before the first packet.
    let mut bad = fs::read(input.join("a.wav"))?;
    bad[24..28].fill(0);
    fs::write(input.join("b.wav"), bad)?;
    audio[2].write_wav(input.join("c.wav"))?;
    let base = [
        "predict",
        "--model",
        "model.bpk",
        "--source",
        "input",
        "--batch",
        "4",
        "--aggregate",
        "--top-k",
        "1",
    ];
    assert!(!p.invoke(&base).status.success());
    let save = [
        &base[..],
        &["--output", "results", "--skip-errors", "--json"],
    ]
    .concat();
    let first = p.invoke(&save);
    assert!(first.status.success());
    assert!(String::from_utf8_lossy(&first.stderr).contains("b.wav"));
    let rows = String::from_utf8(first.stdout)?
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<Vec<serde_json::Value>>>()?;
    assert_eq!(rows.len(), 2);
    for (row, name) in rows.iter().zip(["a.wav", "c.wav"]) {
        assert!(row["source"].as_str().unwrap().ends_with(name));
        assert_eq!(row["prediction"].as_array().unwrap().len(), 1);
    }
    let results = p.path().join("results");
    assert!(!results.join("b.wav.json").exists());
    // Preserve completed files even when recovering a missing companion plot.
    fs::write(results.join("a.wav.json"), b"preserve")?;
    audio[0].write_wav(input.join("b.wav"))?;
    let resume = [&save[..], &["--skip-existing", "--plot", "results"]].concat();
    assert_eq!(p.run(&resume).lines().count(), 3);
    assert_eq!(fs::read(results.join("a.wav.json"))?, b"preserve");
    assert!(results.join("a.wav.svg").is_file());
    assert!(results.join("b.wav.json").is_file());
    fs::write(input.join("a.wav"), b"bad again")?;
    let next = p.invoke(&resume);
    assert!(next.status.success() && next.stdout.is_empty() && next.stderr.is_empty());
    let quiet = [
        &base[..],
        &["--output", "other", "--quiet", "--skip-errors"],
    ]
    .concat();
    assert!(p.run(&quiet).is_empty());
    assert!(p.path().join("other/c.wav.json").is_file());
    assert!(!p.invoke(&quiet).status.success());
    Ok(())
}

fn live_windows(
    model: &Predictor,
    samples: &[f32],
    options: WindowOptions,
) -> Result<Vec<WindowPrediction>> {
    let mut stream = model.stream(options)?;
    let mut rows = vec![];
    let mut rest = samples;
    for size in [1, 73, 5113, 10_251, 9].into_iter().cycle() {
        if rest.is_empty() {
            break;
        }
        let (block, tail) = rest.split_at(size.min(rest.len()));
        rows.extend(stream.push(block)?);
        rest = tail;
    }
    rows.extend(stream.finish()?);
    Ok(rows)
}

#[test]
fn class_selection_precedes_limits_in_files_and_live_windows() -> Result<()> {
    let clip = &clips()?[0];
    let options = WindowOptions {
        top_k: Some(1),
        max_detections: Some(1),
        ..Default::default()
    };
    for task in [ModelTask::Classify, ModelTask::Tag, ModelTask::Detect] {
        let model = predictor(task)?;
        assert!(model.with_classes(Vec::<String>::new()).is_err());
        let first = model.inference_with(clip, options)?;
        let winner = match &first {
            Prediction::Classifications(rows) | Prediction::Tags(rows) => rows[0].class_id,
            Prediction::Detections(rows) => rows[0].class_id,
            _ => unreachable!(),
        };
        let id = 1 - winner;
        let selected = model
            .with_classes([&model.class_names()[id]])?
            .with_thresholds(model.options())?;
        assert_eq!(selected.class_names(), model.class_names());
        let result = selected.inference_with(clip, options)?;
        assert_eq!(result.len(), 1);
        assert_eq!(
            live_windows(&selected, &clip.samples, options)?[0].prediction,
            result
        );
        if let Some(rows) = result.classifications() {
            let scores = model.predict_scores(clip, options)?;
            assert_eq!(rows[0].class_id, id);
            assert_eq!(rows[0].confidence, scores[0].scores[id]);
            assert_eq!(selected.predict_scores(clip, options)?, scores);
            assert_eq!(
                selected.predict_embeddings(clip, false)?,
                model.predict_embeddings(clip, false)?
            );
        } else {
            let events = model.predict(clip)?;
            let best = events
                .iter()
                .filter(|e| e.class_id == id)
                .map(|e| e.confidence)
                .max_by(f32::total_cmp);
            let event = &result.detections().unwrap()[0];
            assert_eq!(event.class_id, id);
            assert_eq!(Some(event.confidence), best);
        }
        assert_eq!(selected.all_classes().inference_with(clip, options)?, first);
    }
    assert!(
        predictor(ModelTask::Embeddings)?
            .with_classes(["a"])
            .is_err()
    );
    Ok(())
}

#[test]
fn live_scores_and_patches_match_offline_across_odd_blocks() -> Result<()> {
    let samples: Vec<_> = (0..19_553).map(|i| (i as f32 * 0.33).sin()).collect();
    for task in [ModelTask::Classify, ModelTask::Tag, ModelTask::Embeddings] {
        let model = predictor(task)?;
        let options = WindowOptions {
            batch: 3,
            stride: Some(0.16),
            top_k: Some(1),
            patch_embeddings: task == ModelTask::Embeddings,
            ..Default::default()
        };
        let expected = model.inference_with(AudioSource::mono(&samples, 16000), options)?;
        let live = live_windows(&model, &samples, options)?;
        assert_eq!(live.len(), expected.len());
        for (i, row) in live.iter().enumerate() {
            assert_eq!(row.start_sample, i * 2560);
            assert_eq!(
                row.valid_samples,
                5120.min(samples.len() - row.start_sample)
            );
            let times = (row.start_time, row.end_time);
            if let Some(embeddings) = expected.embeddings() {
                let expected = &embeddings.windows[i];
                let actual = row.prediction.embeddings().unwrap();
                assert_eq!(times, (expected.start_time, expected.end_time));
                let window = &actual.windows[0];
                assert_eq!(times, (window.start_time, window.end_time));
                features(&actual.audio_embedding, &expected.embedding);
                features(&window.embedding, &expected.embedding);
                features(
                    &window.patch_embeddings.as_ref().unwrap().values,
                    &expected.patch_embeddings.as_ref().unwrap().values,
                );
            } else {
                let expected = &expected.classifications().unwrap()[i];
                let actual = &row.prediction.classifications().unwrap()[0];
                assert_eq!(times, (expected.start_time, expected.end_time));
                assert_eq!(times, (actual.start_time, actual.end_time));
                assert_eq!(actual.class_id, expected.class_id);
                close(actual.confidence, expected.confidence);
            }
        }
    }
    Ok(())
}

#[test]
fn live_detections_are_capped_per_window_and_clipped_to_pcm() -> Result<()> {
    let model = predictor(ModelTask::Detect)?;
    let options = WindowOptions {
        stride: Some(0.16),
        max_detections: Some(2),
        ..Default::default()
    };
    let samples: Vec<_> = (0..10_361).map(|i| (i as f32 * 0.33).sin()).collect();
    let rows = live_windows(&model, &samples, options)?;
    assert_eq!(rows.len(), 4);
    for row in rows {
        let pcm = &samples[row.start_sample..row.start_sample + row.valid_samples];
        let Prediction::Detections(mut local) =
            model.inference_with(AudioSource::mono(pcm, 16000), options)?
        else {
            unreachable!()
        };
        assert!(local.len() <= 2);
        for event in &mut local {
            event.start_time += row.start_time;
            event.end_time += row.start_time;
        }
        let actual = row.prediction.detections().unwrap();
        same_events(actual, &local);
        for event in actual {
            assert!(event.start_time >= row.start_time && event.end_time <= row.end_time);
            assert!(event.end_time <= samples.len() as f32 / 16000.);
        }
    }
    Ok(())
}

#[test]
fn live_emits_immediately_and_never_repeats_a_complete_tail() -> Result<()> {
    let model = predictor(ModelTask::Tag)?.with_thresholds(PredictOptions {
        confidence: 1.,
        ..Default::default()
    })?;
    let options = WindowOptions {
        batch: 8,
        stride: Some(0.16),
        ..Default::default()
    };
    assert!(model.stream(options)?.finish()?.is_none());
    let mut stream = model.stream(options)?;
    assert!(stream.push(&[])?.is_empty());
    assert!(stream.push(&[0.; 5119])?.is_empty());
    assert!(stream.push(&[0., f32::NAN]).is_err());
    let rows = stream.push(&[0.])?;
    assert_eq!(rows.len(), 1);
    assert!(rows[0].prediction.is_empty());
    assert_eq!(stream.push(&[0.; 2560])?.len(), 1);
    assert!(stream.finish()?.is_none());
    let mut short = model.stream(options)?;
    assert!(short.push(&[0.])?.is_empty());
    let tail = short.finish()?.unwrap();
    assert_eq!((tail.start_sample, tail.valid_samples), (0, 1));
    assert_eq!(tail.end_time, 1. / 16000.);
    Ok(())
}
