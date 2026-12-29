use burn_store::{ModuleSnapshot, SafetensorsStore};
use std::fs;
use waylon::{
    Audio, AudioSource, Device, ModelId, ModelSpec, ModelTask, PredictOptions, Predictor, Result,
    WindowOptions, pack_weights_to,
};

fn predictor(task: ModelTask) -> Result<Predictor> {
    let dir = tempfile::tempdir()?;
    let weights = dir.path().join("model.safetensors");
    let manifest = weights.with_extension("json");
    let pack = weights.with_extension("bpk");
    let id = ModelId::TinyCnn;
    let mut spec = ModelSpec::new(id, task, vec!["a".into(), "b".into()]);
    spec.audio.window_size = 0.32;
    spec.audio.stride = 0.32;
    spec.audio.n_bins = 32;
    fs::write(&manifest, serde_json::to_vec(&spec)?)?;
    spec.init(&Device::flex())?
        .save_into(&mut SafetensorsStore::from_file(&weights))?;
    pack_weights_to(id, weights, manifest, &pack)?;
    Predictor::with_options_from_bytes(
        fs::read(pack)?,
        PredictOptions {
            confidence: 0.,
            ..Default::default()
        },
    )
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
            assert_eq!(predictions[1], predictions[3]);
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
                assert_eq!(prediction, &expected);
            }
        }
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
    assert_eq!(detections[0], detections[3]);
    for (recording, events) in clips.iter().zip(&detections) {
        assert_eq!(events, &model.predict(recording)?);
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
    for (recording, prediction) in clips.iter().zip(overlapping) {
        assert_eq!(prediction, model.inference_with(recording, options)?);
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
    ] {
        assert!(model.inference_batch(empty, bad).is_err());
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
