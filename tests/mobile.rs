use waylon::{AudioConfig, Frontend, ModelId, Result};

#[test]
fn log_mel_patch_matches_the_keras_waveform_frontend() -> Result<()> {
    let c = ModelId::MobileNetV1.audio_config();
    assert_eq!(c, AudioConfig::mobilenet_v1());
    assert_eq!((c.window_samples(), c.stride_samples()), (15_600, 7_680));
    assert_eq!((c.n_bins, c.frames()), (64, 96));
    assert_eq!(c.padding(), [0, 112]);
    let transform = Frontend::new(c.clone())?;
    let silent = transform.extract(&[])?;
    assert!(silent.iter().all(|x| (x - 0.001f32.ln()).abs() < 1e-6));

    // Source Keras model, 16 kHz, complete periodic 400-sample Hann frames.
    let samples = (0..15_600)
        .map(|i| ((i % 29) as f32 - 14.) / 32.)
        .collect::<Vec<_>>();
    let features = transform.extract(&samples)?;
    for (time, band, expected) in [
        (0, 0, -5.4652267),
        (0, 63, 1.938784),
        (1, 23, -1.4904156),
        (44, 9, 1.2842926),
        (95, 63, 1.9387435),
        (95, 0, -5.626366),
    ] {
        let got = features[band * 96 + time];
        assert!(
            (got - expected).abs() < 3e-4,
            "{band}, {time}: {got} vs {expected}"
        );
    }
    let short = |samples: usize| AudioConfig {
        window_size: samples as f32 / 16_000.,
        stride: 0.01,
        ..c.clone()
    };
    assert!(short(399).validate().is_err());
    assert_eq!(short(400).frames(), 1);
    assert_eq!(short(559).frames(), 1);
    assert_eq!(short(560).frames(), 2);
    Ok(())
}

#[test]
fn efficient_at_matches_full_waveform_preemphasis_and_the_quiet_log_offset() -> Result<()> {
    let c = ModelId::Mn04.audio_config();
    assert_eq!(c, ModelId::Mn10.audio_config());
    assert_eq!(
        (c.sample_rate, c.window_samples(), c.frames()),
        (32_000, 320_000, 1000)
    );
    let frontend = Frontend::new(c.clone())?;
    assert!(
        frontend
            .extract(&[])?
            .iter()
            .all(|x| (x + 1.402_585).abs() < 1e-6)
    );
    let mut pcm: Vec<_> = (0..c.window_samples())
        .map(|i| (((i * 1117) % 211) as f32 - 105.) / 256.)
        .collect();
    for x in &mut pcm[5000..270_000] {
        *x /= 8192.;
    }
    // EfficientAT AugmentMelSTFT in eval mode (a425fdc). Check reflection
    // at both ends and the low-energy bands in the middle independently.
    let features = frontend.extract(&pcm)?;
    for (time, band, expected) in [
        (0, 0, 0.372_958_75),
        (0, 127, 1.802_168_6),
        (1, 23, -0.187_621_6),
        (95, 63, -1.402_509_5),
        (134, 120, -1.400_065_4),
        (750, 105, -1.401_416_2),
        (998, 15, -0.183_599_28),
        (999, 127, 1.646_217_6),
    ] {
        let got = features[band * 1000 + time];
        assert!(
            (got - expected).abs() < 4e-4,
            "{band}, {time}: {got} vs {expected}"
        );
    }
    assert!(
        AudioConfig {
            stride: 2.,
            ..c.clone()
        }
        .validate()
        .is_ok()
    );
    assert!(AudioConfig { n_fft: 2048, ..c }.validate().is_err());
    Ok(())
}

#[cfg(feature = "training")]
mod common;

#[cfg(feature = "training")]
#[test]
#[ignore = "trains a full MobileNet V1 on CPU"]
fn mobile_pretrain_transfer_and_resume() -> Result<()> {
    use std::fs;
    use waylon::{Model, ModelTask};

    let p = common::Project::demo("classify");
    fs::write(
        p.path().join("two.csv"),
        "path,label\ndemo/train/low/000.wav,low\ndemo/train/high/000.wav,high\n",
    )?;
    fs::write(p.path().join("two.yaml"), "train: two.csv\n")?;
    p.run(&[
        "pretrain",
        "--architecture",
        "mobilenet-v1",
        "--data",
        "two.yaml",
        "--epochs",
        "1",
        "--batch",
        "2",
        "--name",
        "features",
    ]);
    let weights = "runs/features/exports/last.bpk";
    let recording = p.path().join("demo/val/low/000.wav");
    let model = Model::new(p.path().join(weights))?;
    let reference = model.predict_embeddings(&recording, true)?;
    assert_eq!(reference.audio_embedding.len(), 1024);
    let patch = reference.windows[0].patch_embeddings.as_ref().unwrap();
    assert_eq!(patch.shape, [1024, 2, 3]);
    assert!(patch.values.iter().all(|x| x.is_finite() && *x >= 0.));

    p.run(&[
        "train",
        "--model",
        weights,
        "--data",
        "two.yaml",
        "--train-backbone",
        "frozen",
        "--epochs",
        "1",
        "--batch",
        "2",
    ]);
    p.run(&[
        "train",
        "--resume",
        "runs/train/checkpoints/last",
        "--epochs",
        "2",
    ]);
    let probe = Model::new(p.path().join("runs/train/exports/last.bpk"))?;
    assert_eq!(probe.task(), ModelTask::Classify);
    assert_eq!(probe.class_names(), ["high", "low"]);
    assert_eq!(probe.predict_embeddings(&recording, true)?, reference);
    assert_eq!(probe.inference(&recording)?.len(), 2);
    Ok(())
}
