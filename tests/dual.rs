use waylon::{AudioConfig, Frontend, ModelId, ModelSpec, ModelTask, Result};

#[test]
fn dual_power_aligns_both_resolutions() -> Result<()> {
    let cfg = AudioConfig::efficientnet_dual();
    assert_eq!(cfg.window_samples(), 144_000);
    assert_eq!([cfg.n_bins, cfg.frames()], [192, 511]);
    let samples: Vec<_> = (0..cfg.window_samples())
        .map(|i| ((i * 19 % 251) as f32 - 125.) / 128.)
        .collect();
    let frontend = Frontend::new(cfg)?;
    let (window, hop, bank) = frontend.secondary_band().unwrap();
    assert_eq!([window.len(), hop, bank.len()], [1024, 280, 96 * 513]);
    assert_eq!(frontend.filterbank().len(), 96 * 1025);
    let grid = frontend.extract(&samples)?;
    assert_eq!(grid.len(), 192 * 511);
    // Reference real-FFT projections with a common fourth-root compression.
    for (row, t, expected) in [
        (3, 0, 0.035_272),
        (47, 142, 0.328_280),
        (88, 510, 0.167_784),
        (95, 40, 0.597_042),
        (96, 0, 0.487_977),
        (117, 32, 0.542_668),
        (153, 486, 0.235_153),
        (179, 171, 0.900_779),
        (191, 510, 0.459_576),
    ] {
        let value = grid[row * 511 + t].sqrt().sqrt();
        assert!((value - expected).abs() < 3e-4, "{row}, {t}: {value}");
    }
    let silence = frontend.extract(&[])?;
    assert!(silence.iter().all(|v| v.is_finite()));
    assert_eq!(silence, frontend.extract(&[0.; 144])?);
    Ok(())
}

#[test]
fn validate_dual_geometry() -> Result<()> {
    let spec = ModelSpec::new(ModelId::EfficientNetDual, ModelTask::Embeddings, vec![]);
    spec.validate()?;
    assert_eq!(spec.architecture.embedding_dim(), 1024);
    let mut cfg = spec.audio.clone();
    cfg.stride = 1.5;
    cfg.validate()?;
    let roundtrip: AudioConfig = serde_json::from_slice(&serde_json::to_vec(&cfg)?)?;
    assert_eq!(cfg, roundtrip);
    cfg.hop_length += 1;
    assert!(cfg.validate().is_err());
    assert!(
        ModelSpec {
            audio: AudioConfig::default(),
            ..spec.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        ModelSpec {
            architecture: ModelId::TinyCnn,
            task: ModelTask::Detect,
            class_names: vec!["a".into()],
            ..spec
        }
        .validate()
        .is_err()
    );
    Ok(())
}
