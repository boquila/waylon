use waylon::{AudioConfig, Frontend, Result, features::Framing};

#[test]
fn filterbanks_match_the_torch_ast_extractor() -> Result<()> {
    // torchaudio.compliance.kaldi.fbank through ASTFeatureExtractor. The
    // reference returns [time, frequency] and Waylon stores [frequency, time].
    for (config, shape, reference) in [
        (
            AudioConfig::ast(),
            (128, 998, 1024),
            [
                (0, 0, -0.39373523),
                (3, 4, -1.2775939),
                (12, 17, -0.8660268),
                (31, 28, 0.10317843),
                (58, 5, 0.09446646),
                (127, 997, 0.8153008),
            ],
        ),
        (
            AudioConfig::ast_tiny(),
            (64, 98, 128),
            [
                (0, 0, -0.46253523),
                (3, 4, -0.94241744),
                (12, 17, 0.56099427),
                (31, 28, 0.63512146),
                (58, 5, 0.8493014),
                (63, 97, 0.91686416),
            ],
        ),
    ] {
        assert_eq!(
            (config.n_bins, config.stft_frames(), config.frames()),
            shape
        );
        assert_eq!(config.padding(), [0, 112]);
        let samples = (0..config.window_samples())
            .map(|i| ((i % 29) as f32 - 14.) / 32.)
            .collect::<Vec<_>>();
        let output = Frontend::new(config)?.extract(&samples)?;
        assert_eq!(output.len(), shape.0 * shape.2);
        for (f, t, expected) in reference {
            let actual = output[f * shape.2 + t];
            assert!(
                (actual - expected).abs() < 1e-4,
                "{f}, {t}: {actual} vs {expected}"
            );
        }
        for band in output.chunks_exact(shape.2) {
            assert!(
                band[shape.1..]
                    .iter()
                    .all(|v| (*v - 0.46703237).abs() < 1e-6)
            );
        }
    }
    Ok(())
}

#[test]
fn short_audio_and_feature_padding_have_different_values() -> Result<()> {
    let c = AudioConfig {
        window_size: 0.345,
        stride: 0.31,
        n_bins: 96,
        ..AudioConfig::ast()
    };
    assert_eq!((c.stft_frames(), c.frames()), (33, 64));
    let frontend = Frontend::new(c.clone())?;
    let mut samples = vec![0.25; 1234];
    let actual = frontend.extract(&samples)?;
    samples.resize(c.window_samples(), 0.);
    assert_eq!(actual, frontend.extract(&samples)?);
    for band in actual.chunks_exact(c.frames()) {
        // A DC-only frame and a silent frame have the same energy floor.
        assert!((band[0] + 1.2775939).abs() < 1e-6);
        assert_eq!(band[0], band[32]);
        assert!((band[33] - 0.46703237).abs() < 1e-6);
    }
    let aligned = AudioConfig {
        window_size: 0.335,
        ..c
    };
    assert_eq!((aligned.stft_frames(), aligned.frames()), (32, 32));
    assert!(
        AudioConfig {
            framing: Framing::Reflect,
            ..aligned
        }
        .validate()
        .is_err()
    );
    Ok(())
}
