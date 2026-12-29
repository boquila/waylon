use waylon::{
    AudioConfig, Frontend, Result,
    features::{Compression, Framing, FrequencyScale},
};

#[test]
fn normalized_db_geometry_and_filterbank() -> Result<()> {
    let config = AudioConfig::efficientnet_v2_s();
    assert_eq!(config.sample_rate, 32_000);
    assert_eq!(config.window_samples(), 96_000);
    assert_eq!(config.padding(), [1024; 2]);
    assert_eq!(config.stft_frames(), 188);
    assert_eq!([config.n_bins, config.frames()], [224, 281]);
    assert_eq!(config.scale, FrequencyScale::Slaney);
    assert_eq!(config.compression, Compression::DbImage);
    assert_eq!(config.framing, Framing::Reflect);
    let json = serde_json::to_string(&config)?;
    assert!(json.contains("db-image"));
    assert_eq!(serde_json::from_str::<AudioConfig>(&json)?, config);
    let frontend = Frontend::new(config.clone())?;
    let weights = frontend.filterbank();
    assert_eq!(weights.len(), 128 * 1025);
    assert!((weights[4] - 0.02911794).abs() < 1e-8);
    assert_eq!(frontend.window()[1024], 1.0);
    assert!(frontend.window()[2047] > 0.0);

    for invalid in [
        AudioConfig {
            n_bins: 128,
            ..config.clone()
        },
        AudioConfig {
            sample_rate: 48_000,
            ..config.clone()
        },
        AudioConfig {
            hop_length: 0,
            ..config.clone()
        },
        AudioConfig {
            f_min: 0.0,
            ..config.clone()
        },
        AudioConfig {
            framing: Framing::Same,
            ..config
        },
    ] {
        assert!(Frontend::new(invalid).is_err());
    }
    Ok(())
}

#[test]
fn normalized_db_matches_independent_reference_on_edge_pulses() -> Result<()> {
    let config = AudioConfig::efficientnet_v2_s();
    let mut pulses = vec![0.0; config.window_samples()];
    let len = pulses.len();
    for (sample, value) in [
        (0, 0.5),
        (159, -0.75),
        (230, 0.25),
        (523, 1.0),
        (12_332, 0.5),
        (len - 330, 0.75),
        (len - 3, 0.25),
        (len - 1, -1.0),
    ] {
        pulses[sample] = value;
    }
    let frontend = Frontend::new(config)?;
    let image = frontend.extract(&pulses)?;
    assert_eq!(image.len(), 224 * 281);
    // The FP32 reference waveform graph uses a factorized 32 by 64 DFT.
    // These samples follow its Resize output, reordered into ascending frequency.
    for (band, frame, expected) in [
        (0, 0, 0.05740534),
        (10, 0, 0.070293695),
        (103, 0, 0.071441844),
        (223, 0, 0.057653513),
        (8, 1, 0.049766712),
        (101, 2, 0.076163895),
        (22, 36, 0.15475711),
        (47, 37, 0.1786181),
        (93, 38, 0.3111941),
        (91, 279, 0.123625614),
        (223, 280, 0.08628382),
    ] {
        let actual = image[band * 281 + frame];
        assert!(
            (actual - expected).abs() < 1e-5,
            "bin {band}, frame {frame}, value {actual}"
        );
    }
    assert_eq!(image[200], 1.0);
    Ok(())
}

#[test]
fn normalized_db_supports_other_durations_and_copes_with_silence() -> Result<()> {
    for (samples, columns) in [(2049, 6), (32_123, 94), (64_000, 187), (128_000, 375)] {
        let duration = samples as f32 / 32_000.;
        let config = AudioConfig {
            window_size: duration,
            stride: duration * 0.5,
            win_length: Some(2048),
            ..AudioConfig::efficientnet_v2_s()
        };
        assert_eq!(config.window_samples(), samples);
        assert_eq!(config.frames(), columns);
        let y = Frontend::new(config)?.extract(&[])?;
        assert_eq!(y.len(), 224 * columns);
        assert!(y.iter().all(|&x| x == 0.0));
    }
    Ok(())
}
