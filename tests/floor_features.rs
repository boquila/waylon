use waylon::{
    AudioConfig, Frontend, Result,
    features::{Compression, Framing},
};

// Deterministic broadband signal with a short, louder interval.
fn signal(samples: usize) -> Vec<f32> {
    (0..samples as u32)
        .map(|i| {
            let x = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
            let x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
            let x = (x >> 22) ^ x;
            let gain = if (36_001..44_000).contains(&i) {
                0.75
            } else {
                1. / 256.
            };
            ((x >> 16) as f32 - 32768.) / 32768. * gain
        })
        .collect()
}

#[test]
fn clip_grid_matches_reference_pixels_in_ascending_frequency() -> Result<()> {
    let cfg = AudioConfig::yolo11();
    assert_eq!(cfg.window_samples(), 96_000);
    assert_eq!(cfg.stride_samples(), 48_000);
    assert_eq!(cfg.padding(), [250, 0]);
    assert_eq!((cfg.stft_frames(), cfg.frames()), (252, 256));
    let frontend = Frontend::new(cfg)?;
    let bank = frontend.filterbank();
    assert_eq!(bank[2 * 1025 + 5], 0.096_745_9);
    assert_eq!(bank[252 * 1025 + 921], 0.001_955_476);
    let audio = signal(96_000);
    let image = frontend.extract(&audio)?;
    assert_eq!(image.len(), 256 * 256);
    assert!(image.iter().all(|v| (0.0..=1.0).contains(v)));

    // Isolated waveform frontend in BirdBox v2.2.2's standalone graph,
    // before palette lookup, mapped to the four repeated time columns.
    for (band, frame, expected) in [
        (0, 0, 0.250_740_65),
        (1, 1, 0.015_324_402),
        (4, 40, 0.146_449_9),
        (23, 33, 0.129_359_44),
        (40, 62, 0.142_641),
        (80, 95, 1.),
        (255, 255, 0.057_108_46),
    ] {
        let value = image[band * 256 + frame];
        assert!((value - expected).abs() < 2e-6, "{band}, {frame}: {value}");
        assert_eq!((value * 256.) as u8, (expected * 256.) as u8);
    }
    for column in [32, 96, 160, 224] {
        assert!(
            image
                .as_chunks::<256>()
                .0
                .iter()
                .all(|row| row[column] == row[column - 1])
        );
    }
    let partial = frontend.extract(&audio[..36_000])?;
    assert!((partial[0] - 0.295_189_5).abs() < 2e-6);
    assert!((partial[80 * 256 + 95] - 0.163_154_3).abs() < 2e-6);
    assert_eq!(partial[255], 0.);
    Ok(())
}

#[test]
fn clip_preset_checks_geometry_but_allows_different_stride() -> Result<()> {
    let mut cfg = AudioConfig::yolo11();
    cfg.stride = 0.75;
    cfg.validate()?;
    cfg.hop_length += 1;
    assert!(cfg.validate().is_err());
    cfg.hop_length -= 1;
    cfg.compression = Compression::Log;
    assert!(cfg.validate().is_err());
    Ok(())
}

#[test]
fn ordinary_log_floor_keeps_geometry_and_ignores_padded_silence() -> Result<()> {
    let cfg = AudioConfig {
        compression: Compression::LogFloor,
        ..AudioConfig::default()
    };
    assert_eq!(cfg.frames(), 100);
    let frontend = Frontend::new(cfg)?;
    let silent = frontend.extract(&[])?;
    assert!(silent.iter().all(|&x| x == 3. / 48.));
    let mut audio = signal(4800);
    let reference = frontend.extract(&audio)?;
    assert_eq!(reference.len(), 64 * 100);
    audio.iter_mut().for_each(|x| *x *= 16.);
    audio.resize(16_000, 0.);
    let gained = frontend.extract(&audio)?;
    for (a, b) in gained.iter().zip(&reference) {
        assert!((a - b).abs() < 1e-6);
    }
    assert!(
        reference
            .as_chunks::<100>()
            .0
            .iter()
            .all(|row| row[99] == 0.)
    );

    let one = AudioConfig {
        window_size: 0.032,
        stride: 0.032,
        framing: Framing::Valid,
        ..frontend.config().clone()
    };
    assert_eq!(one.frames(), 1);
    let band = Frontend::new(one)?.extract(&signal(512))?;
    assert!(band.iter().all(|&x| x == 3. / 48.));
    Ok(())
}

#[test]
fn rolling_floor_tracks_overlap_and_drops_frames_older_than_a_minute() -> Result<()> {
    let frontend = Frontend::new(AudioConfig::yolo11())?;
    let mut rolling = frontend.rolling_floor()?;
    let audio = signal(96_000);
    let quiet: Vec<_> = audio.iter().map(|x| x / 128.).collect();
    assert_eq!(rolling.extract(0, &quiet)?, frontend.extract(&quiet)?);

    // The standalone graph sees 3 s of quiet audio, 57 s of silence and
    // the same 3 s at full level. Compare clips starting at 1.5 s and 60 s.
    let mut overlap = vec![0.; 96_000];
    overlap[..48_000].copy_from_slice(&quiet[48_000..]);
    let second = rolling.extract(48_000, &overlap)?;
    assert!((second[0] - 0.226_536_26).abs() < 2e-6);
    assert!((second[99 * 256 + 111] - 0.237_931_98).abs() < 2e-6);
    assert_eq!(second[255], 0.);

    // Advancing by a full clip still includes frames across clip boundaries.
    let silence = vec![0.; 96_000];
    for step in 1..20 {
        let image = rolling.extract(step * 96_000, &silence)?;
        assert_eq!(image[255], 0.);
    }
    let last = rolling.extract(60 * 32_000, &audio)?;
    assert!((last[0] - 0.254_126_9).abs() < 2e-6);
    assert!((last[23 * 256 + 33] - 0.139_025_57).abs() < 2e-6);
    assert!((last[255 * 256 + 255] - 0.058_053_285).abs() < 2e-6);
    Ok(())
}

#[test]
fn rolling_floor_checks_alignment_and_pads_short_inputs() -> Result<()> {
    assert!(
        Frontend::new(AudioConfig::default())?
            .rolling_floor()
            .is_err()
    );
    let frontend = Frontend::new(AudioConfig::yolo11())?;
    let mut rolling = frontend.rolling_floor()?;
    let silent = vec![0.; 96_000];
    assert!(rolling.extract(375, &silent).is_err());
    assert!(rolling.extract(0, &[f32::NAN]).is_err());
    let first = rolling.extract(0, &silent)?;
    assert!(first.iter().all(|&x| x == 3. / 48.));
    assert!(rolling.extract(0, &silent).is_err());
    assert!(rolling.extract(48_001, &silent).is_err());
    assert!(rolling.extract(96_375, &silent).is_err());
    assert_eq!(rolling.extract(48_000, &silent[..60_000])?, first);

    let short = signal(36_000);
    let image = frontend.rolling_floor()?.extract(0, &short)?;
    assert!((image[0] - 0.295_189_5).abs() < 2e-6);
    assert!(image.as_chunks::<256>().0.iter().all(|row| row[255] == 0.));
    Ok(())
}
