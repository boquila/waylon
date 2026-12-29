use std::borrow::Cow;
use std::f32::consts::TAU;
use std::io::Cursor;

use waylon::Result;
use waylon::audio::{Audio, AudioSource, is_audio_path};
use waylon::features::{AudioConfig, Compression, Framing, FrequencyScale, Frontend};

#[test]
fn decode_stereo_pcm_and_roundtrip_float_wav() -> Result<()> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 384_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut buffer = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut buffer, spec)?;
    for sample in [-16_384_i16, 16_384, 16_384, 8192, -32_768, 0] {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    let encoded = buffer.into_inner();
    let audio = Audio::from_bytes(&encoded)?;
    assert_eq!(audio.sample_rate, 384_000);
    assert_eq!(audio.samples, [0.0, 0.375, -0.5]);
    assert_eq!(AudioSource::from(encoded).decode()?.as_ref(), &audio);
    assert!(matches!(
        AudioSource::from(&audio).decode()?,
        Cow::Borrowed(_)
    ));

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("test.WAV");
    audio.write_wav(&path)?;
    assert!(is_audio_path(&path));
    assert!(!is_audio_path("recording.wav.json"));
    assert_eq!(AudioSource::from(&path).decode()?.as_ref(), &audio);
    assert_eq!(Audio::from_bytes(&std::fs::read(path)?)?, audio);
    Ok(())
}

#[test]
fn invalid_audio_fails_early() -> Result<()> {
    assert!(Audio::from_bytes(b"not a recording").is_err());
    assert!(Audio::new(vec![], 16_000).is_err());
    assert!(Audio::new(vec![f32::NAN], 16_000).is_err());
    assert!(Audio::new(vec![0.0], 0).is_err());
    let audio = Audio::new(vec![0.0], 16_000)?;
    assert!(audio.resample(0).is_err());
    assert!(audio.windows(0, 1).is_err());
    assert!(audio.windows(4, 0).is_err());
    assert!(audio.windows(4, 5).is_err());
    Ok(())
}

#[test]
fn truncated_pcm_is_rejected_by_decoding_and_streaming_inspection() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("short.wav");
    Audio::new(vec![0.1; 5120], 16_000)?.write_wav(&path)?;
    let bytes = std::fs::read(&path)?;
    for missing in [1, 4, 10_000] {
        let short = &bytes[..bytes.len() - missing];
        std::fs::write(&path, short)?;
        assert!(Audio::from_bytes(short).is_err());
        let error = AudioSource::from(&path).inspect().unwrap_err();
        assert!(format!("{error:#}").contains("truncated PCM"));
        assert!(
            AudioSource::from(short)
                .visit_windows(8000, 512, 512, |_| Ok(()))
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn aiff_sound_chunk_header_is_excluded_from_the_frame_count() -> Result<()> {
    // Mono signed 16-bit AIFF at 44.1 kHz. SSND includes eight bytes of
    // offset and block-size information ahead of the four PCM frames.
    let bytes = b"FORM\0\0\0\x36AIFFCOMM\0\0\0\x12\0\x01\0\0\0\x04\0\x10\
                  \x40\x0e\xac\x44\0\0\0\0\0\0SSND\0\0\0\x10\
                  \0\0\0\0\0\0\0\0\0\0\x40\0\x80\0\x20\0";
    let audio = Audio::from_bytes(bytes)?;
    assert_eq!(audio.sample_rate, 44_100);
    assert_eq!(audio.samples, [0.0, 0.5, -1.0, 0.25]);
    // Chunks after SSND must not become four extra PCM samples.
    let mut tagged = bytes.to_vec();
    tagged.extend_from_slice(b"ANNO\0\0\0\x04Test");
    tagged[7] += 12;
    assert_eq!(Audio::from_bytes(&tagged)?, audio);
    tagged[28..38].fill(0);
    let error = AudioSource::from(&tagged).inspect().unwrap_err();
    assert!(error.to_string().contains("sample rate"), "{error}");
    Ok(())
}

#[test]
fn codec_padding_never_reaches_resampling_or_windowing() -> Result<()> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    // FFmpeg -f lavfi -i anullsrc=r=16000:cl=mono -af atrim=end_sample=5000
    // -c:a libvorbis -flags:a +bitexact -fflags +bitexact short.ogg
    let vorbis = include_bytes!("fixtures/short.ogg");
    // Same command with end_sample=55 and -c:a adpcm_ima_wav -block_size 32.
    let ima = STANDARD.decode(concat!(
        "UklGRlQAAABXQVZFZm10IBQAAAARAAEAgD4AAIA+AAAgAAQAAgA5AGZhY3QEAAAA",
        "NwAAAGRhdGEgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
    ))?;
    for (bytes, count) in [(vorbis.as_slice(), 5000), (ima.as_slice(), 55)] {
        assert_eq!(Audio::from_bytes(bytes)?.samples.len(), count);
        let mut lengths = vec![];
        let info = AudioSource::from(bytes).visit_windows(32_000, count * 2, count * 2, |w| {
            lengths.push(w.valid_samples);
            Ok(())
        })?;
        assert_eq!(info.source_samples, count);
        assert_eq!(lengths, [2 * count]);
    }
    Ok(())
}

#[test]
fn flac_checks_known_streaminfo_totals_after_complete_blocks() -> Result<()> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    // Five silent FLAC frames. Same source as short.ogg, with
    // -c:a flac -flags:a +bitexact -fflags +bitexact -metadata_header_padding 0.
    let mut bytes = STANDARD.decode(concat!(
        "ZkxhQwAAACIEgASAAAALAAANA+gA8AAAE4i4XW+570Jg3PHOChsL/4DThAAADgYAAABmZm1wZWcAAAAA",
        "//g1CAADAAAAakT/+DUIAQQAAAAGPP/4NQgCDQAAALK0//g1CAMKAAAA3sz/+HUIBAGH1QAAAKiX",
    ))?;
    assert_eq!(Audio::from_bytes(&bytes)?.samples.len(), 5000);
    bytes.truncate(bytes.len() - 13);
    let error = AudioSource::from(&bytes).inspect().unwrap_err();
    assert!(
        error.to_string().contains("expected 5000 frames"),
        "{error}"
    );
    // Zero in the low 36 bits of STREAMINFO's packed field means unknown.
    bytes[21] &= 0xf0;
    bytes[22..26].fill(0);
    assert_eq!(AudioSource::from(&bytes).inspect()?.samples, 4 * 1152);
    Ok(())
}

#[test]
fn overlapping_windows_stop_at_first_full_coverage() -> Result<()> {
    for length in 1..=31 {
        let audio = Audio::new((1..=length).map(|i| i as f32).collect(), 16_000)?;
        for size in 1..=11 {
            for stride in 1..=size {
                let windows = audio.windows(size, stride)?;
                let count = windows.len();
                let mut covered = 0;
                for (i, w) in windows.enumerate() {
                    assert!(covered < length);
                    assert_eq!(w.start_sample, i * stride);
                    assert_eq!(w.samples.len(), size);
                    assert_eq!(w.valid_samples, size.min(length - w.start_sample));
                    covered = w.start_sample + w.valid_samples;
                    assert_eq!(
                        &w.samples[..w.valid_samples],
                        &audio.samples[w.start_sample..covered]
                    );
                    if w.valid_samples != size {
                        assert_eq!(i + 1, count);
                        assert!(w.samples[w.valid_samples..].iter().all(|v| *v == 0.0));
                    } else {
                        assert!(matches!(w.samples, Cow::Borrowed(_)));
                    }
                }
                assert_eq!(covered, length);
            }
        }
    }
    Ok(())
}

#[test]
fn resampling_compensates_delay_and_flushes_the_last_block() -> Result<()> {
    for (input, output, length) in [
        (16_000, 32_000, 1),
        (16_000, 32_000, 513),
        (48_000, 16_000, 1536),
        (44_100, 32_000, 8821),
        (384_000, 256_000, 3841),
    ] {
        let mut samples = vec![0.0; length];
        samples[length - 1] = 1.0;
        let audio = Audio::new(samples, input)?;
        assert_eq!(audio.resample(input)?, audio);
        let resampled = audio.resample(output)?;
        assert_eq!(
            resampled.samples.len(),
            (length * output as usize).div_ceil(input as usize)
        );
        let peak = resampled
            .samples
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert!(
            *peak.1 > 0.05,
            "missing final pulse for {input} -> {output}"
        );
        let expected = (length - 1) as f64 * f64::from(output) / f64::from(input);
        assert!((peak.0 as f64 - expected).abs() <= 1.0);
    }
    Ok(())
}

#[test]
fn streamed_windows_match_whole_recordings_and_preserve_original_times() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("input.wav");
    for (input, output, length, size, stride) in [
        (16_000, 16_000, 1, 128, 1),
        (16_000, 16_000, 5120, 1024, 512),
        (16_000, 16_000, 5121, 1024, 512),
        (16_000, 32_000, 2304, 512, 512),
        (48_000, 16_000, 3071, 1024, 1),
        (44_100, 32_000, 23_114, 2048, 63),
        (500_000, 256_000, 30_005, 1000, 707),
    ] {
        let samples = (0..length)
            .map(|i| (i * 193 % 503) as f32 / 256.0 - 1.0)
            .collect();
        let audio = Audio::new(samples, input)?;
        audio.write_wav(&path)?;
        let encoded = std::fs::read(&path)?;
        let expected = audio.resample(output)?;
        let original = AudioSource::from(&path).inspect()?;
        assert_eq!(original.source_rate, input);
        assert_eq!(original.source_samples, length);
        assert_eq!(original.duration(), audio.duration());
        for source in [
            AudioSource::from(&path),
            AudioSource::from(&encoded),
            AudioSource::from(encoded.clone()),
            AudioSource::from(&audio),
            AudioSource::from((&audio.samples, input)),
        ] {
            let mut eager = expected.windows(size, stride)?;
            let info = source.visit_windows(output, size, stride, |w| {
                let reference = eager.next().expect("unexpected extra window");
                assert_eq!(w.start_sample, reference.start_sample);
                assert_eq!(w.valid_samples, reference.valid_samples);
                assert_eq!(w.samples, reference.samples.as_ref());
                assert_eq!(w.source_rate, input);
                assert_eq!(w.start_time, w.start_sample as f32 / output as f32);
                let end = (w.start_sample + w.valid_samples) as f32 / output as f32;
                assert_eq!(w.end_time, end.min(audio.duration() as f32));
                Ok(())
            })?;
            assert_eq!(eager.len(), 0);
            assert_eq!(info.source_samples, length);
            assert_eq!(info.sample_rate, output);
            assert_eq!(info.samples, expected.samples.len());
        }
    }
    Ok(())
}

#[test]
fn resampling_sessions_do_not_share_filter_history() -> Result<()> {
    let loud = Audio::new(vec![1.; 900], 44_100)?;
    let silent = Audio::new(vec![0.; 900], 44_100)?;
    let original = loud.resample(16_000)?;
    let mut again = Vec::new();
    AudioSource::from(&loud).visit_samples(16_000, |chunk| {
        let inner = silent.resample(16_000)?;
        assert!(inner.samples.iter().all(|&sample| sample == 0.));
        again.extend_from_slice(chunk);
        Ok(())
    })?;
    assert_eq!(again, original.samples);
    assert!(
        silent
            .resample(16_000)?
            .samples
            .into_iter()
            .all(|s| s == 0.)
    );
    assert_eq!(loud.resample(16_000)?, original);
    Ok(())
}

#[test]
fn borrowed_pcm_uses_the_original_storage_and_validates_before_delivery() -> Result<()> {
    let pcm = [0.1, 0.2, 0.3, 0.4];
    let mut count = 0;
    AudioSource::from((&pcm, 16000)).visit_windows(16000, 2, 2, |window| {
        assert_eq!(window.samples.as_ptr(), pcm[count..].as_ptr());
        count += 2;
        Ok(())
    })?;
    assert_eq!(count, pcm.len());
    let decoded = AudioSource::mono(&pcm, 16000).decode()?;
    assert_eq!(decoded, AudioSource::from((pcm.to_vec(), 16000)).decode()?);
    for (samples, rate) in [
        (&[][..], 16000),
        (&pcm[..], 0),
        (&[0., f32::NAN][..], 16000),
    ] {
        let source = AudioSource::from((samples, rate));
        assert!(
            source
                .visit_windows(rate, 1, 1, |_| panic!("invalid PCM delivered"))
                .is_err()
        );
        assert!(AudioSource::mono(samples, rate).inspect().is_err());
    }
    Ok(())
}

#[test]
fn long_borrowed_recordings_stream_blocks_and_stop_on_visitor_errors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("large.wav");
    let audio = Audio::new(pulses(275_791), 44_100)?;
    audio.write_wav(&path)?;
    let mut bytes = std::fs::read(&path)?;
    assert!(bytes.len() > 1024 * 1024);
    let mut samples = Vec::new();
    let mut blocks = 0;
    let info = AudioSource::from(&bytes).visit_samples(16_000, |chunk| {
        assert!(!chunk.is_empty());
        samples.extend_from_slice(chunk);
        blocks += 1;
        Ok(())
    })?;
    assert!(blocks > 1);
    assert_eq!(samples, audio.resample(16_000)?.samples);
    assert_eq!(info.samples, samples.len());

    // A bad frame in a later packet is discovered only when it is reached.
    // An early visitor error must take precedence and release the reader.
    bytes
        .last_chunk_mut::<4>()
        .unwrap()
        .copy_from_slice(&f32::NAN.to_le_bytes());
    let mut calls = 0;
    let result = AudioSource::from(&bytes).visit_windows(16_000, 2048, 1024, |_| {
        calls += 1;
        anyhow::bail!("stop after one window")
    });
    assert_eq!(calls, 1);
    assert_eq!(result.unwrap_err().to_string(), "stop after one window");
    assert!(AudioSource::from(bytes).inspect().is_err());
    Ok(())
}

#[test]
fn downsampling_rejects_above_nyquist_tones() -> Result<()> {
    fn rms(hz: f32) -> Result<f32> {
        let samples = (0..12_000)
            .map(|i| (TAU * hz * i as f32 / 48_000.0).sin())
            .collect();
        let audio = Audio::new(samples, 48_000)?.resample(16_000)?;
        let interior = &audio.samples[512..3488];
        Ok((interior.iter().map(|x| x * x).sum::<f32>() / interior.len() as f32).sqrt())
    }
    assert!((rms(2000.0)? - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01);
    assert!(rms(12_000.0)? < 0.001);
    Ok(())
}

#[test]
fn partial_configs_inherit_defaults_and_invalid_geometry_is_rejected() -> Result<()> {
    let audio: AudioConfig = serde_yaml::from_str("window_size: 0.32\nstride: 0.16\nn_bins: 32")?;
    assert_eq!(audio.frames(), 32);
    assert_eq!(audio.window_samples(), 5120);
    assert_eq!(audio.stride_samples(), 2560);
    assert!(serde_yaml::from_str::<AudioConfig>("nr_bins: 64").is_err());
    for bad in [
        AudioConfig {
            sample_rate: 0,
            ..audio.clone()
        },
        AudioConfig {
            f_max: Some(9000.0),
            ..audio.clone()
        },
        AudioConfig {
            f_min: f32::NAN,
            ..audio.clone()
        },
        AudioConfig {
            hop_length: 0,
            ..audio.clone()
        },
        AudioConfig {
            win_length: Some(1024),
            ..audio.clone()
        },
        AudioConfig {
            n_bins: usize::MAX,
            ..audio.clone()
        },
        AudioConfig {
            n_fft: 17,
            ..audio.clone()
        },
        AudioConfig {
            stride: 0.5,
            ..audio.clone()
        },
        AudioConfig {
            window_size: f32::INFINITY,
            ..audio.clone()
        },
        AudioConfig {
            window_size: 0.01,
            stride: 0.01,
            framing: Framing::Reflect,
            ..audio.clone()
        },
    ] {
        assert!(Frontend::new(bad).is_err());
    }
    let frontend = Frontend::new(audio.clone())?;
    assert!(
        frontend
            .extract(&vec![0.0; audio.window_samples() + 1])
            .is_err()
    );
    assert!(frontend.extract(&[f32::INFINITY]).is_err());
    assert_eq!(frontend.extract(&[1.0])?, frontend.extract(&[1.0, 0.0])?);
    Ok(())
}

#[test]
fn frequency_edges_roundtrip_and_clip_to_the_model_band() {
    for scale in [
        FrequencyScale::Linear,
        FrequencyScale::Mel,
        FrequencyScale::Slaney,
    ] {
        let audio = AudioConfig {
            sample_rate: 256_000,
            f_min: 60.0,
            f_max: Some(120_000.0),
            scale,
            ..Default::default()
        };
        assert_eq!(audio.hz_to_unit(0.0), 0.0);
        assert_eq!(audio.hz_to_unit(130_000.0), 1.0);
        assert_eq!(audio.unit_to_hz(-0.02), 60.0);
        assert_eq!(audio.unit_to_hz(1.02), 120_000.0);
        for hz in [62.5, 800.0, 1000.0, 16_000.0, 75_000.0, 118_000.0] {
            assert!((audio.unit_to_hz(audio.hz_to_unit(hz)) - hz).abs() < 0.05);
        }
    }
}

fn pulses(length: usize) -> Vec<f32> {
    let mut x = vec![0.0; length];
    for (i, value) in [
        (0, 0.5),
        (159, -0.75),
        (230, 0.25),
        (523, 1.0),
        (12_332, 0.5),
        (length - 330, 0.75),
        (length - 3, 0.25),
        (length - 1, -1.0),
    ] {
        x[i] = value;
    }
    x
}

#[test]
fn b3_reference_values_cover_both_padding_edges_and_filterbank() -> Result<()> {
    let config = AudioConfig::efficientnet_b3();
    assert_eq!(config.padding(), [160, 544]);
    let frontend = Frontend::new(config)?;
    assert!((frontend.window().iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!(frontend.window()[640..].iter().all(|&x| x == 0.0));
    let y = frontend.extract(&pulses(160_000))?;
    assert_eq!(y.len(), 128 * 500);
    // Independent waveform-to-spectrogram ONNX inference on the pulses above.
    for (f, t, expected) in [
        (0, 0, -0.70640236),
        (6, 0, -0.66456884),
        (67, 0, -0.51882243),
        (120, 0, -0.3693676),
        (1, 1, -0.5999766),
        (82, 2, -0.74418294),
        (22, 38, -0.6460151),
        (91, 498, -0.4994018),
        (127, 499, -0.40507728),
    ] {
        assert!(
            (y[f * 500 + t] - expected).abs() < 1e-5,
            "bin {f}, frame {t}"
        );
    }
    Ok(())
}

#[test]
fn cnn6_reference_values_cover_reflection_power_and_slaney_filters() -> Result<()> {
    let config = AudioConfig::cnn6();
    assert_eq!(config.padding(), [512, 512]);
    let frontend = Frontend::new(config)?;
    let y = frontend.extract(&pulses(320_000))?;
    assert_eq!(y.len(), 64 * 1001);
    // NumPy rFFT with periodic Hann and the reference checkpoint's mel matrix.
    for (f, t, expected) in [
        (0, 0, -11.903375),
        (6, 0, -22.567255),
        (37, 0, -15.750626),
        (63, 0, -15.029485),
        (1, 1, -15.670155),
        (42, 2, -16.09383),
        (22, 38, -23.527231),
        (31, 999, -17.17183),
        (63, 1000, -16.634626),
    ] {
        assert!(
            (y[f * 1001 + t] - expected).abs() < 1e-4,
            "bin {f}, frame {t}"
        );
    }
    assert_eq!(y[500], -100.0);
    Ok(())
}

#[test]
fn net2d_reference_values_cover_denoising_and_resizing() -> Result<()> {
    let config = AudioConfig::net2d();
    assert_eq!(config.padding(), [256, 256]);
    assert_eq!(config.stft_frames(), 1001);
    assert_eq!(config.frames(), 500);
    assert!((config.pcen_coefficient() - 0.048765622).abs() < 1e-8);
    let mut overlap = config.clone();
    overlap.stride = 0.25;
    overlap.validate()?;
    overlap.hop_length = 256;
    assert!(overlap.validate().is_err());
    let frontend = Frontend::new(config)?;
    let filters = frontend.filterbank();
    assert_eq!(filters.len(), 220 * 257);
    for (i, row) in filters.as_chunks::<257>().0.iter().enumerate() {
        assert_eq!(row[20 + i], 1.0);
        assert_eq!(row.iter().sum::<f32>(), 1.0);
    }
    let features = frontend.extract(&pulses(128_000))?;
    assert_eq!(features.len(), 128 * 500);
    assert!(features.iter().all(|v| *v >= 0.0));
    // Independent waveform ONNX graph, after half-pixel bilinear resampling.
    for (f, t, expected) in [
        (0, 0, 3.5683618),
        (6, 0, 3.5045223),
        (67, 0, 3.7571893),
        (120, 0, 3.6021485),
        (1, 1, 1.790641),
        (82, 2, 1.6742941),
        (22, 48, 2.749401),
        (91, 498, 3.0717847),
        (127, 499, 1.4886472),
    ] {
        assert!(
            (features[f * 500 + t] - expected).abs() < 5e-5,
            "bin {f}, frame {t}"
        );
    }
    assert!(frontend.extract(&[0.0])?.iter().all(|v| *v == 0.0));
    Ok(())
}

#[test]
fn pcen_emphasizes_onsets_and_resets_state_per_window() -> Result<()> {
    let config = AudioConfig {
        scale: FrequencyScale::Linear,
        compression: Compression::Pcen,
        ..Default::default()
    };
    let frontend = Frontend::new(config)?;
    let mut samples = vec![0.0; 16_000];
    for (i, x) in samples[4000..].iter_mut().enumerate() {
        *x = (TAU * i as f32 / 8.0).sin();
    }
    let y = frontend.extract(&samples)?;
    let band = &y[15 * 100..16 * 100];
    assert_eq!(band[20], 0.0);
    assert!(band[25] > 4.0 * band[90]);
    assert!(band[90] > 0.0);
    assert!(frontend.extract(&[0.0])?.iter().all(|&v| v == 0.0));
    assert_eq!(y, frontend.extract(&samples)?);
    Ok(())
}

// Three silent AAC-LC packets. Generated offline with FFmpeg:
// -f lavfi -i anullsrc=r=16000:cl=mono -af atrim=end_sample=1111
// -c:a aac -flags:a +bitexact -fflags +bitexact clip.m4a
#[test]
fn m4a_removes_encoder_priming_and_rounds_the_tail_to_media_samples() -> Result<()> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let encoded = STANDARD.decode(concat!(
        "AAAAHGZ0eXBNNEEgAAACAE00QSBpc29taXNvMgAAAAhmcmVlAAAAFG1kYXQBGCAHARggBwEYIAcAAALWbW9vdgAA",
        "AGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAAAEYAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAA",
        "AAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAiV0cmFrAAAAXHRraGQAAAADAAAAAAAA",
        "AAAAAAABAAAAAAAAAEYAAAAAAAAAAAAAAAEBAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAA",
        "AAAAAAAAAAAAAAAkZWR0cwAAABxlbHN0AAAAAAAAAAEAAABGAAAEAAABAAAAAAGdbWRpYQAAACBtZGhkAAAAAAAA",
        "AAAAAAAAAAA+gAAACFdVxAAAAAAALWhkbHIAAAAAAAAAAHNvdW4AAAAAAAAAAAAAAABTb3VuZEhhbmRsZXIAAAAB",
        "SG1pbmYAAAAQc21oZAAAAAAAAAAAAAAAJGRpbmYAAAAcZHJlZgAAAAAAAAABAAAADHVybCAAAAABAAABDHN0YmwA",
        "AABqc3RzZAAAAAAAAAABAAAAWm1wNGEAAAAAAAAAAQAAAAAAAAAAAAEAEAAAAAA+gAAAAAAANmVzZHMAAAAAA4CA",
        "gCUAAQAEgICAF0AVAAAAAAENiAAAAs8FgICABRQIVuUABoCAgAECAAAAIHN0dHMAAAAAAAAAAgAAAAIAAAQAAAAA",
        "AQAAAFcAAAAcc3RzYwAAAAAAAAABAAAAAQAAAAMAAAABAAAAFHN0c3oAAAAAAAAABAAAAAMAAAAUc3RjbwAAAAAA",
        "AAABAAAALAAAABpzZ3BkAQAAAHJvbGwAAAACAAAAAf//AAAAHHNiZ3AAAAAAcm9sbAAAAAEAAAADAAAAAQAAAD11",
        "ZHRhAAAANW1ldGEAAAAAAAAAIWhkbHIAAAAAAAAAAG1kaXJhcHBsAAAAAAAAAAAAAAAACGlsc3Q=",
    ))?;
    // The movie duration rounds to 70 ms (1120 samples). Media timing gives
    // 2135 samples, including the first 1024 samples of encoder delay.
    let audio = Audio::from_bytes(&encoded)?;
    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.samples, vec![0.; 1111]);
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("clip.m4a");
    std::fs::write(&path, &encoded)?;
    let source = AudioSource::from(&path);
    let mut valid = Vec::new();
    let info = source.visit_windows(16_000, 1024, 1024, |window| {
        valid.push(window.valid_samples);
        Ok(())
    })?;
    assert_eq!(valid, [1024, 87]);
    assert_eq!(info.source_samples, 1111);
    assert_eq!(Audio::from_vec(encoded.clone())?, audio);

    // High-rate AAC can advertise half the decoded rate in the MP4 sample entry.
    let mut altered = encoded;
    let entry = altered.windows(4).position(|w| w == b"mp4a").unwrap() + 28;
    altered[entry..entry + 2].copy_from_slice(&8000u16.to_be_bytes());
    assert_eq!(Audio::from_bytes(&altered)?, audio);
    let scale = altered.windows(4).position(|w| w == b"mdhd").unwrap() + 16;
    altered[scale..scale + 4].fill(0);
    assert!(Audio::from_bytes(&altered).is_err());

    // Remuxing the same packets to ADTS removes the timing metadata.
    let adts = STANDARD.decode("//FgQAF//AEYIAf/8WBAAX/8ARggB//xYEABf/wBGCAH")?;
    assert_eq!(Audio::from_bytes(&adts)?.samples.len(), 3 * 1024);
    Ok(())
}
