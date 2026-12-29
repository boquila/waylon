use std::{f32::consts::TAU, io::Cursor};

use base64::{Engine, engine::general_purpose::STANDARD};
use waylon::{
    Audio, AudioInfo, AudioSource, Classification, Detection, Embeddings, Prediction, Result,
    plot::plot_svg,
};

fn pixels(svg: &str) -> Result<(usize, Vec<u8>)> {
    let encoded = svg
        .split_once("data:image/png;base64,")
        .unwrap()
        .1
        .split('"')
        .next()
        .unwrap();
    let mut reader = png::Decoder::new(Cursor::new(STANDARD.decode(encoded)?)).read_info()?;
    let mut data = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut data)?;
    assert_eq!(info.color_type, png::ColorType::Indexed);
    assert_eq!(info.height, 257);
    Ok((info.width as usize, data))
}

fn event() -> Detection {
    Detection {
        class_id: 0,
        class_name: "a<&\"'β>\0".into(),
        confidence: 0.75,
        start_time: 0.25,
        end_time: 0.75,
        low_freq: 1000.0,
        high_freq: 3000.0,
    }
}

#[test]
fn boxes_and_peak_bins_follow_source_time_and_nyquist() -> Result<()> {
    // At 8 kHz, bins 64 and 192 contain 1 and 3 kHz. The model ran at 16 kHz.
    let samples = (0..8000)
        .map(|i| {
            let (frequency, gain) = if i < 4000 {
                (1000.0, 1.0)
            } else {
                (3000.0, 0.1)
            };
            gain * (TAU * frequency * i as f32 / 8000.0).sin()
        })
        .collect();
    let audio = Audio::new(samples, 8000)?;
    let info = AudioSource::from(&audio).visit_samples(16_000, |_| Ok(()))?;
    let prediction = Prediction::Detections(vec![event()]);
    let svg = plot_svg(&audio, info, &prediction)?;
    assert!(svg.contains(r#"x="311.000" y="171.000" width="450.000" height="170.000""#));
    assert!(svg.contains("a&lt;&amp;&quot;&apos;β&gt; "));
    assert!(!svg.contains('\0'));
    let (width, data) = pixels(&svg)?;
    // The highest frequency is at the top. A 10x amplitude difference is 20 dB.
    assert_eq!(data[(256 - 64) * width + width / 4], 60);
    assert_eq!(data[(256 - 192) * width + width * 3 / 4], 40);
    assert!(data[(256 - 192) * width + width / 4] < 10);
    Ok(())
}

#[test]
fn full_duration_streaming_is_independent_of_decoder_packet_sizes() -> Result<()> {
    let mut samples = vec![0.0; 96_000];
    samples[0] = 1.0;
    *samples.last_mut().unwrap() = 1.0;
    let audio = Audio::new(samples, 8000)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("A&B.wav");
    audio.write_wav(&path)?;
    let info = AudioSource::from(&path).inspect()?;
    let empty = Prediction::Detections(Vec::new());
    let svg = plot_svg(&path, info, &empty)?;
    assert!(svg.contains("A&amp;B.wav"));
    let (width, data) = pixels(&svg)?;
    assert_eq!(width, 900);
    assert!(data[0] > 50 && data[width - 1] > 50);
    assert_eq!(data[width / 2], 0);
    assert_eq!(pixels(&plot_svg(&audio, info, &empty)?)?.1, data);
    assert!(
        plot_svg(
            &audio,
            AudioInfo {
                source_samples: info.source_samples + 1,
                ..info
            },
            &empty
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn tiny_silent_clip_with_scores_embeddings_and_invalid_metadata() -> Result<()> {
    let audio = Audio::new(vec![0.0], 32_000)?;
    let info = AudioSource::from(&audio).inspect()?;
    let score = |class_id, confidence| Classification {
        class_id,
        confidence,
        class_name: format!("class-{class_id}"),
        start_time: 0.0,
        end_time: info.duration() as f32,
    };
    let items = vec![score(1, 0.4), score(0, 0.6), score(1, 0.9), score(2, 0.1)];
    for prediction in [
        Prediction::Tags(items.clone()),
        Prediction::Classifications(items),
    ] {
        let svg = plot_svg(&audio, info, &prediction)?;
        assert!(svg.contains("class-1 90.0%   ·   class-0 60.0%   ·   class-2 10.0%"));
        assert!(!svg.contains("class-1 40.0%"));
        let (width, data) = pixels(&svg)?;
        assert_eq!(width, 1);
        assert!(data.iter().all(|&p| p == 0));
    }
    let prediction = Prediction::Embeddings(Embeddings {
        audio_embedding: vec![0.0; 16],
        windows: vec![],
    });
    assert!(plot_svg(&audio, info, &prediction)?.contains("16-dimensional embedding"));
    assert!(plot_svg(&audio, AudioInfo::default(), &prediction).is_err());
    assert!(plot_svg(&audio, info, &Prediction::Detections(vec![event()])).is_err());
    Ok(())
}

#[test]
fn event_preview_keeps_the_strongest_even_when_they_arrive_last() -> Result<()> {
    let audio = Audio::new(vec![0.0; 8000], 8000)?;
    let info = AudioSource::from(&audio).inspect()?;
    let detections = (0..128)
        .map(|id| Detection {
            class_id: id,
            class_name: format!("event-{id}"),
            confidence: id as f32 / 128.0,
            ..event()
        })
        .collect();
    let svg = plot_svg(&audio, info, &Prediction::Detections(detections))?;
    assert!(svg.contains("Top 48 of 128 detections"));
    assert_eq!(svg.matches("<title>event-").count(), 48);
    assert!(svg.contains("<title>event-127 "));
    assert!(!svg.contains("<title>event-0 "));
    Ok(())
}
