use crate::{
    AudioConfig, AudioInfo, AudioSource, Result,
    features::{Compression, hann},
};
use anyhow::ensure;
use base64::{Engine, engine::general_purpose::STANDARD};
use realfft::RealFftPlanner;

const FFT: usize = 512;
const BINS: usize = FFT / 2 + 1;
const MAX_COLUMNS: usize = 900;

// Each stop represents 10 dB, from -60 dB to the recording's peak.
pub(super) const COLORS: [[u8; 3]; 7] = [
    [11, 17, 43],
    [26, 34, 79],
    [63, 53, 121],
    [144, 58, 124],
    [223, 91, 83],
    [255, 177, 82],
    [255, 252, 183],
];

fn palette() -> Vec<u8> {
    let mut bytes = Vec::new();
    for pair in COLORS.windows(2) {
        for step in 0..10 {
            for (&a, &b) in pair[0].iter().zip(&pair[1]) {
                bytes.push(((u16::from(a) * (10 - step) + u16::from(b) * step + 5) / 10) as u8);
            }
        }
    }
    bytes.extend_from_slice(&COLORS[6]);
    bytes
}

/// Center a Hann window on each hop and retain peak power per displayed cell.
/// This preserves brief transients even when many frames map to one column.
pub(super) fn heatmap(source: AudioSource<'_>, info: AudioInfo) -> Result<String> {
    let length = (info.source_rate as usize / 40)
        .min(info.source_samples / 24)
        .clamp(16, FFT);
    let hop = (info.source_samples / 512).clamp(1, length / 4);
    let frames = info.source_samples.div_ceil(hop);
    let width = frames.min(MAX_COLUMNS);
    let mut power = vec![0.0_f32; width * BINS];
    let fft = RealFftPlanner::new().plan_fft_forward(FFT);
    let window = hann(&AudioConfig {
        n_fft: FFT,
        win_length: Some(length),
        compression: Compression::Decibels,
        ..Default::default()
    });
    let mut pcm = [0.0; FFT];
    let mut input = fft.make_input_vec();
    let mut bins = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let mut filled = (length - hop) / 2;
    let mut frame = 0;
    let mut feed = |mut samples: &[f32]| -> Result<()> {
        while !samples.is_empty() && frame < frames {
            let count = samples.len().min(length - filled);
            pcm[filled..filled + count].copy_from_slice(&samples[..count]);
            samples = &samples[count..];
            filled += count;
            if filled == length {
                for ((x, &sample), &weight) in input.iter_mut().zip(&pcm).zip(&window) {
                    *x = sample * weight;
                }
                fft.process_with_scratch(&mut input, &mut bins, &mut scratch)?;
                let column = (frame as u128 * width as u128 / frames as u128) as usize;
                for (row, bin) in bins.iter().rev().enumerate() {
                    let cell = &mut power[column + row * width];
                    let level = bin.norm_sqr();
                    ensure!(level.is_finite(), "non-finite spectrogram power");
                    *cell = cell.max(level);
                }
                frame += 1;
                pcm.copy_within(hop..length, 0);
                filled -= hop;
            }
        }
        Ok(())
    };
    let decoded = source.visit_samples(info.source_rate, &mut feed)?;
    ensure!(
        decoded.source_samples == info.source_samples && decoded.source_rate == info.source_rate,
        "recording length or sample rate changed since prediction"
    );
    feed(&[0.0; FFT])?;

    let peak = power.iter().copied().fold(0.0, f32::max);
    let pixels: Vec<u8> = power
        .into_iter()
        .map(|p| {
            if p == 0.0 {
                0
            } else {
                (60.0 + 10.0 * (p / peak).log10()).round().clamp(0.0, 60.0) as u8
            }
        })
        .collect();
    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, width as u32, BINS as u32);
    encoder.set_color(png::ColorType::Indexed);
    encoder.set_palette(palette());
    encoder.write_header()?.write_image_data(&pixels)?;
    Ok(STANDARD.encode(png))
}
