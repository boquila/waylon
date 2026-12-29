//! PCEN on individual linear FFT bins before resizing the spectrogram.

use super::AudioConfig;

pub(super) fn process(config: &AudioConfig, mut input: Vec<f32>) -> Vec<f32> {
    let frames = config.stft_frames();
    let gain = config.pcen_coefficient();
    for band in input.chunks_exact_mut(frames) {
        // The reference frontend expects a 32-bit full-scale magnitude and
        // a zero initial state, so even the first frame receives gain control.
        let mut smooth = 0.0;
        for value in band.iter_mut() {
            let magnitude = *value * 2_147_483_648.0;
            smooth = gain * magnitude + (1.0 - gain) * smooth;
            *value =
                (2.0 + magnitude / (smooth + 1e-6).powf(0.98)).sqrt() - std::f32::consts::SQRT_2;
        }
        let mean = band.iter().sum::<f32>() / frames as f32;
        for value in band {
            *value = (*value - mean).max(0.0);
        }
    }

    // Bilinear sampling uses centers of the destination cells, matching
    // half-pixel interpolation with align_corners=false.
    let rows = axis(input.len() / frames, config.n_bins);
    let cols = axis(frames, config.frames());
    let mut output = Vec::with_capacity(rows.len() * cols.len());
    for (lo, hi, y) in rows {
        for &(left, right, x) in &cols {
            let interpolate = |row: usize| {
                let i = row * frames;
                (1.0 - x) * input[i + left] + x * input[i + right]
            };
            output.push((1.0 - y) * interpolate(lo) + y * interpolate(hi));
        }
    }
    output
}

fn axis(source: usize, target: usize) -> Vec<(usize, usize, f32)> {
    // Keep scale in the destination/source convention of ONNX Resize.
    // A rounded reciprocal shifts the interpolation of short impulses.
    let scale = target as f32 / source as f32;
    (0..target)
        .map(|i| {
            let position = (i as f32 + 0.5) / scale - 0.5;
            let first = position.floor() as usize;
            (first, (first + 1).min(source - 1), position - first as f32)
        })
        .collect()
}
