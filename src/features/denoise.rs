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

    resize(&input, frames, config.n_bins, config.frames())
}

/// Bilinear resampling on pixel centers with edge replication.
pub(super) fn resize(
    input: &[f32],
    frames: usize,
    target_rows: usize,
    target_cols: usize,
) -> Vec<f32> {
    let rows = axis(input.len() / frames, target_rows);
    let cols = axis(frames, target_cols);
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
            let position = ((i as f32 + 0.5) / scale - 0.5).clamp(0.0, (source - 1) as f32);
            let first = position.floor() as usize;
            (first, (first + 1).min(source - 1), position - first as f32)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_centers_clamp_to_source_edges_during_expansion() {
        assert_eq!(
            resize(&[1., 2., 3., 4.], 2, 4, 4),
            [
                1., 1.25, 1.75, 2., 1.5, 1.75, 2.25, 2.5, 2.5, 2.75, 3.25, 3.5, 3., 3.25, 3.75, 4.
            ]
        );
    }

    #[test]
    fn net2d_uses_half_pixel_centers_for_both_axes() {
        let config = AudioConfig::net2d();
        let frames = config.stft_frames();
        let rows = 220; // 10 to 120 kHz at 500 Hz per FFT bin.
        let source: Vec<_> = (0..frames * rows)
            .map(|k| (k % frames) as f32 + (k / frames) as f32)
            .collect();
        let resized = resize(&source, frames, config.n_bins, config.frames());
        assert_eq!(resized.len(), 128 * 500);
        for (f, t) in [(0, 0), (1, 35), (64, 250), (127, 499)] {
            let y = (f as f32 + 0.5) * 220. / 128. - 0.5;
            let x = (t as f32 + 0.5) * 1001. / 500. - 0.5;
            assert!((resized[f * 500 + t] - (x + y)).abs() < 0.00025);
        }
    }
}
