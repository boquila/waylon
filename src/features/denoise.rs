//! PCEN on individual linear FFT bins before resizing the spectrogram.

use super::AudioConfig;

pub(super) fn process(config: &AudioConfig, mut input: Vec<f32>, output: &mut [f32]) {
    let frames = config.stft_frames();
    let gain = config.pcen_coefficient();
    super::stft::each_band(&mut input, frames, |band| {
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
    });

    resize_into(&input, frames, config.n_bins, output);
}

/// Bilinear resampling on pixel centers with edge replication.
pub(super) fn resize_into(input: &[f32], frames: usize, target_rows: usize, output: &mut [f32]) {
    let target_cols = output.len() / target_rows;
    let rows = axis(input.len() / frames, target_rows);
    let cols = axis(frames, target_cols);
    // Neighboring source rows have opposite parity. Keep their horizontal
    // interpolations so adjacent target rows can reuse them.
    let mut cache = [vec![0.; target_cols], vec![0.; target_cols]];
    let mut indices = [usize::MAX; 2];
    for (dst, (lo, hi, y)) in output.chunks_exact_mut(target_cols).zip(rows) {
        for i in [lo, hi] {
            let slot = i % 2;
            if indices[slot] != i {
                let src = &input[i * frames..(i + 1) * frames];
                for (value, &(left, right, x)) in cache[slot].iter_mut().zip(&cols) {
                    *value = (1. - x) * src[left] + x * src[right];
                }
                indices[slot] = i;
            }
        }
        for ((value, &a), &b) in dst.iter_mut().zip(&cache[lo % 2]).zip(&cache[hi % 2]) {
            *value = (1. - y) * a + y * b;
        }
    }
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

    fn resize(input: &[f32], frames: usize, rows: usize, cols: usize) -> Vec<f32> {
        let mut output = vec![0.; rows * cols];
        resize_into(input, frames, rows, &mut output);
        output
    }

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
    fn cached_rows_match_direct_bilinear_interpolation() {
        for (height, width, rows, cols) in [(7, 11, 3, 5), (4, 3, 9, 8), (1, 5, 6, 9)] {
            let input: Vec<_> = (0..height * width)
                .map(|i| (i as f32 * 0.317).cos())
                .collect();
            let output = resize(&input, width, rows, cols);
            let mut values = output.into_iter();
            for (lo, hi, y) in axis(height, rows) {
                for (left, right, x) in axis(width, cols) {
                    let at = |i: usize| {
                        (1. - x) * input[i * width + left] + x * input[i * width + right]
                    };
                    let expected = (1. - y) * at(lo) + y * at(hi);
                    assert_eq!(values.next().unwrap().to_bits(), expected.to_bits());
                }
            }
            assert!(values.next().is_none());
        }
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
