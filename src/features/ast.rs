//! [Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778) log filterbanks.
//! Match Kaldi's complete 25 ms frames and the published AudioSet normalization.

use super::{AudioConfig, Compression, Framing, FrequencyScale};
use crate::Result;
use anyhow::ensure;

const LENGTH: usize = 400;
const MEAN: f32 = -4.267_739_3;
const STD: f32 = 4.568_997_4;

impl AudioConfig {
    /// Ten seconds of 16 kHz audio as 128 bands by 1,024 time columns.
    /// Other durations pad the complete frame count to a multiple of 32.
    pub fn ast() -> Self {
        Self {
            window_size: 10.,
            stride: 10.,
            win_length: Some(LENGTH),
            n_bins: 128,
            f_min: 20.,
            compression: Compression::Kaldi,
            framing: Framing::Valid,
            ..Self::default()
        }
    }

    /// One second of 16 kHz audio as 64 bands by 128 time columns.
    pub fn ast_tiny() -> Self {
        Self {
            window_size: 1.,
            stride: 1.,
            n_bins: 64,
            ..Self::ast()
        }
    }
}

pub(super) fn validate(c: &AudioConfig) -> Result<()> {
    ensure!(
        c.sample_rate == 16_000
            && c.n_fft == 512
            && c.win_length == Some(LENGTH)
            && c.hop_length == 160
            && c.framing == Framing::Valid
            && c.scale == FrequencyScale::Mel
            && c.f_min == 20.
            && c.max_hz() == 8000.,
        "kaldi requires the AST frontend geometry"
    );
    Ok(())
}

pub(super) fn frames(c: &AudioConfig) -> usize {
    c.stft_frames().div_ceil(32).saturating_mul(32)
}

// Kaldi computes scalar bounds in double precision and forms the filter
// edges in single precision before evaluating each triangle.
pub(super) fn edges(c: &AudioConfig) -> Vec<f64> {
    let (low, high) = c.bounds();
    let step = ((high - low) / (c.n_bins + 1) as f64) as f32;
    (0..c.n_bins + 2)
        .map(|i| f64::from(low as f32 + i as f32 * step))
        .collect()
}

pub(super) fn frame(block: &[f32], window: &[f32], output: &mut [f32]) {
    // DC removal and pre-emphasis restart on every overlapping frame.
    let samples = &block[..LENGTH];
    let mean = (samples.iter().map(|&x| f64::from(x)).sum::<f64>() / LENGTH as f64) as f32;
    let mut previous = samples[0] - mean;
    for i in 0..LENGTH {
        let centered = samples[i] - mean;
        output[i] = (centered - 0.97 * previous) * window[i];
        previous = centered;
    }
    output[LENGTH..].fill(0.);
}

pub(super) fn normalize(energy: &mut [f32]) {
    for x in energy {
        *x = (x.max(f32::EPSILON).ln() - MEAN) / (2. * STD);
    }
}

pub(super) fn pad(config: &AudioConfig, input: &[f32], output: &mut [f32]) {
    let source = config.stft_frames();
    let width = config.frames();
    // The padding is a normalized zero log value, distinct from silence.
    for (row, band) in output
        .chunks_exact_mut(width)
        .zip(input.chunks_exact(source))
    {
        row[..source].copy_from_slice(band);
        row[source..].fill(-MEAN / (2. * STD));
    }
}
