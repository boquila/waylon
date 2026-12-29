//! Clip-normalized log-power images for three-head EfficientNetV2-S.

use super::{AudioConfig, Compression, Framing, FrequencyScale, denoise};
use crate::Result;
use anyhow::ensure;

pub(super) const MEL_BANDS: usize = 128;

impl AudioConfig {
    /// Three seconds of 32 kHz audio as a 224 by 281 normalized dB image.
    /// The duration and stride can be changed together for other clip lengths.
    pub fn efficientnet_v2_s() -> Self {
        Self {
            sample_rate: 32_000,
            window_size: 3.0,
            stride: 3.0,
            n_fft: 2048,
            win_length: None,
            hop_length: 512,
            n_bins: 224,
            f_min: 40.0,
            f_max: Some(15_000.0),
            scale: FrequencyScale::Slaney,
            compression: Compression::DbImage,
            framing: Framing::Reflect,
        }
    }
}

pub(super) fn validate(config: &AudioConfig) -> Result<()> {
    let expected = AudioConfig {
        window_size: config.window_size,
        stride: config.stride,
        ..AudioConfig::efficientnet_v2_s()
    };
    let mut actual = config.clone();
    if actual.win_length == Some(actual.n_fft) {
        actual.win_length = None;
    }
    ensure!(
        actual == expected,
        "db-image requires the EfficientNetV2-S frontend geometry"
    );
    Ok(())
}

pub(super) fn frames(config: &AudioConfig) -> usize {
    // Scale the unrounded number of hops by 1.5. Scaling the integer STFT
    // length would produce an extra column for many common clip lengths.
    config
        .window_samples()
        .saturating_mul(3)
        .checked_div(config.hop_length.saturating_mul(2))
        .unwrap_or_default()
}

pub(super) fn decibels(power: &mut [f32]) {
    for x in power {
        *x = 10.0 * (x.max(1e-10).ln() / std::f32::consts::LN_10);
    }
}

pub(super) fn normalize(config: &AudioConfig, mut input: Vec<f32>, output: &mut [f32]) {
    let frames = config.stft_frames();
    debug_assert_eq!(input.len(), MEL_BANDS * frames);

    // The clipping threshold is per clip and includes all 128 mel bands.
    let peak = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    // Drop one band at the bottom and two at the top. Normalize over the
    // retained bands only. Silence must produce a finite all-zero image.
    let retained = &mut input[frames..(MEL_BANDS - 2) * frames];
    let floor = peak - 100.0;
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    for x in retained.iter_mut() {
        *x = x.max(floor);
        low = low.min(*x);
        high = high.max(*x);
    }
    let range = (high - low).max(1e-10);
    for x in retained.iter_mut() {
        *x = (high - *x) / range;
    }

    // Keep frequency ascending. The encoder converts this single-channel
    // input to its internal descending, three-channel layout.
    denoise::resize_into(retained, frames, config.n_bins, output);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_sees_removed_edges_and_normalization_only_sees_retained_bands() {
        let config = AudioConfig::efficientnet_v2_s();
        let width = config.stft_frames();
        let mut power = vec![1e-3; MEL_BANDS * width];
        power[..width].fill(1e5);
        power[width..2 * width].fill(1e-8);
        power[(MEL_BANDS - 3) * width..(MEL_BANDS - 2) * width].fill(1.0);
        power[(MEL_BANDS - 2) * width..].fill(1e-9);
        // The discarded first band sets the floor at -50 dB. The retained
        // maximum is 0 dB. Interior bands at -30 dB therefore map to 0.6.
        decibels(&mut power);
        let mut image = vec![0.; config.n_bins * config.frames()];
        normalize(&config, power, &mut image);
        assert_eq!(image[0], 1.);
        assert!((image[image.len() / 2] - 0.6).abs() < 1e-6);
        assert_eq!(image[image.len() - 1], 0.);
    }
}
