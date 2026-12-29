use crate::{
    AudioConfig, Result,
    features::{Compression, FrequencyScale},
};
use anyhow::ensure;
use serde::{Deserialize, Serialize};

/// Partial overrides of the architecture or dataset frontend. Only the
/// window stride can change when reusing weights from a trained model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, clap::Args)]
#[serde(default, deny_unknown_fields)]
#[group(id = "audio_input", multiple = true)]
pub struct AudioOverrides {
    /// Resample input recordings to this rate in Hz.
    #[arg(long, hide_short_help = true, value_name = "HZ")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    /// Seconds per model input. Also sets stride unless supplied separately.
    #[arg(long, alias = "window", hide_short_help = true, value_name = "SECONDS")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_size: Option<f32>,
    /// Seconds between windows for detection, segmentation and pretraining.
    #[arg(long, hide_short_help = true, value_name = "SECONDS")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stride: Option<f32>,
    /// FFT size in samples.
    #[arg(long, hide_short_help = true)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_fft: Option<usize>,
    /// Length of the analysis window in samples, up to the FFT size.
    #[arg(long, hide_short_help = true)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub win_length: Option<usize>,
    /// Samples between analysis frames.
    #[arg(long, hide_short_help = true)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hop_length: Option<usize>,
    /// Number of frequency bands in the spectrogram.
    #[arg(long, alias = "bins", hide_short_help = true)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_bins: Option<usize>,
    /// Lowest frequency to analyze in Hz.
    #[arg(long, hide_short_help = true, value_name = "HZ")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f_min: Option<f32>,
    /// Highest frequency to analyze in Hz.
    #[arg(long, hide_short_help = true, value_name = "HZ")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f_max: Option<f32>,
    /// Spacing of spectrogram bands.
    #[arg(long, hide_short_help = true)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<FrequencyScale>,
    /// Spectrogram compression. Try pcen for variable background noise.
    #[arg(long, hide_short_help = true)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compression: Option<Compression>,
}

impl AudioOverrides {
    pub(super) fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Merge an explicit set of CLI options into saved training settings.
    pub fn update(&mut self, other: Self) {
        self.sample_rate = other.sample_rate.or(self.sample_rate);
        self.window_size = other.window_size.or(self.window_size);
        self.stride = other.stride.or(other.window_size).or(self.stride);
        self.n_fft = other.n_fft.or(self.n_fft);
        self.win_length = other.win_length.or(self.win_length);
        self.hop_length = other.hop_length.or(self.hop_length);
        self.n_bins = other.n_bins.or(self.n_bins);
        self.f_min = other.f_min.or(self.f_min);
        self.f_max = other.f_max.or(self.f_max);
        self.scale = other.scale.or(self.scale);
        self.compression = other.compression.or(self.compression);
    }

    /// Resolve and check the same input geometry for training and AutoBatch.
    pub fn resolve(&self, base: &AudioConfig, pretrained: bool) -> Result<AudioConfig> {
        let config = AudioConfig {
            sample_rate: self.sample_rate.unwrap_or(base.sample_rate),
            window_size: self.window_size.unwrap_or(base.window_size),
            stride: self.stride.or(self.window_size).unwrap_or(base.stride),
            n_fft: self.n_fft.unwrap_or(base.n_fft),
            win_length: self.win_length.or(base.win_length),
            hop_length: self.hop_length.unwrap_or(base.hop_length),
            n_bins: self.n_bins.unwrap_or(base.n_bins),
            f_min: self.f_min.unwrap_or(base.f_min),
            f_max: self.f_max.or(base.f_max),
            scale: self.scale.unwrap_or(base.scale),
            compression: self.compression.unwrap_or(base.compression),
            ..base.clone()
        };
        if pretrained {
            ensure!(
                config
                    == (AudioConfig {
                        stride: config.stride,
                        ..base.clone()
                    }),
                "pretrained weights require their original audio settings. Only --stride can change"
            );
        }
        config.validate()?;
        Ok(config)
    }
}
