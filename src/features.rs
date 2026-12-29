//! Short-time Fourier analysis and frequency-band features shared by every task.
//!
//! The feature layout is frequency-major `[bins, frames]`. Row 0 has the lowest
//! frequencies. Time advances from left to right with a fixed hop in samples.

use std::sync::Arc;

use anyhow::ensure;
use realfft::{RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};

use crate::Result;

mod denoise;
mod v2;

/// Spacing and shape of analysis filters.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum FrequencyScale {
    /// Triangles in HTK mel coordinates.
    Mel,
    /// Slaney mel spacing, triangles in Hz, normalized by area.
    Slaney,
    /// Equal spacing in Hz, useful for ultrasonic signals.
    Linear,
}

impl FrequencyScale {
    fn scale(self, hz: f64) -> f64 {
        match self {
            Self::Linear => hz,
            Self::Mel => 1127.0 * (hz / 700.0).ln_1p(),
            Self::Slaney if hz <= 1000.0 => 0.015 * hz,
            Self::Slaney => 15.0 + 27.0 * (hz / 1000.0).ln() / 6.4_f64.ln(),
        }
    }

    fn unscale(self, value: f64) -> f64 {
        match self {
            Self::Linear => value,
            Self::Mel => 700.0 * (value / 1127.0).exp_m1(),
            Self::Slaney if value <= 15.0 => value / 0.015,
            Self::Slaney => 1000.0 * (6.4_f64.ln() * (value - 15.0) / 27.0).exp(),
        }
    }
}

/// Dynamic range compression applied after pooling FFT bins.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum Compression {
    /// Scaled natural logarithm of band magnitude with a floor at 1e-5.
    Log,
    /// Power in dB relative to 1, with a floor at -100 dB.
    Decibels,
    /// Per-channel energy normalization with a 400 ms smoothing time.
    Pcen,
    /// Full-resolution FFT crop, PCEN, background removal and resampling.
    PcenDenoise,
    /// Resize and normalize power in dB for an image-pretrained encoder.
    DbImage,
}

/// Window placement and edge treatment.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum Framing {
    /// Split the zero padding needed for a whole number of hops between both ends.
    Same,
    /// Center the first frame on sample zero and reflect at both boundaries.
    Reflect,
}

/// Audio geometry and feature extraction settings persisted with the model.
///
/// Unspecified fields in YAML or JSON inherit [`AudioConfig::default`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AudioConfig {
    /// Mono waveform sampling rate in Hz.
    pub sample_rate: u32,
    /// Duration in seconds of each fixed-size model input.
    pub window_size: f32,
    /// Distance between consecutive model inputs, in seconds.
    pub stride: f32,
    /// Number of FFT points per analysis frame.
    pub n_fft: usize,
    /// Hann window length in samples. Defaults to `n_fft`.
    pub win_length: Option<usize>,
    /// Distance in samples between consecutive FFT frames.
    pub hop_length: usize,
    /// Number of output bands.
    pub n_bins: usize,
    /// Low edge of the frequency range in Hz.
    pub f_min: f32,
    /// High edge in Hz. Defaults to the Nyquist frequency.
    pub f_max: Option<f32>,
    pub scale: FrequencyScale,
    pub compression: Compression,
    pub framing: Framing,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            window_size: 1.0,
            stride: 1.0,
            n_fft: 512,
            win_length: None,
            hop_length: 160,
            n_bins: 64,
            f_min: 0.0,
            f_max: None,
            scale: FrequencyScale::Mel,
            compression: Compression::Log,
            framing: Framing::Same,
        }
    }
}

impl AudioConfig {
    /// Five seconds of 32 kHz audio, producing 128 mel bands by 500 frames.
    pub fn efficientnet_b3() -> Self {
        Self {
            sample_rate: 32_000,
            window_size: 5.0,
            stride: 5.0,
            n_fft: 1024,
            win_length: Some(640),
            hop_length: 320,
            n_bins: 128,
            f_min: 60.0,
            ..Self::default()
        }
    }

    /// Ten seconds of 32 kHz audio, producing 64 Slaney mel bands by 1001 frames.
    pub fn cnn6() -> Self {
        Self {
            sample_rate: 32_000,
            window_size: 10.0,
            stride: 10.0,
            n_fft: 1024,
            win_length: None,
            hop_length: 320,
            n_bins: 64,
            f_min: 50.0,
            f_max: Some(14_000.0),
            scale: FrequencyScale::Slaney,
            compression: Compression::Decibels,
            framing: Framing::Reflect,
        }
    }

    /// A half-second, 256 kHz ultrasonic input for the Net2d onset detector.
    pub fn net2d() -> Self {
        Self {
            sample_rate: 256_000,
            window_size: 0.5,
            stride: 0.5,
            n_fft: 512,
            win_length: None,
            hop_length: 128,
            n_bins: 128,
            f_min: 10_000.0,
            f_max: Some(120_000.0),
            scale: FrequencyScale::Linear,
            compression: Compression::PcenDenoise,
            framing: Framing::Reflect,
        }
    }

    /// Number of samples in a model window, rounded to the nearest sample.
    pub fn window_samples(&self) -> usize {
        (f64::from(self.window_size) * f64::from(self.sample_rate)).round() as usize
    }

    /// Distance between successive model windows in samples.
    pub fn stride_samples(&self) -> usize {
        (f64::from(self.stride) * f64::from(self.sample_rate)).round() as usize
    }

    /// Number of time columns in each model input after preprocessing.
    pub fn frames(&self) -> usize {
        match self.compression {
            Compression::PcenDenoise => self.stft_frames() / 2,
            Compression::DbImage => v2::frames(self),
            _ => self.stft_frames(),
        }
    }

    /// Number of STFT frames before any resampling.
    pub fn stft_frames(&self) -> usize {
        if self.hop_length == 0 {
            return 0;
        }
        match self.framing {
            Framing::Same => self.window_samples().div_ceil(self.hop_length),
            Framing::Reflect => (self.window_samples() / self.hop_length).saturating_add(1),
        }
    }

    /// Left and right waveform padding required for the `n_fft`-point transform.
    /// Includes extra right padding for trailing zeros of a short Hann window.
    pub fn padding(&self) -> [usize; 2] {
        match self.framing {
            Framing::Reflect => [self.n_fft / 2; 2],
            Framing::Same => {
                let active = self.win_length.unwrap_or(self.n_fft);
                let pad = self
                    .frames()
                    .saturating_sub(1)
                    .saturating_mul(self.hop_length)
                    .saturating_add(active)
                    .saturating_sub(self.window_samples());
                let left = pad / 2;
                [
                    left,
                    (pad - left).saturating_add(self.n_fft.saturating_sub(active)),
                ]
            }
        }
    }

    /// Effective upper frequency bound in Hz.
    pub fn max_hz(&self) -> f32 {
        self.f_max.unwrap_or(self.sample_rate as f32 * 0.5)
    }

    fn bounds(&self) -> (f64, f64) {
        (
            self.scale.scale(self.f_min.into()),
            self.scale.scale(self.max_hz().into()),
        )
    }

    /// Map frequency in Hz to the normalized, increasing frequency axis, clipping to the model band.
    pub fn hz_to_unit(&self, hz: f32) -> f32 {
        let (low, high) = self.bounds();
        let clipped = hz.clamp(self.f_min, self.max_hz());
        ((self.scale.scale(clipped.into()) - low) / (high - low)) as f32
    }

    /// Convert a normalized frequency coordinate to Hz in the model band.
    pub fn unit_to_hz(&self, unit: f32) -> f32 {
        let (low, high) = self.bounds();
        self.scale
            .unscale(low + f64::from(unit.clamp(0.0, 1.0)) * (high - low)) as f32
    }

    /// Coefficient of the current frame in the PCEN exponential moving average.
    pub fn pcen_coefficient(&self) -> f32 {
        // The denoising transform retains the checkpoint convention of a
        // tenfold time expansion and nominal 512-sample smoothing hop.
        let hop = if self.compression == Compression::PcenDenoise {
            5120
        } else {
            self.hop_length
        };
        let time = 0.4 * f64::from(self.sample_rate) / hop as f64;
        (2.0 / (1.0 + (1.0 + 4.0 * time * time).sqrt())) as f32
    }

    /// Validate dimensions and frequency limits before building a transform.
    pub fn validate(&self) -> Result<()> {
        if self.compression == Compression::DbImage {
            v2::validate(self)?;
        }
        if self.compression == Compression::PcenDenoise {
            let expected = Self {
                stride: self.stride,
                ..Self::net2d()
            };
            ensure!(
                *self == expected,
                "pcen-denoise requires the Net2d frontend geometry"
            );
        }
        ensure!(self.sample_rate > 0, "sample_rate must be positive");
        ensure!(
            self.window_size.is_finite() && self.window_samples() > 0,
            "window_size must span at least one sample"
        );
        ensure!(
            self.stride.is_finite() && self.stride_samples() > 0 && self.stride <= self.window_size,
            "stride must span at least one sample and must not exceed window_size"
        );
        ensure!(
            (4..=262_144).contains(&self.n_fft) && self.n_fft.is_multiple_of(2),
            "n_fft must be even and between 4 and 262144"
        );
        let active = self.win_length.unwrap_or(self.n_fft);
        ensure!(
            (3..=self.n_fft).contains(&active),
            "win_length must be between 3 and n_fft"
        );
        ensure!(
            (1..=active).contains(&self.hop_length),
            "hop_length must be between 1 and win_length"
        );
        ensure!(
            (1..=self.n_fft / 2 + 1).contains(&self.n_bins),
            "n_bins must be between 1 and n_fft/2+1"
        );
        ensure!(
            self.f_min >= 0.0
                && self.f_min < self.max_hz()
                && self.max_hz() <= self.sample_rate as f32 * 0.5,
            "expected 0 <= f_min < f_max <= sample_rate / 2"
        );
        ensure!(
            self.framing != Framing::Reflect || self.window_samples() > self.n_fft / 2,
            "reflect framing requires a window longer than n_fft / 2 samples"
        );
        // Bound each buffer independently, including the dense filterbank used for export.
        ensure!(
            self.window_samples() <= 1 << 26
                && self.frames() <= (1 << 24) / self.n_bins
                && self.n_fft / 2 < (1 << 24) / self.n_bins,
            "audio window, feature matrix or filterbank exceeds size limit"
        );
        Ok(())
    }
}

/// One contiguous run of nonzero weights in a triangular filter.
#[derive(Clone, Debug)]
struct Filter {
    start: usize,
    weights: Vec<f32>,
}

fn filters(config: &AudioConfig) -> Vec<Filter> {
    if config.compression == Compression::PcenDenoise {
        let bin = |hz: f32| (hz * config.n_fft as f32 / config.sample_rate as f32).round() as usize;
        return (bin(config.f_min)..bin(config.max_hz()))
            .map(|start| Filter {
                start,
                weights: vec![1.0],
            })
            .collect();
    }
    let (low, high) = config.bounds();
    // HTK triangles have linear slopes in mel space. Slaney filters use mel
    // spacing for their centers but linear slopes and area normalization in Hz.
    let rows = if config.compression == Compression::DbImage {
        v2::MEL_BANDS
    } else {
        config.n_bins
    };
    let edges: Vec<_> = (0..rows + 2)
        .map(|i| {
            let v = low + (high - low) * i as f64 / (rows + 1) as f64;
            if config.scale == FrequencyScale::Slaney {
                config.scale.unscale(v)
            } else {
                v
            }
        })
        .collect();
    let frequencies: Vec<_> = (0..=config.n_fft / 2)
        .map(|i| {
            let hz = f64::from(config.sample_rate) * i as f64 / config.n_fft as f64;
            if config.scale == FrequencyScale::Mel {
                config.scale.scale(hz)
            } else {
                hz
            }
        })
        .collect();
    edges
        .windows(3)
        .map(|points| {
            let (left, center, right) = (points[0], points[1], points[2]);
            let scale = if config.scale == FrequencyScale::Slaney {
                2.0 / (right - left)
            } else {
                1.0
            };
            let start = frequencies.partition_point(|&hz| hz <= left);
            let end = frequencies.partition_point(|&hz| hz < right);
            let weights = frequencies[start..end]
                .iter()
                .map(|&f| {
                    let rising = (f - left) / (center - left);
                    let falling = (right - f) / (right - center);
                    (scale * rising.min(falling)) as f32
                })
                .collect();
            Filter { start, weights }
        })
        .collect()
}

pub(crate) fn hann(config: &AudioConfig) -> Vec<f32> {
    let active = config.win_length.unwrap_or(config.n_fft);
    let mut window = vec![0.0; config.n_fft];
    let offset = match config.framing {
        Framing::Same => 0,
        Framing::Reflect => (config.n_fft - active) / 2,
    };
    // Magnitude frontends use a symmetric Hann with unit sum. Power in dB
    // follows the periodic, unnormalized convention of common STFT libraries.
    let (period, scale) = match config.compression {
        Compression::Decibels | Compression::PcenDenoise | Compression::DbImage => (active, 1.0),
        _ => (active - 1, 2.0 / (active - 1) as f64),
    };
    for (i, dst) in window[offset..offset + active].iter_mut().enumerate() {
        // PCEN denoising amplifies small differences near the noise floor.
        // Match the single-precision window in the reference transform.
        if config.compression == Compression::PcenDenoise {
            let phase = std::f32::consts::TAU * i as f32 / period as f32;
            *dst = 0.5 * (1.0 - phase.cos());
        } else {
            let phase = std::f64::consts::TAU * i as f64 / period as f64;
            *dst = (0.5 * (1.0 - phase.cos()) * scale) as f32;
        }
    }
    window
}

/// A reusable, thread-safe FFT plan, Hann window and sparse filterbank.
#[derive(Clone)]
pub struct Frontend {
    config: AudioConfig,
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    filters: Vec<Filter>,
}

impl Frontend {
    pub fn new(config: AudioConfig) -> Result<Self> {
        config.validate()?;
        let filters = filters(&config);
        ensure!(
            filters.iter().any(|f| !f.weights.is_empty()),
            "frequency range contains no FFT bins"
        );
        Ok(Self {
            fft: RealFftPlanner::new().plan_fft_forward(config.n_fft),
            window: hann(&config),
            filters,
            config,
        })
    }

    pub fn config(&self) -> &AudioConfig {
        &self.config
    }

    /// Analysis window of length `n_fft`, including zero-padding.
    pub fn window(&self) -> &[f32] {
        &self.window
    }

    /// Dense row-major matrix `[filters, n_fft/2 + 1]` for inspection and export.
    /// Before resizing, PCEN denoising selects a raw FFT crop and the normalized
    /// dB image uses 128 mel filters. Other modes use `n_bins` filters.
    pub fn filterbank(&self) -> Vec<f32> {
        let columns = self.fft.complex_len();
        let mut matrix = vec![0.0; self.filters.len() * columns];
        for (row, filter) in matrix.chunks_exact_mut(columns).zip(&self.filters) {
            row[filter.start..filter.start + filter.weights.len()].copy_from_slice(&filter.weights);
        }
        matrix
    }

    /// Extract frequency-major `[n_bins, frames]` features from one mono model
    /// window at `config.sample_rate`. Short inputs are right-padded with silence.
    pub fn extract(&self, window: &[f32]) -> Result<Vec<f32>> {
        let config = &self.config;
        let samples = config.window_samples();
        ensure!(window.len() <= samples, "audio exceeds one model window");
        ensure!(
            window.iter().all(|v| v.is_finite()),
            "non-finite sample in model input"
        );
        let [left, right] = config.padding();
        let mut padded = vec![0.0; left + samples + right];
        padded[left..left + window.len()].copy_from_slice(window);
        if config.framing == Framing::Reflect {
            for i in 1..=left {
                padded[left - i] = padded[left + i];
                padded[left + samples - 1 + i] = padded[left + samples - 1 - i];
            }
        }

        let frames = config.stft_frames();
        let mut result = vec![0.0; frames * self.filters.len()];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut energy = vec![0.0; self.fft.complex_len()];
        for t in 0..frames {
            let start = t * config.hop_length;
            let block = &padded[start..start + config.n_fft];
            for ((x, &sample), &weight) in input.iter_mut().zip(block).zip(&self.window) {
                *x = sample * weight;
            }
            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)?;
            for (dst, bin) in energy.iter_mut().zip(&spectrum) {
                *dst = match config.compression {
                    Compression::Decibels | Compression::DbImage => bin.norm_sqr(),
                    _ => bin.norm_sqr().sqrt(),
                };
            }
            for (f, filter) in self.filters.iter().enumerate() {
                result[f * frames + t] = energy[filter.start..]
                    .iter()
                    .zip(&filter.weights)
                    .map(|(value, weight)| value * weight)
                    .sum();
            }
        }
        ensure!(
            result.iter().all(|v| v.is_finite()),
            "non-finite FFT energy"
        );
        match config.compression {
            Compression::Log => {
                for x in &mut result {
                    *x = 0.1 * x.max(1e-5).ln();
                }
            }
            Compression::Decibels => {
                for x in &mut result {
                    *x = 10.0 * x.max(1e-10).log10();
                }
            }
            Compression::Pcen => {
                let gain = config.pcen_coefficient();
                for band in result.chunks_exact_mut(frames) {
                    let mut smooth = band[0];
                    for x in band {
                        smooth += gain * (*x - smooth);
                        *x = (2.0 + *x / (1e-6 + smooth).powf(0.98)).sqrt()
                            - std::f32::consts::SQRT_2;
                    }
                }
            }
            Compression::PcenDenoise => {
                result = denoise::process(config, result);
            }
            Compression::DbImage => {
                result = v2::process(config, result);
            }
        }
        ensure!(
            result.iter().all(|v| v.is_finite()),
            "non-finite spectrogram"
        );
        Ok(result)
    }
}
