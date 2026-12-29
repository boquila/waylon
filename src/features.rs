//! Short-time Fourier analysis and frequency-band features shared by every task.
//!
//! The feature layout is frequency-major `[bins, frames]`. Within each analysis
//! band frequency increases with row and time increases with column.

use std::sync::Arc;

use anyhow::ensure;
use realfft::{RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};

use crate::Result;

mod ast;
mod batch;
mod denoise;
mod dual;
mod floor;
mod inferno;
mod stft;
mod v2;

pub(crate) use batch::FeatureBatch;
pub use floor::RollingFloor;
pub(crate) use inferno::INFERNO;

/// Spacing and shape of analysis filters.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq, clap::ValueEnum)]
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
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Compression {
    /// Scaled natural logarithm of band magnitude with a floor at 1e-5.
    Log,
    /// Natural log of magnitude plus 0.001, with a periodic Hann window.
    LogOffset,
    /// Power in dB relative to each band's 20th percentile in this window.
    LogFloor,
    /// Kaldi log-mel filterbanks with per-frame pre-emphasis and AST normalization.
    Kaldi,
    /// Pre-emphasized power, with the log offset and normalization of EfficientAT.
    EfficientMel,
    /// Full-waveform pre-emphasis and normalized log power for frame-wise MobileNets.
    FrameMel,
    /// Two squared mel projections of the real FFT, compressed by the encoder.
    DualPower,
    /// Power in dB relative to 1, with a floor at -100 dB.
    Decibels,
    /// Per-channel energy normalization with a 400 ms smoothing time.
    Pcen,
    /// Full-resolution FFT crop, PCEN, background removal and resampling.
    PcenDenoise,
    /// Resize and normalize power in dB for an image-pretrained encoder.
    DbImage,
}

impl Compression {
    fn full_preemphasis(self) -> bool {
        matches!(self, Self::FrameMel | Self::EfficientMel)
    }

    fn kaldi_bands(self) -> bool {
        self == Self::Kaldi || self.full_preemphasis()
    }
}

/// Window placement and edge treatment.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum Framing {
    /// Split the zero padding needed for a whole number of hops between both ends.
    Same,
    /// Center the first frame on sample zero and reflect at both boundaries.
    Reflect,
    /// Keep only complete analysis frames, zero-padding each to the FFT size.
    Valid,
    /// Align 252 flat-top frames to the 256-column detector input.
    Clip,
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
    /// Analysis window length in samples. Defaults to `n_fft`.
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
    /// Ten seconds of 32 kHz audio using the
    /// [EfficientAT frontend](https://github.com/fschmid56/EfficientAT/blob/a425fdce92572e602a1d5634799bd9f1f2efa806/models/preprocess.py).
    pub fn efficient_mel() -> Self {
        Self {
            sample_rate: 32_000,
            n_fft: 1024,
            win_length: Some(800),
            hop_length: 320,
            f_max: Some(15_000.),
            compression: Compression::EfficientMel,
            ..Self::frame_mel()
        }
    }

    /// Ten seconds of 16 kHz audio as 128 bands by 1,000 centered frames.
    /// See [EfficientSED](https://github.com/theMoro/EfficientSED/tree/e3449bfd1f4922b81d82410ed842653f462bfca8/models/efficient_cnns/fmn).
    pub fn frame_mel() -> Self {
        Self {
            window_size: 10.,
            stride: 10.,
            win_length: Some(400),
            n_bins: 128,
            f_max: Some(7000.),
            compression: Compression::FrameMel,
            framing: Framing::Reflect,
            ..Self::default()
        }
    }

    /// 96 complete 25 ms frames with a 10 ms hop and 64 mel bands.
    pub fn mobilenet_v1() -> Self {
        Self {
            window_size: 0.975,
            stride: 0.48,
            win_length: Some(400),
            f_min: 125.,
            f_max: Some(7500.),
            compression: Compression::LogOffset,
            framing: Framing::Valid,
            ..Self::default()
        }
    }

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
            Compression::LogFloor if self.framing == Framing::Clip => floor::WIDTH,
            Compression::PcenDenoise => self.stft_frames() / 2,
            Compression::DbImage => v2::frames(self),
            Compression::Kaldi => ast::frames(self),
            _ => self.stft_frames(),
        }
    }

    /// Number of STFT frames before any resampling.
    pub fn stft_frames(&self) -> usize {
        if self.hop_length == 0 {
            return 0;
        }
        match self.framing {
            Framing::Clip => floor::FRAMES,
            Framing::Same => self.window_samples().div_ceil(self.hop_length),
            Framing::Reflect => {
                let samples = self
                    .window_samples()
                    .saturating_sub(usize::from(self.compression.full_preemphasis()));
                (samples / self.hop_length).saturating_add(1)
            }
            Framing::Valid => self
                .window_samples()
                .checked_sub(self.win_length.unwrap_or(self.n_fft))
                .map_or(0, |remaining| 1 + remaining / self.hop_length),
        }
    }

    /// Left and right waveform padding required for the `n_fft`-point transform.
    /// Includes extra right padding for trailing zeros of a short Hann window.
    pub fn padding(&self) -> [usize; 2] {
        match self.framing {
            Framing::Clip => [floor::PREFIX, 0],
            Framing::Reflect => [self.n_fft / 2; 2],
            Framing::Valid => [
                0,
                self.n_fft
                    .saturating_sub(self.win_length.unwrap_or(self.n_fft)),
            ],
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

    // Check geometry tied to upstream weights. Inference stride is always
    // independent of the per-window transform.
    fn validate_geometry(&self) -> Result<()> {
        let (mut required, message) = match self.compression {
            _ if self.framing == Framing::Clip => (
                Self::yolo11(),
                "clip framing requires the YOLO11 log-floor preset (3 s at 32 kHz, 2048 FFT, 375 hop, 256 mel bins from 50 to 15000 Hz)",
            ),
            Compression::Kaldi => return ast::validate(self),
            Compression::DbImage => return v2::validate(self),
            Compression::FrameMel => (
                Self::frame_mel(),
                "frame-mel requires its MobileNetV3 frontend geometry",
            ),
            Compression::EfficientMel => (
                Self::efficient_mel(),
                "efficient-mel requires its MobileNetV3 frontend geometry",
            ),
            Compression::DualPower => (
                Self::efficientnet_dual(),
                "dual-power needs two 96-band mel grids at 48 kHz",
            ),
            Compression::PcenDenoise => (
                Self::net2d(),
                "pcen-denoise requires the Net2d frontend geometry",
            ),
            _ => return Ok(()),
        };
        required.stride = self.stride;
        ensure!(*self == required, "{message}");
        Ok(())
    }

    /// Validate dimensions and frequency limits before building a transform.
    pub fn validate(&self) -> Result<()> {
        self.validate_geometry()?;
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
        ensure!(
            self.framing != Framing::Valid || self.window_samples() >= active,
            "valid framing requires at least one complete analysis window"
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
    // Clip framing uses HTK centers with Slaney-style slopes and normalization in Hz.
    let area_normalized = config.scale == FrequencyScale::Slaney || config.framing == Framing::Clip;
    let rows = if config.compression == Compression::DbImage {
        v2::MEL_BANDS
    } else {
        config.n_bins
    };
    let edges: Vec<_> = if config.compression == Compression::DualPower {
        dual::edges(config)
    } else if config.compression.kaldi_bands() {
        ast::edges(config)
    } else {
        (0..rows + 2)
            .map(|i| {
                let v = low + (high - low) * i as f64 / (rows + 1) as f64;
                if area_normalized {
                    config.scale.unscale(v)
                } else {
                    v
                }
            })
            .collect()
    };
    let frequencies: Vec<_> = (0..=config.n_fft / 2)
        .map(|i| {
            let hz = f64::from(config.sample_rate) * i as f64 / config.n_fft as f64;
            if config.compression == Compression::DualPower || config.compression.kaldi_bands() {
                f64::from(dual::mel(hz as f32))
            } else if config.scale == FrequencyScale::Mel && !area_normalized {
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
            let scale = if area_normalized {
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
        Framing::Clip => return floor::flattop(config.n_fft),
        Framing::Same | Framing::Valid => 0,
        Framing::Reflect => (config.n_fft - active) / 2,
    };
    // Scaled-log and PCEN use a symmetric Hann with unit sum. Kaldi keeps
    // its original amplitude. Other transforms use a periodic Hann.
    let (period, scale) = match config.compression {
        Compression::Log | Compression::Pcen => (active - 1, 2.0 / (active - 1) as f64),
        c if c.kaldi_bands() => (active - 1, 1.0),
        _ => (active, 1.0),
    };
    for (i, dst) in window[offset..offset + active].iter_mut().enumerate() {
        // PCEN denoising amplifies small differences near the noise floor.
        // Match the single-precision window in the reference transform.
        if config.compression == Compression::DualPower {
            *dst = dual::hann(i, period);
        } else if config.compression.kaldi_bands() {
            let phase = (std::f64::consts::TAU / period as f64) as f32 * i as f32;
            *dst = 0.5 * (1.0 - phase.cos());
        } else if config.compression == Compression::PcenDenoise {
            let phase = std::f32::consts::TAU * i as f32 / period as f32;
            *dst = 0.5 * (1.0 - phase.cos());
        } else {
            let phase = std::f64::consts::TAU * i as f64 / period as f64;
            *dst = (0.5 * (1.0 - phase.cos()) * scale) as f32;
        }
    }
    window
}

#[derive(Clone)]
struct Band {
    window: Vec<f32>,
    filters: Vec<Filter>,
    hop: usize,
}

impl Band {
    fn new(config: &AudioConfig) -> Result<Self> {
        let filters = filters(config);
        ensure!(
            filters.iter().any(|f| !f.weights.is_empty()),
            "frequency range contains no FFT bins"
        );
        Ok(Self {
            window: hann(config),
            filters,
            hop: config.hop_length,
        })
    }

    fn matrix(&self) -> Vec<f32> {
        let columns = self.window.len() / 2 + 1;
        let mut matrix = vec![0.0; self.filters.len() * columns];
        for (row, filter) in matrix.chunks_exact_mut(columns).zip(&self.filters) {
            row[filter.start..filter.start + filter.weights.len()].copy_from_slice(&filter.weights);
        }
        matrix
    }
}

#[derive(Clone)]
enum Transform {
    Single(Arc<dyn RealToComplex<f32>>),
    LogFloor(Arc<dyn RealToComplex<f64>>),
    Dual(dual::Dual),
}

/// Reusable, thread-safe FFT plans, analysis windows and sparse filterbanks.
#[derive(Clone)]
pub struct Frontend {
    config: AudioConfig,
    primary: Band,
    transform: Transform,
}

// Most windows are entirely finite. A non-short-circuiting reduction lets
// the compiler check several samples together on the common path.
fn all_finite(values: &[f32]) -> bool {
    values.iter().fold(true, |ok, x| ok & x.is_finite())
}

impl Frontend {
    pub fn new(config: AudioConfig) -> Result<Self> {
        config.validate()?;
        let (primary, transform) = if config.compression == Compression::DualPower {
            let (low, plan) = dual::Dual::new(&config)?;
            (low, Transform::Dual(plan))
        } else if config.compression == Compression::LogFloor {
            (
                Band::new(&config)?,
                Transform::LogFloor(RealFftPlanner::new().plan_fft_forward(config.n_fft)),
            )
        } else {
            (
                Band::new(&config)?,
                Transform::Single(RealFftPlanner::new().plan_fft_forward(config.n_fft)),
            )
        };
        Ok(Self {
            primary,
            transform,
            config,
        })
    }

    pub fn config(&self) -> &AudioConfig {
        &self.config
    }

    /// Analysis window of length `n_fft`, including zero-padding.
    pub fn window(&self) -> &[f32] {
        &self.primary.window
    }

    /// Dense row-major matrix `[filters, n_fft/2 + 1]` for inspection and export.
    /// Before resizing, PCEN denoising selects a raw FFT crop and the normalized
    /// dB image uses 128 mel filters. Dual power returns the first 96 here.
    pub fn filterbank(&self) -> Vec<f32> {
        self.primary.matrix()
    }

    /// Optional second analysis window, hop and row-major filter matrix.
    pub fn secondary_band(&self) -> Option<(&[f32], usize, Vec<f32>)> {
        let Transform::Dual(plan) = &self.transform else {
            return None;
        };
        Some((&plan.upper.window, plan.upper.hop, plan.upper.matrix()))
    }

    /// Extract frequency-major `[n_bins, frames]` features from one mono model
    /// window at `config.sample_rate`. Short inputs are right-padded with silence.
    pub fn extract(&self, window: &[f32]) -> Result<Vec<f32>> {
        let padded = self.checked_pad(window)?;
        let mut result = vec![0.; self.config.n_bins * self.config.frames()];
        self.transform_window_into(padded, &mut result)?;
        Ok(result)
    }

    /// Training workers write directly to their row in a preallocated batch.
    #[cfg(feature = "training")]
    pub(crate) fn extract_into(&self, window: &[f32], output: &mut [f32]) -> Result<()> {
        self.transform_window_into(self.checked_pad(window)?, output)
    }

    fn checked_pad(&self, window: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            window.len() <= self.config.window_samples(),
            "audio exceeds one model window"
        );
        ensure!(all_finite(window), "non-finite sample in model input");
        Ok(self.pad(window))
    }

    fn pad(&self, window: &[f32]) -> Vec<f32> {
        let config = &self.config;
        let samples = config.window_samples();
        let [left, right] = config.padding();
        let total = left + samples + right;
        let mut padded = Vec::with_capacity(total);
        padded.resize(left, 0.);
        padded.extend_from_slice(window);
        padded.resize(total, 0.);
        if config.framing == Framing::Clip {
            // The first frame starts 250 samples before the clip. The source
            // grid prepends a copy of the first half-second before framing.
            padded.copy_within(16_000..16_000 + left, 0);
        }
        padded
    }

    fn transform_window_into(&self, mut padded: Vec<f32>, result: &mut [f32]) -> Result<()> {
        let config = &self.config;
        debug_assert_eq!(result.len(), config.n_bins * config.frames());
        if config.framing == Framing::Reflect {
            let mut samples = config.window_samples();
            let [left, _] = config.padding();
            if config.compression.full_preemphasis() {
                // Conv1d([-0.97, 1]) on the complete, zero-filled recording
                // precedes reflection, so it shortens the signal by one sample.
                samples -= 1;
                for i in left..left + samples {
                    padded[i] = padded[i + 1] - 0.97 * padded[i];
                }
            }
            for i in 1..=left {
                padded[left - i] = padded[left + i];
                padded[left + samples - 1 + i] = padded[left + samples - 1 - i];
            }
        }
        let fft = match &self.transform {
            Transform::Single(fft) => fft,
            Transform::LogFloor(fft) => {
                return floor::extract(config, &self.primary, fft.as_ref(), &padded, result);
            }
            Transform::Dual(plan) => return plan.extract(&self.primary, padded, result),
        };

        let frames = config.stft_frames();
        let project = |dst: &mut [f32]| {
            self.primary
                .project(&padded, frames, dst, |samples, width, values| {
                    self.transform_frames(fft.as_ref(), samples, width, values)
                })
        };
        // Only a change of grid needs a separate projection buffer.
        let intermediate = || -> Result<Vec<f32>> {
            let mut raw = vec![0.; self.primary.filters.len() * frames];
            project(&mut raw)?;
            Ok(raw)
        };
        match config.compression {
            Compression::Pcen => {
                project(result)?;
                let gain = config.pcen_coefficient();
                stft::each_band(result, frames, |band| {
                    let mut smooth = band[0];
                    for x in band {
                        smooth += gain * (*x - smooth);
                        *x = (2.0 + *x / (1e-6 + smooth).powf(0.98)).sqrt()
                            - std::f32::consts::SQRT_2;
                    }
                });
            }
            Compression::PcenDenoise => denoise::process(config, intermediate()?, result),
            Compression::DbImage => v2::normalize(config, intermediate()?, result),
            Compression::Kaldi => ast::pad(config, &intermediate()?, result),
            _ => project(result)?,
        }
        ensure!(all_finite(result), "non-finite spectrogram");
        Ok(())
    }

    // Pointwise compression is independent across tiles. PCEN and clip-wide
    // normalization above must instead see the complete, ordered signal.
    fn transform_frames(
        &self,
        fft: &dyn RealToComplex<f32>,
        samples: &[f32],
        frames: usize,
        result: &mut [f32],
    ) -> Result<()> {
        let config = &self.config;
        let mut input = fft.make_input_vec();
        let mut spectrum = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();
        let mut energy = vec![0.0; fft.complex_len()];
        for t in 0..frames {
            let start = t * config.hop_length;
            let block = &samples[start..start + config.n_fft];
            if config.compression == Compression::Kaldi {
                ast::frame(block, &self.primary.window, &mut input);
            } else {
                for ((x, &sample), &weight) in input.iter_mut().zip(block).zip(&self.primary.window)
                {
                    *x = sample * weight;
                }
            }
            fft.process_with_scratch(&mut input, &mut spectrum, &mut scratch)?;
            // Denoising selects contiguous FFT bins with unit weights.
            if config.compression == Compression::PcenDenoise {
                let first = self.primary.filters[0].start;
                let crop = &spectrum[first..first + self.primary.filters.len()];
                for (f, bin) in crop.iter().enumerate() {
                    result[f * frames + t] = bin.norm_sqr().sqrt();
                }
                continue;
            }
            for (dst, bin) in energy.iter_mut().zip(&spectrum) {
                *dst = match config.compression {
                    Compression::Decibels
                    | Compression::DbImage
                    | Compression::Kaldi
                    | Compression::FrameMel
                    | Compression::EfficientMel => bin.norm_sqr(),
                    _ => bin.norm_sqr().sqrt(),
                };
            }
            for (f, filter) in self.primary.filters.iter().enumerate() {
                result[f * frames + t] = energy[filter.start..]
                    .iter()
                    .zip(&filter.weights)
                    .map(|(value, weight)| value * weight)
                    .sum();
            }
        }
        ensure!(all_finite(result), "non-finite FFT energy");
        match config.compression {
            Compression::DualPower | Compression::LogFloor => unreachable!("separate FFT plans"),
            Compression::Log => {
                for x in result {
                    *x = 0.1 * x.max(1e-5).ln();
                }
            }
            Compression::LogOffset => {
                for x in result {
                    *x = (*x + 0.001).ln();
                }
            }
            Compression::Decibels => {
                for x in result {
                    *x = 10.0 * x.max(1e-10).log10();
                }
            }
            Compression::Kaldi => ast::normalize(result),
            Compression::DbImage => v2::decibels(result),
            Compression::FrameMel | Compression::EfficientMel => {
                // EfficientAT adds a small offset to every power. EfficientSED
                // instead clamps at a lower floor, including on silent input.
                for x in result {
                    let power = if config.compression == Compression::EfficientMel {
                        *x + 1e-5
                    } else {
                        x.max(1e-7)
                    };
                    *x = (power.ln() + 4.5) / 5.;
                }
            }
            Compression::Pcen | Compression::PcenDenoise => {}
        }
        Ok(())
    }
}
