//! Two-resolution mel input for the [2.4 encoder](https://birdnet-team.github.io/BirdNET-Analyzer/stable/models.html).
//! The graph projects the real component before squaring. Using STFT
//! magnitudes or projecting power spectra changes the model's features.

use super::{AudioConfig, Band, Compression, Framing};
use crate::Result;
use anyhow::ensure;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

// Silence becomes constant -1 after normalization. A one-ulp change to
// the Hann window is then amplified by the fractional power of the FFT.
// Match the single-cycle cosine used by the source graph. The polynomial
// coefficients are from Eigen's psincos_float (GenericPacketMathFunctions.h).
// https://gitlab.com/libeigen/eigen/-/blob/3.4/Eigen/src/Core/arch/Default/GenericPacketMathFunctions.h#L655
pub(super) fn hann(index: usize, length: usize) -> f32 {
    let theta = std::f32::consts::TAU * index as f32 / length as f32;
    let quarter = (theta * std::f32::consts::FRAC_2_PI).round_ties_even();
    let x = (f64::from(theta) - f64::from(quarter) * std::f64::consts::FRAC_PI_2) as f32;
    let z = x * x;
    let cosine = match quarter as u8 {
        1 | 3 => {
            let sin = ((-0.000_195_923_4 * z + 0.008_332_687) * z - 0.166_666_63) * z * x + x;
            if quarter == 1. { -sin } else { sin }
        }
        _ => {
            let cos =
                (((2.437_226_6e-5 * z - 0.001_388_652) * z + 0.041_666_62) * z - 0.5) * z + 1.;
            if quarter == 2. { -cos } else { cos }
        }
    };
    0.5 * (1. - cosine)
}

// Keep the same f32 rounding points as linear_to_mel_weight_matrix.
pub(super) fn mel(hz: f32) -> f32 {
    1127. * (1. + hz / 700.).ln()
}

pub(super) fn edges(cfg: &AudioConfig) -> Vec<f64> {
    let start = mel(cfg.f_min);
    let end = mel(cfg.max_hz());
    let step = (end - start) / (cfg.n_bins + 1) as f32;
    (0..=cfg.n_bins)
        .map(|i| f64::from(start + i as f32 * step))
        .chain([f64::from(end)])
        .collect()
}

impl AudioConfig {
    /// Three seconds at 48 kHz. The lower and upper 96 rows are aligned
    /// at 511 time steps using different FFT lengths and hops.
    pub fn efficientnet_dual() -> Self {
        Self {
            sample_rate: 48_000,
            window_size: 3.,
            stride: 3.,
            n_fft: 2048,
            hop_length: 278,
            n_bins: 192,
            f_max: Some(15_000.),
            compression: Compression::DualPower,
            framing: Framing::Valid,
            ..Self::default()
        }
    }
}

pub(super) fn validate(cfg: &AudioConfig) -> Result<()> {
    let expected = AudioConfig {
        stride: cfg.stride,
        ..AudioConfig::efficientnet_dual()
    };
    ensure!(
        *cfg == expected,
        "dual-power needs two 96-band mel grids at 48 kHz"
    );
    Ok(())
}

#[derive(Clone)]
pub(super) struct Dual {
    pub(super) upper: Band,
    fft: [Arc<dyn RealToComplex<f64>>; 2],
}

impl Dual {
    pub(super) fn new(cfg: &AudioConfig) -> Result<(Band, Self)> {
        let lower = AudioConfig {
            n_bins: 96,
            f_max: Some(3000.),
            ..cfg.clone()
        };
        let upper = AudioConfig {
            n_bins: 96,
            n_fft: 1024,
            hop_length: 280,
            f_min: 500.,
            ..cfg.clone()
        };
        let mut planner = RealFftPlanner::new();
        let fft = [lower.n_fft, upper.n_fft].map(|n| planner.plan_fft_forward(n));
        Ok((
            Band::new(&lower)?,
            Self {
                upper: Band::new(&upper)?,
                fft,
            },
        ))
    }

    pub(super) fn extract(
        &self,
        lower: &Band,
        mut pcm: Vec<f32>,
        output: &mut [f32],
    ) -> Result<()> {
        let (min, max) = pcm
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| {
                (lo.min(x), hi.max(x))
            });
        let range = max - min + 1e-6;
        ensure!(range.is_finite(), "waveform range exceeds f32");
        for x in &mut pcm {
            *x = ((*x - min) / range - 0.5) * 2.;
        }

        let frames = 1 + (pcm.len() - lower.window.len()) / lower.hop;
        let (low, high) = output.split_at_mut(lower.filters.len() * frames);
        for (index, (band, dst)) in [(lower, low), (&self.upper, high)].into_iter().enumerate() {
            let fft = &self.fft[index];
            let n = band.window.len();
            debug_assert_eq!(frames, 1 + (pcm.len() - n) / band.hop);
            band.project(&pcm, frames, dst, |samples, width, result| {
                let mut input = fft.make_input_vec();
                let mut bins = fft.make_output_vec();
                let mut scratch = fft.make_scratch_vec();
                for (t, block) in samples.windows(n).step_by(band.hop).enumerate() {
                    // Fractional powers amplify roundoff near zero. Round the
                    // window product to f32, then use a double-precision FFT.
                    for ((dst, &x), &w) in input.iter_mut().zip(block).zip(&band.window) {
                        *dst = f64::from(x * w);
                    }
                    fft.process_with_scratch(&mut input, &mut bins, &mut scratch)?;
                    for (f, filter) in band.filters.iter().enumerate() {
                        let projection: f32 = bins[filter.start..]
                            .iter()
                            .zip(&filter.weights)
                            .map(|(z, &w)| z.re as f32 * w)
                            .sum();
                        result[f * width + t] = projection * projection;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}
