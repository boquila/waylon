//! [Log-floor spectrograms](https://github.com/birdnet-team/BirdBox/blob/v2.2.2/docs/how-it-works/spectrogram.md).
//! Use a clip's own floor by default or retain a minute of history per recording.

use super::{AudioConfig, Band, Compression, Framing, Frontend, Transform};
use crate::Result;
use anyhow::{bail, ensure};
use realfft::RealToComplex;
use std::ops::Range;

pub(super) const PREFIX: usize = 250;
pub(super) const FRAMES: usize = 252;
pub(super) const WIDTH: usize = 256;

impl AudioConfig {
    /// Three seconds of 32 kHz audio as a 256 × 256 log-floor mel spectrogram.
    pub fn yolo11() -> Self {
        Self {
            sample_rate: 32_000,
            window_size: 3.,
            stride: 1.5,
            n_fft: 2048,
            win_length: Some(2048),
            hop_length: 375,
            n_bins: 256,
            f_min: 50.,
            f_max: Some(15_000.),
            compression: Compression::LogFloor,
            framing: Framing::Clip,
            ..Self::default()
        }
    }
}

pub(super) fn validate(cfg: &AudioConfig) -> Result<()> {
    let expected = AudioConfig {
        stride: cfg.stride,
        ..AudioConfig::yolo11()
    };
    ensure!(
        *cfg == expected,
        "clip framing requires the YOLO11 log-floor preset (3 s at 32 kHz, 2048 FFT, 375 hop, 256 mel bins from 50 to 15000 Hz)"
    );
    Ok(())
}

// Periodic five-term flat-top window (scipy.signal.windows.flattop).
pub(super) fn flattop(length: usize) -> Vec<f32> {
    (0..length)
        .map(|i| {
            let x = std::f64::consts::TAU * i as f64 / length as f64;
            (0.215_578_95 - 0.416_631_58 * x.cos() + 0.277_263_158 * (2. * x).cos()
                - 0.083_578_947 * (3. * x).cos()
                + 0.006_947_368 * (4. * x).cos()) as f32
        })
        .collect()
}

fn percentile(values: &mut [f64]) -> f64 {
    let n = values.len() - 1;
    let (_, lo, greater) = values.select_nth_unstable_by(n / 5, f64::total_cmp);
    if n.is_multiple_of(5) {
        return *lo;
    }
    let hi = greater.iter().copied().fold(f64::INFINITY, f64::min);
    *lo + (hi - *lo) * (n % 5) as f64 / 5.
}

pub(super) fn extract(
    config: &AudioConfig,
    band: &Band,
    fft: &dyn RealToComplex<f64>,
    samples: &[f32],
    output: &mut [f32],
) -> Result<()> {
    let frames = config.stft_frames();
    let mut history = History::new(config.n_bins, frames);
    history.append(band, fft, samples, 0..frames)?;
    history.image(config, frames, output);
    Ok(())
}

/// A 60-second, per-band noise floor for a single recording.
/// Create a new state for each recording with [`Frontend::rolling_floor`].
pub struct RollingFloor<'a> {
    frontend: &'a Frontend,
    fft: &'a dyn RealToComplex<f64>,
    history: History,
    pending: Vec<f32>,
    next_frame: usize,
}

impl Frontend {
    /// Begin a recording on the [`AudioConfig::yolo11`] frame grid.
    pub fn rolling_floor(&self) -> Result<RollingFloor<'_>> {
        let cfg = self.config();
        let (Framing::Clip, Transform::LogFloor(fft)) = (cfg.framing, &self.transform) else {
            bail!("rolling floor requires the YOLO11 log-floor preset");
        };
        // The clip ends and 60 s intervals are hop-aligned. Exactly 5,115
        // complete frames fit between the cutoff and the padded clip end.
        let capacity = 1 + (60 * cfg.sample_rate as usize - cfg.n_fft) / cfg.hop_length;
        Ok(RollingFloor {
            frontend: self,
            fft: fft.as_ref(),
            history: History::new(cfg.n_bins, capacity),
            pending: Vec::new(),
            next_frame: 0,
        })
    }
}

impl RollingFloor<'_> {
    /// Extract consecutive windows beginning at sample zero. Each start must
    /// advance by a multiple of 375 samples, with no gaps between windows.
    /// Samples include overlap. A short final window is padded with silence.
    pub fn extract(&mut self, start_sample: usize, samples: &[f32]) -> Result<Vec<f32>> {
        let cfg = self.frontend.config();
        let size = cfg.window_samples();
        ensure!(samples.len() <= size, "audio exceeds one model window");
        ensure!(
            super::all_finite(samples),
            "non-finite sample in model input"
        );
        ensure!(
            start_sample.is_multiple_of(cfg.hop_length),
            "start must align with the 375-sample hop"
        );
        if self.next_frame == 0 {
            ensure!(
                start_sample == 0,
                "the first window must start at sample zero"
            );
            self.pending = self.frontend.pad(samples);
        } else {
            let previous = (self.next_frame - FRAMES) * cfg.hop_length;
            let advance = start_sample.saturating_sub(previous);
            ensure!(
                (1..=size).contains(&advance),
                "windows must advance without gaps"
            );
            let needed = self.pending.len() + advance;
            if let Some(new) = samples.get(size - advance..) {
                self.pending.extend_from_slice(new);
            }
            self.pending.resize(needed, 0.);
        }
        let end = start_sample / cfg.hop_length + FRAMES;
        self.history.append(
            &self.frontend.primary,
            self.fft,
            &self.pending,
            self.next_frame..end,
        )?;
        // Retain the 1,750 samples needed by the first incomplete frame.
        self.pending
            .drain(..(end - self.next_frame) * cfg.hop_length);
        self.next_frame = end;
        let mut output = vec![0.; cfg.frames() * cfg.n_bins];
        self.history.image(cfg, end, &mut output);
        Ok(output)
    }
}

// Frequency-major circular buffer. A small FFT residual in a quiet band can
// move its colour index, so keep double precision until the image is ready.
struct History {
    db: Vec<f64>,
    audible: Vec<bool>,
}

impl History {
    fn new(bins: usize, capacity: usize) -> Self {
        Self {
            db: vec![0.; bins * capacity],
            audible: vec![false; capacity],
        }
    }

    fn append(
        &mut self,
        band: &Band,
        fft: &dyn RealToComplex<f64>,
        samples: &[f32],
        frames: Range<usize>,
    ) -> Result<()> {
        let capacity = self.audible.len();
        let mut input = fft.make_input_vec();
        let mut spectrum = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();
        let mut power = vec![0.; fft.complex_len()];
        for (t, frame) in frames.enumerate() {
            let slot = frame % capacity;
            let start = t * band.hop;
            let block = &samples[start..start + input.len()];
            self.audible[slot] = false;
            if block.iter().all(|&x| x == 0.) {
                for row in self.db.chunks_exact_mut(capacity) {
                    row[slot] = -100.;
                }
                continue;
            }
            for ((dst, &x), &w) in input.iter_mut().zip(block).zip(&band.window) {
                *dst = f64::from(x) * f64::from(w) * 2_147_483_648.;
            }
            fft.process_with_scratch(&mut input, &mut spectrum, &mut scratch)?;
            for (dst, bin) in power.iter_mut().zip(&spectrum) {
                *dst = bin.norm_sqr();
            }
            for (f, filter) in band.filters.iter().enumerate() {
                let energy: f64 = power[filter.start..]
                    .iter()
                    .zip(&filter.weights)
                    .map(|(p, &weight)| p * f64::from(weight))
                    .sum();
                self.audible[slot] |= energy > 0.;
                self.db[f * capacity + slot] = 10. * energy.max(1e-10).log10();
            }
        }
        Ok(())
    }

    fn image(&self, config: &AudioConfig, end: usize, output: &mut [f32]) {
        let capacity = self.audible.len();
        let valid = &self.audible[..end.min(capacity)];
        let frames = config.stft_frames();
        let width = config.frames();
        let mut active = Vec::with_capacity(valid.len());
        for (dst, row) in output
            .chunks_exact_mut(width)
            .zip(self.db.chunks_exact(capacity))
        {
            active.clear();
            active.extend(
                row.iter()
                    .zip(valid)
                    .filter_map(|(&x, &sound)| sound.then_some(x)),
            );
            let floor = if active.is_empty() {
                -100.
            } else {
                percentile(&mut active)
            };
            // Map pixel centers to source columns. On the clip grid this
            // repeats four columns and keeps the original frequency order.
            for (x, pixel) in dst.iter_mut().enumerate() {
                let col = if frames == width {
                    x
                } else {
                    (2 * x + 1) * frames / (2 * width)
                };
                let db = row[(end - frames + col) % capacity];
                *pixel = ((db - floor + 3.) / 48.).clamp(0., 1.) as f32;
            }
        }
    }
}
