//! Seeded, training-only audio augmentations. All geometry is in seconds.
//!
//! Gain, additive noise and zero-filled translation operate on the waveform.
//! Time/frequency masking and mixup operate on the extracted features.

use crate::{ModelTask, Result, dataset::Event};
use anyhow::ensure;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AugmentConfig {
    /// Maximum absolute gain change in dB.
    pub gain_db: f32,
    /// Maximum fraction of the window to shift in either direction.
    pub shift: f32,
    /// Lowest signal-to-noise ratio in dB. None disables additive noise.
    pub noise_snr_db: Option<f32>,
    /// Maximum fractions of frames and bands covered by one SpecAugment mask.
    pub time_mask: f32,
    pub frequency_mask: f32,
    /// Probability of mixing a second training example and its target.
    pub mixup: f32,
}

impl Default for AugmentConfig {
    fn default() -> Self {
        Self {
            gain_db: 4.,
            shift: 0.05,
            noise_snr_db: Some(20.),
            time_mask: 0.08,
            frequency_mask: 0.06,
            mixup: 0.,
        }
    }
}

impl AugmentConfig {
    pub fn disabled() -> Self {
        Self {
            gain_db: 0.,
            shift: 0.,
            noise_snr_db: None,
            time_mask: 0.,
            frequency_mask: 0.,
            mixup: 0.,
        }
    }

    pub fn validate(&self, task: ModelTask) -> Result<()> {
        ensure!(
            (0.0..=60.0).contains(&self.gain_db),
            "gain_db must be in [0,60]"
        );
        ensure!(
            self.noise_snr_db
                .is_none_or(|snr| (-20.0..=120.).contains(&snr)),
            "noise_snr_db must be in [-20,120]"
        );
        for (name, value) in [
            ("shift", self.shift),
            ("time_mask", self.time_mask),
            ("frequency_mask", self.frequency_mask),
        ] {
            ensure!((0.0..1.0).contains(&value), "{name} must be in [0,1)");
        }
        ensure!(
            (0.0..=1.0).contains(&self.mixup),
            "mixup probability must be in [0,1]"
        );
        ensure!(
            self.mixup == 0. || matches!(task, ModelTask::Classify | ModelTask::Tag),
            "mixup requires classification or multi-label tagging"
        );
        Ok(())
    }

    /// Apply a sampled waveform transform in place. Optional recorded background
    /// should already be mono and resampled to the training rate.
    pub fn waveform(
        &self,
        samples: &mut [f32],
        events: &mut Vec<Event>,
        rate: u32,
        background: Option<&[f32]>,
        rng: &mut impl Rng,
    ) {
        if samples.is_empty() {
            return;
        }
        if self.shift > 0. {
            let max = ((samples.len() as f32 * self.shift) as i64).min(samples.len() as i64 - 1);
            let delta = rng.random_range(-max..=max);
            translate(samples, events, delta, rate);
        }
        if self.gain_db > 0. {
            let gain = 10f32.powf(rng.random_range(-self.gain_db..=self.gain_db) / 20.);
            samples.iter_mut().for_each(|x| *x *= gain);
        }
        if let Some(min_snr) = self.noise_snr_db
            && rng.random_bool(0.5)
        {
            let snr = min_snr + rng.random_range(0.0..15.);
            let mut noise = Vec::with_capacity(samples.len());
            if let Some(bg) = background.filter(|x| !x.is_empty()) {
                let offset = rng.random_range(0..bg.len());
                noise.extend(bg.iter().cycle().skip(offset).take(samples.len()).copied());
            } else {
                noise.extend((0..samples.len()).map(|_| rng.random_range(-1f32..1.)));
            }
            mix_noise(samples, &noise, snr);
        }
    }

    /// Replace contiguous bands and times with the spectrogram mean.
    pub fn spectrogram(&self, data: &mut [f32], bins: usize, frames: usize, rng: &mut impl Rng) {
        if data.is_empty() || (self.time_mask == 0. && self.frequency_mask == 0.) {
            return;
        }
        let mean = data.iter().sum::<f32>() / data.len() as f32;
        let mut mask = |n: usize, fraction: f32| {
            let len = rng.random_range(0..=((n as f32 * fraction) as usize).min(n - 1));
            let start = rng.random_range(0..=n - len);
            start..start + len
        };
        let time = mask(frames, self.time_mask);
        let bands = mask(bins, self.frequency_mask);
        for row in data.chunks_exact_mut(frames) {
            row[time.clone()].fill(mean);
        }
        data[bands.start * frames..bands.end * frames].fill(mean);
    }
}

fn translate(samples: &mut [f32], events: &mut Vec<Event>, delta: i64, rate: u32) {
    let n = samples.len();
    let shift = delta.unsigned_abs() as usize;
    if delta < 0 {
        samples.copy_within(shift.., 0);
        samples[n - shift..].fill(0.);
    } else {
        samples.copy_within(..n - shift, shift);
        samples[..shift].fill(0.);
    }
    let seconds = delta as f32 / rate as f32;
    events.retain_mut(|e| {
        e.start_time = (e.start_time + seconds).max(0.);
        e.end_time = (e.end_time + seconds).min(n as f32 / rate as f32);
        e.end_time > e.start_time
    });
}

fn mix_noise(signal: &mut [f32], noise: &[f32], snr: f32) {
    let energy = |x: &[f32]| x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let noise_power = energy(noise);
    if noise_power == 0. {
        return;
    }
    let gain = (energy(signal) / noise_power).sqrt() as f32 * 10f32.powf(-snr / 20.);
    for (sample, addition) in signal.iter_mut().zip(noise) {
        *sample += gain * addition;
    }
}

pub(crate) fn blend(a: &mut [f32], b: &[f32], weight: f32) {
    for (x, y) in a.iter_mut().zip(b) {
        *x = *x * weight + (1. - weight) * y;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn zero_fill_and_move_boxes() {
        let mut samples = [1., 2., 3., 4., 5.];
        let event = Event {
            class_id: 0,
            start_time: 0.,
            end_time: 0.2,
            low_freq: 1.,
            high_freq: 2.,
        };
        let mut events = vec![
            event,
            Event {
                start_time: 0.4,
                end_time: 0.5,
                ..event
            },
        ];
        translate(&mut samples, &mut events, 1, 10);
        assert_eq!(samples, [0., 1., 2., 3., 4.]);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].start_time, 0.1);
        translate(&mut samples, &mut events, -2, 10);
        assert_eq!(samples, [2., 3., 4., 0., 0.]);
        assert_eq!(events[0].start_time, 0.);
    }

    #[test]
    fn snr_is_relative_to_signal_energy() {
        let mut x = [0.5, 0.5];
        mix_noise(&mut x, &[-1., 1.], 20.);
        assert!((x[0] - 0.45).abs() < 1e-6 && (x[1] - 0.55).abs() < 1e-6);
        mix_noise(&mut x, &[0., 0.], 0.);
        assert!(x.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn seed_replays_waveform_and_masks() {
        let apply = || {
            let config = AugmentConfig::default();
            let mut rng = ChaCha8Rng::seed_from_u64(7);
            let mut v = (0..1000).map(|i| i as f32 * 0.001).collect::<Vec<_>>();
            config.waveform(&mut v, &mut vec![], 1000, None, &mut rng);
            config.spectrogram(&mut v, 20, 50, &mut rng);
            v
        };
        assert_eq!(apply(), apply());
    }
}
