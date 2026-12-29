//! Seeded, training-only audio augmentations. All geometry is in seconds.
//!
//! Overlay, speed, gain, additive noise and translation operate on the waveform.
//! Time/frequency masking and mixup operate on the extracted features.

use crate::{
    ModelTask, Result,
    dataset::{Event, Interval},
};
use anyhow::ensure;
use rand::Rng;
use rubato::{
    Resampler, SincFixedOut, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use serde::{Deserialize, Serialize};

/// Random access to mono PCM at the training rate. A noise draw reads at
/// most one window, even when the background is a day-long recording.
pub(crate) trait Background {
    fn sample_count(&self) -> usize;
    fn copy_samples(&self, start: usize, out: &mut [f32]) -> Result<()>;
}

impl Background for [f32] {
    fn sample_count(&self) -> usize {
        self.len()
    }

    fn copy_samples(&self, start: usize, out: &mut [f32]) -> Result<()> {
        out.copy_from_slice(&self[start..start + out.len()]);
        Ok(())
    }
}

/// Geometry of a sampled waveform transform. Playback changes precede
/// translation. Samples lost at the first crop cannot reappear after shifting.
#[derive(Clone, Copy)]
pub(crate) struct Timing {
    speed: f32,
    shift: f32,
    duration: f32,
}

impl Timing {
    pub fn apply(self, mut interval: Interval) -> Option<Interval> {
        let start = (interval.start_time / self.speed).max(0.);
        let end = (interval.end_time / self.speed).min(self.duration);
        interval.start_time = (start + self.shift).max(0.);
        interval.end_time = (end + self.shift).min(self.duration);
        (interval.start_time < interval.end_time).then_some(interval)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AugmentConfig {
    /// Maximum absolute gain change in dB.
    pub gain_db: f32,
    /// Maximum fraction of the window to shift in either direction.
    pub shift: f32,
    /// Maximum fractional playback speed change. A value of 0.1 samples 0.9–1.1×.
    pub speed: f32,
    /// Lowest signal-to-noise ratio in dB. None disables additive noise.
    pub noise_snr_db: Option<f32>,
    /// Maximum fractions of frames and bands covered by one SpecAugment mask.
    pub time_mask: f32,
    pub frequency_mask: f32,
    /// Probability of mixing a second training example and its target.
    pub mixup: f32,
    /// Probability of overlaying another training waveform and retaining
    /// both sets of tags, boxes or intervals. Zero disables overlay.
    pub overlay: f32,
}

impl Default for AugmentConfig {
    fn default() -> Self {
        Self {
            gain_db: 4.,
            shift: 0.05,
            speed: 0.,
            noise_snr_db: Some(20.),
            time_mask: 0.08,
            frequency_mask: 0.06,
            mixup: 0.,
            overlay: 0.,
        }
    }
}

impl AugmentConfig {
    pub fn disabled() -> Self {
        Self {
            gain_db: 0.,
            shift: 0.,
            speed: 0.,
            noise_snr_db: None,
            time_mask: 0.,
            frequency_mask: 0.,
            mixup: 0.,
            overlay: 0.,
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
            ("speed", self.speed),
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
        ensure!(
            (0.0..=1.0).contains(&self.overlay),
            "overlay probability must be in [0,1]"
        );
        ensure!(
            self.overlay == 0.
                || matches!(
                    task,
                    ModelTask::Tag | ModelTask::Detect | ModelTask::Segment
                ),
            "overlay requires tagging, detection or time segmentation"
        );
        Ok(())
    }

    // Choose a different example, even for a batch of one. Keep both
    // waveform weights within a factor of two of each other.
    pub(crate) fn overlay_pair(
        &self,
        index: usize,
        count: usize,
        rng: &mut impl Rng,
    ) -> Option<(usize, f32)> {
        if self.overlay == 0. || count < 2 || !rng.random_bool(self.overlay.into()) {
            return None;
        }
        let partner = rng.random_range(0..count - 1);
        let partner = if partner < index {
            partner
        } else {
            partner + 1
        };
        Some((partner, rng.random_range(1.0..=2.0) / 3.0))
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
    ) -> Result<()> {
        self.waveform_with_timing(samples, events, rate, background, rng)
            .map(drop)
    }

    pub(crate) fn waveform_with_timing<B: Background + ?Sized>(
        &self,
        samples: &mut [f32],
        events: &mut Vec<Event>,
        rate: u32,
        background: Option<&B>,
        rng: &mut impl Rng,
    ) -> Result<Timing> {
        ensure!(rate > 0, "sample rate must be positive");
        let mut timing = Timing {
            speed: 1.,
            shift: 0.,
            duration: samples.len() as f32 / rate as f32,
        };
        if samples.is_empty() {
            return Ok(timing);
        }
        if self.speed > 0. {
            let factor = rng.random_range(1. - self.speed..=1. + self.speed);
            change_speed(samples, events, rate, factor)?;
            timing.speed = factor;
        }
        if self.shift > 0. {
            let max = ((samples.len() as f32 * self.shift) as i64).min(samples.len() as i64 - 1);
            let delta = rng.random_range(-max..=max);
            translate(samples, events, delta, rate);
            timing.shift = delta as f32 / rate as f32;
        }
        if self.gain_db > 0. {
            let gain = 10f32.powf(rng.random_range(-self.gain_db..=self.gain_db) / 20.);
            samples.iter_mut().for_each(|x| *x *= gain);
        }
        if let Some(min_snr) = self.noise_snr_db
            && rng.random_bool(0.5)
        {
            let snr = min_snr + rng.random_range(0.0..15.);
            let mut noise = vec![0.; samples.len()];
            if let Some(bg) = background.filter(|x| x.sample_count() > 0) {
                let len = bg.sample_count();
                let offset = rng.random_range(0..len);
                // Wrap once, then repeat the rotated period in memory. Even
                // a very short loop takes at most two reads from disk.
                let period = len.min(noise.len());
                let first = (len - offset).min(period);
                bg.copy_samples(offset, &mut noise[..first])?;
                if first < period {
                    bg.copy_samples(0, &mut noise[first..period])?;
                }
                for i in period..noise.len() {
                    noise[i] = noise[i - period];
                }
            } else {
                noise
                    .iter_mut()
                    .for_each(|x| *x = rng.random_range(-1f32..1.));
            }
            mix_noise(samples, &noise, snr);
        }
        Ok(timing)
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

// Speed perturbation changes pitch and duration together (Ko et al., 2015).
// https://www.isca-archive.org/interspeech_2015/ko15_interspeech.html
fn change_speed(
    samples: &mut [f32],
    events: &mut Vec<Event>,
    rate: u32,
    factor: f32,
) -> Result<()> {
    ensure!(
        rate > 0 && factor > 0. && factor.is_finite(),
        "invalid speed or rate"
    );
    if factor == 1. {
        return Ok(());
    }
    // Fixed output bounds work and memory even when a very slow clip is
    // cropped. Rubato scales the low-pass cutoff down for faster playback.
    let ratio = f64::from(factor).recip();
    let frames = ((samples.len() as f64 * ratio).ceil() as usize).min(samples.len());
    let window = WindowFunction::BlackmanHarris;
    let params = SincInterpolationParameters {
        sinc_len: (128. * factor.max(1.)).ceil() as usize,
        f_cutoff: rubato::calculate_cutoff(128, window),
        oversampling_factor: 32,
        interpolation: SincInterpolationType::Linear,
        window,
    };
    let mut resampler = SincFixedOut::new(ratio, 1., params, frames, 1)?;
    let needed = resampler.input_frames_next();
    let mut input = Vec::with_capacity(needed);
    input.extend_from_slice(&samples[..samples.len().min(needed)]);
    input.resize(needed, 0.);
    resampler.process_into_buffer(&[&input], &mut [&mut samples[..frames]], None)?;
    samples[frames..].fill(0.);
    let duration = samples.len() as f32 / rate as f32;
    let nyquist = rate as f32 * 0.5;
    events.retain_mut(|event| {
        event.start_time = (event.start_time / factor).max(0.);
        event.end_time = (event.end_time / factor).min(duration);
        event.low_freq = (event.low_freq * factor).max(0.);
        event.high_freq = (event.high_freq * factor).min(nyquist);
        event.start_time < event.end_time && event.low_freq < event.high_freq
    });
    Ok(())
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
    fn background_crops_match_a_cyclic_slice_and_preserve_rng() -> Result<()> {
        let cfg = AugmentConfig {
            noise_snr_db: Some(10.),
            ..AugmentConfig::disabled()
        };
        let mut actual = ChaCha8Rng::seed_from_u64(42);
        let mut reference = actual.clone();
        for len in [1, 7, 32, 63] {
            let bg: Vec<_> = (0..len).map(|i| i as f32 - 2.).collect();
            for _ in 0..24 {
                let mut samples = [0.125; 32];
                let mut expected = samples;
                if reference.random_bool(0.5) {
                    let snr = 10. + reference.random_range(0.0..15.);
                    let start = reference.random_range(0..bg.len());
                    let noise: Vec<_> = bg.iter().copied().cycle().skip(start).take(32).collect();
                    mix_noise(&mut expected, &noise, snr);
                }
                cfg.waveform(&mut samples, &mut vec![], 16000, Some(&bg), &mut actual)?;
                assert_eq!(samples, expected);
            }
        }
        assert_eq!(actual.random::<u64>(), reference.random::<u64>());
        Ok(())
    }

    #[test]
    fn overlay_skips_self_and_preserves_rng_when_disabled() -> Result<()> {
        let mut cfg = serde_json::from_str::<AugmentConfig>("{}")?;
        assert_eq!(cfg.overlay, 0.);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut reference = rng.clone();
        assert_eq!(cfg.overlay_pair(1, 5, &mut rng), None);
        cfg.overlay = 1.;
        assert_eq!(cfg.overlay_pair(0, 1, &mut rng), None);
        assert_eq!(rng.random::<u64>(), reference.random::<u64>());
        for i in 0..10 {
            let (other, weight) = cfg.overlay_pair(i, 10, &mut rng).unwrap();
            assert!(other < 10 && other != i);
            assert!((1.0 / 3.0..=2.0 / 3.0).contains(&weight));
        }
        for task in [ModelTask::Tag, ModelTask::Detect, ModelTask::Segment] {
            cfg.validate(task)?;
        }
        assert!(cfg.validate(ModelTask::Classify).is_err());
        assert!(cfg.validate(ModelTask::Embeddings).is_err());
        for invalid in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            cfg.overlay = invalid;
            assert!(cfg.validate(ModelTask::Tag).is_err());
        }
        Ok(())
    }

    #[test]
    fn transformed_intervals_agree_with_box_times_and_keep_cropped_audio_out() -> Result<()> {
        let mut config = AugmentConfig::disabled();
        config.speed = 0.3;
        config.shift = 0.4;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for _ in 0..12 {
            let event = Event {
                class_id: 0,
                start_time: 0.08,
                end_time: 0.94,
                low_freq: 130.,
                high_freq: 800.,
            };
            let mut events = vec![event];
            let mut samples = vec![0.; 8000];
            let timing = config.waveform_with_timing(
                &mut samples,
                &mut events,
                8000,
                None::<&[f32]>,
                &mut rng,
            )?;
            assert_eq!(
                timing.apply(event.into()),
                events.first().copied().map(Interval::from)
            );
        }
        let timing = Timing {
            speed: 0.5,
            shift: -0.5,
            duration: 1.,
        };
        assert!(
            timing
                .apply(Interval {
                    class_id: 0,
                    start_time: 0.55,
                    end_time: 0.7
                })
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn speed_is_opt_in_and_does_not_consume_a_draw_when_disabled() -> Result<()> {
        assert_eq!(serde_json::from_str::<AugmentConfig>("{}")?.speed, 0.);
        let mut cfg = AugmentConfig::disabled();
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut original = rng.clone();
        let mut data = [1., -1.];
        cfg.waveform(&mut data, &mut vec![], 10, None, &mut rng)?;
        assert_eq!(data, [1., -1.]);
        assert_eq!(original.random::<u64>(), rng.random::<u64>());
        for invalid in [-0.1, 1., f32::NAN, f32::INFINITY] {
            cfg.speed = invalid;
            assert!(cfg.validate(ModelTask::Detect).is_err());
        }
        Ok(())
    }

    #[test]
    fn faster_audio_moves_pitch_and_rejects_aliases() -> Result<()> {
        let phase = |i: usize, hz: f32| std::f32::consts::TAU * hz * i as f32 / 4096.;
        let tone = |hz: f32| (0..4096).map(|i| phase(i, hz).sin()).collect::<Vec<_>>();
        let mut samples = tone(256.);
        change_speed(&mut samples, &mut vec![], 4096, 1.5)?;
        assert!(samples[2731..].iter().all(|&x| x == 0.));
        // Project the unpadded interior onto the expected 384 Hz sinusoid.
        let (mut re, mut im) = (0., 0.);
        for (i, &x) in samples[256..2304].iter().enumerate() {
            let (sin, cos) = phase(i, 384.).sin_cos();
            re += x * cos;
            im += x * sin;
        }
        assert!((re.hypot(im) / 1024. - 1.).abs() < 0.002);
        let mut high = tone(1500.);
        change_speed(&mut high, &mut vec![], 4096, 1.5)?;
        assert!(high[256..2304].iter().all(|x| x.abs() < 0.001));
        Ok(())
    }

    #[test]
    fn speed_clips_boxes_and_preserves_onsets() -> Result<()> {
        let event = Event {
            class_id: 2,
            start_time: 0.2,
            end_time: 0.8,
            low_freq: 300.,
            high_freq: 900.,
        };
        for factor in [0.5, 1.25] {
            let mut events = vec![
                event,
                Event {
                    start_time: 0.7,
                    low_freq: 850.,
                    ..event
                },
            ];
            let mut samples = vec![0.; 2000];
            samples[400] = 1.;
            change_speed(&mut samples, &mut events, 2000, factor)?;
            assert_eq!(
                events,
                vec![Event {
                    start_time: event.start_time / factor,
                    end_time: (event.end_time / factor).min(1.),
                    low_freq: event.low_freq * factor,
                    high_freq: (event.high_freq * factor).min(1000.),
                    ..event
                }]
            );
            let peak = samples
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert!(peak.abs_diff((events[0].start_time * 2000.).round() as usize) <= 1);
        }
        Ok(())
    }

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
            config
                .waveform(&mut v, &mut vec![], 1000, None, &mut rng)
                .unwrap();
            config.spectrogram(&mut v, 20, 50, &mut rng);
            v
        };
        assert_eq!(apply(), apply());
    }
}
