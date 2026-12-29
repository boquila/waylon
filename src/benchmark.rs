use crate::{Audio, AudioConfig, Predictor, Result, WindowOptions};
use anyhow::{Context, ensure};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, f64::consts::TAU, time::Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BenchmarkOptions {
    pub warmup_runs: usize,
    pub timed_runs: usize,
}

impl Default for BenchmarkOptions {
    fn default() -> Self {
        Self {
            warmup_runs: 3,
            timed_runs: 20,
        }
    }
}

/// End-to-end latency per batch, including frontend and synchronized host readback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceBenchmark {
    pub warmup_runs: usize,
    pub timed_runs: usize,
    pub first_inference_ms: f64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub inferences_per_second: f64,
    pub audio_seconds_per_second: f64,
}

impl Predictor {
    /// Identity of the synthetic waveform used by [`Self::benchmark_batch`].
    /// Change this when the waveform or its generation changes.
    pub const BENCHMARK_FIXTURE: &'static str = "chirp-noise-v1";

    /// Benchmark one window of a deterministic frequency sweep with quiet noise.
    pub fn benchmark(&self, options: BenchmarkOptions) -> Result<InferenceBenchmark> {
        self.benchmark_batch(options, 1)
    }

    /// Benchmark a batch of deterministic sweeps across the model's passband.
    pub fn benchmark_batch(
        &self,
        options: BenchmarkOptions,
        batch: usize,
    ) -> Result<InferenceBenchmark> {
        self.benchmark_input(None, options, batch)
    }

    /// Benchmark decoded mono audio at the model's sample rate.
    ///
    /// Each run uses the first `batch` non-overlapping windows, looping the
    /// recording from the beginning if it is short. Preparing this fixed batch
    /// is outside the timer. Use [`Audio::resample`] first if rates differ.
    pub fn benchmark_audio(
        &self,
        audio: &Audio,
        options: BenchmarkOptions,
        batch: usize,
    ) -> Result<InferenceBenchmark> {
        self.benchmark_input(Some(audio), options, batch)
    }

    fn benchmark_input(
        &self,
        source: Option<&Audio>,
        options: BenchmarkOptions,
        batch: usize,
    ) -> Result<InferenceBenchmark> {
        ensure!(
            batch > 0
                && options.timed_runs > 0
                && options
                    .warmup_runs
                    .checked_add(options.timed_runs)
                    .is_some(),
            "batch and timed runs must be positive and the run count must fit"
        );
        let cfg = self.audio_config();
        let audio = prepare_batch(cfg, source, batch)?;
        let run = || -> Result<f64> {
            let start = Instant::now();
            let prediction = self.inference_with(
                audio.as_ref(),
                WindowOptions {
                    batch,
                    stride: Some(cfg.window_size),
                    ..Default::default()
                },
            )?;
            std::hint::black_box(prediction);
            Ok(start.elapsed().as_secs_f64() * 1000.)
        };
        let mut times = Vec::new();
        times
            .try_reserve_exact(options.timed_runs)
            .context("too many benchmark runs")?;
        let first_inference_ms = run()?;
        for _ in 0..options.warmup_runs {
            run()?;
        }
        for _ in 0..options.timed_runs {
            times.push(run()?);
        }
        times.sort_by(f64::total_cmp);
        let mean_ms = times.iter().sum::<f64>() / times.len() as f64;
        ensure!(
            mean_ms.is_finite() && mean_ms > 0.0,
            "invalid benchmark timing"
        );
        let inferences_per_second = batch as f64 * 1000. / mean_ms;
        Ok(InferenceBenchmark {
            warmup_runs: options.warmup_runs,
            timed_runs: options.timed_runs,
            first_inference_ms,
            mean_ms,
            p50_ms: times[(times.len() - 1) / 2],
            p95_ms: times[times.len() - times.len() / 20 - 1],
            min_ms: times[0],
            max_ms: times[times.len() - 1],
            inferences_per_second,
            audio_seconds_per_second: inferences_per_second * cfg.window_samples() as f64
                / f64::from(cfg.sample_rate),
        })
    }
}

fn prepare_batch<'a>(
    cfg: &AudioConfig,
    source: Option<&'a Audio>,
    batch: usize,
) -> Result<Cow<'a, Audio>> {
    let window = cfg.window_samples();
    let size = window.checked_mul(batch).context("batch is too large")?;
    if let Some(audio) = source {
        audio.validate()?;
        ensure!(
            audio.sample_rate == cfg.sample_rate,
            "expected benchmark audio at {} Hz, got {} Hz",
            cfg.sample_rate,
            audio.sample_rate
        );
        if audio.samples.len() == size {
            return Ok(Cow::Borrowed(audio));
        }
    }
    let mut samples = Vec::new();
    samples.try_reserve_exact(size)?;
    if let Some(audio) = source {
        samples.extend(audio.samples.iter().copied().cycle().take(size));
    } else {
        // A linear chirp covers both audible and ultrasonic models. Noise
        // keeps every frame active even when the sweep is between bins.
        let rate = f64::from(cfg.sample_rate);
        let start = f64::from(cfg.f_min) / rate;
        let slope = (f64::from(cfg.max_hz()) / rate - start) / window as f64;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for _ in 0..batch {
            samples.extend((0..window).map(|i| {
                let t = i as f64;
                let phase = TAU * t * (start + 0.5 * slope * t);
                0.3 * phase.sin() as f32 + rng.random_range(-0.02f32..0.02)
            }));
        }
    }
    Audio::new(samples, cfg.sample_rate).map(Cow::Owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_benchmark_is_reproducible_and_active_in_every_frame() -> Result<()> {
        for cfg in [AudioConfig::default(), AudioConfig::net2d()] {
            let first = prepare_batch(&cfg, None, 1)?;
            let pair = prepare_batch(&cfg, None, 2)?;
            let (a, b) = pair.samples.split_at(cfg.window_samples());
            assert_eq!(a, first.samples.as_slice());
            assert_ne!(a, b);
            assert!(
                a.chunks_exact(cfg.n_fft)
                    .all(|frame| frame.iter().any(|x| x.abs() > 0.1))
            );
        }
        Ok(())
    }

    #[test]
    fn benchmark_batch_loops_short_sources_and_crops_long_ones() -> Result<()> {
        let cfg = AudioConfig::default();
        let short = Audio::new(vec![0.1, 0.2, 0.3], cfg.sample_rate)?;
        let pair = prepare_batch(&cfg, Some(&short), 2)?;
        assert_eq!(pair.samples.len(), 2 * cfg.window_samples());
        assert!(
            pair.samples
                .iter()
                .eq(short.samples.iter().cycle().take(pair.samples.len()))
        );
        let first = prepare_batch(&cfg, Some(&pair), 1)?;
        assert_eq!(first.samples, pair.samples[..cfg.window_samples()]);
        Ok(())
    }
}
