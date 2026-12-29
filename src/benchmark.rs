use crate::{Audio, Predictor, Result, WindowOptions};
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use std::time::Instant;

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
    pub fn benchmark(&self, options: BenchmarkOptions) -> Result<InferenceBenchmark> {
        self.benchmark_batch(options, 1)
    }

    pub fn benchmark_batch(
        &self,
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
        let size = cfg
            .window_samples()
            .checked_mul(batch)
            .context("batch is too large")?;
        let mut samples = Vec::new();
        samples.try_reserve_exact(size)?;
        samples.resize(size, 0.);
        let audio = Audio::new(samples, cfg.sample_rate)?;
        let run = || -> Result<f64> {
            let start = Instant::now();
            let prediction = self.inference_with(
                &audio,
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
