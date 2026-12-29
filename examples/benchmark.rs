//! Native half of tools/benchmark/compare.py. Run with a release build.

use anyhow::{Result, bail, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use std::{fs::File, io::Write, path::PathBuf, time::Instant};
use waylon::{Audio, Device, Frontend, Predictor, WindowOptions};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// New file receiving the exact little-endian mono samples used by both runtimes.
    #[arg(long)]
    pcm: PathBuf,
    #[arg(long, default_value = "cpu")]
    device: String,
    /// Use the WGPU mixed precision path.
    #[arg(long)]
    fp16: bool,
    #[arg(long, default_value_t = 1)]
    batch: usize,
    #[arg(long, default_value_t = 1)]
    threads: usize,
    #[arg(long, default_value_t = 3)]
    warmup: usize,
    #[arg(long, default_value_t = 20)]
    runs: usize,
}

fn measure<T>(args: &Args, device: &Device, run: impl Fn() -> Result<T>) -> Result<(T, Vec<f64>)> {
    let output = run()?;
    for _ in 1..args.warmup {
        std::hint::black_box(run()?);
    }
    let mut elapsed = Vec::new();
    for _ in 0..args.runs {
        device.sync()?;
        let start = Instant::now();
        let value = run()?;
        device.sync()?;
        elapsed.push(start.elapsed().as_secs_f64() * 1000.);
        std::hint::black_box(value);
    }
    Ok((output, elapsed))
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(!cfg!(debug_assertions), "use cargo build --release");
    ensure!(
        args.threads > 0 && args.batch > 0 && args.warmup > 0 && args.runs > 0,
        "threads, batch, warmup and runs must be positive"
    );
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    let device = match args.device.as_str() {
        "cpu" => Device::flex(),
        #[cfg(feature = "gpu")]
        "gpu" => waylon::default_wgpu_device().0,
        _ => bail!("choose cpu or build with --features gpu for gpu"),
    };
    let model = Predictor::new_on_device(args.model.clone(), device.clone())?;
    let model = if args.fp16 { model.with_fp16()? } else { model };
    let config = model.audio_config();
    let size = config.window_samples();
    let count = size
        .checked_mul(args.batch)
        .ok_or_else(|| anyhow::anyhow!("batch too large"))?;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut pcm = Vec::new();
    pcm.try_reserve_exact(count)?;
    for i in 0..count {
        let t = (i % size) as f32 / config.sample_rate as f32;
        let chirp = (std::f32::consts::TAU * (370. * t + 210. * t * t)).sin();
        pcm.push(0.1 * chirp + rng.random_range(-0.02..0.02));
    }
    let audio = Audio::new(pcm, config.sample_rate)?;
    let bytes: Vec<_> = audio.samples.iter().flat_map(|x| x.to_le_bytes()).collect();
    File::create_new(&args.pcm)?.write_all(&bytes)?;
    let options = WindowOptions {
        batch: args.batch,
        stride: Some(config.window_size),
        ..Default::default()
    };
    let (outputs, timings) = measure(&args, &device, || model.predict_scores(&audio, options))?;
    ensure!(outputs.len() == args.batch, "unexpected window count");

    // A standalone serial frontend profile. It is never subtracted from total latency.
    let frontend = Frontend::new(config.clone())?;
    let (_, feature_timings) = measure(&args, &Device::flex(), || {
        for window in audio.samples.chunks_exact(size) {
            std::hint::black_box(frontend.extract(window)?);
        }
        Ok(())
    })?;
    let scores: Vec<_> = outputs.into_iter().map(|row| row.scores).collect();
    let report = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "architecture": model.model_id(),
        "task": model.task(),
        "device": format!("{device:?}"),
        "precision": if args.fp16 { "fp16" } else { "fp32" },
        "threads": rayon::current_num_threads(),
        "sample_rate": config.sample_rate,
        "samples": size,
        "timings_ms": timings,
        "frontend_serial_ms": feature_timings,
        "scores": scores,
    });
    println!("{report}");
    Ok(())
}
