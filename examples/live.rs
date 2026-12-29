//! Feed decoded PCM blocks as they arrive. A microphone can supply the same slices.
//! `cargo run --release --example live -- --model model.bpk --source recording.wav`

use clap::Parser;
use std::{
    io::{self, Write},
    path::PathBuf,
};
use waylon::{AudioSource, Model, Result, WindowOptions};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    source: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let model = Model::new(args.model)?;
    let mut stream = model.stream(WindowOptions::default())?;
    let mut out = io::stdout().lock();
    AudioSource::from(args.source).visit_samples(model.audio_config().sample_rate, |block| {
        for row in stream.push(block)? {
            writeln!(out, "{}", serde_json::to_string(&row)?)?;
        }
        Ok(())
    })?;
    if let Some(row) = stream.finish()? {
        writeln!(out, "{}", serde_json::to_string(&row)?)?;
    }
    Ok(())
}
