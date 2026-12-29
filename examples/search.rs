//! Search long recordings by cosine similarity to a query clip.
//! See docs/README.md for an example using generated audio.

use anyhow::ensure;
use clap::Parser;
use std::{num::NonZeroUsize, path::PathBuf};
use waylon::{Model, Result, WindowOptions};

#[derive(Parser)]
#[command(about = "Find recording windows that sound like a query clip")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    query: PathBuf,
    /// One or more recordings. The ranking spans all files.
    #[arg(long, required = true, num_args = 1..)]
    source: Vec<PathBuf>,
    /// Spacing between source windows in seconds.
    #[arg(long)]
    stride: Option<f32>,
    #[arg(long, default_value = "1")]
    batch: NonZeroUsize,
    #[arg(long, default_value = "5")]
    top_k: NonZeroUsize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let model = Model::new(args.model)?;
    let mut windows = WindowOptions {
        batch: args.batch.get(),
        ..Default::default()
    };

    // The direction of a sum is the direction of the mean. Retain one
    // vector even if the query spans more than one model window.
    let mut query = vec![0.0_f64; model.model_id().embedding_dim()];
    model.visit_embeddings(args.query, windows, |window| {
        for (sum, x) in query.iter_mut().zip(window.embedding) {
            *sum += f64::from(x);
        }
        Ok(())
    })?;
    let length = query.iter().map(|x| x * x).sum::<f64>().sqrt();
    ensure!(
        length > 0.0,
        "query embedding is zero, try a different clip"
    );
    for x in &mut query {
        *x /= length;
    }

    let mut best = Vec::new();
    windows.stride = args.stride;
    for path in &args.source {
        model.visit_embeddings(path, windows, |window| {
            let mut dot = 0.0;
            let mut energy = 0.0;
            for (&q, x) in query.iter().zip(window.embedding) {
                let x = f64::from(x);
                dot += q * x;
                energy += x * x;
            }
            if energy == 0.0 {
                return Ok(());
            }
            let score = (dot / energy.sqrt()).clamp(-1.0, 1.0);

            // Insert after equal scores, keeping the earliest visited match.
            let rank = best.partition_point(|&(s, _, _, _)| s >= score);
            if rank < args.top_k.get() {
                if best.len() == args.top_k.get() {
                    best.pop();
                }
                best.insert(rank, (score, window.start_time, window.end_time, path));
            }
            Ok(())
        })?;
    }
    println!("cosine\tstart_s\tend_s\tfile");
    for (score, start, end, path) in best {
        println!("{score:.6}\t{start}\t{end}\t{}", path.display());
    }
    Ok(())
}
