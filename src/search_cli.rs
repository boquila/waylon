use crate::DeviceSelection;
use clap::Args;
use std::{
    io::{self, Write},
    num::NonZeroUsize,
    path::PathBuf,
};
use waylon::{Predictor, Result, SearchOptions};

#[derive(Debug, Args)]
pub struct SearchArgs {
    #[arg(long)]
    model: PathBuf,
    /// Clip to match.
    #[arg(long)]
    query: PathBuf,
    /// Recordings or folders to search recursively.
    #[arg(long, required = true, num_args = 1..)]
    source: Vec<PathBuf>,
    /// Maximum matches across all recordings.
    #[arg(long, default_value = "5")]
    top_k: NonZeroUsize,
    /// Source window spacing in seconds.
    #[arg(long)]
    stride: Option<f32>,
    #[arg(long, default_value = "1")]
    batch: NonZeroUsize,
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceSelection,
    /// Print a JSON array in descending similarity order.
    #[arg(long)]
    json: bool,
}

impl SearchArgs {
    pub fn run(self) -> Result<()> {
        let model = Predictor::new_on_device(self.model, self.device.resolve()?)?;
        let options = SearchOptions {
            batch: self.batch.get(),
            stride: self.stride,
            top_k: self.top_k.get(),
        };
        let matches = model.search(self.query, self.source, options)?;
        let mut out = io::stdout().lock();
        if self.json {
            serde_json::to_writer(&mut out, &matches)?;
            writeln!(out)?;
        } else {
            writeln!(out, "cosine\tstart_s\tend_s\tfile")?;
            for hit in matches {
                writeln!(
                    out,
                    "{:.6}\t{}\t{}\t{}",
                    hit.similarity,
                    hit.start_time,
                    hit.end_time,
                    hit.source.display()
                )?;
            }
        }
        Ok(())
    }
}
