//! Run the train example first to generate these files.

use std::path::Path;
use waylon::{Model, Result, SearchOptions};

fn main() -> Result<()> {
    let root = Path::new("runs/waylon-example");
    let model = Model::new(root.join("train/exports/best.bpk"))?;
    let query = root.join("clips/val/low/000.wav");
    let source = root.join("train/sequence.wav");
    let options = SearchOptions {
        top_k: 3,
        ..Default::default()
    };
    for hit in model.search(query, [source], options)? {
        println!("{:.2}s  {:.3}", hit.start_time, hit.similarity);
    }
    Ok(())
}
