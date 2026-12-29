//! Run the train example first to generate these files.

use waylon::{Model, Result, SearchOptions};

fn main() -> Result<()> {
    let model = Model::new("target/waylon-example/train/exports/best.bpk")?;
    let query = "target/waylon-example/clips/val/low/000.wav";
    let source = "target/waylon-example/train/sequence.wav";
    let options = SearchOptions {
        top_k: 3,
        ..Default::default()
    };
    for hit in model.search(query, [source], options)? {
        println!("{:.2}s  {:.3}", hit.start_time, hit.similarity);
    }
    Ok(())
}
