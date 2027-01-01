//! Train a small classifier offline, resume it, then use its best export.
//! Run with `cargo run --release --example train`.

use std::path::Path;
use waylon::{
    Audio, Model, ModelId, ModelTask, Result, dataset,
    training::{self, TrainingInitialization, TrainingRequest},
};

fn main() -> Result<()> {
    let root = Path::new("runs/waylon-example");
    let clips = root.join("clips");
    let data = clips.join("data.yaml");
    if !data.exists() {
        dataset::demo(&clips, ModelTask::Classify)?;
    }

    let init = TrainingInitialization::Scratch(ModelId::TinyCnn);
    let mut request = TrainingRequest::new(init, data);
    request.run_root = root.into();
    request.options.epochs = 15;
    request.options.learning_rate = 0.003;
    let run = training::train(request)?;

    // This is the total epoch count, including the first 15.
    let mut resume = TrainingRequest::resume(run.join("checkpoints/last"));
    resume.resume_epochs = Some(30);
    training::train(resume)?;

    let metrics = training::validate(run.join("checkpoints/best"))?;
    println!("{metrics}");
    let model = Model::new(run.join("exports/best.bpk"))?;
    let prediction = model.inference(clips.join("val/low/000.wav"))?;
    for label in prediction.classifications().expect("classification model") {
        println!("{}  {:.1}%", label.class_name, 100.0 * label.confidence);
    }

    // Build a short recording for the search example. Each clip lasts
    // 0.32 s and the three low sweeps alternate with high sweeps.
    let mut samples = Vec::new();
    for i in 1..=3 {
        for class in ["high", "low"] {
            let path = clips.join(format!("val/{class}/{i:03}.wav"));
            samples.extend(Audio::from_file(path)?.samples);
        }
    }
    Audio::new(samples, model.audio_config().sample_rate)?.write_wav(run.join("sequence.wav"))?;
    // Repeated runs get numbered directories. Publish only a completed pair.
    std::fs::write(root.join("latest"), run.to_string_lossy().as_bytes())?;
    println!("Saved results and sequence.wav in {}", run.display());
    Ok(())
}
