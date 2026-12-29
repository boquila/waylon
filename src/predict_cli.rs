use crate::DeviceSelection;
use anyhow::{Context, ensure};
use clap::Args;
use serde::Serialize;
use std::{
    fs,
    io::{self, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
};
use waylon::{
    BenchmarkOptions, PredictOptions, Prediction, Predictor, Result, WindowOptions,
    audio::is_audio_path,
};

#[derive(Debug, Args)]
pub struct PredictArgs {
    /// Self-contained inference artifact.
    #[arg(long)]
    model: PathBuf,
    /// Recording or folder of recordings. Subdirectories are included.
    #[arg(long)]
    source: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceSelection,
    /// Number of windows per model forward.
    #[arg(long, default_value = "1")]
    batch: NonZeroUsize,
    /// Override the window stride in seconds.
    #[arg(long)]
    stride: Option<f32>,
    /// Results per window. Defaults to five classes or all above-threshold tags.
    #[arg(long)]
    top_k: Option<NonZeroUsize>,
    /// Minimum confidence for multi-label tags or detections.
    #[arg(long, default_value_t = 0.25)]
    confidence: f32,
    /// Class-aware detection suppression threshold in time × frequency.
    #[arg(long, default_value_t = 0.45)]
    iou: f32,
    /// Return window and recording embeddings instead of labels.
    #[arg(long)]
    embeddings: bool,
    /// Include spatial features and shape. Implies --embeddings.
    #[arg(long)]
    patch_embeddings: bool,
    /// Write a new JSON file or a directory of per-source JSON files.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Print JSON. A folder produces one record per line in filename order.
    #[arg(long)]
    json: bool,
}

impl PredictArgs {
    pub fn run(self) -> Result<()> {
        let options = PredictOptions {
            confidence: self.confidence,
            iou: self.iou,
        };
        let predictor =
            Predictor::with_options_on_device(self.model, options, self.device.resolve()?)?;
        let windows = WindowOptions {
            batch: self.batch.get(),
            stride: self.stride,
            top_k: self.top_k.map(NonZeroUsize::get),
            embeddings: self.embeddings,
            patch_embeddings: self.patch_embeddings,
        };
        let folder = self.source.is_dir();
        let paths = if folder {
            let mut paths = Vec::new();
            let mut pending = vec![self.source.clone()];
            while let Some(dir) = pending.pop() {
                for entry in
                    fs::read_dir(&dir).with_context(|| format!("reading {}", dir.display()))?
                {
                    let entry = entry?;
                    let kind = entry.file_type()?;
                    if kind.is_dir() {
                        pending.push(entry.path());
                    } else if kind.is_file() && is_audio_path(entry.path()) {
                        paths.push(entry.path());
                    }
                }
            }
            ensure!(
                !paths.is_empty(),
                "no supported audio files in {}",
                self.source.display()
            );
            paths.sort();
            if let Some(dir) = &self.output {
                fs::create_dir_all(dir)?;
            }
            paths
        } else {
            vec![self.source.clone()]
        };
        for path in paths {
            let prediction = predictor
                .inference_with(&path, windows)
                .with_context(|| format!("predicting {}", path.display()))?;
            if self.json || self.output.is_some() {
                if let Some(output) = &self.output {
                    let output = if folder {
                        let mut name = path.strip_prefix(&self.source)?.as_os_str().to_os_string();
                        name.push(".json");
                        output.join(name)
                    } else {
                        output.clone()
                    };
                    save_json(&output, &Payload(&prediction))?;
                }
                if self.json {
                    let mut out = io::BufWriter::new(io::stdout().lock());
                    if folder {
                        #[derive(Serialize)]
                        struct Row<'a> {
                            source: &'a Path,
                            prediction: Payload<'a>,
                        }
                        serde_json::to_writer(
                            &mut out,
                            &Row {
                                source: &path,
                                prediction: Payload(&prediction),
                            },
                        )?;
                    } else {
                        serde_json::to_writer_pretty(&mut out, &Payload(&prediction))?;
                    }
                    writeln!(out)?;
                    out.flush()?;
                }
            }
            if !self.json {
                show(&path, prediction);
            }
        }
        Ok(())
    }
}

// Keep the CLI's untagged JSON while allowing large spatial embeddings to
// stream directly to the sink without a second heap tree or f64 conversion.
struct Payload<'a>(&'a Prediction);
impl Serialize for Payload<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match self.0 {
            Prediction::Classifications(v) | Prediction::Tags(v) => v.serialize(serializer),
            Prediction::Detections(v) => v.serialize(serializer),
            Prediction::Embeddings(e) => e.serialize(serializer),
        }
    }
}

fn save_json(path: &Path, data: &impl Serialize) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = io::BufWriter::new(&mut file);
        serde_json::to_writer_pretty(&mut writer, data)?;
        writeln!(writer)?;
        writer.flush()?;
    }
    file.persist_noclobber(path)
        .with_context(|| format!("creating new file {}", path.display()))?;
    Ok(())
}

fn show(path: &Path, prediction: Prediction) {
    println!("{}", path.display());
    if prediction.is_empty() {
        println!("  No results");
    }
    match prediction {
        Prediction::Classifications(items) | Prediction::Tags(items) => {
            for p in items {
                println!(
                    "  {:8.3}–{:.3} s  {:6.2}%  {}",
                    p.start_time,
                    p.end_time,
                    100. * p.confidence,
                    p.class_name
                );
            }
        }
        Prediction::Detections(items) => {
            for p in items {
                println!(
                    "  {:8.3}–{:.3} s  {:.1}–{:.1} Hz  {:6.2}%  {}",
                    p.start_time,
                    p.end_time,
                    p.low_freq,
                    p.high_freq,
                    100. * p.confidence,
                    p.class_name
                );
            }
        }
        Prediction::Embeddings(e) => println!(
            "  {} windows, {}-dimensional embedding",
            e.windows.len(),
            e.audio_embedding.len()
        ),
    }
}

#[derive(Debug, Args)]
pub struct BenchArgs {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceSelection,
    #[arg(long, default_value_t = 1)]
    batch: usize,
    #[arg(long, default_value_t = 3)]
    warmup: usize,
    #[arg(long, default_value_t = 20, alias = "iterations")]
    runs: usize,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    save: Option<PathBuf>,
}

impl BenchArgs {
    pub fn run(self) -> Result<()> {
        let predictor = Predictor::new_on_device(self.model, self.device.resolve()?)?;
        let report = predictor.benchmark_batch(
            BenchmarkOptions {
                warmup_runs: self.warmup,
                timed_runs: self.runs,
            },
            self.batch,
        )?;
        if let Some(path) = self.save {
            save_json(&path, &report)?;
        }
        if self.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            println!(
                "{}  batch {}  first {:.2} ms  mean {:.2} ms  p50 {:.2} ms  p95 {:.2} ms",
                predictor.model_id(),
                self.batch,
                report.first_inference_ms,
                report.mean_ms,
                report.p50_ms,
                report.p95_ms
            );
            println!(
                "{:.1} windows/s  {:.1}× real time",
                report.inferences_per_second, report.audio_seconds_per_second
            );
        }
        Ok(())
    }
}
