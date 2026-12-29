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
use waylon::{PredictOptions, Prediction, Predictor, Result, WindowOptions, audio::is_audio_path};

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
    /// Keep the strongest N detections across each recording after suppression.
    #[arg(long)]
    max_detections: Option<NonZeroUsize>,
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
    /// Save an annotated spectrogram as SVG. For a folder, supply a directory.
    #[arg(long)]
    plot: Option<PathBuf>,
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
            Predictor::with_options_on_device(self.model, self.device.resolve()?, options)?;
        let windows = WindowOptions {
            batch: self.batch.get(),
            stride: self.stride,
            top_k: self.top_k.map(NonZeroUsize::get),
            max_detections: self.max_detections.map(NonZeroUsize::get),
            embeddings: self.embeddings,
            patch_embeddings: self.patch_embeddings,
        };
        let folder = self.source.is_dir();
        if !folder && let (Some(json), Some(svg)) = (&self.output, &self.plot) {
            ensure!(json != svg, "--output and --plot need separate files");
        }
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
            paths
        } else {
            vec![self.source.clone()]
        };
        for chunk in paths.chunks(windows.batch) {
            let results = predictor.inference_batch_with_info(chunk, windows)?;
            for (path, (prediction, info)) in chunk.iter().zip(results) {
                let target = |dest: &Path, extension: &str| -> Result<PathBuf> {
                    if folder {
                        let mut name = path.strip_prefix(&self.source)?.as_os_str().to_os_string();
                        name.push(extension);
                        Ok(dest.join(name))
                    } else {
                        Ok(dest.to_owned())
                    }
                };
                if let Some(output) = &self.plot {
                    let svg = waylon::plot::plot_svg(path, info, &prediction)?;
                    save(&target(output, ".svg")?, |writer| {
                        writer.write_all(svg.as_bytes())?;
                        Ok(())
                    })?;
                }
                if let Some(output) = &self.output {
                    save_json(&target(output, ".json")?, &Payload(&prediction))?;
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
                                source: path,
                                prediction: Payload(&prediction),
                            },
                        )?;
                    } else {
                        serde_json::to_writer_pretty(&mut out, &Payload(&prediction))?;
                    }
                    writeln!(out)?;
                    out.flush()?;
                } else {
                    show(path, prediction);
                }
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

fn save(path: &Path, write: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = io::BufWriter::new(&mut file);
        write(&mut writer)?;
        writer.flush()?;
    }
    file.persist_noclobber(path)
        .with_context(|| format!("creating new file {}", path.display()))?;
    Ok(())
}

pub(crate) fn save_json(path: &Path, data: &impl Serialize) -> Result<()> {
    save(path, |writer| {
        serde_json::to_writer_pretty(&mut *writer, data)?;
        writeln!(writer)?;
        Ok(())
    })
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
