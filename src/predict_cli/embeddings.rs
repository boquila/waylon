use super::{Job, persist, print_json, save, show_embeddings, stage, visit_predictions};
use std::io::{self, BufWriter, Read, Seek, Write};
use tempfile::NamedTempFile;
use waylon::{AudioInfo, Predictor, Result, WindowEmbedding, WindowOptions};

pub(super) fn run(
    predictor: &Predictor,
    mut windows: WindowOptions,
    jobs: &[Job],
    skip_errors: bool,
    folder: bool,
    json: bool,
    quiet: bool,
) -> Result<()> {
    // Text and SVG only display a dimension and window count.
    windows.patch_embeddings &= json || jobs.iter().any(|job| job.output.is_some());
    visit_predictions(
        jobs,
        windows.batch,
        |chunk| {
            let mut rows: Vec<_> = chunk.iter().map(|_| Recording::default()).collect();
            let sources = chunk.iter().map(|job| &job.path);
            let visit = |id: usize, window| rows[id].push(&chunk[id], json, window);
            let infos = if skip_errors {
                predictor.visit_embeddings_batch_results(sources, windows, visit)?
            } else {
                predictor
                    .visit_embeddings_batch(sources, windows, visit)?
                    .into_iter()
                    .map(Ok)
                    .collect()
            };
            Ok(rows
                .into_iter()
                .zip(infos)
                .map(|(row, info)| info.map(|info| (row, info)))
                .collect())
        },
        |job, row, info| row.finish(job, info, folder, json, quiet),
    )
}

// Write windows directly into the eventual result file. Stage stdout-only
// JSON too, so a failed decoder never emits a partial record.
#[derive(Default)]
struct Recording {
    windows: usize,
    sum: Vec<f32>,
    output: Option<BufWriter<NamedTempFile>>,
}

impl Recording {
    fn push(&mut self, job: &Job, json: bool, window: WindowEmbedding) -> Result<()> {
        if self.windows == 0 {
            self.sum.resize(window.embedding.len(), 0.);
            let file = match &job.output {
                Some(path) => Some(stage(path)?),
                None if json => Some(NamedTempFile::new()?),
                None => None,
            };
            self.output = file.map(BufWriter::new);
        }
        for (sum, &value) in self.sum.iter_mut().zip(&window.embedding) {
            *sum += value;
        }
        if let Some(writer) = &mut self.output {
            if self.windows == 0 {
                writer.write_all(br#"{"windows":["#)?;
            } else {
                writer.write_all(b",")?;
            }
            serde_json::to_writer(writer, &window)?;
        }
        self.windows += 1;
        Ok(())
    }

    fn finish(
        mut self,
        job: &Job,
        info: AudioInfo,
        folder: bool,
        json: bool,
        quiet: bool,
    ) -> Result<()> {
        let dim = self.sum.len();
        if let Some(plot) = &job.plot {
            let svg = waylon::plot::plot_embedding_svg(&job.path, info, dim, self.windows)?;
            save(plot, |writer| Ok(writer.write_all(svg.as_bytes())?))?;
        }
        if let Some(mut writer) = self.output {
            for sum in &mut self.sum {
                *sum /= self.windows as f32;
            }
            writer.write_all(br#"],"audio_embedding":"#)?;
            serde_json::to_writer(&mut writer, &self.sum)?;
            writer.write_all(b"}\n")?;
            let temp = writer.into_inner().map_err(|error| error.into_error())?;
            let mut file = match &job.output {
                Some(path) => persist(temp, path)?,
                None => temp.into_file(),
            };
            if json {
                // The shared stdout formatter supplies its own newline.
                let bytes = file.stream_position()? - 1;
                file.rewind()?;
                print_json(&job.path, folder, |out| {
                    io::copy(&mut file.take(bytes), out)?;
                    Ok(())
                })?;
            }
        }
        if !quiet && !json {
            println!("{}", job.path.display());
            show_embeddings(self.windows, dim);
        }
        Ok(())
    }
}
