use super::{Job, Output, persist, save, show_embeddings, stage, visit_predictions};
use serde::Serialize;
use std::io::{self, BufWriter, Read, Seek, Write};
use tempfile::NamedTempFile;
use waylon::{Predictor, Result, WindowEmbedding, WindowOptions};

// The same fields as WindowScores, borrowing each row from the current batch.
#[derive(Serialize)]
struct Scores<'a> {
    start_time: f32,
    end_time: f32,
    scores: &'a [f32],
}

pub(super) fn scores(
    predictor: &Predictor,
    windows: WindowOptions,
    jobs: &[Job],
    skip_errors: bool,
    output: &mut Output<'_>,
) -> Result<()> {
    let names = predictor.class_names();
    let capture = output.needs_json();
    visit_predictions(
        jobs,
        windows.batch,
        |chunk| {
            let mut rows: Vec<_> = chunk.iter().map(|_| Windows::default()).collect();
            let sources = chunk.iter().map(|job| &job.path);
            let visit = |id: usize, start_time, end_time, scores: &[f32]| {
                let row = Scores {
                    start_time,
                    end_time,
                    scores,
                };
                rows[id].push(&chunk[id], capture, Some(names), &row)
            };
            if skip_errors {
                let infos = predictor.visit_scores_batch_results(sources, windows, visit)?;
                Ok(rows
                    .into_iter()
                    .zip(infos)
                    .map(|(row, info)| info.map(|_| row))
                    .collect())
            } else {
                predictor.visit_scores_batch(sources, windows, visit)?;
                Ok(rows.into_iter().map(Ok).collect())
            }
        },
        |job, row| {
            let count = row.count;
            row.finish(job, output, None, |out| {
                writeln!(
                    out,
                    "{}  {count} rows × {} classes",
                    job.path.display(),
                    names.len()
                )
            })
        },
    )
}

pub(super) fn embeddings(
    predictor: &Predictor,
    mut windows: WindowOptions,
    jobs: &[Job],
    skip_errors: bool,
    output: &mut Output<'_>,
) -> Result<()> {
    // Text and SVG only display a dimension and window count.
    let capture = output.needs_json();
    windows.patch_embeddings &= capture || jobs.iter().any(|job| job.output.is_some());
    visit_predictions(
        jobs,
        windows.batch,
        |chunk| {
            let mut rows: Vec<_> = chunk
                .iter()
                .map(|_| (Windows::default(), Vec::new()))
                .collect();
            let sources = chunk.iter().map(|job| &job.path);
            let visit = |id: usize, window: WindowEmbedding| {
                let (row, sum) = &mut rows[id];
                sum.resize(window.embedding.len(), 0.0);
                for (sum, &value) in sum.iter_mut().zip(&window.embedding) {
                    *sum += value;
                }
                row.push(&chunk[id], capture, None, &window)
            };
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
        |job, ((row, mut sum), info)| {
            let count = row.count;
            if let Some(plot) = &job.plot {
                let svg = waylon::plot::plot_embedding_svg(&job.path, info, sum.len(), count)?;
                save(plot, |writer| Ok(writer.write_all(svg.as_bytes())?))?;
            }
            for value in &mut sum {
                *value /= count as f32;
            }
            row.finish(job, output, Some(&sum), |out| {
                writeln!(out, "{}", job.path.display())?;
                show_embeddings(out, count, sum.len())
            })
        },
    )
}

// Write windows directly into the eventual result file. Stage stdout-only
// JSON too, so a failed decoder never emits a partial record.
#[derive(Default)]
struct Windows {
    count: usize,
    output: Option<BufWriter<NamedTempFile>>,
}

impl Windows {
    fn push(
        &mut self,
        job: &Job,
        json: bool,
        names: Option<&[String]>,
        window: &impl Serialize,
    ) -> Result<()> {
        if self.count == 0 {
            let file = match &job.output {
                Some(path) => Some(stage(path)?),
                None if json => Some(NamedTempFile::new()?),
                None => None,
            };
            self.output = file.map(BufWriter::new);
        }
        if let Some(writer) = &mut self.output {
            if self.count == 0 {
                writer.write_all(b"{")?;
                if let Some(names) = names {
                    writer.write_all(br#""class_names":"#)?;
                    serde_json::to_writer(&mut *writer, names)?;
                    writer.write_all(b",")?;
                }
                writer.write_all(br#""windows":["#)?;
            } else {
                writer.write_all(b",")?;
            }
            serde_json::to_writer(writer, window)?;
        }
        self.count += 1;
        Ok(())
    }

    fn finish(
        self,
        job: &Job,
        output: &mut Output<'_>,
        embedding: Option<&[f32]>,
        summary: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> Result<bool> {
        if let Some(mut writer) = self.output {
            writer.write_all(b"]")?;
            if let Some(mean) = embedding {
                writer.write_all(br#","audio_embedding":"#)?;
                serde_json::to_writer(&mut writer, mean)?;
            }
            writer.write_all(b"}\n")?;
            let temp = writer.into_inner().map_err(|error| error.into_error())?;
            let mut file = match &job.output {
                Some(path) => persist(temp, path)?,
                None => temp.into_file(),
            };
            if output.needs_json() {
                // Each destination supplies its own newline.
                let bytes = file.stream_position()? - 1;
                return output.write(
                    &job.path,
                    |out| {
                        file.rewind()?;
                        io::copy(&mut (&mut file).take(bytes), out)?;
                        Ok(())
                    },
                    summary,
                );
            }
        }
        output.summary(summary)
    }
}
