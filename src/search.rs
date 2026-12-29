use crate::{
    AudioSource, Predictor, Result, WindowEmbedding, WindowOptions, audio::is_audio_path,
    dataset::recording_id,
};
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

mod index;
pub use index::SearchIndex;

/// Settings for sound-by-example retrieval.
#[derive(Clone, Copy, Debug)]
pub struct SearchOptions {
    /// Maximum windows per forward pass.
    pub batch: usize,
    /// Source window spacing in seconds. The query uses the model's stride.
    pub stride: Option<f32>,
    /// Maximum number of matches across all sources.
    pub top_k: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            batch: 1,
            stride: None,
            top_k: 5,
        }
    }
}

impl SearchOptions {
    fn windows(self) -> WindowOptions {
        WindowOptions {
            batch: self.batch,
            stride: self.stride,
            ..Default::default()
        }
    }
}

/// A matching window in source seconds, excluding any padding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchMatch {
    pub source: PathBuf,
    pub start_time: f32,
    pub end_time: f32,
    /// Cosine similarity from -1 to 1.
    pub similarity: f64,
}

struct Ranking {
    direction: Vec<f64>,
    limit: usize,
    hits: Vec<SearchMatch>,
}

// Only recovery needs per-source staging. The decoder can fail after
// several complete forward passes, even at the last packet of a WAV.
trait SearchSink {
    type Pending;
    fn pending() -> Self::Pending;
    fn push(
        &mut self,
        path: &Path,
        window: &WindowEmbedding,
        pending: Option<&mut Self::Pending>,
    ) -> Result<()>;
    fn commit(&mut self, pending: Self::Pending) -> Result<()>;
}

impl SearchSink for Ranking {
    type Pending = Vec<SearchMatch>;
    fn pending() -> Self::Pending {
        Vec::new()
    }

    fn push(
        &mut self,
        source: &Path,
        window: &WindowEmbedding,
        pending: Option<&mut Self::Pending>,
    ) -> Result<()> {
        let hits = pending.unwrap_or(&mut self.hits);
        if let Some(similarity) = cosine(&self.direction, &window.embedding) {
            insert(hits, self.limit, similarity, || SearchMatch {
                source: source.to_owned(),
                start_time: window.start_time,
                end_time: window.end_time,
                similarity,
            });
        }
        Ok(())
    }

    fn commit(&mut self, pending: Self::Pending) -> Result<()> {
        for hit in pending {
            insert(&mut self.hits, self.limit, hit.similarity, || hit);
        }
        Ok(())
    }
}

fn insert(
    hits: &mut Vec<SearchMatch>,
    limit: usize,
    score: f64,
    hit: impl FnOnce() -> SearchMatch,
) {
    let rank = hits.partition_point(|h| h.similarity >= score);
    if rank < limit {
        if hits.len() == limit {
            hits.pop();
        }
        hits.insert(rank, hit());
    }
}

type Skip<'a> = &'a mut dyn FnMut(&Path, &anyhow::Error);

impl Predictor {
    /// Find windows whose pooled embeddings are closest to the mean query embedding.
    /// Search each recording once, using its first supplied path. Overlapping
    /// windows within the same recording are allowed.
    /// Equal scores retain the earliest visited match. Zero vectors are skipped.
    pub fn search<'a>(
        &self,
        query: impl Into<AudioSource<'a>>,
        sources: impl IntoIterator<Item = impl AsRef<Path>>,
        options: SearchOptions,
    ) -> Result<Vec<SearchMatch>> {
        self.search_with_errors(query, sources, options, None)
    }

    /// Like [`Self::search`]. With a callback, report and omit unreadable
    /// recordings. Query, model and directory errors still stop the search.
    pub fn search_with_errors<'a>(
        &self,
        query: impl Into<AudioSource<'a>>,
        sources: impl IntoIterator<Item = impl AsRef<Path>>,
        options: SearchOptions,
        on_skip: Option<Skip<'_>>,
    ) -> Result<Vec<SearchMatch>> {
        let mut ranking = self.search_query(query, options)?;
        self.visit_search_windows(sources, options, on_skip, &mut ranking)?;
        Ok(ranking.hits)
    }

    fn search_query<'a>(
        &self,
        query: impl Into<AudioSource<'a>>,
        options: SearchOptions,
    ) -> Result<Ranking> {
        ensure!(options.top_k > 0, "top-k must be positive");
        let windows = options.windows();
        self.window_stride(windows)?;

        // Normalizing the sum yields the direction of the mean without
        // retaining the individual windows of a long query.
        let mut direction = vec![0.0_f64; self.model_id().embedding_dim()];
        self.visit_embeddings(
            query,
            WindowOptions {
                stride: None,
                ..windows
            },
            |window| {
                for (sum, x) in direction.iter_mut().zip(window.embedding) {
                    *sum += f64::from(x);
                }
                Ok(())
            },
        )
        .context("embedding search query")?;
        let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        ensure!(norm > 0., "query embedding is zero, try a different clip");
        for x in &mut direction {
            *x /= norm;
        }

        Ok(Ranking {
            direction,
            limit: options.top_k,
            hits: Vec::new(),
        })
    }

    fn visit_search_windows<S: SearchSink>(
        &self,
        sources: impl IntoIterator<Item = impl AsRef<Path>>,
        options: SearchOptions,
        mut on_skip: Option<Skip<'_>>,
        sink: &mut S,
    ) -> Result<()> {
        let mut succeeded = false;
        let mut scan = |paths: &[PathBuf], on_skip: &mut Option<Skip<'_>>| -> Result<()> {
            if let Some(skip) = on_skip {
                let mut pending: Vec<_> = paths.iter().map(|_| S::pending()).collect();
                let results =
                    self.visit_embeddings_batch_results(paths, options.windows(), |id, window| {
                        sink.push(&paths[id], &window, Some(&mut pending[id]))
                    })?;
                for ((path, result), staged) in paths.iter().zip(results).zip(pending) {
                    if let Err(error) = result {
                        skip(path, &error);
                    } else {
                        sink.commit(staged)?;
                        succeeded = true;
                    }
                }
            } else {
                self.visit_embeddings_batch(paths, options.windows(), |id, window| {
                    sink.push(&paths[id], &window, None)
                })?;
            }
            Ok(())
        };
        // Fill a forward pass even when each recording contains just one window.
        let mut group = Vec::new();
        let mut seen = HashSet::new();
        for source in sources {
            for path in recording_paths(source)? {
                let id = match (recording_id(&path), &mut on_skip) {
                    (Err(error), Some(skip)) => {
                        skip(&path, &error);
                        continue;
                    }
                    (id, _) => id?,
                };
                if !seen.insert(id) {
                    continue;
                }
                group.push(path);
                if group.len() == options.batch {
                    scan(&group, &mut on_skip)?;
                    group.clear();
                }
            }
        }
        if !group.is_empty() {
            scan(&group, &mut on_skip)?;
        }
        ensure!(
            on_skip.is_none() || succeeded,
            "could not read any source recordings"
        );
        Ok(())
    }
}

fn cosine(direction: &[f64], row: &[f32]) -> Option<f64> {
    let (mut dot, mut energy) = (0., 0.);
    for (&q, &x) in direction.iter().zip(row) {
        let x = f64::from(x);
        dot += q * x;
        energy += x * x;
    }
    (energy > 0.).then(|| (dot / energy.sqrt()).clamp(-1., 1.))
}

/// Return an explicit file or recursively list a folder's audio files in path order.
pub fn recording_paths(source: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
    let source = source.as_ref();
    if !source.is_dir() {
        return Ok(vec![source.to_owned()]);
    }
    let mut paths = Vec::new();
    let mut pending = vec![source.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).with_context(|| format!("reading {}", dir.display()))? {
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
        source.display()
    );
    paths.sort();
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_skips_zero_vectors_and_handles_extreme_scales() {
        assert_eq!(cosine(&[1., 0.], &[0., 0.]), None);
        assert_eq!(cosine(&[1., 0.], &[f32::MAX, 0.]), Some(1.));
        assert_eq!(cosine(&[1., 0.], &[-f32::MIN_POSITIVE, 0.]), Some(-1.));
        assert_eq!(cosine(&[1., 0.], &[0., 1.]), Some(0.));
    }
}
