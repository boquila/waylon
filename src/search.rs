use crate::{
    AudioSource, Predictor, Result, WindowEmbedding, WindowOptions,
    audio::is_audio_path,
    dataset::{is_recording_table, recording_id, table_paths},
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

/// A search by one or more example recordings. A single path or PCM source
/// can still be passed directly to [`Predictor::search`] or [`SearchIndex::search`].
///
/// Each example has equal weight regardless of duration. We normalize its
/// mean embedding, then subtract the negative centroid from the positive
/// centroid before cosine scoring. This is a form of
/// [relevance feedback](https://nlp.stanford.edu/IR-book/html/htmledition/the-rocchio71-algorithm-1.html)
/// for signed embeddings.
///
/// ```no_run
/// # fn example(model: &waylon::Model) -> waylon::Result<()> {
/// let query = waylon::SearchQuery::new("one.wav")
///     .positive("two.wav")
///     .negative("wind.wav")
///     .per_recording(1);
/// let hits = model.search(query, ["recordings"], Default::default())?;
/// # Ok(()) }
/// ```
pub struct SearchQuery<'a> {
    positive: Vec<AudioSource<'a>>,
    negative: Vec<AudioSource<'a>>,
    per_recording: Option<usize>,
}

impl<'a> SearchQuery<'a> {
    /// Start with a clip like the sound you want.
    pub fn new(clip: impl Into<AudioSource<'a>>) -> Self {
        Self {
            positive: vec![clip.into()],
            negative: Vec::new(),
            per_recording: None,
        }
    }

    /// Add another example of the target sound.
    pub fn positive(mut self, clip: impl Into<AudioSource<'a>>) -> Self {
        self.positive.push(clip.into());
        self
    }

    /// Add an example of a sound to avoid.
    pub fn negative(mut self, clip: impl Into<AudioSource<'a>>) -> Self {
        self.negative.push(clip.into());
        self
    }

    /// Keep up to this many hits per recording. Must be positive.
    pub fn per_recording(mut self, limit: usize) -> Self {
        self.per_recording = Some(limit);
        self
    }
}

impl<'a, T: Into<AudioSource<'a>>> From<T> for SearchQuery<'a> {
    fn from(clip: T) -> Self {
        Self::new(clip)
    }
}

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
    per_recording: Option<usize>,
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
        mut window: WindowEmbedding,
        pending: Option<&mut Self::Pending>,
    ) -> Result<()> {
        // A single-sample tail can round to zero duration on long recordings.
        // Search needs positive intervals, while stitched frames must keep
        // their exact shared boundary.
        window.start_time = window.start_time.min(window.end_time.next_down());
        self.store(path, &window, pending)
    }
    fn store(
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

    fn store(
        &mut self,
        source: &Path,
        window: &WindowEmbedding,
        pending: Option<&mut Self::Pending>,
    ) -> Result<()> {
        let norm = row_norm(&window.embedding);
        self.score(source, window, norm, pending);
        Ok(())
    }

    fn commit(&mut self, pending: Self::Pending) -> Result<()> {
        for hit in pending {
            insert(
                &mut self.hits,
                self.limit,
                self.per_recording,
                hit.similarity,
                || hit,
            );
        }
        Ok(())
    }
}

fn insert(
    hits: &mut Vec<SearchMatch>,
    limit: usize,
    per_recording: Option<usize>,
    score: f64,
    hit: impl FnOnce() -> SearchMatch,
) {
    let rank = hits.partition_point(|h| h.similarity >= score);
    if rank >= limit {
        return;
    }
    let hit = hit();
    if let Some(cap) = per_recording {
        // Enforce diversity before the global cutoff. A late, better hit
        // replaces the weakest from the same file. Ties keep visitation order.
        let mut same = hits
            .iter()
            .enumerate()
            .filter(|(_, row)| row.source == hit.source);
        if let Some((weakest, _)) = same.next_back()
            && (cap == 1 || same.count() + 1 == cap)
        {
            if rank > weakest {
                return;
            }
            hits.remove(weakest);
        }
    }
    if hits.len() == limit {
        hits.pop();
    }
    hits.insert(rank, hit);
}

type Skip<'a> = &'a mut dyn FnMut(&Path, &anyhow::Error);

impl Predictor {
    /// Find the windows most similar to one clip or a [`SearchQuery`].
    /// Sources may be files, folders or CSV/TSV tables (see [`recording_paths`]).
    /// Search each recording once, using its first supplied path. Overlapping
    /// windows within the same recording are allowed.
    /// Equal scores retain the earliest visited match. Zero vectors are skipped.
    pub fn search<'a>(
        &self,
        query: impl Into<SearchQuery<'a>>,
        sources: impl IntoIterator<Item = impl AsRef<Path>>,
        options: SearchOptions,
    ) -> Result<Vec<SearchMatch>> {
        self.search_with_errors(query, sources, options, None)
    }

    /// Like [`Self::search`]. With a callback, report and omit unreadable
    /// recordings. Query, model and directory errors still stop the search.
    pub fn search_with_errors<'a>(
        &self,
        query: impl Into<SearchQuery<'a>>,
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
        query: impl Into<SearchQuery<'a>>,
        options: SearchOptions,
    ) -> Result<Ranking> {
        ensure!(options.top_k > 0, "top-k must be positive");
        let windows = options.windows();
        self.window_stride(windows)?;

        let mut query = query.into();
        ensure!(
            query.per_recording != Some(0),
            "per-recording limit must be positive"
        );
        let positive = query.positive.len();
        let negative = query.negative.len();
        query.positive.append(&mut query.negative);

        // Visit all examples in one batched pass, retaining just two
        // vectors, even when individual clips span thousands of windows.
        let dim = self.model_id().embedding_dim();
        let mut direction = vec![0.0_f64; dim];
        let mut sum = vec![0.0_f64; dim];
        let mut previous = 0;
        let mut finish = |id: usize, sum: &mut [f64]| -> Result<()> {
            let norm = length(sum);
            ensure!(
                norm > 0.,
                "query embedding is zero for clip {}, try a different clip",
                id + 1
            );
            let weight = if id < positive {
                1. / positive as f64
            } else {
                -1. / negative as f64
            };
            for (dst, x) in direction.iter_mut().zip(sum) {
                *dst += (*x / norm) * weight;
                *x = 0.;
            }
            Ok(())
        };
        self.visit_embeddings_batch(
            query.positive,
            WindowOptions {
                stride: None,
                ..windows
            },
            |id, window| {
                if id != previous {
                    finish(previous, &mut sum)?;
                    previous = id;
                }
                for (total, x) in sum.iter_mut().zip(window.embedding) {
                    *total += f64::from(x);
                }
                Ok(())
            },
        )
        .context("embedding search query")?;
        finish(previous, &mut sum)?;
        if positive + negative > 1 {
            let norm = length(&direction);
            ensure!(
                norm > 1e-8,
                "query examples cancel out, choose more distinct clips"
            );
            for x in &mut direction {
                *x /= norm;
            }
        }

        Ok(Ranking {
            direction,
            limit: options.top_k,
            per_recording: query.per_recording.filter(|&n| n < options.top_k),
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
                        sink.push(&paths[id], window, Some(&mut pending[id]))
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
                    sink.push(&paths[id], window, None)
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

fn length(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn row_norm(row: &[f32]) -> f64 {
    row.iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn cosine(direction: &[f64], row: &[f32], norm: f64) -> Option<f64> {
    (norm > 0.).then(|| {
        let dot = direction
            .iter()
            .zip(row)
            .map(|(&q, &x)| q * f64::from(x))
            .sum::<f64>();
        (dot / norm).clamp(-1., 1.)
    })
}

impl Ranking {
    fn score(
        &mut self,
        source: &Path,
        window: &WindowEmbedding,
        norm: f64,
        pending: Option<&mut Vec<SearchMatch>>,
    ) {
        let Some(similarity) = cosine(&self.direction, &window.embedding, norm) else {
            return;
        };
        insert(
            pending.unwrap_or(&mut self.hits),
            self.limit,
            self.per_recording,
            similarity,
            || SearchMatch {
                source: source.to_owned(),
                start_time: window.start_time,
                end_time: window.end_time,
                similarity,
            },
        );
    }
}

/// List one recording, a folder's audio files in recursive path order, or the
/// recordings in an explicit CSV/TSV table. Tables use `path`, `file` or `filename`
/// relative to the table and keep the first occurrence of each recording.
pub fn recording_paths(source: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
    let source = source.as_ref();
    if !source.is_dir() {
        if is_recording_table(source) {
            return table_paths(source);
        }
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
        let cosine = |q: &[f64], row: &[f32]| super::cosine(q, row, row_norm(row));
        assert_eq!(cosine(&[1., 0.], &[0., 0.]), None);
        assert_eq!(cosine(&[1., 0.], &[f32::MAX, 0.]), Some(1.));
        assert_eq!(cosine(&[1., 0.], &[-f32::MIN_POSITIVE, 0.]), Some(-1.));
        assert_eq!(cosine(&[1., 0.], &[0., 1.]), Some(0.));
    }
}
