use crate::{AudioSource, Predictor, Result, WindowEmbedding, WindowOptions, audio::is_audio_path};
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

impl Ranking {
    fn consider(&mut self, source: &Path, window: &WindowEmbedding) {
        let Some(similarity) = cosine(&self.direction, &window.embedding) else {
            return;
        };
        let rank = self
            .hits
            .partition_point(|hit| hit.similarity >= similarity);
        if rank < self.limit {
            if self.hits.len() == self.limit {
                self.hits.pop();
            }
            self.hits.insert(
                rank,
                SearchMatch {
                    source: source.to_owned(),
                    start_time: window.start_time,
                    end_time: window.end_time,
                    similarity,
                },
            );
        }
    }
}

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
        let mut ranking = self.search_query(query, options)?;
        self.visit_search_windows(sources, options, |source, window| {
            ranking.consider(source, &window);
            Ok(())
        })?;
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

    fn visit_search_windows(
        &self,
        sources: impl IntoIterator<Item = impl AsRef<Path>>,
        options: SearchOptions,
        mut visit: impl FnMut(&Path, WindowEmbedding) -> Result<()>,
    ) -> Result<()> {
        let mut scan = |paths: &[PathBuf]| {
            self.visit_embeddings_batch(paths, options.windows(), |id, window| {
                visit(&paths[id], window)
            })
        };
        // Fill a forward pass even when each recording contains just one window.
        let mut group = Vec::new();
        let mut seen = HashSet::new();
        for source in sources {
            for path in recording_paths(source)? {
                let identity = path
                    .canonicalize()
                    .with_context(|| format!("locating recording {}", path.display()))?;
                if !seen.insert(identity) {
                    continue;
                }
                group.push(path);
                if group.len() == options.batch {
                    scan(&group)?;
                    group.clear();
                }
            }
        }
        if !group.is_empty() {
            scan(&group)?;
        }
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
