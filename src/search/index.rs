//! WLI v1 stores little-endian window rows in visitation order. A zero path
//! length repeats the previous path. The file ends with the number of rows
//! and the SHA-256 digest of all preceding bytes, including that count.

use super::{SearchMatch, SearchOptions, SearchQuery, SearchSink, Skip};
use crate::{Predictor, Result, WindowEmbedding};
use anyhow::{Context, ensure};
use burn_store::ModuleSnapshot;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 8] = b"WAYLONI\x01";
const HEADER: u64 = 8 + 32 + 4 + 8;
const TRAILER: u64 = 8 + 32;
const MAX_PATH: usize = 1024 * 1024;

/// A checked, on-disk window index for repeated exact cosine searches.
/// Open it with [`Predictor::open_index`]. The source audio can be offline.
pub struct SearchIndex<'a> {
    model: &'a Predictor,
    file: BufReader<File>,
    windows: u64,
    stride_samples: u64,
    end: u64,
}

struct Rows<'a> {
    write: &'a mut dyn FnMut(&[u8]) -> io::Result<()>,
    windows: u64,
    previous: PathBuf,
    row: Vec<u8>,
}

impl SearchSink for Rows<'_> {
    type Pending = (tempfile::SpooledTempFile, u64);

    fn pending() -> Self::Pending {
        // Keep short clips in memory. Long recordings spill to a temporary file.
        (tempfile::spooled_tempfile(32 * 1024), 0)
    }

    fn store(
        &mut self,
        source: &Path,
        window: &WindowEmbedding,
        pending: Option<&mut Self::Pending>,
    ) -> Result<()> {
        let row = &mut self.row;
        row.clear();
        if source.as_os_str() == self.previous.as_os_str() {
            row.extend_from_slice(&0u32.to_le_bytes());
        } else {
            let absolute = std::path::absolute(source)?;
            let name = absolute.to_str().context("index paths must be UTF-8")?;
            ensure!(name.len() <= MAX_PATH, "index path too long");
            row.extend_from_slice(&(name.len() as u32).to_le_bytes());
            row.extend_from_slice(name.as_bytes());
            self.previous = source.to_owned();
        }
        row.extend_from_slice(&window.start_time.to_le_bytes());
        row.extend_from_slice(&window.end_time.to_le_bytes());
        for x in &window.embedding {
            row.extend_from_slice(&x.to_le_bytes());
        }
        if let Some((file, count)) = pending {
            file.write_all(row)?;
            *count += 1;
        } else {
            (self.write)(row)?;
            self.windows += 1;
        }
        Ok(())
    }

    fn commit(&mut self, (mut file, count): Self::Pending) -> Result<()> {
        file.rewind()?;
        let mut bytes = [0; 8192];
        loop {
            let n = file.read(&mut bytes)?;
            if n == 0 {
                break;
            }
            (self.write)(&bytes[..n])?;
        }
        self.windows += count;
        Ok(())
    }
}

impl Predictor {
    // Hash named encoder tensors one at a time, omitting volatile parameter
    // IDs and the potentially much larger classification head.
    fn encoder_digest(&self) -> Result<[u8; 32]> {
        let mut hash = Sha256::new();
        serde_json::to_writer(&mut hash, &(self.model_id(), self.audio_config()))?;
        self.with_encoder(|encoder| {
            let mut tensors = encoder.collect(None, None, false);
            // Old AST Base graph indexes used the FP32 digest even in FP16.
            // Retire that ambiguous digest but keep ordinary FP16 indexes usable.
            if self.model_id() == crate::ModelId::AstBase
                && !tensors.iter().any(|t| t.dtype == burn_pack::DType::F16)
            {
                hash.update(b"ast-base-fp32-v2");
            }
            tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
            for tensor in tensors {
                serde_json::to_writer(&mut hash, &(&tensor.name, tensor.dtype, &tensor.shape[..]))?;
                hash.update(&tensor.into_bytes()?[..]);
            }
            Ok(hash.finalize().into())
        })
    }

    /// Stream every source window into a new index and return the window count.
    /// Each recording appears once, with its first path made absolute.
    /// Uses `batch` and `stride` from the options. `top_k` applies only at search time.
    pub fn index(
        &self,
        sources: impl IntoIterator<Item = impl AsRef<Path>>,
        output: impl AsRef<Path>,
        options: SearchOptions,
    ) -> Result<u64> {
        self.index_with_errors(sources, output, options, None)
    }

    /// Like [`Self::index`]. With a callback, report and omit unreadable
    /// recordings. Model and index write errors still abort the operation.
    pub fn index_with_errors(
        &self,
        sources: impl IntoIterator<Item = impl AsRef<Path>>,
        output: impl AsRef<Path>,
        options: SearchOptions,
        on_skip: Option<Skip<'_>>,
    ) -> Result<u64> {
        let stride = self.window_stride(options.windows())?;
        let output = output.as_ref();
        ensure!(!output.try_exists()?, "{} already exists", output.display());
        let mut file = crate::paths::stage_file(output)?;
        let windows;
        {
            let mut writer = BufWriter::new(&mut file);
            let mut hash = Sha256::new();
            let mut write = |bytes: &[u8]| {
                hash.update(bytes);
                writer.write_all(bytes)
            };
            let dim = self.model_id().embedding_dim();
            write(MAGIC)?;
            write(&self.encoder_digest()?)?;
            write(&u32::try_from(dim)?.to_le_bytes())?;
            write(&(stride as u64).to_le_bytes())?;
            let mut rows = Rows {
                write: &mut write,
                windows: 0,
                previous: PathBuf::new(),
                row: Vec::with_capacity(12 + 4 * dim),
            };
            self.visit_search_windows(sources, options, on_skip, &mut rows)?;
            windows = rows.windows;
            ensure!(windows > 0, "no windows to index");
            write(&windows.to_le_bytes())?;
            writer.write_all(&hash.finalize())?;
            writer.flush()?;
        }
        file.persist_noclobber(output)
            .with_context(|| format!("creating new index {}", output.display()))?;
        Ok(windows)
    }

    /// Verify the index checksum, frontend and encoder weights once on open.
    pub fn open_index(&self, path: impl AsRef<Path>) -> Result<SearchIndex<'_>> {
        let path = path.as_ref();
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let len = file.metadata()?.len();
        ensure!(len >= HEADER + TRAILER, "truncated search index");
        ensure!(
            &read(&mut file)? == MAGIC,
            "unknown search index format or version"
        );
        let fingerprint = read::<32>(&mut file)?;
        let dim = u32::from_le_bytes(read(&mut file)?) as usize;
        let stride_samples = u64::from_le_bytes(read(&mut file)?);
        ensure!(
            dim == self.model_id().embedding_dim() && fingerprint == self.encoder_digest()?,
            "search index requires the same encoder weights, audio settings and precision. Rebuild it with `waylon index`"
        );
        ensure!(
            (1..=self.audio_config().window_samples() as u64).contains(&stride_samples),
            "invalid index stride"
        );
        file.seek(SeekFrom::End(-(TRAILER as i64)))?;
        let windows = u64::from_le_bytes(read(&mut file)?);
        let digest = read::<32>(&mut file)?;
        let capacity = (len - HEADER - TRAILER) / (12 + 4 * dim as u64);
        ensure!(
            (1..=capacity).contains(&windows),
            "invalid index window count"
        );
        file.rewind()?;
        let mut hash = Sha256::new();
        io::copy(&mut (&mut file).take(len - 32), &mut hash)?;
        ensure!(
            digest == <[u8; 32]>::from(hash.finalize()),
            "search index checksum mismatch"
        );
        Ok(SearchIndex {
            model: self,
            file: BufReader::with_capacity(64 * 1024, file),
            windows,
            stride_samples,
            end: len - TRAILER,
        })
    }
}

fn read<const N: usize>(file: &mut impl Read) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    file.read_exact(&mut bytes)
        .context("truncated search index")?;
    Ok(bytes)
}

impl SearchIndex<'_> {
    /// Total windows, including zero vectors skipped during search.
    pub fn windows(&self) -> u64 {
        self.windows
    }

    /// Spacing between indexed windows, in samples at the model rate.
    pub fn stride_samples(&self) -> u64 {
        self.stride_samples
    }

    /// Embed the query and scan the stored windows in order. Leave `stride`
    /// unset because the source grid was chosen when building the index.
    pub fn search<'a>(
        &mut self,
        query: impl Into<SearchQuery<'a>>,
        options: SearchOptions,
    ) -> Result<Vec<SearchMatch>> {
        Ok(self
            .search_many([query], options)?
            .pop()
            .expect("one query"))
    }

    /// Rank independent queries in input order with one sequential index scan.
    /// Each query may combine positive and negative examples and set its own
    /// per-recording limit. Memory scales with the query directions and top hits.
    pub fn search_many<'a>(
        &mut self,
        queries: impl IntoIterator<Item = impl Into<SearchQuery<'a>>>,
        options: SearchOptions,
    ) -> Result<Vec<Vec<SearchMatch>>> {
        ensure!(
            options.stride.is_none(),
            "set the source stride when building the index"
        );
        let mut rankings = queries
            .into_iter()
            .map(|query| self.model.search_query(query, options))
            .collect::<Result<Vec<_>>>()?;
        ensure!(!rankings.is_empty(), "provide at least one query");
        self.file.seek(SeekFrom::Start(HEADER))?;
        let mut source = PathBuf::new();
        let dim = self.model.model_id().embedding_dim();
        let mut bytes = vec![0; dim * 4];
        let mut window = WindowEmbedding {
            start_time: 0.,
            end_time: 0.,
            embedding: vec![0.; dim],
            patch_embeddings: None,
        };
        for _ in 0..self.windows {
            let len = u32::from_le_bytes(read(&mut self.file)?) as usize;
            if len > 0 {
                ensure!(len <= MAX_PATH, "invalid index path length");
                let mut name = vec![0; len];
                self.file.read_exact(&mut name)?;
                // Older v1 indexes lack the original working directory.
                // Return their relative paths verbatim, even for offline audio.
                source = PathBuf::from(String::from_utf8(name)?);
            }
            ensure!(!source.as_os_str().is_empty(), "missing index path");
            window.start_time = f32::from_le_bytes(read(&mut self.file)?);
            window.end_time = f32::from_le_bytes(read(&mut self.file)?);
            ensure!(
                window.start_time >= 0.
                    && window.end_time > window.start_time
                    && window.end_time.is_finite(),
                "invalid index window"
            );
            self.file.read_exact(&mut bytes)?;
            for (dst, src) in window.embedding.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*src);
                ensure!(dst.is_finite(), "non-finite index embedding");
            }
            let norm = super::row_norm(&window.embedding);
            for ranking in &mut rankings {
                ranking.score(&source, &window, norm, None);
            }
        }
        ensure!(
            self.file.stream_position()? == self.end,
            "invalid search index length"
        );
        Ok(rankings.into_iter().map(|r| r.hits).collect())
    }
}

#[test]
fn rounded_tail_matches_direct_search_and_writes_a_positive_interval() -> Result<()> {
    let path = Path::new("long.wav");
    let tail = WindowEmbedding {
        start_time: 3600.,
        end_time: 3600.,
        embedding: vec![1.],
        patch_embeddings: None,
    };
    let mut ranking = super::Ranking {
        direction: vec![1.],
        limit: 1,
        per_recording: None,
        hits: Vec::new(),
    };
    ranking.push(path, tail.clone(), None)?;
    let hit = &ranking.hits[0];
    assert!(hit.start_time < hit.end_time);
    assert_eq!(hit.end_time, tail.end_time);

    let mut bytes = Vec::new();
    Rows {
        write: &mut |row| bytes.write_all(row),
        windows: 0,
        previous: PathBuf::new(),
        row: Vec::new(),
    }
    .push(path, tail, None)?;
    let mut row = bytes.as_slice();
    let len = u32::from_le_bytes(read(&mut row)?) as usize;
    row = &row[len..];
    assert_eq!(f32::from_le_bytes(read(&mut row)?), hit.start_time);
    assert_eq!(f32::from_le_bytes(read(&mut row)?), hit.end_time);
    Ok(())
}
