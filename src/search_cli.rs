use crate::InferenceDevice;
use clap::Args;
use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
};
use waylon::{Result, SearchOptions, SearchQuery};

fn warn(path: &Path, error: &anyhow::Error) {
    eprintln!("warning: skipping {} ({error:#})", path.display());
}

#[derive(Debug, Args)]
struct EmbeddingArgs {
    #[command(flatten)]
    weights: crate::Weights,
    /// Source window spacing in seconds.
    #[arg(long)]
    stride: Option<f32>,
    /// Maximum windows per forward pass.
    #[arg(long, default_value = "1")]
    batch: NonZeroUsize,
    /// Warn and skip unreadable source recordings.
    #[arg(long)]
    skip_errors: bool,
    #[command(flatten)]
    compute: InferenceDevice,
}

impl EmbeddingArgs {
    fn load(
        self,
        sources: &[PathBuf],
        progress: bool,
        auto_threads: bool,
    ) -> Result<(waylon::Predictor, SearchOptions)> {
        if !self.skip_errors || !sources.iter().any(|path| path.exists()) {
            for path in sources {
                crate::require_input(path, "recording, folder or CSV/TSV table")?;
            }
        }
        let (model, _) =
            self.compute
                .load(self.weights.resolve(progress)?, None, true, auto_threads)?;
        let options = SearchOptions {
            batch: self.batch.get(),
            stride: self.stride,
            ..Default::default()
        };
        Ok((model, options))
    }
}

#[derive(Debug, Args)]
pub struct IndexArgs {
    #[command(flatten)]
    embed: EmbeddingArgs,
    /// Recordings, folders (recursive) or CSV/TSV tables to index.
    #[arg(long, required = true, num_args = 1..)]
    source: Vec<PathBuf>,
    /// New .wli file.
    #[arg(short, long)]
    output: PathBuf,
    #[arg(long)]
    json: bool,
}

impl IndexArgs {
    pub fn run(self, auto_threads: bool) -> Result<()> {
        let skip = self.embed.skip_errors;
        let (model, options) = self.embed.load(&self.source, !self.json, auto_threads)?;
        let windows = model.index_with_errors(
            self.source,
            &self.output,
            options,
            skip.then_some(&mut warn),
        )?;
        if self.json {
            let result = serde_json::json!({"output": self.output, "windows": windows});
            return crate::print_json_line(&result).map(drop);
        }
        crate::stdout(|out| {
            writeln!(
                out,
                "Indexed {windows} windows in {}",
                self.output.display()
            )
        })
        .map(drop)
    }
}

#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("collection").args(["source", "index"]).required(true)))]
pub struct SearchArgs {
    #[command(flatten)]
    embed: EmbeddingArgs,
    /// One or more clips to match. Each clip has equal weight.
    #[arg(long, required_unless_present = "queries", num_args = 1..)]
    query: Vec<PathBuf>,
    /// JSON array of independent queries for --index. Each has a "positive"
    /// path array and optional "negative" array. Returns one JSON array per query in order.
    #[arg(long, requires = "index", conflicts_with_all = ["query", "negative"])]
    queries: Option<PathBuf>,
    /// Example sounds to avoid. Subtract their mean direction from the query.
    #[arg(long, num_args = 1..)]
    negative: Vec<PathBuf>,
    /// Maximum hits from any one recording.
    #[arg(long)]
    per_recording: Option<NonZeroUsize>,
    /// Recordings, folders (recursive) or CSV/TSV tables to search.
    #[arg(long, num_args = 1..)]
    source: Vec<PathBuf>,
    /// Search an existing .wli file without reading the source recordings.
    #[arg(long, conflicts_with_all = ["stride", "skip_errors"])]
    index: Option<PathBuf>,
    /// Maximum matches across all recordings.
    #[arg(long, default_value = "5")]
    top_k: NonZeroUsize,
    /// Print a JSON array in descending similarity order.
    #[arg(long)]
    json: bool,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Examples {
    positive: Vec<PathBuf>,
    #[serde(default)]
    negative: Vec<PathBuf>,
}

impl Examples {
    fn query(self, cap: Option<NonZeroUsize>) -> Result<SearchQuery<'static>> {
        for path in self.positive.iter().chain(&self.negative) {
            crate::require_input(path, "query recording")?;
            anyhow::ensure!(
                path.is_file(),
                "expected a query recording, got {}",
                path.display()
            );
        }
        let mut clips = self.positive.into_iter();
        let first = clips
            .next()
            .ok_or_else(|| anyhow::anyhow!("expected a positive query clip"))?;
        let mut query = clips.fold(SearchQuery::new(first), SearchQuery::positive);
        query = self.negative.into_iter().fold(query, SearchQuery::negative);
        if let Some(cap) = cap {
            query = query.per_recording(cap.get());
        }
        Ok(query)
    }
}

impl SearchArgs {
    pub fn run(self, auto_threads: bool) -> Result<()> {
        let many = self.queries.is_some();
        let examples = if let Some(path) = self.queries {
            crate::require_input(&path, "query list")?;
            serde_json::from_reader::<_, Vec<Examples>>(std::fs::File::open(path)?)?
        } else {
            vec![Examples {
                positive: self.query,
                negative: self.negative,
            }]
        };
        let mut queries = examples
            .into_iter()
            .map(|e| e.query(self.per_recording))
            .collect::<Result<Vec<_>>>()?;
        anyhow::ensure!(!queries.is_empty(), "provide at least one query");
        if let Some(path) = &self.index {
            crate::require_input(path, "search index")?;
        }
        let skip = self.embed.skip_errors;
        let (model, mut options) = self.embed.load(&self.source, !self.json, auto_threads)?;
        options.top_k = self.top_k.get();
        if many {
            let mut index = model.open_index(self.index.expect("queries requires index"))?;
            return crate::print_json_line(&index.search_many(queries, options)?).map(drop);
        }
        let query = queries.pop().expect("one query");
        let matches = match self.index {
            Some(path) => model.open_index(path)?.search(query, options)?,
            None => {
                model.search_with_errors(query, self.source, options, skip.then_some(&mut warn))?
            }
        };
        if self.json {
            return crate::print_json_line(&matches).map(drop);
        }
        crate::stdout(|out| {
            writeln!(out, "cosine\tstart_s\tend_s\tfile")?;
            for hit in matches {
                writeln!(
                    out,
                    "{:.6}\t{}\t{}\t{}",
                    hit.similarity,
                    hit.start_time,
                    hit.end_time,
                    hit.source.display()
                )?;
            }
            Ok(())
        })
        .map(drop)
    }
}
