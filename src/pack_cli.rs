use anyhow::Context;
use clap::{ArgGroup, Args};
use std::path::PathBuf;
use waylon::{ImportOptions, ModelId, Result, WeightSource, import_weights, pack_weights_to};

#[derive(Debug, Args)]
#[command(
    group(ArgGroup::new("input").required(true).multiple(false)
        .args(["state", "source", "pretrained", "official"])),
    after_help = "Examples:
  waylon pack-weights --architecture mobilenet-v1 --pretrained
  waylon pack-weights --architecture efficientnet-b3 --pretrained --task embeddings
  waylon pack-weights --architecture efficientnet-dual --source audio-model.h5 --labels labels.txt
  waylon pack-weights --architecture tiny-cnn --state weights.safetensors"
)]
pub struct PackArgs {
    /// Architecture name from 'waylon models'.
    #[arg(long, hide_possible_values = true)]
    architecture: ModelId,
    /// Native SafeTensors state. No Python required.
    #[arg(long, conflicts_with = "import_options")]
    state: Option<PathBuf>,
    /// Original upstream checkpoint. Conversion uses uv or --python.
    #[arg(long)]
    source: Option<PathBuf>,
    /// Download verified weights. See 'waylon models --pretrained'.
    #[arg(long, conflicts_with = "labels")]
    pretrained: bool,
    /// Restrict downloads to checkpoints from the model authors.
    #[arg(long, conflicts_with = "labels", hide = true)]
    official: bool,
    /// Defaults to the state file with a .json extension.
    #[arg(long, requires = "state", conflicts_with_all = ["source", "official", "pretrained"])]
    metadata: Option<PathBuf>,
    #[command(flatten)]
    conversion: ImportOptions,
    /// Defaults to <architecture>.bpk. Never replaces existing weights.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Print the artifact path, size and digest as JSON.
    #[arg(long)]
    json: bool,
}

impl PackArgs {
    pub fn run(self) -> Result<()> {
        let id = self.architecture;
        let output = self.output.unwrap_or_else(|| id.artifact_filename().into());
        let result = if let Some(state) = self.state {
            let metadata = self
                .metadata
                .unwrap_or_else(|| state.with_extension("json"));
            pack_weights_to(id, state, metadata, output)?
        } else {
            let source = if self.pretrained {
                WeightSource::Pretrained
            } else if self.official {
                WeightSource::Official
            } else {
                WeightSource::File(self.source.context("missing --source")?)
            };
            eprintln!("Converting {id} weights…");
            import_weights(id, source, output, self.conversion)?
        };
        if self.json {
            crate::print_pretty_json(&result)?;
        } else {
            crate::stdout(|out| {
                writeln!(
                    out,
                    "Packed {} {id} tensors into {} ({} bytes, SHA-256 {})",
                    result.tensors,
                    result.output.display(),
                    result.bytes,
                    result.sha256
                )
            })?;
        }
        Ok(())
    }
}
