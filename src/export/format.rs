use crate::Result;
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Which model outputs to keep after verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnnxProfile {
    /// Task predictions, dense tensors and intermediate representations.
    #[default]
    Portable,
    /// Only task scores, detection fields or a pooled vector.
    Compact,
    /// Only the pooled vector, with unused weights removed.
    Embeddings,
}

/// Precision of learned convolution and linear operators.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnnxPrecision {
    #[default]
    Fp32,
    Fp16,
}

/// Whether ONNX initializers reside in a separate data file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExternalDataPolicy {
    #[default]
    Never,
    Auto,
    Always,
}

/// The immutable data file used by an exported ONNX graph.
#[derive(Debug, Clone, Serialize)]
pub struct OnnxData {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Deserialize)]
struct Layout {
    outputs: Vec<String>,
    data_sha256: Option<String>,
}

/// Install verified data before replacing the graph. The name is derived
/// from the content so existing graphs keep their original tensors even
/// if a replacement fails. Identical exports can safely share a file.
pub(super) fn deploy(
    dir: &Path,
    parent: &Path,
    options: &super::OnnxExportOptions,
) -> Result<(Vec<String>, Option<OnnxData>)> {
    let Layout {
        outputs,
        data_sha256,
    } = serde_json::from_slice(&fs::read(dir.join("layout.json"))?)?;
    ensure!(!outputs.is_empty(), "export has no outputs");
    let Some(sha256) = data_sha256 else {
        ensure!(
            options.external_data != ExternalDataPolicy::Always,
            "missing external data"
        );
        return Ok((outputs, None));
    };
    ensure!(
        options.external_data != ExternalDataPolicy::Never
            && sha256.len() == 64
            && sha256.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid external data digest"
    );
    let name = format!("waylon-{sha256}.data");
    let path = parent.join(&name);
    let staged = tempfile::TempPath::try_from_path(dir.join(name))?;
    let bytes = fs::metadata(&staged)?.len();
    ensure!(
        crate::artifact::digest(&staged)? == sha256,
        "external tensor checksum mismatch"
    );
    if let Err(err) = staged.persist_noclobber(&path) {
        if err.error.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(err.into());
        }
        ensure!(
            fs::symlink_metadata(&path)?.is_file() && crate::artifact::digest(&path)? == sha256,
            "existing external data {} has different contents",
            path.display()
        );
    }
    Ok((
        outputs,
        Some(OnnxData {
            path,
            bytes,
            sha256,
        }),
    ))
}
