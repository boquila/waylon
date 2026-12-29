//! Output paths shared by the library and CLI. Callers decide whether to overwrite.

use anyhow::{Context, Result};
use std::fs;
use std::path::{Component, Path, PathBuf};
use tempfile::NamedTempFile;

pub(crate) fn create_parent(path: &Path) -> Result<&Path> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    Ok(dir)
}

/// Stage on the destination filesystem so the final rename is atomic.
pub(crate) fn stage_file(path: &Path) -> Result<NamedTempFile> {
    Ok(NamedTempFile::new_in(create_parent(path)?)?)
}

/// Resolve symlinks in existing parents before comparing prospective outputs.
pub(crate) fn resolve_output(path: &Path) -> Result<PathBuf> {
    let path = std::path::absolute(path)?;
    let parent = path
        .ancestors()
        .find(|p| p.exists())
        .context("missing output root")?;
    let mut resolved = parent.canonicalize()?;
    for part in path.strip_prefix(parent)?.components() {
        if part == Component::ParentDir {
            resolved.pop();
        } else {
            resolved.push(part);
        }
    }
    Ok(resolved)
}

/// Both paths are absolute. Windows drives may have no common ancestor.
pub(crate) fn relative_to(directory: &Path, file: &Path) -> Option<PathBuf> {
    let shared = directory
        .components()
        .zip(file.components())
        .take_while(|(a, b)| a == b)
        .count();
    if shared == 0 {
        return None;
    }
    let mut relative = PathBuf::new();
    for _ in directory.components().skip(shared) {
        relative.push("..");
    }
    relative.extend(file.components().skip(shared));
    if relative.as_os_str().is_empty() {
        relative.push(".");
    }
    Some(relative)
}
