//! One launcher for the isolated weight converters and waveform exporter.

use crate::Result;
use anyhow::{Context, ensure};
use std::{ffi::OsString, path::Path, process::Command};

pub(crate) fn script(python: Option<&Path>, script: &Path) -> Result<Command> {
    let interpreter = python
        .map(OsString::from)
        .or_else(|| std::env::var_os("WAYLON_PYTHON"));
    let mut command = if let Some(python) = interpreter {
        let path = Path::new(&python);
        // Keep venv symlinks intact when resolving a path relative to the caller.
        let executable = if path.components().count() > 1 {
            std::path::absolute(path)?
        } else {
            path.to_path_buf()
        };
        Command::new(executable)
    } else {
        let mut uv = Command::new("uv");
        uv.args(["run", "--no-project", "--script"]);
        uv
    };
    command
        .arg(std::path::absolute(script)?)
        .env("PYTHONUTF8", "1")
        .current_dir(script.parent().context("missing script directory")?);
    Ok(command)
}

pub(crate) fn run(mut command: Command, operation: &str) -> Result<()> {
    let result = command.output().with_context(|| {
        format!("starting {operation} (install uv or set WAYLON_PYTHON to a Python executable)")
    })?;
    ensure!(
        result.status.success(),
        "{operation} failed ({}):\n{}{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(())
}
