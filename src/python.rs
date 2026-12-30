//! Opt-in tools from a separate Waylon checkout. Never discover code in the working directory.

use crate::Result;
use anyhow::{Context, ensure};
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

pub(crate) fn script(python: Option<&Path>, tool: &str) -> Result<Command> {
    let tools = env::var_os("WAYLON_TOOLS")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .context("set WAYLON_TOOLS to the absolute path of tools/ in a matching Waylon checkout")?;
    let script = tools.join(tool);
    ensure!(
        script.is_file(),
        "missing {}. Check WAYLON_TOOLS and your Waylon checkout",
        script.display()
    );
    let interpreter = python
        .map(Path::to_owned)
        .or_else(|| env::var_os("WAYLON_PYTHON").map(PathBuf::from));
    let mut command = if let Some(path) = interpreter {
        // Keep venv symlinks intact when resolving a path relative to the caller.
        Command::new(if path.components().count() > 1 {
            std::path::absolute(&path)?
        } else {
            path
        })
    } else {
        let mut uv = Command::new("uv");
        uv.args(["run", "--no-project", "--script"]);
        uv
    };
    command
        .arg(script)
        .env("PYTHONUTF8", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1");
    Ok(command)
}

pub(crate) fn run(mut command: Command, dir: &Path, operation: &str) -> Result<()> {
    let result = command.current_dir(dir).output().with_context(|| {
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
