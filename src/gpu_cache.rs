//! Keep the checkout's kernel cache and startup policy in an installed CLI.
//! Library users configure Burn in their own application.

use cubecl::config::{CacheConfig, CubeClRuntimeConfig, RuntimeConfig};
use std::path::Path;

pub fn configure() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let Ok(dir) = std::env::current_dir() else {
            return;
        };
        // Leave explicit Burn and CubeCL settings to their normal loader.
        if has_config(&dir) {
            return;
        }
        let mut config = CubeClRuntimeConfig::default();
        config.compilation.cache = true;
        config.throughput.disable_probes = true;
        config.environment.name = "waylon".into();
        config.environment.path = std::env::var_os("WAYLON_CACHE")
            .filter(|s| !s.is_empty())
            .map_or(CacheConfig::Global, |s| {
                CacheConfig::Directory(Path::new(&s).join("kernels"))
            });
        CubeClRuntimeConfig::try_set(config.override_from_env());
    });
}

fn has_config(dir: &Path) -> bool {
    dir.ancestors().any(|parent| {
        CubeClRuntimeConfig::file_names()
            .iter()
            .chain(
                CubeClRuntimeConfig::section_file_names()
                    .iter()
                    .map(|(file, _)| file),
            )
            .any(|file| parent.join(file).is_file())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_runs_preserve_user_gpu_settings() -> waylon::Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        for name in ["Burn.toml", "cubecl.toml"] {
            std::fs::write(root.join(name), "")?;
            assert!(has_config(&root.join("runs").join("example")));
            std::fs::remove_file(root.join(name))?;
        }
        Ok(())
    }
}
