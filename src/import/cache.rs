//! Explicit downloads share one checked, immutable Burnpack per preset.

use super::{WeightSource, import_weights};
use crate::{Model, ModelId, Result, artifact};
use anyhow::{Context, ensure};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn directory() -> Result<PathBuf> {
    let path = |name| {
        env::var_os(name)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    };
    if let Some(dir) = path("WAYLON_CACHE") {
        return Ok(dir);
    }
    let base = if cfg!(windows) {
        path("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        env::home_dir().map(|dir| dir.join("Library/Caches"))
    } else {
        path("XDG_CACHE_HOME").or_else(|| env::home_dir().map(|dir| dir.join(".cache")))
    };
    Ok(base
        .context("set WAYLON_CACHE to a writable cache directory")?
        .join("waylon"))
}

impl ModelId {
    /// Download the default pretrained weights once and return the native
    /// artifact path. Set `WAYLON_CACHE` to override the user's cache directory.
    /// The first call needs `uv` or `WAYLON_PYTHON`. Later calls work offline.
    pub fn pretrained_weights(self) -> Result<PathBuf> {
        self.pretrained_weights_in(directory()?)
    }

    /// Like [`Self::pretrained_weights`] with an explicit cache directory.
    pub fn pretrained_weights_in(self, cache: impl AsRef<Path>) -> Result<PathBuf> {
        let root = cache.as_ref().join("weights-v1");
        resolve(
            &root,
            &self.cache_key()?,
            &self.artifact_filename(),
            |file| {
                let weights =
                    import_weights(self, WeightSource::Pretrained, file, Default::default())?;
                Ok(weights.sha256)
            },
        )
    }

    fn cache_key(self) -> Result<String> {
        ensure!(
            self.has_pretrained_weights(),
            "no download for {self}. Run 'waylon models --pretrained' for downloads"
        );
        // A new release URL, digest or mapping must invalidate the old conversion.
        let mut hash = Sha256::new();
        for (_, code) in self.converter_files()? {
            hash.update(code);
        }
        let fingerprint = format!("{:x}", hash.finalize());
        Ok(format!("{self}-{}", &fingerprint[..16]))
    }
}

impl Model {
    /// Load a pretrained model on CPU, converting the checkpoint only on first use.
    ///
    /// ```no_run
    /// # fn main() -> waylon::Result<()> {
    /// use waylon::{Model, ModelId};
    /// let model = Model::pretrained(ModelId::MobileNetV1)?;
    /// let prediction = model.inference("recording.wav")?;
    /// # Ok(()) }
    /// ```
    pub fn pretrained(id: ModelId) -> Result<Self> {
        Self::new(id.pretrained_weights()?)
    }
}

fn resolve(
    root: &Path,
    key: &str,
    name: &str,
    build: impl FnOnce(&Path) -> Result<String>,
) -> Result<PathBuf> {
    const DIGEST: &str = "sha256";
    let entry = root.join(key);
    let path = entry.join(name);
    let cached = || -> Result<PathBuf> {
        let expected = fs::read_to_string(entry.join(DIGEST))?;
        ensure!(
            artifact::digest(&path)? == expected,
            "model checksum mismatch"
        );
        Ok(path.clone())
    };
    let check = || {
        cached().with_context(|| {
            format!(
                "invalid cached weights in {}. Move this directory aside to download again",
                entry.display()
            )
        })
    };
    // Reading a ready cache requires no write permission or network connection.
    if entry.try_exists()? {
        return check();
    }
    fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
    // Multiple CLI workers can request the same large model at once. Only
    // the first needs to convert it. An interrupted writer leaves no entry.
    let lock = fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join(format!("{key}.lock")))?;
    lock.lock()?;
    if entry.try_exists()? {
        return check();
    }
    let stage = tempfile::tempdir_in(root)?;
    let digest = build(&stage.path().join(name))?;
    fs::write(stage.path().join(DIGEST), digest)?;
    fs::rename(stage.path(), &entry)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Barrier,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn pretrained_api_loads_a_complete_cached_model() -> Result<()> {
        use crate::{Device, ModelSpec, ModelTask};
        let tmp = tempfile::tempdir()?;
        let id = ModelId::Fmn04;
        let spec = ModelSpec::new(id, ModelTask::Segment, vec!["one".into(), "two".into()]);
        // A tiny local label table exercises the real artifact path offline.
        let model = spec.init(&Device::flex())?.for_inference();
        let path = resolve(
            &tmp.path().join("weights-v1"),
            &id.cache_key()?,
            &id.artifact_filename(),
            |path| {
                artifact::save(&model, &spec, path, false)?;
                artifact::digest(path)
            },
        )?;
        assert_eq!(id.pretrained_weights_in(tmp.path())?, path);
        assert_eq!(ModelSpec::from_burnpack(&path)?, spec);
        assert_ne!(id.cache_key()?, ModelId::Fmn10.cache_key()?);
        Ok(())
    }

    #[test]
    fn concurrent_downloads_publish_once_and_verify_offline() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let loads = AtomicUsize::new(0);
        let barrier = Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    barrier.wait();
                    let file = resolve(root, "preset", "test.bpk", |path| {
                        loads.fetch_add(1, Ordering::SeqCst);
                        fs::write(path, b"complete")?;
                        artifact::digest(path)
                    })
                    .unwrap();
                    assert_eq!(fs::read(file).unwrap(), b"complete");
                });
            }
        });
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        let file = resolve(root, "preset", "test.bpk", |_| panic!("offline"))?;
        fs::write(&file, b"tampered")?;
        let error = resolve(root, "preset", "test.bpk", |_| panic!("offline")).unwrap_err();
        assert!(format!("{error:#}").contains("checksum"));
        assert_eq!(fs::read(file)?, b"tampered");
        Ok(())
    }

    #[test]
    fn failed_or_unsupported_downloads_never_publish() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        assert!(ModelId::TinyCnn.pretrained_weights_in(root).is_err());
        assert_eq!(fs::read_dir(root)?.count(), 0);
        let fail = resolve(root, "preset", "test.bpk", |path| {
            fs::write(path, b"incomplete")?;
            anyhow::bail!("conversion failed")
        });
        assert!(fail.is_err() && !root.join("preset").exists());
        Ok(())
    }
}
