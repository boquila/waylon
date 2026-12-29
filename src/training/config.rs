use super::{TrainOptions, TrainingInitialization, TrainingRequest};
use crate::{ModelId, ModelSpec, Result};
use anyhow::{Context, bail};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    architecture: Option<ModelId>,
    model: Option<PathBuf>,
    pretrained: Option<ModelId>,
    data: PathBuf,
    #[serde(default)]
    training: TrainOptions,
    // Informational output in args.yaml. Recompute from the source and dataset.
    #[serde(rename = "spec")]
    _spec: Option<ModelSpec>,
}

impl TrainingRequest {
    /// Start a fresh run from YAML, JSON or a previous run's `args.yaml`.
    /// Paths are relative to the config file. Use [`Self::resume`] to retain
    /// the optimizer and progress. Swap `architecture` for `pretrained` to
    /// start from a downloadable preset or `model` for a local Burnpack.
    ///
    /// ```yaml
    /// architecture: resnet
    /// data: sounds
    /// training:
    ///   batch_size: 16
    ///   epochs: 30
    ///   augment:
    ///     speed: 0.1
    /// ```
    pub fn from_config(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let base = path.parent().context("missing config directory")?;
        // Reports use JSON-style enum tags, including {last: N} for tuning.
        let load = || -> Result<Config> {
            let value = serde_yaml::from_slice(&fs::read(path)?)?;
            Ok(serde_json::from_value(value)?)
        };
        let config =
            load().with_context(|| format!("reading training config {}", path.display()))?;
        let init = match (config.architecture, config.model, config.pretrained) {
            (Some(id), None, None) => TrainingInitialization::Scratch(id),
            (None, Some(model), None) => TrainingInitialization::Pretrained(base.join(model)),
            (None, None, Some(id)) => TrainingInitialization::Preset(id),
            _ => bail!("training config needs exactly one of architecture, model or pretrained"),
        };
        let mut request = Self::new(init, base.join(config.data));
        request.options = config.training;
        for path in [
            &mut request.options.teacher,
            &mut request.options.background,
        ]
        .into_iter()
        .flatten()
        {
            *path = base.join(&*path);
        }
        Ok(request)
    }
}
