use super::{TrainOptions, TrainingInitialization, TrainingRequest, checkpoint::State};
use crate::{ModelId, ModelSpec, Result};
use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, fs, path::Path};

// A replay file borrows the live settings when written and owns them on read.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Config<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    architecture: Option<ModelId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<Cow<'a, Path>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pretrained: Option<ModelId>,
    data: Cow<'a, Path>,
    #[serde(
        default,
        serialize_with = "serde_yaml::with::singleton_map_recursive::serialize"
    )]
    training: Cow<'a, TrainOptions>,
    // Informational output in args.yaml. Recompute from the source and dataset.
    spec: Option<Cow<'a, ModelSpec>>,
}

impl State {
    pub(super) fn write_config(&self, file: &mut fs::File) -> Result<()> {
        let config = Config {
            architecture: (self.pretrained.is_none() && self.preset.is_none())
                .then_some(self.spec.architecture),
            model: self.pretrained.as_deref().map(Cow::Borrowed),
            pretrained: self.preset,
            data: Cow::Borrowed(&self.data),
            training: Cow::Borrowed(&self.options),
            spec: Some(Cow::Borrowed(&self.spec)),
        };
        serde_yaml::to_writer(file, &config)?;
        Ok(())
    }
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
        let load = || -> Result<Config<'static>> {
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
        request.options = config.training.into_owned();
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
