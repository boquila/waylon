//! Precompute exactly the part of a frozen encoder that cannot change
//! between epochs. A random crop, augmentation or trainable stage disqualifies
//! the run. The ordinary batch shuffler, optimizer and loss still apply.

use super::{
    AugmentConfig, Batch, Device, FrameLabels, Loader, ModelTask, Result, Storage, Targets,
    TensorData,
};
use crate::{
    models::AudioNet,
    predictor::values,
    training::{BackboneTuning, TrainingEvent},
};
use burn::module::Module;
use std::cmp::Reverse;

pub(super) struct Features {
    shape: [usize; 3],
    rows: Vec<Vec<f32>>,
    frames: Option<Vec<FrameLabels>>,
}

impl Features {
    pub(super) fn batch(&self, loader: &Loader<'_>, ids: &[usize]) -> Batch<TensorData> {
        let [c, h, w] = self.shape;
        let windows = ids.len() * loader.options.bag_size;
        let mut features = Vec::with_capacity(windows * c * h * w);
        for &id in ids {
            features.extend_from_slice(&self.rows[id]);
        }
        let targets = if let Some(frames) = &self.frames {
            Targets::Frames(ids.iter().map(|&id| frames[id].clone()).collect())
        } else {
            let classes = loader.spec.class_names.len();
            let mut values = vec![0.; ids.len() * classes];
            for (&id, row) in ids.iter().zip(values.chunks_exact_mut(classes)) {
                loader.mark_labels(id, row);
            }
            Targets::Labels(values)
        };
        Batch {
            input: TensorData::new(features, [windows, c, h, w]),
            encoded: true,
            targets,
        }
    }
}

impl Loader<'_> {
    /// The training cache has already replaced all PCM at this point.
    /// Only share the remaining cache space when the encoder is fixed.
    pub(in crate::training) fn validation_budget(&self) -> usize {
        let Some(features) = &self.cached else {
            return 0;
        };
        let used = features.rows.len()
            * self.options.bag_size
            * features.shape.iter().product::<usize>()
            * size_of::<f32>();
        self.options
            .cache_mb
            .saturating_mul(1024 * 1024)
            .saturating_sub(used)
    }

    pub(in crate::training) fn cache_frozen(
        &mut self,
        model: &AudioNet,
        device: &Device,
        notify: &mut dyn FnMut(TrainingEvent<'_>) -> Result<()>,
    ) -> Result<()> {
        let options = self.options;
        let limit = options.cache_mb.saturating_mul(1024 * 1024) / size_of::<f32>();
        let windows = self.len().saturating_mul(options.bag_size);
        let temporal = self.spec.task == ModelTask::Segment;
        let covered = self
            .spec
            .audio
            .window_samples()
            .saturating_mul(options.bag_size);
        if options.train_backbone != BackboneTuning::Frozen
            || !matches!(
                self.spec.task,
                ModelTask::Classify | ModelTask::Tag | ModelTask::Segment
            )
            || options.augment != AugmentConfig::disabled()
            || options.teacher.is_some()
            || windows.saturating_mul(self.spec.architecture.embedding_dim()) > limit
            || (!temporal && self.storage.iter().any(|s| s.len() > covered))
        {
            return Ok(());
        }
        // Prefer recordings that free the most PCM per cached row. A tiled
        // recording must stay available until its final window is encoded.
        let mut remaining = vec![0; self.storage.len()];
        for entry in &self.entries {
            remaining[entry.recording] += 1;
        }
        let resident: Vec<_> = self
            .storage
            .iter()
            .map(|storage| match storage {
                Storage::Memory(pcm) => pcm.len(),
                _ => 0,
            })
            .collect();
        let mut order: Vec<_> = (0..self.len()).collect();
        order.sort_by_key(|&i| {
            let recording = self.entries[i].recording;
            Reverse(resident[recording] / remaining[recording])
        });
        let mut rows = vec![Vec::new(); self.len()];
        let mut frames = temporal.then(|| vec![FrameLabels::default(); self.len()]);
        // The entire encoder is frozen. Use the same folded convolutions and
        // attention kernels as inference, keeping the checkpoint graph intact.
        let mut encoder = model.valid();
        encoder.prepare_for_inference();
        let mut shape = [0; 3];
        let mut seen = 0;
        for ids in order.chunks(options.batch_size) {
            let prepared = self.prepare(ids, 0)?.into_device(device);
            let output = encoder.frozen_features(prepared.input);
            let [_, c, h, w] = output.dims();
            let width = c * h * w;
            if seen == 0 {
                // Attention and prototype heads need the full spatial grid.
                // Fall back before replacing any PCM if it would not fit.
                if width.saturating_mul(windows) > limit {
                    return Ok(());
                }
                if temporal {
                    let mut held = resident.iter().sum::<usize>();
                    let mut pending = remaining.clone();
                    // A long recording may need space for its first cached
                    // rows alongside the original PCM. Check the peak first.
                    for &id in &order {
                        let source = self.entries[id].recording;
                        pending[source] -= 1;
                        if pending[source] == 0 {
                            held -= resident[source];
                        }
                        held += width;
                        if held > limit {
                            return Ok(());
                        }
                    }
                }
                shape = [c, h, w];
                notify(TrainingEvent::Cache { seen, windows })?;
            }
            let batch = values(output)?;
            if let Some(frames) = &mut frames {
                let Targets::Frames(rows) = prepared.targets else {
                    anyhow::bail!("missing segmentation labels");
                };
                for (&id, labels) in ids.iter().zip(rows) {
                    frames[id] = labels;
                }
            }
            for (&id, values) in ids.iter().zip(batch.chunks_exact(width * options.bag_size)) {
                let source = self.entries[id].recording;
                remaining[source] -= 1;
                if remaining[source] == 0 {
                    self.storage[source] = Storage::Source(0);
                }
                rows[id] = values.to_vec();
            }
            seen += ids.len() * options.bag_size;
            notify(TrainingEvent::Cache { seen, windows })?;
        }
        self.storage = Vec::new();
        self.cached = Some(Features {
            shape,
            rows,
            frames,
        });
        Ok(())
    }
}
