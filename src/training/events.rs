use super::{Epoch, ValidationSummary};
use crate::{ModelId, ModelTask};
use serde::Serialize;
use std::path::Path;

/// Live training telemetry for [`super::train_with`]. Events borrow the current
/// run and can be serialized directly. Timings are wall-clock seconds.
#[derive(Debug, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TrainingEvent<'a> {
    /// A choice made from the dataset or checkpoint settings.
    Notice { message: &'static str },
    /// Training initialized, before the first update of this invocation.
    Start {
        architecture: ModelId,
        task: ModelTask,
        /// Validation field to maximize, or `negative_loss`.
        selection_metric: &'static str,
        parameters: usize,
        windows: usize,
        batch_size: usize,
        completed: usize,
        epochs: usize,
        run_dir: &'a Path,
    },
    /// A fixed training set is being encoded for reuse across epochs.
    Cache { seen: usize, windows: usize },
    /// One optimizer update, potentially covering several microbatches.
    Step {
        epoch: usize,
        epochs: usize,
        optimizer_steps: usize,
        seen: usize,
        windows: usize,
        /// Running mean training loss in this epoch.
        loss: f64,
        elapsed_seconds: f64,
    },
    /// A completed epoch, after validation, reporting and any checkpoint writes.
    Epoch {
        #[serde(flatten)]
        stats: &'a Epoch,
        epochs: usize,
        best_epoch: usize,
        metrics: Option<&'a ValidationSummary>,
        /// Training throughput, excluding validation and checkpoint writes.
        windows_per_second: f64,
        elapsed_seconds: f64,
    },
    /// One forward and backward pass succeeded. No files were written.
    DryRun { loss: f64 },
    /// The last event of a successful run. A dry run ends with [`Self::DryRun`].
    Finish {
        run_dir: &'a Path,
        epochs: usize,
        best_epoch: usize,
        best_fitness: f64,
        best_model: Option<&'a Path>,
        early_stopped: bool,
        elapsed_seconds: f64,
    },
}
