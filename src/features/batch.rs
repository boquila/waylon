use super::Frontend;
use crate::Result;
use anyhow::Context;
use rayon::prelude::*;

/// Bound simultaneous FFT work independently of the model batch size.
/// The decoder hands off one validated window at a time. Store only its
/// padded transform input and write features in the original window order.
pub(crate) struct FeatureBatch<'a> {
    frontend: &'a Frontend,
    pending: Vec<Vec<f32>>,
    limit: usize,
    output: Vec<f32>,
}

impl<'a> FeatureBatch<'a> {
    pub fn new(frontend: &'a Frontend, batch: usize) -> Self {
        let cfg = frontend.config();
        let [left, right] = cfg.padding();
        let samples = left + cfg.window_samples() + right;
        let limit = if batch == 1 {
            1
        } else {
            let max_samples = 8 * 1024 * 1024 / size_of::<f32>();
            batch
                .min(rayon::current_num_threads())
                .min((max_samples / samples).max(1))
        };
        Self {
            frontend,
            pending: Vec::new(),
            limit,
            output: Vec::new(),
        }
    }

    pub fn push(&mut self, pcm: &[f32]) -> Result<()> {
        debug_assert_eq!(pcm.len(), self.frontend.config().window_samples());
        self.pending.push(self.frontend.pad(pcm));
        if self.pending.len() == self.limit {
            self.flush()?;
        }
        Ok(())
    }

    /// Stateful frontends compute windows in order before batching.
    pub fn push_features(&mut self, values: Vec<f32>) -> Result<()> {
        debug_assert!(self.pending.is_empty());
        if self.output.is_empty() {
            self.output = values;
        } else {
            self.output.try_reserve(values.len())?;
            self.output.extend(values);
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        match self.pending.len() {
            0 => return Ok(()),
            1 => {
                let values = self
                    .frontend
                    .transform_window(self.pending.pop().unwrap())?;
                return self.push_features(values);
            }
            _ => {}
        }
        let cfg = self.frontend.config();
        let width = cfg.n_bins * cfg.frames();
        let count = width
            .checked_mul(self.pending.len())
            .context("feature batch too large")?;
        let start = self.output.len();
        self.output.try_reserve(count)?;
        self.output.resize(start + count, 0.);
        self.output[start..]
            .par_chunks_exact_mut(width)
            .zip(self.pending.par_drain(..))
            .try_for_each(|(dst, pcm)| -> Result<()> {
                dst.copy_from_slice(&self.frontend.transform_window(pcm)?);
                Ok(())
            })
    }

    pub fn take(&mut self) -> Result<Vec<f32>> {
        self.flush()?;
        Ok(std::mem::take(&mut self.output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelId;
    use clap::ValueEnum;

    #[test]
    fn batch_matches_serial_for_all_feature_layouts_and_partial_groups() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        pool.install(|| {
            for &id in ModelId::value_variants() {
                let cfg = id.audio_config();
                let frontend = Frontend::new(cfg.clone())?;
                let mut batch = FeatureBatch::new(&frontend, 5);
                let mut expected = Vec::new();
                for shift in 0..3 {
                    let pcm = (0..cfg.window_samples())
                        .map(|i| ((i * (3 + shift) % 97) as f32 - 40.) / 64.)
                        .collect::<Vec<_>>();
                    batch.push(&pcm)?;
                    expected.extend(frontend.extract(&pcm)?);
                }
                assert!(expected == batch.take()?, "{id}");
                assert!(batch.take()?.is_empty());
            }
            Ok(())
        })
    }
}
