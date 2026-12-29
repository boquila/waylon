use super::Frontend;
use crate::Result;
use anyhow::Context;
use burn::tensor::TensorData;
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
        if self.pending.is_empty() {
            return Ok(());
        }
        let cfg = self.frontend.config();
        let width = cfg.n_bins * cfg.frames();
        let count = width
            .checked_mul(self.pending.len())
            .context("feature batch too large")?;
        let start = self.output.len();
        self.output.try_reserve(count)?;
        self.output.resize(start + count, 0.);
        if self.pending.len() == 1 {
            return self
                .frontend
                .transform_window_into(self.pending.pop().unwrap(), &mut self.output[start..]);
        }
        self.output[start..]
            .par_chunks_exact_mut(width)
            .zip(self.pending.par_drain(..))
            .try_for_each(|(dst, pcm)| self.frontend.transform_window_into(pcm, dst))
    }

    pub fn take(&mut self) -> Result<TensorData> {
        self.flush()?;
        let cfg = self.frontend.config();
        let data = std::mem::take(&mut self.output);
        let frames = cfg.frames();
        let count = data.len() / (cfg.n_bins * frames);
        Ok(TensorData::new(data, [count, 1, cfg.n_bins, frames]))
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
        for &id in ModelId::value_variants() {
            let cfg = id.audio_config();
            let frontend = Frontend::new(cfg.clone())?;
            let mut batch = pool.install(|| FeatureBatch::new(&frontend, 5));
            let mut expected = Vec::new();
            for shift in 0..3 {
                let mut pcm = (0..cfg.window_samples())
                    .map(|i| ((i * (3 + shift) % 97) as f32 - 40.) / 64.)
                    .collect::<Vec<_>>();
                if shift == 1 {
                    pcm[cfg.window_samples() / 3..].fill(0.);
                }
                // A batch worker uses a serial FFT. Single-window inference
                // may distribute frames across threads.
                pool.install(|| batch.push(&pcm))?;
                expected.extend(frontend.extract(&pcm)?);
            }
            let actual = pool.install(|| batch.take())?;
            assert_eq!(actual.shape().as_slice(), [3, 1, cfg.n_bins, cfg.frames()]);
            let actual = actual.as_slice::<f32>().unwrap();
            assert_eq!(expected.len(), actual.len(), "{id}");
            for (a, b) in actual.iter().zip(expected) {
                assert_eq!(a.to_bits(), b.to_bits(), "{id}");
            }
            assert_eq!(batch.take()?.shape()[0], 0);
        }
        Ok(())
    }
}
