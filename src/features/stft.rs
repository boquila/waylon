//! Independent FFT tiles with a frequency-major destination.
//! Stateful transforms such as PCEN run only after the tiles are joined.

use super::Band;
use crate::Result;
use rayon::prelude::*;

// Training and multi-window inference already parallelize windows.
fn workers(jobs: usize) -> usize {
    if jobs > 1 && rayon::current_thread_index().is_none() {
        jobs.min(rayon::current_num_threads()).min(8)
    } else {
        1
    }
}

/// PCEN has one independent state per row. Keep its time axis intact.
pub(super) fn each_band(input: &mut [f32], frames: usize, run: impl Fn(&mut [f32]) + Sync) {
    let rows = input.len() / frames;
    let jobs = workers((input.len() / 16_384).min(rows));
    if jobs == 1 {
        input.chunks_exact_mut(frames).for_each(run);
    } else {
        input
            .par_chunks_mut(rows.div_ceil(jobs) * frames)
            .for_each(|group| group.chunks_exact_mut(frames).for_each(&run));
    }
}

impl Band {
    /// Write projected spectra. Each callback receives the exact sample
    /// span for its frames, including the overlap with its neighbors.
    pub(super) fn project(
        &self,
        samples: &[f32],
        frames: usize,
        result: &mut [f32],
        run: impl Fn(&[f32], usize, &mut [f32]) -> Result<()> + Sync,
    ) -> Result<()> {
        let n = self.window.len();
        let rows = self.filters.len();
        let extent = |count| (count - 1) * self.hop + n;
        let samples = &samples[..extent(frames)];

        // Padded tails can cover most of a long analysis window. Evaluate
        // their first complete frame once. Silence after normalization need
        // not be zero, so retain the actual projection.
        let last = samples[samples.len() - 1].to_bits();
        let end = samples
            .iter()
            .rposition(|x| x.to_bits() != last)
            .map_or(0, |i| i + 1);
        let active = (end.div_ceil(self.hop) + 1).min(frames);

        debug_assert_eq!(result.len(), rows * frames);
        // Keep small transforms serial and bound the tile buffer to 4 MiB.
        let tile_frames = 65_536usize.div_ceil(n).max(32);
        let jobs = if rows * active <= 1 << 20 {
            workers(active / tile_frames)
        } else {
            1
        };
        if jobs == 1 {
            run(
                &samples[..extent(active)],
                active,
                &mut result[..rows * active],
            )?;
            if active == frames {
                return Ok(());
            }
            // Expand compact rows in reverse so in-place copies never
            // overwrite a row that still needs to be moved.
            for row in (1..rows).rev() {
                result.copy_within(row * active..(row + 1) * active, row * frames);
            }
        } else {
            let width = active.div_ceil(jobs);
            let mut tiles = vec![0.; rows * active];
            tiles
                .par_chunks_mut(rows * width)
                .enumerate()
                .try_for_each(|(i, tile)| {
                    let start = i * width * self.hop;
                    let count = tile.len() / rows;
                    run(&samples[start..start + extent(count)], count, tile)
                })?;
            for (i, tile) in tiles.chunks(rows * width).enumerate() {
                let start = i * width;
                let count = tile.len() / rows;
                for (dest, source) in result
                    .chunks_exact_mut(frames)
                    .zip(tile.chunks_exact(count))
                {
                    dest[start..start + count].copy_from_slice(source);
                }
            }
        }
        if active < frames {
            for band in result.chunks_exact_mut(frames) {
                let value = band[active - 1];
                band[active..].fill(value);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::Transform;
    use crate::{AudioConfig, Frontend};

    #[test]
    fn projections_match_an_unsplit_transform_through_constant_tails() -> Result<()> {
        for cfg in [
            AudioConfig::mobilenet_v1(),
            AudioConfig::efficientnet_b3(),
            AudioConfig::efficientnet_v2_s(),
            AudioConfig::ast(),
            AudioConfig::frame_mel(),
            AudioConfig::efficient_mel(),
            AudioConfig::net2d(),
        ] {
            let frames = cfg.stft_frames();
            let count = (frames - 1) * cfg.hop_length + cfg.n_fft;
            let frontend = Frontend::new(cfg)?;
            let Transform::Single(fft) = &frontend.transform else {
                unreachable!()
            };
            let band = &frontend.primary;
            let run = |pcm: &[f32], width, out: &mut [f32]| {
                frontend.transform_frames(fft.as_ref(), pcm, width, out)
            };
            let mut pcm: Vec<_> = (0..count).map(|i| (i as f32 * 0.0587).sin()).collect();
            for end in [count, count * 2 / 3, 53, 0] {
                pcm[end..].fill(0.125);
                let mut expected = vec![0.; frames * band.filters.len()];
                run(&pcm, frames, &mut expected)?;
                let mut actual = vec![f32::NAN; expected.len()];
                band.project(&pcm, frames, &mut actual, run)?;
                for (a, b) in actual.iter().zip(expected) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
        Ok(())
    }
}
