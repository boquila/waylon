//! Spatial pooling for wide prototype classifiers on Flex.

use burn::tensor::{DType, Device, Tensor};
use burn_flex::{Flex, FlexTensor};
use rayon::prelude::*;

// Each worker keeps 2 KiB of maxima hot while streaming contiguous spans
// from each location. Flex's generic middle-axis reduction gathers a single
// prototype at a time, with a stride of hundreds of KiB on a large head.
const TILE: usize = 512;

pub(super) fn spatial_max(scores: &Tensor<3>) -> Option<Tensor<3>> {
    let [batch, locations, columns] = scores.dims();
    if locations < 2
        || columns < TILE
        || locations * columns < 32 * 1024
        || scores.device() != Device::flex()
    {
        return None;
    }
    let raw = scores.clone().try_into_primitive::<Flex>().ok()?;
    let values = raw.as_slice::<f32>()?;
    let mut output = FlexTensor::empty([batch, 1, columns].into(), DType::F32);
    output
        .storage_mut::<f32>()
        .par_chunks_exact_mut(columns)
        .zip(values.par_chunks_exact(locations * columns))
        .for_each(|(out, sample)| {
            out.par_chunks_mut(TILE).enumerate().for_each(|(i, peaks)| {
                let start = i * TILE;
                let end = start + peaks.len();
                peaks.copy_from_slice(&sample[start..end]);
                for row in sample[columns..].chunks_exact(columns) {
                    for (peak, &x) in peaks.iter_mut().zip(&row[start..end]) {
                        // Flex keeps the first equal value and propagates the first NaN.
                        *peak = if x > *peak || (x.is_nan() && !peak.is_nan()) {
                            x
                        } else {
                            *peak
                        };
                    }
                }
            });
        });
    Some(Tensor::from_primitive::<Flex>(output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn matches_flex_bitwise_across_batches_ties_and_partial_tiles() {
        let (locations, columns) = (64, 2 * TILE + 17);
        let mut values: Vec<_> = (0..3 * locations * columns)
            .map(|i| ((i * 13) % 521) as f32 - 300.)
            .collect();
        for sample in values.chunks_exact_mut(locations * columns) {
            for row in sample.chunks_exact_mut(columns) {
                row[0] = 0.;
                row[1] = -0.;
            }
            sample[0] = -0.;
            sample[1] = 0.;
            sample[TILE] = f32::NEG_INFINITY;
            sample[columns + TILE] = f32::INFINITY;
            sample[columns - 1] = f32::from_bits(0x7fc0_0001);
            sample[2 * columns - 1] = f32::from_bits(0x7fc0_0002);
            sample[2 * columns - 2] = f32::NAN;
        }
        let scores = Tensor::<3>::from_data(
            TensorData::new(values, [3, locations, columns]),
            &Device::flex(),
        )
        .slice_dim(0, 1..3);
        let actual = spatial_max(&scores).unwrap();
        assert_eq!(actual.dims(), [2, 1, columns]);
        let reference = scores.max_dim(1).into_data().try_into_vec::<f32>().unwrap();
        let actual = actual.into_data().try_into_vec::<f32>().unwrap();
        for (a, b) in actual.iter().zip(reference) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn small_heads_use_native_reduction() {
        let scores = Tensor::zeros([1, 64, 12], &Device::flex());
        assert!(spatial_max(&scores).is_none());
    }

    #[cfg(feature = "training")]
    #[test]
    fn autodiff_keeps_native_reduction() {
        let scores = Tensor::zeros([1, 64, TILE], &Device::flex().autodiff());
        assert!(spatial_max(&scores).is_none());
    }
}
