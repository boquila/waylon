//! Small folded 3×3 filters on contiguous Flex feature maps.

use burn::{
    nn::{PaddingConfig2d, conv::Conv2d},
    tensor::{DType, Tensor},
};
use burn_flex::{Flex, FlexTensor};
use rayon::prelude::*;

fn values(x: &FlexTensor) -> Option<&[f32]> {
    let (start, end) = x.layout().contiguous_offsets()?;
    (x.dtype() == DType::F32).then(|| &x.storage::<f32>()[start..end])
}

pub(super) fn forward(conv: &Conv2d, input: &Tensor<4>) -> Option<Tensor<4>> {
    let [batch, channels, h, w] = input.dims();
    let stride = conv.stride[0];
    if conv.groups != channels
        || conv.weight.dims() != [channels, 1, 3, 3]
        || conv.dilation != [1, 1]
        || !matches!(conv.stride, [1, 1] | [2, 2])
        || h == 0
        || w == 0
    {
        return None;
    }
    // A scratch plane avoids padding the whole batch for asymmetric stride 2.
    // On larger planes the native vectorized convolution amortizes its setup.
    let limit = if stride == 1 { 64 } else { 4096 };
    if h * w > limit {
        return None;
    }
    let (top, left) = match conv.padding {
        PaddingConfig2d::Same if stride == 2 => (h % 2, w % 2),
        PaddingConfig2d::Same | PaddingConfig2d::Explicit(1, 1, 1, 1) => (1, 1),
        _ => return None,
    };
    let input = input.clone().try_into_primitive::<Flex>().ok()?;
    let weights = conv.weight.val().try_into_primitive::<Flex>().ok()?;
    let bias = conv
        .bias
        .as_ref()?
        .val()
        .try_into_primitive::<Flex>()
        .ok()?;
    let (x, filters, biases) = (values(&input)?, values(&weights)?, values(&bias)?);
    let oh = h.div_ceil(stride);
    let ow = w.div_ceil(stride);
    let pitch = w + 2;
    let mut output = FlexTensor::empty([batch, channels, oh, ow].into(), DType::F32);
    output
        .storage_mut::<f32>()
        .par_chunks_exact_mut(oh * ow)
        .with_min_len((1024 / (oh * ow)).max(1))
        .enumerate()
        .for_each_init(
            || vec![0.; (h + 2) * pitch],
            |tile, (index, out)| {
                let channel = index % channels;
                let f = &filters[channel * 9..][..9];
                let plane = &x[index * h * w..][..h * w];
                let start = top * pitch + left;
                for (row, src) in plane.chunks_exact(w).enumerate() {
                    tile[start + row * pitch..][..w].copy_from_slice(src);
                }
                for (y, row) in out.chunks_exact_mut(ow).enumerate() {
                    let rows = &tile[y * stride * pitch..];
                    let a = &rows[..pitch];
                    let b = &rows[pitch..2 * pitch];
                    let c = &rows[2 * pitch..3 * pitch];
                    for (col, value) in row.iter_mut().enumerate() {
                        let i = col * stride;
                        *value = a[i] * f[0]
                            + a[i + 1] * f[1]
                            + a[i + 2] * f[2]
                            + b[i] * f[3]
                            + b[i + 1] * f[4]
                            + b[i + 2] * f[5]
                            + c[i] * f[6]
                            + c[i + 1] * f[7]
                            + c[i + 2] * f[8]
                            + biases[channel];
                    }
                }
            },
        );
    Some(Tensor::from_primitive::<Flex>(output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{
        module::Param,
        nn::conv::Conv2dConfig,
        tensor::{Device, Distribution},
    };

    #[test]
    fn small_planes_match_native_padding_and_batch_offsets() {
        let d = Device::flex();
        for [h, w] in [[1, 1], [2, 3], [5, 4], [7, 9], [8, 8]] {
            let x = Tensor::<4>::random([3, 4, h, w], Distribution::Default, &d).narrow(0, 1, 2);
            for s in [1, 2] {
                for padding in [PaddingConfig2d::Same, PaddingConfig2d::Explicit(1, 1, 1, 1)] {
                    let mut conv = Conv2dConfig::new([4, 4], [3, 3])
                        .with_groups(4)
                        .with_stride([s, s])
                        .with_padding(padding)
                        .init(&d);
                    conv.bias = Some(Param::from_data([0.75, -1.5, 0., 0.25], &d));
                    let expected = conv.forward(x.clone());
                    let actual = forward(&conv, &x).unwrap();
                    assert_eq!(actual.dims(), expected.dims());
                    assert!((actual - expected).abs().max().into_scalar::<f32>() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn strided_views_and_dilated_filters_use_native_convolution() {
        let d = Device::flex();
        let x = Tensor::ones([1, 4, 4, 6], &d);
        let mut conv = Conv2dConfig::new([4, 4], [3, 3])
            .with_groups(4)
            .with_padding(PaddingConfig2d::Same)
            .init(&d);
        assert!(forward(&conv, &x.clone().swap_dims(2, 3)).is_none());
        conv.dilation = [2, 2];
        assert!(forward(&conv, &x).is_none());
    }
}
