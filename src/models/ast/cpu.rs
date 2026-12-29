//! Flex inference for AST's unmasked, fixed-width attention heads.

use super::HEAD_DIM;
use burn::tensor::{DType, Device, Tensor};
use burn_flex::{
    Flex, FlexTensor,
    ops::{activation::softmax, matmul::matmul},
};
use rayon::prelude::*;

// A Flex softmax task covers 64 rows. Tile queries, keeping all keys in
// each row, so one head needs only O(tokens) temporary scores per worker.
const ROWS: usize = 64;

pub(super) fn tiled_attention(qkv: &Tensor<3>, queries: usize) -> Option<Tensor<3>> {
    let [batch, tokens, channels] = qkv.dims();
    if tokens < ROWS || qkv.device() != Device::flex() || qkv.dtype() != DType::F32 {
        return None;
    }
    let raw = qkv.clone().try_into_primitive::<Flex>().ok()?;
    let width = channels / 3;
    let heads = width / HEAD_DIM;
    let raw = raw.reshape([batch * tokens, channels].into());
    let mut out = FlexTensor::empty([batch, heads, queries, HEAD_DIM].into(), DType::F32);
    out.storage_mut::<f32>()
        .par_chunks_exact_mut(queries * HEAD_DIM)
        .enumerate()
        .for_each(|(index, dst)| {
            let item = raw.narrow(0, index / heads * tokens, tokens);
            // GEMM can consume strided views. Only materialize Q to scale it
            // once before the dot products.
            let part = |i| item.narrow(1, i * width + index % heads * HEAD_DIM, HEAD_DIM);
            let mut query = part(0).narrow(0, 0, queries).to_contiguous();
            let key = part(1).transpose(0, 1);
            let value = part(2);
            let scale = (HEAD_DIM as f32).sqrt().recip();
            for x in query.storage_mut::<f32>() {
                *x *= scale;
            }
            for start in (0..queries).step_by(ROWS) {
                let rows = ROWS.min(queries - start);
                let scores = matmul(query.narrow(0, start, rows), key.clone());
                let context = matmul(softmax(scores, 1), value.clone());
                dst[start * HEAD_DIM..(start + rows) * HEAD_DIM]
                    .copy_from_slice(context.storage::<f32>());
            }
        });
    let out = out.transpose(1, 2).reshape([batch, queries, width].into());
    Some(Tensor::from_primitive::<Flex>(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    #[test]
    fn matches_native_across_batches_heads_and_partial_tiles() {
        let qkv = Tensor::random(
            [2, ROWS * 2 + 3, 3 * 3 * HEAD_DIM],
            Distribution::Normal(0., 1.),
            &Device::flex(),
        );
        let tokens = qkv.dims()[1];
        let expected = super::super::native_attention(qkv.clone(), tokens);
        for queries in [tokens, 2] {
            let actual = tiled_attention(&qkv, queries).unwrap();
            let diff = actual - expected.clone().slice_dim(1, ..queries);
            assert!(diff.abs().max().into_scalar::<f32>() < 1e-5);
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn autodiff_keeps_native_attention() {
        let qkv = Tensor::zeros([1, ROWS, 3 * HEAD_DIM], &Device::flex().autodiff());
        assert!(tiled_attention(&qkv, ROWS).is_none());
    }
}
