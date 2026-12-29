//! [Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778).
//!
//! The [original model](https://github.com/YuanGongND/ast/blob/master/src/models/ast_models.py)
//! uses overlapping patches and two learned tokens. The [AudioSet checkpoint](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/blob/main/config.json)
//! sets every LayerNorm epsilon to 1e-12 and uses no dropout.
//! Return the [HF pooler output](https://github.com/huggingface/transformers/blob/main/src/transformers/models/audio_spectrogram_transformer/modeling_audio_spectrogram_transformer.py)
//! before the classifier's separate normalization.

use burn::{
    module::{Module, Param},
    nn::{
        Initializer, LayerNorm, LayerNormConfig, Linear,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{DType, Device, Tensor, activation::gelu, module::attention},
};

mod cpu;

/// Square patch size in spectrogram bins and frames.
pub const PATCH: usize = 16;
/// Step between adjacent patches along both axes.
pub const STRIDE: usize = 10;
/// Number of transformer blocks in both variants.
pub const DEPTH: usize = 12;
/// Layer normalization epsilon used by the converted checkpoint.
pub const LAYER_NORM_EPS: f64 = 1e-12;
const HEAD_DIM: usize = 64;
const INIT: Initializer = Initializer::Normal {
    mean: 0.,
    std: 0.02,
};

/// Number of complete patches along one spectrogram axis.
pub const fn patch_count(size: usize) -> usize {
    if size < PATCH {
        0
    } else {
        (size - PATCH) / STRIDE + 1
    }
}

/// [DeiT](https://github.com/facebookresearch/deit/blob/main/models.py) widths with 64 channels per attention head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Tiny,
    Base,
}

impl Variant {
    /// Width of each token and the pooled embedding.
    pub const fn channels(self) -> usize {
        match self {
            Self::Tiny => 192,
            Self::Base => 768,
        }
    }
}

pub(super) fn norm(width: usize, device: &Device) -> LayerNorm {
    LayerNormConfig::new(width)
        .with_epsilon(LAYER_NORM_EPS)
        .init(device)
}

#[derive(Module, Debug)]
struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    projection: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl Block {
    fn new(width: usize, device: &Device) -> Self {
        let linear = |input, output| Linear {
            weight: INIT.init([input, output], device),
            bias: Some(Initializer::Zeros.init([output], device)),
        };
        Self {
            norm1: norm(width, device),
            qkv: linear(width, 3 * width),
            projection: linear(width, width),
            norm2: norm(width, device),
            fc1: linear(width, 4 * width),
            fc2: linear(4 * width, width),
        }
    }

    fn forward(&self, x: Tensor<3>, queries: usize, prepared: bool, dtype: DType) -> Tensor<3> {
        let qkv = self.qkv.forward(self.norm1.forward(x.clone()).cast(dtype));
        let context = if prepared {
            cpu::tiled_attention(&qkv, queries)
        } else {
            None
        }
        .unwrap_or_else(|| native_attention(qkv, queries));
        let x = if queries < x.dims()[1] {
            x.slice_dim(1, ..queries)
        } else {
            x
        };
        let x = x + self.projection.forward(context).cast(DType::F32);
        let hidden = gelu(self.fc1.forward(self.norm2.forward(x.clone()).cast(dtype)));
        x + self.fc2.forward(hidden).cast(DType::F32)
    }
}

fn native_attention(qkv: Tensor<3>, queries: usize) -> Tensor<3> {
    let [batch, tokens, channels] = qkv.dims();
    let width = channels / 3;
    let heads = |i| {
        qkv.clone()
            .slice_dim(2, i * width..(i + 1) * width)
            .reshape([batch, tokens, width / HEAD_DIM, HEAD_DIM])
            .swap_dims(1, 2)
    };
    let query = if queries < tokens {
        heads(0).slice_dim(2, ..queries)
    } else {
        heads(0)
    };
    attention(
        query,
        heads(1),
        heads(2),
        None,
        None,
        None,
        Default::default(),
    )
    .swap_dims(1, 2)
    .reshape([batch, queries, width])
}

/// Transformer over unpadded frequency-major spectrogram patches.
#[derive(Module, Debug)]
pub struct Ast {
    patch: Conv2d,
    cls_token: Param<Tensor<3>>,
    distillation_token: Param<Tensor<3>>,
    position_embeddings: Param<Tensor<3>>,
    blocks: Vec<Block>,
    norm: LayerNorm,
    prepared: bool,
}

impl Ast {
    #[cfg(feature = "gpu")]
    fn gpu_base(&self, device: &Device) -> bool {
        self.patch.weight.dims()[0] == Variant::Base.channels()
            && crate::gpu::backend(device).is_some()
    }

    #[cfg(feature = "gpu")]
    pub(super) fn prepare_fp16(&mut self) -> crate::Result<()> {
        use super::mixed::half;
        anyhow::ensure!(self.prepared, "FP16 requires a prepared inference graph");
        half(&mut self.patch);
        for block in &mut self.blocks {
            for layer in [
                &mut block.qkv,
                &mut block.projection,
                &mut block.fc1,
                &mut block.fc2,
            ] {
                half(layer);
            }
        }
        Ok(())
    }

    /// Create an encoder for a fixed spectrogram grid. The 128 × 1024 preset
    /// gives 12 × 101 patches plus the class and distillation tokens.
    pub fn new(variant: Variant, bins: usize, frames: usize, device: &Device) -> Self {
        assert!(
            bins >= PATCH && frames >= PATCH,
            "AST needs at least one patch"
        );
        let tokens = 2 + patch_count(bins) * patch_count(frames);
        let width = variant.channels();
        let mut patch = Conv2dConfig::new([1, width], [PATCH; 2])
            .with_stride([STRIDE; 2])
            .with_initializer(INIT)
            .init(device);
        patch.bias = Some(Initializer::Zeros.init([width], device));
        Self {
            patch,
            cls_token: INIT.init([1, 1, width], device),
            distillation_token: INIT.init([1, 1, width], device),
            position_embeddings: INIT.init([1, tokens, width], device),
            blocks: (0..DEPTH).map(|_| Block::new(width, device)).collect(),
            norm: norm(width, device),
            prepared: false,
        }
    }

    #[cfg(feature = "training")]
    pub(super) fn freeze_first(&mut self, count: usize) {
        super::tuning::freeze(&mut self.patch);
        super::tuning::freeze(&mut self.cls_token);
        super::tuning::freeze(&mut self.distillation_token);
        super::tuning::freeze(&mut self.position_embeddings);
        super::tuning::freeze_first(&mut self.blocks, count);
    }

    // On GPU the one-channel 16×16 convolution is faster as a matrix
    // product. The two views preserve frequency-major patch and kernel order.
    #[cfg(any(feature = "gpu", test))]
    fn project_patches(&self, x: Tensor<4>) -> Tensor<3> {
        let [batch, _, bins, frames] = x.dims();
        let count = patch_count(bins) * patch_count(frames);
        let weight = self.patch.weight.val().flatten(1, 3).transpose();
        let patches = x
            .cast(weight.dtype())
            .unfold::<5, _>(2, PATCH, STRIDE)
            .unfold::<6, _>(3, PATCH, STRIDE)
            .reshape([batch, count, PATCH * PATCH]);
        burn::tensor::module::linear(patches, weight, self.patch.bias.as_ref().map(Param::val))
            .cast(DType::F32)
    }

    fn patches(&self, x: Tensor<4>) -> Tensor<3> {
        #[cfg(feature = "gpu")]
        if self.prepared && self.gpu_base(&x.device()) {
            return self.project_patches(x);
        }
        self.patch.forward(x).flatten(2, 3).transpose()
    }

    fn tokens(&self, x: Tensor<4>, pooled_only: bool) -> (Tensor<3>, usize, usize) {
        let prepared = self.prepared && !x.device().is_autodiff();
        let dtype = self.patch.weight.lazy_dtype();
        let [batch, _, bins, frames] = x.dims();
        let (rows, columns) = (patch_count(bins), patch_count(frames));
        let patches = self.patches(x);
        let width = patches.dims()[2];
        let size = [batch, 1, width];
        let mut tokens = Tensor::cat(
            vec![
                self.cls_token.val().expand(size),
                self.distillation_token.val().expand(size),
                patches,
            ],
            1,
        ) + self.position_embeddings.val();
        for (i, block) in self.blocks.iter().enumerate() {
            // Only the two special tokens reach the pooler. Their final
            // attention still reads keys and values from every patch.
            let queries = if prepared && pooled_only && i + 1 == self.blocks.len() {
                2
            } else {
                tokens.dims()[1]
            };
            tokens = block.forward(tokens, queries, prepared, dtype);
        }
        (self.norm.forward(tokens), rows, columns)
    }

    fn pool(tokens: Tensor<3>) -> Tensor<2> {
        tokens.slice_dim(1, 0..2).mean_dim(1).squeeze_dim(1)
    }

    pub(super) fn pooled(&self, x: Tensor<4>) -> Tensor<2> {
        Self::pool(self.tokens(x, true).0)
    }

    pub(super) fn spatial(&self, x: Tensor<4>) -> Tensor<4> {
        self.encode(x).0
    }

    /// Map `[batch, 1, frequency, time]` to normalized spatial tokens and the
    /// mean of the two special tokens, with shapes `[B, C, F, T]` and `[B, C]`.
    pub fn encode(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<2>) {
        let (tokens, rows, columns) = self.tokens(x, false);
        let [batch, _, width] = tokens.dims();
        let pooled = Self::pool(tokens.clone());
        let spatial = tokens
            .slice_dim(1, 2..)
            .transpose()
            .reshape([batch, width, rows, columns]);
        (spatial, pooled)
    }
}

impl super::fold::Fold for Ast {
    fn fold(&mut self) {
        self.prepared = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::fold::Fold;
    use burn::tensor::Distribution;

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_ast_mixed_precision_preserves_the_pooled_embedding() -> crate::Result<()> {
        let (device, _) = crate::try_wgpu_device()?;
        if !device.supports_dtype(DType::F16) {
            return Ok(());
        }
        let mut model = Ast::new(Variant::Base, 36, 56, &device);
        model.blocks.truncate(2);
        model.fold();
        let input = Tensor::random([1, 1, 36, 56], Distribution::Default, &device);
        let reference = model.pooled(input.clone());
        model.prepare_fp16()?;
        assert_eq!(model.blocks[0].qkv.weight.lazy_dtype(), DType::F16);
        let actual = model.pooled(input);
        assert_eq!(actual.dtype(), DType::F32);
        let mse = (reference - actual).square().mean().into_scalar::<f32>();
        assert!(mse < 1e-4, "{mse}");
        Ok(())
    }

    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_family = "wasm"))))]
    #[test]
    #[ignore = "requires Vulkan graph capture and FP16"]
    fn wgpu_ast_index_matches_effective_encoder_precision() -> crate::Result<()> {
        use crate::{Audio, ModelId, ModelSpec, ModelTask, Predictor, SearchOptions};
        use burn::module::Module;

        let (device, _) = crate::try_wgpu_device()?;
        if !device.supports_dtype(DType::F16) {
            return Ok(());
        }
        let mut spec = ModelSpec::new(ModelId::AstBase, ModelTask::Embeddings, vec![]);
        spec.audio.n_bins = 36;
        spec.audio.window_size = 0.32;
        spec.audio.stride = 0.32;
        let cpu = Device::flex();
        let mut net = spec.init(&cpu)?;
        let crate::models::Encoder::ast(encoder) = &mut net.encoder else {
            panic!("expected AST");
        };
        encoder.blocks.truncate(1);
        let full = Predictor::from_parts(spec.clone(), net.clone(), Default::default(), cpu)?;
        let graph = full.with_thresholds(full.options())?.with_gpu_graph(true)?;
        let eager =
            Predictor::from_parts(spec, net.to_device(&device), Default::default(), device)?
                .with_fp16()?;
        let dir = tempfile::tempdir()?;
        let clip = dir.path().join("clip.wav");
        let cfg = full.audio_config();
        Audio::new(vec![0.1; cfg.window_samples() * 3], cfg.sample_rate)?.write_wav(&clip)?;
        for (i, writer) in [&graph, &eager, &full].into_iter().enumerate() {
            let path = dir.path().join(format!("{i}.wli"));
            assert_eq!(writer.index([&clip], &path, SearchOptions::default())?, 3);
            assert_eq!(graph.open_index(&path).is_ok(), i != 2);
            assert_eq!(eager.open_index(&path).is_ok(), i != 2);
            assert_eq!(full.open_index(&path).is_ok(), i == 2);
        }
        assert!(graph.graph_replays() > 0);
        Ok(())
    }

    #[test]
    fn projected_windows_match_the_patch_convolution() {
        let device = Device::flex();
        let model = Ast::new(Variant::Tiny, 39, 57, &device);
        for (bins, frames) in [(16, 16), (39, 57), (64, 128)] {
            let x = Tensor::random([2, 1, bins, frames], Distribution::Default, &device);
            let projected = model.project_patches(x.clone());
            let expected = model.patch.forward(x).flatten(2, 3).transpose();
            assert!((projected - expected).abs().max().into_scalar::<f32>() < 1e-5);
        }
    }

    #[test]
    fn prepared_pooler_matches_the_full_grid() {
        let device = Device::flex();
        for (bins, frames) in [(64, 128), (66, 126)] {
            let mut model = Ast::new(Variant::Tiny, bins, frames, &device);
            model.blocks.truncate(2);
            let input = Tensor::random([2, 1, bins, frames], Distribution::Default, &device);
            let (grid, expected) = model.encode(input.clone());
            model.fold();
            let actual = model.pooled(input.clone());
            let (patches, full) = model.encode(input);
            for pool in [actual, full] {
                assert!((pool - expected.clone()).abs().max().into_scalar::<f32>() < 1e-4);
            }
            assert!((patches - grid).abs().max().into_scalar::<f32>() < 1e-4);
        }
    }

    #[test]
    fn two_special_tokens_precede_frequency_major_patches() {
        let device = Device::flex();
        let mut model = Ast::new(Variant::Tiny, 26, 36, &device);
        // Isolate token layout and pooling from attention.
        model.blocks.clear();
        let input = Tensor::random([2, 1, 26, 36], Distribution::Default, &device);
        let (grid, pooled) = model.encode(input.clone());
        assert_eq!(grid.dims(), [2, 192, 2, 3]);
        assert_eq!(pooled.dims(), [2, 192]);
        let normalize = |token, index| {
            let position = model
                .position_embeddings
                .val()
                .slice_dim(1, index..index + 1);
            model.norm.forward(token + position).squeeze_dim::<2>(1)
        };
        let cls = normalize(model.cls_token.val(), 0);
        let dist = normalize(model.distillation_token.val(), 1);
        assert!(
            (pooled - (cls + dist) * 0.5)
                .abs()
                .max()
                .into_scalar::<f32>()
                < 1e-5
        );

        // Row 1, column 0 follows both special tokens and all three patches of row 0.
        let at_patch = |x: Tensor<4>| x.slice_dim(2, 1..2).slice_dim(3, 0..1).reshape([2, 1, 192]);
        let expected = normalize(at_patch(model.patch.forward(input)), 5);
        let actual = at_patch(grid).squeeze_dim::<2>(1);
        assert!((actual - expected).abs().max().into_scalar::<f32>() < 1e-5);
    }

    #[cfg(feature = "training")]
    #[test]
    fn pooled_gradients_reach_patches_tokens_and_both_ends_of_the_stack() {
        use burn::optim::GradientsParams;

        fn check<const D: usize>(grads: &GradientsParams, param: &Param<Tensor<D>>) {
            let grad = grads.get::<D>(param.id).unwrap();
            let magnitude = grad.abs().sum().into_scalar::<f32>();
            assert!(magnitude.is_finite() && magnitude > 0.);
        }

        let device = Device::flex().autodiff();
        let mut model = Ast::new(Variant::Tiny, 16, 26, &device);
        let input = Tensor::random([2, 1, 16, 26], Distribution::Default, &device);
        let (_, pooled) = model.encode(input);
        let loss = pooled.slice_dim(1, 0..4).square().mean();
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        check(&grads, &model.patch.weight);
        check(&grads, &model.cls_token);
        check(&grads, &model.distillation_token);
        check(&grads, &model.position_embeddings);
        check(&grads, &model.blocks[0].qkv.weight);
        check(&grads, &model.blocks[DEPTH - 1].qkv.weight);
        model.freeze_first(DEPTH - 1);
        assert!(!model.patch.weight.val().is_require_grad());
        assert!(!model.position_embeddings.val().is_require_grad());
        assert!(!model.blocks[DEPTH - 2].qkv.weight.val().is_require_grad());
        assert!(model.blocks[DEPTH - 1].qkv.weight.val().is_require_grad());
    }

    #[test]
    #[ignore = "runs the full 1214-token base encoder"]
    fn full_base_spectrogram() {
        let device = Device::flex();
        let model = Ast::new(Variant::Base, 128, 1024, &device);
        assert_eq!(model.position_embeddings.dims(), [1, 1214, 768]);
        let (grid, pooled) = model.encode(Tensor::zeros([1, 1, 128, 1024], &device));
        assert_eq!(grid.dims(), [1, 768, 12, 101]);
        assert_eq!(pooled.dims(), [1, 768]);
        assert!(pooled.abs().max().into_scalar::<f32>().is_finite());
    }
}
