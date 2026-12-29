//! Frequency-coordinate U-Net for dense onset and bandwidth prediction.
//!
//! The three encoder reductions are reversed by bilinear upsampling with
//! additive skip connections. The bottleneck mixes context across time after
//! collapsing the frequency axis. Inputs have shape `[N, 1, 128, T]`.
//! [Paper](https://www.biorxiv.org/content/10.1101/2022.12.14.520490v2.full)
//! and [reference implementation](https://github.com/macaodha/batdetect2).

use burn::{
    module::{Module, Param},
    nn::{
        BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
        pool::MaxPool2dConfig,
    },
    tensor::{
        Device, Tensor, TensorData,
        activation::{relu, softmax},
        module::interpolate,
        ops::{CoordinateTransformMode, InterpolateMode, InterpolateOptions},
    },
};

use crate::{
    AudioConfig, Detection,
    postprocess::{Span, ranked_peaks},
};
use rayon::prelude::*;

fn conv(input: usize, output: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([input, output], [3, 3])
        .with_padding(PaddingConfig2d::Same)
        .init(device)
}

fn frequency_axis(bins: usize, device: &Device) -> Tensor<4> {
    let row = (0..bins)
        .map(|i| (2.0 * i as f64 / (bins - 1) as f64 - 1.0) as f32)
        .collect();
    Tensor::from_data(TensorData::new(row, [1, 1, bins, 1]), device)
}

/// Append an absolute frequency coordinate to every time column.
fn coordinates(x: Tensor<4>, axis: &Tensor<4>) -> Tensor<4> {
    let [batch, _, bins, frames] = x.dims();
    let freq = axis.clone().expand([batch, 1, bins, frames]);
    Tensor::cat(vec![x, freq], 1)
}

#[derive(Module, Debug)]
struct Down {
    conv: Conv2d,
    norm: BatchNorm,
}

impl Down {
    fn new(input: usize, output: usize, device: &Device) -> Self {
        Self {
            conv: conv(input + 1, output, device),
            norm: BatchNormConfig::new(output).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>, axis: &Tensor<4>) -> Tensor<4> {
        let x = self.conv.forward(coordinates(x, axis));
        let pooled = MaxPool2dConfig::new([2, 2]).init().forward(x);
        relu(self.norm.forward(pooled))
    }
}

#[derive(Module, Debug)]
struct Attention {
    key: Linear,
    query: Linear,
    value: Linear,
    project: Linear,
}

impl Attention {
    fn new(device: &Device) -> Self {
        let linear = || LinearConfig::new(256, 256).init(device);
        Self {
            key: linear(),
            query: linear(),
            value: linear(),
            project: linear(),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = x.squeeze_dim::<3>(2).transpose();
        let key = self.key.forward(x.clone());
        let query = self.query.forward(x.clone());
        let value = self.value.forward(x);
        // The reference divides by the full attention dimension. Column j
        // contains the weights over all keys for query j.
        let weights = softmax(key.matmul(query.transpose()) / 256.0, 1);
        let context = value.transpose().matmul(weights).transpose();
        self.project.forward(context).transpose().unsqueeze_dim(2)
    }
}

fn upsample(x: Tensor<4>, conv: &Conv2d, axis: &Tensor<4>) -> Tensor<4> {
    let [_, _, h, w] = x.dims();
    let doubled = interpolate(
        x,
        InterpolateOptions::new(InterpolateMode::Bilinear {
            coordinate_transform: CoordinateTransformMode::HalfPixel,
        })
        .with_output_size([h * 2, w * 2]),
    );
    relu(conv.forward(coordinates(doubled, axis)))
}

/// Three-level encoder-decoder with temporal self-attention and two dense heads.
///
/// The encoder normalizations after max pooling stay explicit. In exported
/// checkpoints the other normalizations are folded into convolution weights.
#[derive(Module, Debug)]
pub struct Net2d {
    // The encoder and decoder use the same fixed frequency grids. Keep
    // them on device across forwards and out of the learned weights.
    axes: [Tensor<4>; 3],
    down: Vec<Down>,
    context: Conv2d,
    vertical: Conv2d,
    attention: Attention,
    up: Vec<Conv2d>,
    refine: Conv2d,
    pub(crate) classifier: Conv2d,
    pub(crate) size: Conv2d,
}

impl Net2d {
    #[cfg(feature = "training")]
    pub(super) fn freeze_first(&mut self, count: usize) {
        let reductions = self.down.len();
        super::tuning::freeze_first(&mut self.down, count.min(reductions));
        if count > reductions {
            super::tuning::freeze(&mut self.context);
            super::tuning::freeze(&mut self.vertical);
            super::tuning::freeze(&mut self.attention);
            super::tuning::freeze_first(&mut self.up, count - reductions - 1);
        }
    }

    /// Create a network for the given number of foreground classes.
    pub fn new(classes: usize, device: &Device) -> Self {
        let mut classifier = Conv2dConfig::new([32, classes + 1], [1, 1]).init(device);
        // Onsets occupy only a few of the 64,000 positions. Start with a
        // total foreground prior of 1% at zero features for any class count.
        let mut bias = vec![0.0; classes + 1];
        bias[classes] = (99.0 * classes.max(1) as f32).ln();
        classifier.bias = Some(Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(bias, [classes + 1]),
            device,
        )));
        Self {
            axes: [128, 64, 32].map(|bins| frequency_axis(bins, device)),
            down: [(1, 32), (32, 64), (64, 128)]
                .into_iter()
                .map(|(i, o)| Down::new(i, o, device))
                .collect(),
            context: conv(128, 256, device),
            vertical: Conv2dConfig::new([256, 256], [16, 1]).init(device),
            attention: Attention::new(device),
            up: [(256, 64), (64, 32), (32, 32)]
                .into_iter()
                .map(|(i, o)| conv(i + 1, o, device))
                .collect(),
            refine: conv(32, 32, device),
            classifier,
            size: Conv2dConfig::new([32, 2], [1, 1]).init(device),
        }
    }

    /// Compute `[N, 32, 128, T]` features. Pad time to a multiple of eight
    /// before pooling and remove this padding immediately before the heads.
    pub fn spatial(&self, x: Tensor<4>) -> Tensor<4> {
        let [batch, _, bins, frames] = x.dims();
        let tail = frames.next_multiple_of(8) - frames;
        let x = if tail == 0 {
            x
        } else {
            x.pad((0, tail, 0, 0), 0.0)
        };
        let [hi, med, lo] = &self.axes;
        let fine = self.down[0].forward(x, hi);
        let mid = self.down[1].forward(fine.clone(), med);
        let coarse = relu(self.context.forward(self.down[2].forward(mid.clone(), lo)));
        let attention = self
            .attention
            .forward(relu(self.vertical.forward(coarse.clone())));
        let x = upsample(coarse + attention, &self.up[0], lo);
        let x = upsample(x + mid, &self.up[1], med);
        let x = upsample(x + fine, &self.up[2], hi);
        relu(self.refine.forward(x)).slice([0..batch, 0..32, 0..bins, 0..frames])
    }

    /// Foreground logits, background logit, duration and bandwidth in grid cells.
    pub fn head(&self, features: Tensor<4>) -> Tensor<4> {
        Tensor::cat(
            vec![
                self.classifier.forward(features.clone()),
                self.size.forward(features),
            ],
            1,
        )
    }

    /// Return the raw `[N, classes + 3, 128, T]` output.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.head(self.spatial(x))
    }
}

/// Total softmax probability and most probable class at one grid cell.
pub(crate) fn foreground(data: &[f32], classes: usize, plane: usize, cell: usize) -> (f32, usize) {
    let logit = |c: usize| data[c * plane + cell];
    let mut class = 0;
    for i in 1..classes {
        if logit(i) > logit(class) {
            class = i;
        }
    }
    let max = logit(class).max(logit(classes));
    let mass: f32 = (0..classes).map(|i| (logit(i) - max).exp()).sum();
    (mass / (mass + (logit(classes) - max).exp()), class)
}

fn foreground_map(
    data: &[f32],
    classes: usize,
    plane: usize,
    confidence: f32,
) -> Vec<(f32, usize)> {
    // P(foreground) <= classes * exp(best_foreground - background).
    // A cell strictly below threshold cannot suppress any eligible neighbor.
    // Leave a factor of two for rounding and use the exact calculation for
    // zero or subnormal thresholds and unusually large class reductions.
    let bound = confidence / (2.0 * classes as f32);
    let cutoff =
        (confidence <= 1.0 && bound >= f32::MIN_POSITIVE && classes <= 1 << 20).then(|| bound.ln());
    const TILE: usize = 256;
    let score = |(tile, out): (usize, &mut [(f32, usize)])| {
        let start = tile * TILE;
        let mut quiet = [false; TILE];
        if let Some(cutoff) = cutoff {
            // Read contiguous spans of each class plane, keeping the small
            // mask and corresponding background values hot across classes.
            let bg = &data[classes * plane + start..][..out.len()];
            for (skip, value) in quiet.iter_mut().zip(bg) {
                *skip = value.is_finite();
            }
            for channel in data[..classes * plane].chunks_exact(plane) {
                let values = &channel[start..][..out.len()];
                for i in 0..out.len() {
                    quiet[i] &= values[i] - bg[i] < cutoff;
                }
            }
        }
        for (i, dst) in out.iter_mut().enumerate() {
            if !quiet[i] {
                *dst = foreground(data, classes, plane, start + i);
            }
        }
    };
    let mut scores = vec![(0., 0); plane];
    if plane >= 8 * TILE && rayon::current_num_threads() > 1 {
        scores
            .par_chunks_mut(TILE)
            .with_min_len(4)
            .enumerate()
            .for_each(score);
    } else {
        scores.chunks_mut(TILE).enumerate().for_each(score);
    }
    scores
}

/// Decode one window. A peak represents the event's start and lowest frequency.
/// The confidence is the total probability assigned to foreground classes.
/// The caller clips detections to valid audio and merges overlapping windows.
pub fn decode(
    data: &[f32],
    names: &[String],
    config: &AudioConfig,
    confidence: f32,
) -> Vec<Detection> {
    decode_selected(data, names, config, confidence, None, None)
}

pub(crate) fn decode_selected(
    data: &[f32],
    names: &[String],
    config: &AudioConfig,
    confidence: f32,
    selected: Option<&[bool]>,
    span: Option<Span>,
) -> Vec<Detection> {
    let width = config.frames();
    let height = config.n_bins;
    let classes = names.len();
    let Some(plane) = width.checked_mul(height) else {
        return Vec::new();
    };
    if classes == 0 || (classes + 3).checked_mul(plane) != Some(data.len()) {
        return Vec::new();
    }
    let scores = foreground_map(data, classes, plane, confidence);
    decode_peaks(data, names, config, confidence, selected, &scores, span)
}

fn decode_peaks(
    data: &[f32],
    names: &[String],
    config: &AudioConfig,
    confidence: f32,
    selected: Option<&[bool]>,
    scores: &[(f32, usize)],
    span: Option<Span>,
) -> Vec<Detection> {
    let width = config.frames();
    let height = config.n_bins;
    let classes = names.len();
    let plane = scores.len();
    // Excluded classes still suppress neighbors. Only eligible peaks
    // compete for the 50 detection slots, in original grid order on ties.
    let mut peaks = Vec::new();
    for (cell, &(score, id)) in scores.iter().enumerate() {
        if score < confidence || !score.is_finite() || selected.is_some_and(|mask| !mask[id]) {
            continue;
        }
        let (row, col) = (cell / width, cell % width);
        let peak = (row.saturating_sub(4)..=(row + 4).min(height - 1)).all(|y| {
            (col.saturating_sub(4)..=(col + 4).min(width - 1))
                .all(|x| scores[y * width + x].0 <= score)
        });
        if peak {
            peaks.push(cell);
        }
    }
    let band = config.max_hz() - config.f_min;
    ranked_peaks(
        &mut peaks,
        |&a, &b| scores[b].0.total_cmp(&scores[a].0).then(a.cmp(&b)),
        names,
        50,
        span,
        |cell| {
            let (confidence, class_id) = scores[cell];
            let start_time = (cell % width) as f32 / width as f32 * config.window_size;
            let low_freq = (cell / width) as f32 / height as f32 * band + config.f_min;
            let duration =
                data[(classes + 1) * plane + cell].max(0.0) / (width as f32 / config.window_size);
            let bandwidth = data[(classes + 2) * plane + cell].max(0.0) / (height as f32 / band);
            Detection {
                class_id,
                class_name: String::new(),
                confidence,
                start_time,
                end_time: start_time + duration,
                low_freq,
                high_freq: low_freq + bandwidth,
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn optimized_decode_matches_all_cell_softmax_and_stable_peak_order() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        // Include a partial tile on both the serial and parallel paths.
        for (bins, classes) in [(3, 1), (17, 5), (21, 17)] {
            let cfg = AudioConfig {
                n_bins: bins,
                ..AudioConfig::net2d()
            };
            let plane = cfg.n_bins * cfg.frames();
            let names: Vec<_> = (0..classes).map(|id| id.to_string()).collect();
            let mask: Vec<_> = (0..classes).map(|id| classes == 1 || id % 2 == 1).collect();
            let mut data: Vec<f32> = (0..(classes + 3) * plane)
                .map(|_| rng.random_range(-12.0..4.0))
                .collect();
            for value in &mut data[classes * plane..(classes + 1) * plane] {
                *value = rng.random_range(-4.0..20.0);
            }
            // Test the stable top-50 cutoff on a saturated plateau. Keep the
            // other maps mostly random so the mask and score threshold matter.
            let ties = if classes == 1 { 73 } else { 3 };
            data[..ties].fill(f32::MAX);
            data[classes * plane..][..ties].fill(f32::MIN);
            data[classes * plane + 256..][..128].fill(f32::MAX);
            let reference: Vec<_> = (0..plane)
                .map(|cell| foreground(&data, classes, plane, cell))
                .collect();
            let mut thresholds = vec![0.0, f32::from_bits(1), 0.25, 1.0, reference[100].0];
            thresholds.extend((0..4).map(|_| rng.random_range(0.0..1.0)));
            for confidence in thresholds {
                let actual = foreground_map(&data, classes, plane, confidence);
                for (&a, &b) in actual.iter().zip(&reference) {
                    if b.0 >= confidence {
                        assert_eq!(a, b);
                    } else {
                        assert!(a.0 < confidence);
                    }
                }
                for selected in [None, Some(mask.as_slice())] {
                    let expected =
                        decode_peaks(&data, &names, &cfg, confidence, selected, &reference, None);
                    assert_eq!(
                        decode_selected(&data, &names, &cfg, confidence, selected, None),
                        expected,
                        "classes={classes}, threshold={confidence}, mask={selected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn peaks_sum_foreground_then_select_a_class_and_decode_an_onset() {
        let config = AudioConfig::net2d();
        let names = ["click".to_owned(), "chirp".to_owned()];
        let plane = config.frames() * config.n_bins;
        let mut data = vec![0.0; 5 * plane];
        data[..2 * plane].fill(-20.0);
        let peak = 64 * 500 + 250;
        // Foreground probability 4/5. Class 1 alone has probability 3/5.
        data[peak] = 0.0;
        data[plane + peak] = 3.0_f32.ln();
        data[3 * plane + peak] = 5.0;
        data[4 * plane + peak] = 16.0;
        // A lower peak of class 0, within four cells on both axes.
        data[peak + 4 * 500 + 4] = 3.0_f32.ln();
        let events = decode(&data, &names, &config, 0.7);
        assert_eq!(events.len(), 1);
        let event = &events[0];
        assert_eq!(event.class_name, "chirp");
        assert!((event.confidence - 0.8).abs() < 1e-6);
        assert_eq!(event.start_time, 0.25);
        assert!((event.end_time - 0.255).abs() < 1e-6);
        assert_eq!(event.low_freq, 65_000.0);
        assert_eq!(event.high_freq, 78_750.0);
        assert!(decode(&data, &names, &config, 0.81).is_empty());
        assert!(decode(&data[1..], &names, &config, 0.0).is_empty());
        // Excluding the winning class cannot promote the lower nearby peak.
        assert!(
            decode_selected(&data, &names, &config, 0.7, Some(&[true, false]), None).is_empty()
        );
        // More than 50 higher scores in class 0 must not hide the requested peak.
        data[..51].fill(5.0);
        assert_eq!(
            decode_selected(&data, &names, &config, 0.7, Some(&[false, true]), None),
            events
        );
    }

    #[test]
    fn zero_features_have_a_one_percent_total_foreground_prior() {
        let device = Device::flex();
        let model = Net2d::new(3, &device);
        let output = model.head(Tensor::zeros([1, 32, 1, 1], &device));
        let probabilities = softmax(output.slice([0..1, 0..4, 0..1, 0..1]), 1);
        let data = probabilities.into_data().try_to_vec::<f32>().unwrap();
        assert!((data[3] - 0.99).abs() < 1e-6);
    }

    #[cfg(feature = "training")]
    #[test]
    fn gradients_reach_temporal_attention_through_all_three_upsamplers() {
        let device = Device::flex().autodiff();
        let model = Net2d::new(2, &device);
        // Use a short odd-width input to exercise right padding and cropping.
        let values = (0..128 * 13).map(|i| (i % 113) as f32 / 113.0).collect();
        let input = Tensor::from_data(TensorData::new(values, [1, 1, 128, 13]), &device);
        let scores = model.forward(input);
        assert_eq!(scores.dims(), [1, 5, 128, 13]);
        let grads = scores.square().mean().backward();
        let dv = model.attention.value.weight.val().grad(&grads).unwrap();
        let data = dv.into_data().try_to_vec::<f32>().unwrap();
        assert!(data.iter().all(|v| v.is_finite()));
        assert!(data.iter().any(|v| v.abs() > 0.0));
    }
}
