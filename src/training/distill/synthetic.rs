//! Dataset-free distillation with a spectrogram adaptation of
//! [DeepInversion](https://arxiv.org/abs/1912.08795), sections 3.2 and 3.3.

use super::Teacher;
use crate::{
    AudioConfig, Device, Frontend, ModelId, ModelSpec, ModelTask, Result, artifact,
    features::Compression,
    models::{AudioNet, Output},
};
use anyhow::{Context, ensure};
use burn::{
    module::Module,
    nn::BatchNorm,
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{
        Int, Tensor, TensorData,
        activation::{log_sigmoid, log_softmax},
    },
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{cell::RefCell, path::Path};

/// How to synthesize each batch of teacher inputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Method {
    /// Apply the teacher frontend to random waveforms.
    Noise,
    /// Optimize spectrograms for target classes and teacher feature statistics.
    Inversion,
    /// Also search for inputs where the student disagrees with the teacher.
    #[default]
    #[value(alias = "adaptive-inversion")]
    Adi,
}

/// One student update per batch of synthetic spectrograms.
#[derive(Clone, Copy, Debug, clap::Args)]
pub struct DistillOptions {
    #[arg(long, value_enum, default_value = "adi")]
    pub method: Method,
    /// Number of synthetic batches and student updates.
    #[arg(long, alias = "steps")]
    pub iterations: usize,
    /// Spectrogram optimization steps per batch for inversion and ADI.
    #[arg(long, default_value_t = Self::default().inversion_steps)]
    pub inversion_steps: usize,
    #[arg(long, default_value_t = Self::default().batch)]
    pub batch: usize,
    #[arg(long, default_value_t = Self::default().learning_rate)]
    pub learning_rate: f64,
    /// Temperature for softened teacher and student probabilities.
    #[arg(long, alias = "teacher-temperature", default_value_t = Self::default().temperature)]
    pub temperature: f32,
    #[arg(long, default_value_t = Self::default().seed)]
    pub seed: u64,
}

impl Default for DistillOptions {
    fn default() -> Self {
        Self {
            method: Method::Adi,
            iterations: 1,
            inversion_steps: 10,
            batch: 8,
            learning_rate: 0.001,
            temperature: 3.,
            seed: 42,
        }
    }
}

/// Train a fresh classifier or tagger without a dataset. The student inherits
/// the teacher's frontend and ordered class names. Save a new inference Burnpack.
pub fn distill(
    teacher: impl AsRef<Path>,
    student: ModelId,
    output: impl AsRef<Path>,
    options: DistillOptions,
    device: Device,
) -> Result<()> {
    let output = output.as_ref();
    ensure!(
        output.extension().is_some_and(|ext| ext == "bpk"),
        "output must end in .bpk"
    );
    ensure!(!output.try_exists()?, "{} already exists", output.display());
    ensure!(!device.is_autodiff(), "pass an inference device to distill");
    ensure!(
        options.batch >= 2,
        "distillation needs a batch of at least two"
    );
    ensure!(options.iterations > 0, "iterations must be positive");
    ensure!(
        options.method == Method::Noise || options.inversion_steps > 0,
        "inversion steps must be positive"
    );
    ensure!(
        options.learning_rate.is_finite() && options.learning_rate > 0.,
        "learning rate must be finite and positive"
    );
    let source = ModelSpec::from_burnpack(&teacher)?;
    ensure!(
        matches!(source.task, ModelTask::Classify | ModelTask::Tag),
        "distill requires a classification or tagging teacher"
    );
    let spec = ModelSpec {
        architecture: student,
        prototypes: 0,
        folded_batch_norm: false,
        best_f1_settings: None,
        ..source.clone()
    };
    let teacher = Teacher::load(teacher.as_ref(), &spec, &device, options.temperature)?;
    let frozen = (options.method != Method::Noise).then(|| teacher.model.clone().train().freeze());
    let frontend = Frontend::new(spec.audio.clone())?;
    let ad = device.clone().autodiff();
    ad.seed(options.seed);
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    let mut student = spec.init(&ad)?;
    let mut optimizer = AdamConfig::new().init();
    for step in 1..=options.iterations {
        let noise = synthesize(&frontend, options.batch, options.method, &mut rng, &device)?;
        let input = if let Some(frozen) = &frozen {
            // Materialize the student before freezing a snapshot. Its live
            // parameters and running statistics still train in the update below.
            let snapshot =
                (options.method == Method::Adi).then(|| student.valid().train().freeze());
            let labels = (0..options.batch)
                .map(|_| rng.random_range(0..spec.class_names.len()) as i64)
                .collect();
            let labels = Tensor::from_data(TensorData::new(labels, [options.batch, 1]), &ad);
            invert(
                noise,
                labels,
                frozen,
                snapshot.as_ref(),
                &source,
                options.inversion_steps,
            )?
        } else {
            noise.autodiff()
        };
        let loss = teacher.loss(input.clone(), logits(&student, input))?;
        let value = loss.clone().try_into_scalar::<f32>()?;
        ensure!(
            value.is_finite(),
            "non-finite distillation loss at step {step}"
        );
        let gradients = GradientsParams::from_grads(loss.backward(), &student);
        ensure!(!gradients.is_empty(), "student received no gradients");
        student = optimizer.step(options.learning_rate, student, gradients);
        eprintln!("{step}/{} KL {value:.5}", options.iterations);
    }
    artifact::save(&student.inference_snapshot(), &spec, output, false)
}

// Draw a range of levels so initialization respects the actual mel scale,
// compression and other transforms stored with the checkpoint.
fn synthesize(
    frontend: &Frontend,
    batch: usize,
    method: Method,
    rng: &mut ChaCha8Rng,
    device: &Device,
) -> Result<Tensor<4>> {
    let cfg = frontend.config();
    let shape = [batch, 1, cfg.n_bins, cfg.frames()];
    let mut rows = Vec::new();
    rows.try_reserve_exact(
        shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .context("batch too large")?,
    )?;
    let mut samples = vec![0.; cfg.window_samples()];
    for i in 0..batch {
        let gain = 10f32.powf(-3. * (i as f32 + rng.random::<f32>()) / batch as f32);
        let level = if method == Method::Noise { 1. } else { 0.15 };
        for sample in &mut samples {
            *sample = rng.random_range(-gain..gain) * level;
        }
        if method != Method::Noise {
            sweep(cfg, &mut samples, rng);
        }
        rows.extend(frontend.extract(&samples)?);
    }
    Ok(Tensor::from_data(TensorData::new(rows, shape), device))
}

// White noise alone activates similar bands in every example. Seed narrow-band
// energy at arbitrary times and frequencies in the teacher's passband.
fn sweep(cfg: &AudioConfig, samples: &mut [f32], rng: &mut ChaCha8Rng) {
    let center = rng.random::<f32>();
    let drift = rng.random_range(-0.15..0.15);
    let start = cfg.unit_to_hz(center - drift);
    let end = cfg.unit_to_hz(center + drift);
    let length = rng.random_range((samples.len() / 4).max(1)..=samples.len());
    let offset = rng.random_range(0..=samples.len() - length);
    let amplitude = rng.random_range(0.1..0.85);
    let rate = std::f32::consts::TAU / cfg.sample_rate as f32;
    let mut phase = 0.0_f32;
    for (j, sample) in samples[offset..offset + length].iter_mut().enumerate() {
        let t = j as f32 / length as f32;
        let envelope = (std::f32::consts::PI * t).sin().powi(2);
        *sample += amplitude * phase.sin() * envelope;
        phase = (phase + rate * (start + (end - start) * t)) % std::f32::consts::TAU;
    }
}

fn logits(model: &AudioNet, x: Tensor<4>) -> Tensor<2> {
    let Output::Logits(output) = model.forward(x) else {
        unreachable!()
    };
    output
}

fn invert(
    noise: Tensor<4>,
    mut labels: Tensor<2, Int>,
    teacher: &AudioNet,
    student: Option<&AudioNet>,
    spec: &ModelSpec,
    steps: usize,
) -> Result<Tensor<4>> {
    let tags = spec.task == ModelTask::Tag;
    // AST pads the normalized filterbank to a fixed grid. Never optimize
    // those extra columns as though they contained acoustic information.
    let frames = spec.audio.stft_frames();
    let width = noise.dims()[3];
    let (noise, tail) = if spec.audio.compression == Compression::Kaldi && frames < width {
        let tail = noise.clone().narrow(3, frames, width - frames).autodiff();
        (noise.narrow(3, 0, frames), Some(tail))
    } else {
        (noise, None)
    };
    // Optimize in [0, 1] even for frontends with widely different dB ranges.
    let low = noise.clone().min().reshape([1; 4]);
    let span = (noise.clone().max().reshape([1; 4]) - low.clone()).clamp_min(1e-6);
    let mut pattern = (noise - low.clone()) / span.clone();
    let low = low.autodiff();
    let span = span.autodiff();
    let restore = |x: Tensor<4>| {
        let x = x * span.clone() + low.clone();
        match &tail {
            Some(padding) => Tensor::cat(vec![x, padding.clone()], 3),
            None => x,
        }
    };
    let adam = AdamConfig::new().build();
    let mut state = None;
    for step in 0..steps {
        let x = pattern.clone().autodiff().require_grad();
        let features = restore(x.clone());
        let (p, penalty) = with_moments(!spec.folded_batch_norm, || {
            logits(teacher, features.clone())
        });
        if step == 0 && student.is_some() {
            // Preserve the cues already present in half the inputs. Uniform
            // targets for the rest continue to cover less frequent classes.
            let batch = p.dims()[0];
            let n = batch / 2;
            let predicted = p.clone().detach().argmax(1);
            labels = Tensor::cat(
                vec![labels.narrow(0, 0, n), predicted.narrow(0, n, batch - n)],
                0,
            );
        }
        let target = if tags {
            log_sigmoid(p.clone().gather(1, labels.clone()))
        } else {
            log_softmax(p.clone(), 1).gather(1, labels.clone())
        };
        let mut loss = -target.mean();
        if let Some(penalty) = penalty {
            loss = loss + penalty * 0.01;
        }
        for axis in [2, 3] {
            let n = x.dims()[axis] - 1;
            if n > 0 {
                let delta = x.clone().narrow(axis, 0, n) - x.clone().narrow(axis, 1, n);
                loss = loss + delta.square().mean() * 0.1;
            }
        }
        if let Some(student) = student {
            // Maximize disagreement only while synthesizing inputs (ADI eq. 8).
            loss = loss - disagreement(p, logits(student, features), tags) * 0.2;
        }
        let grad = x
            .grad_remove(&mut loss.backward())
            .context("no gradient for the synthetic spectrogram")?;
        (pattern, state) = adam.step(0.01, pattern, grad, state);
        pattern = pattern.clamp(0., 1.);
    }
    Ok(restore(pattern.autodiff()))
}

// Jensen-Shannon divergence over one categorical distribution or the mean
// over independent Bernoulli distributions for a tagging model.
fn disagreement(p: Tensor<2>, q: Tensor<2>, tags: bool) -> Tensor<1> {
    let js = |p: Tensor<2>, q: Tensor<2>| {
        let mean = ((p.clone().exp() + q.clone().exp()) * 0.5)
            .clamp_min(1e-30)
            .log();
        (p.clone().exp() * (p - mean.clone()) + q.clone().exp() * (q - mean)) * 0.5
    };
    if tags {
        let yes = js(log_sigmoid(p.clone()), log_sigmoid(q.clone()));
        (yes + js(log_sigmoid(-p), log_sigmoid(-q))).mean()
    } else {
        js(log_softmax(p, 1), log_softmax(q, 1)).sum_dim(1).mean()
    }
}

// Only the frozen teacher forward during inversion retains moment losses.
// Graph construction is synchronous even when GPU execution is deferred.
thread_local! {
    static MOMENTS: RefCell<Option<Vec<Tensor<1>>>> = const { RefCell::new(None) };
}

fn with_moments<T>(enabled: bool, forward: impl FnOnce() -> T) -> (T, Option<Tensor<1>>) {
    // A folded graph supplies affine constants, not observed training moments.
    if !enabled {
        return (forward(), None);
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            MOMENTS.take();
        }
    }
    let _reset = Reset;
    MOMENTS.set(Some(Vec::new()));
    let result = forward();
    let losses = MOMENTS.take().unwrap();
    // Layer-normalized transformers have no running moments to match.
    (
        result,
        (!losses.is_empty()).then(|| Tensor::cat(losses, 0).sum()),
    )
}

pub(crate) fn observe(norm: &BatchNorm, input: &Tensor<4>) {
    MOMENTS.with_borrow_mut(|slot| {
        let Some(losses) = slot else { return };
        let channels = input.clone().swap_dims(0, 1).flatten::<2>(1, 3);
        let mean = channels.clone().mean_dim(1);
        let variance = (channels - mean.clone()).square().mean_dim(1);
        let distance = |moment: Tensor<2>, reference: Tensor<1>| {
            let delta = moment.squeeze_dim::<1>(1) - reference.to_device(&input.device());
            (delta.square().sum() + 1e-12).sqrt()
        };
        losses.push(
            distance(mean, norm.running_mean.value())
                + distance(variance, norm.running_var.value()),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::BatchNormConfig;

    #[test]
    fn moment_loss_reaches_the_spectrogram_and_releases_the_graph() {
        let d = Device::flex().autodiff();
        let bn = BatchNormConfig::new(1).init(&d).freeze();
        let x = Tensor::from_data([[[[0.]]], [[[4.]]]], &d).require_grad();
        // Population mean 2 and variance 4 against the initial moments 0 and 1.
        let (_, skipped) = with_moments(false, || observe(&bn, &x));
        assert!(skipped.is_none());
        let (_, loss) = with_moments(true, || observe(&bn, &x));
        let loss = loss.unwrap();
        assert_eq!(loss.clone().into_scalar::<f32>(), 5.);
        let grad = x.grad(&loss.backward()).unwrap().into_data();
        assert_eq!(grad.as_slice::<f32>().unwrap(), [-1.5, 2.5]);
        assert!(MOMENTS.take().is_none());
    }

    #[test]
    fn a_teacher_without_batch_norm_has_no_moment_penalty() {
        let (logits, penalty) = with_moments(true, || Tensor::<2>::zeros([2, 3], &Device::flex()));
        assert_eq!(logits.dims(), [2, 3]);
        assert!(penalty.is_none());
    }

    #[test]
    fn disagreement_is_bounded_even_for_saturated_logits() {
        let d = Device::flex();
        let p = Tensor::from_data([[1000., -1000.]], &d);
        for tags in [true, false] {
            let same = disagreement(p.clone(), p.clone(), tags).into_scalar::<f32>();
            let opposite = disagreement(p.clone(), -p.clone(), tags).into_scalar::<f32>();
            assert!(same.abs() < 1e-6);
            assert!((opposite - std::f32::consts::LN_2).abs() < 1e-6);
        }
    }

    #[test]
    fn inversion_updates_inputs_and_keeps_frozen_predictions() -> Result<()> {
        let device = Device::flex();
        let ad = device.clone().autodiff();
        let mut spec = ModelSpec::new(
            ModelId::TinyCnn,
            ModelTask::Classify,
            vec!["a".into(), "b".into()],
        );
        spec.audio = AudioConfig::ast_tiny();
        let teacher = spec.init(&ad)?.freeze();
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let initial = synthesize(
            &Frontend::new(spec.audio.clone())?,
            2,
            Method::Inversion,
            &mut rng,
            &device,
        )?;
        let predict = || logits(&teacher, initial.clone().autodiff()).into_data();
        let before = predict();
        let labels = Tensor::from_data([[0], [1]], &ad);
        let input = invert(initial.clone(), labels, &teacher, None, &spec, 2)?.without_autodiff();
        let frames = spec.audio.stft_frames();
        let padding = |x: Tensor<4>| {
            x.narrow(3, frames, spec.audio.frames() - frames)
                .into_data()
        };
        assert_eq!(padding(input.clone()), padding(initial.clone()));
        let delta = (input - initial.clone()).abs().mean().into_scalar::<f32>();
        assert!(delta.is_finite() && delta > 0.);
        assert_eq!(before, predict());
        Ok(())
    }
}
