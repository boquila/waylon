//! Knowledge distillation from a frozen Waylon model.
//!
//! Classification and tagging compare softened predictions in student label
//! order. Embedding pretraining compares pairwise cosine similarities, so a
//! small student can learn from a wider teacher without a learned projection.

mod synthetic;
pub(crate) use synthetic::observe;
pub use synthetic::{DistillOptions, Method, distill};

use crate::{
    AudioConfig, Device, ModelSpec, ModelTask, Result, artifact,
    models::{AudioNet, Output},
};
use anyhow::{Context, bail, ensure};
use burn::tensor::{
    Int, Tensor, TensorData,
    activation::{log_sigmoid, log_softmax},
};
use std::{collections::HashMap, path::Path};

/// Check compatibility using only the two manifests. Window stride affects
/// sampling between clips and can differ. The frontend for one clip must match.
pub fn validate(teacher: &ModelSpec, student: &ModelSpec, temperature: f32) -> Result<()> {
    class_order(teacher, student, temperature).map(drop)
}

fn frontend(mut cfg: AudioConfig) -> AudioConfig {
    cfg.stride = cfg.window_size;
    cfg.win_length = Some(cfg.win_length.unwrap_or(cfg.n_fft));
    cfg.f_max = Some(cfg.max_hz());
    cfg
}

fn class_order(teacher: &ModelSpec, student: &ModelSpec, temperature: f32) -> Result<Vec<i64>> {
    teacher.validate()?;
    student.validate()?;
    let scale = temperature * temperature;
    ensure!(
        temperature > 0. && scale.is_finite() && scale > 0.,
        "teacher temperature must be positive with a finite, nonzero square"
    );
    ensure!(
        !matches!(teacher.task, ModelTask::Detect | ModelTask::Segment)
            && !matches!(student.task, ModelTask::Detect | ModelTask::Segment),
        "distillation supports classification, tagging and embedding pretraining"
    );
    ensure!(
        frontend(teacher.audio.clone()) == frontend(student.audio.clone()),
        "teacher and student must use the same audio frontend and window size"
    );
    if student.task == ModelTask::Embeddings {
        return Ok(Vec::new());
    }
    ensure!(
        student.task == teacher.task,
        "teacher task '{}' differs from student task '{}'. Use pretraining to transfer embeddings",
        teacher.task,
        student.task
    );
    ensure!(
        student.task != ModelTask::Classify || student.class_names.len() >= 2,
        "classification distillation requires at least two student classes"
    );
    if student.class_names == teacher.class_names {
        return Ok(Vec::new());
    }
    let ids: HashMap<_, _> = teacher
        .class_names
        .iter()
        .enumerate()
        .map(|(i, name)| (name, i as i64))
        .collect();
    student
        .class_names
        .iter()
        .map(|name| {
            ids.get(name).copied().with_context(|| {
                format!("teacher lacks class {name:?}. Use pretraining for unrelated labels")
            })
        })
        .collect()
}

// Select columns once on the device. A small subset of a large prototype
// table should cost only as much as the subset on each subsequent forward.
fn select_classes(model: &mut AudioNet, order: Vec<i64>, device: &Device) {
    let n = order.len();
    let ids = Tensor::<1, Int>::from_data(TensorData::new(order, [n]), device);
    if let Some(head) = &mut model.multihead {
        head.select_classes(ids.clone());
    }
    if let Some(head) = &mut model.classifier {
        head.weight = head.weight.clone().map(|w| w.select(1, ids.clone()));
        head.bias = head
            .bias
            .take()
            .map(|b| b.map(|x| x.select(0, ids.clone())));
    }
    if let Some(head) = &mut model.prototypes {
        let [classes, count] = head.scale.dims();
        let channels = head.weight.dims()[0];
        head.weight = head.weight.clone().map(|w| {
            w.reshape([channels, classes, count])
                .select(1, ids.clone())
                .reshape([channels, n * count])
        });
        head.scale = head.scale.clone().map(|x| x.select(0, ids.clone()));
        head.bias = head.bias.clone().map(|x| x.select(0, ids));
    }
}

/// An inference-only teacher. Keep this outside the student's optimizer and
/// checkpoint. Use the same teacher artifact when resuming a training run.
pub struct Teacher {
    model: AudioNet,
    device: Device,
    task: ModelTask,
    input: [usize; 2],
    width: usize,
    temperature: f32,
}

impl Teacher {
    /// Load a Burnpack once, retaining only the outputs the student needs.
    pub fn load(
        path: &Path,
        student: &ModelSpec,
        device: &Device,
        temperature: f32,
    ) -> Result<Self> {
        let device = device.clone().without_autodiff();
        let (spec, mut model) = artifact::load(path, &device).context("loading teacher")?;
        let order = class_order(&spec, student, temperature)?;
        let width = if student.task == ModelTask::Embeddings {
            model.classifier_norm = None;
            model.classifier = None;
            model.multihead = None;
            model.prototypes = None;
            student.architecture.embedding_dim()
        } else {
            if !order.is_empty() {
                select_classes(&mut model, order, &device);
            }
            student.class_names.len()
        };
        Ok(Self {
            model,
            device,
            task: student.task,
            width,
            temperature,
            input: [student.audio.n_bins, student.audio.frames()],
        })
    }

    /// Return the unweighted distillation term. Pass the same augmented
    /// spectrograms as the student and its raw logits or pooled embeddings
    /// before the contrastive projector. Gradients flow only through `output`.
    pub fn loss(&self, input: Tensor<4>, output: Tensor<2>) -> Result<Tensor<1>> {
        let [batch, channels, bins, frames] = input.dims();
        ensure!(
            batch > 0 && channels == 1 && [bins, frames] == self.input,
            "teacher expects [batch, 1, {}, {}]",
            self.input[0],
            self.input[1]
        );
        ensure!(
            output.dims() == [batch, self.width],
            "expected student output [{batch}, {}]",
            self.width
        );
        ensure!(
            batch > 1 || self.task != ModelTask::Embeddings,
            "embedding distillation needs at least two views"
        );
        let input = input.without_autodiff();
        ensure!(
            input.device() == self.device && output.device().without_autodiff() == self.device,
            "the teacher and student tensors must share a device"
        );
        let target = match self.model.forward(input) {
            Output::Logits(x) | Output::Embeddings(x) => x,
            Output::Dense(_) | Output::Frames(_) => bail!("cannot distill dense outputs"),
        };
        // The target stays constant when joined to the student graph, without
        // a host round trip or any recorded teacher operations.
        let target = match output.gradient_checkpointing_strategy() {
            Some(strategy) => target
                .autodiff()
                .with_gradient_checkpointing_strategy(strategy),
            None => target,
        };
        Ok(match self.task {
            ModelTask::Embeddings => similarity_loss(output, target),
            ModelTask::Classify | ModelTask::Tag => prediction_loss(
                output,
                target,
                self.temperature,
                self.task == ModelTask::Tag,
            ),
            ModelTask::Detect | ModelTask::Segment => bail!("cannot distill dense outputs"),
        })
    }
}

// KL(teacher || student). Keep both sides in log space at saturated logits.
fn prediction_loss(student: Tensor<2>, teacher: Tensor<2>, t: f32, tags: bool) -> Tensor<1> {
    let student = student / t;
    let teacher = teacher / t;
    let divergence = if tags {
        let positive = log_sigmoid(teacher.clone());
        let negative = log_sigmoid(-teacher);
        let yes = positive.clone().exp() * (positive - log_sigmoid(student.clone()));
        let no = negative.clone().exp() * (negative - log_sigmoid(-student));
        (yes + no).mean()
    } else {
        let target = log_softmax(teacher, 1);
        (target.clone().exp() * (target - log_softmax(student, 1)))
            .sum_dim(1)
            .mean()
    };
    divergence * (t * t)
}

fn similarity_loss(student: Tensor<2>, teacher: Tensor<2>) -> Tensor<1> {
    fn similarities(x: Tensor<2>) -> Tensor<2> {
        let norm = x.clone().square().sum_dim(1).clamp_min(1e-12).sqrt();
        let x = x / norm;
        x.clone().matmul(x.transpose())
    }
    let n = student.dims()[0];
    let identity = Tensor::eye(n, &student.device());
    let off_diagonal = identity.ones_like() - identity;
    let delta = similarities(student) - similarities(teacher);
    (delta.square() * off_diagonal).sum() / (n * (n - 1)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelId;
    use burn::module::Param;

    fn spec(task: ModelTask, names: &[&str]) -> ModelSpec {
        ModelSpec::new(
            ModelId::TinyCnn,
            task,
            names.iter().map(|s| s.to_string()).collect(),
        )
    }

    #[test]
    fn checks_task_labels_and_effective_frontend() {
        let teacher = spec(ModelTask::Tag, &["a", "b", "c"]);
        let mut student = spec(ModelTask::Tag, &["c", "a"]);
        student.audio.stride = 0.5;
        student.audio.f_max = Some(8_000.);
        student.audio.win_length = Some(student.audio.n_fft);
        assert_eq!(class_order(&teacher, &student, 2.).unwrap(), [2, 0]);
        for t in [0., -1., f32::INFINITY, f32::NAN] {
            assert!(validate(&teacher, &student, t).is_err());
        }
        student.audio.f_min = 10.;
        assert!(validate(&teacher, &student, 2.).is_err());
        for other in [
            spec(ModelTask::Tag, &["A"]),
            spec(ModelTask::Detect, &["a"]),
            spec(ModelTask::Classify, &["a", "b"]),
        ] {
            assert!(validate(&teacher, &other, 2.).is_err());
        }
        validate(&teacher, &spec(ModelTask::Embeddings, &[]), 2.).unwrap();
    }

    #[test]
    fn temperature_scaled_kl_matches_analytic_values_and_derivatives() {
        let d = Device::flex().autodiff();
        let high = 2. * 3f32.ln();
        let expected = 4. * (0.75 * 1.5f32.ln() + 0.25 * 0.5f32.ln());
        for tags in [true, false] {
            let target = Tensor::from_data([[high, if tags { -high } else { 0. }]], &d);
            let output = Tensor::zeros([1, 2], &d).require_grad();
            let loss = prediction_loss(output.clone(), target, 2., tags);
            assert!((loss.clone().into_scalar::<f32>() - expected).abs() < 1e-6);
            let grad = output
                .grad(&loss.backward())
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let magnitude = if tags { 0.25 } else { 0.5 };
            assert!((grad[0] + magnitude).abs() < 1e-6 && (grad[1] - magnitude).abs() < 1e-6);

            let extreme = Tensor::from_data([[1000., -1000.]], &d);
            let loss = prediction_loss(extreme.clone(), -extreme, 1., tags);
            assert!(loss.into_scalar::<f32>().is_finite());
        }
    }

    #[test]
    fn similarity_matches_across_widths_and_handles_silence() {
        let d = Device::flex().autodiff();
        let target = Tensor::from_data([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]], &d);
        let good = Tensor::from_data([[2., 0.], [0., 3.], [0., 0.]], &d);
        assert!(similarity_loss(good, target.clone()).into_scalar::<f32>() < 1e-7);
        let x = Tensor::from_data([[1., 0.], [1., 1.], [0., 0.]], &d).require_grad();
        let loss = similarity_loss(x.clone(), target);
        assert!((loss.clone().into_scalar::<f32>() - 1. / 6.).abs() < 1e-6);
        let grad = x
            .grad(&loss.backward())
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(grad.iter().all(|v| v.is_finite()) && grad.iter().any(|&v| v != 0.));
    }

    #[test]
    fn remapping_keeps_each_class_prototypes_together() -> Result<()> {
        let d = Device::flex();
        let mut source = spec(ModelTask::Classify, &["a", "b", "c"]);
        source.architecture = ModelId::EfficientNetB0;
        source.prototypes = 2;
        let mut model = source.init(&d)?;
        let head = model.prototypes.as_mut().unwrap();
        let channels = source.architecture.embedding_dim();
        let columns = (0..channels * 6).map(|i| i as f32).collect::<Vec<_>>();
        head.weight = Param::from_data(TensorData::new(columns, [channels, 6]), &d);
        head.scale = Param::from_data([[1., 2.], [3., 4.], [5., 6.]], &d);
        head.bias = Param::from_data([7., 8., 9.], &d);
        select_classes(&mut model, vec![2, 0], &d);
        let head = model.prototypes.unwrap();
        assert_eq!(head.weight.dims(), [channels, 4]);
        let rows = head.weight.val().narrow(0, 0, 2).into_data();
        assert_eq!(
            rows.try_to_vec::<f32>().unwrap(),
            [4., 5., 0., 1., 10., 11., 6., 7.]
        );
        assert_eq!(
            head.scale.val().into_data().try_to_vec::<f32>().unwrap(),
            [5., 6., 1., 2.]
        );
        assert_eq!(
            head.bias.val().into_data().try_to_vec::<f32>().unwrap(),
            [9., 7.]
        );
        Ok(())
    }

    #[test]
    fn ast_embedding_teacher_preserves_the_pooler_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("ast.bpk");
        let d = Device::flex();
        let source = ModelSpec::new(ModelId::AstTiny, ModelTask::Tag, vec!["a".into()]);
        artifact::save(&source.init(&d)?, &source, &path, false)?;
        let student = ModelSpec::new(ModelId::AstTiny, ModelTask::Embeddings, vec![]);
        let teacher = Teacher::load(&path, &student, &d, 1.)?;
        // The classifier's LayerNorm would map this constant vector to zero.
        let pooled = Tensor::ones([1, source.architecture.embedding_dim()], &d);
        let Output::Embeddings(out) = teacher.model.forward_embedding(pooled.clone()) else {
            panic!("expected an embedding teacher");
        };
        assert_eq!(out.into_data(), pooled.into_data());
        Ok(())
    }

    #[test]
    fn frozen_teacher_remaps_labels_and_does_not_track_inputs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("teacher.bpk");
        let d = Device::flex();
        let source = spec(ModelTask::Tag, &["a", "b", "c"]);
        let mut net = source.init(&d)?;
        let head = net.classifier.as_mut().unwrap();
        head.weight = head.weight.clone().map(|w| w.zeros_like());
        head.bias = Some(Param::from_data([1., 8., -2.], &d));
        artifact::save(&net, &source, &path, false)?;
        let student = spec(ModelTask::Tag, &["c", "a"]);
        let teacher = Teacher::load(&path, &student, &d, 2.)?;
        let ad = d.autodiff();
        let x = Tensor::ones([1, 1, 64, 100], &ad).require_grad();
        let correct = Tensor::from_data([[-2., 1.]], &ad);
        assert!(teacher.loss(x.clone(), correct)?.into_scalar::<f32>().abs() < 1e-6);
        let y = Tensor::zeros([1, 2], &ad).require_grad();
        let grads = teacher.loss(x.clone(), y.clone())?.backward();
        assert!(x.grad(&grads).is_none());
        assert!(y.grad(&grads).is_some());
        Ok(())
    }
}
