//! High-level train, resume, validation and checkpoint export entry points.

pub use super::{
    BackboneTuning, PretrainObjective, RuntimeOverrides, SelectionMetric, TrainOptions,
    TrainingEvent, TrainingInitialization, TrainingRequest, ValidationSummary,
};
use super::{
    byol::Target,
    checkpoint::{self, Epoch, State},
    data::Loader,
    ema::{self, Ema},
    evaluate::{RETRIEVAL_GROUP, evaluate, evaluate_with_cache, single_validation_window},
    loss, report, transfer,
};
use crate::{
    Device, ModelId, ModelSpec, ModelTask, PredictOptions, Predictor, Result, artifact,
    dataset::{Dataset, recording_id},
    models::AudioNet,
    validation::ValidationOptions,
};
use anyhow::{Context, ensure};
use burn::{
    module::Module,
    optim::{GradientsAccumulator, GradientsParams, ModuleOptimizer},
    tensor::{Transaction, read_sync},
};
use std::{
    fs,
    path::{Component, Path, PathBuf},
    time::Instant,
};

struct Run {
    state: State,
    dataset: Dataset,
    model: AudioNet,
    ema: Option<Ema>,
    target: Option<Target>,
    optimizer: ModuleOptimizer,
    root: PathBuf,
    previous_reports: Option<PathBuf>,
}

fn new_run_path(parent: &Path, name: &str, dry_run: bool) -> Result<PathBuf> {
    ensure!(
        matches!(
            Path::new(name).components().collect::<Vec<_>>().as_slice(),
            [Component::Normal(_)]
        ),
        "run name must be a single directory name"
    );
    if dry_run {
        return Ok(parent.join(name));
    }
    fs::create_dir_all(parent)?;
    for index in 1.. {
        let path = parent.join(if index == 1 {
            name.into()
        } else {
            format!("{name}{index}")
        });
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
    unreachable!()
}

fn check_background(options: &TrainOptions, dataset: &Dataset) -> Result<()> {
    if let Some(path) = &options.background {
        ensure!(path.is_file(), "background must be an audio file");
        let background = recording_id(path)?;
        for recording in dataset.val.iter().chain(&dataset.test) {
            ensure!(
                recording_id(&recording.path)? != background,
                "background recording belongs to the validation or test split"
            );
        }
    }
    Ok(())
}

fn checkpoint_dataset(state: &State) -> Result<Dataset> {
    let dataset = Dataset::for_training(&state.data, state.options.pretrain)?;
    // Training targets index the saved head directly. Pretraining ignores labels.
    ensure!(
        state.spec.task == ModelTask::Embeddings || state.spec.class_names == dataset.class_names,
        "checkpoint class names or order differ from the training dataset"
    );
    if checkpoint::fingerprint(&dataset)? == state.dataset_fingerprint {
        return Ok(dataset);
    }
    // Older pretraining runs hashed nested folder names as class labels.
    // Accept that layout only if the original full fingerprint still matches.
    if state.options.pretrain
        && dataset.task == ModelTask::Embeddings
        && let Ok(previous) = Dataset::load(&state.data)
        && previous.task == ModelTask::Classify
        && checkpoint::fingerprint(&previous)? == state.dataset_fingerprint
    {
        return Ok(previous);
    }
    anyhow::bail!("training dataset has changed since this checkpoint")
}

fn restore(
    path: &Path,
    request: &TrainingRequest,
    device: &Device,
    notify: &mut dyn FnMut(TrainingEvent<'_>) -> Result<()>,
) -> Result<Run> {
    ensure!(
        request.options.audio.is_empty(),
        "resume uses the checkpoint's audio settings"
    );
    ensure!(request.data.is_none(), "resume uses the saved data path");
    let checkpoint::Restored {
        mut state,
        model,
        ema,
        target,
        optimizer,
    } = checkpoint::load(path, device)?;
    ensure!(
        !request.options.pretrain || state.spec.task == ModelTask::Embeddings,
        "pretrain --resume requires an embedding checkpoint"
    );
    let dataset = checkpoint_dataset(&state)?;
    check_background(&state.options, &dataset)?;
    for (name, file, expected) in [
        ("teacher", &state.options.teacher, &state.teacher_sha256),
        (
            "background recording",
            &state.options.background,
            &state.background_sha256,
        ),
    ] {
        ensure!(
            file.as_deref().map(checkpoint::digest).transpose()? == *expected,
            "the {name} has changed since this checkpoint"
        );
    }
    let last_epoch = state.history.len();
    if state.options.validation_enabled && request.resume_overrides.no_val {
        // The previous AP or accuracy cannot be compared to negative loss.
        // The first completed epoch establishes a new selection baseline.
        state.best_epoch = 0;
        state.last_gain_epoch = 0;
    } else if state.options.validation_enabled
        && state.spec.task == ModelTask::Embeddings
        && state.retrieval_group_size != Some(RETRIEVAL_GROUP)
    {
        notify(TrainingEvent::Notice {
            message: "Retrieval comparison groups changed. Starting a new validation baseline.",
        })?;
        state.best_epoch = 0;
        state.last_gain_epoch = 0;
        state.retrieval_group_size = Some(RETRIEVAL_GROUP);
    }
    request.resume_overrides.apply(&mut state.options);
    if let Some(total) = request.resume_epochs {
        ensure!(
            !state.options.cosine || total == state.options.epochs,
            "cannot change the total length of a saved cosine schedule"
        );
        state.options.epochs = total;
    }
    ensure!(
        state.options.validate_dataset(&dataset)? == state.spec.task,
        "checkpoint task differs from the training dataset"
    );
    ensure!(
        state.options.epochs > last_epoch,
        "already completed {last_epoch} epochs. Supply a larger --epochs total to extend a constant-rate run"
    );
    let checkpoint = fs::canonicalize(path)?;
    let parent = checkpoint.parent().context("missing checkpoint parent")?;
    ensure!(
        parent.file_name().is_some_and(|x| x == "checkpoints"),
        "resume expects <run>/checkpoints/<name>"
    );
    let original = parent.parent().context("missing run directory")?;
    let root = if request.resume_in_place && checkpoint.file_name().is_some_and(|x| x == "last") {
        original.to_owned()
    } else {
        // Continuing from a previous best must not discard later progress.
        new_run_path(&request.run_root, &request.name, request.dry_run)?
    };
    let mut run = Run {
        state,
        model,
        ema,
        target,
        optimizer,
        dataset,
        root,
        previous_reports: Some(original.to_owned()),
    };
    if !request.dry_run && run.state.best_epoch != 0 {
        restore_best(&mut run, &checkpoint, notify)?;
    }
    Ok(run)
}

fn restore_best(
    run: &mut Run,
    restored: &Path,
    notify: &mut dyn FnMut(TrainingEvent<'_>) -> Result<()>,
) -> Result<()> {
    let state = &mut run.state;
    let best = run.root.join("checkpoints/best");
    let historical = restored.with_file_name("best");
    // Saving commits last before best and its export. Finish that promotion
    // before another epoch can overwrite the only copy of the winning weights.
    if state.best_epoch == state.history.len() {
        checkpoint::retain_best(restored, &best, state)?;
    } else if historical.try_exists()? {
        checkpoint::retain_best(&historical, &best, state)?;
    } else {
        notify(TrainingEvent::Notice {
            message: "Previous best checkpoint missing. Using the restored epoch as the new baseline.",
        })?;
        state.best_epoch = state.history.len();
        state.last_gain_epoch = state.best_epoch;
        // Record the new baseline in last too, in case this resume is interrupted.
        checkpoint::save(
            &run.root.join("checkpoints/last"),
            true,
            state,
            &run.model,
            run.ema.as_ref(),
            run.target.as_ref(),
            &run.optimizer,
        )?;
    }
    if state.options.export_artifacts {
        let output = run.root.join("exports/best.bpk");
        if state.best_epoch == state.history.len() {
            let snapshot = ema::snapshot(&run.model, run.ema.as_ref());
            artifact::save(&snapshot, &state.export_spec(), &output, true)?;
        } else {
            export_weights(&best, &output, true)?;
        }
    }
    Ok(())
}

fn initialize(
    request: &TrainingRequest,
    device: &Device,
    benchmark: bool,
    notify: &mut dyn FnMut(TrainingEvent<'_>) -> Result<()>,
) -> Result<Run> {
    if let TrainingInitialization::Resume(path) = &request.initialization {
        return restore(path, request, device, notify);
    }
    let input = request.data.as_ref().context("missing --data")?;
    // The supplied name may identify a held-out table even through a symlink.
    let dataset = Dataset::for_training(input, request.options.pretrain)?;
    let data = fs::canonicalize(input).context("locating dataset")?;
    let mut options = request.options.clone();
    if let Some(bg) = &mut options.background {
        *bg = fs::canonicalize(&*bg).context("locating noise recording")?;
    }
    check_background(&options, &dataset)?;
    let teacher = if let Some(path) = &mut options.teacher {
        *path = fs::canonicalize(&*path).context("locating teacher Burnpack")?;
        Some(ModelSpec::from_burnpack(path)?)
    } else {
        None
    };
    let task = options.validate_dataset(&dataset)?;
    if options.validation_enabled && dataset.val.is_empty() {
        ensure!(
            options.select == SelectionMetric::Auto,
            "a custom selection metric requires a validation split"
        );
        notify(TrainingEvent::Notice {
            message: "No validation split. Selecting checkpoints by training loss.",
        })?;
        options.validation_enabled = false;
    }
    let names = if task == ModelTask::Embeddings {
        Vec::new()
    } else {
        dataset.class_names.clone()
    };
    if task == ModelTask::Classify {
        ensure!(
            names.len() >= 2,
            "classification requires at least two classes. Use tag for a single sound vs background"
        );
    }
    let mut pretrained = None;
    let mut preset = None;
    let (mut spec, source) = match &request.initialization {
        TrainingInitialization::Scratch(id) => {
            ensure!(
                options.train_backbone == BackboneTuning::All,
                "freezing a backbone requires pretrained weights"
            );
            let mut spec = ModelSpec::new(*id, task, names);
            let preferred = dataset
                .audio
                .as_ref()
                .or_else(|| teacher.as_ref().map(|t| &t.audio));
            spec.audio = id.training_audio(preferred);
            if dataset.audio.as_ref().is_some_and(|cfg| cfg != &spec.audio) {
                notify(TrainingEvent::Notice {
                    message: "Using the architecture's required audio preset in place of the dataset settings.",
                })?;
            }
            (spec, None)
        }
        TrainingInitialization::Pretrained(_) | TrainingInitialization::Preset(_) => {
            if let TrainingInitialization::Preset(id) = request.initialization {
                preset = Some(id);
                notify(TrainingEvent::Notice {
                    message: "Loading pretrained weights (downloaded on first use)…",
                })?;
            }
            let path = request.initialization.pretrained_path()?;
            let (old, net) = artifact::load(&path, device)?;
            if let Some(id) = preset {
                ensure!(old.architecture == id, "cached weights do not match {id}");
            } else {
                pretrained = Some(fs::canonicalize(path)?);
            }
            if dataset.audio.as_ref().is_some_and(|cfg| cfg != &old.audio) {
                notify(TrainingEvent::Notice {
                    message: "Using the pretrained model's audio configuration in place of the dataset settings.",
                })?;
            }
            let mut spec = ModelSpec::new(old.architecture, task, names);
            spec.audio = old.audio.clone();
            spec.folded_batch_norm = old.folded_batch_norm;
            // Same-task transfers retain the head. transfer() remaps the
            // prototype groups for shared labels, including reordered tables.
            if spec.task == old.task {
                spec.prototypes = old.prototypes;
            }
            (spec, Some((old, net)))
        }
        TrainingInitialization::Resume(_) => unreachable!(),
    };
    spec.audio = options.audio.resolve(&spec.audio, source.is_some())?;
    if options.validation_enabled
        && task == ModelTask::Embeddings
        && !request.dry_run
        && !benchmark
        && single_validation_window(&dataset, &spec.audio)?
    {
        notify(TrainingEvent::Notice {
            message: "Only one validation window. Embedding retrieval needs at least two. Selecting checkpoints by training loss.",
        })?;
        options.validation_enabled = false;
    }
    if let Some(n) = options.prototypes {
        spec.prototypes = n;
    } else if options.self_distill_after.is_some() && spec.prototypes == 0 {
        spec.prototypes = 4;
    }
    if let Some(teacher) = &teacher {
        super::distill::validate(teacher, &spec, options.teacher_temperature)?;
    }
    device.seed(options.seed);
    let mut model = options.init_model(&spec, dataset.train.len(), device)?;
    transfer::seed_classifier(&mut model, &spec, options.seed);
    if let Some((old, net)) = source {
        transfer::transfer(&mut model, &spec, net, &old)?;
    }
    transfer::tune(&mut model, spec.architecture, options.train_backbone)?;
    let target = options.byol().then(|| Target::new(&model));
    let optimizer = checkpoint::optimizer(&options);
    // Probes never write checkpoint state. Keep them independent of the
    // full byte scans used to verify a resumable run or replay a report.
    let probe = request.dry_run || benchmark;
    let state = State {
        source_classes: dataset.train.len(),
        pretrained,
        preset,
        spec,
        dataset_fingerprint: if probe {
            String::new()
        } else {
            checkpoint::fingerprint(&dataset)?
        },
        data,
        teacher_sha256: options
            .teacher
            .as_deref()
            .filter(|_| !probe)
            .map(checkpoint::digest)
            .transpose()?,
        background_sha256: options
            .background
            .as_deref()
            .filter(|_| !probe)
            .map(checkpoint::digest)
            .transpose()?,
        options,
        history: vec![],
        best_epoch: 0,
        epoch_confidence: None,
        last_gain_epoch: 0,
        retrieval_group_size: (task == ModelTask::Embeddings).then_some(RETRIEVAL_GROUP),
    };
    let root = new_run_path(
        &request.run_root,
        &request.name,
        request.dry_run || benchmark,
    )?;
    Ok(Run {
        state,
        dataset,
        root,
        model,
        ema: None,
        target,
        optimizer,
        previous_reports: None,
    })
}

/// Train on the Flex CPU backend.
pub fn train(request: TrainingRequest) -> Result<PathBuf> {
    train_on_device(request, Device::flex())
}

/// Train on a selected Burn inference device. Autodiff is enabled internally.
pub fn train_on_device(request: TrainingRequest, device: Device) -> Result<PathBuf> {
    train_with(request, device, |_| Ok(()))
}

/// Train with a synchronous event callback. Returning an error stops training.
/// Completed checkpoints can still be resumed.
///
/// ```no_run
/// # use waylon::{Device, Result, training::*};
/// # fn run(request: TrainingRequest) -> Result<()> {
/// let run = train_with(request, Device::flex(), |event| {
///     if let TrainingEvent::Epoch { stats, .. } = event {
///         println!("epoch {}  loss {:.4}", stats.epoch, stats.loss);
///     }
///     Ok(())
/// })?;
/// # Ok(()) }
/// ```
pub fn train_with(
    request: TrainingRequest,
    device: Device,
    mut notify: impl FnMut(TrainingEvent<'_>) -> Result<()>,
) -> Result<PathBuf> {
    train_inner(request, device, None, &mut notify).map(|(root, _)| root)
}

/// Measurements from native training, excluding setup, validation and disk reports.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TrainingBenchmark {
    pub model: crate::ModelId,
    pub task: ModelTask,
    pub input_size: [usize; 2],
    pub sample_rate: u32,
    pub window_samples: usize,
    /// Largest microbatch actually processed. A small dataset can cap it.
    pub batch_size: usize,
    pub windows_per_epoch: usize,
    pub optimizer_steps_per_epoch: usize,
    pub epoch_ms: Vec<f64>,
    pub losses: Vec<f64>,
}

/// Identify the training split for a replayable benchmark report.
///
/// Reads the dataset settings, ordered annotations and complete training
/// recordings. Paths within the dataset are relative to its root so generated
/// examples can be replayed in a fresh directory. Validation and test audio
/// are excluded. This scan is separate from [`benchmark_training`] so a
/// memory probe can try several batch sizes without hashing the data each time.
pub fn benchmark_fingerprint(data: impl AsRef<Path>) -> Result<String> {
    let data = fs::canonicalize(data).context("locating benchmark dataset")?;
    let dataset = Dataset::load(&data)?;
    checkpoint::benchmark_fingerprint(&dataset, &data)
}

/// Time the normal loader, forward and backward passes and optimizer for up
/// to `steps` updates per epoch. Every epoch ends with a device sync. No
/// checkpoints or reports are written and existing runs cannot be resumed.
/// The loader shuffles the first `steps` worth of training windows each epoch.
pub fn benchmark_training(
    request: TrainingRequest,
    device: Device,
    steps: usize,
) -> Result<TrainingBenchmark> {
    ensure!(
        steps > 0
            && !request.dry_run
            && !matches!(request.initialization, TrainingInitialization::Resume(_)),
        "benchmark requires a fresh run and a positive step count"
    );
    train_inner(request, device, Some(steps), &mut |_| Ok(()))?
        .1
        .context("missing training measurements")
}

fn train_inner(
    request: TrainingRequest,
    device: Device,
    step_limit: Option<usize>,
    notify: &mut dyn FnMut(TrainingEvent<'_>) -> Result<()>,
) -> Result<(PathBuf, Option<TrainingBenchmark>)> {
    ensure!(
        !device.is_autodiff(),
        "pass an inference device to train_on_device"
    );
    let started = Instant::now();
    let ad = device.clone().autodiff();
    let Run {
        mut state,
        dataset,
        mut model,
        mut ema,
        mut target,
        mut optimizer,
        root,
        previous_reports,
    } = initialize(&request, &ad, step_limit.is_some(), notify)?;
    let options = &state.options;
    let teacher = options
        .teacher
        .as_deref()
        .map(|path| {
            super::distill::Teacher::load(path, &state.spec, &device, options.teacher_temperature)
        })
        .transpose()?;
    let limit = if request.dry_run {
        options.batch_size
    } else {
        step_limit.map_or(usize::MAX, |steps| {
            steps.saturating_mul(options.batch_size * options.accumulation)
        })
    };
    let mut loader = Loader::with_limit(&dataset.train, &state.spec, options, limit)?;
    ensure!(
        state.spec.task != ModelTask::Embeddings || loader.len() >= 2,
        "embedding training needs at least two training windows"
    );
    let windows_per_epoch = loader
        .len()
        .checked_mul(options.bag_size)
        .context("too many windows")?;
    let task = state.spec.task;
    let mut benchmark = step_limit.map(|_| {
        let cfg = &state.spec.audio;
        TrainingBenchmark {
            model: state.spec.architecture,
            task,
            input_size: [cfg.n_bins, cfg.frames()],
            sample_rate: cfg.sample_rate,
            window_samples: cfg.window_samples(),
            batch_size: 0,
            windows_per_epoch: 0,
            optimizer_steps_per_epoch: 0,
            epoch_ms: Vec::new(),
            losses: Vec::new(),
        }
    });
    if benchmark.is_none() {
        notify(TrainingEvent::Start {
            architecture: state.spec.architecture,
            task,
            selection_metric: options.selection_metric(task),
            windows: windows_per_epoch,
            batch_size: options.batch_size,
            parameters: model.num_params(),
            completed: state.history.len(),
            epochs: options.epochs,
            run_dir: &root,
        })?;
    }
    let mut reports = None;
    if !request.dry_run && benchmark.is_none() {
        loader.cache_frozen(&model, &device, options, notify)?;
        reports = Some(report::begin(
            &root,
            previous_reports.as_deref(),
            &state,
            &device,
        )?);
    }
    let mut validation_cache =
        crate::predictor::ValidationCache::new(loader.validation_budget(options));
    let mut steps = state.history.last().map_or(0, |e| e.optimizer_steps);
    // A lower training loss can break a tie for best weights. Only an
    // actual gain on validation resets patience, including across resumes.
    if state.last_gain_epoch == 0 && state.best_epoch > 0 {
        // Checkpoints written before this counter can recover it from history.
        let best = state.history[state.best_epoch - 1].fitness;
        state.last_gain_epoch = state
            .history
            .iter()
            .find(|e| e.fitness == best)
            .map_or(state.best_epoch, |e| e.epoch);
    }
    if benchmark.is_some() {
        device.sync()?;
    }
    for epoch in state.history.len() + 1..=options.epochs {
        let timer = Instant::now();
        let first_step = steps;
        let mut order = loader.order(epoch);
        if task == ModelTask::Embeddings && order.len() % options.batch_size == 1 {
            order.pop();
        }
        let lr = rate(options, epoch);
        super::validate_learning_rate(lr)?;
        ad.seed(options.seed.wrapping_add(epoch as u64));
        let mut loss_sum = 0.;
        let mut seen = 0;
        model = std::thread::scope(|scope| -> Result<_> {
            let depth = if request.dry_run { 0 } else { options.prefetch };
            let mut batches = loader.batches(scope, &order, epoch, options.batch_size, depth);
            for group in order.chunks(options.batch_size * options.accumulation) {
                let accumulate = group.len() > options.batch_size;
                let mut accum = GradientsAccumulator::<AudioNet>::new();
                let mut direct = None;
                for chunk in group.chunks(options.batch_size) {
                    let batch = batches
                        .next()
                        .context("missing training batch")??
                        .into_device(&ad);
                    let loss = if let Some(target) = &target {
                        target.loss(&model, batch.input)?
                    } else {
                        loss::loss(&model, batch, &state.spec, options, teacher.as_ref(), epoch)?
                    };
                    // A transaction queues the GPU copy immediately. Single-tensor
                    // reads can defer the actual copy until the bytes are used.
                    let pending = Transaction::default()
                        .register(loss.clone())
                        .execute_async();
                    let weighted = if accumulate {
                        loss * (chunk.len() as f64 / group.len() as f64)
                    } else {
                        loss
                    };
                    let gradients = GradientsParams::from_grads(weighted.backward(), &model);
                    let value = read_sync(pending)?
                        .pop()
                        .context("missing training loss")?
                        .try_into_scalar::<f64>()?;
                    ensure!(
                        value.is_finite(),
                        "non-finite loss at epoch {epoch}, step {steps}"
                    );
                    loss_sum += value * chunk.len() as f64;
                    seen += chunk.len();
                    ensure!(
                        !gradients.is_empty(),
                        "training objective produced no gradients"
                    );
                    if request.dry_run {
                        notify(TrainingEvent::DryRun { loss: value })?;
                        return Ok(model);
                    }
                    if accumulate {
                        accum.accumulate(&model, gradients);
                    } else {
                        // Avoid visiting every parameter twice for a single batch.
                        direct = Some(gradients);
                    }
                }
                if options.ema && ema.is_none() {
                    ema = Some(Ema::new(&model));
                }
                model = optimizer.step(lr, model, direct.unwrap_or_else(|| accum.grads()));
                steps += 1;
                if let Some(target) = &mut target {
                    target.update(&model)?;
                }
                if let Some(ema) = &mut ema {
                    ema.update(&model, steps)?;
                }
                if let Some(reports) = &mut reports {
                    let event = TrainingEvent::Step {
                        epoch,
                        epochs: options.epochs,
                        optimizer_steps: steps,
                        seen: seen * options.bag_size,
                        windows: order.len() * options.bag_size,
                        loss: loss_sum / seen as f64,
                        elapsed_seconds: timer.elapsed().as_secs_f64(),
                    };
                    reports.step(&event)?;
                    notify(event)?;
                }
            }
            Ok(model)
        })?;
        if request.dry_run {
            return Ok((root, None));
        }
        let mean = loss_sum / seen as f64;
        if let Some(stats) = &mut benchmark {
            device.sync()?;
            stats.epoch_ms.push(timer.elapsed().as_secs_f64() * 1000.);
            stats.losses.push(mean);
            stats.windows_per_epoch = seen * options.bag_size;
            stats.batch_size = options.batch_size.min(seen);
            stats.optimizer_steps_per_epoch = steps - first_step;
            continue;
        }
        let training_seconds = timer.elapsed().as_secs_f64();
        let snapshot = ema::snapshot(&model, ema.as_ref());
        let metrics = if options.validation_enabled {
            let predictor = Predictor::from_parts(
                state.spec.clone(),
                snapshot.clone(),
                PredictOptions::default(),
                device.clone(),
            )?;
            let validation = options.validation_options();
            Some(match &mut validation_cache {
                Some(cache) => {
                    ValidationSummary::Supervised(cache.evaluate(&predictor, &dataset, validation)?)
                }
                None => {
                    evaluate_with_cache(&predictor, &dataset, validation, loader.remaining_pcm_mb)?
                }
            })
        } else {
            None
        };
        state.epoch_confidence = match &metrics {
            Some(ValidationSummary::Supervised(scores)) => scores.best_confidence,
            _ => None,
        };
        let fitness = match &metrics {
            Some(summary) => summary.fitness_with(options.select)?,
            None => -mean,
        };
        // Warmup and distillation optimize different objectives. Without
        // validation, start comparing losses again at the phase boundary.
        let new_objective = metrics.is_none() && options.self_distill_after == Some(epoch - 1);
        let gained = state.best_epoch == 0
            || new_objective
            || fitness > state.history[state.best_epoch - 1].fitness;
        if gained {
            state.last_gain_epoch = epoch;
        }
        let improved = gained || {
            let best = &state.history[state.best_epoch - 1];
            fitness == best.fitness && mean < best.loss
        };
        state.history.push(Epoch {
            epoch,
            optimizer_steps: steps,
            learning_rate: lr,
            loss: mean,
            fitness,
        });
        if improved {
            state.best_epoch = epoch;
        }
        let stop = options.patience > 0 && epoch - state.last_gain_epoch >= options.patience;
        let end = epoch == options.epochs || stop;
        let save = improved || end || epoch % options.checkpoint_interval == 0;
        reports
            .as_mut()
            .context("missing training reports")?
            .epoch(&root, &state, metrics.as_ref())?;
        if save {
            let checkpoints = root.join("checkpoints");
            checkpoint::save(
                &checkpoints.join("last"),
                improved,
                &state,
                &model,
                ema.as_ref(),
                target.as_ref(),
                &optimizer,
            )
            .context("writing training checkpoint")?;
            if options.export_artifacts {
                let exports = root.join("exports");
                fs::create_dir_all(&exports)?;
                let last = exports.join("last.bpk");
                artifact::save(&snapshot, &state.export_spec(), &last, true)?;
                if improved {
                    let best = tempfile::NamedTempFile::new_in(&exports)?.into_temp_path();
                    fs::copy(&last, &best)?;
                    best.persist(exports.join("best.bpk"))?;
                }
            }
        }
        notify(TrainingEvent::Epoch {
            stats: &state.history[epoch - 1],
            epochs: options.epochs,
            best_epoch: state.best_epoch,
            metrics: metrics.as_ref(),
            windows_per_second: (seen * options.bag_size) as f64 / training_seconds.max(1e-9),
            elapsed_seconds: timer.elapsed().as_secs_f64(),
        })?;
        if stop {
            break;
        }
    }
    if let Some(reports) = &reports {
        let best_model = root.join("exports/best.bpk");
        reports.finish(&root, &state)?;
        notify(TrainingEvent::Finish {
            run_dir: &root,
            epochs: state.history.len(),
            best_epoch: state.best_epoch,
            best_fitness: state.history[state.best_epoch - 1].fitness,
            best_model: options.export_artifacts.then_some(best_model.as_path()),
            early_stopped: state.history.len() < options.epochs,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        })?;
    }
    Ok((root, benchmark))
}

fn rate(options: &TrainOptions, epoch: usize) -> f64 {
    if options
        .self_distill_after
        .is_some_and(|warmup| epoch > warmup)
    {
        return options.learning_rate * super::pretraining::SECOND_PHASE_RATE;
    }
    if !options.cosine || options.epochs == 1 {
        return options.learning_rate;
    }
    let progress = (epoch - 1) as f64 / (options.epochs - 1) as f64;
    let scale = 0.01 + 0.99 * 0.5 * (1. + (std::f64::consts::PI * progress).cos());
    options.learning_rate * scale
}

/// Export an inference-only Burnpack, preserving the best model's frontend.
pub fn export(checkpoint: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<PathBuf> {
    export_weights(checkpoint.as_ref(), output.as_ref(), false)?;
    Ok(output.as_ref().to_owned())
}

fn export_weights(checkpoint: &Path, output: &Path, replace: bool) -> Result<()> {
    let (state, model) = checkpoint::load_for_inference(checkpoint, &Device::flex())?;
    artifact::save(&model, &state.export_spec(), output, replace)
}

#[derive(Clone, Debug)]
pub enum ValidationSource {
    Checkpoint(PathBuf),
    Model { model: PathBuf, data: PathBuf },
}

impl ValidationSource {
    /// Read the architecture, task and validation defaults without loading
    /// weights. Set `best_f1` to reuse the epoch's saved operating point.
    pub fn settings(&self, best_f1: bool) -> Result<(ModelId, ModelTask, ValidationOptions)> {
        match self {
            Self::Checkpoint(path) => checkpoint::read_validation(path, best_f1),
            Self::Model { model, .. } => {
                let spec = ModelSpec::from_burnpack(model)?;
                let defaults = if best_f1 {
                    spec.best_f1_settings()?
                } else {
                    ValidationOptions::default()
                };
                Ok((
                    spec.architecture,
                    spec.task,
                    ValidationOptions {
                        batch: 8,
                        ..defaults
                    },
                ))
            }
        }
    }

    /// Load a predictor and its evaluation data. Configure the predictor's
    /// precision or GPU graph before calling [`super::evaluate()`].
    pub fn load_on_device(self, device: Device) -> Result<(Predictor, Dataset)> {
        match self {
            Self::Model { model, data } => {
                let model = Predictor::new_on_device(model, device)?;
                let dataset = Dataset::for_validation(data, model.task())?;
                Ok((model, dataset))
            }
            Self::Checkpoint(path) => {
                let (state, net) = checkpoint::load_for_inference(&path, &device)?;
                let dataset = checkpoint_dataset(&state)?;
                let predictor = Predictor::from_parts(
                    state.export_spec(),
                    net,
                    PredictOptions::default(),
                    device,
                )?;
                Ok((predictor, dataset))
            }
        }
    }
}

/// Read the held-out evaluation settings used when this checkpoint was saved.
pub fn checkpoint_validation_options(path: impl AsRef<Path>) -> Result<ValidationOptions> {
    Ok(checkpoint_validation_settings(path)?.1)
}

/// Read the task and validation defaults without loading model weights.
pub fn checkpoint_validation_settings(
    path: impl AsRef<Path>,
) -> Result<(ModelTask, ValidationOptions)> {
    let (_, task, options) = checkpoint::read_validation(path.as_ref(), false)?;
    Ok((task, options))
}

/// Read the task and the settings at this epoch's peak validation F1.
pub fn checkpoint_best_f1_settings(
    path: impl AsRef<Path>,
) -> Result<(ModelTask, ValidationOptions)> {
    let (_, task, options) = checkpoint::read_validation(path.as_ref(), true)?;
    Ok((task, options))
}

pub fn validate(checkpoint: PathBuf) -> Result<ValidationSummary> {
    let options = checkpoint_validation_options(&checkpoint)?;
    validate_with_options(
        ValidationSource::Checkpoint(checkpoint),
        Device::flex(),
        options,
    )
}

pub fn validate_with_options(
    source: ValidationSource,
    device: Device,
    options: ValidationOptions,
) -> Result<ValidationSummary> {
    let (model, ds) = source.load_on_device(device)?;
    evaluate(&model, &ds, options)
}
