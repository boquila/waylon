use super::TrainOptions;
use crate::{
    Audio, AudioConfig, Frontend, ModelSpec, ModelTask, Result,
    augmentation::{AugmentConfig, blend},
    dataset::{Event, Recording},
};
use anyhow::{Context, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use tempfile::{NamedTempFile, TempPath};

/// The index stores offsets for dense tasks. Long recordings that exceed
/// the RAM budget are decoded only once, then read by window.
enum Storage {
    Memory(Vec<f32>),
    Disk(TempPath),
    Source,
}

struct Index {
    recording: usize,
    /// None selects one random crop per recording each epoch.
    start: Option<usize>,
}

pub(super) struct Loader<'a> {
    spec: &'a ModelSpec,
    records: &'a [Recording],
    storage: Vec<Storage>,
    entries: Vec<Index>,
    background: Option<Vec<f32>>,
    frontend: Frontend,
    augment: &'a AugmentConfig,
    seed: u64,
    pool: rayon::ThreadPool,
}

pub(super) struct Batch {
    pub input: Tensor<4>,
    pub labels: Vec<f32>,
    pub events: Vec<Vec<Event>>,
}

struct Example {
    features: Vec<f32>,
    labels: Vec<f32>,
    events: Vec<Event>,
}

fn read_recording(
    record: &Recording,
    config: &AudioConfig,
    check_events: bool,
) -> Result<Vec<f32>> {
    let audio = Audio::from_file(&record.path)?;
    if check_events {
        record.validate_audio(&audio, config)?;
    }
    Ok(if audio.sample_rate == config.sample_rate {
        audio.samples
    } else {
        audio.resample(config.sample_rate)?.samples
    })
}

fn spool(samples: &[f32]) -> Result<TempPath> {
    let mut file = NamedTempFile::new()?;
    {
        let mut writer = BufWriter::new(&mut file);
        for x in samples {
            writer.write_all(&x.to_le_bytes())?;
        }
        writer.flush()?;
    }
    Ok(file.into_temp_path())
}

fn crop(samples: &[f32], start: usize, size: usize) -> Vec<f32> {
    let mut data = samples[start..(start + size).min(samples.len())].to_vec();
    data.resize(size, 0.);
    data
}

fn read_crop(path: &TempPath, start: usize, size: usize) -> Result<Vec<f32>> {
    let mut file = std::fs::File::open(path)?;
    file.seek(SeekFrom::Start((start * 4) as u64))?;
    let mut bytes = Vec::with_capacity(size * 4);
    file.take((size * 4) as u64).read_to_end(&mut bytes)?;
    let mut data = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&s| f32::from_le_bytes(s))
        .collect::<Vec<_>>();
    data.resize(size, 0.);
    Ok(data)
}

fn rng(seed: u64, epoch: usize, stream: u64) -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(epoch as u64));
    rng.set_stream(stream);
    rng
}

impl<'a> Loader<'a> {
    pub fn new(
        records: &'a [Recording],
        spec: &'a ModelSpec,
        options: &'a TrainOptions,
    ) -> Result<Self> {
        let mut storage = Vec::with_capacity(records.len());
        let mut entries = Vec::new();
        let cfg = &spec.audio;
        let size = cfg.window_samples();
        let stride = cfg.stride_samples();
        let mut space = options.cache_mb.saturating_mul(1024 * 1024) / 4;
        let tiled = matches!(spec.task, ModelTask::Detect | ModelTask::Embeddings);
        let frontend = Frontend::new(cfg.clone())?;
        for (i, rec) in records.iter().enumerate() {
            if !tiled && space == 0 {
                storage.push(Storage::Source);
                entries.push(Index {
                    recording: i,
                    start: None,
                });
                continue;
            }
            let samples = read_recording(rec, cfg, spec.task == ModelTask::Detect)?;
            let windows = if tiled {
                1 + samples.len().saturating_sub(size).div_ceil(stride)
            } else {
                1
            };
            entries.try_reserve(windows)?;
            for k in 0..windows {
                entries.push(Index {
                    recording: i,
                    start: tiled.then_some(k * stride),
                });
            }
            storage.push(if samples.len() <= space {
                space -= samples.len();
                Storage::Memory(samples)
            } else if windows > 1 {
                Storage::Disk(spool(&samples).context("caching a long training recording")?)
            } else {
                Storage::Source
            });
        }
        ensure!(!entries.is_empty(), "no training examples");
        if spec.task == ModelTask::Embeddings {
            ensure!(
                entries.len() >= 2,
                "contrastive learning needs at least two training windows"
            );
        }
        let background = options
            .background
            .as_ref()
            .map(|path| -> Result<_> {
                Ok(Audio::from_file(path)?.resample(cfg.sample_rate)?.samples)
            })
            .transpose()?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(options.workers)
            .build()?;
        Ok(Self {
            spec,
            records,
            storage,
            entries,
            background,
            frontend,
            augment: &options.augment,
            seed: options.seed,
            pool,
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn order(&self, epoch: usize) -> Vec<usize> {
        let mut order: Vec<_> = (0..self.len()).collect();
        order.shuffle(&mut rng(self.seed, epoch, u64::MAX));
        order
    }

    fn example(&self, index: usize, epoch: usize) -> Result<Example> {
        let mut rng = rng(self.seed, epoch, index as u64);
        let entry = &self.entries[index];
        let rec = &self.records[entry.recording];
        let cfg = &self.spec.audio;
        let size = cfg.window_samples();
        let mut extract = |samples: &[f32]| {
            let start = entry
                .start
                .unwrap_or_else(|| rng.random_range(0..=samples.len().saturating_sub(size)));
            crop(samples, start, size)
        };
        let samples = match &self.storage[entry.recording] {
            Storage::Memory(samples) => extract(samples),
            Storage::Source => extract(&read_recording(
                rec,
                cfg,
                self.spec.task == ModelTask::Detect,
            )?),
            Storage::Disk(path) => read_crop(path, entry.start.unwrap(), size)?,
        };
        let mut labels = vec![0.; self.spec.class_names.len()];
        if matches!(self.spec.task, ModelTask::Classify | ModelTask::Tag) {
            for &id in &rec.labels {
                labels[id] = 1.;
            }
        }
        let mut events = vec![];
        if self.spec.task == ModelTask::Detect {
            let offset = entry.start.unwrap() as f32 / cfg.sample_rate as f32;
            for &event in &rec.events {
                let start_time = (event.start_time - offset).max(0.);
                let end_time = (event.end_time - offset).min(cfg.window_size);
                if start_time < end_time {
                    events.push(Event {
                        start_time,
                        end_time,
                        ..event
                    });
                }
            }
        }
        let mut view = |mut data: Vec<f32>| -> Result<Vec<f32>> {
            self.augment.waveform(
                &mut data,
                &mut events,
                cfg.sample_rate,
                self.background.as_deref(),
                &mut rng,
            );
            let mut features = self.frontend.extract(&data)?;
            self.augment
                .spectrogram(&mut features, cfg.n_bins, cfg.frames(), &mut rng);
            Ok(features)
        };
        let features = if self.spec.task == ModelTask::Embeddings {
            // Adjacent rows are independent augmented views of the same crop.
            let mut first = view(samples.clone())?;
            first.extend(view(samples)?);
            first
        } else {
            view(samples)?
        };
        Ok(Example {
            features,
            labels,
            events,
        })
    }

    pub fn batch(&self, ids: &[usize], epoch: usize, device: &Device) -> Result<Batch> {
        let mut rows = self.pool.install(|| {
            ids.par_iter()
                .map(|&i| self.example(i, epoch))
                .collect::<Result<Vec<_>>>()
        })?;
        if self.augment.mixup > 0. {
            let mut rng = rng(self.seed, epoch, u64::MAX - 1 - ids[0] as u64);
            for [a, b] in rows.as_chunks_mut::<2>().0 {
                if rng.random_bool(f64::from(self.augment.mixup)) {
                    let weight = rng.random_range(0.5..1.);
                    let original = a.features.clone();
                    let labels = a.labels.clone();
                    blend(&mut a.features, &b.features, weight);
                    blend(&mut a.labels, &b.labels, weight);
                    blend(&mut b.features, &original, weight);
                    blend(&mut b.labels, &labels, weight);
                }
            }
        }
        let cfg = &self.spec.audio;
        let count = ids.len()
            * if self.spec.task == ModelTask::Embeddings {
                2
            } else {
                1
            };
        let shape = [count, 1, cfg.n_bins, cfg.frames()];
        let mut features = Vec::with_capacity(count * cfg.n_bins * cfg.frames());
        let mut labels = Vec::with_capacity(ids.len() * self.spec.class_names.len());
        let mut events = Vec::with_capacity(ids.len());
        for example in rows {
            features.extend(example.features);
            labels.extend(example.labels);
            events.push(example.events);
        }
        let input = Tensor::from_data(TensorData::new(features, shape), device);
        Ok(Batch {
            input,
            labels,
            events,
        })
    }
}
