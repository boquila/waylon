use super::TrainOptions;
use crate::{
    AudioInfo, AudioSource, Frontend, ModelSpec, ModelTask, Result,
    augmentation::{AugmentConfig, Background, blend},
    dataset::{Event, Interval, Recording},
};
use anyhow::{Context, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use tempfile::{NamedTempFile, TempPath};

mod detector_probe;
mod probe;

/// The index stores offsets for dense tasks. Long recordings that exceed
/// the RAM budget are decoded only once, then read by window.
enum Storage {
    Memory(Vec<f32>),
    Disk(TempPath, usize),
    Source(usize),
}

impl Storage {
    fn len(&self) -> usize {
        match self {
            Self::Memory(pcm) => pcm.len(),
            Self::Disk(_, len) | Self::Source(len) => *len,
        }
    }
}

impl Background for Storage {
    fn sample_count(&self) -> usize {
        self.len()
    }

    fn copy_samples(&self, start: usize, out: &mut [f32]) -> Result<()> {
        match self {
            Self::Memory(pcm) => pcm.as_slice().copy_samples(start, out),
            Self::Disk(path, _) => read_samples(path, start, out),
            Self::Source(_) => anyhow::bail!("background PCM was not cached"),
        }
    }
}

struct Index {
    recording: usize,
    /// None selects one random crop per recording each epoch.
    start: Option<usize>,
}

struct Tile<'a> {
    recording: &'a Recording,
    start_sample: f64,
    rate: f64,
    start_time: f32,
    end_time: f32,
    duration: f32,
}

impl Tile<'_> {
    fn clip(&self, interval: Interval) -> Option<Interval> {
        // Check half-open bounds before converting to local time. Subtracting
        // rounded timestamps can move a touching event into this window.
        if interval.end_time <= self.start_time || interval.start_time >= self.end_time {
            return None;
        }
        let relative = |time: f32| {
            if time <= self.start_time {
                return 0.;
            }
            if time >= self.end_time {
                return self.duration;
            }
            let sample = f64::from(time) * self.rate;
            let nearest = sample.round();
            // Recover an exact sample index only if it round-trips. For
            // example, 0.40 - 0.32 in f32 exceeds the 80 ms frame edge.
            let at = if (nearest / self.rate) as f32 == time {
                nearest
            } else {
                sample
            };
            ((at - self.start_sample) / self.rate) as f32
        };
        let start_time = relative(interval.start_time);
        let end_time = relative(interval.end_time);
        (start_time < end_time).then_some(Interval {
            start_time,
            end_time,
            ..interval
        })
    }
}

pub(super) struct Loader<'a> {
    spec: &'a ModelSpec,
    options: &'a TrainOptions,
    records: &'a [Recording],
    /// Only finite detector probes reorder sources and cache partial recordings.
    /// Each selected cache slot maps to (recording, resampled start).
    spans: Vec<(usize, usize)>,
    storage: Vec<Storage>,
    /// Whole MiB left for the embedding validation loader after caching training PCM.
    pub(super) remaining_pcm_mb: usize,
    cached: Option<probe::Features>,
    entries: Vec<Index>,
    /// Number of spectrograms per example, including both contrastive views.
    views: usize,
    balanced_draws: usize,
    background: Option<Storage>,
    frontend: Frontend,
    pool: rayon::ThreadPool,
}

pub(super) struct Batch<T = Tensor<4>> {
    pub input: T,
    /// Input holds the frozen encoder output instead of a spectrogram.
    pub encoded: bool,
    pub targets: Targets,
}

/// One supervision format per batch, including cached encoder batches.
pub(super) enum Targets {
    Labels(Vec<f32>),
    /// Class labels and recording IDs for both supervised warmup heads.
    Warmup {
        labels: Vec<f32>,
        sources: Vec<Vec<usize>>,
    },
    Events(Vec<Vec<Event>>),
    Frames(Vec<FrameLabels>),
    /// Two adjacent views of the same crop.
    Pairs,
}

/// Supervise only the portion of a window containing real source audio.
#[derive(Clone, Default)]
pub(super) struct FrameLabels {
    pub valid: [f32; 2],
    pub intervals: Vec<Interval>,
}

impl Batch<TensorData> {
    // Keep WGPU uploads and autodiff graph construction on the training thread.
    pub fn into_device(self, device: &Device) -> Batch {
        Batch {
            input: Tensor::from_data(self.input, device),
            encoded: self.encoded,
            targets: self.targets,
        }
    }
}

struct Example<F = Vec<f32>> {
    sources: Vec<usize>,
    features: F,
    labels: Vec<f32>,
    events: Vec<Event>,
    frames: Option<FrameLabels>,
}

// Mix both directions from the original values, without cloning either bag.
fn mix_pair(a: &mut [f32], b: &mut [f32], weight: f32) {
    let mix = |x, y| x * weight + (1. - weight) * y;
    for (x, y) in a.iter_mut().zip(b) {
        (*x, *y) = (mix(*x, *y), mix(*y, *x));
    }
}

struct CropBudget {
    free: usize,
    writes_left: usize,
}

impl CropBudget {
    fn new(samples: usize) -> Self {
        // Allow one cache's worth of extra writes to try later, smaller clips
        // when we discover only during decoding that a recording won't fit.
        Self {
            free: samples,
            writes_left: samples.saturating_mul(2),
        }
    }
}

enum Spill<'a> {
    // Tiled recordings, bags and background can require repeated random reads.
    Required,
    // One crop per epoch can fall back to decoding the original source.
    Crop(&'a mut CropBudget),
}

/// Keep whole short clips in RAM or their original file. Spill longer
/// recordings during the initial validation pass, without decoding twice.
fn cache_pcm(
    path: &Path,
    rate: u32,
    space: &mut usize,
    spill_after: usize,
    mut spill: Spill<'_>,
    mut span: Option<Range<usize>>,
    create: fn() -> std::io::Result<NamedTempFile>,
) -> Result<(Storage, AudioInfo)> {
    let limit = (*space).max(spill_after);
    let mut budget = match &spill {
        Spill::Required => usize::MAX,
        Spill::Crop(crop) => crop.free.min(crop.writes_left),
    };
    let mut attempted = 0;
    let mut buffer = Vec::new();
    let mut count = 0usize;
    let mut disk: Option<BufWriter<NamedTempFile>> = None;
    let info = AudioSource::from(path).visit_samples(rate, |block| {
        // Validate the full stream, but only cache the contiguous probe span.
        let block = if let Some(span) = &mut span {
            let part = &block[span.start.min(block.len())..span.end.min(block.len())];
            span.start = span.start.saturating_sub(block.len());
            span.end = span.end.saturating_sub(block.len());
            part
        } else {
            block
        };
        if block.is_empty() {
            return Ok(());
        }
        count = count
            .checked_add(block.len())
            .context("audio is too long")?;
        if count <= limit {
            if count > buffer.capacity() {
                // Grow geometrically, keeping even the last allocation in budget.
                let target = count.max(buffer.capacity().saturating_mul(2)).min(limit);
                buffer.try_reserve_exact(target - buffer.len())?;
            }
            buffer.extend_from_slice(block);
        } else if count > budget {
            // Discard the partial file but still charge its writes below.
            disk = None;
        } else {
            attempted = count;
            let append = match &mut disk {
                Some(writer) => write_samples(writer, block),
                None => create().and_then(|file| {
                    let mut writer = BufWriter::with_capacity(256 * 1024, file);
                    write_samples(&mut writer, &buffer)?;
                    write_samples(&mut writer, block)?;
                    buffer = Vec::new();
                    disk = Some(writer);
                    Ok(())
                }),
            };
            if let Err(error) = append {
                if matches!(spill, Spill::Required) {
                    return Err(error.into());
                }
                // A failed crop cache must not restart partway through a file.
                disk = None;
                budget = 0;
            }
        }
        Ok(())
    })?;
    if let Spill::Crop(crop) = &mut spill {
        crop.writes_left -= attempted;
    }
    let storage = if let Some(writer) = disk {
        let file = match writer.into_inner() {
            Ok(file) => file,
            Err(error) if matches!(spill, Spill::Required) => {
                return Err(error.into_error().into());
            }
            Err(_) => return Ok((Storage::Source(count), info)),
        };
        if let Spill::Crop(crop) = spill {
            crop.free -= count;
        }
        Storage::Disk(file.into_temp_path(), count)
    } else if count <= *space {
        *space = space.saturating_sub(buffer.capacity());
        Storage::Memory(buffer)
    } else {
        Storage::Source(count)
    };
    Ok((storage, info))
}

fn write_samples(writer: &mut BufWriter<NamedTempFile>, samples: &[f32]) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    writer.write_all(bytemuck::cast_slice(samples))?;
    #[cfg(target_endian = "big")]
    for sample in samples {
        writer.write_all(&sample.to_le_bytes())?;
    }
    Ok(())
}

fn stream_crop(
    record: &Recording,
    rate: u32,
    len: usize,
    start: usize,
    size: usize,
) -> Result<Vec<f32>> {
    let mut crop = Vec::with_capacity(size);
    let mut position = 0usize;
    let info = AudioSource::from(record.path.as_path()).visit_samples(rate, |block| {
        let first = start.saturating_sub(position).min(block.len());
        let count = (block.len() - first).min(size - crop.len());
        crop.extend_from_slice(&block[first..first + count]);
        position += block.len();
        Ok(())
    })?;
    ensure!(
        info.samples == len,
        "recording length changed during training at {}",
        record.path.display()
    );
    crop.resize(size, 0.);
    Ok(crop)
}

fn read_samples(path: &TempPath, start: usize, out: &mut [f32]) -> Result<()> {
    let mut file = std::fs::File::open(path)?;
    file.seek(SeekFrom::Start(start as u64 * 4))?;
    file.read_exact(bytemuck::cast_slice_mut(out))?;
    #[cfg(target_endian = "big")]
    for sample in out {
        *sample = f32::from_bits(u32::from_le(sample.to_bits()));
    }
    Ok(())
}

// Cover the entire recording when the bag is wide enough. Otherwise take
// one random crop from each disjoint time interval so a long region of
// silence cannot absorb all draws just because two starts happen to coincide.
fn bag_starts(length: usize, window: usize, count: usize, rng: &mut impl Rng) -> Vec<usize> {
    if count <= 1 {
        return Vec::new();
    }
    let span = length.saturating_sub(window);
    if length <= window.saturating_mul(count) {
        return (0..count)
            .map(|i| ((i as u128 * span as u128) / (count - 1) as u128) as usize)
            .collect();
    }
    let width = length / count;
    let spare = length % count;
    (0..count)
        .map(|i| {
            let start = i * width + i.min(spare);
            let room = width + usize::from(i < spare) - window;
            start + rng.random_range(0..=room)
        })
        .collect()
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
        Self::with_limit(records, spec, options, usize::MAX)
    }

    /// Count windows, since one recording can fill many detector batches.
    /// A finite detector probe prefers busy regions to a silent prefix.
    pub fn with_limit(
        records: &'a [Recording],
        spec: &'a ModelSpec,
        options: &'a TrainOptions,
        limit: usize,
    ) -> Result<Self> {
        let mut storage = Vec::with_capacity(records.len().min(limit));
        let mut entries = Vec::new();
        let cfg = &spec.audio;
        let size = cfg.window_samples();
        let stride = cfg.stride_samples();
        const SAMPLES_PER_MIB: usize = 1024 * 1024 / size_of::<f32>();
        let mut space = options.cache_mb.saturating_mul(SAMPLES_PER_MIB);
        let mut crops = CropBudget::new(options.crop_cache_mb.saturating_mul(SAMPLES_PER_MIB));
        let localized = matches!(spec.task, ModelTask::Detect | ModelTask::Segment);
        let tiled = localized || spec.task == ModelTask::Embeddings;
        let views = if spec.task == ModelTask::Embeddings {
            2
        } else {
            options.bag_size
        };
        ensure!(
            views > 0
                && views
                    <= (isize::MAX as usize / size_of::<f32>())
                        / cfg.n_bins
                        / cfg.frames()
                        / options.batch_size,
            "maximum batch size exceeded for this frontend. Reduce --batch or --bag-size"
        );
        let frontend = Frontend::new(cfg.clone())?;
        let probes = if localized && limit != usize::MAX {
            detector_probe::rank(records, cfg)
        } else {
            Vec::new()
        };
        let cache_background = |space: &mut usize| {
            options
                .background
                .as_deref()
                .map(|path| {
                    cache_pcm(
                        path,
                        cfg.sample_rate,
                        space,
                        0,
                        Spill::Required,
                        None,
                        NamedTempFile::new,
                    )
                    .map(|(storage, _)| storage)
                    .with_context(|| format!("caching background {}", path.display()))
                })
                .transpose()
        };
        // A mandatory background spill must have space before any optional
        // crop files are created. Preserve the existing order for tiled data.
        let background_first = !tiled && views == 1 && crops.free > 0;
        let mut background = if background_first {
            cache_background(&mut space)?
        } else {
            None
        };
        let mut spans = Vec::new();
        for (i, rec) in records.iter().enumerate() {
            if entries.len() == limit {
                break;
            }
            let (rec, span) = if let Some(probe) = probes.get(i) {
                let samples = probe.samples(cfg, limit - entries.len());
                spans.push((probe.recording, samples.start));
                (&records[probe.recording], Some(samples))
            } else {
                (rec, None)
            };
            // A whole short clip can be decoded on demand. A partial probe
            // must keep its exact span, even when the RAM budget is zero.
            let spill = if tiled || views > 1 {
                Spill::Required
            } else {
                Spill::Crop(&mut crops)
            };
            let threshold = if span.is_none() { size } else { 0 };
            let (cached, info) = cache_pcm(
                &rec.path,
                cfg.sample_rate,
                &mut space,
                threshold,
                spill,
                span,
                NamedTempFile::new,
            )?;
            if localized {
                rec.validate_info(info, cfg)?;
            }
            let length = cached.len();
            let windows = if tiled {
                1 + length.saturating_sub(size).div_ceil(stride)
            } else {
                1
            };
            let windows = windows.min(limit - entries.len());
            entries.try_reserve(windows)?;
            for k in 0..windows {
                entries.push(Index {
                    recording: i,
                    start: tiled.then_some(k * stride),
                });
            }
            storage.push(cached);
        }
        ensure!(!entries.is_empty(), "no training examples");
        if !background_first {
            background = cache_background(&mut space)?;
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(options.workers)
            .build()?;
        Ok(Self {
            spec,
            options,
            // Secondary mixture sources must come from the same prefix.
            records: if spans.is_empty() {
                &records[..storage.len()]
            } else {
                records
            },
            spans,
            storage,
            remaining_pcm_mb: space / SAMPLES_PER_MIB,
            cached: None,
            balanced_draws: (entries.len() as f64 * f64::from(options.balance)).round() as usize,
            entries,
            views,
            background,
            frontend,
            pool,
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn order(&self, epoch: usize) -> Vec<usize> {
        let mut order: Vec<_> = (0..self.len()).collect();
        let mut random = rng(self.options.seed, epoch, u64::MAX);
        if self.balanced_draws < order.len() {
            order.shuffle(&mut random);
        }
        if self.balanced_draws == 0 {
            return order;
        }

        // PANNs IV-A (https://arxiv.org/abs/1912.10211). Each supported
        // class gets one turn per shuffled round. Multilabel recordings
        // participate in every matching bucket and retain all their tags.
        let background = self.spec.class_names.len();
        let mut buckets = vec![Vec::new(); background + 1];
        for (id, recording) in self.records.iter().enumerate() {
            if recording.labels.is_empty() {
                buckets[background].push(id);
            }
            for &label in &recording.labels {
                buckets[label].push(id);
            }
        }
        buckets.retain(|bucket| !bucket.is_empty());
        let draws = &mut order[..self.balanced_draws];
        for (round, chunk) in draws.chunks_mut(buckets.len()).enumerate() {
            buckets.shuffle(&mut random);
            for (id, bucket) in chunk.iter_mut().zip(&mut buckets) {
                // Shuffle independently, even when two classes share all clips.
                let i = round % bucket.len();
                if i == 0 {
                    bucket.shuffle(&mut random);
                }
                *id = bucket[i];
            }
        }
        if self.balanced_draws < order.len() {
            order.shuffle(&mut random);
        }
        order
    }

    fn sample(
        &self,
        recording: usize,
        start: Option<usize>,
        rng: &mut impl Rng,
    ) -> Result<Vec<f32>> {
        let cfg = &self.spec.audio;
        let size = cfg.window_samples();
        let storage = &self.storage[recording];
        let len = storage.len();
        let start = start.unwrap_or_else(|| rng.random_range(0..=len.saturating_sub(size)));
        if matches!(storage, Storage::Source(_)) {
            // A partial detector span is always cached in RAM or on disk.
            debug_assert!(self.spans.is_empty());
            return stream_crop(&self.records[recording], cfg.sample_rate, len, start, size);
        }
        let mut samples = vec![0.; size];
        storage.copy_samples(start, &mut samples[..size.min(len - start)])?;
        Ok(samples)
    }

    /// Map a dense training tile to the recording and real source bounds,
    /// including the offset of a partial recording in an AutoBatch probe.
    fn tile(&self, entry: &Index) -> Tile<'_> {
        let (source, origin) = self
            .spans
            .get(entry.recording)
            .copied()
            .unwrap_or((entry.recording, 0));
        let start = entry.start.expect("tiled target");
        let cfg = &self.spec.audio;
        let samples = (self.storage[entry.recording].len() - start).min(cfg.window_samples());
        let rate = f64::from(cfg.sample_rate);
        let start_sample = (origin + start) as f64;
        Tile {
            recording: &self.records[source],
            start_sample,
            rate,
            start_time: (start_sample / rate) as f32,
            end_time: ((start_sample + samples as f64) / rate) as f32,
            duration: (samples as f64 / rate) as f32,
        }
    }

    fn warmup(&self, epoch: usize) -> bool {
        self.options
            .self_distill_after
            .is_some_and(|end| epoch <= end)
    }

    fn mark_labels(&self, recording: usize, labels: &mut [f32]) {
        for &id in &self.records[recording].labels {
            labels[id] = 1.;
        }
    }

    #[cfg(test)]
    fn example(&self, index: usize, epoch: usize) -> Result<Example> {
        let cfg = &self.spec.audio;
        let features = vec![0.; self.views * cfg.n_bins * cfg.frames()];
        self.example_at(index, epoch, index, features)
    }

    fn example_at<F: AsMut<[f32]>>(
        &self,
        index: usize,
        epoch: usize,
        stream: usize,
        mut features: F,
    ) -> Result<Example<F>> {
        let mut rng = rng(self.options.seed, epoch, stream as u64);
        let augment = &self.options.augment;
        let entry = &self.entries[index];
        let cfg = &self.spec.audio;
        let starts_for = |item: &Index, rng: &mut ChaCha8Rng| {
            bag_starts(
                self.storage[item.recording].len(),
                cfg.window_samples(),
                self.options.bag_size,
                rng,
            )
        };
        let starts = starts_for(entry, &mut rng);
        let mut samples = self.sample(
            entry.recording,
            starts.first().copied().or(entry.start),
            &mut rng,
        )?;
        // Pair whole bags so a recording's tags never refer to a third
        // source absent from the model input. Overlay keeps both hard
        // targets, as in https://arxiv.org/abs/2508.04665 (section 2.1).
        let overlay = augment
            .overlay_pair(index, self.len(), &mut rng)
            .map(|(i, weight)| (&self.entries[i], weight));
        let mut paired_starts = overlay
            .map(|(other, _)| starts_for(other, &mut rng))
            .unwrap_or_default()
            .into_iter();
        let inputs = || std::iter::once(entry).chain(overlay.map(|(other, _)| other));
        let mut labels = Vec::new();
        let mut sources = vec![];
        if self.spec.task.is_clip_classifier() {
            labels.resize(self.spec.class_names.len(), 0.);
            for input in inputs() {
                self.mark_labels(input.recording, &mut labels);
            }
        }
        if self.warmup(epoch) {
            let mixture = if augment == &AugmentConfig::disabled() {
                vec![(entry.recording, 1.)]
            } else {
                super::pretraining::mixture(entry.recording, self.records.len(), &mut rng)
            };
            sources.extend(mixture.iter().map(|(recording, _)| *recording));
            if mixture.len() > 1 {
                for sample in &mut samples {
                    *sample *= mixture[0].1;
                }
                for &(recording, weight) in &mixture[1..] {
                    let other = self.sample(recording, None, &mut rng)?;
                    for (dst, src) in samples.iter_mut().zip(other) {
                        *dst += weight * src;
                    }
                    self.mark_labels(recording, &mut labels);
                }
            }
        }
        let mut events = vec![];
        if self.spec.task == ModelTask::Detect {
            for input in inputs() {
                let tile = self.tile(input);
                for &event in &tile.recording.events {
                    if let Some(crop) = tile.clip(event.into()) {
                        events.push(Event {
                            start_time: crop.start_time,
                            end_time: crop.end_time,
                            ..event
                        });
                    }
                }
            }
        }
        let mut frames = None;
        let mut slots = features
            .as_mut()
            .chunks_exact_mut(cfg.n_bins * cfg.frames());
        let mut view = |mut data: Vec<f32>, rng: &mut ChaCha8Rng| -> Result<()> {
            if let Some((other, weight)) = overlay {
                let clip =
                    self.sample(other.recording, paired_starts.next().or(other.start), rng)?;
                blend(&mut data, &clip, weight);
            }
            let timing = augment.waveform_with_timing(
                &mut data,
                &mut events,
                cfg.sample_rate,
                self.background.as_ref(),
                rng,
            )?;
            if self.spec.task == ModelTask::Segment {
                let mut intervals = Vec::new();
                let mut duration = 0f32;
                for input in inputs() {
                    let tile = self.tile(input);
                    // Raw windows are aligned at time zero. Ignore a padded
                    // frame only when neither waveform contributes real audio.
                    duration = duration.max(tile.duration);
                    intervals.extend(tile.recording.intervals.iter().filter_map(|&interval| {
                        tile.clip(interval).and_then(|crop| timing.apply(crop))
                    }));
                }
                let support = Interval {
                    class_id: 0,
                    start_time: 0.,
                    end_time: duration,
                };
                let valid = timing
                    .apply(support)
                    .map_or([0., 0.], |s| [s.start_time, s.end_time]);
                frames = Some(FrameLabels { valid, intervals });
            }
            if augment.speed > 0. {
                // A shifted pitch may leave a detector's narrower passband.
                events.retain_mut(|event| {
                    event.low_freq = event.low_freq.max(cfg.f_min);
                    event.high_freq = event.high_freq.min(cfg.max_hz());
                    event.low_freq < event.high_freq
                });
            }
            let slot = slots.next().context("missing training feature slot")?;
            self.frontend.extract_into(&data, slot)?;
            augment.spectrogram(slot, cfg.n_bins, cfg.frames(), rng);
            Ok(())
        };
        if self.spec.task == ModelTask::Embeddings {
            // Adjacent rows are independent augmented views of the same crop.
            view(samples.clone(), &mut rng)?;
        }
        view(samples, &mut rng)?;
        for start in starts.into_iter().skip(1) {
            let clip = self.sample(entry.recording, Some(start), &mut rng)?;
            view(clip, &mut rng)?;
        }
        debug_assert_eq!(slots.len(), 0);
        Ok(Example {
            sources,
            features,
            labels,
            events,
            frames,
        })
    }

    /// Deliver batches in shuffle order, even when individual files decode
    /// at different speeds. Dropping the receiver cancels a blocked producer.
    pub fn batches<'s, 'env>(
        &'env self,
        scope: &'s std::thread::Scope<'s, 'env>,
        order: &'env [usize],
        epoch: usize,
    ) -> impl Iterator<Item = Result<Batch<TensorData>>> + 's {
        let size = self.options.batch_size;
        let prefetch = self.options.prefetch;
        let chunks = order.chunks(size).enumerate();
        let queue = if prefetch == 0 || chunks.len() <= 1 {
            None
        } else {
            // Count the batch currently being prepared against the budget.
            let (send, receive) = std::sync::mpsc::sync_channel(prefetch.min(chunks.len()) - 1);
            let work = chunks.clone();
            scope.spawn(move || {
                for (i, ids) in work {
                    let batch = self.prepare_at(ids, epoch, i * size);
                    let failed = batch.is_err();
                    if send.send(batch).is_err() || failed {
                        break;
                    }
                }
            });
            Some(receive)
        };
        chunks.map(move |(i, ids)| match &queue {
            Some(receiver) => receiver.recv().context("training data worker stopped")?,
            None => self.prepare_at(ids, epoch, i * size),
        })
    }

    pub fn prepare(&self, ids: &[usize], epoch: usize) -> Result<Batch<TensorData>> {
        self.prepare_at(ids, epoch, 0)
    }

    fn prepare_at(&self, ids: &[usize], epoch: usize, offset: usize) -> Result<Batch<TensorData>> {
        if let Some(cache) = &self.cached {
            return Ok(cache.batch(self, ids));
        }
        // Preserve the original per-recording streams for ordinary shuffles.
        // Repeated draws need independent crops and augmentations, even when
        // the same recording starts consecutive batches.
        let stream = |i| {
            if self.balanced_draws == 0 {
                ids[i]
            } else {
                offset + i
            }
        };
        // Each worker writes its bag or pair directly in the final batch.
        let cfg = &self.spec.audio;
        let shape = [ids.len() * self.views, 1, cfg.n_bins, cfg.frames()];
        let width = self.views * cfg.n_bins * cfg.frames();
        let mut features = vec![0.; ids.len() * width];
        let slots = features.par_chunks_exact_mut(width);
        let mut rows = self.pool.install(|| {
            slots
                .zip_eq(ids)
                .enumerate()
                .map(|(i, (row, &id))| self.example_at(id, epoch, stream(i), row))
                .collect::<Result<Vec<_>>>()
        })?;
        let mixup = self.options.augment.mixup;
        if mixup > 0. {
            let mut rng = rng(self.options.seed, epoch, u64::MAX - 1 - stream(0) as u64);
            for [a, b] in rows.as_chunks_mut::<2>().0 {
                if rng.random_bool(f64::from(mixup)) {
                    let weight = rng.random_range(0.5..1.);
                    mix_pair(a.features, b.features, weight);
                    mix_pair(&mut a.labels, &mut b.labels, weight);
                }
            }
        }
        let targets = match self.spec.task {
            ModelTask::Classify | ModelTask::Tag => {
                let mut labels = Vec::with_capacity(ids.len() * self.spec.class_names.len());
                for row in &rows {
                    labels.extend_from_slice(&row.labels);
                }
                if self.warmup(epoch) {
                    Targets::Warmup {
                        labels,
                        sources: rows.into_iter().map(|row| row.sources).collect(),
                    }
                } else {
                    Targets::Labels(labels)
                }
            }
            ModelTask::Detect => Targets::Events(rows.into_iter().map(|row| row.events).collect()),
            ModelTask::Segment => Targets::Frames(
                rows.into_iter()
                    .map(|row| row.frames.context("missing segmentation labels"))
                    .collect::<Result<_>>()?,
            ),
            ModelTask::Embeddings => Targets::Pairs,
        };
        Ok(Batch {
            input: TensorData::new(features, shape),
            encoded: false,
            targets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Audio, ModelId, dataset::Dataset};

    fn demo(task: ModelTask) -> Result<(tempfile::TempDir, Dataset)> {
        let dir = tempfile::tempdir()?;
        let path = crate::dataset::demo(dir.path().join("clips"), task)?;
        Ok((dir, Dataset::load(path)?))
    }

    #[test]
    fn only_optional_crops_fall_back_when_disk_is_unavailable() -> Result<()> {
        let (_dir, data) = demo(ModelTask::Classify)?;
        let path = &data.train[0].path;
        let unavailable = || Err(std::io::Error::other("no temporary storage"));
        let mut budget = CropBudget::new(100_000);
        let (storage, info) = cache_pcm(
            path,
            16_000,
            &mut 0,
            0,
            Spill::Crop(&mut budget),
            None,
            unavailable,
        )?;
        assert!(matches!(storage, Storage::Source(n) if n == info.samples));
        assert_eq!(budget.free, 100_000);
        assert!(cache_pcm(path, 16_000, &mut 0, 0, Spill::Required, None, unavailable).is_err());
        Ok(())
    }

    #[test]
    fn oversized_crops_cannot_repeatedly_fill_the_disk_budget() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("long.wav");
        Audio::new(vec![0.1; 160_000], 16_000)?.write_wav(&path)?;
        let mut budget = CropBudget::new(100_000);
        for _ in 0..4 {
            let (storage, _) = cache_pcm(
                &path,
                16_000,
                &mut 0,
                0,
                Spill::Crop(&mut budget),
                None,
                NamedTempFile::new,
            )?;
            assert!(matches!(storage, Storage::Source(160_000)));
        }
        assert_eq!(budget.free, 100_000);
        assert!(budget.writes_left < 10_000);
        cache_pcm(
            &path,
            16_000,
            &mut 0,
            0,
            Spill::Crop(&mut budget),
            None,
            || panic!("retried a discarded prefix"),
        )?;
        Ok(())
    }

    #[test]
    fn random_crops_share_a_disk_budget_and_match_source_decoding() -> Result<()> {
        let (_dir, data) = demo(ModelTask::Tag)?;
        let mut spec = ModelSpec::new(ModelId::TinyCnn, data.task, data.class_names);
        spec.audio = data.audio.unwrap();
        let records = &data.train[..3];
        for (recording, n) in records.iter().zip([160_000, 160_000, 90_000]) {
            let samples = (0..n).map(|i| (i as f32 * 0.1).sin()).collect();
            Audio::new(samples, spec.audio.sample_rate)?.write_wav(&recording.path)?;
        }
        let options = TrainOptions {
            cache_mb: 0,
            crop_cache_mb: 1,
            workers: 1,
            ..Default::default()
        };
        let disabled = TrainOptions {
            crop_cache_mb: 0,
            ..options.clone()
        };
        let cached = Loader::new(records, &spec, &options)?;
        let streamed = Loader::new(records, &spec, &disabled)?;
        assert!(matches!(
            cached.storage.as_slice(),
            [Storage::Disk(..), Storage::Source(_), Storage::Disk(..)]
        ));
        assert!(
            streamed
                .storage
                .iter()
                .all(|s| matches!(s, Storage::Source(_)))
        );
        for epoch in 1..=3 {
            for i in 0..records.len() {
                assert_eq!(
                    cached.example(i, epoch)?.features,
                    streamed.example(i, epoch)?.features
                );
            }
        }
        Ok(())
    }

    #[test]
    fn background_takes_priority_over_optional_crop_storage() -> Result<()> {
        let (dir, data) = demo(ModelTask::Classify)?;
        let mut spec = ModelSpec::new(ModelId::TinyCnn, data.task, data.class_names);
        spec.audio = data.audio.unwrap();
        spec.audio.window_size = 0.16;
        spec.audio.stride = 0.16;
        let path = dir.path().join("noise.wav");
        // The background fits by itself but not alongside the training clip.
        Audio::new(vec![0.1; 260_000], 16_000)?.write_wav(&path)?;
        let mut options = TrainOptions {
            background: Some(path),
            cache_mb: 1,
            crop_cache_mb: 1,
            workers: 1,
            ..Default::default()
        };
        let records = &data.train[..1];
        let cached = Loader::new(records, &spec, &options)?;
        assert!(matches!(cached.background, Some(Storage::Memory(_))));
        assert!(matches!(cached.storage[0], Storage::Disk(..)));
        let expected = cached.example(0, 3)?.features;
        options.crop_cache_mb = 0;
        let direct = Loader::new(records, &spec, &options)?;
        assert!(matches!(direct.background, Some(Storage::Disk(..))));
        assert_eq!(direct.example(0, 3)?.features, expected);
        Ok(())
    }

    #[test]
    fn background_shares_the_pcm_budget_and_disk_replays_the_same_draws() -> Result<()> {
        let (dir, data) = demo(ModelTask::Classify)?;
        let mut spec = ModelSpec::new(ModelId::TinyCnn, data.task, data.class_names);
        spec.audio = data.audio.unwrap();
        let path = dir.path().join("noise.wav");
        let options = |cache_mb| TrainOptions {
            background: Some(path.clone()),
            cache_mb,
            crop_cache_mb: 0,
            workers: 1,
            ..Default::default()
        };
        // The larger resampled background fits in one MiB by itself but
        // shares that budget with a 5120-sample training recording.
        for (samples, disk_mb) in [(7, 0), (130_000, 1)] {
            let noise = (0..samples).map(|i| (i % 37) as f32 / 37. - 0.5).collect();
            Audio::new(noise, 8_000)?.write_wav(&path)?;
            let (cached, spilled) = (options(2), options(disk_mb));
            let memory = Loader::new(&data.train[..1], &spec, &cached)?;
            let disk = Loader::new(&data.train[..1], &spec, &spilled)?;
            assert!(matches!(memory.background, Some(Storage::Memory(_))));
            assert!(matches!(disk.background, Some(Storage::Disk(_, len)) if len == samples * 2));
            if disk_mb == 1 {
                assert_eq!(memory.remaining_pcm_mb, 0);
            }
            for epoch in 1..=12 {
                assert_eq!(
                    disk.example(0, epoch)?.features,
                    memory.example(0, epoch)?.features
                );
            }
        }
        Ok(())
    }

    #[test]
    fn warmup_keeps_source_ids_only_through_the_last_supervised_epoch() -> Result<()> {
        let (_dir, data) = demo(ModelTask::Classify)?;
        let spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Classify, data.class_names);
        let options = TrainOptions {
            self_distill_after: Some(2),
            augment: AugmentConfig::disabled(),
            workers: 1,
            ..Default::default()
        };
        let loader = Loader::new(&data.train[..2], &spec, &options)?;
        let Targets::Warmup { labels, sources } = loader.prepare(&[1, 0], 2)?.targets else {
            panic!("expected both warmup heads");
        };
        assert_eq!(sources, [vec![1], vec![0]]);
        let Targets::Labels(after) = loader.prepare(&[1, 0], 3)?.targets else {
            panic!("expected class labels after warmup");
        };
        assert_eq!(after, labels);
        Ok(())
    }

    #[test]
    fn embedding_batch_limit_accounts_for_both_views() {
        let spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Embeddings, vec![]);
        let cfg = &spec.audio;
        let options = TrainOptions {
            batch_size: isize::MAX as usize / size_of::<f32>() / cfg.n_bins / cfg.frames(),
            ..Default::default()
        };
        let error = Loader::new(&[], &spec, &options).err().unwrap();
        assert!(error.to_string().contains("maximum batch size"));
    }

    #[test]
    fn balancing_interpolates_between_shuffled_recordings_and_classes() -> Result<()> {
        let (_dir, mut data) = demo(ModelTask::Classify)?;
        let records = &mut data.train[..12];
        for (i, record) in records.iter_mut().enumerate() {
            record.labels = vec![usize::from(i == 0)];
        }
        data.class_names.push("unused".into());
        let spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Classify, data.class_names);
        let order = |balance, seed, epoch| -> Result<_> {
            let options = TrainOptions {
                balance,
                seed,
                workers: 1,
                ..Default::default()
            };
            Ok(Loader::new(records, &spec, &options)?.order(epoch))
        };
        let mut original: Vec<_> = (0..records.len()).collect();
        original.shuffle(&mut rng(42, 3, u64::MAX));
        assert_eq!(order(0., 42, 3)?, original);
        let half = order(0.5, 42, 3)?;
        assert_eq!(half.len(), records.len());
        // Three minority draws plus possibly its original shuffled slot.
        assert!((3..=4).contains(&half.iter().filter(|&&id| id == 0).count()));
        let full = order(1., 42, 3)?;
        assert_eq!(full.len(), records.len());
        assert!(full.as_chunks::<2>().0.iter().all(|pair| pair.contains(&0)));
        assert_eq!(full.iter().filter(|&&id| id == 0).count(), 6);
        assert_eq!(full, order(1., 42, 3)?);
        assert_ne!(full, order(1., 43, 3)?);
        assert_ne!(full, order(1., 42, 4)?);
        Ok(())
    }

    #[test]
    fn balanced_tags_keep_background_and_independent_reproducible_draws() -> Result<()> {
        let (_dir, mut data) = demo(ModelTask::Tag)?;
        let records = &mut data.train[..12];
        for record in records.iter_mut() {
            record.labels.clear();
        }
        records[0].labels = vec![0, 1];
        let mut spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Tag, data.class_names);
        spec.audio = data.audio.unwrap();
        let run = |batch_size, workers, prefetch| -> Result<_> {
            let options = TrainOptions {
                balance: 1.,
                workers,
                batch_size,
                prefetch,
                ..Default::default()
            };
            let loader = Loader::new(records, &spec, &options)?;
            let order = loader.order(7);
            let mut positive = Vec::new();
            std::thread::scope(|scope| -> Result<()> {
                let mut ids = order.iter();
                for batch in loader.batches(scope, &order, 7) {
                    let batch = batch?;
                    let features = batch.input.try_to_vec::<f32>()?;
                    let width = spec.audio.n_bins * spec.audio.frames();
                    let Targets::Labels(values) = batch.targets else {
                        panic!("expected tags")
                    };
                    for (row, &labels) in
                        features.chunks_exact(width).zip(values.as_chunks::<2>().0)
                    {
                        if ids.next() == Some(&0) {
                            assert_eq!(labels, [1., 1.]);
                            positive.push(row.to_vec());
                        } else {
                            assert_eq!(labels, [0., 0.]);
                        }
                    }
                }
                assert!(ids.next().is_none());
                Ok(())
            })?;
            Ok(positive)
        };
        // Two positive buckets sharing one clip, and a background bucket.
        let draws = run(1, 1, 0)?;
        assert_eq!(draws.len(), 8);
        assert!(draws.windows(2).all(|window| window[0] != window[1]));
        assert!(draws == run(5, 3, 2)?);

        for record in records.iter_mut() {
            record.labels = vec![0, 1];
        }
        let options = TrainOptions {
            balance: 1.,
            workers: 1,
            ..Default::default()
        };
        let order = Loader::new(records, &spec, &options)?.order(7);
        assert!(
            order
                .as_chunks::<2>()
                .0
                .iter()
                .any(|pair| pair[0] != pair[1])
        );
        Ok(())
    }

    fn overlay_options() -> TrainOptions {
        TrainOptions {
            augment: AugmentConfig {
                overlay: 1.,
                ..AugmentConfig::disabled()
            },
            workers: 1,
            ..TrainOptions::default()
        }
    }

    #[test]
    fn overlay_blends_every_crop_before_the_frontend_and_keeps_both_tags() -> Result<()> {
        let (_dir, dataset) = demo(ModelTask::Tag)?;
        let records = &dataset.train[..2];
        let mut spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Tag, dataset.class_names);
        spec.audio = dataset.audio.unwrap();
        spec.audio.window_size = 0.08;
        spec.audio.stride = 0.08;
        let mut options = overlay_options();
        options.bag_size = 4;
        let mut signal = Audio::from_file(&records[0].path)?.samples;
        let other = Audio::from_file(&records[1].path)?.samples;
        let (_, weight) = options
            .augment
            .overlay_pair(0, 2, &mut rng(options.seed, 3, 0))
            .unwrap();
        blend(&mut signal, &other, weight);
        let frontend = Frontend::new(spec.audio.clone())?;
        let mut expected = Vec::new();
        for clip in signal.chunks_exact(spec.audio.window_samples()) {
            expected.extend(frontend.extract(clip)?);
        }
        for cache_mb in [0, 1] {
            options.cache_mb = cache_mb;
            let example = Loader::new(records, &spec, &options)?.example(0, 3)?;
            assert_eq!(example.labels, [1., 1.]);
            assert_eq!(example.features, expected);
        }
        Ok(())
    }

    #[test]
    fn mixed_bags_match_serial_draws_and_preserve_the_unpaired_row() -> Result<()> {
        let (_dir, data) = demo(ModelTask::Tag)?;
        let mut spec = ModelSpec::new(ModelId::TinyCnn, data.task, data.class_names);
        spec.audio = data.audio.unwrap();
        spec.audio.window_size = 0.08;
        spec.audio.stride = 0.08;
        let mut options = TrainOptions {
            workers: 2,
            bag_size: 3,
            ..Default::default()
        };
        options.augment.mixup = 1.;
        let loader = Loader::new(&data.train[..3], &spec, &options)?;
        let order = [2, 0, 1];
        let [a, b, c] = order.map(|id| loader.example(id, 3).unwrap());
        let mut random = rng(options.seed, 3, u64::MAX - 1 - order[0] as u64);
        assert!(random.random_bool(1.));
        let weight = random.random_range(0.5..1.);
        let expected = |mut a: Vec<f32>, mut b: Vec<f32>, c: Vec<f32>| {
            let first = a.clone();
            blend(&mut a, &b, weight);
            blend(&mut b, &first, weight);
            [a, b, c].concat()
        };
        let batch = loader.prepare(&order, 3)?;
        let Targets::Labels(labels) = batch.targets else {
            panic!("missing tags")
        };
        assert_eq!(labels, expected(a.labels, b.labels, c.labels));
        assert_eq!(
            batch.input.try_to_vec::<f32>()?,
            expected(a.features, b.features, c.features)
        );
        Ok(())
    }

    #[test]
    fn dense_tiles_keep_half_open_events_on_the_sample_grid() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("audio.wav");
        Audio::new(vec![0.; 36_000], 16_000)?.write_wav(&path)?;
        let interval = |start_time, end_time| Interval {
            class_id: 0,
            start_time,
            end_time,
        };
        let mut record = Recording {
            path,
            labels: vec![0],
            intervals: vec![
                interval(1.68, 1.76),
                interval(1.76, 1.84),
                interval(2.08, 2.16),
            ],
            events: vec![],
        };
        let options = TrainOptions {
            augment: AugmentConfig::disabled(),
            workers: 1,
            ..TrainOptions::default()
        };
        let mut spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Segment, vec!["a".into()]);
        spec.audio.window_size = 0.32;
        spec.audio.stride = 0.16;
        // The eleventh stride begins at 1.76 s. Both neighboring events
        // touch the tile and the middle one fills only its first frame.
        let records = std::slice::from_ref(&record);
        let loader = Loader::new(records, &spec, &options)?;
        let labels = loader.example(11, 1)?.frames.unwrap();
        assert_eq!(labels.intervals, [interval(0., 0.08)]);
        // Preserve annotations narrower than one sample.
        let tile = loader.tile(&loader.entries[11]);
        let fine = tile.clip(interval(1.840023, 1.840029)).unwrap();
        assert!(fine.start_time > 0.08 && fine.end_time > fine.start_time);
        drop(loader);
        spec.task = ModelTask::Detect;
        record.events = record
            .intervals
            .drain(..)
            .map(|event| Event {
                class_id: event.class_id,
                start_time: event.start_time,
                end_time: event.end_time,
                low_freq: 300.,
                high_freq: 2_000.,
            })
            .collect();
        let events = Loader::new(&[record], &spec, &options)?
            .example(11, 1)?
            .events;
        assert_eq!(events.len(), 1);
        assert_eq!(Interval::from(events[0]), interval(0., 0.08));
        Ok(())
    }

    #[test]
    fn overlay_tracks_both_tile_origins_and_only_masks_the_shared_padding() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let record = |class_id, samples, times: &[f32]| -> Result<Recording> {
            let path = dir.path().join(format!("{class_id}.wav"));
            Audio::new(vec![0.1; samples], 16000)?.write_wav(&path)?;
            let events = times
                .iter()
                .map(|&start_time| Event {
                    class_id,
                    start_time,
                    end_time: start_time + 0.0625,
                    low_freq: 400.,
                    high_freq: 2000.,
                })
                .collect();
            Ok(Recording {
                path,
                labels: vec![class_id],
                events,
                intervals: vec![],
            })
        };
        let records = [record(0, 44000, &[2.25])?, record(1, 6000, &[0.125, 0.25])?];
        let mut timed = records.clone();
        for record in &mut timed {
            record.intervals = record.events.drain(..).map(Interval::from).collect();
        }
        let mut spec = ModelSpec::new(
            ModelId::TinyCnn,
            ModelTask::Detect,
            vec!["a".into(), "b".into()],
        );
        spec.audio.stride = 1.;
        let mut options = overlay_options();
        for speed in [0., 0.15] {
            options.augment.speed = speed;
            options.augment.shift = speed;
            spec.task = ModelTask::Detect;
            let loader = Loader::with_limit(&records, &spec, &options, 2)?;
            assert_eq!(loader.spans, [(1, 0), (0, 32000)]);
            let boxes = loader.example(0, 1)?;
            drop(loader);
            spec.task = ModelTask::Segment;
            let segments = Loader::with_limit(&timed, &spec, &options, 2)?.example(0, 1)?;
            assert_eq!(segments.features, boxes.features);
            let frames = segments.frames.unwrap();
            let intervals = boxes
                .events
                .into_iter()
                .map(Interval::from)
                .collect::<Vec<_>>();
            assert_eq!(frames.intervals, intervals);
            assert_eq!(intervals.len(), 3);
            if speed == 0. {
                assert_eq!(frames.valid, [0., 0.75]);
                assert_eq!(intervals[2].class_id, 0);
                assert_eq!(intervals[2].start_time, 0.25);
            }
        }
        Ok(())
    }

    #[test]
    fn tag_bags_cover_short_recordings_and_stratify_long_ones() {
        let mut random = rng(42, 0, 0);
        assert_eq!(bag_starts(5, 10, 4, &mut random), [0; 4]);
        assert_eq!(bag_starts(37, 10, 4, &mut random), [0, 9, 18, 27]);
        assert_eq!(bag_starts(40, 10, 4, &mut random), [0, 10, 20, 30]);
        let starts = bag_starts(123, 10, 4, &mut random);
        assert_eq!(starts, bag_starts(123, 10, 4, &mut rng(42, 0, 0)));
        for (start, interval) in starts.into_iter().zip([0..31, 31..62, 62..93, 93..123]) {
            assert!(start >= interval.start && start + 10 <= interval.end);
        }
    }

    #[test]
    fn speed_respects_detector_bands_weak_labels_and_independent_views() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tone.wav");
        let samples = (0..16000).map(|i| (i as f32 * 0.75).sin()).collect();
        Audio::new(samples, 16000)?.write_wav(&path)?;
        let band = Event {
            class_id: 0,
            start_time: 0.1,
            end_time: 0.8,
            low_freq: 1000.,
            high_freq: 4000.,
        };
        let rec = Recording {
            path,
            labels: vec![0],
            intervals: Vec::new(),
            events: vec![
                band,
                Event {
                    high_freq: 1001.,
                    ..band
                },
                Event {
                    low_freq: 3999.,
                    ..band
                },
            ],
        };
        let records = [rec.clone(), rec];
        let options = TrainOptions {
            augment: AugmentConfig {
                speed: 0.4,
                ..AugmentConfig::disabled()
            },
            workers: 1,
            ..TrainOptions::default()
        };
        let mut spec = ModelSpec::new(
            ModelId::TinyCnn,
            ModelTask::Detect,
            vec!["a".into(), "b".into()],
        );
        spec.audio.f_min = band.low_freq;
        spec.audio.f_max = Some(band.high_freq);
        let events = Loader::new(&records, &spec, &options)?
            .example(0, 1)?
            .events;
        // One of the thin edge bands moves outside the analysis range.
        assert_eq!(events.len(), 2);
        for event in events {
            event.validate()?;
            assert!(event.low_freq >= band.low_freq && event.high_freq <= band.high_freq);
        }
        for task in [ModelTask::Classify, ModelTask::Tag] {
            spec.task = task;
            let example = Loader::new(&records, &spec, &options)?.example(0, 1)?;
            assert_eq!(example.labels, [1., 0.]);
            assert!(example.events.is_empty());
        }
        spec.task = ModelTask::Embeddings;
        spec.class_names.clear();
        let loader = Loader::new(&records, &spec, &options)?;
        let views = loader.example(0, 1)?.features;
        let (first, second) = views.split_at(spec.audio.n_bins * spec.audio.frames());
        assert_ne!(first, second);
        assert_eq!(views, loader.example(0, 1)?.features);
        Ok(())
    }
}
