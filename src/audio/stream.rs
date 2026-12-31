//! Packet-independent FFT resampling and overlapping model windows.

use anyhow::{Context, ensure};
use rubato::{FftFixedInOut, Resampler};

use super::{Audio, AudioSource, Result, Windows, validate_mono, validate_window};

/// Counts from actual decoded frames, including a resampler's trimmed tail.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioInfo {
    /// Original sample rate in Hz.
    pub source_rate: u32,
    /// Number of mono samples at the original rate.
    pub source_samples: usize,
    /// Output sample rate in Hz.
    pub sample_rate: u32,
    /// Number of output samples, excluding window padding.
    pub samples: usize,
}

impl AudioInfo {
    /// Exact recording duration in seconds before output sample rounding.
    pub fn duration(&self) -> f64 {
        self.source_samples as f64 / f64::from(self.source_rate)
    }

    fn emit(
        &mut self,
        samples: &[f32],
        visit: &mut impl FnMut(&[f32], Self) -> Result<()>,
    ) -> Result<()> {
        if !samples.is_empty() {
            self.samples = self
                .samples
                .checked_add(samples.len())
                .context("audio is too long")?;
            visit(samples, *self)?;
        }
        Ok(())
    }
}

/// A borrowed model input and its position in the original recording.
#[derive(Clone, Copy, Debug)]
pub struct StreamWindow<'a> {
    /// Mono samples at the requested rate, including any right padding.
    pub samples: &'a [f32],
    /// Start index in the resampled signal.
    pub start_sample: usize,
    /// Number of real samples at the requested rate.
    pub valid_samples: usize,
    /// True for the last window, even when it needs no padding.
    pub is_last: bool,
    /// Start in seconds.
    pub start_time: f32,
    /// End in seconds, clipped to the original duration.
    pub end_time: f32,
    /// Original sample rate in Hz, useful for bounding frequency predictions.
    pub source_rate: u32,
}

impl<'a> StreamWindow<'a> {
    fn new(samples: &'a [f32], start: usize, valid: usize, info: AudioInfo) -> Self {
        let seconds = |sample: usize| (sample as f64 / f64::from(info.sample_rate)) as f32;
        let is_last = start + valid == info.samples;
        let mut end_time = seconds(start + valid);
        if is_last {
            end_time = end_time.min(info.duration() as f32);
        }
        Self {
            samples,
            start_sample: start,
            valid_samples: valid,
            is_last,
            // A short tail can be narrower than one f32 step. Keep a positive
            // interval for search indexes without extending the recording.
            start_time: seconds(start).min(end_time.next_down()),
            end_time,
            source_rate: info.source_rate,
        }
    }
}

#[test]
fn one_sample_tails_keep_a_positive_interval_on_long_recordings() {
    for start in [19_200_000, 57_600_000] {
        let info = AudioInfo {
            source_rate: 16_000,
            sample_rate: 16_000,
            source_samples: start + 1,
            samples: start + 1,
        };
        let window = StreamWindow::new(&[0.], start, 1, info);
        assert_eq!(window.start_sample, start);
        assert!(window.start_time < window.end_time);
        assert_eq!(window.end_time, info.duration() as f32);
    }
}

impl AudioSource<'_> {
    /// Validate the complete recording and count frames without storing PCM.
    pub fn inspect(self) -> Result<AudioInfo> {
        self.stream(None, |_, _| Ok(()))
    }

    /// Visit successive blocks of mono samples without storing the recording.
    ///
    /// Blocks can vary in length and have no overlap or extra padding. Returning
    /// an error from the visitor stops decoding immediately. The final counts
    /// come from the decoder, independent of container duration estimates.
    pub fn visit_samples(
        self,
        sample_rate: u32,
        mut visit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<AudioInfo> {
        self.stream(Some(sample_rate), |block, _| visit(block))
    }

    /// Decode, resample and visit the same windows as [`Audio::windows`].
    ///
    /// The two lengths are in samples at `sample_rate`. File input retains
    /// only the decoder, resampler and rolling window buffers. Visitor errors
    /// stop the stream immediately.
    pub fn visit_windows(
        self,
        sample_rate: u32,
        window_samples: usize,
        stride_samples: usize,
        mut visit: impl FnMut(StreamWindow<'_>) -> Result<()>,
    ) -> Result<AudioInfo> {
        let pcm = match &self {
            Self::Audio(audio) if audio.sample_rate == sample_rate => {
                Some(audio.samples.as_slice())
            }
            Self::Samples(samples, rate) if *rate == sample_rate => Some(*samples),
            _ => None,
        };
        if let Some(samples) = pcm {
            validate_mono(samples, sample_rate)?;
            let info = AudioInfo {
                sample_rate,
                source_rate: sample_rate,
                samples: samples.len(),
                source_samples: samples.len(),
            };
            for w in Windows::new(samples, window_samples, stride_samples)? {
                visit(StreamWindow::new(
                    &w.samples,
                    w.start_sample,
                    w.valid_samples,
                    info,
                ))?;
            }
            return Ok(info);
        }

        validate_window(window_samples, stride_samples)?;
        let mut buffer = Vec::new();
        let mut offset = 0;
        let mut start = 0;
        let info = self.stream(Some(sample_rate), |block, info| {
            buffer.try_reserve(block.len())?;
            buffer.extend_from_slice(block);
            // Keep one sample of lookahead to distinguish the final window
            // when the resampler rounds up to an exact window boundary.
            while buffer.len() - offset > window_samples {
                let samples = &buffer[offset..offset + window_samples];
                visit(StreamWindow::new(samples, start, window_samples, info))?;
                start += stride_samples;
                offset += stride_samples;
            }
            // Amortize compaction over a full window even with short strides.
            if offset >= window_samples {
                buffer.drain(..offset);
                offset = 0;
            }
            Ok(())
        })?;
        let valid = buffer.len() - offset;
        // The lookahead guarantees at least one new sample in this window.
        buffer.try_reserve_exact(window_samples - valid)?;
        buffer.resize(offset + window_samples, 0.0);
        visit(StreamWindow::new(&buffer[offset..], start, valid, info))?;
        Ok(info)
    }

    pub(super) fn collect_pcm(self, rate: Option<u32>) -> Result<Audio> {
        let mut samples = Vec::new();
        let info = self.stream(rate, |block, _| {
            samples.try_reserve(block.len())?;
            samples.extend_from_slice(block);
            Ok(())
        })?;
        Ok(Audio {
            samples,
            sample_rate: info.sample_rate,
        })
    }

    pub(crate) fn stream(
        self,
        target: Option<u32>,
        mut visit: impl FnMut(&[f32], AudioInfo) -> Result<()>,
    ) -> Result<AudioInfo> {
        ensure!(target != Some(0), "target sample rate must be positive");
        let mut info = AudioInfo::default();
        let mut converter = None;
        self.decode_chunks(|mut samples, rate| {
            if info.source_rate == 0 {
                info.source_rate = rate;
                info.sample_rate = target.unwrap_or(rate);
                if rate != info.sample_rate {
                    converter = Some(Converter::new(rate as usize, info.sample_rate as usize)?);
                }
            }
            info.source_samples = info
                .source_samples
                .checked_add(samples.len())
                .context("audio is too long")?;
            if let Some(c) = &mut converter {
                while !samples.is_empty() {
                    let take = samples.len().min(c.frames - c.input.len());
                    c.input.extend_from_slice(&samples[..take]);
                    samples = &samples[take..];
                    if c.input.len() == c.frames {
                        info.emit(c.process(usize::MAX)?, &mut visit)?;
                    }
                }
                Ok(())
            } else {
                info.emit(samples, &mut visit)
            }
        })?;
        if let Some(mut c) = converter {
            let length = usize::try_from(
                (info.source_samples as u128 * u128::from(info.sample_rate))
                    .div_ceil(u128::from(info.source_rate)),
            )?;
            // Pad a partial block and flush the filter delay. An exact input
            // block boundary can still require an additional silent block.
            while info.samples < length {
                c.input.resize(c.frames, 0.0);
                info.emit(c.process(length - info.samples)?, &mut visit)?;
            }
            c.recycle();
        }
        Ok(info)
    }
}

struct Converter {
    rates: (usize, usize),
    resampler: FftFixedInOut<f32>,
    frames: usize,
    delay: usize,
    input: Vec<f32>,
    output: Vec<Vec<f32>>,
}

// Short clips often cost more to plan than to resample. Keep one small plan
// per decoding thread. Take it out of the slot while visiting user callbacks
// so nested decoders can use a separate filter state.
thread_local! {
    static LAST_CONVERTER: std::cell::Cell<Option<Converter>> = const { std::cell::Cell::new(None) };
}

impl Converter {
    fn new(source: usize, target: usize) -> Result<Self> {
        let rates = (source, target);
        if let Some(mut cached) = LAST_CONVERTER.take().filter(|c| c.rates == rates) {
            cached.resampler.reset();
            cached.delay = cached.resampler.output_delay();
            cached.input.clear();
            return Ok(cached);
        }
        // At least 512 samples at the lower rate. Rubato rounds this up to
        // whole periods of the rational ratio. Bound the scratch space even
        // if a damaged header reports an extreme sample rate.
        ensure!(source.max(target) <= 2_000_000, "sample rate exceeds 2 MHz");
        let block = 512 * source.div_ceil(target);
        ensure!(
            block <= 2_000_000 && target.div_ceil(source) <= 4096,
            "unsupported resampling ratio"
        );
        let resampler = FftFixedInOut::<f32>::new(source, target, block, 1)?;
        let frames = resampler.input_frames_next();
        Ok(Self {
            rates,
            frames,
            delay: resampler.output_delay(),
            input: Vec::with_capacity(frames),
            output: resampler.output_buffer_allocate(true),
            resampler,
        })
    }

    fn recycle(self) {
        if self.frames.max(self.resampler.output_frames_max()) <= 4096 {
            LAST_CONVERTER.set(Some(self));
        }
    }

    fn process(&mut self, remaining: usize) -> Result<&[f32]> {
        let (_, count) =
            self.resampler
                .process_into_buffer(&[&self.input], &mut self.output, None)?;
        self.input.clear();
        let skip = self.delay.min(count);
        self.delay -= skip;
        let keep = (count - skip).min(remaining);
        let result = &self.output[0][skip..skip + keep];
        ensure!(
            result.iter().all(|v| v.is_finite()),
            "non-finite resampled value"
        );
        Ok(result)
    }
}
