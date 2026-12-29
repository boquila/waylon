//! Decode recordings into mono PCM, resample, and iterate over fixed-length windows.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use anyhow::ensure;

use crate::Result;

mod decode;
mod stream;

pub use stream::{AudioInfo, StreamWindow};

pub(crate) const MAX_WAV_SAMPLES: usize = (u32::MAX as usize - 128) / 4;

pub(crate) fn create_wav(
    path: &Path,
    sample_rate: u32,
) -> Result<hound::WavWriter<std::io::BufWriter<std::fs::File>>> {
    ensure!(sample_rate <= u32::MAX / 4, "WAV byte rate overflows");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    Ok(hound::WavWriter::create(path, spec)?)
}

/// File extensions considered when scanning directories. Actual decoding probes the content.
pub const AUDIO_EXTENSIONS: &[&str] = &[
    "wav", "wave", "flac", "mp3", "ogg", "oga", "m4a", "aac", "aif", "aiff",
];

/// Return whether a path has a recognized audio extension, ignoring ASCII case.
pub fn is_audio_path(path: impl AsRef<Path>) -> bool {
    path.as_ref()
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| AUDIO_EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

/// Mono PCM with one finite floating-point sample per time step.
///
/// Full scale is 1.0. Decoding averages channels and preserves signal level.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    /// Wrap decoded mono samples at the given rate in Hz.
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Result<Self> {
        let audio = Self {
            samples,
            sample_rate,
        };
        audio.validate()?;
        Ok(audio)
    }

    /// Check raw sample data, including buffers modified by the caller.
    pub fn validate(&self) -> Result<()> {
        validate_mono(&self.samples, self.sample_rate)
    }

    /// Decode the first supported audio track of a recording.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        AudioSource::from(path.as_ref())
            .decode()
            .map(Cow::into_owned)
    }

    /// Decode a complete encoded recording held in memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        AudioSource::from(bytes).decode().map(Cow::into_owned)
    }

    /// Decode owned encoded bytes without an additional copy.
    pub fn from_vec(bytes: Vec<u8>) -> Result<Self> {
        AudioSource::from(bytes).decode().map(Cow::into_owned)
    }

    /// Write floating-point mono WAV, replacing the contents of the destination.
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        ensure!(
            self.samples.len() <= MAX_WAV_SAMPLES,
            "audio exceeds WAV size limit"
        );
        let mut writer = create_wav(path.as_ref(), self.sample_rate)?;
        for &sample in &self.samples {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
        Ok(())
    }

    /// Duration in seconds.
    pub fn duration(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate)
    }

    /// Anti-aliased FFT resampling with delay compensation.
    ///
    /// The output has `ceil(input_samples * target_rate / input_rate)` samples,
    /// including the end of recordings shorter than one resampler block.
    pub fn resample(&self, target_rate: u32) -> Result<Self> {
        AudioSource::from(self).collect_pcm(Some(target_rate))
    }

    /// Cover a recording with windows spaced by `stride_samples`.
    ///
    /// Only the last window may need right padding. The iterator stops as soon as
    /// the last real sample is covered, including when windows overlap.
    pub fn windows(&self, window_samples: usize, stride_samples: usize) -> Result<Windows<'_>> {
        Windows::new(&self.samples, window_samples, stride_samples)
    }
}

fn validate_mono(samples: &[f32], sample_rate: u32) -> Result<()> {
    ensure!(sample_rate > 0, "sample rate must be positive");
    ensure!(!samples.is_empty(), "audio has no samples");
    ensure!(
        samples.iter().all(|x| x.is_finite()),
        "audio contains a non-finite sample"
    );
    Ok(())
}

impl<'a> Windows<'a> {
    fn new(samples: &'a [f32], window_samples: usize, stride_samples: usize) -> Result<Self> {
        validate_window(window_samples, stride_samples)?;
        ensure!(!samples.is_empty(), "audio has no samples");
        Ok(Windows {
            samples,
            window_samples,
            stride_samples,
            next: 0,
            remaining: 1 + samples
                .len()
                .saturating_sub(window_samples)
                .div_ceil(stride_samples),
        })
    }
}

pub(crate) fn validate_window(window_samples: usize, stride_samples: usize) -> Result<()> {
    ensure!(window_samples > 0, "window size must be positive");
    ensure!(
        (1..=window_samples).contains(&stride_samples),
        "stride must be between 1 and the window size"
    );
    ensure!(
        window_samples <= isize::MAX as usize / size_of::<f32>(),
        "window size overflows"
    );
    Ok(())
}

/// One fixed-size window. Only a padded tail requires its own allocation.
#[derive(Debug)]
pub struct Window<'a> {
    /// Index of the first sample in the recording.
    pub start_sample: usize,
    /// Number of real samples, excluding padding.
    pub valid_samples: usize,
    /// Samples including any right padding.
    pub samples: Cow<'a, [f32]>,
}

/// Iterator returned by [`Audio::windows`].
#[derive(Debug)]
pub struct Windows<'a> {
    samples: &'a [f32],
    window_samples: usize,
    stride_samples: usize,
    next: usize,
    remaining: usize,
}

impl<'a> Iterator for Windows<'a> {
    type Item = Window<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let start_sample = self.next;
        self.next += self.stride_samples;
        self.remaining -= 1;
        let valid_samples = self.window_samples.min(self.samples.len() - start_sample);
        let slice = &self.samples[start_sample..start_sample + valid_samples];
        let samples = if valid_samples == self.window_samples {
            Cow::Borrowed(slice)
        } else {
            let mut padded = vec![0.0; self.window_samples];
            padded[..valid_samples].copy_from_slice(slice);
            Cow::Owned(padded)
        };
        Some(Window {
            start_sample,
            valid_samples,
            samples,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for Windows<'_> {}
impl std::iter::FusedIterator for Windows<'_> {}

/// An input recording held as a path, encoded bytes, or mono PCM.
pub enum AudioSource<'a> {
    Path(Cow<'a, Path>),
    Audio(Cow<'a, Audio>),
    Encoded(Cow<'a, [u8]>),
    /// Borrowed, decoded mono PCM and sample rate in Hz.
    Samples(&'a [f32], u32),
}

impl<'a> AudioSource<'a> {
    /// Borrow a mono buffer for inference without copying the recording.
    /// A pair of samples and sample rate works anywhere a path does.
    ///
    /// ```no_run
    /// # fn predict(samples: &[f32]) -> waylon::Result<()> {
    /// let model = waylon::Model::new("model.bpk")?;
    /// let prediction = model.inference((samples, 16_000))?;
    /// # Ok(()) }
    /// ```
    pub fn mono(samples: &'a [f32], sample_rate: u32) -> Self {
        Self::Samples(samples, sample_rate)
    }

    /// Decode once. A borrowed [`Audio`] stays borrowed. Use
    /// [`Self::visit_windows`] for zero-copy access to full PCM windows.
    pub fn decode(self) -> Result<Cow<'a, Audio>> {
        match self {
            Self::Audio(audio) => {
                audio.validate()?;
                Ok(audio)
            }
            other => Ok(Cow::Owned(other.collect_pcm(None)?)),
        }
    }
}

impl<'a, S: AsRef<[f32]> + ?Sized> From<(&'a S, u32)> for AudioSource<'a> {
    fn from((samples, rate): (&'a S, u32)) -> Self {
        Self::mono(samples.as_ref(), rate)
    }
}

impl From<(Vec<f32>, u32)> for AudioSource<'static> {
    fn from((samples, sample_rate): (Vec<f32>, u32)) -> Self {
        Self::from(Audio {
            samples,
            sample_rate,
        })
    }
}

impl<'a> From<&'a Audio> for AudioSource<'a> {
    fn from(audio: &'a Audio) -> Self {
        Self::Audio(Cow::Borrowed(audio))
    }
}

impl From<Audio> for AudioSource<'static> {
    fn from(audio: Audio) -> Self {
        Self::Audio(Cow::Owned(audio))
    }
}

impl<'a> From<&'a Path> for AudioSource<'a> {
    fn from(path: &'a Path) -> Self {
        Self::Path(Cow::Borrowed(path))
    }
}

impl<'a> From<&'a PathBuf> for AudioSource<'a> {
    fn from(path: &'a PathBuf) -> Self {
        path.as_path().into()
    }
}

impl From<PathBuf> for AudioSource<'static> {
    fn from(path: PathBuf) -> Self {
        Self::Path(Cow::Owned(path))
    }
}

impl<'a> From<&'a str> for AudioSource<'a> {
    fn from(path: &'a str) -> Self {
        Path::new(path).into()
    }
}

impl<'a> From<&'a String> for AudioSource<'a> {
    fn from(path: &'a String) -> Self {
        Path::new(path).into()
    }
}

impl From<String> for AudioSource<'static> {
    fn from(path: String) -> Self {
        PathBuf::from(path).into()
    }
}

impl<'a> From<&'a [u8]> for AudioSource<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        Self::Encoded(Cow::Borrowed(bytes))
    }
}

impl<'a> From<&'a Vec<u8>> for AudioSource<'a> {
    fn from(bytes: &'a Vec<u8>) -> Self {
        bytes.as_slice().into()
    }
}

impl<'a, const N: usize> From<&'a [u8; N]> for AudioSource<'a> {
    fn from(bytes: &'a [u8; N]) -> Self {
        bytes.as_slice().into()
    }
}

impl From<Vec<u8>> for AudioSource<'static> {
    fn from(bytes: Vec<u8>) -> Self {
        Self::Encoded(Cow::Owned(bytes))
    }
}
