# Audio and spectrograms

Waylon uses one audio configuration for training, validation and inference. The
Burnpack stores this configuration with the weights and ordered class names.
For a first classifier, keep the default settings and use short, labeled clips.
Choose a higher sample rate before training if the signal of interest extends
beyond 8 kHz.

## Decode a recording

`Audio::from_file` and `Audio::from_bytes` decode WAV, FLAC, MP3, Vorbis in Ogg,
AAC in ADTS or M4A, ALAC in M4A, and AIFF using Symphonia. A file extension is
only a hint. For example, an Ogg file containing Opus needs conversion. Some
lossy formats include encoder padding, so use lossless recordings for precise
onset labels.

Each recording becomes a mono vector of finite `f32` samples at its original
sample rate. The decoder averages channels. Opposite-polarity channels can
cancel, so separate microphones before training if channel identity matters.
Waylon preserves amplitude. Keep manually supplied PCM near full scale
(`-1.0` to `1.0`). Convert signed 16-bit integers by dividing by 32,768.

The high-level `Model::inference` API handles decoding and resampling. Use the
lower-level API to examine features directly.

```rust,no_run
use waylon::{Audio, AudioConfig, Frontend};

fn main() -> waylon::Result<()> {
    let config = AudioConfig::default();
    let frontend = Frontend::new(config.clone())?;
    let audio = Audio::from_file("clip.wav")?.resample(config.sample_rate)?;
    for window in audio.windows(config.window_samples(), config.stride_samples())? {
        let features = frontend.extract(&window.samples)?;
        assert_eq!(features.len(), config.n_bins * config.frames());
        let start = window.start_sample as f64 / f64::from(config.sample_rate);
        let end = start + window.valid_samples as f64 / f64::from(config.sample_rate);
        println!("{start:.3}–{end:.3} s");
    }
    Ok(())
}
```

Resampling uses a band-limited FFT filter and compensates for its delay. The
output length rounds up to the nearest sample. Resampling a 48 kHz recording
to 16 kHz removes frequencies above 8 kHz. Upsampling cannot recover them.

## Process a long recording

Pass a path directly to `Model::inference` to process audio in windows.
The decoder reads successive packets and carries the resampling filter
state across packet boundaries. The frontend receives the same samples
as decoding and resampling the complete file. Only the final window can
contain right padding, and its end time stays within the source duration.
The returned predictions still take space proportional to their number.
For long classification or tagging jobs, `Predictor::visit_scores` sends
each score vector to a callback.

Use `AudioSource::visit_windows` when you need the PCM or spectrogram of
each window. The callback borrows the samples for one call. Returning an
error stops decoding.

```rust,no_run
use waylon::{AudioConfig, AudioSource, Frontend};

fn main() -> waylon::Result<()> {
    let c = AudioConfig::default();
    let frontend = Frontend::new(c.clone())?;
    let info = AudioSource::from("long.wav").visit_windows(
        c.sample_rate, c.window_samples(), c.stride_samples(), |w| {
            let features = frontend.extract(w.samples)?;
            println!("{:.3}–{:.3} s, {} values", w.start_time, w.end_time, features.len());
            Ok(())
        },
    )?;
    println!("{:.3} seconds at {} Hz", info.duration(), info.source_rate);
    Ok(())
}
```

`AudioSource::inspect()` validates a full recording and reports its actual
sample count. `visit_samples(rate, callback)` yields consecutive blocks of
mono PCM without overlap or window padding. Both return `AudioInfo`, including
input and output rates and sample counts. File paths and owned `Vec<u8>`
inputs need no copy of the encoded file. On native targets, large borrowed
byte slices use a scoped reader thread to feed the decoder one block at a
time. Smaller slices up to 1 MiB and borrowed bytes on WebAssembly are copied.

## Choose a window and frequency range

| Dataset `audio` field | Default | Effect |
|---|---:|---|
| `sample_rate` | 16000 | Rate in Hz after resampling. The highest available frequency is half this number. |
| `window_size` | 1.0 | Seconds per network input. Use a window that captures a typical event. |
| `stride` | 1.0 | Seconds between starts of consecutive model windows. A smaller stride creates overlap. |
| `n_fft` | 512 | FFT points per analysis frame. Frequency spacing in Hz is `sample_rate / n_fft`. |
| `win_length` | `n_fft` | Hann window length in samples. Shorter windows give finer time resolution. |
| `hop_length` | 160 | Samples between successive FFT frames, equal to 10 ms at the default rate. |
| `n_bins` | 64 | Number of frequency rows sent to the network. |
| `f_min`, `f_max` | 0, Nyquist | Frequency interval in Hz. Keep annotations within this range. |
| `scale` | `mel` | `mel`, `slaney` or `linear` filter spacing. |
| `compression` | `log` | `log`, `decibels` or `pcen` for standard spectrograms. |
| `framing` | `same` | `same` for zero padding or `reflect` for centered reflection. |

`window_size` and `stride` are rounded to the nearest sample. Set both when
using subsecond windows. The stride must fit inside the window. A 2.2-second
recording with 1-second windows and 0.5-second stride produces windows starting
at 0, 0.5, 1 and 1.5 seconds. The final window has 0.7 seconds of real samples
and 0.3 seconds of silence. A 2-second recording stops at the third window.
The window iterator borrows complete slices and allocates only the padded tail.

For compact detectors of short events recorded at 256 kHz or higher, try
0.5 ms hops and a linear frequency scale. The [Net2d model](NET2D.md) uses
its own fixed preset.

```yaml
audio:
  sample_rate: 256000
  window_size: 0.5
  stride: 0.25
  n_fft: 512
  hop_length: 128
  n_bins: 128
  f_min: 10000
  f_max: 120000
  scale: linear
  compression: pcen
```

For a new dataset, compare the default log compression with PCEN on the same
held-out recordings. PCEN suppresses steady backgrounds through per-band
automatic gain control. Check whether it also suppresses sustained sounds you
want to find. Split by recording or site before generating overlapping windows.

## Reproduce features

Within an `audio` block, omitted settings inherit `AudioConfig::default()`.
When using pretrained weights, preserve the complete frontend in the artifact.
The two larger classification presets differ in framing, filterbank design
and the scale seen by the first convolution.

| Preset | PCM | Analysis window / hop | Frequency band | Output |
|---|---|---|---|---|
| `AudioConfig::default()` | 1 s at 16 kHz | 512 / 160 | 0–8000 Hz | 64 × 100 |
| `AudioConfig::efficientnet_b3()` | 5 s at 32 kHz | 640 / 320, FFT 1024 | 60–16000 Hz | 128 × 500 |
| `AudioConfig::cnn6()` | 10 s at 32 kHz | 1024 / 320 | 50–14000 Hz | 64 × 1001 |
| `AudioConfig::net2d()` | 0.5 s at 256 kHz | 512 / 128 | 10000–120000 Hz | 128 × 500 |

The flattened layout is `features[frequency * frames + time]`, with the lowest
frequency first. The model receives `[batch, 1, frequency, time]`.
`AudioConfig::hz_to_unit` and `unit_to_hz` convert between physical frequencies
and the normalized vertical axis used by the detector.

- `same` produces `ceil(window_samples / hop_length)` frames and divides the
  needed zero padding between the two ends. For the B3 frontend the first
  640-sample frame starts 160 samples before sample zero. Its Hann weights
  have 384 trailing zeros for the 1024-point FFT. The exported reference
  graph determines the alignment. [The architecture paper](https://arxiv.org/html/2508.04665v1#A1.SS2)
  describes the remaining parameters.
- `reflect` centers the first frame at zero and produces
  `1 + floor(window_samples / hop_length)` frames. The input must be longer
  than half an FFT.
- `mel` uses HTK mel triangles. `slaney` uses Slaney-spaced centers and
  area-normalized linear triangles in Hz. `linear` uses evenly spaced
  triangles in Hz. If some rows of `Frontend::filterbank()` contain only
  zeros, increase `n_fft` or reduce `n_bins` to give narrow bands FFT support.
- `log` uses a symmetric unit-sum Hann, FFT magnitude, then
  `0.1 * ln(max(band, 1e-5))`.
- `decibels` uses a periodic Hann, squared FFT magnitude, then
  `10 * log10(max(band, 1e-10))` as in the
  [CNN6 frontend](https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/pytorch/models.py).
- `pcen` uses the magnitude frontend with a 400 ms smoother initialized
  from the first frame in each band and reset at every window. The
  [PCEN formula](https://librosa.org/doc/0.11.0/_modules/librosa/core/spectrum.html#pcen)
  uses gain 0.98, bias 2, power 0.5 and epsilon 1e-6.
- `pcen-denoise` selects individual FFT bins and runs PCEN with a zero
  initial state. It removes the temporal mean in each row, rectifies and
  resizes the 220 × 1001 array to 128 × 500. Use `AudioConfig::net2d()`
  for the required geometry. Only the model stride can change.

Run `cargo test --test audio` for waveform decoding, delay and alias rejection,
window geometry, frequency round trips and independent reference values for
the feature extractors.
