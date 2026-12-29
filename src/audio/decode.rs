//! Decode one packet at a time. Only use frame counts known to be exact.

#[cfg(not(target_arch = "wasm32"))]
use std::borrow::Cow;
use std::fs::File;
use std::io::{Cursor, ErrorKind, Seek};

use anyhow::{Context, ensure};
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_ADPCM_IMA_WAV, CODEC_TYPE_ADPCM_MS, CODEC_TYPE_FLAC, CODEC_TYPE_VORBIS},
    errors::Error,
    formats::FormatOptions,
    io::{MediaSource, MediaSourceStream, ReadBytes, SeekBuffered},
    probe::Hint,
};

use super::{AudioSource, Result};

mod mp4;

// Guaranteed seekback with Symphonia's default 64 KiB ring and 32 KiB reads.
const SEEKBACK: u64 = 32 * 1024;

impl AudioSource<'_> {
    pub(crate) fn decode_chunks(
        self,
        mut emit: impl FnMut(&[f32], u32) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Samples(samples, rate) => {
                super::validate_mono(samples, rate)?;
                emit(samples, rate)
            }
            Self::Audio(audio) => {
                audio.validate()?;
                emit(&audio.samples, audio.sample_rate)
            }
            Self::Path(path) => {
                let file =
                    File::open(&path).with_context(|| format!("opening {}", path.display()))?;
                let mut hint = Hint::new();
                if let Some(ext) = path.extension().and_then(|x| x.to_str()) {
                    hint.with_extension(ext);
                }
                packets(Box::new(file), &hint, emit)
                    .with_context(|| format!("reading {}", path.display()))
            }
            Self::Encoded(bytes) => {
                let read = |source| packets(source, &Hint::new(), emit);
                match bytes {
                    // The decoder requires a 'static reader. Avoid cloning long
                    // recordings, or creating a reader thread for short clips.
                    #[cfg(not(target_arch = "wasm32"))]
                    Cow::Borrowed(data) if data.len() > 1024 * 1024 => borrowed::read(data, read),
                    data => read(Box::new(Cursor::new(data.into_owned()))),
                }
            }
        }
    }
}

// Symphonia 0.5.5 replaces WAV fact and AIFF COMM counts with block counts.
// Those include ADPCM padding and, for AIFF, eight bytes after the PCM.
// Check both rates before the demuxer builds a TimeBase with a zero divisor.
fn riff_frames(stream: &mut MediaSourceStream, wave: bool) -> Result<Option<u64>> {
    let mut frames = None;
    loop {
        let tag = stream.read_quad_bytes()?;
        let size = if wave {
            stream.read_u32()?
        } else {
            stream.read_be_u32()?
        };
        let end = stream.pos() + u64::from(size) + u64::from(size % 2);
        match (&tag, wave) {
            (b"data", true) | (b"SSND", false) => break,
            (b"fmt ", true) => {
                ensure!(size >= 16, "short WAV format chunk");
                stream.ignore_bytes(4)?;
                ensure!(stream.read_u32()? > 0, "sample rate must be positive");
            }
            (b"fact", true) if size >= 4 => {
                let count = stream.read_u32()?;
                if count != 0 && count != u32::MAX {
                    frames = Some(u64::from(count));
                }
            }
            (b"COMM", false) => {
                ensure!(size >= 18, "short AIFF common chunk");
                stream.ignore_bytes(2)?;
                frames = Some(u64::from(stream.read_be_u32()?));
                stream.ignore_bytes(2)?;
                // AIFF stores its rate as a big-endian 80-bit float.
                let mut rate = [0; 10];
                stream.read_buf_exact(&mut rate)?;
                let rate = extended::Extended::from_be_bytes(rate).to_f64();
                ensure!(
                    (1.0..=u32::MAX as f64).contains(&rate),
                    "invalid AIFF sample rate"
                );
            }
            _ => {}
        }
        // Leave room for the next chunk header and the 18-byte COMM fields.
        // On pipes let the demuxer consume oversized metadata directly.
        if end > SEEKBACK - (8 + 18) && !stream.is_seekable() {
            break;
        }
        stream.ignore_bytes(end - stream.pos())?;
    }
    Ok(frames)
}

fn packets(
    source: Box<dyn MediaSource>,
    hint: &Hint,
    mut emit: impl FnMut(&[f32], u32) -> Result<()>,
) -> Result<()> {
    let mut stream = MediaSourceStream::new(source, Default::default());
    let mut header = [0; 12];
    stream.read_buf_exact(&mut header)?;
    let wave = &header[..4] == b"RIFF" && &header[8..] == b"WAVE";
    let aiff = &header[..4] == b"FORM" && matches!(&header[8..], b"AIFF" | b"AIFC");
    let frames = if wave || aiff {
        riff_frames(&mut stream, wave)?
    } else {
        None
    };
    // Keep the usual short header in the seekback buffer, including on pipes.
    if stream.pos() <= SEEKBACK {
        stream.seek_buffered_rev(stream.pos() as usize);
    } else {
        stream.rewind()?;
    }
    let mut movie = if &header[4..8] == b"ftyp" && stream.is_seekable() {
        Some(mp4::Movie::read(&mut stream)?)
    } else {
        None
    };
    let options = FormatOptions {
        enable_gapless: true,
        ..Default::default()
    };
    let mut format = symphonia::default::get_probe()
        .format(hint, stream, &options, &Default::default())?
        .format;
    let (track, mut decoder) = format
        .tracks()
        .iter()
        .find_map(|track| {
            let params = &track.codec_params;
            let decoder = symphonia::default::get_codecs()
                .make(params, &Default::default())
                .ok()?;
            Some((track, decoder))
        })
        .context("no supported audio track")?;
    let id = track.id;
    let params = &track.codec_params;
    // The first Vorbis page is queued before Symphonia learns the final
    // granule. Bound its padding, allowing for nonzero start timestamps.
    let vorbis = params.codec == CODEC_TYPE_VORBIS;
    let (limit, declared_frames) = match params.codec {
        CODEC_TYPE_VORBIS => (params.n_frames, None),
        CODEC_TYPE_ADPCM_IMA_WAV | CODEC_TYPE_ADPCM_MS if wave => (frames, frames),
        _ if aiff => (frames, frames),
        // Native FLAC STREAMINFO reserves zero for an unknown sample count.
        CODEC_TYPE_FLAC if &header[..4] == b"fLaC" => (None, params.n_frames.filter(|&n| n != 0)),
        // PCM WAV on a pipe can use a placeholder RIFF length of u32::MAX.
        _ if wave && header[4..8] != [0xff; 4] => (None, params.n_frames),
        _ => (None, None),
    };
    let mut timeline = mp4::Timeline::limited(limit);
    let mut rate = None;
    let mut decoded_frames = 0u64;
    let mut mono = Vec::new();
    let mut interleaved: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(Error::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err.into()),
        };
        if packet.track_id() != id {
            continue;
        }
        let decoded = decoder.decode(&packet)?;
        let spec = *decoded.spec();
        let channels = spec.channels.count();
        ensure!(channels > 0, "audio has no channels");
        ensure!(spec.rate > 0, "sample rate must be positive");
        ensure!(
            *rate.get_or_insert(spec.rate) == spec.rate,
            "sample rate changed during decoding"
        );
        if decoded.frames() == 0 {
            continue;
        }
        // MP4 sample entries have only 16 integer bits for the rate. For
        // 96 kHz files they can say 48 kHz. Trust the decoded audio clock.
        if let Some(movie) = movie.take() {
            timeline = movie.timeline(&mut *format, id, spec.rate)?;
        }
        let needed = decoded.frames() * channels;
        if interleaved
            .as_ref()
            .is_none_or(|buf| buf.capacity() < needed)
        {
            interleaved = Some(SampleBuffer::new(decoded.frames() as u64, spec));
        }
        let buf = interleaved.as_mut().expect("initialized above");
        buf.copy_interleaved_ref(decoded);
        mono.clear();
        mono.extend(
            buf.samples()
                .chunks_exact(channels)
                .map(|frame| frame.iter().sum::<f32>() / channels as f32),
        );
        ensure!(
            mono.iter().all(|v| v.is_finite()),
            "audio contains a non-finite sample"
        );
        decoded_frames += timeline.push(&mono, spec.rate, &mut emit)? as u64;
        // Keep reading Ogg so a chained stream still signals a format change.
        if timeline.finished() && !vorbis {
            break;
        }
    }
    // Symphonia signals both a normal end and a short read with UnexpectedEof.
    if let Some(expected) = declared_frames {
        ensure!(
            decoded_frames == expected,
            "truncated PCM data, expected {expected} frames but decoded {decoded_frames}"
        );
    }
    ensure!(decoded_frames > 0, "no audio frames decoded");
    Ok(())
}

#[test]
fn wav_probe_handles_large_odd_chunks_and_pipe_lengths() -> Result<()> {
    use symphonia::core::io::ReadOnlySource;
    let mut wav = b"RIFF\xff\xff\xff\xffWAVEJUNK\x01\0\x01\0".to_vec();
    wav.resize(wav.len() + 65_537 + 1, 0);
    let rate = wav.len() + 12;
    wav.extend_from_slice(
        b"fmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0\
          data\xff\xff\xff\xff\0\0\0\x40",
    );
    let pipe = ReadOnlySource::new(Cursor::new(wav.clone()));
    let mut pcm = Vec::new();
    packets(Box::new(pipe), &Hint::new(), |block, _| {
        pcm.extend_from_slice(block);
        Ok(())
    })?;
    assert_eq!(pcm, [0., 0.5]);
    assert_eq!(AudioSource::from(&wav).decode()?.samples, pcm);
    wav[rate..rate + 4].fill(0);
    assert!(AudioSource::from(&wav).inspect().is_err());
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
mod borrowed {
    use std::{
        io::{self, Read, Seek, SeekFrom},
        ops::Range,
        sync::mpsc::{SyncSender, sync_channel},
        thread,
    };

    use super::{MediaSource, Result};

    // Keep the borrow in a scoped worker. Symphonia sees an owned, seekable
    // reader, and only its current read-ahead block crosses the channel.
    struct Reader {
        requests: SyncSender<(Range<usize>, SyncSender<Vec<u8>>)>,
        position: u64,
        length: usize,
    }

    impl Read for Reader {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            let start = self.position.min(self.length as u64) as usize;
            let size = out.len().min(self.length - start).min(32 * 1024);
            if size == 0 {
                return Ok(0);
            }
            let (send, receive) = sync_channel(0);
            self.requests
                .send((start..start + size, send))
                .map_err(io::Error::other)?;
            let bytes = receive.recv().map_err(io::Error::other)?;
            out[..size].copy_from_slice(&bytes);
            self.position += size as u64;
            Ok(size)
        }
    }

    impl Seek for Reader {
        fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
            let position = match from {
                SeekFrom::Start(n) => i128::from(n),
                SeekFrom::Current(n) => i128::from(self.position) + i128::from(n),
                SeekFrom::End(n) => self.length as i128 + i128::from(n),
            };
            self.position = position
                .try_into()
                .map_err(|_| io::ErrorKind::InvalidInput)?;
            Ok(self.position)
        }
    }

    impl MediaSource for Reader {
        fn is_seekable(&self) -> bool {
            true
        }
        fn byte_len(&self) -> Option<u64> {
            Some(self.length as u64)
        }
    }

    pub(super) fn read(
        bytes: &[u8],
        decode: impl FnOnce(Box<dyn MediaSource>) -> Result<()>,
    ) -> Result<()> {
        thread::scope(|scope| {
            let (requests, blocks) = sync_channel(0);
            let reader = Reader {
                requests,
                position: 0,
                length: bytes.len(),
            };
            thread::Builder::new().spawn_scoped(scope, move || {
                for (range, send) in blocks {
                    if send.send(bytes[range].to_vec()).is_err() {
                        break;
                    }
                }
            })?;
            decode(Box::new(reader))
        })
    }
}
