//! Present ISO BMFF audio on the movie timeline. Symphonia 0.5.5 exposes
//! media duration and time base, but ignores the edit list, even in gapless
//! mode. Read only the extra timing metadata. See QuickTime File Format,
//! [Edit List Atoms](https://developer.apple.com/standards/qtff-2001.pdf#page=47).

use anyhow::{Context, ensure};
use std::io::{Seek, SeekFrom};
use std::ops::Range;
use symphonia::core::{
    codecs::CODEC_TYPE_AAC,
    formats::FormatReader,
    io::{MediaSource, MediaSourceStream, ReadBytes},
    meta::{Tag, Value},
};

use crate::Result;

// Seek past payloads (including mdat) without allocating from box sizes.
fn find(
    stream: &mut MediaSourceStream,
    parent: &mut Range<u64>,
    kind: &[u8; 4],
) -> Result<Option<Range<u64>>> {
    for _ in 0..4096 {
        if parent.is_empty() {
            return Ok(None);
        }
        let length = parent.end - parent.start;
        ensure!(length >= 8, "truncated MP4 box header");
        stream.seek(SeekFrom::Start(parent.start))?;
        let size = stream.read_be_u32()?;
        let mut name = [0; 4];
        stream.read_buf_exact(&mut name)?;
        let size = match size {
            0 => length,
            1 => {
                ensure!(length >= 16, "truncated extended MP4 box header");
                stream.read_be_u64()?
            }
            n => u64::from(n),
        };
        ensure!(
            size <= length && size >= stream.pos() - parent.start,
            "invalid MP4 box size"
        );
        parent.start += size;
        if name == *kind {
            return Ok(Some(stream.pos()..parent.start));
        }
    }
    anyhow::bail!("too many MP4 boxes")
}

fn version(stream: &mut MediaSourceStream, payload: &Range<u64>) -> Result<bool> {
    ensure!(payload.end - payload.start >= 8, "short MP4 timing box");
    let version = stream.read_be_u32()? >> 24;
    ensure!(version <= 1, "unsupported MP4 timing box version {version}");
    Ok(version == 1)
}

fn timescale(
    stream: &mut MediaSourceStream,
    mut parent: Range<u64>,
    kind: &[u8; 4],
) -> Result<u32> {
    let header = find(stream, &mut parent, kind)?.context("missing MP4 timing header")?;
    let offset = if version(stream, &header)? { 16 } else { 8 };
    ensure!(
        header.end - stream.pos() >= offset + 4,
        "short MP4 timing header"
    );
    stream.ignore_bytes(offset)?;
    let scale = stream.read_be_u32()?;
    ensure!(scale > 0, "invalid MP4 timescale");
    Ok(scale)
}

#[derive(Default, Debug)]
struct Edit {
    gap: u64,
    duration: Option<u64>,
    start: u64,
}

// None means a valid layout that needs a full edit renderer. Defer that
// decision until the decoder has selected an audio track.
fn edit(stream: &mut MediaSourceStream, mut track: Range<u64>) -> Result<Option<Edit>> {
    let Some(mut edits) = find(stream, &mut track, b"edts")? else {
        return Ok(Some(Edit::default()));
    };
    let Some(list) = find(stream, &mut edits, b"elst")? else {
        return Ok(Some(Edit::default()));
    };
    let wide = version(stream, &list)?;
    let count = stream.read_be_u32()?;
    // Symphonia reads this many entries into a Vec, ignoring box size.
    ensure!(count <= 4096, "too many MP4 edits");
    let bytes = u64::from(count) * if wide { 20 } else { 12 };
    ensure!(list.end - stream.pos() >= bytes, "truncated MP4 edit list");
    if count > 2 {
        return Ok(None);
    }
    let mut result = Edit::default();
    for index in 0..count {
        let (duration, start) = if wide {
            (stream.read_be_u64()?, stream.read_be_i64()?)
        } else {
            (
                u64::from(stream.read_be_u32()?),
                i64::from(stream.read_be_i32()?),
            )
        };
        let rate = stream.read_be_u32()?;
        if start == -1 && index == 0 && count == 2 {
            result.gap = duration;
        } else {
            if start < 0 || index + 1 != count || rate != 1 << 16 {
                return Ok(None);
            }
            result.start = start as u64;
            // A zero duration can indicate an open-ended fragmented track.
            result.duration = (duration != 0).then_some(duration);
        }
    }
    Ok(Some(result))
}

pub(super) struct Movie {
    scale: u32,
    // ISO MP4 track IDs in Symphonia 0.5.5 are zero-based trak ordinals.
    // Other tracks (e.g. video) can have unrelated, complex edits.
    tracks: Vec<(u32, Option<Edit>)>,
}

impl Movie {
    pub(super) fn read(stream: &mut MediaSourceStream) -> Result<Self> {
        let mut bounds = 0..stream.byte_len().context("missing MP4 file size")?;
        let mut movie = find(stream, &mut bounds, b"moov")?.context("missing MP4 movie")?;
        let scale = timescale(stream, movie.clone(), b"mvhd")?;
        let mut tracks = Vec::new();
        while let Some(track) = find(stream, &mut movie, b"trak")? {
            ensure!(tracks.len() < 1024, "too many MP4 tracks");
            // Validate before probing. Symphonia constructs its TimeBase
            // for every track and panics on a zero media timescale.
            let media = find(stream, &mut track.clone(), b"mdia")?.context("missing MP4 media")?;
            let media_scale = timescale(stream, media, b"mdhd")?;
            tracks.push((media_scale, edit(stream, track)?));
        }
        stream.rewind()?;
        Ok(Self { scale, tracks })
    }

    pub(super) fn timeline(
        self,
        format: &mut dyn FormatReader,
        id: u32,
        rate: u32,
    ) -> Result<Timeline> {
        let itunes = if self.tracks.len() == 1 {
            format
                .metadata()
                .current()
                .and_then(|meta| meta.tags().iter().find_map(itunes))
        } else {
            None
        };
        let track = format
            .tracks()
            .get(id as usize)
            .context("missing MP4 audio track")?;
        let params = &track.codec_params;
        let (scale, edit) = self
            .tracks
            .into_iter()
            .nth(id as usize)
            .context("missing MP4 audio timing")?;
        let itunes = itunes.filter(|_| params.codec == CODEC_TYPE_AAC);
        edit.context("unsupported MP4 edit list. Convert this recording to WAV or FLAC first")?
            .timeline(self.scale, scale, params.n_frames, rate, itunes)
    }
}

// Older iTunes AAC files can record encoder delay and original sample count
// in a freeform tag rather than the edit list. Never guess a fixed delay.
fn itunes(tag: &Tag) -> Option<(u64, u64)> {
    if !tag.key.eq_ignore_ascii_case("com.apple.iTunes:iTunSMPB") {
        return None;
    }
    let Value::String(value) = &tag.value else {
        return None;
    };
    let mut values = value
        .split_ascii_whitespace()
        .map(|n| u64::from_str_radix(n, 16).ok());
    let reserved = values.next()??;
    let delay = values.next()??;
    let padding = values.next()??;
    let count = values.next()??;
    (reserved == 0 && delay < 16384 && padding < 16384 && count != 0).then_some((delay, count))
}

fn samples(ticks: u64, scale: u32, rate: u32) -> Result<u64> {
    ensure!(
        scale > 0 && rate > 0,
        "invalid MP4 timescale or sample rate"
    );
    let rounded =
        (u128::from(ticks) * u128::from(rate) + u128::from(scale / 2)) / u128::from(scale);
    u64::try_from(rounded).context("MP4 timing exceeds the sample range")
}

impl Edit {
    fn timeline(
        self,
        movie_scale: u32,
        media_scale: u32,
        duration: Option<u64>,
        rate: u32,
        itunes: Option<(u64, u64)>,
    ) -> Result<Timeline> {
        let gap = samples(self.gap, movie_scale, rate)?;
        // A forged empty edit must not synthesize arbitrary amounts of audio.
        ensure!(
            gap <= u64::from(rate) * 60 && gap <= 4_194_304,
            "MP4 leading silence exceeds the streaming limit. Convert to WAV or FLAC first"
        );
        let mut skip = samples(self.start, media_scale, rate)?;
        let mut take = None;
        let mut limit = self.duration;
        if let Some((delay, count)) = itunes
            && (skip == 0 || skip == delay)
        {
            skip = delay;
            take = Some(count);
        }
        if let Some(n) = duration.filter(|&n| n != 0 && n != u64::MAX && n != u64::from(u32::MAX)) {
            let end = samples(n, media_scale, rate)?;
            ensure!(end > skip, "MP4 edit starts outside the audio track");
            let available = end - skip;
            take = Some(take.map_or(available, |n| n.min(available)));
            // FFmpeg mov_write_edts_tag rounds total duration and priming
            // separately to whole movie ticks before subtracting. A full
            // edit can therefore be almost one tick shorter than the PCM.
            let movie_ticks = |t: u64| {
                (u128::from(t) * u128::from(movie_scale)).div_ceil(u128::from(media_scale))
            };
            if limit.is_some_and(|d| movie_ticks(n) == movie_ticks(self.start) + u128::from(d)) {
                limit = None;
            }
        }
        if let Some(ticks) = limit {
            let count = samples(ticks, movie_scale, rate)?;
            take = Some(take.map_or(count, |n| n.min(count)));
        }
        Ok(Timeline { gap, skip, take })
    }
}

#[derive(Default, Debug)]
pub(super) struct Timeline {
    gap: u64,
    skip: u64,
    take: Option<u64>,
}

impl Timeline {
    pub(super) fn limited(take: Option<u64>) -> Self {
        Self {
            take,
            ..Default::default()
        }
    }

    pub(super) fn push(
        &mut self,
        mono: &[f32],
        rate: u32,
        emit: &mut impl FnMut(&[f32], u32) -> Result<()>,
    ) -> Result<usize> {
        let skip = self.skip.min(mono.len() as u64) as usize;
        self.skip -= skip as u64;
        let mut pcm = &mono[skip..];
        if let Some(left) = &mut self.take {
            pcm = &pcm[..(*left).min(pcm.len() as u64) as usize];
            *left -= pcm.len() as u64;
        }
        if pcm.is_empty() {
            return Ok(0);
        }
        while self.gap > 0 {
            let n = self.gap.min(1024);
            emit(&[0.; 1024][..n as usize], rate)?;
            self.gap -= n;
        }
        emit(pcm, rate)?;
        Ok(pcm.len())
    }

    pub(super) fn finished(&self) -> bool {
        self.take == Some(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn stream(bytes: Vec<u8>) -> MediaSourceStream {
        MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default())
    }

    #[test]
    fn version_one_uses_both_clocks_and_keeps_empty_edits_as_silence() -> Result<()> {
        let header = b"\0\0\0\x40edts\0\0\0\x38elst\x01\0\0\0\0\0\0\x02";
        let mut bytes = header.to_vec();
        for (length, start) in [(1u64, -1i64), (2, 5)] {
            bytes.extend_from_slice(&length.to_be_bytes());
            bytes.extend_from_slice(&start.to_be_bytes());
            bytes.extend_from_slice(&(1u32 << 16).to_be_bytes());
        }
        let timing = edit(&mut stream(bytes.clone()), 0..64)?.unwrap();
        let mut clip = timing.timeline(1000, 8000, Some(99), 16_000, None)?;
        let input: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let mut output = Vec::new();
        for part in input.chunks(7) {
            clip.push(part, 16_000, &mut |buf, _| {
                output.extend_from_slice(buf);
                Ok(())
            })?;
        }
        assert_eq!(output[..16], [0.; 16]);
        assert_eq!(output[16..], input[10..42]);
        assert!(clip.finished());
        // A non-unit media rate changes playback speed and needs a real edit renderer.
        bytes[63] = 1;
        assert!(edit(&mut stream(bytes.clone()), 0..64)?.is_none());
        bytes[20..24].fill(0xff);
        assert!(edit(&mut stream(bytes), 0..64).is_err());
        Ok(())
    }

    #[test]
    fn preserve_exact_media_end_when_movie_duration_rounds_down() -> Result<()> {
        for (total, ticks, expected) in [
            (15_025, 317, 14_001),
            (15_070, 318, 14_046),
            (15_025, 310, 13_671),
        ] {
            let edit = Edit {
                start: 1024,
                duration: Some(ticks),
                ..Default::default()
            };
            let clip = edit.timeline(1000, 44100, Some(total), 44100, None)?;
            assert_eq!(clip.take, Some(expected));
        }
        Ok(())
    }

    #[test]
    fn itunes_priming_never_doubles_an_explicit_edit() -> Result<()> {
        let tag = Tag::new(
            None,
            "com.apple.iTunes:iTunSMPB",
            Value::String(" 00000000 00000840 00000100 000000000000AB00".into()),
        );
        let counts = itunes(&tag);
        assert_eq!(counts, Some((2112, 43776)));
        for start in [0, 2112] {
            let edit = Edit {
                start,
                ..Default::default()
            };
            let clip = edit.timeline(1000, 44100, Some(46144), 44100, counts)?;
            assert_eq!(clip.skip, 2112);
            assert_eq!(clip.take, Some(43776));
        }
        Ok(())
    }

    #[test]
    fn reject_invalid_bounds_and_excessive_gaps_before_emitting_any_audio() {
        for size in [1u32, 4, 17, u32::MAX] {
            let mut bytes = size.to_be_bytes().to_vec();
            bytes.extend_from_slice(b"moov");
            bytes.extend_from_slice(&u64::MAX.to_be_bytes());
            assert!(find(&mut stream(bytes), &mut (0..16), b"moov").is_err());
        }
        let edit = Edit {
            gap: 61_000,
            ..Default::default()
        };
        assert!(edit.timeline(1000, 16000, None, 16000, None).is_err());
        assert!(samples(u64::MAX, 1, 16000).is_err());
        assert!(samples(1, 0, 16000).is_err());
    }
}
