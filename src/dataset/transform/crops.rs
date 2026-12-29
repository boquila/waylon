//! Decode once, in onset order. An unfinished event and any nested events
//! share one PCM prefix, regardless of how many overlap.

use super::{AudioConfig, AudioSource, MAX_WAV_SAMPLES, Recording, Result};
use crate::audio::create_wav;
use anyhow::{Context, ensure};
use std::{
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
};
use tempfile::{SpooledTempFile, spooled_tempfile_in};

pub(super) fn extract(
    record: &Recording,
    frontend: Option<&AudioConfig>,
    padding: f32,
    output: Option<(&Path, &str)>,
    mut visit: impl FnMut(&str, usize, [usize; 2]) -> Result<()>,
) -> Result<()> {
    if record.labels.is_empty() {
        return Ok(());
    }
    let mut queue = record.occurrences().enumerate().peekable();
    let mut prefix = output.map(|(stage, id)| (Prefix::new(stage), id));
    let mut consume = |packet: &[f32], offset: usize, rate: u32| -> Result<usize> {
        let seen = offset
            .checked_add(packet.len())
            .context("audio is too long")?;
        // Only the final flush knows where the padded tail must be clipped.
        let n = if packet.is_empty() { seen } else { usize::MAX };
        while let Some(&(i, event)) = queue.peek() {
            let start = (((event.start_time - padding) * rate as f32).floor() as usize).min(n - 1);
            let end =
                (((event.end_time + padding) * rate as f32).ceil() as usize).clamp(start + 1, n);
            ensure!(
                end.min(seen).saturating_sub(start) <= MAX_WAV_SAMPLES && rate <= u32::MAX / 4,
                "clip exceeds WAV size limit"
            );
            if end > seen {
                if let Some((cache, _)) = &mut prefix {
                    cache.retain(start.min(seen - 1), offset, packet)?;
                }
                break;
            }
            if let Some((cache, id)) = &mut prefix {
                let file = format!("{id}-{i:05}.wav");
                cache.write(&file, rate, [start, end], offset, packet)?;
                visit(&file, event.class_id, [start, end])?;
            }
            queue.next();
        }
        Ok(seen)
    };
    let (mut seen, mut rate) = (0, 0);
    AudioSource::from(&record.path).decode_chunks(|packet, hz| {
        rate = hz;
        seen = consume(packet, seen, rate)?;
        Ok(())
    })?;
    record.check_bounds(seen, rate, frontend)?;
    consume(&[], seen, rate)?;
    Ok(())
}

const MEMORY_BYTES: usize = 4 << 20;

struct Prefix<'a> {
    stage: &'a Path,
    first: usize,
    pcm: SpooledTempFile,
    bytes: Vec<u8>,
}

impl<'a> Prefix<'a> {
    fn new(stage: &'a Path) -> Self {
        Self {
            stage,
            first: 0,
            pcm: spooled_tempfile_in(MEMORY_BYTES, stage),
            bytes: vec![0; 16 * 1024],
        }
    }

    fn retain(&mut self, start: usize, offset: usize, packet: &[f32]) -> Result<()> {
        if start >= offset {
            self.first = start;
            if self.pcm.is_rolled() {
                self.pcm = spooled_tempfile_in(MEMORY_BYTES, self.stage);
            } else {
                self.pcm.set_len(0)?;
            }
        } else if start - self.first >= (offset - start).max(MEMORY_BYTES / 8) {
            // A chain of overlaps can last hours. Compact only when at least
            // half the buffer has expired, so copying is linear in source size.
            let mut next = spooled_tempfile_in(MEMORY_BYTES, self.stage);
            self.pcm
                .seek(SeekFrom::Start((start - self.first) as u64 * 4))?;
            io::copy(&mut self.pcm, &mut next)?;
            self.pcm = next;
            self.first = start;
        }
        self.pcm.seek(SeekFrom::End(0))?;
        for block in packet[start.saturating_sub(offset)..].chunks(self.bytes.len() / 4) {
            for (dst, sample) in self.bytes.as_chunks_mut::<4>().0.iter_mut().zip(block) {
                *dst = sample.to_le_bytes();
            }
            self.pcm.write_all(&self.bytes[..block.len() * 4])?;
        }
        Ok(())
    }

    fn write(
        &mut self,
        file: &str,
        rate: u32,
        [start, end]: [usize; 2],
        offset: usize,
        packet: &[f32],
    ) -> Result<()> {
        let mut writer = create_wav(&self.stage.join(file), rate)?;
        if start < offset {
            self.pcm
                .seek(SeekFrom::Start((start - self.first) as u64 * 4))?;
            let mut remaining = end.min(offset) - start;
            while remaining > 0 {
                let count = remaining.min(self.bytes.len() / 4);
                self.pcm.read_exact(&mut self.bytes[..count * 4])?;
                for bytes in &self.bytes.as_chunks::<4>().0[..count] {
                    writer.write_sample(f32::from_le_bytes(*bytes))?;
                }
                remaining -= count;
            }
        }
        if end > offset {
            for &sample in &packet[start.saturating_sub(offset)..end - offset] {
                writer.write_sample(sample)?;
            }
        }
        writer.finalize()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_overlap_spills_then_reclaims_expired_pcm() -> Result<()> {
        let stage = tempfile::tempdir()?;
        let mut prefix = Prefix::new(stage.path());
        let length = MEMORY_BYTES / 4 + 17;
        let first = vec![0.125; length];
        prefix.retain(0, 0, &first)?;
        assert!(prefix.pcm.is_rolled());
        prefix.retain(length - 2, length, &[0.25, 0.5])?;
        assert!(!prefix.pcm.is_rolled());
        let path = "overlap.wav";
        prefix.write(path, 16000, [length - 2, length + 3], length + 2, &[1.])?;
        let audio = crate::Audio::from_file(stage.path().join(path))?;
        assert_eq!(audio.samples, [0.125, 0.125, 0.25, 0.5, 1.]);
        Ok(())
    }
}
