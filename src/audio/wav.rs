//! Streaming mono IEEE Float WAV. The extensible channel mask names the
//! center speaker, so encoders recognize a mono track.

use crate::Result;
use anyhow::{Context, ensure};
use std::{
    fs::File,
    io::{BufWriter, Seek, Write},
    path::Path,
};

const HEADER: usize = 80;
pub(crate) const MAX_WAV_SAMPLES: usize = (u32::MAX as usize - (HEADER - 8)) / 4;

pub(crate) struct Writer {
    out: BufWriter<File>,
    rate: u32,
    samples: usize,
}

pub(crate) fn create_wav(path: &Path, rate: u32) -> Result<Writer> {
    ensure!(rate > 0 && rate <= u32::MAX / 4, "invalid WAV sample rate");
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut out = BufWriter::with_capacity(64 * 1024, file);
    out.write_all(&[0; HEADER])?;
    Ok(Writer {
        out,
        rate,
        samples: 0,
    })
}

impl Writer {
    pub(crate) fn write_samples(&mut self, pcm: &[f32]) -> Result<()> {
        #[cfg(target_endian = "little")]
        return self.write_le(bytemuck::cast_slice(pcm));
        #[cfg(target_endian = "big")]
        {
            for sample in pcm {
                self.write_le(&sample.to_le_bytes())?;
            }
            Ok(())
        }
    }

    pub(crate) fn write_le(&mut self, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len().is_multiple_of(4), "incomplete WAV sample");
        let count = bytes.len() / 4;
        ensure!(
            count <= MAX_WAV_SAMPLES - self.samples,
            "audio exceeds WAV size limit"
        );
        self.out.write_all(bytes)?;
        self.samples += count;
        Ok(())
    }

    pub(crate) fn finalize(mut self) -> Result<()> {
        let data = self.samples as u32 * 4;
        let mut header = Vec::with_capacity(HEADER);
        header.extend(b"RIFF");
        header.extend((data + (HEADER as u32 - 8)).to_le_bytes());
        header.extend(b"WAVEfmt ");
        header.extend(40u32.to_le_bytes());
        header.extend(0xfffeu16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
        header.extend(1u16.to_le_bytes());
        header.extend(self.rate.to_le_bytes());
        header.extend((self.rate * 4).to_le_bytes());
        header.extend(4u16.to_le_bytes()); // Frame alignment
        header.extend(32u16.to_le_bytes());
        header.extend(22u16.to_le_bytes()); // Extension size
        header.extend(32u16.to_le_bytes()); // Valid bits
        header.extend(4u32.to_le_bytes()); // SPEAKER_FRONT_CENTER
        // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        header.extend([3, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
        header.extend(b"fact");
        header.extend(4u32.to_le_bytes());
        header.extend((self.samples as u32).to_le_bytes());
        header.extend(b"data");
        header.extend(data.to_le_bytes());
        debug_assert_eq!(header.len(), HEADER);
        self.out.rewind()?;
        self.out.write_all(&header)?;
        self.out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Audio;

    #[test]
    fn mono_header_and_frame_count_match_the_written_blocks() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mono.wav");
        let mut writer = create_wav(&path, 24_000)?;
        let mut samples = vec![-0.75, 0.125, 1.25, -0.5];
        writer.write_samples(&samples)?;
        writer.write_le(&0.625_f32.to_le_bytes())?;
        samples.push(0.625);
        // Cross the buffered writer boundary.
        samples.resize(20_000, 0.25);
        writer.write_samples(&samples[5..])?;
        writer.finalize()?;

        let bytes = std::fs::read(&path)?;
        assert_eq!(&bytes[40..44], &4_u32.to_le_bytes());
        assert_eq!(&bytes[60..64], b"fact");
        assert_eq!(&bytes[68..72], &(samples.len() as u32).to_le_bytes());
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into()?) as usize + 8,
            bytes.len()
        );
        let mut reader = hound::WavReader::open(&path)?;
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, 24_000);
        assert_eq!(
            reader.samples::<f32>().collect::<hound::Result<Vec<_>>>()?,
            samples
        );
        assert_eq!(Audio::from_bytes(&bytes)?.samples, samples);
        Ok(())
    }

    #[test]
    fn riff_sample_limit_is_checked_before_writing() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mono.wav");
        assert!(create_wav(&path, u32::MAX).is_err());
        assert!(!path.exists());
        let mut writer = create_wav(&path, 8_000)?;
        assert!(writer.write_le(&[0; 3]).is_err());
        writer.samples = MAX_WAV_SAMPLES;
        assert!(writer.write_samples(&[0.]).is_err());
        Ok(())
    }
}
