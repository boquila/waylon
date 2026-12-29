use super::{Issue, Recording, manifest, transform};
use crate::{
    AudioSource, ModelTask, Result,
    audio::{MAX_WAV_SAMPLES, create_wav},
    features::AudioConfig,
};
use anyhow::{Context, ensure};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// Recording counts and bandwidth of the resampled dataset.
#[derive(Debug, Serialize)]
pub struct ResampleReport {
    pub manifest: PathBuf,
    pub task: ModelTask,
    pub sample_rate: u32,
    pub nyquist_hz: f32,
    /// The model's optional frontend is independent of the stored recording rate.
    pub frontend_sample_rate: Option<u32>,
    pub source_rates: BTreeMap<u32, usize>,
    pub recordings: usize,
    pub downsampled: usize,
    pub upsampled: usize,
    pub dry_run: bool,
    /// A preview lists all invalid recordings. A real conversion fails on the first.
    pub issues: Vec<Issue>,
}

/// Stream every split to mono, float32 WAV files at `sample_rate` Hz.
///
/// Keep the model frontend and annotations in seconds and hertz unchanged.
/// Events above the new Nyquist frequency prevent publication. A dry run
/// checks the same samples and annotations without writing any files.
pub fn resample(
    path: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    sample_rate: u32,
    dry_run: bool,
) -> Result<ResampleReport> {
    ensure!(sample_rate > 0, "target sample rate must be positive");
    let output = out_dir.as_ref();
    transform::check_new_directory(output)?;
    let index = manifest::load(path.as_ref())?.disjoint()?;
    index.check_destination(output)?;
    let data = &index.dataset;
    let frontend = data.audio.as_ref();
    let mut report = ResampleReport {
        manifest: output.join("data.yaml"),
        task: data.task,
        sample_rate,
        nyquist_hz: sample_rate as f32 * 0.5,
        frontend_sample_rate: frontend.map(|config| config.sample_rate),
        source_rates: BTreeMap::new(),
        recordings: 0,
        downsampled: 0,
        upsampled: 0,
        dry_run,
        issues: Vec::new(),
    };
    if dry_run {
        for (_, split) in data.splits() {
            for record in split {
                if let Err(error) = report.process(record, frontend, None) {
                    report.issues.push(Issue {
                        path: record.path.clone(),
                        message: format!("{error:#}"),
                    });
                }
            }
        }
    } else {
        transform::write_output(output, |stage| {
            let write = |record: &Recording, stage: &Path, id: &str| {
                let file = format!("{id}.wav");
                report.process(record, frontend, Some(&stage.join(&file)))?;
                Ok(file)
            };
            transform::write_mapped(
                stage,
                &index,
                data.task,
                transform::Clips::Whole,
                Some(write),
            )
        })?;
    }
    Ok(report)
}

impl ResampleReport {
    fn process(
        &mut self,
        record: &Recording,
        frontend: Option<&AudioConfig>,
        destination: Option<&Path>,
    ) -> Result<()> {
        self.recordings += 1;
        let mut writer = destination
            .map(|p| create_wav(p, self.sample_rate))
            .transpose()?;
        let mut remaining = MAX_WAV_SAMPLES;
        let info = AudioSource::from(&record.path).visit_samples(self.sample_rate, |block| {
            remaining = remaining
                .checked_sub(block.len())
                .context("audio exceeds WAV size limit")?;
            if let Some(writer) = &mut writer {
                for &sample in block {
                    writer.write_sample(sample)?;
                }
            }
            Ok(())
        })?;
        *self.source_rates.entry(info.source_rate).or_default() += 1;
        self.downsampled += usize::from(info.source_rate > self.sample_rate);
        self.upsampled += usize::from(info.source_rate < self.sample_rate);
        record.check_bounds(info.source_samples, info.source_rate, frontend)?;
        record
            .check_bounds(info.samples, info.sample_rate, None)
            .context("resampled audio cannot preserve every event")?;
        if let Some(writer) = writer {
            writer.finalize()?;
        }
        Ok(())
    }
}
