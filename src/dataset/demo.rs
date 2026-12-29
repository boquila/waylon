use super::{Event, manifest, transform::write_output};
use crate::{ModelTask, Result, audio::Audio, features::AudioConfig};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{
    f32::consts::TAU,
    fs,
    path::{Path, PathBuf},
};

/// Write a deterministic, small offline dataset of noisy test sweeps.
///
/// The two classes differ in frequency, sweep direction and envelope. Tagging,
/// segmentation and detection include overlaps and background-only recordings.
/// The returned manifest points to 24 training and eight validation clips.
pub fn demo(out_dir: impl AsRef<Path>, task: ModelTask) -> Result<PathBuf> {
    let config = AudioConfig {
        sample_rate: 16_000,
        window_size: 0.32,
        stride: 0.32,
        n_bins: 32,
        ..Default::default()
    };
    let names = match task {
        ModelTask::Embeddings => vec![],
        _ => vec!["low".to_string(), "high".to_string()],
    };
    let mut rng = ChaCha8Rng::seed_from_u64(0x57594c4e);
    let annotated = matches!(
        task,
        ModelTask::Tag | ModelTask::Segment | ModelTask::Detect
    );
    write_output(out_dir.as_ref(), |dir| {
        for (split, count) in [("train", 24), ("val", 8)] {
            fs::create_dir(dir.join(split))?;
            if task == ModelTask::Classify {
                for name in &names {
                    fs::create_dir(dir.join(split).join(name))?;
                }
            }
            let mut annotations = if annotated {
                let mut writer = csv::Writer::from_path(dir.join(format!("{split}.csv")))?;
                if task == ModelTask::Detect {
                    writer.write_record([
                        "path",
                        "label",
                        "start_time",
                        "end_time",
                        "low_freq",
                        "high_freq",
                    ])?;
                } else if task == ModelTask::Segment {
                    writer.write_record(["path", "label", "start_time", "end_time"])?;
                } else {
                    writer.write_record(["path", "label"])?;
                }
                Some(writer)
            } else {
                None
            };
            for i in 0..count {
                let file = if task == ModelTask::Classify {
                    format!("{split}/{}/{:03}.wav", names[i % 2], i / 2)
                } else {
                    format!("{split}/{i:03}.wav")
                };
                let mut samples: Vec<f32> = (0..config.window_samples())
                    .map(|_| rng.random_range(-0.02..0.02))
                    .collect();
                let pattern = i % if task == ModelTask::Classify { 2 } else { 4 };
                let ids: &[usize] = match pattern {
                    0 => &[0],
                    1 => &[1],
                    2 => &[0, 1],
                    _ => &[],
                };
                for &id in ids {
                    let event = sweep(&mut samples, config.sample_rate, id, &mut rng);
                    if let Some(csv) = &mut annotations {
                        if task == ModelTask::Detect {
                            csv.serialize((
                                &file,
                                &names[id],
                                event.start_time,
                                event.end_time,
                                event.low_freq,
                                event.high_freq,
                            ))?;
                        } else if task == ModelTask::Segment {
                            csv.serialize((&file, &names[id], event.start_time, event.end_time))?;
                        } else {
                            csv.write_record([&file, &names[id]])?;
                        }
                    }
                }
                if let Some(csv) = &mut annotations
                    && ids.is_empty()
                {
                    if task == ModelTask::Detect {
                        csv.write_record([file.as_str(), "", "", "", "", ""])?;
                    } else if task == ModelTask::Segment {
                        csv.write_record([file.as_str(), "", "", ""])?;
                    } else {
                        csv.write_record([file.as_str(), ""])?;
                    }
                }
                Audio::new(samples, config.sample_rate)?.write_wav(dir.join(file))?;
            }
            if let Some(mut writer) = annotations {
                writer.flush()?;
            }
        }
        manifest::write(dir, task, &names, Some(config), annotated)
    })
}

fn sweep(samples: &mut [f32], rate: u32, class_id: usize, rng: &mut ChaCha8Rng) -> Event {
    let (begin, length, f0, f1) = if class_id == 0 {
        (
            rng.random_range(500..1350),
            rng.random_range(2500..3200),
            350.0,
            1050.0,
        )
    } else {
        (
            rng.random_range(1200..2900),
            rng.random_range(1450..1900),
            4800.0,
            2500.0,
        )
    };
    let jitter = rng.random_range(0.94..1.06);
    let (f0, f1) = (f0 * jitter, f1 * jitter);
    let gain = rng.random_range(0.24..0.45);
    let phase = rng.random_range(0.0..TAU);
    let rate = rate as f32;
    for (i, sample) in samples[begin..begin + length].iter_mut().enumerate() {
        let u = i as f32 / length as f32;
        let envelope = (0.5 - 0.5 * (TAU * 8.0 * u.min(1.0 - u).min(0.0625)).cos())
            * if class_id == 0 {
                1.0
            } else {
                0.5 - 0.5 * (TAU * 4.0 * u).cos()
            };
        let angle = phase + TAU * (i as f32 / rate) * (f0 + 0.5 * (f1 - f0) * u);
        *sample += gain * envelope * angle.sin();
    }
    Event {
        class_id,
        start_time: begin as f32 / rate,
        end_time: (begin + length) as f32 / rate,
        low_freq: f0.min(f1),
        high_freq: f0.max(f1),
    }
}
