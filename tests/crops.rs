use serde_json::Value;
use std::fs;
use waylon::{
    Audio, ModelTask, Result,
    dataset::{Dataset, convert},
};

#[test]
fn nested_events_match_whole_recording_crops_in_manifest_order() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let audio = Audio::new(
        (0..32_007).map(|i| (i % 997) as f32 / 997. - 0.5).collect(),
        8000,
    )?;
    audio.write_wav(root.join("a.wav"))?;
    fs::write(root.join("data.yaml"), "task: segment\ntrain: train.csv\n")?;
    let mut rows = String::from("path,label,start,end,group\n");
    // Deliberately unsorted, with a chain of partial overlaps and an event
    // that contains many shorter events ending in reverse order.
    for (name, start, end) in [
        ("tail", 3.99, 4.),
        ("middle", 2.44, 3.37),
        ("cross", 2., 2.76),
        ("outer", 0.01, 2.2),
    ] {
        rows.push_str(&format!("a.wav,{name},{start},{end},site\n"));
    }
    for i in (0..32).rev() {
        let delta = i as f32 / 100.;
        rows.push_str(&format!(
            "a.wav,tone,{},{},site\n",
            0.2 + delta,
            1.2 - delta
        ));
    }
    fs::write(root.join("train.csv"), rows)?;
    let source = Dataset::load(root)?;
    let out = root.join("clips");
    let padding = 0.0375;
    for preview in [true, false] {
        let report = convert(root, ModelTask::Classify, &out, padding, preview)?;
        assert_eq!(report.output_recordings, 36);
        assert_eq!(out.exists(), !preview);
    }
    let provenance = fs::read_to_string(out.join("sources.jsonl"))?;
    let mut labels = csv::Reader::from_path(out.join("train.csv"))?;
    let events = &source.train[0].intervals;
    assert_eq!(provenance.lines().count(), events.len());
    for (index, ((event, line), record)) in events
        .iter()
        .zip(provenance.lines())
        .zip(labels.records())
        .enumerate()
    {
        let n = audio.samples.len();
        let rate = audio.sample_rate as f32;
        let start = (((event.start_time - padding) * rate).floor() as usize).min(n - 1);
        let end = (((event.end_time + padding) * rate).ceil() as usize).clamp(start + 1, n);
        let file = format!("train/000000-{index:05}.wav");
        let label = &source.class_names[event.class_id];
        assert_eq!(
            record?.iter().collect::<Vec<_>>(),
            [file.as_str(), "site", label.as_str()]
        );
        let entry: Value = serde_json::from_str(line)?;
        assert_eq!(entry["samples"], serde_json::json!([start, end]));
        assert_eq!(entry["file"], file);
        let original = Audio::new(audio.samples[start..end].to_vec(), audio.sample_rate)?;
        original.write_wav(root.join("reference.wav"))?;
        assert_eq!(
            fs::read(out.join(file))?,
            fs::read(root.join("reference.wav"))?,
            "event {index}"
        );
    }
    Ok(())
}

#[test]
fn both_preview_and_conversion_reject_late_errors() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let recording = root.join("a.wav");
    let out = root.join("clips");
    Audio::new(vec![0.; 16_000], 16_000)?.write_wav(&recording)?;
    fs::write(root.join("data.yaml"), "task: detect\ntrain: train.csv\n")?;
    for (end, high, error) in [
        ("1.02", 400, "duration"),
        ("0.8", 8100, "Nyquist"),
        ("0.8", 400, "truncated"),
    ] {
        fs::write(
            root.join("train.csv"),
            format!(
                "path,label,start,end,low_hz,high_hz\na.wav,tone,0,0.1,100,200\na.wav,tone,0.6,{end},200,{high}\n"
            ),
        )?;
        if error == "truncated" {
            fs::OpenOptions::new()
                .write(true)
                .open(&recording)?
                .set_len(60_000)?;
        }
        for preview in [true, false] {
            let err = convert(root, ModelTask::Classify, &out, 0., preview).unwrap_err();
            assert!(format!("{err:#}").contains(error), "{err:#}");
            assert!(!out.exists());
            assert_eq!(fs::read_dir(root)?.count(), 3);
        }
    }
    Ok(())
}
