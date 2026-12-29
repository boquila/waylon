mod common;

use common::Project;
use std::{fs, path::Path};
use waylon::{
    Audio, Detection, ModelTask, Prediction, Result, Segment,
    dataset::{
        ConvertOptions, Dataset, Interval, SplitOptions, convert, convert_with_options, inspect,
        resample, split,
    },
    tables::PredictionCsv,
};

fn recording(root: &Path, file: &str) -> Result<()> {
    Audio::new(vec![0.1; 8000], 8000)?.write_wav(root.join(file))
}

#[test]
fn dcase_tsv_and_native_csv_preserve_overlaps_and_negatives() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    for file in ["a.wav", "b.wav", "v.wav"] {
        recording(root, file)?;
    }
    fs::write(
        root.join("data.yaml"),
        "task: segment\ntrain: train.tsv\nval: val.csv\nnames: [high, low]\n",
    )?;
    fs::write(
        root.join("train.tsv"),
        "filename\tonset\toffset\tevent_label\n\
         a.wav\t0.5\t1\tlow\n\
         a.wav\t0\t0.5\tlow\n\
         a.wav\t0.25\t0.75\thigh\n\
         a.wav\t0.25\t0.75\thigh\n\
         b.wav\n",
    )?;
    fs::write(
        root.join("val.csv"),
        "path,class_id,start_time,end_time,confidence\nv.wav,1,0,1,0.75\n",
    )?;
    let data = Dataset::load(root)?;
    let a = &data.train[0];
    assert_eq!(a.labels, [0, 1]);
    assert!(a.events.is_empty());
    assert_eq!(a.intervals.len(), 3);
    assert_eq!(
        a.intervals[1],
        Interval {
            class_id: 0,
            start_time: 0.25,
            end_time: 0.75
        }
    );
    assert!(data.train[1].intervals.is_empty());
    assert_eq!(data.val[0].intervals[0].class_id, 1);
    let summary = inspect(root, true, 1)?;
    assert_eq!(summary.invalid_audio, 0);
    assert_eq!(summary.totals.background_recordings, 1);
    assert_eq!(summary.totals.labels, 4);
    assert_eq!(summary.totals.classes[1].recordings, 2);
    assert_eq!(summary.totals.classes[1].labels, 3);

    let out = root.join("resampled");
    resample(root, &out, 4000, false)?;
    let sampled = Dataset::load(&out)?;
    assert_eq!(sampled.train[0].intervals, a.intervals);
    assert_eq!(sampled.val[0].intervals, data.val[0].intervals);
    assert_eq!(inspect(&out, true, 1)?.invalid_audio, 0);
    Ok(())
}

#[test]
fn rejects_partial_invalid_or_frequency_coordinates() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    recording(root, "a.wav")?;
    fs::write(
        root.join("data.yaml"),
        "task: segment\ntrain: rows.csv\nnames: [note]\n",
    )?;
    let rows = root.join("rows.csv");
    for row in [
        "a.wav,note,,1",
        "a.wav,note,0,",
        "a.wav,note,0.1",
        "a.wav,,0,1",
        "a.wav,note,0.2,0.2",
        "a.wav,note,0.4,0.3",
        "a.wav,note,-0.1,1",
        "a.wav,note,NaN,1",
        "a.wav,note,0,inf",
        "a.wav,note,0,1,2",
        "a.wav,note,0,1\na.wav",
    ] {
        fs::write(&rows, format!("path,label,start,end\n{row}\n"))?;
        let err = Dataset::load(root).unwrap_err();
        assert!(format!("{err:#}").contains("rows.csv"), "{row}");
    }
    for bad in [
        "path,label,start\na.wav,note,0",
        "path,label,start,end,low_freq,high_freq\na.wav,note,0,1,100,200",
        "path,label,start,end,low_hz\na.wav,note,0,1,",
    ] {
        fs::write(&rows, bad)?;
        assert!(Dataset::load(root).is_err(), "{bad}");
    }
    fs::write(&rows, "path,label,start,end\na.wav,note,0,1.001\n")?;
    assert_eq!(inspect(root, true, 1)?.invalid_audio, 1);
    let windows = root.join("out");
    let result = convert_with_options(
        root,
        ModelTask::Tag,
        &windows,
        ConvertOptions {
            window_size: Some(0.5),
            ..Default::default()
        },
    );
    assert!(format!("{:#}", result.unwrap_err()).contains("duration"));
    assert!(!windows.exists());
    Ok(())
}

#[test]
fn timed_conversions_preserve_groups_and_exact_clip_boundaries() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    recording(root, "a.wav")?;
    recording(root, "b.wav")?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: train.csv\nnames: [a, b]\n",
    )?;
    fs::write(
        root.join("train.csv"),
        "path,label,start,end,low_hz,high_hz,group\n\
         a.wav,a,0,0.25,10,20,site\n\
         a.wav,a,0,0.25,20,40,site\n\
         a.wav,b,0.25,0.75,100,200,site\n\
         b.wav,,,,,,site\n",
    )?;
    let timed = root.join("timed");
    for dry_run in [true, false] {
        let report = convert(root, ModelTask::Segment, &timed, 0., dry_run)?;
        assert_eq!(report.output_recordings, 2);
        assert_eq!(report.output_labels, 2);
        assert_eq!(timed.exists(), !dry_run);
    }
    let data = Dataset::load(&timed)?;
    assert_eq!(data.task, ModelTask::Segment);
    assert_eq!(data.train[0].path, root.join("a.wav").canonicalize()?);
    assert!(data.train[0].events.is_empty());
    assert_eq!(data.train[0].intervals.len(), 2);

    let tags = root.join("tags");
    let report = convert_with_options(
        &timed,
        ModelTask::Tag,
        &tags,
        ConvertOptions {
            window_size: Some(0.25),
            ..Default::default()
        },
    )?;
    assert_eq!(report.output_recordings, 8);
    assert_eq!(report.output_labels, 3);
    let labels: Vec<_> = Dataset::load(&tags)?
        .train
        .into_iter()
        .map(|r| r.labels)
        .collect();
    assert_eq!(
        labels,
        [
            vec![0],
            vec![1],
            vec![1],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![]
        ]
    );
    assert_eq!(
        fs::read_to_string(tags.join("train.csv"))?
            .matches(",site,")
            .count(),
        8
    );
    let crops = root.join("crops");
    let report = convert(&timed, ModelTask::Classify, &crops, 0., false)?;
    assert_eq!(report.skipped_backgrounds, 1);
    let crops = Dataset::load(&crops)?;
    assert_eq!(Audio::from_file(&crops.train[0].path)?.samples.len(), 2000);
    assert_eq!(Audio::from_file(&crops.train[1].path)?.samples.len(), 4000);
    Ok(())
}

#[test]
fn reviewed_csv_reloads_empty_and_positive_recordings_for_both_timed_tasks() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    recording(root, "a.wav")?;
    recording(root, "b,0.wav")?;
    let segment = Segment {
        class_id: 0,
        class_name: "a,β".into(),
        start_time: 0.1,
        end_time: 0.5,
        confidence: 0.75,
    };
    let event = Detection {
        class_id: segment.class_id,
        class_name: segment.class_name.clone(),
        start_time: segment.start_time,
        end_time: segment.end_time,
        confidence: segment.confidence,
        low_freq: 300.,
        high_freq: 600.,
    };
    for (task, hits, empty) in [
        (
            ModelTask::Segment,
            Prediction::Segments(vec![segment.clone()]),
            Prediction::Segments(Vec::new()),
        ),
        (
            ModelTask::Detect,
            Prediction::Detections(vec![event.clone()]),
            Prediction::Detections(Vec::new()),
        ),
    ] {
        let mut table = PredictionCsv::new(Vec::new()).include_empty(true);
        table.write("b,0.wav", &empty)?;
        table.write("a.wav", &hits)?;
        let combined = table.finish()?;
        let mut first = Vec::new();
        empty.write_csv_with_empty("b,0.wav", &mut first, true)?;
        assert!(combined.starts_with(&first));
        assert_eq!(std::str::from_utf8(&first)?.lines().count(), 2);
        let mut default = Vec::new();
        empty.write_csv("b,0.wav", &mut default)?;
        assert_eq!(std::str::from_utf8(&default)?.lines().count(), 1);
        fs::write(root.join("review.csv"), &combined)?;
        fs::write(
            root.join("data.yaml"),
            format!("task: {task}\ntrain: review.csv\n"),
        )?;
        let data = Dataset::load(root)?;
        assert_eq!(data.train.len(), 2);
        assert!(data.train[1].labels.is_empty());
        assert_eq!(data.class_names, [segment.class_name.as_str()]);
        if task == ModelTask::Segment {
            assert!(hits.write_raven(Vec::new()).is_err());
            assert!(!std::str::from_utf8(&combined)?.contains("freq"));
            assert_eq!(data.train[0].intervals, [segment.interval()]);
            assert!(data.train[0].events.is_empty());
        } else {
            assert_eq!(data.train[0].events, [event.event()]);
        }
    }
    Ok(())
}

#[test]
fn demo_and_split_keep_time_only_labels() -> Result<()> {
    let p = Project::demo("segment");
    let source = p.path().join("demo");
    let data = Dataset::load(&source)?;
    assert_eq!(data.val[2].intervals.len(), 2);
    assert!(data.val[3].intervals.is_empty());
    let out = p.path().join("parts");
    split(
        &source,
        &out,
        SplitOptions {
            test: 0.25,
            ..Default::default()
        },
    )?;
    let result = Dataset::load(&out)?;
    assert!(!result.test.is_empty());
    for (_, records) in result.splits() {
        for record in records {
            assert!(data.train.contains(record) || data.val.contains(record));
        }
    }
    let report = inspect(&out, true, 2)?;
    assert_eq!((report.invalid_audio, report.split_leaks), (0, 0));
    assert_eq!(report.totals.labels, 32);
    assert_eq!(report.totals.background_recordings, 8);
    Ok(())
}
