use burn_store::{ModuleSnapshot, SafetensorsStore};
use std::{fs, path::Path, process::Command};
use waylon::{
    Audio, Classification, Detection, Device, Embeddings, ModelId, ModelSpec, ModelTask,
    Prediction, Result, dataset::Dataset, pack_weights_to, tables::PredictionCsv,
};

fn clip(path: &Path) -> Result<()> {
    let samples = (0..7654).map(|i| (i as f32 * 0.21).sin()).collect();
    Audio::new(samples, 16000)?.write_wav(path)
}

#[test]
fn raven_and_csv_preserve_events_and_literal_quotes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let name = "song, α.wav";
    clip(&root.join(name))?;
    let event = Detection {
        class_id: 0,
        class_name: "\"low\", α".to_owned(),
        confidence: 0.88,
        start_time: 0.00002,
        end_time: 0.312345,
        low_freq: 185.125,
        high_freq: 3125.1,
    };
    let prediction = Prediction::Detections(vec![event.clone()]);
    let mut raven = Vec::new();
    prediction.write_raven(&mut raven)?;
    let table = std::str::from_utf8(&raven)?;
    let mut lines = table.lines();
    assert_eq!(
        lines.next().unwrap(),
        "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tLabel\tConfidence"
    );
    let row = lines.next().unwrap();
    assert!(row.starts_with("1\tSpectrogram 1\t1\t"));
    assert!(row.ends_with("\t\"low\", α\t0.88"));
    assert_eq!(row.matches('\t').count(), 8);
    fs::write(root.join("review.txt"), &raven)?;
    prediction.write_csv(name, fs::File::create(root.join("review.csv"))?)?;
    for source in ["{audio: 'song, α.wav', raven: review.txt}", "review.csv"] {
        fs::write(
            root.join("data.yaml"),
            format!("task: detect\ntrain: {source}\n"),
        )?;
        let dataset = Dataset::load(root)?;
        assert_eq!(dataset.class_names, [event.class_name.as_str()]);
        assert_eq!(dataset.train[0].events, [event.event()]);
    }
    let invalid = Prediction::Detections(vec![Detection {
        class_name: "a\tb".into(),
        ..event
    }]);
    assert!(invalid.write_raven(Vec::new()).is_err());
    Ok(())
}

#[test]
fn raven_counts_one_event_per_selection_across_views() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    clip(&root.join("clip.wav"))?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: {audio: clip.wav, raven: review.txt}\n",
    )?;
    let table = concat!(
        "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tAnnotation\n",
        "1\tWaveform 1\t1\t0.01\t0.2\t400\t1500\tcall\n",
        "2\tSpectrogram 1\t1\t0.21\t0.4\t400\t1500\tcall\n",
        "1\tSpectrogram 1\t1\t0.01\t0.2\t400\t1500\tcall\n",
    );
    for column in ["Annotation", "Species"] {
        fs::write(root.join("review.txt"), table.replace("Annotation", column))?;
        let dataset = Dataset::load(root)?;
        assert_eq!(dataset.class_names, ["call"]);
        let events = &dataset.train[0].events;
        assert_eq!(events.len(), 2);
        assert_eq!([events[0].start_time, events[1].start_time], [0.01, 0.21]);
    }
    fs::write(root.join("review.txt"), table.replace("1500", "NaN"))?;
    assert!(Dataset::load(root).is_err());
    Ok(())
}

#[test]
fn csv_quotes_labels_and_empty_tables_keep_their_header() -> Result<()> {
    let label = Classification {
        class_id: 0,
        class_name: "a, \"b\"\nc".into(),
        confidence: 0.75,
        start_time: 0.,
        end_time: 1.,
    };
    for result in [
        Prediction::Classifications(vec![label.clone()]),
        Prediction::Tags(vec![label.clone()]),
    ] {
        let mut bytes = vec![];
        result.write_csv("x,y.wav", &mut bytes)?;
        let mut reader = csv::Reader::from_reader(bytes.as_slice());
        assert_eq!(
            reader.headers()?.iter().collect::<Vec<_>>(),
            ["path", "label", "start_time", "end_time", "confidence"]
        );
        let row = reader.records().next().unwrap()?;
        assert_eq!(&row[0], "x,y.wav");
        assert_eq!(row[1], label.class_name);
        assert!(result.write_raven(Vec::new()).is_err());
    }
    let empty = Prediction::Detections(vec![]);
    let mut bytes = vec![];
    empty.write_raven(&mut bytes)?;
    assert_eq!(std::str::from_utf8(&bytes)?.lines().count(), 1);
    bytes.clear();
    empty.write_csv("example.wav", &mut bytes)?;
    assert_eq!(
        std::str::from_utf8(&bytes)?,
        "path,label,start_time,end_time,low_freq,high_freq,confidence\n"
    );
    let embeddings = Prediction::Embeddings(Embeddings {
        audio_embedding: vec![],
        windows: vec![],
    });
    assert!(embeddings.write_csv("x.wav", Vec::new()).is_err());
    let mut table = PredictionCsv::new(Vec::new());
    let no_hits = Prediction::Tags(Vec::new());
    let hits = Prediction::Tags(vec![label.clone()]);
    table.write("no.wav", &no_hits)?;
    table.write("first.wav", &hits)?;
    table.write("still-none.wav", &no_hits)?;
    table.write("last.wav", &hits)?;
    assert!(table.write("wrong.wav", &empty).is_err());
    assert!(table.write("wrong.wav", &embeddings).is_err());
    let bytes = table.finish()?;
    let records = csv::Reader::from_reader(bytes.as_slice())
        .into_records()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(records.len(), 2);
    assert_eq!(&records[0][0], "first.wav");
    assert_eq!(&records[1][0], "last.wav");
    assert_eq!(&records[1][1], label.class_name);
    Ok(())
}

fn model(root: &Path, task: ModelTask) -> Result<()> {
    let weights = root.join("weights.safetensors");
    let manifest = root.join("model.json");
    let mut spec = ModelSpec::new(ModelId::TinyCnn, task, vec!["call".into()]);
    spec.audio.window_size = 0.32;
    spec.audio.stride = 0.16;
    spec.audio.n_bins = 32;
    if task == ModelTask::Segment {
        // Silence maps to zero so the randomly initialized head cannot saturate.
        spec.audio.compression = waylon::features::Compression::Pcen;
    }
    spec.init(&Device::flex())?
        .save_into(&mut SafetensorsStore::from_file(&weights))?;
    fs::write(&manifest, serde_json::to_vec(&spec)?)?;
    pack_weights_to(spec.architecture, weights, manifest, root.join("best.bpk"))?;
    Ok(())
}

#[test]
fn predict_recognizes_single_file_output_suffixes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    model(root, ModelTask::Detect)?;
    clip(&root.join("clip.wav"))?;
    for (name, prefix) in [
        ("events.CSV", "path,label,start_time"),
        ("clip.wav.selections.txt", "Selection\tView\tChannel"),
        ("result.svg", "<svg "),
        ("result.json", "["),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_waylon"))
            .current_dir(root)
            .args([
                "predict", "--model", "best.bpk", "--source", "clip.wav", "-o", name, "--quiet",
            ])
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let contents = fs::read_to_string(root.join(name))?;
        assert!(contents.starts_with(prefix), "{name}");
    }
    Ok(())
}

#[test]
fn recording_tags_keep_multiple_labels_and_blank_negatives() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    clip(&root.join("a.wav"))?;
    clip(&root.join("b.wav"))?;
    let mut table = PredictionCsv::new(fs::File::create(root.join("tags.csv"))?)
        .recording_labels(true)
        .include_empty(true);
    table.write("a.wav", &Prediction::Tags(vec![]))?;
    let label = |id, name: &str| Classification {
        class_id: id,
        class_name: name.into(),
        confidence: 0.75,
        start_time: 0.,
        end_time: 0.4,
    };
    table.write(
        "b.wav",
        &Prediction::Tags(vec![label(0, "a,b"), label(1, "c|d")]),
    )?;
    table.finish()?;
    assert!(fs::read_to_string(root.join("tags.csv"))?.contains("\na.wav,,\n"));
    fs::write(root.join("data.yaml"), "task: tag\ntrain: tags.csv\n")?;
    let data = Dataset::load(root)?;
    assert_eq!(Dataset::load(root.join("tags.csv"))?, data);
    assert_eq!(data.class_names, ["a,b", "c|d"]);
    assert!(data.train[0].labels.is_empty());
    assert_eq!(data.train[1].labels, [0, 1]);
    Ok(())
}

#[test]
fn tag_and_label_columns_are_mutually_exclusive() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let table = dir.path().join("labels.csv");
    clip(&dir.path().join("a.wav"))?;
    fs::write(&table, "path,tag,label\na.wav,call,other\n")?;
    let err = Dataset::load(table).unwrap_err();
    assert!(format!("{err:#}").contains("exactly 1 label column"));
    Ok(())
}

#[test]
fn cli_aggregate_csv_round_trips_classification_and_tag_splits() -> Result<()> {
    for (task, column) in [(ModelTask::Classify, "label"), (ModelTask::Tag, "tag")] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        model(root, task)?;
        clip(&root.join("clip.wav"))?;
        let predict = |flags: &[&str]| -> Result<Vec<Classification>> {
            let result = Command::new(env!("CARGO_BIN_EXE_waylon"))
                .current_dir(root)
                .args([
                    "predict",
                    "--model",
                    "best.bpk",
                    "--source",
                    "clip.wav",
                    "--top-k",
                    "1",
                    "--confidence",
                    "0",
                    "--json",
                ])
                .args(flags)
                .output()?;
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            Ok(serde_json::from_slice(&result.stdout)?)
        };
        for (flag, file) in [("--csv", "all.csv"), ("--output", "one.csv")] {
            let labels = predict(&["--aggregate", flag, file])?;
            assert_eq!(labels.len(), 1);
            let mut reader = csv::Reader::from_path(root.join(file))?;
            assert_eq!(
                reader.headers()?.iter().collect::<Vec<_>>(),
                ["path", column, "confidence"]
            );
            let row = reader.records().next().unwrap()?;
            assert_eq!(row[2].parse::<f32>()?, labels[0].confidence);
            let standalone = Dataset::for_training(root.join(file), false)?;
            assert_eq!(standalone.task, task);
            fs::write(
                root.join("data.yaml"),
                format!("task: {task}\ntrain: {file}\n"),
            )?;
            let data = Dataset::load(root)?;
            assert_eq!(standalone, data);
            assert_eq!(data.train.len(), 1);
            assert_eq!(data.train[0].labels, [0]);
            assert_eq!(data.class_names, ["call"]);
        }
        let labels = predict(&["--csv", "windows.csv"])?;
        assert!(labels.len() > 1);
        let timed = csv::Reader::from_path(root.join("windows.csv"))?
            .into_records()
            .collect::<csv::Result<Vec<_>>>()?;
        assert_eq!(timed.len(), labels.len());
        for (row, label) in timed.iter().zip(labels) {
            assert_eq!(row[2].parse::<f32>()?, label.start_time);
            assert_eq!(row[3].parse::<f32>()?, label.end_time);
        }
    }
    Ok(())
}

#[test]
fn cli_include_empty_keeps_valid_negatives_and_skips_decoder_failures() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    model(root, ModelTask::Segment)?;
    fs::create_dir(root.join("audio"))?;
    Audio::new(vec![0.; 7654], 16000)?.write_wav(root.join("audio/a.wav"))?;
    fs::write(root.join("audio/b.wav"), b"broken")?;
    let predict = |source: &str, flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_waylon"))
            .current_dir(root)
            .args([
                "predict",
                "--model",
                "best.bpk",
                "--confidence",
                "1",
                "--include-empty",
                "--quiet",
                "--source",
                source,
            ])
            .args(flags)
            .output()
    };
    let combined = predict("audio", &["--csv", "all.csv", "--skip-errors"])?;
    assert!(
        combined.status.success(),
        "{}",
        String::from_utf8_lossy(&combined.stderr)
    );
    assert!(String::from_utf8_lossy(&combined.stderr).contains("b.wav"));
    assert!(predict("audio/a.wav", &["-o", "one.csv"])?.status.success());
    let all = fs::read(root.join("all.csv"))?;
    assert_eq!(all, fs::read(root.join("one.csv"))?);
    let records = csv::Reader::from_reader(all.as_slice())
        .into_records()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(records.len(), 1);
    assert!(Path::new(&records[0][0]).ends_with("audio/a.wav"));
    assert!(records[0].iter().skip(1).all(str::is_empty));
    assert!(
        !predict("audio/a.wav", &["-o", "out.json"])?
            .status
            .success()
    );
    assert!(!root.join("out.json").exists());

    // Review the exported negative alongside a manually annotated call.
    clip(&root.join("call.wav"))?;
    let mut reviewed = all;
    reviewed.extend_from_slice(b"call.wav,call,0.1,0.3,1\n");
    fs::write(root.join("events.csv"), reviewed)?;
    for args in [
        &[
            "data",
            "inspect",
            "--path",
            "events.csv",
            "--check",
            "--verify-audio",
        ][..],
        &[
            "data",
            "split",
            "--path",
            "events.csv",
            "--out-dir",
            "split",
        ],
        &[
            "data",
            "convert",
            "--path",
            "events.csv",
            "--to",
            "classify",
            "--out-dir",
            "clips",
        ],
        #[cfg(feature = "training")]
        &[
            "train",
            "--model",
            "best.bpk",
            "--data",
            "events.csv",
            "--batch",
            "2",
            "--dry-run",
        ],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_waylon"))
            .current_dir(root)
            .env("RAYON_NUM_THREADS", "2")
            .args(args)
            .output()?;
        assert!(
            output.status.success(),
            "{args:?} {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let split = Dataset::load(root.join("split"))?;
    assert_eq!(split.task, ModelTask::Segment);
    assert_eq!(split.train[0].intervals.len(), 1);
    assert!(split.val[0].labels.is_empty());
    assert_eq!(Dataset::load(root.join("clips"))?.train.len(), 1);
    Ok(())
}

#[test]
fn cli_combined_csv_is_atomic_across_batches_and_skips_bad_audio_on_request() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    model(root, ModelTask::Tag)?;
    fs::create_dir_all(root.join("audio/trip"))?;
    clip(&root.join("audio/a.wav"))?;
    fs::write(root.join("audio/b.wav"), b"broken")?;
    clip(&root.join("audio/trip/c.wav"))?;
    let predict = |file: &str, flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_waylon"))
            .current_dir(root)
            .args([
                "predict", "--model", "best.bpk", "--source", "audio", "--csv", file,
            ])
            .args(flags)
            .output()
    };
    let path = root.join("joined.csv");
    // The second batch fails after the first has written a valid row.
    assert!(
        !predict("joined.csv", &["--batch", "1", "--confidence", "0"])?
            .status
            .success()
    );
    assert!(!path.exists());
    let flags = [
        "--skip-errors",
        "--aggregate",
        "--confidence",
        "0",
        "--plot",
        "plots",
        "--quiet",
    ];
    let run = predict("joined.csv", &flags)?;
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(run.stdout.is_empty());
    assert!(String::from_utf8_lossy(&run.stderr).contains("b.wav"));
    assert!(root.join("plots/trip/c.wav.svg").is_file());
    let before = fs::read(&path)?;
    let records = csv::Reader::from_reader(before.as_slice())
        .into_records()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(records.len(), 2);
    for (row, name) in records.iter().zip(["audio/a.wav", "audio/trip/c.wav"]) {
        assert!(Path::new(&row[0]).is_absolute() && Path::new(&row[0]).ends_with(name));
        assert_eq!(&row[1], "call");
        assert_eq!(row.len(), 3);
        assert!((0.0..=1.0).contains(&row[2].parse::<f32>()?));
    }
    assert!(!predict("joined.csv", &["--skip-errors"])?.status.success());
    assert_eq!(fs::read(path)?, before);
    for flags in [
        &["--output", "out"][..],
        &["--format", "csv"],
        &["--skip-existing"],
        &["--embeddings"],
        &["--patch-embeddings"],
    ] {
        assert_eq!(predict("unused.csv", flags)?.status.code(), Some(2));
    }
    assert!(!root.join("unused.csv").exists());
    for collision in ["new", "new/trip/c.wav.svg", "new/sub/../trip/c.wav.svg"] {
        assert!(
            !predict(collision, &["--plot", "new", "--skip-errors"])?
                .status
                .success()
        );
        assert!(!root.join("new").exists());
    }
    Ok(())
}

#[test]
fn cli_exports_nested_recordings_and_converts_reviewed_raven_tables() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir_all(root.join("audio/trip"))?;
    clip(&root.join("audio/trip/a.wav"))?;
    clip(&root.join("audio/b.wav"))?;
    model(root, ModelTask::Detect)?;
    let cmd = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_waylon"))
            .current_dir(root)
            .args(args)
            .output()
    };
    let predict = |format: &str, output: &str| {
        cmd(&[
            "predict",
            "--model",
            "best.bpk",
            "--source",
            "audio",
            "--confidence",
            "0",
            "--max-detections",
            "3",
            "--format",
            format,
            "--output",
            output,
            "--json",
        ])
    };
    let run = predict("raven", "tables")?;
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let json: Vec<serde_json::Value> = std::str::from_utf8(&run.stdout)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    assert_eq!(json.len(), 2);
    let events: Vec<Detection> = serde_json::from_value(json[1]["prediction"].clone())?;
    assert!(!events.is_empty());
    let path = root.join("tables/trip/a.wav.selections.txt");
    let before = fs::read(&path)?;
    assert!(!predict("raven", "tables")?.status.success());
    assert_eq!(fs::read(&path)?, before);
    assert!(predict("csv", "csv")?.status.success());
    for (source, csv) in [("audio", "all.csv"), ("audio/b.wav", "one.csv")] {
        let run = cmd(&[
            "predict",
            "--model",
            "best.bpk",
            "--source",
            source,
            "--confidence",
            "0",
            "--max-detections",
            "3",
            "--csv",
            csv,
            "--quiet",
        ])?;
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
    }
    let first = fs::read_to_string(root.join("csv/b.wav.csv"))?;
    let second = fs::read_to_string(root.join("csv/trip/a.wav.csv"))?;
    assert_eq!(fs::read_to_string(root.join("one.csv"))?, first);
    assert_eq!(
        fs::read_to_string(root.join("all.csv"))?,
        first + second.split_once('\n').unwrap().1
    );
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: csv/trip/a.wav.csv\n",
    )?;
    let csv = Dataset::load(root)?;
    assert_eq!(Dataset::load(root.join("csv/trip/a.wav.csv"))?, csv);
    // Simulate deleting every selection for one recording in Raven.
    Prediction::Detections(vec![])
        .write_raven(fs::File::create(root.join("tables/b.wav.selections.txt"))?)?;
    fs::write(
        root.join("data.yaml"),
        "task: detect\ntrain: {audio: audio, raven: tables}\n",
    )?;
    let dataset = Dataset::load(root)?;
    assert!(dataset.train[0].events.is_empty());
    assert_eq!(dataset.train[1].events, csv.train[0].events);
    assert_eq!(dataset.train[1].events.len(), events.len());
    for event in events {
        assert!(event.end_time <= 7654. / 16000.);
        assert!(dataset.train[1].events.contains(&event.event()));
    }
    let output = cmd(&[
        "data",
        "convert",
        "--path",
        "data.yaml",
        "--to",
        "classify",
        "--out-dir",
        "crops",
    ])?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        Dataset::load(root.join("crops"))?.train.len(),
        dataset.train[1].events.len()
    );
    Ok(())
}
