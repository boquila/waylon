mod common;

use std::{fs, path::Path};
use waylon::{
    Audio, Device, Model, ModelTask, Predictor, Result, SearchMatch, SearchOptions, SearchQuery,
    features::Compression, recording_paths,
};

const RATE: u32 = 16000;
const WINDOW: usize = 5120;

fn model(root: &Path) -> Result<Model> {
    seeded_model(root, 42)
}

fn seeded_model(root: &Path, seed: u64) -> Result<Model> {
    let output = root.join("model.bpk");
    let mut spec = common::tiny_spec(ModelTask::Classify, &["a", "b"], 0.32);
    spec.audio.compression = Compression::Pcen;
    Device::flex().seed(seed);
    common::pack_model(&output, &spec)?;
    Model::new(output)
}

fn tone(step: f32) -> Vec<f32> {
    (0..WINDOW).map(|i| (step * i as f32).sin()).collect()
}

#[test]
fn recording_tables_keep_first_paths_and_ignore_annotations() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let a = root.join("a.wav");
    let b = root.join("b, 2.wav");
    fs::write(&a, [])?;
    fs::write(&b, [])?;
    fs::hard_link(&a, root.join("alias.wav"))?;
    let csv = root.join("val.CSV");
    fs::write(
        &csv,
        "class_id,file\n3,\"b, 2.wav\"\n4,a.wav\n5,\"b, 2.wav\"\n6,alias.wav\n",
    )?;
    assert_eq!(recording_paths(&csv)?, [b.clone(), a.clone()]);
    let tsv = root.join("events.tsv");
    fs::write(
        &tsv,
        "filename\tonset\toffset\tevent_label\na.wav\t0\t0.3\tlow\nb, 2.wav\n",
    )?;
    assert_eq!(recording_paths(&tsv)?, [a, b]);
    for bad in [
        "label\nhigh\n",
        "path,file\na.wav,a.wav\n",
        "path\n",
        "path,label\n,low\n",
        "path\nval.CSV\n",
        "path,a,b\na.wav,x\n",
    ] {
        fs::write(&csv, bad)?;
        assert!(format!("{:#}", recording_paths(&csv).unwrap_err()).contains("val.CSV"));
    }
    // A folder scan ignores tables, including malformed ones.
    assert_eq!(recording_paths(root)?.len(), 3);
    Ok(())
}

#[test]
fn cli_predict_search_and_index_read_only_listed_recordings() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    model(root)?;
    let clip = Audio::new(tone(0.13), RATE)?;
    fs::create_dir_all(root.join("split/site"))?;
    for name in ["split/site/a.wav", "split/other.wav", "a.wav", "query.wav"] {
        clip.write_wav(root.join(name))?;
    }
    let table = root.join("split/val.csv");
    fs::write(
        &table,
        "path,label\nsite/a.wav,low\nsite/a.wav,high\nmissing.wav,\n../a.wav,\n",
    )?;
    let run = |cmd, args: &[&str]| {
        common::command(root)
            .env_remove("RAYON_NUM_THREADS")
            .args([cmd, "--model", "model.bpk", "--device", "cpu", "--json"])
            .args(args)
            .output()
    };
    let source = ["--source", "split/val.csv", "--skip-errors"];
    let predict = run(
        "predict",
        &[&source[..], &["-o", "results.json", "--plot", "plots"]].concat(),
    )?;
    let direct = run("search", &[&source[..], &["--query", "query.wav"]].concat())?;
    let made = run("index", &[&source[..], &["-o", "val.wli"]].concat())?;
    for output in [&predict, &direct, &made] {
        let warning = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && warning.contains("missing.wav"),
            "{warning}"
        );
    }
    let rows: Vec<serde_json::Value> =
        serde_json::from_slice(&fs::read(root.join("results.json"))?)?;
    let hits: Vec<SearchMatch> = serde_json::from_slice(&direct.stdout)?;
    assert_eq!((rows.len(), hits.len()), (2, 2));
    for ((row, hit), path) in rows
        .iter()
        .zip(hits)
        .zip(["split/site/a.wav", "split/../a.wav"])
    {
        assert_eq!(Path::new(row["source"].as_str().unwrap()), Path::new(path));
        assert_eq!(hit.source, Path::new(path));
    }
    assert!(root.join("plots/site/a.wav.svg").is_file());
    assert!(!root.join("a.wav.svg").exists());
    let external = fs::read_dir(root.join("plots/_external"))?
        .next()
        .unwrap()?
        .path();
    assert!(external.join("a.wav.svg").is_file());
    let indexed = run("search", &["--index", "val.wli", "--query", "query.wav"])?;
    let hits: Vec<SearchMatch> = serde_json::from_slice(&indexed.stdout)?;
    assert_eq!(hits.len(), 2);
    assert_eq!(
        hits[1].source.canonicalize()?,
        root.join("a.wav").canonicalize()?
    );

    let absolute = root.join("split/site/a.wav");
    #[cfg(unix)]
    let absolute = absolute.canonicalize()?;
    fs::write(&table, format!("path\n{}\n", absolute.display()))?;
    let single = run("predict", &[&source[..], &["-o", "files"]].concat())?;
    assert!(single.status.success());
    assert!(root.join("files/site/a.wav.json").is_file());
    assert!(!root.join("split/site/a.wav.json").exists());
    #[cfg(unix)]
    {
        fs::create_dir(root.join("linked"))?;
        std::os::unix::fs::symlink(root, root.join("linked/site"))?;
        let escape = run("predict", &[&source[..], &["-o", "linked"]].concat())?;
        assert!(!escape.status.success());
        assert!(String::from_utf8_lossy(&escape.stderr).contains("escapes"));
        assert!(!root.join("a.wav.json").exists());
    }
    Ok(())
}

#[test]
fn cli_ranks_across_folders_and_keeps_earlier_ties() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let model = model(root)?;
    let folder = root.join("source");
    fs::create_dir_all(folder.join("nested"))?;
    assert!(recording_paths(&folder).is_err());
    let first = folder.join("a.wav");
    let second = folder.join("nested/b.WAV");
    let silence = folder.join("z.wav");
    let query = Audio::new(tone(0.13), RATE)?;
    query.write_wav(root.join("query.wav"))?;
    query.write_wav(&second)?;
    Audio::new(query.samples.repeat(2), RATE)?.write_wav(&first)?;
    Audio::new(vec![0.; WINDOW], RATE)?.write_wav(&silence)?;
    fs::write(folder.join("ignore.txt"), "not audio")?;
    let hits = model.search(&query, [&folder], SearchOptions::default())?;
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].source, first);
    assert_eq!(hits[1].source, first);
    assert_eq!(hits[2].source, second);
    assert_eq!((hits[0].start_time, hits[1].start_time), (0., 0.32));
    let grouped = model.search(
        &query,
        [&first, &second, &silence],
        SearchOptions {
            batch: 3,
            ..Default::default()
        },
    )?;
    assert_eq!(grouped.len(), 3);
    assert_eq!(grouped.iter().filter(|hit| hit.source == first).count(), 2);
    assert_eq!(grouped.iter().filter(|hit| hit.source == second).count(), 1);
    assert!(grouped.iter().all(|hit| (hit.similarity - 1.).abs() < 1e-8));
    assert!(hits.iter().all(|hit| (hit.similarity - 1.).abs() < 1e-8));
    let run = |k: &str| {
        common::command(root)
            .args([
                "search",
                "--model",
                "model.bpk",
                "--query",
                "query.wav",
                "--source",
                "source",
                "--top-k",
                k,
                "--json",
            ])
            .output()
    };
    let output = run("2")?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let matches: Vec<SearchMatch> = serde_json::from_slice(&output.stdout)?;
    assert_eq!(matches.len(), 2);
    for (row, expected) in matches.iter().zip(hits) {
        assert_eq!(root.join(&row.source), expected.source);
        assert_eq!(
            (row.start_time, row.end_time),
            (expected.start_time, expected.end_time)
        );
        assert!((row.similarity - expected.similarity).abs() < 1e-8);
    }
    assert!(!run("0")?.status.success());
    assert!(
        model
            .search(&silence, [&first], SearchOptions::default())
            .is_err()
    );
    Ok(())
}

#[test]
fn feedback_balances_unequal_clips_and_recovers_diverse_matches() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let model = model(root)?;
    let first = Audio::new(tone(0.13).repeat(5), RATE)?;
    let second = Audio::new(tone(0.32), RATE)?;
    let negative = Audio::new(tone(1.42), RATE)?;
    first.write_wav(root.join("a.wav"))?;
    second.write_wav(root.join("b.wav"))?;
    negative.write_wav(root.join("wind.wav"))?;
    let folder = root.join("source");
    fs::create_dir(&folder)?;
    let long = folder.join("long.wav");
    let other = folder.join("other.wav");
    Audio::new(
        [negative.samples.clone(), first.samples.clone()].concat(),
        RATE,
    )?
    .write_wav(&long)?;
    second.write_wav(&other)?;

    let normalized = |audio: &Audio| -> Result<_> {
        let v = model.predict_embeddings(audio, false)?.audio_embedding;
        let length = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        Ok(v.into_iter()
            .map(|x| f64::from(x) / length)
            .collect::<Vec<_>>())
    };
    let a = normalized(&first)?;
    let b = normalized(&second)?;
    let n = normalized(&negative)?;
    let direction: Vec<_> = (0..a.len()).map(|i| (a[i] + b[i]) / 2. - n[i]).collect();
    let length = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    let cosine = |x: &[f64]| x.iter().zip(&direction).map(|(x, q)| x * q).sum::<f64>() / length;
    let query = || {
        SearchQuery::new(&first)
            .positive(&second)
            .negative(&negative)
    };
    let options = SearchOptions {
        top_k: 2,
        ..Default::default()
    };
    let hits = model.search(query().per_recording(1), [&folder], options)?;
    assert_eq!(hits.len(), 2);
    let x = hits.iter().find(|h| h.source == long).unwrap();
    let y = hits.iter().find(|h| h.source == other).unwrap();
    assert_eq!(x.start_time, 0.32); // A later match replaces the first. Ties stay chronological.
    assert!((x.similarity - cosine(&a)).abs() < 1e-5);
    assert!((y.similarity - cosine(&b)).abs() < 1e-5);
    let mut skipped = Vec::new();
    let recovered = model.search_with_errors(
        query().per_recording(1),
        [root.join("missing.wav"), folder.clone()],
        options,
        Some(&mut |path, _| skipped.push(path.to_owned())),
    )?;
    assert_eq!(skipped, [root.join("missing.wav")]);
    assert_eq!(recovered, hits);

    let index = root.join("sounds.wli");
    model.index([&folder], &index, options)?;
    let mut store = model.open_index(index)?;
    assert_eq!(store.search(query().per_recording(1), options)?, hits);
    let more = SearchOptions {
        top_k: 5,
        batch: 3,
        ..options
    };
    let batched = store.search(query().per_recording(2), more)?;
    assert_eq!(batched.len(), 3);
    assert_eq!(batched.iter().filter(|h| h.source == long).count(), 2);
    assert!(store.search(query().per_recording(0), more).is_err());
    let cancel = SearchQuery::new(&negative).negative(&negative);
    assert!(store.search(cancel, options).is_err());

    let output = common::command(root)
        .args([
            "search",
            "--model",
            "model.bpk",
            "--index",
            "sounds.wli",
            "--query",
            "a.wav",
            "b.wav",
            "--negative",
            "wind.wav",
            "--per-recording",
            "1",
            "--top-k",
            "2",
            "--json",
        ])
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual: Vec<SearchMatch> = serde_json::from_slice(&output.stdout)?;
    for (row, expected) in actual.iter().zip(&hits) {
        assert_eq!(row.source, expected.source);
        assert_eq!(row.start_time, expected.start_time);
        assert!((row.similarity - expected.similarity).abs() < 1e-5);
    }
    assert_eq!(actual.len(), 2);
    Ok(())
}

#[test]
fn query_mean_and_overlapping_source_windows_match_direct_cosines() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model = model(dir.path())?;
    let source = dir.path().join("clip.wav");
    let query = Audio::new([tone(0.2), tone(0.7)].concat(), RATE)?;
    let pcm = [tone(0.7), tone(0.14), tone(0.33)[..1155].to_vec()].concat();
    Audio::new(pcm.clone(), RATE)?.write_wav(&source)?;
    let options = SearchOptions {
        top_k: 8,
        batch: 3,
        stride: Some(0.16),
    };
    let hits = model.search(&query, [&source], options)?;
    assert_eq!(hits.len(), 4);
    assert!(
        hits.windows(2)
            .all(|pair| pair[0].similarity >= pair[1].similarity)
    );
    let q = model.predict_embeddings(&query, false)?.audio_embedding;
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
    };
    for hit in hits {
        let start = (hit.start_time * RATE as f32).round() as usize;
        let end = (start + WINDOW).min(pcm.len());
        assert_eq!(hit.end_time, end as f32 / RATE as f32);
        let x = model
            .predict_embeddings((&pcm[start..end], RATE), false)?
            .audio_embedding;
        let expected = dot(&q, &x) / (dot(&q, &q) * dot(&x, &x)).sqrt();
        assert!((expected - hit.similarity).abs() < 1e-5);
    }
    for bad in [
        SearchOptions {
            top_k: 0,
            ..options
        },
        SearchOptions {
            batch: 0,
            ..options
        },
        SearchOptions {
            stride: Some(0.),
            ..options
        },
    ] {
        assert!(model.search(&query, [&source], bad).is_err());
    }
    Ok(())
}

#[test]
fn repeated_index_search_matches_direct_windows_when_recordings_are_offline() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let model = model(root)?;
    let clip = root.join("high tone.wav");
    let silence = root.join("silence.wav");
    let query = Audio::new([tone(0.7), tone(0.12)].concat(), RATE)?;
    Audio::new([tone(0.7), tone(0.12)[..577].to_vec()].concat(), RATE)?.write_wav(&clip)?;
    Audio::new(vec![0.; WINDOW], RATE)?.write_wav(&silence)?;
    let options = SearchOptions {
        batch: 3,
        stride: Some(0.16),
        top_k: 8,
    };
    let expected = model.search(&query, [&clip, &silence], options)?;
    let path = root.join("indexes/audio.wli");
    assert_eq!(model.index([&clip, &silence], &path, options)?, 3);
    fs::remove_file(clip)?;
    fs::remove_file(silence)?;
    let loaded = Model::new_from_bytes(fs::read(root.join("model.bpk"))?)?;
    let mut index = loaded.open_index(&path)?;
    assert_eq!(index.windows(), 3);
    assert_eq!(index.stride_samples(), 2560);
    assert_eq!(expected.len(), 2);
    assert!(index.search(&query, options).is_err());
    let options = SearchOptions {
        stride: None,
        ..options
    };
    assert_eq!(index.search(&query, options)?, expected);
    let other = Audio::new(tone(0.35), RATE)?;
    let contrast = || SearchQuery::new(&other).negative(&query).per_recording(1);
    let distinct = index.search(contrast(), options)?;
    assert_eq!(distinct.len(), 1);
    assert_eq!(
        index.search_many([contrast(), SearchQuery::new(&query)], options)?,
        [distinct, expected.clone()]
    );
    assert!(
        index
            .search_many(Vec::<SearchQuery>::new(), options)
            .is_err()
    );
    let encoder = Predictor::for_embeddings_on_device(root.join("model.bpk"), Device::flex())?;
    assert_eq!(encoder.task(), ModelTask::Embeddings);
    assert!(encoder.class_names().is_empty());
    assert_eq!(
        encoder.predict_embeddings(&query, true)?,
        model.predict_embeddings(&query, true)?
    );
    assert_eq!(
        encoder.open_index(&path)?.search(&query, options)?,
        expected
    );
    let one = SearchOptions {
        top_k: 1,
        ..options
    };
    assert_eq!(index.search(&query, one)?, expected[..1]);
    Ok(())
}

#[test]
fn index_refuses_mismatched_weights_corruption_and_incomplete_writes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let model = model(root)?;
    let clip = root.join("a.wav");
    Audio::new(tone(0.25), RATE)?.write_wav(&clip)?;
    let path = root.join("source.wli");
    let options = SearchOptions::default();
    let missing = root.join("missing.wav");
    assert!(model.index([&clip, &missing], &path, options).is_err());
    assert!(!path.exists());
    assert_eq!(model.index([&clip], &path, options)?, 1);
    let bytes = fs::read(&path)?;
    assert!(model.index([&clip], &path, options).is_err());
    assert_eq!(fs::read(&path)?, bytes);
    let other = tempfile::tempdir()?;
    let changed = seeded_model(other.path(), 17)?;
    assert_eq!(model.spec(), changed.spec());
    assert!(changed.open_index(&path).is_err());
    for pos in [0, bytes.len() / 2, bytes.len() - 1] {
        let mut damaged = bytes.clone();
        damaged[pos] ^= 1;
        fs::write(&path, damaged)?;
        assert!(model.open_index(&path).is_err());
    }
    fs::write(&path, &bytes[..bytes.len() - 1])?;
    assert!(model.open_index(&path).is_err());
    Ok(())
}

#[test]
fn cli_index_paths_survive_directory_changes_and_reject_source_overrides() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    model(root)?;
    let clip = Audio::new(tone(0.3), RATE)?;
    clip.write_wav(root.join("query.wav"))?;
    let folder = root.join("audio");
    fs::create_dir(&folder)?;
    // Keep distinct files with the same samples. For hard links, keep only
    // the first name in folder order even when that name was created last.
    clip.write_wav(folder.join("b.wav"))?;
    clip.write_wav(folder.join("c.wav"))?;
    fs::hard_link(folder.join("c.wav"), folder.join("a.wav"))?;
    let run = |cmd, args: &[&str]| {
        common::command(root)
            .args([cmd, "--model", "model.bpk", "--json"])
            .args(args)
            .output()
    };
    let made = run("index", &["--source", "audio", "-o", "audio.wli"])?;
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&made.stdout)?;
    assert_eq!(report["windows"], 2);
    let direct = run("search", &["--query", "query.wav", "--source", "audio"])?;
    assert!(direct.status.success());
    let indexed = run("search", &["--query", "query.wav", "--index", "audio.wli"])?;
    assert!(
        indexed.status.success(),
        "{}",
        String::from_utf8_lossy(&indexed.stderr)
    );
    let direct: Vec<SearchMatch> = serde_json::from_slice(&direct.stdout)?;
    let hits: Vec<SearchMatch> = serde_json::from_slice(&indexed.stdout)?;
    fs::write(
        root.join("list.json"),
        r#"[{"positive":["query.wav"]},{"positive":["query.wav"]}]"#,
    )?;
    let multiple = run(
        "search",
        &["--queries", "list.json", "--index", "audio.wli"],
    )?;
    assert!(
        multiple.status.success(),
        "{}",
        String::from_utf8_lossy(&multiple.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Vec<Vec<SearchMatch>>>(&multiple.stdout)?,
        [hits.clone(), hits.clone()]
    );
    assert!(
        !run("search", &["--queries", "list.json", "--source", "audio"])?
            .status
            .success()
    );
    assert_eq!(direct.len(), 2);
    assert_eq!(direct[0].source, Path::new("audio").join("a.wav"));
    assert_eq!(direct[1].source, Path::new("audio").join("b.wav"));
    assert_eq!(hits.len(), direct.len());
    for (hit, mut expected) in hits.iter().zip(direct) {
        assert!(hit.source.is_absolute());
        assert_eq!(
            hit.source.canonicalize()?,
            root.join(&expected.source).canonicalize()?
        );
        expected.source.clone_from(&hit.source);
        assert_eq!(hit, &expected);
    }
    let moved = common::command(&folder)
        .args([
            "search",
            "--model",
            "../model.bpk",
            "--query",
            "../query.wav",
            "--index",
            "../audio.wli",
            "--json",
        ])
        .output()?;
    assert!(moved.status.success());
    assert_eq!(moved.stdout, indexed.stdout);
    for (flag, value) in [("--source", "audio"), ("--stride", "0.16")] {
        assert!(
            !run(
                "search",
                &["--query", "query.wav", "--index", "audio.wli", flag, value]
            )?
            .status
            .success()
        );
    }
    assert!(!run("search", &["--query", "query.wav"])?.status.success());
    Ok(())
}

#[test]
fn nested_inputs_keep_the_first_path_and_all_distinct_windows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let model = model(root)?;
    let folder = root.join("audio");
    let nested = folder.join("nested");
    fs::create_dir_all(&nested)?;
    let clip = nested.join("tone.wav");
    let first = nested.join("../nested/tone.wav");
    let query = Audio::new(tone(0.25), RATE)?;
    Audio::new(query.samples.repeat(2), RATE)?.write_wav(&clip)?;
    let alias = root.join("alias.wav");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&clip, &alias)?;
    #[cfg(not(unix))]
    fs::hard_link(&clip, &alias)?;
    let sources = [&first, &folder, &clip, &nested, &first, &alias];
    let opts = SearchOptions::default();
    let hits = model.search(&query, sources, opts)?;
    assert_eq!(hits.len(), 2);
    assert!(
        hits.iter()
            .all(|hit| hit.source.as_os_str() == first.as_os_str())
    );
    assert_eq!((hits[0].start_time, hits[1].start_time), (0., 0.32));
    let path = root.join("audio.wli");
    assert_eq!(model.index(sources, &path, opts)?, 2);
    let indexed = model.open_index(path)?.search(&query, opts)?;
    assert_eq!(indexed.len(), 2);
    for (stored, direct) in indexed.iter().zip(hits) {
        assert_eq!(stored.source.canonicalize()?, clip.canonicalize()?);
        assert_eq!(stored.start_time, direct.start_time);
        assert_eq!(stored.similarity, direct.similarity);
    }
    Ok(())
}

fn truncate(path: &Path) -> Result<()> {
    let file = fs::OpenOptions::new().write(true).open(path)?;
    file.set_len(file.metadata()?.len() - 4)?;
    Ok(())
}

#[test]
fn recovered_index_discards_spilled_rows_after_a_late_decode_error() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let model = model(root)?;
    let clip = root.join("valid.wav");
    let broken = root.join("short.wav");
    let clean = root.join("clean.wli");
    let recovered = root.join("recovered.wli");
    // Both files emit over 32 KiB of rows before the last packet.
    Audio::new(tone(0.13).repeat(68), RATE)?.write_wav(&clip)?;
    fs::copy(&clip, &broken)?;
    truncate(&broken)?;
    let options = SearchOptions {
        batch: 4,
        ..Default::default()
    };
    assert_eq!(model.index([&clip], &clean, options)?, 68);
    let mut skipped = Vec::new();
    let count = model.index_with_errors(
        [&clip, &broken],
        &recovered,
        options,
        Some(&mut |path, error| skipped.push((path.to_owned(), format!("{error:#}")))),
    )?;
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].0, broken);
    assert!(skipped[0].1.contains("truncated PCM"));
    assert_eq!(count, 68);
    assert_eq!(fs::read(&recovered)?, fs::read(clean)?);
    assert_eq!(model.open_index(recovered)?.windows(), 68);
    Ok(())
}

#[test]
fn cli_skip_errors_omits_entire_recordings_and_keeps_source_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    model(root)?;
    let audio = root.join("audio");
    fs::create_dir(&audio)?;
    let clip = Audio::new(tone(0.13), RATE)?;
    clip.write_wav(root.join("query.wav"))?;
    clip.write_wav(audio.join("a.wav"))?;
    clip.write_wav(audio.join("c.wav"))?;
    let broken = audio.join("b.wav");
    Audio::new(clip.samples.repeat(8), RATE)?.write_wav(&broken)?;
    truncate(&broken)?;
    let run = |cmd, args: &[&str]| {
        common::command(root)
            .args([cmd, "--model", "model.bpk", "--batch", "3", "--json"])
            .args(args)
            .output()
    };
    let query = ["--query", "query.wav", "--top-k", "2"];
    let source = ["--source", "audio"];
    let output = ["--output", "audio.wli"];
    for (cmd, base) in [("search", &query[..]), ("index", &output[..])] {
        let strict = run(cmd, &[base, &source].concat())?;
        assert!(!strict.status.success());
        assert!(String::from_utf8_lossy(&strict.stderr).contains("truncated PCM"));
        let failed = run(
            cmd,
            &[base, &["--source", "audio/b.wav", "--skip-errors"]].concat(),
        )?;
        assert!(!failed.status.success());
        assert!(String::from_utf8_lossy(&failed.stderr).contains("could not read any"));
        assert!(!root.join("audio.wli").exists());
    }

    let sources = ["--source", "audio", "missing.wav", "--skip-errors"];
    let direct = run("search", &[&query[..], &sources].concat())?;
    let made = run("index", &[&output[..], &sources].concat())?;
    for result in [&direct, &made] {
        let warnings = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{warnings}");
        assert!(warnings.contains("b.wav") && warnings.contains("missing.wav"));
    }
    let report: serde_json::Value = serde_json::from_slice(&made.stdout)?;
    assert_eq!(report["windows"], 2);
    let index = ["--index", "audio.wli"];
    let via_index = run("search", &[&query[..], &index].concat())?;
    for result in [direct, via_index] {
        assert!(result.status.success());
        let hits: Vec<SearchMatch> = serde_json::from_slice(&result.stdout)?;
        assert_eq!(hits.len(), 2);
        assert!(hits[0].source.ends_with("a.wav"));
        assert!(hits[1].source.ends_with("c.wav"));
    }
    for args in [
        [&query[..], &index, &["--skip-errors"]].concat(),
        [&["--query", "audio/b.wav"][..], &sources].concat(),
    ] {
        assert!(!run("search", &args)?.status.success());
    }
    Ok(())
}
