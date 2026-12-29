use burn_store::{ModuleSnapshot, SafetensorsStore};
use std::{fs, path::Path, process::Command};
use waylon::{
    Audio, Device, Model, ModelId, ModelSpec, ModelTask, Result, SearchMatch, SearchOptions,
    features::Compression, pack_weights_to, recording_paths,
};

const RATE: u32 = 16000;
const WINDOW: usize = 5120;

fn model(root: &Path) -> Result<Model> {
    let weights = root.join("weights.safetensors");
    let manifest = root.join("model.json");
    let output = root.join("model.bpk");
    let mut spec = ModelSpec::new(
        ModelId::TinyCnn,
        ModelTask::Classify,
        vec!["a".into(), "b".into()],
    );
    spec.audio.window_size = 0.32;
    spec.audio.stride = 0.32;
    spec.audio.n_bins = 32;
    spec.audio.compression = Compression::Pcen;
    let device = Device::flex();
    device.seed(42);
    spec.init(&device)?
        .save_into(&mut SafetensorsStore::from_file(&weights))?;
    fs::write(&manifest, serde_json::to_vec(&spec)?)?;
    pack_weights_to(spec.architecture, weights, manifest, &output)?;
    Model::new(output)
}

fn tone(step: f32) -> Vec<f32> {
    (0..WINDOW).map(|i| (step * i as f32).sin()).collect()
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
        Command::new(env!("CARGO_BIN_EXE_waylon"))
            .current_dir(root)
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
