mod common;

use burn_store::{ModuleSnapshot, SafetensorsStore};
use common::Project;
use serde::Deserialize;
use std::{fs, path::PathBuf};
use waylon::{
    Audio, Device, Embeddings, Model, ModelId, ModelSpec, ModelTask, Result, WindowOptions,
    dataset::Dataset, pack_weights_to,
};

fn fixture() -> Result<(Project, Model)> {
    let project = Project::demo("classify");
    let root = project.path();
    let weights = root.join("weights.safetensors");
    let spec_file = root.join("spec.json");
    let model_file = root.join("model.bpk");
    let dataset = Dataset::load(root.join("demo"))?;
    let mut spec = ModelSpec::new(ModelId::TinyCnn, ModelTask::Classify, dataset.class_names);
    spec.audio = dataset.audio.unwrap();
    spec.init(&Device::flex())?
        .save_into(&mut SafetensorsStore::from_file(&weights))?;
    fs::write(&spec_file, serde_json::to_vec(&spec)?)?;
    pack_weights_to(ModelId::TinyCnn, weights, spec_file, &model_file)?;
    Ok((project, Model::new(model_file)?))
}

#[derive(Deserialize)]
struct Row {
    source: PathBuf,
    prediction: Embeddings,
}

#[test]
fn folder_windows_match_batched_api_and_skip_bad_files_atomically() -> Result<()> {
    let (project, model) = fixture()?;
    let root = project.path();
    fs::create_dir_all(root.join("audio/nested"))?;
    let first = root.join("audio/a, α.wav");
    let last = root.join("audio/nested/z.wav");
    let clip = Audio::from_file(root.join("demo/val/low/000.wav"))?;
    // The failed source comes after several batches have already been staged.
    // The final valid batch also spans both source files during recovery.
    let mut long = clip.samples.repeat(11);
    long.truncate(long.len() - 1537);
    Audio::new(long, clip.sample_rate)?.write_wav(&first)?;
    Audio::new(clip.samples.repeat(2), clip.sample_rate)?.write_wav(&last)?;
    fs::write(root.join("audio/broken.wav"), "invalid recording")?;
    let args = [
        "predict",
        "--model",
        "model.bpk",
        "--source",
        "audio",
        "--batch",
        "3",
        "--patch-embeddings",
        "--json",
        "--output",
        "results",
    ];
    let strict = project.invoke(&args);
    assert!(!strict.status.success());
    assert!(strict.stdout.is_empty());
    assert!(!root.join("results/a, α.wav.json").exists());
    let recover = [&args[..], &["--skip-errors"]].concat();
    let text = project.run(&recover);
    let rows = text
        .lines()
        .map(serde_json::from_str::<Row>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].prediction.windows.len(), 11);
    assert_eq!(rows[1].prediction.windows.len(), 2);
    let opts = WindowOptions {
        batch: 3,
        patch_embeddings: true,
        ..Default::default()
    };
    let expected = model.inference_batch([&first, &last], opts)?;
    for ((row, source), result) in rows.iter().zip([&first, &last]).zip(expected) {
        assert_eq!(&root.join(&row.source), source);
        assert_eq!(Some(&row.prediction), result.embeddings());
        let file = root
            .join("results")
            .join(row.source.strip_prefix("audio")?)
            .with_extension("wav.json");
        let saved: Embeddings = serde_json::from_slice(&fs::read(file)?)?;
        assert_eq!(saved, row.prediction);
    }
    assert!(!root.join("results/broken.wav.json").exists());
    assert!(!project.invoke(&recover).status.success());
    let resume = [&recover[..], &["--skip-existing", "--plot", "plots"]].concat();
    assert_eq!(project.run(&resume), text);
    let svg = fs::read_to_string(root.join("plots/a, α.wav.svg"))?;
    assert!(svg.contains("11 windows"));
    assert!(
        model
            .visit_embeddings_batch_results([&first], opts, |_, _| anyhow::bail!("stop"))
            .is_err()
    );
    Ok(())
}

#[test]
fn single_file_embeddings_keep_the_schema_with_and_without_patches() -> Result<()> {
    let (project, model) = fixture()?;
    let source = "demo/val/low/000.wav";
    let mut args = vec![
        "predict",
        "--model",
        "model.bpk",
        "--source",
        source,
        "--json",
        "--embeddings",
    ];
    for patches in [false, true] {
        if patches {
            args.push("--patch-embeddings");
        }
        let row: Embeddings = serde_json::from_str(&project.run(&args))?;
        let flag = if patches {
            "--patch-embeddings"
        } else {
            "--embeddings"
        };
        let implicit: Embeddings = serde_json::from_str(&project.run(&[
            "predict",
            "--model",
            "model.bpk",
            "--source",
            source,
            flag,
        ]))?;
        assert_eq!(implicit, row);
        assert_eq!(
            row,
            model.predict_embeddings(project.path().join(source), patches)?
        );
    }
    let summary = project.run(&[
        "predict",
        "--model",
        "model.bpk",
        "--source",
        source,
        "--patch-embeddings",
        "--plot",
        "plot.svg",
    ]);
    assert!(summary.contains("1 window"));
    assert!(fs::read_to_string(project.path().join("plot.svg"))?.contains("1 window<"));
    let quiet = project.run(&[
        "predict",
        "--model",
        "model.bpk",
        "--source",
        source,
        "--patch-embeddings",
        "--quiet",
        "--output",
        "quiet.json",
    ]);
    assert!(quiet.is_empty());
    let output: Embeddings = serde_json::from_slice(&fs::read(project.path().join("quiet.json"))?)?;
    assert_eq!(
        output,
        model.predict_embeddings(project.path().join(source), true)?
    );
    Ok(())
}
