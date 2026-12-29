mod common;

use burn_store::{ModuleSnapshot, SafetensorsStore};
use common::Project;
use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    process::{Command, Output, Stdio},
    sync::mpsc,
    thread,
    time::Duration,
};
use waylon::{
    Audio, Device, ModelId, ModelSpec, ModelTask, Predictor, Result, WindowOptions,
    WindowPrediction, dataset::Dataset, pack_weights_to,
};

fn fixture(task: ModelTask) -> Result<(Project, Predictor, Audio)> {
    let project = Project::demo("classify");
    let root = project.path();
    let data = Dataset::load(root.join("demo"))?;
    let mut spec = ModelSpec::new(ModelId::TinyCnn, task, data.class_names);
    spec.audio = data.audio.unwrap();
    let weights = root.join("weights.safetensors");
    let manifest = root.join("model.json");
    let model = root.join("model.bpk");
    let device = Device::flex();
    spec.init(&device)?
        .save_into(&mut SafetensorsStore::from_file(&weights))?;
    fs::write(&manifest, serde_json::to_vec(&spec)?)?;
    pack_weights_to(spec.architecture, weights, manifest, &model)?;
    let predictor = Predictor::new_on_device(model, device)?;
    let clip = Audio::from_file(root.join("demo/val/low/000.wav"))?;
    Ok((project, predictor, clip))
}

fn stream(project: &Project, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_waylon"));
    command
        .current_dir(project.path())
        .env("RAYON_NUM_THREADS", "2")
        .args(["stream", "--model", "model.bpk"])
        .args(args);
    command
}

fn run(project: &Project, args: &[&str], input: &[u8]) -> Result<Output> {
    let raw = project.path().join("input.pcm");
    fs::write(&raw, input)?;
    Ok(stream(project, args).stdin(fs::File::open(raw)?).output()?)
}

fn rows(result: Output) -> Result<Vec<WindowPrediction>> {
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(result.stdout.ends_with(b"\n"));
    String::from_utf8(result.stdout)?
        .lines()
        .map(|line| Ok(serde_json::from_str(line)?))
        .collect()
}

#[test]
fn float_pipe_flushes_before_eof_and_skips_an_already_covered_tail() -> Result<()> {
    let (project, model, clip) = fixture(ModelTask::Classify)?;
    let mut child = stream(
        &project,
        &[
            "--format",
            "f32le",
            "--sample-rate",
            "16000",
            "--batch",
            "3",
            "--stride",
            "0.16",
            "--top-k",
            "1",
            "--class",
            "low",
        ],
    )
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()?;
    let mut input = child.stdin.take().unwrap();
    let output = child.stdout.take().unwrap();
    let (send, receive) = mpsc::channel();
    let reader = thread::spawn(move || {
        for line in BufReader::new(output).lines() {
            if send.send(line).is_err() {
                break;
            }
        }
    });
    let bytes: Vec<_> = clip.samples.iter().flat_map(|x| x.to_le_bytes()).collect();
    // Neither the producer's writes nor the pipe's reads must align to samples.
    for chunk in bytes.chunks(1021) {
        input.write_all(chunk)?;
    }
    let first = receive.recv_timeout(Duration::from_secs(30));
    input.write_all(&bytes[..bytes.len() / 2])?;
    drop(input);
    let result = child.wait_with_output()?;
    reader.join().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let first: WindowPrediction = serde_json::from_str(&first??)?;
    let second: WindowPrediction = serde_json::from_str(&receive.recv()??)?;
    assert!(receive.recv().is_err());
    let model = model.with_classes(["low"])?;
    let mut live = model.stream(WindowOptions {
        batch: 3,
        stride: Some(0.16),
        top_k: Some(1),
        ..Default::default()
    })?;
    assert_eq!(live.push(&clip.samples)?, [first]);
    assert_eq!(second.start_sample, clip.samples.len() / 2);
    assert_eq!(
        live.push(&clip.samples[..clip.samples.len() / 2])?,
        [second]
    );
    assert!(live.finish()?.is_none());
    Ok(())
}

#[test]
fn signed_pcm_scales_both_extremes_and_flushes_short_audio_once() -> Result<()> {
    let (project, model, _) = fixture(ModelTask::Classify)?;
    let samples = [i16::MIN, -257, 0, 257, i16::MAX];
    let bytes: Vec<_> = samples.into_iter().flat_map(i16::to_le_bytes).collect();
    let output = rows(run(&project, &["--embeddings"], &bytes)?)?;
    let mut live = model.stream(WindowOptions {
        embeddings: true,
        ..Default::default()
    })?;
    assert!(
        live.push(&samples.map(|x| f32::from(x) / 32768.))?
            .is_empty()
    );
    assert_eq!(output, [live.finish()?.unwrap()]);
    assert_eq!(output[0].valid_samples, samples.len());
    Ok(())
}

#[test]
fn batched_segments_keep_absolute_times_and_real_tail_bounds() -> Result<()> {
    let (project, _, clip) = fixture(ModelTask::Segment)?;
    let n = clip.samples.len();
    let output = rows(run(
        &project,
        &[
            "--batch",
            "2",
            "--class",
            "high",
            "--confidence",
            "0",
            "--median-frames",
            "3",
            "--hysteresis",
            "0.5",
        ],
        &vec![0; (2 * n + 137) * 2],
    )?)?;
    assert_eq!(output.len(), 3);
    for (i, row) in output.iter().enumerate() {
        assert_eq!(row.start_sample, i * n);
        assert_eq!(row.valid_samples, if i == 2 { 137 } else { n });
        let segments = row.prediction.segments().unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].class_name, "high");
        assert_eq!(
            (segments[0].start_time, segments[0].end_time),
            (row.start_time, row.end_time)
        );
    }
    Ok(())
}

#[test]
fn malformed_pcm_and_incompatible_options_fail_but_a_closed_pipe_is_clean() -> Result<()> {
    let (project, _, clip) = fixture(ModelTask::Classify)?;
    for (args, pcm, message) in [
        (&[][..], &[][..], "no PCM samples"),
        (&[], &[1, 2, 3], "incomplete"),
        (&["--format", "f32le"], &[0, 0, 0], "incomplete"),
        (
            &["--format", "f32le"],
            &f32::NAN.to_le_bytes(),
            "non-finite",
        ),
        (&["--sample-rate", "8000"], &[0, 0], "16000 Hz"),
        (&["--max-detections", "1"], &[0, 0], "detection"),
        (
            &["--embeddings", "--confidence", "0.1"],
            &[0, 0],
            "confidence",
        ),
        (&["--stride", "0"], &[0, 0], "stride"),
    ] {
        let output = run(&project, args, pcm)?;
        assert!(
            !output.status.success() && output.stdout.is_empty(),
            "{args:?}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(message), "{stderr}");
    }

    // A disconnected consumer stops reading before the malformed second block.
    let raw = project.path().join("closed.pcm");
    fs::write(&raw, vec![0; 2 * clip.samples.len() + 1])?;
    let (reader, writer) = io::pipe()?;
    drop(reader);
    let output = stream(&project, &["--patch-embeddings"])
        .stdin(fs::File::open(raw)?)
        .stdout(writer)
        .output()?;
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "{output:?}"
    );
    Ok(())
}
