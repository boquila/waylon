#![cfg(all(feature = "onnx", feature = "training"))]

mod common;
use burn_store::{ModuleSnapshot, SafetensorsStore};
use common::Project;
use std::fs;
use waylon::{
    Device, ModelId, ModelSpec, ModelTask, OnnxExportOptions, Result, export_onnx, pack_weights_to,
};

#[test]
#[ignore = "runs the exporter with uv or WAYLON_PYTHON"]
fn waveform_exports_for_all_tasks_and_odd_grids() -> Result<()> {
    for (task, arch) in [
        ("classify", "tiny-cnn"),
        ("tag", "ds-cnn"),
        ("detect", "resnet"),
        ("embeddings", "tiny-cnn"),
    ] {
        let p = Project::demo(task);
        let path = p.path().join("demo/data.yaml");
        let text = fs::read_to_string(&path)?;
        if task == "detect" || task == "tag" {
            // Exercise the nondivisible decoder upsampling and pooling paths.
            let odd = text
                .replace("n_bins: 32", "n_bins: 47")
                .replace("0.32", "0.37")
                .replace("compression: log", "compression: pcen");
            assert!(odd.contains("n_bins: 47") && odd.contains("compression: pcen"));
            fs::write(&path, odd)?;
        }
        p.run(&[
            "train",
            "--architecture",
            arch,
            "--data",
            "demo/data.yaml",
            "--epochs",
            "1",
            "--workers",
            "2",
        ]);
        let args = [
            "export",
            "--model",
            "runs/train/exports/last.bpk",
            "--format",
            "onnx",
            "--batch",
            "2",
            "--output",
            "out/audio.onnx",
            "--json",
        ];
        let mut command = args.to_vec();
        if task != "classify" {
            command.push("--dynamic-batch");
        }
        let result: serde_json::Value = serde_json::from_str(&p.run(&command))?;
        let errors = &result["max_absolute_errors"];
        assert!(errors["embedding"].is_number() && errors["spectrogram"].is_number());
        assert_eq!(errors["dense"].is_number(), task == "detect");
        if task == "detect" {
            assert_eq!(errors["class_id"].as_f64(), Some(0.));
            for key in ["scores", "start_time", "end_time", "low_freq", "high_freq"] {
                assert!(errors[key].is_number(), "missing {key} error");
            }
        }
        assert_eq!(
            errors["label"].is_number(),
            matches!(task, "classify" | "tag")
        );
        let output = p.path().join("out/audio.onnx");
        let original = fs::read(&output)?;
        assert!(!original.is_empty());
        assert!(!p.invoke(&args).status.success());
        let fail = p.invoke(&[&args[..], &["--force", "--python", "./missing-python"]].concat());
        assert!(!fail.status.success());
        assert_eq!(original, fs::read(output)?);
        assert_eq!(fs::read_dir(p.path().join("out"))?.count(), 1);
    }
    Ok(())
}

#[test]
#[ignore = "builds full native encoders and runs the ONNX checker and runtime"]
fn strict_weight_import_and_waveform_export_cover_large_graphs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let device = Device::flex();
    device.seed(42);
    for id in [
        ModelId::Cnn6,
        ModelId::MobileNetV1,
        ModelId::EfficientNetB0,
        ModelId::EfficientNetB3,
        ModelId::EfficientNetV2S,
        ModelId::EfficientNetDual,
        ModelId::Net2d,
    ] {
        let task = if id == ModelId::Net2d {
            ModelTask::Detect
        } else {
            ModelTask::Tag
        };
        let mut spec = ModelSpec::new(id, task, vec!["one".into(), "two".into(), "ü".into()]);
        if matches!(id, ModelId::EfficientNetB0 | ModelId::EfficientNetB3) {
            spec.prototypes = 3;
        }
        let base = dir.path().join(id.as_str());
        let manifest = base.with_extension("json");
        let weights = base.with_extension("safetensors");
        let model = base.with_extension("bpk");
        let output = base.with_extension("onnx");
        fs::write(&manifest, serde_json::to_vec(&spec)?)?;
        spec.init(&device)?
            .save_into(&mut SafetensorsStore::from_file(&weights))?;
        let imported = pack_weights_to(id, &weights, &manifest, &model)?;
        assert!(imported.tensors > 10);
        assert_eq!(ModelSpec::from_burnpack(&model)?, spec);
        let report = export_onnx(
            &model,
            output,
            OnnxExportOptions {
                dynamic_batch: true,
                ..Default::default()
            },
        )?;
        assert!(report.max_absolute_errors.contains_key("spatial_embedding"));
        assert!(
            report
                .max_absolute_errors
                .contains_key(if task == ModelTask::Detect {
                    "dense"
                } else {
                    "scores"
                })
        );
    }
    Ok(())
}
