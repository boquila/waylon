#![cfg(feature = "training")]

mod common;

use burn_pack::Reader;
use common::Project;
use waylon::{
    ModelId, ModelTask, Result,
    training::{BackboneTuning, TrainOptions},
};

#[test]
fn existing_tuning_names_and_numeric_stage_counts() -> Result<()> {
    for (name, tuning) in [
        ("all", BackboneTuning::All),
        ("frozen", BackboneTuning::Frozen),
    ] {
        assert_eq!(name.parse::<BackboneTuning>().unwrap(), tuning);
        assert_eq!(serde_json::to_value(tuning)?, name);
    }
    assert_eq!(
        "1".parse::<BackboneTuning>().unwrap(),
        BackboneTuning::Last(1)
    );
    for value in ["0", "-1", "last", "2.5"] {
        assert!(value.parse::<BackboneTuning>().is_err());
    }
    let invalid = TrainOptions {
        train_backbone: BackboneTuning::Last(0),
        ..Default::default()
    };
    assert!(invalid.validate(ModelTask::Classify).is_err());
    assert_eq!(ModelId::TinyCnn.backbone_stages(), 3);
    Ok(())
}

#[test]
fn last_stage_updates_its_weights_and_statistics_after_resume() -> Result<()> {
    let p = Project::demo("classify");
    let data = "demo/data.yaml";
    let initial = "runs/base/exports/last.bpk";
    p.run(&[
        "train",
        "--architecture",
        "tiny-cnn",
        "--data",
        data,
        "--name",
        "base",
        "--epochs",
        "1",
    ]);
    let tune = |name, stages, epochs| {
        [
            "train",
            "--model",
            initial,
            "--data",
            data,
            "--name",
            name,
            "--train-backbone",
            stages,
            "--epochs",
            epochs,
            "--ema",
        ]
    };
    let bad = p.invoke(&tune("bad", "4", "1"));
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("1 to 3"));
    assert!(!p.path().join("runs/bad").exists());
    p.run(&tune("tuned", "1", "1"));
    p.run(&[
        "train",
        "--resume",
        "runs/tuned/checkpoints/last",
        "--epochs",
        "2",
    ]);
    p.run(&tune("full", "1", "2"));

    let before = Reader::from_file_exact(p.path().join(initial))?;
    let after = Reader::from_file_exact(p.path().join("runs/tuned/exports/last.bpk"))?;
    let reference = Reader::from_file_exact(p.path().join("runs/full/exports/last.bpk"))?;
    let mut frozen = 0;
    for name in before.tensor_names() {
        let actual = after.tensor_data(name)?;
        assert_eq!(actual, reference.tensor_data(name)?, "{name}");
        if name.starts_with("encoder.compact.stages.0.")
            || name.starts_with("encoder.compact.stages.1.")
        {
            assert_eq!(actual, before.tensor_data(name)?, "{name}");
            frozen += 1;
        }
    }
    assert!(frozen > 0);
    for name in [
        "encoder.compact.stages.2.project.conv.weight",
        "encoder.compact.stages.2.project.norm.running_mean",
        "classifier.weight",
    ] {
        assert_ne!(
            before.tensor_data(name)?,
            after.tensor_data(name)?,
            "{name}"
        );
    }
    Ok(())
}
