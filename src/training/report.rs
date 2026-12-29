use super::{
    checkpoint::{Epoch, State},
    evaluate::ValidationSummary,
};
use crate::{ModelId, ModelSpec, Result};
use anyhow::{Context, ensure};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
};

/// Replace a report on the same filesystem after writing all rows successfully.
fn replace(path: &Path, write: impl FnOnce(&mut fs::File) -> Result<()>) -> Result<()> {
    let mut temp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    write(temp.as_file_mut())?;
    temp.persist(path)?;
    Ok(())
}

pub(super) fn begin(root: &Path, state: &State) -> Result<()> {
    // Serialize the original f32 fields directly, keeping short user-entered
    // decimals. A one-key map for {last: N} works in JSON as well as YAML.
    #[derive(serde::Serialize)]
    struct Settings<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        architecture: Option<ModelId>,
        #[serde(skip_serializing_if = "Option::is_none")]
        model: Option<&'a Path>,
        data: &'a Path,
        #[serde(serialize_with = "serde_yaml::with::singleton_map_recursive::serialize")]
        training: &'a super::TrainOptions,
        spec: &'a ModelSpec,
    }
    let config = Settings {
        architecture: state
            .pretrained
            .is_none()
            .then_some(state.spec.architecture),
        model: state.pretrained.as_deref(),
        data: &state.data,
        training: &state.options,
        spec: &state.spec,
    };
    replace(&root.join("args.yaml"), |file| {
        serde_yaml::to_writer(file, &config)?;
        Ok(())
    })?;
    let log = root.join("validation.jsonl");
    // Discard measurements after the restored checkpoint only when this run
    // produced them. An interrupted final line may be incomplete.
    if log.exists() {
        let previous = BufReader::new(fs::File::open(&log)?);
        replace(&log, |file| {
            for line in previous.lines().take(state.history.len()) {
                let line = line?;
                let row: serde_json::Value =
                    serde_json::from_str(&line).context("invalid validation log")?;
                ensure!(
                    row["epoch"].as_u64().is_some(),
                    "validation row lacks epoch"
                );
                writeln!(file, "{line}")?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

pub(super) fn epoch(root: &Path, state: &State, summary: Option<&ValidationSummary>) -> Result<()> {
    replace(&root.join("results.csv"), |file| {
        let mut writer = csv::Writer::from_writer(file);
        for row in &state.history {
            writer.serialize(row)?;
        }
        writer.flush()?;
        Ok(())
    })?;
    if let Some(summary) = summary {
        let mut file = fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(root.join("validation.jsonl"))?;
        let row = serde_json::json!({"epoch":state.history.len(),"metrics":summary});
        writeln!(file, "{row}")?;
    }
    replace(&root.join("results.svg"), |file| {
        plot(file, &state.history, state.options.validation_enabled)
    })
}

fn plot(writer: &mut fs::File, rows: &[Epoch], has_validation: bool) -> Result<()> {
    use std::fmt::Write as _;
    let last = rows.last().context("missing epoch")?;
    writeln!(
        writer,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="300" viewBox="0 0 900 300">
    <rect width="900" height="300" rx="8" fill="#121d28"/>
    <g fill="#e1eaf2" font-family="system-ui,sans-serif" font-size="13">"##
    )?;
    type Series = (&'static str, fn(&Epoch) -> f64, &'static str);
    let fields: [Series; 2] = [
        ("Train loss", |r| r.loss, "#55dacf"),
        if has_validation {
            ("Validation fitness", |r| r.fitness, "#eebd61")
        } else {
            ("Learning rate", |r| r.learning_rate, "#eebd61")
        },
    ];
    for (index, (label, value, color)) in fields.iter().enumerate() {
        let left = 36 + index * 447;
        let max = rows.iter().map(value).fold(1e-12, f64::max);
        let mut path = String::new();
        let mut end = (left as f64, 0.);
        for (i, r) in rows.iter().enumerate() {
            end = (
                left as f64 + 375. * i as f64 / (rows.len() - 1).max(1) as f64,
                245. - 175. * value(r) / max,
            );
            write!(path, "{:.1},{:.1} ", end.0, end.1)?;
        }
        let (x, y) = end;
        let epoch = last.epoch;
        let current = value(last);
        writeln!(
            writer,
            r##"<text x="{left}" y="32" font-weight="600">{label}  {current:.5}</text>
        <path d="M{left},70h375M{left},157h375M{left},245h375" stroke="#304050"/>
        <text x="{left}" y="62">{max:.5}</text>
        <polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>
        <circle cx="{x}" cy="{y}" r="4" fill="{color}"/>
        <text x="{left}" y="270">Epoch 1 to {epoch}</text>"##
        )?;
    }
    writeln!(writer, "</g></svg>")?;
    Ok(())
}
