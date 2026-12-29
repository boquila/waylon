use self::Destination::{Test, Train, Val};
use super::{Recording, manifest, transform};
use crate::{ModelTask, Result};
use anyhow::{Context, ensure};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
};

/// Target fractions of the original **training** recordings. Groups remain
/// indivisible, so the realized proportions can differ from these targets.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, clap::Args)]
#[serde(default, deny_unknown_fields)]
pub struct SplitOptions {
    /// Fraction of training recordings to reserve for validation.
    #[arg(long, default_value_t = Self::default().val)]
    pub val: f64,
    /// Fraction of training recordings to reserve for testing.
    #[arg(long, default_value_t = Self::default().test)]
    pub test: f64,
    /// Seed for shuffling groups with equal priority.
    #[arg(long, default_value_t = Self::default().seed)]
    pub seed: u64,
    /// Copy the audio files. By default the CSVs reference the originals.
    #[arg(long)]
    pub copy: bool,
    /// Preview the resulting split sizes without writing any files.
    #[arg(long)]
    pub dry_run: bool,
}

impl Default for SplitOptions {
    fn default() -> Self {
        Self {
            val: 0.2,
            test: 0.0,
            seed: 0,
            copy: false,
            dry_run: false,
        }
    }
}

/// Output counts, including any pre-existing validation or test recordings.
#[derive(Debug, Serialize)]
pub struct PartitionReport {
    pub manifest: PathBuf,
    pub task: ModelTask,
    pub train: usize,
    pub val: usize,
    pub test: usize,
    pub seed: u64,
    pub copy: bool,
    pub dry_run: bool,
}

/// Make reproducible train, validation and test splits. Recordings with the
/// same CSV `group` stay together. Previously held-out recordings stay in
/// their original split. Each class seen in training keeps a training example.
pub fn split(
    path: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    options: SplitOptions,
) -> Result<PartitionReport> {
    let output = out_dir.as_ref();
    transform::check_new_directory(output)?;
    let mut index = manifest::load(path.as_ref())?.disjoint()?;
    index.check_destination(output)?;
    let data = &mut index.dataset;
    let assignments = partition(&data.train, &index.groups, data.class_names.len(), options)?;
    for (recording, destination) in std::mem::take(&mut data.train).into_iter().zip(assignments) {
        match destination {
            Train => data.train.push(recording),
            Val => data.val.push(recording),
            Test => data.test.push(recording),
        }
    }
    let report = PartitionReport {
        manifest: output.join("data.yaml"),
        task: data.task,
        train: data.train.len(),
        val: data.val.len(),
        test: data.test.len(),
        seed: options.seed,
        copy: options.copy,
        dry_run: options.dry_run,
    };
    if !options.dry_run {
        transform::write_output(output, |stage| {
            let audio = if options.copy {
                transform::AudioOutput::Copy
            } else {
                transform::AudioOutput::Reference
            };
            transform::write_dataset(stage, &index, report.task, audio)
        })?;
    }
    Ok(report)
}

#[derive(Clone, Copy)]
enum Destination {
    Train,
    Val,
    Test,
}

#[derive(Default)]
struct Group {
    records: Vec<usize>,
    // Number of recordings with each class. Background gets its own bin.
    labels: BTreeMap<usize, usize>,
}

impl Group {
    fn assign(&self, assignment: &mut [Destination], to: Destination) {
        for &index in &self.records {
            assignment[index] = to;
        }
    }
}

struct Allocation {
    destination: Destination,
    goal: usize,
    size: usize,
    counts: Vec<usize>,
}

impl Allocation {
    fn add(&mut self, group: &Group) {
        self.size += group.records.len();
        for (&id, &amount) in &group.labels {
            self.counts[id] += amount;
        }
    }

    // Change in squared error for split size and class counts. Scaling each
    // error by its target count gives rare classes influence.
    fn cost(&self, group: &Group, totals: &[usize], n: usize) -> f64 {
        let goal = self.goal as f64;
        let size = change(self.size, group.records.len(), goal);
        let labels: f64 = group
            .labels
            .iter()
            .map(|(&id, &amount)| {
                change(self.counts[id], amount, totals[id] as f64 * goal / n as f64)
            })
            .sum();
        size + labels / group.labels.len() as f64
    }
}

fn partition(
    records: &[Recording],
    groups: &BTreeMap<PathBuf, String>,
    classes: usize,
    options: SplitOptions,
) -> Result<Vec<Destination>> {
    let n = records.len();
    let fraction = options.val + options.test;
    ensure!(
        options.val >= 0.0 && options.test >= 0.0 && fraction > 0.0 && fraction < 1.0,
        "validation and test fractions must be nonnegative and sum to a value strictly between 0 and 1"
    );
    let count = |ratio: f64| ((ratio * n as f64).round() as usize).max(usize::from(ratio > 0.0));
    let (val, test) = (count(options.val), count(options.test));
    let mut group_ids = HashMap::new();
    let mut units: Vec<Group> = Vec::new();
    let mut totals = vec![0; classes + 1];
    for (i, record) in records.iter().enumerate() {
        let next = units.len();
        let index = groups
            .get(&record.path)
            .map_or(next, |group| *group_ids.entry(group).or_insert(next));
        if index == next {
            units.push(Group::default());
        }
        let unit = &mut units[index];
        unit.records.push(i);
        let labels = if record.labels.is_empty() {
            &[classes][..]
        } else {
            &record.labels
        };
        for &id in labels {
            totals[id] += 1;
            *unit.labels.entry(id).or_default() += 1;
        }
    }

    // Randomize equal choices, then secure coverage for training. Prefer
    // groups covering multiple labels and avoid taking large groups early.
    units.shuffle(&mut ChaCha8Rng::seed_from_u64(options.seed));
    units.sort_by_key(|u| (Reverse(u.labels.range(..classes).count()), u.records.len()));
    let allocation = |destination, goal| Allocation {
        destination,
        goal,
        size: 0,
        counts: vec![0; classes + 1],
    };
    let mut train = allocation(Train, n.saturating_sub(val + test).max(1));
    let mut reserved = Vec::new();
    let mut remaining = Vec::new();
    for unit in &units {
        if train.size == 0
            || unit
                .labels
                .range(..classes)
                .any(|(&id, _)| train.counts[id] == 0)
        {
            train.add(unit);
            reserved.push(unit);
        } else {
            remaining.push(unit);
        }
    }
    // Later groups can make an earlier reservation redundant. For example,
    // reserving AB, AC and BD still leaves AB eligible for validation.
    for unit in reserved {
        if train.size > unit.records.len()
            && unit
                .labels
                .range(..classes)
                .all(|(&id, &amount)| train.counts[id] > amount)
        {
            train.size -= unit.records.len();
            for (&id, &amount) in &unit.labels {
                train.counts[id] -= amount;
            }
            remaining.push(unit);
        }
    }
    let mut assignment = vec![Train; n];
    let held_out = usize::from(val > 0) + usize::from(test > 0);
    // A minimal training cover need not be the smallest one. If it leaves
    // only one group, look for a pair that can instead be held out together.
    if held_out == 2
        && remaining.len() == 1
        && let Some(pair) = held_out_pair(&units, &totals)
    {
        let mut destinations = [Val, Test];
        if (pair[0].records.len() > pair[1].records.len()) != (val > test) {
            destinations.swap(0, 1);
        }
        for (unit, split) in pair.into_iter().zip(destinations) {
            unit.assign(&mut assignment, split);
        }
        return Ok(assignment);
    }
    ensure!(
        remaining.len() >= held_out,
        "too few independent groups for the requested splits while keeping every training class. Add recordings or request fewer held-out splits"
    );

    // Place large groups first, reserving a group for each still-empty split.
    let mut splits = [train, allocation(Val, val), allocation(Test, test)];
    remaining.sort_by_key(|u| Reverse(u.records.len()));
    let len = remaining.len();
    for (i, unit) in remaining.into_iter().enumerate() {
        let missing = splits.iter().filter(|s| s.goal > 0 && s.size == 0).count();
        let best = splits
            .iter_mut()
            .filter(|s| s.size < s.goal && (len - i > missing || s.size == 0))
            .min_by(|a, b| {
                a.cost(unit, &totals, n)
                    .total_cmp(&b.cost(unit, &totals, n))
            })
            .context("no eligible split for recording group")?;
        best.add(unit);
        unit.assign(&mut assignment, best.destination);
    }
    Ok(assignment)
}

fn held_out_pair<'a>(units: &'a [Group], totals: &[usize]) -> Option<[&'a Group; 2]> {
    if units.len() < 3 {
        return None;
    }
    let classes = totals.len() - 1; // Background does not need training coverage.
    let mut previous = vec![None; classes];
    let mut blocked = vec![None; units.len()];
    let mut candidates = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        if unit
            .labels
            .range(..classes)
            .any(|(&id, &n)| n == totals[id])
        {
            continue;
        }
        // Two individually removable groups conflict only if a label occurs
        // exclusively in those two. Each failed comparison consumes at least
        // one such label, keeping the search linear in group-label entries.
        for (&id, &n) in unit.labels.range(..classes) {
            if let Some((j, count)) = previous[id]
                && count + n == totals[id]
            {
                blocked[j] = Some(i);
            }
            previous[id] = Some((i, n));
        }
        if let Some(&j) = candidates.iter().find(|&&j| blocked[j] != Some(i)) {
            return Some([&units[j], unit]);
        }
        candidates.push(i);
    }
    None
}

fn change(current: usize, add: usize, goal: f64) -> f64 {
    let before = current as f64 - goal;
    let after = before + add as f64;
    (after * after - before * before) / goal.max(1.0)
}
