use crate::DeviceSelection;
use std::io::{self, IsTerminal};
use waylon::{ModelTask, Result, training::TrainingEvent};

/// Keep terminal updates off pipelines. JSON output is one complete record
/// per line and never depends on the terminal refresh interval.
pub(super) fn reporter(
    json: bool,
    quiet: bool,
    device: DeviceSelection,
) -> impl FnMut(TrainingEvent<'_>) -> Result<()> {
    use TrainingEvent::*;
    enum Output {
        Json,
        Closed,
        Quiet,
        Text(Progress),
    }
    let mut output = if json {
        Output::Json
    } else if quiet {
        Output::Quiet
    } else {
        Output::Text(Progress {
            device,
            terminal: io::stderr().is_terminal(),
            metric: "",
            last_refresh: 0.,
        })
    };
    move |event| {
        match (&mut output, event) {
            (Output::Text(progress), event) => return progress.update(event),
            (Output::Json, Step { .. } | Cache { .. }) => {}
            (mode @ Output::Json, event) => {
                // Losing the progress reader must never cancel the training job.
                if !crate::print_json_line(&event)? {
                    *mode = Output::Closed;
                }
            }
            (
                Output::Quiet,
                Finish {
                    run_dir,
                    best_model,
                    ..
                },
            ) => {
                crate::stdout(|out| writeln!(out, "{}", best_model.unwrap_or(run_dir).display()))?;
            }
            _ => {}
        }
        Ok(())
    }
}

struct Progress {
    terminal: bool,
    device: DeviceSelection,
    metric: &'static str,
    last_refresh: f64,
}

fn duration(seconds: f64) -> String {
    if seconds < 60. {
        return format!("{seconds:.1}s");
    }
    let s = seconds.round() as u64;
    if s < 3600 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{}h {:02}m", s / 3600, s / 60 % 60)
    }
}

impl Progress {
    fn clear(&mut self) {
        if self.last_refresh > 0. {
            eprint!("\r{:78}\r", "");
            self.last_refresh = 0.;
        }
    }

    fn update(&mut self, event: TrainingEvent<'_>) -> Result<()> {
        use TrainingEvent::*;
        match event {
            Notice { message } => eprintln!("{message}"),
            Cache { seen, windows } if seen == windows => {
                eprintln!("Cached {windows} frozen encoder outputs");
            }
            Cache { seen: 0, windows } => eprintln!("Encoding {windows} fixed windows once…"),
            Start {
                architecture,
                task,
                selection_metric,
                windows,
                batch_size,
                parameters,
                ..
            } => {
                self.metric = match selection_metric {
                    "retrieval_top1" => "retrieval top1",
                    "map50_95" => "mAP50-95",
                    "map50" => "mAP50",
                    "map" if task == ModelTask::Segment => "frame mAP",
                    "map" => "mAP",
                    "macro_f1" => "macro F1",
                    "f1" if task == ModelTask::Segment => "event F1",
                    "f1" => "F1",
                    "best_f1" if task == ModelTask::Segment => "best event F1",
                    "best_f1" => "best F1",
                    name => name,
                };
                let device = self.device.label();
                eprintln!(
                    "{architecture}  {task}  {device}  {parameters} parameters  {windows} windows  batch {batch_size}"
                );
            }
            Step {
                epoch,
                epochs,
                seen,
                windows,
                loss,
                elapsed_seconds,
                ..
            } if self.terminal && elapsed_seconds - self.last_refresh >= 0.35 => {
                let rate = seen as f64 / elapsed_seconds;
                let eta = duration((windows - seen) as f64 / rate);
                let status = if seen == windows {
                    "finishing epoch".to_owned()
                } else {
                    format!("ETA {eta}")
                };
                let line = format!(
                    "Epoch {epoch}/{epochs}  {seen}/{windows}  loss {loss:.4}  {rate:.0} win/s  {status}"
                );
                eprint!("\r{line:<78}");
                self.last_refresh = elapsed_seconds;
            }
            Epoch {
                stats,
                epochs,
                best_epoch,
                metrics,
                windows_per_second,
                elapsed_seconds,
            } => {
                self.clear();
                let score = metrics
                    .map(|_| format!("  {} {:.4}", self.metric, stats.fitness))
                    .unwrap_or_default();
                let best = if stats.epoch == best_epoch {
                    "  best"
                } else {
                    ""
                };
                eprintln!(
                    "Epoch {:>3}/{epochs}  loss {:.5}{score}  {windows_per_second:.0} win/s  {}{best}",
                    stats.epoch,
                    stats.loss,
                    duration(elapsed_seconds),
                );
            }
            DryRun { loss } => {
                eprintln!("Dry run passed. Loss {loss:.6}. No training files written.")
            }
            Finish {
                run_dir,
                best_model,
                best_epoch,
                early_stopped,
                elapsed_seconds,
                ..
            } => {
                let status = if early_stopped {
                    "Stopped early"
                } else {
                    "Finished"
                };
                eprintln!(
                    "{status} in {}  best epoch {best_epoch}",
                    duration(elapsed_seconds)
                );
                crate::stdout(|out| match best_model {
                    Some(model) => writeln!(out, "Best model  {}", model.display()),
                    None => writeln!(out, "Results saved to {}", run_dir.display()),
                })?;
            }
            _ => {}
        }
        Ok(())
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        self.clear();
    }
}
