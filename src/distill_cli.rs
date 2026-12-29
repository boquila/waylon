use crate::DeviceSelection;
use clap::Args;
use std::path::PathBuf;
use waylon::{
    ModelId, Result,
    training::{DistillOptions, distill},
};

#[derive(Debug, Args)]
pub struct DistillArgs {
    /// Frozen classification or tagging Burnpack.
    #[arg(long)]
    teacher: PathBuf,
    /// Student architecture from 'waylon models'.
    #[arg(long, hide_possible_values = true)]
    student: ModelId,
    /// New Burnpack. Defaults to <student>.bpk.
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long, value_parser = DeviceSelection::parser(), default_value = "cpu")]
    device: DeviceSelection,
    #[command(flatten)]
    options: DistillOptions,
}

impl DistillArgs {
    pub fn run(self) -> Result<()> {
        let output = self
            .output
            .unwrap_or_else(|| self.student.artifact_filename().into());
        distill(
            self.teacher,
            self.student,
            &output,
            self.options,
            self.device.resolve()?,
        )?;
        crate::stdout(|out| writeln!(out, "Saved {}", output.display()))?;
        Ok(())
    }
}
