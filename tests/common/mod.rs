use std::{
    path::Path,
    process::{Command, Output},
};
use tempfile::TempDir;

/// Run each training job in a new process. Initialization and dropout seeds
/// belong to the backend and must be isolated from unrelated parallel tests.
pub struct Project(pub TempDir);

impl Project {
    pub fn demo(task: &str) -> Self {
        let project = Self(
            tempfile::Builder::new()
                .prefix("waylon test ")
                .tempdir()
                .unwrap(),
        );
        project.run(&["data", "demo", "--task", task, "--out-dir", "demo"]);
        project
    }

    pub fn path(&self) -> &Path {
        self.0.path()
    }

    pub fn invoke(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_waylon"))
            .args(args)
            .current_dir(self.path())
            .env("RAYON_NUM_THREADS", "2")
            .output()
            .expect("start Waylon")
    }

    pub fn run(&self, args: &[&str]) -> String {
        let output = self.invoke(args);
        assert!(
            output.status.success(),
            "waylon {args:?} failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    }
}
