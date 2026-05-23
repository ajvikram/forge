//! Per-iteration checkpoints. After each iteration in `run_task`, the
//! `CheckpointManager` writes:
//!
//! ```text
//! <run_dir>/ck/iter-NNNN.json     — Checkpoint metadata (JSON for inspect)
//! <run_dir>/ck/iter-NNNN.tar.zst  — only the files this run has written
//! ```
//!
//! On `forge resume <run_id>` (T19) we load the latest `Checkpoint`, restore
//! the tar.zst into the repo, and seed `RunInputs.resume_from` so the agent
//! loop picks up after `iter` with the same history + budget accounting.
//!
//! We intentionally only snapshot files the agent itself has written (a
//! `fs.write` succeeded). Untouched repo files keep whatever the user has on
//! disk now — that's the whole point of being able to resume on a fresh
//! checkout.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::debug;

use forge_llm::ChatMessage;

/// Forge harness version, baked in at compile time. Replay refuses to run if
/// a checkpoint was produced by a different version (T25).
pub const HARNESS_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Error)]
pub enum CheckpointError {
    #[error("io: {0}")]
    Io(#[from] io::Error),
    #[error("serde: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("no checkpoint found in {0}")]
    NotFound(String),
    #[error("invalid checkpoint name: {0}")]
    InvalidName(String),
    #[error("harness version mismatch: checkpoint={ck}, binary={bin}")]
    VersionMismatch { ck: String, bin: String },
}

/// Runtime budget counters captured at checkpoint time. Static `budgets`
/// from `Config` aren't here — those are re-applied from the live config on
/// resume.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct BudgetState {
    pub total_tool_calls: u32,
    pub total_tokens: u32,
    /// Unix-ms when the **original** task started. Resumes anchor wall-clock
    /// on this, not the resume time, so the user can't extend the budget by
    /// retrying.
    pub started_at_unix_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint {
    pub iter: u32,
    pub mode_name: String,
    pub history: Vec<ChatMessage>,
    pub budgets: BudgetState,
    /// Files written by the agent so far, **relative to repo_root**.
    pub written_files: BTreeSet<PathBuf>,
    pub harness_version: String,
    pub task: String,
    pub model: String,
}

pub struct CheckpointManager {
    dir: PathBuf,
    repo_root: PathBuf,
    written: Mutex<BTreeSet<PathBuf>>,
}

impl CheckpointManager {
    /// Create the `<run_dir>/ck/` directory if needed. Tracks the set of
    /// files the agent has written so each saved tar.zst stays minimal.
    /// `repo_root` is canonicalized internally so symlinked tempdirs
    /// (`/tmp` → `/private/tmp` on macOS) line up with paths the FS tools
    /// hand back after their own `canonicalize`.
    pub fn new(run_dir: &Path, repo_root: PathBuf) -> Result<Self, CheckpointError> {
        let dir = run_dir.join("ck");
        fs::create_dir_all(&dir)?;
        let repo_root = repo_root.canonicalize().unwrap_or(repo_root);
        Ok(Self {
            dir,
            repo_root,
            written: Mutex::new(BTreeSet::new()),
        })
    }

    /// Snapshot of files the agent has written this run. Relative to
    /// `repo_root`. Used by episodic memory to record `files_touched`.
    pub fn written_files(&self) -> Vec<PathBuf> {
        self.written
            .lock()
            .expect("checkpoint mutex poisoned")
            .iter()
            .cloned()
            .collect()
    }

    /// Reload tracked write set from a checkpoint we're resuming. Without
    /// this, a resumed run would save tar.zst files missing files the
    /// original run wrote earlier than the resumed iter.
    pub fn prime_written(&self, files: impl IntoIterator<Item = PathBuf>) {
        let mut g = self.written.lock().expect("checkpoint mutex poisoned");
        for p in files {
            g.insert(p);
        }
    }

    /// Mark a path as written. `path` may be absolute or relative; we store
    /// the relative-to-repo_root form so checkpoints are portable.
    pub fn record_write(&self, path: PathBuf) {
        let canon = path.canonicalize().unwrap_or(path);
        let rel = canon
            .strip_prefix(&self.repo_root)
            .map(|p| p.to_path_buf())
            .unwrap_or(canon);
        if rel.as_os_str().is_empty() {
            return; // refuse to record "" — would tar the whole tree
        }
        self.written
            .lock()
            .expect("checkpoint mutex poisoned")
            .insert(rel);
    }

    /// Persist a checkpoint for `iter`. Returns the metadata path.
    pub fn save(
        &self,
        iter: u32,
        mode_name: &str,
        history: &[ChatMessage],
        budgets: &BudgetState,
        task: &str,
        model: &str,
    ) -> Result<PathBuf, CheckpointError> {
        let written_files = self
            .written
            .lock()
            .expect("checkpoint mutex poisoned")
            .clone();
        let ck = Checkpoint {
            iter,
            mode_name: mode_name.to_string(),
            history: history.to_vec(),
            budgets: budgets.clone(),
            written_files: written_files.clone(),
            harness_version: HARNESS_VERSION.to_string(),
            task: task.to_string(),
            model: model.to_string(),
        };
        let meta_path = self.dir.join(iter_filename(iter, "json"));
        {
            let mut w = BufWriter::new(File::create(&meta_path)?);
            serde_json::to_writer_pretty(&mut w, &ck)?;
        }
        if !written_files.is_empty() {
            let arc_path = self.dir.join(iter_filename(iter, "tar.zst"));
            create_archive(&arc_path, &self.repo_root, &written_files)?;
        }
        debug!(iter, files = written_files.len(), "checkpoint saved");
        Ok(meta_path)
    }
}

fn iter_filename(iter: u32, ext: &str) -> String {
    format!("iter-{iter:04}.{ext}")
}

/// List the iteration numbers of all checkpoints in `ck_dir`, ascending.
pub fn list_iters(ck_dir: &Path) -> Result<Vec<u32>, CheckpointError> {
    if !ck_dir.exists() {
        return Ok(Vec::new());
    }
    let mut iters = Vec::new();
    for entry in fs::read_dir(ck_dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if let Some(num) = name
            .strip_prefix("iter-")
            .and_then(|s| s.strip_suffix(".json"))
            .and_then(|s| s.parse::<u32>().ok())
        {
            iters.push(num);
        }
    }
    iters.sort_unstable();
    Ok(iters)
}

/// Load checkpoint metadata for `iter` (or the latest if `None`). Does **not**
/// restore files; call `restore_files` for that.
pub fn load_checkpoint(ck_dir: &Path, iter: Option<u32>) -> Result<Checkpoint, CheckpointError> {
    let target = match iter {
        Some(i) => i,
        None => *list_iters(ck_dir)?
            .last()
            .ok_or_else(|| CheckpointError::NotFound(ck_dir.display().to_string()))?,
    };
    let path = ck_dir.join(iter_filename(target, "json"));
    let r = BufReader::new(File::open(&path)?);
    let ck: Checkpoint = serde_json::from_reader(r)?;
    Ok(ck)
}

/// Restore the file snapshot for `iter` into `target_root`. No-op if no
/// archive exists for that iter (i.e. nothing was written by the original
/// run up to that point).
pub fn restore_files(ck_dir: &Path, iter: u32, target_root: &Path) -> Result<(), CheckpointError> {
    let arc_path = ck_dir.join(iter_filename(iter, "tar.zst"));
    if !arc_path.exists() {
        return Ok(());
    }
    extract_archive(&arc_path, target_root)
}

fn create_archive(
    target: &Path,
    repo_root: &Path,
    files: &BTreeSet<PathBuf>,
) -> Result<(), CheckpointError> {
    let f = File::create(target)?;
    let encoder = zstd::Encoder::new(f, 3)?.auto_finish();
    let mut builder = tar::Builder::new(encoder);
    for rel in files {
        if !rel.is_relative() || rel.as_os_str().is_empty() {
            // Defensive: only relative paths are valid tar entries. The
            // record_write fix above should keep this branch dead.
            tracing::warn!(?rel, "skipping non-relative path in checkpoint archive");
            continue;
        }
        let abs = repo_root.join(rel);
        if abs.exists() {
            builder.append_path_with_name(&abs, rel)?;
        }
    }
    builder.finish()?;
    Ok(())
}

fn extract_archive(archive: &Path, target_root: &Path) -> Result<(), CheckpointError> {
    let f = File::open(archive)?;
    let decoder = zstd::Decoder::new(f)?;
    let mut a = tar::Archive::new(decoder);
    a.unpack(target_root)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_history() -> Vec<ChatMessage> {
        vec![
            ChatMessage::system("you are helpful"),
            ChatMessage::user("do the thing"),
            ChatMessage::assistant("ok"),
        ]
    }

    fn make_repo() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/lib.rs"), b"// placeholder\n").unwrap();
        dir
    }

    #[test]
    fn save_then_load_round_trips_metadata() {
        let repo = make_repo();
        let run_dir = repo.path().join("run1");
        std::fs::create_dir_all(&run_dir).unwrap();
        let mgr = CheckpointManager::new(&run_dir, repo.path().to_path_buf()).unwrap();

        let budgets = BudgetState {
            total_tool_calls: 3,
            total_tokens: 100,
            started_at_unix_ms: 17_000_000_000,
        };
        let path = mgr
            .save(2, "Impl", &sample_history(), &budgets, "task", "model")
            .unwrap();
        assert!(path.exists());

        let ck_dir = run_dir.join("ck");
        let loaded = load_checkpoint(&ck_dir, Some(2)).unwrap();
        assert_eq!(loaded.iter, 2);
        assert_eq!(loaded.budgets, budgets);
        assert_eq!(loaded.history.len(), 3);
        assert_eq!(loaded.task, "task");
        assert_eq!(loaded.harness_version, HARNESS_VERSION);
    }

    #[test]
    fn list_iters_returns_sorted() {
        let repo = make_repo();
        let run_dir = repo.path().join("run1");
        std::fs::create_dir_all(&run_dir).unwrap();
        let mgr = CheckpointManager::new(&run_dir, repo.path().to_path_buf()).unwrap();
        let b = BudgetState::default();
        mgr.save(3, "Impl", &[], &b, "t", "m").unwrap();
        mgr.save(1, "Impl", &[], &b, "t", "m").unwrap();
        mgr.save(2, "Impl", &[], &b, "t", "m").unwrap();
        let ck_dir = run_dir.join("ck");
        assert_eq!(list_iters(&ck_dir).unwrap(), vec![1, 2, 3]);
    }

    #[test]
    fn load_checkpoint_with_none_picks_latest() {
        let repo = make_repo();
        let run_dir = repo.path().join("run1");
        std::fs::create_dir_all(&run_dir).unwrap();
        let mgr = CheckpointManager::new(&run_dir, repo.path().to_path_buf()).unwrap();
        let b = BudgetState::default();
        mgr.save(1, "Impl", &[], &b, "t", "m").unwrap();
        mgr.save(5, "Impl", &[], &b, "t", "m").unwrap();
        mgr.save(3, "Impl", &[], &b, "t", "m").unwrap();
        let ck = load_checkpoint(&run_dir.join("ck"), None).unwrap();
        assert_eq!(ck.iter, 5);
    }

    #[test]
    fn record_write_then_save_archives_file() {
        let repo = make_repo();
        let run_dir = repo.path().join("run1");
        std::fs::create_dir_all(&run_dir).unwrap();
        let mgr = CheckpointManager::new(&run_dir, repo.path().to_path_buf()).unwrap();
        // Agent writes a new file
        std::fs::write(repo.path().join("src/lib.rs"), b"pub fn greet() {}\n").unwrap();
        mgr.record_write(repo.path().join("src/lib.rs"));

        mgr.save(1, "Impl", &[], &BudgetState::default(), "t", "m")
            .unwrap();
        let arc = run_dir.join("ck/iter-0001.tar.zst");
        assert!(arc.exists(), "expected archive at {}", arc.display());

        // Restore into a fresh dir.
        let restore_dir = tempfile::tempdir().unwrap();
        restore_files(&run_dir.join("ck"), 1, restore_dir.path()).unwrap();
        let content = std::fs::read_to_string(restore_dir.path().join("src/lib.rs")).unwrap();
        assert_eq!(content, "pub fn greet() {}\n");
    }

    #[test]
    fn empty_write_set_means_no_archive() {
        let repo = make_repo();
        let run_dir = repo.path().join("run1");
        std::fs::create_dir_all(&run_dir).unwrap();
        let mgr = CheckpointManager::new(&run_dir, repo.path().to_path_buf()).unwrap();
        mgr.save(1, "Impl", &[], &BudgetState::default(), "t", "m")
            .unwrap();
        assert!(run_dir.join("ck/iter-0001.json").exists());
        assert!(!run_dir.join("ck/iter-0001.tar.zst").exists());
    }

    #[test]
    fn restore_with_no_archive_is_noop() {
        let dir = tempfile::tempdir().unwrap();
        restore_files(dir.path(), 7, dir.path()).unwrap();
    }

    #[test]
    fn load_checkpoint_not_found_when_empty() {
        let dir = tempfile::tempdir().unwrap();
        let err = load_checkpoint(dir.path(), None).unwrap_err();
        assert!(matches!(err, CheckpointError::NotFound(_)));
    }

    #[test]
    fn prime_written_carries_state_across_resumes() {
        let repo = make_repo();
        let run_dir = repo.path().join("run1");
        std::fs::create_dir_all(&run_dir).unwrap();
        let mgr = CheckpointManager::new(&run_dir, repo.path().to_path_buf()).unwrap();
        mgr.prime_written([PathBuf::from("src/lib.rs")]);

        std::fs::write(repo.path().join("src/lib.rs"), b"// resumed\n").unwrap();
        mgr.save(1, "Impl", &[], &BudgetState::default(), "t", "m")
            .unwrap();
        // The archive should include src/lib.rs even though we never called
        // record_write in this manager — prime_written carried it.
        let arc = run_dir.join("ck/iter-0001.tar.zst");
        assert!(arc.exists());
    }
}
