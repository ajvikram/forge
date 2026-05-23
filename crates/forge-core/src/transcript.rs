//! Per-run transcript: each `forge do` invocation gets a fresh directory
//! under `.forge/runs/<ISO-timestamp>-<rand6>/` holding the task, the
//! effective config, an append-only `transcript.jsonl`, and (if the working
//! tree is a git repo) a `diff.patch` of the changes made during the run.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use forge_types::Config;

const RAND_SUFFIX_LEN: usize = 6;

#[derive(Debug, Error)]
pub enum TranscriptError {
    #[error("io error writing transcript: {0}")]
    Io(#[from] std::io::Error),
    #[error("serde error in transcript: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("config serialize: {0}")]
    Config(#[from] forge_types::ConfigError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TranscriptEvent {
    Start {
        task: String,
        model: String,
    },
    ModeEnter {
        mode: String,
    },
    ModeExit {
        mode: String,
        reason: String,
    },
    LlmRequest {
        iter: u32,
        n_messages: usize,
    },
    LlmResponse {
        iter: u32,
        content: String,
        tool_calls: Vec<RecordedToolCall>,
        prompt_tokens: u32,
        completion_tokens: u32,
    },
    ToolCall {
        iter: u32,
        id: String,
        name: String,
        args: Value,
    },
    ToolResult {
        iter: u32,
        id: String,
        name: String,
        ok: bool,
        output: Value,
        duration_ms: u64,
    },
    Compaction {
        iter: u32,
        before_messages: usize,
        after_messages: usize,
        before_tokens: usize,
        after_tokens: usize,
        deduped_messages: usize,
    },
    /// Episodic memory retrieved one or more similar past runs and
    /// prepended them to the system prompt. `count` is the number of
    /// episodes injected; `chars` is the size of the injected block.
    MemoryRetrieved {
        count: usize,
        chars: usize,
        top_score: f32,
    },
    /// A new episode was persisted at the end of the run.
    MemoryRecorded {
        run_id: String,
        embedding_model: String,
    },
    /// A Policy returned a non-Allow verdict. `phase` ∈ {"pre","post","final"};
    /// `severity` ∈ {"warn","block"}; `policy` is the policy's name. When
    /// severity is "block" at phase "final", the run exits with
    /// `ExitReason::PolicyViolation` carrying this reason.
    PolicyViolation {
        iter: u32,
        phase: String,
        policy: String,
        severity: String,
        tool_id: String,
        reason: String,
    },
    Error {
        message: String,
    },
    Done {
        reason: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordedToolCall {
    pub id: String,
    pub name: String,
    pub args: Value,
}

#[derive(Serialize)]
struct Envelope<'a> {
    ts: String,
    #[serde(flatten)]
    event: &'a TranscriptEvent,
}

pub struct Transcript {
    run_dir: PathBuf,
    file: Mutex<BufWriter<File>>,
}

impl Transcript {
    /// Create a fresh run directory under `runs_root` and open
    /// `transcript.jsonl` for append. `runs_root` is usually
    /// `<repo_root>/.forge/runs`.
    pub fn create(runs_root: &Path) -> Result<Self, TranscriptError> {
        fs::create_dir_all(runs_root)?;
        let dir = runs_root.join(generate_run_id());
        fs::create_dir_all(&dir)?;
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("transcript.jsonl"))?;
        Ok(Self {
            run_dir: dir,
            file: Mutex::new(BufWriter::new(file)),
        })
    }

    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    /// Write `task.txt`.
    pub fn write_task(&self, task: &str) -> Result<(), TranscriptError> {
        fs::write(self.run_dir.join("task.txt"), task)?;
        Ok(())
    }

    /// Write the effective `config.toml` snapshot.
    pub fn write_config(&self, cfg: &Config) -> Result<(), TranscriptError> {
        let text = cfg.to_toml_string()?;
        fs::write(self.run_dir.join("config.toml"), text)?;
        Ok(())
    }

    /// Write `diff.patch`. Pass empty string if no diff was captured.
    pub fn write_diff(&self, diff: &str) -> Result<(), TranscriptError> {
        fs::write(self.run_dir.join("diff.patch"), diff)?;
        Ok(())
    }

    /// Append an event and flush. Each line is a self-contained JSON object.
    pub fn log(&self, event: &TranscriptEvent) -> Result<(), TranscriptError> {
        let env = Envelope {
            ts: Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
            event,
        };
        let line = serde_json::to_string(&env)?;
        let mut guard = self.file.lock().expect("transcript mutex poisoned");
        writeln!(guard, "{line}")?;
        guard.flush()?;
        Ok(())
    }
}

fn generate_run_id() -> String {
    let ts = Utc::now().format("%Y%m%dT%H%M%SZ");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    // Cheap deterministic suffix using nanos; collisions are vanishingly
    // unlikely at human invocation cadence and we don't want to pull in a
    // full RNG dep for this.
    let alphabet: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut x = nanos as u64;
    let mut suffix = String::with_capacity(RAND_SUFFIX_LEN);
    for _ in 0..RAND_SUFFIX_LEN {
        suffix.push(alphabet[(x % alphabet.len() as u64) as usize] as char);
        x /= alphabet.len() as u64;
        if x == 0 {
            x = nanos as u64 ^ (suffix.len() as u64).wrapping_mul(2654435761);
        }
    }
    format!("{ts}-{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn create_makes_run_dir_with_transcript_file() {
        let tmp = tempfile::tempdir().unwrap();
        let t = Transcript::create(tmp.path()).unwrap();
        assert!(t.run_dir().exists());
        assert!(t.run_dir().join("transcript.jsonl").exists());
        // run_id format
        let name = t.run_dir().file_name().unwrap().to_string_lossy();
        assert!(name.contains('T'), "expected ISO-ish id, got {name}");
        assert!(name.contains('-'), "missing rand suffix in {name}");
    }

    #[test]
    fn writes_task_config_and_diff() {
        let tmp = tempfile::tempdir().unwrap();
        let t = Transcript::create(tmp.path()).unwrap();
        t.write_task("do a thing").unwrap();
        t.write_config(&Config::defaults()).unwrap();
        t.write_diff("--- a\n+++ b\n").unwrap();
        assert_eq!(
            std::fs::read_to_string(t.run_dir().join("task.txt")).unwrap(),
            "do a thing"
        );
        assert!(std::fs::read_to_string(t.run_dir().join("config.toml"))
            .unwrap()
            .contains("[model]"));
        assert!(std::fs::read_to_string(t.run_dir().join("diff.patch"))
            .unwrap()
            .contains("+++ b"));
    }

    #[test]
    fn each_event_is_a_jsonl_line_with_timestamp() {
        let tmp = tempfile::tempdir().unwrap();
        let t = Transcript::create(tmp.path()).unwrap();
        t.log(&TranscriptEvent::Start {
            task: "demo".into(),
            model: "qwen".into(),
        })
        .unwrap();
        t.log(&TranscriptEvent::ToolCall {
            iter: 1,
            id: "call_0".into(),
            name: "fs.read".into(),
            args: json!({"path": "src/lib.rs"}),
        })
        .unwrap();
        t.log(&TranscriptEvent::Done {
            reason: "DONE marker seen".into(),
        })
        .unwrap();
        drop(t);

        let text = std::fs::read_to_string(
            std::fs::read_dir(tmp.path())
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .path()
                .join("transcript.jsonl"),
        )
        .unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        for line in &lines {
            let v: Value = serde_json::from_str(line).unwrap();
            assert!(v["ts"].is_string(), "missing ts in {line}");
            assert!(v["kind"].is_string(), "missing kind in {line}");
        }
        assert!(lines[0].contains("\"kind\":\"start\""));
        assert!(lines[2].contains("\"kind\":\"done\""));
    }
}
