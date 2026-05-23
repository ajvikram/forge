//! Deterministic replay. Re-runs a past `forge do` invocation by feeding
//! the original LLM responses (parsed out of `transcript.jsonl`) back into
//! the agent loop via [`ScriptedClient`]. Tool dispatch goes through the
//! same content-addressed cache (T17) so repeated read-tools hit and the
//! reproduction stays bit-identical for the agent loop's purposes.
//!
//! The replay is meant for two use cases:
//!
//! 1. **Harness regression testing** — record a corpus of green runs, replay
//!    them in CI. If a replay's exit reason or tool-call count diverges,
//!    something in the harness regressed.
//! 2. **Counterfactual debugging** — replay with a different `Compactor`
//!    or new `CompactionPolicy` to A/B the change without re-burning
//!    expensive LLM tokens.

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;

use forge_llm::{ChatResponse, ScriptedClient, ToolCall, Usage};

use crate::transcript::{TranscriptError, TranscriptEvent};

/// Read `transcript.jsonl` and return every event in source order. Failed
/// lines are propagated as `TranscriptError::Serde` — a corrupt transcript
/// can't be replayed.
pub fn read_transcript_events(path: &Path) -> Result<Vec<TranscriptEvent>, TranscriptError> {
    let f = fs::File::open(path)?;
    let mut events = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        // The transcript writes `{ ts, ...event_fields }` envelopes. We
        // deserialize into a generic Value first so we can strip `ts`,
        // then re-parse into the strongly-typed enum.
        let mut v: serde_json::Value = serde_json::from_str(&line)?;
        if let Some(obj) = v.as_object_mut() {
            obj.remove("ts");
        }
        let event: TranscriptEvent = serde_json::from_value(v)?;
        events.push(event);
    }
    Ok(events)
}

/// Build a [`ScriptedClient`] whose canned responses are the `llm_response`
/// events from `events`, in order. Returns the original task + model so the
/// caller can preserve them in the replay's new transcript.
pub fn scripted_from_events(events: &[TranscriptEvent]) -> ReplayInputs {
    let mut responses = Vec::new();
    let mut task = String::new();
    let mut model = String::new();
    let mut original_reason: Option<String> = None;

    for ev in events {
        match ev {
            TranscriptEvent::Start { task: t, model: m } => {
                task = t.clone();
                model = m.clone();
            }
            TranscriptEvent::LlmResponse {
                content,
                tool_calls,
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                let tcs: Vec<ToolCall> = tool_calls
                    .iter()
                    .map(|rt| ToolCall {
                        id: rt.id.clone(),
                        name: rt.name.clone(),
                        args: rt.args.clone(),
                    })
                    .collect();
                responses.push(ChatResponse {
                    content: content.clone(),
                    tool_calls: tcs,
                    usage: Usage {
                        prompt_tokens: *prompt_tokens,
                        completion_tokens: *completion_tokens,
                    },
                });
            }
            TranscriptEvent::Done { reason } => {
                original_reason = Some(reason.clone());
            }
            _ => {}
        }
    }

    ReplayInputs {
        client: ScriptedClient::new(responses),
        task,
        model,
        original_reason,
    }
}

/// Bundle the result of parsing a replay-source transcript.
pub struct ReplayInputs {
    pub client: ScriptedClient,
    pub task: String,
    pub model: String,
    pub original_reason: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::{RecordedToolCall, Transcript};

    #[tokio::test]
    async fn round_trips_a_recorded_transcript() {
        let tmp = tempfile::tempdir().unwrap();
        let t = Transcript::create(tmp.path()).unwrap();
        t.log(&TranscriptEvent::Start {
            task: "do thing".into(),
            model: "qwen".into(),
        })
        .unwrap();
        t.log(&TranscriptEvent::LlmResponse {
            iter: 1,
            content: "thinking…".into(),
            tool_calls: vec![RecordedToolCall {
                id: "a".into(),
                name: "fs.read".into(),
                args: serde_json::json!({"path": "src/lib.rs"}),
            }],
            prompt_tokens: 100,
            completion_tokens: 5,
        })
        .unwrap();
        t.log(&TranscriptEvent::LlmResponse {
            iter: 2,
            content: "DONE".into(),
            tool_calls: vec![],
            prompt_tokens: 50,
            completion_tokens: 1,
        })
        .unwrap();
        t.log(&TranscriptEvent::Done {
            reason: "done".into(),
        })
        .unwrap();

        let events = read_transcript_events(&t.run_dir().join("transcript.jsonl")).unwrap();
        let inputs = scripted_from_events(&events);
        assert_eq!(inputs.task, "do thing");
        assert_eq!(inputs.model, "qwen");
        assert_eq!(inputs.original_reason.as_deref(), Some("done"));
        // 2 LlmResponse events were recorded, so ScriptedClient has 2 canned
        // responses.
        assert_eq!(inputs.client.remaining(), 2);
    }
}
