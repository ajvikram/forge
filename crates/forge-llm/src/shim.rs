//! Tool-call format shims for models that don't use Ollama's native
//! `tool_calls` field.
//!
//! Qwen2.5-Coder (and several other Qwen variants) emit a tool invocation
//! as a JSON object embedded in the assistant's `content`:
//!
//! ```text
//! {"name": "fs.read", "arguments": {"path": "src/lib.rs"}}
//! ```
//!
//! Ollama doesn't lift that into `message.tool_calls` for us, so the agent
//! loop sees an "assistant said something but didn't call anything" and
//! exits with `NoProgress` even though the model clearly meant to invoke
//! a tool.
//!
//! [`extract_inline_tool_calls`] recovers this case: if the structured
//! `tool_calls` is empty but the content parses as tool-call-shaped JSON
//! objects, we synthesize [`ToolCall`]s and return any remaining non-JSON
//! prose. Models that already use the native field are untouched.

use crate::types::ToolCall;

/// Chat-template control tokens that some models leak into their output.
/// We strip these unconditionally before further processing.
pub const LEAKED_TOKENS: &[&str] = &["<|im_start|>", "<|im_end|>", "<|im_sep|>", "<|endoftext|>"];

/// Max byte length of any token in [`LEAKED_TOKENS`]. Streaming renderers
/// buffer up to this many bytes from the tail of each chunk so a leaked
/// token split across two chunks still gets stripped. `"<|endoftext|>".len()`
/// is 13 — round up for headroom.
pub const MAX_LEAKED_TOKEN_LEN: usize = 14;

/// Strip leaked chat-template tokens from content.
pub fn strip_leaked_tokens(s: &str) -> String {
    let mut out = s.to_string();
    for tok in LEAKED_TOKENS {
        out = out.replace(tok, "");
    }
    out
}

/// Pattern-match the content against the known inline tool-call shapes and,
/// if it matches, return synthesized [`ToolCall`]s. Returns `(new_content,
/// new_tool_calls)`. If the existing `tool_calls` is non-empty we trust
/// the backend's parser and pass through unchanged.
///
/// Supports multiple inline tool calls in one response: each JSON object
/// that looks like a tool call is extracted, and any remaining prose is
/// returned as the content.
pub fn extract_inline_tool_calls(
    content: String,
    existing: Vec<ToolCall>,
) -> (String, Vec<ToolCall>) {
    if !existing.is_empty() {
        // Still strip leaked tokens from content even when native calls exist.
        let cleaned = strip_leaked_tokens(&content);
        return (cleaned, existing);
    }
    let cleaned = strip_leaked_tokens(&content);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return (String::new(), existing);
    }

    // Strip optional <tool_call>...</tool_call> tags (some Llama / Hermes variants).
    let stripped = strip_tool_call_tags(trimmed);

    // Fast path: entire content is a single tool-call JSON object.
    if let Some(call) = parse_tool_call_json(stripped) {
        return (String::new(), vec![call]);
    }

    // Multi-call path: scan for ALL balanced `{...}` blocks that parse as
    // tool calls. Collect remaining text as prose.
    let mut calls = Vec::new();
    let mut remainder = String::new();
    let mut pos = 0;
    let bytes = trimmed.as_bytes();

    while pos < bytes.len() {
        if bytes[pos] == b'{' {
            if let Some(json_blob) = first_json_object(&trimmed[pos..]) {
                if let Some(call) = parse_tool_call_json(json_blob) {
                    calls.push(call);
                    pos += json_blob.len();
                    continue;
                }
            }
        }
        // Not a tool-call JSON — accumulate into remainder.
        // Advance to next potential JSON start or end of string.
        let next_brace = trimmed[pos + 1..].find('{').map(|i| pos + 1 + i);
        let end = next_brace.unwrap_or(trimmed.len());
        let chunk = &trimmed[pos..end];
        remainder.push_str(chunk);
        pos = end;
    }

    if calls.is_empty() {
        return (cleaned, existing);
    }

    // Return any non-JSON prose so the caller can still check for DONE etc.
    let remainder = remainder.trim().to_string();
    (remainder, calls)
}

fn strip_tool_call_tags(s: &str) -> &str {
    let s = s.strip_prefix("<tool_call>").map(str::trim).unwrap_or(s);
    s.strip_suffix("</tool_call>").map(str::trim).unwrap_or(s)
}

fn parse_tool_call_json(s: &str) -> Option<ToolCall> {
    let v: serde_json::Value = serde_json::from_str(s).ok()?;
    let obj = v.as_object()?;
    let name = obj.get("name").and_then(|n| n.as_str())?.to_string();
    let args = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))
        .cloned()
        .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));
    let args = match args {
        // Some models double-encode args as a string.
        serde_json::Value::String(s) => {
            serde_json::from_str(&s).unwrap_or(serde_json::Value::String(s))
        }
        other => other,
    };
    // Synthesize a stable-ish id from name + args.
    let mut h = blake3::Hasher::new();
    h.update(name.as_bytes());
    h.update(args.to_string().as_bytes());
    let id = format!("inline_{}", &h.finalize().to_hex()[..12]);
    Some(ToolCall { id, name, args })
}

/// Scan `s` for the first balanced `{...}` substring and return it.
fn first_json_object(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth: i32 = 0;
    let mut in_str = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if escape {
            escape = false;
            continue;
        }
        match b {
            b'\\' if in_str => escape = true,
            b'"' => in_str = !in_str,
            b'{' if !in_str => depth += 1,
            b'}' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn passes_through_when_native_tool_calls_present() {
        let native = vec![ToolCall {
            id: "x".into(),
            name: "fs.read".into(),
            args: json!({"path": "a"}),
        }];
        let (c, t) = extract_inline_tool_calls("ignored".into(), native.clone());
        assert_eq!(c, "ignored");
        assert_eq!(t, native);
    }

    #[test]
    fn extracts_qwen_inline_call() {
        let content = r#"{"name": "fs.read", "arguments": {"path": "src/lib.rs"}}"#;
        let (c, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(c, "");
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].name, "fs.read");
        assert_eq!(t[0].args["path"], "src/lib.rs");
    }

    #[test]
    fn extracts_call_wrapped_in_tool_call_tags() {
        let content =
            r#"<tool_call>{"name":"fs.write","arguments":{"path":"x","content":"y"}}</tool_call>"#;
        let (c, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(c, "");
        assert_eq!(t[0].name, "fs.write");
        assert_eq!(t[0].args["content"], "y");
    }

    #[test]
    fn extracts_call_after_prose_preamble() {
        let content = r#"I will read the file first.
{"name": "fs.read", "arguments": {"path": "src/lib.rs"}}"#;
        let (c, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].name, "fs.read");
        assert_eq!(c, "I will read the file first.");
    }

    #[test]
    fn handles_double_encoded_arguments() {
        let content = r#"{"name":"fs.read","arguments":"{\"path\":\"src/lib.rs\"}"}"#;
        let (_, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(t[0].args["path"], "src/lib.rs");
    }

    #[test]
    fn parameters_alias_for_arguments() {
        let content = r#"{"name":"fs.read","parameters":{"path":"x"}}"#;
        let (_, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(t[0].args["path"], "x");
    }

    #[test]
    fn leaves_plain_text_alone() {
        let content = "I am thinking about what to do.";
        let (c, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(c, "I am thinking about what to do.");
        assert!(t.is_empty());
    }

    #[test]
    fn leaves_done_marker_alone() {
        let content = "All set. DONE";
        let (c, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(c, "All set. DONE");
        assert!(t.is_empty());
    }

    #[test]
    fn inline_calls_get_deterministic_ids_for_same_call() {
        let content = r#"{"name":"fs.read","arguments":{"path":"a"}}"#;
        let (_, t1) = extract_inline_tool_calls(content.into(), vec![]);
        let (_, t2) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(t1[0].id, t2[0].id);
    }

    #[test]
    fn extracts_multiple_inline_calls() {
        let content = r#"{"name": "test.run", "arguments": {}}
{"name": "lint.run", "arguments": {"fix": true}}"#;
        let (c, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(t.len(), 2);
        assert_eq!(t[0].name, "test.run");
        assert_eq!(t[1].name, "lint.run");
        assert_eq!(t[1].args["fix"], true);
        assert_eq!(c, "");
    }

    #[test]
    fn extracts_multiple_calls_with_prose_and_done() {
        let content = r#"I'll run tests now.
{"name": "test.run", "arguments": {}}
{"name": "lint.run", "arguments": {}}
DONE"#;
        let (c, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(t.len(), 2);
        assert_eq!(t[0].name, "test.run");
        assert_eq!(t[1].name, "lint.run");
        assert!(c.contains("DONE"));
    }

    #[test]
    fn strips_im_start_tokens() {
        let content = "<|im_start|>\n{\"name\": \"fs.read\", \"arguments\": {\"path\": \"x\"}}";
        let (c, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].name, "fs.read");
        assert_eq!(c, "");
    }

    #[test]
    fn strips_multiple_leaked_tokens() {
        let content =
            "<|im_start|>user\n<|im_start|>\n{\"name\":\"test.run\",\"arguments\":{}}<|im_start|>";
        let (c, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].name, "test.run");
        assert!(!c.contains("<|im_start|>"));
    }

    #[test]
    fn strips_leaked_tokens_from_native_calls() {
        let native = vec![ToolCall {
            id: "x".into(),
            name: "fs.read".into(),
            args: json!({"path": "a"}),
        }];
        let (c, t) =
            extract_inline_tool_calls("<|im_start|>some content<|im_end|>".into(), native.clone());
        assert_eq!(c, "some content");
        assert_eq!(t, native);
    }
}
