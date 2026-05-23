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
//! `tool_calls` is empty but the content parses as a tool-call-shaped JSON
//! object, we synthesize a [`ToolCall`] and clear the content. Models that
//! already use the native field are untouched.

use crate::types::ToolCall;

/// Pattern-match the content against the known inline tool-call shapes and,
/// if it matches, return synthesized [`ToolCall`]s. Returns `(new_content,
/// new_tool_calls)`. If the existing `tool_calls` is non-empty we trust
/// the backend's parser and pass through unchanged.
pub fn extract_inline_tool_calls(
    content: String,
    existing: Vec<ToolCall>,
) -> (String, Vec<ToolCall>) {
    if !existing.is_empty() {
        return (content, existing);
    }
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return (content, existing);
    }

    // Strip optional <tool_call>...</tool_call> tags (some Llama / Hermes variants).
    let stripped = strip_tool_call_tags(trimmed);

    if let Some(call) = parse_tool_call_json(stripped) {
        return (String::new(), vec![call]);
    }

    // Some models prepend a brief prose preamble before the JSON. Try
    // pulling out the first balanced `{...}` block and parsing that.
    if let Some(json_blob) = first_json_object(trimmed) {
        if let Some(call) = parse_tool_call_json(json_blob) {
            return (String::new(), vec![call]);
        }
    }

    (content, existing)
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
        let (_, t) = extract_inline_tool_calls(content.into(), vec![]);
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].name, "fs.read");
    }

    #[test]
    fn handles_double_encoded_arguments() {
        // Some models double-encode args as a JSON string.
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
}
