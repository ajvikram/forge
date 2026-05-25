//! User-facing output for `forge do`. The agent loop publishes events to a
//! `Renderer`; concrete impls decide what to show.
//!
//! M0 ships two renderers:
//! - `StdoutRenderer` — colored mode banners, tool-call summaries, streamed
//!   assistant text. Honors `NO_COLOR`.
//! - `QuietRenderer` — suppresses everything; the CLI prints the final
//!   run-dir path after the loop returns.

use std::io::{self, Write};
use std::sync::Mutex;

use forge_llm::{strip_leaked_tokens, MAX_LEAKED_TOKEN_LEN};
use nu_ansi_term::{Color, Style};
use serde_json::Value;

pub trait Renderer: Send + Sync {
    fn on_mode_enter(&self, mode: &str);
    fn on_assistant_token(&self, s: &str);
    fn on_assistant_complete(&self);
    fn on_tool_call(&self, name: &str, args: &Value);
    fn on_tool_result(&self, name: &str, ok: bool, duration_ms: u64);
    fn on_done(&self, reason: &str);
    fn on_error(&self, msg: &str);
}

/// Streaming filter that strips chat-template control tokens (`<|im_start|>`,
/// etc.) from a sequence of assistant-output chunks before they reach the
/// terminal. Tokens that straddle a chunk boundary are caught by holding
/// back the last `MAX_LEAKED_TOKEN_LEN - 1` bytes between calls.
///
/// Stateful (not thread-safe). Wrap in a `Mutex` if multiple producers.
#[derive(Default)]
pub struct StreamingTokenFilter {
    carry: String,
}

impl StreamingTokenFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a new chunk; returns the safe-to-flush prefix (may be empty).
    pub fn push(&mut self, chunk: &str) -> String {
        let mut working = std::mem::take(&mut self.carry);
        working.push_str(chunk);
        let stripped = strip_leaked_tokens(&working);

        let hold = MAX_LEAKED_TOKEN_LEN - 1;
        let safe_end = stripped.len().saturating_sub(hold);
        // Walk back to a UTF-8 char boundary so we never split a codepoint.
        let mut boundary = safe_end;
        while boundary > 0 && !stripped.is_char_boundary(boundary) {
            boundary -= 1;
        }
        let (flush, keep) = stripped.split_at(boundary);
        let flush_owned = flush.to_string();
        self.carry = keep.to_string();
        flush_owned
    }

    /// Final flush: empty the carry buffer with one last strip pass.
    /// Returns whatever remains after stripping (may be empty).
    pub fn flush(&mut self) -> String {
        if self.carry.is_empty() {
            return String::new();
        }
        let final_text = strip_leaked_tokens(&self.carry);
        self.carry.clear();
        final_text
    }
}

pub struct StdoutRenderer {
    use_color: bool,
    /// Stdout is line-buffered; we hold a mutex so concurrent tasks can't
    /// interleave a single chunk of output mid-line.
    out: Mutex<io::Stdout>,
    filter: Mutex<StreamingTokenFilter>,
}

impl StdoutRenderer {
    pub fn new() -> Self {
        Self {
            use_color: should_color(),
            out: Mutex::new(io::stdout()),
            filter: Mutex::new(StreamingTokenFilter::new()),
        }
    }

    fn paint(&self, style: Style, s: &str) -> String {
        if self.use_color {
            style.paint(s).to_string()
        } else {
            s.to_string()
        }
    }

    /// Drain the streaming filter (final strip pass). Called from any
    /// non-token event so partial-token bytes don't desync the display
    /// when the assistant message ends mid-chunk.
    fn flush_carry(&self) {
        let tail = self.filter.lock().unwrap().flush();
        if !tail.is_empty() {
            let mut out = self.out.lock().unwrap();
            let _ = out.write_all(tail.as_bytes());
            let _ = out.flush();
        }
    }
}

impl Default for StdoutRenderer {
    fn default() -> Self {
        Self::new()
    }
}

fn should_color() -> bool {
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    // Heuristic: if stdout isn't a TTY, skip color too. We don't pull in a
    // `is_terminal` crate; std has the trait on `Stdout` as of 1.70.
    use std::io::IsTerminal;
    io::stdout().is_terminal()
}

impl Renderer for StdoutRenderer {
    fn on_mode_enter(&self, mode: &str) {
        self.flush_carry();
        let banner = format!("\n── mode: {mode} ──\n");
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out, "{}", self.paint(Color::Cyan.bold(), &banner));
    }

    fn on_assistant_token(&self, s: &str) {
        let flush = self.filter.lock().unwrap().push(s);
        if !flush.is_empty() {
            let mut out = self.out.lock().unwrap();
            let _ = out.write_all(flush.as_bytes());
            let _ = out.flush();
        }
    }

    fn on_assistant_complete(&self) {
        self.flush_carry();
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out);
    }

    fn on_tool_call(&self, name: &str, args: &Value) {
        self.flush_carry();
        let summary = summarize_args(args);
        let line = format!("  → {name}({summary})");
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out, "{}", self.paint(Color::Yellow.into(), &line));
    }

    fn on_tool_result(&self, name: &str, ok: bool, duration_ms: u64) {
        self.flush_carry();
        let glyph = if ok { "✓" } else { "✗" };
        let line = format!("  {glyph} {name} ({duration_ms} ms)");
        let style = if ok {
            Color::Green.into()
        } else {
            Color::Red.into()
        };
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out, "{}", self.paint(style, &line));
    }

    fn on_done(&self, reason: &str) {
        self.flush_carry();
        let line = format!("\ndone: {reason}");
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out, "{}", self.paint(Color::Green.bold(), &line));
    }

    fn on_error(&self, msg: &str) {
        self.flush_carry();
        let line = format!("\nerror: {msg}");
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out, "{}", self.paint(Color::Red.bold(), &line));
    }
}

pub struct QuietRenderer;

impl Renderer for QuietRenderer {
    fn on_mode_enter(&self, _mode: &str) {}
    fn on_assistant_token(&self, _s: &str) {}
    fn on_assistant_complete(&self) {}
    fn on_tool_call(&self, _name: &str, _args: &Value) {}
    fn on_tool_result(&self, _name: &str, _ok: bool, _duration_ms: u64) {}
    fn on_done(&self, _reason: &str) {}
    fn on_error(&self, _msg: &str) {}
}

fn summarize_args(args: &Value) -> String {
    match args {
        Value::Object(obj) => obj
            .iter()
            .map(|(k, v)| format!("{k}={}", short_value(v)))
            .collect::<Vec<_>>()
            .join(", "),
        other => short_value(other),
    }
}

fn short_value(v: &Value) -> String {
    let s = v.to_string();
    if s.len() > 60 {
        format!("{}…", &s[..60])
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn quiet_renderer_does_nothing() {
        let r = QuietRenderer;
        r.on_mode_enter("Impl");
        r.on_assistant_token("hi");
        r.on_tool_call("fs.read", &json!({"path": "x"}));
        r.on_tool_result("fs.read", true, 5);
        r.on_done("ok");
        // No panic == pass.
    }

    #[test]
    fn summarize_args_basic() {
        let s = summarize_args(&json!({"path": "src/lib.rs", "len": 42}));
        assert!(s.contains("path="));
        assert!(s.contains("len="));
    }

    #[test]
    fn summarize_args_truncates_long_values() {
        let huge = "x".repeat(200);
        let s = summarize_args(&json!({"content": huge}));
        assert!(s.contains("…"));
        assert!(s.len() < 100);
    }

    // ─── StreamingTokenFilter ───────────────────────────────────────────

    /// Helper: feed chunks one at a time, collect emitted text + final flush.
    fn drive(chunks: &[&str]) -> String {
        let mut f = StreamingTokenFilter::new();
        let mut out = String::new();
        for c in chunks {
            out.push_str(&f.push(c));
        }
        out.push_str(&f.flush());
        out
    }

    #[test]
    fn filter_passes_clean_text_through() {
        // Long enough to exceed the hold-back window so it actually flushes.
        let s = "hello world, this is a normal assistant message.";
        assert_eq!(drive(&[s]), s);
    }

    #[test]
    fn filter_strips_leaked_token_within_single_chunk() {
        let chunk = "before <|im_start|> after, padded to flush past the hold window";
        let out = drive(&[chunk]);
        assert!(
            !out.contains("<|im_start|>"),
            "token not stripped from output: {out:?}"
        );
        assert!(out.contains("before"));
        assert!(out.contains("after"));
    }

    #[test]
    fn filter_strips_leaked_token_split_across_chunks() {
        // "<|im_start|>" sliced after "<|im".
        let out = drive(&[
            "ok ",
            "<|im",
            "_start|>",
            " done with padding so the tail flushes ok",
        ]);
        assert!(
            !out.contains("<|im_start|>") && !out.contains("<|im"),
            "split token leaked: {out:?}"
        );
        assert!(out.contains("ok "));
        assert!(out.contains("done"));
    }

    #[test]
    fn filter_strips_endoftext_in_isolation() {
        // The longest token in LEAKED_TOKENS.
        let out = drive(&["a", "<|endoftext|>", "b padded out enough to flush"]);
        assert!(
            !out.contains("<|endoftext|>"),
            "endoftext not stripped: {out:?}"
        );
        assert!(out.contains("a"));
        assert!(out.contains("b"));
    }

    #[test]
    fn filter_flush_returns_remaining_after_strip() {
        let mut f = StreamingTokenFilter::new();
        // Push less than the hold window so everything stays in the carry.
        let _ = f.push("hi");
        let tail = f.flush();
        assert_eq!(tail, "hi");
    }

    #[test]
    fn filter_preserves_unicode() {
        let s = "héllo 世界 — padded so it flushes past hold window";
        assert_eq!(drive(&[s]), s);
    }

    #[test]
    fn filter_handles_consecutive_leaks() {
        let out = drive(&[
            "<|im_start|><|im_end|>",
            " plain text long enough to clear the carry buffer",
        ]);
        assert!(!out.contains("<|im_"), "double-leak not stripped: {out:?}");
        assert!(out.contains("plain text"));
    }
}
