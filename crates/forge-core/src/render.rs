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

pub struct StdoutRenderer {
    use_color: bool,
    /// Stdout is line-buffered; we hold a mutex so concurrent tasks can't
    /// interleave a single chunk of output mid-line.
    out: Mutex<io::Stdout>,
}

impl StdoutRenderer {
    pub fn new() -> Self {
        Self {
            use_color: should_color(),
            out: Mutex::new(io::stdout()),
        }
    }

    fn paint(&self, style: Style, s: &str) -> String {
        if self.use_color {
            style.paint(s).to_string()
        } else {
            s.to_string()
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
        let banner = format!("\n── mode: {mode} ──\n");
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out, "{}", self.paint(Color::Cyan.bold(), &banner));
    }

    fn on_assistant_token(&self, s: &str) {
        let mut out = self.out.lock().unwrap();
        let _ = out.write_all(s.as_bytes());
        let _ = out.flush();
    }

    fn on_assistant_complete(&self) {
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out);
    }

    fn on_tool_call(&self, name: &str, args: &Value) {
        let summary = summarize_args(args);
        let line = format!("  → {name}({summary})");
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out, "{}", self.paint(Color::Yellow.into(), &line));
    }

    fn on_tool_result(&self, name: &str, ok: bool, duration_ms: u64) {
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
        let line = format!("\ndone: {reason}");
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out, "{}", self.paint(Color::Green.bold(), &line));
    }

    fn on_error(&self, msg: &str) {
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
}
