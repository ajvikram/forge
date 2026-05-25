//! TUI renderer using ratatui + crossterm. Shows a two-panel layout:
//! top panel for streaming assistant output, bottom panel for tool call
//! status. A status bar at the bottom shows mode, iteration, and budget.

use std::io::{self, Stdout};
use std::sync::Mutex;

use crossterm::{
    event::{DisableMouseCapture, EnableMouseCapture},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
    Frame, Terminal,
};
use serde_json::Value;

use forge_core::{Renderer, StreamingTokenFilter};

struct TuiState {
    mode: String,
    assistant_text: String,
    tool_log: Vec<ToolEntry>,
    status: String,
    error: Option<String>,
}

struct ToolEntry {
    name: String,
    ok: Option<bool>,
    duration_ms: Option<u64>,
    summary: String,
}

pub struct TuiRenderer {
    state: Mutex<TuiState>,
    terminal: Mutex<Terminal<CrosstermBackend<Stdout>>>,
    filter: Mutex<StreamingTokenFilter>,
}

impl TuiRenderer {
    pub fn new() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self {
            state: Mutex::new(TuiState {
                mode: String::new(),
                assistant_text: String::new(),
                tool_log: Vec::new(),
                status: "starting…".into(),
                error: None,
            }),
            terminal: Mutex::new(terminal),
            filter: Mutex::new(StreamingTokenFilter::new()),
        })
    }

    fn redraw(&self) {
        let state = self.state.lock().unwrap();
        let mut term = self.terminal.lock().unwrap();
        let _ = term.draw(|f| draw_ui(f, &state));
    }

    /// Drain the streaming token filter into the assistant_text panel so
    /// any held-back bytes don't disappear when the assistant message
    /// ends or a non-token event fires.
    fn flush_carry_into_state(&self) {
        let tail = self.filter.lock().unwrap().flush();
        if !tail.is_empty() {
            let mut state = self.state.lock().unwrap();
            state.assistant_text.push_str(&tail);
        }
    }
}

impl Drop for TuiRenderer {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let mut term = self.terminal.lock().unwrap();
        let _ = execute!(
            term.backend_mut(),
            LeaveAlternateScreen,
            DisableMouseCapture
        );
        let _ = term.show_cursor();
    }
}

impl Renderer for TuiRenderer {
    fn on_mode_enter(&self, mode: &str) {
        self.flush_carry_into_state();
        let mut state = self.state.lock().unwrap();
        state.mode = mode.to_string();
        state.assistant_text.clear();
        state.status = format!("mode: {mode}");
        drop(state);
        self.redraw();
    }

    fn on_assistant_token(&self, s: &str) {
        let flush = self.filter.lock().unwrap().push(s);
        if flush.is_empty() {
            return;
        }
        let mut state = self.state.lock().unwrap();
        state.assistant_text.push_str(&flush);
        // Keep last 2000 chars to avoid unbounded growth. Walk back to a
        // char boundary so we don't slice a UTF-8 codepoint mid-byte.
        if state.assistant_text.len() > 2000 {
            let mut start = state.assistant_text.len() - 1500;
            while start > 0 && !state.assistant_text.is_char_boundary(start) {
                start -= 1;
            }
            state.assistant_text = state.assistant_text[start..].to_string();
        }
        drop(state);
        self.redraw();
    }

    fn on_assistant_complete(&self) {
        self.flush_carry_into_state();
        self.redraw();
    }

    fn on_tool_call(&self, name: &str, args: &Value) {
        self.flush_carry_into_state();
        let summary = summarize_args(args);
        let mut state = self.state.lock().unwrap();
        state.tool_log.push(ToolEntry {
            name: name.to_string(),
            ok: None,
            duration_ms: None,
            summary,
        });
        // Keep last 50 entries.
        if state.tool_log.len() > 50 {
            let excess = state.tool_log.len() - 50;
            state.tool_log.drain(..excess);
        }
        drop(state);
        self.redraw();
    }

    fn on_tool_result(&self, name: &str, ok: bool, duration_ms: u64) {
        let mut state = self.state.lock().unwrap();
        if let Some(entry) = state
            .tool_log
            .iter_mut()
            .rev()
            .find(|e| e.name == name && e.ok.is_none())
        {
            entry.ok = Some(ok);
            entry.duration_ms = Some(duration_ms);
        }
        drop(state);
        self.redraw();
    }

    fn on_done(&self, reason: &str) {
        self.flush_carry_into_state();
        let mut state = self.state.lock().unwrap();
        state.status = format!("done: {reason}");
        drop(state);
        self.redraw();
    }

    fn on_error(&self, msg: &str) {
        let mut state = self.state.lock().unwrap();
        state.error = Some(msg.to_string());
        state.status = "error".into();
        drop(state);
        self.redraw();
    }
}

fn draw_ui(f: &mut Frame, state: &TuiState) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage(60),
            Constraint::Percentage(37),
            Constraint::Length(1),
        ])
        .split(f.area());

    // Top: assistant output
    let title = if state.mode.is_empty() {
        " Assistant ".to_string()
    } else {
        format!(" Assistant [{}] ", state.mode)
    };
    let text = if let Some(ref err) = state.error {
        format!("{}\n\n--- ERROR ---\n{}", state.assistant_text, err)
    } else {
        state.assistant_text.clone()
    };
    let para = Paragraph::new(text)
        .block(Block::default().borders(Borders::ALL).title(title))
        .wrap(Wrap { trim: false })
        .scroll((
            // Auto-scroll to bottom.
            {
                let lines = state.assistant_text.matches('\n').count() as u16;
                let area_h = chunks[0].height.saturating_sub(2);
                lines.saturating_sub(area_h)
            },
            0,
        ));
    f.render_widget(para, chunks[0]);

    // Middle: tool log
    let tool_lines: Vec<Line> = state
        .tool_log
        .iter()
        .rev()
        .take(chunks[1].height as usize)
        .map(|e| {
            let (glyph, style) = match e.ok {
                Some(true) => ("✓", Style::default().fg(Color::Green)),
                Some(false) => ("✗", Style::default().fg(Color::Red)),
                None => ("⋯", Style::default().fg(Color::Yellow)),
            };
            let dur = e.duration_ms.map(|d| format!(" {d}ms")).unwrap_or_default();
            Line::from(vec![
                Span::styled(format!(" {glyph} "), style),
                Span::styled(
                    format!("{}{dur}", e.name),
                    Style::default().add_modifier(Modifier::BOLD),
                ),
                Span::raw(format!("  {}", e.summary)),
            ])
        })
        .collect();
    let tool_para =
        Paragraph::new(tool_lines).block(Block::default().borders(Borders::ALL).title(" Tools "));
    f.render_widget(tool_para, chunks[1]);

    // Bottom: status bar
    let status = Line::from(vec![
        Span::styled(
            " forge ",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!("│ {} ", state.status)),
    ]);
    let status_bar = Paragraph::new(status).style(Style::default().bg(Color::DarkGray));
    f.render_widget(status_bar, chunks[2]);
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
    if s.len() > 50 {
        format!("{}…", &s[..50])
    } else {
        s
    }
}
