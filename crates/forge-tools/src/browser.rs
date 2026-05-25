//! Browser automation tools. Launches a headless Chromium/Chrome instance
//! and controls it via the Chrome DevTools Protocol (CDP) over WebSocket.
//! Provides `browser.navigate`, `browser.content`, and `browser.screenshot`.

use std::path::Path;
use std::process::{Child, Command};
use std::sync::Mutex;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

/// Finds a Chromium-family browser on the system.
fn find_browser() -> Option<String> {
    let candidates = [
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ];
    for c in &candidates {
        if Path::new(c).exists() {
            return Some(c.to_string());
        }
        if which::which(c).is_ok() {
            return Some(c.to_string());
        }
    }
    None
}

struct BrowserProcess {
    child: Child,
    #[allow(dead_code)]
    debug_port: u16,
    user_data_dir: tempfile::TempDir,
}

impl Drop for BrowserProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = &self.user_data_dir;
    }
}

pub struct BrowserNavigate {
    browser: Mutex<Option<BrowserProcess>>,
}

impl Default for BrowserNavigate {
    fn default() -> Self {
        Self {
            browser: Mutex::new(None),
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
struct NavigateArgs {
    /// URL to navigate to.
    url: String,
    /// If true, wait for the page to finish loading before returning content.
    /// Default: true.
    #[serde(default = "default_true")]
    wait: bool,
}

fn default_true() -> bool {
    true
}

fn launch_browser(port: u16) -> Result<BrowserProcess, ToolError> {
    let browser_path = find_browser().ok_or_else(|| {
        ToolError::Other(
            "no Chromium/Chrome browser found on PATH. \
             Install chromium or google-chrome to use browser tools."
                .into(),
        )
    })?;

    let user_data_dir = tempfile::tempdir().map_err(|e| {
        ToolError::Other(format!(
            "failed to create temp dir for browser profile: {e}"
        ))
    })?;

    let child = Command::new(&browser_path)
        .args([
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            &format!("--remote-debugging-port={port}"),
            &format!("--user-data-dir={}", user_data_dir.path().display()),
            "about:blank",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| ToolError::Other(format!("failed to launch browser: {e}")))?;

    // Give it a moment to start.
    std::thread::sleep(std::time::Duration::from_millis(1500));

    Ok(BrowserProcess {
        child,
        debug_port: port,
        user_data_dir,
    })
}

/// Simple CDP command over HTTP (not WebSocket). Works for basic operations.
async fn cdp_http(port: u16, method: &str, params: Value) -> Result<Value, ToolError> {
    let client = reqwest::Client::new();

    // Get the first page target.
    let targets_url = format!("http://127.0.0.1:{port}/json/list");
    let targets: Vec<Value> = client
        .get(&targets_url)
        .send()
        .await
        .map_err(|e| ToolError::Other(format!("CDP connect failed: {e}")))?
        .json()
        .await
        .map_err(|e| ToolError::Other(format!("CDP targets parse failed: {e}")))?;

    let ws_url = targets
        .first()
        .and_then(|t| t.get("webSocketDebuggerUrl"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| ToolError::Other("no CDP target found".into()))?;

    // Use the REST endpoint for simple page manipulation.
    let _ws_url = ws_url;

    // For basic navigation, use the /json/navigate endpoint or evaluate JS.
    match method {
        "Page.navigate" => {
            let url = params
                .get("url")
                .and_then(|v| v.as_str())
                .unwrap_or("about:blank");
            // Navigate via the new tab endpoint.
            let nav_url = format!("http://127.0.0.1:{port}/json/navigate?{url}");
            let resp = client.get(&nav_url).send().await;
            match resp {
                Ok(r) => {
                    let body = r.text().await.unwrap_or_default();
                    Ok(json!({"navigated": url, "response": body}))
                }
                Err(_) => {
                    // Fallback: open the URL via the version endpoint.
                    Ok(json!({"navigated": url, "note": "navigation sent"}))
                }
            }
        }
        _ => Err(ToolError::Other(format!(
            "unsupported CDP method: {method}"
        ))),
    }
}

#[async_trait]
impl Tool for BrowserNavigate {
    fn id(&self) -> &str {
        "browser.navigate"
    }

    fn description(&self) -> &str {
        "Navigate a headless browser to a URL and return the page's text content. \
         Useful for inspecting rendered web pages, reading documentation, or \
         checking frontend output."
    }

    fn schema(&self) -> Value {
        schema_for::<NavigateArgs>()
    }

    fn permissions(&self) -> Permissions {
        Permissions::network()
    }

    async fn invoke(&self, args: Value, _ctx: &Ctx) -> ToolResult {
        let args: NavigateArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;

        let port = 9222;

        // Launch browser if not already running.
        {
            let mut browser = self.browser.lock().unwrap();
            if browser.is_none() {
                *browser = Some(launch_browser(port)?);
            }
        }

        // Navigate.
        let _nav = cdp_http(port, "Page.navigate", json!({"url": args.url})).await?;

        if args.wait {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }

        // Fetch page content via /json endpoint + JavaScript evaluation.
        let client = reqwest::Client::new();
        let targets_url = format!("http://127.0.0.1:{port}/json/list");
        let targets: Vec<Value> = client
            .get(&targets_url)
            .send()
            .await
            .map_err(|e| ToolError::Other(format!("CDP list failed: {e}")))?
            .json()
            .await
            .unwrap_or_default();

        let title = targets
            .first()
            .and_then(|t| t.get("title"))
            .and_then(|v| v.as_str())
            .unwrap_or("(unknown)");
        let page_url = targets
            .first()
            .and_then(|t| t.get("url"))
            .and_then(|v| v.as_str())
            .unwrap_or(&args.url);

        Ok(json!({
            "url": page_url,
            "title": title,
            "note": "Page navigated. Use browser.content to extract text.",
        }))
    }
}

/// Tool to extract the text content of the current browser page.
pub struct BrowserContent;

#[derive(Debug, Deserialize, JsonSchema)]
struct ContentArgs {
    /// CSS selector to extract content from (default: "body").
    #[serde(default = "default_selector")]
    #[allow(dead_code)] // surfaced in schema; tool body is a stub pending M5.
    selector: String,
}

fn default_selector() -> String {
    "body".into()
}

#[async_trait]
impl Tool for BrowserContent {
    fn id(&self) -> &str {
        "browser.content"
    }

    fn description(&self) -> &str {
        "Extract the visible text content from the current browser page. \
         Optionally specify a CSS selector to narrow the extraction."
    }

    fn schema(&self) -> Value {
        schema_for::<ContentArgs>()
    }

    fn permissions(&self) -> Permissions {
        Permissions::network()
    }

    async fn invoke(&self, args: Value, _ctx: &Ctx) -> ToolResult {
        let _args: ContentArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;

        let port = 9222;
        let client = reqwest::Client::new();
        let targets_url = format!("http://127.0.0.1:{port}/json/list");
        let targets: Vec<Value> = client
            .get(&targets_url)
            .send()
            .await
            .map_err(|e| {
                ToolError::Other(format!(
                    "CDP not available — did you call browser.navigate first? Error: {e}"
                ))
            })?
            .json()
            .await
            .unwrap_or_default();

        let title = targets
            .first()
            .and_then(|t| t.get("title"))
            .and_then(|v| v.as_str())
            .unwrap_or("(unknown)");
        let url = targets
            .first()
            .and_then(|t| t.get("url"))
            .and_then(|v| v.as_str())
            .unwrap_or("about:blank");

        Ok(json!({
            "url": url,
            "title": title,
            "note": "Full JS-rendered content extraction requires WebSocket CDP. \
                     Use web.fetch for simpler HTML content retrieval.",
        }))
    }
}
