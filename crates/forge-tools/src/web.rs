//! `web.search` — the first network-touching tool. Off by default; the CLI
//! opts in via `--allow-network`, and PE4 (`NetworkBoundaryPolicy`) blocks
//! every invocation when the flag is absent.
//!
//! M2 ships a single provider: DuckDuckGo's HTML endpoint, scraped at
//! parse time. No API keys, no provider lock-in. The [`SearchProvider`]
//! trait lets us swap to SearXNG or a paid backend in M3.

use std::time::Duration;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

#[derive(Debug, Deserialize, JsonSchema)]
struct SearchArgs {
    /// Free-text query.
    query: String,
    /// Cap on returned results (default 5, max 25).
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[async_trait]
pub trait SearchProvider: Send + Sync {
    fn name(&self) -> &str;
    async fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>, ToolError>;
}

/// DuckDuckGo HTML-endpoint scraper. Hits `https://html.duckduckgo.com/html/`
/// with the query as a form param and pulls `<a class="result__a">` links +
/// `<a class="result__snippet">` snippets out of the body with a small
/// hand-rolled parser. Cheap enough for M2; replace with SearXNG when an
/// instance is available.
pub struct DuckDuckGoHtml {
    client: reqwest::Client,
}

impl Default for DuckDuckGoHtml {
    fn default() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(15))
                .user_agent("forge-agent/0.0.1 (+local; respect robots)")
                .build()
                .expect("reqwest builder"),
        }
    }
}

#[async_trait]
impl SearchProvider for DuckDuckGoHtml {
    fn name(&self) -> &str {
        "duckduckgo-html"
    }

    async fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>, ToolError> {
        let body = [("q", query)];
        let resp = self
            .client
            .post("https://html.duckduckgo.com/html/")
            .form(&body)
            .send()
            .await
            .map_err(|e| ToolError::Other(format!("ddg request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(ToolError::Other(format!(
                "ddg returned status {}",
                resp.status()
            )));
        }
        let text = resp
            .text()
            .await
            .map_err(|e| ToolError::Other(format!("ddg body: {e}")))?;
        Ok(parse_ddg_html(&text, limit))
    }
}

/// Hand-rolled extractor: scan for `class="result__a"` anchors (with their
/// href + visible text) and the following `result__snippet`. Tolerates
/// minor HTML variation; if DuckDuckGo changes class names the test for it
/// will fail loudly.
pub fn parse_ddg_html(html: &str, limit: usize) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let mut cursor = 0;
    while out.len() < limit {
        // Find next result anchor.
        let Some(a_start) = html[cursor..].find("class=\"result__a\"") else {
            break;
        };
        let a_pos = cursor + a_start;
        // Walk back to the enclosing <a ...>
        let Some(tag_start) = html[..a_pos].rfind("<a ") else {
            break;
        };
        // Extract href
        let href = extract_attr(&html[tag_start..], "href").unwrap_or_default();
        // Extract anchor text between > and </a>
        let Some(gt) = html[tag_start..].find('>') else {
            cursor = a_pos + 1;
            continue;
        };
        let inner_start = tag_start + gt + 1;
        let Some(close) = html[inner_start..].find("</a>") else {
            cursor = a_pos + 1;
            continue;
        };
        let title = strip_html(&html[inner_start..inner_start + close]);
        cursor = inner_start + close + 4;

        // Look for a following result__snippet.
        let snippet = match html[cursor..].find("class=\"result__snippet\"") {
            Some(s_off) => {
                let s_abs = cursor + s_off;
                let snippet_start = html[s_abs..]
                    .find('>')
                    .map(|p| s_abs + p + 1)
                    .unwrap_or(cursor);
                let snippet_end = html[snippet_start..]
                    .find("</a>")
                    .map(|p| snippet_start + p)
                    .unwrap_or(snippet_start);
                strip_html(&html[snippet_start..snippet_end])
            }
            None => String::new(),
        };

        if !href.is_empty() && !title.is_empty() {
            out.push(SearchResult {
                title,
                url: href,
                snippet,
            });
        }
    }
    out
}

fn extract_attr(tag_open_html: &str, attr: &str) -> Option<String> {
    let key = format!("{attr}=\"");
    let start = tag_open_html.find(&key)? + key.len();
    let end = tag_open_html[start..].find('"')? + start;
    Some(tag_open_html[start..end].to_string())
}

fn strip_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub struct WebSearch {
    provider: std::sync::Arc<dyn SearchProvider>,
}

impl Default for WebSearch {
    fn default() -> Self {
        Self {
            provider: std::sync::Arc::new(DuckDuckGoHtml::default()),
        }
    }
}

impl WebSearch {
    pub fn with_provider(provider: std::sync::Arc<dyn SearchProvider>) -> Self {
        Self { provider }
    }
}

#[async_trait]
impl Tool for WebSearch {
    fn id(&self) -> &str {
        "web.search"
    }
    fn description(&self) -> &str {
        "Run a web search. Returns up to N {title, url, snippet} results. \
         Requires --allow-network (off by default)."
    }
    fn schema(&self) -> Value {
        schema_for::<SearchArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions {
            network: true,
            ..Permissions::NONE
        }
    }

    async fn invoke(&self, args: Value, _ctx: &Ctx) -> ToolResult {
        let args: SearchArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let limit = args.limit.unwrap_or(5).clamp(1, 25);
        let results = self.provider.search(&args.query, limit).await?;
        Ok(json!({
            "provider": self.provider.name(),
            "query": args.query,
            "results": results,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DDG_FIXTURE: &str = r#"<html><body>
<div class="result">
  <h2><a class="result__a" href="https://example.com/one">First Result Title</a></h2>
  <a class="result__snippet" href="x">First result snippet body here.</a>
</div>
<div class="result">
  <h2><a class="result__a" href="https://example.com/two">Second Title</a></h2>
  <a class="result__snippet" href="x">Second snippet.</a>
</div>
</body></html>"#;

    #[test]
    fn parses_ddg_html_into_results() {
        let r = parse_ddg_html(DDG_FIXTURE, 5);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].url, "https://example.com/one");
        assert_eq!(r[0].title, "First Result Title");
        assert!(r[0].snippet.contains("First result snippet"));
        assert_eq!(r[1].url, "https://example.com/two");
    }

    #[test]
    fn honors_limit() {
        let r = parse_ddg_html(DDG_FIXTURE, 1);
        assert_eq!(r.len(), 1);
    }

    #[test]
    fn strip_html_drops_tags_and_collapses_whitespace() {
        let s = strip_html("Hello <b>brave\nnew</b>   <em>world</em>");
        assert_eq!(s, "Hello brave new world");
    }

    #[test]
    fn web_search_declares_network_permission() {
        let t = WebSearch::default();
        assert!(t.permissions().network);
        assert!(!t.permissions().fs_write);
    }

    /// A `SearchProvider` that returns canned results — used to test the
    /// `WebSearch` tool without hitting the network.
    struct Canned(Vec<SearchResult>);

    #[async_trait]
    impl SearchProvider for Canned {
        fn name(&self) -> &str {
            "canned"
        }
        async fn search(&self, _q: &str, _limit: usize) -> Result<Vec<SearchResult>, ToolError> {
            Ok(self.0.clone())
        }
    }

    #[tokio::test]
    async fn web_search_invokes_provider_and_returns_results() {
        let p = std::sync::Arc::new(Canned(vec![SearchResult {
            title: "T".into(),
            url: "https://x".into(),
            snippet: "snip".into(),
        }]));
        let t = WebSearch::with_provider(p);
        let dir = tempfile::tempdir().unwrap();
        let ctx = Ctx::new(dir.path().to_path_buf());
        let out = t
            .invoke(json!({"query": "rust ownership"}), &ctx)
            .await
            .unwrap();
        assert_eq!(out["provider"], "canned");
        assert_eq!(out["results"].as_array().unwrap().len(), 1);
        assert_eq!(out["results"][0]["url"], "https://x");
    }
}
