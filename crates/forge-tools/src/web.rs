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

    async fn cache_key(&self, args: &Value, _ctx: &Ctx) -> Option<Vec<u8>> {
        let query = args.get("query")?.as_str()?;
        let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(5);
        // 1-hour time bucket: searches for the same query within the same
        // hour return the cached result. Saves network + latency.
        let hour_bucket = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() / 3600)
            .unwrap_or(0);
        let mut h = blake3::Hasher::new();
        h.update(b"web.search|");
        h.update(self.provider.name().as_bytes());
        h.update(b"|");
        h.update(query.as_bytes());
        h.update(b"|");
        h.update(&limit.to_le_bytes());
        h.update(b"|");
        h.update(&hour_bucket.to_le_bytes());
        Some(h.finalize().as_bytes().to_vec())
    }
}

// ---------- web.fetch ----------

#[derive(Debug, Deserialize, JsonSchema)]
struct FetchArgs {
    /// URL to GET. Must be http(s).
    url: String,
    /// Cap on returned body bytes (default 65536, max 1048576).
    #[serde(default)]
    max_bytes: Option<usize>,
    /// If true, strip HTML tags + whitespace down to plain text.
    /// Default true — the agent rarely wants the raw markup.
    #[serde(default = "default_as_text")]
    as_text: bool,
}

fn default_as_text() -> bool {
    true
}

/// Plug-in HTTP fetcher trait so tests can stub the network without
/// reaching the wire. Production uses [`ReqwestFetcher`].
#[async_trait]
pub trait Fetcher: Send + Sync {
    async fn get(&self, url: &str) -> Result<FetchOutcome, ToolError>;
}

#[derive(Debug, Clone)]
pub struct FetchOutcome {
    pub status: u16,
    pub content_type: Option<String>,
    pub body: Vec<u8>,
}

pub struct ReqwestFetcher {
    client: reqwest::Client,
}

impl Default for ReqwestFetcher {
    fn default() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(20))
                .user_agent("forge-agent/0.1.0 (+local; respect robots)")
                .build()
                .expect("reqwest builder"),
        }
    }
}

#[async_trait]
impl Fetcher for ReqwestFetcher {
    async fn get(&self, url: &str) -> Result<FetchOutcome, ToolError> {
        // Cheap prefix check — reqwest itself rejects malformed URLs.
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err(ToolError::InvalidArgs {
                tool: "web.fetch".into(),
                detail: format!("only http(s) URLs are allowed; got '{url}'"),
            });
        }
        let resp = self
            .client
            .get(url)
            .send()
            .await
            .map_err(|e| ToolError::Other(format!("fetch failed: {e}")))?;
        let status = resp.status().as_u16();
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());
        let body = resp
            .bytes()
            .await
            .map_err(|e| ToolError::Other(format!("read body: {e}")))?
            .to_vec();
        Ok(FetchOutcome {
            status,
            content_type,
            body,
        })
    }
}

pub struct WebFetch {
    fetcher: std::sync::Arc<dyn Fetcher>,
}

impl Default for WebFetch {
    fn default() -> Self {
        Self {
            fetcher: std::sync::Arc::new(ReqwestFetcher::default()),
        }
    }
}

impl WebFetch {
    pub fn with_fetcher(fetcher: std::sync::Arc<dyn Fetcher>) -> Self {
        Self { fetcher }
    }
}

#[async_trait]
impl Tool for WebFetch {
    fn id(&self) -> &str {
        "web.fetch"
    }
    fn description(&self) -> &str {
        "HTTP GET a URL and return its body (HTML stripped to text by default). \
         Requires --allow-network. Body is capped to max_bytes."
    }
    fn schema(&self) -> Value {
        schema_for::<FetchArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions {
            network: true,
            ..Permissions::NONE
        }
    }

    async fn invoke(&self, args: Value, _ctx: &Ctx) -> ToolResult {
        let args: FetchArgs = serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: e.to_string(),
        })?;
        let max = args.max_bytes.unwrap_or(64 * 1024).clamp(1, 1024 * 1024);
        let outcome = self.fetcher.get(&args.url).await?;

        let (body_str, truncated) = if args.as_text && is_html(outcome.content_type.as_deref()) {
            let text = strip_html(&String::from_utf8_lossy(&outcome.body));
            truncate_str(&text, max)
        } else {
            // Try to render as UTF-8; if not, hex-summarize first N bytes.
            match std::str::from_utf8(&outcome.body) {
                Ok(s) => truncate_str(s, max),
                Err(_) => (
                    format!("<binary, {} bytes>", outcome.body.len()),
                    outcome.body.len() > max,
                ),
            }
        };

        Ok(json!({
            "url": args.url,
            "status": outcome.status,
            "content_type": outcome.content_type,
            "body": body_str,
            "truncated": truncated,
        }))
    }

    async fn cache_key(&self, args: &Value, _ctx: &Ctx) -> Option<Vec<u8>> {
        let url = args.get("url")?.as_str()?;
        let max_bytes = args
            .get("max_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(65536);
        let as_text = args
            .get("as_text")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        // 4-hour time bucket: web pages change slowly compared to search
        // results. Same URL within 4 hours returns cached content.
        let bucket = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() / (4 * 3600))
            .unwrap_or(0);
        let mut h = blake3::Hasher::new();
        h.update(b"web.fetch|");
        h.update(url.as_bytes());
        h.update(b"|");
        h.update(&max_bytes.to_le_bytes());
        h.update(b"|");
        h.update(&[as_text as u8]);
        h.update(b"|");
        h.update(&bucket.to_le_bytes());
        Some(h.finalize().as_bytes().to_vec())
    }
}

fn is_html(content_type: Option<&str>) -> bool {
    content_type
        .map(|c| c.to_ascii_lowercase().contains("html"))
        .unwrap_or(false)
}

fn truncate_str(s: &str, limit: usize) -> (String, bool) {
    if s.len() <= limit {
        return (s.to_string(), false);
    }
    let mut end = limit;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s[..end].to_string(), true)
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

    // ---------- web.fetch tests ----------

    struct StubFetcher {
        status: u16,
        content_type: Option<String>,
        body: Vec<u8>,
    }

    #[async_trait]
    impl Fetcher for StubFetcher {
        async fn get(&self, _url: &str) -> Result<FetchOutcome, ToolError> {
            Ok(FetchOutcome {
                status: self.status,
                content_type: self.content_type.clone(),
                body: self.body.clone(),
            })
        }
    }

    fn ctx() -> Ctx {
        Ctx::new(std::env::temp_dir())
    }

    #[tokio::test]
    async fn web_fetch_returns_body_for_text_response() {
        let t = WebFetch::with_fetcher(std::sync::Arc::new(StubFetcher {
            status: 200,
            content_type: Some("text/plain; charset=utf-8".into()),
            body: b"hello, world".to_vec(),
        }));
        let out = t.invoke(json!({"url": "http://x/"}), &ctx()).await.unwrap();
        assert_eq!(out["status"], 200);
        assert_eq!(out["body"], "hello, world");
        assert_eq!(out["truncated"], false);
    }

    #[tokio::test]
    async fn web_fetch_strips_html_when_as_text_is_default() {
        let t = WebFetch::with_fetcher(std::sync::Arc::new(StubFetcher {
            status: 200,
            content_type: Some("text/html".into()),
            body: b"<html><body><h1>Hi</h1><p>There</p></body></html>".to_vec(),
        }));
        let out = t.invoke(json!({"url": "http://x/"}), &ctx()).await.unwrap();
        let body = out["body"].as_str().unwrap();
        assert!(!body.contains("<"));
        assert!(body.contains("Hi"));
        assert!(body.contains("There"));
    }

    #[tokio::test]
    async fn web_fetch_truncates_oversized_body() {
        let big = "a".repeat(200_000);
        let t = WebFetch::with_fetcher(std::sync::Arc::new(StubFetcher {
            status: 200,
            content_type: Some("text/plain".into()),
            body: big.into_bytes(),
        }));
        let out = t
            .invoke(json!({"url": "http://x/", "max_bytes": 1024}), &ctx())
            .await
            .unwrap();
        assert_eq!(out["body"].as_str().unwrap().len(), 1024);
        assert_eq!(out["truncated"], true);
    }

    #[tokio::test]
    async fn web_fetch_rejects_non_http_url() {
        let t = WebFetch::default();
        let err = t
            .invoke(json!({"url": "file:///etc/passwd"}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn web_fetch_declares_network_permission() {
        let t = WebFetch::default();
        assert!(t.permissions().network);
    }

    #[tokio::test]
    async fn web_search_cache_key_stable_for_same_query() {
        let t = WebSearch::default();
        let ctx = ctx();
        let args = json!({"query": "rust borrow checker"});
        let k1 = t.cache_key(&args, &ctx).await;
        let k2 = t.cache_key(&args, &ctx).await;
        assert!(k1.is_some());
        assert_eq!(k1, k2);
    }

    #[tokio::test]
    async fn web_search_cache_key_differs_for_different_queries() {
        let t = WebSearch::default();
        let ctx = ctx();
        let k1 = t.cache_key(&json!({"query": "rust"}), &ctx).await;
        let k2 = t.cache_key(&json!({"query": "python"}), &ctx).await;
        assert_ne!(k1, k2);
    }

    #[tokio::test]
    async fn web_fetch_cache_key_stable_for_same_url() {
        let t = WebFetch::default();
        let ctx = ctx();
        let args = json!({"url": "https://doc.rust-lang.org/"});
        let k1 = t.cache_key(&args, &ctx).await;
        let k2 = t.cache_key(&args, &ctx).await;
        assert!(k1.is_some());
        assert_eq!(k1, k2);
    }

    #[tokio::test]
    async fn web_fetch_cache_key_differs_for_different_urls() {
        let t = WebFetch::default();
        let ctx = ctx();
        let k1 = t.cache_key(&json!({"url": "https://a.com"}), &ctx).await;
        let k2 = t.cache_key(&json!({"url": "https://b.com"}), &ctx).await;
        assert_ne!(k1, k2);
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
