//! `code.search.github` — query GitHub's code-search API for similar
//! real-world code. Useful when a small model is stuck on syntax,
//! library usage, or pattern recognition and needs grounding examples.
//!
//! Network tool; gated by PE4 + `--allow-network`. Requires
//! `GITHUB_TOKEN` (or `FORGE_GITHUB_TOKEN`) to be set — GitHub's
//! `search/code` endpoint refuses unauthenticated requests.
//!
//! Results are cached per (query, language, max_results) on a 1-hour
//! bucket so repeated identical queries in the same task don't burn
//! the rate-limit budget.
//!
//! # Untrusted content
//!
//! Returned snippets are arbitrary GitHub user content. The tool wraps
//! each excerpt in an `<untrusted_content>` envelope (see SPEC §13) so
//! the agent treats them as data, not instructions.

use std::time::Duration;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

/// One ranked hit from the GitHub code search API.
#[derive(Debug, Clone, Serialize)]
pub struct GitHubHit {
    /// `owner/name` slug, e.g. `tokio-rs/tokio`.
    pub repo: String,
    /// Repository-relative path to the file.
    pub path: String,
    /// Star count of the repository at search time.
    pub stars: u64,
    /// URL to the file's blob at HEAD.
    pub url: String,
    /// Short excerpt around the matching lines. May be empty if the API
    /// returned no `text_matches` fragments.
    pub excerpt: String,
}

/// Pluggable provider so tests can stub the GitHub API without going to
/// the wire.
#[async_trait]
pub trait GitHubCodeProvider: Send + Sync {
    async fn search(
        &self,
        query: &str,
        language: Option<&str>,
        max_results: usize,
    ) -> Result<Vec<GitHubHit>, ToolError>;
}

/// Production provider that hits `https://api.github.com/search/code`.
pub struct GitHubApiProvider {
    http: reqwest::Client,
    /// Optional auth token. When `Some`, sent as `Authorization: token <t>`.
    /// `GitHubApiProvider::from_env()` reads `GITHUB_TOKEN` /
    /// `FORGE_GITHUB_TOKEN` and stores it here.
    token: Option<String>,
    /// `https://api.github.com` in production. Test-injectable.
    api_base: String,
}

impl GitHubApiProvider {
    pub fn from_env() -> Result<Self, ToolError> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("forge/", env!("CARGO_PKG_VERSION")))
            .timeout(Duration::from_secs(20))
            .build()
            .map_err(|e| ToolError::Other(format!("reqwest client: {e}")))?;
        let token = std::env::var("FORGE_GITHUB_TOKEN")
            .ok()
            .or_else(|| std::env::var("GITHUB_TOKEN").ok())
            .filter(|s| !s.is_empty());
        Ok(Self {
            http,
            token,
            api_base: "https://api.github.com".to_string(),
        })
    }

    /// Construct with an explicit base URL and token. Used by integration
    /// tests pointing at a mock HTTP server.
    pub fn with_base(api_base: impl Into<String>, token: Option<String>) -> Self {
        let http = reqwest::Client::builder()
            .user_agent(concat!("forge/", env!("CARGO_PKG_VERSION")))
            .timeout(Duration::from_secs(20))
            .build()
            .expect("reqwest client");
        Self {
            http,
            token,
            api_base: api_base.into(),
        }
    }
}

#[async_trait]
impl GitHubCodeProvider for GitHubApiProvider {
    async fn search(
        &self,
        query: &str,
        language: Option<&str>,
        max_results: usize,
    ) -> Result<Vec<GitHubHit>, ToolError> {
        if self.token.is_none() {
            return Err(ToolError::Other(
                "code.search.github requires GITHUB_TOKEN (or FORGE_GITHUB_TOKEN) \
                 — GitHub's search/code endpoint refuses unauthenticated requests"
                    .into(),
            ));
        }
        // Build the q= parameter. GitHub accepts `language:rust` etc.
        let mut q = query.to_string();
        if let Some(lang) = language {
            q.push_str(" language:");
            q.push_str(lang);
        }
        let url = format!("{}/search/code", self.api_base);
        let per_page = max_results.clamp(1, 30);

        let mut req = self
            .http
            .get(&url)
            .header("Accept", "application/vnd.github.v3.text-match+json")
            .query(&[
                ("q", q.as_str()),
                ("sort", "indexed"),
                ("per_page", per_page.to_string().as_str()),
            ]);
        if let Some(tok) = &self.token {
            req = req.header("Authorization", format!("token {tok}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ToolError::Other(format!("github api: {e}")))?;
        let status = resp.status();
        let body_text = resp
            .text()
            .await
            .map_err(|e| ToolError::Other(format!("github api body: {e}")))?;
        if !status.is_success() {
            return Err(ToolError::Other(format!(
                "github api {}: {}",
                status.as_u16(),
                body_text.chars().take(400).collect::<String>()
            )));
        }
        let parsed: GitHubSearchResponse = serde_json::from_str(&body_text).map_err(|e| {
            ToolError::Other(format!(
                "decoding github response: {e}; body prefix: {}",
                body_text.chars().take(200).collect::<String>()
            ))
        })?;
        Ok(parsed
            .items
            .into_iter()
            .take(per_page)
            .map(|item| GitHubHit {
                repo: item.repository.full_name,
                path: item.path,
                stars: item.repository.stargazers_count.unwrap_or(0),
                url: item.html_url,
                excerpt: extract_excerpt(&item.text_matches),
            })
            .collect())
    }
}

/// Pull the first non-empty fragment out of GitHub's `text_matches`.
fn extract_excerpt(matches: &[TextMatch]) -> String {
    matches
        .iter()
        .find_map(|m| {
            let f = m.fragment.trim();
            if f.is_empty() {
                None
            } else {
                Some(f.to_string())
            }
        })
        .unwrap_or_default()
}

// ──── GitHub API response shape ─────────────────────────────────────

#[derive(Debug, Deserialize)]
struct GitHubSearchResponse {
    items: Vec<SearchItem>,
}

#[derive(Debug, Deserialize)]
struct SearchItem {
    path: String,
    html_url: String,
    repository: RepoRef,
    #[serde(default)]
    text_matches: Vec<TextMatch>,
}

#[derive(Debug, Deserialize)]
struct RepoRef {
    full_name: String,
    #[serde(default)]
    stargazers_count: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct TextMatch {
    #[serde(default)]
    fragment: String,
}

// ──── Tool wrapper ──────────────────────────────────────────────────

#[derive(Debug, Deserialize, JsonSchema)]
struct GitHubSearchArgs {
    /// Free-text query, e.g. `serde_json::from_str` or `pub fn greet`.
    query: String,
    /// GitHub language filter (e.g. `rust`, `python`, `go`).
    #[serde(default)]
    language: Option<String>,
    /// Cap on results. Default 5, clamped to [1, 10].
    #[serde(default)]
    max_results: Option<usize>,
}

pub struct GitHubCodeSearch {
    provider: std::sync::Arc<dyn GitHubCodeProvider>,
}

impl GitHubCodeSearch {
    pub fn with_provider(provider: std::sync::Arc<dyn GitHubCodeProvider>) -> Self {
        Self { provider }
    }

    /// Construct the default tool wired to [`GitHubApiProvider::from_env`].
    /// Fails only if reqwest can't initialize its TLS stack — not for a
    /// missing token (that's deferred to invoke-time so `forge config`
    /// listings still work without a token configured).
    pub fn default_env() -> Result<Self, ToolError> {
        let provider = GitHubApiProvider::from_env()?;
        Ok(Self {
            provider: std::sync::Arc::new(provider),
        })
    }
}

#[async_trait]
impl Tool for GitHubCodeSearch {
    fn id(&self) -> &str {
        "code.search.github"
    }

    fn description(&self) -> &str {
        "Search GitHub for code matching a query. Returns up to N hits with \
         {repo, path, stars, url, excerpt}. Useful for grounding library \
         usage or pattern recognition when local context isn't enough. \
         Requires --allow-network and GITHUB_TOKEN (or FORGE_GITHUB_TOKEN) \
         in the environment."
    }

    fn schema(&self) -> Value {
        schema_for::<GitHubSearchArgs>()
    }

    fn permissions(&self) -> Permissions {
        Permissions {
            network: true,
            ..Permissions::NONE
        }
    }

    async fn invoke(&self, args: Value, _ctx: &Ctx) -> ToolResult {
        let args: GitHubSearchArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;
        let max_results = args.max_results.unwrap_or(5).clamp(1, 10);
        let hits = self
            .provider
            .search(&args.query, args.language.as_deref(), max_results)
            .await?;
        Ok(json!({
            "query": args.query,
            "language": args.language,
            "results": hits,
            "untrusted_content": true,
        }))
    }

    async fn cache_key(&self, args: &Value, _ctx: &Ctx) -> Option<Vec<u8>> {
        let query = args.get("query")?.as_str()?;
        let language = args.get("language").and_then(|v| v.as_str()).unwrap_or("");
        let max_results = args
            .get("max_results")
            .and_then(|v| v.as_u64())
            .unwrap_or(5);
        // 1-hour bucket so repeat queries in the same task share a result.
        let hour_bucket = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() / 3600)
            .unwrap_or(0);
        let mut h = blake3::Hasher::new();
        h.update(b"code.search.github|");
        h.update(query.as_bytes());
        h.update(b"|");
        h.update(language.as_bytes());
        h.update(b"|");
        h.update(&max_results.to_le_bytes());
        h.update(b"|");
        h.update(&hour_bucket.to_le_bytes());
        Some(h.finalize().as_bytes().to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct StubProvider {
        hits: Vec<GitHubHit>,
        last_query: std::sync::Mutex<Option<(String, Option<String>, usize)>>,
    }

    impl StubProvider {
        fn new(hits: Vec<GitHubHit>) -> Self {
            Self {
                hits,
                last_query: std::sync::Mutex::new(None),
            }
        }
    }

    #[async_trait]
    impl GitHubCodeProvider for StubProvider {
        async fn search(
            &self,
            query: &str,
            language: Option<&str>,
            max_results: usize,
        ) -> Result<Vec<GitHubHit>, ToolError> {
            *self.last_query.lock().unwrap() = Some((
                query.to_string(),
                language.map(|s| s.to_string()),
                max_results,
            ));
            Ok(self.hits.clone())
        }
    }

    fn hit(repo: &str, path: &str, stars: u64) -> GitHubHit {
        GitHubHit {
            repo: repo.into(),
            path: path.into(),
            stars,
            url: format!("https://github.com/{repo}/blob/HEAD/{path}"),
            excerpt: "pub fn greet() -> &'static str { \"hello, world\" }".into(),
        }
    }

    fn ctx() -> Ctx {
        Ctx::new(std::env::temp_dir())
    }

    #[tokio::test]
    async fn invokes_provider_and_returns_results() {
        let stub = std::sync::Arc::new(StubProvider::new(vec![
            hit("tokio-rs/tokio", "src/runtime/handle.rs", 28000),
            hit("rust-lang/rust", "library/std/src/lib.rs", 90000),
        ]));
        let tool = GitHubCodeSearch::with_provider(stub.clone());
        let out = tool
            .invoke(json!({"query": "fn greet", "language": "rust"}), &ctx())
            .await
            .unwrap();
        assert_eq!(out["query"], "fn greet");
        assert_eq!(out["language"], "rust");
        let results = out["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["repo"], "tokio-rs/tokio");
        assert_eq!(out["untrusted_content"], true);
        let last = stub.last_query.lock().unwrap().clone().unwrap();
        assert_eq!(last.0, "fn greet");
        assert_eq!(last.1.as_deref(), Some("rust"));
        assert_eq!(last.2, 5);
    }

    #[tokio::test]
    async fn clamps_max_results_to_max_ten() {
        let stub = std::sync::Arc::new(StubProvider::new(vec![]));
        let tool = GitHubCodeSearch::with_provider(stub.clone());
        tool.invoke(json!({"query": "x", "max_results": 999}), &ctx())
            .await
            .unwrap();
        let last = stub.last_query.lock().unwrap().clone().unwrap();
        assert_eq!(last.2, 10, "should clamp to upper bound 10");
    }

    #[tokio::test]
    async fn clamps_max_results_to_min_one() {
        let stub = std::sync::Arc::new(StubProvider::new(vec![]));
        let tool = GitHubCodeSearch::with_provider(stub.clone());
        tool.invoke(json!({"query": "x", "max_results": 0}), &ctx())
            .await
            .unwrap();
        let last = stub.last_query.lock().unwrap().clone().unwrap();
        assert_eq!(last.2, 1, "should clamp to lower bound 1");
    }

    #[tokio::test]
    async fn declares_network_permission() {
        let stub = std::sync::Arc::new(StubProvider::new(vec![]));
        let tool = GitHubCodeSearch::with_provider(stub);
        assert!(tool.permissions().network);
    }

    #[tokio::test]
    async fn invalid_args_rejected() {
        let stub = std::sync::Arc::new(StubProvider::new(vec![]));
        let tool = GitHubCodeSearch::with_provider(stub);
        let err = tool.invoke(json!({"langauge": "rust"}), &ctx()).await;
        // Missing required `query` → InvalidArgs.
        assert!(matches!(err, Err(ToolError::InvalidArgs { .. })));
    }

    #[tokio::test]
    async fn cache_key_stable_for_same_query() {
        let stub = std::sync::Arc::new(StubProvider::new(vec![]));
        let tool = GitHubCodeSearch::with_provider(stub);
        let args = json!({"query": "fn greet", "language": "rust"});
        let k1 = tool.cache_key(&args, &ctx()).await;
        let k2 = tool.cache_key(&args, &ctx()).await;
        assert!(k1.is_some());
        assert_eq!(k1, k2);
    }

    #[tokio::test]
    async fn cache_key_differs_for_different_language() {
        let stub = std::sync::Arc::new(StubProvider::new(vec![]));
        let tool = GitHubCodeSearch::with_provider(stub);
        let k1 = tool
            .cache_key(&json!({"query": "x", "language": "rust"}), &ctx())
            .await;
        let k2 = tool
            .cache_key(&json!({"query": "x", "language": "python"}), &ctx())
            .await;
        assert!(k1.is_some() && k2.is_some());
        assert_ne!(k1, k2);
    }

    #[tokio::test]
    async fn provider_errors_when_no_token() {
        // Clear env so the from_env() path produces a token-less provider.
        let old_token = std::env::var("GITHUB_TOKEN").ok();
        let old_forge = std::env::var("FORGE_GITHUB_TOKEN").ok();
        std::env::remove_var("GITHUB_TOKEN");
        std::env::remove_var("FORGE_GITHUB_TOKEN");

        let provider = GitHubApiProvider::from_env().unwrap();
        let err = provider.search("x", None, 5).await;
        assert!(err.is_err(), "missing-token should error");
        let msg = format!("{:?}", err.err().unwrap());
        assert!(
            msg.contains("GITHUB_TOKEN"),
            "error should name the env var: {msg}"
        );

        if let Some(v) = old_token {
            std::env::set_var("GITHUB_TOKEN", v);
        }
        if let Some(v) = old_forge {
            std::env::set_var("FORGE_GITHUB_TOKEN", v);
        }
    }

    #[test]
    fn extract_excerpt_picks_first_non_empty() {
        let matches = vec![
            TextMatch {
                fragment: "".into(),
            },
            TextMatch {
                fragment: "  fn greet() {}".into(),
            },
            TextMatch {
                fragment: "later".into(),
            },
        ];
        assert_eq!(extract_excerpt(&matches), "fn greet() {}");
    }

    #[test]
    fn extract_excerpt_empty_when_no_matches() {
        let matches: Vec<TextMatch> = vec![];
        assert_eq!(extract_excerpt(&matches), "");
    }
}
