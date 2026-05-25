//! `code.search` — semantic code search over the repo. Walks source files,
//! chunks them by function/class boundaries (via tree-sitter outline) or
//! fixed-line windows, embeds the query, and returns the top-k most similar
//! chunks. Embedding is done on-the-fly for the query; file chunks are
//! embedded and cached in memory per session.

use std::path::Path;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

/// Injected embedder handle. The CLI passes in an `Arc<dyn Embedder>` at
/// construction time; if None, the tool is not registered.
pub struct CodeSearch {
    embedder: std::sync::Arc<dyn forge_llm::Embedder>,
    /// Cached index: path -> Vec<(chunk_text, embedding)>.
    index: tokio::sync::RwLock<Index>,
}

struct Index {
    entries: Vec<IndexEntry>,
    indexed_at: Option<std::time::Instant>,
}

struct IndexEntry {
    path: String,
    start_line: usize,
    end_line: usize,
    text: String,
    embedding: Vec<f32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct SearchArgs {
    /// Natural-language query describing what you're looking for.
    query: String,
    /// Maximum number of results to return (default 5).
    #[serde(default = "default_k")]
    k: usize,
}

fn default_k() -> usize {
    5
}

impl CodeSearch {
    pub fn new(embedder: std::sync::Arc<dyn forge_llm::Embedder>) -> Self {
        Self {
            embedder,
            index: tokio::sync::RwLock::new(Index {
                entries: Vec::new(),
                indexed_at: None,
            }),
        }
    }

    async fn ensure_indexed(&self, repo_root: &Path) -> Result<(), ToolError> {
        {
            let idx = self.index.read().await;
            if let Some(ts) = idx.indexed_at {
                if ts.elapsed() < std::time::Duration::from_secs(300) {
                    return Ok(());
                }
            }
        }

        let mut entries = Vec::new();
        let mut walker = ignore::WalkBuilder::new(repo_root);
        walker.hidden(true).git_ignore(true).max_depth(Some(10));

        let extensions = [
            "rs", "py", "js", "ts", "tsx", "go", "java", "jsx", "mjs", "cjs",
        ];

        let mut files: Vec<std::path::PathBuf> = Vec::new();
        for entry in walker.build().flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if !extensions.contains(&ext) {
                continue;
            }
            files.push(path.to_path_buf());
        }

        // Limit to 200 files to avoid overloading the embedder.
        files.truncate(200);

        for file in &files {
            let content = match tokio::fs::read_to_string(file).await {
                Ok(c) => c,
                Err(_) => continue,
            };
            let rel = file
                .strip_prefix(repo_root)
                .unwrap_or(file)
                .to_string_lossy()
                .to_string();

            // Try outline-based chunking first.
            let lang = forge_ast::Language::from_path(file);
            let chunks = if let Some(lang) = lang {
                if let Ok(symbols) = forge_ast::outline(lang, &content) {
                    symbols_to_chunks(&rel, &content, &symbols)
                } else {
                    line_chunks(&rel, &content, 30)
                }
            } else {
                line_chunks(&rel, &content, 30)
            };

            for (path, start, end, text) in chunks {
                if text.trim().len() < 20 {
                    continue;
                }
                // Truncate chunk text for embedding (embedders have limits).
                let embed_text: String = text.chars().take(1500).collect();
                let embedding = match self.embedder.embed(&embed_text).await {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                entries.push(IndexEntry {
                    path,
                    start_line: start,
                    end_line: end,
                    text,
                    embedding,
                });
            }
        }

        let mut idx = self.index.write().await;
        idx.entries = entries;
        idx.indexed_at = Some(std::time::Instant::now());
        Ok(())
    }
}

fn symbols_to_chunks(
    path: &str,
    source: &str,
    symbols: &[forge_ast::Symbol],
) -> Vec<(String, usize, usize, String)> {
    let lines: Vec<&str> = source.lines().collect();
    let mut chunks = Vec::new();
    for sym in symbols {
        let start = sym.start_line.saturating_sub(1);
        let end = sym.end_line.min(lines.len());
        let text: String = lines[start..end].join("\n");
        chunks.push((path.to_string(), sym.start_line, sym.end_line, text));
    }
    chunks
}

fn line_chunks(path: &str, source: &str, window: usize) -> Vec<(String, usize, usize, String)> {
    let lines: Vec<&str> = source.lines().collect();
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let end = (i + window).min(lines.len());
        let text: String = lines[i..end].join("\n");
        chunks.push((path.to_string(), i + 1, end, text));
        i += window / 2; // 50% overlap
    }
    chunks
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na * nb)
}

#[async_trait]
impl Tool for CodeSearch {
    fn id(&self) -> &str {
        "code.search"
    }
    fn description(&self) -> &str {
        "Semantic search over the codebase. Finds functions, classes, and code \
         snippets that are semantically similar to a natural-language query. \
         Returns the top-k most relevant chunks with file paths and line ranges."
    }
    fn schema(&self) -> Value {
        schema_for::<SearchArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::fs_read()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: SearchArgs =
            serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: e.to_string(),
            })?;

        self.ensure_indexed(&ctx.repo_root).await?;

        let query_embedding = self
            .embedder
            .embed(&args.query)
            .await
            .map_err(|e| ToolError::Other(format!("embedding error: {e}")))?;

        let idx = self.index.read().await;
        let mut scored: Vec<(f32, &IndexEntry)> = idx
            .entries
            .iter()
            .map(|e| (cosine_similarity(&query_embedding, &e.embedding), e))
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let k = args.k.clamp(1, 20);
        let results: Vec<Value> = scored
            .iter()
            .take(k)
            .map(|(score, entry)| {
                json!({
                    "path": entry.path,
                    "start_line": entry.start_line,
                    "end_line": entry.end_line,
                    "score": format!("{score:.3}"),
                    "snippet": if entry.text.len() > 500 {
                        format!("{}…", &entry.text[..500])
                    } else {
                        entry.text.clone()
                    },
                })
            })
            .collect();

        Ok(json!({
            "query": args.query,
            "results": results,
            "total_indexed": idx.entries.len(),
        }))
    }
}
