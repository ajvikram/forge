//! Text embeddings. Used by `forge-core::episodes` to retrieve relevant
//! past runs at task start.
//!
//! M3.5 ships a single backend: Ollama's `/api/embeddings` endpoint.
//! The [`Embedder`] trait keeps the surface narrow so a future SearXNG /
//! sentence-transformers / hosted provider can swap in without touching
//! the agent loop.

use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use crate::types::LlmError;

#[async_trait]
pub trait Embedder: Send + Sync {
    /// Return the model's embedding of `text`. The dimensionality is
    /// model-dependent (768 for `nomic-embed-text`); callers store
    /// whatever they get.
    async fn embed(&self, text: &str) -> Result<Vec<f32>, LlmError>;

    /// Stable identifier for the model — used to invalidate cached
    /// episodes when the embedding space changes.
    fn model_id(&self) -> &str;
}

#[derive(Debug, Clone)]
pub struct OllamaEmbedder {
    base_url: String,
    model: String,
    http: reqwest::Client,
}

impl OllamaEmbedder {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Result<Self, LlmError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .build()?;
        Ok(Self {
            base_url: base_url.into(),
            model: model.into(),
            http,
        })
    }
}

#[derive(Debug, Deserialize)]
struct OllamaEmbedResponse {
    embedding: Vec<f32>,
}

#[async_trait]
impl Embedder for OllamaEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, LlmError> {
        let url = format!("{}/api/embeddings", self.base_url.trim_end_matches('/'));
        let body = json!({"model": self.model, "prompt": text});
        let resp = self.http.post(url).json(&body).send().await?;
        let status = resp.status();
        let text_body = resp.text().await?;
        if !status.is_success() {
            return Err(LlmError::Status {
                status: status.as_u16(),
                body: text_body,
            });
        }
        let parsed: OllamaEmbedResponse = serde_json::from_str(&text_body)
            .map_err(|e| LlmError::Decode(format!("{e}; body was: {text_body}")))?;
        if parsed.embedding.is_empty() {
            return Err(LlmError::Decode(
                "embedding response had empty vector".into(),
            ));
        }
        Ok(parsed.embedding)
    }

    fn model_id(&self) -> &str {
        &self.model
    }
}

/// Deterministic mock embedder for tests. Maps text → vector by hashing
/// characters into N float dimensions. Same input → same vector.
pub struct MockEmbedder {
    dim: usize,
    name: String,
}

impl Default for MockEmbedder {
    fn default() -> Self {
        Self {
            dim: 16,
            name: "mock".into(),
        }
    }
}

impl MockEmbedder {
    pub fn with_dim(dim: usize) -> Self {
        Self {
            dim,
            name: format!("mock-{dim}"),
        }
    }
}

#[async_trait]
impl Embedder for MockEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, LlmError> {
        // Simple bag-of-words style hashing: each char contributes to a
        // dim-indexed bucket. Deterministic; close-by texts share buckets.
        let mut v = vec![0.0f32; self.dim];
        for (i, b) in text.bytes().enumerate() {
            let idx = (b as usize ^ (i % 7)) % self.dim;
            v[idx] += 1.0;
        }
        // Normalize so cosine = dot product.
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
        Ok(v)
    }
    fn model_id(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mock_embedder_is_deterministic() {
        let e = MockEmbedder::default();
        let a = e.embed("hello").await.unwrap();
        let b = e.embed("hello").await.unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 16);
    }

    #[tokio::test]
    async fn mock_embedder_distinguishes_different_strings() {
        let e = MockEmbedder::default();
        let a = e.embed("rust is fun").await.unwrap();
        let b = e.embed("xyzzy").await.unwrap();
        assert_ne!(a, b);
    }

    #[tokio::test]
    async fn mock_embedder_unit_norm() {
        let e = MockEmbedder::default();
        let v = e.embed("anything").await.unwrap();
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-4, "expected unit norm, got {n}");
    }

    #[tokio::test]
    #[ignore]
    /// Live integration: `FORGE_OLLAMA_LIVE=1 cargo test -p forge-llm
    /// -- --ignored ollama_live_embed`. Needs ollama serve + nomic-embed-text.
    async fn ollama_live_embed() {
        if std::env::var("FORGE_OLLAMA_LIVE").ok().as_deref() != Some("1") {
            return;
        }
        let url =
            std::env::var("FORGE_OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
        let model =
            std::env::var("FORGE_EMBED_MODEL").unwrap_or_else(|_| "nomic-embed-text".into());
        let e = OllamaEmbedder::new(url, model).unwrap();
        let v = e.embed("rust async fn").await.unwrap();
        // nomic-embed-text outputs 768-dim vectors.
        assert!(v.len() >= 100, "embedding too small: {}", v.len());
    }
}
