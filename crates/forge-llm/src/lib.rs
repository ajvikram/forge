//! LLM client abstraction + Ollama HTTP implementation.

pub mod embed;
pub mod mock;
mod ollama;
mod openai_compat;
pub mod shim;
mod types;

pub use embed::{Embedder, MockEmbedder, OllamaEmbedder};
pub use mock::ScriptedClient;
pub use ollama::OllamaClient;
pub use openai_compat::OpenAiCompatClient;
pub use shim::{
    extract_inline_tool_calls, strip_leaked_tokens, LEAKED_TOKENS, MAX_LEAKED_TOKEN_LEN,
};
pub use types::{
    ChatChunk, ChatMessage, ChatRequest, ChatResponse, LlmError, Role, ToolCall, ToolSchema, Usage,
};

use async_trait::async_trait;
use futures::stream::BoxStream;

/// Backend-agnostic LLM interface.
#[async_trait]
pub trait Client: Send + Sync {
    /// Non-streaming completion. Returns the full assistant message at once.
    async fn complete(&self, req: ChatRequest) -> Result<ChatResponse, LlmError>;

    /// Streaming completion. Each chunk is either an incremental delta or a
    /// final terminator. Default impl falls back to `complete` and emits a
    /// single terminal chunk; real impls (e.g. Ollama) override with NDJSON.
    async fn stream(
        &self,
        req: ChatRequest,
    ) -> Result<BoxStream<'static, Result<ChatChunk, LlmError>>, LlmError> {
        let resp = self.complete(req).await?;
        let chunk = ChatChunk {
            delta_content: resp.content,
            delta_tool_calls: resp.tool_calls,
            done: true,
            usage: Some(resp.usage),
        };
        Ok(Box::pin(futures::stream::iter(vec![Ok(chunk)])))
    }
}
