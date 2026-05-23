//! Deterministic mock clients for tests, examples, and `forge selftest`.
//!
//! These are intentionally cheap stand-ins for a real LLM — give them a list
//! of `ChatResponse`s and they hand them out in order. No network, no model.

use std::sync::Mutex;

use async_trait::async_trait;
use futures::stream::{self, BoxStream};

use crate::types::{ChatChunk, ChatRequest, ChatResponse, LlmError};
use crate::Client;

/// LLM client backed by a fixed list of canned responses. Each call to
/// `complete` (or `stream`, which delegates to `complete`) pops the next
/// scripted response. Running out of responses yields `LlmError::Decode`,
/// which a misbehaving test should treat as a failure.
pub struct ScriptedClient {
    queue: Mutex<Vec<ChatResponse>>,
}

impl ScriptedClient {
    pub fn new(responses: Vec<ChatResponse>) -> Self {
        // Reverse so we can `pop()` from the front cheaply.
        Self {
            queue: Mutex::new(responses.into_iter().rev().collect()),
        }
    }

    /// How many scripted responses are still queued. Useful in test
    /// assertions ("the loop should have consumed exactly N responses").
    pub fn remaining(&self) -> usize {
        self.queue.lock().expect("scripted mutex poisoned").len()
    }
}

#[async_trait]
impl Client for ScriptedClient {
    async fn complete(&self, _req: ChatRequest) -> Result<ChatResponse, LlmError> {
        self.queue
            .lock()
            .expect("scripted mutex poisoned")
            .pop()
            .ok_or_else(|| LlmError::Decode("ScriptedClient ran out of responses".into()))
    }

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
        Ok(Box::pin(stream::iter(vec![Ok(chunk)])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Usage;
    use futures::StreamExt;

    fn say(content: &str) -> ChatResponse {
        ChatResponse {
            content: content.into(),
            tool_calls: vec![],
            usage: Usage::default(),
        }
    }

    #[tokio::test]
    async fn hands_out_responses_in_order() {
        let c = ScriptedClient::new(vec![say("first"), say("second")]);
        assert_eq!(c.remaining(), 2);
        let a = c.complete(ChatRequest::default()).await.unwrap();
        let b = c.complete(ChatRequest::default()).await.unwrap();
        assert_eq!(a.content, "first");
        assert_eq!(b.content, "second");
        assert_eq!(c.remaining(), 0);
    }

    #[tokio::test]
    async fn errors_when_empty() {
        let c = ScriptedClient::new(vec![]);
        let err = c.complete(ChatRequest::default()).await.unwrap_err();
        assert!(matches!(err, LlmError::Decode(_)));
    }

    #[tokio::test]
    async fn stream_emits_single_terminal_chunk() {
        let c = ScriptedClient::new(vec![say("ok")]);
        let mut s = c.stream(ChatRequest::default()).await.unwrap();
        let chunk = s.next().await.unwrap().unwrap();
        assert_eq!(chunk.delta_content, "ok");
        assert!(chunk.done);
        assert!(s.next().await.is_none());
    }
}
