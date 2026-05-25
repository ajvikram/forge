//! Ollama `/api/chat` client. Non-streaming completion here; streaming
//! support is added in a follow-up.

use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{BoxStream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tracing::debug;

use crate::types::{
    ChatChunk, ChatMessage, ChatRequest, ChatResponse, LlmError, Role, ToolCall, Usage,
};
use crate::Client;

#[derive(Debug, Clone)]
pub struct OllamaClient {
    base_url: String,
    http: reqwest::Client,
}

impl OllamaClient {
    /// Build a client pointed at `base_url` (e.g. `http://127.0.0.1:11434`).
    pub fn new(base_url: impl Into<String>) -> Result<Self, LlmError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()?;
        Ok(Self {
            base_url: base_url.into(),
            http,
        })
    }

    fn chat_url(&self) -> String {
        format!("{}/api/chat", self.base_url.trim_end_matches('/'))
    }
}

const MAX_RETRIES: u32 = 3;
const INITIAL_BACKOFF_MS: u64 = 1000;

fn is_retryable_status(status: u16) -> bool {
    status >= 500 || status == 429
}

async fn retry_delay(attempt: u32) {
    let delay = Duration::from_millis(INITIAL_BACKOFF_MS * (1 << (attempt - 1)));
    tracing::warn!(
        attempt,
        delay_ms = delay.as_millis() as u64,
        "retrying LLM request"
    );
    tokio::time::sleep(delay).await;
}

#[async_trait]
impl Client for OllamaClient {
    async fn complete(&self, req: ChatRequest) -> Result<ChatResponse, LlmError> {
        let body = build_chat_body(&req, false);
        debug!(model = %req.model, "ollama complete");

        let mut last_err: Option<LlmError> = None;
        for attempt in 0..MAX_RETRIES {
            if attempt > 0 {
                retry_delay(attempt).await;
            }
            let resp = match self.http.post(self.chat_url()).json(&body).send().await {
                Ok(r) => r,
                Err(e) => {
                    last_err = Some(LlmError::Http(e));
                    continue;
                }
            };
            let status = resp.status();
            let text = resp.text().await?;
            if !status.is_success() {
                if is_retryable_status(status.as_u16()) {
                    last_err = Some(LlmError::Status {
                        status: status.as_u16(),
                        body: text,
                    });
                    continue;
                }
                return Err(LlmError::Status {
                    status: status.as_u16(),
                    body: text,
                });
            }
            let parsed: OllamaChatResponse = serde_json::from_str(&text)
                .map_err(|e| LlmError::Decode(format!("{e}; body was: {text}")))?;
            return Ok(parsed.into_chat_response());
        }
        Err(last_err.unwrap())
    }

    async fn stream(
        &self,
        req: ChatRequest,
    ) -> Result<BoxStream<'static, Result<ChatChunk, LlmError>>, LlmError> {
        let body = build_chat_body(&req, true);

        let mut last_err: Option<LlmError> = None;
        for attempt in 0..MAX_RETRIES {
            if attempt > 0 {
                retry_delay(attempt).await;
            }
            let resp = match self.http.post(self.chat_url()).json(&body).send().await {
                Ok(r) => r,
                Err(e) => {
                    last_err = Some(LlmError::Http(e));
                    continue;
                }
            };
            let status = resp.status();
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                if is_retryable_status(status.as_u16()) {
                    last_err = Some(LlmError::Status {
                        status: status.as_u16(),
                        body,
                    });
                    continue;
                }
                return Err(LlmError::Status {
                    status: status.as_u16(),
                    body,
                });
            }
            let byte_stream = resp.bytes_stream();
            let chunk_stream = crate::ollama::stream::ndjson_chunks(byte_stream);
            return Ok(chunk_stream.boxed());
        }
        Err(last_err.unwrap())
    }
}

pub(crate) fn build_chat_body(req: &ChatRequest, stream: bool) -> Value {
    let mut options = serde_json::Map::new();
    if let Some(t) = req.temperature {
        options.insert("temperature".into(), json!(t));
    }
    if let Some(s) = req.seed {
        options.insert("seed".into(), json!(s));
    }

    let mut body = serde_json::Map::new();
    body.insert("model".into(), json!(req.model));
    body.insert("stream".into(), json!(stream));
    body.insert(
        "messages".into(),
        json!(req
            .messages
            .iter()
            .map(serialize_message)
            .collect::<Vec<_>>()),
    );
    if !req.tools.is_empty() {
        body.insert("tools".into(), json!(serialize_tools(&req.tools)));
        // Disable "thinking" mode for models that support it (e.g. Gemma 4).
        // Thinking burns tokens on internal reasoning that forge's tool-call
        // loop doesn't benefit from, and the thinking field is dropped by
        // most downstream parsers anyway.
        body.insert("think".into(), json!(false));
    }
    if !options.is_empty() {
        body.insert("options".into(), Value::Object(options));
    }
    Value::Object(body)
}

fn serialize_message(msg: &ChatMessage) -> Value {
    let role = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut obj = serde_json::Map::new();
    obj.insert("role".into(), json!(role));
    obj.insert("content".into(), json!(msg.content));
    if !msg.tool_calls.is_empty() {
        obj.insert(
            "tool_calls".into(),
            json!(msg
                .tool_calls
                .iter()
                .map(|tc| json!({
                    "function": { "name": tc.name, "arguments": tc.args }
                }))
                .collect::<Vec<_>>()),
        );
    }
    if let Some(ref id) = msg.tool_call_id {
        obj.insert("tool_call_id".into(), json!(id));
    }
    Value::Object(obj)
}

fn serialize_tools(tools: &[crate::ToolSchema]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
            })
        })
        .collect()
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    #[serde(default)]
    message: Option<OllamaMessage>,
    #[serde(default)]
    prompt_eval_count: u32,
    #[serde(default)]
    eval_count: u32,
}

#[derive(Debug, Deserialize, Serialize)]
struct OllamaMessage {
    #[serde(default)]
    content: String,
    #[serde(default)]
    tool_calls: Vec<OllamaToolCall>,
}

#[derive(Debug, Deserialize, Serialize)]
struct OllamaToolCall {
    function: OllamaFunctionCall,
    #[serde(default)]
    id: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
struct OllamaFunctionCall {
    name: String,
    #[serde(default)]
    arguments: Value,
}

impl OllamaChatResponse {
    fn into_chat_response(self) -> ChatResponse {
        let (content, tool_calls) = match self.message {
            Some(m) => (
                m.content,
                m.tool_calls
                    .into_iter()
                    .enumerate()
                    .map(|(idx, tc)| ToolCall {
                        id: tc.id.unwrap_or_else(|| format!("call_{idx}")),
                        name: tc.function.name,
                        args: normalize_args(tc.function.arguments),
                    })
                    .collect(),
            ),
            None => (String::new(), Vec::new()),
        };
        ChatResponse {
            content,
            tool_calls,
            usage: Usage {
                prompt_tokens: self.prompt_eval_count,
                completion_tokens: self.eval_count,
            },
        }
    }
}

/// Ollama sometimes sends `arguments` as a JSON-encoded string instead of an
/// object; collapse both shapes to a `Value::Object`.
fn normalize_args(v: Value) -> Value {
    if let Value::String(s) = &v {
        if let Ok(parsed) = serde_json::from_str::<Value>(s) {
            return parsed;
        }
    }
    v
}

pub(crate) mod stream {
    //! NDJSON parsing for `/api/chat?stream=true`.

    use bytes::Bytes;
    use futures::{Stream, StreamExt};
    use serde::Deserialize;

    use crate::types::{ChatChunk, LlmError, ToolCall, Usage};

    #[derive(Debug, Deserialize)]
    struct OllamaStreamChunk {
        #[serde(default)]
        message: Option<super::OllamaMessage>,
        #[serde(default)]
        done: bool,
        #[serde(default)]
        prompt_eval_count: u32,
        #[serde(default)]
        eval_count: u32,
    }

    /// Convert a `Stream<Item = Result<Bytes>>` of NDJSON bytes into a stream
    /// of [`ChatChunk`]s. Lines that fail to parse become `LlmError::Decode`.
    pub fn ndjson_chunks(
        bytes: impl Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
    ) -> impl Stream<Item = Result<ChatChunk, LlmError>> + Send + 'static {
        let mut buf = Vec::<u8>::new();
        let mut counter: usize = 0;
        async_stream::stream! {
            futures::pin_mut!(bytes);
            while let Some(item) = bytes.next().await {
                let bytes = match item {
                    Ok(b) => b,
                    Err(e) => { yield Err(LlmError::Http(e)); return; }
                };
                buf.extend_from_slice(&bytes);
                while let Some(nl) = buf.iter().position(|b| *b == b'\n') {
                    let line: Vec<u8> = buf.drain(..=nl).collect();
                    let line = &line[..line.len() - 1];
                    if line.iter().all(|b| b.is_ascii_whitespace()) { continue; }
                    let parsed: OllamaStreamChunk = match serde_json::from_slice(line) {
                        Ok(p) => p,
                        Err(e) => {
                            yield Err(LlmError::Decode(format!(
                                "stream line: {e}; line was: {}",
                                String::from_utf8_lossy(line)
                            )));
                            return;
                        }
                    };
                    let (delta_content, delta_tool_calls) = match parsed.message {
                        Some(m) => (
                            m.content,
                            m.tool_calls
                                .into_iter()
                                .map(|tc| {
                                    let id = tc.id.unwrap_or_else(|| {
                                        counter += 1;
                                        format!("call_{counter}")
                                    });
                                    ToolCall { id, name: tc.function.name, args: super::normalize_args(tc.function.arguments) }
                                })
                                .collect(),
                        ),
                        None => (String::new(), Vec::new()),
                    };
                    let usage = if parsed.done {
                        Some(Usage {
                            prompt_tokens: parsed.prompt_eval_count,
                            completion_tokens: parsed.eval_count,
                        })
                    } else {
                        None
                    };
                    yield Ok(ChatChunk { delta_content, delta_tool_calls, done: parsed.done, usage });
                    if parsed.done { return; }
                }
            }
            // Flush a trailing line without newline, if any.
            if !buf.is_empty() && buf.iter().any(|b| !b.is_ascii_whitespace()) {
                yield Err(LlmError::Decode(format!(
                    "trailing partial line: {}",
                    String::from_utf8_lossy(&buf)
                )));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolSchema;

    fn sample_request() -> ChatRequest {
        ChatRequest {
            model: "qwen2.5-coder:7b".into(),
            messages: vec![
                ChatMessage::system("you are helpful"),
                ChatMessage::user("hi"),
            ],
            tools: vec![ToolSchema {
                name: "fs_read".into(),
                description: "Read a file".into(),
                parameters: serde_json::json!({"type": "object"}),
            }],
            temperature: Some(0.25),
            seed: Some(42),
        }
    }

    #[test]
    fn build_chat_body_shape() {
        let body = build_chat_body(&sample_request(), false);
        let obj = body.as_object().unwrap();
        assert_eq!(obj["model"], "qwen2.5-coder:7b");
        assert_eq!(obj["stream"], false);
        assert_eq!(obj["messages"].as_array().unwrap().len(), 2);
        assert_eq!(obj["messages"][0]["role"], "system");
        assert_eq!(obj["messages"][1]["role"], "user");
        let tools = obj["tools"].as_array().unwrap();
        assert_eq!(tools[0]["function"]["name"], "fs_read");
        assert_eq!(obj["options"]["temperature"], 0.25);
        assert_eq!(obj["options"]["seed"], 42);
    }

    #[test]
    fn build_chat_body_omits_tools_and_options_when_empty() {
        let req = ChatRequest {
            model: "m".into(),
            messages: vec![ChatMessage::user("x")],
            ..Default::default()
        };
        let body = build_chat_body(&req, true);
        assert!(body.get("tools").is_none());
        assert!(body.get("options").is_none());
        assert_eq!(body["stream"], true);
    }

    #[test]
    fn parse_response_object_arguments() {
        let json = r#"{
            "model": "x",
            "message": {
                "role": "assistant",
                "content": "ok",
                "tool_calls": [
                    {"function": {"name": "fs_read", "arguments": {"path": "src/lib.rs"}}}
                ]
            },
            "done": true,
            "prompt_eval_count": 100,
            "eval_count": 7
        }"#;
        let parsed: OllamaChatResponse = serde_json::from_str(json).unwrap();
        let resp = parsed.into_chat_response();
        assert_eq!(resp.content, "ok");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].name, "fs_read");
        assert_eq!(resp.tool_calls[0].args["path"], "src/lib.rs");
        // Synthesized ID when Ollama omits it.
        assert_eq!(resp.tool_calls[0].id, "call_0");
        assert_eq!(
            resp.usage,
            Usage {
                prompt_tokens: 100,
                completion_tokens: 7
            }
        );
    }

    #[test]
    fn parse_response_string_arguments_get_decoded() {
        // Some Ollama versions return arguments as a JSON-encoded string.
        let json = r#"{
            "model": "x",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "fs_write", "arguments": "{\"path\":\"a\",\"content\":\"b\"}"}}
                ]
            },
            "done": true
        }"#;
        let parsed: OllamaChatResponse = serde_json::from_str(json).unwrap();
        let resp = parsed.into_chat_response();
        assert_eq!(resp.tool_calls[0].args["path"], "a");
        assert_eq!(resp.tool_calls[0].args["content"], "b");
    }

    #[tokio::test]
    async fn stream_parses_ndjson_chunks() {
        use bytes::Bytes;
        use futures::stream as fstream;

        let line1 = br#"{"message":{"role":"assistant","content":"hel"},"done":false}"#.to_vec();
        let line2 = br#"{"message":{"role":"assistant","content":"lo"},"done":false}"#.to_vec();
        let line3 = br#"{"message":{"role":"assistant","content":""},"done":true,"prompt_eval_count":3,"eval_count":2}"#.to_vec();
        let buf: Vec<u8> = [&line1[..], b"\n", &line2[..], b"\n", &line3[..], b"\n"].concat();

        let bytes_stream = fstream::iter(vec![Ok::<_, reqwest::Error>(Bytes::from(buf))]);
        let mut s = super::stream::ndjson_chunks(bytes_stream).boxed();
        let mut out = String::new();
        let mut done_seen = false;
        let mut last_usage = None;
        while let Some(item) = s.next().await {
            let chunk = item.unwrap();
            out.push_str(&chunk.delta_content);
            if chunk.done {
                done_seen = true;
                last_usage = chunk.usage;
            }
        }
        assert_eq!(out, "hello");
        assert!(done_seen);
        assert_eq!(
            last_usage,
            Some(Usage {
                prompt_tokens: 3,
                completion_tokens: 2,
            })
        );
    }

    #[tokio::test]
    async fn stream_handles_split_buffers() {
        use bytes::Bytes;
        use futures::stream as fstream;

        // Same payload as above but delivered in awkward chunks.
        let payload = br#"{"message":{"role":"assistant","content":"a"},"done":false}
{"message":{"role":"assistant","content":"b"},"done":true,"eval_count":1}
"#;
        let parts: Vec<Result<Bytes, reqwest::Error>> = payload
            .chunks(7)
            .map(|c| Ok::<_, reqwest::Error>(Bytes::copy_from_slice(c)))
            .collect();
        let bytes_stream = fstream::iter(parts);
        let mut s = super::stream::ndjson_chunks(bytes_stream).boxed();
        let mut out = String::new();
        while let Some(item) = s.next().await {
            out.push_str(&item.unwrap().delta_content);
        }
        assert_eq!(out, "ab");
    }

    #[tokio::test]
    #[ignore]
    /// Live integration test against a running Ollama. Enable with:
    ///   FORGE_OLLAMA_LIVE=1 cargo test -p forge-llm -- --ignored ollama_live_hello
    /// Requires `ollama serve` and a model named via FORGE_OLLAMA_MODEL
    /// (defaults to "qwen2.5-coder:7b").
    async fn ollama_live_hello() {
        if std::env::var("FORGE_OLLAMA_LIVE").ok().as_deref() != Some("1") {
            return;
        }
        let url =
            std::env::var("FORGE_OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
        let model =
            std::env::var("FORGE_OLLAMA_MODEL").unwrap_or_else(|_| "qwen2.5-coder:7b".into());
        let client = OllamaClient::new(url).unwrap();
        let req = ChatRequest {
            model,
            messages: vec![ChatMessage::user("Reply with exactly the word: pong")],
            temperature: Some(0.0),
            seed: Some(1),
            ..Default::default()
        };
        let resp = client.complete(req).await.unwrap();
        assert!(!resp.content.is_empty(), "empty response from Ollama");
    }
}
