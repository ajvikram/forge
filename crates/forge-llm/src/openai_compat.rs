//! OpenAI-compatible `/v1/chat/completions` client. Works with llama.cpp
//! server, vLLM, LM Studio, OpenRouter, Together, Groq, and any other
//! backend that implements the OpenAI chat completions API.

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
pub struct OpenAiCompatClient {
    base_url: String,
    api_key: Option<String>,
    http: reqwest::Client,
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
        "retrying OpenAI request"
    );
    tokio::time::sleep(delay).await;
}

impl OpenAiCompatClient {
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Result<Self, LlmError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()?;
        Ok(Self {
            base_url: base_url.into(),
            api_key,
            http,
        })
    }

    fn completions_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        format!("{base}/v1/chat/completions")
    }

    fn auth_header(&self) -> Option<String> {
        self.api_key.as_ref().map(|k| {
            // Support env var references like $OPENAI_API_KEY
            if let Some(name) = k.strip_prefix('$') {
                std::env::var(name).unwrap_or_else(|_| k.clone())
            } else {
                k.clone()
            }
        })
    }
}

#[async_trait]
impl Client for OpenAiCompatClient {
    async fn complete(&self, req: ChatRequest) -> Result<ChatResponse, LlmError> {
        let body = build_body(&req, false);
        debug!(model = %req.model, "openai-compat complete");

        let mut last_err: Option<LlmError> = None;
        for attempt in 0..MAX_RETRIES {
            if attempt > 0 {
                retry_delay(attempt).await;
            }
            let mut http_req = self.http.post(self.completions_url()).json(&body);
            if let Some(ref key) = self.auth_header() {
                http_req = http_req.bearer_auth(key);
            }
            let resp = match http_req.send().await {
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
            let parsed: OpenAiResponse = serde_json::from_str(&text)
                .map_err(|e| LlmError::Decode(format!("{e}; body was: {text}")))?;
            return Ok(parsed.into_chat_response());
        }
        Err(last_err.unwrap())
    }

    async fn stream(
        &self,
        req: ChatRequest,
    ) -> Result<BoxStream<'static, Result<ChatChunk, LlmError>>, LlmError> {
        let body = build_body(&req, true);

        let mut last_err: Option<LlmError> = None;
        for attempt in 0..MAX_RETRIES {
            if attempt > 0 {
                retry_delay(attempt).await;
            }
            let mut http_req = self.http.post(self.completions_url()).json(&body);
            if let Some(ref key) = self.auth_header() {
                http_req = http_req.bearer_auth(key);
            }
            let resp = match http_req.send().await {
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
            let chunk_stream = sse_chunks(byte_stream);
            return Ok(chunk_stream.boxed());
        }
        Err(last_err.unwrap())
    }
}

// ──── Request building ────────────────────────────────────────────

fn build_body(req: &ChatRequest, stream: bool) -> Value {
    let messages: Vec<Value> = req.messages.iter().map(serialize_message).collect();

    let mut body = json!({
        "model": req.model,
        "messages": messages,
        "stream": stream,
    });

    if let Some(t) = req.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(s) = req.seed {
        body["seed"] = json!(s);
    }
    if !req.tools.is_empty() {
        body["tools"] = json!(req
            .tools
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
            .collect::<Vec<_>>());
    }
    body
}

fn serialize_message(msg: &ChatMessage) -> Value {
    let role = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut obj = json!({
        "role": role,
        "content": msg.content,
    });
    if !msg.tool_calls.is_empty() {
        obj["tool_calls"] = json!(msg
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": if tc.args.is_object() || tc.args.is_array() {
                            serde_json::to_string(&tc.args).unwrap_or_default()
                        } else {
                            tc.args.to_string()
                        }
                    }
                })
            })
            .collect::<Vec<_>>());
    }
    if let Some(ref id) = msg.tool_call_id {
        obj["tool_call_id"] = json!(id);
    }
    obj
}

// ──── Response parsing ────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct OpenAiResponse {
    #[serde(default)]
    choices: Vec<OpenAiChoice>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAiChoice {
    #[serde(default)]
    message: Option<OpenAiMessage>,
}

#[derive(Debug, Deserialize, Serialize)]
struct OpenAiMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiToolCall>,
}

#[derive(Debug, Deserialize, Serialize)]
struct OpenAiToolCall {
    #[serde(default)]
    id: Option<String>,
    function: OpenAiFunction,
}

#[derive(Debug, Deserialize, Serialize)]
struct OpenAiFunction {
    name: String,
    #[serde(default)]
    arguments: String,
}

#[derive(Debug, Deserialize)]
struct OpenAiUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
}

impl OpenAiResponse {
    fn into_chat_response(self) -> ChatResponse {
        let choice = self.choices.into_iter().next();
        let (content, tool_calls) = match choice.and_then(|c| c.message) {
            Some(m) => {
                let tcs = m
                    .tool_calls
                    .into_iter()
                    .enumerate()
                    .map(|(idx, tc)| {
                        let args = serde_json::from_str(&tc.function.arguments)
                            .unwrap_or(Value::Object(Default::default()));
                        ToolCall {
                            id: tc.id.unwrap_or_else(|| format!("call_{idx}")),
                            name: tc.function.name,
                            args,
                        }
                    })
                    .collect();
                (m.content.unwrap_or_default(), tcs)
            }
            None => (String::new(), Vec::new()),
        };
        let usage = self
            .usage
            .map(|u| Usage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
            })
            .unwrap_or_default();
        ChatResponse {
            content,
            tool_calls,
            usage,
        }
    }
}

// ──── SSE streaming ───────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct SseChunk {
    #[serde(default)]
    choices: Vec<SseChoice>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
struct SseChoice {
    #[serde(default)]
    delta: Option<SseDelta>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SseDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<SseToolCall>,
}

#[derive(Debug, Deserialize)]
struct SseToolCall {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<SseFunction>,
}

#[derive(Debug, Deserialize)]
struct SseFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

fn sse_chunks(
    bytes: impl futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
) -> impl futures::Stream<Item = Result<ChatChunk, LlmError>> + Send + 'static {
    // OpenAI SSE: lines prefixed with "data: ", terminated by "data: [DONE]".
    // Tool calls are streamed incrementally across chunks — we accumulate them.
    let mut buf = Vec::<u8>::new();
    let mut tool_acc: std::collections::HashMap<usize, (String, String, String)> =
        std::collections::HashMap::new();

    async_stream::stream! {
        futures::pin_mut!(bytes);
        while let Some(item) = bytes.next().await {
            let chunk_bytes = match item {
                Ok(b) => b,
                Err(e) => { yield Err(LlmError::Http(e)); return; }
            };
            buf.extend_from_slice(&chunk_bytes);

            while let Some(nl) = buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buf.drain(..=nl).collect();
                let line_str = String::from_utf8_lossy(&line);
                let line_str = line_str.trim();

                if line_str.is_empty() || line_str.starts_with(':') {
                    continue;
                }
                let data = match line_str.strip_prefix("data: ") {
                    Some(d) => d.trim(),
                    None => continue,
                };
                if data == "[DONE]" {
                    // Flush accumulated tool calls.
                    let mut final_tcs: Vec<ToolCall> = Vec::new();
                    let mut keys: Vec<usize> = tool_acc.keys().copied().collect();
                    keys.sort();
                    for k in keys {
                        let (id, name, args_str) = tool_acc.remove(&k).unwrap();
                        let args = serde_json::from_str(&args_str)
                            .unwrap_or(Value::Object(Default::default()));
                        final_tcs.push(ToolCall { id, name, args });
                    }
                    yield Ok(ChatChunk {
                        delta_content: String::new(),
                        delta_tool_calls: final_tcs,
                        done: true,
                        usage: None,
                    });
                    return;
                }
                let parsed: SseChunk = match serde_json::from_str(data) {
                    Ok(p) => p,
                    Err(_) => continue,
                };

                for choice in &parsed.choices {
                    if let Some(ref delta) = choice.delta {
                        if let Some(ref c) = delta.content {
                            if !c.is_empty() {
                                yield Ok(ChatChunk {
                                    delta_content: c.clone(),
                                    delta_tool_calls: Vec::new(),
                                    done: false,
                                    usage: None,
                                });
                            }
                        }
                        for tc in &delta.tool_calls {
                            // Accumulate incrementally streamed tool calls.
                            let idx = tool_acc.len();
                            let entry = tool_acc.entry(idx).or_insert_with(|| {
                                let id = tc.id.clone().unwrap_or_else(|| format!("call_{idx}"));
                                (id, String::new(), String::new())
                            });
                            if let Some(ref id) = tc.id {
                                entry.0 = id.clone();
                            }
                            if let Some(ref f) = tc.function {
                                if let Some(ref name) = f.name {
                                    entry.1 = name.clone();
                                }
                                if let Some(ref args) = f.arguments {
                                    entry.2.push_str(args);
                                }
                            }
                        }
                    }
                    if choice.finish_reason.is_some() && !tool_acc.is_empty() {
                        // Flush on finish_reason too, in case [DONE] is delayed.
                        let mut final_tcs: Vec<ToolCall> = Vec::new();
                        let mut keys: Vec<usize> = tool_acc.keys().copied().collect();
                        keys.sort();
                        for k in keys {
                            let (id, name, args_str) = tool_acc.remove(&k).unwrap();
                            let args = serde_json::from_str(&args_str)
                                .unwrap_or(Value::Object(Default::default()));
                            final_tcs.push(ToolCall { id, name, args });
                        }
                        yield Ok(ChatChunk {
                            delta_content: String::new(),
                            delta_tool_calls: final_tcs,
                            done: true,
                            usage: parsed.usage.map(|u| Usage {
                                prompt_tokens: u.prompt_tokens,
                                completion_tokens: u.completion_tokens,
                            }),
                        });
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_body_shape() {
        let req = ChatRequest {
            model: "gpt-4".into(),
            messages: vec![ChatMessage::system("sys"), ChatMessage::user("hi")],
            tools: vec![crate::ToolSchema {
                name: "fs.read".into(),
                description: "Read a file".into(),
                parameters: json!({"type": "object"}),
            }],
            temperature: Some(0.1),
            seed: Some(42),
        };
        let body = build_body(&req, false);
        assert_eq!(body["model"], "gpt-4");
        assert_eq!(body["stream"], false);
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert!(body["tools"].as_array().unwrap().len() == 1);
        let temp = body["temperature"].as_f64().unwrap();
        assert!((temp - 0.1).abs() < 0.001, "temperature was {temp}");
    }

    #[test]
    fn parse_openai_response() {
        let json = r#"{
            "id": "chatcmpl-xxx",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "hello",
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "fs.read",
                            "arguments": "{\"path\":\"src/lib.rs\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "total_tokens": 60
            }
        }"#;
        let parsed: OpenAiResponse = serde_json::from_str(json).unwrap();
        let resp = parsed.into_chat_response();
        assert_eq!(resp.content, "hello");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].name, "fs.read");
        assert_eq!(resp.tool_calls[0].args["path"], "src/lib.rs");
        assert_eq!(resp.tool_calls[0].id, "call_abc");
        assert_eq!(resp.usage.prompt_tokens, 50);
    }

    #[test]
    fn parse_response_without_tool_calls() {
        let json = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "DONE"
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1}
        }"#;
        let parsed: OpenAiResponse = serde_json::from_str(json).unwrap();
        let resp = parsed.into_chat_response();
        assert_eq!(resp.content, "DONE");
        assert!(resp.tool_calls.is_empty());
    }
}
