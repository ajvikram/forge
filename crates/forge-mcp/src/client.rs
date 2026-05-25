//! MCP client: spawns a child process, communicates over JSON-RPC 2.0
//! on stdin/stdout. Manages the lifecycle (initialize → tools/list → N×
//! tools/call → shutdown).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::{debug, warn};

use crate::error::McpError;
use crate::types::*;

pub struct McpClient {
    /// Human-readable server name (from config).
    server_name: String,
    child: Mutex<Child>,
    stdin: Mutex<tokio::process::ChildStdin>,
    stdout: Mutex<BufReader<tokio::process::ChildStdout>>,
    next_id: AtomicU64,
    tools: Vec<McpToolInfo>,
}

impl McpClient {
    /// Spawn the MCP server, perform the initialize handshake, and
    /// discover tools. Returns `Err` if the server fails to start or
    /// the handshake times out.
    pub async fn start(
        name: &str,
        command: &str,
        args: &[String],
        env: &HashMap<String, String>,
    ) -> Result<Arc<Self>, McpError> {
        let mut cmd = Command::new(command);
        cmd.args(args)
            .envs(env)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());

        let mut child = cmd.spawn().map_err(|e| McpError::Spawn {
            server: name.to_string(),
            source: e,
        })?;

        let stdin = child.stdin.take().ok_or_else(|| McpError::Protocol {
            server: name.to_string(),
            detail: "no stdin".into(),
        })?;
        let stdout = child.stdout.take().ok_or_else(|| McpError::Protocol {
            server: name.to_string(),
            detail: "no stdout".into(),
        })?;

        let client = Arc::new(Self {
            server_name: name.to_string(),
            child: Mutex::new(child),
            stdin: Mutex::new(stdin),
            stdout: Mutex::new(BufReader::new(stdout)),
            next_id: AtomicU64::new(1),
            tools: Vec::new(),
        });

        // Initialize handshake.
        let init_result = client
            .request(
                "initialize",
                Some(json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "forge",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                })),
            )
            .await?;
        debug!(server = name, ?init_result, "MCP initialize response");

        // Send initialized notification.
        client.notify("notifications/initialized", None).await?;

        // Discover tools.
        let list_resp = client.request("tools/list", None).await?;
        let list: ListToolsResult =
            serde_json::from_value(list_resp).map_err(|e| McpError::Protocol {
                server: name.to_string(),
                detail: format!("tools/list parse: {e}"),
            })?;
        debug!(
            server = name,
            count = list.tools.len(),
            "MCP tools discovered"
        );

        // SAFETY: We're the sole owner of the Arc at this point (just created).
        let client_mut = Arc::into_inner(client).expect("sole owner");
        let mut client_mut = client_mut;
        client_mut.tools = list.tools;
        Ok(Arc::new(client_mut))
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn tools(&self) -> &[McpToolInfo] {
        &self.tools
    }

    /// Call a tool on the MCP server and return the result as a JSON value.
    pub async fn call_tool(&self, name: &str, args: Value) -> Result<Value, McpError> {
        let resp = self
            .request(
                "tools/call",
                Some(json!({
                    "name": name,
                    "arguments": args
                })),
            )
            .await?;

        let result: CallToolResult =
            serde_json::from_value(resp).map_err(|e| McpError::Protocol {
                server: self.server_name.clone(),
                detail: format!("tools/call parse: {e}"),
            })?;

        if result.is_error {
            let msg = result
                .content
                .iter()
                .filter_map(|c| c.text.as_deref())
                .collect::<Vec<_>>()
                .join("\n");
            return Err(McpError::ToolError {
                server: self.server_name.clone(),
                tool: name.to_string(),
                detail: msg,
            });
        }

        // Flatten text content into a single value.
        let texts: Vec<&str> = result
            .content
            .iter()
            .filter(|c| c.content_type == "text")
            .filter_map(|c| c.text.as_deref())
            .collect();

        if texts.len() == 1 {
            // Try to parse as JSON; fall back to raw string.
            match serde_json::from_str(texts[0]) {
                Ok(v) => Ok(v),
                Err(_) => Ok(json!({ "text": texts[0] })),
            }
        } else {
            Ok(json!({ "content": texts }))
        }
    }

    /// Send a graceful shutdown and kill the child.
    pub async fn shutdown(&self) {
        if let Err(e) = self.request("shutdown", None).await {
            warn!(server = %self.server_name, err = %e, "MCP shutdown request failed");
        }
        let _ = self.notify("exit", None).await;
        let mut child = self.child.lock().await;
        let _ = child.kill().await;
    }

    // ──── transport ───────────────────────────────────────────────

    async fn request(
        &self,
        method: &'static str,
        params: Option<Value>,
    ) -> Result<Value, McpError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = JsonRpcRequest {
            jsonrpc: "2.0",
            id,
            method,
            params,
        };
        let mut line = serde_json::to_string(&req).map_err(|e| McpError::Protocol {
            server: self.server_name.clone(),
            detail: format!("serialize: {e}"),
        })?;
        line.push('\n');

        {
            let mut stdin = self.stdin.lock().await;
            stdin
                .write_all(line.as_bytes())
                .await
                .map_err(|e| McpError::Io {
                    server: self.server_name.clone(),
                    source: e,
                })?;
            stdin.flush().await.map_err(|e| McpError::Io {
                server: self.server_name.clone(),
                source: e,
            })?;
        }

        // Read lines until we get a response with our id.
        // Skip notifications/server-initiated messages.
        let timeout = tokio::time::Duration::from_secs(30);
        let resp = tokio::time::timeout(timeout, async {
            let mut stdout = self.stdout.lock().await;
            loop {
                let mut buf = String::new();
                let n = stdout.read_line(&mut buf).await.map_err(|e| McpError::Io {
                    server: self.server_name.clone(),
                    source: e,
                })?;
                if n == 0 {
                    return Err(McpError::Protocol {
                        server: self.server_name.clone(),
                        detail: "server closed stdout".into(),
                    });
                }
                let parsed: JsonRpcResponse = match serde_json::from_str(buf.trim()) {
                    Ok(r) => r,
                    Err(_) => continue, // skip malformed / notification lines
                };
                if parsed.id == Some(id) {
                    return match (parsed.result, parsed.error) {
                        (Some(v), _) => Ok(v),
                        (_, Some(e)) => Err(McpError::Protocol {
                            server: self.server_name.clone(),
                            detail: e.to_string(),
                        }),
                        _ => Ok(Value::Null),
                    };
                }
            }
        })
        .await
        .map_err(|_| McpError::Timeout {
            server: self.server_name.clone(),
            method: method.to_string(),
        })??;

        Ok(resp)
    }

    async fn notify(&self, method: &'static str, params: Option<Value>) -> Result<(), McpError> {
        let notif = JsonRpcNotification {
            jsonrpc: "2.0",
            method,
            params,
        };
        let mut line = serde_json::to_string(&notif).map_err(|e| McpError::Protocol {
            server: self.server_name.clone(),
            detail: format!("serialize: {e}"),
        })?;
        line.push('\n');

        let mut stdin = self.stdin.lock().await;
        stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| McpError::Io {
                server: self.server_name.clone(),
                source: e,
            })?;
        stdin.flush().await.map_err(|e| McpError::Io {
            server: self.server_name.clone(),
            source: e,
        })?;
        Ok(())
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        // Best-effort kill: the child might have already exited.
        if let Ok(mut child) = self.child.try_lock() {
            let _ = child.start_kill();
        }
    }
}
