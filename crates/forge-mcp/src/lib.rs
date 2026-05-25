//! `forge-mcp` — MCP (Model Context Protocol) client for Forge.
//!
//! Spawns external MCP servers as child processes (stdio transport),
//! discovers their tools, and wraps each one as a `forge_tools::Tool`
//! so it can be registered in the ToolRouter alongside builtins.

pub mod bridge;
pub mod client;
pub mod error;
#[cfg(test)]
pub(crate) mod test_helpers;
mod types;

pub use bridge::McpTool;
pub use client::McpClient;
pub use error::McpError;

use std::collections::HashMap;
use std::sync::Arc;

use forge_tools::Tool;
use tracing::{info, warn};

/// Configuration for a single MCP server (mirrors the TOML config).
pub struct McpServerSpec {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
}

/// Start all configured MCP servers and return their tools, ready
/// for registration. Servers that fail to start are logged and skipped —
/// a broken MCP server should not prevent the agent from running.
pub async fn start_mcp_servers(
    specs: &[McpServerSpec],
) -> (Vec<Arc<dyn Tool>>, Vec<Arc<McpClient>>) {
    let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
    let mut clients: Vec<Arc<McpClient>> = Vec::new();

    for spec in specs {
        match McpClient::start(&spec.name, &spec.command, &spec.args, &spec.env).await {
            Ok(client) => {
                let tool_count = client.tools().len();
                for tool_info in client.tools().to_vec() {
                    let mcp_tool = McpTool::new(&spec.name, tool_info, client.clone());
                    tools.push(Arc::new(mcp_tool));
                }
                info!(
                    server = %spec.name,
                    tools = tool_count,
                    "MCP server started"
                );
                clients.push(client);
            }
            Err(e) => {
                warn!(server = %spec.name, err = %e, "MCP server failed to start; skipping");
            }
        }
    }

    (tools, clients)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn python_available() -> bool {
        std::process::Command::new("python3")
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    #[tokio::test]
    async fn mcp_client_discovers_tools() {
        if !python_available() {
            eprintln!("skipping: python3 not found");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let script = test_helpers::write_echo_server(dir.path());
        let client = McpClient::start(
            "echo-test",
            "python3",
            &[script.to_string_lossy().to_string()],
            &HashMap::new(),
        )
        .await
        .expect("MCP start failed");

        assert_eq!(client.tools().len(), 1);
        assert_eq!(client.tools()[0].name, "echo");
        client.shutdown().await;
    }

    #[tokio::test]
    async fn mcp_client_calls_tool() {
        if !python_available() {
            eprintln!("skipping: python3 not found");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let script = test_helpers::write_echo_server(dir.path());
        let client = McpClient::start(
            "echo-test",
            "python3",
            &[script.to_string_lossy().to_string()],
            &HashMap::new(),
        )
        .await
        .expect("MCP start failed");

        let result = client
            .call_tool("echo", json!({"message": "hello forge"}))
            .await
            .expect("call_tool failed");

        assert_eq!(result["message"], "hello forge");
        client.shutdown().await;
    }

    #[tokio::test]
    async fn mcp_bridge_tool_invocable() {
        if !python_available() {
            eprintln!("skipping: python3 not found");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let script = test_helpers::write_echo_server(dir.path());
        let client = McpClient::start(
            "echo-test",
            "python3",
            &[script.to_string_lossy().to_string()],
            &HashMap::new(),
        )
        .await
        .expect("MCP start failed");

        let tool_info = client.tools()[0].clone();
        let mcp_tool = McpTool::new("echo-test", tool_info, client.clone());

        assert_eq!(mcp_tool.id(), "mcp.echo-test.echo");
        assert!(mcp_tool.permissions().network);

        let ctx = forge_tools::Ctx::new(dir.path().to_path_buf());
        let result = mcp_tool
            .invoke(json!({"message": "test"}), &ctx)
            .await
            .expect("invoke failed");
        assert_eq!(result["message"], "test");

        client.shutdown().await;
    }

    #[tokio::test]
    async fn start_mcp_servers_skips_bad_server() {
        let specs = vec![McpServerSpec {
            name: "bad".to_string(),
            command: "nonexistent-binary-that-wont-exist".to_string(),
            args: vec![],
            env: HashMap::new(),
        }];
        let (tools, clients) = start_mcp_servers(&specs).await;
        assert!(tools.is_empty());
        assert!(clients.is_empty());
    }
}
