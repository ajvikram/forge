//! Bridge: wraps an MCP server tool as a `forge_tools::Tool` so it can
//! be registered in the ToolRouter alongside builtins.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{json, Value};

use forge_tools::{Ctx, Permissions, Tool, ToolError, ToolResult};

use crate::client::McpClient;
use crate::types::McpToolInfo;

/// A single MCP tool exposed as a `forge_tools::Tool`.
pub struct McpTool {
    server_name: String,
    info: McpToolInfo,
    client: Arc<McpClient>,
}

impl McpTool {
    pub fn new(server_name: &str, info: McpToolInfo, client: Arc<McpClient>) -> Self {
        Self {
            server_name: server_name.to_string(),
            info,
            client,
        }
    }

    /// Build a stable tool id: `mcp.<server>.<tool_name>`.
    fn tool_id(&self) -> String {
        format!("mcp.{}.{}", self.server_name, self.info.name)
    }
}

#[async_trait]
impl Tool for McpTool {
    fn id(&self) -> &str {
        // Leak a stable string for the lifetime of this tool. This avoids
        // allocating on every call. The tool lives for the entire session.
        Box::leak(self.tool_id().into_boxed_str())
    }

    fn description(&self) -> &str {
        self.info
            .description
            .as_deref()
            .unwrap_or("MCP tool (no description)")
    }

    fn schema(&self) -> Value {
        self.info
            .input_schema
            .clone()
            .unwrap_or_else(|| json!({"type": "object"}))
    }

    fn permissions(&self) -> Permissions {
        // MCP tools are external; conservatively mark as network.
        Permissions {
            network: true,
            ..Permissions::NONE
        }
    }

    async fn invoke(&self, args: Value, _ctx: &Ctx) -> ToolResult {
        self.client
            .call_tool(&self.info.name, args)
            .await
            .map_err(|e| ToolError::Other(e.to_string()))
    }
}
