//! Error types for the MCP client.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum McpError {
    #[error("failed to spawn MCP server '{server}': {source}")]
    Spawn {
        server: String,
        #[source]
        source: std::io::Error,
    },

    #[error("MCP protocol error from '{server}': {detail}")]
    Protocol { server: String, detail: String },

    #[error("MCP I/O error with '{server}': {source}")]
    Io {
        server: String,
        #[source]
        source: std::io::Error,
    },

    #[error("MCP request to '{server}' timed out ({method})")]
    Timeout { server: String, method: String },

    #[error("MCP tool '{tool}' on '{server}' returned error: {detail}")]
    ToolError {
        server: String,
        tool: String,
        detail: String,
    },
}
