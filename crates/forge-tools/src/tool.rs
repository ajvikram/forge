//! The `Tool` trait and the supporting `Ctx`, `Permissions`, and `ToolError`
//! types. The trait is intentionally minimal — it's the same shape that the
//! LLM sees as a "function" in tool-call schemas.

use std::path::PathBuf;

use async_trait::async_trait;
use schemars::{schema_for as schemars_schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub type ToolResult = Result<Value, ToolError>;

#[async_trait]
pub trait Tool: Send + Sync {
    /// Stable identifier. Must be a valid JSON-RPC-style name (e.g. `fs.read`).
    fn id(&self) -> &str;

    /// Human-readable description shown to the LLM.
    fn description(&self) -> &str;

    /// JSON Schema describing the `args` parameter accepted by `invoke`.
    fn schema(&self) -> Value;

    /// Capability flags. The router consults these when permission enforcement
    /// goes live in M1.
    fn permissions(&self) -> Permissions;

    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult;

    /// Content-addressed cache key for this invocation. Returning `None`
    /// (the default) disables caching. Tools that override this must
    /// include enough state in the key that the cached output is provably
    /// identical to a re-run — for `fs.read` that's `path + mtime + size`.
    async fn cache_key(&self, _args: &Value, _ctx: &Ctx) -> Option<Vec<u8>> {
        None
    }
}

/// Per-invocation context handed to every tool.
#[derive(Debug, Clone)]
pub struct Ctx {
    /// Filesystem boundary: tools refuse to touch paths outside this root.
    pub repo_root: PathBuf,
}

impl Ctx {
    pub fn new(repo_root: PathBuf) -> Self {
        Self { repo_root }
    }
}

/// What capabilities a tool requires. M0 doesn't enforce these (the router
/// runs in stub mode), but tools declare them so M1's Policy Enforcer has
/// something to check against.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Permissions {
    pub fs_read: bool,
    pub fs_write: bool,
    pub shell: bool,
    pub network: bool,
}

impl Permissions {
    pub const NONE: Self = Self {
        fs_read: false,
        fs_write: false,
        shell: false,
        network: false,
    };

    pub fn fs_read() -> Self {
        Self {
            fs_read: true,
            ..Self::NONE
        }
    }
    pub fn fs_write() -> Self {
        Self {
            fs_read: true,
            fs_write: true,
            ..Self::NONE
        }
    }
    pub fn shell() -> Self {
        Self {
            shell: true,
            fs_read: true,
            ..Self::NONE
        }
    }
}

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("tool not found: {0}")]
    NotFound(String),
    #[error("tool {0} is disabled")]
    Disabled(String),
    #[error("invalid arguments for tool {tool}: {detail}")]
    InvalidArgs { tool: String, detail: String },
    #[error("path {path} escapes repo root")]
    PathEscape { path: String },
    #[error("io error in tool {tool}: {source}")]
    Io {
        tool: String,
        #[source]
        source: std::io::Error,
    },
    #[error("shell command {cmd} not allowed")]
    NotAllowed { cmd: String },
    #[error("tool {tool} timed out after {seconds}s")]
    Timeout { tool: String, seconds: u64 },
    #[error("{0}")]
    Other(String),
}

/// Helper: build a JSON Schema for a type that derives `schemars::JsonSchema`.
pub fn schema_for<T: JsonSchema>() -> Value {
    serde_json::to_value(schemars_schema_for!(T)).expect("schemars output is always valid JSON")
}
