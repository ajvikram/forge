//! Tool router: dispatches a tool call by `id` to a registered
//! `Box<dyn Tool>`. Permission enforcement is a stub for M0 — every
//! registered tool is enabled. The disabled-set is exposed so M1's Policy
//! Enforcer can use the same plumbing.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde_json::Value;

use forge_tools::{Ctx, Tool, ToolError, ToolResult};

#[derive(Default)]
pub struct ToolRouter {
    tools: HashMap<String, Arc<dyn Tool>>,
    disabled: HashSet<String>,
}

impl ToolRouter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a tool. Overwrites any existing registration with the same id.
    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        let id = tool.id().to_string();
        self.tools.insert(id, tool);
    }

    /// Disable a tool by id. Subsequent calls return `ToolError::Disabled`.
    /// The disabled set persists even if a tool is later re-registered.
    pub fn disable(&mut self, id: &str) {
        self.disabled.insert(id.to_string());
    }

    pub fn enable(&mut self, id: &str) {
        self.disabled.remove(id);
    }

    pub fn ids(&self) -> Vec<&str> {
        self.tools.keys().map(String::as_str).collect()
    }

    /// Look up a tool's metadata (description/schema/permissions) for the
    /// LLM tool catalog without invoking it.
    pub fn get(&self, id: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(id)
    }

    pub async fn invoke(&self, id: &str, args: Value, ctx: &Ctx) -> ToolResult {
        if self.disabled.contains(id) {
            return Err(ToolError::Disabled(id.to_string()));
        }
        let tool = self
            .tools
            .get(id)
            .ok_or_else(|| ToolError::NotFound(id.to_string()))?
            .clone();
        tool.invoke(args, ctx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use forge_tools::Permissions;
    use serde_json::json;

    struct Echo;

    #[async_trait]
    impl Tool for Echo {
        fn id(&self) -> &str {
            "test.echo"
        }
        fn description(&self) -> &str {
            "Echo the args back."
        }
        fn schema(&self) -> Value {
            json!({"type": "object"})
        }
        fn permissions(&self) -> Permissions {
            Permissions::NONE
        }
        async fn invoke(&self, args: Value, _ctx: &Ctx) -> ToolResult {
            Ok(args)
        }
    }

    fn ctx() -> Ctx {
        Ctx::new(std::env::temp_dir())
    }

    #[tokio::test]
    async fn dispatches_to_registered_tool() {
        let mut router = ToolRouter::new();
        router.register(Arc::new(Echo));
        let out = router
            .invoke("test.echo", json!({"hi": 1}), &ctx())
            .await
            .unwrap();
        assert_eq!(out, json!({"hi": 1}));
    }

    #[tokio::test]
    async fn unknown_id_returns_not_found() {
        let router = ToolRouter::new();
        let err = router.invoke("nope", json!({}), &ctx()).await.unwrap_err();
        assert!(matches!(err, ToolError::NotFound(_)));
    }

    #[tokio::test]
    async fn disabled_tool_returns_disabled_error() {
        let mut router = ToolRouter::new();
        router.register(Arc::new(Echo));
        router.disable("test.echo");
        let err = router
            .invoke("test.echo", json!({}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Disabled(id) if id == "test.echo"));
    }

    #[tokio::test]
    async fn enable_re_allows_previously_disabled_tool() {
        let mut router = ToolRouter::new();
        router.register(Arc::new(Echo));
        router.disable("test.echo");
        router.enable("test.echo");
        let out = router.invoke("test.echo", json!({"a": 1}), &ctx()).await;
        assert!(out.is_ok());
    }

    #[test]
    fn ids_lists_registered_tools() {
        let mut router = ToolRouter::new();
        router.register(Arc::new(Echo));
        assert_eq!(router.ids(), vec!["test.echo"]);
    }
}
