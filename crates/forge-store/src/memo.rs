//! `MemoTool<T>` — content-addressed memoization wrapper around any
//! `forge_tools::Tool`. The inner tool decides whether it's cacheable via
//! its `cache_key` method; `None` short-circuits to a normal invocation.

use std::sync::Arc;

use async_trait::async_trait;
use forge_tools::{Ctx, Permissions, Tool, ToolResult};
use serde_json::Value;
use tracing::trace;

use crate::cache::ToolCache;

pub struct MemoTool {
    inner: Arc<dyn Tool>,
    cache: Arc<dyn ToolCache>,
}

impl MemoTool {
    pub fn new(inner: Arc<dyn Tool>, cache: Arc<dyn ToolCache>) -> Self {
        Self { inner, cache }
    }
}

#[async_trait]
impl Tool for MemoTool {
    fn id(&self) -> &str {
        self.inner.id()
    }
    fn description(&self) -> &str {
        self.inner.description()
    }
    fn schema(&self) -> Value {
        self.inner.schema()
    }
    fn permissions(&self) -> Permissions {
        self.inner.permissions()
    }

    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let key = match self.inner.cache_key(&args, ctx).await {
            Some(k) => k,
            None => return self.inner.invoke(args, ctx).await,
        };

        match self.cache.get(&key) {
            Ok(Some(bytes)) => match serde_json::from_slice::<Value>(&bytes) {
                Ok(v) => {
                    trace!(tool = self.inner.id(), "memo hit");
                    return Ok(v);
                }
                Err(e) => {
                    // Corrupt cache row: log and fall through to recompute.
                    tracing::warn!(tool = self.inner.id(), err = %e, "memo decode failed");
                }
            },
            Ok(None) => trace!(tool = self.inner.id(), "memo miss"),
            Err(e) => {
                tracing::warn!(tool = self.inner.id(), err = %e, "memo lookup failed");
            }
        }

        let result = self.inner.invoke(args, ctx).await?;
        match serde_json::to_vec(&result) {
            Ok(bytes) => {
                if let Err(e) = self.cache.put(&key, &bytes) {
                    tracing::warn!(tool = self.inner.id(), err = %e, "memo put failed");
                }
            }
            Err(e) => {
                tracing::warn!(tool = self.inner.id(), err = %e, "memo serialize failed");
            }
        }
        Ok(result)
    }

    async fn cache_key(&self, args: &Value, ctx: &Ctx) -> Option<Vec<u8>> {
        // Pass through so chained MemoTools wouldn't double-cache (we don't
        // chain in practice, but this keeps semantics clean).
        self.inner.cache_key(args, ctx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::InMemoryCache;
    use forge_tools::ToolError;
    use serde_json::json;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct CountingTool {
        id: &'static str,
        cacheable: bool,
        calls: AtomicU32,
    }

    impl CountingTool {
        fn new(id: &'static str, cacheable: bool) -> Self {
            Self {
                id,
                cacheable,
                calls: AtomicU32::new(0),
            }
        }
        fn calls(&self) -> u32 {
            self.calls.load(Ordering::Relaxed)
        }
    }

    #[async_trait]
    impl Tool for CountingTool {
        fn id(&self) -> &str {
            self.id
        }
        fn description(&self) -> &str {
            "counting"
        }
        fn schema(&self) -> Value {
            json!({"type": "object"})
        }
        fn permissions(&self) -> Permissions {
            Permissions::NONE
        }
        async fn invoke(&self, args: Value, _ctx: &Ctx) -> ToolResult {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(json!({"echo": args, "call_n": self.calls.load(Ordering::Relaxed)}))
        }
        async fn cache_key(&self, args: &Value, _ctx: &Ctx) -> Option<Vec<u8>> {
            if !self.cacheable {
                return None;
            }
            Some(format!("{}::{}", self.id, args).into_bytes())
        }
    }

    fn ctx() -> Ctx {
        Ctx::new(std::env::temp_dir())
    }

    #[tokio::test]
    async fn second_call_with_same_args_hits_cache() {
        let inner = Arc::new(CountingTool::new("t", true));
        let cache: Arc<dyn ToolCache> = Arc::new(InMemoryCache::new());
        let memo = MemoTool::new(inner.clone(), cache.clone());

        let a = memo.invoke(json!({"x": 1}), &ctx()).await.unwrap();
        let b = memo.invoke(json!({"x": 1}), &ctx()).await.unwrap();
        assert_eq!(a, b);
        // Inner only ran once; the second call came from cache.
        assert_eq!(inner.calls(), 1);
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
    }

    #[tokio::test]
    async fn distinct_args_miss_independently() {
        let inner = Arc::new(CountingTool::new("t", true));
        let cache: Arc<dyn ToolCache> = Arc::new(InMemoryCache::new());
        let memo = MemoTool::new(inner.clone(), cache.clone());

        memo.invoke(json!({"x": 1}), &ctx()).await.unwrap();
        memo.invoke(json!({"x": 2}), &ctx()).await.unwrap();
        assert_eq!(inner.calls(), 2);
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 2);
    }

    #[tokio::test]
    async fn non_cacheable_tool_always_calls_inner() {
        let inner = Arc::new(CountingTool::new("t", false));
        let cache: Arc<dyn ToolCache> = Arc::new(InMemoryCache::new());
        let memo = MemoTool::new(inner.clone(), cache.clone());

        memo.invoke(json!({"x": 1}), &ctx()).await.unwrap();
        memo.invoke(json!({"x": 1}), &ctx()).await.unwrap();
        assert_eq!(inner.calls(), 2);
        // Stats untouched since cache_key returned None — we never asked.
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 0);
    }

    #[tokio::test]
    async fn inner_error_is_not_cached() {
        struct Failing;
        #[async_trait]
        impl Tool for Failing {
            fn id(&self) -> &str {
                "fail"
            }
            fn description(&self) -> &str {
                ""
            }
            fn schema(&self) -> Value {
                json!({})
            }
            fn permissions(&self) -> Permissions {
                Permissions::NONE
            }
            async fn invoke(&self, _: Value, _: &Ctx) -> ToolResult {
                Err(ToolError::Other("nope".into()))
            }
            async fn cache_key(&self, _: &Value, _: &Ctx) -> Option<Vec<u8>> {
                Some(b"k".to_vec())
            }
        }
        let cache: Arc<dyn ToolCache> = Arc::new(InMemoryCache::new());
        let memo = MemoTool::new(Arc::new(Failing), cache.clone());
        let _ = memo.invoke(json!({}), &ctx()).await.unwrap_err();
        // Nothing should have been stored.
        let stats = cache.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 0);
    }
}
