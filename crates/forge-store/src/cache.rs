//! Content-addressed cache for tool outputs.
//!
//! Keys are opaque `&[u8]` — the producer (a `Tool`'s `cache_key` method)
//! decides what to fingerprint. Values are arbitrary bytes; callers
//! serialize/deserialize themselves (we store `serde_json::Value` bytes for
//! M1, but the trait doesn't care).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use rusqlite::params;

use crate::store::{SqliteStore, StoreError};

#[derive(Debug, Default, Clone)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
}

pub trait ToolCache: Send + Sync {
    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, StoreError>;
    fn put(&self, key: &[u8], value: &[u8]) -> Result<(), StoreError>;
    fn stats(&self) -> CacheStats;
}

#[derive(Default)]
struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
}

impl Counters {
    fn snapshot(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }
}

/// SQLite-backed `ToolCache`. Holds an `Arc<SqliteStore>` so it can be
/// shared between the router and other consumers.
pub struct SqliteCache {
    store: Arc<SqliteStore>,
    counters: Counters,
}

impl SqliteCache {
    pub fn new(store: Arc<SqliteStore>) -> Self {
        Self {
            store,
            counters: Counters::default(),
        }
    }
}

impl ToolCache for SqliteCache {
    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, StoreError> {
        let out: Option<Vec<u8>> = self.store.with_conn(|c| {
            let mut stmt = c.prepare_cached("SELECT output FROM tool_cache WHERE key = ?1")?;
            stmt.query_row(params![key], |row| row.get::<_, Vec<u8>>(0))
                .map(Some)
                .or_else(|e| match e {
                    rusqlite::Error::QueryReturnedNoRows => Ok(None),
                    other => Err(other),
                })
        })?;
        if out.is_some() {
            self.counters.hits.fetch_add(1, Ordering::Relaxed);
            self.store
                .with_conn(|c| {
                    c.execute(
                        "UPDATE tool_cache SET hits = hits + 1 WHERE key = ?1",
                        params![key],
                    )
                })
                .ok();
        } else {
            self.counters.misses.fetch_add(1, Ordering::Relaxed);
        }
        Ok(out)
    }

    fn put(&self, key: &[u8], value: &[u8]) -> Result<(), StoreError> {
        let ts = now_secs();
        self.store.with_conn(|c| {
            c.execute(
                "INSERT OR REPLACE INTO tool_cache (key, output, created_at, hits) \
                 VALUES (?1, ?2, ?3, COALESCE((SELECT hits FROM tool_cache WHERE key = ?1), 0))",
                params![key, value, ts],
            )?;
            Ok(())
        })?;
        Ok(())
    }

    fn stats(&self) -> CacheStats {
        self.counters.snapshot()
    }
}

/// Process-local cache. Useful for tests and short-lived processes that
/// don't need persistence. **Not** durable across runs.
pub struct InMemoryCache {
    inner: std::sync::Mutex<std::collections::HashMap<Vec<u8>, Vec<u8>>>,
    counters: Counters,
}

impl Default for InMemoryCache {
    fn default() -> Self {
        Self {
            inner: std::sync::Mutex::new(std::collections::HashMap::new()),
            counters: Counters::default(),
        }
    }
}

impl InMemoryCache {
    pub fn new() -> Self {
        Self::default()
    }
}

impl ToolCache for InMemoryCache {
    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, StoreError> {
        let g = self.inner.lock().map_err(|_| StoreError::Poisoned)?;
        let out = g.get(key).cloned();
        if out.is_some() {
            self.counters.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.counters.misses.fetch_add(1, Ordering::Relaxed);
        }
        Ok(out)
    }

    fn put(&self, key: &[u8], value: &[u8]) -> Result<(), StoreError> {
        let mut g = self.inner.lock().map_err(|_| StoreError::Poisoned)?;
        g.insert(key.to_vec(), value.to_vec());
        Ok(())
    }

    fn stats(&self) -> CacheStats {
        self.counters.snapshot()
    }
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_cache_round_trips() {
        let store = Arc::new(SqliteStore::in_memory().unwrap());
        let cache = SqliteCache::new(store);
        assert_eq!(cache.get(b"k").unwrap(), None);
        cache.put(b"k", b"v").unwrap();
        assert_eq!(cache.get(b"k").unwrap().as_deref(), Some(b"v".as_slice()));

        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
    }

    #[test]
    fn sqlite_cache_overwrites_value() {
        let store = Arc::new(SqliteStore::in_memory().unwrap());
        let cache = SqliteCache::new(store);
        cache.put(b"k", b"v1").unwrap();
        cache.put(b"k", b"v2").unwrap();
        assert_eq!(cache.get(b"k").unwrap().as_deref(), Some(b"v2".as_slice()));
    }

    #[test]
    fn sqlite_cache_increments_hits_column() {
        let store = Arc::new(SqliteStore::in_memory().unwrap());
        let cache = SqliteCache::new(store.clone());
        cache.put(b"k", b"v").unwrap();
        cache.get(b"k").unwrap();
        cache.get(b"k").unwrap();
        let hits: i64 = store
            .with_conn(|c| {
                c.query_row(
                    "SELECT hits FROM tool_cache WHERE key = ?1",
                    params![b"k".as_slice()],
                    |r| r.get(0),
                )
            })
            .unwrap();
        assert_eq!(hits, 2);
    }

    #[test]
    fn in_memory_cache_round_trips() {
        let cache = InMemoryCache::new();
        assert_eq!(cache.get(b"k").unwrap(), None);
        cache.put(b"k", b"v").unwrap();
        assert_eq!(cache.get(b"k").unwrap().as_deref(), Some(b"v".as_slice()));
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
    }
}
