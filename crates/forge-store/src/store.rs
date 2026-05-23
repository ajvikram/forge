//! `SqliteStore` — the single source of persistent state for a Forge repo.
//!
//! Schema is versioned via a one-row `schema_version` table; migrations run
//! at `open()`. M1 W1 only ships v1 (just `tool_cache`); later weeks add
//! `episodes`, `checkpoints`, `test_results` via additive migrations.

use std::path::Path;
use std::sync::Mutex;

use rusqlite::{params, Connection, OptionalExtension};
use thiserror::Error;
use tracing::debug;

/// Bump when a migration is added.
pub const CURRENT_SCHEMA_VERSION: i64 = 2;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("schema downgrade refused: db at v{db}, binary at v{bin}")]
    DowngradeRefused { db: i64, bin: i64 },
    #[error("cache mutex poisoned")]
    Poisoned,
}

/// Thread-safe handle around a SQLite connection. Methods are synchronous —
/// SQLite calls are microsecond-scale, so the simpler `Mutex<Connection>`
/// model beats `tokio::sync` for this workload.
pub struct SqliteStore {
    conn: Mutex<Connection>,
}

impl std::fmt::Debug for SqliteStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteStore").finish_non_exhaustive()
    }
}

impl SqliteStore {
    /// Open or create the store at `path`. Parent dir must exist. Runs any
    /// pending migrations and refuses to open a DB newer than the binary.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let conn = Connection::open(path.as_ref())?;
        Self::from_conn(conn)
    }

    /// In-memory store, useful for tests.
    pub fn in_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory()?;
        Self::from_conn(conn)
    }

    fn from_conn(mut conn: Connection) -> Result<Self, StoreError> {
        // pragmas: WAL gets us cheap concurrent reads; foreign_keys for hygiene
        conn.pragma_update(None, "journal_mode", "WAL").ok();
        conn.pragma_update(None, "foreign_keys", true)?;
        migrate(&mut conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Run `f` with an exclusive borrow of the connection. Internal helper.
    pub(crate) fn with_conn<R>(
        &self,
        f: impl FnOnce(&Connection) -> Result<R, rusqlite::Error>,
    ) -> Result<R, StoreError> {
        let guard = self.conn.lock().map_err(|_| StoreError::Poisoned)?;
        Ok(f(&guard)?)
    }
}

fn migrate(conn: &mut Connection) -> Result<(), StoreError> {
    conn.execute_batch("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);")?;
    let current: Option<i64> = conn
        .query_row("SELECT version FROM schema_version LIMIT 1", [], |row| {
            row.get(0)
        })
        .optional()?;

    let current = match current {
        Some(v) if v > CURRENT_SCHEMA_VERSION => {
            return Err(StoreError::DowngradeRefused {
                db: v,
                bin: CURRENT_SCHEMA_VERSION,
            });
        }
        Some(v) => v,
        None => {
            conn.execute(
                "INSERT INTO schema_version (version) VALUES (?1)",
                params![0i64],
            )?;
            0
        }
    };

    let tx = conn.transaction()?;
    for v in (current + 1)..=CURRENT_SCHEMA_VERSION {
        debug!(target_version = v, "applying migration");
        apply_migration(&tx, v)?;
        tx.execute("UPDATE schema_version SET version = ?1", params![v])?;
    }
    tx.commit()?;
    Ok(())
}

fn apply_migration(tx: &rusqlite::Transaction, version: i64) -> Result<(), StoreError> {
    match version {
        1 => {
            tx.execute_batch(
                r#"
                CREATE TABLE tool_cache (
                    key        BLOB    PRIMARY KEY,
                    output     BLOB    NOT NULL,
                    created_at INTEGER NOT NULL,
                    hits       INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX idx_tool_cache_created_at ON tool_cache (created_at);
                "#,
            )?;
            Ok(())
        }
        2 => {
            tx.execute_batch(
                r#"
                CREATE TABLE episodes (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id          TEXT    NOT NULL UNIQUE,
                    task            TEXT    NOT NULL,
                    summary         TEXT    NOT NULL,
                    embedding       BLOB    NOT NULL,
                    embedding_model TEXT    NOT NULL,
                    files_touched   TEXT    NOT NULL,
                    success         INTEGER NOT NULL,
                    iterations      INTEGER NOT NULL,
                    tool_calls      INTEGER NOT NULL,
                    model           TEXT    NOT NULL,
                    harness_version TEXT    NOT NULL,
                    created_at      INTEGER NOT NULL
                );
                CREATE INDEX idx_episodes_created_at ON episodes (created_at);
                CREATE INDEX idx_episodes_success ON episodes (success);
                CREATE INDEX idx_episodes_embedding_model ON episodes (embedding_model);
                "#,
            )?;
            Ok(())
        }
        v => panic!("no migration registered for v{v} — bump CURRENT_SCHEMA_VERSION carefully"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_memory_open_passes_migrations() {
        let store = SqliteStore::in_memory().unwrap();
        let v: i64 = store
            .with_conn(|c| c.query_row("SELECT version FROM schema_version", [], |r| r.get(0)))
            .unwrap();
        assert_eq!(v, CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn tool_cache_table_exists_after_open() {
        let store = SqliteStore::in_memory().unwrap();
        let names: Vec<String> = store
            .with_conn(|c| {
                let mut stmt =
                    c.prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")?;
                let rows: rusqlite::Result<Vec<String>> =
                    stmt.query_map([], |row| row.get(0))?.collect();
                rows
            })
            .unwrap();
        assert!(names.contains(&"tool_cache".to_string()));
        assert!(names.contains(&"schema_version".to_string()));
    }

    #[test]
    fn migrations_are_idempotent_across_reopens() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memory.db");
        {
            let _store = SqliteStore::open(&path).unwrap();
        }
        let store = SqliteStore::open(&path).unwrap();
        let v: i64 = store
            .with_conn(|c| c.query_row("SELECT version FROM schema_version", [], |r| r.get(0)))
            .unwrap();
        assert_eq!(v, CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn refuses_to_open_db_from_future_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memory.db");
        // Hand-craft a "future" DB.
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE schema_version (version INTEGER); INSERT INTO schema_version (version) VALUES (999);",
        )
        .unwrap();
        drop(conn);
        let err = SqliteStore::open(&path).unwrap_err();
        assert!(matches!(err, StoreError::DowngradeRefused { .. }));
    }
}
