//! Episodic memory: one row per completed `forge do` run, including the
//! task description, a short summary of what happened, files the agent
//! touched, and a vector embedding of the task so we can retrieve
//! similar past runs at the start of a new task.
//!
//! Cosine similarity is computed in-process — fine up to ~10k episodes.
//! When a single repo accumulates more we'll either prune or swap in
//! sqlite-vss; both are mechanical and out of scope here.

use std::path::PathBuf;
use std::sync::Arc;

use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::store::{SqliteStore, StoreError};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    pub run_id: String,
    pub task: String,
    pub summary: String,
    pub embedding: Vec<f32>,
    pub embedding_model: String,
    pub files_touched: Vec<PathBuf>,
    pub success: bool,
    pub iterations: u32,
    pub tool_calls: u32,
    pub model: String,
    pub harness_version: String,
    pub created_at: i64,
}

/// Trait so the agent loop can swap in an in-memory implementation for
/// tests or a future remote store.
pub trait EpisodeStore: Send + Sync {
    fn insert(&self, episode: &Episode) -> Result<(), StoreError>;
    /// Returns top-K episodes most similar to `query`, paired with their
    /// cosine similarity. Skips entries whose `embedding_model` doesn't
    /// match `model_id` — different model = different vector space.
    fn search_similar(
        &self,
        query: &[f32],
        model_id: &str,
        k: usize,
        min_score: f32,
    ) -> Result<Vec<(Episode, f32)>, StoreError>;
    fn list_all(&self) -> Result<Vec<Episode>, StoreError>;
    fn forget(&self, run_id: &str) -> Result<bool, StoreError>;
    fn count(&self) -> Result<usize, StoreError>;
}

/// SQLite-backed `EpisodeStore`.
pub struct SqliteEpisodeStore {
    store: Arc<SqliteStore>,
}

impl SqliteEpisodeStore {
    pub fn new(store: Arc<SqliteStore>) -> Self {
        Self { store }
    }
}

fn embedding_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn embedding_from_bytes(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Standard cosine similarity. `a` and `b` should be the same length.
/// Returns 0.0 when either vector has zero magnitude.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 0.0 {
        0.0
    } else {
        dot / denom
    }
}

impl EpisodeStore for SqliteEpisodeStore {
    fn insert(&self, episode: &Episode) -> Result<(), StoreError> {
        let emb = embedding_to_bytes(&episode.embedding);
        let files =
            serde_json::to_string(&episode.files_touched).unwrap_or_else(|_| "[]".to_string());
        self.store.with_conn(|c| {
            c.execute(
                "INSERT OR REPLACE INTO episodes \
                 (run_id, task, summary, embedding, embedding_model, files_touched, \
                  success, iterations, tool_calls, model, harness_version, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                params![
                    episode.run_id,
                    episode.task,
                    episode.summary,
                    emb,
                    episode.embedding_model,
                    files,
                    episode.success as i64,
                    episode.iterations as i64,
                    episode.tool_calls as i64,
                    episode.model,
                    episode.harness_version,
                    episode.created_at,
                ],
            )?;
            Ok(())
        })?;
        Ok(())
    }

    fn search_similar(
        &self,
        query: &[f32],
        model_id: &str,
        k: usize,
        min_score: f32,
    ) -> Result<Vec<(Episode, f32)>, StoreError> {
        let all = self.list_all_filtered(Some(model_id))?;
        let mut scored: Vec<(Episode, f32)> = all
            .into_iter()
            .map(|e| {
                let s = cosine_similarity(query, &e.embedding);
                (e, s)
            })
            .filter(|(_, s)| *s >= min_score)
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        Ok(scored)
    }

    fn list_all(&self) -> Result<Vec<Episode>, StoreError> {
        self.list_all_filtered(None)
    }

    fn forget(&self, run_id: &str) -> Result<bool, StoreError> {
        let n = self
            .store
            .with_conn(|c| c.execute("DELETE FROM episodes WHERE run_id = ?1", params![run_id]))?;
        Ok(n > 0)
    }

    fn count(&self) -> Result<usize, StoreError> {
        let n: i64 = self
            .store
            .with_conn(|c| c.query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0)))?;
        Ok(n as usize)
    }
}

impl SqliteEpisodeStore {
    fn list_all_filtered(&self, model_id: Option<&str>) -> Result<Vec<Episode>, StoreError> {
        let mut out = Vec::new();
        self.store.with_conn(|c| {
            let sql = match model_id {
                Some(_) => "SELECT run_id, task, summary, embedding, embedding_model, files_touched, success, iterations, tool_calls, model, harness_version, created_at FROM episodes WHERE embedding_model = ?1 ORDER BY created_at DESC",
                None => "SELECT run_id, task, summary, embedding, embedding_model, files_touched, success, iterations, tool_calls, model, harness_version, created_at FROM episodes ORDER BY created_at DESC",
            };
            let mut stmt = c.prepare(sql)?;
            let mut rows = match model_id {
                Some(m) => stmt.query(params![m])?,
                None => stmt.query([])?,
            };
            while let Some(row) = rows.next()? {
                let emb_bytes: Vec<u8> = row.get(3)?;
                let files_json: String = row.get(5)?;
                let files: Vec<PathBuf> =
                    serde_json::from_str(&files_json).unwrap_or_default();
                let success_int: i64 = row.get(6)?;
                out.push(Episode {
                    run_id: row.get(0)?,
                    task: row.get(1)?,
                    summary: row.get(2)?,
                    embedding: embedding_from_bytes(&emb_bytes),
                    embedding_model: row.get(4)?,
                    files_touched: files,
                    success: success_int != 0,
                    iterations: row.get::<_, i64>(7)? as u32,
                    tool_calls: row.get::<_, i64>(8)? as u32,
                    model: row.get(9)?,
                    harness_version: row.get(10)?,
                    created_at: row.get(11)?,
                });
            }
            Ok(())
        })?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(run_id: &str, task: &str, emb: Vec<f32>) -> Episode {
        Episode {
            run_id: run_id.into(),
            task: task.into(),
            summary: format!("did {task}"),
            embedding: emb,
            embedding_model: "test".into(),
            files_touched: vec![PathBuf::from("src/lib.rs")],
            success: true,
            iterations: 3,
            tool_calls: 2,
            model: "model".into(),
            harness_version: "0.1.0".into(),
            created_at: 1700000000,
        }
    }

    #[test]
    fn round_trips_an_episode() {
        let store = Arc::new(SqliteStore::in_memory().unwrap());
        let s = SqliteEpisodeStore::new(store);
        s.insert(&ep("r1", "add greet", vec![1.0, 0.0, 0.0]))
            .unwrap();
        assert_eq!(s.count().unwrap(), 1);
        let all = s.list_all().unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].run_id, "r1");
        assert_eq!(all[0].embedding, vec![1.0, 0.0, 0.0]);
        assert_eq!(all[0].files_touched, vec![PathBuf::from("src/lib.rs")]);
        assert!(all[0].success);
    }

    #[test]
    fn insert_or_replace_dedups_on_run_id() {
        let store = Arc::new(SqliteStore::in_memory().unwrap());
        let s = SqliteEpisodeStore::new(store);
        s.insert(&ep("r1", "v1", vec![1.0, 0.0])).unwrap();
        s.insert(&ep("r1", "v2", vec![0.0, 1.0])).unwrap();
        assert_eq!(s.count().unwrap(), 1);
        let only = &s.list_all().unwrap()[0];
        assert_eq!(only.task, "v2");
    }

    #[test]
    fn forget_deletes_by_run_id() {
        let store = Arc::new(SqliteStore::in_memory().unwrap());
        let s = SqliteEpisodeStore::new(store);
        s.insert(&ep("r1", "a", vec![1.0, 0.0])).unwrap();
        s.insert(&ep("r2", "b", vec![0.0, 1.0])).unwrap();
        assert!(s.forget("r1").unwrap());
        assert!(!s.forget("nonexistent").unwrap());
        assert_eq!(s.count().unwrap(), 1);
    }

    #[test]
    fn cosine_similarity_basics() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert!((cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
        // Mismatched dimensions → 0.
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 0.0]), 0.0);
        // Zero vector → 0 (avoid NaN).
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn search_similar_ranks_by_cosine() {
        let store = Arc::new(SqliteStore::in_memory().unwrap());
        let s = SqliteEpisodeStore::new(store);
        s.insert(&ep("close", "x", vec![1.0, 0.0, 0.0])).unwrap();
        s.insert(&ep("mid", "y", vec![0.7, 0.7, 0.0])).unwrap();
        s.insert(&ep("far", "z", vec![0.0, 0.0, 1.0])).unwrap();
        let results = s.search_similar(&[1.0, 0.0, 0.0], "test", 3, 0.0).unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].0.run_id, "close");
        assert_eq!(results[1].0.run_id, "mid");
        assert_eq!(results[2].0.run_id, "far");
    }

    #[test]
    fn search_similar_respects_min_score() {
        let store = Arc::new(SqliteStore::in_memory().unwrap());
        let s = SqliteEpisodeStore::new(store);
        s.insert(&ep("close", "x", vec![1.0, 0.0])).unwrap();
        s.insert(&ep("far", "z", vec![0.0, 1.0])).unwrap();
        let r = s.search_similar(&[1.0, 0.0], "test", 5, 0.9).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0.run_id, "close");
    }

    #[test]
    fn search_similar_only_returns_matching_model() {
        let store = Arc::new(SqliteStore::in_memory().unwrap());
        let s = SqliteEpisodeStore::new(store);
        let mut a = ep("a", "x", vec![1.0, 0.0]);
        a.embedding_model = "model-a".into();
        s.insert(&a).unwrap();
        let mut b = ep("b", "y", vec![1.0, 0.0]);
        b.embedding_model = "model-b".into();
        s.insert(&b).unwrap();
        let r = s.search_similar(&[1.0, 0.0], "model-a", 5, 0.0).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0.run_id, "a");
    }

    #[test]
    fn embedding_round_trips_through_bytes() {
        let v = vec![0.1_f32, -0.2, 2.71, 1e-6, -1e6];
        let b = embedding_to_bytes(&v);
        let back = embedding_from_bytes(&b);
        for (a, c) in v.iter().zip(back.iter()) {
            assert!((a - c).abs() < 1e-6);
        }
    }
}
