//! Persistent state for Forge: tool-result cache (M1 W1), episodes,
//! checkpoints, and test-result memoization (M1 W2–4).
//!
//! Everything lives in one SQLite file at `<repo>/.forge/memory.db` so a
//! repo's agent state is self-contained — copy the repo, copy the memory.

mod cache;
mod episodes;
mod memo;
mod store;

pub use cache::{CacheStats, InMemoryCache, SqliteCache, ToolCache};
pub use episodes::{cosine_similarity, Episode, EpisodeStore, SqliteEpisodeStore};
pub use memo::MemoTool;
pub use store::{SqliteStore, StoreError, CURRENT_SCHEMA_VERSION};
