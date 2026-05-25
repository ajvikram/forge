//! Filesystem tools: `fs.read`, `fs.write`, `fs.list`, `fs.grep`. All paths
//! are canonicalized and checked against `Ctx::repo_root` before any IO.
//!
//! For M0 these are intentionally simple — no test-first invariant on
//! `fs.write` (that's PE1, lands in M1).

use std::path::{Path, PathBuf};
use std::process::Stdio;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::process::Command;
use which::which;

use crate::tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

#[derive(Debug, Deserialize, JsonSchema)]
struct ReadArgs {
    path: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct WriteArgs {
    path: String,
    content: String,
    /// Acknowledge an intentional content reduction. Required when the
    /// new content would shrink an existing file's bytes by more than
    /// the configured threshold — guards against the small-model failure
    /// where a single-line addition is emitted as a full-file overwrite
    /// that silently drops every unrelated symbol.
    #[serde(default)]
    replace: bool,
}

/// Existing file is "substantial" enough to apply the shrinkage guard.
/// Below this, full overwrites are normal (boilerplate, lockfile fixtures,
/// empty placeholder files, etc.).
const SHRINK_GUARD_MIN_EXISTING_BYTES: u64 = 200;
/// If the new content is below `existing.len() * SHRINK_GUARD_RATIO`, we
/// require an explicit `replace: true` from the caller. 0.5 = "must keep
/// at least half the bytes, or own the deletion".
const SHRINK_GUARD_RATIO: f64 = 0.5;

#[derive(Debug, Deserialize, JsonSchema)]
struct ListArgs {
    path: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GrepArgs {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
}

#[derive(Debug, Serialize)]
struct ListEntry {
    name: String,
    kind: &'static str,
}

pub struct FsRead;

#[async_trait]
impl Tool for FsRead {
    fn id(&self) -> &str {
        "fs.read"
    }
    fn description(&self) -> &str {
        "Read the full contents of a UTF-8 text file inside the repo."
    }
    fn schema(&self) -> Value {
        schema_for::<ReadArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::fs_read()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: ReadArgs = decode_args(self.id(), args)?;
        let path = resolve_path(&ctx.repo_root, &args.path)?;
        let content = tokio::fs::read_to_string(&path)
            .await
            .map_err(|source| ToolError::Io {
                tool: self.id().to_string(),
                source,
            })?;
        Ok(json!({ "path": rel_or_abs(&ctx.repo_root, &path), "content": content }))
    }

    async fn cache_key(&self, args: &Value, ctx: &Ctx) -> Option<Vec<u8>> {
        let path_str = args.get("path")?.as_str()?;
        let resolved = resolve_path(&ctx.repo_root, path_str).ok()?;
        Some(file_fingerprint(self.id(), &resolved))
    }
}

pub struct FsWrite;

#[async_trait]
impl Tool for FsWrite {
    fn id(&self) -> &str {
        "fs.write"
    }
    fn description(&self) -> &str {
        "Create or overwrite a file inside the repo with UTF-8 text content."
    }
    fn schema(&self) -> Value {
        schema_for::<WriteArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::fs_write()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let mut args: WriteArgs = decode_args(self.id(), args)?;

        // Some models (notably Gemma 4) wrap the content string in Rust raw
        // string syntax `r#"..."#`. Strip that wrapper — the JSON string
        // value is already the literal content, not Rust source code.
        args.content = strip_raw_string_wrapper(args.content);

        // Syntax fuse: catch broken Rust / Python before it lands on disk.
        // Saves a wasted `cargo build` cycle when the agent invents a typo.
        if let Some(lang) = forge_ast::Language::from_path(Path::new(&args.path)) {
            if let Err(e) = forge_ast::validate_syntax(lang, &args.content) {
                return Err(ToolError::InvalidArgs {
                    tool: self.id().to_string(),
                    detail: format!("refusing to write syntactically invalid source: {e}"),
                });
            }
        }

        let path = resolve_for_write(&ctx.repo_root, &args.path)?;

        // Content-loss guard. If the file exists, has substantial content,
        // and the new content would shrink it past the threshold, refuse
        // unless the caller explicitly set `replace: true`. The error
        // points the model at fs.patch — the right tool for additions.
        if !args.replace {
            if let Ok(meta) = tokio::fs::metadata(&path).await {
                if meta.is_file() {
                    let existing_bytes = meta.len();
                    let new_bytes = args.content.len() as u64;
                    if existing_bytes >= SHRINK_GUARD_MIN_EXISTING_BYTES
                        && (new_bytes as f64) < (existing_bytes as f64) * SHRINK_GUARD_RATIO
                    {
                        return Err(ToolError::InvalidArgs {
                            tool: self.id().to_string(),
                            detail: format!(
                                "refusing to shrink existing file '{}' from {} to {} bytes \
                                 (>{}% reduction). Use fs.patch for additions/edits, or pass \
                                 replace=true to acknowledge an intentional rewrite.",
                                args.path,
                                existing_bytes,
                                new_bytes,
                                ((1.0 - SHRINK_GUARD_RATIO) * 100.0) as u32,
                            ),
                        });
                    }
                }
            }
        }

        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|source| ToolError::Io {
                    tool: self.id().to_string(),
                    source,
                })?;
        }
        tokio::fs::write(&path, args.content.as_bytes())
            .await
            .map_err(|source| ToolError::Io {
                tool: self.id().to_string(),
                source,
            })?;
        Ok(json!({
            "path": rel_or_abs(&ctx.repo_root, &path),
            "bytes_written": args.content.len(),
        }))
    }
}

pub struct FsPatch;

#[derive(Debug, Deserialize, JsonSchema)]
struct PatchArgs {
    /// Path to the file to patch (relative to repo root).
    path: String,
    /// Array of search-and-replace operations. Each must have `old` and `new`.
    patches: Vec<PatchOp>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PatchOp {
    /// Exact text to find in the file.
    old: String,
    /// Replacement text.
    new: String,
}

#[async_trait]
impl Tool for FsPatch {
    fn id(&self) -> &str {
        "fs.patch"
    }
    fn description(&self) -> &str {
        "Apply search-and-replace patches to an existing file. Each patch \
         specifies an `old` string (must match exactly once) and its `new` \
         replacement. Much cheaper than fs.write for small edits to large files."
    }
    fn schema(&self) -> Value {
        schema_for::<PatchArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::fs_write()
    }

    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: PatchArgs = decode_args(self.id(), args)?;
        if args.patches.is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: self.id().to_string(),
                detail: "patches array must not be empty".into(),
            });
        }

        let path = resolve_path(&ctx.repo_root, &args.path)?;
        let mut content =
            tokio::fs::read_to_string(&path)
                .await
                .map_err(|source| ToolError::Io {
                    tool: self.id().to_string(),
                    source,
                })?;

        let mut applied = 0;
        for (i, patch) in args.patches.iter().enumerate() {
            let count = content.matches(&patch.old).count();
            if count == 0 {
                return Err(ToolError::InvalidArgs {
                    tool: self.id().to_string(),
                    detail: format!(
                        "patch[{i}]: `old` text not found in {}. \
                         The `old` string must match the file content EXACTLY \
                         (including whitespace and newlines). If you are adding \
                         entirely new code, use fs.write instead of fs.patch.",
                        rel_or_abs(&ctx.repo_root, &path)
                    ),
                });
            }
            if count > 1 {
                return Err(ToolError::InvalidArgs {
                    tool: self.id().to_string(),
                    detail: format!(
                        "patch[{i}]: `old` text matches {count} times (must be unique)",
                    ),
                });
            }
            content = content.replacen(&patch.old, &patch.new, 1);
            applied += 1;
        }

        // Syntax fuse: validate after all patches are applied.
        if let Some(lang) = forge_ast::Language::from_path(&path) {
            if let Err(e) = forge_ast::validate_syntax(lang, &content) {
                return Err(ToolError::InvalidArgs {
                    tool: self.id().to_string(),
                    detail: format!("refusing to write syntactically invalid patch result: {e}"),
                });
            }
        }

        tokio::fs::write(&path, content.as_bytes())
            .await
            .map_err(|source| ToolError::Io {
                tool: self.id().to_string(),
                source,
            })?;

        Ok(json!({
            "path": rel_or_abs(&ctx.repo_root, &path),
            "patches_applied": applied,
        }))
    }
}

pub struct FsList;

#[async_trait]
impl Tool for FsList {
    fn id(&self) -> &str {
        "fs.list"
    }
    fn description(&self) -> &str {
        "List directory entries (non-recursive)."
    }
    fn schema(&self) -> Value {
        schema_for::<ListArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::fs_read()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: ListArgs = decode_args(self.id(), args)?;
        let path = resolve_path(&ctx.repo_root, &args.path)?;
        let mut read_dir = tokio::fs::read_dir(&path)
            .await
            .map_err(|source| ToolError::Io {
                tool: self.id().to_string(),
                source,
            })?;
        let mut entries = Vec::new();
        while let Some(entry) = read_dir
            .next_entry()
            .await
            .map_err(|source| ToolError::Io {
                tool: self.id().to_string(),
                source,
            })?
        {
            let ftype = entry.file_type().await.ok();
            let kind = match ftype {
                Some(t) if t.is_dir() => "dir",
                Some(t) if t.is_file() => "file",
                Some(t) if t.is_symlink() => "symlink",
                _ => "other",
            };
            entries.push(ListEntry {
                name: entry.file_name().to_string_lossy().into_owned(),
                kind,
            });
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(json!({
            "path": rel_or_abs(&ctx.repo_root, &path),
            "entries": entries
                .iter()
                .map(|e| json!({ "name": e.name, "kind": e.kind }))
                .collect::<Vec<_>>(),
        }))
    }

    async fn cache_key(&self, args: &Value, ctx: &Ctx) -> Option<Vec<u8>> {
        let path_str = args.get("path")?.as_str()?;
        let resolved = resolve_path(&ctx.repo_root, path_str).ok()?;
        Some(dir_fingerprint(self.id(), &resolved))
    }
}

pub struct FsGrep;

#[async_trait]
impl Tool for FsGrep {
    fn id(&self) -> &str {
        "fs.grep"
    }
    fn description(&self) -> &str {
        "Search for a regex pattern under a path (or the repo root) using ripgrep."
    }
    fn schema(&self) -> Value {
        schema_for::<GrepArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::fs_read()
    }
    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: GrepArgs = decode_args(self.id(), args)?;
        let rg = which("rg").map_err(|_| {
            ToolError::Other(
                "ripgrep ('rg') not found in PATH; install ripgrep to enable fs.grep".into(),
            )
        })?;
        let search_root = match &args.path {
            Some(p) => resolve_path(&ctx.repo_root, p)?,
            None => ctx.repo_root.clone(),
        };
        let output = Command::new(&rg)
            .arg("--no-heading")
            .arg("--with-filename")
            .arg("--line-number")
            .arg("--color=never")
            .arg("--")
            .arg(&args.pattern)
            .arg(&search_root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await
            .map_err(|source| ToolError::Io {
                tool: self.id().to_string(),
                source,
            })?;
        // ripgrep exits 1 when there are no matches; 2+ is an error.
        match output.status.code() {
            Some(0) | Some(1) => {}
            _ => {
                return Err(ToolError::Other(format!(
                    "rg failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                )))
            }
        }
        Ok(json!({
            "matches": String::from_utf8_lossy(&output.stdout),
        }))
    }
}

// --- shared helpers (pub(crate) for use by sibling tool modules) ---

pub(crate) fn decode_args<T: for<'de> Deserialize<'de>>(
    tool: &str,
    args: Value,
) -> Result<T, ToolError> {
    serde_json::from_value(args).map_err(|e| ToolError::InvalidArgs {
        tool: tool.to_string(),
        detail: e.to_string(),
    })
}

/// Resolve a (possibly relative) path against `repo_root`, follow symlinks,
/// canonicalize, and reject anything outside the root. Path must exist.
pub(crate) fn resolve_path(root: &Path, p: &str) -> Result<PathBuf, ToolError> {
    let root = root.canonicalize().map_err(|source| ToolError::Io {
        tool: "fs".into(),
        source,
    })?;
    let joined = if Path::new(p).is_absolute() {
        PathBuf::from(p)
    } else {
        root.join(p)
    };
    let canon = joined.canonicalize().map_err(|source| ToolError::Io {
        tool: "fs".into(),
        source,
    })?;
    if !canon.starts_with(&root) {
        return Err(ToolError::PathEscape { path: p.into() });
    }
    Ok(canon)
}

/// Strip Rust raw-string wrappers (`r#"..."#`, `r##"..."##`, etc.) that
/// some models (Gemma 4) inject around string arguments. The JSON string
/// value is already the literal content; the wrapper is an LLM hallucination.
fn strip_raw_string_wrapper(s: String) -> String {
    let trimmed = s.trim();
    // Match r, then 1+ hashes, then opening quote.
    let prefix = trimmed.strip_prefix('r');
    let Some(after_r) = prefix else {
        return s;
    };
    let hash_count = after_r.chars().take_while(|&c| c == '#').count();
    if hash_count == 0 {
        return s;
    }
    let opening = &format!("r{}\"", "#".repeat(hash_count));
    let closing = &format!("\"{}", "#".repeat(hash_count));
    if let Some(inner) = trimmed.strip_prefix(opening) {
        if let Some(body) = inner.strip_suffix(closing) {
            return body.to_string();
        }
    }
    s
}

/// Like [`resolve_path`] but allows the target itself (and any intermediate
/// directories) to not exist yet — used by `fs.write`. Walks up to the
/// nearest existing ancestor, canonicalizes that, and confirms it sits
/// inside `repo_root`. Also rejects any `..` component in the input.
fn resolve_for_write(root: &Path, p: &str) -> Result<PathBuf, ToolError> {
    let root = root.canonicalize().map_err(|source| ToolError::Io {
        tool: "fs".into(),
        source,
    })?;
    let joined = if Path::new(p).is_absolute() {
        PathBuf::from(p)
    } else {
        root.join(p)
    };
    if joined
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(ToolError::PathEscape { path: p.into() });
    }
    let mut anchor: &Path = joined.as_path();
    let anchor_canon = loop {
        if let Ok(c) = anchor.canonicalize() {
            break c;
        }
        match anchor.parent() {
            Some(parent) if parent.as_os_str() != anchor.as_os_str() => anchor = parent,
            _ => return Err(ToolError::PathEscape { path: p.into() }),
        }
    };
    if !anchor_canon.starts_with(&root) {
        return Err(ToolError::PathEscape { path: p.into() });
    }
    Ok(joined)
}

pub(crate) fn rel_or_abs(root: &Path, p: &Path) -> String {
    match (root.canonicalize().ok(), p.strip_prefix(root).ok()) {
        (_, Some(rel)) => rel.to_string_lossy().into_owned(),
        _ => p.to_string_lossy().into_owned(),
    }
}

/// Cheap content-fingerprint for a regular file: canonical path + mtime + size.
/// Returns a fresh key each time the file is modified. Any IO error → fresh
/// random-ish key (so the caller misses-and-recomputes safely).
pub(crate) fn file_fingerprint(tool_id: &str, path: &Path) -> Vec<u8> {
    let mut h = blake3::Hasher::new();
    h.update(tool_id.as_bytes());
    h.update(b"|");
    h.update(path.as_os_str().to_string_lossy().as_bytes());
    if let Ok(meta) = std::fs::metadata(path) {
        h.update(b"|");
        h.update(&meta.len().to_le_bytes());
        if let Ok(mtime) = meta.modified() {
            if let Ok(d) = mtime.duration_since(std::time::UNIX_EPOCH) {
                h.update(b"|");
                h.update(&d.as_nanos().to_le_bytes());
            }
        }
    } else {
        // Make missing-file keys distinct from present-file keys with the
        // same path, so a deletion invalidates earlier cached reads.
        h.update(b"|missing");
    }
    h.finalize().as_bytes().to_vec()
}

/// Fingerprint for a directory listing: canonical path + dir mtime + entry
/// count. Cheap and good enough for `fs.list`. A nested edit may not bump
/// the dir's mtime; that's OK because `fs.list` only returns the immediate
/// children — those changes alter the entry count or mtime.
fn dir_fingerprint(tool_id: &str, path: &Path) -> Vec<u8> {
    let mut h = blake3::Hasher::new();
    h.update(tool_id.as_bytes());
    h.update(b"|");
    h.update(path.as_os_str().to_string_lossy().as_bytes());
    if let Ok(meta) = std::fs::metadata(path) {
        if let Ok(mtime) = meta.modified() {
            if let Ok(d) = mtime.duration_since(std::time::UNIX_EPOCH) {
                h.update(b"|");
                h.update(&d.as_nanos().to_le_bytes());
            }
        }
    }
    if let Ok(rd) = std::fs::read_dir(path) {
        let count = rd.count() as u64;
        h.update(b"|");
        h.update(&count.to_le_bytes());
    } else {
        h.update(b"|missing");
    }
    h.finalize().as_bytes().to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (tempfile::TempDir, Ctx) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("hello.txt"), b"hi\n").unwrap();
        std::fs::write(root.join("sub/x.rs"), b"fn x() {}\n").unwrap();
        let ctx = Ctx::new(root);
        (dir, ctx)
    }

    #[tokio::test]
    async fn fs_read_returns_content() {
        let (_d, ctx) = fixture();
        let out = FsRead
            .invoke(json!({"path": "hello.txt"}), &ctx)
            .await
            .unwrap();
        assert_eq!(out["content"], "hi\n");
    }

    #[tokio::test]
    async fn fs_write_creates_nested_dir() {
        let (_d, ctx) = fixture();
        let out = FsWrite
            .invoke(json!({"path": "new/dir/file.txt", "content": "abc"}), &ctx)
            .await
            .unwrap();
        assert_eq!(out["bytes_written"], 3);
        let on_disk = std::fs::read_to_string(ctx.repo_root.join("new/dir/file.txt")).unwrap();
        assert_eq!(on_disk, "abc");
    }

    #[tokio::test]
    async fn fs_write_syntax_fuse_rejects_broken_rust() {
        let (_d, ctx) = fixture();
        let err = FsWrite
            .invoke(
                json!({"path": "src/broken.rs", "content": "pub fn greet() { let x = "}),
                &ctx,
            )
            .await
            .unwrap_err();
        match err {
            ToolError::InvalidArgs { detail, .. } => {
                assert!(
                    detail.contains("syntactically invalid") || detail.contains("syntax error"),
                    "expected syntax-fuse rejection, got: {detail}"
                );
            }
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
        // File must NOT exist — fuse fires before any disk write.
        assert!(!ctx.repo_root.join("src/broken.rs").exists());
    }

    #[tokio::test]
    async fn fs_write_syntax_fuse_passes_valid_rust() {
        let (_d, ctx) = fixture();
        FsWrite
            .invoke(
                json!({"path": "src/ok.rs", "content": "pub fn greet() -> u8 { 42 }\n"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(ctx.repo_root.join("src/ok.rs").exists());
    }

    #[tokio::test]
    async fn fs_write_syntax_fuse_skips_unknown_extension() {
        let (_d, ctx) = fixture();
        // .txt isn't on the known-language list — write should proceed even
        // for content that wouldn't be valid Rust.
        FsWrite
            .invoke(json!({"path": "notes.txt", "content": "let x = ;"}), &ctx)
            .await
            .unwrap();
        assert!(ctx.repo_root.join("notes.txt").exists());
    }

    // ─── content-loss guard ─────────────────────────────────────────────

    #[tokio::test]
    async fn fs_write_shrink_guard_blocks_drastic_reduction() {
        let (_d, ctx) = fixture();
        // Seed a substantial file: 400 bytes of Rust.
        let original: String = "pub fn greet() -> &'static str { \"hello, world\" }\n".repeat(8);
        assert!(original.len() >= SHRINK_GUARD_MIN_EXISTING_BYTES as usize);
        std::fs::write(ctx.repo_root.join("lib.rs"), &original).unwrap();

        // Try to clobber with a one-liner — should be rejected.
        let err = FsWrite
            .invoke(
                json!({"path": "lib.rs", "content": "pub mod counter;\n"}),
                &ctx,
            )
            .await
            .unwrap_err();
        match err {
            ToolError::InvalidArgs { detail, .. } => {
                assert!(
                    detail.contains("shrink"),
                    "expected shrink-guard msg: {detail}"
                );
                assert!(
                    detail.contains("fs.patch"),
                    "error should point at fs.patch: {detail}"
                );
                assert!(
                    detail.contains("replace=true"),
                    "error should expose the override: {detail}"
                );
            }
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
        // Original file must be unchanged.
        let on_disk = std::fs::read_to_string(ctx.repo_root.join("lib.rs")).unwrap();
        assert_eq!(on_disk, original);
    }

    #[tokio::test]
    async fn fs_write_shrink_guard_allows_replace_override() {
        let (_d, ctx) = fixture();
        let original: String = "pub fn greet() -> &'static str { \"hello, world\" }\n".repeat(8);
        std::fs::write(ctx.repo_root.join("lib.rs"), &original).unwrap();

        FsWrite
            .invoke(
                json!({
                    "path": "lib.rs",
                    "content": "pub mod counter;\n",
                    "replace": true,
                }),
                &ctx,
            )
            .await
            .unwrap();
        let on_disk = std::fs::read_to_string(ctx.repo_root.join("lib.rs")).unwrap();
        assert_eq!(on_disk, "pub mod counter;\n");
    }

    #[tokio::test]
    async fn fs_write_shrink_guard_ignores_small_files() {
        let (_d, ctx) = fixture();
        // hello.txt from fixture is 3 bytes — below SHRINK_GUARD_MIN_EXISTING_BYTES.
        // Even a 0-byte overwrite should proceed without `replace`.
        FsWrite
            .invoke(json!({"path": "hello.txt", "content": ""}), &ctx)
            .await
            .unwrap();
        let on_disk = std::fs::read_to_string(ctx.repo_root.join("hello.txt")).unwrap();
        assert_eq!(on_disk, "");
    }

    #[tokio::test]
    async fn fs_write_shrink_guard_allows_modest_reduction() {
        let (_d, ctx) = fixture();
        // 400 bytes original → 250 bytes new = 62.5% retained, above threshold.
        let original: String = "pub fn greet() -> &'static str { \"hello, world\" }\n".repeat(8);
        std::fs::write(ctx.repo_root.join("lib.rs"), &original).unwrap();

        let new = "pub fn greet() -> &'static str { \"hello, world\" }\n".repeat(5);
        FsWrite
            .invoke(json!({"path": "lib.rs", "content": new.clone()}), &ctx)
            .await
            .unwrap();
        let on_disk = std::fs::read_to_string(ctx.repo_root.join("lib.rs")).unwrap();
        assert_eq!(on_disk, new);
    }

    #[tokio::test]
    async fn fs_write_shrink_guard_allows_growth() {
        let (_d, ctx) = fixture();
        let original: String = "pub fn greet() -> &'static str { \"hi\" }\n".repeat(5);
        std::fs::write(ctx.repo_root.join("lib.rs"), &original).unwrap();

        let new = original.clone() + "// extra appended content\n";
        FsWrite
            .invoke(json!({"path": "lib.rs", "content": new.clone()}), &ctx)
            .await
            .unwrap();
        let on_disk = std::fs::read_to_string(ctx.repo_root.join("lib.rs")).unwrap();
        assert_eq!(on_disk, new);
    }

    #[tokio::test]
    async fn fs_write_shrink_guard_no_effect_on_new_file() {
        let (_d, ctx) = fixture();
        // File doesn't exist yet — guard must not fire.
        FsWrite
            .invoke(json!({"path": "fresh.rs", "content": "fn x() {}\n"}), &ctx)
            .await
            .unwrap();
        assert!(ctx.repo_root.join("fresh.rs").exists());
    }

    #[tokio::test]
    async fn fs_list_returns_sorted_entries() {
        let (_d, ctx) = fixture();
        let out = FsList.invoke(json!({"path": "."}), &ctx).await.unwrap();
        let entries = out["entries"].as_array().unwrap();
        let names: Vec<&str> = entries
            .iter()
            .map(|e| e["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["hello.txt", "sub"]);
    }

    #[tokio::test]
    async fn fs_read_rejects_traversal() {
        let (_d, ctx) = fixture();
        let err = FsRead
            .invoke(json!({"path": "../outside"}), &ctx)
            .await
            .unwrap_err();
        // Could be Io (parent doesn't exist) or PathEscape — both are fine
        // rejections. We just need to confirm it didn't succeed.
        match err {
            ToolError::PathEscape { .. } | ToolError::Io { .. } => {}
            other => panic!("expected escape/io error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn fs_read_rejects_absolute_outside_root() {
        let (_d, ctx) = fixture();
        let err = FsRead
            .invoke(json!({"path": "/etc/hosts"}), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(err, ToolError::PathEscape { .. }),
            "expected PathEscape, got {err:?}"
        );
    }

    #[tokio::test]
    async fn fs_write_rejects_path_outside_root() {
        let (_d, ctx) = fixture();
        let outside = std::env::temp_dir().join("forge_test_escape.txt");
        let err = FsWrite
            .invoke(
                json!({"path": outside.to_string_lossy(), "content": "x"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, ToolError::PathEscape { .. }),
            "expected PathEscape, got {err:?}"
        );
    }

    #[test]
    fn strip_raw_string_wrapper_removes_r_hash_quotes() {
        let input = r##"r#"[package]\nname = "test""#"##.to_string();
        let result = strip_raw_string_wrapper(input);
        assert!(result.starts_with("[package]"));
        assert!(!result.contains("r#\""));
    }

    #[test]
    fn strip_raw_string_wrapper_leaves_normal_content_alone() {
        let input = "pub fn greet() -> &'static str {\n    \"hello\"\n}\n".to_string();
        let result = strip_raw_string_wrapper(input.clone());
        assert_eq!(result, input);
    }

    #[test]
    fn strip_raw_string_wrapper_handles_double_hashes() {
        let input = "r##\"some content\"##".to_string();
        let result = strip_raw_string_wrapper(input);
        assert_eq!(result, "some content");
    }

    #[tokio::test]
    async fn fs_patch_applies_single_replacement() {
        let (_d, ctx) = fixture();
        std::fs::write(ctx.repo_root.join("a.txt"), "hello world\n").unwrap();
        let out = FsPatch
            .invoke(
                json!({
                    "path": "a.txt",
                    "patches": [{"old": "hello", "new": "goodbye"}]
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(out["patches_applied"], 1);
        let on_disk = std::fs::read_to_string(ctx.repo_root.join("a.txt")).unwrap();
        assert_eq!(on_disk, "goodbye world\n");
    }

    #[tokio::test]
    async fn fs_patch_applies_multiple_replacements() {
        let (_d, ctx) = fixture();
        std::fs::write(ctx.repo_root.join("b.txt"), "aaa bbb ccc\n").unwrap();
        let out = FsPatch
            .invoke(
                json!({
                    "path": "b.txt",
                    "patches": [
                        {"old": "aaa", "new": "AAA"},
                        {"old": "ccc", "new": "CCC"}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(out["patches_applied"], 2);
        let on_disk = std::fs::read_to_string(ctx.repo_root.join("b.txt")).unwrap();
        assert_eq!(on_disk, "AAA bbb CCC\n");
    }

    #[tokio::test]
    async fn fs_patch_rejects_missing_old_text() {
        let (_d, ctx) = fixture();
        std::fs::write(ctx.repo_root.join("c.txt"), "hello\n").unwrap();
        let err = FsPatch
            .invoke(
                json!({
                    "path": "c.txt",
                    "patches": [{"old": "not_here", "new": "x"}]
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn fs_patch_rejects_ambiguous_match() {
        let (_d, ctx) = fixture();
        std::fs::write(ctx.repo_root.join("d.txt"), "aaa aaa bbb\n").unwrap();
        let err = FsPatch
            .invoke(
                json!({
                    "path": "d.txt",
                    "patches": [{"old": "aaa", "new": "x"}]
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[tokio::test]
    async fn fs_patch_syntax_fuse_rejects_broken_result() {
        let (_d, ctx) = fixture();
        std::fs::create_dir_all(ctx.repo_root.join("src")).unwrap();
        std::fs::write(ctx.repo_root.join("src/valid.rs"), "fn main() {}\n").unwrap();
        let err = FsPatch
            .invoke(
                json!({
                    "path": "src/valid.rs",
                    "patches": [{"old": "fn main() {}", "new": "fn main() {"}]
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
        let on_disk = std::fs::read_to_string(ctx.repo_root.join("src/valid.rs")).unwrap();
        assert_eq!(
            on_disk, "fn main() {}\n",
            "file should not be modified on syntax error"
        );
    }

    #[tokio::test]
    async fn fs_grep_runs_or_reports_missing_rg() {
        let (_d, ctx) = fixture();
        let res = FsGrep.invoke(json!({"pattern": "fn x"}), &ctx).await;
        match res {
            Ok(v) => {
                let matches = v["matches"].as_str().unwrap();
                assert!(matches.contains("x.rs"), "matches: {matches}");
            }
            Err(ToolError::Other(msg)) => {
                assert!(msg.contains("ripgrep"), "unexpected error: {msg}");
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
}
