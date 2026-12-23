//! Tag-matched language pack — canonical code patterns for the target
//! language injected into the system prompt at task start.
//!
//! Deterministic, offline, no embeddings. Each snippet carries a small
//! list of tags; we score snippets by the count of tags that appear
//! (as whole alphanumeric words, lowercased) in the task text, and
//! return the top-k with score > 0.
//!
//! Data lives in `crates/forge-core/data/lang_packs/{lang}.json` and is
//! embedded at compile time via [`include_str!`].

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::Deserialize;

/// One curated code pattern for a target language.
#[derive(Debug, Clone, Deserialize)]
pub struct Snippet {
    pub id: String,
    pub title: String,
    pub tags: Vec<String>,
    pub body: String,
    #[serde(default)]
    pub source: String,
}

#[derive(Debug, Deserialize)]
struct LanguagePackFile {
    snippets: Vec<Snippet>,
}

/// A bundle of snippets keyed by language id (`rust`, `python`, …).
#[derive(Debug, Default, Clone)]
pub struct LanguagePack {
    by_lang: HashMap<String, Vec<Snippet>>,
}

impl LanguagePack {
    /// Bundle the snippet JSON files shipped with the crate. Malformed
    /// files log a warning and are skipped — the parse-time test below
    /// guarantees the shipped files are clean, so this only triggers
    /// if someone edits the JSON without re-running tests.
    pub fn builtin() -> Self {
        let mut pack = LanguagePack::default();
        for (lang, json) in [
            ("rust", include_str!("../data/lang_packs/rust.json")),
            ("python", include_str!("../data/lang_packs/python.json")),
            ("go", include_str!("../data/lang_packs/go.json")),
            ("java", include_str!("../data/lang_packs/java.json")),
            ("kotlin", include_str!("../data/lang_packs/kotlin.json")),
        ] {
            match serde_json::from_str::<LanguagePackFile>(json) {
                Ok(file) => {
                    pack.by_lang.insert(lang.to_string(), file.snippets);
                }
                Err(e) => {
                    tracing::warn!(lang, error = %e, "bundled lang-pack JSON parse failed");
                }
            }
        }
        pack
    }

    /// True if this pack has snippets for the given language id.
    pub fn supports(&self, lang: &str) -> bool {
        self.by_lang.get(lang).is_some_and(|v| !v.is_empty())
    }

    /// Languages the pack carries snippets for. Useful for testing.
    pub fn languages(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.by_lang.keys().map(|s| s.as_str()).collect();
        v.sort();
        v
    }

    /// Retrieve up to `k` snippets ranked by tag-word overlap with `task`.
    /// Returns empty when the language isn't bundled or no tags match.
    pub fn retrieve(&self, task: &str, lang: &str, k: usize) -> Vec<&Snippet> {
        let Some(snippets) = self.by_lang.get(lang) else {
            return vec![];
        };
        let task_words = tokenize(task);
        let mut scored: Vec<(usize, &Snippet)> = snippets
            .iter()
            .map(|s| (score(&task_words, s), s))
            .filter(|(sc, _)| *sc > 0)
            .collect();
        // Higher score first; for ties, preserve declared order for stability.
        scored.sort_by_key(|a| std::cmp::Reverse(a.0));
        scored.into_iter().take(k).map(|(_, s)| s).collect()
    }

    /// Render `snippets` as a `## Language pack` system-prompt block.
    /// Empty `snippets` yields an empty string so callers can concat
    /// without checking.
    pub fn render_prefix(snippets: &[&Snippet], lang: &str) -> String {
        if snippets.is_empty() {
            return String::new();
        }
        let mut s = format!(
            "## Language pack ({lang})\n\
             Reference patterns for this language. These are EXAMPLES, not \
             literal solutions — adapt them to the actual files and \
             conventions in this repo.\n\n",
        );
        for (i, snip) in snippets.iter().enumerate() {
            s.push_str(&format!(
                "{}. {} ({}):\n```\n{}```\n\n",
                i + 1,
                snip.title,
                snip.id,
                snip.body,
            ));
        }
        s
    }
}

/// Lowercase + split on non-alphanumeric (keeping `_`); return the set
/// of whole words. `Vec<usize>` ↦ `{"vec", "usize"}`.
fn tokenize(s: &str) -> HashSet<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

/// Count of snippet tags appearing in `task_words`, plus a half-weight
/// bonus for any title-word overlap (rounded down).
fn score(task_words: &HashSet<String>, snip: &Snippet) -> usize {
    let mut matched = 0;
    for tag in &snip.tags {
        if task_words.contains(&tag.to_lowercase()) {
            matched += 1;
        }
    }
    let title_words = tokenize(&snip.title);
    let title_overlap = task_words.intersection(&title_words).count();
    matched + (title_overlap / 2)
}

/// Detect the primary source language of a repo. Walks the root and
/// one level deep, counts source-file extensions, weighs build-manifest
/// presence heavily (Cargo.toml etc.), returns the top hit.
pub fn detect_language(repo_root: &Path) -> Option<&'static str> {
    let mut counts: HashMap<&'static str, u32> = HashMap::new();
    if let Ok(walk) = std::fs::read_dir(repo_root) {
        for entry in walk.flatten() {
            if let Some(lang) = lang_from_path(&entry.path()) {
                *counts.entry(lang).or_default() += 1;
            }
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                if let Ok(inner) = std::fs::read_dir(entry.path()) {
                    for sub in inner.flatten() {
                        if let Some(lang) = lang_from_path(&sub.path()) {
                            *counts.entry(lang).or_default() += 1;
                        }
                    }
                }
            }
        }
    }
    // Build manifests are strong signals — weight 5× a single file.
    for (manifest, lang) in [
        ("Cargo.toml", "rust"),
        ("pyproject.toml", "python"),
        ("setup.py", "python"),
        ("go.mod", "go"),
        ("pom.xml", "java"),
        ("build.gradle", "java"),
        ("build.gradle.kts", "kotlin"),
    ] {
        if repo_root.join(manifest).exists() {
            *counts.entry(lang).or_default() += 5;
        }
    }
    counts.into_iter().max_by_key(|(_, c)| *c).map(|(l, _)| l)
}

fn lang_from_path(p: &Path) -> Option<&'static str> {
    let ext = p.extension()?.to_str()?;
    Some(match ext {
        "rs" => "rust",
        "py" => "python",
        "go" => "go",
        "java" => "java",
        "kt" | "kts" => "kotlin",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_loads_all_languages_cleanly() {
        let pack = LanguagePack::builtin();
        let langs = pack.languages();
        for lang in ["rust", "python", "go", "java", "kotlin"] {
            assert!(
                langs.contains(&lang),
                "bundled pack missing language: {lang}; have: {langs:?}"
            );
            assert!(pack.supports(lang));
        }
    }

    #[test]
    fn each_snippet_has_required_fields() {
        let pack = LanguagePack::builtin();
        for lang in pack.languages() {
            let snippets = pack.by_lang.get(lang).unwrap();
            assert!(!snippets.is_empty(), "{lang} pack has no snippets");
            for s in snippets {
                assert!(!s.id.is_empty(), "{lang} snippet missing id: {:?}", s);
                assert!(!s.title.is_empty(), "{lang}/{}: empty title", s.id);
                assert!(!s.body.is_empty(), "{lang}/{}: empty body", s.id);
                assert!(!s.tags.is_empty(), "{lang}/{}: no tags", s.id);
                for tag in &s.tags {
                    assert_eq!(
                        tag.to_lowercase(),
                        *tag,
                        "{lang}/{}: tag '{tag}' has non-lowercase chars",
                        s.id
                    );
                }
            }
        }
    }

    #[test]
    fn snippet_ids_are_unique_per_language() {
        let pack = LanguagePack::builtin();
        for lang in pack.languages() {
            let snippets = pack.by_lang.get(lang).unwrap();
            let mut seen = HashSet::new();
            for s in snippets {
                assert!(
                    seen.insert(&s.id),
                    "{lang}: duplicate snippet id '{}'",
                    s.id
                );
            }
        }
    }

    #[test]
    fn tokenize_splits_on_punctuation_and_lowercases() {
        let words = tokenize("Add a `greet()` function returning &'static str");
        assert!(words.contains("greet"));
        assert!(words.contains("function"));
        assert!(words.contains("static"));
        assert!(words.contains("str"));
        // Underscores stay as part of the word.
        let w2 = tokenize("snake_case_name");
        assert!(w2.contains("snake_case_name"));
    }

    #[test]
    fn retrieve_returns_empty_for_unknown_language() {
        let pack = LanguagePack::builtin();
        assert!(pack.retrieve("anything", "cobol", 5).is_empty());
    }

    #[test]
    fn retrieve_finds_greet_snippet_for_rust() {
        let pack = LanguagePack::builtin();
        let hits = pack.retrieve("add a greet function that returns hello, world", "rust", 3);
        assert!(!hits.is_empty(), "expected at least one match");
        assert!(
            hits.iter().any(|s| s.id == "rust-fn-greet"),
            "rust-fn-greet should top results; got: {:?}",
            hits.iter().map(|s| &s.id).collect::<Vec<_>>()
        );
    }

    #[test]
    fn retrieve_finds_counter_struct_for_complex_task() {
        let pack = LanguagePack::builtin();
        let hits = pack.retrieve(
            "add a Counter struct with new() and increment() methods plus a unit test",
            "rust",
            3,
        );
        let ids: Vec<&String> = hits.iter().map(|s| &s.id).collect();
        assert!(
            ids.iter().any(|id| id.as_str() == "rust-struct-with-new"),
            "expected rust-struct-with-new; got {ids:?}"
        );
        assert!(
            ids.iter().any(|id| id.as_str() == "rust-test-attribute"),
            "expected rust-test-attribute; got {ids:?}"
        );
    }

    #[test]
    fn retrieve_respects_k_cap() {
        let pack = LanguagePack::builtin();
        // Use a task that matches MANY snippets, then check k bound.
        let hits = pack.retrieve(
            "function struct test fn counter result error increment value",
            "rust",
            2,
        );
        assert!(hits.len() <= 2);
    }

    #[test]
    fn retrieve_returns_empty_when_no_tag_match() {
        let pack = LanguagePack::builtin();
        let hits = pack.retrieve("quantum entanglement field theory", "rust", 5);
        assert!(hits.is_empty(), "should not match any rust snippet");
    }

    #[test]
    fn render_prefix_empty_when_no_snippets() {
        assert_eq!(LanguagePack::render_prefix(&[], "rust"), "");
    }

    #[test]
    fn render_prefix_includes_lang_header_and_bodies() {
        let pack = LanguagePack::builtin();
        let hits = pack.retrieve("add a greet function", "rust", 1);
        let s = LanguagePack::render_prefix(&hits, "rust");
        assert!(s.contains("Language pack (rust)"));
        assert!(s.contains("```"));
        assert!(s.contains("greet"));
    }

    // ─── detect_language ─────────────────────────────────────────────

    #[test]
    fn detect_language_prefers_manifest_over_single_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("Cargo.toml"), b"[package]\n").unwrap();
        std::fs::write(root.join("foo.py"), b"print('hi')\n").unwrap();
        assert_eq!(detect_language(root), Some("rust"));
    }

    #[test]
    fn detect_language_from_source_files_only() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/a.go"), b"package x\n").unwrap();
        std::fs::write(root.join("src/b.go"), b"package x\n").unwrap();
        assert_eq!(detect_language(root), Some("go"));
    }

    #[test]
    fn detect_language_none_on_empty_repo() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(detect_language(dir.path()), None);
    }

    #[test]
    fn detect_language_picks_kotlin_on_gradle_kts() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("build.gradle.kts"), b"plugins {}\n").unwrap();
        assert_eq!(detect_language(root), Some("kotlin"));
    }
}
