//! Source-code aware tools backed by `forge-ast`. For M1 there's just
//! `code.outline`: returns the structural summary of a file (functions,
//! structs, methods, classes) so the agent can navigate without reading
//! the full source.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::fs::{decode_args, file_fingerprint, rel_or_abs, resolve_path};
use crate::tool::{schema_for, Ctx, Permissions, Tool, ToolError, ToolResult};

#[derive(Debug, Deserialize, JsonSchema)]
struct OutlineArgs {
    /// Path (relative to repo root) of the source file to outline.
    path: String,
}

pub struct CodeOutline;

#[async_trait]
impl Tool for CodeOutline {
    fn id(&self) -> &str {
        "code.outline"
    }
    fn description(&self) -> &str {
        "Return a structural outline (functions, structs, classes, methods) of a Rust or Python file. \
         Far cheaper than fs.read for navigating large files."
    }
    fn schema(&self) -> Value {
        schema_for::<OutlineArgs>()
    }
    fn permissions(&self) -> Permissions {
        Permissions::fs_read()
    }

    async fn invoke(&self, args: Value, ctx: &Ctx) -> ToolResult {
        let args: OutlineArgs = decode_args(self.id(), args)?;
        let path = resolve_path(&ctx.repo_root, &args.path)?;
        let lang = forge_ast::Language::from_path(&path).ok_or_else(|| ToolError::InvalidArgs {
            tool: self.id().to_string(),
            detail: format!(
                "code.outline only supports Rust (.rs) and Python (.py); got {}",
                path.display()
            ),
        })?;
        let source = tokio::fs::read_to_string(&path)
            .await
            .map_err(|source| ToolError::Io {
                tool: self.id().to_string(),
                source,
            })?;
        let symbols =
            forge_ast::outline(lang, &source).map_err(|e| ToolError::Other(e.to_string()))?;
        Ok(json!({
            "path": rel_or_abs(&ctx.repo_root, &path),
            "language": match lang {
                forge_ast::Language::Rust => "rust",
                forge_ast::Language::Python => "python",
                forge_ast::Language::JavaScript => "javascript",
                forge_ast::Language::TypeScript => "typescript",
                forge_ast::Language::Tsx => "tsx",
                forge_ast::Language::Go => "go",
                forge_ast::Language::Java => "java",
            },
            "symbols": symbols,
        }))
    }

    async fn cache_key(&self, args: &Value, ctx: &Ctx) -> Option<Vec<u8>> {
        let path_str = args.get("path")?.as_str()?;
        let resolved = resolve_path(&ctx.repo_root, path_str).ok()?;
        Some(file_fingerprint(self.id(), &resolved))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (tempfile::TempDir, Ctx) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/lib.rs"),
            b"pub fn greet() -> &'static str { \"hi\" }\npub struct G;\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/main.py"),
            b"def greet():\n    return 'hi'\n\nclass G:\n    pass\n",
        )
        .unwrap();
        let ctx = Ctx::new(root);
        (dir, ctx)
    }

    #[tokio::test]
    async fn outline_returns_rust_symbols() {
        let (_d, ctx) = fixture();
        let out = CodeOutline
            .invoke(json!({"path": "src/lib.rs"}), &ctx)
            .await
            .unwrap();
        assert_eq!(out["language"], "rust");
        let symbols = out["symbols"].as_array().unwrap();
        let names: Vec<&str> = symbols.iter().filter_map(|s| s["name"].as_str()).collect();
        assert!(names.contains(&"greet"));
        assert!(names.contains(&"G"));
    }

    #[tokio::test]
    async fn outline_returns_python_symbols() {
        let (_d, ctx) = fixture();
        let out = CodeOutline
            .invoke(json!({"path": "src/main.py"}), &ctx)
            .await
            .unwrap();
        assert_eq!(out["language"], "python");
        let names: Vec<&str> = out["symbols"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|s| s["name"].as_str())
            .collect();
        assert!(names.contains(&"greet"));
        assert!(names.contains(&"G"));
    }

    #[tokio::test]
    async fn outline_rejects_unknown_extension() {
        let (d, ctx) = fixture();
        std::fs::write(d.path().join("Cargo.toml"), b"[package]\n").unwrap();
        let err = CodeOutline
            .invoke(json!({"path": "Cargo.toml"}), &ctx)
            .await
            .unwrap_err();
        match err {
            ToolError::InvalidArgs { detail, .. } => {
                assert!(detail.contains("only supports"));
            }
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }
}
