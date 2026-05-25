//! Tree-sitter parsing + outline extraction for the languages the agent
//! can edit. M1 ships Rust + Python; more grammars get added (feature-gated)
//! as test adapters arrive in M2.
//!
//! Two things matter for the rest of Forge:
//!
//! 1. [`validate_syntax`] — used by the `fs.write` syntax fuse to reject
//!    syntactically broken code *before* it touches disk. Saves an entire
//!    "agent writes garbage → cargo build fails → agent reads compile
//!    error → agent re-writes" cycle.
//! 2. [`outline`] — gives the agent a structural summary (function +
//!    struct + impl names with line ranges) at far lower token cost than
//!    `fs.read` on a large file.

use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tree_sitter::{Node, Parser, Tree};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Rust,
    Python,
    JavaScript,
    TypeScript,
    Tsx,
    Go,
    Java,
}

impl Language {
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "rs" => Some(Self::Rust),
            "py" => Some(Self::Python),
            "js" | "mjs" | "cjs" | "jsx" => Some(Self::JavaScript),
            "ts" | "mts" | "cts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "go" => Some(Self::Go),
            "java" => Some(Self::Java),
            _ => None,
        }
    }

    pub fn from_path(path: &Path) -> Option<Self> {
        path.extension()
            .and_then(|s| s.to_str())
            .and_then(Self::from_extension)
    }

    fn ts_language(&self) -> tree_sitter::Language {
        match self {
            Self::Rust => tree_sitter_rust::language(),
            Self::Python => tree_sitter_python::language(),
            Self::JavaScript => tree_sitter_javascript::language(),
            Self::TypeScript => tree_sitter_typescript::language_typescript(),
            Self::Tsx => tree_sitter_typescript::language_tsx(),
            Self::Go => tree_sitter_go::language(),
            Self::Java => tree_sitter_java::language(),
        }
    }
}

#[derive(Debug, Clone, Error)]
pub enum ParseError {
    #[error("syntax error at line {line}, col {col}: {message}")]
    Syntax {
        line: usize,
        col: usize,
        message: String,
    },
    #[error("parser internal error: {0}")]
    Internal(String),
}

/// Parse `source`. Returns the tree even if there are syntax errors —
/// callers can decide whether to tolerate them. Use [`validate_syntax`]
/// when you want a strict pass/fail.
pub fn parse(lang: Language, source: &str) -> Result<Tree, ParseError> {
    let mut parser = Parser::new();
    parser
        .set_language(&lang.ts_language())
        .map_err(|e| ParseError::Internal(e.to_string()))?;
    parser
        .parse(source, None)
        .ok_or_else(|| ParseError::Internal("parser returned no tree".into()))
}

/// Parse then check for any `ERROR` / `MISSING` nodes. Returns `Ok(())` on
/// clean source. On failure the location points at the first problematic
/// node (1-based line + col) so the agent gets actionable feedback.
pub fn validate_syntax(lang: Language, source: &str) -> Result<(), ParseError> {
    let tree = parse(lang, source)?;
    let root = tree.root_node();
    if !root.has_error() {
        return Ok(());
    }
    let err_node = find_first_error(root).unwrap_or(root);
    let start = err_node.start_position();
    Err(ParseError::Syntax {
        line: start.row + 1,
        col: start.column + 1,
        message: format!(
            "unexpected `{}`",
            err_node
                .utf8_text(source.as_bytes())
                .unwrap_or(err_node.kind())
                .trim()
        ),
    })
}

fn find_first_error(node: Node<'_>) -> Option<Node<'_>> {
    if node.is_error() || node.is_missing() {
        return Some(node);
    }
    for i in 0..node.child_count() {
        if let Some(child) = node.child(i) {
            if child.has_error() {
                return find_first_error(child);
            }
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    Function,
    Struct,
    Enum,
    Trait,
    Impl,
    Module,
    Class,
    Method,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Symbol {
    pub name: String,
    pub kind: SymbolKind,
    /// 1-based start line, inclusive.
    pub start_line: usize,
    /// 1-based end line, inclusive.
    pub end_line: usize,
}

/// Walk the syntax tree and pull out top-level (and one-level-nested)
/// declarations as [`Symbol`]s. Order matches source order.
pub fn outline(lang: Language, source: &str) -> Result<Vec<Symbol>, ParseError> {
    let tree = parse(lang, source)?;
    let mut out = Vec::new();
    match lang {
        Language::Rust => collect_rust(tree.root_node(), source, &mut out),
        Language::Python => collect_python(tree.root_node(), source, &mut out),
        Language::JavaScript | Language::TypeScript | Language::Tsx => {
            collect_js_ts(tree.root_node(), source, &mut out)
        }
        Language::Go => collect_go(tree.root_node(), source, &mut out),
        Language::Java => collect_java(tree.root_node(), source, &mut out),
    }
    Ok(out)
}

fn child_text<'a>(node: Node<'a>, kind: &str, source: &'a str) -> Option<String> {
    for i in 0..node.child_count() {
        let child = node.child(i)?;
        if child.kind() == kind {
            return child
                .utf8_text(source.as_bytes())
                .ok()
                .map(|s| s.to_string());
        }
    }
    None
}

fn record(node: Node<'_>, name: String, kind: SymbolKind, out: &mut Vec<Symbol>) {
    let start_line = node.start_position().row + 1;
    let end_line = node.end_position().row + 1;
    out.push(Symbol {
        name,
        kind,
        start_line,
        end_line,
    });
}

fn collect_rust(node: Node<'_>, source: &str, out: &mut Vec<Symbol>) {
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else { continue };
        match child.kind() {
            "function_item" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Function, out);
                }
            }
            "struct_item" => {
                if let Some(name) = child_text(child, "type_identifier", source) {
                    record(child, name, SymbolKind::Struct, out);
                }
            }
            "enum_item" => {
                if let Some(name) = child_text(child, "type_identifier", source) {
                    record(child, name, SymbolKind::Enum, out);
                }
            }
            "trait_item" => {
                if let Some(name) = child_text(child, "type_identifier", source) {
                    record(child, name, SymbolKind::Trait, out);
                }
            }
            "impl_item" => {
                let name =
                    child_text(child, "type_identifier", source).unwrap_or_else(|| "impl".into());
                record(child, name, SymbolKind::Impl, out);
                // Recurse into the impl body to pick up methods.
                if let Some(body) = child_named_kind(child, "declaration_list") {
                    collect_rust_methods(body, source, out);
                }
            }
            "mod_item" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Module, out);
                }
            }
            _ => {}
        }
    }
}

fn collect_rust_methods(node: Node<'_>, source: &str, out: &mut Vec<Symbol>) {
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else { continue };
        if child.kind() == "function_item" {
            if let Some(name) = child_text(child, "identifier", source) {
                record(child, name, SymbolKind::Method, out);
            }
        }
    }
}

fn child_named_kind<'a>(node: Node<'a>, kind: &str) -> Option<Node<'a>> {
    for i in 0..node.child_count() {
        let child = node.child(i)?;
        if child.kind() == kind {
            return Some(child);
        }
    }
    None
}

fn collect_python(node: Node<'_>, source: &str, out: &mut Vec<Symbol>) {
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else { continue };
        match child.kind() {
            "function_definition" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Function, out);
                }
            }
            "class_definition" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Class, out);
                    // Recurse into class body for methods.
                    if let Some(body) = child_named_kind(child, "block") {
                        collect_python_methods(body, source, out);
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_python_methods(node: Node<'_>, source: &str, out: &mut Vec<Symbol>) {
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else { continue };
        if child.kind() == "function_definition" {
            if let Some(name) = child_text(child, "identifier", source) {
                record(child, name, SymbolKind::Method, out);
            }
        }
    }
}

fn collect_js_ts(node: Node<'_>, source: &str, out: &mut Vec<Symbol>) {
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else { continue };
        match child.kind() {
            "function_declaration" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Function, out);
                }
            }
            "class_declaration" => {
                if let Some(name) = child_text(child, "identifier", source)
                    .or_else(|| child_text(child, "type_identifier", source))
                {
                    record(child, name, SymbolKind::Class, out);
                    if let Some(body) = child_named_kind(child, "class_body") {
                        collect_js_methods(body, source, out);
                    }
                }
            }
            "export_statement" => {
                // Recurse into `export function ...` / `export class ...`
                collect_js_ts(child, source, out);
            }
            "lexical_declaration" => {
                // `const foo = ...` — record arrow/function expressions
                for j in 0..child.child_count() {
                    let Some(decl) = child.child(j) else { continue };
                    if decl.kind() == "variable_declarator" {
                        if let Some(name) = child_text(decl, "identifier", source) {
                            record(decl, name, SymbolKind::Function, out);
                        }
                    }
                }
            }
            "interface_declaration" | "type_alias_declaration" => {
                if let Some(name) = child_text(child, "type_identifier", source)
                    .or_else(|| child_text(child, "identifier", source))
                {
                    record(child, name, SymbolKind::Trait, out);
                }
            }
            "enum_declaration" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Enum, out);
                }
            }
            _ => {}
        }
    }
}

fn collect_js_methods(node: Node<'_>, source: &str, out: &mut Vec<Symbol>) {
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else { continue };
        if child.kind() == "method_definition" {
            if let Some(name) = child_text(child, "property_identifier", source) {
                record(child, name, SymbolKind::Method, out);
            }
        }
    }
}

fn collect_go(node: Node<'_>, source: &str, out: &mut Vec<Symbol>) {
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else { continue };
        match child.kind() {
            "function_declaration" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Function, out);
                }
            }
            "method_declaration" => {
                if let Some(name) = child_text(child, "field_identifier", source) {
                    record(child, name, SymbolKind::Method, out);
                }
            }
            "type_declaration" => {
                for j in 0..child.child_count() {
                    let Some(spec) = child.child(j) else { continue };
                    if spec.kind() == "type_spec" {
                        if let Some(name) = child_text(spec, "type_identifier", source) {
                            // Determine if it's a struct or interface
                            let kind = if child_named_kind(spec, "struct_type").is_some() {
                                SymbolKind::Struct
                            } else if child_named_kind(spec, "interface_type").is_some() {
                                SymbolKind::Trait
                            } else {
                                SymbolKind::Struct
                            };
                            record(spec, name, kind, out);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_java(node: Node<'_>, source: &str, out: &mut Vec<Symbol>) {
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else { continue };
        match child.kind() {
            "class_declaration" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Class, out);
                    if let Some(body) = child_named_kind(child, "class_body") {
                        collect_java_members(body, source, out);
                    }
                }
            }
            "interface_declaration" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Trait, out);
                }
            }
            "enum_declaration" => {
                if let Some(name) = child_text(child, "identifier", source) {
                    record(child, name, SymbolKind::Enum, out);
                }
            }
            _ => {}
        }
    }
}

fn collect_java_members(node: Node<'_>, source: &str, out: &mut Vec<Symbol>) {
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else { continue };
        if child.kind() == "method_declaration" || child.kind() == "constructor_declaration" {
            if let Some(name) = child_text(child, "identifier", source) {
                record(child, name, SymbolKind::Method, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD_RS: &str = r#"
pub fn greet() -> &'static str {
    "hello"
}

pub struct Greeter {
    name: String,
}

impl Greeter {
    pub fn new(name: String) -> Self {
        Self { name }
    }

    pub fn say(&self) -> String {
        format!("hi {}", self.name)
    }
}

pub enum Mood {
    Happy,
    Sad,
}

pub trait Speak {
    fn speak(&self) -> String;
}
"#;

    const BAD_RS: &str = "pub fn greet() { let x = ";

    const GOOD_PY: &str = r#"
def greet(name):
    return f"hi {name}"

class Greeter:
    def __init__(self, name):
        self.name = name

    def say(self):
        return f"hi {self.name}"
"#;

    #[test]
    fn rust_validate_passes_on_clean_source() {
        assert!(validate_syntax(Language::Rust, GOOD_RS).is_ok());
    }

    #[test]
    fn rust_validate_rejects_truncated_let() {
        let err = validate_syntax(Language::Rust, BAD_RS).unwrap_err();
        match err {
            ParseError::Syntax { line, .. } => {
                // Error is on line 1 (single-line input). Column reported by
                // tree-sitter for a MISSING node is grammar-dependent; the
                // important guarantee here is that it pointed at the input.
                assert_eq!(line, 1, "expected line 1, got {line}");
            }
            other => panic!("expected Syntax, got {other:?}"),
        }
    }

    #[test]
    fn rust_outline_finds_top_level_items() {
        let out = outline(Language::Rust, GOOD_RS).unwrap();
        let names: Vec<&str> = out.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"greet"), "missing greet: {names:?}");
        assert!(
            names.contains(&"Greeter"),
            "missing Greeter struct: {names:?}"
        );
        assert!(names.contains(&"Mood"), "missing Mood enum: {names:?}");
        assert!(names.contains(&"Speak"), "missing Speak trait: {names:?}");
        // Method recursion
        assert!(
            names.contains(&"new"),
            "missing impl method 'new': {names:?}"
        );
        assert!(
            names.contains(&"say"),
            "missing impl method 'say': {names:?}"
        );
    }

    #[test]
    fn rust_outline_records_line_ranges() {
        let out = outline(Language::Rust, GOOD_RS).unwrap();
        let greet = out
            .iter()
            .find(|s| s.name == "greet")
            .expect("greet must be present");
        // `pub fn greet()` starts at line 2 of the source (the leading
        // blank line in the raw string is line 1).
        assert_eq!(greet.start_line, 2);
        assert!(
            greet.end_line >= greet.start_line,
            "end_line should be >= start_line"
        );
        assert_eq!(greet.kind, SymbolKind::Function);
    }

    #[test]
    fn python_validate_passes_on_clean_source() {
        assert!(validate_syntax(Language::Python, GOOD_PY).is_ok());
    }

    #[test]
    fn python_validate_rejects_unclosed_def() {
        let bad = "def greet(\n";
        let err = validate_syntax(Language::Python, bad).unwrap_err();
        assert!(matches!(err, ParseError::Syntax { .. }));
    }

    #[test]
    fn python_outline_finds_classes_and_methods() {
        let out = outline(Language::Python, GOOD_PY).unwrap();
        let names: Vec<&str> = out.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"greet"));
        assert!(names.contains(&"Greeter"));
        assert!(names.contains(&"__init__"));
        assert!(names.contains(&"say"));
    }

    #[test]
    fn language_from_extension() {
        assert_eq!(Language::from_extension("rs"), Some(Language::Rust));
        assert_eq!(Language::from_extension("RS"), Some(Language::Rust));
        assert_eq!(Language::from_extension("py"), Some(Language::Python));
        assert_eq!(Language::from_extension("js"), Some(Language::JavaScript));
        assert_eq!(Language::from_extension("ts"), Some(Language::TypeScript));
        assert_eq!(Language::from_extension("tsx"), Some(Language::Tsx));
        assert_eq!(Language::from_extension("go"), Some(Language::Go));
        assert_eq!(Language::from_extension("java"), Some(Language::Java));
        assert_eq!(Language::from_extension("toml"), None);
    }

    #[test]
    fn language_from_path() {
        assert_eq!(
            Language::from_path(Path::new("src/lib.rs")),
            Some(Language::Rust)
        );
        assert_eq!(
            Language::from_path(Path::new("script.py")),
            Some(Language::Python)
        );
        assert_eq!(Language::from_path(Path::new("Cargo.toml")), None);
    }

    const GOOD_JS: &str = r#"
function greet(name) {
    return `hi ${name}`;
}

class Greeter {
    constructor(name) {
        this.name = name;
    }
    say() {
        return `hi ${this.name}`;
    }
}
"#;

    #[test]
    fn js_validate_passes_on_clean_source() {
        assert!(validate_syntax(Language::JavaScript, GOOD_JS).is_ok());
    }

    #[test]
    fn js_outline_finds_functions_and_classes() {
        let out = outline(Language::JavaScript, GOOD_JS).unwrap();
        let names: Vec<&str> = out.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"greet"), "missing greet: {names:?}");
        assert!(names.contains(&"Greeter"), "missing Greeter: {names:?}");
        assert!(
            names.contains(&"constructor"),
            "missing constructor: {names:?}"
        );
        assert!(names.contains(&"say"), "missing say: {names:?}");
    }

    const GOOD_TS: &str = r#"
interface Speakable {
    speak(): string;
}

function greet(name: string): string {
    return `hi ${name}`;
}

class Greeter implements Speakable {
    constructor(private name: string) {}
    speak(): string {
        return `hi ${this.name}`;
    }
}
"#;

    #[test]
    fn ts_validate_passes_on_clean_source() {
        assert!(validate_syntax(Language::TypeScript, GOOD_TS).is_ok());
    }

    #[test]
    fn ts_outline_finds_interfaces_functions_classes() {
        let out = outline(Language::TypeScript, GOOD_TS).unwrap();
        let names: Vec<&str> = out.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"Speakable"), "missing Speakable: {names:?}");
        assert!(names.contains(&"greet"), "missing greet: {names:?}");
        assert!(names.contains(&"Greeter"), "missing Greeter: {names:?}");
    }

    const GOOD_GO: &str = r#"
package main

type Greeter struct {
    Name string
}

func (g *Greeter) Greet() string {
    return "hi " + g.Name
}

func main() {
    g := Greeter{Name: "world"}
    println(g.Greet())
}
"#;

    #[test]
    fn go_validate_passes_on_clean_source() {
        assert!(validate_syntax(Language::Go, GOOD_GO).is_ok());
    }

    #[test]
    fn go_outline_finds_structs_functions_methods() {
        let out = outline(Language::Go, GOOD_GO).unwrap();
        let names: Vec<&str> = out.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"Greeter"), "missing Greeter: {names:?}");
        assert!(names.contains(&"Greet"), "missing Greet: {names:?}");
        assert!(names.contains(&"main"), "missing main: {names:?}");
    }

    const GOOD_JAVA: &str = r#"
public class Greeter {
    private String name;

    public Greeter(String name) {
        this.name = name;
    }

    public String greet() {
        return "hi " + name;
    }
}
"#;

    #[test]
    fn java_validate_passes_on_clean_source() {
        assert!(validate_syntax(Language::Java, GOOD_JAVA).is_ok());
    }

    #[test]
    fn java_outline_finds_classes_and_methods() {
        let out = outline(Language::Java, GOOD_JAVA).unwrap();
        let names: Vec<&str> = out.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"Greeter"), "missing Greeter: {names:?}");
        assert!(names.contains(&"greet"), "missing greet: {names:?}");
    }
}
