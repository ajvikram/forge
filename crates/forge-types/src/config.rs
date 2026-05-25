//! Forge configuration: layered load of built-in defaults, an optional user
//! TOML file (`~/.forge/config.toml`), and CLI overrides.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Top-level Forge configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub model: ModelConfig,
    #[serde(default)]
    pub budgets: BudgetConfig,
    #[serde(default)]
    pub mcp: McpConfig,
}

/// Model-related settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    #[serde(default)]
    pub profile: ModelProfile,

    /// Manual override for the model name. When set, takes precedence over
    /// the profile's default model.
    #[serde(rename = "override", default, skip_serializing_if = "Option::is_none")]
    pub override_name: Option<String>,

    #[serde(default = "default_backend_url")]
    pub backend_url: String,

    /// LLM backend type. Defaults to "ollama". Set to "openai" for any
    /// OpenAI-compatible API (llama.cpp, vLLM, LM Studio, OpenRouter, etc.).
    #[serde(default)]
    pub backend: LlmBackend,

    /// API key for OpenAI-compatible backends. Ignored for Ollama.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
}

/// Which LLM backend to use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LlmBackend {
    #[default]
    Ollama,
    /// OpenAI-compatible `/v1/chat/completions` API (llama.cpp server,
    /// vLLM, LM Studio, OpenRouter, Together, Groq, etc.).
    Openai,
}

/// Hardware-tier profile per SPEC §7.5. The profile drives the default model
/// pick when `model.override` is not set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelProfile {
    #[default]
    LaptopCpu,
    LaptopGpu,
    Workstation,
    Server,
}

/// Hard ceilings for a single `forge do` invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetConfig {
    #[serde(default = "default_max_tool_calls")]
    pub max_tool_calls_per_task: u32,
    #[serde(default = "default_max_wallclock")]
    pub max_wallclock_minutes: u32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens_per_task: u32,
    /// T57: how many consecutive iterations the same policy verdict may
    /// block before the loop escalates to `ExitReason::PolicyViolation`.
    /// Default 3 — gives the model two free retries after the initial block.
    #[serde(default = "default_max_consecutive_verdict_blocks")]
    pub max_consecutive_verdict_blocks: u32,
}

/// CLI-level overrides. Each `Some` field beats the user TOML and built-in
/// defaults.
#[derive(Debug, Clone, Default)]
pub struct ConfigOverrides {
    pub model_profile: Option<ModelProfile>,
    pub model_override: Option<String>,
    pub model_backend_url: Option<String>,
    pub model_backend: Option<LlmBackend>,
    pub model_api_key: Option<String>,
    pub max_tool_calls_per_task: Option<u32>,
    pub max_wallclock_minutes: Option<u32>,
    pub max_tokens_per_task: Option<u32>,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse config: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("failed to serialize config: {0}")]
    Serialize(#[from] toml::ser::Error),
}

/// MCP (Model Context Protocol) configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpConfig {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub servers: Vec<McpServerConfig>,
}

/// A single MCP server definition. Forge spawns the command as a child
/// process and communicates over JSON-RPC 2.0 on stdin/stdout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub env: HashMap<String, String>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            profile: ModelProfile::default(),
            override_name: None,
            backend_url: default_backend_url(),
            backend: LlmBackend::default(),
            api_key: None,
        }
    }
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            max_tool_calls_per_task: default_max_tool_calls(),
            max_wallclock_minutes: default_max_wallclock(),
            max_tokens_per_task: default_max_tokens(),
            max_consecutive_verdict_blocks: default_max_consecutive_verdict_blocks(),
        }
    }
}

fn default_backend_url() -> String {
    "http://127.0.0.1:11434".to_string()
}

fn default_max_tool_calls() -> u32 {
    64
}

fn default_max_wallclock() -> u32 {
    30
}

fn default_max_tokens() -> u32 {
    200_000
}

fn default_max_consecutive_verdict_blocks() -> u32 {
    3
}

impl Config {
    /// Built-in defaults — equivalent to `Config::default()` but named for
    /// readability at call sites.
    pub fn defaults() -> Self {
        Self::default()
    }

    /// Parse a TOML string into a `Config`. Unknown top-level keys are
    /// rejected.
    pub fn from_toml_str(text: &str) -> Result<Self, ConfigError> {
        Ok(toml::from_str(text)?)
    }

    /// Render this config back to TOML.
    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        Ok(toml::to_string_pretty(self)?)
    }

    /// Read and parse a TOML file.
    pub fn from_path(path: &Path) -> Result<Self, ConfigError> {
        let text = fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_toml_str(&text)
    }

    /// Layered load: built-in defaults → optional user TOML → CLI overrides.
    ///
    /// `user_path` is consulted only if `Some`. Callers decide whether to
    /// pass `~/.forge/config.toml`; this keeps the function pure.
    pub fn load_layered(
        user_path: Option<&Path>,
        overrides: &ConfigOverrides,
    ) -> Result<Self, ConfigError> {
        let mut cfg = match user_path {
            Some(p) if p.exists() => Self::from_path(p)?,
            _ => Self::defaults(),
        };
        cfg.apply_overrides(overrides);
        Ok(cfg)
    }

    /// Mutate `self` to reflect any `Some` fields in `overrides`.
    pub fn apply_overrides(&mut self, o: &ConfigOverrides) {
        if let Some(p) = o.model_profile {
            self.model.profile = p;
        }
        if let Some(ref name) = o.model_override {
            self.model.override_name = Some(name.clone());
        }
        if let Some(ref url) = o.model_backend_url {
            self.model.backend_url = url.clone();
        }
        if let Some(b) = o.model_backend {
            self.model.backend = b;
        }
        if let Some(ref key) = o.model_api_key {
            self.model.api_key = Some(key.clone());
        }
        if let Some(v) = o.max_tool_calls_per_task {
            self.budgets.max_tool_calls_per_task = v;
        }
        if let Some(v) = o.max_wallclock_minutes {
            self.budgets.max_wallclock_minutes = v;
        }
        if let Some(v) = o.max_tokens_per_task {
            self.budgets.max_tokens_per_task = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_round_trip_through_toml() {
        let cfg = Config::defaults();
        let text = cfg.to_toml_string().unwrap();
        let parsed = Config::from_toml_str(&text).unwrap();
        assert_eq!(cfg, parsed);
    }

    #[test]
    fn empty_toml_yields_defaults() {
        let cfg = Config::from_toml_str("").unwrap();
        assert_eq!(cfg, Config::defaults());
    }

    #[test]
    fn user_toml_overrides_default_profile() {
        let text = r#"
            [model]
            profile = "workstation"
        "#;
        let cfg = Config::from_toml_str(text).unwrap();
        assert_eq!(cfg.model.profile, ModelProfile::Workstation);
        // unrelated fields still hold defaults
        assert_eq!(cfg.model.backend_url, default_backend_url());
        assert_eq!(cfg.budgets, BudgetConfig::default());
    }

    #[test]
    fn cli_override_beats_user_toml() {
        let text = r#"
            [model]
            profile = "workstation"
            backend_url = "http://example:1"
        "#;
        let mut cfg = Config::from_toml_str(text).unwrap();
        let overrides = ConfigOverrides {
            model_profile: Some(ModelProfile::Server),
            model_backend_url: Some("http://override:9".into()),
            ..Default::default()
        };
        cfg.apply_overrides(&overrides);
        assert_eq!(cfg.model.profile, ModelProfile::Server);
        assert_eq!(cfg.model.backend_url, "http://override:9");
    }

    #[test]
    fn unknown_top_level_key_is_rejected() {
        let text = r#"
            [model]
            profile = "server"

            [nonsense]
            answer = 42
        "#;
        let err = Config::from_toml_str(text).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("unknown"),
            "expected unknown-key error, got {msg}"
        );
    }

    #[test]
    fn unknown_field_inside_section_is_rejected() {
        let text = r#"
            [model]
            profile = "server"
            color = "red"
        "#;
        let err = Config::from_toml_str(text).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("color"),
            "expected error mentioning field, got {msg}"
        );
    }

    #[test]
    fn override_field_uses_renamed_key() {
        let text = r#"
            [model]
            override = "qwen2.5-coder:7b"
        "#;
        let cfg = Config::from_toml_str(text).unwrap();
        assert_eq!(cfg.model.override_name.as_deref(), Some("qwen2.5-coder:7b"));
    }

    #[test]
    fn load_layered_returns_defaults_when_no_file() {
        let cfg = Config::load_layered(None, &ConfigOverrides::default()).unwrap();
        assert_eq!(cfg, Config::defaults());
    }

    #[test]
    fn load_layered_reads_file_then_applies_overrides() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            r#"
                [model]
                profile = "workstation"
                backend_url = "http://from-file:1"

                [budgets]
                max_tokens_per_task = 1000
            "#,
        )
        .unwrap();

        let overrides = ConfigOverrides {
            model_backend_url: Some("http://from-cli:2".into()),
            ..Default::default()
        };
        let cfg = Config::load_layered(Some(&path), &overrides).unwrap();
        assert_eq!(cfg.model.profile, ModelProfile::Workstation); // from file
        assert_eq!(cfg.model.backend_url, "http://from-cli:2"); // from CLI
        assert_eq!(cfg.budgets.max_tokens_per_task, 1000); // from file
                                                           // budget fields not in the file still hold defaults
        assert_eq!(
            cfg.budgets.max_tool_calls_per_task,
            default_max_tool_calls()
        );
    }

    #[test]
    fn load_layered_missing_path_falls_back_to_defaults() {
        let cfg = Config::load_layered(
            Some(Path::new("/definitely/does/not/exist.toml")),
            &ConfigOverrides::default(),
        )
        .unwrap();
        assert_eq!(cfg, Config::defaults());
    }
}
