//! Shared types, errors, and config structs used across the Forge workspace.

pub mod config;

pub use config::{
    BudgetConfig, Config, ConfigError, ConfigOverrides, LlmBackend, McpConfig, McpServerConfig,
    ModelConfig, ModelProfile,
};
