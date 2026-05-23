//! `forge init` support: build a starter `Config` from a hardware snapshot
//! and write it to `~/.forge/config.toml`.

use std::fs;
use std::path::Path;

use thiserror::Error;

use forge_types::{Config, ConfigError, ModelProfile};

use crate::hw::HwSnapshot;

#[derive(Debug, Error)]
pub enum InitError {
    #[error("failed to write {path}: {source}")]
    Write {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Config(#[from] ConfigError),
}

/// Build a starter `Config` from a hardware snapshot.
pub fn config_for(snap: &HwSnapshot) -> Config {
    let mut cfg = Config::defaults();
    cfg.model.profile = crate::hw::pick_profile(snap);
    cfg
}

/// Write `cfg` to `path`, creating parent directories as needed. Does NOT
/// overwrite if `path` already exists; caller must remove it first.
pub fn write_config(cfg: &Config, path: &Path) -> Result<(), InitError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| InitError::Write {
            path: parent.display().to_string(),
            source,
        })?;
    }
    let text = cfg.to_toml_string()?;
    fs::write(path, text).map_err(|source| InitError::Write {
        path: path.display().to_string(),
        source,
    })?;
    Ok(())
}

/// Convenience: pick the default model name for a profile. Kept in this
/// module so callers don't need to encode SPEC §7.5 themselves.
pub fn default_model_for(profile: ModelProfile) -> &'static str {
    match profile {
        ModelProfile::LaptopCpu => "qwen2.5-coder:7b-instruct-q4_K_M",
        ModelProfile::LaptopGpu => "qwen2.5-coder:14b-instruct-q5_K_M",
        ModelProfile::Workstation => "qwen2.5-coder:32b-instruct-q5_K_M",
        ModelProfile::Server => "deepseek-coder-v2:instruct",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw::{GpuKind, Platform};

    fn workstation_snapshot() -> HwSnapshot {
        HwSnapshot {
            ram_gb: 64,
            vram_gb: Some(24),
            platform: Platform::Linux,
            gpu_kind: Some(GpuKind::Nvidia("RTX 4090".into())),
        }
    }

    #[test]
    fn config_for_workstation_snapshot() {
        let cfg = config_for(&workstation_snapshot());
        assert_eq!(cfg.model.profile, ModelProfile::Workstation);
    }

    #[test]
    fn write_then_reload_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("config.toml");
        let cfg = config_for(&workstation_snapshot());
        write_config(&cfg, &path).unwrap();

        let reloaded = Config::from_path(&path).unwrap();
        assert_eq!(reloaded, cfg);
    }

    #[test]
    fn default_model_table() {
        assert!(default_model_for(ModelProfile::Workstation).contains("32b"));
        assert!(default_model_for(ModelProfile::LaptopCpu).contains("7b"));
    }
}
