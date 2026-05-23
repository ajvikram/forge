//! Hardware probe: best-effort detection of RAM, GPU, and platform; used to
//! pick a default `ModelProfile` for fresh installs.
//!
//! Parsers are split out from the command-running so they can be snapshot-
//! tested on captured fixtures without depending on the host machine.

use std::process::Command;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::warn;

use forge_types::ModelProfile;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HwSnapshot {
    pub ram_gb: u32,
    /// Effective VRAM in GB. For Apple Silicon, this is a fraction of unified
    /// RAM (see [`apple_unified_vram_gb`]). `None` when no GPU is detected.
    pub vram_gb: Option<u32>,
    pub platform: Platform,
    pub gpu_kind: Option<GpuKind>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Platform {
    MacOs,
    Linux,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind", content = "name")]
pub enum GpuKind {
    AppleSilicon,
    Nvidia(String),
    Other(String),
}

#[derive(Debug, Error)]
pub enum HwError {
    #[error("failed to run {tool}: {source}")]
    Spawn {
        tool: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("could not parse output of {tool}: {detail}")]
    Parse { tool: &'static str, detail: String },
}

/// Pick a profile from a snapshot per SPEC §7.5.
pub fn pick_profile(snap: &HwSnapshot) -> ModelProfile {
    // Apple Silicon uses unified memory: even a 32 GB Mac's "effective VRAM"
    // (24 GB) trips the Workstation threshold numerically, but in practice it
    // doesn't have the headroom for the 32B Q5 model. Cap it at LaptopGpu
    // unless the RAM crosses workstation-class.
    if matches!(snap.gpu_kind, Some(GpuKind::AppleSilicon)) {
        return if snap.ram_gb >= 64 {
            ModelProfile::Workstation
        } else if snap.ram_gb >= 16 {
            ModelProfile::LaptopGpu
        } else {
            ModelProfile::LaptopCpu
        };
    }
    match snap.vram_gb {
        Some(v) if v >= 48 => ModelProfile::Server,
        Some(v) if v >= 24 => ModelProfile::Workstation,
        Some(_) if snap.ram_gb >= 16 => ModelProfile::LaptopGpu,
        _ => ModelProfile::LaptopCpu,
    }
}

/// Apple Silicon trick (M0-R4): treat unified RAM × 0.75 as available VRAM.
pub fn apple_unified_vram_gb(ram_gb: u32) -> u32 {
    (ram_gb as f32 * 0.75) as u32
}

/// Run the host probe. Best-effort: a missing command yields a partial
/// snapshot rather than an error.
pub fn probe() -> Result<HwSnapshot, HwError> {
    if cfg!(target_os = "macos") {
        probe_macos()
    } else if cfg!(target_os = "linux") {
        probe_linux()
    } else {
        Ok(HwSnapshot {
            ram_gb: 0,
            vram_gb: None,
            platform: Platform::Other,
            gpu_kind: None,
        })
    }
}

fn probe_macos() -> Result<HwSnapshot, HwError> {
    let ram_gb = run_capture("sysctl", &["-n", "hw.memsize"])
        .ok()
        .and_then(|out| parse_sysctl_memsize(&out))
        .unwrap_or(0);
    let displays = run_capture("system_profiler", &["SPDisplaysDataType"]).unwrap_or_default();
    let gpu_kind = parse_system_profiler_gpu(&displays);
    let vram_gb = match &gpu_kind {
        Some(GpuKind::AppleSilicon) => Some(apple_unified_vram_gb(ram_gb)),
        Some(_) => parse_system_profiler_vram_gb(&displays),
        None => None,
    };
    Ok(HwSnapshot {
        ram_gb,
        vram_gb,
        platform: Platform::MacOs,
        gpu_kind,
    })
}

fn probe_linux() -> Result<HwSnapshot, HwError> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let ram_gb = parse_meminfo_total_gb(&meminfo).unwrap_or(0);

    let (gpu_kind, vram_gb) = if let Ok(xml) = run_capture("nvidia-smi", &["-q", "-x"]) {
        let name = parse_nvidia_smi_name(&xml);
        let vram = parse_nvidia_smi_vram_gb(&xml);
        (name.map(GpuKind::Nvidia), vram)
    } else if let Ok(lspci) = run_capture("lspci", &[]) {
        (parse_lspci_gpu(&lspci), None)
    } else {
        (None, None)
    };
    Ok(HwSnapshot {
        ram_gb,
        vram_gb,
        platform: Platform::Linux,
        gpu_kind,
    })
}

fn run_capture(cmd: &'static str, args: &[&str]) -> Result<String, HwError> {
    match Command::new(cmd).args(args).output() {
        Ok(out) if out.status.success() => Ok(String::from_utf8_lossy(&out.stdout).into_owned()),
        Ok(out) => {
            warn!(
                tool = cmd,
                status = ?out.status,
                "probe command failed; treating as missing"
            );
            Err(HwError::Spawn {
                tool: cmd,
                source: std::io::Error::other(format!("exit status {:?}", out.status)),
            })
        }
        Err(e) => Err(HwError::Spawn {
            tool: cmd,
            source: e,
        }),
    }
}

// --- pure parsers (snapshot-testable) ---

/// Parse `sysctl -n hw.memsize` output (one integer in bytes). Returns GB.
pub fn parse_sysctl_memsize(s: &str) -> Option<u32> {
    let bytes: u64 = s.trim().parse().ok()?;
    Some((bytes / 1024 / 1024 / 1024) as u32)
}

/// Parse `MemTotal:` from `/proc/meminfo` (value in kB). Returns GB.
pub fn parse_meminfo_total_gb(s: &str) -> Option<u32> {
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some((kb / 1024 / 1024) as u32);
        }
    }
    None
}

/// Detect GPU kind from `system_profiler SPDisplaysDataType` output.
pub fn parse_system_profiler_gpu(s: &str) -> Option<GpuKind> {
    let lower = s.to_lowercase();
    if lower.contains("apple m") || lower.contains("apple gpu") {
        Some(GpuKind::AppleSilicon)
    } else if let Some(idx) = lower.find("chipset model:") {
        let rest = &s[idx..];
        let line = rest.lines().next()?;
        let name = line.split_once(':')?.1.trim().to_string();
        if name.to_lowercase().contains("nvidia") {
            Some(GpuKind::Nvidia(name))
        } else {
            Some(GpuKind::Other(name))
        }
    } else {
        None
    }
}

/// Best-effort VRAM parse from `system_profiler` output ("VRAM (Total): 8 GB").
pub fn parse_system_profiler_vram_gb(s: &str) -> Option<u32> {
    for line in s.lines() {
        let line = line.trim();
        if line.to_lowercase().starts_with("vram") {
            let after_colon = line.split_once(':')?.1.trim();
            let num: String = after_colon
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            let n: u32 = num.parse().ok()?;
            let unit = after_colon[num.len()..].trim().to_lowercase();
            return Some(if unit.starts_with("mb") { n / 1024 } else { n });
        }
    }
    None
}

/// Pull the first `<product_name>` from `nvidia-smi -q -x`.
pub fn parse_nvidia_smi_name(xml: &str) -> Option<String> {
    extract_xml_tag(xml, "product_name")
}

/// Sum `<fb_memory_usage><total>NN MiB</total>` across GPUs.
pub fn parse_nvidia_smi_vram_gb(xml: &str) -> Option<u32> {
    let mut total_mib: u64 = 0;
    let mut cursor = xml;
    while let Some(idx) = cursor.find("<fb_memory_usage>") {
        cursor = &cursor[idx..];
        if let Some(val) = extract_xml_tag(cursor, "total") {
            let num: String = val.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = num.parse::<u64>() {
                total_mib += n;
            }
        }
        cursor = &cursor[1..];
    }
    if total_mib == 0 {
        None
    } else {
        Some((total_mib / 1024) as u32)
    }
}

/// Extract the inner text of the first `<tag>...</tag>` occurrence.
fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)? + start;
    Some(xml[start..end].trim().to_string())
}

/// Best-effort GPU detection from `lspci` output.
pub fn parse_lspci_gpu(s: &str) -> Option<GpuKind> {
    for line in s.lines() {
        let lower = line.to_lowercase();
        if lower.contains("vga compatible controller") || lower.contains("3d controller") {
            let name = line.split_once(':')?.1.trim().to_string();
            return Some(if name.to_lowercase().contains("nvidia") {
                GpuKind::Nvidia(name)
            } else {
                GpuKind::Other(name)
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_profile_server_when_lots_of_vram() {
        let s = HwSnapshot {
            ram_gb: 128,
            vram_gb: Some(80),
            platform: Platform::Linux,
            gpu_kind: Some(GpuKind::Nvidia("A100".into())),
        };
        assert_eq!(pick_profile(&s), ModelProfile::Server);
    }

    #[test]
    fn pick_profile_workstation_with_24gb_vram() {
        let s = HwSnapshot {
            ram_gb: 64,
            vram_gb: Some(24),
            platform: Platform::Linux,
            gpu_kind: Some(GpuKind::Nvidia("RTX 4090".into())),
        };
        assert_eq!(pick_profile(&s), ModelProfile::Workstation);
    }

    #[test]
    fn pick_profile_laptop_gpu_for_m_series_32gb() {
        let s = HwSnapshot {
            ram_gb: 32,
            vram_gb: Some(apple_unified_vram_gb(32)),
            platform: Platform::MacOs,
            gpu_kind: Some(GpuKind::AppleSilicon),
        };
        assert_eq!(pick_profile(&s), ModelProfile::LaptopGpu);
    }

    #[test]
    fn pick_profile_workstation_for_apple_silicon_with_64gb_unified() {
        let s = HwSnapshot {
            ram_gb: 64,
            vram_gb: Some(apple_unified_vram_gb(64)),
            platform: Platform::MacOs,
            gpu_kind: Some(GpuKind::AppleSilicon),
        };
        assert_eq!(pick_profile(&s), ModelProfile::Workstation);
    }

    #[test]
    fn pick_profile_laptop_cpu_when_no_gpu_and_low_ram() {
        let s = HwSnapshot {
            ram_gb: 8,
            vram_gb: None,
            platform: Platform::Linux,
            gpu_kind: None,
        };
        assert_eq!(pick_profile(&s), ModelProfile::LaptopCpu);
    }

    #[test]
    fn parse_sysctl_memsize_64gb() {
        // 64 GB exactly
        let bytes = 64u64 * 1024 * 1024 * 1024;
        assert_eq!(parse_sysctl_memsize(&format!("{bytes}\n")), Some(64));
    }

    #[test]
    fn parse_meminfo_basic() {
        let s = "MemTotal:       65872364 kB\nMemFree: 100 kB\n";
        assert_eq!(parse_meminfo_total_gb(s), Some(62));
    }

    #[test]
    fn parse_system_profiler_apple_silicon() {
        let s = "      Chipset Model: Apple M2 Pro\n      Type: GPU\n";
        assert_eq!(parse_system_profiler_gpu(s), Some(GpuKind::AppleSilicon));
    }

    #[test]
    fn parse_system_profiler_nvidia_discrete() {
        let s = "      Chipset Model: NVIDIA GeForce GT 750M\n      VRAM (Total): 2048 MB\n";
        let gpu = parse_system_profiler_gpu(s).unwrap();
        match gpu {
            GpuKind::Nvidia(name) => assert!(name.contains("NVIDIA")),
            other => panic!("expected Nvidia, got {other:?}"),
        }
        assert_eq!(parse_system_profiler_vram_gb(s), Some(2));
    }

    #[test]
    fn parse_nvidia_smi_minimal() {
        let xml = r#"<?xml version="1.0" ?>
<nvidia_smi_log>
  <gpu>
    <product_name>NVIDIA GeForce RTX 4090</product_name>
    <fb_memory_usage>
      <total>24564 MiB</total>
      <used>123 MiB</used>
    </fb_memory_usage>
  </gpu>
</nvidia_smi_log>"#;
        assert_eq!(
            parse_nvidia_smi_name(xml).as_deref(),
            Some("NVIDIA GeForce RTX 4090")
        );
        assert_eq!(parse_nvidia_smi_vram_gb(xml), Some(23));
    }

    #[test]
    fn parse_lspci_finds_nvidia() {
        let s = "00:1f.0 ISA bridge: Intel Corporation\n01:00.0 VGA compatible controller: NVIDIA Corporation GA102 [RTX 3090]\n";
        let gpu = parse_lspci_gpu(s).unwrap();
        match gpu {
            GpuKind::Nvidia(name) => assert!(name.contains("NVIDIA")),
            other => panic!("expected Nvidia, got {other:?}"),
        }
    }

    #[test]
    fn parse_lspci_no_gpu() {
        assert_eq!(parse_lspci_gpu("00:1f.0 ISA bridge: Intel\n"), None);
    }
}
