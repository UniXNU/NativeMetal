// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Linux sysfs readers for Adreno 740 `devfreq` OPP, frequency, thermal zones, and devcoredump.

use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DevfreqThermalSnapshot {
    pub devfreq_path: Option<String>,
    pub cur_freq_hz: u64,
    pub min_freq_hz: u64,
    pub max_freq_hz: u64,
    pub available_freqs_hz: Vec<u64>,
    pub governor: String,
    pub thermal_millicelsius: Vec<(String, i32)>,
}

fn find_gpu_devfreq_dir() -> Option<PathBuf> {
    let entries = fs::read_dir("/sys/class/devfreq").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.contains("3d00000") || name.contains("kgsl") || name.contains("gpu") {
            return Some(entry.path());
        }
    }
    None
}

fn read_u64(path: &Path) -> u64 {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

pub fn read_devfreq_and_thermal() -> DevfreqThermalSnapshot {
    let mut snap = DevfreqThermalSnapshot::default();
    if let Some(dir) = find_gpu_devfreq_dir() {
        snap.devfreq_path = Some(dir.display().to_string());
        snap.cur_freq_hz = read_u64(&dir.join("cur_freq"));
        snap.min_freq_hz = read_u64(&dir.join("min_freq"));
        snap.max_freq_hz = read_u64(&dir.join("max_freq"));
        snap.governor = fs::read_to_string(dir.join("governor"))
            .unwrap_or_default()
            .trim()
            .to_string();
        if let Ok(raw) = fs::read_to_string(dir.join("available_frequencies")) {
            snap.available_freqs_hz = raw
                .split_whitespace()
                .filter_map(|w| w.parse::<u64>().ok())
                .collect();
        }
    }

    if let Ok(entries) = fs::read_dir("/sys/class/thermal") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("thermal_zone") {
                continue;
            }
            let p = entry.path();
            let tz_type = fs::read_to_string(p.join("type"))
                .unwrap_or_default()
                .trim()
                .to_string();
            if tz_type.contains("gpuss") || tz_type.contains("gpu") || tz_type.contains("soc") {
                if let Ok(t) = fs::read_to_string(p.join("temp")) {
                    if let Ok(mc) = t.trim().parse::<i32>() {
                        snap.thermal_millicelsius.push((tz_type, mc));
                    }
                }
            }
        }
    }
    snap
}

/// Pins GPU devfreq min/max to an exact validated frequency from `available_frequencies`.
pub fn pin_devfreq_opp(freq_hz: u64) -> Result<u64, String> {
    if freq_hz == 0 {
        return Err("frequency must be nonzero".into());
    }
    let dir = find_gpu_devfreq_dir().ok_or_else(|| "no Adreno devfreq node found".to_string())?;
    let snap = read_devfreq_and_thermal();
    if !snap.available_freqs_hz.is_empty() && !snap.available_freqs_hz.contains(&freq_hz) {
        return Err(format!(
            "requested freq {} Hz not in available_frequencies {:?}",
            freq_hz, snap.available_freqs_hz
        ));
    }
    let f_str = freq_hz.to_string();
    // Set userspace governor if available, otherwise bracket min/max.
    let _ = fs::write(dir.join("governor"), "userspace");
    let _ = fs::write(dir.join("userspace/set_freq"), &f_str);
    fs::write(dir.join("max_freq"), &f_str)
        .map_err(|e| format!("write max_freq failed: {e}"))?;
    fs::write(dir.join("min_freq"), &f_str)
        .map_err(|e| format!("write min_freq failed: {e}"))?;
    Ok(read_u64(&dir.join("cur_freq")))
}
