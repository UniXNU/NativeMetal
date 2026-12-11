// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Tier 1 (7 golden `.raw` SHA-256), Tier 2 (170-`.rd` 4-flag manifest),
//! and Tier 3 (`metal_trace.jsonl` streaming normalizer) runners enforcing Contract 7.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use native_metal_schema::{TestResultClass, ADRENO740_CHIP_ID};

use crate::report::{AcceptanceReport, CaseResult};
use crate::sha256::sha256_file_hex;

#[derive(Debug, Clone)]
pub struct Tier1GoldenSpec {
    pub case_name: String,
    pub raw_file: String,
    pub expected_sha256: String,
    pub expected_bytes: u64,
    pub width: u32,
    pub height: u32,
    pub pixel_format: u32,
    pub supported: bool,
}

/// Authoritative 7 golden `.raw` cases + 1 honest unsupported probe from
/// `03_metal_traces/golden_pixels/boot2_capture_boundary_api_boundary_report.json`.
pub fn builtin_tier1_specs() -> Vec<Tier1GoldenSpec> {
    vec![
        Tier1GoldenSpec {
            case_name: "function_constants_solid".into(),
            raw_file: "boundary_func_constants.raw".into(),
            expected_sha256: "9eda9550c03c1d346016367834d606e9c12b80259e20fedbbb0cbce5b4f616f8".into(),
            expected_bytes: 1_048_576,
            width: 512,
            height: 512,
            pixel_format: 80,
            supported: true,
        },
        Tier1GoldenSpec {
            case_name: "msaa4x_depth_stencil_16vp".into(),
            raw_file: "boundary_msaa4x_ds.raw".into(),
            expected_sha256: "75c2cf686d52a9d3c89b0af0b0e99b29bc09ca8dc21a77666783f7c0ec49d3db".into(),
            expected_bytes: 1_048_576,
            width: 512,
            height: 512,
            pixel_format: 80,
            supported: true,
        },
        Tier1GoldenSpec {
            case_name: "swizzle_blit_heap_indirect".into(),
            raw_file: "boundary_swizzle_indirect.raw".into(),
            expected_sha256: "b7997c60612a8f60f104b19583162aaac7dde1f1ab2e8ef7c9b935550e2b0aa8".into(),
            expected_bytes: 262_144,
            width: 256,
            height: 256,
            pixel_format: 80,
            supported: true,
        },
        Tier1GoldenSpec {
            case_name: "edr_rgba16f_nocopy_linear".into(),
            raw_file: "boundary_edr_rgba16f.raw".into(),
            expected_sha256: "57cb1bec127cab3636a27cd206e1960feb43f85a1f092342737d84690472aa26".into(),
            expected_bytes: 524_288,
            width: 256,
            height: 256,
            pixel_format: 115,
            supported: true,
        },
        Tier1GoldenSpec {
            case_name: "probe_tile_pipeline".into(),
            raw_file: String::new(),
            expected_sha256: String::new(),
            expected_bytes: 0,
            width: 0,
            height: 0,
            pixel_format: 0,
            supported: false,
        },
        Tier1GoldenSpec {
            case_name: "ycbcr_420v".into(),
            raw_file: "ycbcr_420v.raw".into(),
            expected_sha256: "07ce1b17b89d5968d996b33110b09ea7c0227629359304717a345665c8d70cf1".into(),
            expected_bytes: 921_600,
            width: 640,
            height: 360,
            pixel_format: 80,
            supported: true,
        },
        Tier1GoldenSpec {
            case_name: "ycbcr_420f".into(),
            raw_file: "ycbcr_420f.raw".into(),
            expected_sha256: "07ce1b17b89d5968d996b33110b09ea7c0227629359304717a345665c8d70cf1".into(),
            expected_bytes: 921_600,
            width: 640,
            height: 360,
            pixel_format: 80,
            supported: true,
        },
        Tier1GoldenSpec {
            case_name: "ycbcr_p010_x420".into(),
            raw_file: "ycbcr_p010_x420.raw".into(),
            expected_sha256: "9fef888785dd2e489bed6bb46108b2054856cbc5ddb9255c3a48e6b68ce01677".into(),
            expected_bytes: 921_600,
            width: 640,
            height: 360,
            pixel_format: 80,
            supported: true,
        },
    ]
}

/// Verifies either the golden capture archive itself (`candidate_dir == golden_dir`) or
/// candidate `.raw` outputs produced by `NativeMetal` against all 7 golden SHA-256 hashes.
/// Contract 7: `probe_tile_pipeline` (`supported == false`) is ALWAYS classified `Unsupported`.
pub fn verify_tier1_golden_pixels(candidate_dir: &Path) -> AcceptanceReport {
    let mut report = AcceptanceReport::new("tier1_sheng_api_boundary", ADRENO740_CHIP_ID);
    for spec in builtin_tier1_specs() {
        if !spec.supported {
            report.push(CaseResult {
                tier: "tier1".into(),
                name: spec.case_name,
                class: TestResultClass::Unsupported,
                detail: "probe_tile_pipeline unsupported in golden capture (Contract 7: never reported as pass)".into(),
                expected_sha256: None,
                actual_sha256: None,
            });
            continue;
        }
        let direct = candidate_dir.join(&spec.raw_file);
        let prefixed = candidate_dir.join(format!("boot2_capture_boundary_{}", spec.raw_file));
        let path = if direct.is_file() { direct } else { prefixed };
        if !path.is_file() {
            report.push(CaseResult {
                tier: "tier1".into(),
                name: spec.case_name,
                class: TestResultClass::Missing,
                detail: format!("missing candidate file: {}", path.display()),
                expected_sha256: Some(spec.expected_sha256),
                actual_sha256: None,
            });
            continue;
        }
        match sha256_file_hex(&path) {
            Ok((bytes, hex)) if bytes == spec.expected_bytes && hex == spec.expected_sha256 => {
                report.push(CaseResult {
                    tier: "tier1".into(),
                    name: spec.case_name,
                    class: TestResultClass::Pass,
                    detail: format!(
                        "{}x{} fmt={} ({bytes} B) SHA-256 exact match",
                        spec.width, spec.height, spec.pixel_format
                    ),
                    expected_sha256: Some(spec.expected_sha256),
                    actual_sha256: Some(hex),
                });
            }
            Ok((bytes, hex)) => {
                report.push(CaseResult {
                    tier: "tier1".into(),
                    name: spec.case_name,
                    class: TestResultClass::PixelMismatch,
                    detail: format!(
                        "size/hash mismatch: got {bytes} B (expected {}), sha256={hex}",
                        spec.expected_bytes
                    ),
                    expected_sha256: Some(spec.expected_sha256),
                    actual_sha256: Some(hex),
                });
            }
            Err(e) => {
                report.push(CaseResult {
                    tier: "tier1".into(),
                    name: spec.case_name,
                    class: TestResultClass::Fault,
                    detail: format!("read error: {e}"),
                    expected_sha256: Some(spec.expected_sha256),
                    actual_sha256: None,
                });
            }
        }
    }
    report
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Tier2ManifestSummary {
    pub rd_total: usize,
    pub rd_decode_pass: usize,
    pub shader_binding_complete: usize,
    pub resource_binding_complete: usize,
    pub pixel_replay_available: usize,
}

/// Audits `manifests/rd_170_manifest.json` under strict Contract 7 rules:
/// - `rd_decode_pass` counts packet-decode coverage ONLY.
/// - Any `.rd` with `pixel_replay_available == false` is classified `RequiresFixture`
///   for pixel-level replay (NEVER counted as pixel `Pass`).
pub fn audit_tier2_rd_manifest(manifest_path: &Path) -> Result<(Tier2ManifestSummary, AcceptanceReport), String> {
    let text = fs::read_to_string(manifest_path)
        .map_err(|e| format!("failed to read {}: {e}", manifest_path.display()))?;
    let mut sum = Tier2ManifestSummary::default();
    let mut report = AcceptanceReport::new("tier2_rd_170_manifest", ADRENO740_CHIP_ID);

    // Parse entries line-by-line (each object in `entries[]` has `"rd_file"` and 4 boolean flags).
    let mut cur_file: Option<String> = None;
    let mut dec = false;
    let mut sh = false;
    let mut res = false;
    let mut pix = false;

    let flush_entry = |file: String,
                       dec: bool,
                       sh: bool,
                       res: bool,
                       pix: bool,
                       sum: &mut Tier2ManifestSummary,
                       rep: &mut AcceptanceReport| {
        sum.rd_total += 1;
        if dec { sum.rd_decode_pass += 1; }
        if sh { sum.shader_binding_complete += 1; }
        if res { sum.resource_binding_complete += 1; }
        if pix { sum.pixel_replay_available += 1; }

        let (cls, detail) = if !dec {
            (TestResultClass::Fault, "rd_decode_pass=false".to_string())
        } else if !pix {
            (
                TestResultClass::RequiresFixture,
                format!(
                    "rd_decode_pass=true shader_binding_complete={sh} resource_binding_complete={res} pixel_replay_available=false (Contract 7)"
                ),
            )
        } else {
            (TestResultClass::NotTested, "pixel_replay_available=true; awaiting live tablet replay".to_string())
        };
        rep.push(CaseResult {
            tier: "tier2".into(),
            name: file,
            class: cls,
            detail,
            expected_sha256: None,
            actual_sha256: None,
        });
    };

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if let Some(val) = extract_json_string(line, "\"rd_file\"") {
            if let Some(prev) = cur_file.take() {
                flush_entry(prev, dec, sh, res, pix, &mut sum, &mut report);
            }
            cur_file = Some(val);
            dec = false;
            sh = false;
            res = false;
            pix = false;
        } else if cur_file.is_some() {
            if line.starts_with("\"rd_decode_pass\"") {
                dec = line.contains("true");
            } else if line.starts_with("\"shader_binding_complete\"") {
                sh = line.contains("true");
            } else if line.starts_with("\"resource_binding_complete\"") {
                res = line.contains("true");
            } else if line.starts_with("\"pixel_replay_available\"") {
                pix = line.contains("true");
            }
        }
    }
    if let Some(prev) = cur_file.take() {
        flush_entry(prev, dec, sh, res, pix, &mut sum, &mut report);
    }

    if sum.rd_total == 0 {
        return Err("no entries parsed from rd_170_manifest.json".into());
    }
    Ok((sum, report))
}

#[derive(Debug, Default, Clone)]
pub struct Tier3TraceSummary {
    pub total_records: u64,
    pub event_counts: BTreeMap<String, u64>,
    pub external_surface_refs: u64,
    pub missing_texture_snapshots: u64,
    pub replayable_without_fixture: u64,
}

/// Streams `metal_trace.jsonl` (potentially 170+ MiB, 600k+ lines) with bounded RAM,
/// classifying records lacking external texture/IOSurface byte snapshots as `RequiresFixture`.
pub fn normalize_tier3_metal_trace(
    jsonl_path: &Path,
    max_lines: Option<u64>,
) -> Result<(Tier3TraceSummary, AcceptanceReport), String> {
    let f = File::open(jsonl_path)
        .map_err(|e| format!("failed to open {}: {e}", jsonl_path.display()))?;
    let reader = BufReader::with_capacity(128 * 1024, f);
    let mut sum = Tier3TraceSummary::default();

    for line_res in reader.lines() {
        if let Some(limit) = max_lines {
            if sum.total_records >= limit {
                break;
            }
        }
        let line = line_res.map_err(|e| format!("read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        sum.total_records += 1;

        let kind = extract_json_string(trimmed, "\"op\"")
            .or_else(|| extract_json_string(trimmed, "\"event\""))
            .or_else(|| extract_json_string(trimmed, "\"type\""))
            .or_else(|| extract_json_string(trimmed, "\"method\""))
            .unwrap_or_else(|| "unknown".into());
        *sum.event_counts.entry(kind).or_insert(0) += 1;

        let mentions_iosurface = trimmed.contains("iosurface") || trimmed.contains("IOSurface");
        let mentions_texture = trimmed.contains("texture") || trimmed.contains("Texture");
        let has_inline_bytes = trimmed.contains("\"pixel_bytes\"") || trimmed.contains("\"snapshot_file\"");
        if mentions_iosurface {
            sum.external_surface_refs += 1;
        }
        if (mentions_iosurface || mentions_texture) && !has_inline_bytes {
            sum.missing_texture_snapshots += 1;
        } else {
            sum.replayable_without_fixture += 1;
        }
    }

    let mut report = AcceptanceReport::new("tier3_metal_trace_normalizer", ADRENO740_CHIP_ID);
    let cls = if sum.total_records == 0 {
        TestResultClass::Missing
    } else if sum.missing_texture_snapshots > 0 {
        TestResultClass::RequiresFixture
    } else {
        TestResultClass::NotTested
    };
    report.push(CaseResult {
        tier: "tier3".into(),
        name: jsonl_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "metal_trace.jsonl".into()),
        class: cls,
        detail: format!(
            "streamed {} records ({} unique ops, {} iosurface refs, {} records missing external texture snapshots -> requires_fixture)",
            sum.total_records,
            sum.event_counts.len(),
            sum.external_surface_refs,
            sum.missing_texture_snapshots
        ),
        expected_sha256: None,
        actual_sha256: None,
    });
    Ok((sum, report))
}

fn extract_json_string(haystack: &str, key: &str) -> Option<String> {
    let idx = haystack.find(key)?;
    let rest = &haystack[idx + key.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let bytes = after_colon.as_bytes();
    let mut out = String::new();
    let mut i = 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            out.push(bytes[i + 1] as char);
            i += 2;
        } else if bytes[i] == b'"' {
            return Some(out);
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    None
}
