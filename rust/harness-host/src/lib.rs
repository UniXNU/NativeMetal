// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Host automated regression harness for NativeMetal Tier 1 / Tier 2 / Tier 3
//! and live BusyBox `pm4-runner` NMRP v1.0 execution.
//!
//! Enforces Contract 5 (bounded NMRP RPC + chunked 32 MiB readback + fault/recovery)
//! and Contract 7 (strict 8-class acceptance reporting; non-pass NEVER counted as pass).

pub mod bench;
pub mod report;
pub mod rpc_client;
pub mod sha256;
pub mod smoke_3d;
pub mod smoke_frame2;
pub mod tiers;

pub use report::{AcceptanceReport, CaseResult, ClassCounts};
pub use rpc_client::{
    verify_fault_isolation_and_recovery, verify_real_gpu_hang_recovery, FaultRecoveryReport,
    GpuHangRecoveryReport, HelloInfo, NmrpClient,
    RpcClientError, RpcRemoteError, SubmitReply, NMRP_SAFE_CHUNK_BYTES,
};
pub use smoke_3d::{
    run_rpc_bisect_gmem, run_rpc_bisect_sysmem, run_rpc_smoke_3d, Smoke3dCaseOutcome,
    Smoke3dSuiteReport,
};
pub use smoke_frame2::run_rpc_smoke_frame2;
pub use tiers::{
    audit_tier2_rd_manifest, builtin_tier1_specs, normalize_tier3_metal_trace,
    verify_tier1_golden_pixels, Tier1GoldenSpec, Tier2ManifestSummary, Tier3TraceSummary,
};

#[cfg(test)]
mod tests {
    use super::*;
    use native_metal_schema::{
        decode_rpc_frame, encode_rpc_frame, rpc_flags, RpcErrorCode, RpcMessageType,
        TestResultClass, NM_RPC_HEADER_BYTES,
    };
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::Path;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn sha256_nist_abc_vector() {
        assert_eq!(
            sha256::sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn tier1_verifies_real_7_golden_raw_files_and_marks_tile_probe_unsupported() {
        let golden_dir = Path::new(
            "/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture/03_metal_traces/golden_pixels",
        );
        if !golden_dir.is_dir() {
            return;
        }
        let rep = verify_tier1_golden_pixels(golden_dir);
        assert_eq!(rep.counts.pass, 7, "all 7 real golden .raw files must SHA-256 match");
        assert_eq!(rep.counts.unsupported, 1, "probe_tile_pipeline must stay Unsupported");
        assert_eq!(rep.counts.pixel_mismatch, 0);
        assert_eq!(rep.counts.missing, 0);
        assert!(!rep.counts.all_passed(), "Contract 7: unsupported case prevents all_passed=true");
        let json = rep.to_json();
        assert!(json.contains("\"unsupported\": 1"));
        assert!(json.contains("\"pass\": 7"));
    }

    #[test]
    fn tier2_audits_170_rd_manifest_with_contract7_honesty() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../manifests/rd_170_manifest.json");
        let (sum, rep) = audit_tier2_rd_manifest(&manifest).unwrap();
        assert_eq!(sum.rd_total, 170);
        assert_eq!(sum.rd_decode_pass, 170);
        assert_eq!(sum.shader_binding_complete, 73);
        assert_eq!(sum.resource_binding_complete, 0);
        assert_eq!(sum.pixel_replay_available, 0);
        assert_eq!(rep.counts.pass, 0, "Contract 7: 0 pixel_replay_available => 0 fake pixel passes!");
        assert_eq!(rep.counts.requires_fixture, 170);
    }

    #[test]
    fn tier3_streams_metal_trace_honestly() {
        let trace = Path::new(
            "/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture/03_metal_traces/metal_trace.jsonl",
        );
        if !trace.is_file() {
            return;
        }
        let (sum, rep) = normalize_tier3_metal_trace(trace, Some(2000)).unwrap();
        assert_eq!(sum.total_records, 2000);
        assert!(sum.missing_texture_snapshots > 0);
        assert_eq!(rep.counts.requires_fixture, 1);
        assert_eq!(rep.counts.pass, 0);
    }

    #[test]
    fn rpc_client_chunks_17mib_bo_read_across_multiple_frames() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // 17 MiB > 16 MiB max frame => MUST be split into 15 MiB + 2 MiB frames!
        let total_size = 17 * 1024 * 1024usize;
        let srv = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut frames_seen = 0u32;
            loop {
                let mut hdr = [0u8; NM_RPC_HEADER_BYTES];
                if s.read_exact(&mut hdr).is_err() {
                    break;
                }
                let plen = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
                let mut raw = vec![0u8; NM_RPC_HEADER_BYTES + plen];
                raw[..NM_RPC_HEADER_BYTES].copy_from_slice(&hdr);
                if plen > 0 {
                    s.read_exact(&mut raw[NM_RPC_HEADER_BYTES..]).unwrap();
                }
                let (h, p) = decode_rpc_frame(&raw).unwrap();
                if h.message_type == RpcMessageType::BoRead as u16 {
                    frames_seen += 1;
                    let off = u64::from_le_bytes(p[8..16].try_into().unwrap()) as usize;
                    let len = u32::from_le_bytes(p[16..20].try_into().unwrap()) as usize;
                    assert!(len <= NMRP_SAFE_CHUNK_BYTES);
                    let mut reply = vec![0u8; len];
                    for (i, b) in reply.iter_mut().enumerate() {
                        *b = ((off + i) & 0xFF) as u8;
                    }
                    let f = encode_rpc_frame(
                        RpcMessageType::BoRead,
                        h.request_id,
                        h.session_id,
                        rpc_flags::IS_RESPONSE,
                        &reply,
                    )
                    .unwrap();
                    s.write_all(&f).unwrap();
                } else if h.message_type == RpcMessageType::SessionOpen as u16 {
                    let mut rep = Vec::new();
                    rep.extend_from_slice(&1u32.to_le_bytes());
                    rep.extend_from_slice(&1u64.to_le_bytes());
                    let f = encode_rpc_frame(
                        RpcMessageType::SessionOpen,
                        h.request_id,
                        1,
                        rpc_flags::IS_RESPONSE,
                        &rep,
                    )
                    .unwrap();
                    s.write_all(&f).unwrap();
                } else {
                    let mut err = Vec::new();
                    err.extend_from_slice(&(RpcErrorCode::UnsupportedOp as u32).to_le_bytes());
                    err.extend_from_slice(&(TestResultClass::Unsupported as u32).to_le_bytes());
                    err.extend_from_slice(&0u32.to_le_bytes());
                    err.extend_from_slice(&0u32.to_le_bytes());
                    err.extend_from_slice(&0u64.to_le_bytes());
                    let f = encode_rpc_frame(
                        RpcMessageType::ErrorReply,
                        h.request_id,
                        h.session_id,
                        rpc_flags::IS_RESPONSE | rpc_flags::IS_ERROR,
                        &err,
                    )
                    .unwrap();
                    s.write_all(&f).unwrap();
                }
            }
            frames_seen
        });

        let mut client = NmrpClient::connect(addr, Duration::from_secs(5)).unwrap();
        client.session_open().unwrap();
        let data = client.bo_read(42, 0, total_size).unwrap();
        assert_eq!(data.len(), total_size);
        assert_eq!(data[0], 0);
        assert_eq!(data[NMRP_SAFE_CHUNK_BYTES], (NMRP_SAFE_CHUNK_BYTES & 0xFF) as u8);
        assert_eq!(data[total_size - 1], ((total_size - 1) & 0xFF) as u8);
        drop(client);
        let frames_seen = srv.join().unwrap();
        assert_eq!(frames_seen, 2, "17 MiB readback must split cleanly across 2 NMRP frames");
    }
}
