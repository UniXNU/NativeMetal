// SPDX-License-Identifier: BSD-2-Clause-Patent
//! NMRP v1.0 TCP client (`schema/rpc_protocol.schema`, Contract 5).
//!
//! Features:
//! - Automatic chunking of `BO_READ` > 15 MiB up to 32 MiB (`NM_RPC_MAX_READBACK_BYTES`)
//!   and `BO_WRITE` > 15 MiB so every individual frame stays strictly <= `NM_RPC_MAX_FRAME_BYTES` (16 MiB).
//! - End-to-end fault isolation & recovery verifier (`verify_fault_isolation_and_recovery`).

use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use native_metal_schema::{
    decode_rpc_frame, encode_rpc_frame, rpc_flags, NmFenceToken, NmGpuAddress, NmResourceToken,
    NmRpcFrameHeader, RpcErrorCode, RpcMessageType, TestResultClass, NM_RPC_HEADER_BYTES,
    NM_RPC_MAX_FRAME_BYTES, NM_RPC_MAX_READBACK_BYTES,
};

/// Safe per-frame payload chunk (15 MiB) guaranteeing `32 + chunk <= 16 MiB`.
pub const NMRP_SAFE_CHUNK_BYTES: usize = 15 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct RpcRemoteError {
    pub error_code: u32,
    pub result_class: u32,
    pub poisoned: bool,
    pub fault_iova: u64,
    pub detail: String,
}

#[derive(Debug)]
pub enum RpcClientError {
    Io(io::Error),
    Protocol(String),
    Remote(RpcRemoteError),
}

impl From<io::Error> for RpcClientError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HelloInfo {
    pub chip_id: u32,
    pub gmem_bytes: u32,
    pub gmem_base: u64,
    pub address_space_generation: u64,
    pub max_frame_bytes: u32,
    pub max_bos_per_session: u32,
    pub max_bo_bytes_per_session: u64,
    pub max_ibs_per_submit: u32,
    pub max_inflight_requests: u32,
    pub firmware_status_flags: u32,
    pub gmu_status_flags: u32,
    pub devfreq_cur_hz: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct SubmitReply {
    pub fence: NmFenceToken,
    pub result_class: u32,
    pub elapsed_us: u32,
}

pub struct NmrpClient {
    stream: TcpStream,
    next_req_id: u64,
    session_id: u32,
    as_generation: u64,
}

impl NmrpClient {
    pub fn connect<A: ToSocketAddrs>(addr: A, timeout: Duration) -> Result<Self, RpcClientError> {
        let sock_addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no socket address"))?;
        let stream = TcpStream::connect_timeout(&sock_addr, timeout)?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let _ = stream.set_nodelay(true);
        Ok(Self {
            stream,
            next_req_id: 1,
            session_id: 0,
            as_generation: 0,
        })
    }

    pub const fn session_id(&self) -> u32 {
        self.session_id
    }

    pub const fn address_space_generation(&self) -> u64 {
        self.as_generation
    }

    fn roundtrip(
        &mut self,
        msg_type: RpcMessageType,
        session_id: u32,
        payload: &[u8],
    ) -> Result<(NmRpcFrameHeader, Vec<u8>), RpcClientError> {
        let req_id = self.next_req_id;
        self.next_req_id += 1;
        let frame = encode_rpc_frame(msg_type, req_id, session_id, 0, payload)
            .map_err(|e| RpcClientError::Protocol(format!("encode_rpc_frame failed: {e:?}")))?;
        self.stream.write_all(&frame)?;

        let mut hdr_buf = [0u8; NM_RPC_HEADER_BYTES];
        self.stream.read_exact(&mut hdr_buf)?;
        let plen = u32::from_le_bytes(hdr_buf[20..24].try_into().unwrap()) as usize;
        if NM_RPC_HEADER_BYTES.saturating_add(plen) > NM_RPC_MAX_FRAME_BYTES as usize {
            return Err(RpcClientError::Protocol("reply frame exceeds max_frame_bytes".into()));
        }
        let mut raw = vec![0u8; NM_RPC_HEADER_BYTES + plen];
        raw[..NM_RPC_HEADER_BYTES].copy_from_slice(&hdr_buf);
        if plen > 0 {
            self.stream.read_exact(&mut raw[NM_RPC_HEADER_BYTES..])?;
        }
        let (hdr, pl) = decode_rpc_frame(&raw)
            .map_err(|e| RpcClientError::Protocol(format!("decode_rpc_frame failed: {e:?}")))?;
        if hdr.request_id != req_id {
            return Err(RpcClientError::Protocol(format!(
                "request_id mismatch: expected {req_id}, got {}",
                hdr.request_id
            )));
        }
        if (hdr.flags & rpc_flags::IS_ERROR) != 0 {
            if pl.len() < 24 {
                return Err(RpcClientError::Protocol("truncated error payload".into()));
            }
            let error_code = u32::from_le_bytes(pl[0..4].try_into().unwrap());
            let result_class = u32::from_le_bytes(pl[4..8].try_into().unwrap());
            let poisoned = u32::from_le_bytes(pl[8..12].try_into().unwrap()) != 0
                || (hdr.flags & rpc_flags::SESSION_POISONED) != 0;
            let dlen = u32::from_le_bytes(pl[12..16].try_into().unwrap()) as usize;
            let fault_iova = u64::from_le_bytes(pl[16..24].try_into().unwrap());
            let detail = if 24 + dlen <= pl.len() {
                String::from_utf8_lossy(&pl[24..24 + dlen]).into_owned()
            } else {
                String::from_utf8_lossy(&pl[24..]).into_owned()
            };
            return Err(RpcClientError::Remote(RpcRemoteError {
                error_code,
                result_class,
                poisoned,
                fault_iova,
                detail,
            }));
        }
        Ok((hdr, pl.to_vec()))
    }

    pub fn hello(&mut self) -> Result<HelloInfo, RpcClientError> {
        let (_, p) = self.roundtrip(RpcMessageType::Hello, 0, &[])?;
        if p.len() < 64 {
            return Err(RpcClientError::Protocol("short HELLO reply".into()));
        }
        let info = HelloInfo {
            chip_id: u32::from_le_bytes(p[0..4].try_into().unwrap()),
            gmem_bytes: u32::from_le_bytes(p[4..8].try_into().unwrap()),
            gmem_base: u64::from_le_bytes(p[8..16].try_into().unwrap()),
            address_space_generation: u64::from_le_bytes(p[16..24].try_into().unwrap()),
            max_frame_bytes: u32::from_le_bytes(p[24..28].try_into().unwrap()),
            max_bos_per_session: u32::from_le_bytes(p[28..32].try_into().unwrap()),
            max_bo_bytes_per_session: u64::from_le_bytes(p[32..40].try_into().unwrap()),
            max_ibs_per_submit: u32::from_le_bytes(p[40..44].try_into().unwrap()),
            max_inflight_requests: u32::from_le_bytes(p[44..48].try_into().unwrap()),
            firmware_status_flags: u32::from_le_bytes(p[48..52].try_into().unwrap()),
            gmu_status_flags: u32::from_le_bytes(p[52..56].try_into().unwrap()),
            devfreq_cur_hz: u64::from_le_bytes(p[56..64].try_into().unwrap()),
        };
        self.as_generation = info.address_space_generation;
        Ok(info)
    }

    pub fn ping(&mut self, payload: &[u8]) -> Result<Vec<u8>, RpcClientError> {
        let (_, p) = self.roundtrip(RpcMessageType::Ping, self.session_id, payload)?;
        Ok(p)
    }

    pub fn session_open(&mut self) -> Result<(u32, u64), RpcClientError> {
        let (_, p) = self.roundtrip(RpcMessageType::SessionOpen, 0, &[])?;
        if p.len() < 12 {
            return Err(RpcClientError::Protocol("short SESSION_OPEN reply".into()));
        }
        let sid = u32::from_le_bytes(p[0..4].try_into().unwrap());
        let as_gen = u64::from_le_bytes(p[4..12].try_into().unwrap());
        self.session_id = sid;
        self.as_generation = as_gen;
        Ok((sid, as_gen))
    }

    pub fn session_close(&mut self) -> Result<(), RpcClientError> {
        let sid = self.session_id;
        let _ = self.roundtrip(RpcMessageType::SessionClose, sid, &[])?;
        self.session_id = 0;
        Ok(())
    }

    pub fn bo_alloc(
        &mut self,
        size_bytes: u64,
        align_bytes: u32,
        usage_flags: u32,
        coherency_mode: u32,
    ) -> Result<(NmResourceToken, NmGpuAddress), RpcClientError> {
        let mut req = Vec::with_capacity(24);
        req.extend_from_slice(&size_bytes.to_le_bytes());
        req.extend_from_slice(&align_bytes.to_le_bytes());
        req.extend_from_slice(&usage_flags.to_le_bytes());
        req.extend_from_slice(&coherency_mode.to_le_bytes());
        req.extend_from_slice(&0u32.to_le_bytes());
        let (_, p) = self.roundtrip(RpcMessageType::BoAlloc, self.session_id, &req)?;
        if p.len() < 48 {
            return Err(RpcClientError::Protocol("short BO_ALLOC reply".into()));
        }
        let tok = NmResourceToken {
            id: u64::from_le_bytes(p[0..8].try_into().unwrap()),
            generation: u32::from_le_bytes(p[8..12].try_into().unwrap()),
            kind: u16::from_le_bytes(p[12..14].try_into().unwrap()),
            flags: u16::from_le_bytes(p[14..16].try_into().unwrap()),
        };
        let addr = NmGpuAddress {
            va: u64::from_le_bytes(p[16..24].try_into().unwrap()),
            address_space_generation: u64::from_le_bytes(p[24..32].try_into().unwrap()),
            size_bytes: u64::from_le_bytes(p[32..40].try_into().unwrap()),
            align_bytes: u32::from_le_bytes(p[40..44].try_into().unwrap()),
            flags: u32::from_le_bytes(p[44..48].try_into().unwrap()),
        };
        Ok((tok, addr))
    }

    pub fn bo_free(&mut self, bo_id: u64) -> Result<(), RpcClientError> {
        let _ = self.roundtrip(RpcMessageType::BoFree, self.session_id, &bo_id.to_le_bytes())?;
        Ok(())
    }

    /// Writes arbitrary byte slices to a remote BO, auto-chunking into <= 15 MiB NMRP frames.
    pub fn bo_write(&mut self, bo_id: u64, offset: u64, data: &[u8]) -> Result<(), RpcClientError> {
        let mut written = 0usize;
        while written < data.len() {
            let chunk = (data.len() - written).min(NMRP_SAFE_CHUNK_BYTES);
            let mut pl = Vec::with_capacity(16 + chunk);
            pl.extend_from_slice(&bo_id.to_le_bytes());
            pl.extend_from_slice(&(offset + written as u64).to_le_bytes());
            pl.extend_from_slice(&data[written..written + chunk]);
            let _ = self.roundtrip(RpcMessageType::BoWrite, self.session_id, &pl)?;
            written += chunk;
        }
        Ok(())
    }

    /// Reads up to `NM_RPC_MAX_READBACK_BYTES` (32 MiB) from a remote BO, automatically
    /// chunking reads > `NMRP_SAFE_CHUNK_BYTES` (15 MiB) across multiple NMRP frames
    /// (Contract 5 chunked readback invariant for 3048x2032 scanout buffers!).
    pub fn bo_read(&mut self, bo_id: u64, offset: u64, len: usize) -> Result<Vec<u8>, RpcClientError> {
        if len > NM_RPC_MAX_READBACK_BYTES as usize {
            return Err(RpcClientError::Protocol(format!(
                "bo_read {len} exceeds NM_RPC_MAX_READBACK_BYTES ({NM_RPC_MAX_READBACK_BYTES})"
            )));
        }
        let mut out = Vec::with_capacity(len);
        let mut read_so_far = 0usize;
        while read_so_far < len {
            let chunk = (len - read_so_far).min(NMRP_SAFE_CHUNK_BYTES);
            let mut pl = Vec::with_capacity(20);
            pl.extend_from_slice(&bo_id.to_le_bytes());
            pl.extend_from_slice(&(offset + read_so_far as u64).to_le_bytes());
            pl.extend_from_slice(&(chunk as u32).to_le_bytes());
            let (_, bytes) = self.roundtrip(RpcMessageType::BoRead, self.session_id, &pl)?;
            if bytes.len() != chunk {
                return Err(RpcClientError::Protocol(format!(
                    "short BO_READ chunk: expected {chunk}, got {}",
                    bytes.len()
                )));
            }
            out.extend_from_slice(&bytes);
            read_so_far += chunk;
        }
        Ok(out)
    }

    pub fn submit_ibs(
        &mut self,
        ibs: &[&[u32]],
        bo_ref_ids: &[u64],
        timeout_ms: u32,
    ) -> Result<SubmitReply, RpcClientError> {
        let mut pl = Vec::new();
        pl.extend_from_slice(&self.as_generation.to_le_bytes());
        pl.extend_from_slice(&(ibs.len() as u32).to_le_bytes());
        pl.extend_from_slice(&(bo_ref_ids.len() as u32).to_le_bytes());
        pl.extend_from_slice(&0u32.to_le_bytes()); // reloc_count
        pl.extend_from_slice(&timeout_ms.to_le_bytes());
        pl.extend_from_slice(&0u32.to_le_bytes()); // flags
        pl.extend_from_slice(&0u32.to_le_bytes()); // reserved
        for ib in ibs {
            pl.extend_from_slice(&(ib.len() as u32).to_le_bytes());
        }
        for &id in bo_ref_ids {
            pl.extend_from_slice(&id.to_le_bytes());
        }
        for ib in ibs {
            for &w in *ib {
                pl.extend_from_slice(&w.to_le_bytes());
            }
        }
        let (_, p) = self.roundtrip(RpcMessageType::SubmitIb, self.session_id, &pl)?;
        if p.len() < 32 {
            return Err(RpcClientError::Protocol("short SUBMIT_IB reply".into()));
        }
        Ok(SubmitReply {
            fence: NmFenceToken {
                backend_kind: u32::from_le_bytes(p[0..4].try_into().unwrap()),
                ctx_id: u32::from_le_bytes(p[4..8].try_into().unwrap()),
                generation: u64::from_le_bytes(p[8..16].try_into().unwrap()),
                value: u64::from_le_bytes(p[16..24].try_into().unwrap()),
            },
            result_class: u32::from_le_bytes(p[24..28].try_into().unwrap()),
            elapsed_us: u32::from_le_bytes(p[28..32].try_into().unwrap()),
        })
    }

    pub fn query_counters(&mut self) -> Result<String, RpcClientError> {
        let (_, p) = self.roundtrip(RpcMessageType::QueryCounters, self.session_id, &[])?;
        Ok(String::from_utf8_lossy(&p).into_owned())
    }

    pub fn capture_dev_coredump(&mut self, reason: &str) -> Result<String, RpcClientError> {
        let (_, p) = self.roundtrip(
            RpcMessageType::CaptureDevCoredump,
            self.session_id,
            reason.as_bytes(),
        )?;
        Ok(String::from_utf8_lossy(&p).into_owned())
    }

    pub fn inject_hang_test(&mut self) -> Result<(bool, String), RpcClientError> {
        let (hdr, p) = self.roundtrip(RpcMessageType::InjectHangTest, self.session_id, &[])?;
        let poisoned = (hdr.flags & rpc_flags::SESSION_POISONED) != 0;
        Ok((poisoned, String::from_utf8_lossy(&p).into_owned()))
    }

    pub fn reset_gpu_context(&mut self) -> Result<u64, RpcClientError> {
        let (_, p) = self.roundtrip(RpcMessageType::ResetGpuContext, self.session_id, &[])?;
        if p.len() < 8 {
            return Err(RpcClientError::Protocol("short RESET_GPU_CONTEXT reply".into()));
        }
        let new_gen = u64::from_le_bytes(p[0..8].try_into().unwrap());
        self.as_generation = new_gen;
        self.session_id = 0;
        Ok(new_gen)
    }

    /// Pins the GPU to `freq_hz` (one of the devfreq node's available_frequencies; the runner
    /// switches the governor to userspace and sets min = max). Returns the frequency now running.
    pub fn set_devfreq_opp(&mut self, freq_hz: u64) -> Result<u64, RpcClientError> {
        let (_, p) =
            self.roundtrip(RpcMessageType::SetDevfreqOpp, self.session_id, &freq_hz.to_le_bytes())?;
        if p.len() < 8 {
            return Err(RpcClientError::Protocol("short SET_DEVFREQ_OPP reply".into()));
        }
        Ok(u64::from_le_bytes(p[0..8].try_into().unwrap()))
    }

    pub fn run_turnip_compare(&mut self, arg: &str) -> Result<String, RpcClientError> {
        let (_, p) = self.roundtrip(
            RpcMessageType::RunTurnipCompare,
            self.session_id,
            arg.as_bytes(),
        )?;
        Ok(String::from_utf8_lossy(&p).into_owned())
    }
}

#[derive(Debug, Clone)]
pub struct FaultRecoveryReport {
    pub class: TestResultClass,
    pub gen_before: u64,
    pub gen_after: u64,
    pub poisoned_enforced: bool,
    pub coredump_json: String,
    pub clean_recovery_verified: bool,
    pub detail: String,
}

/// Contract 5 acceptance check:
/// 1. Open session & verify BO read/write.
/// 2. Trigger `INJECT_HANG_TEST` -> confirm `SESSION_POISONED`.
/// 3. Confirm subsequent `BO_ALLOC` on poisoned session fails with `SessionPoisoned`.
/// 4. Persist coredump via `CAPTURE_DEV_COREDUMP`.
/// 5. Reset GPU context via `RESET_GPU_CONTEXT` -> confirm `address_space_generation` increased.
/// 6. Open fresh session & verify clean BO roundtrip succeeds.
pub fn verify_fault_isolation_and_recovery<A: ToSocketAddrs>(
    addr: A,
    timeout: Duration,
) -> FaultRecoveryReport {
    let mut client = match NmrpClient::connect(addr, timeout) {
        Ok(c) => c,
        Err(e) => {
            return FaultRecoveryReport {
                class: TestResultClass::Fault,
                gen_before: 0,
                gen_after: 0,
                poisoned_enforced: false,
                coredump_json: String::new(),
                clean_recovery_verified: false,
                detail: format!("connect failed: {e:?}"),
            };
        }
    };

    let (_, gen_before) = match client.session_open() {
        Ok(v) => v,
        Err(e) => {
            return FaultRecoveryReport {
                class: TestResultClass::Fault,
                gen_before: 0,
                gen_after: 0,
                poisoned_enforced: false,
                coredump_json: String::new(),
                clean_recovery_verified: false,
                detail: format!("session_open failed: {e:?}"),
            };
        }
    };

    let (poisoned_flag, coredump_json) = match client.inject_hang_test() {
        Ok(v) => v,
        Err(e) => {
            return FaultRecoveryReport {
                class: TestResultClass::Fault,
                gen_before,
                gen_after: gen_before,
                poisoned_enforced: false,
                coredump_json: String::new(),
                clean_recovery_verified: false,
                detail: format!("inject_hang_test failed: {e:?}"),
            };
        }
    };

    let poisoned_enforced = match client.bo_alloc(4096, 4096, 0, 0) {
        Err(RpcClientError::Remote(r))
            if r.error_code == RpcErrorCode::SessionPoisoned as u32 && r.poisoned =>
        {
            true
        }
        _ => false,
    };

    let _ = client.capture_dev_coredump("harness_recovery_audit");

    let gen_after = match client.reset_gpu_context() {
        Ok(g) => g,
        Err(e) => {
            return FaultRecoveryReport {
                class: TestResultClass::Fault,
                gen_before,
                gen_after: gen_before,
                poisoned_enforced,
                coredump_json,
                clean_recovery_verified: false,
                detail: format!("reset_gpu_context failed: {e:?}"),
            };
        }
    };

    let clean_recovery_verified = (|| -> Result<bool, RpcClientError> {
        let (_, g2) = client.session_open()?;
        if g2 != gen_after || g2 <= gen_before {
            return Ok(false);
        }
        let (tok, _) = client.bo_alloc(4096, 4096, 0, 0)?;
        let pattern = b"RECOVERY_OK_A740";
        client.bo_write(tok.id, 64, pattern)?;
        let got = client.bo_read(tok.id, 64, pattern.len())?;
        client.bo_free(tok.id)?;
        client.session_close()?;
        Ok(got == pattern)
    })()
    .unwrap_or(false);

    let ok = poisoned_flag && poisoned_enforced && gen_after > gen_before && clean_recovery_verified;
    FaultRecoveryReport {
        class: if ok { TestResultClass::Pass } else { TestResultClass::Fault },
        gen_before,
        gen_after,
        poisoned_enforced,
        coredump_json,
        clean_recovery_verified,
        detail: if ok {
            format!("fault isolated & recovered (as_gen {gen_before} -> {gen_after})")
        } else {
            format!(
                "recovery check incomplete: poisoned_flag={poisoned_flag} poisoned_enforced={poisoned_enforced} gen={gen_before}->{gen_after} clean={clean_recovery_verified}"
            )
        },
    }
}

/// Mesa `pm4_odd_parity_bit`.
const fn pm4_odd_parity_bit(v: u32) -> u32 {
    let mut v = v;
    v ^= v >> 16;
    v ^= v >> 8;
    v ^= v >> 4;
    v &= 0xf;
    (!0x6996u32 >> v) & 1
}

/// Type-7 packet header (Mesa `pm4_pkt7_hdr`).
pub(crate) const fn pm4_pkt7_hdr(opcode: u32, cnt: u32) -> u32 {
    0x7000_0000
        | cnt
        | (pm4_odd_parity_bit(cnt) << 15)
        | ((opcode & 0x7f) << 16)
        | (pm4_odd_parity_bit(opcode) << 23)
}

const CP_WAIT_REG_MEM: u32 = 0x3c;
const CP_MEM_WRITE: u32 = 0x3d;

/// An IB that spins in the CP forever: CP_WAIT_REG_MEM polls `poll_va` until it holds `never`,
/// which nothing writes (FUNCTION = WRITE_EQ, POLL = POLL_MEMORY).
pub fn cp_hang_ib(poll_va: u64, never: u32) -> Vec<u32> {
    vec![
        pm4_pkt7_hdr(CP_WAIT_REG_MEM, 5),
        3 | (1 << 4),
        poll_va as u32,
        (poll_va >> 32) as u32,
        never,
        0xffff_ffff,
        0x10,
    ]
}

/// An IB that writes `data` to `va` with CP_MEM_WRITE.
pub fn cp_mem_write_ib(va: u64, data: &[u32]) -> Vec<u32> {
    let mut ib = vec![pm4_pkt7_hdr(CP_MEM_WRITE, 2 + data.len() as u32), va as u32, (va >> 32) as u32];
    ib.extend_from_slice(data);
    ib
}

/// `"faults":N` from a QUERY_COUNTERS reply (the runner's MSM_PARAM_FAULTS).
fn counters_faults(json: &str) -> Option<u64> {
    let rest = &json[json.find("\"faults\":")? + 9..];
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Whether a CAPTURE_DEV_COREDUMP manifest holds a non-empty `/sys/class/devcoredump` dump.
fn manifest_has_devcoredump(json: &str) -> bool {
    json.split("{\"source_path\"").any(|e| {
        e.contains("/devcoredump/devcd") && e.contains("\"status\":\"ok\"") && !e.contains("\"bytes\":0,")
    })
}

/// Whether a CAPTURE_DEV_COREDUMP manifest shows the kernel can snapshot GPU state (a readable
/// debugfs `dri/N/gpu`). drm/msm writes its hang devcoredump through the same `gpu_state_get`
/// hook; without it (Adreno 830 on the 7.4 erhai kernel: that file opens with ENODEV) a hang
/// leaves only the hangcheck report in dmesg, which the manifest's dmesg entry holds.
fn manifest_has_gpu_state(json: &str) -> bool {
    json.split("{\"source_path\"").any(|e| {
        e.contains("/sys/kernel/debug/dri/") && e.contains("/gpu\",") && e.contains("\"status\":\"ok\"")
    })
}

#[derive(Debug, Clone)]
pub struct GpuHangRecoveryReport {
    pub class: TestResultClass,
    /// RpcErrorCode of the hung submit (GpuFault: kernel recovered and completed the fence;
    /// GpuHang: the wait timed out first); 0 when the submit unexpectedly succeeded.
    pub hang_error_code: u32,
    pub hang_elapsed_ms: u64,
    pub faults_before: Option<u64>,
    pub faults_after: Option<u64>,
    pub devcoredump_captured: bool,
    /// The kernel exposes GPU state snapshots; a devcoredump is only required when it does.
    pub kernel_gpu_state: bool,
    pub gen_before: u64,
    pub gen_after: u64,
    pub post_reset_gpu_write_ok: bool,
    pub coredump_json: String,
    pub detail: String,
}

/// The `verify_fault_isolation_and_recovery` check with a real GPU hang (INJECT_HANG_TEST only
/// poisons the session inside the runner):
/// 1. A fresh session submits an IB whose CP_WAIT_REG_MEM never completes.
/// 2. The kernel hangcheck must recover the GPU: the runner reports GpuFault (fence completed,
///    MSM_PARAM_FAULTS raised) or GpuHang (wait timed out) with the session poisoned.
/// 3. CAPTURE_DEV_COREDUMP must find the kernel's `/sys/class/devcoredump` entry (and clears it).
/// 4. After RESET_GPU_CONTEXT a new session must still run a CP_MEM_WRITE on the GPU.
/// `timeout` is the socket timeout; the hung submit waits up to `hang_wait_ms`.
pub fn verify_real_gpu_hang_recovery<A: ToSocketAddrs>(
    addr: A,
    timeout: Duration,
    hang_wait_ms: u32,
) -> GpuHangRecoveryReport {
    let mut rep = GpuHangRecoveryReport {
        class: TestResultClass::Fault,
        hang_error_code: 0,
        hang_elapsed_ms: 0,
        faults_before: None,
        faults_after: None,
        devcoredump_captured: false,
        kernel_gpu_state: false,
        gen_before: 0,
        gen_after: 0,
        post_reset_gpu_write_ok: false,
        coredump_json: String::new(),
        detail: String::new(),
    };
    let mut client = match NmrpClient::connect(addr, timeout) {
        Ok(c) => c,
        Err(e) => {
            rep.detail = format!("connect failed: {e:?}");
            return rep;
        }
    };
    let setup = (|| -> Result<(u64, u64, u64), RpcClientError> {
        let (_, g) = client.session_open()?;
        let (tok, va) = client.bo_alloc(4096, 4096, 0, 0)?;
        client.bo_write(tok.id, 0, &[0u8; 64])?;
        Ok((g, tok.id, va.va))
    })();
    let (gen_before, bo_id, poll_va) = match setup {
        Ok(v) => v,
        Err(e) => {
            rep.detail = format!("setup failed: {e:?}");
            return rep;
        }
    };
    rep.gen_before = gen_before;
    rep.faults_before = client.query_counters().ok().as_deref().and_then(counters_faults);

    let hang_ib = cp_hang_ib(poll_va, 0x4841_4e47);
    let t0 = std::time::Instant::now();
    let submit = client.submit_ibs(&[&hang_ib], &[bo_id], hang_wait_ms);
    rep.hang_elapsed_ms = t0.elapsed().as_millis() as u64;
    let poisoned = match submit {
        Ok(r) => {
            rep.detail = format!(
                "hang IB completed (result_class={} after {} ms): CP_WAIT_REG_MEM did not block",
                r.result_class, rep.hang_elapsed_ms
            );
            return rep;
        }
        Err(RpcClientError::Remote(r))
            if r.error_code == RpcErrorCode::GpuFault as u32
                || r.error_code == RpcErrorCode::GpuHang as u32 =>
        {
            rep.hang_error_code = r.error_code;
            r.poisoned
        }
        Err(e) => {
            rep.detail = format!("hang submit failed unexpectedly: {e:?}");
            return rep;
        }
    };
    rep.faults_after = client.query_counters().ok().as_deref().and_then(counters_faults);
    rep.coredump_json = client.capture_dev_coredump("real_gpu_hang clear=1").unwrap_or_default();
    rep.devcoredump_captured = manifest_has_devcoredump(&rep.coredump_json);
    rep.kernel_gpu_state = manifest_has_gpu_state(&rep.coredump_json);

    rep.gen_after = match client.reset_gpu_context() {
        Ok(g) => g,
        Err(e) => {
            rep.detail = format!("reset_gpu_context failed: {e:?}");
            return rep;
        }
    };
    rep.post_reset_gpu_write_ok = (|| -> Result<bool, RpcClientError> {
        let (_, g2) = client.session_open()?;
        if g2 != rep.gen_after {
            return Ok(false);
        }
        let (tok, va) = client.bo_alloc(4096, 4096, 0, 0)?;
        client.bo_write(tok.id, 0, &[0u8; 16])?;
        let pattern = [0x5245_4356u32, 0x4552_4544, 0x0000_0830, 0xffff_ffff];
        client.submit_ibs(&[&cp_mem_write_ib(va.va, &pattern)], &[tok.id], 5000)?;
        let got = client.bo_read(tok.id, 0, 16)?;
        client.bo_free(tok.id)?;
        client.session_close()?;
        let want: Vec<u8> = pattern.iter().flat_map(|w| w.to_le_bytes()).collect();
        Ok(got == want)
    })()
    .unwrap_or(false);

    // GpuFault means the kernel noticed and recovered the hang while the runner waited, so the
    // fault counter must have moved; a GpuHang timeout leaves recovery unproven unless it did.
    let kernel_recovered = match (rep.faults_before, rep.faults_after) {
        (Some(b), Some(a)) => a > b,
        _ => rep.hang_error_code == RpcErrorCode::GpuFault as u32,
    };
    let ok = poisoned
        && kernel_recovered
        && (rep.devcoredump_captured || !rep.kernel_gpu_state)
        && rep.gen_after > gen_before
        && rep.post_reset_gpu_write_ok;
    rep.class = if ok { TestResultClass::Pass } else { TestResultClass::Fault };
    rep.detail = format!(
        "hang code={} after {} ms, poisoned={poisoned}, faults {:?}->{:?}, devcoredump={}{}, as_gen {}->{}, post-reset CP_MEM_WRITE={}",
        rep.hang_error_code,
        rep.hang_elapsed_ms,
        rep.faults_before,
        rep.faults_after,
        rep.devcoredump_captured,
        if rep.kernel_gpu_state { "" } else { " (kernel has no GPU state snapshot: dmesg only)" },
        gen_before,
        rep.gen_after,
        rep.post_reset_gpu_write_ok
    );
    rep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hang_ib_packets_and_report_parsers() {
        // Mesa pm4_pkt7_hdr(CP_WAIT_REG_MEM, 5) / (CP_MEM_WRITE, 3).
        let ib = cp_hang_ib(0x1_2345_6780, 7);
        assert_eq!(ib, [0x70bc_8005, 0x13, 0x2345_6780, 0x1, 7, 0xffff_ffff, 0x10]);
        assert_eq!(cp_mem_write_ib(0x1000, &[9]), [0x703d_8003, 0x1000, 0, 9]);

        assert_eq!(counters_faults("{\"governor\":\"x\",\"faults\":12,\"gpu_timestamp\":5}"), Some(12));
        assert_eq!(counters_faults("{}"), None);

        let entry = |src: &str, st: &str, bytes: u32| {
            format!(
                "{{\"source_path\":\"{src}\",\"archive_path\":\"a\",\"status\":\"{st}\",\"bytes\":{bytes},\"sha256\":\"\"}}"
            )
        };
        let dmesg = entry("/dev/kmsg(dmesg)", "ok", 10);
        let devcd = entry("/sys/class/devcoredump/devcd1/data", "ok", 4096);
        let missing = entry("/sys/class/devcoredump/devcd1/data", "missing", 0);
        assert!(manifest_has_devcoredump(&format!("{{\"files\":[{dmesg},{devcd}]}}")));
        assert!(!manifest_has_devcoredump(&format!("{{\"files\":[{dmesg},{missing}]}}")));
        assert!(!manifest_has_devcoredump(&format!("{{\"files\":[{dmesg}]}}")));

        let gpu_ok = entry("/sys/kernel/debug/dri/0/gpu", "ok", 900);
        let gpu_err = entry("/sys/kernel/debug/dri/0/gpu", "read_error", 0);
        let gem_ok = entry("/sys/kernel/debug/dri/0/gem", "ok", 50);
        assert!(manifest_has_gpu_state(&format!("{{\"files\":[{gem_ok},{gpu_ok}]}}")));
        assert!(!manifest_has_gpu_state(&format!("{{\"files\":[{gem_ok},{gpu_err}]}}")));
    }
}
