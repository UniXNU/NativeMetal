// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Static `pm4-runner` binary for BusyBox initramfs (Contracts 5, 6, 7).
//!
//! Speaks NMRP v1.0 (`schema/rpc_protocol.schema`) over TCP (default `0.0.0.0:7400`).
//! - Live mode (default): executes real Linux `drm/msm` ioctls via `backend-linux-msm`.
//!   If `/dev/dri/renderD128` cannot be opened, NEVER fabricates fake `RESULT_PASS`;
//!   returns explicit `RpcErrorCode::UnsupportedOp` / `PermissionDenied` (Contract 7).
//! - `--mock-gpu`: strictly opt-in simulation mode for offline `qemu-aarch64` / host CI.
//! - Zero Vulkan/Turnip linkage: `RUN_TURNIP_COMPARE` always spawns isolated
//!   `/opt/turnip/turnip-runner` as an external subprocess.

use std::collections::BTreeMap;
use std::env;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

use backend_linux_msm::sysfs::{pin_devfreq_opp, read_devfreq_and_thermal};
use backend_linux_msm::{
    probe_drm_msm_json, LinuxMsmBackend, LinuxMsmConfig, LinuxMsmError, MsmBoRef,
    MsmIbSubmitSlice, DEFAULT_DRM_RENDER_NODE,
};

pub const DEFAULT_COREDUMP_SCRIPT: &str = "/usr/libexec/capture-devcoredump.sh";
pub const DEFAULT_TURNIP_LAUNCHER: &str = "/opt/turnip/run-turnip.sh";
pub const DEFAULT_TURNIP_RUNNER: &str = "/opt/turnip/bin/turnip-runner";
use metal_plan::{GpuBackendPrimitives, ResourceAllocRequest};
use native_metal_schema::{
    decode_rpc_frame, encode_rpc_frame, rpc_flags, BackendKind, CoherencyMode, ImageLayout,
    NmFenceToken, NmGpuAddress, NmResourceToken, NmVisibilityContract, PixelFormat, ResourceKind,
    RpcErrorCode, RpcMessageType, TestResultClass, ADRENO740_CHIP_ID, ADRENO740_GMEM_BASE,
    ADRENO740_GMEM_BYTES, ADRENO740_PAGE_BYTES, ADRENO740_VA_START, NM_RPC_DEFAULT_TCP_PORT,
    NM_RPC_HEADER_BYTES, NM_RPC_MAX_BOS_PER_SESSION, NM_RPC_MAX_BO_BYTES_PER_SESSION,
    NM_RPC_MAX_FRAME_BYTES, NM_RPC_MAX_IBS_PER_SUBMIT, NM_RPC_MAX_INFLIGHT_REQUESTS,
    NM_RPC_MAX_READBACK_BYTES,
};

struct MockBo {
    _token: NmResourceToken,
    _va: u64,
    data: Vec<u8>,
}

enum GpuExecutor {
    Real(LinuxMsmBackend),
    Mock {
        as_gen: u64,
        next_id: u64,
        next_va: u64,
        next_fence: u64,
        bos: BTreeMap<u64, MockBo>,
    },
    Unavailable(String),
}

impl GpuExecutor {
    fn open_live(drm_node: &str, as_gen: u64) -> Self {
        match LinuxMsmBackend::open(drm_node, LinuxMsmConfig::default(), as_gen) {
            Ok(b) => Self::Real(b),
            Err(e) => Self::Unavailable(format!("{e:?}")),
        }
    }

    fn new_mock(as_gen: u64) -> Self {
        Self::Mock {
            as_gen,
            next_id: 1,
            next_va: ADRENO740_VA_START,
            next_fence: 1,
            bos: BTreeMap::new(),
        }
    }

    fn as_generation(&self) -> u64 {
        match self {
            Self::Real(b) => b.address_space_generation(),
            Self::Mock { as_gen, .. } => *as_gen,
            Self::Unavailable(_) => 0,
        }
    }
}

struct SessionState {
    _session_id: u32,
    poisoned: bool,
    bo_tokens: BTreeMap<u64, (NmResourceToken, u64)>, // id -> (token, size_bytes)
    total_bo_bytes: u64,
    coredump_persisted: bool,
    submit_seq: u64,
}

impl SessionState {
    fn new(session_id: u32) -> Self {
        Self {
            _session_id: session_id,
            poisoned: false,
            bo_tokens: BTreeMap::new(),
            total_bo_bytes: 0,
            coredump_persisted: false,
            submit_seq: 0,
        }
    }
}

struct ServerState {
    drm_node: String,
    mock_gpu: bool,
    coredump_script: String,
    turnip_launcher: String,
    turnip_runner: String,
    as_generation: u64,
    next_session_id: u32,
    gpu: GpuExecutor,
    sessions: BTreeMap<u32, SessionState>,
}

impl ServerState {
    fn new(
        drm_node: String,
        mock_gpu: bool,
        coredump_script: String,
        turnip_launcher: String,
        turnip_runner: String,
    ) -> Self {
        let gpu = if mock_gpu {
            GpuExecutor::new_mock(1)
        } else {
            GpuExecutor::open_live(&drm_node, 1)
        };
        Self {
            drm_node,
            mock_gpu,
            coredump_script,
            turnip_launcher,
            turnip_runner,
            as_generation: 1,
            next_session_id: 1,
            gpu,
            sessions: BTreeMap::new(),
        }
    }

    fn cleanup_session(&mut self, session_id: u32) {
        if let Some(sess) = self.sessions.remove(&session_id) {
            for (_, (tok, _)) in sess.bo_tokens {
                match &mut self.gpu {
                    GpuExecutor::Real(b) => {
                        let _ = b.free_bo(tok);
                    }
                    GpuExecutor::Mock { bos, .. } => {
                        bos.remove(&tok.id);
                    }
                    GpuExecutor::Unavailable(_) => {}
                }
            }
        }
    }

    fn capture_coredump_json(&self, reason: &str, clear_devcd: bool) -> Vec<u8> {
        // BusyBox `/usr/libexec/capture-devcoredump.sh` takes positional `CLEAR_DEVCD` (0 or 1),
        // not `--reason` (#179.2). Pass reason via environment for diagnostic traceability.
        if Path::new(&self.coredump_script).is_file() {
            if let Ok(out) = Command::new(&self.coredump_script)
                .arg(if clear_devcd { "1" } else { "0" })
                .env("NM_COREDUMP_REASON", reason)
                .output()
            {
                if out.status.success() && !out.stdout.is_empty() {
                    return out.stdout;
                }
            }
        }
        let snap = read_devfreq_and_thermal();
        format!(
            "{{\"schema\":\"nativemetal-devcoredump/v1\",\"reason\":\"{}\",\"as_generation\":{},\"devfreq_cur_hz\":{},\"sources\":[]}}\n",
            reason, self.as_generation, snap.cur_freq_hz
        )
        .into_bytes()
    }

    fn reset_gpu_context(&mut self) {
        let ids: Vec<u32> = self.sessions.keys().copied().collect();
        for sid in ids {
            self.cleanup_session(sid);
        }
        self.as_generation += 1;
        self.gpu = if self.mock_gpu {
            GpuExecutor::new_mock(self.as_generation)
        } else {
            GpuExecutor::open_live(&self.drm_node, self.as_generation)
        };
    }
}

/// `NM_RUNNER_SUBMIT_TIMING=1` logs each SUBMIT_IB's submit / wait / retire split to stderr.
fn submit_timing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env::var("NM_RUNNER_SUBMIT_TIMING").as_deref() == Ok("1"))
}

fn error_payload(
    code: RpcErrorCode,
    class: TestResultClass,
    poisoned: bool,
    fault_iova: u64,
    detail: &str,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(24 + detail.len());
    buf.extend_from_slice(&(code as u32).to_le_bytes());
    buf.extend_from_slice(&(class as u32).to_le_bytes());
    buf.extend_from_slice(&u32::from(poisoned).to_le_bytes());
    buf.extend_from_slice(&(detail.len() as u32).to_le_bytes());
    buf.extend_from_slice(&fault_iova.to_le_bytes());
    buf.extend_from_slice(detail.as_bytes());
    buf
}

fn send_reply(
    stream: &mut TcpStream,
    msg_type: RpcMessageType,
    req_id: u64,
    session_id: u32,
    flags: u32,
    payload: &[u8],
) -> io::Result<()> {
    let frame = encode_rpc_frame(msg_type, req_id, session_id, flags | rpc_flags::IS_RESPONSE, payload)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "reply frame too large"))?;
    stream.write_all(&frame)
}

fn send_err(
    stream: &mut TcpStream,
    req_id: u64,
    session_id: u32,
    code: RpcErrorCode,
    class: TestResultClass,
    poisoned: bool,
    detail: &str,
) -> io::Result<()> {
    let mut flg = rpc_flags::IS_ERROR;
    if poisoned {
        flg |= rpc_flags::SESSION_POISONED;
    }
    let payload = error_payload(code, class, poisoned, 0, detail);
    send_reply(stream, RpcMessageType::ErrorReply, req_id, session_id, flg, &payload)
}

fn read_frame(stream: &mut TcpStream) -> io::Result<Option<Vec<u8>>> {
    let mut hdr = [0u8; NM_RPC_HEADER_BYTES];
    match stream.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let payload_len = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
    let total = NM_RPC_HEADER_BYTES.saturating_add(payload_len);
    if total > NM_RPC_MAX_FRAME_BYTES as usize {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "frame exceeds max_frame_bytes"));
    }
    let mut frame = vec![0u8; total];
    frame[..NM_RPC_HEADER_BYTES].copy_from_slice(&hdr);
    if payload_len > 0 {
        stream.read_exact(&mut frame[NM_RPC_HEADER_BYTES..])?;
    }
    Ok(Some(frame))
}

fn handle_client(mut stream: TcpStream, state: &mut ServerState) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut conn_sessions: Vec<u32> = Vec::new();

    loop {
        let frame_bytes = match read_frame(&mut stream) {
            Ok(Some(f)) => f,
            Ok(None) | Err(_) => break,
        };

        let (hdr, payload) = match decode_rpc_frame(&frame_bytes) {
            Ok(v) => v,
            Err(code) => {
                let _ = send_err(
                    &mut stream,
                    0,
                    0,
                    code,
                    TestResultClass::Fault,
                    false,
                    "invalid NMRP frame header/CRC32",
                );
                continue;
            }
        };

        let req_id = hdr.request_id;
        let sid = hdr.session_id;

        let res = match hdr.message_type {
            x if x == RpcMessageType::Hello as u16 => {
                let snap = read_devfreq_and_thermal();
                let (chip_id, gmem_bytes, gmem_base, devfreq_hz, fw_flags, gmu_flags) = match &state.gpu {
                    GpuExecutor::Real(b) => {
                        let hw = b.hw_params();
                        let cur = if snap.cur_freq_hz > 0 { snap.cur_freq_hz } else { hw.max_freq_hz };
                        (hw.chip_id, hw.gmem_bytes, hw.gmem_base, cur, 1u32, 1u32)
                    }
                    GpuExecutor::Mock { .. } => (
                        ADRENO740_CHIP_ID,
                        ADRENO740_GMEM_BYTES,
                        ADRENO740_GMEM_BASE,
                        snap.cur_freq_hz,
                        0x8000_0001u32, // mock flag bit
                        1u32,
                    ),
                    GpuExecutor::Unavailable(_) => (0, 0, 0, snap.cur_freq_hz, 0, 0),
                };
                let mut rep = Vec::with_capacity(64);
                rep.extend_from_slice(&chip_id.to_le_bytes());
                rep.extend_from_slice(&gmem_bytes.to_le_bytes());
                rep.extend_from_slice(&gmem_base.to_le_bytes());
                rep.extend_from_slice(&state.as_generation.to_le_bytes());
                rep.extend_from_slice(&NM_RPC_MAX_FRAME_BYTES.to_le_bytes());
                rep.extend_from_slice(&NM_RPC_MAX_BOS_PER_SESSION.to_le_bytes());
                rep.extend_from_slice(&NM_RPC_MAX_BO_BYTES_PER_SESSION.to_le_bytes());
                rep.extend_from_slice(&NM_RPC_MAX_IBS_PER_SUBMIT.to_le_bytes());
                rep.extend_from_slice(&NM_RPC_MAX_INFLIGHT_REQUESTS.to_le_bytes());
                rep.extend_from_slice(&fw_flags.to_le_bytes());
                rep.extend_from_slice(&gmu_flags.to_le_bytes());
                rep.extend_from_slice(&devfreq_hz.to_le_bytes());
                send_reply(&mut stream, RpcMessageType::Hello, req_id, sid, 0, &rep)
            }

            x if x == RpcMessageType::Ping as u16 => {
                send_reply(&mut stream, RpcMessageType::Ping, req_id, sid, 0, payload)
            }

            x if x == RpcMessageType::SessionOpen as u16 => {
                let new_sid = state.next_session_id;
                state.next_session_id += 1;
                state.sessions.insert(new_sid, SessionState::new(new_sid));
                conn_sessions.push(new_sid);
                let mut rep = Vec::with_capacity(12);
                rep.extend_from_slice(&new_sid.to_le_bytes());
                rep.extend_from_slice(&state.as_generation.to_le_bytes());
                send_reply(&mut stream, RpcMessageType::SessionOpen, req_id, new_sid, 0, &rep)
            }

            x if x == RpcMessageType::SessionClose as u16 => {
                if !state.sessions.contains_key(&sid) {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::InvalidSession, TestResultClass::Fault, false, "unknown session")
                } else {
                    state.cleanup_session(sid);
                    conn_sessions.retain(|&s| s != sid);
                    send_reply(&mut stream, RpcMessageType::SessionClose, req_id, sid, 0, &[])
                }
            }

            x if x == RpcMessageType::BoAlloc as u16 => {
                if payload.len() < 24 {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::Fault, false, "short BO_ALLOC payload")
                } else if !state.sessions.contains_key(&sid) {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::InvalidSession, TestResultClass::Fault, false, "unknown session")
                } else if state.sessions[&sid].poisoned {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::SessionPoisoned, TestResultClass::Fault, true, "session poisoned")
                } else {
                    let size_bytes = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    let align_bytes = u32::from_le_bytes(payload[8..12].try_into().unwrap()).max(ADRENO740_PAGE_BYTES);
                    let coherency_mode = u32::from_le_bytes(payload[16..20].try_into().unwrap());
                    let sess = &state.sessions[&sid];
                    if size_bytes == 0
                        || sess.bo_tokens.len() as u32 >= NM_RPC_MAX_BOS_PER_SESSION
                        || sess.total_bo_bytes.saturating_add(size_bytes) > NM_RPC_MAX_BO_BYTES_PER_SESSION
                    {
                        send_err(&mut stream, req_id, sid, RpcErrorCode::QuotaExceeded, TestResultClass::Fault, false, "session BO quota exceeded")
                    } else {
                        let alloc_res: Result<(NmResourceToken, NmGpuAddress), (RpcErrorCode, TestResultClass, String)> = match &mut state.gpu {
                            GpuExecutor::Real(b) => {
                                let req = ResourceAllocRequest {
                                    kind: ResourceKind::Buffer as u16,
                                    size_bytes,
                                    align_bytes,
                                    layout: ImageLayout::Linear as u16,
                                    pixel_format: PixelFormat::None as u16,
                                    width: size_bytes.min(u64::from(u32::MAX)) as u32,
                                    height: 1,
                                    stride_bytes: size_bytes.min(u64::from(u32::MAX)) as u32,
                                    visibility: NmVisibilityContract {
                                        coherency_mode: if coherency_mode == 0 { CoherencyMode::NonCoherent as u32 } else { coherency_mode },
                                        cpu_access_mask: 3,
                                        gpu_access_mask: 3,
                                        capability_flags: 0,
                                    },
                                    external_handle: None,
                                };
                                b.allocate_or_import(&req)
                                    .map(|d| (d.token, d.gpu_addr))
                                    .map_err(|e| (RpcErrorCode::InternalError, TestResultClass::Fault, format!("{e:?}")))
                            }
                            GpuExecutor::Mock { as_gen, next_id, next_va, bos, .. } => {
                                let aligned = ((size_bytes + 4095) / 4096) * 4096;
                                let id = *next_id;
                                *next_id += 1;
                                let va = *next_va;
                                *next_va += aligned;
                                let tok = NmResourceToken {
                                    id,
                                    generation: *as_gen as u32,
                                    kind: ResourceKind::Buffer as u16,
                                    flags: 0,
                                };
                                bos.insert(id, MockBo { _token: tok, _va: va, data: vec![0u8; aligned as usize] });
                                Ok((
                                    tok,
                                    NmGpuAddress {
                                        va,
                                        address_space_generation: *as_gen,
                                        size_bytes: aligned,
                                        align_bytes: ADRENO740_PAGE_BYTES,
                                        flags: 0,
                                    },
                                ))
                            }
                            GpuExecutor::Unavailable(reason) => Err((
                                RpcErrorCode::UnsupportedOp,
                                TestResultClass::Unsupported,
                                format!("drm/msm unavailable: {reason}"),
                            )),
                        };
                        match alloc_res {
                            Ok((tok, addr)) => {
                                let s = state.sessions.get_mut(&sid).unwrap();
                                s.bo_tokens.insert(tok.id, (tok, addr.size_bytes));
                                s.total_bo_bytes += addr.size_bytes;
                                let mut rep = Vec::with_capacity(48);
                                rep.extend_from_slice(&tok.id.to_le_bytes());
                                rep.extend_from_slice(&tok.generation.to_le_bytes());
                                rep.extend_from_slice(&tok.kind.to_le_bytes());
                                rep.extend_from_slice(&tok.flags.to_le_bytes());
                                rep.extend_from_slice(&addr.va.to_le_bytes());
                                rep.extend_from_slice(&addr.address_space_generation.to_le_bytes());
                                rep.extend_from_slice(&addr.size_bytes.to_le_bytes());
                                rep.extend_from_slice(&addr.align_bytes.to_le_bytes());
                                rep.extend_from_slice(&addr.flags.to_le_bytes());
                                send_reply(&mut stream, RpcMessageType::BoAlloc, req_id, sid, 0, &rep)
                            }
                            Err((code, cls, msg)) => send_err(&mut stream, req_id, sid, code, cls, false, &msg),
                        }
                    }
                }
            }

            x if x == RpcMessageType::BoFree as u16 => {
                if payload.len() < 8 || !state.sessions.contains_key(&sid) {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::InvalidSession, TestResultClass::Fault, false, "invalid BO_FREE")
                } else {
                    let bo_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    let removed = state.sessions.get_mut(&sid).unwrap().bo_tokens.remove(&bo_id);
                    if let Some((tok, sz)) = removed {
                        state.sessions.get_mut(&sid).unwrap().total_bo_bytes -= sz;
                        match &mut state.gpu {
                            GpuExecutor::Real(b) => {
                                let _ = b.free_bo(tok);
                            }
                            GpuExecutor::Mock { bos, .. } => {
                                bos.remove(&tok.id);
                            }
                            GpuExecutor::Unavailable(_) => {}
                        }
                        send_reply(&mut stream, RpcMessageType::BoFree, req_id, sid, 0, &[])
                    } else {
                        send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::Fault, false, "unknown BO id")
                    }
                }
            }

            x if x == RpcMessageType::BoWrite as u16 => {
                // payload: [bo_id: u64, offset: u64, bytes...]
                if payload.len() < 16 || !state.sessions.contains_key(&sid) {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::InvalidSession, TestResultClass::Fault, false, "invalid BO_WRITE")
                } else {
                    let bo_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    let offset = u64::from_le_bytes(payload[8..16].try_into().unwrap());
                    let data = &payload[16..];
                    let entry = state.sessions[&sid].bo_tokens.get(&bo_id).copied();
                    match entry {
                        None => send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::Fault, false, "unknown BO id"),
                        Some((tok, _)) => {
                            let wres: Result<(), (RpcErrorCode, TestResultClass, String)> = match &mut state.gpu {
                                GpuExecutor::Real(b) => b.write_bo(tok, offset, data).map_err(|e| {
                                    (RpcErrorCode::InternalError, TestResultClass::Fault, format!("{e:?}"))
                                }),
                                GpuExecutor::Mock { bos, .. } => {
                                    if let Some(mbo) = bos.get_mut(&tok.id) {
                                        let range_ok = usize::try_from(offset)
                                            .ok()
                                            .and_then(|o| o.checked_add(data.len()).map(|e| (o, e)));
                                        if let Some((start, end)) = range_ok.filter(|&(_, e)| e <= mbo.data.len()) {
                                            mbo.data[start..end].copy_from_slice(data);
                                            Ok(())
                                        } else {
                                            Err((RpcErrorCode::InternalError, TestResultClass::Fault, "out of bounds".into()))
                                        }
                                    } else {
                                        Err((RpcErrorCode::InternalError, TestResultClass::Fault, "missing mock BO".into()))
                                    }
                                }
                                GpuExecutor::Unavailable(r) => Err((
                                    RpcErrorCode::UnsupportedOp,
                                    TestResultClass::Unsupported,
                                    format!("drm/msm unavailable: {r}"),
                                )),
                            };
                            match wres {
                                Ok(()) => send_reply(&mut stream, RpcMessageType::BoWrite, req_id, sid, 0, &[]),
                                Err((code, cls, msg)) => send_err(&mut stream, req_id, sid, code, cls, false, &msg),
                            }
                        }
                    }
                }
            }

            x if x == RpcMessageType::BoRead as u16 => {
                // payload: [bo_id: u64, offset: u64, length: u32]
                if payload.len() < 20 || !state.sessions.contains_key(&sid) {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::InvalidSession, TestResultClass::Fault, false, "invalid BO_READ")
                } else {
                    let bo_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    let offset = u64::from_le_bytes(payload[8..16].try_into().unwrap());
                    let len = u32::from_le_bytes(payload[16..20].try_into().unwrap()) as usize;
                    if len > NM_RPC_MAX_READBACK_BYTES as usize
                        || NM_RPC_HEADER_BYTES + len > NM_RPC_MAX_FRAME_BYTES as usize
                    {
                        send_err(&mut stream, req_id, sid, RpcErrorCode::FrameTooLarge, TestResultClass::Fault, false, "readback chunk exceeds max_frame_bytes; chunk BO_READ")
                    } else {
                        match state.sessions[&sid].bo_tokens.get(&bo_id).copied() {
                            None => send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::Fault, false, "unknown BO id"),
                            Some((tok, _)) => {
                                let rres: Result<Vec<u8>, (RpcErrorCode, TestResultClass, String)> = match &mut state.gpu {
                                    GpuExecutor::Real(b) => b.read_bo(tok, offset, len).map_err(|e| {
                                        (RpcErrorCode::InternalError, TestResultClass::Fault, format!("{e:?}"))
                                    }),
                                    GpuExecutor::Mock { bos, .. } => {
                                        if let Some(mbo) = bos.get(&tok.id) {
                                            let range_ok = usize::try_from(offset)
                                                .ok()
                                                .and_then(|o| o.checked_add(len).map(|e| (o, e)));
                                            if let Some((start, end)) = range_ok.filter(|&(_, e)| e <= mbo.data.len()) {
                                                Ok(mbo.data[start..end].to_vec())
                                            } else {
                                                Err((RpcErrorCode::InternalError, TestResultClass::Fault, "out of bounds".into()))
                                            }
                                        } else {
                                            Err((RpcErrorCode::InternalError, TestResultClass::Fault, "missing mock BO".into()))
                                        }
                                    }
                                    GpuExecutor::Unavailable(r) => Err((
                                        RpcErrorCode::UnsupportedOp,
                                        TestResultClass::Unsupported,
                                        format!("drm/msm unavailable: {r}"),
                                    )),
                                };
                                match rres {
                                    Ok(bytes) => send_reply(&mut stream, RpcMessageType::BoRead, req_id, sid, 0, &bytes),
                                    Err((code, cls, msg)) => send_err(&mut stream, req_id, sid, code, cls, false, &msg),
                                }
                            }
                        }
                    }
                }
            }

            x if x == RpcMessageType::SubmitIb as u16 => {
                // payload: NmRpcSubmitIbHeader(32B) + ib_word_counts[ib_count]*u32 + bo_ref_ids[bo_ref_count]*u64 + raw_ib_words
                if payload.len() < 32 || !state.sessions.contains_key(&sid) {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::InvalidSession, TestResultClass::Fault, false, "invalid SUBMIT_IB")
                } else if state.sessions[&sid].poisoned {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::SessionPoisoned, TestResultClass::Fault, true, "session is poisoned after GPU fault/hang")
                } else {
                    let req_gen = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    let ib_count = u32::from_le_bytes(payload[8..12].try_into().unwrap()) as usize;
                    let bo_ref_count = u32::from_le_bytes(payload[12..16].try_into().unwrap()) as usize;
                    let timeout_ms = u32::from_le_bytes(payload[20..24].try_into().unwrap()).max(100);
                    if req_gen != state.as_generation {
                        send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::SyncMismatch, false, "stale address_space_generation")
                    } else if ib_count == 0 || ib_count > NM_RPC_MAX_IBS_PER_SUBMIT as usize {
                        send_err(&mut stream, req_id, sid, RpcErrorCode::QuotaExceeded, TestResultClass::Fault, false, "ib_count out of quota")
                    } else {
                        let meta_bytes = 32usize
                            .saturating_add(ib_count.saturating_mul(4))
                            .saturating_add(bo_ref_count.saturating_mul(8));
                        if meta_bytes > payload.len() {
                            send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::Fault, false, "truncated SUBMIT_IB metadata")
                        } else {
                            let mut counts = Vec::with_capacity(ib_count);
                            let mut off = 32usize;
                            for _ in 0..ib_count {
                                counts.push(u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) as usize);
                                off += 4;
                            }
                            let mut bo_ids = Vec::with_capacity(bo_ref_count);
                            for _ in 0..bo_ref_count {
                                bo_ids.push(u64::from_le_bytes(payload[off..off + 8].try_into().unwrap()));
                                off += 8;
                            }
                            let total_words: usize = counts.iter().sum();
                            if off.saturating_add(total_words.saturating_mul(4)) != payload.len() {
                                send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::Fault, false, "IB word length mismatch")
                            } else {
                                let all_words: Vec<u32> = payload[off..]
                                    .chunks_exact(4)
                                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect();
                                let t0 = Instant::now();
                                let exec_res: Result<(NmFenceToken, TestResultClass), (RpcErrorCode, TestResultClass, bool, String)> = match &mut state.gpu {
                                    GpuExecutor::Real(b) => {
                                        let mut slices = Vec::with_capacity(ib_count);
                                        let mut woff = 0usize;
                                        for &cnt in &counts {
                                            slices.push(MsmIbSubmitSlice { words: &all_words[woff..woff + cnt] });
                                            woff += cnt;
                                        }
                                        let sess = &state.sessions[&sid];
                                        let mut refs = Vec::with_capacity(bo_ids.len());
                                        let mut missing_bo = false;
                                        for id in &bo_ids {
                                            if let Some(&(tok, _)) = sess.bo_tokens.get(id) {
                                                refs.push(MsmBoRef { token: tok, write: true, dump: false });
                                            } else {
                                                missing_bo = true;
                                                break;
                                            }
                                        }
                                        if missing_bo {
                                            Err((RpcErrorCode::InternalError, TestResultClass::Fault, false, "referenced BO not owned by session".into()))
                                        } else {
                                            let t_submit = Instant::now();
                                            let submitted = b.submit_ibs(&slices, &refs);
                                            let submit_dur = t_submit.elapsed();
                                            match submitted {
                                                Ok(fence) => match b.wait(fence, u64::from(timeout_ms) * 1_000_000) {
                                                    Ok(_) => {
                                                        let wait_end = t_submit.elapsed();
                                                        let _ = b.retire(fence);
                                                        if submit_timing_enabled() {
                                                            eprintln!(
                                                                "submit_ib: ibs={} words={} bos={} submit={}us wait={}us retire={}us",
                                                                slices.len(),
                                                                all_words.len(),
                                                                refs.len(),
                                                                submit_dur.as_micros(),
                                                                (wait_end - submit_dur).as_micros(),
                                                                (t_submit.elapsed() - wait_end).as_micros()
                                                            );
                                                        }
                                                        Ok((fence, TestResultClass::Pass))
                                                    }
                                                    Err(LinuxMsmError::GpuHang { .. }) => {
                                                        Err((RpcErrorCode::GpuHang, TestResultClass::Hang, true, "GPU hang on wait_fence".into()))
                                                    }
                                                    Err(LinuxMsmError::GpuFault { .. }) => {
                                                        Err((RpcErrorCode::GpuFault, TestResultClass::Fault, true, "GPU fault detected".into()))
                                                    }
                                                    Err(e) => Err((RpcErrorCode::InternalError, TestResultClass::Fault, true, format!("{e:?}"))),
                                                },
                                                Err(LinuxMsmError::GpuFault { .. }) => {
                                                    Err((RpcErrorCode::GpuFault, TestResultClass::Fault, true, "GPU fault on submit".into()))
                                                }
                                                Err(e) => Err((RpcErrorCode::InternalError, TestResultClass::Fault, false, format!("{e:?}"))),
                                            }
                                        }
                                    }
                                    GpuExecutor::Mock { as_gen, next_fence, .. } => {
                                        let val = *next_fence;
                                        *next_fence += 1;
                                        Ok((NmFenceToken::new(BackendKind::LinuxMsm as u32, 0, *as_gen, val), TestResultClass::Pass))
                                    }
                                    GpuExecutor::Unavailable(reason) => Err((
                                        RpcErrorCode::UnsupportedOp,
                                        TestResultClass::Unsupported,
                                        false,
                                        format!("drm/msm unavailable: {reason}"),
                                    )),
                                };

                                match exec_res {
                                    Ok((fence, cls)) => {
                                        let elapsed_us = t0.elapsed().as_micros().min(u128::from(u32::MAX)) as u32;
                                        let s = state.sessions.get_mut(&sid).unwrap();
                                        s.submit_seq += 1;
                                        let seq = s.submit_seq;
                                        let mut rep = Vec::with_capacity(40);
                                        rep.extend_from_slice(&fence.backend_kind.to_le_bytes());
                                        rep.extend_from_slice(&fence.ctx_id.to_le_bytes());
                                        rep.extend_from_slice(&fence.generation.to_le_bytes());
                                        rep.extend_from_slice(&fence.value.to_le_bytes());
                                        rep.extend_from_slice(&(cls as u32).to_le_bytes());
                                        rep.extend_from_slice(&elapsed_us.to_le_bytes());
                                        rep.extend_from_slice(&seq.to_le_bytes());
                                        send_reply(&mut stream, RpcMessageType::SubmitIb, req_id, sid, 0, &rep)
                                    }
                                    Err((code, cls, poison, msg)) => {
                                        if poison {
                                            if let Some(s) = state.sessions.get_mut(&sid) {
                                                s.poisoned = true;
                                            }
                                            let _ = state.capture_coredump_json(&msg, false);
                                            if let Some(s) = state.sessions.get_mut(&sid) {
                                                s.coredump_persisted = true;
                                            }
                                        }
                                        send_err(&mut stream, req_id, sid, code, cls, poison, &msg)
                                    }
                                }
                            }
                        }
                    }
                }
            }

            x if x == RpcMessageType::QueryCounters as u16 => {
                let snap = read_devfreq_and_thermal();
                let (faults, ts) = match &state.gpu {
                    GpuExecutor::Real(b) => (
                        b.query_faults().unwrap_or(0),
                        b.query_timestamp().unwrap_or(0),
                    ),
                    _ => (0, 0),
                };
                let json = format!(
                    "{{\"cur_freq_hz\":{},\"min_freq_hz\":{},\"max_freq_hz\":{},\"governor\":\"{}\",\"faults\":{},\"gpu_timestamp\":{},\"thermal_zones\":{}}}\n",
                    snap.cur_freq_hz,
                    snap.min_freq_hz,
                    snap.max_freq_hz,
                    snap.governor,
                    faults,
                    ts,
                    snap.thermal_millicelsius.len()
                );
                send_reply(&mut stream, RpcMessageType::QueryCounters, req_id, sid, 0, json.as_bytes())
            }

            x if x == RpcMessageType::SetDevfreqOpp as u16 => {
                if payload.len() < 8 {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::Fault, false, "expected u64 freq_hz")
                } else {
                    let freq = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    match pin_devfreq_opp(freq) {
                        Ok(cur) => send_reply(&mut stream, RpcMessageType::SetDevfreqOpp, req_id, sid, 0, &cur.to_le_bytes()),
                        Err(e) => send_err(&mut stream, req_id, sid, RpcErrorCode::UnsupportedOp, TestResultClass::Unsupported, false, &e),
                    }
                }
            }

            x if x == RpcMessageType::CaptureDevCoredump as u16 => {
                let raw = std::str::from_utf8(payload).unwrap_or("manual_capture").trim();
                let clear_devcd = raw == "1" || raw == "clear" || raw.contains("clear=1");
                let reason = if raw.is_empty() { "manual_capture" } else { raw };
                let dump_json = state.capture_coredump_json(reason, clear_devcd);
                if let Some(s) = state.sessions.get_mut(&sid) {
                    s.coredump_persisted = true;
                }
                send_reply(&mut stream, RpcMessageType::CaptureDevCoredump, req_id, sid, 0, &dump_json)
            }

            x if x == RpcMessageType::InjectHangTest as u16 => {
                // Validate session exists BEFORE capturing coredump (#157 #2)!
                if !state.sessions.contains_key(&sid) {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::InvalidSession, TestResultClass::Fault, false, "unknown session for INJECT_HANG_TEST")
                } else {
                    if let Some(s) = state.sessions.get_mut(&sid) {
                        s.poisoned = true;
                    }
                    let dump = state.capture_coredump_json("injected_hang_test", false);
                    if let Some(s) = state.sessions.get_mut(&sid) {
                        s.coredump_persisted = true;
                    }
                    send_reply(
                        &mut stream,
                        RpcMessageType::InjectHangTest,
                        req_id,
                        sid,
                        rpc_flags::SESSION_POISONED,
                        &dump,
                    )
                }
            }

            x if x == RpcMessageType::ResetGpuContext as u16 => {
                // Contract 5: persist coredump BEFORE reset if any poisoned session lacked one.
                let needs_dump = state
                    .sessions
                    .values()
                    .any(|s| s.poisoned && !s.coredump_persisted);
                if needs_dump {
                    let _ = state.capture_coredump_json("pre_reset_auto_capture", false);
                }
                state.reset_gpu_context();
                conn_sessions.clear();
                send_reply(
                    &mut stream,
                    RpcMessageType::ResetGpuContext,
                    req_id,
                    0,
                    0,
                    &state.as_generation.to_le_bytes(),
                )
            }

            x if x == RpcMessageType::RunTurnipCompare as u16 => {
                // Isolated subprocess ONLY — zero in-process Turnip linkage!
                // Invoked via `/opt/turnip/run-turnip.sh /opt/turnip/bin/turnip-runner <args>`
                // so Turnip/Vulkan .so libraries remain strictly isolated under `/opt/turnip/lib` (#179.2).
                const ALLOWED: &[&str] = &["--self-check", "--probe", "--bench-0a", "--bench-0b"];
                let raw_arg = match std::str::from_utf8(payload) {
                    Ok(s) => s.trim(),
                    Err(_) => "",
                };
                let args: Vec<&str> = if raw_arg.is_empty() {
                    vec!["--self-check"]
                } else {
                    raw_arg.split_whitespace().collect()
                };
                if args.iter().any(|a| !ALLOWED.contains(a)) {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::UnsupportedOp, TestResultClass::Unsupported, false, "disallowed turnip-runner argument")
                } else if !Path::new(&state.turnip_runner).is_file()
                    || (!state.turnip_launcher.is_empty() && !Path::new(&state.turnip_launcher).is_file())
                {
                    send_err(&mut stream, req_id, sid, RpcErrorCode::UnsupportedOp, TestResultClass::Missing, false, "isolated /opt/turnip/run-turnip.sh or /opt/turnip/bin/turnip-runner not present")
                } else {
                    let out_res = if !state.turnip_launcher.is_empty() {
                        Command::new(&state.turnip_launcher)
                            .arg(&state.turnip_runner)
                            .args(&args)
                            .output()
                    } else {
                        Command::new(&state.turnip_runner).args(&args).output()
                    };
                    match out_res {
                        Ok(out) if out.status.success() => {
                            send_reply(&mut stream, RpcMessageType::RunTurnipCompare, req_id, sid, 0, &out.stdout)
                        }
                        Ok(out) => {
                            let msg = String::from_utf8_lossy(&out.stderr);
                            send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::Fault, false, &msg)
                        }
                        Err(e) => send_err(&mut stream, req_id, sid, RpcErrorCode::InternalError, TestResultClass::Fault, false, &e.to_string()),
                    }
                }
            }

            _ => send_err(
                &mut stream,
                req_id,
                sid,
                RpcErrorCode::UnsupportedOp,
                TestResultClass::Unsupported,
                false,
                "unsupported NMRP opcode",
            ),
        };

        if res.is_err() {
            break;
        }
    }

    // Contract 5: disconnect immediately cleans up ALL session BOs!
    for sid in conn_sessions {
        state.cleanup_session(sid);
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut bind_addr = format!("0.0.0.0:{NM_RPC_DEFAULT_TCP_PORT}");
    let mut drm_node = DEFAULT_DRM_RENDER_NODE.to_string();
    let mut mock_gpu = false;
    let mut coredump_script = DEFAULT_COREDUMP_SCRIPT.to_string();
    let mut turnip_launcher = DEFAULT_TURNIP_LAUNCHER.to_string();
    let mut turnip_runner = DEFAULT_TURNIP_RUNNER.to_string();
    let mut self_check = false;
    let mut probe_only = false;
    let mut reboot_bootloader = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--serve" if i + 1 < args.len() => {
                bind_addr = args[i + 1].clone();
                i += 2;
            }
            "--drm-node" if i + 1 < args.len() => {
                drm_node = args[i + 1].clone();
                i += 2;
            }
            "--mock-gpu" => {
                mock_gpu = true;
                i += 1;
            }
            "--coredump-script" if i + 1 < args.len() => {
                coredump_script = args[i + 1].clone();
                i += 2;
            }
            "--turnip-launcher" if i + 1 < args.len() => {
                turnip_launcher = args[i + 1].clone();
                i += 2;
            }
            "--turnip-runner" if i + 1 < args.len() => {
                turnip_runner = args[i + 1].clone();
                i += 2;
            }
            "--self-check" => {
                self_check = true;
                i += 1;
            }
            "--reboot-bootloader" => {
                reboot_bootloader = true;
                i += 1;
            }
            "--probe-only" => {
                probe_only = true;
                // BusyBox `/usr/libexec/selftest.sh` invokes:
                //   `/bin/pm4-runner --probe-only /dev/dri/renderD128` (#179.2)
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    drm_node = args[i + 1].clone();
                    i += 2;
                } else {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }

    if reboot_bootloader {
        #[cfg(target_os = "linux")]
        {
            unsafe extern "C" {
                fn sync();
                fn syscall(num: core::ffi::c_long, ...) -> core::ffi::c_long;
            }
            #[cfg(target_arch = "aarch64")]
            const SYS_REBOOT: core::ffi::c_long = 142;
            #[cfg(target_arch = "x86_64")]
            const SYS_REBOOT: core::ffi::c_long = 169;
            const LINUX_REBOOT_MAGIC1: usize = 0xfee1_dead;
            const LINUX_REBOOT_MAGIC2: usize = 0x2812_1969;
            const LINUX_REBOOT_CMD_RESTART2: usize = 0xa1b2_c3d4;
            let reason = b"bootloader\0";
            unsafe {
                sync();
                let rc = syscall(
                    SYS_REBOOT,
                    LINUX_REBOOT_MAGIC1,
                    LINUX_REBOOT_MAGIC2,
                    LINUX_REBOOT_CMD_RESTART2,
                    reason.as_ptr(),
                );
                eprintln!("reboot(RESTART2, bootloader) returned rc={}", rc);
            }
            return ExitCode::FAILURE;
        }
        #[cfg(not(target_os = "linux"))]
        {
            eprintln!("--reboot-bootloader only supported on Linux");
            return ExitCode::FAILURE;
        }
    }

    if probe_only {
        return match probe_drm_msm_json(&drm_node) {
            Ok(json) => {
                println!("{}", json);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{{\"ok\":false,\"error\":\"{}\"}}", e);
                ExitCode::FAILURE
            }
        };
    }

    if self_check {
        let st = ServerState::new(
            drm_node,
            mock_gpu,
            coredump_script,
            turnip_launcher,
            turnip_runner,
        );
        println!(
            "pm4-runner v1 ready (mock_gpu={}, as_gen={})",
            st.mock_gpu,
            st.gpu.as_generation()
        );
        return ExitCode::SUCCESS;
    }

    let mut state = ServerState::new(
        drm_node,
        mock_gpu,
        coredump_script,
        turnip_launcher,
        turnip_runner,
    );
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("bind {} failed: {}", bind_addr, e);
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "pm4-runner listening on {} (mock_gpu={}, as_gen={})",
        bind_addr,
        state.mock_gpu,
        state.gpu.as_generation()
    );

    for stream in listener.incoming().flatten() {
        handle_client(stream, &mut state);
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use native_metal_schema::NmRpcFrameHeader;
    use std::thread;

    fn send_and_recv(
        stream: &mut TcpStream,
        msg_type: RpcMessageType,
        req_id: u64,
        session_id: u32,
        payload: &[u8],
    ) -> (NmRpcFrameHeader, Vec<u8>) {
        let frame = encode_rpc_frame(msg_type, req_id, session_id, 0, payload).unwrap();
        stream.write_all(&frame).unwrap();
        let mut hdr_buf = [0u8; NM_RPC_HEADER_BYTES];
        stream.read_exact(&mut hdr_buf).unwrap();
        let len = u32::from_le_bytes(hdr_buf[20..24].try_into().unwrap()) as usize;
        let mut raw = vec![0u8; NM_RPC_HEADER_BYTES + len];
        raw[..NM_RPC_HEADER_BYTES].copy_from_slice(&hdr_buf);
        if len > 0 {
            stream.read_exact(&mut raw[NM_RPC_HEADER_BYTES..]).unwrap();
        }
        let (hdr, pl) = decode_rpc_frame(&raw).unwrap();
        (hdr, pl.to_vec())
    }

    fn make_bo_alloc_payload(size_bytes: u64) -> Vec<u8> {
        let mut pl = Vec::with_capacity(24);
        pl.extend_from_slice(&size_bytes.to_le_bytes());
        pl.extend_from_slice(&4096u32.to_le_bytes()); // align_bytes
        pl.extend_from_slice(&0u32.to_le_bytes());    // usage_flags
        pl.extend_from_slice(&0u32.to_le_bytes());    // coherency_mode
        pl.extend_from_slice(&0u32.to_le_bytes());    // reserved
        pl
    }

    #[test]
    fn live_mode_without_drm_rejects_bo_alloc_with_unsupported_contract7() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let mut state = ServerState::new(
                "/dev/dri/nonexistent-renderD999".to_string(),
                false,
                "/bin/false".to_string(),
                "/opt/turnip/run-turnip.sh".to_string(),
                "/opt/turnip/nonexistent".to_string(),
            );
            let (stream, _) = listener.accept().unwrap();
            handle_client(stream, &mut state);
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let (h, _) = send_and_recv(&mut client, RpcMessageType::Hello, 1, 0, &[]);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);

        let (h, p) = send_and_recv(&mut client, RpcMessageType::SessionOpen, 2, 0, &[]);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);
        let sid = u32::from_le_bytes(p[0..4].try_into().unwrap());

        let alloc_pl = make_bo_alloc_payload(4096);
        let (h, p) = send_and_recv(&mut client, RpcMessageType::BoAlloc, 3, sid, &alloc_pl);
        assert_ne!(h.flags & rpc_flags::IS_ERROR, 0, "Contract 7: must fail without /dev/dri");
        let code = u32::from_le_bytes(p[0..4].try_into().unwrap());
        let cls = u32::from_le_bytes(p[4..8].try_into().unwrap());
        assert_eq!(code, RpcErrorCode::UnsupportedOp as u32);
        assert_eq!(cls, TestResultClass::Unsupported as u32);

        drop(client);
        srv.join().unwrap();
    }

    #[test]
    fn mock_mode_session_bo_hang_coredump_reset_and_disconnect_cleanup() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let mut state = ServerState::new(
                "/dev/dri/nonexistent".to_string(),
                true,
                "/bin/true".to_string(),
                "/opt/turnip/run-turnip.sh".to_string(),
                "/opt/turnip/nonexistent".to_string(),
            );
            let (stream, _) = listener.accept().unwrap();
            handle_client(stream, &mut state);
            // After client disconnect, all BOs must be cleaned up!
            match &state.gpu {
                GpuExecutor::Mock { bos, .. } => assert!(bos.is_empty(), "BO leak on disconnect!"),
                _ => panic!("expected mock executor"),
            }
            assert!(state.sessions.is_empty(), "session leak on disconnect!");
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let (h, p) = send_and_recv(&mut client, RpcMessageType::SessionOpen, 1, 0, &[]);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);
        let sid = u32::from_le_bytes(p[0..4].try_into().unwrap());
        let gen1 = u64::from_le_bytes(p[4..12].try_into().unwrap());

        // Alloc + write + readback
        let alloc_pl = make_bo_alloc_payload(4096);
        let (h, p) = send_and_recv(&mut client, RpcMessageType::BoAlloc, 2, sid, &alloc_pl);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);
        let bo_id = u64::from_le_bytes(p[0..8].try_into().unwrap());

        let mut wr = Vec::new();
        wr.extend_from_slice(&bo_id.to_le_bytes());
        wr.extend_from_slice(&16u64.to_le_bytes());
        wr.extend_from_slice(b"ADRENO740_OK");
        let (h, _) = send_and_recv(&mut client, RpcMessageType::BoWrite, 3, sid, &wr);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);

        let mut rd = Vec::new();
        rd.extend_from_slice(&bo_id.to_le_bytes());
        rd.extend_from_slice(&16u64.to_le_bytes());
        rd.extend_from_slice(&12u32.to_le_bytes());
        let (h, p) = send_and_recv(&mut client, RpcMessageType::BoRead, 4, sid, &rd);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);
        assert_eq!(&p, b"ADRENO740_OK");

        // OOB BoWrite & BoRead MUST return InternalError + Fault, NOT UnsupportedOp (#179.2)!
        let mut wr_oob = Vec::new();
        wr_oob.extend_from_slice(&bo_id.to_le_bytes());
        wr_oob.extend_from_slice(&4092u64.to_le_bytes());
        wr_oob.extend_from_slice(&[0u8; 16]);
        let (h, p) = send_and_recv(&mut client, RpcMessageType::BoWrite, 41, sid, &wr_oob);
        assert_ne!(h.flags & rpc_flags::IS_ERROR, 0);
        assert_eq!(u32::from_le_bytes(p[0..4].try_into().unwrap()), RpcErrorCode::InternalError as u32);
        assert_eq!(u32::from_le_bytes(p[4..8].try_into().unwrap()), TestResultClass::Fault as u32);

        let mut rd_oob = Vec::new();
        rd_oob.extend_from_slice(&bo_id.to_le_bytes());
        rd_oob.extend_from_slice(&4092u64.to_le_bytes());
        rd_oob.extend_from_slice(&16u32.to_le_bytes());
        let (h, p) = send_and_recv(&mut client, RpcMessageType::BoRead, 42, sid, &rd_oob);
        assert_ne!(h.flags & rpc_flags::IS_ERROR, 0);
        assert_eq!(u32::from_le_bytes(p[0..4].try_into().unwrap()), RpcErrorCode::InternalError as u32);
        assert_eq!(u32::from_le_bytes(p[4..8].try_into().unwrap()), TestResultClass::Fault as u32);

        // Verify default BusyBox helper paths match #179.2 exactly
        assert_eq!(DEFAULT_COREDUMP_SCRIPT, "/usr/libexec/capture-devcoredump.sh");
        assert_eq!(DEFAULT_TURNIP_LAUNCHER, "/opt/turnip/run-turnip.sh");
        assert_eq!(DEFAULT_TURNIP_RUNNER, "/opt/turnip/bin/turnip-runner");

        // Inject hang -> session poisoned + coredump JSON returned
        let (h, p) = send_and_recv(&mut client, RpcMessageType::InjectHangTest, 5, sid, &[]);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);
        assert_ne!(h.flags & rpc_flags::SESSION_POISONED, 0);
        assert!(std::str::from_utf8(&p).unwrap().contains("injected_hang_test"));

        // Disallowed RUN_TURNIP_COMPARE arg must be rejected with UnsupportedOp
        let (h, p) = send_and_recv(&mut client, RpcMessageType::RunTurnipCompare, 55, sid, b"--evil");
        assert_ne!(h.flags & rpc_flags::IS_ERROR, 0);
        assert_eq!(u32::from_le_bytes(p[0..4].try_into().unwrap()), RpcErrorCode::UnsupportedOp as u32);

        // Next op on poisoned session must be rejected with SessionPoisoned
        let (h, p) = send_and_recv(&mut client, RpcMessageType::BoAlloc, 6, sid, &alloc_pl);
        assert_ne!(h.flags & rpc_flags::IS_ERROR, 0);
        assert_eq!(u32::from_le_bytes(p[0..4].try_into().unwrap()), RpcErrorCode::SessionPoisoned as u32);

        // Capture coredump before reset
        let (h, _) = send_and_recv(&mut client, RpcMessageType::CaptureDevCoredump, 7, sid, &[]);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);

        // Reset GPU context -> generation bumps
        let (h, p) = send_and_recv(&mut client, RpcMessageType::ResetGpuContext, 8, sid, &[]);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);
        let gen2 = u64::from_le_bytes(p[0..8].try_into().unwrap());
        assert!(gen2 > gen1, "address_space_generation must increase on reset");

        // Open fresh session & allocate a BO, then drop connection without freeing
        let (h, p) = send_and_recv(&mut client, RpcMessageType::SessionOpen, 9, 0, &[]);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);
        let sid2 = u32::from_le_bytes(p[0..4].try_into().unwrap());
        let (h, _) = send_and_recv(&mut client, RpcMessageType::BoAlloc, 10, sid2, &alloc_pl);
        assert_eq!(h.flags & rpc_flags::IS_ERROR, 0);

        drop(client);
        srv.join().unwrap();
    }
}
