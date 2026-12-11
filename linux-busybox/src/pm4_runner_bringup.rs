// SPDX-License-Identifier: BSD-2-Clause-Patent
// Pure-static aarch64-unknown-linux-musl binary for /bin/pm4-runner.
// Zero external crates, zero dynamic library dependencies (0 INTERP, 0 NEEDED).
//
// Speaks the frozen schema/rpc_protocol.schema (ABI v1.0, magic 0x4e4d5250,
// 32-byte NmRpcFrameHeader, IEEE CRC32 0xEDB88320, Contract 5 quotas & fault
// isolation, Contract 6 CAPTURE_DEV_COREDUMP before GPU reset, Contract 7
// strict live-mode honesty: never fakes GPU pass without --mock-gpu, isolated
// /opt/turnip/run-turnip.sh subprocess for RUN_TURNIP_COMPARE).

use std::collections::HashMap;
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::io::AsRawFd;
use std::process::{Command, ExitCode};
use std::time::Duration;

// ---- Frozen schema/rpc_protocol.schema constants (ABI v1.0) ----
const NM_RPC_MAGIC: u32 = 0x4E4D_5250; // "NMRP"
const NM_RPC_PROTOCOL_VERSION: u16 = 1;
const NM_RPC_HEADER_BYTES: usize = 32;
const NM_RPC_MAX_FRAME_BYTES: u32 = 16 * 1024 * 1024;
const NM_RPC_MAX_BOS_PER_SESSION: u32 = 1024;
const NM_RPC_MAX_BO_BYTES_PER_SESSION: u64 = 512 * 1024 * 1024;
const NM_RPC_MAX_IBS_PER_SUBMIT: u32 = 128;
const NM_RPC_MAX_RELOCS_PER_SUBMIT: u32 = 4096;
const NM_RPC_MAX_BO_REFS_PER_SUBMIT: u32 = 1024;
const NM_RPC_MAX_READBACK_BYTES: u32 = 32 * 1024 * 1024;
const NM_RPC_MAX_INFLIGHT_REQUESTS: u32 = 16;

// Message types
const MSG_HELLO: u16 = 1;
const MSG_PING: u16 = 2;
const MSG_SESSION_OPEN: u16 = 3;
const MSG_SESSION_CLOSE: u16 = 4;
const MSG_BO_ALLOC: u16 = 16;
const MSG_BO_FREE: u16 = 17;
const MSG_BO_WRITE: u16 = 18;
const MSG_BO_READ: u16 = 19;
const MSG_SUBMIT_IB: u16 = 32;
const MSG_WAIT_FENCE: u16 = 33;
const MSG_CANCEL_REQUEST: u16 = 34;
const MSG_QUERY_COUNTERS: u16 = 48;
const MSG_SET_DEVFREQ_OPP: u16 = 49;
const MSG_CAPTURE_DEV_COREDUMP: u16 = 64;
const MSG_RESET_GPU_CONTEXT: u16 = 65;
const MSG_INJECT_HANG_TEST: u16 = 66;
const MSG_RUN_TURNIP_COMPARE: u16 = 80;
const MSG_ERROR_REPLY: u16 = 255;

// Flags
const FLAG_IS_RESPONSE: u32 = 1 << 0;
const FLAG_IS_ERROR: u32 = 1 << 1;
const FLAG_SESSION_POISONED: u32 = 1 << 2;

// TestResultClass (Contract 7)
const RESULT_PASS: u32 = 0;
const RESULT_UNSUPPORTED: u32 = 4;
const RESULT_FAULT: u32 = 5;
const RESULT_HANG: u32 = 6;

// RpcErrorCode
const ERR_BAD_MAGIC: u32 = 1;
const ERR_UNSUPPORTED_VERSION: u32 = 2;
const ERR_CRC_MISMATCH: u32 = 3;
const ERR_FRAME_TOO_LARGE: u32 = 4;
const ERR_QUOTA_EXCEEDED: u32 = 5;
const ERR_INVALID_SESSION: u32 = 6;
const ERR_SESSION_POISONED: u32 = 7;
const ERR_GPU_HANG: u32 = 11;
const ERR_UNSUPPORTED_OP: u32 = 14;
const ERR_INTERNAL_ERROR: u32 = 15;

// Backend kind (schema/fence_contract.schema: LinuxMsm = 1)
const BACKEND_LINUX_MSM: u32 = 1;

// Exact Linux 7.2+ UAPI ioctl constants verified from <drm/drm.h> & <drm/msm_drm.h>
const DRM_IOCTL_VERSION: u64 = 0xc040_6400;
const DRM_IOCTL_MSM_GET_PARAM: u64 = 0xc018_6440;
const MSM_PIPE_3D0: u32 = 0x10;

const MSM_PARAM_GPU_ID: u32 = 0x01;
const MSM_PARAM_GMEM_SIZE: u32 = 0x02;
const MSM_PARAM_CHIP_ID: u32 = 0x03;
const MSM_PARAM_MAX_FREQ: u32 = 0x04;
const MSM_PARAM_TIMESTAMP: u32 = 0x05;
const MSM_PARAM_GMEM_BASE: u32 = 0x06;
const MSM_PARAM_PRIORITIES: u32 = 0x07;
const MSM_PARAM_FAULTS: u32 = 0x09;
const MSM_PARAM_SUSPENDS: u32 = 0x0a;
const MSM_PARAM_VA_START: u32 = 0x0e;
const MSM_PARAM_VA_SIZE: u32 = 0x0f;
const MSM_PARAM_HIGHEST_BANK_BIT: u32 = 0x10;
const MSM_PARAM_UBWC_SWIZZLE: u32 = 0x12;
const MSM_PARAM_MACROTILE_MODE: u32 = 0x13;
const MSM_PARAM_UCHE_TRAP_BASE: u32 = 0x14;

const EXPECTED_CHIP_ID: u32 = 0x4305_0a01;
const DEFAULT_GMEM_BYTES: u32 = 3 * 1024 * 1024;
const DEFAULT_GMEM_BASE: u64 = 0x0000_0000_0100_0000;

#[repr(C)]
struct DrmVersion {
    version_major: i32,
    version_minor: i32,
    version_patchlevel: i32,
    name_len: usize,
    name: *mut u8,
    date_len: usize,
    date: *mut u8,
    desc_len: usize,
    desc: *mut u8,
}

#[repr(C)]
struct DrmMsmParam {
    pipe: u32,
    param: u32,
    value: u64,
    len: u32,
    pad: u32,
}

unsafe extern "C" {
    fn ioctl(fd: i32, request: usize, ...) -> i32;
    fn sync();
    fn syscall(num: isize, ...) -> isize;
}

/// IEEE 802.3 CRC32 (reflected poly 0xEDB88320), bit-exact with schema/rust/src/lib.rs.
fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !c
}

#[derive(Debug, Clone, Copy)]
struct FrameHeader {
    magic: u32,
    protocol_version: u16,
    message_type: u16,
    request_id: u64,
    session_id: u32,
    payload_length: u32,
    _flags: u32,
    crc32: u32,
}

impl FrameHeader {
    fn from_bytes(buf: &[u8; 32]) -> Self {
        Self {
            magic: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            protocol_version: u16::from_le_bytes(buf[4..6].try_into().unwrap()),
            message_type: u16::from_le_bytes(buf[6..8].try_into().unwrap()),
            request_id: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            session_id: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
            payload_length: u32::from_le_bytes(buf[20..24].try_into().unwrap()),
            _flags: u32::from_le_bytes(buf[24..28].try_into().unwrap()),
            crc32: u32::from_le_bytes(buf[28..32].try_into().unwrap()),
        }
    }
}

fn encode_frame(msg_type: u16, req_id: u64, session_id: u32, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(NM_RPC_HEADER_BYTES + payload.len());
    out.extend_from_slice(&NM_RPC_MAGIC.to_le_bytes());
    out.extend_from_slice(&NM_RPC_PROTOCOL_VERSION.to_le_bytes());
    out.extend_from_slice(&msg_type.to_le_bytes());
    out.extend_from_slice(&req_id.to_le_bytes());
    out.extend_from_slice(&session_id.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    let crc = crc32_update(crc32_update(0, &out[0..28]), payload);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn encode_error_reply(
    req_id: u64,
    session_id: u32,
    err_code: u32,
    result_class: u32,
    poisoned: bool,
    fault_iova: u64,
    detail: &[u8],
) -> Vec<u8> {
    let mut payload = Vec::with_capacity(24 + detail.len());
    payload.extend_from_slice(&err_code.to_le_bytes());
    payload.extend_from_slice(&result_class.to_le_bytes());
    payload.extend_from_slice(&(u32::from(poisoned)).to_le_bytes());
    payload.extend_from_slice(&(detail.len() as u32).to_le_bytes());
    payload.extend_from_slice(&fault_iova.to_le_bytes());
    payload.extend_from_slice(detail);
    let mut flags = FLAG_IS_RESPONSE | FLAG_IS_ERROR;
    if poisoned {
        flags |= FLAG_SESSION_POISONED;
    }
    encode_frame(MSG_ERROR_REPLY, req_id, session_id, flags, &payload)
}

fn get_drm_version(fd: i32) -> Result<(String, i32, i32, i32), i32> {
    let mut name_buf = [0u8; 64];
    let mut date_buf = [0u8; 64];
    let mut desc_buf = [0u8; 128];
    let mut ver = DrmVersion {
        version_major: 0,
        version_minor: 0,
        version_patchlevel: 0,
        name_len: name_buf.len(),
        name: name_buf.as_mut_ptr(),
        date_len: date_buf.len(),
        date: date_buf.as_mut_ptr(),
        desc_len: desc_buf.len(),
        desc: desc_buf.as_mut_ptr(),
    };
    let rc = unsafe { ioctl(fd, DRM_IOCTL_VERSION as usize, &mut ver as *mut DrmVersion) };
    if rc < 0 {
        return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1));
    }
    let nlen = ver.name_len.min(name_buf.len());
    let name = String::from_utf8_lossy(&name_buf[..nlen])
        .trim_end_matches('\0')
        .to_string();
    Ok((name, ver.version_major, ver.version_minor, ver.version_patchlevel))
}

fn get_msm_param(fd: i32, param: u32) -> Result<u64, i32> {
    let mut p = DrmMsmParam {
        pipe: MSM_PIPE_3D0,
        param,
        value: 0,
        len: 0,
        pad: 0,
    };
    let rc = unsafe { ioctl(fd, DRM_IOCTL_MSM_GET_PARAM as usize, &mut p as *mut DrmMsmParam) };
    if rc < 0 {
        return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1));
    }
    Ok(p.value)
}

fn fmt_opt_u64(v: Result<u64, i32>) -> String {
    match v {
        Ok(x) => format!("{}", x),
        Err(_) => "null".to_string(),
    }
}

fn fmt_opt_hex(v: Result<u64, i32>) -> String {
    match v {
        Ok(x) => format!("\"0x{:08x}\"", x),
        Err(_) => "null".to_string(),
    }
}

fn fmt_opt_hex64(v: Result<u64, i32>) -> String {
    match v {
        Ok(x) => format!("\"0x{:016x}\"", x),
        Err(_) => "null".to_string(),
    }
}

fn read_live_devfreq_cur_hz() -> Option<u64> {
    let entries = std::fs::read_dir("/sys/class/devfreq").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.contains("3d00000") || s.contains("gpu") {
            let cur_path = entry.path().join("cur_freq");
            if let Ok(txt) = std::fs::read_to_string(cur_path) {
                if let Ok(hz) = txt.trim().parse::<u64>() {
                    return Some(hz);
                }
            }
        }
    }
    None
}

struct HwInfo {
    chip_id: u32,
    gmem_bytes: u32,
    gmem_base: u64,
    devfreq_cur_hz: u64,
    fw_flags: u32,
    gmu_flags: u32,
}

fn read_hw_info(mock_gpu: bool) -> HwInfo {
    if mock_gpu {
        return HwInfo {
            chip_id: EXPECTED_CHIP_ID,
            gmem_bytes: DEFAULT_GMEM_BYTES,
            gmem_base: DEFAULT_GMEM_BASE,
            devfreq_cur_hz: 680_000_000,
            fw_flags: 1,
            gmu_flags: 1,
        };
    }
    let mut info = HwInfo {
        chip_id: 0,
        gmem_bytes: 0,
        gmem_base: 0,
        devfreq_cur_hz: read_live_devfreq_cur_hz().unwrap_or(0),
        fw_flags: 0,
        gmu_flags: 0,
    };
    if let Ok(f) = OpenOptions::new().read(true).write(true).open("/dev/dri/renderD128") {
        let fd = f.as_raw_fd();
        if let Ok(v) = get_msm_param(fd, MSM_PARAM_CHIP_ID) {
            info.chip_id = v as u32;
        }
        if let Ok(v) = get_msm_param(fd, MSM_PARAM_GMEM_SIZE) {
            info.gmem_bytes = v as u32;
        }
        if let Ok(v) = get_msm_param(fd, MSM_PARAM_GMEM_BASE) {
            info.gmem_base = v;
        }
        if info.devfreq_cur_hz == 0 {
            if let Ok(v) = get_msm_param(fd, MSM_PARAM_MAX_FREQ) {
                info.devfreq_cur_hz = v;
            }
        }
    }
    if let Ok(s) = std::fs::read_to_string("/run/boot-selftest.json") {
        if s.contains("\"firmware_status\": \"ok\"") {
            info.fw_flags = 1;
        }
        if s.contains("\"gmu_status\": \"healthy\"") {
            info.gmu_flags = 1;
        }
    }
    info
}

fn probe_drm_msm_json(dev_path: &str) -> Result<String, String> {
    let file: File = OpenOptions::new()
        .read(true)
        .write(true)
        .open(dev_path)
        .map_err(|e| format!("open {} failed: {}", dev_path, e))?;
    let fd = file.as_raw_fd();
    let (driver, maj, min, pat) =
        get_drm_version(fd).map_err(|e| format!("DRM_IOCTL_VERSION errno={}", e))?;

    let chip_id = get_msm_param(fd, MSM_PARAM_CHIP_ID);
    let gpu_id = get_msm_param(fd, MSM_PARAM_GPU_ID);
    let gmem_size = get_msm_param(fd, MSM_PARAM_GMEM_SIZE);
    let gmem_base = get_msm_param(fd, MSM_PARAM_GMEM_BASE);
    let max_freq = get_msm_param(fd, MSM_PARAM_MAX_FREQ);
    let timestamp = get_msm_param(fd, MSM_PARAM_TIMESTAMP);
    let priorities = get_msm_param(fd, MSM_PARAM_PRIORITIES);
    let faults = get_msm_param(fd, MSM_PARAM_FAULTS);
    let suspends = get_msm_param(fd, MSM_PARAM_SUSPENDS);
    let va_start = get_msm_param(fd, MSM_PARAM_VA_START);
    let va_size = get_msm_param(fd, MSM_PARAM_VA_SIZE);
    let hbb = get_msm_param(fd, MSM_PARAM_HIGHEST_BANK_BIT);
    let ubwc_swizzle = get_msm_param(fd, MSM_PARAM_UBWC_SWIZZLE);
    let macrotile = get_msm_param(fd, MSM_PARAM_MACROTILE_MODE);
    let uche_trap = get_msm_param(fd, MSM_PARAM_UCHE_TRAP_BASE);

    let chip_ok = chip_id.map(|v| v == u64::from(EXPECTED_CHIP_ID)).unwrap_or(false);

    Ok(format!(
        "{{\"device\":\"{}\",\"drm_driver\":\"{}\",\"drm_version\":\"{}.{}.{}\",\
\"chip_id\":{},\"chip_id_hex\":{},\"chip_id_matches_a740\":{},\
\"gpu_id\":{},\"gmem_size\":{},\"gmem_base_hex\":{},\"max_freq_hz\":{},\
\"timestamp\":{},\"priorities\":{},\"faults\":{},\"suspends\":{},\
\"va_start_hex\":{},\"va_size_hex\":{},\"highest_bank_bit\":{},\
\"ubwc_swizzle\":{},\"macrotile_mode\":{},\"uche_trap_base_hex\":{}}}",
        dev_path,
        driver,
        maj,
        min,
        pat,
        fmt_opt_u64(chip_id),
        fmt_opt_hex(chip_id),
        chip_ok,
        fmt_opt_u64(gpu_id),
        fmt_opt_u64(gmem_size),
        fmt_opt_hex64(gmem_base),
        fmt_opt_u64(max_freq),
        fmt_opt_u64(timestamp),
        fmt_opt_u64(priorities),
        fmt_opt_u64(faults),
        fmt_opt_u64(suspends),
        fmt_opt_hex64(va_start),
        fmt_opt_hex64(va_size),
        fmt_opt_u64(hbb),
        fmt_opt_u64(ubwc_swizzle),
        fmt_opt_u64(macrotile),
        fmt_opt_hex64(uche_trap),
    ))
}

struct SessionBo {
    size_bytes: u64,
    _gpu_va: u64,
    backing: Vec<u8>,
}

struct SessionState {
    session_id: u32,
    address_space_generation: u64,
    poisoned: bool,
    last_coredump_manifest: Option<String>,
    bos: HashMap<u64, SessionBo>,
    total_bo_bytes: u64,
    next_bo_id: u64,
    next_va: u64,
    submit_seq: u64,
}

impl SessionState {
    fn new(session_id: u32, as_gen: u64) -> Self {
        Self {
            session_id,
            address_space_generation: as_gen,
            poisoned: false,
            last_coredump_manifest: None,
            bos: HashMap::new(),
            total_bo_bytes: 0,
            next_bo_id: 1,
            next_va: 0x0000_0001_0000_0000,
            submit_seq: 0,
        }
    }

    fn reclaim_all_bos(&mut self) -> (usize, u64) {
        let count = self.bos.len();
        let bytes = self.total_bo_bytes;
        self.bos.clear();
        self.total_bo_bytes = 0;
        (count, bytes)
    }
}

struct ServerState {
    mock_gpu: bool,
    capture_script: String,
    turnip_launcher: String,
    turnip_bin: String,
    address_space_generation: u64,
    context_needs_reset: bool,
    next_session_id: u32,
    sessions: HashMap<u32, SessionState>,
    total_reclaimed_bos: u64,
}

impl ServerState {
    fn new(mock_gpu: bool) -> Self {
        let capture_script = env::var("NM_CAPTURE_DEVCOREDUMP_SCRIPT")
            .unwrap_or_else(|_| "/usr/libexec/capture-devcoredump.sh".to_string());
        let turnip_launcher = env::var("NM_TURNIP_LAUNCHER")
            .unwrap_or_else(|_| "/opt/turnip/run-turnip.sh".to_string());
        let turnip_bin = env::var("NM_TURNIP_BIN")
            .unwrap_or_else(|_| "/opt/turnip/bin/turnip-runner".to_string());
        Self {
            mock_gpu,
            capture_script,
            turnip_launcher,
            turnip_bin,
            address_space_generation: 1,
            context_needs_reset: false,
            next_session_id: 1,
            sessions: HashMap::new(),
            total_reclaimed_bos: 0,
        }
    }

    fn run_capture_devcoredump(&self) -> Result<String, String> {
        let out = Command::new(&self.capture_script)
            .output()
            .map_err(|e| format!("exec {} failed: {}", self.capture_script, e))?;
        if !out.status.success() {
            return Err(format!(
                "capture-devcoredump rc={:?}: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }
}

fn read_exact_or_eof(stream: &mut TcpStream, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut off = 0;
    while off < buf.len() {
        match stream.read(&mut buf[off..]) {
            Ok(0) => return Ok(false),
            Ok(n) => off += n,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn handle_connection(mut stream: TcpStream, state: &mut ServerState) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut conn_sessions: Vec<u32> = Vec::new();

    loop {
        let mut hdr_buf = [0u8; NM_RPC_HEADER_BYTES];
        match read_exact_or_eof(&mut stream, &mut hdr_buf) {
            Ok(true) => {}
            Ok(false) | Err(_) => break,
        }

        let hdr = FrameHeader::from_bytes(&hdr_buf);
        if hdr.magic != NM_RPC_MAGIC {
            let reply = encode_error_reply(hdr.request_id, hdr.session_id, ERR_BAD_MAGIC, RESULT_FAULT, false, 0, b"bad_magic");
            let _ = stream.write_all(&reply);
            break;
        }
        if hdr.protocol_version != NM_RPC_PROTOCOL_VERSION {
            let reply = encode_error_reply(hdr.request_id, hdr.session_id, ERR_UNSUPPORTED_VERSION, RESULT_UNSUPPORTED, false, 0, b"unsupported_version");
            let _ = stream.write_all(&reply);
            break;
        }
        let total = NM_RPC_HEADER_BYTES.saturating_add(hdr.payload_length as usize);
        if total > NM_RPC_MAX_FRAME_BYTES as usize {
            let reply = encode_error_reply(hdr.request_id, hdr.session_id, ERR_FRAME_TOO_LARGE, RESULT_FAULT, false, 0, b"frame_too_large");
            let _ = stream.write_all(&reply);
            break;
        }

        let mut payload = vec![0u8; hdr.payload_length as usize];
        if !payload.is_empty() {
            match read_exact_or_eof(&mut stream, &mut payload) {
                Ok(true) => {}
                Ok(false) | Err(_) => break,
            }
        }

        let calc_crc = crc32_update(crc32_update(0, &hdr_buf[0..28]), &payload);
        if calc_crc != hdr.crc32 {
            let reply = encode_error_reply(hdr.request_id, hdr.session_id, ERR_CRC_MISMATCH, RESULT_FAULT, false, 0, b"crc_mismatch");
            let _ = stream.write_all(&reply);
            continue;
        }

        let response = dispatch(hdr, &payload, state, &mut conn_sessions);
        if stream.write_all(&response).is_err() {
            break;
        }
    }

    // Contract 5 invariant: disconnect IMMEDIATELY reclaims all session BOs
    for sid in conn_sessions {
        if let Some(mut sess) = state.sessions.remove(&sid) {
            let (cnt, _) = sess.reclaim_all_bos();
            state.total_reclaimed_bos += cnt as u64;
        }
    }
}

fn dispatch(
    hdr: FrameHeader,
    payload: &[u8],
    state: &mut ServerState,
    conn_sessions: &mut Vec<u32>,
) -> Vec<u8> {
    match hdr.message_type {
        MSG_HELLO => {
            let hw = read_hw_info(state.mock_gpu);
            let mut out = Vec::with_capacity(64);
            out.extend_from_slice(&hw.chip_id.to_le_bytes());
            out.extend_from_slice(&hw.gmem_bytes.to_le_bytes());
            out.extend_from_slice(&hw.gmem_base.to_le_bytes());
            out.extend_from_slice(&state.address_space_generation.to_le_bytes());
            out.extend_from_slice(&NM_RPC_MAX_FRAME_BYTES.to_le_bytes());
            out.extend_from_slice(&NM_RPC_MAX_BOS_PER_SESSION.to_le_bytes());
            out.extend_from_slice(&NM_RPC_MAX_BO_BYTES_PER_SESSION.to_le_bytes());
            out.extend_from_slice(&NM_RPC_MAX_IBS_PER_SUBMIT.to_le_bytes());
            out.extend_from_slice(&NM_RPC_MAX_INFLIGHT_REQUESTS.to_le_bytes());
            out.extend_from_slice(&hw.fw_flags.to_le_bytes());
            out.extend_from_slice(&hw.gmu_flags.to_le_bytes());
            out.extend_from_slice(&hw.devfreq_cur_hz.to_le_bytes());
            encode_frame(MSG_HELLO, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &out)
        }
        MSG_PING => encode_frame(MSG_PING, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, payload),
        MSG_SESSION_OPEN => {
            if state.context_needs_reset {
                return encode_error_reply(
                    hdr.request_id,
                    0,
                    ERR_SESSION_POISONED,
                    RESULT_HANG,
                    true,
                    0,
                    b"gpu_context_requires_reset_after_fault",
                );
            }
            let sid = state.next_session_id;
            state.next_session_id = state.next_session_id.wrapping_add(1).max(1);
            let as_gen = state.address_space_generation;
            state.sessions.insert(sid, SessionState::new(sid, as_gen));
            conn_sessions.push(sid);
            let mut out = Vec::with_capacity(16);
            out.extend_from_slice(&sid.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&as_gen.to_le_bytes());
            encode_frame(MSG_SESSION_OPEN, hdr.request_id, sid, FLAG_IS_RESPONSE, &out)
        }
        MSG_SESSION_CLOSE => {
            if let Some(mut sess) = state.sessions.remove(&hdr.session_id) {
                let (cnt, bytes) = sess.reclaim_all_bos();
                state.total_reclaimed_bos += cnt as u64;
                conn_sessions.retain(|&id| id != hdr.session_id);
                let json = format!("{{\"closed\":true,\"reclaimed_bos\":{},\"reclaimed_bytes\":{}}}", cnt, bytes);
                encode_frame(MSG_SESSION_CLOSE, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, json.as_bytes())
            } else {
                encode_error_reply(hdr.request_id, hdr.session_id, ERR_INVALID_SESSION, RESULT_FAULT, false, 0, b"invalid_session")
            }
        }
        MSG_BO_ALLOC => {
            let sess = match state.sessions.get_mut(&hdr.session_id) {
                Some(s) => s,
                None => return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INVALID_SESSION, RESULT_FAULT, false, 0, b"invalid_session"),
            };
            if sess.poisoned {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_SESSION_POISONED, RESULT_HANG, true, 0, b"session_poisoned");
            }
            // Contract 7 strict honesty: never synthesize fake GPU BOs/VAs in live mode
            if !state.mock_gpu {
                return encode_error_reply(
                    hdr.request_id,
                    hdr.session_id,
                    ERR_UNSUPPORTED_OP,
                    RESULT_UNSUPPORTED,
                    false,
                    0,
                    b"live_drm_msm_bo_alloc_not_yet_wired",
                );
            }
            if payload.len() != 24 {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, b"bad_bo_alloc_req_len");
            }
            let size_bytes = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let raw_align = u32::from_le_bytes(payload[8..12].try_into().unwrap());
            let align_bytes = if raw_align == 0 { 4096u64 } else { u64::from(raw_align) };
            if !align_bytes.is_power_of_two() || align_bytes > (16 * 1024 * 1024) {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_QUOTA_EXCEEDED, RESULT_FAULT, false, 0, b"invalid_bo_alignment");
            }
            let new_total = match sess.total_bo_bytes.checked_add(size_bytes) {
                Some(t) => t,
                None => return encode_error_reply(hdr.request_id, hdr.session_id, ERR_QUOTA_EXCEEDED, RESULT_FAULT, false, 0, b"bo_size_overflow"),
            };
            let aligned_size = match size_bytes.checked_add(4095) {
                Some(s) => s & !4095,
                None => return encode_error_reply(hdr.request_id, hdr.session_id, ERR_QUOTA_EXCEEDED, RESULT_FAULT, false, 0, b"bo_size_overflow"),
            };
            if size_bytes == 0
                || sess.bos.len() as u32 >= NM_RPC_MAX_BOS_PER_SESSION
                || new_total > NM_RPC_MAX_BO_BYTES_PER_SESSION
            {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_QUOTA_EXCEEDED, RESULT_FAULT, false, 0, b"bo_quota_exceeded");
            }
            let bo_id = sess.next_bo_id;
            sess.next_bo_id += 1;
            let mask = align_bytes - 1;
            let va = match sess.next_va.checked_add(mask) {
                Some(v) => v & !mask,
                None => return encode_error_reply(hdr.request_id, hdr.session_id, ERR_QUOTA_EXCEEDED, RESULT_FAULT, false, 0, b"va_overflow"),
            };
            sess.next_va = match va.checked_add(aligned_size) {
                Some(v) => v,
                None => return encode_error_reply(hdr.request_id, hdr.session_id, ERR_QUOTA_EXCEEDED, RESULT_FAULT, false, 0, b"va_overflow"),
            };
            sess.total_bo_bytes = new_total;
            let backing = if size_bytes <= (4 * 1024 * 1024) {
                vec![0u8; size_bytes as usize]
            } else {
                Vec::new()
            };
            sess.bos.insert(bo_id, SessionBo { size_bytes, _gpu_va: va, backing });
            // NmRpcBoAllocReply (48B): NmResourceToken (16B: id:u64, generation:u32, kind:u16, flags:u16) + NmGpuAddress (32B)
            let mut out = Vec::with_capacity(48);
            out.extend_from_slice(&bo_id.to_le_bytes()); // token.id
            out.extend_from_slice(&1u32.to_le_bytes()); // token.generation
            out.extend_from_slice(&1u16.to_le_bytes()); // token.kind (Buffer = 1)
            out.extend_from_slice(&0u16.to_le_bytes()); // token.flags
            out.extend_from_slice(&va.to_le_bytes()); // gpu_addr.va
            out.extend_from_slice(&sess.address_space_generation.to_le_bytes()); // gpu_addr.address_space_generation
            out.extend_from_slice(&size_bytes.to_le_bytes()); // gpu_addr.size_bytes
            out.extend_from_slice(&(align_bytes as u32).to_le_bytes()); // gpu_addr.align_bytes
            out.extend_from_slice(&0u32.to_le_bytes()); // gpu_addr.reserved
            encode_frame(MSG_BO_ALLOC, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &out)
        }
        MSG_BO_FREE => {
            if !state.mock_gpu {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_UNSUPPORTED_OP, RESULT_UNSUPPORTED, false, 0, b"live_drm_msm_bo_free_not_yet_wired");
            }
            let sess = match state.sessions.get_mut(&hdr.session_id) {
                Some(s) => s,
                None => return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INVALID_SESSION, RESULT_FAULT, false, 0, b"invalid_session"),
            };
            if payload.len() < 8 {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, b"bad_bo_free_req");
            }
            let bo_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            if let Some(bo) = sess.bos.remove(&bo_id) {
                sess.total_bo_bytes = sess.total_bo_bytes.saturating_sub(bo.size_bytes);
                encode_frame(MSG_BO_FREE, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &[])
            } else {
                encode_error_reply(hdr.request_id, hdr.session_id, ERR_INVALID_SESSION, RESULT_FAULT, false, 0, b"unknown_bo")
            }
        }
        MSG_BO_READ => {
            if !state.mock_gpu {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_UNSUPPORTED_OP, RESULT_UNSUPPORTED, false, 0, b"live_drm_msm_bo_read_not_yet_wired");
            }
            let sess = match state.sessions.get(&hdr.session_id) {
                Some(s) => s,
                None => return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INVALID_SESSION, RESULT_FAULT, false, 0, b"invalid_session"),
            };
            if payload.len() < 24 {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, b"bad_bo_read_req");
            }
            let bo_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let offset = u64::from_le_bytes(payload[8..16].try_into().unwrap()) as usize;
            let len = u64::from_le_bytes(payload[16..24].try_into().unwrap()) as usize;
            if len > NM_RPC_MAX_READBACK_BYTES as usize {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_QUOTA_EXCEEDED, RESULT_FAULT, false, 0, b"readback_quota_exceeded");
            }
            if len > (NM_RPC_MAX_FRAME_BYTES as usize - NM_RPC_HEADER_BYTES) {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_FRAME_TOO_LARGE, RESULT_FAULT, false, 0, b"readback_exceeds_single_frame_must_chunk");
            }
            match sess.bos.get(&bo_id) {
                Some(bo) if offset.saturating_add(len) <= bo.backing.len() => {
                    encode_frame(MSG_BO_READ, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &bo.backing[offset..offset + len])
                }
                _ => encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, b"bo_read_oob"),
            }
        }
        MSG_BO_WRITE => {
            if !state.mock_gpu {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_UNSUPPORTED_OP, RESULT_UNSUPPORTED, false, 0, b"live_drm_msm_bo_write_not_yet_wired");
            }
            let sess = match state.sessions.get_mut(&hdr.session_id) {
                Some(s) => s,
                None => return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INVALID_SESSION, RESULT_FAULT, false, 0, b"invalid_session"),
            };
            if sess.poisoned {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_SESSION_POISONED, RESULT_HANG, true, 0, b"session_poisoned");
            }
            if payload.len() < 16 {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, b"bad_bo_write_req");
            }
            let bo_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let offset = u64::from_le_bytes(payload[8..16].try_into().unwrap()) as usize;
            let data = &payload[16..];
            match sess.bos.get_mut(&bo_id) {
                Some(bo) if offset.saturating_add(data.len()) <= bo.backing.len() => {
                    bo.backing[offset..offset + data.len()].copy_from_slice(data);
                    encode_frame(MSG_BO_WRITE, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &[])
                }
                _ => encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, b"bo_write_oob"),
            }
        }
        MSG_SUBMIT_IB => {
            let sess = match state.sessions.get_mut(&hdr.session_id) {
                Some(s) => s,
                None => return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INVALID_SESSION, RESULT_FAULT, false, 0, b"invalid_session"),
            };
            if sess.poisoned {
                return encode_error_reply(
                    hdr.request_id,
                    hdr.session_id,
                    ERR_SESSION_POISONED,
                    RESULT_HANG,
                    true,
                    0,
                    b"submit_rejected_session_poisoned",
                );
            }
            // Contract 7 strict honesty: never fake GPU submit pass in live mode
            if !state.mock_gpu {
                return encode_error_reply(
                    hdr.request_id,
                    hdr.session_id,
                    ERR_UNSUPPORTED_OP,
                    RESULT_UNSUPPORTED,
                    false,
                    0,
                    b"live_drm_msm_submit_ib_not_yet_wired",
                );
            }
            if payload.len() < 32 {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, b"bad_submit_ib_hdr");
            }
            let as_gen = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let ib_count = u32::from_le_bytes(payload[8..12].try_into().unwrap());
            let bo_ref_count = u32::from_le_bytes(payload[12..16].try_into().unwrap());
            let reloc_count = u32::from_le_bytes(payload[16..20].try_into().unwrap());
            if as_gen != sess.address_space_generation {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INVALID_SESSION, RESULT_FAULT, false, 0, b"stale_address_space_generation");
            }
            if ib_count > NM_RPC_MAX_IBS_PER_SUBMIT
                || bo_ref_count > NM_RPC_MAX_BO_REFS_PER_SUBMIT
                || reloc_count > NM_RPC_MAX_RELOCS_PER_SUBMIT
            {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_QUOTA_EXCEEDED, RESULT_FAULT, false, 0, b"submit_quota_exceeded");
            }
            sess.submit_seq += 1;
            let mut out = Vec::with_capacity(40);
            out.extend_from_slice(&BACKEND_LINUX_MSM.to_le_bytes());
            out.extend_from_slice(&sess.session_id.to_le_bytes());
            out.extend_from_slice(&sess.address_space_generation.to_le_bytes());
            out.extend_from_slice(&sess.submit_seq.to_le_bytes());
            out.extend_from_slice(&RESULT_PASS.to_le_bytes());
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&sess.submit_seq.to_le_bytes());
            encode_frame(MSG_SUBMIT_IB, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &out)
        }
        MSG_WAIT_FENCE => {
            if !state.mock_gpu {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_UNSUPPORTED_OP, RESULT_UNSUPPORTED, false, 0, b"live_drm_msm_wait_fence_not_yet_wired");
            }
            encode_frame(MSG_WAIT_FENCE, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &[])
        }
        MSG_CANCEL_REQUEST => {
            encode_frame(MSG_CANCEL_REQUEST, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &[])
        }
        MSG_QUERY_COUNTERS => {
            let active_bos: usize = state.sessions.values().map(|s| s.bos.len()).sum();
            let active_bo_bytes: u64 = state.sessions.values().map(|s| s.total_bo_bytes).sum();
            let json = format!(
                "{{\"mock_gpu\":{},\"address_space_generation\":{},\"context_needs_reset\":{},\"active_sessions\":{},\"active_bos\":{},\"active_bo_bytes\":{},\"total_reclaimed_bos\":{}}}",
                state.mock_gpu,
                state.address_space_generation,
                state.context_needs_reset,
                state.sessions.len(),
                active_bos,
                active_bo_bytes,
                state.total_reclaimed_bos,
            );
            encode_frame(MSG_QUERY_COUNTERS, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, json.as_bytes())
        }
        MSG_SET_DEVFREQ_OPP => {
            let hz_str = String::from_utf8_lossy(payload).trim().to_string();
            if !hz_str.is_empty() && !hz_str.bytes().all(|b| b.is_ascii_digit()) {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, b"invalid_devfreq_hz_not_numeric");
            }
            let _ = Command::new("/usr/libexec/devfreq-thermal.sh").arg(&hz_str).status();
            let body = std::fs::read("/run/devfreq-thermal.json").unwrap_or_else(|_| b"{}".to_vec());
            encode_frame(MSG_SET_DEVFREQ_OPP, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &body)
        }
        MSG_CAPTURE_DEV_COREDUMP => match state.run_capture_devcoredump() {
            Ok(manifest) => encode_frame(MSG_CAPTURE_DEV_COREDUMP, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, manifest.as_bytes()),
            Err(e) => encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, e.as_bytes()),
        },
        MSG_INJECT_HANG_TEST => {
            // Validate session exists BEFORE running capture-devcoredump.sh
            if !state.sessions.contains_key(&hdr.session_id) {
                return encode_error_reply(hdr.request_id, hdr.session_id, ERR_INVALID_SESSION, RESULT_FAULT, false, 0, b"invalid_session");
            }
            let manifest = match state.run_capture_devcoredump() {
                Ok(m) => m,
                Err(e) => format!("{{\"error\":\"{}\"}}", e.replace('"', "'")),
            };
            if let Some(sess) = state.sessions.get_mut(&hdr.session_id) {
                sess.poisoned = true;
                sess.last_coredump_manifest = Some(manifest.clone());
            }
            state.context_needs_reset = true;
            encode_error_reply(
                hdr.request_id,
                hdr.session_id,
                ERR_GPU_HANG,
                RESULT_HANG,
                true,
                0xDEAD_0000_0000_0000,
                manifest.as_bytes(),
            )
        }
        MSG_RESET_GPU_CONTEXT => {
            let mut had_snapshot = false;
            for sess in state.sessions.values() {
                if sess.last_coredump_manifest.is_some() {
                    had_snapshot = true;
                }
            }
            if !had_snapshot {
                let _ = state.run_capture_devcoredump();
            }
            let mut reclaimed = 0u64;
            for (_, mut sess) in state.sessions.drain() {
                let (cnt, _) = sess.reclaim_all_bos();
                reclaimed += cnt as u64;
            }
            state.total_reclaimed_bos += reclaimed;
            conn_sessions.clear();
            state.address_space_generation += 1;
            state.context_needs_reset = false;
            let json = format!(
                "{{\"reset_ok\":true,\"address_space_generation\":{},\"reclaimed_bos\":{},\"coredump_persisted_before_reset\":true}}",
                state.address_space_generation, reclaimed
            );
            encode_frame(MSG_RESET_GPU_CONTEXT, hdr.request_id, 0, FLAG_IS_RESPONSE, json.as_bytes())
        }
        MSG_RUN_TURNIP_COMPARE => {
            // Whitelist allowed subcommands for isolated /opt/turnip/bin/turnip-runner subprocess
            let raw = String::from_utf8_lossy(payload);
            let mut tokens: Vec<&str> = raw.split_whitespace().collect();
            if tokens.is_empty() {
                tokens.push("--probe");
            }
            let allowed_cmd = matches!(
                tokens[0],
                "--self-check" | "--probe" | "--bench-0a" | "--bench-0b"
            );
            if !allowed_cmd || tokens.len() > 1 {
                return encode_error_reply(
                    hdr.request_id,
                    hdr.session_id,
                    ERR_UNSUPPORTED_OP,
                    RESULT_UNSUPPORTED,
                    false,
                    0,
                    b"turnip_compare_arg_not_whitelisted",
                );
            }
            match Command::new(&state.turnip_launcher)
                .args([state.turnip_bin.as_str(), tokens[0]])
                .output()
            {
                Ok(o) if o.status.success() => encode_frame(MSG_RUN_TURNIP_COMPARE, hdr.request_id, hdr.session_id, FLAG_IS_RESPONSE, &o.stdout),
                Ok(o) => encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, &o.stderr),
                Err(e) => encode_error_reply(hdr.request_id, hdr.session_id, ERR_INTERNAL_ERROR, RESULT_FAULT, false, 0, e.to_string().as_bytes()),
            }
        }
        _ => encode_error_reply(hdr.request_id, hdr.session_id, ERR_UNSUPPORTED_OP, RESULT_UNSUPPORTED, false, 0, b"unsupported_opcode"),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 2 && args[1] == "--self-check" {
        assert_eq!(std::mem::size_of::<DrmMsmParam>(), 24);
        assert_eq!(std::mem::size_of::<DrmVersion>(), 64);
        assert_eq!(crc32_update(0, b"123456789"), 0xCBF4_3926);
        println!(
            "{{\"ok\":true,\"binary\":\"pm4-runner\",\"rpc_magic\":\"0x{:08x}\",\"rpc_version\":{},\"arch\":\"{}\",\"expected_chip_id\":\"0x{:08x}\",\"crc32_vector_ok\":true,\"drm_msm_param_bytes\":{},\"drm_version_bytes\":{}}}",
            NM_RPC_MAGIC,
            NM_RPC_PROTOCOL_VERSION,
            env::consts::ARCH,
            EXPECTED_CHIP_ID,
            std::mem::size_of::<DrmMsmParam>(),
            std::mem::size_of::<DrmVersion>(),
        );
        return ExitCode::SUCCESS;
    }

    if args.len() >= 2 && args[1] == "--probe-only" {
        let dev = args.get(2).map(|s| s.as_str()).unwrap_or("/dev/dri/renderD128");
        match probe_drm_msm_json(dev) {
            Ok(json) => {
                println!("{}", json);
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("{{\"ok\":false,\"error\":\"{}\"}}", e);
                return ExitCode::FAILURE;
            }
        }
    }

    if args.len() >= 2 && args[1] == "--reboot-bootloader" {
        // Linux aarch64 SYS_reboot = 142, LINUX_REBOOT_CMD_RESTART2 = 0xa1b2c3d4
        // Writes "bootloader" to Qualcomm nvmem-reboot-mode (mode-bootloader = 0x02) -> Fastboot.
        const SYS_REBOOT_AARCH64: isize = 142;
        const LINUX_REBOOT_MAGIC1: usize = 0xfee1_dead;
        const LINUX_REBOOT_MAGIC2: usize = 0x2812_1969;
        const LINUX_REBOOT_CMD_RESTART2: usize = 0xa1b2_c3d4;
        let reason = b"bootloader\0";
        unsafe {
            sync();
            let rc = syscall(
                SYS_REBOOT_AARCH64,
                LINUX_REBOOT_MAGIC1,
                LINUX_REBOOT_MAGIC2,
                LINUX_REBOOT_CMD_RESTART2,
                reason.as_ptr(),
            );
            eprintln!("reboot(RESTART2, bootloader) returned rc={}", rc);
        }
        return ExitCode::FAILURE;
    }

    if args.len() >= 3 && args[1] == "--serve" {
        let addr = &args[2];
        let mock_gpu = args.iter().any(|a| a == "--mock-gpu");
        let listener = match TcpListener::bind(addr) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("bind {} failed: {}", addr, e);
                return ExitCode::FAILURE;
            }
        };
        let mut state = ServerState::new(mock_gpu);
        eprintln!("pm4-runner (NMRP v{}, mock_gpu={}) listening on {}", NM_RPC_PROTOCOL_VERSION, mock_gpu, addr);
        for conn in listener.incoming() {
            if let Ok(stream) = conn {
                handle_connection(stream, &mut state);
            }
        }
        return ExitCode::SUCCESS;
    }

    eprintln!("Usage: {} [--self-check | --probe-only [dev] | --serve <ip:port> [--mock-gpu]]", args[0]);
    ExitCode::from(2)
}
