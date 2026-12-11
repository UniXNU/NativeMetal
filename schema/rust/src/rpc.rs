// SPDX-License-Identifier: BSD-2-Clause-Patent
use core::mem::{align_of, offset_of, size_of};

use crate::crc32_update;
use crate::fence::NmFenceToken;
use crate::resource::{NmGpuAddress, NmResourceToken};

pub const NM_RPC_MAGIC: u32 = 0x4E4D_5250; // "NMRP"
pub const NM_RPC_PROTOCOL_VERSION: u16 = 1;
pub const NM_RPC_HEADER_BYTES: usize = 32;
pub const NM_RPC_MAX_FRAME_BYTES: u32 = 16 * 1024 * 1024;
pub const NM_RPC_MAX_BOS_PER_SESSION: u32 = 1024;
pub const NM_RPC_MAX_BO_BYTES_PER_SESSION: u64 = 512 * 1024 * 1024;
pub const NM_RPC_MAX_IBS_PER_SUBMIT: u32 = 128;
pub const NM_RPC_MAX_RELOCS_PER_SUBMIT: u32 = 4096;
pub const NM_RPC_MAX_BO_REFS_PER_SUBMIT: u32 = 1024;
pub const NM_RPC_MAX_READBACK_BYTES: u32 = 32 * 1024 * 1024;
pub const NM_RPC_MAX_INFLIGHT_REQUESTS: u32 = 16;
pub const NM_RPC_DEFAULT_SUBMIT_TIMEOUT_MS: u32 = 5000;
pub const NM_RPC_DEFAULT_READBACK_TIMEOUT_MS: u32 = 5000;
pub const NM_RPC_DEFAULT_TCP_PORT: u16 = 7400;

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RpcMessageType {
    Hello = 1,
    Ping = 2,
    SessionOpen = 3,
    SessionClose = 4,
    BoAlloc = 16,
    BoFree = 17,
    BoWrite = 18,
    BoRead = 19,
    SubmitIb = 32,
    WaitFence = 33,
    CancelRequest = 34,
    QueryCounters = 48,
    SetDevfreqOpp = 49,
    CaptureDevCoredump = 64,
    ResetGpuContext = 65,
    InjectHangTest = 66,
    RunTurnipCompare = 80,
    ErrorReply = 255,
}

pub mod rpc_flags {
    pub const IS_RESPONSE: u32 = 1 << 0;
    pub const IS_ERROR: u32 = 1 << 1;
    pub const SESSION_POISONED: u32 = 1 << 2;
    pub const REQUEST_CANCELLED: u32 = 1 << 3;
}

/// Contract 7 strict 7+1 classification. Non-`Pass` states are NEVER counted as pass.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TestResultClass {
    Pass = 0,
    PixelMismatch = 1,
    SyncMismatch = 2,
    Missing = 3,
    Unsupported = 4,
    Fault = 5,
    Hang = 6,
    RequiresFixture = 7,
    NotTested = 8,
}

impl TestResultClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::PixelMismatch => "pixel_mismatch",
            Self::SyncMismatch => "sync_mismatch",
            Self::Missing => "missing",
            Self::Unsupported => "unsupported",
            Self::Fault => "fault",
            Self::Hang => "hang",
            Self::RequiresFixture => "requires_fixture",
            Self::NotTested => "not_tested",
        }
    }

    pub const fn is_pass(self) -> bool {
        matches!(self, Self::Pass)
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RpcErrorCode {
    Ok = 0,
    BadMagic = 1,
    UnsupportedVersion = 2,
    CrcMismatch = 3,
    FrameTooLarge = 4,
    QuotaExceeded = 5,
    InvalidSession = 6,
    SessionPoisoned = 7,
    Timeout = 8,
    Cancelled = 9,
    GpuFault = 10,
    GpuHang = 11,
    FirmwareMismatch = 12,
    PermissionDenied = 13,
    UnsupportedOp = 14,
    InternalError = 15,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRpcFrameHeader {
    pub magic: u32,
    pub protocol_version: u16,
    pub message_type: u16,
    pub request_id: u64,
    pub session_id: u32,
    pub payload_length: u32,
    pub flags: u32,
    pub crc32: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRpcHelloReply {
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

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRpcBoAllocReq {
    pub size_bytes: u64,
    pub align_bytes: u32,
    pub usage_flags: u32,
    pub coherency_mode: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRpcBoAllocReply {
    pub token: NmResourceToken,
    pub gpu_addr: NmGpuAddress,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRpcSubmitIbHeader {
    pub address_space_generation: u64,
    pub ib_count: u32,
    pub bo_ref_count: u32,
    pub reloc_count: u32,
    pub timeout_ms: u32,
    pub flags: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRpcSubmitIbReply {
    pub fence: NmFenceToken,
    pub result_class: u32,
    pub gpu_time_us: u32,
    pub submit_seq: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRpcErrorReply {
    pub error_code: u32,
    pub result_class: u32,
    pub session_poisoned: u32,
    pub detail_bytes: u32,
    pub fault_iova: u64,
}

const _: () = {
    assert!(size_of::<NmRpcFrameHeader>() == 32);
    assert!(align_of::<NmRpcFrameHeader>() == 8);
    assert!(offset_of!(NmRpcFrameHeader, magic) == 0);
    assert!(offset_of!(NmRpcFrameHeader, protocol_version) == 4);
    assert!(offset_of!(NmRpcFrameHeader, message_type) == 6);
    assert!(offset_of!(NmRpcFrameHeader, request_id) == 8);
    assert!(offset_of!(NmRpcFrameHeader, session_id) == 16);
    assert!(offset_of!(NmRpcFrameHeader, payload_length) == 20);
    assert!(offset_of!(NmRpcFrameHeader, flags) == 24);
    assert!(offset_of!(NmRpcFrameHeader, crc32) == 28);

    assert!(size_of::<NmRpcHelloReply>() == 64);
    assert!(size_of::<NmRpcBoAllocReq>() == 24);
    assert!(size_of::<NmRpcBoAllocReply>() == 48);
    assert!(size_of::<NmRpcSubmitIbHeader>() == 32);
    assert!(size_of::<NmRpcSubmitIbReply>() == 40);
    assert!(size_of::<NmRpcErrorReply>() == 24);
};

pub fn encode_rpc_frame(
    message_type: RpcMessageType,
    request_id: u64,
    session_id: u32,
    flags: u32,
    payload: &[u8],
) -> Result<Vec<u8>, RpcErrorCode> {
    let total = NM_RPC_HEADER_BYTES
        .checked_add(payload.len())
        .ok_or(RpcErrorCode::FrameTooLarge)?;
    if total > NM_RPC_MAX_FRAME_BYTES as usize {
        return Err(RpcErrorCode::FrameTooLarge);
    }
    let payload_length = u32::try_from(payload.len()).map_err(|_| RpcErrorCode::FrameTooLarge)?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&NM_RPC_MAGIC.to_le_bytes());
    out.extend_from_slice(&NM_RPC_PROTOCOL_VERSION.to_le_bytes());
    out.extend_from_slice(&(message_type as u16).to_le_bytes());
    out.extend_from_slice(&request_id.to_le_bytes());
    out.extend_from_slice(&session_id.to_le_bytes());
    out.extend_from_slice(&payload_length.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    let crc = crc32_update(crc32_update(0, &out), payload);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

pub fn decode_rpc_frame(frame: &[u8]) -> Result<(NmRpcFrameHeader, &[u8]), RpcErrorCode> {
    if frame.len() < NM_RPC_HEADER_BYTES || frame.len() > NM_RPC_MAX_FRAME_BYTES as usize {
        return Err(RpcErrorCode::FrameTooLarge);
    }
    let magic = u32::from_le_bytes(frame[0..4].try_into().unwrap());
    if magic != NM_RPC_MAGIC {
        return Err(RpcErrorCode::BadMagic);
    }
    let protocol_version = u16::from_le_bytes(frame[4..6].try_into().unwrap());
    if protocol_version != NM_RPC_PROTOCOL_VERSION {
        return Err(RpcErrorCode::UnsupportedVersion);
    }
    let message_type = u16::from_le_bytes(frame[6..8].try_into().unwrap());
    let request_id = u64::from_le_bytes(frame[8..16].try_into().unwrap());
    let session_id = u32::from_le_bytes(frame[16..20].try_into().unwrap());
    let payload_length = u32::from_le_bytes(frame[20..24].try_into().unwrap());
    let flags = u32::from_le_bytes(frame[24..28].try_into().unwrap());
    let crc32 = u32::from_le_bytes(frame[28..32].try_into().unwrap());

    let expected_len = NM_RPC_HEADER_BYTES
        .checked_add(payload_length as usize)
        .ok_or(RpcErrorCode::FrameTooLarge)?;
    if expected_len != frame.len() || expected_len > NM_RPC_MAX_FRAME_BYTES as usize {
        return Err(RpcErrorCode::FrameTooLarge);
    }
    let payload = &frame[NM_RPC_HEADER_BYTES..];
    let computed_crc = crc32_update(crc32_update(0, &frame[0..28]), payload);
    if computed_crc != crc32 {
        return Err(RpcErrorCode::CrcMismatch);
    }

    Ok((
        NmRpcFrameHeader {
            magic,
            protocol_version,
            message_type,
            request_id,
            session_id,
            payload_length,
            flags,
            crc32,
        },
        payload,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpc_frame_roundtrip_and_errors() {
        let mut frame = encode_rpc_frame(
            RpcMessageType::Hello,
            99,
            1,
            rpc_flags::IS_RESPONSE,
            b"sheng-a740",
        )
        .expect("encode");
        let (hdr, payload) = decode_rpc_frame(&frame).expect("decode");
        assert_eq!(hdr.request_id, 99);
        assert_eq!(payload, b"sheng-a740");

        // Corrupt CRC
        let last = frame.len() - 1;
        frame[last] ^= 1;
        assert_eq!(decode_rpc_frame(&frame), Err(RpcErrorCode::CrcMismatch));

        // Corrupt version
        frame[4] = 99;
        assert_eq!(decode_rpc_frame(&frame), Err(RpcErrorCode::UnsupportedVersion));

        // Corrupt magic
        frame[0] = 0;
        assert_eq!(decode_rpc_frame(&frame), Err(RpcErrorCode::BadMagic));
    }
}
