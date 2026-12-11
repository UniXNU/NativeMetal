/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Generated/frozen from schema/rpc_protocol.schema (ABI v1.0). */
#ifndef NATIVE_METAL_RPC_PROTOCOL_H
#define NATIVE_METAL_RPC_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>

#include "command_batch.h"
#include "fence_contract.h"
#include "resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_RPC_MAGIC                      UINT32_C(0x4e4d5250) /* "NMRP" */
#define NM_RPC_PROTOCOL_VERSION           UINT16_C(1)
#define NM_RPC_HEADER_BYTES               UINT32_C(32)
#define NM_RPC_MAX_FRAME_BYTES            UINT32_C(16777216)   /* 16 MiB */
#define NM_RPC_MAX_BOS_PER_SESSION        UINT32_C(1024)
#define NM_RPC_MAX_BO_BYTES_PER_SESSION   UINT64_C(536870912)  /* 512 MiB */
#define NM_RPC_MAX_IBS_PER_SUBMIT         UINT32_C(128)
#define NM_RPC_MAX_RELOCS_PER_SUBMIT      UINT32_C(4096)
#define NM_RPC_MAX_BO_REFS_PER_SUBMIT     UINT32_C(1024)
#define NM_RPC_MAX_READBACK_BYTES         UINT32_C(33554432)   /* 32 MiB */
#define NM_RPC_MAX_INFLIGHT_REQUESTS      UINT32_C(16)
#define NM_RPC_DEFAULT_SUBMIT_TIMEOUT_MS  UINT32_C(5000)
#define NM_RPC_DEFAULT_READBACK_TIMEOUT_MS UINT32_C(5000)
#define NM_RPC_DEFAULT_TCP_PORT           UINT16_C(7400)

enum NmRpcMessageType {
    NM_RPC_MSG_HELLO                = 1,
    NM_RPC_MSG_PING                 = 2,
    NM_RPC_MSG_SESSION_OPEN         = 3,
    NM_RPC_MSG_SESSION_CLOSE        = 4,
    NM_RPC_MSG_BO_ALLOC             = 16,
    NM_RPC_MSG_BO_FREE              = 17,
    NM_RPC_MSG_BO_WRITE             = 18,
    NM_RPC_MSG_BO_READ              = 19,
    NM_RPC_MSG_SUBMIT_IB            = 32,
    NM_RPC_MSG_WAIT_FENCE           = 33,
    NM_RPC_MSG_CANCEL_REQUEST       = 34,
    NM_RPC_MSG_QUERY_COUNTERS       = 48,
    NM_RPC_MSG_SET_DEVFREQ_OPP      = 49,
    NM_RPC_MSG_CAPTURE_DEV_COREDUMP = 64,
    NM_RPC_MSG_RESET_GPU_CONTEXT    = 65,
    NM_RPC_MSG_INJECT_HANG_TEST     = 66,
    NM_RPC_MSG_RUN_TURNIP_COMPARE   = 80,
    NM_RPC_MSG_ERROR_REPLY          = 255,
};

enum NmRpcFlags {
    NM_RPC_FLAG_IS_RESPONSE       = 1u << 0,
    NM_RPC_FLAG_IS_ERROR          = 1u << 1,
    NM_RPC_FLAG_SESSION_POISONED  = 1u << 2,
    NM_RPC_FLAG_REQUEST_CANCELLED = 1u << 3,
};

/* Strict Contract 7 classification: non-pass classes NEVER count as pass. */
enum NmTestResultClass {
    NM_RESULT_PASS             = 0,
    NM_RESULT_PIXEL_MISMATCH   = 1,
    NM_RESULT_SYNC_MISMATCH    = 2,
    NM_RESULT_MISSING          = 3,
    NM_RESULT_UNSUPPORTED      = 4,
    NM_RESULT_FAULT            = 5,
    NM_RESULT_HANG             = 6,
    NM_RESULT_REQUIRES_FIXTURE = 7,
    NM_RESULT_NOT_TESTED       = 8,
};

enum NmRpcErrorCode {
    NM_RPC_ERR_OK                  = 0,
    NM_RPC_ERR_BAD_MAGIC           = 1,
    NM_RPC_ERR_UNSUPPORTED_VERSION = 2,
    NM_RPC_ERR_CRC_MISMATCH        = 3,
    NM_RPC_ERR_FRAME_TOO_LARGE     = 4,
    NM_RPC_ERR_QUOTA_EXCEEDED      = 5,
    NM_RPC_ERR_INVALID_SESSION     = 6,
    NM_RPC_ERR_SESSION_POISONED    = 7,
    NM_RPC_ERR_TIMEOUT             = 8,
    NM_RPC_ERR_CANCELLED           = 9,
    NM_RPC_ERR_GPU_FAULT           = 10,
    NM_RPC_ERR_GPU_HANG            = 11,
    NM_RPC_ERR_FIRMWARE_MISMATCH   = 12,
    NM_RPC_ERR_PERMISSION_DENIED   = 13,
    NM_RPC_ERR_UNSUPPORTED_OP      = 14,
    NM_RPC_ERR_INTERNAL_ERROR      = 15,
};

typedef struct NmRpcFrameHeader {
    uint32_t magic;
    uint16_t protocol_version;
    uint16_t message_type;
    uint64_t request_id;
    uint32_t session_id;
    uint32_t payload_length;
    uint32_t flags;
    uint32_t crc32;
} NmRpcFrameHeader;

typedef struct NmRpcHelloReply {
    uint32_t chip_id;
    uint32_t gmem_bytes;
    uint64_t gmem_base;
    uint64_t address_space_generation;
    uint32_t max_frame_bytes;
    uint32_t max_bos_per_session;
    uint64_t max_bo_bytes_per_session;
    uint32_t max_ibs_per_submit;
    uint32_t max_inflight_requests;
    uint32_t firmware_status_flags;
    uint32_t gmu_status_flags;
    uint64_t devfreq_cur_hz;
} NmRpcHelloReply;

typedef struct NmRpcBoAllocReq {
    uint64_t size_bytes;
    uint32_t align_bytes;
    uint32_t usage_flags;
    uint32_t coherency_mode;
    uint32_t reserved;
} NmRpcBoAllocReq;

typedef struct NmRpcBoAllocReply {
    NmResourceToken token;
    NmGpuAddress gpu_addr;
} NmRpcBoAllocReply;

typedef struct NmRpcSubmitIbHeader {
    uint64_t address_space_generation;
    uint32_t ib_count;
    uint32_t bo_ref_count;
    uint32_t reloc_count;
    uint32_t timeout_ms;
    uint32_t flags;
    uint32_t reserved;
} NmRpcSubmitIbHeader;

typedef struct NmRpcSubmitIbReply {
    NmFenceToken fence;
    uint32_t result_class;
    uint32_t gpu_time_us;
    uint64_t submit_seq;
} NmRpcSubmitIbReply;

typedef struct NmRpcErrorReply {
    uint32_t error_code;
    uint32_t result_class;
    uint32_t session_poisoned;
    uint32_t detail_bytes;
    uint64_t fault_iova;
} NmRpcErrorReply;

NM_STATIC_ASSERT(sizeof(NmRpcFrameHeader) == 32, "NmRpcFrameHeader must be 32 bytes");
NM_STATIC_ASSERT(offsetof(NmRpcFrameHeader, magic) == 0, "rpc.magic");
NM_STATIC_ASSERT(offsetof(NmRpcFrameHeader, protocol_version) == 4, "rpc.protocol_version");
NM_STATIC_ASSERT(offsetof(NmRpcFrameHeader, message_type) == 6, "rpc.message_type");
NM_STATIC_ASSERT(offsetof(NmRpcFrameHeader, request_id) == 8, "rpc.request_id");
NM_STATIC_ASSERT(offsetof(NmRpcFrameHeader, session_id) == 16, "rpc.session_id");
NM_STATIC_ASSERT(offsetof(NmRpcFrameHeader, payload_length) == 20, "rpc.payload_length");
NM_STATIC_ASSERT(offsetof(NmRpcFrameHeader, flags) == 24, "rpc.flags");
NM_STATIC_ASSERT(offsetof(NmRpcFrameHeader, crc32) == 28, "rpc.crc32");

NM_STATIC_ASSERT(sizeof(NmRpcHelloReply) == 64, "NmRpcHelloReply must be 64 bytes");
NM_STATIC_ASSERT(sizeof(NmRpcBoAllocReq) == 24, "NmRpcBoAllocReq must be 24 bytes");
NM_STATIC_ASSERT(sizeof(NmRpcBoAllocReply) == 48, "NmRpcBoAllocReply must be 48 bytes");
NM_STATIC_ASSERT(sizeof(NmRpcSubmitIbHeader) == 32, "NmRpcSubmitIbHeader must be 32 bytes");
NM_STATIC_ASSERT(sizeof(NmRpcSubmitIbReply) == 40, "NmRpcSubmitIbReply must be 40 bytes");
NM_STATIC_ASSERT(sizeof(NmRpcErrorReply) == 24, "NmRpcErrorReply must be 24 bytes");

static inline uint32_t nm_rpc_compute_crc32(const NmRpcFrameHeader *hdr,
                                            const uint8_t *payload, size_t payload_len) {
    uint32_t crc = nm_crc32_update(0, (const uint8_t *)hdr, offsetof(NmRpcFrameHeader, crc32));
    if (payload && payload_len > 0) {
        crc = nm_crc32_update(crc, payload, payload_len);
    }
    return crc;
}

static inline uint32_t nm_rpc_validate_frame(const uint8_t *frame_bytes, size_t len) {
    if (!frame_bytes || len < sizeof(NmRpcFrameHeader)) {
        return NM_RPC_ERR_FRAME_TOO_LARGE;
    }
    NmRpcFrameHeader hdr;
    memcpy(&hdr, frame_bytes, sizeof(hdr));
    if (hdr.magic != NM_RPC_MAGIC) {
        return NM_RPC_ERR_BAD_MAGIC;
    }
    if (hdr.protocol_version != NM_RPC_PROTOCOL_VERSION) {
        return NM_RPC_ERR_UNSUPPORTED_VERSION;
    }
    uint64_t total = (uint64_t)sizeof(NmRpcFrameHeader) + (uint64_t)hdr.payload_length;
    if (total > (uint64_t)NM_RPC_MAX_FRAME_BYTES || total != (uint64_t)len) {
        return NM_RPC_ERR_FRAME_TOO_LARGE;
    }
    uint32_t expected = nm_rpc_compute_crc32(&hdr, frame_bytes + sizeof(hdr), hdr.payload_length);
    if (expected != hdr.crc32) {
        return NM_RPC_ERR_CRC_MISMATCH;
    }
    return NM_RPC_ERR_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_RPC_PROTOCOL_H */
