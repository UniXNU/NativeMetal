/* SPDX-License-Identifier: MIT */
/* Generated/frozen from schema/command_batch.schema (ABI v1.0). */
#ifndef NATIVE_METAL_COMMAND_BATCH_H
#define NATIVE_METAL_COMMAND_BATCH_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "fence_contract.h"
#include "resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_COMMAND_BATCH_MAGIC         UINT32_C(0x4e4d4342) /* "NMCB" */
#define NM_COMMAND_BATCH_ABI_MAJOR     UINT16_C(1)
#define NM_COMMAND_BATCH_ABI_MINOR     UINT16_C(0)
#define NM_COMMAND_BATCH_MAX_BYTES     UINT32_C(67108864)   /* 64 MiB */
#define NM_COMMAND_BATCH_MAX_COMMANDS  UINT32_C(65536)
#define NM_COMMAND_BATCH_MAX_RESOURCES UINT32_C(16384)
#define NM_COMMAND_BATCH_MAX_RELOCS    UINT32_C(65536)
#define NM_COMMAND_BATCH_MAX_FENCES    UINT32_C(4096)
#define NM_MAX_IB_SEGMENTS_PER_SUBMIT  UINT32_C(128)

enum NmCommandOpcode {
    NM_CMD_NOP                        = 0,
    NM_CMD_BEGIN_PASS                 = 1,
    NM_CMD_END_PASS                   = 2,
    NM_CMD_BIND_COMPUTE_PIPELINE      = 10,
    NM_CMD_DISPATCH_COMPUTE           = 11,
    NM_CMD_DISPATCH_COMPUTE_INDIRECT  = 12,
    NM_CMD_BLIT_FILL_BUFFER           = 20,
    NM_CMD_BLIT_COPY_BUFFER           = 21,
    NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE = 22,
    NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER = 23,
    NM_CMD_BLIT_COPY_TEXTURE          = 24,
    NM_CMD_BLIT_CLEAR_TEXTURE         = 25,
    NM_CMD_BARRIER                    = 30,
    NM_CMD_WRITE_TIMESTAMP            = 31,
    NM_CMD_WAIT_FENCE                 = 32,
    NM_CMD_SIGNAL_FENCE               = 33,
    NM_CMD_DRAW_PRIMITIVES            = 40,
    NM_CMD_DRAW_INDEXED_PRIMITIVES    = 41,
    NM_CMD_PRESENT_SCANOUT            = 50,
};

enum NmCommandFlags {
    NM_CMD_FLAG_IN_UNSPLITTABLE_PASS      = 1u << 0,
    NM_CMD_FLAG_SAFE_SPLIT_POINT          = 1u << 1,
    NM_CMD_FLAG_REQUIRES_CACHE_FLUSH      = 1u << 2,
    NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE = 1u << 3,
};

enum NmBatchFlags {
    NM_BATCH_FLAG_RELEASE_NO_SAMPLING = 1u << 0,
    NM_BATCH_FLAG_DIAG_TRACE_ENABLED  = 1u << 1,
    NM_BATCH_FLAG_ALLOW_GMEM_BINNING  = 1u << 2,
    NM_BATCH_FLAG_ALLOW_UBWC          = 1u << 3,
};

enum NmIbSegmentFlags {
    NM_IB_SEG_REQUIRES_STATE_RESTORE = 1u << 0,
    NM_IB_SEG_HAS_PRE_BARRIER        = 1u << 1,
    NM_IB_SEG_HAS_POST_BARRIER       = 1u << 2,
    NM_IB_SEG_CONTAINS_COMPUTE       = 1u << 3,
    NM_IB_SEG_CONTAINS_BLIT          = 1u << 4,
    NM_IB_SEG_CONTAINS_RENDER_PASS   = 1u << 5,
};

typedef enum NmEmitStatus {
    NM_EMIT_OK                                = 0,
    NM_EMIT_ERR_INVALID_ARGUMENT              = -1,
    NM_EMIT_ERR_INVALID_MAGIC                 = -2,
    NM_EMIT_ERR_UNSUPPORTED_ABI_VERSION       = -3,
    NM_EMIT_ERR_BOUNDS_OVERFLOW               = -4,
    NM_EMIT_ERR_CHECKSUM_MISMATCH             = -5,
    NM_EMIT_ERR_ADDRESS_SPACE_GEN_MISMATCH    = -6,
    NM_EMIT_ERR_UNSPLITTABLE_PASS             = -7,
    NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED        = -8,
    NM_EMIT_ERR_INVALID_COMMAND_OPCODE        = -9,
    NM_EMIT_ERR_INVALID_ALIGNMENT             = -10,
    NM_EMIT_ERR_OUT_OF_CAPACITY               = -11,
    NM_EMIT_ERR_UNSUPPORTED_FEATURE           = -12,
} NmEmitStatus;

typedef struct NmCommandBatchHeader {
    uint32_t magic;
    uint16_t abi_major;
    uint16_t abi_minor;
    uint32_t total_bytes;
    uint32_t header_bytes;
    uint64_t feature_bits;
    uint32_t backend_kind;
    uint32_t flags;
    uint64_t address_space_generation;
    uint64_t batch_id;
    uint32_t command_count;
    uint32_t resource_count;
    uint32_t reloc_count;
    uint32_t fence_count;
    uint32_t commands_offset;
    uint32_t commands_bytes;
    uint32_t resources_offset;
    uint32_t resources_bytes;
    uint32_t relocs_offset;
    uint32_t relocs_bytes;
    uint32_t fences_offset;
    uint32_t fences_bytes;
    uint32_t payload_offset;
    uint32_t payload_bytes;
    uint32_t checksum;
    uint32_t reserved;
} NmCommandBatchHeader;

typedef struct NmCommandRecord {
    uint16_t opcode;
    uint16_t flags;
    uint32_t pass_id;
    uint32_t resource_start;
    uint32_t resource_count;
    uint32_t payload_offset;
    uint32_t payload_bytes;
    uint64_t inline_args[5];
} NmCommandRecord;

typedef struct NmRelocEntry {
    uint32_t command_index;
    uint32_t resource_index;
    uint64_t offset_in_resource;
    uint64_t expected_va;
    uint32_t access_flags;
    uint32_t reserved;
} NmRelocEntry;

typedef struct NmIbSegmentDesc {
    uint32_t ib_index;
    uint32_t word_offset;
    uint32_t word_count;
    uint32_t bo_ref_start;
    uint32_t bo_ref_count;
    uint32_t reloc_start;
    uint32_t reloc_count;
    uint32_t flags;
} NmIbSegmentDesc;

NM_STATIC_ASSERT(sizeof(NmCommandBatchHeader) == 112, "NmCommandBatchHeader must be 112 bytes");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, magic) == 0, "hdr.magic");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, abi_major) == 4, "hdr.abi_major");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, abi_minor) == 6, "hdr.abi_minor");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, total_bytes) == 8, "hdr.total_bytes");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, header_bytes) == 12, "hdr.header_bytes");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, feature_bits) == 16, "hdr.feature_bits");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, backend_kind) == 24, "hdr.backend_kind");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, flags) == 28, "hdr.flags");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, address_space_generation) == 32, "hdr.as_gen");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, batch_id) == 40, "hdr.batch_id");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, command_count) == 48, "hdr.command_count");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, resource_count) == 52, "hdr.resource_count");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, reloc_count) == 56, "hdr.reloc_count");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, fence_count) == 60, "hdr.fence_count");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, commands_offset) == 64, "hdr.commands_offset");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, commands_bytes) == 68, "hdr.commands_bytes");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, resources_offset) == 72, "hdr.resources_offset");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, resources_bytes) == 76, "hdr.resources_bytes");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, relocs_offset) == 80, "hdr.relocs_offset");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, relocs_bytes) == 84, "hdr.relocs_bytes");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, fences_offset) == 88, "hdr.fences_offset");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, fences_bytes) == 92, "hdr.fences_bytes");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, payload_offset) == 96, "hdr.payload_offset");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, payload_bytes) == 100, "hdr.payload_bytes");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, checksum) == 104, "hdr.checksum");
NM_STATIC_ASSERT(offsetof(NmCommandBatchHeader, reserved) == 108, "hdr.reserved");

NM_STATIC_ASSERT(sizeof(NmCommandRecord) == 64, "NmCommandRecord must be 64 bytes");
NM_STATIC_ASSERT(offsetof(NmCommandRecord, opcode) == 0, "cmd.opcode");
NM_STATIC_ASSERT(offsetof(NmCommandRecord, flags) == 2, "cmd.flags");
NM_STATIC_ASSERT(offsetof(NmCommandRecord, pass_id) == 4, "cmd.pass_id");
NM_STATIC_ASSERT(offsetof(NmCommandRecord, resource_start) == 8, "cmd.resource_start");
NM_STATIC_ASSERT(offsetof(NmCommandRecord, resource_count) == 12, "cmd.resource_count");
NM_STATIC_ASSERT(offsetof(NmCommandRecord, payload_offset) == 16, "cmd.payload_offset");
NM_STATIC_ASSERT(offsetof(NmCommandRecord, payload_bytes) == 20, "cmd.payload_bytes");
NM_STATIC_ASSERT(offsetof(NmCommandRecord, inline_args) == 24, "cmd.inline_args");

NM_STATIC_ASSERT(sizeof(NmRelocEntry) == 32, "NmRelocEntry must be 32 bytes");
NM_STATIC_ASSERT(offsetof(NmRelocEntry, command_index) == 0, "reloc.command_index");
NM_STATIC_ASSERT(offsetof(NmRelocEntry, resource_index) == 4, "reloc.resource_index");
NM_STATIC_ASSERT(offsetof(NmRelocEntry, offset_in_resource) == 8, "reloc.offset_in_resource");
NM_STATIC_ASSERT(offsetof(NmRelocEntry, expected_va) == 16, "reloc.expected_va");
NM_STATIC_ASSERT(offsetof(NmRelocEntry, access_flags) == 24, "reloc.access_flags");
NM_STATIC_ASSERT(offsetof(NmRelocEntry, reserved) == 28, "reloc.reserved");

NM_STATIC_ASSERT(sizeof(NmIbSegmentDesc) == 32, "NmIbSegmentDesc must be 32 bytes");
NM_STATIC_ASSERT(offsetof(NmIbSegmentDesc, ib_index) == 0, "seg.ib_index");
NM_STATIC_ASSERT(offsetof(NmIbSegmentDesc, word_offset) == 4, "seg.word_offset");
NM_STATIC_ASSERT(offsetof(NmIbSegmentDesc, word_count) == 8, "seg.word_count");
NM_STATIC_ASSERT(offsetof(NmIbSegmentDesc, bo_ref_start) == 12, "seg.bo_ref_start");
NM_STATIC_ASSERT(offsetof(NmIbSegmentDesc, bo_ref_count) == 16, "seg.bo_ref_count");
NM_STATIC_ASSERT(offsetof(NmIbSegmentDesc, reloc_start) == 20, "seg.reloc_start");
NM_STATIC_ASSERT(offsetof(NmIbSegmentDesc, reloc_count) == 24, "seg.reloc_count");
NM_STATIC_ASSERT(offsetof(NmIbSegmentDesc, flags) == 28, "seg.flags");

/* IEEE 802.3 CRC32 (reflected polynomial 0xEDB88320). */
static inline uint32_t nm_crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(c & 1u);
            c = (c >> 1) ^ (UINT32_C(0xEDB88320) & mask);
        }
    }
    return ~c;
}

static inline uint32_t nm_command_batch_compute_checksum(const uint8_t *batch_bytes, size_t len) {
    if (!batch_bytes || len < sizeof(NmCommandBatchHeader)) {
        return 0;
    }
    const size_t csum_off = offsetof(NmCommandBatchHeader, checksum);
    const uint8_t zeros[4] = {0, 0, 0, 0};
    uint32_t crc = 0;
    crc = nm_crc32_update(crc, batch_bytes, csum_off);
    crc = nm_crc32_update(crc, zeros, sizeof(zeros));
    crc = nm_crc32_update(crc, batch_bytes + csum_off + 4, len - (csum_off + 4));
    return crc;
}

static inline int nm_range_valid(uint32_t offset, uint32_t bytes, uint32_t header_bytes,
                                 uint32_t total_bytes, uint32_t align) {
    if (bytes == 0) {
        return (offset <= total_bytes) ? 1 : 0;
    }
    if (offset < header_bytes) {
        return 0;
    }
    if (align > 1 && (offset % align) != 0) {
        return 0;
    }
    uint64_t end = (uint64_t)offset + (uint64_t)bytes;
    return (end <= (uint64_t)total_bytes) ? 1 : 0;
}

/* Overflow-safe validation of an immutable CommandBatch byte slice. */
static inline NmEmitStatus nm_command_batch_validate(const uint8_t *batch_bytes, size_t len,
                                                     uint64_t expected_as_generation) {
    if (!batch_bytes || len < sizeof(NmCommandBatchHeader)) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    NmCommandBatchHeader hdr;
    memcpy(&hdr, batch_bytes, sizeof(hdr));

    if (hdr.magic != NM_COMMAND_BATCH_MAGIC) {
        return NM_EMIT_ERR_INVALID_MAGIC;
    }
    if (hdr.abi_major != NM_COMMAND_BATCH_ABI_MAJOR) {
        return NM_EMIT_ERR_UNSUPPORTED_ABI_VERSION;
    }
    if (hdr.header_bytes != sizeof(NmCommandBatchHeader) ||
        hdr.total_bytes < hdr.header_bytes ||
        hdr.total_bytes > NM_COMMAND_BATCH_MAX_BYTES ||
        (size_t)hdr.total_bytes != len) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    if (hdr.reserved != 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (hdr.backend_kind != NM_BACKEND_LINUX_MSM && hdr.backend_kind != NM_BACKEND_XNU_ADRENO) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (expected_as_generation != 0 && hdr.address_space_generation != expected_as_generation) {
        return NM_EMIT_ERR_ADDRESS_SPACE_GEN_MISMATCH;
    }
    if (hdr.command_count > NM_COMMAND_BATCH_MAX_COMMANDS ||
        hdr.resource_count > NM_COMMAND_BATCH_MAX_RESOURCES ||
        hdr.reloc_count > NM_COMMAND_BATCH_MAX_RELOCS ||
        hdr.fence_count > NM_COMMAND_BATCH_MAX_FENCES) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    if ((uint64_t)hdr.command_count * sizeof(NmCommandRecord) != (uint64_t)hdr.commands_bytes ||
        (uint64_t)hdr.resource_count * sizeof(NmResourceDescriptor) != (uint64_t)hdr.resources_bytes ||
        (uint64_t)hdr.reloc_count * sizeof(NmRelocEntry) != (uint64_t)hdr.relocs_bytes ||
        (uint64_t)hdr.fence_count * sizeof(NmFenceDependency) != (uint64_t)hdr.fences_bytes) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    if (!nm_range_valid(hdr.commands_offset, hdr.commands_bytes, hdr.header_bytes, hdr.total_bytes, 8) ||
        !nm_range_valid(hdr.resources_offset, hdr.resources_bytes, hdr.header_bytes, hdr.total_bytes, 8) ||
        !nm_range_valid(hdr.relocs_offset, hdr.relocs_bytes, hdr.header_bytes, hdr.total_bytes, 8) ||
        !nm_range_valid(hdr.fences_offset, hdr.fences_bytes, hdr.header_bytes, hdr.total_bytes, 8) ||
        !nm_range_valid(hdr.payload_offset, hdr.payload_bytes, hdr.header_bytes, hdr.total_bytes, 4)) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    /* Reject overlapping non-empty table ranges. */
    const uint64_t spans[5][2] = {
        { (uint64_t)hdr.commands_offset,  (uint64_t)hdr.commands_offset  + (uint64_t)hdr.commands_bytes },
        { (uint64_t)hdr.resources_offset, (uint64_t)hdr.resources_offset + (uint64_t)hdr.resources_bytes },
        { (uint64_t)hdr.relocs_offset,    (uint64_t)hdr.relocs_offset    + (uint64_t)hdr.relocs_bytes },
        { (uint64_t)hdr.fences_offset,    (uint64_t)hdr.fences_offset    + (uint64_t)hdr.fences_bytes },
        { (uint64_t)hdr.payload_offset,   (uint64_t)hdr.payload_offset   + (uint64_t)hdr.payload_bytes },
    };
    for (int i = 0; i < 5; ++i) {
        if (spans[i][0] == spans[i][1]) continue;
        for (int j = i + 1; j < 5; ++j) {
            if (spans[j][0] == spans[j][1]) continue;
            if (spans[i][0] < spans[j][1] && spans[j][0] < spans[i][1]) {
                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            }
        }
    }

    uint32_t expected_crc = nm_command_batch_compute_checksum(batch_bytes, len);
    if (expected_crc != hdr.checksum) {
        return NM_EMIT_ERR_CHECKSUM_MISMATCH;
    }

    /* Validate every resource's address_space_generation and VA bounds. */
    for (uint32_t i = 0; i < hdr.resource_count; ++i) {
        NmResourceDescriptor desc;
        memcpy(&desc, batch_bytes + hdr.resources_offset + (size_t)i * sizeof(desc), sizeof(desc));
        if (desc.token.id == 0) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (desc.gpu_addr.va > UINT64_MAX - desc.gpu_addr.size_bytes) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        if (desc.gpu_addr.address_space_generation != hdr.address_space_generation) {
            return NM_EMIT_ERR_ADDRESS_SPACE_GEN_MISMATCH;
        }
    }

    /* Validate command resource slices and payload ranges. */
    for (uint32_t i = 0; i < hdr.command_count; ++i) {
        NmCommandRecord cmd;
        memcpy(&cmd, batch_bytes + hdr.commands_offset + (size_t)i * sizeof(cmd), sizeof(cmd));
        uint64_t res_end = (uint64_t)cmd.resource_start + (uint64_t)cmd.resource_count;
        if (res_end > (uint64_t)hdr.resource_count) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        uint64_t pay_end = (uint64_t)cmd.payload_offset + (uint64_t)cmd.payload_bytes;
        if (pay_end > (uint64_t)hdr.payload_bytes) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
    }

    /* Validate reloc indices, overflow-safe VA arithmetic, and offsets. */
    for (uint32_t i = 0; i < hdr.reloc_count; ++i) {
        NmRelocEntry reloc;
        memcpy(&reloc, batch_bytes + hdr.relocs_offset + (size_t)i * sizeof(reloc), sizeof(reloc));
        if (reloc.command_index >= hdr.command_count || reloc.resource_index >= hdr.resource_count) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        NmResourceDescriptor desc;
        memcpy(&desc, batch_bytes + hdr.resources_offset + (size_t)reloc.resource_index * sizeof(desc), sizeof(desc));
        if (reloc.offset_in_resource > desc.gpu_addr.size_bytes) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        if (reloc.offset_in_resource > UINT64_MAX - desc.gpu_addr.va) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        if (desc.gpu_addr.va + reloc.offset_in_resource != reloc.expected_va) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }

    /* Validate fence entries belong to the batch backend domain and valid op_kind. */
    for (uint32_t i = 0; i < hdr.fence_count; ++i) {
        NmFenceDependency fence;
        memcpy(&fence, batch_bytes + hdr.fences_offset + (size_t)i * sizeof(fence), sizeof(fence));
        if (fence.token.backend_kind != hdr.backend_kind) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (fence.op_kind < NM_FENCE_OP_WAIT || fence.op_kind > NM_FENCE_OP_EVENT_WAIT) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }

    return NM_EMIT_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_COMMAND_BATCH_H */
