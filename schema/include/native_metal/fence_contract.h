/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Generated/frozen from schema/fence_contract.schema (ABI v1.0). */
#ifndef NATIVE_METAL_FENCE_CONTRACT_H
#define NATIVE_METAL_FENCE_CONTRACT_H

#include <stddef.h>
#include <stdint.h>

#include "resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

enum NmFenceOpKind {
    NM_FENCE_OP_INVALID        = 0,
    NM_FENCE_OP_WAIT           = 1,
    NM_FENCE_OP_SIGNAL         = 2,
    NM_FENCE_OP_MEMORY_BARRIER = 3,
    NM_FENCE_OP_EVENT_SIGNAL   = 4,
    NM_FENCE_OP_EVENT_WAIT     = 5,
};

enum NmStageMask {
    NM_STAGE_TOP_OF_PIPE   = 1u << 0,
    NM_STAGE_VERTEX        = 1u << 1,
    NM_STAGE_FRAGMENT      = 1u << 2,
    NM_STAGE_COMPUTE       = 1u << 3,
    NM_STAGE_BLIT          = 1u << 4,
    NM_STAGE_COLOR_OUTPUT  = 1u << 5,
    NM_STAGE_DEPTH_STENCIL = 1u << 6,
    NM_STAGE_HOST          = 1u << 7,
    NM_STAGE_ALL_COMMANDS  = 0xFFu,
};

typedef struct NmFenceToken {
    uint32_t backend_kind;
    uint32_t ctx_id;
    uint64_t generation;
    uint64_t value;
} NmFenceToken;

typedef struct NmFenceDependency {
    NmFenceToken token;
    uint32_t op_kind;
    uint32_t stage_mask;
} NmFenceDependency;

typedef struct NmRetireRecord {
    NmFenceToken fence;
    NmResourceToken resource_token;
} NmRetireRecord;

NM_STATIC_ASSERT(sizeof(NmFenceToken) == 24, "NmFenceToken must be 24 bytes");
NM_STATIC_ASSERT(offsetof(NmFenceToken, backend_kind) == 0, "NmFenceToken.backend_kind");
NM_STATIC_ASSERT(offsetof(NmFenceToken, ctx_id) == 4, "NmFenceToken.ctx_id");
NM_STATIC_ASSERT(offsetof(NmFenceToken, generation) == 8, "NmFenceToken.generation");
NM_STATIC_ASSERT(offsetof(NmFenceToken, value) == 16, "NmFenceToken.value");

NM_STATIC_ASSERT(sizeof(NmFenceDependency) == 32, "NmFenceDependency must be 32 bytes");
NM_STATIC_ASSERT(offsetof(NmFenceDependency, token) == 0, "NmFenceDependency.token");
NM_STATIC_ASSERT(offsetof(NmFenceDependency, op_kind) == 24, "NmFenceDependency.op_kind");
NM_STATIC_ASSERT(offsetof(NmFenceDependency, stage_mask) == 28, "NmFenceDependency.stage_mask");

NM_STATIC_ASSERT(sizeof(NmRetireRecord) == 40, "NmRetireRecord must be 40 bytes");
NM_STATIC_ASSERT(offsetof(NmRetireRecord, fence) == 0, "NmRetireRecord.fence");
NM_STATIC_ASSERT(offsetof(NmRetireRecord, resource_token) == 24, "NmRetireRecord.resource_token");

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_FENCE_CONTRACT_H */
