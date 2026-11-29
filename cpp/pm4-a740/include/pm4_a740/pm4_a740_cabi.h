/* SPDX-License-Identifier: MIT */
/* Coarse-grained C ABI boundary between Rust metal-plan and C++ A740 PM4 emitter. */
#ifndef NATIVE_METAL_PM4_A740_CABI_H
#define NATIVE_METAL_PM4_A740_CABI_H

#include <stddef.h>
#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "native_metal/resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opt-in flag enabling GMEM multi-tile draw-body outlining into IB2 (`CP_INDIRECT_BUFFER` 0x3f). */
#define NM_PM4_EMIT_FLAG_GMEM_IB2 (1u << 0)

typedef struct NmPm4EmitConfig {
    uint32_t max_dwords_per_ib;
    uint32_t max_bo_refs_per_ib;
    uint32_t max_relocs_per_ib;
    uint32_t max_segments;
    uint32_t chip_id; /* 0 defaults to NM_ADRENO740_CHIP_ID; pass NM_ADRENO750_CHIP_ID for A750 */
    uint32_t flags;   /* bitmask of NM_PM4_EMIT_FLAG_* */
} NmPm4EmitConfig;

/* Intra-BO IB2 relocation entry emitted when NM_PM4_EMIT_FLAG_GMEM_IB2 outlines a multi-tile
 * GMEM draw body. `ib1_word_offset` points to payload[0] (`IB_BASE_LO`) of a 4-dword
 * `CP_INDIRECT_BUFFER` (0x3f) packet inside `segments[segment_index]`. */
typedef struct NmPm4Ib2Patch {
    uint32_t segment_index;
    uint32_t ib1_word_offset;
    uint32_t ib2_word_offset;
    uint32_t ib2_word_count;
} NmPm4Ib2Patch;

typedef struct NmPm4SegmentedResult {
    uint32_t *words;
    uint32_t word_count;
    NmIbSegmentDesc *segments;
    uint32_t segment_count;
    NmResourceToken *bo_refs;
    uint32_t bo_ref_count;
    NmRelocEntry *relocs;
    uint32_t reloc_count;
    NmFenceDependency *fences;
    uint32_t fence_count;
    uint32_t *ib2_words;
    uint32_t ib2_word_count;
    NmPm4Ib2Patch *ib2_patches;
    uint32_t ib2_patch_count;
} NmPm4SegmentedResult;

/* Consume an immutable validated CommandBatch and produce a SegmentedBatch of A740 PM4 IBs. */
NmEmitStatus nm_pm4_a740_emit_batch(const uint8_t *batch_bytes, size_t batch_len,
                                    uint64_t expected_as_generation,
                                    const NmPm4EmitConfig *config,
                                    NmPm4SegmentedResult *out_result);

/* Trusted in-process entry point strictly for batches freshly serialized in the same synchronous
 * commit call (`nm_v2_batch_commit`): runs all structural, ABI, bounds, overlap, generation,
 * resource, command, reloc, and fence validations while skipping redundant CRC32 re-hashing. */
NmEmitStatus nm_pm4_a740_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result);

/* Free buffers owned by NmPm4SegmentedResult. Safe to call on zeroed structs. */
void nm_pm4_a740_result_free(NmPm4SegmentedResult *result);

/* Export a SegmentedResult to a Mesa .rd file on disk for offline cffdump verification. */
NmEmitStatus nm_pm4_a740_write_rd(const NmPm4SegmentedResult *result, uint64_t base_ib_va,
                                  const char *out_path);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_PM4_A740_CABI_H */
