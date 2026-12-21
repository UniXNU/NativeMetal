/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Pure C11/C++20 C ABI for the independent Adreno 830 (Gen8 / 0x44050001)
 * Compute + 2D Blit + Sysmem 3D PM4 emitter (Phases 2-3). */
#ifndef NATIVE_METAL_PM4_A830_CABI_H
#define NATIVE_METAL_PM4_A830_CABI_H

#include <stddef.h>
#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/pm4_a740_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Consume a validated CommandBatch and emit Adreno 830 (Gen8) Compute + 2D Blit + Sysmem 3D PM4 IBs.
 * Contract 7: rejects GMEM, UBWC 5.0, and scanout present opcodes until Phases 4-5.
 * Free result with nm_pm4_a740_result_free(). */
NmEmitStatus nm_pm4_a830_emit_batch(const uint8_t *batch_bytes, size_t batch_len,
                                    uint64_t expected_as_generation,
                                    const NmPm4EmitConfig *config,
                                    NmPm4SegmentedResult *out_result);

/* Trusted in-process variant skipping CRC32 re-verification while enforcing all structural,
 * ABI, bounds, alignment, generation, QCTDD10982019 pvtmem, and Contract 7 checks. */
NmEmitStatus nm_pm4_a830_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result);

/* Occlusion-query-enabled A830 emit entrypoints supplying per-pass ZPASS_DONE scratch BO. */
NmEmitStatus nm_pm4_a830_emit_batch_with_oq(const uint8_t *batch_bytes, size_t batch_len,
                                            uint64_t expected_as_generation,
                                            const NmPm4EmitConfig *config,
                                            const NmPm4OqConfig *oq_config,
                                            NmPm4SegmentedResult *out_result);

NmEmitStatus nm_pm4_a830_emit_batch_inprocess_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result);

/* Pre-compile the immutable Adreno 830 graphics pipeline state into an IB2 dword buffer for
 * CP_SET_DRAW_STATE group 0 binding at draw time (matching nm_pm4_a740_compile_pso_draw_state). */
NmEmitStatus nm_pm4_a830_compile_pso_draw_state(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);

/* Pre-compile the immutable VS-only Adreno 830 graphics pipeline state for HW-VSC BINNING_PASS
 * (CP_SET_DRAW_STATE group 0, paired inline with emit_render_pipeline_state_binning_dynamic). */
NmEmitStatus nm_pm4_a830_compile_pso_draw_state_binning(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);

/* Export a SegmentedResult to a Mesa .rd file tagged with RD_CHIP_ID = 0x44050001 (A830)
 * for offline Mesa cffdump verification in authentic Gen8/A8XX decode mode. */
NmEmitStatus nm_pm4_a830_write_rd(const NmPm4SegmentedResult *result, uint64_t base_ib_va,
                                  const char *out_path);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_PM4_A830_CABI_H */
