/* SPDX-License-Identifier: MIT */
/* NM0: C ABI of the A8XX instantiation of the templated PM4 emitter (Adreno 830 / 840).
 * Same contract and structs as pm4_a740_cabi.h; NmPm4EmitConfig.chip_id selects A830 vs A840
 * (0 defaults to NM_ADRENO840_CHIP_ID). Live submission only where the chip profile says
 * pm4_backend_ready (A840 after its first device run, M4-lite; A830 stays refused by the ffi route);
 * tests/a8xx_live_route_test.cpp checks the live call (borrowed in-process emit, live config) on the host. */
#ifndef NATIVE_METAL_PM4_A8XX_CABI_H
#define NATIVE_METAL_PM4_A8XX_CABI_H

#include "pm4_a740/pm4_a740_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

NmEmitStatus nm_pm4_a8xx_emit_batch(const uint8_t *batch_bytes, size_t batch_len,
                                    uint64_t expected_as_generation,
                                    const NmPm4EmitConfig *config,
                                    NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a8xx_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a8xx_emit_batch_inprocess_borrowed(const uint8_t *batch_bytes, size_t batch_len,
                                                       uint64_t expected_as_generation,
                                                       const NmPm4EmitConfig *config,
                                                       NmPm4SegmentedResult *out_result);
/* Occlusion queries (upstream #68 contract, NmPm4OqConfig scratch slots) on the A8XX instance. */
NmEmitStatus nm_pm4_a8xx_emit_batch_with_oq(const uint8_t *batch_bytes, size_t batch_len,
                                            uint64_t expected_as_generation,
                                            const NmPm4EmitConfig *config,
                                            const NmPm4OqConfig *oq_config,
                                            NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a8xx_emit_batch_inprocess_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a8xx_emit_batch_inprocess_borrowed_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result);
void nm_pm4_a8xx_release_borrowed(void);
void nm_pm4_a8xx_result_free(NmPm4SegmentedResult *result);
int nm_pm4_a8xx_take_last_failure(char *site_out, size_t site_cap, uint32_t *cmd_index_out,
                                  uint32_t *opcode_out);
const char *nm_pm4_a8xx_last_error_detail(void);
/* The .rd carries RD_CHIP_ID = the chip of the last emit_batch call in this process (A840 by default). */
NmEmitStatus nm_pm4_a8xx_write_rd(const NmPm4SegmentedResult *result, uint64_t base_ib_va,
                                  const char *out_path);
NmEmitStatus nm_pm4_a8xx_compile_pso_draw_state(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);
void nm_pm4_a8xx_get_fb_guard_stats(NmPm4FbGuardStats *out_stats);
void nm_pm4_a8xx_get_pass_emit_stats(NmPm4PassEmitStats *out_stats);
uint64_t nm_pm4_a8xx_get_msaa_gmem_emitted(void);
/* Passes the Adreno 840 small-pass rule sent to sysmem (they are also counted in sysmem_emitted). */
uint64_t nm_pm4_a8xx_get_a840_small_sysmem(void);
/* Barriers emitted by the Adreno 840 FastSync path (0 with NATIVE_METAL_DISABLE_FAST_SYNC=1 or nm-fast-sync=0). */
uint64_t nm_pm4_a8xx_get_a840_fast_sync_barriers(void);
/* iceland I76S (0046): 1 while Adreno 840 barriers take the FastSync path (built in; off with
 * NATIVE_METAL_DISABLE_FAST_SYNC=1 for one process or the boot word nm-fast-sync=0 for every process). */
int nm_pm4_a8xx_a840_fast_sync_enabled(void);
/* Passes the Adreno 840 compositor rule sent to sysmem (also counted in sysmem_emitted; 0 with
 * NATIVE_METAL_DISABLE_A840_COMPOSITOR_SYSMEM=1). */
uint64_t nm_pm4_a8xx_get_a840_compositor_sysmem(void);
/* Render passes begun on the Adreno 840 with a UBWC colour or depth target (0 with NATIVE_METAL_DISABLE_UBWC=1). */
uint64_t nm_pm4_a8xx_get_a840_ubwc_passes(void);
/* Sysmem passes begun on the Adreno 840 with hardware LRZ on (0 with NATIVE_METAL_DISABLE_LRZ=1). */
uint64_t nm_pm4_a8xx_get_a840_lrz_passes(void);
/* iceland FBF (0038): the Adreno 840 framebuffer-fetch drain. mode: 0 off (NATIVE_METAL_FB_FETCH_DRAIN=0 or the
 * boot word nm-fbfetch-drain=0), 1 before each sysmem draw whose pipeline reads its attachments (default), 2 before
 * every draw of a sysmem pass with such a pipeline. spm_overlap: NATIVE_METAL_FB_FETCH_SPM=1 (FLUSH_PER_OVERLAP).
 * drained_draws: draws emitted behind the drain; fetch_draws: sysmem draws whose pipeline reads its attachments
 * (counted in every mode); passes: sysmem passes with such a pipeline or the raster-order feedback flag.
 * Reset by nm_pm4_a8xx_reset_pass_emit_stats. */
typedef struct NmPm4A840FbFetchDrainStats {
    uint32_t mode;
    uint32_t spm_overlap;
    uint64_t drained_draws;
    uint64_t fetch_draws;
    uint64_t passes;
} NmPm4A840FbFetchDrainStats;
void nm_pm4_a8xx_get_a840_fb_fetch_drain(NmPm4A840FbFetchDrainStats *out_stats);
/* iceland NMPERF (0041): the Adreno 840 sysmem-first rule. mode: 0 off (NATIVE_METAL_A840_SYSMEM_FIRST=0 or the boot
 * word nm-sysmem-first=0), 1 unscissored passes (default), 2 scissored passes too (NATIVE_METAL_A840_SYSMEM_FIRST=2).
 * passes: passes the rule sent to sysmem (also counted in sysmem_emitted; not those the compositor or small-pass rule
 * took first); scissor_gmem: scissored passes the rule would take in mode 2 that kept GMEM (mode 1 only).
 * Reset by nm_pm4_a8xx_reset_pass_emit_stats. */
typedef struct NmPm4A840SysmemFirstStats {
    uint32_t mode;
    uint32_t reserved;
    uint64_t passes;
    uint64_t scissor_gmem;
} NmPm4A840SysmemFirstStats;
void nm_pm4_a8xx_get_a840_sysmem_first(NmPm4A840SysmemFirstStats *out_stats);
void nm_pm4_a8xx_reset_pass_emit_stats(void);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_PM4_A8XX_CABI_H */
