// SPDX-License-Identifier: MIT
// NM0: the A8XX instantiation of the templated pm4-a740 emitter (see pm4_a740/pm4_chip.hpp).
// Included first by cpp/pm4-a8xx/src/*_a8xx.cpp, which then include the pm4-a740 emitter TUs:
//   - NM_PM4_CHIP = A8XX: every Mesa pack builder resolves to its A8XX offset / layout;
//   - namespace nm::pm4 -> nm::pm4_a8xx and the C ABI nm_pm4_a740_* / nm_a740_* -> nm_pm4_a8xx_* / nm_a8xx_*,
//     so both instantiations link into one library (the bundle) next to each other.
// Only the emitter TUs are instantiated; ubwc_a740.cpp and descriptors_a740.cpp stay single (chip-neutral C).
#pragma once

#define NM_PM4_CHIP A8XX
#define NM_PM4_GEN8 1
#define pm4 pm4_a8xx

#define nm_pm4_a740_compile_pso_draw_state   nm_pm4_a8xx_compile_pso_draw_state
#define nm_pm4_a740_emit_batch               nm_pm4_a8xx_emit_batch
#define nm_pm4_a740_emit_batch_inprocess     nm_pm4_a8xx_emit_batch_inprocess
#define nm_pm4_a740_emit_batch_inprocess_borrowed nm_pm4_a8xx_emit_batch_inprocess_borrowed
#define nm_pm4_a740_emit_batch_with_oq       nm_pm4_a8xx_emit_batch_with_oq
#define nm_pm4_a740_emit_batch_inprocess_with_oq nm_pm4_a8xx_emit_batch_inprocess_with_oq
#define nm_pm4_a740_emit_batch_inprocess_borrowed_with_oq nm_pm4_a8xx_emit_batch_inprocess_borrowed_with_oq
#define nm_pm4_a740_release_borrowed         nm_pm4_a8xx_release_borrowed
#define nm_pm4_a740_take_last_failure        nm_pm4_a8xx_take_last_failure
#define nm_pm4_a740_last_error_detail        nm_pm4_a8xx_last_error_detail
#define nm_pm4_a740_get_fb_guard_stats       nm_pm4_a8xx_get_fb_guard_stats
#define nm_pm4_a740_get_pass_emit_stats      nm_pm4_a8xx_get_pass_emit_stats
#define nm_pm4_a740_get_msaa_gmem_emitted    nm_pm4_a8xx_get_msaa_gmem_emitted
#define nm_pm4_a740_reset_pass_emit_stats    nm_pm4_a8xx_reset_pass_emit_stats
#define nm_pm4_a740_result_free              nm_pm4_a8xx_result_free
#define nm_pm4_a740_write_rd                 nm_pm4_a8xx_write_rd
#define nm_a740_gmem_blit_can_resolve        nm_a8xx_gmem_blit_can_resolve
#define nm_a740_gmem_color_store_uses_cp_blit nm_a8xx_gmem_color_store_uses_cp_blit
#define nm_a740_plan_gmem_tiles              nm_a8xx_plan_gmem_tiles
#define nm_a740_plan_gmem_tiles_ex           nm_a8xx_plan_gmem_tiles_ex
#define nm_a740_plan_gmem_tiles_mrt          nm_a8xx_plan_gmem_tiles_mrt
#define nm_a740_plan_gmem_tiles_mrt_for_chip nm_a8xx_plan_gmem_tiles_mrt_for_chip
#define nm_a740_plan_gmem_tiles_mrt_for_chip_ex nm_a8xx_plan_gmem_tiles_mrt_for_chip_ex
