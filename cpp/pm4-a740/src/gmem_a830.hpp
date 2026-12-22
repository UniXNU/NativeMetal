// SPDX-License-Identifier: BSD-2-Clause-Patent
// Internal Adreno 830 (Gen8 / 0x44050001) 12 MiB GMEM Binning, HW VSC & 3-Slice LRZ PM4 Emitter
// (Phase 4A). Cross-checked against Mesa 6faf5977d56f (tu_cmd_buffer.cc, tu_clear_blit.cc,
// tu_lrz.cc, fd6_gmem_cache.h, freedreno_lrz_layout.h, a6xx.xml).
// Strictly isolated from A740/A750 gmem_a740.cpp and CP_PROTECT-clean against Sm8750Gpu.
#pragma once

#include "gen8_ib_writer.hpp"
#include "pm4_a740/gmem_a830.h"

#include <cstdint>

namespace nm::pm4::a830 {

// Exact A830 12 MiB GMEM CCU & VPC carveouts (Mesa 6faf5977 fd6_gmem_cache.h):
//   0x9CC000..0xB4C000 : Depth CCU  (6 * 256 KiB, FULL)
//   0xB4C000..0xB64000 : Color CCU  (6 *  16 KiB, EIGHTH)
//   0xB64000..0xB88000 : VPC Pos    (6 *  24 KiB)
//   0xB88000..0xBD0000 : VPC Attr   (6 *  48 KiB)
//   0xBD0000..0xC00000 : VPC BV Pos (6 *  32 KiB)
inline constexpr uint32_t kGmemRbCcuCacheCntl = 0x09CCCB4Cu;

struct A830LrzState {
    bool active = false;
    bool valid = false;
    bool dirty = false;
    bool zmode_dirty = false;
    bool is_gmem_binning = false;
    bool disable_write_for_rp = false;
    bool color_written_with_z_test = false;
    uint8_t prev_dir = 0u; // 0=UNKNOWN, 1=LESS, 2=GREATER
    bool pipe_force_late_z = false;
    bool pipe_fs_kill_fragments = false;
    bool pipe_alpha_to_coverage = false;
    bool pipe_blend_reads_or_partial = false;
    bool pipe_all_color_writes_skipped = false;
    bool last_regs_valid = false;
    uint32_t last_cntl_val = 0u;
    uint32_t last_cntl2_val = 0u;
    uint32_t last_rb_val = 0u;
    uint32_t last_zmode = 0u;
};

struct A830GmemTileCondSkip {
    uint32_t pipe = 0u;
    uint32_t slot = 0u;
    uint32_t cond_dwords_idx = UINT32_MAX;
    uint32_t cond_start_wc = 0u;
};

struct A830GmemClipRect {
    uint32_t x0 = 0u;
    uint32_t y0 = 0u;
    uint32_t x1 = 0u;
    uint32_t y1 = 0u;
};

inline bool a830_gmem_tile_hits_clip(const NmA740GmemTilePlan &plan,
                                     const A830GmemClipRect &clip,
                                     uint32_t tx,
                                     uint32_t ty) {
    const uint32_t tx0 = tx * plan.bin_w;
    const uint32_t ty0 = ty * plan.bin_h;
    return tx0 < clip.x1 && (tx0 + plan.bin_w) > clip.x0 &&
           ty0 < clip.y1 && (ty0 + plan.bin_h) > clip.y0;
}

// Emit Mesa tu6_emit_bin_size<A8XX>: GRAS_SC_BIN_CNTL + RB_CNTL + 13-reg CRB
// (TPL1/TPL1_A2D/SP_BIN_SIZE + RB_MRT_GMEM_DIMENSION[0..7] + RB_DEPTH/STENCIL_GMEM_DIMENSION)
// + RB_RESOLVE_CNTL_3.
NmEmitStatus emit_a830_bin_size(Gen8IbWriter &writer,
                                uint32_t bin_w,
                                uint32_t bin_h,
                                enum a6xx_render_mode render_mode,
                                bool force_lrz_write_dis,
                                enum a6xx_lrz_feedback_mask lrz_feedback_mask,
                                bool force_lrz_dis);

// Switch all 9 A8XX VPC/PC GMEM carveout registers between GMEM and Sysmem partitions.
NmEmitStatus emit_a830_vpc_gmem_buffers(Gen8IbWriter &writer, bool gmem);

// Emit A830 GMEM render pass preamble: CCU clean/invalidate + RB_CCU_CACHE_CNTL(0x09CCCB4C) +
// 9-reg GMEM VPC/PC carveouts + RB_BUFFER_CNTL(0) + RB_CLEAR_TARGET(GMEM) + MSAA/MRT/DS setup.
NmEmitStatus emit_a830_gmem_pass_preamble(Gen8IbWriter &writer,
                                          const NmRenderPassBeginPayload &rp,
                                          const NmA740GmemTilePlan &plan,
                                          bool raster_order_feedback = false,
                                          const NmRenderPassAttachmentDesc *sep_stencil = nullptr);

// A830 3-slice HW LRZ begin (programs GRAS_LRZ_BUFFER_SLICE_PITCH + A8XX layout + LRZ_CLEAR),
// per-draw dynamic LRZ update, and disable/flush helpers.
NmEmitStatus emit_a830_lrz_begin(Gen8IbWriter &writer,
                                 uint64_t lrz_scratch_va,
                                 uint32_t lrz_scratch_bytes,
                                 const NmRenderPassBeginPayload &rp,
                                 A830LrzState &lrz_out,
                                 bool is_reuse = false,
                                 uint32_t saved_clear_depth_bits = 0x3F800000u);

NmEmitStatus emit_a830_lrz_update_for_draw(Gen8IbWriter &writer,
                                           A830LrzState &lrz,
                                           const NmDepthStencilPayload &ds,
                                           bool ds_valid);

NmEmitStatus emit_a830_lrz_disable_buffer(Gen8IbWriter &writer);

// A830 HW VSC binning pass setup & teardown (BR-only non-concurrent binning with OC_MEM
// visibility snapshot matching Mesa tu_cmd_buffer.cc:2651-2860 & 3736-3787).
NmEmitStatus emit_a830_vsc_pseudo_regs(Gen8IbWriter &writer,
                                       uint64_t vsc_bo_va,
                                       const NmA740VscPlan &vsc);

NmEmitStatus emit_a830_binning_pass_begin(Gen8IbWriter &writer,
                                          const NmRenderPassBeginPayload &rp,
                                          const NmA740GmemTilePlan &plan,
                                          const NmA740VscPlan &vsc,
                                          uint64_t vsc_bo_va,
                                          bool lrz_active);

NmEmitStatus emit_a830_binning_pass_end(Gen8IbWriter &writer,
                                        uint64_t vsc_bo_va,
                                        const NmA740VscPlan &vsc,
                                        bool flush_lrz);

// Per-tile begin (RM6_BIN_RENDER_START | USES_GMEM, A8XX bin size + 13 GMEM dimensions,
// window offsets, 5-dword ABS_MASK CP_SET_BIN_DATA5_OFFSET when VSC active, BLIT_EVENT_LOAD
// & BLIT_EVENT_CLEAR) and end (RM6_BIN_END_OF_DRAWS, RM6_BIN_RESOLVE, BLIT_EVENT_STORE +
// A8XX TILE6_2 store_cp_blit using raw gmem_offset without gmem_base, RM6_BIN_RENDER_END).
NmEmitStatus emit_a830_gmem_tile_begin(Gen8IbWriter &writer,
                                       const NmRenderPassBeginPayload &rp,
                                       const NmA740GmemTilePlan &plan,
                                       uint32_t tx,
                                       uint32_t ty,
                                       uint32_t dynamic_reset_mask,
                                       const NmA740VscPlan *vsc = nullptr,
                                       bool lrz_active = false,
                                       bool disable_sample_counter = false,
                                       const NmRenderPassAttachmentDesc *sep_stencil = nullptr,
                                       bool emit_a2d_scissor = false,
                                       A830GmemTileCondSkip *partial_cond_skip = nullptr,
                                       bool fb_fetch_active = false,
                                       const A830GmemClipRect *clip = nullptr);

NmEmitStatus emit_a830_gmem_tile_end_mrt(Gen8IbWriter &writer,
                                         const NmRenderPassBeginPayload &rp,
                                         const NmA740GmemTilePlan &plan,
                                         const NmRenderPassAttachmentDesc *resolve_colors = nullptr,
                                         uint32_t resolve_mask = 0u,
                                         bool hw_vsc_active = false,
                                         bool disable_sample_counter = false,
                                         const NmRenderPassAttachmentDesc *sep_stencil = nullptr,
                                         A830GmemTileCondSkip *partial_cond_skip = nullptr,
                                         const A830GmemClipRect *clip = nullptr,
                                         bool fb_fetch_active = false);

// Emit A830 GMEM pass epilogue: LRZ flush/disable, full CCU/UCHE barrier, restore Sysmem
// RB_CCU_CACHE_CNTL (0x087009F0), 9-reg Sysmem VPC/PC carveouts, RB_BUFFER_CNTL(sysmem),
// RB_CLEAR_TARGET(SYSMEM), zero bin/dimension/window regs, VISIBILITY_OVERRIDE(1), DIRECT_RENDER.
NmEmitStatus emit_a830_gmem_pass_epilogue(Gen8IbWriter &writer, bool lrz_active);

} // namespace nm::pm4::a830
