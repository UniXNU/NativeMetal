/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Adreno 830 (0x44050001 / Gen8 / a8xx_gen1) 12 MiB GMEM Binning, VSC & 3-Slice LRZ Planner
 * (C11/C++20/ObjC++ ABI). Hardware parameters locked to Mesa 6faf5977d56f
 * (`freedreno_devices.py`, `fd6_gmem_cache.h`, `freedreno_lrz_layout.h`, `tu_pass.cc`):
 *   - GMEM total = 12 MiB (0x00C00000) @ 0x04000000
 *   - 3 slices / 6 CCUs:
 *       0xBD0000..0xC00000 : GMEM VPC BV pos buf  (6 * 32 KiB = 0x030000)
 *       0xB88000..0xBD0000 : GMEM VPC attr buf    (6 * 48 KiB = 0x048000)
 *       0xB64000..0xB88000 : GMEM VPC pos buf     (6 * 24 KiB = 0x024000)
 *       0xB4C000..0xB64000 : GMEM Color CCU       (6 * 16 KiB = 0x018000, EIGHTH)
 *       0x9CC000..0xB4C000 : GMEM Depth CCU       (6 * 256 KiB = 0x180000, FULL)
 *       0x000000..0x9CC000 : Usable GMEM tile window (10,272,768 B)
 *   - tile_align_w = 96 (192 for 1bpp), tile_align_h = 32
 *   - tile_max_w = 16416, tile_max_h = 16384
 *   - gmem_align_w = 16, gmem_align_h = 4 (CCU_RESOLVE fast-path granularity)
 *   - Phase 4A Contract 7: rejects NM_LAYOUT_UBWC_4 until Phase 4B (UBWC 5.0).
 */
#ifndef NATIVE_METAL_GMEM_A830_H
#define NATIVE_METAL_GMEM_A830_H

#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/gmem_a740.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_A830_GMEM_BASE                NM_ADRENO830_GMEM_BASE
#define NM_A830_GMEM_VPC_BV_POS_OFFSET   UINT32_C(0x00BD0000)
#define NM_A830_GMEM_VPC_ATTR_OFFSET     UINT32_C(0x00B88000)
#define NM_A830_GMEM_VPC_POS_OFFSET      UINT32_C(0x00B64000)
#define NM_A830_NUM_SLICES               UINT32_C(3)
#define NM_A830_NUM_CCU                  UINT32_C(6)
#define NM_A830_TILE_ALIGN_W             UINT32_C(96)
#define NM_A830_TILE_ALIGN_H             UINT32_C(32)
#define NM_A830_TILE_MAX_W               UINT32_C(16416)
#define NM_A830_TILE_MAX_H               UINT32_C(16384)
#define NM_A830_GMEM_ALIGN_W             UINT32_C(16)
#define NM_A830_GMEM_ALIGN_H             UINT32_C(4)
#define NM_A830_GMEM_MAX_TILES           UINT32_C(256)
#define NM_A830_VSC_MAX_PIPES            UINT32_C(32)
#define NM_A830_VSC_PAD_BYTES            UINT32_C(0x100)
/* Minimum single-slot VSC BO size (128 KiB prim + 64 KiB draw per pipe + 8 KiB size/state).
 * Larger BOs (>= 40 MiB / 0x2802000) automatically use full 1 MiB prim / 256 KiB draw per pipe. */
#define NM_A830_VSC_MIN_BO_BYTES         UINT32_C(0x00602000)
/* Exact A8XX LRZ fast-clear metadata layout size: sizeof(fd_lrzfc_layout<A8XX>) == 32576 (0x7F40),
 * aligned to 4 KiB (0x8000). Flag RAM holds at most 2048 B on A8XX. */
#define NM_A830_LRZ_FC_RAM_MAX_BYTES     UINT32_C(2048)
#define NM_A830_LRZ_FC_LAYOUT_BYTES      UINT32_C(0x00008000)

typedef struct NmA830LrzLayout {
    uint32_t lrz_pitch;          /* in 16-bit LRZ tiles (aligned to 32) */
    uint32_t lrz_height;         /* num_slices * surface_height_in_blocks * 16 */
    uint32_t lrz_slice_pitch;    /* bytes per slice (programmed to GRAS_LRZ_BUFFER_SLICE_PITCH) */
    uint32_t lrz_layer_size;     /* bytes per layer (lrz_slice_pitch * num_slices) */
    uint32_t lrz_buffer_size;    /* bytes per single LRZ buffer (lrz_layer_size * array_layers) */
    uint32_t lrz_fc_slice_pitch; /* bytes per slice in LRZ flag RAM */
    uint32_t lrz_fc_layer_pitch; /* bytes per layer in LRZ flag RAM */
    uint32_t lrz_fc_full_size;   /* total flag bytes needed to cover full depth surface */
    uint32_t lrz_fc_offset;      /* byte offset of fd_lrzfc_layout<A8XX> inside scratch slot */
    uint32_t lrz_total_size;     /* total scratch slot bytes (2 * lrz_buffer_size + 0x8000) */
    uint32_t fc_fully_covered;   /* 1 if lrz_fc_full_size <= 2048, else 0 */
    uint32_t reserved;
} NmA830LrzLayout;

/* Returns 1 if Adreno 830 BLIT_EVENT_STORE hardware supports MSAA box-filter resolve directly
 * for pixel_format (Mesa 6faf5977 tu_clear_blit.cc:5722 blit_can_resolve), 0 otherwise. */
int nm_a830_gmem_blit_can_resolve(uint16_t pixel_format);

/* Returns 1 if 1x colour attachment store uses exact-rect A2D CP_BLIT (store_cp_blit) instead
 * of 16x4-aligned BLIT_EVENT_STORE. */
int nm_a830_gmem_color_store_uses_cp_blit(const NmRenderPassAttachmentDesc *att,
                                          uint32_t sample_count,
                                          uint32_t render_w,
                                          uint32_t render_h);

/* Compute deterministic Adreno 830 12 MiB (0x9CC000 usable) GMEM tile plan for 1..8 MRTs +
 * optional Depth/Stencil + optional separate stencil + optional MSAA resolve targets.
 * Rejects NM_LAYOUT_UBWC_4 with NM_EMIT_ERR_UNSUPPORTED_FEATURE until Phase 4B. */
NmEmitStatus nm_a830_plan_gmem_tiles_mrt_ex(const NmRenderPassBeginPayload *rp,
                                            const NmRenderPassAttachmentDesc *resolve_colors,
                                            uint32_t resolve_mask,
                                            const NmRenderPassAttachmentDesc *sep_stencil,
                                            NmA740GmemTilePlan *out_plan);

/* Compute 32-pipe HW VSC binning geometry and stream pitches for an Adreno 830 GMEM tile plan.
 * Returns 1 on success (total_tiles >= 2 and vsc_bo_bytes >= NM_A830_VSC_MIN_BO_BYTES), 0 else. */
int nm_a830_plan_vsc_pipes(const NmA740GmemTilePlan *plan,
                           uint32_t vsc_bo_bytes,
                           NmA740VscPlan *out_vsc);

/* Compute exact Mesa 6faf5977 fdl6_lrz_layout_init<A8XX> 3-slice LRZ buffer layout for A830. */
NmEmitStatus nm_a830_compute_lrz_layout(uint32_t width,
                                        uint32_t height,
                                        uint32_t sample_count,
                                        uint32_t array_layers,
                                        NmA830LrzLayout *out_layout);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_GMEM_A830_H */
