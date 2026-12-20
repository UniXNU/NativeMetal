/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Adreno 740 (0x43050a01) GMEM Binning & Resolve Tile Planner (C11/C++20/ObjC++ ABI).
 * Hardware parameters locked to Mesa 85fda3b36405 freedreno_devices.py (FD740):
 *   - GMEM total = 3 MiB (0x300000), usable = 0x2F4000 (48 KiB color CCU carveout @ 0x2F4000)
 *   - num_ccu = 6, tile_align_w = 96 (192 for 1bpp), tile_align_h = 32
 *   - tile_max_w = 2016, tile_max_h = 2032
 *   - gmem_align_w = 16, gmem_align_h = 4 (CCU_RESOLVE fast-path granularity)
 */
#ifndef NATIVE_METAL_GMEM_A740_H
#define NATIVE_METAL_GMEM_A740_H

#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_A732_SYSMEM_COLOR_CCU_OFFSET (UINT32_C(3) * UINT32_C(256) * UINT32_C(1024))
#define NM_A732_GMEM_COLOR_CCU_OFFSET   (NM_ADRENO732_GMEM_BYTES - UINT32_C(3) * UINT32_C(8192))
#define NM_A732_GMEM_USABLE_BYTES       NM_A732_GMEM_COLOR_CCU_OFFSET
#define NM_A740_GMEM_TOTAL_BYTES        UINT32_C(0x00300000) /* 3 MiB */
#define NM_A740_GMEM_COLOR_CCU_OFFSET   UINT32_C(0x002F4000) /* 3 MiB - 6 * 8 KiB */
#define NM_A740_GMEM_USABLE_BYTES       UINT32_C(0x002F4000)
/* Adreno 750 (0x43051401, a7xx_gen3, has_gmem_vpc_attr_buf = true):
 *   - GMEM VPC attr buf: 6 * 0xC000 = 0x48000 @ 0x2B8000..0x300000
 *   - GMEM color CCU carveout: 6 * 8 KiB = 0xC000 @ 0x2AC000..0x2B8000
 *   - Usable GMEM tile window: 0x2AC000 (Mesa 85fda3b36405 fd6_gmem_cache.h:97-105)
 *   - Sysmem VPC attr buf: size 0x20000 @ offset 0x1E0000 (0x180000 + 6 * 64 KiB)
 */
#define NM_A750_GMEM_VPC_ATTR_SIZE      UINT32_C(0x0000C000)
#define NM_A750_GMEM_VPC_ATTR_OFFSET    UINT32_C(0x002B8000)
#define NM_A750_GMEM_COLOR_CCU_OFFSET   UINT32_C(0x002AC000)
#define NM_A750_GMEM_USABLE_BYTES       UINT32_C(0x002AC000)
#define NM_A750_SYSMEM_VPC_ATTR_SIZE    UINT32_C(0x00020000)
#define NM_A750_SYSMEM_VPC_ATTR_OFFSET  UINT32_C(0x001E0000)
static inline uint32_t nm_adreno_gmem_color_ccu_offset(uint32_t chip_id) {
    switch (chip_id) {
        case NM_ADRENO732_CHIP_ID: return NM_A732_GMEM_COLOR_CCU_OFFSET;
        case NM_ADRENO740_CHIP_ID: return NM_A740_GMEM_COLOR_CCU_OFFSET;
        case NM_ADRENO750_CHIP_ID: return NM_A750_GMEM_COLOR_CCU_OFFSET;
        default: return NM_A740_GMEM_COLOR_CCU_OFFSET;
    }
}
#define NM_A740_TILE_ALIGN_W            UINT32_C(96)
#define NM_A740_TILE_ALIGN_H            UINT32_C(32)
#define NM_A740_TILE_MAX_W              UINT32_C(2016)
#define NM_A740_TILE_MAX_H              UINT32_C(2032)
#define NM_A740_GMEM_ALIGN_W            UINT32_C(16)
#define NM_A740_GMEM_ALIGN_H            UINT32_C(4)
#define NM_A740_GMEM_MAX_TILES          UINT32_C(256)
#define NM_A740_VSC_MAX_PIPES           UINT32_C(32)
#define NM_A740_VSC_PRIM_STRM_PITCH     UINT32_C(131072)  /* 128 KiB/pipe * 32 = 4 MiB */
#define NM_A740_VSC_DRAW_STRM_PITCH     UINT32_C(65536)   /* 64 KiB/pipe * 32 = 2 MiB */
#define NM_A740_VSC_PAD_BYTES           UINT32_C(0x100)
#define NM_A740_VSC_PRIM_OFFSET         UINT32_C(0x000000)
#define NM_A740_VSC_DRAW_OFFSET         UINT32_C(0x400000)
#define NM_A740_VSC_SIZE_OFFSET         UINT32_C(0x600000)
#define NM_A740_VSC_STATE_OFFSET        UINT32_C(0x601000)
#define NM_A740_VSC_MIN_BO_BYTES        UINT32_C(0x602000)
/* Adreno 750 fixed VSC slot layout (40 MiB/slot, fits 4096-draw / 4K+ scenes without overflow). */
#define NM_A750_VSC_PRIM_STRM_PITCH     UINT32_C(1048576) /* 1 MiB/pipe * 32 = 32 MiB */
#define NM_A750_VSC_DRAW_STRM_PITCH     UINT32_C(262144)  /* 256 KiB/pipe * 32 = 8 MiB */
#define NM_A750_VSC_PRIM_OFFSET         UINT32_C(0x0000000)
#define NM_A750_VSC_DRAW_OFFSET         UINT32_C(0x2000000)
#define NM_A750_VSC_SIZE_OFFSET         UINT32_C(0x2800000)
#define NM_A750_VSC_STATE_OFFSET        UINT32_C(0x2801000)
#define NM_A750_VSC_MIN_BO_BYTES        UINT32_C(0x2802000)
#define NM_A750_VSC_SLOT_STRIDE         UINT32_C(0x2900000) /* 41 MiB per VSC slot for double-buffered A750 CB */
#define NM_A750_VSC_CB_MIN_BO_BYTES     (2u * NM_A750_VSC_SLOT_STRIDE)

typedef struct NmA740VscPlan {
    uint32_t pipe_w;
    uint32_t pipe_h;
    uint32_t pipe_count_x;
    uint32_t pipe_count_y;
    uint32_t used_pipes;
    uint32_t prim_strm_pitch;
    uint32_t draw_strm_pitch;
    uint32_t prim_offset;
    uint32_t draw_offset;
    uint32_t size_offset;
    uint32_t pipe_config[NM_A740_VSC_MAX_PIPES];
    uint32_t pipe_sizes[NM_A740_VSC_MAX_PIPES];
} NmA740VscPlan;

typedef struct NmA740GmemTilePlan {
    uint32_t bin_w;
    uint32_t bin_h;
    uint32_t tile_count_x;
    uint32_t tile_count_y;
    uint32_t total_tiles;
    uint32_t color0_gmem_offset;
    uint32_t depth_gmem_offset;
    uint32_t stencil_gmem_offset;
    uint32_t gmem_bytes_used;
    uint32_t color0_cpp;
    uint32_t depth_cpp;
    uint32_t resolve_w_aligned;
    uint32_t resolve_h_aligned;
    /* Phase 3 Layer 7: Multi-MRT (1..8) per-attachment GMEM offsets and sample-multiplied cpp. */
    uint32_t color_count;
    uint32_t color_gmem_offset[8];
    uint32_t color_cpp[8];
} NmA740GmemTilePlan;

/* Returns 1 if A740 GMEM BLIT_EVENT_STORE hardware supports MSAA box-filter resolve directly
 * for pixel_format (Mesa 85fda3b36405 tu_clear_blit.cc:5690 blit_can_resolve), 0 otherwise
 * (e.g. RGBA16_FLOAT / RG8_UNORM must use A2D MSAA resolve). */
int nm_a740_gmem_blit_can_resolve(uint16_t pixel_format);

/* Compute deterministic A740 GMEM tile dimensions and per-attachment GMEM offsets.
 * Strictly validates hardware alignment, 16x4 fast-resolve padding safety (zero OOB DMA risk on
 * unpadded external IOSurfaces), sample count, format support, and 0x2F4000 usable GMEM budget. */
NmEmitStatus nm_a740_plan_gmem_tiles(const NmRenderPassBeginPayload *rp,
                                     NmA740GmemTilePlan *out_plan);

/* Phase 3 Layer 5: Extended GMEM tile planner supporting optional 1x MSAA resolve target
 * (for NM_STORE_ACTION_MULTISAMPLE_RESOLVE / NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE). */
NmEmitStatus nm_a740_plan_gmem_tiles_ex(const NmRenderPassBeginPayload *rp,
                                        const NmRenderPassAttachmentDesc *resolve_color0,
                                        NmA740GmemTilePlan *out_plan);

/* Phase 3 Layer 7: Multi-MRT (1..8) GMEM tile planner with optional per-MRT resolve targets
 * (bit i in resolve_mask indicates resolve_colors[i] is valid). */
NmEmitStatus nm_a740_plan_gmem_tiles_mrt(const NmRenderPassBeginPayload *rp,
                                         const NmRenderPassAttachmentDesc *resolve_colors,
                                         uint32_t resolve_mask,
                                         NmA740GmemTilePlan *out_plan);

/* Chip-aware variant honoring A750's 0x2AC000 usable GMEM budget (after VPC attr buf + CCU). */
NmEmitStatus nm_a740_plan_gmem_tiles_mrt_for_chip(uint32_t chip_id,
                                                  const NmRenderPassBeginPayload *rp,
                                                  const NmRenderPassAttachmentDesc *resolve_colors,
                                                  uint32_t resolve_mask,
                                                  NmA740GmemTilePlan *out_plan);

/* Extended chip-aware variant supporting an optional separate stencil attachment when
 * (rp->depth_stencil.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0. */
NmEmitStatus nm_a740_plan_gmem_tiles_mrt_for_chip_ex(uint32_t chip_id,
                                                     const NmRenderPassBeginPayload *rp,
                                                     const NmRenderPassAttachmentDesc *resolve_colors,
                                                     uint32_t resolve_mask,
                                                     const NmRenderPassAttachmentDesc *sep_stencil,
                                                     NmA740GmemTilePlan *out_plan);

/* Extended chip-aware variant supporting optional separate stencil AND optional 1x MSAA
 * depth/stencil resolve targets (flagged by NM_RP_FLAG_HAS_DEPTH_RESOLVE / HAS_STENCIL_RESOLVE). */
NmEmitStatus nm_a740_plan_gmem_tiles_mrt_for_chip_ex2(uint32_t chip_id,
                                                      const NmRenderPassBeginPayload *rp,
                                                      const NmRenderPassAttachmentDesc *resolve_colors,
                                                      uint32_t resolve_mask,
                                                      const NmRenderPassAttachmentDesc *sep_stencil,
                                                      const NmRenderPassAttachmentDesc *depth_resolve,
                                                      const NmRenderPassAttachmentDesc *stencil_resolve,
                                                      NmA740GmemTilePlan *out_plan);

/* Returns 1 if the GMEM store of a 1x colour attachment uses an exact-rect A2D CP_BLIT
 * (Mesa tu_attachment_store_unaligned + store_cp_blit) instead of BLIT_EVENT_STORE, whose
 * 16x4-aligned rect would either run past a linear surface without 16x4 padding or (for a
 * cleared / don't-care attachment) overwrite valid pixels outside renderArea. Such attachments
 * are not pre-loaded with BLIT_EVENT_LOAD. Shared by the tile emitter and its word budget. */
int nm_a740_gmem_color_store_uses_cp_blit(const NmRenderPassAttachmentDesc *att,
                                          uint32_t sample_count,
                                          uint32_t render_w,
                                          uint32_t render_h);

/* Shared Mesa tu_clear_blit.cc:2313 pack_blit_event_clear_value helper for RB_RESOLVE_CLEAR_COLOR_DW0..3. */
void nm_a740_pack_resolve_clear_color(uint16_t pixel_format,
                                      const uint32_t clear_bits[4],
                                      uint32_t out_dw[4]);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_GMEM_A740_H */
