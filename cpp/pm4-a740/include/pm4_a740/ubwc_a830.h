/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Adreno 830 (0x44050001 / Gen8 / a8xx_gen1) UBWC 5.0 Macrotile & Flag-Buffer Layout Calculator
 * (C11/C++20/ObjC++ ABI).
 * Exact byte-for-byte match to pinned Mesa 6faf5977d56f (`fd6_layout.c`, `fd6_view.cc`,
 * `freedreno_devices.py`) and Sm8750Gpu global UBWC 5.0 register configuration (`A830Regs.h` /
 * `A830Cp.cpp`: ubwc_version=5, HBB=16, ubwc_swizzle=6, macrotile_mode=1, min_access_length=32).
 *
 * BO Layout Convention (zero schema ABI change; uses NM_LAYOUT_UBWC_4 as chip-parameterized UBWC):
 *   - Flag/metadata plane lives at offset 0 (`flag_va = bo_va`, 4 KiB-aligned)
 *   - Macrotile pixel plane lives immediately after (`pixel_va = bo_va + flag_total_bytes`, 4 KiB)
 *   - `stride_bytes` equals `pixel_pitch` (macrotile-aligned row pitch)
 *   - `size_bytes >= total_bo_bytes` (`flag_total_bytes + pixel_layer_size * layers [+ stencil]`)
 */
#ifndef NATIVE_METAL_UBWC_A830_H
#define NATIVE_METAL_UBWC_A830_H

#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/ubwc_a740.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_A830_UBWC_VERSION             UINT32_C(5)
#define NM_A830_UBWC_HIGHEST_BANK_BIT    UINT32_C(16)
#define NM_A830_UBWC_SWIZZLE             UINT32_C(6)
#define NM_A830_UBWC_MACROTILE_MODE      UINT32_C(1)
#define NM_A830_UBWC_MIN_ACCESS_LENGTH   UINT32_C(32)
#define NM_A830_UBWC_MIN_WIDTH           UINT32_C(16)
#define NM_A830_UBWC_BASE_ALIGN          UINT32_C(4096)
#define NM_A830_UBWC_FLAG_PITCH_ALIGN    UINT32_C(64)
#define NM_A830_UBWC_FLAG_HEIGHT_ALIGN   UINT32_C(16)
#define NM_A830_UBWC_FLAG_MIP_H_ALIGN    UINT32_C(64)
#define NM_A830_UBWC_FLAG_PLANE_ALIGN    UINT32_C(4096)
#define NM_A830_UBWC_UNCOMPRESSED_BYTE   UINT8_C(0x1F)
#define NM_A830_UBWC_UNCOMPRESSED_U32    UINT32_C(0x1F1F1F1F)
#define NM_A830_UBWC_MAX_MIP_LEVELS      UINT32_C(15)

typedef struct NmA830Ubwc5Config {
    uint32_t ubwc_version;
    uint32_t highest_bank_bit;
    uint32_t ubwc_swizzle;
    uint32_t macrotile_mode;
    uint32_t min_access_length;
} NmA830Ubwc5Config;

typedef struct NmA830Ubwc5Layout {
    NmA830Ubwc5Config config;
    uint32_t block_width;
    uint32_t block_height;
    uint32_t cpp;
    uint32_t pitchalign_rel;
    uint32_t pixel_pitch;
    uint32_t pixel_height_aligned;
    uint32_t pixel_layer_size;
    uint64_t pixel_offset;
    uint32_t flag_pitch;
    uint32_t flag_height_aligned;
    uint32_t flag_layer_size;
    uint64_t flag_total_bytes;
    uint32_t flag_logw;
    uint32_t flag_logh;
    uint32_t flag_pitch_reg_val;     /* RB_*_FLAG_BUFFER_PITCH / RB_A2D_DEST / RB_RESOLVE_SYSTEM */
    uint32_t tpl_flag_pitch_reg_val; /* TPL1_A2D_SRC_TEXTURE_FLAG_PITCH (0xb2cc, 8-bit pitch>>6) */
    uint64_t total_bo_bytes;
} NmA830Ubwc5Layout;

typedef struct NmA830Ubwc5MipLayout {
    NmA830Ubwc5Layout base;
    uint32_t width0;
    uint32_t height0;
    uint32_t mip_levels;
    uint32_t layers;
    uint32_t pixel_level_offset[NM_A830_UBWC_MAX_MIP_LEVELS];
    uint32_t pixel_level_pitch[NM_A830_UBWC_MAX_MIP_LEVELS];
    uint32_t pixel_level_size[NM_A830_UBWC_MAX_MIP_LEVELS];
    uint32_t pixel_level_height_aligned[NM_A830_UBWC_MAX_MIP_LEVELS];
    uint32_t flag_level_offset[NM_A830_UBWC_MAX_MIP_LEVELS];
    uint32_t flag_level_pitch[NM_A830_UBWC_MAX_MIP_LEVELS];
    uint32_t flag_level_size[NM_A830_UBWC_MAX_MIP_LEVELS];
} NmA830Ubwc5MipLayout;

/* Populate locked Adreno 830 / Sm8750Gpu UBWC 5.0 global hardware configuration. */
void nm_a830_ubwc5_default_config(NmA830Ubwc5Config *out_cfg);

/* Query Adreno 830 UBWC 5.0 format geometry (block size, cpp, pitch/height alignments) for any mip width. */
NmEmitStatus nm_a830_ubwc5_format_info(uint16_t pixel_format,
                                       uint32_t sample_count,
                                       uint32_t *out_bw,
                                       uint32_t *out_bh,
                                       uint32_t *out_cpp,
                                       uint32_t *out_pitchalign_rel,
                                       uint32_t *out_height_align);

/* Compute exact Adreno 830 UBWC 5.0 multi-mip (TILE_ALL) macrotile + flag layout matching
 * pinned Mesa 6faf5977d56f (`fd6_layout.c`, `fd6_view.cc`). */
NmEmitStatus nm_a830_compute_ubwc5_mip_layout(uint32_t width,
                                              uint32_t height,
                                              uint16_t pixel_format,
                                              uint32_t sample_count,
                                              uint32_t mip_levels,
                                              uint32_t layers,
                                              NmA830Ubwc5MipLayout *out_mip_layout);

/* Compute exact Adreno 830 UBWC 5.0 macrotile + flag metadata layout.
 * Returns NM_EMIT_ERR_UNSUPPORTED_FEATURE for ineligible formats/widths/samples. */
NmEmitStatus nm_a830_compute_ubwc5_layout(uint32_t width,
                                          uint32_t height,
                                          uint16_t pixel_format,
                                          uint32_t sample_count,
                                          uint32_t mip_levels,
                                          uint32_t layers,
                                          NmA830Ubwc5Layout *out_layout);

/* Validate an existing UBWC 5.0 surface BO (4 KiB base VA, exact macrotile pitch,
 * and sufficient backing size when check_size != 0) and compute its layout. */
NmEmitStatus nm_a830_validate_ubwc5_surface(uint64_t bo_va,
                                            uint64_t size_bytes,
                                            uint32_t check_size,
                                            uint32_t width,
                                            uint32_t height,
                                            uint32_t stride_bytes,
                                            uint16_t pixel_format,
                                            uint32_t sample_count,
                                            uint32_t mip_levels,
                                            uint32_t layers,
                                            NmA830Ubwc5Layout *out_layout);

/* Resolve and validate an Adreno 830 UBWC 5.0 render-pass attachment (explicit per-mip/per-slice
 * `NM_ATT_FLAG_HAS_EXPLICIT_UBWC`, legacy depth-array `NM_ATT_FLAG_HAS_UBWC_SLICE`, or single-mip). */
NmEmitStatus nm_a830_resolve_att_ubwc5(const NmRenderPassAttachmentDesc *att,
                                       uint32_t sample_count,
                                       uint64_t *out_pixel_va,
                                       uint64_t *out_flag_va,
                                       NmA830Ubwc5Layout *out_layout);

/* Compute the separate TILE6_3 1B/px*samples stencil plane offset (4 KiB-aligned after the
 * UBWC 5.0 flag + D32F pixel planes) inside a combined NM_FMT_DEPTH32_FLOAT_STENCIL8 UBWC BO. */
NmEmitStatus nm_a830_compute_d32s8_stencil_plane_ubwc5(uint32_t width,
                                                       uint32_t height,
                                                       uint32_t sample_count,
                                                       uint64_t *out_stencil_offset,
                                                       NmA740Tiled63Layout *out_stencil_layout);

/* Chip-dispatched UBWC layout calculators (A7xx -> UBWC 4.0, A830/Gen8 -> UBWC 5.0).
 * Projects UBWC 5.0 geometry into NmA740Ubwc4Layout/NmA740Ubwc4MipLayout for unified callers.
 * Rejects unknown chips with NM_EMIT_ERR_UNSUPPORTED_FEATURE. */
NmEmitStatus nm_compute_ubwc_layout_for_chip(uint32_t chip_id,
                                             uint32_t width,
                                             uint32_t height,
                                             uint16_t pixel_format,
                                             uint32_t sample_count,
                                             uint32_t mip_levels,
                                             uint32_t layers,
                                             NmA740Ubwc4Layout *out_layout);

NmEmitStatus nm_compute_ubwc_mip_layout_for_chip(uint32_t chip_id,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 uint16_t pixel_format,
                                                 uint32_t sample_count,
                                                 uint32_t mip_levels,
                                                 uint32_t layers,
                                                 NmA740Ubwc4MipLayout *out_mip_layout);

NmEmitStatus nm_compute_d32s8_stencil_plane_ubwc_for_chip(uint32_t chip_id,
                                                          uint32_t width,
                                                          uint32_t height,
                                                          uint32_t sample_count,
                                                          uint64_t *out_stencil_offset,
                                                          NmA740Tiled63Layout *out_stencil_layout);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_UBWC_A830_H */
