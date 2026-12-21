/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Adreno 740 (0x43050a01) 64-byte Bindless Descriptor Packer (C11/C++20/ObjC++ ABI).
 * Uses Mesa 85fda3b36405 generated a6xx_descriptors.xml.h builders exclusively — zero hand-rolled bitfields.
 * Matches @air-compiler deterministic desc_set=0 slot map (#192):
 *   0..30   : [[buffer(0..30)]]
 *   32..159 : [[texture(0..127)]]
 *   160..175: [[sampler(0..15)]]
 *   176..191: inline constexpr samplers
 *   192..199: framebuffer fetch [[color(0..7)]]
 */
#ifndef NATIVE_METAL_DESCRIPTORS_A740_H
#define NATIVE_METAL_DESCRIPTORS_A740_H

#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_A740_BINDLESS_DESC_DWORDS         UINT32_C(16)
#define NM_A740_BINDLESS_DESC_BYTES          UINT32_C(64)
#define NM_A740_BINDLESS_SLOT_COUNT          UINT32_C(248)
#define NM_A740_BINDLESS_TABLE_BYTES         UINT32_C(16384) /* 4 pages >= 248 * 64B (15,872B) */
/* Stage 2 Wave B (#204/#206): Argument buffer fields map to desc_slot = 256 + B*32 + field_id. */
#define NM_A740_SLOT_ARGBUF_BASE             UINT32_C(256)
#define NM_A740_SLOT_ARGBUF_STRIDE           UINT32_C(32)
#define NM_A740_BINDLESS_ARGBUF_SLOT_COUNT   UINT32_C(1280) /* 256 + 32*32 slots */
#define NM_A740_BINDLESS_ARGBUF_TABLE_BYTES  UINT32_C(81920) /* 20 pages = 1280 * 64B */

#define NM_A740_SLOT_BUFFER_BASE         UINT32_C(0)
#define NM_A740_SLOT_BUFFER_MAX          UINT32_C(31)
#define NM_A740_SLOT_BUF_VA_TABLE        UINT32_C(31) /* Internal 32x u64 buffer GPU VA UBO */
#define NM_A740_SLOT_TEXTURE_BASE        UINT32_C(32)
#define NM_A740_SLOT_TEXTURE_MAX         UINT32_C(128)
#define NM_A740_SLOT_SAMPLER_BASE        UINT32_C(160)
#define NM_A740_SLOT_SAMPLER_MAX         UINT32_C(16)
#define NM_A740_SLOT_INLINE_SAMP_BASE    UINT32_C(176)
#define NM_A740_SLOT_INLINE_SAMP_MAX     UINT32_C(16)
#define NM_A740_SLOT_FB_FETCH_BASE       UINT32_C(192)
#define NM_A740_SLOT_FB_FETCH_MAX        UINT32_C(8)
#define NM_A740_SLOT_ARGBUF_TP_BASE      UINT32_C(200)
#define NM_A740_SLOT_ARGBUF_TP_MAX       UINT32_C(32)
#define NM_A740_SLOT_MIP_WRITE_BASE      UINT32_C(232) /* Per-mip image-store descriptors (lod 0..15) */
#define NM_A740_SLOT_MIP_WRITE_MAX       UINT32_C(16)

enum NmA740TexType {
    NM_A740_TEX_1D       = 0,
    NM_A740_TEX_2D       = 1,
    NM_A740_TEX_CUBE     = 2,
    NM_A740_TEX_3D       = 3,
    NM_A740_TEX_BUFFER   = 4,
    NM_A740_TEX_2D_ARRAY = 5,
    NM_A740_TEX_2D_MS    = 6,
};

enum NmA740TexFilter {
    NM_A740_FILTER_NEAREST = 0,
    NM_A740_FILTER_LINEAR  = 1,
};

enum NmA740MipFilter {
    NM_A740_MIP_NONE    = 0,
    NM_A740_MIP_NEAREST = 1,
    NM_A740_MIP_LINEAR  = 2,
};

enum NmA740AddressMode {
    NM_A740_ADDR_CLAMP_TO_EDGE   = 0,
    NM_A740_ADDR_REPEAT          = 1,
    NM_A740_ADDR_MIRROR_REPEAT   = 2,
    NM_A740_ADDR_CLAMP_TO_BORDER = 3,
    NM_A740_ADDR_MIRROR_CLAMP    = 4,
};

enum NmA740BorderColor {
    NM_A740_BORDER_TRANSPARENT_BLACK = 0,
    NM_A740_BORDER_OPAQUE_BLACK      = 1,
    NM_A740_BORDER_OPAQUE_WHITE      = 2,
};

/* Phase 3 Layer 6: Texture swizzle channel selector (maps to A6XX_TEX_MEMOBJ_0_SWIZ_{X,Y,Z,W}). */
enum NmA740TexSwizzle {
    NM_A740_SWIZ_DEFAULT = 0, /* Identity for the channel (R->X, G->Y, B->Z, A->W) */
    NM_A740_SWIZ_ZERO    = 1,
    NM_A740_SWIZ_ONE     = 2,
    NM_A740_SWIZ_RED     = 3,
    NM_A740_SWIZ_GREEN   = 4,
    NM_A740_SWIZ_BLUE    = 5,
    NM_A740_SWIZ_ALPHA   = 6,
};

#define NM_A740_MAX_MIP_LEVELS UINT32_C(15)

/* Exact A740 linear mipmap + array-layer layout matching Mesa 85fda3b36405 fd6_layout.c & fdl_pitch. */
typedef struct NmA740LinearMipLayout {
    uint32_t width0;
    uint32_t height0;
    uint32_t mip_levels;
    uint32_t array_layers;
    uint32_t cpp;
    uint32_t pitchalign_shift; /* 6 => 64-byte hardware alignment */
    uint32_t level_offset[NM_A740_MAX_MIP_LEVELS];
    uint32_t level_pitch[NM_A740_MAX_MIP_LEVELS];
    uint32_t level_size[NM_A740_MAX_MIP_LEVELS];
    uint32_t layer_size_bytes; /* 4096-byte aligned for TEX_MEMOBJ_3_ARRAY_PITCH */
    uint64_t total_bo_bytes;
} NmA740LinearMipLayout;

typedef struct NmA740TextureDescParams {
    uint64_t gpu_va;
    uint64_t plane1_gpu_va;      /* Non-zero only for multi-plane YCbCr (420v/420f/P010) */
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_layers;    /* >= 1 (for CUBE, array layer count divisible by 6) */
    uint32_t stride_bytes;       /* Plane 0 row pitch (must be 64B aligned for 2D/3D/Cube) */
    uint32_t plane1_stride_bytes;/* Plane 1 UV row pitch for bi-planar YCbCr */
    uint32_t array_pitch_bytes;  /* Layer/slice stride in bytes (0 => height * stride_bytes) */
    uint32_t mip_levels;         /* >= 1 */
    uint32_t sample_count;       /* 1, 2, 4, or 8 */
    uint16_t pixel_format;       /* NmPixelFormat */
    uint16_t layout;             /* NmImageLayout (LINEAR or TILED_6_3; UBWC rejected in Layer 1.5) */
    uint32_t tex_type;           /* NmA740TexType */
    uint32_t chroma_midpoint_x;  /* 1 for YCbCr midpoint X */
    uint32_t chroma_midpoint_y;  /* 1 for YCbCr midpoint Y */
    uint64_t ubwc_flag_va;       /* Explicit UBWC flag plane VA for multi-mip / sub-mip / sub-slice UBWC views (0 => legacy bo_va=gpu_va) */
    uint32_t ubwc_flag_pitch;    /* Explicit UBWC flag row pitch in bytes (64B aligned when ubwc_flag_va != 0) */
    uint32_t ubwc_flag_array_pitch; /* Explicit UBWC flag layer stride in bytes (4 KiB aligned when ubwc_flag_va != 0) */
} NmA740TextureDescParams;

typedef struct NmA740SamplerDescParams {
    uint32_t min_filter;           /* NmA740TexFilter */
    uint32_t mag_filter;           /* NmA740TexFilter */
    uint32_t mip_filter;           /* NmA740MipFilter */
    uint32_t max_anisotropy;       /* 1..16 */
    uint32_t addr_s;               /* NmA740AddressMode */
    uint32_t addr_t;               /* NmA740AddressMode */
    uint32_t addr_r;               /* NmA740AddressMode */
    uint32_t compare_enable;       /* 0 or 1 */
    uint32_t compare_func;         /* NmCompareFunc */
    uint32_t unnormalized_coords;  /* 0 or 1 */
    uint32_t border_color;         /* NmA740BorderColor */
    uint32_t chroma_linear;        /* 0 or 1 */
    float    lod_min_clamp;
    float    lod_max_clamp;
    float    lod_bias;
} NmA740SamplerDescParams;

/* Pack a 64B A740 SSBO buffer descriptor (FMT6_16_UINT + A7XX SSBO emulation words 7/8/11/12
 * for ldib/stib/64b atomics per Mesa tu_descriptor_set.cc:1140-1151 & fd6_view.cc:601-630). */
NmEmitStatus nm_a740_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                            uint32_t out_dwords[16]);

/* Pack a 64B A740 1D R8_UINT buffer texture descriptor (FMT6_8_UINT + A6XX_TEX_BUFFER,
 * elem_size=1, STARTOFFSETTEXELS = gpu_va & 0x3F) for single-instruction isam.1d (u32)(x)
 * byte-table reads through TPL1 (Mesa fd6_view.cc:601-618). */
NmEmitStatus nm_a740_pack_buffer_u8_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                               uint32_t out_dwords[16]);

/* Pack a 64B A740 UBO descriptor (2-dword A6XX_UBO_0/1 for constant buffers / ldc.u / ldc.k
 * per Mesa tu_descriptor_set.cc:1170-1186, words 2..15 zeroed). */
NmEmitStatus nm_a740_pack_ubo_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                         uint32_t out_dwords[16]);

/* Compute exact A740 TILE6_LINEAR mipmap + array-layer layout (Mesa fd6_layout.c / fdl_pitch). */
NmEmitStatus nm_a740_compute_linear_mip_layout(uint32_t width0, uint32_t height0,
                                               uint16_t pixel_format, uint32_t mip_levels,
                                               uint32_t array_layers,
                                               NmA740LinearMipLayout *out_layout);

/* Same as nm_a740_compute_linear_mip_layout, honoring an explicit 64B-aligned mip-0 pitch0_override
 * when non-zero (must be >= align_up(width0 * cpp, 64)). */
NmEmitStatus nm_a740_compute_linear_mip_layout_ex(uint32_t width0, uint32_t height0,
                                                  uint16_t pixel_format, uint32_t mip_levels,
                                                  uint32_t array_layers, uint32_t pitch0_override,
                                                  NmA740LinearMipLayout *out_layout);

/* Exact A740 TILE6_3 (TILE_ALL) mipmap + array-layer layout (Mesa fd6_layout.c / fdl_pitch). */
NmEmitStatus nm_a740_compute_tiled63_mip_layout(uint32_t width0, uint32_t height0,
                                                uint16_t pixel_format, uint32_t mip_levels,
                                                uint32_t array_layers,
                                                NmA740LinearMipLayout *out_layout);
NmEmitStatus nm_a740_compute_tiled63_mip_layout_ex(uint32_t width0, uint32_t height0,
                                                   uint16_t pixel_format, uint32_t mip_levels,
                                                   uint32_t array_layers, uint32_t pitch0_override,
                                                   NmA740LinearMipLayout *out_layout);

/* Pack a 64B A740 texture/image/YCbCr descriptor (identity swizzle, min_lod=0). */
NmEmitStatus nm_a740_pack_texture_descriptor(const NmA740TextureDescParams *params,
                                             uint32_t out_dwords[16]);

/* Phase 3 Layer 6: Pack a 64B A740 texture descriptor with explicit channel swizzle
 * (swizzle_rgba[4] of NmA740TexSwizzle; NULL => identity) and min_lod_clamp. */
NmEmitStatus nm_a740_pack_texture_descriptor_ex(const NmA740TextureDescParams *params,
                                                const uint8_t swizzle_rgba[4],
                                                float min_lod_clamp,
                                                uint32_t out_dwords[16]);

/* Pack a 64B A740 safe null texture descriptor (FMT6_8_8_8_8_UNORM + TILE6_LINEAR +
 * A6XX_TEX_BUFFER + SWIZ_ZERO x4 + WIDTH=0/HEIGHT=0/BASE=0, matching Mesa Turnip
 * null_descriptor) so unbound/nil Tier-2 slots never expose FMT6_NONE (0) to TPL1. */
NmEmitStatus nm_a740_pack_null_texture_descriptor(uint32_t out_dwords[16]);

/* Pack a 16B A740 sampler descriptor into a 64B bindless slot (words 4..15 zeroed). */
NmEmitStatus nm_a740_pack_sampler_descriptor(const NmA740SamplerDescParams *params,
                                             uint32_t out_dwords[16]);

/* Chip-aware variants: chip_id NM_ADRENO740_CHIP_ID / NM_ADRENO750_CHIP_ID give the A7XX layout
 * above, NM_ADRENO830_CHIP_ID the A8XX layout (Mesa a8xx_descriptors.xml: words rearranged, buffer
 * views take a byte address, no SSBO emulation words). A830 is packed only by NM_PM4_ENABLE_A8XX
 * builds; other chips return NM_EMIT_ERR_UNSUPPORTED_FEATURE. UBO descriptors are the same on every
 * chip (nm_a740_pack_ubo_descriptor). */
NmEmitStatus nm_a740_pack_buffer_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                                     uint64_t size_bytes, uint32_t out_dwords[16]);
NmEmitStatus nm_a740_pack_buffer_u8_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                                        uint64_t size_bytes, uint32_t out_dwords[16]);
NmEmitStatus nm_a740_pack_texture_descriptor_for_chip(uint32_t chip_id,
                                                      const NmA740TextureDescParams *params,
                                                      const uint8_t swizzle_rgba[4],
                                                      float min_lod_clamp,
                                                      uint32_t out_dwords[16]);
NmEmitStatus nm_a740_pack_sampler_descriptor_for_chip(uint32_t chip_id,
                                                      const NmA740SamplerDescParams *params,
                                                      uint32_t out_dwords[16]);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_DESCRIPTORS_A740_H */
