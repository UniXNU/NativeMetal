/* SPDX-License-Identifier: MIT */
/* Adreno 830 (0x44050000, Gen8 a8xx_gen1) 64-byte Bindless Descriptor Packer (C11/C++20/ObjC++ ABI).
 * Uses Mesa 85fda3b36405 generated a8xx_descriptors.xml.h & a8xx_enums.xml.h exclusively —
 * zero hand-rolled bitfields. Enforces Gen8 64B descriptor alignment, bit-unit TEX_LINE_OFFSET,
 * NUM_ELEMENTS buffer descriptors, UBWC 5.0 flag fields, and Elden multi-plane YCbCr layout.
 */
#ifndef NATIVE_METAL_DESCRIPTORS_A830_H
#define NATIVE_METAL_DESCRIPTORS_A830_H

#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_A830_BINDLESS_DESC_DWORDS         UINT32_C(16)
#define NM_A830_BINDLESS_DESC_BYTES          UINT32_C(64)
#define NM_A830_BINDLESS_SET_ALIGNMENT       UINT32_C(64) /* Gen8 mandatory 64B descriptor set align */
#define NM_A830_BINDLESS_SLOT_COUNT          UINT32_C(200)
#define NM_A830_BINDLESS_TABLE_BYTES         UINT32_C(16384)
#define NM_A830_SLOT_ARGBUF_BASE             UINT32_C(256)
#define NM_A830_SLOT_ARGBUF_STRIDE           UINT32_C(32)
#define NM_A830_BINDLESS_ARGBUF_SLOT_COUNT   UINT32_C(1280)
#define NM_A830_BINDLESS_ARGBUF_TABLE_BYTES  UINT32_C(81920)

#define NM_A830_SLOT_BUFFER_BASE             UINT32_C(0)
#define NM_A830_SLOT_BUFFER_MAX              UINT32_C(31)
#define NM_A830_SLOT_TEXTURE_BASE            UINT32_C(32)
#define NM_A830_SLOT_TEXTURE_MAX             UINT32_C(128)
#define NM_A830_SLOT_SAMPLER_BASE            UINT32_C(160)
#define NM_A830_SLOT_SAMPLER_MAX             UINT32_C(16)
#define NM_A830_SLOT_INLINE_SAMP_BASE        UINT32_C(176)
#define NM_A830_SLOT_INLINE_SAMP_MAX         UINT32_C(16)
#define NM_A830_SLOT_FB_FETCH_BASE           UINT32_C(192)
#define NM_A830_SLOT_FB_FETCH_MAX            UINT32_C(8)

#define NM_A830_UBWC_MIN_WIDTH               UINT32_C(16)
#define NM_A830_UBWC_BASE_ALIGN              UINT32_C(4096)
#define NM_A830_UBWC_FLAG_PITCH_ALIGN        UINT32_C(64)
#define NM_A830_UBWC_FLAG_HEIGHT_ALIGN       UINT32_C(16)
#define NM_A830_UBWC_FLAG_PLANE_ALIGN        UINT32_C(4096)

enum NmA830TexType {
    NM_A830_TEX_1D       = 0,
    NM_A830_TEX_2D       = 1,
    NM_A830_TEX_CUBE     = 2,
    NM_A830_TEX_3D       = 3,
    NM_A830_TEX_BUFFER   = 4,
    NM_A830_TEX_2D_ARRAY = 5,
    NM_A830_TEX_2D_MS    = 6,
};

enum NmA830TexFilter {
    NM_A830_FILTER_NEAREST = 0,
    NM_A830_FILTER_LINEAR  = 1,
};

enum NmA830MipFilter {
    NM_A830_MIP_NONE    = 0,
    NM_A830_MIP_NEAREST = 1,
    NM_A830_MIP_LINEAR  = 2,
};

enum NmA830AddressMode {
    NM_A830_ADDR_CLAMP_TO_EDGE   = 0,
    NM_A830_ADDR_REPEAT          = 1,
    NM_A830_ADDR_MIRROR_REPEAT   = 2,
    NM_A830_ADDR_CLAMP_TO_BORDER = 3,
    NM_A830_ADDR_MIRROR_CLAMP    = 4,
};

enum NmA830BorderColor {
    NM_A830_BORDER_TRANSPARENT_BLACK = 0,
    NM_A830_BORDER_OPAQUE_BLACK      = 1,
    NM_A830_BORDER_OPAQUE_WHITE      = 2,
};

enum NmA830TexSwizzle {
    NM_A830_SWIZ_DEFAULT = 0,
    NM_A830_SWIZ_ZERO    = 1,
    NM_A830_SWIZ_ONE     = 2,
    NM_A830_SWIZ_RED     = 3,
    NM_A830_SWIZ_GREEN   = 4,
    NM_A830_SWIZ_BLUE    = 5,
    NM_A830_SWIZ_ALPHA   = 6,
};

/* Adreno 830 UBWC 5.0 (highest_bank_bit=16, ubwc_swizzle=6, macrotile_mode=1) layout. */
typedef struct NmA830Ubwc5Layout {
    uint32_t block_width;
    uint32_t block_height;
    uint32_t cpp;
    uint32_t pitchalign_shift; /* log2(pitch_align_bytes); MIN_LINE_OFFSET = pitchalign_shift - 6 */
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
    uint64_t total_bo_bytes;
} NmA830Ubwc5Layout;

typedef struct NmA830TextureDescParams {
    uint64_t gpu_va;               /* 64B aligned (4 KiB for UBWC/TILED_6_3); Plane 0 / Y base */
    uint64_t plane1_gpu_va;        /* Multi-plane YCbCr Plane 1 / U(V) base (64B aligned) */
    uint64_t plane2_gpu_va;        /* Optional 3-plane YCbCr Plane 2 / V base (64B aligned, 0 for 2-plane) */
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_layers;      /* >= 1 (for CUBE, divisible by 6) */
    uint32_t stride_bytes;         /* Plane 0 row pitch (64B aligned) */
    uint32_t plane1_stride_bytes;  /* Multi-plane UV row pitch (64B aligned) */
    uint32_t array_pitch_bytes;    /* 4 KiB aligned slice stride (0 => auto) */
    uint32_t mip_levels;           /* >= 1 */
    uint32_t sample_count;         /* 1, 2, 4, or 8 */
    uint16_t pixel_format;         /* NmPixelFormat */
    uint16_t layout;               /* NmImageLayout (LINEAR, TILED_6_3, UBWC_4/5) */
    uint32_t tex_type;             /* NmA830TexType */
    uint32_t chroma_midpoint_x;    /* 1 => UV_OFFSET_H = 0.5 */
    uint32_t chroma_midpoint_y;    /* 1 => UV_OFFSET_V = 0.5 */
    uint32_t is_mutable;           /* 1 => A8XX_TEX_MEMOBJ_5_MUTABLEEN */
    uint32_t is_gmem_tile_read;    /* 1 => TILE6_2 GMEM texture read (pass raw gmem_offset, NOT +gmem_base) */
} NmA830TextureDescParams;

typedef struct NmA830SamplerDescParams {
    uint32_t min_filter;           /* NmA830TexFilter */
    uint32_t mag_filter;           /* NmA830TexFilter */
    uint32_t mip_filter;           /* NmA830MipFilter */
    uint32_t max_anisotropy;       /* 1..16 */
    uint32_t addr_s;               /* NmA830AddressMode */
    uint32_t addr_t;               /* NmA830AddressMode */
    uint32_t addr_r;               /* NmA830AddressMode */
    uint32_t compare_enable;       /* 0 or 1 */
    uint32_t compare_func;         /* NmCompareFunc */
    uint32_t unnormalized_coords;  /* 0 or 1 */
    uint32_t border_color;         /* NmA830BorderColor */
    uint32_t chroma_linear;        /* 0 or 1 */
    float    lod_min_clamp;
    float    lod_max_clamp;
    float    lod_bias;
    /* iceland NMF3 (NM_A840_BORDER): custom border colour (see NmA740SamplerDescParams). */
    uint32_t border_custom;        /* 0 or 1 */
    uint32_t border_index;         /* TPL1 table slot */
    float    border_rgba[4];
} NmA830SamplerDescParams;

/* iceland NMF3 (NM_A840_BORDER): pack one 128-byte TPL1 border-colour table entry from a float
 * RGBA colour, the Turnip tu6_pack_border_color layout (tu_util.h:400-471 in the pinned Mesa):
 * fp32[4], then the ui16/si16/fp16/rgb565/rgb5a1/rgba4/ui8/si8/rgb10a2/z24/srgb variants the
 * texture unit reads per format. Returns NM_EMIT_OK, or NM_EMIT_ERR_INVALID_ARGUMENT. */
NmEmitStatus nm_a830_pack_border_color_entry(const float rgba[4], uint32_t out_dwords[32]);

/* Compute exact Adreno 830 UBWC 5.0 macrotile + flag metadata layout (Mesa 85fda3b36405 fd6_layout.c). */
NmEmitStatus nm_a830_compute_ubwc5_layout(uint32_t width,
                                          uint32_t height,
                                          uint16_t pixel_format,
                                          uint32_t sample_count,
                                          uint32_t mip_levels,
                                          uint32_t layers,
                                          NmA830Ubwc5Layout *out_layout);

/* Pack a 64B A830 SSBO buffer descriptor (A8XX_TEX_MEMOBJ DESC_BUFFER, FMT6_16_UINT,
 * A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS per Elden turnip-r35b). */
NmEmitStatus nm_a830_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                            uint32_t out_dwords[16]);

/* Pack a 64B A830 UBO descriptor (A6XX_UBO_0/1 in words 0..1, words 2..15 zeroed). */
NmEmitStatus nm_a830_pack_ubo_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                         uint32_t out_dwords[16]);

/* Pack a 64B A830 texture/storage/UBWC5/YCbCr descriptor (A8XX_TEX_MEMOBJ_0..9). */
NmEmitStatus nm_a830_pack_texture_descriptor(const NmA830TextureDescParams *params,
                                             uint32_t out_dwords[16]);

/* Pack a 64B A830 texture descriptor with explicit channel swizzle and min_lod_clamp. */
NmEmitStatus nm_a830_pack_texture_descriptor_ex(const NmA830TextureDescParams *params,
                                                const uint8_t swizzle_rgba[4],
                                                float min_lod_clamp,
                                                uint32_t out_dwords[16]);

/* Pack a 16B A830 sampler descriptor (A8XX_TEX_SAMP_0..3) into a 64B bindless slot. */
NmEmitStatus nm_a830_pack_sampler_descriptor(const NmA830SamplerDescParams *params,
                                             uint32_t out_dwords[16]);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_DESCRIPTORS_A830_H */
