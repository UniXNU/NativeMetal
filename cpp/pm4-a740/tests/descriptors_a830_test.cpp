// SPDX-License-Identifier: BSD-2-Clause-Patent
// Unit tests for Adreno 830 (Gen8 / 0x44050001) 64-byte bindless descriptor packer.

#include "pm4_a740/descriptors_a830.h"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/ubwc_a830.h"

#include <cassert>
#include <cstdio>
#include <cstring>

namespace {

void test_ssbo_and_u8_buffer_descriptors() {
    uint32_t d[16] = {};

    // Unaligned (2B-aligned) SSBO VA with high 48-bit address: A8XX encodes byte VA directly.
    const uint64_t va = 0x0000123456789AB2ULL;
    assert(nm_a830_pack_buffer_descriptor(va, 100u, d) == NM_EMIT_OK);
    assert(d[0] == static_cast<uint32_t>(va & 0xFFFFFFFFULL));
    assert(d[1] == (A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>(va >> 32)) |
                    A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) |
                    A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(1u)));
    // 2B-aligned va -> ceil(100 / 2) = 50 elements.
    assert(d[2] == 50u);
    assert(d[3] == (A8XX_TEX_MEMOBJ_3_FMT(FMT6_16_UINT) |
                    A8XX_TEX_MEMOBJ_3_SWAP(WZYX) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_X(A8XX_SWIZ_X) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Y(A8XX_SWIZ_Y) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Z(A8XX_SWIZ_Z) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_W(A8XX_SWIZ_W)));
    assert(d[4] == A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR));
    // Verify ZERO A7XX SSBO emulation words (d[5..15] == 0).
    for (int i = 5; i < 16; ++i) {
        assert(d[i] == 0u);
    }

    // 4B-aligned VA rounds odd tail sizes up to 4B granularity (2 elements of 16-bit).
    const uint64_t va4 = 0x0000000100004000ULL;
    assert(nm_a830_pack_buffer_descriptor(va4, 5u, d) == NM_EMIT_OK);
    assert(d[2] == 4u); // ceil(5/4)*2 = 4 u16 elements = 8B

    // Clamping at A830 max elements (1 << 29) - 1.
    assert(nm_a830_pack_buffer_descriptor(va4, 0xFFFF0000ULL, d) == NM_EMIT_OK);
    assert(d[2] == NM_A830_MAX_BUFFER_ELEMENTS);

    // Odd VA fails alignment check on FMT6_16_UINT SSBO, succeeds on FMT6_8_UINT u8 buffer.
    assert(nm_a830_pack_buffer_descriptor(0x100000001ULL, 64u, d) == NM_EMIT_ERR_INVALID_ALIGNMENT);
    assert(nm_a830_pack_buffer_u8_descriptor(0x100000001ULL, 64u, d) == NM_EMIT_OK);
    assert(d[0] == 0x00000001u);
    assert(d[1] == (A8XX_TEX_MEMOBJ_1_BASE_HI(1u) |
                    A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) |
                    A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(1u)));
    assert(d[2] == 64u);
    assert((d[3] & A8XX_TEX_MEMOBJ_3_FMT__MASK) == A8XX_TEX_MEMOBJ_3_FMT(FMT6_8_UINT));
    assert(d[4] == A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR));

    // UBO matches A740 bit-for-bit.
    uint32_t ubo_a740[16] = {};
    uint32_t ubo_a830[16] = {};
    assert(nm_a740_pack_ubo_descriptor(0x100200000ULL, 256u, ubo_a740) == NM_EMIT_OK);
    assert(nm_a830_pack_ubo_descriptor(0x100200000ULL, 256u, ubo_a830) == NM_EMIT_OK);
    assert(std::memcmp(ubo_a740, ubo_a830, sizeof(ubo_a740)) == 0);
}

void test_texture_descriptors_and_ubwc_gate() {
    uint32_t d[16] = {};

    // 1. Standard 2D Linear RGBA8_UNORM_SRGB with mips + min_lod_clamp + custom swizzle.
    NmA740TextureDescParams p{};
    p.gpu_va = 0x0000000240000000ULL;
    p.width = 512u;
    p.height = 256u;
    p.depth_or_layers = 1u;
    p.stride_bytes = 2048u;
    p.mip_levels = 4u;
    p.sample_count = 1u;
    p.pixel_format = NM_FMT_BGRA8_UNORM_SRGB;
    p.layout = NM_LAYOUT_LINEAR;
    p.tex_type = NM_A740_TEX_2D;

    const uint8_t swiz[4] = {
        NM_A740_SWIZ_BLUE, NM_A740_SWIZ_GREEN, NM_A740_SWIZ_RED, NM_A740_SWIZ_ONE
    };
    assert(nm_a830_pack_texture_descriptor_ex(&p, swiz, 1.5f, d) == NM_EMIT_OK);
    assert(d[0] == A8XX_TEX_MEMOBJ_0_BASE_LO(0x40000000u));
    assert(d[1] == (A8XX_TEX_MEMOBJ_1_BASE_HI(2u) |
                    A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_2D) |
                    A8XX_TEX_MEMOBJ_1_DEPTH(1u)));
    assert(d[2] == (A8XX_TEX_MEMOBJ_2_WIDTH(512u) |
                    A8XX_TEX_MEMOBJ_2_HEIGHT(256u) |
                    A8XX_TEX_MEMOBJ_2_SAMPLES(MSAA_ONE)));
    assert(d[3] == (A8XX_TEX_MEMOBJ_3_FMT(FMT6_8_8_8_8_UNORM) |
                    A8XX_TEX_MEMOBJ_3_SWAP(WXYZ) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_X(A8XX_SWIZ_Z) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Y(A8XX_SWIZ_Y) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Z(A8XX_SWIZ_X) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_W(A8XX_SWIZ_ONE)));
    assert(d[4] == (A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR) | A8XX_TEX_MEMOBJ_4_SRGB));
    assert(d[5] == 0u);
    assert(d[6] == (A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET(2048u * 8u) |
                    A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET(0u) |
                    A8XX_TEX_MEMOBJ_6_MIPLVLS(3u)));
    assert((d[7] & A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET__MASK) != 0u);
    assert(d[8] == 0u);
    assert(d[9] == A8XX_TEX_MEMOBJ_9_MIN_LOD_CLAMP(1.5f));

    // 2. R8_UNORM default swizzle must map W -> A8XX_SWIZ_ONE (value 2, NOT A6XX_TEX_ONE=5!).
    NmA740TextureDescParams r8{};
    r8.gpu_va = 0x100000000ULL;
    r8.width = 64u;
    r8.height = 64u;
    r8.stride_bytes = 64u;
    r8.pixel_format = NM_FMT_R8_UNORM;
    r8.layout = NM_LAYOUT_LINEAR;
    r8.tex_type = NM_A740_TEX_2D;
    assert(nm_a830_pack_texture_descriptor(&r8, d) == NM_EMIT_OK);
    assert(((d[3] & A8XX_TEX_MEMOBJ_3_SWIZ_X__MASK) >> A8XX_TEX_MEMOBJ_3_SWIZ_X__SHIFT) == A8XX_SWIZ_X);
    assert(((d[3] & A8XX_TEX_MEMOBJ_3_SWIZ_W__MASK) >> A8XX_TEX_MEMOBJ_3_SWIZ_W__SHIFT) == A8XX_SWIZ_ONE);

    // 3. 3D Linear Texture sets MIN_ARRAY_SLIZE_OFFSET and DEPTH.
    NmA740TextureDescParams t3d{};
    t3d.gpu_va = 0x100000000ULL;
    t3d.width = 64u;
    t3d.height = 64u;
    t3d.depth_or_layers = 16u;
    t3d.stride_bytes = 256u;
    t3d.mip_levels = 3u;
    t3d.pixel_format = NM_FMT_RGBA8_UNORM;
    t3d.layout = NM_LAYOUT_LINEAR;
    t3d.tex_type = NM_A740_TEX_3D;
    assert(nm_a830_pack_texture_descriptor(&t3d, d) == NM_EMIT_OK);
    assert((d[1] & A8XX_TEX_MEMOBJ_1_TYPE__MASK) == A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_3D));
    assert((d[1] & A8XX_TEX_MEMOBJ_1_DEPTH__MASK) == A8XX_TEX_MEMOBJ_1_DEPTH(16u));
    assert((d[7] & A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET__MASK) != 0u);

    // 4. 2-plane YCbCr NV12 (420v) encodes BASE_U in d[4..5], UV_OFFSET in d[7], UV_PITCH in d[9].
    NmA740TextureDescParams nv12{};
    nv12.gpu_va = 0x100000000ULL;
    nv12.plane1_gpu_va = 0x100100000ULL;
    nv12.width = 1920u;
    nv12.height = 1080u;
    nv12.stride_bytes = 1920u;
    nv12.plane1_stride_bytes = 1920u;
    nv12.pixel_format = NM_FMT_YCBCR_420V;
    nv12.layout = NM_LAYOUT_LINEAR;
    nv12.tex_type = NM_A740_TEX_2D;
    nv12.chroma_midpoint_x = 1u;
    nv12.chroma_midpoint_y = 1u;
    assert(nm_a830_pack_texture_descriptor(&nv12, d) == NM_EMIT_OK);
    assert((d[4] & A8XX_TEX_MEMOBJ_4_BASE_U_LO__MASK) == A8XX_TEX_MEMOBJ_4_BASE_U_LO(0x00100000u));
    assert((d[5] & A8XX_TEX_MEMOBJ_5_BASE_U_HI__MASK) == A8XX_TEX_MEMOBJ_5_BASE_U_HI(1u));
    assert(d[7] == (A8XX_TEX_MEMOBJ_7_UV_OFFSET_H(0.25f) | A8XX_TEX_MEMOBJ_7_UV_OFFSET_V(0.25f)));
    assert(d[8] == 0u);
    assert(d[9] == A8XX_TEX_MEMOBJ_9_UV_PITCH(1920u));

    // 5. Typed texture buffer.
    NmA740TextureDescParams tb{};
    tb.gpu_va = 0x100000004ULL;
    tb.width = 1024u;
    tb.height = 1u;
    tb.pixel_format = NM_FMT_RGBA8_UNORM;
    tb.layout = NM_LAYOUT_LINEAR;
    tb.tex_type = NM_A740_TEX_BUFFER;
    assert(nm_a830_pack_texture_descriptor(&tb, d) == NM_EMIT_OK);
    assert(d[0] == 0x00000004u);
    assert(d[2] == 1024u);

    // 6. Phase 4B: Adreno 830 UBWC 5.0 A8XX_TEX_MEMOBJ packing (implicit BO, explicit flag_va,
    //    2D array, 3D single-mip, MSAA 4x, SNORM/RGB565, and strict format/dimension rejections).
    {
        NmA830Ubwc5Layout lay{};
        assert(nm_a830_compute_ubwc5_layout(512u, 256u, NM_FMT_BGRA8_UNORM_SRGB, 1u, 4u, 2u, &lay) ==
               NM_EMIT_OK);
        NmA740TextureDescParams ubwc{};
        ubwc.gpu_va = 0x0000000240000000ULL;
        ubwc.width = 512u;
        ubwc.height = 256u;
        ubwc.depth_or_layers = 2u;
        ubwc.stride_bytes = lay.pixel_pitch;
        ubwc.mip_levels = 4u;
        ubwc.sample_count = 1u;
        ubwc.pixel_format = NM_FMT_BGRA8_UNORM_SRGB;
        ubwc.layout = NM_LAYOUT_UBWC_4;
        ubwc.tex_type = NM_A740_TEX_2D_ARRAY;

        assert(nm_a830_pack_texture_descriptor(&ubwc, d) == NM_EMIT_OK);
        const uint64_t exp_px_va = ubwc.gpu_va + lay.pixel_offset;
        assert(d[0] == A8XX_TEX_MEMOBJ_0_BASE_LO(static_cast<uint32_t>(exp_px_va & 0xFFFFFFFFu)));
        assert(d[1] == (A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>(exp_px_va >> 32u)) |
                        A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_2D) |
                        A8XX_TEX_MEMOBJ_1_DEPTH(2u)));
        // #225.1: UBWC / TILE6_3 must ALWAYS use WZYX (never WXYZ even for BGRA8).
        assert((d[3] & A8XX_TEX_MEMOBJ_3_SWAP__MASK) == A8XX_TEX_MEMOBJ_3_SWAP(WZYX));
        // d[4]: TILE6_3 | SRGB | FLAG | TILE_ALL | FLAG_LO(bo_va)
        assert(d[4] == (A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_3) |
                        A8XX_TEX_MEMOBJ_4_SRGB |
                        A8XX_TEX_MEMOBJ_4_FLAG |
                        A8XX_TEX_MEMOBJ_4_TILE_ALL |
                        A8XX_TEX_MEMOBJ_4_FLAG_LO(static_cast<uint32_t>(ubwc.gpu_va & 0xFFFFFFFFu))));
        // d[5]: FLAG_HI | FLAG_BUFFER_PITCH
        assert(d[5] == (A8XX_TEX_MEMOBJ_5_FLAG_HI(static_cast<uint32_t>(ubwc.gpu_va >> 32u)) |
                        A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH(lay.flag_pitch)));
        // d[6]: TEX_LINE_OFFSET | MIN_LINE_OFFSET(pitchalign_rel) | MIPLVLS
        assert(d[6] == (A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET(lay.pixel_pitch * 8u) |
                        A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET(lay.pitchalign_rel) |
                        A8XX_TEX_MEMOBJ_6_MIPLVLS(3u)));
        // d[7]: ARRAY_SLICE_OFFSET(pixel_layer_size)
        assert(d[7] == A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET(lay.pixel_layer_size));
        // d[8]: FLAG_ARRAY_PITCH takes RAW bytes (shr=12, NO >> 2 like A7XX!) | LOGW | LOGH
        assert(d[8] == (A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH(lay.flag_layer_size) |
                        A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGW(lay.flag_logw) |
                        A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGH(lay.flag_logh)));

        // Explicit split-plane ubwc_flag_va (sub-mip / IOSurface external layout).
        NmA740TextureDescParams ex_ubwc = ubwc;
        ex_ubwc.gpu_va = 0x0000000300040000ULL; // direct pixel VA
        ex_ubwc.ubwc_flag_va = 0x0000000300000000ULL;
        ex_ubwc.ubwc_flag_pitch = lay.flag_pitch;
        ex_ubwc.ubwc_flag_array_pitch = lay.flag_layer_size;
        assert(nm_a830_pack_texture_descriptor(&ex_ubwc, d) == NM_EMIT_OK);
        assert(d[0] == A8XX_TEX_MEMOBJ_0_BASE_LO(0x00040000u));
        assert((d[4] & A8XX_TEX_MEMOBJ_4_FLAG_LO__MASK) == A8XX_TEX_MEMOBJ_4_FLAG_LO(0u));
        assert((d[5] & A8XX_TEX_MEMOBJ_5_FLAG_HI__MASK) == A8XX_TEX_MEMOBJ_5_FLAG_HI(3u));

        // 3D single-mip UBWC 5.0 sets MIN_ARRAY_SLIZE_OFFSET; 3D multi-mip UBWC rejected.
        NmA830Ubwc5Layout lay3d{};
        assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_RGBA8_UNORM, 1u, 1u, 8u, &lay3d) == NM_EMIT_OK);
        NmA740TextureDescParams u3d{};
        u3d.gpu_va = 0x100000000ULL;
        u3d.width = 64u;
        u3d.height = 64u;
        u3d.depth_or_layers = 8u;
        u3d.stride_bytes = lay3d.pixel_pitch;
        u3d.mip_levels = 1u;
        u3d.pixel_format = NM_FMT_RGBA8_UNORM;
        u3d.layout = NM_LAYOUT_UBWC_4;
        u3d.tex_type = NM_A740_TEX_3D;
        assert(nm_a830_pack_texture_descriptor(&u3d, d) == NM_EMIT_OK);
        assert((d[7] & A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET__MASK) ==
               A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET(lay3d.pixel_layer_size));
        u3d.mip_levels = 2u;
        assert(nm_a830_pack_texture_descriptor(&u3d, d) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        // A830 UBWC 5.0 supports SNORM + RGB565 + MSAA 4x; rejects 8bpp (R8/A8), width < 16, 1D.
        NmA830Ubwc5Layout lay_snorm{}, lay_565{}, lay_msaa{};
        assert(nm_a830_compute_ubwc5_layout(128u, 128u, NM_FMT_RGBA8_SNORM, 1u, 1u, 1u, &lay_snorm) == NM_EMIT_OK);
        assert(nm_a830_compute_ubwc5_layout(128u, 128u, NM_FMT_B5G6R5_UNORM, 1u, 1u, 1u, &lay_565) == NM_EMIT_OK);
        assert(nm_a830_compute_ubwc5_layout(128u, 128u, NM_FMT_RGBA16_FLOAT, 4u, 1u, 1u, &lay_msaa) == NM_EMIT_OK);

        NmA740TextureDescParams u_snorm{};
        u_snorm.gpu_va = 0x100000000ULL;
        u_snorm.width = 128u;
        u_snorm.height = 128u;
        u_snorm.stride_bytes = lay_snorm.pixel_pitch;
        u_snorm.pixel_format = NM_FMT_RGBA8_SNORM;
        u_snorm.layout = NM_LAYOUT_UBWC_4;
        u_snorm.tex_type = NM_A740_TEX_2D;
        assert(nm_a830_pack_texture_descriptor(&u_snorm, d) == NM_EMIT_OK);
        assert((d[4] & A8XX_TEX_MEMOBJ_4_FLAG) != 0u);

        NmA740TextureDescParams u_r8 = r8;
        u_r8.layout = NM_LAYOUT_UBWC_4;
        assert(nm_a830_pack_texture_descriptor(&u_r8, d) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        // Contract 7 (Phase 4): Public chip dispatcher routes valid A830 UBWC 5.0 textures
        // directly to nm_a830_pack_texture_descriptor_ex (word-for-word identical), while
        // ineligible formats (8bpp R8_UNORM) remain rejected.
        uint32_t d_ref[16] = {};
        assert(nm_a830_pack_texture_descriptor(&ubwc, d_ref) == NM_EMIT_OK);
        assert(nm_pack_texture_descriptor_for_chip(NM_ADRENO830_CHIP_ID, &ubwc, d) == NM_EMIT_OK);
        assert(std::memcmp(d, d_ref, sizeof(d)) == 0);
        assert(nm_pack_texture_descriptor_for_chip(NM_ADRENO830_CHIP_ID, &u_r8, d) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    // 7. Null texture descriptor.
    assert(nm_a830_pack_null_texture_descriptor(d) == NM_EMIT_OK);
    assert(d[0] == 0u);
    assert(d[1] == A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER));
    assert(d[2] == 0u);
    assert(d[3] == (A8XX_TEX_MEMOBJ_3_FMT(FMT6_8_8_8_8_UNORM) |
                    A8XX_TEX_MEMOBJ_3_SWAP(WZYX) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_X(A8XX_SWIZ_ZERO) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Y(A8XX_SWIZ_ZERO) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Z(A8XX_SWIZ_ZERO) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_W(A8XX_SWIZ_ZERO)));
    assert(d[4] == A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR));
}

void test_sampler_descriptor() {
    uint32_t d[16] = {};
    NmA740SamplerDescParams s{};
    s.min_filter = NM_A740_FILTER_LINEAR;
    s.mag_filter = NM_A740_FILTER_LINEAR;
    s.mip_filter = NM_A740_MIP_LINEAR;
    s.max_anisotropy = 8u;
    s.addr_s = NM_A740_ADDR_REPEAT;
    s.addr_t = NM_A740_ADDR_MIRROR_REPEAT;
    s.addr_r = NM_A740_ADDR_CLAMP_TO_BORDER;
    s.compare_enable = 1u;
    s.compare_func = NM_COMPARE_LESS_EQUAL;
    s.border_color = NM_A740_BORDER_OPAQUE_WHITE;
    s.chroma_linear = 1u;
    s.lod_min_clamp = 0.5f;
    s.lod_max_clamp = 12.0f;
    s.lod_bias = -1.0f;

    assert(nm_a830_pack_sampler_descriptor(&s, d) == NM_EMIT_OK);
    assert((d[0] & A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR) != 0u);
    assert((d[0] & A8XX_TEX_SAMP_0_MIPMAPING_DIS) == 0u);
    assert((d[0] & A8XX_TEX_SAMP_0_ANISO__MASK) == A8XX_TEX_SAMP_0_ANISO(A6XX_TEX_ANISO_8));
    assert((d[0] & A8XX_TEX_SAMP_0_XY_MAG__MASK) == A8XX_TEX_SAMP_0_XY_MAG(A6XX_TEX_ANISO));
    assert((d[0] & A8XX_TEX_SAMP_0_WRAP_S__MASK) == A8XX_TEX_SAMP_0_WRAP_S(A6XX_TEX_REPEAT));
    assert((d[1] & A8XX_TEX_SAMP_1_MAX_LOD__MASK) == A8XX_TEX_SAMP_1_MAX_LOD(12.0f));
    assert((d[1] & A8XX_TEX_SAMP_1_MIN_LOD__MASK) == A8XX_TEX_SAMP_1_MIN_LOD(0.5f));
    assert((d[1] & A8XX_TEX_SAMP_1_COMPARE_FUNC__MASK) == A8XX_TEX_SAMP_1_COMPARE_FUNC(FUNC_LEQUAL));
    // On A8XX, CHROMA_LINEAR moved to word 1 (not word 2!).
    assert((d[1] & A8XX_TEX_SAMP_1_CHROMA_LINEAR) != 0u);
    assert(d[2] == (A8XX_TEX_SAMP_2_FASTBORDERCOLOR(A6XX_BORDER_COLOR_1_1_1_1) |
                    A8XX_TEX_SAMP_2_FASTBORDERCOLOREN));
    for (int i = 3; i < 16; ++i) {
        assert(d[i] == 0u);
    }

    // MIP_NONE sets A8XX_TEX_SAMP_0_MIPMAPING_DIS and clamps max_lod to 0.
    s.mip_filter = NM_A740_MIP_NONE;
    s.unnormalized_coords = 1u;
    assert(nm_a830_pack_sampler_descriptor(&s, d) == NM_EMIT_OK);
    assert((d[0] & A8XX_TEX_SAMP_0_MIPMAPING_DIS) != 0u);
    assert((d[1] & A8XX_TEX_SAMP_1_MAX_LOD__MASK) == 0u);
    assert((d[1] & A8XX_TEX_SAMP_1_UNNORM_COORDS) != 0u);
}

void test_chip_dispatchers() {
    uint32_t d_a740[16] = {};
    uint32_t d_a750[16] = {};
    uint32_t d_a830[16] = {};
    uint32_t d_def[16] = {};

    const uint64_t buf_va = 0x100004000ULL;
    assert(nm_pack_buffer_descriptor_for_chip(NM_ADRENO740_CHIP_ID, buf_va, 256u, d_a740) == NM_EMIT_OK);
    assert(nm_pack_buffer_descriptor_for_chip(NM_ADRENO750_CHIP_ID, buf_va, 256u, d_a750) == NM_EMIT_OK);
    assert(nm_pack_buffer_descriptor_for_chip(0u, buf_va, 256u, d_def) == NM_EMIT_OK);
    assert(nm_pack_buffer_descriptor_for_chip(NM_ADRENO830_CHIP_ID, buf_va, 256u, d_a830) == NM_EMIT_OK);
    assert(std::memcmp(d_a740, d_a750, sizeof(d_a740)) == 0);
    assert(std::memcmp(d_a740, d_def, sizeof(d_a740)) == 0);
    // Gen8 layout differs completely from Gen7 (d[7]/d[11..12] SSBO emulation absent on A830).
    assert(std::memcmp(d_a740, d_a830, sizeof(d_a740)) != 0);
    assert(d_a740[11] == 0x00004000u && d_a740[12] == 1u);
    assert(d_a830[11] == 0u && d_a830[12] == 0u);
    assert(nm_pack_buffer_descriptor_for_chip(0xDEADBEEFu, buf_va, 256u, d_a830) ==
           NM_EMIT_ERR_INVALID_ARGUMENT);

    // Null descriptor dispatch.
    assert(nm_pack_null_texture_descriptor_for_chip(NM_ADRENO740_CHIP_ID, d_a740) == NM_EMIT_OK);
    assert(nm_pack_null_texture_descriptor_for_chip(NM_ADRENO830_CHIP_ID, d_a830) == NM_EMIT_OK);
    assert(std::memcmp(d_a740, d_a830, sizeof(d_a740)) != 0);
}

} // namespace

int main() {
    test_ssbo_and_u8_buffer_descriptors();
    test_texture_descriptors_and_ubwc_gate();
    test_sampler_descriptor();
    test_chip_dispatchers();
    std::printf("PASS: descriptors_a830_test (SSBO, u8, UBO, 2D/3D/YCbCr/TexBuf, UBWC gate, null, sampler, chip dispatch)\n");
    return 0;
}
