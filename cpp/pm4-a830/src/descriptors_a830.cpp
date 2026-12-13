// SPDX-License-Identifier: MIT
// Adreno 830 (0x44050000, Gen8 a8xx_gen1) 64-byte Bindless Descriptor Packer.
// Cross-checked word-for-word against Mesa 85fda3b36405 `fd6_view.cc` + `tu_sampler.cc`
// and Elden Turnip r35b A830 errata (`turnip-r35b-a830-errata-and-fixes.patch`).

#include "pm4_a830/descriptors_a830.h"
#include "pm4_a830/mesa_a830_regs.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace {

uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + (a - 1ULL)) & ~(a - 1ULL);
}

uint32_t log2_ceil_u32(uint32_t v) {
    if (v <= 1u) return 0u;
    uint32_t x = v - 1u;
    uint32_t l = 0u;
    while (x > 0u) {
        x >>= 1u;
        ++l;
    }
    return l;
}

uint32_t log2_exact_u32(uint32_t v) {
    uint32_t l = 0u;
    while (v > 1u) {
        v >>= 1u;
        ++l;
    }
    return l;
}

bool map_tex_format(uint16_t fmt, enum a6xx_format &hw_fmt, enum a3xx_color_swap &swap,
                    bool &srgb, bool &is_ycbcr_2plane) {
    swap = WZYX;
    srgb = false;
    is_ycbcr_2plane = false;
    switch (fmt) {
        case NM_FMT_A8_UNORM:               hw_fmt = FMT6_A8_UNORM; return true;
        case NM_FMT_R8_UNORM:               hw_fmt = FMT6_8_UNORM; return true;
        case NM_FMT_R8_SNORM:               hw_fmt = FMT6_8_SNORM; return true;
        case NM_FMT_R8_UINT:
        case NM_FMT_STENCIL8:               hw_fmt = FMT6_8_UINT; return true;
        case NM_FMT_R8_SINT:                hw_fmt = FMT6_8_SINT; return true;
        case NM_FMT_R16_UNORM:
        case NM_FMT_DEPTH16_UNORM:          hw_fmt = FMT6_16_UNORM; return true;
        case NM_FMT_R16_UINT:               hw_fmt = FMT6_16_UINT; return true;
        case NM_FMT_R16_SINT:               hw_fmt = FMT6_16_SINT; return true;
        case NM_FMT_R16_FLOAT:              hw_fmt = FMT6_16_FLOAT; return true;
        case NM_FMT_RG8_UNORM:              hw_fmt = FMT6_8_8_UNORM; return true;
        case NM_FMT_RG8_SNORM:              hw_fmt = FMT6_8_8_SNORM; return true;
        case NM_FMT_RG8_UINT:               hw_fmt = FMT6_8_8_UINT; return true;
        case NM_FMT_RG8_SINT:               hw_fmt = FMT6_8_8_SINT; return true;
        case NM_FMT_R32_UINT:               hw_fmt = FMT6_32_UINT; return true;
        case NM_FMT_R32_SINT:               hw_fmt = FMT6_32_SINT; return true;
        case NM_FMT_R32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8: hw_fmt = FMT6_32_FLOAT; return true;
        case NM_FMT_RG16_UNORM:             hw_fmt = FMT6_16_16_UNORM; return true;
        case NM_FMT_RG16_UINT:              hw_fmt = FMT6_16_16_UINT; return true;
        case NM_FMT_RG16_SINT:              hw_fmt = FMT6_16_16_SINT; return true;
        case NM_FMT_RG16_FLOAT:             hw_fmt = FMT6_16_16_FLOAT; return true;
        case NM_FMT_RGBA8_UNORM:            hw_fmt = FMT6_8_8_8_8_UNORM; return true;
        case NM_FMT_RGBA8_UNORM_SRGB:       hw_fmt = FMT6_8_8_8_8_UNORM; srgb = true; return true;
        case NM_FMT_RGBA8_SNORM:            hw_fmt = FMT6_8_8_8_8_SNORM; return true;
        case NM_FMT_RGBA8_UINT:             hw_fmt = FMT6_8_8_8_8_UINT; return true;
        case NM_FMT_RGBA8_SINT:             hw_fmt = FMT6_8_8_8_8_SINT; return true;
        case NM_FMT_BGRA8_UNORM:            hw_fmt = FMT6_8_8_8_8_UNORM; swap = WXYZ; return true;
        case NM_FMT_BGRA8_UNORM_SRGB:       hw_fmt = FMT6_8_8_8_8_UNORM; swap = WXYZ; srgb = true; return true;
        case NM_FMT_RGB10A2_UNORM:          hw_fmt = FMT6_10_10_10_2_UNORM; return true;
        case NM_FMT_BGR10A2_UNORM:          hw_fmt = FMT6_10_10_10_2_UNORM; swap = WXYZ; return true;
        case NM_FMT_RG11B10_FLOAT:          hw_fmt = FMT6_11_11_10_FLOAT; return true;
        case NM_FMT_RG32_UINT:              hw_fmt = FMT6_32_32_UINT; return true;
        case NM_FMT_RG32_SINT:              hw_fmt = FMT6_32_32_SINT; return true;
        case NM_FMT_RG32_FLOAT:             hw_fmt = FMT6_32_32_FLOAT; return true;
        case NM_FMT_RGBA16_UNORM:           hw_fmt = FMT6_16_16_16_16_UNORM; return true;
        case NM_FMT_RGBA16_UINT:            hw_fmt = FMT6_16_16_16_16_UINT; return true;
        case NM_FMT_RGBA16_SINT:            hw_fmt = FMT6_16_16_16_16_SINT; return true;
        case NM_FMT_RGBA16_FLOAT:           hw_fmt = FMT6_16_16_16_16_FLOAT; return true;
        case NM_FMT_RGBA32_UINT:            hw_fmt = FMT6_32_32_32_32_UINT; return true;
        case NM_FMT_RGBA32_SINT:            hw_fmt = FMT6_32_32_32_32_SINT; return true;
        case NM_FMT_RGBA32_FLOAT:           hw_fmt = FMT6_32_32_32_32_FLOAT; return true;
        case NM_FMT_YCBCR_420V:
        case NM_FMT_YCBCR_420F:
            hw_fmt = FMT6_R8_G8B8_2PLANE_420_UNORM;
            is_ycbcr_2plane = true;
            return true;
        case NM_FMT_YCBCR_P010:
            hw_fmt = FMT6_P010;
            is_ycbcr_2plane = true;
            return true;
        default:
            hw_fmt = FMT6_NONE;
            return false;
    }
}

uint32_t tex_format_cpp(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_A8_UNORM:
        case NM_FMT_R8_UNORM:
        case NM_FMT_R8_SNORM:
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_STENCIL8:               return 1u;
        case NM_FMT_R16_UNORM:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_R16_FLOAT:
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_SNORM:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_DEPTH16_UNORM:          return 2u;
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RG16_FLOAT:
        case NM_FMT_RGBA8_UNORM:
        case NM_FMT_RGBA8_UNORM_SRGB:
        case NM_FMT_RGBA8_SNORM:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_BGRA8_UNORM:
        case NM_FMT_BGRA8_UNORM_SRGB:
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_BGR10A2_UNORM:
        case NM_FMT_RG11B10_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8: return 4u;
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA16_FLOAT:           return 8u;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:           return 16u;
        default:                            return 0u;
    }
}

bool ubwc5_block_dims(uint32_t cpp_times_samples, uint32_t &bw, uint32_t &bh,
                      uint32_t &pitch_align, uint32_t &height_align) {
    // Mesa 85fda3b36405 fd6_layout.c fdl6_tile_alignment + ubwc_blockwidth table (A7xx/A8xx).
    switch (cpp_times_samples) {
        case 2u:
            bw = 16u; bh = 8u; pitch_align = 128u; height_align = 32u; return true;
        case 4u:
            bw = 16u; bh = 4u; pitch_align = 256u; height_align = 16u; return true;
        case 8u:
            bw = 8u;  bh = 4u; pitch_align = 256u; height_align = 16u; return true;
        case 16u:
            bw = 4u;  bh = 4u; pitch_align = 256u; height_align = 16u; return true;
        case 32u:
            bw = 4u;  bh = 2u; pitch_align = 256u; height_align = 16u; return true;
        case 64u:
            bw = 2u;  bh = 2u; pitch_align = 256u; height_align = 16u; return true;
        default:
            // Note: 1bpp (8-bit single-plane) UBWC disabled conservatively pending silicon quirk gate.
            return false;
    }
}

void format_default_swizzle_a8xx(uint16_t fmt, enum a8xx_tex_swiz base[4]) {
    base[0] = A8XX_SWIZ_X;
    base[1] = A8XX_SWIZ_Y;
    base[2] = A8XX_SWIZ_Z;
    base[3] = A8XX_SWIZ_W;
    switch (fmt) {
        case NM_FMT_R8_UNORM:
        case NM_FMT_R8_SNORM:
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_STENCIL8:
        case NM_FMT_R16_UNORM:
        case NM_FMT_DEPTH16_UNORM:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_R16_FLOAT:
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8:
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_SNORM:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RG16_FLOAT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RG11B10_FLOAT:
            base[3] = A8XX_SWIZ_ONE;
            break;
        default:
            break;
    }
}

bool map_swizzle_channel_a8xx(uint8_t swiz, const enum a8xx_tex_swiz base[4], int ch_idx,
                              enum a8xx_tex_swiz &out) {
    switch (swiz) {
        case NM_A830_SWIZ_DEFAULT: out = base[ch_idx]; return true;
        case NM_A830_SWIZ_ZERO:    out = A8XX_SWIZ_ZERO; return true;
        case NM_A830_SWIZ_ONE:     out = A8XX_SWIZ_ONE; return true;
        case NM_A830_SWIZ_RED:     out = base[0]; return true;
        case NM_A830_SWIZ_GREEN:   out = base[1]; return true;
        case NM_A830_SWIZ_BLUE:    out = base[2]; return true;
        case NM_A830_SWIZ_ALPHA:   out = base[3]; return true;
        default:                   return false;
    }
}

enum a6xx_tex_clamp map_addr_mode(uint32_t m) {
    switch (m) {
        case NM_A830_ADDR_REPEAT:          return A6XX_TEX_REPEAT;
        case NM_A830_ADDR_MIRROR_REPEAT:   return A6XX_TEX_MIRROR_REPEAT;
        case NM_A830_ADDR_CLAMP_TO_BORDER: return A6XX_TEX_CLAMP_TO_BORDER;
        case NM_A830_ADDR_MIRROR_CLAMP:    return A6XX_TEX_MIRROR_CLAMP;
        default:                           return A6XX_TEX_CLAMP_TO_EDGE;
    }
}

enum a6xx_tex_aniso map_aniso(uint32_t max_aniso) {
    if (max_aniso >= 16u) return A6XX_TEX_ANISO_16;
    if (max_aniso >= 8u)  return A6XX_TEX_ANISO_8;
    if (max_aniso >= 4u)  return A6XX_TEX_ANISO_4;
    if (max_aniso >= 2u)  return A6XX_TEX_ANISO_2;
    return A6XX_TEX_ANISO_1;
}

enum adreno_compare_func map_sampler_compare(uint32_t fn) {
    switch (fn) {
        case NM_COMPARE_NEVER:         return FUNC_NEVER;
        case NM_COMPARE_LESS:          return FUNC_LESS;
        case NM_COMPARE_EQUAL:         return FUNC_EQUAL;
        case NM_COMPARE_LESS_EQUAL:    return FUNC_LEQUAL;
        case NM_COMPARE_GREATER:       return FUNC_GREATER;
        case NM_COMPARE_NOT_EQUAL:     return FUNC_NOTEQUAL;
        case NM_COMPARE_GREATER_EQUAL: return FUNC_GEQUAL;
        default:                       return FUNC_ALWAYS;
    }
}

} // namespace

extern "C" {

NmEmitStatus nm_a830_compute_ubwc5_layout(uint32_t width,
                                          uint32_t height,
                                          uint16_t pixel_format,
                                          uint32_t sample_count,
                                          uint32_t mip_levels,
                                          uint32_t layers,
                                          NmA830Ubwc5Layout *out_layout) {
    if (!out_layout || width == 0 || height == 0 || width > 16384u || height > 16384u ||
        mip_levels == 0 || mip_levels > 15u || layers == 0 || layers > 2048u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t samples = sample_count ? sample_count : 1u;
    if (samples != 1u && samples != 2u && samples != 4u && samples != 8u) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    if (width < NM_A830_UBWC_MIN_WIDTH) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    const uint32_t cpp = tex_format_cpp(pixel_format);
    if (cpp == 0u) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    uint32_t bw = 0u, bh = 0u, pitch_align = 0u, height_align = 0u;
    if (!ubwc5_block_dims(cpp * samples, bw, bh, pitch_align, height_align)) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }

    std::memset(out_layout, 0, sizeof(*out_layout));
    const uint32_t pixel_pitch = align_up_u32(width * cpp * samples, pitch_align);
    const uint32_t pixel_h_aligned = align_up_u32(height, height_align);

    uint64_t pixel_layer = 0ULL;
    uint64_t flag_layer = 0ULL;
    uint32_t flag_pitch0 = 0u;
    uint32_t flag_h0 = 0u;
    for (uint32_t lvl = 0u; lvl < mip_levels; ++lvl) {
        const uint32_t w_l = std::max<uint32_t>(1u, width >> lvl);
        const uint32_t h_l = std::max<uint32_t>(1u, height >> lvl);
        const uint32_t p_l = align_up_u32(w_l * cpp * samples, pitch_align);
        const uint32_t ha_l = align_up_u32(h_l, height_align);
        pixel_layer += align_up_u64(static_cast<uint64_t>(p_l) * ha_l, 4096ULL);

        const uint32_t blocks_w = (w_l + bw - 1u) / bw;
        const uint32_t blocks_h = (h_l + bh - 1u) / bh;
        const uint32_t fp_l = align_up_u32(blocks_w, NM_A830_UBWC_FLAG_PITCH_ALIGN);
        const uint32_t fh_l = align_up_u32(blocks_h, NM_A830_UBWC_FLAG_HEIGHT_ALIGN);
        if (lvl == 0u) {
            flag_pitch0 = fp_l;
            flag_h0 = fh_l;
        }
        flag_layer += static_cast<uint64_t>(fp_l) * fh_l;
    }

    const uint64_t flag_layer_aligned = align_up_u64(flag_layer, NM_A830_UBWC_FLAG_PLANE_ALIGN);
    const uint64_t pixel_layer_aligned = align_up_u64(pixel_layer, 4096ULL);
    if (flag_layer_aligned > 0x07FFF000ULL || pixel_layer_aligned > 0x7FFFF000ULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    const uint64_t flag_total = flag_layer_aligned * layers;
    const uint64_t pixel_total = pixel_layer_aligned * layers;

    out_layout->block_width = bw;
    out_layout->block_height = bh;
    out_layout->cpp = cpp;
    out_layout->pitchalign_shift = log2_exact_u32(pitch_align);
    out_layout->pixel_pitch = pixel_pitch;
    out_layout->pixel_height_aligned = pixel_h_aligned;
    out_layout->pixel_layer_size = static_cast<uint32_t>(pixel_layer_aligned);
    out_layout->pixel_offset = flag_total;
    out_layout->flag_pitch = flag_pitch0;
    out_layout->flag_height_aligned = flag_h0;
    out_layout->flag_layer_size = static_cast<uint32_t>(flag_layer_aligned);
    out_layout->flag_total_bytes = flag_total;
    out_layout->flag_logw = log2_ceil_u32((width + bw - 1u) / bw);
    out_layout->flag_logh = log2_ceil_u32((height + bh - 1u) / bh);
    out_layout->total_bo_bytes = flag_total + pixel_total;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                            uint32_t out_dwords[16]) {
    if (!out_dwords || gpu_va == 0 || size_bytes == 0 || size_bytes > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((gpu_va & 0x1ULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }

    std::memset(out_dwords, 0, NM_A830_BINDLESS_DESC_BYTES);

    // Match Mesa 85fda3b36405 fd6_view.cc:626-639 + Elden turnip-r35b DESC_BUFFER fix:
    // Gen8 supports arbitrary element-aligned VA in INSTANCE_DESC_BASE_LO/HI and encodes
    // full 32-bit element count directly in A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS(elements).
    // Like A740, primary SSBO uses FMT6_16_UINT (elem_size=2) with 4B tail rounding on 4B VAs.
    constexpr uint32_t kElemSize = 2u;
    const uint64_t raw_elems = ((gpu_va & 3ULL) == 0ULL)
        ? (((size_bytes + 3ULL) / 4ULL) * 2ULL)
        : ((size_bytes + 1ULL) / kElemSize);
    const uint32_t elements = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::min<uint64_t>(raw_elems, UINT32_MAX)));

    out_dwords[0] = A8XX_TEX_MEMOBJ_0_INSTANCE_DESC_BASE_LO(static_cast<uint32_t>(gpu_va & 0xFFFFFFFFULL));
    out_dwords[1] = A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((gpu_va >> 32u) & 0x1FFFFULL)) |
                    A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) |
                    A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(1u);
    out_dwords[2] = A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS(elements);
    // Mesa 85fda3b36405 fdl6_buffer_view_init<A8XX> with the arguments turnip
    // passes for VK_DESCRIPTOR_TYPE_STORAGE_BUFFER (tu_descriptor_set.cc:1164):
    //   format = PIPE_FORMAT_R16_UINT, swiz = tu_swiz(X, Y, Z, W), struct_size_texels = 1.
    // fdl6_format_swiz(R16_UINT) is identity, so fdl6_texswiz() yields
    // A8XX_SWIZ_X/Y/Z/W. (The old gallium fd6_view.cc path used
    // (X, ZERO, ZERO, ONE); that is NOT what the pinned turnip emits.)
    out_dwords[3] = A8XX_TEX_MEMOBJ_3_FMT(FMT6_16_UINT) |
                    A8XX_TEX_MEMOBJ_3_SWAP(WZYX) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_X(A8XX_SWIZ_X) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Y(A8XX_SWIZ_Y) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Z(A8XX_SWIZ_Z) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_W(A8XX_SWIZ_W);
    out_dwords[4] = A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR);
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_pack_ubo_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                         uint32_t out_dwords[16]) {
    if (!out_dwords || gpu_va == 0 || size_bytes == 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((gpu_va & 0xFULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    std::memset(out_dwords, 0, NM_A830_BINDLESS_DESC_BYTES);
    uint64_t vec4s = (size_bytes + 15ULL) / 16ULL;
    if (vec4s > 0x7FFFULL) {
        vec4s = 0x7FFFULL;
    }
    out_dwords[0] = A6XX_UBO_0_BASE_LO(static_cast<uint32_t>(gpu_va & 0xFFFFFFFFULL));
    out_dwords[1] = A6XX_UBO_1_BASE_HI(static_cast<uint32_t>((gpu_va >> 32u) & 0x1FFFFULL)) |
                    A6XX_UBO_1_SIZE(static_cast<uint32_t>(vec4s));
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_pack_texture_descriptor(const NmA830TextureDescParams *params,
                                             uint32_t out_dwords[16]) {
    return nm_a830_pack_texture_descriptor_ex(params, nullptr, 0.0f, out_dwords);
}

NmEmitStatus nm_a830_pack_texture_descriptor_ex(const NmA830TextureDescParams *params,
                                                const uint8_t swizzle_rgba[4],
                                                float min_lod_clamp,
                                                uint32_t out_dwords[16]) {
    if (!params || !out_dwords || params->width == 0 || params->height == 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    // GMEM texture reads (TILE6_2) pass raw gmem_offset (which may legitimately be 0!).
    if (!params->is_gmem_tile_read && params->gpu_va == 0ULL) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    enum a8xx_tex_swiz base_swiz[4];
    format_default_swizzle_a8xx(params->pixel_format, base_swiz);
    enum a8xx_tex_swiz swiz_x = base_swiz[0];
    enum a8xx_tex_swiz swiz_y = base_swiz[1];
    enum a8xx_tex_swiz swiz_z = base_swiz[2];
    enum a8xx_tex_swiz swiz_w = base_swiz[3];
    if (swizzle_rgba) {
        if (!map_swizzle_channel_a8xx(swizzle_rgba[0], base_swiz, 0, swiz_x) ||
            !map_swizzle_channel_a8xx(swizzle_rgba[1], base_swiz, 1, swiz_y) ||
            !map_swizzle_channel_a8xx(swizzle_rgba[2], base_swiz, 2, swiz_z) ||
            !map_swizzle_channel_a8xx(swizzle_rgba[3], base_swiz, 3, swiz_w)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }

    enum a6xx_format hw_fmt = FMT6_NONE;
    enum a3xx_color_swap swap = WZYX;
    bool srgb = false;
    bool is_ycbcr_2plane = false;
    if (!map_tex_format(params->pixel_format, hw_fmt, swap, srgb, is_ycbcr_2plane)) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }

    // Typed texture buffer (A8XX_TEX_MEMOBJ DESC_BUFFER with native 29-bit NUM_ELEMENTS)
    if (params->tex_type == NM_A830_TEX_BUFFER) {
        const uint32_t elem_size = tex_format_cpp(params->pixel_format);
        const uint32_t samples = params->sample_count ? params->sample_count : 1u;
        const uint32_t mips = params->mip_levels ? params->mip_levels : 1u;
        if (is_ycbcr_2plane || elem_size == 0u || params->layout != NM_LAYOUT_LINEAR ||
            samples > 1u || mips > 1u) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        if ((params->gpu_va % elem_size) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint32_t elements = params->width;
        if (elements == 0u || elements > ((1u << 29u) - 1u)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        std::memset(out_dwords, 0, NM_A830_BINDLESS_DESC_BYTES);
        out_dwords[0] = A8XX_TEX_MEMOBJ_0_INSTANCE_DESC_BASE_LO(static_cast<uint32_t>(params->gpu_va & 0xFFFFFFFFULL));
        out_dwords[1] = A8XX_TEX_MEMOBJ_1_INSTANCE_DESC_BASE_HI(static_cast<uint32_t>((params->gpu_va >> 32u) & 0x1FFFFULL)) |
                        A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) |
                        A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(1u);
        out_dwords[2] = A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS(elements);
        out_dwords[3] = A8XX_TEX_MEMOBJ_3_FMT(hw_fmt) |
                        A8XX_TEX_MEMOBJ_3_SWAP(swap) |
                        A8XX_TEX_MEMOBJ_3_SWIZ_X(swiz_x) |
                        A8XX_TEX_MEMOBJ_3_SWIZ_Y(swiz_y) |
                        A8XX_TEX_MEMOBJ_3_SWIZ_Z(swiz_z) |
                        A8XX_TEX_MEMOBJ_3_SWIZ_W(swiz_w);
        out_dwords[4] = A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR) |
                        (srgb ? A8XX_TEX_MEMOBJ_4_SRGB : 0u);
        return NM_EMIT_OK;
    }

    if (params->layout != NM_LAYOUT_LINEAR &&
        params->layout != NM_LAYOUT_TILED_6_3 &&
        params->layout != NM_LAYOUT_UBWC_4 &&
        params->layout != NM_LAYOUT_GMEM) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    if ((params->gpu_va & 0x3FULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (params->width > 16384u || params->height > 16384u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (params->stride_bytes == 0u || (params->stride_bytes & 0x3Fu) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    // A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET is 24 bits in BITS (`pitch_bytes * 8`).
    if (static_cast<uint64_t>(params->stride_bytes) * 8ULL > 0x00FFFFFFULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    enum a6xx_tex_type hw_type = A6XX_TEX_2D;
    switch (params->tex_type) {
        case NM_A830_TEX_1D:       hw_type = A6XX_TEX_1D; break;
        case NM_A830_TEX_2D:
        case NM_A830_TEX_2D_ARRAY:
        case NM_A830_TEX_2D_MS:    hw_type = A6XX_TEX_2D; break;
        case NM_A830_TEX_CUBE:     hw_type = A6XX_TEX_CUBE; break;
        case NM_A830_TEX_3D:       hw_type = A6XX_TEX_3D; break;
        default:                   return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    const uint32_t samples = params->sample_count ? params->sample_count : 1u;
    enum a3xx_msaa_samples msaa = MSAA_ONE;
    switch (samples) {
        case 1u: msaa = MSAA_ONE; break;
        case 2u: msaa = MSAA_TWO; break;
        case 4u: msaa = MSAA_FOUR; break;
        case 8u: msaa = MSAA_EIGHT; break;
        default: return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }

    const uint32_t mips = params->mip_levels ? params->mip_levels : 1u;
    if (mips > 15u || (is_ycbcr_2plane && mips > 1u)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    const uint32_t total_layers = params->depth_or_layers ? params->depth_or_layers : 1u;
    uint32_t depth = total_layers;
    if (params->tex_type == NM_A830_TEX_CUBE) {
        if ((depth % 6u) != 0u) return NM_EMIT_ERR_INVALID_ARGUMENT;
        depth /= 6u;
    }
    if (depth == 0u || depth > 2048u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    const bool is_ubwc = (params->layout == NM_LAYOUT_UBWC_4);
    const bool is_tiled63 = (params->layout == NM_LAYOUT_TILED_6_3);
    const bool is_gmem = (params->layout == NM_LAYOUT_GMEM || params->is_gmem_tile_read != 0u);

    enum a6xx_tile_mode tile_mode = TILE6_LINEAR;
    if (is_gmem) tile_mode = TILE6_2;
    else if (is_ubwc || is_tiled63) tile_mode = TILE6_3;

    // Mesa fd6_format_table.c: CCU/TPL1 tiled surfaces ALWAYS use WZYX (never WXYZ).
    const enum a3xx_color_swap eff_swap = (tile_mode != TILE6_LINEAR) ? WZYX : swap;

    NmA830Ubwc5Layout ubwc{};
    uint64_t pixel_va = params->gpu_va;
    uint32_t pitchalign_shift = 6u; // 64B default => MIN_LINE_OFFSET = 0

    if (is_ycbcr_2plane) {
        if (params->plane1_gpu_va == 0ULL || (params->plane1_gpu_va & 0x3FULL) != 0ULL ||
            params->plane1_stride_bytes == 0u || (params->plane1_stride_bytes & 0x3Fu) != 0u) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        if ((params->plane2_gpu_va & 0x3FULL) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        if (params->tex_type == NM_A830_TEX_3D) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }

        // Exact Mesa 85fda3b36405 + Elden turnip-r35b DESC_MULTI_PLANE layout:
        //   dw0..1: BASE_Y (0x3f aligned), TYPE (DEPTH omitted on multi-plane!)
        //   dw2:    WIDTH | HEIGHT
        //   dw3:    FMT | SWAP | SWIZ_{X,Y,Z,W}
        //   dw4:    TILE_MODE | (FLAG if UBWC) | SRGB | BASE_U_LO (TILE_ALL explicitly CLEARED!)
        //   dw5:    BASE_U_HI | (FLAG_BUFFER_PITCH if UBWC) | MUTABLEEN
        //   dw6:    TEX_LINE_OFFSET(y_pitch * 8) | MIPLVLS(0)
        //   dw7:    UV_OFFSET_H | UV_OFFSET_V
        //   dw8:    BASE_V_LO
        //   dw9:    BASE_V_HI | UV_PITCH(uv_pitch)
        std::memset(out_dwords, 0, NM_A830_BINDLESS_DESC_BYTES);
        out_dwords[0] = A8XX_TEX_MEMOBJ_0_BASE_LO(static_cast<uint32_t>(params->gpu_va & 0xFFFFFFFFULL));
        out_dwords[1] = A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((params->gpu_va >> 32u) & 0x1FFFFULL)) |
                        A8XX_TEX_MEMOBJ_1_TYPE(hw_type);
        out_dwords[2] = A8XX_TEX_MEMOBJ_2_WIDTH(params->width) |
                        A8XX_TEX_MEMOBJ_2_HEIGHT(params->height);
        out_dwords[3] = A8XX_TEX_MEMOBJ_3_FMT(hw_fmt) |
                        A8XX_TEX_MEMOBJ_3_SWAP(eff_swap) |
                        A8XX_TEX_MEMOBJ_3_SWIZ_X(swiz_x) |
                        A8XX_TEX_MEMOBJ_3_SWIZ_Y(swiz_y) |
                        A8XX_TEX_MEMOBJ_3_SWIZ_Z(swiz_z) |
                        A8XX_TEX_MEMOBJ_3_SWIZ_W(swiz_w);
        out_dwords[4] = A8XX_TEX_MEMOBJ_4_TILE_MODE(tile_mode) |
                        (is_ubwc ? A8XX_TEX_MEMOBJ_4_FLAG : 0u) |
                        (srgb ? A8XX_TEX_MEMOBJ_4_SRGB : 0u) |
                        A8XX_TEX_MEMOBJ_4_BASE_U_LO(static_cast<uint32_t>(params->plane1_gpu_va & 0xFFFFFFFFULL));
        out_dwords[5] = A8XX_TEX_MEMOBJ_5_BASE_U_HI(static_cast<uint32_t>((params->plane1_gpu_va >> 32u) & 0x1FFFFULL)) |
                        (params->is_mutable ? A8XX_TEX_MEMOBJ_5_MUTABLEEN : 0u);
        if (is_ubwc) {
            const uint32_t y_flag_pitch = align_up_u32((params->width + 31u) / 32u, NM_A830_UBWC_FLAG_PITCH_ALIGN);
            out_dwords[5] |= A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH(y_flag_pitch);
        }
        out_dwords[6] = A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET(params->stride_bytes * 8u) |
                        A8XX_TEX_MEMOBJ_6_MIPLVLS(0u);
        out_dwords[7] = A8XX_TEX_MEMOBJ_7_UV_OFFSET_H(params->chroma_midpoint_x ? 0.5f : 0.0f) |
                        A8XX_TEX_MEMOBJ_7_UV_OFFSET_V(params->chroma_midpoint_y ? 0.5f : 0.0f);
        out_dwords[8] = A8XX_TEX_MEMOBJ_8_BASE_V_LO(static_cast<uint32_t>(params->plane2_gpu_va & 0xFFFFFFFFULL));
        out_dwords[9] = A8XX_TEX_MEMOBJ_9_BASE_V_HI(static_cast<uint32_t>((params->plane2_gpu_va >> 32u) & 0x1FFFFULL)) |
                        A8XX_TEX_MEMOBJ_9_UV_PITCH(params->plane1_stride_bytes);
        return NM_EMIT_OK;
    }

    if (is_ubwc) {
        if ((params->gpu_va & 0xFFFULL) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        NmEmitStatus ust = nm_a830_compute_ubwc5_layout(
            params->width, params->height, params->pixel_format, samples, mips, total_layers, &ubwc);
        if (ust != NM_EMIT_OK) return ust;
        if (params->stride_bytes != ubwc.pixel_pitch) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        pixel_va = params->gpu_va + ubwc.pixel_offset;
        pitchalign_shift = ubwc.pitchalign_shift;
    } else if (is_tiled63) {
        if ((params->gpu_va & 0xFFFULL) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint32_t cpp = tex_format_cpp(params->pixel_format);
        uint32_t bw = 0u, bh = 0u, pa = 256u, ha = 16u;
        if (ubwc5_block_dims(cpp * samples, bw, bh, pa, ha)) {
            pitchalign_shift = log2_exact_u32(pa);
        }
    }

    uint32_t array_pitch = params->array_pitch_bytes;
    if (array_pitch != 0u && (array_pitch & 0xFFFu) != 0u) {
        if (!is_ubwc && !is_tiled63 && total_layers <= 1u &&
            params->tex_type != NM_A830_TEX_3D && params->tex_type != NM_A830_TEX_CUBE) {
            array_pitch = 0u;
        } else {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
    }
    if (array_pitch == 0u) {
        if (is_ubwc) {
            array_pitch = ubwc.pixel_layer_size;
        } else {
            const uint64_t def_ap = align_up_u64(
                static_cast<uint64_t>(params->stride_bytes) * params->height, 4096ULL);
            array_pitch = static_cast<uint32_t>(std::min<uint64_t>(def_ap, 0x7FFFF000ULL));
        }
    }

    const bool is_depth_stencil =
        (params->pixel_format == NM_FMT_DEPTH16_UNORM ||
         params->pixel_format == NM_FMT_DEPTH32_FLOAT ||
         params->pixel_format == NM_FMT_STENCIL8 ||
         params->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8);

    std::memset(out_dwords, 0, NM_A830_BINDLESS_DESC_BYTES);
    out_dwords[0] = A8XX_TEX_MEMOBJ_0_BASE_LO(static_cast<uint32_t>(pixel_va & 0xFFFFFFFFULL));
    out_dwords[1] = A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((pixel_va >> 32u) & 0x1FFFFULL)) |
                    A8XX_TEX_MEMOBJ_1_TYPE(hw_type) |
                    A8XX_TEX_MEMOBJ_1_DEPTH(depth);
    out_dwords[2] = A8XX_TEX_MEMOBJ_2_WIDTH(params->width) |
                    A8XX_TEX_MEMOBJ_2_HEIGHT(params->height) |
                    A8XX_TEX_MEMOBJ_2_SAMPLES(msaa);
    out_dwords[3] = A8XX_TEX_MEMOBJ_3_FMT(hw_fmt) |
                    A8XX_TEX_MEMOBJ_3_SWAP(eff_swap) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_X(swiz_x) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Y(swiz_y) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_Z(swiz_z) |
                    A8XX_TEX_MEMOBJ_3_SWIZ_W(swiz_w);
    out_dwords[4] = A8XX_TEX_MEMOBJ_4_TILE_MODE(tile_mode) |
                    ((is_depth_stencil && (is_ubwc || is_tiled63)) ? A8XX_TEX_MEMOBJ_4_TILE_ALL : 0u) |
                    (srgb ? A8XX_TEX_MEMOBJ_4_SRGB : 0u);
    out_dwords[5] = (params->is_mutable ? A8XX_TEX_MEMOBJ_5_MUTABLEEN : 0u);
    out_dwords[6] = A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET(params->stride_bytes * 8u) |
                    A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET(pitchalign_shift >= 6u ? (pitchalign_shift - 6u) : 0u) |
                    A8XX_TEX_MEMOBJ_6_MIPLVLS(mips - 1u);
    out_dwords[7] = A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET(array_pitch);

    if (is_ubwc) {
        const uint64_t flag_va = params->gpu_va;
        out_dwords[4] |= A8XX_TEX_MEMOBJ_4_FLAG |
                         A8XX_TEX_MEMOBJ_4_FLAG_LO(static_cast<uint32_t>(flag_va & 0xFFFFFFFFULL));
        out_dwords[5] |= A8XX_TEX_MEMOBJ_5_FLAG_HI(static_cast<uint32_t>((flag_va >> 32u) & 0x1FFFFULL)) |
                         A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH(ubwc.flag_pitch);
        out_dwords[8] = A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH(ubwc.flag_layer_size) |
                        A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGW(ubwc.flag_logw) |
                        A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGH(ubwc.flag_logh);
    }

    const float clamped_lod = std::clamp(min_lod_clamp, 0.0f, 15.996f);
    out_dwords[9] = A8XX_TEX_MEMOBJ_9_MIN_LOD_CLAMP(clamped_lod);
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_pack_sampler_descriptor(const NmA830SamplerDescParams *params,
                                             uint32_t out_dwords[16]) {
    if (!params || !out_dwords) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    std::memset(out_dwords, 0, NM_A830_BINDLESS_DESC_BYTES);

    const enum a6xx_tex_aniso aniso = map_aniso(params->max_anisotropy);
    const bool use_aniso = (aniso != A6XX_TEX_ANISO_1);
    const enum a6xx_tex_filter mag =
        (params->mag_filter == NM_A830_FILTER_LINEAR)
            ? (use_aniso ? A6XX_TEX_ANISO : A6XX_TEX_LINEAR)
            : A6XX_TEX_NEAREST;
    const enum a6xx_tex_filter min =
        (params->min_filter == NM_A830_FILTER_LINEAR)
            ? (use_aniso ? A6XX_TEX_ANISO : A6XX_TEX_LINEAR)
            : A6XX_TEX_NEAREST;
    const bool mip_linear = (params->mip_filter == NM_A830_MIP_LINEAR);
    const bool mip_none = (params->mip_filter == NM_A830_MIP_NONE);

    const float min_lod = std::clamp(params->lod_min_clamp, 0.0f, 15.996f);
    const float max_lod = mip_none ? 0.0f : std::clamp(params->lod_max_clamp, min_lod, 15.996f);
    const float lod_bias = std::clamp(params->lod_bias, -16.0f, 15.996f);

    enum a6xx_fast_border_color fast_bc = A6XX_BORDER_COLOR_0_0_0_0;
    switch (params->border_color) {
        case NM_A830_BORDER_OPAQUE_BLACK: fast_bc = A6XX_BORDER_COLOR_0_0_0_1; break;
        case NM_A830_BORDER_OPAQUE_WHITE: fast_bc = A6XX_BORDER_COLOR_1_1_1_1; break;
        default:                          fast_bc = A6XX_BORDER_COLOR_0_0_0_0; break;
    }

    // Exact match to Mesa 85fda3b36405 tu_sampler.cc (CHIP >= A8XX):
    out_dwords[0] =
        (mip_linear ? A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR : 0u) |
        (mip_none ? A8XX_TEX_SAMP_0_MIPMAPING_DIS : 0u) |
        A8XX_TEX_SAMP_0_XY_MAG(mag) |
        A8XX_TEX_SAMP_0_XY_MIN(min) |
        A8XX_TEX_SAMP_0_WRAP_S(map_addr_mode(params->addr_s)) |
        A8XX_TEX_SAMP_0_WRAP_T(map_addr_mode(params->addr_t)) |
        A8XX_TEX_SAMP_0_WRAP_R(map_addr_mode(params->addr_r)) |
        A8XX_TEX_SAMP_0_LOD_BIAS(lod_bias) |
        A8XX_TEX_SAMP_0_ANISO(aniso);
    out_dwords[1] =
        A8XX_TEX_SAMP_1_MAX_LOD(max_lod) |
        A8XX_TEX_SAMP_1_MIN_LOD(min_lod) |
        (params->compare_enable ? A8XX_TEX_SAMP_1_COMPARE_FUNC(map_sampler_compare(params->compare_func)) : 0u) |
        (params->chroma_linear ? A8XX_TEX_SAMP_1_CHROMA_LINEAR : 0u) |
        (params->unnormalized_coords ? A8XX_TEX_SAMP_1_UNNORM_COORDS : 0u);
    // iceland NMF3 (NM_A840_BORDER): a custom colour selects its TPL1 table slot
    // (BCOLOR = slot + TU_BORDER_COLOR_BUILTIN, tu_sampler.cc:85) with the fast path off,
    // exactly as Turnip packs VK custom border colours. Without it the word is unchanged.
    if (params->border_custom != 0u) {
        out_dwords[2] = A8XX_TEX_SAMP_2_BCOLOR(params->border_index + 6u);
    } else {
        out_dwords[2] =
            A8XX_TEX_SAMP_2_FASTBORDERCOLOREN |
            A8XX_TEX_SAMP_2_FASTBORDERCOLOR(fast_bc);
    }
    out_dwords[3] = 0u;
    return NM_EMIT_OK;
}

namespace {

uint16_t pack_unorm16(float v) {
    const float c = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint16_t>(c * 65535.0f + 0.5f);
}

uint16_t pack_snorm16(float v) {
    const float c = std::clamp(v, -1.0f, 1.0f);
    const int32_t s = static_cast<int32_t>(c * 32767.0f + (c >= 0.0f ? 0.5f : -0.5f));
    return static_cast<uint16_t>(static_cast<int16_t>(s));
}

uint16_t pack_fp16(float v) {
    // IEEE binary16, round to nearest even (Mesa util_format_r16g16b16a16_float pack).
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    int exp = static_cast<int>((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half & 1u) != 0u)) half += 1u;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half_mant = mant >> 13u;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0u)) {
        half_mant += 1u;
        if (half_mant >= 0x400u) {
            half_mant = 0u;
            exp += 1;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | half_mant);
}

uint32_t pack_unorm_n(float v, float maxv) {
    const float c = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint32_t>(c * maxv + 0.5f);
}

} // namespace

NmEmitStatus nm_a830_pack_border_color_entry(const float rgba[4], uint32_t out_dwords[32]) {
    if (!rgba || !out_dwords) return NM_EMIT_ERR_INVALID_ARGUMENT;
    std::memset(out_dwords, 0, 32u * sizeof(uint32_t));
    // Entry layout (Mesa tu_util.h bcolor_entry): fp32[4] at 0, ui16/si16/fp16 at 16/24/32,
    // rgb565/rgb5a1/rgba4 at 40/42/44, ui8 at 48, si8 at 52, rgb10a2 at 56, z24 at 60,
    // srgb (r16g16b16a16_float) at 64. Offsets in bytes.
    uint8_t *b = reinterpret_cast<uint8_t *>(out_dwords);
    std::memcpy(b, rgba, 4u * sizeof(float));
    const auto put16 = [&](size_t off, uint16_t v) { std::memcpy(b + off, &v, sizeof(v)); };
    const auto put32 = [&](size_t off, uint32_t v) { std::memcpy(b + off, &v, sizeof(v)); };
    put16(16, pack_unorm16(rgba[0])); put16(18, pack_unorm16(rgba[1]));
    put16(20, pack_unorm16(rgba[2])); put16(22, pack_unorm16(rgba[3]));
    put16(24, pack_snorm16(rgba[0])); put16(26, pack_snorm16(rgba[1]));
    put16(28, pack_snorm16(rgba[2])); put16(30, pack_snorm16(rgba[3]));
    put16(32, pack_fp16(rgba[0])); put16(34, pack_fp16(rgba[1]));
    put16(36, pack_fp16(rgba[2])); put16(38, pack_fp16(rgba[3]));
    put16(40, static_cast<uint16_t>((pack_unorm_n(rgba[0], 31.0f) << 11u) |
                                    (pack_unorm_n(rgba[1], 63.0f) << 5u) |
                                    pack_unorm_n(rgba[2], 31.0f)));
    put16(42, static_cast<uint16_t>((pack_unorm_n(rgba[0], 31.0f) << 10u) |
                                    (pack_unorm_n(rgba[1], 31.0f) << 5u) |
                                    (pack_unorm_n(rgba[2], 31.0f) << 0u) |
                                    (pack_unorm_n(rgba[3], 1.0f) << 15u)));
    put16(44, static_cast<uint16_t>((pack_unorm_n(rgba[0], 15.0f) << 12u) |
                                    (pack_unorm_n(rgba[1], 15.0f) << 8u) |
                                    (pack_unorm_n(rgba[2], 15.0f) << 4u) |
                                    pack_unorm_n(rgba[3], 15.0f)));
    put32(48, pack_unorm_n(rgba[0], 255.0f) | (pack_unorm_n(rgba[1], 255.0f) << 8u) |
              (pack_unorm_n(rgba[2], 255.0f) << 16u) | (pack_unorm_n(rgba[3], 255.0f) << 24u));
    const auto sn8 = [](float v) -> uint32_t {
        const float c = std::clamp(v, -1.0f, 1.0f);
        const int32_t s = static_cast<int32_t>(c * 127.0f + (c >= 0.0f ? 0.5f : -0.5f));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(s)));
    };
    put32(52, sn8(rgba[0]) | (sn8(rgba[1]) << 8u) | (sn8(rgba[2]) << 16u) | (sn8(rgba[3]) << 24u));
    put32(56, pack_unorm_n(rgba[0], 1023.0f) | (pack_unorm_n(rgba[1], 1023.0f) << 10u) |
              (pack_unorm_n(rgba[2], 1023.0f) << 20u) | (pack_unorm_n(rgba[3], 1.0f) << 30u));
    // z24: the border depth in z24x8 unorm (red channel, Mesa util pack). Clamped to 24 bits:
    // 16777215 is not representable as a float, so the product rounds up to 2^24.
    put32(60, std::min<uint32_t>(pack_unorm_n(rgba[0], 16777215.0f), 0xFFFFFFu));
    put16(64, pack_fp16(rgba[0])); put16(66, pack_fp16(rgba[1]));
    put16(68, pack_fp16(rgba[2])); put16(70, pack_fp16(rgba[3]));
    return NM_EMIT_OK;
}

} // extern "C"
