// SPDX-License-Identifier: BSD-2-Clause-Patent
// Phase 3 Layer 3: Adreno 740 (0x43050a01) UBWC 4.0 Macrotile & Flag-Buffer Layout Calculator.
// Cross-checked bit-for-bit against pinned Mesa 85fda3b36405 (`fd6_layout.c`, `fd6_view.cc`)
// and golden A740 captures (`01_desktop_idle__pid169__sub1.txt:804,995`).

#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/ubwc_a740.h"
#include "pm4_a740/mesa_a740_regs.hpp"

#include <algorithm>
#include <cstring>

namespace {

constexpr uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1u) / a * a;
}

constexpr uint32_t ceil_div_u32(uint32_t v, uint32_t d) {
    return (v + d - 1u) / d;
}

uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p <= (1u << 30u)) {
        p <<= 1u;
    }
    return p;
}

uint32_t ceil_log2_u32(uint32_t v) {
    if (v <= 1u) return 0u;
    uint32_t bits = 0u;
    uint32_t x = v - 1u;
    while (x > 0u) {
        x >>= 1u;
        bits += 1u;
    }
    return bits;
}

bool is_r8g8_2comp_format(uint16_t fmt) {
    return fmt == NM_FMT_RG8_UNORM || fmt == NM_FMT_RG8_UNORM_SRGB ||
           fmt == NM_FMT_RG8_SNORM || fmt == NM_FMT_RG8_UINT || fmt == NM_FMT_RG8_SINT;
}

void compressed_block_dims_tiled63(uint16_t fmt, uint32_t &bw, uint32_t &bh) {
    switch (fmt) {
        case NM_FMT_BC1_RGBA:
        case NM_FMT_BC1_RGBA_SRGB:
        case NM_FMT_BC2_RGBA:
        case NM_FMT_BC2_RGBA_SRGB:
        case NM_FMT_BC3_RGBA:
        case NM_FMT_BC3_RGBA_SRGB:
        case NM_FMT_BC4_R_UNORM:
        case NM_FMT_BC4_R_SNORM:
        case NM_FMT_BC5_RG_UNORM:
        case NM_FMT_BC5_RG_SNORM:
        case NM_FMT_BC6H_RGB_FLOAT:
        case NM_FMT_BC6H_RGB_UFLOAT:
        case NM_FMT_BC7_RGBA_UNORM:
        case NM_FMT_BC7_RGBA_UNORM_SRGB:
        case NM_FMT_EAC_R11_UNORM:
        case NM_FMT_EAC_R11_SNORM:
        case NM_FMT_EAC_RG11_UNORM:
        case NM_FMT_EAC_RG11_SNORM:
        case NM_FMT_EAC_RGBA8:
        case NM_FMT_EAC_RGBA8_SRGB:
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
        case NM_FMT_ETC2_RGB8A1:
        case NM_FMT_ETC2_RGB8A1_SRGB:
        case NM_FMT_ASTC_4X4_SRGB:
        case NM_FMT_ASTC_4X4_LDR:
        case NM_FMT_ASTC_4X4_HDR:
            bw = 4u; bh = 4u; return;
        case NM_FMT_ASTC_5X4_SRGB:
        case NM_FMT_ASTC_5X4_LDR:
        case NM_FMT_ASTC_5X4_HDR:
            bw = 5u; bh = 4u; return;
        case NM_FMT_ASTC_5X5_SRGB:
        case NM_FMT_ASTC_5X5_LDR:
        case NM_FMT_ASTC_5X5_HDR:
            bw = 5u; bh = 5u; return;
        case NM_FMT_ASTC_6X5_SRGB:
        case NM_FMT_ASTC_6X5_LDR:
        case NM_FMT_ASTC_6X5_HDR:
            bw = 6u; bh = 5u; return;
        case NM_FMT_ASTC_6X6_SRGB:
        case NM_FMT_ASTC_6X6_LDR:
        case NM_FMT_ASTC_6X6_HDR:
            bw = 6u; bh = 6u; return;
        case NM_FMT_ASTC_8X5_SRGB:
        case NM_FMT_ASTC_8X5_LDR:
        case NM_FMT_ASTC_8X5_HDR:
            bw = 8u; bh = 5u; return;
        case NM_FMT_ASTC_8X6_SRGB:
        case NM_FMT_ASTC_8X6_LDR:
        case NM_FMT_ASTC_8X6_HDR:
            bw = 8u; bh = 6u; return;
        case NM_FMT_ASTC_8X8_SRGB:
        case NM_FMT_ASTC_8X8_LDR:
        case NM_FMT_ASTC_8X8_HDR:
            bw = 8u; bh = 8u; return;
        case NM_FMT_ASTC_10X5_SRGB:
        case NM_FMT_ASTC_10X5_LDR:
        case NM_FMT_ASTC_10X5_HDR:
            bw = 10u; bh = 5u; return;
        case NM_FMT_ASTC_10X6_SRGB:
        case NM_FMT_ASTC_10X6_LDR:
        case NM_FMT_ASTC_10X6_HDR:
            bw = 10u; bh = 6u; return;
        case NM_FMT_ASTC_10X8_SRGB:
        case NM_FMT_ASTC_10X8_LDR:
        case NM_FMT_ASTC_10X8_HDR:
            bw = 10u; bh = 8u; return;
        case NM_FMT_ASTC_10X10_SRGB:
        case NM_FMT_ASTC_10X10_LDR:
        case NM_FMT_ASTC_10X10_HDR:
            bw = 10u; bh = 10u; return;
        case NM_FMT_ASTC_12X10_SRGB:
        case NM_FMT_ASTC_12X10_LDR:
        case NM_FMT_ASTC_12X10_HDR:
            bw = 12u; bh = 10u; return;
        case NM_FMT_ASTC_12X12_SRGB:
        case NM_FMT_ASTC_12X12_LDR:
        case NM_FMT_ASTC_12X12_HDR:
            bw = 12u; bh = 12u; return;
        default:
            bw = 1u; bh = 1u; return;
    }
}

uint32_t base_cpp_tiled63(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_A8_UNORM:
        case NM_FMT_R8_UNORM:
        case NM_FMT_R8_UNORM_SRGB:
        case NM_FMT_R8_SNORM:
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_STENCIL8:               return 1u;
        case NM_FMT_R16_UNORM:
        case NM_FMT_R16_SNORM:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_R16_FLOAT:
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_UNORM_SRGB:
        case NM_FMT_RG8_SNORM:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_B5G6R5_UNORM:
        case NM_FMT_A1BGR5_UNORM:
        case NM_FMT_ABGR4_UNORM:
        case NM_FMT_BGR5A1_UNORM:
        case NM_FMT_DEPTH16_UNORM:          return 2u;
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RG16_SNORM:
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
        case NM_FMT_RGB10A2_UINT:
        case NM_FMT_BGR10A2_UNORM:
        case NM_FMT_RG11B10_FLOAT:
        case NM_FMT_RGB9E5_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8: return 4u;
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_RGBA16_SNORM:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA16_FLOAT:
        case NM_FMT_BC1_RGBA:
        case NM_FMT_BC1_RGBA_SRGB:
        case NM_FMT_BC4_R_UNORM:
        case NM_FMT_BC4_R_SNORM:
        case NM_FMT_EAC_R11_UNORM:
        case NM_FMT_EAC_R11_SNORM:
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
        case NM_FMT_ETC2_RGB8A1:
        case NM_FMT_ETC2_RGB8A1_SRGB:      return 8u;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:
        case NM_FMT_BC2_RGBA:
        case NM_FMT_BC2_RGBA_SRGB:
        case NM_FMT_BC3_RGBA:
        case NM_FMT_BC3_RGBA_SRGB:
        case NM_FMT_BC5_RG_UNORM:
        case NM_FMT_BC5_RG_SNORM:
        case NM_FMT_BC6H_RGB_FLOAT:
        case NM_FMT_BC6H_RGB_UFLOAT:
        case NM_FMT_BC7_RGBA_UNORM:
        case NM_FMT_BC7_RGBA_UNORM_SRGB:
        case NM_FMT_EAC_RG11_UNORM:
        case NM_FMT_EAC_RG11_SNORM:
        case NM_FMT_EAC_RGBA8:
        case NM_FMT_EAC_RGBA8_SRGB:
        case NM_FMT_ASTC_4X4_SRGB:
        case NM_FMT_ASTC_5X4_SRGB:
        case NM_FMT_ASTC_5X5_SRGB:
        case NM_FMT_ASTC_6X5_SRGB:
        case NM_FMT_ASTC_6X6_SRGB:
        case NM_FMT_ASTC_8X5_SRGB:
        case NM_FMT_ASTC_8X6_SRGB:
        case NM_FMT_ASTC_8X8_SRGB:
        case NM_FMT_ASTC_10X5_SRGB:
        case NM_FMT_ASTC_10X6_SRGB:
        case NM_FMT_ASTC_10X8_SRGB:
        case NM_FMT_ASTC_10X10_SRGB:
        case NM_FMT_ASTC_12X10_SRGB:
        case NM_FMT_ASTC_12X12_SRGB:
        case NM_FMT_ASTC_4X4_LDR:
        case NM_FMT_ASTC_5X4_LDR:
        case NM_FMT_ASTC_5X5_LDR:
        case NM_FMT_ASTC_6X5_LDR:
        case NM_FMT_ASTC_6X6_LDR:
        case NM_FMT_ASTC_8X5_LDR:
        case NM_FMT_ASTC_8X6_LDR:
        case NM_FMT_ASTC_8X8_LDR:
        case NM_FMT_ASTC_10X5_LDR:
        case NM_FMT_ASTC_10X6_LDR:
        case NM_FMT_ASTC_10X8_LDR:
        case NM_FMT_ASTC_10X10_LDR:
        case NM_FMT_ASTC_12X10_LDR:
        case NM_FMT_ASTC_12X12_LDR:
        case NM_FMT_ASTC_4X4_HDR:
        case NM_FMT_ASTC_5X4_HDR:
        case NM_FMT_ASTC_5X5_HDR:
        case NM_FMT_ASTC_6X5_HDR:
        case NM_FMT_ASTC_6X6_HDR:
        case NM_FMT_ASTC_8X5_HDR:
        case NM_FMT_ASTC_8X6_HDR:
        case NM_FMT_ASTC_8X8_HDR:
        case NM_FMT_ASTC_10X5_HDR:
        case NM_FMT_ASTC_10X6_HDR:
        case NM_FMT_ASTC_10X8_HDR:
        case NM_FMT_ASTC_10X10_HDR:
        case NM_FMT_ASTC_12X10_HDR:
        case NM_FMT_ASTC_12X12_HDR:         return 16u;
        default:                            return 0u;
    }
}

uint32_t base_cpp_ubwc(uint16_t fmt) {
    // Match Mesa 85fda3b36405 tu_image.cc:341-357, fd6_resource.cc:80-113, and freedreno_devices.py:
    // - Adreno 740/750 have `has_8bpp_ubwc = false` (all 8bpp 1-plane formats R8*/A8_UNORM must NOT use UBWC).
    // - RGB9E5_FLOAT (`VK_FORMAT_E5B9G9R9_UFLOAT_PACK32`) and SNORM formats do not use UBWC.
    switch (fmt) {
        case NM_FMT_R16_UNORM:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_R16_FLOAT:
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_UNORM_SRGB:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_DEPTH16_UNORM:     return 2u;
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RG16_FLOAT:
        case NM_FMT_RGBA8_UNORM:
        case NM_FMT_RGBA8_UNORM_SRGB:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_BGRA8_UNORM:
        case NM_FMT_BGRA8_UNORM_SRGB:
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_RGB10A2_UINT:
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
        case NM_FMT_RGBA16_FLOAT:      return 8u;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:      return 16u;
        default:                       return 0u;
    }
}

bool get_ubwc_blocksize(uint16_t fmt, uint32_t base_cpp, uint32_t samples,
                        uint32_t &bw_out, uint32_t &bh_out) {
    // Match Mesa 85fda3b36405 fd6_layout.c:17-75 fdl6_get_ubwc_blockwidth.
    if (is_r8g8_2comp_format(fmt) && samples == 1u) {
        bw_out = 16u;
        bh_out = 8u;
        return true;
    }
    if (base_cpp <= 2u && samples > 1u) {
        if (samples == 2u) {
            bw_out = 8u; bh_out = 4u; return true;
        }
        if (samples == 4u) {
            bw_out = 4u; bh_out = 4u; return true;
        }
        return false;
    }
    const uint32_t cpp = base_cpp * samples;
    switch (cpp) {
        case 1u:  bw_out = 16u; bh_out = 4u; return true;
        case 2u:  bw_out = 16u; bh_out = 4u; return true;
        case 4u:  bw_out = 16u; bh_out = 4u; return true;
        case 8u:  bw_out = 8u;  bh_out = 4u; return true;
        case 16u: bw_out = 4u;  bh_out = 4u; return true;
        case 32u: bw_out = 4u;  bh_out = 2u; return true;
        default:  return false;
    }
}

uint32_t ctz_u32(uint32_t v) {
    uint32_t s = 0u;
    while ((v & 1u) == 0u && s < 32u) {
        v >>= 1u;
        s += 1u;
    }
    return s;
}

} // namespace

extern "C" {

NmEmitStatus nm_a740_ubwc4_format_info(uint16_t pixel_format,
                                       uint32_t sample_count,
                                       uint32_t *out_bw,
                                       uint32_t *out_bh,
                                       uint32_t *out_cpp,
                                       uint32_t *out_pitchalign_rel,
                                       uint32_t *out_height_align) {
    const uint32_t samples = sample_count ? sample_count : 1u;
    if (samples != 1u && samples != 2u && samples != 4u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    if (samples == 1u) {
        if (pixel_format == NM_FMT_NV12_Y_UBWC) {
            if (out_bw) *out_bw = 32u;
            if (out_bh) *out_bh = 8u;
            if (out_cpp) *out_cpp = 1u;
            if (out_pitchalign_rel) *out_pitchalign_rel = 1u; // 128B
            if (out_height_align) *out_height_align = 32u;
            return NM_EMIT_OK;
        }
        if (pixel_format == NM_FMT_NV12_UV_UBWC) {
            if (out_bw) *out_bw = 16u;
            if (out_bh) *out_bh = 8u;
            if (out_cpp) *out_cpp = 2u;
            if (out_pitchalign_rel) *out_pitchalign_rel = 1u; // 128B
            if (out_height_align) *out_height_align = 32u;
            return NM_EMIT_OK;
        }
        if (pixel_format == NM_FMT_TP10_Y_UBWC) {
            if (out_bw) *out_bw = 48u;
            if (out_bh) *out_bh = 4u;
            if (out_cpp) *out_cpp = 1u;
            if (out_pitchalign_rel) *out_pitchalign_rel = 2u; // 256B
            if (out_height_align) *out_height_align = 16u;
            return NM_EMIT_OK;
        }
        if (pixel_format == NM_FMT_TP10_UV_UBWC) {
            if (out_bw) *out_bw = 24u;
            if (out_bh) *out_bh = 4u;
            if (out_cpp) *out_cpp = 2u;
            if (out_pitchalign_rel) *out_pitchalign_rel = 2u; // 256B
            if (out_height_align) *out_height_align = 16u;
            return NM_EMIT_OK;
        }
    }
    const uint32_t base_cpp = base_cpp_ubwc(pixel_format);
    if (base_cpp == 0u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    uint32_t bw = 0u, bh = 0u;
    if (!get_ubwc_blocksize(pixel_format, base_cpp, samples, bw, bh)) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t cpp = base_cpp * samples;
    const uint32_t cpp_shift = ctz_u32(cpp);
    uint32_t pitchalign_rel = cpp_shift;
    uint32_t height_align = 16u;
    if ((is_r8g8_2comp_format(pixel_format) && samples == 1u) || cpp == 1u) {
        pitchalign_rel = 1u;
        height_align = 32u;
    } else if (cpp == 2u) {
        pitchalign_rel = 2u;
    }
    if (out_bw) *out_bw = bw;
    if (out_bh) *out_bh = bh;
    if (out_cpp) *out_cpp = cpp;
    if (out_pitchalign_rel) *out_pitchalign_rel = pitchalign_rel;
    if (out_height_align) *out_height_align = height_align;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_compute_ubwc4_mip_layout(uint32_t width,
                                              uint32_t height,
                                              uint16_t pixel_format,
                                              uint32_t sample_count,
                                              uint32_t mip_levels,
                                              uint32_t layers,
                                              NmA740Ubwc4MipLayout *out_mip_layout) {
    if (!out_mip_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_mip_layout, 0, sizeof(*out_mip_layout));

    if (width == 0 || height == 0 || width > 16384u || height > 16384u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (width < NM_A740_UBWC_MIN_WIDTH) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t samples = sample_count ? sample_count : 1u;
    if (samples != 1u && samples != 2u && samples != 4u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t mips = mip_levels ? mip_levels : 1u;
    const uint32_t nlayers = layers ? layers : 1u;
    if (mips > NM_A740_UBWC_MAX_MIP_LEVELS || nlayers > 2048u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    // Dual-plane D32F_S8 UBWC (D32F UBWC4 + trailing TILE6_3 S8 plane) is restricted to single-mip/single-layer.
    if (pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 && (mips > 1u || nlayers > 1u)) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    if (mips > 1u && samples > 1u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    uint32_t bw = 0u, bh = 0u, cpp = 0u, pitchalign_rel = 0u, height_align = 0u;
    NmEmitStatus fst = nm_a740_ubwc4_format_info(
        pixel_format, samples, &bw, &bh, &cpp, &pitchalign_rel, &height_align);
    if (fst != NM_EMIT_OK) {
        return fst;
    }
    const uint32_t pitch_align_bytes = 1u << (pitchalign_rel + 6u);
    const uint64_t raw_row0 = static_cast<uint64_t>(width) * static_cast<uint64_t>(cpp);
    const uint64_t pitch0_64 = align_up_u64(raw_row0, pitch_align_bytes);
    if (pitch0_64 > 0x3FFFC0ULL) { // hardware 16-bit shifted pitch limit
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    const uint32_t pitch0 = static_cast<uint32_t>(pitch0_64);

    // Match Mesa fd6_layout.c:232-248 UBWC metadata dimensions (TILE_ALL for all mip levels).
    const uint32_t ubwc_w0_tex = (mips > 1u) ? next_pow2_u32(width) : width;
    const uint32_t ubwc_h0_tex = (mips > 1u) ? next_pow2_u32(height) : height;
    const uint32_t ubwc_h_align =
        (mips > 1u) ? NM_A740_UBWC_FLAG_MIP_H_ALIGN : NM_A740_UBWC_FLAG_HEIGHT_ALIGN;

    const uint32_t ubwc_width0 = align_up_u32(ceil_div_u32(ubwc_w0_tex, bw), NM_A740_UBWC_FLAG_PITCH_ALIGN);
    const uint32_t ubwc_height0 = align_up_u32(ceil_div_u32(ubwc_h0_tex, bh), ubwc_h_align);

    uint64_t pixel_layer_size = 0u;
    uint64_t flag_layer_size = 0u;
    uint32_t h0_aligned = 0u;
    for (uint32_t lvl = 0u; lvl < mips; ++lvl) {
        const uint32_t lh = std::max(1u, height >> lvl);
        const uint32_t l_pitch = align_up_u32(std::max(1u, pitch0 >> lvl), pitch_align_bytes);
        uint32_t l_h = align_up_u32(lh, height_align);
        if (lvl == mips - 1u) {
            l_h = align_up_u32(l_h, 4u);
        }
        if (lvl == 0u) {
            h0_aligned = l_h;
        }
        const uint64_t l_sz = align_up_u64(
            static_cast<uint64_t>(l_h) * static_cast<uint64_t>(l_pitch),
            NM_A740_UBWC_BASE_ALIGN);
        if (pixel_layer_size > UINT32_MAX || l_sz > UINT32_MAX) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        out_mip_layout->pixel_level_offset[lvl] = static_cast<uint32_t>(pixel_layer_size);
        out_mip_layout->pixel_level_pitch[lvl] = l_pitch;
        out_mip_layout->pixel_level_size[lvl] = static_cast<uint32_t>(l_sz);
        out_mip_layout->pixel_level_height_aligned[lvl] = l_h;
        pixel_layer_size += l_sz;

        const uint32_t mp = align_up_u32(std::max(1u, ubwc_width0 >> lvl), NM_A740_UBWC_FLAG_PITCH_ALIGN);
        const uint32_t mh = align_up_u32(std::max(1u, ubwc_height0 >> lvl), ubwc_h_align);
        const uint64_t m_sz = align_up_u64(static_cast<uint64_t>(mp) * static_cast<uint64_t>(mh),
                                           NM_A740_UBWC_FLAG_PLANE_ALIGN);
        if (flag_layer_size > UINT32_MAX || m_sz > UINT32_MAX) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        out_mip_layout->flag_level_offset[lvl] = static_cast<uint32_t>(flag_layer_size);
        out_mip_layout->flag_level_pitch[lvl] = mp;
        out_mip_layout->flag_level_size[lvl] = static_cast<uint32_t>(m_sz);
        flag_layer_size += m_sz;
    }
    pixel_layer_size = align_up_u64(pixel_layer_size, NM_A740_UBWC_BASE_ALIGN);

    // Check hardware register field limits before packing FLAG_BUFFER_PITCH & TEX_MEMOBJ_9:
    //   RB_DEPTH_FLAG_BUFFER_PITCH.PITCH: (pitch >> 6) fits in 7 bits (<= 8128 B)
    //   RB_*_FLAG_BUFFER_PITCH.ARRAY_PITCH: ((flag_layer_size >> 2) >> 7) fits in 17 bits
    //   TEX_MEMOBJ_9_FLAG_BUFFER_ARRAY_PITCH: ((flag_layer_size >> 2) >> 4) fits in 17 bits
    if (pixel_layer_size > UINT32_MAX || flag_layer_size > UINT32_MAX ||
        ((ubwc_width0 >> 6u) & 0xFFFFFF80u) != 0u ||
        (((flag_layer_size >> 2u) >> 4u) & 0xFFFE0000ULL) != 0ULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    const uint64_t flag_total = flag_layer_size * static_cast<uint64_t>(nlayers);
    const uint64_t pixel_total = pixel_layer_size * static_cast<uint64_t>(nlayers);
    if (flag_total > UINT64_MAX - pixel_total) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    uint64_t total_bo_bytes = flag_total + pixel_total;
    if (pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        NmA740Tiled63Layout st_layout{};
        NmEmitStatus sst = nm_a740_compute_tiled63_layout(
            width, height, NM_FMT_STENCIL8, samples, 1u, &st_layout);
        if (sst != NM_EMIT_OK) {
            return sst;
        }
        if (total_bo_bytes > UINT64_MAX - static_cast<uint64_t>(st_layout.layer_size)) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        total_bo_bytes += static_cast<uint64_t>(st_layout.layer_size);
    }

    const auto pitch_reg = A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
        .pitch = ubwc_width0,
        .array_pitch = static_cast<uint32_t>(flag_layer_size >> 2u),
    );

    out_mip_layout->width0 = width;
    out_mip_layout->height0 = height;
    out_mip_layout->mip_levels = mips;
    out_mip_layout->layers = nlayers;
    out_mip_layout->base.block_width = bw;
    out_mip_layout->base.block_height = bh;
    out_mip_layout->base.cpp = cpp;
    out_mip_layout->base.pitchalign_rel = pitchalign_rel;
    out_mip_layout->base.pixel_pitch = pitch0;
    out_mip_layout->base.pixel_height_aligned = h0_aligned;
    out_mip_layout->base.pixel_layer_size = static_cast<uint32_t>(pixel_layer_size);
    out_mip_layout->base.pixel_offset = flag_total;
    out_mip_layout->base.flag_pitch = ubwc_width0;
    out_mip_layout->base.flag_height_aligned = ubwc_height0;
    out_mip_layout->base.flag_layer_size = static_cast<uint32_t>(flag_layer_size);
    out_mip_layout->base.flag_total_bytes = flag_total;
    out_mip_layout->base.flag_logw = ceil_log2_u32(ceil_div_u32(width, bw));
    out_mip_layout->base.flag_logh = ceil_log2_u32(ceil_div_u32(height, bh));
    out_mip_layout->base.flag_pitch_reg_val = static_cast<uint32_t>(pitch_reg.value);
    out_mip_layout->base.total_bo_bytes = total_bo_bytes;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_compute_ubwc4_layout(uint32_t width,
                                          uint32_t height,
                                          uint16_t pixel_format,
                                          uint32_t sample_count,
                                          uint32_t mip_levels,
                                          uint32_t layers,
                                          NmA740Ubwc4Layout *out_layout) {
    if (!out_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmA740Ubwc4MipLayout mip{};
    NmEmitStatus st = nm_a740_compute_ubwc4_mip_layout(
        width, height, pixel_format, sample_count, mip_levels, layers, &mip);
    if (st != NM_EMIT_OK) {
        std::memset(out_layout, 0, sizeof(*out_layout));
        return st;
    }
    *out_layout = mip.base;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_resolve_att_ubwc4(const NmRenderPassAttachmentDesc *att,
                                       uint32_t sample_count,
                                       uint64_t *out_pixel_va,
                                       uint64_t *out_flag_va,
                                       NmA740Ubwc4Layout *out_layout) {
    if (!att || !out_pixel_va || !out_flag_va || !out_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t samples = sample_count ? sample_count : (att->sample_count ? att->sample_count : 1u);
    if ((att->flags & NM_ATT_FLAG_HAS_UBWC_SLICE) == 0u &&
        (att->flags & NM_ATT_FLAG_HAS_EXPLICIT_UBWC) != 0u) {
        if (att->width == 0u || att->height == 0u || att->width > 16384u || att->height > 16384u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (att->va == 0ULL || (att->va & (NM_A740_UBWC_BASE_ALIGN - 1u)) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint32_t flag_delta = att->array_pitch_bytes;
        if (flag_delta == 0u || (flag_delta & (NM_A740_UBWC_BASE_ALIGN - 1u)) != 0u ||
            att->va <= static_cast<uint64_t>(flag_delta)) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        uint32_t bw = 0u, bh = 0u, cpp = 0u, pitchalign_rel = 0u, height_align = 0u;
        NmEmitStatus fst = nm_a740_ubwc4_format_info(
            att->pixel_format, samples, &bw, &bh, &cpp, &pitchalign_rel, &height_align);
        if (fst != NM_EMIT_OK) {
            return fst;
        }
        const uint32_t pitch_align_bytes = 1u << (pitchalign_rel + 6u);
        const uint64_t min_pitch = align_up_u64(
            static_cast<uint64_t>(att->width) * static_cast<uint64_t>(cpp), pitch_align_bytes);
        if (att->stride_bytes < min_pitch || (att->stride_bytes % pitch_align_bytes) != 0u ||
            att->stride_bytes > 0x3FFFC0u) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint32_t h_aligned = align_up_u32(att->height, height_align);
        const uint64_t slice_bytes = align_up_u64(
            static_cast<uint64_t>(h_aligned) * static_cast<uint64_t>(att->stride_bytes),
            NM_A740_UBWC_BASE_ALIGN);
        if (slice_bytes > UINT32_MAX || att->size_bytes < slice_bytes) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        const uint32_t flag_pitch =
            ((att->flags >> NM_ATT_FLAG_EXPLICIT_UBWC_PITCH_SHIFT) & NM_ATT_FLAG_EXPLICIT_UBWC_PITCH_MASK) << 6u;
        const uint32_t flag_layer_size =
            ((att->flags >> NM_ATT_FLAG_EXPLICIT_UBWC_LAYSZ_SHIFT) & NM_ATT_FLAG_EXPLICIT_UBWC_LAYSZ_MASK) << 12u;
        if (flag_pitch == 0u || flag_layer_size == 0u ||
            (((static_cast<uint64_t>(flag_layer_size) >> 2u) >> 4u) & 0xFFFE0000ULL) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const auto pitch_reg = A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
            .pitch = flag_pitch,
            .array_pitch = flag_layer_size >> 2u,
        );
        std::memset(out_layout, 0, sizeof(*out_layout));
        out_layout->block_width = bw;
        out_layout->block_height = bh;
        out_layout->cpp = cpp;
        out_layout->pitchalign_rel = pitchalign_rel;
        out_layout->pixel_pitch = att->stride_bytes;
        out_layout->pixel_height_aligned = h_aligned;
        out_layout->pixel_layer_size = static_cast<uint32_t>(slice_bytes);
        out_layout->pixel_offset = flag_delta;
        out_layout->flag_pitch = flag_pitch;
        out_layout->flag_layer_size = flag_layer_size;
        out_layout->flag_total_bytes = flag_layer_size;
        out_layout->flag_logw = ceil_log2_u32(ceil_div_u32(att->width, bw));
        out_layout->flag_logh = ceil_log2_u32(ceil_div_u32(att->height, bh));
        out_layout->flag_pitch_reg_val = static_cast<uint32_t>(pitch_reg.value);
        out_layout->total_bo_bytes = static_cast<uint64_t>(flag_delta) + slice_bytes;
        *out_pixel_va = att->va;
        *out_flag_va = att->va - static_cast<uint64_t>(flag_delta);
        return NM_EMIT_OK;
    }

    uint32_t ubwc_slice = 0u;
    uint32_t ubwc_layers = 1u;
    if ((att->flags & NM_ATT_FLAG_HAS_UBWC_SLICE) != 0u) {
        ubwc_slice = (att->flags >> NM_ATT_FLAG_UBWC_SLICE_SHIFT) & NM_ATT_FLAG_UBWC_SLICE_MASK;
        ubwc_layers = (att->flags >> NM_ATT_FLAG_UBWC_LAYERS_SHIFT) & NM_ATT_FLAG_UBWC_LAYERS_MASK;
        if (ubwc_layers == 0u || ubwc_slice >= ubwc_layers) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }
    NmEmitStatus ust = nm_a740_validate_ubwc4_surface(
        att->va, att->size_bytes, 1u /* check_size */,
        att->width, att->height, att->stride_bytes,
        att->pixel_format, samples, 1u, ubwc_layers, out_layout);
    if (ust != NM_EMIT_OK) {
        return ust;
    }
    *out_flag_va = att->va + static_cast<uint64_t>(ubwc_slice) * out_layout->flag_layer_size;
    *out_pixel_va = att->va + out_layout->pixel_offset +
                    static_cast<uint64_t>(ubwc_slice) * out_layout->pixel_layer_size;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_validate_ubwc4_surface(uint64_t bo_va,
                                            uint64_t size_bytes,
                                            uint32_t check_size,
                                            uint32_t width,
                                            uint32_t height,
                                            uint32_t stride_bytes,
                                            uint16_t pixel_format,
                                            uint32_t sample_count,
                                            uint32_t mip_levels,
                                            uint32_t layers,
                                            NmA740Ubwc4Layout *out_layout) {
    if (bo_va == 0 || (bo_va & (NM_A740_UBWC_BASE_ALIGN - 1u)) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    struct UbwcCacheEntry {
        uint32_t width;
        uint32_t height;
        uint16_t pixel_format;
        uint16_t sample_count;
        uint32_t mip_levels;
        uint32_t layers;
        NmA740Ubwc4Layout layout;
        uint8_t valid;
    };
    static thread_local UbwcCacheEntry s_cache[8]{};
    const uint32_t h = ((width * 2654435761u) ^ (height * 2246822519u) ^
                        (static_cast<uint32_t>(pixel_format) * 3266489917u) ^
                        (sample_count * 668265263u) ^ (mip_levels << 4u) ^ layers) & 7u;
    NmA740Ubwc4Layout tmp{};
    NmA740Ubwc4Layout *dst = out_layout ? out_layout : &tmp;
    auto &ce = s_cache[h];
    if (ce.valid && ce.width == width && ce.height == height &&
        ce.pixel_format == pixel_format && ce.sample_count == static_cast<uint16_t>(sample_count) &&
        ce.mip_levels == mip_levels && ce.layers == layers) {
        *dst = ce.layout;
    } else {
        NmEmitStatus st = nm_a740_compute_ubwc4_layout(
            width, height, pixel_format, sample_count, mip_levels, layers, dst);
        if (st != NM_EMIT_OK) {
            return st;
        }
        ce = {width, height, pixel_format, static_cast<uint16_t>(sample_count), mip_levels, layers, *dst, 1u};
    }
    if (stride_bytes != dst->pixel_pitch) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (check_size && size_bytes < dst->total_bo_bytes) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_compute_tiled63_layout(uint32_t width,
                                            uint32_t height,
                                            uint16_t pixel_format,
                                            uint32_t sample_count,
                                            uint32_t layers,
                                            NmA740Tiled63Layout *out_layout) {
    if (!out_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_layout, 0, sizeof(*out_layout));
    if (width == 0 || height == 0 || width > 16384u || height > 16384u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t samples = sample_count ? sample_count : 1u;
    if (samples != 1u && samples != 2u && samples != 4u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t nlayers = layers ? layers : 1u;
    if (nlayers > 2048u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t base_cpp = base_cpp_tiled63(pixel_format);
    if (base_cpp == 0u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    uint32_t bw = 1u, bh = 1u;
    compressed_block_dims_tiled63(pixel_format, bw, bh);
    const bool is_bc = (bw > 1u || bh > 1u);
    if (is_bc && samples > 1u) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    const uint32_t cpp = base_cpp * samples;
    const uint32_t cpp_shift = ctz_u32(cpp);

    // Exact match to Mesa 85fda3b36405 fd6_layout.c:78-92 fdl6_tile_alignment & 266-283:
    uint32_t pitchalign_rel = cpp_shift;
    uint32_t height_align = 16u;
    if ((is_r8g8_2comp_format(pixel_format) && samples == 1u) || cpp == 1u) {
        pitchalign_rel = 1u;
        height_align = 32u;
    } else if (cpp == 2u) {
        pitchalign_rel = 2u;
    }
    const uint32_t pitch_align_bytes = 1u << (pitchalign_rel + 6u);
    const uint32_t nblocksx = is_bc ? ceil_div_u32(width, bw) : width;
    const uint32_t nblocksy = is_bc ? ceil_div_u32(height, bh) : height;
    const uint64_t raw_row = static_cast<uint64_t>(nblocksx) * static_cast<uint64_t>(cpp);
    const uint64_t pitch_64 = align_up_u64(raw_row, pitch_align_bytes);
    if (pitch_64 > 0x3FFFC0ULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    const uint32_t pitch = static_cast<uint32_t>(pitch_64);
    const uint32_t h_aligned = align_up_u32(align_up_u32(nblocksy, height_align), 4u);
    uint64_t layer_size = align_up_u64(
        static_cast<uint64_t>(h_aligned) * static_cast<uint64_t>(pitch),
        NM_A740_UBWC_BASE_ALIGN);
    if (pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        // Combined D32F_S8 stores a 4 KiB-aligned TILE6_3 S8 plane right after the D32F plane
        // inside each slice so both GMEM LOAD/STORE and Sysmem have a dedicated RB_STENCIL_BUFFER_BASE.
        NmA740Tiled63Layout st_layout{};
        NmEmitStatus sst = nm_a740_compute_tiled63_layout(
            width, height, NM_FMT_STENCIL8, samples, 1u, &st_layout);
        if (sst != NM_EMIT_OK) {
            return sst;
        }
        layer_size += static_cast<uint64_t>(st_layout.layer_size);
    }
    if (layer_size > UINT32_MAX) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    const uint64_t total_bo_bytes = layer_size * static_cast<uint64_t>(nlayers);

    out_layout->cpp = cpp;
    out_layout->pitchalign_rel = pitchalign_rel;
    out_layout->pitch_align_bytes = pitch_align_bytes;
    out_layout->height_align = height_align;
    out_layout->pixel_pitch = pitch;
    out_layout->pixel_height_aligned = h_aligned;
    out_layout->layer_size = static_cast<uint32_t>(layer_size);
    out_layout->total_bo_bytes = total_bo_bytes;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_validate_tiled63_surface(uint64_t bo_va,
                                              uint64_t size_bytes,
                                              uint32_t check_size,
                                              uint32_t width,
                                              uint32_t height,
                                              uint32_t stride_bytes,
                                              uint16_t pixel_format,
                                              uint32_t sample_count,
                                              uint32_t layers,
                                              NmA740Tiled63Layout *out_layout) {
    if (bo_va == 0 || (bo_va & (NM_A740_UBWC_BASE_ALIGN - 1u)) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    NmA740Tiled63Layout tmp{};
    NmA740Tiled63Layout *dst = out_layout ? out_layout : &tmp;
    NmEmitStatus st = nm_a740_compute_tiled63_layout(
        width, height, pixel_format, sample_count, layers, dst);
    if (st != NM_EMIT_OK) {
        return st;
    }
    if (stride_bytes < dst->pixel_pitch || (stride_bytes % dst->pitch_align_bytes) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    uint64_t effective_layer = align_up_u64(
        static_cast<uint64_t>(dst->pixel_height_aligned) * static_cast<uint64_t>(stride_bytes),
        NM_A740_UBWC_BASE_ALIGN);
    if (pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        NmA740Tiled63Layout st_layout{};
        NmEmitStatus sst = nm_a740_compute_tiled63_layout(
            width, height, NM_FMT_STENCIL8, sample_count, 1u, &st_layout);
        if (sst != NM_EMIT_OK) {
            return sst;
        }
        effective_layer += static_cast<uint64_t>(st_layout.layer_size);
    }
    if (effective_layer > UINT32_MAX) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    dst->pixel_pitch = stride_bytes;
    dst->layer_size = static_cast<uint32_t>(effective_layer);
    dst->total_bo_bytes = effective_layer * static_cast<uint64_t>(layers ? layers : 1u);
    if (check_size && size_bytes < dst->total_bo_bytes) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_compute_d32s8_stencil_plane(uint32_t width,
                                                 uint32_t height,
                                                 uint32_t depth_stride_bytes,
                                                 uint32_t sample_count,
                                                 uint64_t *out_stencil_offset,
                                                 NmA740Tiled63Layout *out_stencil_layout) {
    if (!out_stencil_offset || !out_stencil_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmA740Tiled63Layout d_layout{};
    NmEmitStatus dst = nm_a740_compute_tiled63_layout(
        width, height, NM_FMT_DEPTH32_FLOAT, sample_count, 1u, &d_layout);
    if (dst != NM_EMIT_OK) {
        return dst;
    }
    const uint32_t eff_depth_stride = depth_stride_bytes ? depth_stride_bytes : d_layout.pixel_pitch;
    if (eff_depth_stride < d_layout.pixel_pitch || (eff_depth_stride % d_layout.pitch_align_bytes) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    const uint64_t depth_layer = align_up_u64(
        static_cast<uint64_t>(d_layout.pixel_height_aligned) * static_cast<uint64_t>(eff_depth_stride),
        NM_A740_UBWC_BASE_ALIGN);
    NmEmitStatus sst = nm_a740_compute_tiled63_layout(
        width, height, NM_FMT_STENCIL8, sample_count, 1u, out_stencil_layout);
    if (sst != NM_EMIT_OK) {
        return sst;
    }
    *out_stencil_offset = depth_layer;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_compute_d32s8_stencil_plane_ubwc(uint32_t width,
                                                      uint32_t height,
                                                      uint32_t sample_count,
                                                      uint64_t *out_stencil_offset,
                                                      NmA740Tiled63Layout *out_stencil_layout) {
    if (!out_stencil_offset || !out_stencil_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmA740Ubwc4Layout d_ubwc{};
    NmEmitStatus dst = nm_a740_compute_ubwc4_layout(
        width, height, NM_FMT_DEPTH32_FLOAT, sample_count, 1u, 1u, &d_ubwc);
    if (dst != NM_EMIT_OK) {
        return dst;
    }
    NmEmitStatus sst = nm_a740_compute_tiled63_layout(
        width, height, NM_FMT_STENCIL8, sample_count, 1u, out_stencil_layout);
    if (sst != NM_EMIT_OK) {
        return sst;
    }
    *out_stencil_offset = d_ubwc.pixel_offset + static_cast<uint64_t>(d_ubwc.pixel_layer_size);
    return NM_EMIT_OK;
}

} // extern "C"
