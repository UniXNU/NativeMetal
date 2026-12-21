// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adreno 740 (0x43050a01) 64-byte Bindless Descriptor Packer.
// Cross-checked word-for-word against golden `05_ycbcr_video__pid661__sub1.txt:2610-2645`
// and Mesa 85fda3b36405 `fd6_view.cc` + `tu_sampler.cc`.

#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/descriptors_chip.hpp"
#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/ubwc_a740.h"

#include <algorithm>
#include <cstring>

namespace {

bool map_tex_format(uint16_t fmt, uint16_t layout, enum a6xx_format &hw_fmt,
                    enum a3xx_color_swap &swap, bool &srgb, bool &is_ycbcr_2plane) {
    swap = WZYX;
    srgb = false;
    is_ycbcr_2plane = false;
    switch (fmt) {
        case NM_FMT_A8_UNORM:
            hw_fmt = FMT6_A8_UNORM;
            return true;
        case NM_FMT_R8_UNORM:
            hw_fmt = FMT6_8_UNORM;
            return true;
        case NM_FMT_R8_UNORM_SRGB:
            hw_fmt = FMT6_8_UNORM;
            srgb = true;
            return true;
        case NM_FMT_R8_SNORM:
            hw_fmt = FMT6_8_SNORM;
            return true;
        case NM_FMT_R8_UINT:
        case NM_FMT_STENCIL8:
            hw_fmt = FMT6_8_UINT;
            return true;
        case NM_FMT_R8_SINT:
            hw_fmt = FMT6_8_SINT;
            return true;
        case NM_FMT_R16_UNORM:
        case NM_FMT_DEPTH16_UNORM:
            hw_fmt = FMT6_16_UNORM;
            return true;
        case NM_FMT_R16_SNORM:
            hw_fmt = FMT6_16_SNORM;
            return true;
        case NM_FMT_R16_UINT:
            hw_fmt = FMT6_16_UINT;
            return true;
        case NM_FMT_R16_SINT:
            hw_fmt = FMT6_16_SINT;
            return true;
        case NM_FMT_R16_FLOAT:
            hw_fmt = FMT6_16_FLOAT;
            return true;
        case NM_FMT_RG8_UNORM:
            hw_fmt = FMT6_8_8_UNORM;
            return true;
        case NM_FMT_RG8_UNORM_SRGB:
            hw_fmt = FMT6_8_8_UNORM;
            srgb = true;
            return true;
        case NM_FMT_RG8_SNORM:
            hw_fmt = FMT6_8_8_SNORM;
            return true;
        case NM_FMT_RG8_UINT:
            hw_fmt = FMT6_8_8_UINT;
            return true;
        case NM_FMT_RG8_SINT:
            hw_fmt = FMT6_8_8_SINT;
            return true;
        // Packed 16-bit Metal formats name components from the least significant bit
        // (B5G6R5 = PIPE_FORMAT_B5G6R5_UNORM, A1BGR5 = A1B5G5R5, ABGR4 = A4B4G4R4,
        // BGR5A1 = B5G5R5A1); formats and swaps from Mesa fd6_format_table.c.
        case NM_FMT_B5G6R5_UNORM:
            hw_fmt = FMT6_5_6_5_UNORM;
            swap = WXYZ;
            return true;
        case NM_FMT_A1BGR5_UNORM:
            if (layout == NM_LAYOUT_LINEAR) {
                hw_fmt = FMT6_1_5_5_5_UNORM;
                swap = WXYZ;
            } else {
                hw_fmt = FMT6_5_5_5_1_UNORM;
                swap = XYZW;
            }
            return true;
        case NM_FMT_ABGR4_UNORM:
            hw_fmt = FMT6_4_4_4_4_UNORM;
            swap = XYZW;
            return true;
        case NM_FMT_BGR5A1_UNORM:
            hw_fmt = FMT6_5_5_5_1_UNORM;
            swap = WXYZ;
            return true;
        case NM_FMT_R32_UINT:
            hw_fmt = FMT6_32_UINT;
            return true;
        case NM_FMT_R32_SINT:
            hw_fmt = FMT6_32_SINT;
            return true;
        case NM_FMT_R32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8:
            hw_fmt = FMT6_32_FLOAT;
            return true;
        case NM_FMT_RG16_UNORM:
            hw_fmt = FMT6_16_16_UNORM;
            return true;
        case NM_FMT_RG16_SNORM:
            hw_fmt = FMT6_16_16_SNORM;
            return true;
        case NM_FMT_RG16_UINT:
            hw_fmt = FMT6_16_16_UINT;
            return true;
        case NM_FMT_RG16_SINT:
            hw_fmt = FMT6_16_16_SINT;
            return true;
        case NM_FMT_RG16_FLOAT:
            hw_fmt = FMT6_16_16_FLOAT;
            return true;
        case NM_FMT_RGBA8_UNORM:
            hw_fmt = FMT6_8_8_8_8_UNORM;
            return true;
        case NM_FMT_RGBA8_UNORM_SRGB:
            hw_fmt = FMT6_8_8_8_8_UNORM;
            srgb = true;
            return true;
        case NM_FMT_RGBA8_SNORM:
            hw_fmt = FMT6_8_8_8_8_SNORM;
            return true;
        case NM_FMT_RGBA8_UINT:
            hw_fmt = FMT6_8_8_8_8_UINT;
            return true;
        case NM_FMT_RGBA8_SINT:
            hw_fmt = FMT6_8_8_8_8_SINT;
            return true;
        case NM_FMT_BGRA8_UNORM:
            hw_fmt = FMT6_8_8_8_8_UNORM;
            swap = WXYZ;
            return true;
        case NM_FMT_BGRA8_UNORM_SRGB:
            hw_fmt = FMT6_8_8_8_8_UNORM;
            swap = WXYZ;
            srgb = true;
            return true;
        case NM_FMT_RGB10A2_UNORM:
            // TPL1 texture format is FMT6_10_10_10_2_UNORM (NOT _DEST which is RB-only, #203.5).
            hw_fmt = FMT6_10_10_10_2_UNORM;
            return true;
        case NM_FMT_RGB10A2_UINT:
            hw_fmt = FMT6_10_10_10_2_UINT;
            return true;
        case NM_FMT_BGR10A2_UNORM:
            hw_fmt = FMT6_10_10_10_2_UNORM;
            swap = WXYZ;
            return true;
        case NM_FMT_RG11B10_FLOAT:
            hw_fmt = FMT6_11_11_10_FLOAT;
            return true;
        case NM_FMT_RGB9E5_FLOAT:
            hw_fmt = FMT6_9_9_9_E5_FLOAT;
            return true;
        case NM_FMT_RG32_UINT:
            hw_fmt = FMT6_32_32_UINT;
            return true;
        case NM_FMT_RG32_SINT:
            hw_fmt = FMT6_32_32_SINT;
            return true;
        case NM_FMT_RG32_FLOAT:
            hw_fmt = FMT6_32_32_FLOAT;
            return true;
        case NM_FMT_RGBA16_UNORM:
            hw_fmt = FMT6_16_16_16_16_UNORM;
            return true;
        case NM_FMT_RGBA16_SNORM:
            hw_fmt = FMT6_16_16_16_16_SNORM;
            return true;
        case NM_FMT_RGBA16_UINT:
            hw_fmt = FMT6_16_16_16_16_UINT;
            return true;
        case NM_FMT_RGBA16_SINT:
            hw_fmt = FMT6_16_16_16_16_SINT;
            return true;
        case NM_FMT_RGBA16_FLOAT:
            hw_fmt = FMT6_16_16_16_16_FLOAT;
            return true;
        case NM_FMT_RGBA32_UINT:
            hw_fmt = FMT6_32_32_32_32_UINT;
            return true;
        case NM_FMT_RGBA32_SINT:
            hw_fmt = FMT6_32_32_32_32_SINT;
            return true;
        case NM_FMT_RGBA32_FLOAT:
            hw_fmt = FMT6_32_32_32_32_FLOAT;
            return true;
        case NM_FMT_GBGR422:
            hw_fmt = FMT6_R8G8R8B8_422_UNORM;
            return true;
        case NM_FMT_BGRG422:
            hw_fmt = FMT6_G8R8B8R8_422_UNORM;
            return true;
        // Desktop BC1-BC7 4x4 block-compressed formats (Mesa 85fda3b36405 fd6_format_table.c:308-329).
        case NM_FMT_BC1_RGBA:
            hw_fmt = FMT6_DXT1;
            return true;
        case NM_FMT_BC1_RGBA_SRGB:
            hw_fmt = FMT6_DXT1;
            srgb = true;
            return true;
        case NM_FMT_BC2_RGBA:
            hw_fmt = FMT6_DXT3;
            return true;
        case NM_FMT_BC2_RGBA_SRGB:
            hw_fmt = FMT6_DXT3;
            srgb = true;
            return true;
        case NM_FMT_BC3_RGBA:
            hw_fmt = FMT6_DXT5;
            return true;
        case NM_FMT_BC3_RGBA_SRGB:
            hw_fmt = FMT6_DXT5;
            srgb = true;
            return true;
        case NM_FMT_BC4_R_UNORM:
            hw_fmt = FMT6_RGTC1_UNORM_FAST;
            return true;
        case NM_FMT_BC4_R_SNORM:
            hw_fmt = FMT6_RGTC1_SNORM_FAST;
            return true;
        case NM_FMT_BC5_RG_UNORM:
            hw_fmt = FMT6_RGTC2_UNORM_FAST;
            return true;
        case NM_FMT_BC5_RG_SNORM:
            hw_fmt = FMT6_RGTC2_SNORM_FAST;
            return true;
        case NM_FMT_BC6H_RGB_FLOAT:
            hw_fmt = FMT6_BPTC_FLOAT;
            return true;
        case NM_FMT_BC6H_RGB_UFLOAT:
            hw_fmt = FMT6_BPTC_UFLOAT;
            return true;
        case NM_FMT_BC7_RGBA_UNORM:
            hw_fmt = FMT6_BPTC;
            return true;
        case NM_FMT_BC7_RGBA_UNORM_SRGB:
            hw_fmt = FMT6_BPTC;
            srgb = true;
            return true;
        // Mobile ETC2 / EAC 4x4 block-compressed formats (Mesa fd6_format_table.c:297-306).
        case NM_FMT_EAC_R11_UNORM:
            hw_fmt = FMT6_ETC2_R11_UNORM;
            return true;
        case NM_FMT_EAC_R11_SNORM:
            hw_fmt = FMT6_ETC2_R11_SNORM;
            return true;
        case NM_FMT_EAC_RG11_UNORM:
            hw_fmt = FMT6_ETC2_RG11_UNORM;
            return true;
        case NM_FMT_EAC_RG11_SNORM:
            hw_fmt = FMT6_ETC2_RG11_SNORM;
            return true;
        case NM_FMT_EAC_RGBA8:
            hw_fmt = FMT6_ETC2_RGBA8;
            return true;
        case NM_FMT_EAC_RGBA8_SRGB:
            hw_fmt = FMT6_ETC2_RGBA8;
            srgb = true;
            return true;
        case NM_FMT_ETC2_RGB8:
            hw_fmt = FMT6_ETC2_RGB8;
            return true;
        case NM_FMT_ETC2_RGB8_SRGB:
            hw_fmt = FMT6_ETC2_RGB8;
            srgb = true;
            return true;
        case NM_FMT_ETC2_RGB8A1:
            hw_fmt = FMT6_ETC2_RGB8A1;
            return true;
        case NM_FMT_ETC2_RGB8A1_SRGB:
            hw_fmt = FMT6_ETC2_RGB8A1;
            srgb = true;
            return true;
        // Mobile ASTC sRGB / LDR / HDR formats (Mesa fd6_format_table.c:331-374; Adreno 750 has_astc_hdr=true).
        case NM_FMT_ASTC_4X4_SRGB:   hw_fmt = FMT6_ASTC_4x4;   srgb = true; return true;
        case NM_FMT_ASTC_5X4_SRGB:   hw_fmt = FMT6_ASTC_5x4;   srgb = true; return true;
        case NM_FMT_ASTC_5X5_SRGB:   hw_fmt = FMT6_ASTC_5x5;   srgb = true; return true;
        case NM_FMT_ASTC_6X5_SRGB:   hw_fmt = FMT6_ASTC_6x5;   srgb = true; return true;
        case NM_FMT_ASTC_6X6_SRGB:   hw_fmt = FMT6_ASTC_6x6;   srgb = true; return true;
        case NM_FMT_ASTC_8X5_SRGB:   hw_fmt = FMT6_ASTC_8x5;   srgb = true; return true;
        case NM_FMT_ASTC_8X6_SRGB:   hw_fmt = FMT6_ASTC_8x6;   srgb = true; return true;
        case NM_FMT_ASTC_8X8_SRGB:   hw_fmt = FMT6_ASTC_8x8;   srgb = true; return true;
        case NM_FMT_ASTC_10X5_SRGB:  hw_fmt = FMT6_ASTC_10x5;  srgb = true; return true;
        case NM_FMT_ASTC_10X6_SRGB:  hw_fmt = FMT6_ASTC_10x6;  srgb = true; return true;
        case NM_FMT_ASTC_10X8_SRGB:  hw_fmt = FMT6_ASTC_10x8;  srgb = true; return true;
        case NM_FMT_ASTC_10X10_SRGB: hw_fmt = FMT6_ASTC_10x10; srgb = true; return true;
        case NM_FMT_ASTC_12X10_SRGB: hw_fmt = FMT6_ASTC_12x10; srgb = true; return true;
        case NM_FMT_ASTC_12X12_SRGB: hw_fmt = FMT6_ASTC_12x12; srgb = true; return true;
        case NM_FMT_ASTC_4X4_LDR:
        case NM_FMT_ASTC_4X4_HDR:    hw_fmt = FMT6_ASTC_4x4;   return true;
        case NM_FMT_ASTC_5X4_LDR:
        case NM_FMT_ASTC_5X4_HDR:    hw_fmt = FMT6_ASTC_5x4;   return true;
        case NM_FMT_ASTC_5X5_LDR:
        case NM_FMT_ASTC_5X5_HDR:    hw_fmt = FMT6_ASTC_5x5;   return true;
        case NM_FMT_ASTC_6X5_LDR:
        case NM_FMT_ASTC_6X5_HDR:    hw_fmt = FMT6_ASTC_6x5;   return true;
        case NM_FMT_ASTC_6X6_LDR:
        case NM_FMT_ASTC_6X6_HDR:    hw_fmt = FMT6_ASTC_6x6;   return true;
        case NM_FMT_ASTC_8X5_LDR:
        case NM_FMT_ASTC_8X5_HDR:    hw_fmt = FMT6_ASTC_8x5;   return true;
        case NM_FMT_ASTC_8X6_LDR:
        case NM_FMT_ASTC_8X6_HDR:    hw_fmt = FMT6_ASTC_8x6;   return true;
        case NM_FMT_ASTC_8X8_LDR:
        case NM_FMT_ASTC_8X8_HDR:    hw_fmt = FMT6_ASTC_8x8;   return true;
        case NM_FMT_ASTC_10X5_LDR:
        case NM_FMT_ASTC_10X5_HDR:   hw_fmt = FMT6_ASTC_10x5;  return true;
        case NM_FMT_ASTC_10X6_LDR:
        case NM_FMT_ASTC_10X6_HDR:   hw_fmt = FMT6_ASTC_10x6;  return true;
        case NM_FMT_ASTC_10X8_LDR:
        case NM_FMT_ASTC_10X8_HDR:   hw_fmt = FMT6_ASTC_10x8;  return true;
        case NM_FMT_ASTC_10X10_LDR:
        case NM_FMT_ASTC_10X10_HDR:  hw_fmt = FMT6_ASTC_10x10; return true;
        case NM_FMT_ASTC_12X10_LDR:
        case NM_FMT_ASTC_12X10_HDR:  hw_fmt = FMT6_ASTC_12x10; return true;
        case NM_FMT_ASTC_12X12_LDR:
        case NM_FMT_ASTC_12X12_HDR:  hw_fmt = FMT6_ASTC_12x12; return true;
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

enum a6xx_tex_clamp map_addr_mode(uint32_t m) {
    switch (m) {
        case NM_A740_ADDR_REPEAT:          return A6XX_TEX_REPEAT;
        case NM_A740_ADDR_MIRROR_REPEAT:   return A6XX_TEX_MIRROR_REPEAT;
        case NM_A740_ADDR_CLAMP_TO_BORDER: return A6XX_TEX_CLAMP_TO_BORDER;
        case NM_A740_ADDR_MIRROR_CLAMP:    return A6XX_TEX_MIRROR_CLAMP;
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

uint32_t tex_format_cpp(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_A8_UNORM:
        case NM_FMT_R8_UNORM:
        case NM_FMT_R8_UNORM_SRGB:
        case NM_FMT_R8_SNORM:
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_STENCIL8:              return 1u;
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
        case NM_FMT_GBGR422:
        case NM_FMT_BGRG422:
        case NM_FMT_B5G6R5_UNORM:
        case NM_FMT_A1BGR5_UNORM:
        case NM_FMT_ABGR4_UNORM:
        case NM_FMT_BGR5A1_UNORM:
        case NM_FMT_DEPTH16_UNORM:         return 2u;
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
        case NM_FMT_RGBA16_FLOAT:          return 8u;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:          return 16u;
        default:                           return 0u;
    }
}

void tex_format_block_dims(uint16_t fmt, uint32_t &bw, uint32_t &bh) {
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

uint32_t tex_format_block_bytes(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_BC1_RGBA:
        case NM_FMT_BC1_RGBA_SRGB:
        case NM_FMT_BC4_R_UNORM:
        case NM_FMT_BC4_R_SNORM:
        case NM_FMT_EAC_R11_UNORM:
        case NM_FMT_EAC_R11_SNORM:
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
        case NM_FMT_ETC2_RGB8A1:
        case NM_FMT_ETC2_RGB8A1_SRGB:
            return 8u;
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
        case NM_FMT_ASTC_12X12_HDR:
            return 16u;
        default:
            return tex_format_cpp(fmt);
    }
}

void format_default_swizzle(uint16_t fmt, enum a6xx_tex_swiz base[4]) {
    // Exact match to Mesa 85fda3b36405 fdl6_format_swiz() (fd6_view.cc:31-118) & golden A740
    // captures (3,138/3,138 R/RG descriptors set SWIZ_X=X, SWIZ_Y=Y, SWIZ_Z=Z, SWIZ_W=ONE):
    // Adreno TPL1 natively fills missing G/B channels with 0 on in-bounds R*/RG* fetches while
    // keeping Y/Z untouched for border-color sampling, and forces SWIZ_W = A6XX_TEX_ONE on all
    // non-alpha formats (R*, RG*, RG11B10_FLOAT, Depth/Stencil) while leaving A8_UNORM (native
    // FMT6_A8_UNORM) and RGBA/BGRA/YCbCr at (X, Y, Z, W).
    base[0] = A6XX_TEX_X;
    base[1] = A6XX_TEX_Y;
    base[2] = A6XX_TEX_Z;
    base[3] = A6XX_TEX_W;
    switch (fmt) {
        case NM_FMT_R8_UNORM:
        case NM_FMT_R8_UNORM_SRGB:
        case NM_FMT_R8_SNORM:
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_STENCIL8:
        case NM_FMT_R16_UNORM:
        case NM_FMT_R16_SNORM:
        case NM_FMT_DEPTH16_UNORM:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_R16_FLOAT:
        case NM_FMT_B5G6R5_UNORM:
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8:
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_UNORM_SRGB:
        case NM_FMT_RG8_SNORM:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RG16_SNORM:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RG16_FLOAT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RG11B10_FLOAT:
        case NM_FMT_RGB9E5_FLOAT:
        case NM_FMT_BC4_R_UNORM:
        case NM_FMT_BC4_R_SNORM:
        case NM_FMT_BC5_RG_UNORM:
        case NM_FMT_BC5_RG_SNORM:
        case NM_FMT_BC6H_RGB_FLOAT:
        case NM_FMT_BC6H_RGB_UFLOAT:
        case NM_FMT_EAC_R11_UNORM:
        case NM_FMT_EAC_R11_SNORM:
        case NM_FMT_EAC_RG11_UNORM:
        case NM_FMT_EAC_RG11_SNORM:
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
            base[3] = A6XX_TEX_ONE;
            break;
        case NM_FMT_GBGR422:
        case NM_FMT_BGRG422:
            // Match Mesa fd6_view.cc:44-68 & Metal GBGR422/BGRG422 spec:
            // Adreno TPL1 decodes 4:2:2 into (X=Y, Y=Cb/U, Z=Cr/V) with WZYX swap;
            // swizzle to Metal (.r=Cr/V, .g=Y, .b=Cb/U, .a=1.0).
            base[0] = A6XX_TEX_Z;
            base[1] = A6XX_TEX_X;
            base[2] = A6XX_TEX_Y;
            base[3] = A6XX_TEX_ONE;
            break;
        default:
            break;
    }
}

bool map_swizzle_channel(uint8_t swiz, const enum a6xx_tex_swiz base[4], int ch_idx,
                         enum a6xx_tex_swiz &out) {
    switch (swiz) {
        case NM_A740_SWIZ_DEFAULT: out = base[ch_idx]; return true;
        case NM_A740_SWIZ_ZERO:    out = A6XX_TEX_ZERO; return true;
        case NM_A740_SWIZ_ONE:     out = A6XX_TEX_ONE; return true;
        case NM_A740_SWIZ_RED:     out = base[0]; return true;
        case NM_A740_SWIZ_GREEN:   out = base[1]; return true;
        case NM_A740_SWIZ_BLUE:    out = base[2]; return true;
        case NM_A740_SWIZ_ALPHA:   out = base[3]; return true;
        default:                   return false;
    }
}

// a6xx_tex_swiz (A6XX/A7XX TEX_MEMOBJ_0 encoding) -> a8xx_tex_swiz (A8XX TEX_MEMOBJ_3 encoding,
// Mesa fd6_format_table.h fdl8_swiz).
[[maybe_unused]] enum a8xx_tex_swiz a8xx_swiz(enum a6xx_tex_swiz s) {
    switch (s) {
        case A6XX_TEX_X:    return A8XX_SWIZ_X;
        case A6XX_TEX_Y:    return A8XX_SWIZ_Y;
        case A6XX_TEX_Z:    return A8XX_SWIZ_Z;
        case A6XX_TEX_W:    return A8XX_SWIZ_W;
        case A6XX_TEX_ZERO: return A8XX_SWIZ_ZERO;
        case A6XX_TEX_ONE:  return A8XX_SWIZ_ONE;
    }
    return A8XX_SWIZ_IDENTITY;
}

[[maybe_unused]] uint32_t a8xx_texswiz(enum a6xx_tex_swiz x, enum a6xx_tex_swiz y,
                                       enum a6xx_tex_swiz z, enum a6xx_tex_swiz w) {
    return A8XX_TEX_MEMOBJ_3_SWIZ_X(a8xx_swiz(x)) | A8XX_TEX_MEMOBJ_3_SWIZ_Y(a8xx_swiz(y)) |
           A8XX_TEX_MEMOBJ_3_SWIZ_Z(a8xx_swiz(z)) | A8XX_TEX_MEMOBJ_3_SWIZ_W(a8xx_swiz(w));
}

// A8XX buffer view (Mesa fd6_view.cc fdl6_buffer_view_init<A8XX>): byte base address (no 64 B
// alignment / STARTOFFSETTEXELS), element count in WIDTH[14:0] + HEIGHT[29:15].
[[maybe_unused]] void pack_a8xx_buffer_view(uint64_t va, uint32_t elements, enum a6xx_format fmt,
                                            enum a3xx_color_swap swap, bool srgb,
                                            const enum a6xx_tex_swiz swiz[4], uint32_t out_dwords[16]) {
    out_dwords[0] = A8XX_TEX_MEMOBJ_0_INSTANCE_DESC_BASE_LO(static_cast<uint32_t>(va));
    out_dwords[1] =
        A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((va >> 32u) & 0x1FFFFULL)) |
        A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) |
        A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(1);
    out_dwords[2] =
        A8XX_TEX_MEMOBJ_2_WIDTH(elements & 0x7FFFu) |
        A8XX_TEX_MEMOBJ_2_HEIGHT(elements >> 15u) |
        A8XX_TEX_MEMOBJ_2_SAMPLES(MSAA_ONE);
    out_dwords[3] =
        A8XX_TEX_MEMOBJ_3_FMT(fmt) |
        A8XX_TEX_MEMOBJ_3_SWAP(swap) |
        a8xx_texswiz(swiz[0], swiz[1], swiz[2], swiz[3]);
    out_dwords[4] = A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR) | (srgb ? A8XX_TEX_MEMOBJ_4_SRGB : 0u);
}

// Mesa freedreno_devices.py a8xx_base max_texel_buffer_range_elements.
constexpr uint64_t kA8xxMaxBufferElems = (1ULL << 29u) - 1ULL;
constexpr enum a6xx_tex_swiz kIdentitySwiz[4] = {A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_W};

} // namespace

extern "C" {

NmEmitStatus nm_a740_compute_linear_mip_layout_ex(uint32_t width0, uint32_t height0,
                                                  uint16_t pixel_format, uint32_t mip_levels,
                                                  uint32_t array_layers, uint32_t pitch0_override,
                                                  NmA740LinearMipLayout *out_layout) {
    if (!out_layout || width0 == 0 || height0 == 0 || width0 > 16384u || height0 > 16384u ||
        mip_levels == 0 || mip_levels > NM_A740_MAX_MIP_LEVELS ||
        array_layers == 0 || array_layers > 2048u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    uint32_t bw = 1u, bh = 1u;
    tex_format_block_dims(pixel_format, bw, bh);
    const uint32_t cpp = tex_format_block_bytes(pixel_format);
    if (cpp == 0) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    std::memset(out_layout, 0, sizeof(*out_layout));

    // Exact Mesa 85fda3b36405 fd6_layout.c & freedreno_layout.h `fdl_pitch`:
    // pitchalign_shift = 6 (64B), pitch0 = align(ceil(width0 / bw) * cpp, 64) (or caller pitch0_override),
    // pitch(L) = align(max(pitch0 >> L, 1), 64), last-level nblocksy aligned up to 4.
    constexpr uint32_t kPitchAlignShift = 6u;
    constexpr uint32_t kPitchAlign = 1u << kPitchAlignShift;
    const uint64_t nblocksx0 = (static_cast<uint64_t>(width0) + bw - 1u) / bw;
    const uint64_t raw_pitch0 = nblocksx0 * static_cast<uint64_t>(cpp);
    const uint64_t min_pitch0_64 = (raw_pitch0 + (kPitchAlign - 1u)) & ~static_cast<uint64_t>(kPitchAlign - 1u);
    if (min_pitch0_64 == 0 || min_pitch0_64 > 0x0FFFFFC0ULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    uint32_t pitch0 = static_cast<uint32_t>(min_pitch0_64);
    if (pitch0_override != 0u) {
        if ((pitch0_override & (kPitchAlign - 1u)) != 0u || pitch0_override < pitch0) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        if (pitch0_override > 0x0FFFFFC0u) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        pitch0 = pitch0_override;
    }

    uint64_t offset = 0u;
    for (uint32_t lvl = 0; lvl < mip_levels; ++lvl) {
        const uint32_t h_raw = std::max<uint32_t>(1u, height0 >> lvl);
        const uint32_t nblocksy = (h_raw + bh - 1u) / bh;
        const uint32_t h_eff = (lvl == mip_levels - 1u) ? ((nblocksy + 3u) & ~3u) : nblocksy;
        const uint32_t min_p = std::max<uint32_t>(1u, pitch0 >> lvl);
        const uint32_t pitch_l = (min_p + (kPitchAlign - 1u)) & ~(kPitchAlign - 1u);
        const uint64_t size_l = static_cast<uint64_t>(pitch_l) * static_cast<uint64_t>(h_eff);
        if (offset > UINT32_MAX - size_l) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        out_layout->level_offset[lvl] = static_cast<uint32_t>(offset);
        out_layout->level_pitch[lvl] = pitch_l;
        out_layout->level_size[lvl] = static_cast<uint32_t>(size_l);
        offset += size_l;
    }
    const uint64_t layer_sz = (offset + 4095ULL) & ~4095ULL;
    if (layer_sz == 0 || layer_sz > 0xFFFFF000ULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    const uint64_t total_bytes = layer_sz * static_cast<uint64_t>(array_layers);

    out_layout->width0 = width0;
    out_layout->height0 = height0;
    out_layout->mip_levels = mip_levels;
    out_layout->array_layers = array_layers;
    out_layout->cpp = cpp;
    out_layout->pitchalign_shift = kPitchAlignShift;
    out_layout->layer_size_bytes = static_cast<uint32_t>(layer_sz);
    out_layout->total_bo_bytes = total_bytes;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_compute_linear_mip_layout(uint32_t width0, uint32_t height0,
                                               uint16_t pixel_format, uint32_t mip_levels,
                                               uint32_t array_layers,
                                               NmA740LinearMipLayout *out_layout) {
    return nm_a740_compute_linear_mip_layout_ex(
        width0, height0, pixel_format, mip_levels, array_layers, 0u, out_layout);
}

NmEmitStatus nm_a740_compute_tiled63_mip_layout_ex(uint32_t width0, uint32_t height0,
                                                   uint16_t pixel_format, uint32_t mip_levels,
                                                   uint32_t array_layers, uint32_t pitch0_override,
                                                   NmA740LinearMipLayout *out_layout) {
    if (!out_layout || width0 == 0 || height0 == 0 || width0 > 16384u || height0 > 16384u ||
        mip_levels == 0 || mip_levels > NM_A740_MAX_MIP_LEVELS ||
        array_layers == 0 || array_layers > 2048u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 ||
        pixel_format == NM_FMT_YCBCR_420V || pixel_format == NM_FMT_YCBCR_420F ||
        pixel_format == NM_FMT_YCBCR_P010) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    NmA740Tiled63Layout base_t{};
    NmEmitStatus tst = nm_a740_compute_tiled63_layout(width0, height0, pixel_format, 1u, 1u, &base_t);
    if (tst != NM_EMIT_OK) {
        return tst;
    }
    uint32_t bw = 1u, bh = 1u;
    tex_format_block_dims(pixel_format, bw, bh);
    const uint32_t pitch_align = base_t.pitch_align_bytes;
    const uint32_t height_align = base_t.height_align;
    uint32_t pitch0 = base_t.pixel_pitch;
    if (pitch0_override != 0u) {
        if ((pitch0_override % pitch_align) != 0u || pitch0_override < pitch0) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        if (pitch0_override > 0x3FFFC0u) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        pitch0 = pitch0_override;
    }

    std::memset(out_layout, 0, sizeof(*out_layout));
    uint64_t offset = 0u;
    for (uint32_t lvl = 0; lvl < mip_levels; ++lvl) {
        const uint32_t h_raw = std::max<uint32_t>(1u, height0 >> lvl);
        const uint32_t nblocksy = (h_raw + bh - 1u) / bh;
        const uint32_t h_eff = ((nblocksy + height_align - 1u) / height_align) * height_align;
        const uint32_t min_p = std::max<uint32_t>(1u, pitch0 >> lvl);
        const uint32_t pitch_l = ((min_p + pitch_align - 1u) / pitch_align) * pitch_align;
        const uint64_t size_l = static_cast<uint64_t>(pitch_l) * static_cast<uint64_t>(h_eff);
        if (offset > UINT32_MAX - size_l) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        out_layout->level_offset[lvl] = static_cast<uint32_t>(offset);
        out_layout->level_pitch[lvl] = pitch_l;
        out_layout->level_size[lvl] = static_cast<uint32_t>(size_l);
        offset += size_l;
    }
    const uint64_t layer_sz = (offset + 4095ULL) & ~4095ULL;
    if (layer_sz == 0 || layer_sz > 0xFFFFF000ULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    out_layout->width0 = width0;
    out_layout->height0 = height0;
    out_layout->mip_levels = mip_levels;
    out_layout->array_layers = array_layers;
    out_layout->cpp = base_t.cpp;
    out_layout->pitchalign_shift = base_t.pitchalign_rel + 6u;
    out_layout->layer_size_bytes = static_cast<uint32_t>(layer_sz);
    out_layout->total_bo_bytes = layer_sz * static_cast<uint64_t>(array_layers);
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_compute_tiled63_mip_layout(uint32_t width0, uint32_t height0,
                                                uint16_t pixel_format, uint32_t mip_levels,
                                                uint32_t array_layers,
                                                NmA740LinearMipLayout *out_layout) {
    return nm_a740_compute_tiled63_mip_layout_ex(
        width0, height0, pixel_format, mip_levels, array_layers, 0u, out_layout);
}

} // extern "C"

namespace nm::pm4 {

template <chip CHIP>
NmEmitStatus pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]) {
    if (!out_dwords || gpu_va == 0 || size_bytes == 0 || size_bytes > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((gpu_va & 0x1ULL) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }

    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);

    if constexpr (CHIP >= A8XX) {
        // Same FMT6_16_UINT primary SSBO view (FD830 keeps storage_16bit + has_isam_v), in the A8XX
        // layout. Gen8 has native 2 GiB storage-buffer ranges, so Turnip never adds the gen7 SSBO
        // emulation words 7/8/11/12 (tu_device.cc enables emulation on gen7 only). Elements are
        // rounded as below for 4 B-aligned VAs.
        const uint64_t raw_elems = ((gpu_va & 3ULL) == 0ULL)
            ? (((size_bytes + 3ULL) / 4ULL) * 2ULL)
            : ((size_bytes + 1ULL) / 2ULL);
        const uint32_t elements = std::max<uint32_t>(
            1u, static_cast<uint32_t>(std::min<uint64_t>(raw_elems, kA8xxMaxBufferElems)));
        pack_a8xx_buffer_view(gpu_va, elements, FMT6_16_UINT, WZYX, false, kIdentitySwiz, out_dwords);
        return NM_EMIT_OK;
    }

    // Match Mesa 85fda3b36405 tu_descriptor_set.cc:1140-1151 & fd6_view.cc:601-630:
    // On A740 (storage_16bit=true, has_isam_v=true), primary SSBO descriptor uses FMT6_16_UINT
    // (elem_size=2) so 16-bit (ldib.u16/stib.u16), 32-bit (ldib.u32), and 64-bit atomics all
    // bounds-check the full buffer without clipping half4 SSBOs (#203.1).
    constexpr uint32_t kElemSize = 2u;
    const uint64_t base_iova = gpu_va & ~0x3FULL;
    const uint32_t texel_offset = static_cast<uint32_t>((gpu_va & 0x3FULL) / kElemSize);
    // For 4B-aligned VAs (all page-aligned MTLBuffers & aligned slices), round 16-bit element count
    // up to an even count (4B granularity) so 8-bit/align-1 SSBO stores lowered by air-to-nir-v9 to
    // 32-bit ssbo_atomic RMW on 1..3B / non-4B-multiple tail buffers never fail TPL1 bounds checks.
    // Because gpu_va % 4 == 0 and GPU BOs are 4 KiB page-aligned, rounding up to 4B never crosses a page.
    // A6xx/A7xx TPL1 buffer descriptors encode total elements in the 27-bit WIDTH+HEIGHT field
    // (Mesa freedreno_devices.py: max_texel_buffer_range_elements = 1 << 27). Values >= (1 << 27)
    // overflow the hardware counter (e.g. 0x20000000 wraps the low 27 bits to 0, failing every
    // bounds check!). Clamp to (1 << 27) - 1 (256 MiB - 2B for FMT6_16_UINT).
    constexpr uint64_t kA7xxMaxBufferElems = (1ULL << 27u) - 1ULL;
    const uint64_t raw_elems = ((gpu_va & 3ULL) == 0ULL)
        ? (((size_bytes + 3ULL) / 4ULL) * 2ULL)
        : ((size_bytes + 1ULL) / kElemSize);
    const uint32_t elements = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::min<uint64_t>(raw_elems, kA7xxMaxBufferElems)));

    out_dwords[0] =
        A6XX_TEX_MEMOBJ_0_TILE_MODE(TILE6_LINEAR) |
        A6XX_TEX_MEMOBJ_0_SWAP(WZYX) |
        A6XX_TEX_MEMOBJ_0_FMT(FMT6_16_UINT) |
        A6XX_TEX_MEMOBJ_0_MIPLVLS(0) |
        A6XX_TEX_MEMOBJ_0_SWIZ_X(A6XX_TEX_X) |
        A6XX_TEX_MEMOBJ_0_SWIZ_Y(A6XX_TEX_Y) |
        A6XX_TEX_MEMOBJ_0_SWIZ_Z(A6XX_TEX_Z) |
        A6XX_TEX_MEMOBJ_0_SWIZ_W(A6XX_TEX_W);
    out_dwords[1] =
        A6XX_TEX_MEMOBJ_1_WIDTH(elements & 0x7FFFu) |
        A6XX_TEX_MEMOBJ_1_HEIGHT(elements >> 15u);
    if (out_dwords[1] == 0) {
        out_dwords[1] = A6XX_TEX_MEMOBJ_1_WIDTH(1);
    }
    out_dwords[2] =
        A6XX_TEX_MEMOBJ_2_STRUCTSIZETEXELS(1) |
        A6XX_TEX_MEMOBJ_2_STARTOFFSETTEXELS(texel_offset) |
        A6XX_TEX_MEMOBJ_2_TYPE(A6XX_TEX_BUFFER);
    out_dwords[4] = static_cast<uint32_t>(base_iova & 0xFFFFFFFFULL);
    out_dwords[5] = static_cast<uint32_t>((base_iova >> 32u) & 0x1FFFFULL);

    // A7XX SSBO emulation metadata (resinfo / bounds-checked 64-bit pointer fallback):
    const uint64_t encoded_size = size_bytes << 6u;
    out_dwords[7] = static_cast<uint32_t>(encoded_size & 0x07FFFFFFULL);
    out_dwords[8] = static_cast<uint32_t>((encoded_size >> 26u) & 0xFFFFFFFFULL);
    out_dwords[11] = static_cast<uint32_t>(gpu_va & 0xFFFFFFFFULL);
    out_dwords[12] = static_cast<uint32_t>((gpu_va >> 32u) & 0xFFFFFFFFULL);
    return NM_EMIT_OK;
}

template <chip CHIP>
NmEmitStatus pack_buffer_u8_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]) {
    if (!out_dwords || gpu_va == 0 || size_bytes == 0 || size_bytes > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);
    if constexpr (CHIP >= A8XX) {
        const uint32_t elements = std::max<uint32_t>(
            1u, static_cast<uint32_t>(std::min<uint64_t>(size_bytes, kA8xxMaxBufferElems)));
        pack_a8xx_buffer_view(gpu_va, elements, FMT6_8_UINT, WZYX, false, kIdentitySwiz, out_dwords);
        return NM_EMIT_OK;
    }
    // Match Mesa fd6_view.cc:601-618 for PIPE_FORMAT_R8_UINT buffer views (A6XX_TEX_BUFFER):
    // elem_size = 1 byte, STARTOFFSETTEXELS = (gpu_va & 0x3F) (6 bits, supports any 1B alignment),
    // 27-bit WIDTH+HEIGHT element count (up to 128 MiB - 1B).
    constexpr uint64_t kA7xxMaxBufferElems = (1ULL << 27u) - 1ULL;
    const uint64_t base_iova = gpu_va & ~0x3FULL;
    const uint32_t texel_offset = static_cast<uint32_t>(gpu_va & 0x3FULL);
    const uint32_t elements = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::min<uint64_t>(size_bytes, kA7xxMaxBufferElems)));

    out_dwords[0] =
        A6XX_TEX_MEMOBJ_0_TILE_MODE(TILE6_LINEAR) |
        A6XX_TEX_MEMOBJ_0_SWAP(WZYX) |
        A6XX_TEX_MEMOBJ_0_FMT(FMT6_8_UINT) |
        A6XX_TEX_MEMOBJ_0_MIPLVLS(0) |
        A6XX_TEX_MEMOBJ_0_SWIZ_X(A6XX_TEX_X) |
        A6XX_TEX_MEMOBJ_0_SWIZ_Y(A6XX_TEX_Y) |
        A6XX_TEX_MEMOBJ_0_SWIZ_Z(A6XX_TEX_Z) |
        A6XX_TEX_MEMOBJ_0_SWIZ_W(A6XX_TEX_W);
    out_dwords[1] =
        A6XX_TEX_MEMOBJ_1_WIDTH(elements & 0x7FFFu) |
        A6XX_TEX_MEMOBJ_1_HEIGHT(elements >> 15u);
    if (out_dwords[1] == 0) {
        out_dwords[1] = A6XX_TEX_MEMOBJ_1_WIDTH(1);
    }
    out_dwords[2] =
        A6XX_TEX_MEMOBJ_2_STRUCTSIZETEXELS(1) |
        A6XX_TEX_MEMOBJ_2_STARTOFFSETTEXELS(texel_offset) |
        A6XX_TEX_MEMOBJ_2_TYPE(A6XX_TEX_BUFFER);
    out_dwords[4] = static_cast<uint32_t>(base_iova & 0xFFFFFFFFULL);
    out_dwords[5] = static_cast<uint32_t>((base_iova >> 32u) & 0x1FFFFULL);
    return NM_EMIT_OK;
}

template <chip CHIP>
NmEmitStatus pack_texture_descriptor(const NmA740TextureDescParams *params, const uint8_t swizzle_rgba[4],
                                     float min_lod_clamp, uint32_t out_dwords[16]) {
    if (!params || !out_dwords || params->gpu_va == 0 || params->width == 0 || params->height == 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    enum a6xx_tex_swiz base_swiz[4];
    format_default_swizzle(params->pixel_format, base_swiz);
    enum a6xx_tex_swiz swiz_x = base_swiz[0];
    enum a6xx_tex_swiz swiz_y = base_swiz[1];
    enum a6xx_tex_swiz swiz_z = base_swiz[2];
    enum a6xx_tex_swiz swiz_w = base_swiz[3];
    if (swizzle_rgba) {
        if (!map_swizzle_channel(swizzle_rgba[0], base_swiz, 0, swiz_x) ||
            !map_swizzle_channel(swizzle_rgba[1], base_swiz, 1, swiz_y) ||
            !map_swizzle_channel(swizzle_rgba[2], base_swiz, 2, swiz_z) ||
            !map_swizzle_channel(swizzle_rgba[3], base_swiz, 3, swiz_w)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }
    if (params->layout != NM_LAYOUT_LINEAR &&
        params->layout != NM_LAYOUT_TILED_6_3 &&
        params->layout != NM_LAYOUT_UBWC_4) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    enum a6xx_format hw_fmt = FMT6_NONE;
    enum a3xx_color_swap swap = WZYX;
    bool srgb = false;
    bool is_ycbcr_2plane = false;
    if (!map_tex_format(params->pixel_format, params->layout, hw_fmt, swap, srgb, is_ycbcr_2plane)) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    // Typed texture buffer (MTLTextureTypeTextureBuffer): encode A6XX_TEX_BUFFER using
    // Mesa fd6_view.cc:601-618 (NUM_ELEMENTS split across WIDTH[14:0]/HEIGHT[29:15],
    // STRUCTSIZETEXELS=1, STARTOFFSETTEXELS=(va & 0x3f)/elem_size, 64B-aligned base IOVA).
    if (params->tex_type == NM_A740_TEX_BUFFER) {
        const uint32_t elem_size = tex_format_cpp(params->pixel_format);
        const uint32_t samples = params->sample_count ? params->sample_count : 1u;
        const uint32_t mips = params->mip_levels ? params->mip_levels : 1u;
        if (is_ycbcr_2plane || elem_size == 0u || params->layout != NM_LAYOUT_LINEAR ||
            samples > 1u || mips > 1u) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if ((params->gpu_va % elem_size) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint32_t elements = params->width;
        // max_texel_buffer_range_elements: A7XX 1 << 27 (as before), A8XX (1 << 29) - 1.
        constexpr uint32_t kMaxElements = (CHIP >= A8XX) ? static_cast<uint32_t>(kA8xxMaxBufferElems) : (1u << 27u);
        if (elements == 0u || elements > kMaxElements) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint64_t base_iova = params->gpu_va & ~0x3FULL;
        const uint32_t texel_offset = static_cast<uint32_t>((params->gpu_va & 0x3FULL) / elem_size);
        std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);
        if constexpr (CHIP >= A8XX) {
            const enum a6xx_tex_swiz swiz[4] = {swiz_x, swiz_y, swiz_z, swiz_w};
            pack_a8xx_buffer_view(params->gpu_va, elements, hw_fmt, swap, srgb, swiz, out_dwords);
            return NM_EMIT_OK;
        }
        out_dwords[0] =
            A6XX_TEX_MEMOBJ_0_TILE_MODE(TILE6_LINEAR) |
            (srgb ? A6XX_TEX_MEMOBJ_0_SRGB : 0u) |
            A6XX_TEX_MEMOBJ_0_FMT(hw_fmt) |
            A6XX_TEX_MEMOBJ_0_SWAP(swap) |
            A6XX_TEX_MEMOBJ_0_MIPLVLS(0) |
            A6XX_TEX_MEMOBJ_0_SWIZ_X(swiz_x) |
            A6XX_TEX_MEMOBJ_0_SWIZ_Y(swiz_y) |
            A6XX_TEX_MEMOBJ_0_SWIZ_Z(swiz_z) |
            A6XX_TEX_MEMOBJ_0_SWIZ_W(swiz_w);
        out_dwords[1] =
            A6XX_TEX_MEMOBJ_1_WIDTH(elements & 0x7FFFu) |
            A6XX_TEX_MEMOBJ_1_HEIGHT(elements >> 15u);
        out_dwords[2] =
            A6XX_TEX_MEMOBJ_2_STRUCTSIZETEXELS(1) |
            A6XX_TEX_MEMOBJ_2_STARTOFFSETTEXELS(texel_offset) |
            A6XX_TEX_MEMOBJ_2_TYPE(A6XX_TEX_BUFFER);
        out_dwords[4] = static_cast<uint32_t>(base_iova & 0xFFFFFFFFULL);
        out_dwords[5] = static_cast<uint32_t>((base_iova >> 32u) & 0x1FFFFULL);
        return NM_EMIT_OK;
    }

    const bool is_ubwc = (params->layout == NM_LAYOUT_UBWC_4);
    if ((params->gpu_va & 0x3FULL) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (params->width > 16384u || params->height > 16384u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    uint32_t comp_bw = 1u, comp_bh = 1u;
    tex_format_block_dims(params->pixel_format, comp_bw, comp_bh);
    const bool is_compressed = (comp_bw > 1u || comp_bh > 1u);

    if (params->stride_bytes == 0 || (params->stride_bytes & 0x3Fu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (is_compressed) {
        const uint32_t block_bytes = tex_format_block_bytes(params->pixel_format);
        const uint32_t min_row = ((params->width + comp_bw - 1u) / comp_bw) * block_bytes;
        if (params->stride_bytes < min_row) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
    }
    if (is_ycbcr_2plane) {
        if (is_ubwc) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (params->plane1_gpu_va == 0 || (params->plane1_gpu_va & 0x3FULL) != 0 ||
            params->plane1_stride_bytes == 0 || (params->plane1_stride_bytes & 0x3Fu) != 0) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        if (params->tex_type == NM_A740_TEX_3D) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
    }

    enum a6xx_tex_type hw_type = A6XX_TEX_2D;
    switch (params->tex_type) {
        case NM_A740_TEX_1D:       hw_type = A6XX_TEX_1D; break;
        case NM_A740_TEX_2D:
        case NM_A740_TEX_2D_ARRAY:
        case NM_A740_TEX_2D_MS:    hw_type = A6XX_TEX_2D; break;
        case NM_A740_TEX_CUBE:     hw_type = A6XX_TEX_CUBE; break;
        case NM_A740_TEX_3D:       hw_type = A6XX_TEX_3D; break;
        case NM_A740_TEX_BUFFER:   hw_type = A6XX_TEX_BUFFER; break;
        default:                   return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    const uint32_t samples = params->sample_count ? params->sample_count : 1u;
    enum a3xx_msaa_samples msaa = MSAA_ONE;
    switch (samples) {
        case 1: msaa = MSAA_ONE; break;
        case 2: msaa = MSAA_TWO; break;
        case 4: msaa = MSAA_FOUR; break;
        case 8: msaa = MSAA_EIGHT; break;
        default: return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    if (is_compressed && samples > 1u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    const uint32_t mips = params->mip_levels ? params->mip_levels : 1u;
    if (mips > 15u || (is_ycbcr_2plane && mips > 1u)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    const uint32_t total_layers = params->depth_or_layers ? params->depth_or_layers : 1u;
    uint32_t depth = total_layers;
    if (params->tex_type == NM_A740_TEX_CUBE) {
        if ((depth % 6u) != 0) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        depth /= 6u;
    }
    if (depth == 0 || depth > 2048u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    NmA740Ubwc4Layout ubwc{};
    NmA740Tiled63Layout tiled{};
    const bool is_tiled63 = (params->layout == NM_LAYOUT_TILED_6_3);
    const bool explicit_ubwc = (is_ubwc && params->ubwc_flag_va != 0ULL);
    uint32_t pitchalign_rel = 0u;
    uint64_t pixel_va = params->gpu_va;
    uint64_t ubwc_flag_va = params->gpu_va;
    if (is_ubwc) {
        // Mesa fd6_layout.c:140-144: Adreno A6xx/A7xx supports UBWC 4.0 on single-mip 3D textures
        // (`depth` slices with 4 KiB-aligned pixel_layer_size & flag_layer_size), but rejects 3D+mips.
        if (params->tex_type == NM_A740_TEX_1D ||
            (params->tex_type == NM_A740_TEX_3D && mips > 1u) ||
            params->tex_type == NM_A740_TEX_BUFFER) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (explicit_ubwc) {
            if ((params->gpu_va & (NM_A740_UBWC_BASE_ALIGN - 1u)) != 0ULL ||
                (params->ubwc_flag_va & (NM_A740_UBWC_BASE_ALIGN - 1u)) != 0ULL ||
                params->ubwc_flag_pitch == 0u ||
                (params->ubwc_flag_pitch & (NM_A740_UBWC_FLAG_PITCH_ALIGN - 1u)) != 0u ||
                ((params->ubwc_flag_pitch >> 6u) & 0xFFFFFF80u) != 0u ||
                params->ubwc_flag_array_pitch == 0u ||
                (params->ubwc_flag_array_pitch & (NM_A740_UBWC_FLAG_PLANE_ALIGN - 1u)) != 0u ||
                (((static_cast<uint64_t>(params->ubwc_flag_array_pitch) >> 2u) >> 4u) & 0xFFFE0000ULL) != 0ULL) {
                return NM_EMIT_ERR_INVALID_ALIGNMENT;
            }
            uint32_t bw = 0u, bh = 0u, cpp = 0u, pa_rel = 0u, h_align = 0u;
            NmEmitStatus fst = nm_a740_ubwc4_format_info(
                params->pixel_format, samples, &bw, &bh, &cpp, &pa_rel, &h_align);
            if (fst != NM_EMIT_OK) {
                return fst;
            }
            const uint32_t pa_bytes = 1u << (pa_rel + 6u);
            const uint64_t min_pitch =
                ((static_cast<uint64_t>(params->width) * cpp) + pa_bytes - 1ULL) / pa_bytes * pa_bytes;
            if (params->stride_bytes < min_pitch || (params->stride_bytes % pa_bytes) != 0u) {
                return NM_EMIT_ERR_INVALID_ALIGNMENT;
            }
            auto ceil_log2 = [](uint32_t v) -> uint32_t {
                if (v <= 1u) return 0u;
                uint32_t bits = 0u, x = v - 1u;
                while (x > 0u) { x >>= 1u; ++bits; }
                return bits;
            };
            const uint32_t h_al = ((params->height + h_align - 1u) / h_align) * h_align;
            const uint64_t def_lay =
                ((static_cast<uint64_t>(h_al) * params->stride_bytes) + 4095ULL) & ~4095ULL;
            const uint32_t eff_px_lay =
                (params->array_pitch_bytes != 0u && (params->array_pitch_bytes & 0xFFFu) == 0u)
                    ? params->array_pitch_bytes
                    : static_cast<uint32_t>(std::min<uint64_t>(def_lay, 0xFFFFF000ULL));
            ubwc.block_width = bw;
            ubwc.block_height = bh;
            ubwc.cpp = cpp;
            ubwc.pitchalign_rel = pa_rel;
            ubwc.pixel_pitch = params->stride_bytes;
            ubwc.pixel_height_aligned = h_al;
            ubwc.pixel_layer_size = eff_px_lay;
            ubwc.flag_pitch = params->ubwc_flag_pitch;
            ubwc.flag_layer_size = params->ubwc_flag_array_pitch;
            ubwc.flag_logw = ceil_log2((params->width + bw - 1u) / bw);
            ubwc.flag_logh = ceil_log2((params->height + bh - 1u) / bh);
            pitchalign_rel = pa_rel;
            pixel_va = params->gpu_va;
            ubwc_flag_va = params->ubwc_flag_va;
        } else {
            NmEmitStatus ust = nm_a740_validate_ubwc4_surface(
                params->gpu_va, 0u, 0u /* check_size=0 */,
                params->width, params->height, params->stride_bytes,
                params->pixel_format, samples, mips, total_layers, &ubwc);
            if (ust != NM_EMIT_OK) {
                return ust;
            }
            // The descriptor always uses ubwc.pixel_layer_size. A caller's array pitch only has to agree
            // when there is a second layer to address: render-pass attachments carry stride * height,
            // and rejecting that for a single-layer framebuffer-fetch view (the SYSMEM fb-fetch path in
            // emitter.cpp) dropped whole WindowServer command buffers.
            if (params->array_pitch_bytes != 0 && total_layers > 1u &&
                params->array_pitch_bytes != ubwc.pixel_layer_size) {
                return NM_EMIT_ERR_INVALID_ALIGNMENT;
            }
            pitchalign_rel = ubwc.pitchalign_rel;
            pixel_va = params->gpu_va + ubwc.pixel_offset;
            ubwc_flag_va = params->gpu_va;
        }
    } else if (is_tiled63) {
        if (params->tex_type == NM_A740_TEX_1D ||
            params->tex_type == NM_A740_TEX_BUFFER) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        const uint32_t t_layers = (params->tex_type == NM_A740_TEX_3D) ? depth : total_layers;
        NmEmitStatus tst = nm_a740_validate_tiled63_surface(
            params->gpu_va, 0u, 0u /* check_size=0 */,
            params->width, params->height, params->stride_bytes,
            params->pixel_format, samples, t_layers, &tiled);
        if (tst != NM_EMIT_OK) {
            return tst;
        }
        pitchalign_rel = tiled.pitchalign_rel;
    }

    const enum a6xx_tile_mode tile =
        (is_ubwc || is_tiled63) ? TILE6_3 : TILE6_LINEAR;
    // Mesa fd6_format_table.c:392-397 (`fd6_pipe2swap`): CCU always uses WZYX when tiled,
    // so TPL1 must also use WZYX on TILE6_3 / UBWC_4 surfaces so R<->B never swaps on silicon (#225.1).
    const enum a3xx_color_swap eff_swap = (tile != TILE6_LINEAR) ? WZYX : swap;

    // A6XX_TEX_MEMOBJ_3_ARRAY_PITCH is encoded in 4096-byte units (`!(val & 0xfff)`).
    // Multi-layer / 3D / Cube textures strictly require 4096-byte aligned array_pitch_bytes;
    // single-layer 1D/2D textures (Metal buffer-backed glyph/mask textures with arbitrary
    // `bytesPerRow * height`, and UBWC/tiled render-pass attachments read back through framebuffer
    // fetch, which carry stride * height) never index past slice 0 and cleanly fall back to the
    // layout's own layer size.
    const bool single_layer_2d =
        total_layers <= 1u &&
        params->tex_type != NM_A740_TEX_3D && params->tex_type != NM_A740_TEX_CUBE;
    uint32_t eff_array_pitch_param = params->array_pitch_bytes;
    if (eff_array_pitch_param != 0 && (eff_array_pitch_param & 0xFFFu) != 0) {
        if (single_layer_2d) {
            eff_array_pitch_param = 0u;
        } else {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
    }
    uint32_t desc_bw = 1u, desc_bh = 1u;
    tex_format_block_dims(params->pixel_format, desc_bw, desc_bh);
    const uint64_t default_rows =
        (static_cast<uint64_t>(params->height) + static_cast<uint64_t>(desc_bh) - 1ULL) /
        static_cast<uint64_t>(desc_bh);
    uint64_t default_array_pitch =
        ((static_cast<uint64_t>(params->stride_bytes) * default_rows) + 4095ULL) &
        ~4095ULL;
    if (!is_ubwc && !is_tiled63 && !is_ycbcr_2plane && eff_array_pitch_param == 0u && mips > 1u) {
        NmA740LinearMipLayout mip_l{};
        if (nm_a740_compute_linear_mip_layout_ex(
                params->width, params->height, params->pixel_format,
                mips, total_layers, params->stride_bytes, &mip_l) == NM_EMIT_OK) {
            default_array_pitch = mip_l.layer_size_bytes;
        }
    }
    uint32_t tiled_array_pitch = tiled.layer_size;
    if (is_tiled63 && eff_array_pitch_param == 0u && mips > 1u &&
        params->tex_type != NM_A740_TEX_3D) {
        NmA740LinearMipLayout tm_l{};
        if (nm_a740_compute_tiled63_mip_layout_ex(
                params->width, params->height, params->pixel_format,
                mips, total_layers, params->stride_bytes, &tm_l) == NM_EMIT_OK) {
            tiled_array_pitch = tm_l.layer_size_bytes;
        }
    }
    const uint32_t array_pitch = is_ubwc
        ? ubwc.pixel_layer_size
        : (is_tiled63
            ? (eff_array_pitch_param ? eff_array_pitch_param : tiled_array_pitch)
            : (eff_array_pitch_param
                ? eff_array_pitch_param
                : static_cast<uint32_t>(std::min<uint64_t>(default_array_pitch, 0xFFFFF000ULL))));

    uint32_t min_layersz = 0u;
    if (params->tex_type == NM_A740_TEX_3D) {
        // Mesa fd6_view.cc:341-344 + fd6_layout.c:291-324: Adreno A6xx/A7xx TPL1 requires
        // TEX_MEMOBJ_3_MIN_LAYERSZ (A8XX TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET) to match the last mip level's 4 KiB-aligned 3D slice stride
        // (using tiled pitch/height alignment when TILE6_3 + TILE_ALL).
        uint32_t bw = 1u, bh = 1u;
        tex_format_block_dims(params->pixel_format, bw, bh);
        const uint32_t cpp = tex_format_block_bytes(params->pixel_format);
        const uint32_t pitch_align = is_tiled63 ? tiled.pitch_align_bytes : 64u;
        const uint32_t height_align = is_tiled63 ? tiled.height_align : 1u;
        uint64_t slice0 = array_pitch;
        uint64_t min_3d_layer_size = 0;
        uint64_t last_slice_size = slice0;
        uint32_t prev_pitch = params->stride_bytes;
        for (uint32_t lvl = 1u; lvl < mips; ++lvl) {
            const uint32_t lw = (params->width >> lvl) ? (params->width >> lvl) : 1u;
            const uint32_t lh = (params->height >> lvl) ? (params->height >> lvl) : 1u;
            const uint32_t bx = (lw + bw - 1u) / bw;
            uint32_t by = (lh + bh - 1u) / bh;
            if (is_tiled63) {
                by = ((by + height_align - 1u) / height_align) * height_align;
            } else if (lvl == mips - 1u) {
                by = (by + 3u) & ~3u;
            }
            const uint32_t pitch_l = is_tiled63
                ? (((std::max<uint32_t>(1u, params->stride_bytes >> lvl) + pitch_align - 1u) / pitch_align) * pitch_align)
                : (((bx * cpp) + 63u) & ~63u);
            uint64_t s = 0;
            if (min_3d_layer_size != 0) {
                s = min_3d_layer_size;
            } else {
                s = slice0 >> (2u * lvl);
                if (s == 0) s = 1;
                const uint64_t min_plane = static_cast<uint64_t>(by) * static_cast<uint64_t>(pitch_l);
                if (pitch_l != prev_pitch / 2u || s < min_plane) {
                    min_3d_layer_size = s = min_plane;
                }
                if ((s & 4095ULL) != 0ULL) {
                    min_3d_layer_size = s = (s + 4095ULL) & ~4095ULL;
                }
            }
            last_slice_size = s;
            prev_pitch = pitch_l;
        }
        min_layersz = static_cast<uint32_t>(std::min<uint64_t>(last_slice_size, 15ULL * 4096ULL));
    }
    // Mesa fd6_layout.c:163-173 & fd6_view.cc:278-279:
    // Set TILE_ALL on all TILE6_3 surfaces (so all mip levels and narrow surfaces stay TILE6_3
    // matching nm_a740_compute_tiled63_mip_layout) and on all depth/stencil UBWC surfaces.
    const bool is_depth_stencil_fmt =
        (params->pixel_format == NM_FMT_DEPTH16_UNORM ||
         params->pixel_format == NM_FMT_DEPTH32_FLOAT ||
         params->pixel_format == NM_FMT_STENCIL8 ||
         params->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8);
    const bool tile_all =
        is_tiled63 ||
        (is_ubwc && (is_depth_stencil_fmt || mips > 1u || explicit_ubwc ||
                     params->tex_type == NM_A740_TEX_3D));

    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);

    if constexpr (CHIP >= A8XX) {
        // Mesa 85fda3b fd6_view.cc fdl6_view_init<A8XX>: base address first, format/swap/swizzle in
        // word 3, tile mode/TILE_ALL/SRGB/UBWC flag in word 4, row pitch in bits in word 6, layer
        // stride in word 7, LOD clamp in word 9.
        if (params->stride_bytes > (A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET__MASK >> 3u) ||
            (is_ycbcr_2plane && params->plane1_stride_bytes > (A8XX_TEX_MEMOBJ_9_UV_PITCH__MASK >> 11u))) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (is_ubwc && (ubwc.flag_layer_size & 0xFFFu) != 0u) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT; // A8XX FLAG_ARRAY_PITCH is in 4 KiB units
        }
        out_dwords[0] = A8XX_TEX_MEMOBJ_0_BASE_LO(static_cast<uint32_t>(pixel_va));
        out_dwords[1] =
            A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((pixel_va >> 32u) & 0x1FFFFULL)) |
            A8XX_TEX_MEMOBJ_1_TYPE(hw_type) |
            A8XX_TEX_MEMOBJ_1_DEPTH(depth);
        out_dwords[2] =
            A8XX_TEX_MEMOBJ_2_WIDTH(params->width) |
            A8XX_TEX_MEMOBJ_2_HEIGHT(params->height) |
            A8XX_TEX_MEMOBJ_2_SAMPLES(msaa);
        out_dwords[3] =
            A8XX_TEX_MEMOBJ_3_FMT(hw_fmt) |
            A8XX_TEX_MEMOBJ_3_SWAP(eff_swap) |
            a8xx_texswiz(swiz_x, swiz_y, swiz_z, swiz_w);
        out_dwords[4] =
            A8XX_TEX_MEMOBJ_4_TILE_MODE(tile) |
            (tile_all ? A8XX_TEX_MEMOBJ_4_TILE_ALL : 0u) |
            (srgb ? A8XX_TEX_MEMOBJ_4_SRGB : 0u);
        out_dwords[6] =
            A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET(params->stride_bytes * 8u) |
            A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET(pitchalign_rel) |
            A8XX_TEX_MEMOBJ_6_MIPLVLS(mips - 1u);
        if (is_ycbcr_2plane) {
            // Plane 1 (CbCr) base in BASE_U, chroma siting in word 7, plane 1 pitch in word 9; no
            // layer stride or LOD clamp (Mesa returns early here too). BASE_V stays 0 for these
            // bi-planar formats, as words 9/10 do in the A7XX layout.
            out_dwords[4] |= A8XX_TEX_MEMOBJ_4_BASE_U_LO(static_cast<uint32_t>(params->plane1_gpu_va));
            out_dwords[5] |= A8XX_TEX_MEMOBJ_5_BASE_U_HI(
                static_cast<uint32_t>((params->plane1_gpu_va >> 32u) & 0x1FFFFULL));
            if (params->chroma_midpoint_x) out_dwords[7] |= A8XX_TEX_MEMOBJ_7_UV_OFFSET_H(0.25f);
            if (params->chroma_midpoint_y) out_dwords[7] |= A8XX_TEX_MEMOBJ_7_UV_OFFSET_V(0.25f);
            out_dwords[9] |= A8XX_TEX_MEMOBJ_9_UV_PITCH(params->plane1_stride_bytes);
            return NM_EMIT_OK;
        }
        out_dwords[7] = A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET(array_pitch);
        if (params->tex_type == NM_A740_TEX_3D) {
            out_dwords[7] |= A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET(min_layersz);
        }
        out_dwords[9] = A8XX_TEX_MEMOBJ_9_MIN_LOD_CLAMP(std::clamp(min_lod_clamp, 0.0f, 15.996f));
        if (is_ubwc) {
            out_dwords[4] |= A8XX_TEX_MEMOBJ_4_FLAG |
                             A8XX_TEX_MEMOBJ_4_FLAG_LO(static_cast<uint32_t>(ubwc_flag_va));
            out_dwords[5] |=
                A8XX_TEX_MEMOBJ_5_FLAG_HI(static_cast<uint32_t>((ubwc_flag_va >> 32u) & 0x1FFFFULL)) |
                A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH(ubwc.flag_pitch);
            out_dwords[8] |=
                A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH(ubwc.flag_layer_size) |
                A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGW(ubwc.flag_logw) |
                A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGH(ubwc.flag_logh);
        }
        return NM_EMIT_OK;
    }

    // Match golden `05_ycbcr_video__pid661__sub1.txt:2610-2645` and Mesa `fd6_view.cc:252-339`.
    uint32_t w0 =
        A6XX_TEX_MEMOBJ_0_TILE_MODE(tile) |
        (srgb ? A6XX_TEX_MEMOBJ_0_SRGB : 0u) |
        A6XX_TEX_MEMOBJ_0_FMT(hw_fmt) |
        A6XX_TEX_MEMOBJ_0_SAMPLES(msaa) |
        A6XX_TEX_MEMOBJ_0_SWAP(eff_swap) |
        A6XX_TEX_MEMOBJ_0_SWIZ_X(swiz_x) |
        A6XX_TEX_MEMOBJ_0_SWIZ_Y(swiz_y) |
        A6XX_TEX_MEMOBJ_0_SWIZ_Z(swiz_z) |
        A6XX_TEX_MEMOBJ_0_SWIZ_W(swiz_w);
    if (is_ycbcr_2plane) {
        // Chroma midpoint bits share MIPLVLS bitfield on A6xx/A7xx (`fd6_view.cc:282-286`).
        if (params->chroma_midpoint_x) w0 |= A6XX_TEX_MEMOBJ_0_CHROMA_MIDPOINT_X;
        if (params->chroma_midpoint_y) w0 |= A6XX_TEX_MEMOBJ_0_CHROMA_MIDPOINT_Y;
    } else {
        w0 |= A6XX_TEX_MEMOBJ_0_MIPLVLS(mips - 1u);
    }

    out_dwords[0] = w0;
    out_dwords[1] =
        A6XX_TEX_MEMOBJ_1_WIDTH(params->width) |
        A6XX_TEX_MEMOBJ_1_HEIGHT(params->height);
    out_dwords[2] =
        A6XX_TEX_MEMOBJ_2_PITCHALIGN(pitchalign_rel) |
        A6XX_TEX_MEMOBJ_2_PITCH(params->stride_bytes) |
        A6XX_TEX_MEMOBJ_2_TYPE(hw_type);
    out_dwords[3] = A6XX_TEX_MEMOBJ_3_ARRAY_PITCH(array_pitch);
    if (params->tex_type == NM_A740_TEX_3D) {
        out_dwords[3] |= A6XX_TEX_MEMOBJ_3_MIN_LAYERSZ(min_layersz);
    }
    if (is_ubwc) {
        out_dwords[3] |= A6XX_TEX_MEMOBJ_3_FLAG;
    }
    if (tile_all) {
        out_dwords[3] |= A6XX_TEX_MEMOBJ_3_TILE_ALL;
    }
    out_dwords[4] = static_cast<uint32_t>(pixel_va & 0xFFFFFFFFULL);
    out_dwords[5] =
        static_cast<uint32_t>((pixel_va >> 32u) & 0x1FFFFULL) |
        A6XX_TEX_MEMOBJ_5_DEPTH(depth);

    if (is_ycbcr_2plane) {
        out_dwords[6] = A6XX_TEX_MEMOBJ_6_PLANE_PITCH(params->plane1_stride_bytes);
        out_dwords[7] = static_cast<uint32_t>(params->plane1_gpu_va & 0xFFFFFFFFULL);
        out_dwords[8] = static_cast<uint32_t>((params->plane1_gpu_va >> 32u) & 0x1FFFFULL);
    } else {
        const float clamped_lod = std::clamp(min_lod_clamp, 0.0f, 15.996f);
        out_dwords[6] = A6XX_TEX_MEMOBJ_6_MIN_LOD_CLAMP(clamped_lod);
        if (is_ubwc) {
            const uint64_t flag_va = ubwc_flag_va;
            out_dwords[7] = static_cast<uint32_t>(flag_va & 0xFFFFFFFFULL);
            out_dwords[8] = static_cast<uint32_t>((flag_va >> 32u) & 0x1FFFFULL);
            out_dwords[9] = A6XX_TEX_MEMOBJ_9_FLAG_BUFFER_ARRAY_PITCH(ubwc.flag_layer_size >> 2u);
            out_dwords[10] =
                A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_PITCH(ubwc.flag_pitch) |
                A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_LOGW(ubwc.flag_logw) |
                A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_LOGH(ubwc.flag_logh);
        }
    }
    return NM_EMIT_OK;
}

template <chip CHIP>
NmEmitStatus pack_sampler_descriptor(const NmA740SamplerDescParams *params, uint32_t out_dwords[16]) {
    if (!params || !out_dwords) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);

    const enum a6xx_tex_aniso aniso = map_aniso(params->max_anisotropy);
    const bool use_aniso = (aniso != A6XX_TEX_ANISO_1);
    const enum a6xx_tex_filter mag =
        (params->mag_filter == NM_A740_FILTER_LINEAR)
            ? (use_aniso ? A6XX_TEX_ANISO : A6XX_TEX_LINEAR)
            : A6XX_TEX_NEAREST;
    const enum a6xx_tex_filter min =
        (params->min_filter == NM_A740_FILTER_LINEAR)
            ? (use_aniso ? A6XX_TEX_ANISO : A6XX_TEX_LINEAR)
            : A6XX_TEX_NEAREST;
    const bool mip_linear = (params->mip_filter == NM_A740_MIP_LINEAR);
    const bool mip_none = (params->mip_filter == NM_A740_MIP_NONE);

    const float min_lod = std::clamp(params->lod_min_clamp, 0.0f, 15.996f);
    const float max_lod = mip_none ? 0.0f : std::clamp(params->lod_max_clamp, min_lod, 15.996f);
    const float lod_bias = std::clamp(params->lod_bias, -16.0f, 15.996f);

    enum a6xx_fast_border_color fast_bc = A6XX_BORDER_COLOR_0_0_0_0;
    switch (params->border_color) {
        case NM_A740_BORDER_OPAQUE_BLACK: fast_bc = A6XX_BORDER_COLOR_0_0_0_1; break;
        case NM_A740_BORDER_OPAQUE_WHITE: fast_bc = A6XX_BORDER_COLOR_1_1_1_1; break;
        default:                          fast_bc = A6XX_BORDER_COLOR_0_0_0_0; break;
    }

    if constexpr (CHIP >= A8XX) {
        // Mesa 85fda3b tu_sampler.cc (CHIP >= A8XX): ANISO moves into word 0, CHROMA_LINEAR into
        // word 1, and A6XX TEX_SAMP_1_MIPFILTER_LINEAR_FAR becomes TEX_SAMP_0_MIPMAPING_DIS (as in
        // the tu_clear_blit.cc A8XX blit sampler).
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
            (params->compare_enable
                 ? A8XX_TEX_SAMP_1_COMPARE_FUNC(map_sampler_compare(params->compare_func))
                 : 0u) |
            (params->chroma_linear ? A8XX_TEX_SAMP_1_CHROMA_LINEAR : 0u) |
            (params->unnormalized_coords ? A8XX_TEX_SAMP_1_UNNORM_COORDS : 0u);
        out_dwords[2] =
            A8XX_TEX_SAMP_2_FASTBORDERCOLOR(fast_bc) |
            A8XX_TEX_SAMP_2_FASTBORDERCOLOREN;
        out_dwords[3] = 0u;
        return NM_EMIT_OK;
    }

    // Match Mesa 85fda3b36405 `tu_sampler.cc:126-163` for A6xx/A7xx.
    out_dwords[0] =
        (mip_linear ? A6XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR : 0u) |
        A6XX_TEX_SAMP_0_XY_MAG(mag) |
        A6XX_TEX_SAMP_0_XY_MIN(min) |
        A6XX_TEX_SAMP_0_ANISO(aniso) |
        A6XX_TEX_SAMP_0_WRAP_S(map_addr_mode(params->addr_s)) |
        A6XX_TEX_SAMP_0_WRAP_T(map_addr_mode(params->addr_t)) |
        A6XX_TEX_SAMP_0_WRAP_R(map_addr_mode(params->addr_r)) |
        A6XX_TEX_SAMP_0_LOD_BIAS(lod_bias);

    out_dwords[1] =
        (params->unnormalized_coords ? A6XX_TEX_SAMP_1_UNNORM_COORDS : 0u) |
        (mip_none ? A6XX_TEX_SAMP_1_MIPFILTER_LINEAR_FAR : 0u) |
        A6XX_TEX_SAMP_1_MIN_LOD(min_lod) |
        A6XX_TEX_SAMP_1_MAX_LOD(max_lod) |
        (params->compare_enable
             ? A6XX_TEX_SAMP_1_COMPARE_FUNC(map_sampler_compare(params->compare_func))
             : 0u);

    out_dwords[2] =
        A6XX_TEX_SAMP_2_FASTBORDERCOLOR(fast_bc) |
        A6XX_TEX_SAMP_2_FASTBORDERCOLOREN |
        (params->chroma_linear ? A6XX_TEX_SAMP_2_CHROMA_LINEAR : 0u);
    out_dwords[3] = 0u;
    return NM_EMIT_OK;
}

#define NM_DESC_INSTANTIATE(CHIP_)                                                                  \
    template NmEmitStatus pack_buffer_descriptor<CHIP_>(uint64_t, uint64_t, uint32_t[16]);          \
    template NmEmitStatus pack_buffer_u8_descriptor<CHIP_>(uint64_t, uint64_t, uint32_t[16]);       \
    template NmEmitStatus pack_texture_descriptor<CHIP_>(const NmA740TextureDescParams *,           \
                                                         const uint8_t[4], float, uint32_t[16]);    \
    template NmEmitStatus pack_sampler_descriptor<CHIP_>(const NmA740SamplerDescParams *, uint32_t[16]);
NM_DESC_INSTANTIATE(A7XX)
#if NM_PM4_ENABLE_A8XX
NM_DESC_INSTANTIATE(A8XX)
#endif
#undef NM_DESC_INSTANTIATE

} // namespace nm::pm4

// *_for_chip dispatch: Adreno 740/750 pack A7XX descriptors; Adreno 830 packs A8XX ones in
// NM_PM4_ENABLE_A8XX builds. Any other chip is refused instead of getting the A7XX layout.
#if NM_PM4_ENABLE_A8XX
#define NM_DESC_FOR_CHIP(chip_id, fn, ...)                                                          \
    (((chip_id) == NM_ADRENO740_CHIP_ID || (chip_id) == NM_ADRENO750_CHIP_ID)                      \
         ? nm::pm4::fn<A7XX>(__VA_ARGS__)                                                          \
     : ((chip_id) == NM_ADRENO830_CHIP_ID) ? nm::pm4::fn<A8XX>(__VA_ARGS__)                         \
                                           : NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE))
#else
#define NM_DESC_FOR_CHIP(chip_id, fn, ...)                                                          \
    (((chip_id) == NM_ADRENO740_CHIP_ID || (chip_id) == NM_ADRENO750_CHIP_ID)                      \
         ? nm::pm4::fn<A7XX>(__VA_ARGS__)                                                          \
         : NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE))
#endif

extern "C" {

NmEmitStatus nm_a740_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                            uint32_t out_dwords[16]) {
    return nm::pm4::pack_buffer_descriptor<A7XX>(gpu_va, size_bytes, out_dwords);
}

NmEmitStatus nm_a740_pack_buffer_u8_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                               uint32_t out_dwords[16]) {
    return nm::pm4::pack_buffer_u8_descriptor<A7XX>(gpu_va, size_bytes, out_dwords);
}

NmEmitStatus nm_a740_pack_ubo_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                         uint32_t out_dwords[16]) {
    if (!out_dwords || gpu_va == 0 || size_bytes == 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((gpu_va & 0xFULL) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);
    // Match Mesa tu_descriptor_set.cc:1170-1186: A6XX_UBO_0/1 for bindless ldc.u/ldc.k (#203.1).
    uint64_t vec4s = (size_bytes + 15ULL) / 16ULL;
    if (vec4s > 0x7FFFULL) {
        vec4s = 0x7FFFULL;
    }
    out_dwords[0] = A6XX_UBO_0_BASE_LO(static_cast<uint32_t>(gpu_va & 0xFFFFFFFFULL));
    out_dwords[1] =
        A6XX_UBO_1_BASE_HI(static_cast<uint32_t>((gpu_va >> 32u) & 0x1FFFFULL)) |
        A6XX_UBO_1_SIZE(static_cast<uint32_t>(vec4s));
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_pack_texture_descriptor(const NmA740TextureDescParams *params,
                                             uint32_t out_dwords[16]) {
    return nm_a740_pack_texture_descriptor_ex(params, nullptr, 0.0f, out_dwords);
}

NmEmitStatus nm_a740_pack_texture_descriptor_ex(const NmA740TextureDescParams *params,
                                                const uint8_t swizzle_rgba[4],
                                                float min_lod_clamp,
                                                uint32_t out_dwords[16]) {
    return nm::pm4::pack_texture_descriptor<A7XX>(params, swizzle_rgba, min_lod_clamp, out_dwords);
}

NmEmitStatus nm_a740_pack_sampler_descriptor(const NmA740SamplerDescParams *params,
                                             uint32_t out_dwords[16]) {
    return nm::pm4::pack_sampler_descriptor<A7XX>(params, out_dwords);
}

NmEmitStatus nm_a740_pack_null_texture_descriptor(uint32_t out_dwords[16]) {
    if (!out_dwords) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);
    // Match Mesa Turnip tu_null_descriptor for A6xx/A7xx: legal FMT6_8_8_8_8_UNORM +
    // TILE6_LINEAR + A6XX_TEX_BUFFER with WIDTH=0/HEIGHT=0/BASE=0 and all-ZERO swizzle
    // so sam/isam/resinfo on nil/unbound Tier-2 texture slots returns (0,0,0,0) with
    // zero memory accesses and never feeds FMT6_NONE (0) into TPL1.
    // A6XX/A7XX layout only; A8XX callers keep their own null slots.
    out_dwords[0] =
        A6XX_TEX_MEMOBJ_0_TILE_MODE(TILE6_LINEAR) |
        A6XX_TEX_MEMOBJ_0_SWAP(WZYX) |
        A6XX_TEX_MEMOBJ_0_FMT(FMT6_8_8_8_8_UNORM) |
        A6XX_TEX_MEMOBJ_0_MIPLVLS(0) |
        A6XX_TEX_MEMOBJ_0_SWIZ_X(A6XX_TEX_ZERO) |
        A6XX_TEX_MEMOBJ_0_SWIZ_Y(A6XX_TEX_ZERO) |
        A6XX_TEX_MEMOBJ_0_SWIZ_Z(A6XX_TEX_ZERO) |
        A6XX_TEX_MEMOBJ_0_SWIZ_W(A6XX_TEX_ZERO);
    out_dwords[2] = A6XX_TEX_MEMOBJ_2_TYPE(A6XX_TEX_BUFFER);
    return NM_EMIT_OK;
}

NmEmitStatus nm_a740_pack_buffer_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                                     uint64_t size_bytes, uint32_t out_dwords[16]) {
    return NM_DESC_FOR_CHIP(chip_id, pack_buffer_descriptor, gpu_va, size_bytes, out_dwords);
}

NmEmitStatus nm_a740_pack_buffer_u8_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                                        uint64_t size_bytes, uint32_t out_dwords[16]) {
    return NM_DESC_FOR_CHIP(chip_id, pack_buffer_u8_descriptor, gpu_va, size_bytes, out_dwords);
}

NmEmitStatus nm_a740_pack_texture_descriptor_for_chip(uint32_t chip_id,
                                                      const NmA740TextureDescParams *params,
                                                      const uint8_t swizzle_rgba[4],
                                                      float min_lod_clamp,
                                                      uint32_t out_dwords[16]) {
    return NM_DESC_FOR_CHIP(chip_id, pack_texture_descriptor, params, swizzle_rgba, min_lod_clamp,
                            out_dwords);
}

NmEmitStatus nm_a740_pack_sampler_descriptor_for_chip(uint32_t chip_id,
                                                      const NmA740SamplerDescParams *params,
                                                      uint32_t out_dwords[16]) {
    return NM_DESC_FOR_CHIP(chip_id, pack_sampler_descriptor, params, out_dwords);
}

} // extern "C"
