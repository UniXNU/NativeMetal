// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adreno 830 (0x44050001 / Gen8) 64-byte Bindless Descriptor Packer.
// Cross-checked word-for-word against Mesa 6faf5977d56f `fd6_view.cc` (CHIP >= A8XX),
// `fd6_format_table.h` (`fdl8_swiz`), `tu_sampler.cc`, and `tu_descriptor_set.cc`.

#include "pm4_a740/descriptors_a830.h"
#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/ubwc_a740.h"
#include "pm4_a740/ubwc_a830.h"

#include <algorithm>
#include <cstring>

namespace {

bool map_a830_tex_format(uint16_t fmt, uint16_t layout, enum a6xx_format &hw_fmt,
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

uint32_t a830_tex_format_cpp(uint16_t fmt) {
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

void a830_tex_format_block_dims(uint16_t fmt, uint32_t &bw, uint32_t &bh) {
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

uint32_t a830_tex_format_block_bytes(uint16_t fmt) {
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
            return a830_tex_format_cpp(fmt);
    }
}

void a830_format_default_swizzle(uint16_t fmt, enum a8xx_tex_swiz base[4]) {
    // Matches Mesa 6faf5977 fdl6_format_swiz() + fdl8_swiz() (fd6_format_table.h:38-48).
    // Note A8XX enum encoding differs from A6XX/A7XX:
    //   A8XX_SWIZ_IDENTITY=0, ZERO=1, ONE=2, X=3, Y=4, Z=5, W=6.
    base[0] = A8XX_SWIZ_X;
    base[1] = A8XX_SWIZ_Y;
    base[2] = A8XX_SWIZ_Z;
    base[3] = A8XX_SWIZ_W;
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
            base[3] = A8XX_SWIZ_ONE;
            break;
        case NM_FMT_GBGR422:
        case NM_FMT_BGRG422:
            base[0] = A8XX_SWIZ_Z;
            base[1] = A8XX_SWIZ_X;
            base[2] = A8XX_SWIZ_Y;
            base[3] = A8XX_SWIZ_ONE;
            break;
        default:
            break;
    }
}

bool map_a830_swizzle_channel(uint8_t swiz, const enum a8xx_tex_swiz base[4], int ch_idx,
                              enum a8xx_tex_swiz &out) {
    switch (swiz) {
        case NM_A740_SWIZ_DEFAULT: out = base[ch_idx]; return true;
        case NM_A740_SWIZ_ZERO:    out = A8XX_SWIZ_ZERO; return true;
        case NM_A740_SWIZ_ONE:     out = A8XX_SWIZ_ONE; return true;
        case NM_A740_SWIZ_RED:     out = base[0]; return true;
        case NM_A740_SWIZ_GREEN:   out = base[1]; return true;
        case NM_A740_SWIZ_BLUE:    out = base[2]; return true;
        case NM_A740_SWIZ_ALPHA:   out = base[3]; return true;
        default:                   return false;
    }
}

enum a6xx_tex_clamp map_a830_addr_mode(uint32_t m) {
    switch (m) {
        case NM_A740_ADDR_REPEAT:          return A6XX_TEX_REPEAT;
        case NM_A740_ADDR_MIRROR_REPEAT:   return A6XX_TEX_MIRROR_REPEAT;
        case NM_A740_ADDR_CLAMP_TO_BORDER: return A6XX_TEX_CLAMP_TO_BORDER;
        case NM_A740_ADDR_MIRROR_CLAMP:    return A6XX_TEX_MIRROR_CLAMP;
        default:                           return A6XX_TEX_CLAMP_TO_EDGE;
    }
}

enum a6xx_tex_aniso map_a830_aniso(uint32_t max_aniso) {
    if (max_aniso >= 16u) return A6XX_TEX_ANISO_16;
    if (max_aniso >= 8u)  return A6XX_TEX_ANISO_8;
    if (max_aniso >= 4u)  return A6XX_TEX_ANISO_4;
    if (max_aniso >= 2u)  return A6XX_TEX_ANISO_2;
    return A6XX_TEX_ANISO_1;
}

enum adreno_compare_func map_a830_sampler_compare(uint32_t fn) {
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

bool resolve_chip_gen(uint32_t chip_id, uint32_t &out_gen) {
    if (chip_id == 0u) {
        out_gen = NM_GPU_GEN_A7XX;
        return true;
    }
    const NmGpuProfile *profile = nm_gpu_profile_for_chip(chip_id);
    if (!profile) {
        return false;
    }
    out_gen = profile->gpu_gen;
    return (out_gen == NM_GPU_GEN_A7XX || out_gen == NM_GPU_GEN_A8XX);
}

} // namespace

extern "C" {

NmEmitStatus nm_a830_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                            uint32_t out_dwords[16]) {
    if (!out_dwords || gpu_va == 0 || size_bytes == 0 || size_bytes > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((gpu_va & 0x1ULL) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }

    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);

    // Match Mesa 6faf5977 fd6_view.cc:683-694 (CHIP >= A8XX):
    // Gen8 TPL1 buffer descriptors carry full byte-resolution VA in MEMOBJ_0/1 and a full
    // 32-bit element count in MEMOBJ_2 (hardware limit (1 << 29) - 1 elements).
    // Round 4B-aligned VAs up to 4B granularity so 8-bit/align-1 SSBO stores lowered to
    // 32-bit atomic RMW on non-4B-multiple tail buffers stay inside bounds checks.
    constexpr uint32_t kElemSize = 2u;
    const uint64_t raw_elems = ((gpu_va & 3ULL) == 0ULL)
        ? (((size_bytes + 3ULL) / 4ULL) * 2ULL)
        : ((size_bytes + 1ULL) / kElemSize);
    const uint32_t elements = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::min<uint64_t>(raw_elems, NM_A830_MAX_BUFFER_ELEMENTS)));

    out_dwords[0] =
        A8XX_TEX_MEMOBJ_0_INSTANCE_DESC_BASE_LO(static_cast<uint32_t>(gpu_va & 0xFFFFFFFFULL));
    out_dwords[1] =
        A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((gpu_va >> 32u) & 0x1FFFFULL)) |
        A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) |
        A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(1u);
    out_dwords[2] = A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS(elements);
    out_dwords[3] =
        A8XX_TEX_MEMOBJ_3_FMT(FMT6_16_UINT) |
        A8XX_TEX_MEMOBJ_3_SWAP(WZYX) |
        A8XX_TEX_MEMOBJ_3_SWIZ_X(A8XX_SWIZ_X) |
        A8XX_TEX_MEMOBJ_3_SWIZ_Y(A8XX_SWIZ_Y) |
        A8XX_TEX_MEMOBJ_3_SWIZ_Z(A8XX_SWIZ_Z) |
        A8XX_TEX_MEMOBJ_3_SWIZ_W(A8XX_SWIZ_W);
    out_dwords[4] = A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR);
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_pack_buffer_u8_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                               uint32_t out_dwords[16]) {
    if (!out_dwords || gpu_va == 0 || size_bytes == 0 || size_bytes > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);

    const uint32_t elements = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::min<uint64_t>(size_bytes, NM_A830_MAX_BUFFER_ELEMENTS)));

    out_dwords[0] =
        A8XX_TEX_MEMOBJ_0_INSTANCE_DESC_BASE_LO(static_cast<uint32_t>(gpu_va & 0xFFFFFFFFULL));
    out_dwords[1] =
        A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((gpu_va >> 32u) & 0x1FFFFULL)) |
        A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) |
        A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(1u);
    out_dwords[2] = A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS(elements);
    out_dwords[3] =
        A8XX_TEX_MEMOBJ_3_FMT(FMT6_8_UINT) |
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
    // Identical across A6xx/A7xx/A8xx (Mesa 6faf5977 tu_descriptor_set.cc:1193-1209).
    return nm_a740_pack_ubo_descriptor(gpu_va, size_bytes, out_dwords);
}

NmEmitStatus nm_a830_pack_texture_descriptor(const NmA740TextureDescParams *params,
                                             uint32_t out_dwords[16]) {
    return nm_a830_pack_texture_descriptor_ex(params, nullptr, 0.0f, out_dwords);
}

NmEmitStatus nm_a830_pack_texture_descriptor_ex(const NmA740TextureDescParams *params,
                                                const uint8_t swizzle_rgba[4],
                                                float min_lod_clamp,
                                                uint32_t out_dwords[16]) {
    if (!params || !out_dwords || params->gpu_va == 0 || params->width == 0 || params->height == 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    enum a8xx_tex_swiz base_swiz[4];
    a830_format_default_swizzle(params->pixel_format, base_swiz);
    enum a8xx_tex_swiz swiz_x = base_swiz[0];
    enum a8xx_tex_swiz swiz_y = base_swiz[1];
    enum a8xx_tex_swiz swiz_z = base_swiz[2];
    enum a8xx_tex_swiz swiz_w = base_swiz[3];
    if (swizzle_rgba) {
        if (!map_a830_swizzle_channel(swizzle_rgba[0], base_swiz, 0, swiz_x) ||
            !map_a830_swizzle_channel(swizzle_rgba[1], base_swiz, 1, swiz_y) ||
            !map_a830_swizzle_channel(swizzle_rgba[2], base_swiz, 2, swiz_z) ||
            !map_a830_swizzle_channel(swizzle_rgba[3], base_swiz, 3, swiz_w)) {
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
    if (!map_a830_tex_format(params->pixel_format, params->layout, hw_fmt, swap, srgb,
                             is_ycbcr_2plane)) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    // Typed texture buffer (MTLTextureTypeTextureBuffer): A8XX_TEX_MEMOBJ_0..4.
    if (params->tex_type == NM_A740_TEX_BUFFER) {
        const uint32_t elem_size = a830_tex_format_cpp(params->pixel_format);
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
        if (elements == 0u || elements > NM_A830_MAX_BUFFER_ELEMENTS) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);
        out_dwords[0] = A8XX_TEX_MEMOBJ_0_INSTANCE_DESC_BASE_LO(
            static_cast<uint32_t>(params->gpu_va & 0xFFFFFFFFULL));
        out_dwords[1] =
            A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((params->gpu_va >> 32u) & 0x1FFFFULL)) |
            A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) |
            A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(1u);
        out_dwords[2] = A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS(elements);
        out_dwords[3] =
            A8XX_TEX_MEMOBJ_3_FMT(hw_fmt) |
            A8XX_TEX_MEMOBJ_3_SWAP(swap) |
            A8XX_TEX_MEMOBJ_3_SWIZ_X(swiz_x) |
            A8XX_TEX_MEMOBJ_3_SWIZ_Y(swiz_y) |
            A8XX_TEX_MEMOBJ_3_SWIZ_Z(swiz_z) |
            A8XX_TEX_MEMOBJ_3_SWIZ_W(swiz_w);
        out_dwords[4] =
            A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR) |
            (srgb ? A8XX_TEX_MEMOBJ_4_SRGB : 0u);
        return NM_EMIT_OK;
    }

    if ((params->gpu_va & 0x3FULL) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (params->width > 16384u || params->height > 16384u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    uint32_t comp_bw = 1u, comp_bh = 1u;
    a830_tex_format_block_dims(params->pixel_format, comp_bw, comp_bh);
    const bool is_compressed = (comp_bw > 1u || comp_bh > 1u);

    if (params->stride_bytes == 0 || (params->stride_bytes & 0x3Fu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (static_cast<uint64_t>(params->stride_bytes) * 8ULL > 0x00FFFFFFULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    if (is_compressed) {
        const uint32_t block_bytes = a830_tex_format_block_bytes(params->pixel_format);
        const uint32_t min_row = ((params->width + comp_bw - 1u) / comp_bw) * block_bytes;
        if (params->stride_bytes < min_row) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
    }
    if (is_ycbcr_2plane) {
        if (params->layout == NM_LAYOUT_UBWC_4) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (params->plane1_gpu_va == 0 || (params->plane1_gpu_va & 0x3FULL) != 0 ||
            params->plane1_stride_bytes == 0 || (params->plane1_stride_bytes & 0x3Fu) != 0) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        if ((params->plane1_stride_bytes >> 6u) > 0x3FFu) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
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

    NmA830Ubwc5Layout ubwc{};
    NmA740Tiled63Layout tiled{};
    const bool is_ubwc = (params->layout == NM_LAYOUT_UBWC_4);
    const bool is_tiled63 = (params->layout == NM_LAYOUT_TILED_6_3);
    const bool explicit_ubwc = (is_ubwc && params->ubwc_flag_va != 0ULL);
    uint32_t pitchalign_rel = 0u;
    uint64_t pixel_va = params->gpu_va;
    uint64_t ubwc_flag_va = params->gpu_va;
    if (is_ubwc) {
        // Mesa 6faf5977 fd6_layout.c:140-144: single-mip 3D UBWC is supported, 3D + mips is not.
        if (params->tex_type == NM_A740_TEX_1D ||
            (params->tex_type == NM_A740_TEX_3D && mips > 1u) ||
            params->tex_type == NM_A740_TEX_BUFFER ||
            is_ycbcr_2plane) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (explicit_ubwc) {
            if ((params->gpu_va & (NM_A830_UBWC_BASE_ALIGN - 1u)) != 0ULL ||
                (params->ubwc_flag_va & (NM_A830_UBWC_BASE_ALIGN - 1u)) != 0ULL ||
                params->ubwc_flag_pitch == 0u ||
                (params->ubwc_flag_pitch & (NM_A830_UBWC_FLAG_PITCH_ALIGN - 1u)) != 0u ||
                ((params->ubwc_flag_pitch >> 6u) & 0xFFFFFF00u) != 0u ||
                params->ubwc_flag_array_pitch == 0u ||
                (params->ubwc_flag_array_pitch & (NM_A830_UBWC_FLAG_PLANE_ALIGN - 1u)) != 0u ||
                ((static_cast<uint64_t>(params->ubwc_flag_array_pitch) >> 12u) & 0xFFFF8000ULL) != 0ULL) {
                return NM_EMIT_ERR_INVALID_ALIGNMENT;
            }
            uint32_t bw = 0u, bh = 0u, cpp = 0u, pa_rel = 0u, h_align = 0u;
            NmEmitStatus fst = nm_a830_ubwc5_format_info(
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
            const uint32_t u_layers = (params->tex_type == NM_A740_TEX_3D) ? depth : total_layers;
            NmEmitStatus ust = nm_a830_validate_ubwc5_surface(
                params->gpu_va, 0u, 0u /* check_size=0 */,
                params->width, params->height, params->stride_bytes,
                params->pixel_format, samples, mips, u_layers, &ubwc);
            if (ust != NM_EMIT_OK) {
                return ust;
            }
            if (params->array_pitch_bytes != 0u && u_layers > 1u &&
                params->array_pitch_bytes != ubwc.pixel_layer_size) {
                return NM_EMIT_ERR_INVALID_ALIGNMENT;
            }
            pitchalign_rel = ubwc.pitchalign_rel;
            pixel_va = params->gpu_va + ubwc.pixel_offset;
            ubwc_flag_va = params->gpu_va;
        }
    } else if (is_tiled63) {
        if (params->tex_type == NM_A740_TEX_1D || is_ycbcr_2plane) {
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

    const enum a6xx_tile_mode tile = (is_ubwc || is_tiled63) ? TILE6_3 : TILE6_LINEAR;
    const enum a3xx_color_swap eff_swap = (tile != TILE6_LINEAR) ? WZYX : swap;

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

    const uint64_t default_rows =
        (static_cast<uint64_t>(params->height) + static_cast<uint64_t>(comp_bh) - 1ULL) /
        static_cast<uint64_t>(comp_bh);
    uint64_t default_array_pitch =
        ((static_cast<uint64_t>(params->stride_bytes) * default_rows) + 4095ULL) & ~4095ULL;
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

    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);

    // Match Mesa 6faf5977 fd6_view.cc:373-458 (CHIP >= A8XX).
    out_dwords[0] =
        A8XX_TEX_MEMOBJ_0_BASE_LO(static_cast<uint32_t>(pixel_va & 0xFFFFFFFFULL));
    out_dwords[1] =
        A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((pixel_va >> 32u) & 0x1FFFFULL)) |
        A8XX_TEX_MEMOBJ_1_TYPE(hw_type);
    out_dwords[2] =
        A8XX_TEX_MEMOBJ_2_WIDTH(params->width) |
        A8XX_TEX_MEMOBJ_2_HEIGHT(params->height) |
        A8XX_TEX_MEMOBJ_2_SAMPLES(msaa);
    out_dwords[3] =
        A8XX_TEX_MEMOBJ_3_FMT(hw_fmt) |
        A8XX_TEX_MEMOBJ_3_SWAP(eff_swap) |
        A8XX_TEX_MEMOBJ_3_SWIZ_X(swiz_x) |
        A8XX_TEX_MEMOBJ_3_SWIZ_Y(swiz_y) |
        A8XX_TEX_MEMOBJ_3_SWIZ_Z(swiz_z) |
        A8XX_TEX_MEMOBJ_3_SWIZ_W(swiz_w);
    out_dwords[4] =
        A8XX_TEX_MEMOBJ_4_TILE_MODE(tile) |
        ((is_ubwc || is_tiled63) ? A8XX_TEX_MEMOBJ_4_TILE_ALL : 0u) |
        (srgb ? A8XX_TEX_MEMOBJ_4_SRGB : 0u);
    out_dwords[5] = 0u;
    out_dwords[6] =
        A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET(params->stride_bytes * 8u) |
        A8XX_TEX_MEMOBJ_6_MIPLVLS(mips - 1u);

    if (is_ycbcr_2plane) {
        out_dwords[4] |= A8XX_TEX_MEMOBJ_4_BASE_U_LO(
            static_cast<uint32_t>(params->plane1_gpu_va & 0xFFFFFFFFULL));
        out_dwords[5] |= A8XX_TEX_MEMOBJ_5_BASE_U_HI(
            static_cast<uint32_t>((params->plane1_gpu_va >> 32u) & 0x1FFFFULL));
        if (params->chroma_midpoint_x) {
            out_dwords[7] |= A8XX_TEX_MEMOBJ_7_UV_OFFSET_H(0.25f);
        }
        if (params->chroma_midpoint_y) {
            out_dwords[7] |= A8XX_TEX_MEMOBJ_7_UV_OFFSET_V(0.25f);
        }
        out_dwords[8] = 0u;
        out_dwords[9] = A8XX_TEX_MEMOBJ_9_UV_PITCH(params->plane1_stride_bytes);
        return NM_EMIT_OK;
    }

    out_dwords[1] |= A8XX_TEX_MEMOBJ_1_DEPTH(depth);
    out_dwords[6] |= A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET(pitchalign_rel);
    out_dwords[7] = A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET(array_pitch);

    if (params->tex_type == NM_A740_TEX_3D) {
        if (is_ubwc) {
            out_dwords[7] |= A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET(
                static_cast<uint32_t>(std::min<uint32_t>(array_pitch, 15u * 4096u)));
        } else {
            const uint32_t cpp = a830_tex_format_block_bytes(params->pixel_format);
            const uint32_t pitch_align = is_tiled63 ? tiled.pitch_align_bytes : 64u;
            const uint32_t height_align = is_tiled63 ? tiled.height_align : 1u;
            uint64_t slice0 = array_pitch;
            uint64_t min_3d_layer_size = 0u;
            uint64_t last_slice_size = slice0;
            uint32_t prev_pitch = params->stride_bytes;
            for (uint32_t lvl = 1u; lvl < mips; ++lvl) {
                const uint32_t lw = (params->width >> lvl) ? (params->width >> lvl) : 1u;
                const uint32_t lh = (params->height >> lvl) ? (params->height >> lvl) : 1u;
                const uint32_t bx = (lw + comp_bw - 1u) / comp_bw;
                uint32_t by = (lh + comp_bh - 1u) / comp_bh;
                if (is_tiled63) {
                    by = ((by + height_align - 1u) / height_align) * height_align;
                } else if (lvl == mips - 1u) {
                    by = (by + 3u) & ~3u;
                }
                const uint32_t pitch_l = is_tiled63
                    ? (((std::max<uint32_t>(1u, params->stride_bytes >> lvl) + pitch_align - 1u) /
                        pitch_align) *
                       pitch_align)
                    : (((bx * cpp) + 63u) & ~63u);
                uint64_t s = 0u;
                if (min_3d_layer_size != 0u) {
                    s = min_3d_layer_size;
                } else {
                    s = slice0 >> (2u * lvl);
                    if (s == 0u) s = 1u;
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
            out_dwords[7] |= A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET(
                static_cast<uint32_t>(std::min<uint64_t>(last_slice_size, 15ULL * 4096ULL)));
        }
    }

    if (is_ubwc) {
        // Mesa 6faf5977 fd6_view.cc:446-457:
        // Note A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH takes raw bytes (shr=12), NOT `>> 2`!
        out_dwords[4] |=
            A8XX_TEX_MEMOBJ_4_FLAG |
            A8XX_TEX_MEMOBJ_4_FLAG_LO(static_cast<uint32_t>(ubwc_flag_va & 0xFFFFFFFFULL));
        out_dwords[5] |=
            A8XX_TEX_MEMOBJ_5_FLAG_HI(static_cast<uint32_t>((ubwc_flag_va >> 32u) & 0x1FFFFULL)) |
            A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH(ubwc.flag_pitch);
        out_dwords[8] =
            A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH(ubwc.flag_layer_size) |
            A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGW(ubwc.flag_logw) |
            A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGH(ubwc.flag_logh);
    }

    const float clamped_lod = std::clamp(min_lod_clamp, 0.0f, 15.996f);
    out_dwords[9] = A8XX_TEX_MEMOBJ_9_MIN_LOD_CLAMP(clamped_lod);
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_pack_null_texture_descriptor(uint32_t out_dwords[16]) {
    if (!out_dwords) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);
    out_dwords[1] = A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER);
    out_dwords[2] = A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS(0u);
    out_dwords[3] =
        A8XX_TEX_MEMOBJ_3_FMT(FMT6_8_8_8_8_UNORM) |
        A8XX_TEX_MEMOBJ_3_SWAP(WZYX) |
        A8XX_TEX_MEMOBJ_3_SWIZ_X(A8XX_SWIZ_ZERO) |
        A8XX_TEX_MEMOBJ_3_SWIZ_Y(A8XX_SWIZ_ZERO) |
        A8XX_TEX_MEMOBJ_3_SWIZ_Z(A8XX_SWIZ_ZERO) |
        A8XX_TEX_MEMOBJ_3_SWIZ_W(A8XX_SWIZ_ZERO);
    out_dwords[4] = A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR);
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_pack_sampler_descriptor(const NmA740SamplerDescParams *params,
                                             uint32_t out_dwords[16]) {
    if (!params || !out_dwords) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);

    const enum a6xx_tex_aniso aniso = map_a830_aniso(params->max_anisotropy);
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

    // Match Mesa 6faf5977 tu_sampler.cc:116-148 & tu_clear_blit.cc:1508-1519 (CHIP >= A8XX).
    out_dwords[0] =
        (mip_linear ? A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR : 0u) |
        (mip_none ? A8XX_TEX_SAMP_0_MIPMAPING_DIS : 0u) |
        A8XX_TEX_SAMP_0_XY_MAG(mag) |
        A8XX_TEX_SAMP_0_XY_MIN(min) |
        A8XX_TEX_SAMP_0_WRAP_S(map_a830_addr_mode(params->addr_s)) |
        A8XX_TEX_SAMP_0_WRAP_T(map_a830_addr_mode(params->addr_t)) |
        A8XX_TEX_SAMP_0_WRAP_R(map_a830_addr_mode(params->addr_r)) |
        A8XX_TEX_SAMP_0_LOD_BIAS(lod_bias) |
        A8XX_TEX_SAMP_0_ANISO(aniso);

    out_dwords[1] =
        A8XX_TEX_SAMP_1_MAX_LOD(max_lod) |
        A8XX_TEX_SAMP_1_MIN_LOD(min_lod) |
        (params->compare_enable
             ? A8XX_TEX_SAMP_1_COMPARE_FUNC(map_a830_sampler_compare(params->compare_func))
             : 0u) |
        (params->chroma_linear ? A8XX_TEX_SAMP_1_CHROMA_LINEAR : 0u) |
        (params->unnormalized_coords ? A8XX_TEX_SAMP_1_UNNORM_COORDS : 0u);

    out_dwords[2] =
        A8XX_TEX_SAMP_2_FASTBORDERCOLOR(fast_bc) |
        A8XX_TEX_SAMP_2_FASTBORDERCOLOREN;
    out_dwords[3] = 0u;
    return NM_EMIT_OK;
}

NmEmitStatus nm_pack_buffer_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                                uint64_t size_bytes, uint32_t out_dwords[16]) {
    uint32_t gen = 0u;
    if (!resolve_chip_gen(chip_id, gen)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    return (gen == NM_GPU_GEN_A8XX)
        ? nm_a830_pack_buffer_descriptor(gpu_va, size_bytes, out_dwords)
        : nm_a740_pack_buffer_descriptor(gpu_va, size_bytes, out_dwords);
}

NmEmitStatus nm_pack_buffer_u8_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                                   uint64_t size_bytes, uint32_t out_dwords[16]) {
    uint32_t gen = 0u;
    if (!resolve_chip_gen(chip_id, gen)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    return (gen == NM_GPU_GEN_A8XX)
        ? nm_a830_pack_buffer_u8_descriptor(gpu_va, size_bytes, out_dwords)
        : nm_a740_pack_buffer_u8_descriptor(gpu_va, size_bytes, out_dwords);
}

NmEmitStatus nm_pack_ubo_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                             uint64_t size_bytes, uint32_t out_dwords[16]) {
    uint32_t gen = 0u;
    if (!resolve_chip_gen(chip_id, gen)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    return (gen == NM_GPU_GEN_A8XX)
        ? nm_a830_pack_ubo_descriptor(gpu_va, size_bytes, out_dwords)
        : nm_a740_pack_ubo_descriptor(gpu_va, size_bytes, out_dwords);
}

NmEmitStatus nm_pack_texture_descriptor_for_chip(uint32_t chip_id,
                                                 const NmA740TextureDescParams *params,
                                                 uint32_t out_dwords[16]) {
    return nm_pack_texture_descriptor_ex_for_chip(chip_id, params, nullptr, 0.0f, out_dwords);
}

NmEmitStatus nm_pack_texture_descriptor_ex_for_chip(uint32_t chip_id,
                                                    const NmA740TextureDescParams *params,
                                                    const uint8_t swizzle_rgba[4],
                                                    float min_lod_clamp,
                                                    uint32_t out_dwords[16]) {
    uint32_t gen = 0u;
    if (!resolve_chip_gen(chip_id, gen)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (gen == NM_GPU_GEN_A8XX) {
        if (params && params->layout == NM_LAYOUT_UBWC_4) {
            const NmGpuProfile *prof = nm_gpu_profile_for_chip(chip_id);
            if (!prof || !nm_gpu_profile_supports(prof, NM_GPU_SUPPORT_UBWC_DIRECT)) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
            }
        }
        return nm_a830_pack_texture_descriptor_ex(params, swizzle_rgba, min_lod_clamp, out_dwords);
    }
    return nm_a740_pack_texture_descriptor_ex(params, swizzle_rgba, min_lod_clamp, out_dwords);
}

NmEmitStatus nm_pack_null_texture_descriptor_for_chip(uint32_t chip_id,
                                                      uint32_t out_dwords[16]) {
    uint32_t gen = 0u;
    if (!resolve_chip_gen(chip_id, gen)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    return (gen == NM_GPU_GEN_A8XX)
        ? nm_a830_pack_null_texture_descriptor(out_dwords)
        : nm_a740_pack_null_texture_descriptor(out_dwords);
}

NmEmitStatus nm_pack_sampler_descriptor_for_chip(uint32_t chip_id,
                                                 const NmA740SamplerDescParams *params,
                                                 uint32_t out_dwords[16]) {
    uint32_t gen = 0u;
    if (!resolve_chip_gen(chip_id, gen)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    return (gen == NM_GPU_GEN_A8XX)
        ? nm_a830_pack_sampler_descriptor(params, out_dwords)
        : nm_a740_pack_sampler_descriptor(params, out_dwords);
}

} // extern "C"
