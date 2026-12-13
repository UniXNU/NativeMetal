// SPDX-License-Identifier: MIT
// Adreno 740 (0x43050a01) 64-byte Bindless Descriptor Packer.
// Cross-checked word-for-word against golden `05_ycbcr_video__pid661__sub1.txt:2610-2645`
// and Mesa 85fda3b36405 `fd6_view.cc` + `tu_sampler.cc`.

#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/ubwc_a740.h"

#include <algorithm>
#include <cstring>

namespace {

bool is_bc_compressed_format(uint16_t fmt) {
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
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
        case NM_FMT_ETC2_RGB8A1:
        case NM_FMT_ETC2_RGB8A1_SRGB:
        case NM_FMT_EAC_RG11_UNORM:
        case NM_FMT_EAC_RG11_SNORM:
        case NM_FMT_EAC_RGBA8:
        case NM_FMT_EAC_RGBA8_SRGB:
        case NM_FMT_ASTC_4x4_SRGB:
        case NM_FMT_ASTC_5x4_SRGB:
        case NM_FMT_ASTC_5x5_SRGB:
        case NM_FMT_ASTC_6x5_SRGB:
        case NM_FMT_ASTC_6x6_SRGB:
        case NM_FMT_ASTC_8x5_SRGB:
        case NM_FMT_ASTC_8x6_SRGB:
        case NM_FMT_ASTC_8x8_SRGB:
        case NM_FMT_ASTC_10x5_SRGB:
        case NM_FMT_ASTC_10x6_SRGB:
        case NM_FMT_ASTC_10x8_SRGB:
        case NM_FMT_ASTC_10x10_SRGB:
        case NM_FMT_ASTC_12x10_SRGB:
        case NM_FMT_ASTC_12x12_SRGB:
        case NM_FMT_ASTC_4x4_LDR:
        case NM_FMT_ASTC_5x4_LDR:
        case NM_FMT_ASTC_5x5_LDR:
        case NM_FMT_ASTC_6x5_LDR:
        case NM_FMT_ASTC_6x6_LDR:
        case NM_FMT_ASTC_8x5_LDR:
        case NM_FMT_ASTC_8x6_LDR:
        case NM_FMT_ASTC_8x8_LDR:
        case NM_FMT_ASTC_10x5_LDR:
        case NM_FMT_ASTC_10x6_LDR:
        case NM_FMT_ASTC_10x8_LDR:
        case NM_FMT_ASTC_10x10_LDR:
        case NM_FMT_ASTC_12x10_LDR:
        case NM_FMT_ASTC_12x12_LDR:
        case NM_FMT_ASTC_4x4_HDR:
        case NM_FMT_ASTC_5x4_HDR:
        case NM_FMT_ASTC_5x5_HDR:
        case NM_FMT_ASTC_6x5_HDR:
        case NM_FMT_ASTC_6x6_HDR:
        case NM_FMT_ASTC_8x5_HDR:
        case NM_FMT_ASTC_8x6_HDR:
        case NM_FMT_ASTC_8x8_HDR:
        case NM_FMT_ASTC_10x5_HDR:
        case NM_FMT_ASTC_10x6_HDR:
        case NM_FMT_ASTC_10x8_HDR:
        case NM_FMT_ASTC_10x10_HDR:
        case NM_FMT_ASTC_12x10_HDR:
        case NM_FMT_ASTC_12x12_HDR:
            return true;
        default:
            return false;
    }
}

void tex_format_block_dim(uint16_t fmt, uint32_t &bw_out, uint32_t &bh_out) {
    switch (fmt) {
        case NM_FMT_ASTC_4x4_SRGB: bw_out = 4u; bh_out = 4u; return;
        case NM_FMT_ASTC_5x4_SRGB: bw_out = 5u; bh_out = 4u; return;
        case NM_FMT_ASTC_5x5_SRGB: bw_out = 5u; bh_out = 5u; return;
        case NM_FMT_ASTC_6x5_SRGB: bw_out = 6u; bh_out = 5u; return;
        case NM_FMT_ASTC_6x6_SRGB: bw_out = 6u; bh_out = 6u; return;
        case NM_FMT_ASTC_8x5_SRGB: bw_out = 8u; bh_out = 5u; return;
        case NM_FMT_ASTC_8x6_SRGB: bw_out = 8u; bh_out = 6u; return;
        case NM_FMT_ASTC_8x8_SRGB: bw_out = 8u; bh_out = 8u; return;
        case NM_FMT_ASTC_10x5_SRGB: bw_out = 10u; bh_out = 5u; return;
        case NM_FMT_ASTC_10x6_SRGB: bw_out = 10u; bh_out = 6u; return;
        case NM_FMT_ASTC_10x8_SRGB: bw_out = 10u; bh_out = 8u; return;
        case NM_FMT_ASTC_10x10_SRGB: bw_out = 10u; bh_out = 10u; return;
        case NM_FMT_ASTC_12x10_SRGB: bw_out = 12u; bh_out = 10u; return;
        case NM_FMT_ASTC_12x12_SRGB: bw_out = 12u; bh_out = 12u; return;
        case NM_FMT_ASTC_4x4_LDR: bw_out = 4u; bh_out = 4u; return;
        case NM_FMT_ASTC_5x4_LDR: bw_out = 5u; bh_out = 4u; return;
        case NM_FMT_ASTC_5x5_LDR: bw_out = 5u; bh_out = 5u; return;
        case NM_FMT_ASTC_6x5_LDR: bw_out = 6u; bh_out = 5u; return;
        case NM_FMT_ASTC_6x6_LDR: bw_out = 6u; bh_out = 6u; return;
        case NM_FMT_ASTC_8x5_LDR: bw_out = 8u; bh_out = 5u; return;
        case NM_FMT_ASTC_8x6_LDR: bw_out = 8u; bh_out = 6u; return;
        case NM_FMT_ASTC_8x8_LDR: bw_out = 8u; bh_out = 8u; return;
        case NM_FMT_ASTC_10x5_LDR: bw_out = 10u; bh_out = 5u; return;
        case NM_FMT_ASTC_10x6_LDR: bw_out = 10u; bh_out = 6u; return;
        case NM_FMT_ASTC_10x8_LDR: bw_out = 10u; bh_out = 8u; return;
        case NM_FMT_ASTC_10x10_LDR: bw_out = 10u; bh_out = 10u; return;
        case NM_FMT_ASTC_12x10_LDR: bw_out = 12u; bh_out = 10u; return;
        case NM_FMT_ASTC_12x12_LDR: bw_out = 12u; bh_out = 12u; return;
        case NM_FMT_ASTC_4x4_HDR: bw_out = 4u; bh_out = 4u; return;
        case NM_FMT_ASTC_5x4_HDR: bw_out = 5u; bh_out = 4u; return;
        case NM_FMT_ASTC_5x5_HDR: bw_out = 5u; bh_out = 5u; return;
        case NM_FMT_ASTC_6x5_HDR: bw_out = 6u; bh_out = 5u; return;
        case NM_FMT_ASTC_6x6_HDR: bw_out = 6u; bh_out = 6u; return;
        case NM_FMT_ASTC_8x5_HDR: bw_out = 8u; bh_out = 5u; return;
        case NM_FMT_ASTC_8x6_HDR: bw_out = 8u; bh_out = 6u; return;
        case NM_FMT_ASTC_8x8_HDR: bw_out = 8u; bh_out = 8u; return;
        case NM_FMT_ASTC_10x5_HDR: bw_out = 10u; bh_out = 5u; return;
        case NM_FMT_ASTC_10x6_HDR: bw_out = 10u; bh_out = 6u; return;
        case NM_FMT_ASTC_10x8_HDR: bw_out = 10u; bh_out = 8u; return;
        case NM_FMT_ASTC_10x10_HDR: bw_out = 10u; bh_out = 10u; return;
        case NM_FMT_ASTC_12x10_HDR: bw_out = 12u; bh_out = 10u; return;
        case NM_FMT_ASTC_12x12_HDR: bw_out = 12u; bh_out = 12u; return;
        default:
            break;
    }
    if (is_bc_compressed_format(fmt)) {
        bw_out = 4u;
        bh_out = 4u;
    } else {
        bw_out = 1u;
        bh_out = 1u;
    }
}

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
            // fd6_texture_format / fd6_texture_swap: linear A1B5G5R5 samples as
            // FMT6_1_5_5_5_UNORM + WXYZ; tiled uses the table's FMT6_5_5_5_1_UNORM.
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
        // Depth24Stencil8 (gen8 only, gated in the front end): single packed Z24+S8 plane.
        // Turnip fd6_format_table.c:224-226 (Z24_UNORM_S8_UINT tex=rb=FMT6_Z24_UNORM_S8_UINT);
        // the stencil-aspect view X24S8_UINT samples FMT6_Z24_UINT_S8_UINT (fd6_view.cc:252-253,
        // has_z24uint_s8uint on the A840's a7xx_base chain, freedreno_devices.py:809,1596-1604).
        case NM_FMT_DEPTH24_STENCIL8:
            hw_fmt = FMT6_Z24_UNORM_S8_UINT;
            return true;
        case NM_FMT_X24S8_UINT:
            hw_fmt = FMT6_Z24_UINT_S8_UINT;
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
        // ETC2 / EAC (Mesa fd6_format_table.c:297-306; sRGB variants share the hw format + SRGB bit).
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
        case NM_FMT_EAC_RGBA8:
            hw_fmt = FMT6_ETC2_RGBA8;
            return true;
        case NM_FMT_EAC_RGBA8_SRGB:
            hw_fmt = FMT6_ETC2_RGBA8;
            srgb = true;
            return true;
        // ASTC (Mesa fd6_format_table.c:331-374): LDR/HDR/sRGB of one block size share the
        // FMT6_ASTC_WxH hw format (sRGB sets the SRGB bit, as for BC above). HDR is exposed
        // on gen8: has_astc_hdr comes from a7xx_base (freedreno_devices.py:791), which the
        // A840 chain inherits (:1596-1604).
        case NM_FMT_ASTC_4x4_LDR:
            hw_fmt = FMT6_ASTC_4x4;
            return true;
        case NM_FMT_ASTC_5x4_LDR:
            hw_fmt = FMT6_ASTC_5x4;
            return true;
        case NM_FMT_ASTC_5x5_LDR:
            hw_fmt = FMT6_ASTC_5x5;
            return true;
        case NM_FMT_ASTC_6x5_LDR:
            hw_fmt = FMT6_ASTC_6x5;
            return true;
        case NM_FMT_ASTC_6x6_LDR:
            hw_fmt = FMT6_ASTC_6x6;
            return true;
        case NM_FMT_ASTC_8x5_LDR:
            hw_fmt = FMT6_ASTC_8x5;
            return true;
        case NM_FMT_ASTC_8x6_LDR:
            hw_fmt = FMT6_ASTC_8x6;
            return true;
        case NM_FMT_ASTC_8x8_LDR:
            hw_fmt = FMT6_ASTC_8x8;
            return true;
        case NM_FMT_ASTC_10x5_LDR:
            hw_fmt = FMT6_ASTC_10x5;
            return true;
        case NM_FMT_ASTC_10x6_LDR:
            hw_fmt = FMT6_ASTC_10x6;
            return true;
        case NM_FMT_ASTC_10x8_LDR:
            hw_fmt = FMT6_ASTC_10x8;
            return true;
        case NM_FMT_ASTC_10x10_LDR:
            hw_fmt = FMT6_ASTC_10x10;
            return true;
        case NM_FMT_ASTC_12x10_LDR:
            hw_fmt = FMT6_ASTC_12x10;
            return true;
        case NM_FMT_ASTC_12x12_LDR:
            hw_fmt = FMT6_ASTC_12x12;
            return true;
        case NM_FMT_ASTC_4x4_HDR:
            hw_fmt = FMT6_ASTC_4x4;
            return true;
        case NM_FMT_ASTC_5x4_HDR:
            hw_fmt = FMT6_ASTC_5x4;
            return true;
        case NM_FMT_ASTC_5x5_HDR:
            hw_fmt = FMT6_ASTC_5x5;
            return true;
        case NM_FMT_ASTC_6x5_HDR:
            hw_fmt = FMT6_ASTC_6x5;
            return true;
        case NM_FMT_ASTC_6x6_HDR:
            hw_fmt = FMT6_ASTC_6x6;
            return true;
        case NM_FMT_ASTC_8x5_HDR:
            hw_fmt = FMT6_ASTC_8x5;
            return true;
        case NM_FMT_ASTC_8x6_HDR:
            hw_fmt = FMT6_ASTC_8x6;
            return true;
        case NM_FMT_ASTC_8x8_HDR:
            hw_fmt = FMT6_ASTC_8x8;
            return true;
        case NM_FMT_ASTC_10x5_HDR:
            hw_fmt = FMT6_ASTC_10x5;
            return true;
        case NM_FMT_ASTC_10x6_HDR:
            hw_fmt = FMT6_ASTC_10x6;
            return true;
        case NM_FMT_ASTC_10x8_HDR:
            hw_fmt = FMT6_ASTC_10x8;
            return true;
        case NM_FMT_ASTC_10x10_HDR:
            hw_fmt = FMT6_ASTC_10x10;
            return true;
        case NM_FMT_ASTC_12x10_HDR:
            hw_fmt = FMT6_ASTC_12x10;
            return true;
        case NM_FMT_ASTC_12x12_HDR:
            hw_fmt = FMT6_ASTC_12x12;
            return true;
        case NM_FMT_ASTC_4x4_SRGB:
            hw_fmt = FMT6_ASTC_4x4;
            srgb = true;
            return true;
        case NM_FMT_ASTC_5x4_SRGB:
            hw_fmt = FMT6_ASTC_5x4;
            srgb = true;
            return true;
        case NM_FMT_ASTC_5x5_SRGB:
            hw_fmt = FMT6_ASTC_5x5;
            srgb = true;
            return true;
        case NM_FMT_ASTC_6x5_SRGB:
            hw_fmt = FMT6_ASTC_6x5;
            srgb = true;
            return true;
        case NM_FMT_ASTC_6x6_SRGB:
            hw_fmt = FMT6_ASTC_6x6;
            srgb = true;
            return true;
        case NM_FMT_ASTC_8x5_SRGB:
            hw_fmt = FMT6_ASTC_8x5;
            srgb = true;
            return true;
        case NM_FMT_ASTC_8x6_SRGB:
            hw_fmt = FMT6_ASTC_8x6;
            srgb = true;
            return true;
        case NM_FMT_ASTC_8x8_SRGB:
            hw_fmt = FMT6_ASTC_8x8;
            srgb = true;
            return true;
        case NM_FMT_ASTC_10x5_SRGB:
            hw_fmt = FMT6_ASTC_10x5;
            srgb = true;
            return true;
        case NM_FMT_ASTC_10x6_SRGB:
            hw_fmt = FMT6_ASTC_10x6;
            srgb = true;
            return true;
        case NM_FMT_ASTC_10x8_SRGB:
            hw_fmt = FMT6_ASTC_10x8;
            srgb = true;
            return true;
        case NM_FMT_ASTC_10x10_SRGB:
            hw_fmt = FMT6_ASTC_10x10;
            srgb = true;
            return true;
        case NM_FMT_ASTC_12x10_SRGB:
            hw_fmt = FMT6_ASTC_12x10;
            srgb = true;
            return true;
        case NM_FMT_ASTC_12x12_SRGB:
            hw_fmt = FMT6_ASTC_12x12;
            srgb = true;
            return true;
        // BGR10_XR: same 10_10_10_2 hw format as BGR10A2 (Mesa fd6_format_table.c:211,
        // B10G10R10X2 tex=FMT6_10_10_10_2_UNORM swap WXYZ); the X field reads 1.0 in Metal XR.
        case NM_FMT_BGR10_XR_UNORM:
            hw_fmt = FMT6_10_10_10_2_UNORM;
            swap = WXYZ;
            return true;
        case NM_FMT_BGR10_XR_SRGB:
            hw_fmt = FMT6_10_10_10_2_UNORM;
            swap = WXYZ;
            srgb = true;
            return true;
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
        case NM_FMT_BGR10_XR_UNORM:
        case NM_FMT_BGR10_XR_SRGB:
        case NM_FMT_RG11B10_FLOAT:
        case NM_FMT_RGB9E5_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8:
        case NM_FMT_DEPTH24_STENCIL8:
        case NM_FMT_X24S8_UINT:             return 4u;
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_RGBA16_SNORM:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA16_FLOAT:
        case NM_FMT_EAC_R11_UNORM:
        case NM_FMT_EAC_R11_SNORM:
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
        case NM_FMT_ETC2_RGB8A1:
        case NM_FMT_ETC2_RGB8A1_SRGB:
        case NM_FMT_BC1_RGBA:
        case NM_FMT_BC1_RGBA_SRGB:
        case NM_FMT_BC4_R_UNORM:
        case NM_FMT_BC4_R_SNORM:           return 8u;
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
        case NM_FMT_EAC_RG11_UNORM:
        case NM_FMT_EAC_RG11_SNORM:
        case NM_FMT_EAC_RGBA8:
        case NM_FMT_EAC_RGBA8_SRGB:
        case NM_FMT_ASTC_4x4_SRGB:
        case NM_FMT_ASTC_5x4_SRGB:
        case NM_FMT_ASTC_5x5_SRGB:
        case NM_FMT_ASTC_6x5_SRGB:
        case NM_FMT_ASTC_6x6_SRGB:
        case NM_FMT_ASTC_8x5_SRGB:
        case NM_FMT_ASTC_8x6_SRGB:
        case NM_FMT_ASTC_8x8_SRGB:
        case NM_FMT_ASTC_10x5_SRGB:
        case NM_FMT_ASTC_10x6_SRGB:
        case NM_FMT_ASTC_10x8_SRGB:
        case NM_FMT_ASTC_10x10_SRGB:
        case NM_FMT_ASTC_12x10_SRGB:
        case NM_FMT_ASTC_12x12_SRGB:
        case NM_FMT_ASTC_4x4_LDR:
        case NM_FMT_ASTC_5x4_LDR:
        case NM_FMT_ASTC_5x5_LDR:
        case NM_FMT_ASTC_6x5_LDR:
        case NM_FMT_ASTC_6x6_LDR:
        case NM_FMT_ASTC_8x5_LDR:
        case NM_FMT_ASTC_8x6_LDR:
        case NM_FMT_ASTC_8x8_LDR:
        case NM_FMT_ASTC_10x5_LDR:
        case NM_FMT_ASTC_10x6_LDR:
        case NM_FMT_ASTC_10x8_LDR:
        case NM_FMT_ASTC_10x10_LDR:
        case NM_FMT_ASTC_12x10_LDR:
        case NM_FMT_ASTC_12x12_LDR:
        case NM_FMT_ASTC_4x4_HDR:
        case NM_FMT_ASTC_5x4_HDR:
        case NM_FMT_ASTC_5x5_HDR:
        case NM_FMT_ASTC_6x5_HDR:
        case NM_FMT_ASTC_6x6_HDR:
        case NM_FMT_ASTC_8x5_HDR:
        case NM_FMT_ASTC_8x6_HDR:
        case NM_FMT_ASTC_8x8_HDR:
        case NM_FMT_ASTC_10x5_HDR:
        case NM_FMT_ASTC_10x6_HDR:
        case NM_FMT_ASTC_10x8_HDR:
        case NM_FMT_ASTC_10x10_HDR:
        case NM_FMT_ASTC_12x10_HDR:
        case NM_FMT_ASTC_12x12_HDR:
        case NM_FMT_BC7_RGBA_UNORM:
        case NM_FMT_BC7_RGBA_UNORM_SRGB:   return 16u;
        default:                           return 0u;
    }
}

bool is_bc_tex_format(uint16_t fmt) {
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
            return true;
        case NM_FMT_EAC_R11_UNORM:
        case NM_FMT_EAC_R11_SNORM:
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
        case NM_FMT_ETC2_RGB8A1:
        case NM_FMT_ETC2_RGB8A1_SRGB:
        case NM_FMT_EAC_RG11_UNORM:
        case NM_FMT_EAC_RG11_SNORM:
        case NM_FMT_EAC_RGBA8:
        case NM_FMT_EAC_RGBA8_SRGB:
        case NM_FMT_ASTC_4x4_SRGB:
        case NM_FMT_ASTC_5x4_SRGB:
        case NM_FMT_ASTC_5x5_SRGB:
        case NM_FMT_ASTC_6x5_SRGB:
        case NM_FMT_ASTC_6x6_SRGB:
        case NM_FMT_ASTC_8x5_SRGB:
        case NM_FMT_ASTC_8x6_SRGB:
        case NM_FMT_ASTC_8x8_SRGB:
        case NM_FMT_ASTC_10x5_SRGB:
        case NM_FMT_ASTC_10x6_SRGB:
        case NM_FMT_ASTC_10x8_SRGB:
        case NM_FMT_ASTC_10x10_SRGB:
        case NM_FMT_ASTC_12x10_SRGB:
        case NM_FMT_ASTC_12x12_SRGB:
        case NM_FMT_ASTC_4x4_LDR:
        case NM_FMT_ASTC_5x4_LDR:
        case NM_FMT_ASTC_5x5_LDR:
        case NM_FMT_ASTC_6x5_LDR:
        case NM_FMT_ASTC_6x6_LDR:
        case NM_FMT_ASTC_8x5_LDR:
        case NM_FMT_ASTC_8x6_LDR:
        case NM_FMT_ASTC_8x8_LDR:
        case NM_FMT_ASTC_10x5_LDR:
        case NM_FMT_ASTC_10x6_LDR:
        case NM_FMT_ASTC_10x8_LDR:
        case NM_FMT_ASTC_10x10_LDR:
        case NM_FMT_ASTC_12x10_LDR:
        case NM_FMT_ASTC_12x12_LDR:
        case NM_FMT_ASTC_4x4_HDR:
        case NM_FMT_ASTC_5x4_HDR:
        case NM_FMT_ASTC_5x5_HDR:
        case NM_FMT_ASTC_6x5_HDR:
        case NM_FMT_ASTC_6x6_HDR:
        case NM_FMT_ASTC_8x5_HDR:
        case NM_FMT_ASTC_8x6_HDR:
        case NM_FMT_ASTC_8x8_HDR:
        case NM_FMT_ASTC_10x5_HDR:
        case NM_FMT_ASTC_10x6_HDR:
        case NM_FMT_ASTC_10x8_HDR:
        case NM_FMT_ASTC_10x10_HDR:
        case NM_FMT_ASTC_12x10_HDR:
        case NM_FMT_ASTC_12x12_HDR:
        default:
            return false;
    }
}

uint32_t tex_format_block_bytes(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_EAC_R11_UNORM:
        case NM_FMT_EAC_R11_SNORM:
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
        case NM_FMT_ETC2_RGB8A1:
        case NM_FMT_ETC2_RGB8A1_SRGB:
        case NM_FMT_BC1_RGBA:
        case NM_FMT_BC1_RGBA_SRGB:
        case NM_FMT_BC4_R_UNORM:
        case NM_FMT_BC4_R_SNORM:
            return 8u;
        case NM_FMT_BC2_RGBA:
        case NM_FMT_BC2_RGBA_SRGB:
        case NM_FMT_BC3_RGBA:
        case NM_FMT_BC3_RGBA_SRGB:
        case NM_FMT_BC5_RG_UNORM:
        case NM_FMT_BC5_RG_SNORM:
        case NM_FMT_BC6H_RGB_FLOAT:
        case NM_FMT_BC6H_RGB_UFLOAT:
        case NM_FMT_EAC_RG11_UNORM:
        case NM_FMT_EAC_RG11_SNORM:
        case NM_FMT_EAC_RGBA8:
        case NM_FMT_EAC_RGBA8_SRGB:
        case NM_FMT_ASTC_4x4_SRGB:
        case NM_FMT_ASTC_5x4_SRGB:
        case NM_FMT_ASTC_5x5_SRGB:
        case NM_FMT_ASTC_6x5_SRGB:
        case NM_FMT_ASTC_6x6_SRGB:
        case NM_FMT_ASTC_8x5_SRGB:
        case NM_FMT_ASTC_8x6_SRGB:
        case NM_FMT_ASTC_8x8_SRGB:
        case NM_FMT_ASTC_10x5_SRGB:
        case NM_FMT_ASTC_10x6_SRGB:
        case NM_FMT_ASTC_10x8_SRGB:
        case NM_FMT_ASTC_10x10_SRGB:
        case NM_FMT_ASTC_12x10_SRGB:
        case NM_FMT_ASTC_12x12_SRGB:
        case NM_FMT_ASTC_4x4_LDR:
        case NM_FMT_ASTC_5x4_LDR:
        case NM_FMT_ASTC_5x5_LDR:
        case NM_FMT_ASTC_6x5_LDR:
        case NM_FMT_ASTC_6x6_LDR:
        case NM_FMT_ASTC_8x5_LDR:
        case NM_FMT_ASTC_8x6_LDR:
        case NM_FMT_ASTC_8x8_LDR:
        case NM_FMT_ASTC_10x5_LDR:
        case NM_FMT_ASTC_10x6_LDR:
        case NM_FMT_ASTC_10x8_LDR:
        case NM_FMT_ASTC_10x10_LDR:
        case NM_FMT_ASTC_12x10_LDR:
        case NM_FMT_ASTC_12x12_LDR:
        case NM_FMT_ASTC_4x4_HDR:
        case NM_FMT_ASTC_5x4_HDR:
        case NM_FMT_ASTC_5x5_HDR:
        case NM_FMT_ASTC_6x5_HDR:
        case NM_FMT_ASTC_6x6_HDR:
        case NM_FMT_ASTC_8x5_HDR:
        case NM_FMT_ASTC_8x6_HDR:
        case NM_FMT_ASTC_8x8_HDR:
        case NM_FMT_ASTC_10x5_HDR:
        case NM_FMT_ASTC_10x6_HDR:
        case NM_FMT_ASTC_10x8_HDR:
        case NM_FMT_ASTC_10x10_HDR:
        case NM_FMT_ASTC_12x10_HDR:
        case NM_FMT_ASTC_12x12_HDR:
        case NM_FMT_BC7_RGBA_UNORM:
        case NM_FMT_BC7_RGBA_UNORM_SRGB:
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
        case NM_FMT_DEPTH24_STENCIL8:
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
            base[3] = A6XX_TEX_ONE;
            break;
        case NM_FMT_X24S8_UINT:
            // Stencil aspect of Depth24Stencil8 through FMT6_Z24_UINT_S8_UINT, which yields (d, s, 0, 1):
            // Mesa fd6_view.cc fdl6_format_swiz X24S8_UINT case with has_z24uint_s8uint (swizzle the
            // depth away, zero the rest): (Y, ZERO, Z, W).
            base[0] = A6XX_TEX_Y;
            base[1] = A6XX_TEX_ZERO;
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
    const bool is_bc = is_bc_tex_format(pixel_format);
    uint32_t bw = 1u, bh = 1u;
    if (is_bc) tex_format_block_dim(pixel_format, bw, bh);
    const uint32_t cpp = tex_format_block_bytes(pixel_format);
    if (cpp == 0) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    std::memset(out_layout, 0, sizeof(*out_layout));

    // Exact Mesa 85fda3b36405 fd6_layout.c & freedreno_layout.h `fdl_pitch`:
    // pitchalign_shift = 6 (64B), pitch0 = align(nblocksx0 * cpp, 64) (or caller pitch0_override),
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

NmEmitStatus nm_a740_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                            uint32_t out_dwords[16]) {
    if (!out_dwords || gpu_va == 0 || size_bytes == 0 || size_bytes > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((gpu_va & 0x1ULL) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }

    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);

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
    const uint64_t raw_elems = ((gpu_va & 3ULL) == 0ULL)
        ? (((size_bytes + 3ULL) / 4ULL) * 2ULL)
        : ((size_bytes + 1ULL) / kElemSize);
    const uint32_t elements = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::min<uint64_t>(raw_elems, UINT32_MAX)));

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

    const bool is_bc = is_bc_compressed_format(params->pixel_format);

    // Typed texture buffer (MTLTextureTypeTextureBuffer): encode A6XX_TEX_BUFFER using
    // Mesa fd6_view.cc:601-618 (NUM_ELEMENTS split across WIDTH[14:0]/HEIGHT[29:15],
    // STRUCTSIZETEXELS=1, STARTOFFSETTEXELS=(va & 0x3f)/elem_size, 64B-aligned base IOVA).
    if (params->tex_type == NM_A740_TEX_BUFFER) {
        const uint32_t elem_size = tex_format_cpp(params->pixel_format);
        const uint32_t samples = params->sample_count ? params->sample_count : 1u;
        const uint32_t mips = params->mip_levels ? params->mip_levels : 1u;
        if (is_ycbcr_2plane || is_bc || elem_size == 0u || params->layout != NM_LAYOUT_LINEAR ||
            samples > 1u || mips > 1u) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if ((params->gpu_va % elem_size) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint32_t elements = params->width;
        if (elements == 0u || elements > (1u << 27u)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint64_t base_iova = params->gpu_va & ~0x3FULL;
        const uint32_t texel_offset = static_cast<uint32_t>((params->gpu_va & 0x3FULL) / elem_size);
        std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);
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

    if (params->stride_bytes == 0 || (params->stride_bytes & 0x3Fu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    uint32_t bw = 1u, bh = 1u;
    tex_format_block_dim(params->pixel_format, bw, bh);
    if (is_bc) {
        const uint64_t min_row =
            static_cast<uint64_t>((params->width + bw - 1u) / bw) *
            static_cast<uint64_t>(tex_format_cpp(params->pixel_format));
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
    if (is_bc && samples > 1u) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    enum a3xx_msaa_samples msaa = MSAA_ONE;
    switch (samples) {
        case 1: msaa = MSAA_ONE; break;
        case 2: msaa = MSAA_TWO; break;
        case 4: msaa = MSAA_FOUR; break;
        case 8: msaa = MSAA_EIGHT; break;
        default: return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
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
    uint32_t pitchalign_rel = 0u;
    uint64_t pixel_va = params->gpu_va;
    if (is_ubwc) {
        if (params->tex_type == NM_A740_TEX_1D ||
            params->tex_type == NM_A740_TEX_3D ||
            params->tex_type == NM_A740_TEX_BUFFER) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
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
    } else if (is_tiled63) {
        if (params->tex_type == NM_A740_TEX_1D ||
            params->tex_type == NM_A740_TEX_3D ||
            params->tex_type == NM_A740_TEX_BUFFER || mips > 1u) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        NmEmitStatus tst = nm_a740_validate_tiled63_surface(
            params->gpu_va, 0u, 0u /* check_size=0 */,
            params->width, params->height, params->stride_bytes,
            params->pixel_format, samples, total_layers, &tiled);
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
    const uint32_t nblocksy0 = (params->height + bh - 1u) / bh;
    uint64_t default_array_pitch =
        ((static_cast<uint64_t>(params->stride_bytes) * static_cast<uint64_t>(nblocksy0)) + 4095ULL) &
        ~4095ULL;
    if (!is_ubwc && !is_tiled63 && !is_ycbcr_2plane && eff_array_pitch_param == 0u && mips > 1u) {
        NmA740LinearMipLayout mip_l{};
        if (nm_a740_compute_linear_mip_layout_ex(
                params->width, params->height, params->pixel_format,
                mips, total_layers, params->stride_bytes, &mip_l) == NM_EMIT_OK) {
            default_array_pitch = mip_l.layer_size_bytes;
        }
    }
    const uint32_t array_pitch = is_ubwc
        ? ubwc.pixel_layer_size
        : (is_tiled63
            ? (eff_array_pitch_param ? eff_array_pitch_param : tiled.layer_size)
            : (eff_array_pitch_param
                ? eff_array_pitch_param
                : static_cast<uint32_t>(std::min<uint64_t>(default_array_pitch, 0xFFFFF000ULL))));

    std::memset(out_dwords, 0, NM_A740_BINDLESS_DESC_BYTES);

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
        // Mesa fd6_view.cc:341-344 + fd6_layout.c:291-324: Adreno A6xx/A7xx TPL1 requires
        // TEX_MEMOBJ_3_MIN_LAYERSZ to match the last mip level's 4 KiB-aligned 3D slice stride.
        const bool is_bc = is_bc_tex_format(params->pixel_format);
        const uint32_t bw = is_bc ? 4u : 1u;
        const uint32_t bh = is_bc ? 4u : 1u;
        const uint32_t cpp = tex_format_block_bytes(params->pixel_format);
        uint64_t slice0 = array_pitch;
        uint64_t min_3d_layer_size = 0;
        uint64_t last_slice_size = slice0;
        uint32_t prev_pitch = params->stride_bytes;
        for (uint32_t lvl = 1u; lvl < mips; ++lvl) {
            const uint32_t lw = (params->width >> lvl) ? (params->width >> lvl) : 1u;
            const uint32_t lh = (params->height >> lvl) ? (params->height >> lvl) : 1u;
            const uint32_t bx = (lw + bw - 1u) / bw;
            uint32_t by = (lh + bh - 1u) / bh;
            if (lvl == mips - 1u) {
                by = (by + 3u) & ~3u;
            }
            const uint32_t pitch_l = ((bx * cpp) + 63u) & ~63u;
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
        out_dwords[3] |= A6XX_TEX_MEMOBJ_3_MIN_LAYERSZ(
            static_cast<uint32_t>(std::min<uint64_t>(last_slice_size, 15ULL * 4096ULL)));
    }
    if (is_ubwc) {
        out_dwords[3] |= A6XX_TEX_MEMOBJ_3_FLAG;
    }
    // Mesa fd6_layout.c:163-165 & fd6_view.cc:278-279 (#240.5):
    // Set TILE_ALL on all tiled/UBWC depth/stencil surfaces (D16, D32F, S8, D32FS8).
    const bool is_depth_stencil_fmt =
        (params->pixel_format == NM_FMT_DEPTH16_UNORM ||
         params->pixel_format == NM_FMT_DEPTH32_FLOAT ||
         params->pixel_format == NM_FMT_STENCIL8 ||
         params->pixel_format == NM_FMT_DEPTH24_STENCIL8 ||
         params->pixel_format == NM_FMT_X24S8_UINT ||
         params->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8);
    if ((is_depth_stencil_fmt && (is_ubwc || is_tiled63)) ||
        (is_bc && is_tiled63 && params->width < 16u)) {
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
            const uint64_t flag_va = params->gpu_va;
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

NmEmitStatus nm_a740_pack_sampler_descriptor(const NmA740SamplerDescParams *params,
                                             uint32_t out_dwords[16]) {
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

} // extern "C"
