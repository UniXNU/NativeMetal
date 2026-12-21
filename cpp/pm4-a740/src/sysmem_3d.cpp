// SPDX-License-Identifier: BSD-2-Clause-Patent
// Phase 3 Layer 1: Adreno 740 (0x43050a01) Sysmem 3D Graphics PM4 Emitter.
// Cross-checked register-for-register against golden silicon capture
// `sheng-gpu-golden-capture/04_turnip_pm4_ir3/cffdump_decoded/07_api_boundary__pid2909__sub1.txt`.
// Uses Mesa 85fda3b36405 generated A7XX/A6XX pack builders exclusively — zero hand-rolled bitfields.

#include "pm4_a740/chip_gmem.hpp"
#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/gmem_a740.h"
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/ubwc_a740.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace nm::pm4 {
namespace {

float linear_to_srgb_f32(float c) {
    if (!(c > 0.0f)) return 0.0f;
    if (c >= 1.0f) return 1.0f;
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

uint32_t f32_to_unorm8(float c) {
    if (!(c > 0.0f)) return 0u;
    if (c >= 1.0f) return 255u;
    const long v = std::lround(c * 255.0f);
    if (v <= 0) return 0u;
    if (v >= 255) return 255u;
    return static_cast<uint32_t>(v);
}

// IEEE-754 binary32 -> binary16 (round-to-nearest-even) for A740 R2D_FLOAT16 clear values.
uint32_t f32_to_f16_bits(float v) {
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 128) {
        return sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u);
    }
    if (exp > 15) {
        return sign | 0x7C00u;
    }
    if (exp < -14) {
        if (exp < -24) return sign;
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) {
            ++h;
        }
        return sign | h;
    }
    uint32_t h = (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        ++h;
    }
    return sign | h;
}

uint32_t f32_to_snorm8(float c) {
    if (std::isnan(c)) return 0u;
    if (c <= -1.0f) return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(-127)));
    if (c >= 1.0f) return 127u;
    const long v = std::lround(c * 127.0f);
    const int8_t clamped = static_cast<int8_t>(std::clamp<long>(v, -127, 127));
    return static_cast<uint32_t>(static_cast<uint8_t>(clamped));
}

uint32_t f32_quantize_unorm16_bits(float c) {
    if (!(c > 0.0f)) return std::bit_cast<uint32_t>(0.0f);
    if (c >= 1.0f) return std::bit_cast<uint32_t>(1.0f);
    const float q = static_cast<float>(std::lround(c * 65535.0f)) / 65535.0f;
    return std::bit_cast<uint32_t>(q);
}

uint32_t f32_quantize_snorm16_bits(float c) {
    if (std::isnan(c)) return std::bit_cast<uint32_t>(0.0f);
    if (c <= -1.0f) return std::bit_cast<uint32_t>(-1.0f);
    if (c >= 1.0f) return std::bit_cast<uint32_t>(1.0f);
    const float q = static_cast<float>(std::lround(c * 32767.0f)) / 32767.0f;
    return std::bit_cast<uint32_t>(q);
}

bool is_16bit_snorm_format(uint16_t fmt) {
    return fmt == NM_FMT_R16_SNORM || fmt == NM_FMT_RG16_SNORM || fmt == NM_FMT_RGBA16_SNORM;
}

bool is_16bit_unorm_format(uint16_t fmt) {
    return fmt == NM_FMT_R16_UNORM || fmt == NM_FMT_RG16_UNORM ||
           fmt == NM_FMT_RGBA16_UNORM || fmt == NM_FMT_DEPTH16_UNORM;
}

bool is_snorm8_format(uint16_t fmt) {
    return fmt == NM_FMT_R8_SNORM || fmt == NM_FMT_RG8_SNORM || fmt == NM_FMT_RGBA8_SNORM;
}

bool is_pure_uint_format(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_UINT:
        case NM_FMT_R16_UINT:
        case NM_FMT_RG8_UINT:
        case NM_FMT_R32_UINT:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA32_UINT:
            return true;
        default:
            return false;
    }
}

bool is_pure_sint_format(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_SINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA32_SINT:
            return true;
        default:
            return false;
    }
}

bool is_pure_int_format(uint16_t fmt) {
    return is_pure_uint_format(fmt) || is_pure_sint_format(fmt);
}

enum a6xx_sp_a2d_output_ifmt_type a2d_output_ifmt_type(uint16_t fmt) {
    if (is_pure_uint_format(fmt)) return OUTPUT_IFMT_2D_UINT;
    if (is_pure_sint_format(fmt)) return OUTPUT_IFMT_2D_SINT;
    return OUTPUT_IFMT_2D_FLOAT;
}

// Mesa 85fda3b36405 tu_clear_blit.cc:798: half_precision is strictly for fp16 / r11g11b10f
// (false for RGB10A2_UNORM, #240.4).
bool a2d_is_half_precision(uint16_t fmt) {
    return fmt == NM_FMT_R16_FLOAT || fmt == NM_FMT_RG16_FLOAT ||
           fmt == NM_FMT_RGBA16_FLOAT || fmt == NM_FMT_RG11B10_FLOAT;
}

enum a6xx_format a2d_src_fmt(enum a6xx_format hw_fmt) {
    return (hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_10_10_10_2_UNORM : hw_fmt;
}

enum a6xx_format a2d_sp_fmt(enum a6xx_format hw_fmt) {
    return (hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_16_16_16_16_FLOAT : hw_fmt;
}

// Pack canonical IEEE-754 f32 bit patterns (or raw u32/i32 lanes for pure integer formats)
// into A740 RB_A2D_CLEAR_COLOR_DW0..3 matching Mesa 85fda3b36405 tu_clear_blit.cc:421-445.
void pack_a2d_clear_color(uint16_t fmt, const uint32_t clear_bits[4], enum a6xx_2d_ifmt clear_ifmt,
                          bool is_srgb, uint32_t out_dw[4]) {
    if (fmt == NM_FMT_A8_UNORM) {
        // Mesa tu_clear_blit.cc:415-430: PIPE_FORMAT_A8_UNORM swizzle is {0, 0, 0, X},
        // so DW0..2 stay 0 and only DW3 carries the alpha unorm8 value.
        out_dw[0] = 0u;
        out_dw[1] = 0u;
        out_dw[2] = 0u;
        out_dw[3] = f32_to_unorm8(std::bit_cast<float>(clear_bits[3]));
        return;
    }
    if (fmt == NM_FMT_RGB9E5_FLOAT) {
        out_dw[0] = nm::pm4::pack_rgb9e5(std::bit_cast<float>(clear_bits[0]), std::bit_cast<float>(clear_bits[1]),
                                         std::bit_cast<float>(clear_bits[2]));
        out_dw[1] = out_dw[2] = out_dw[3] = 0u;
        return;
    }
    const bool is_unorm16 = is_16bit_unorm_format(fmt);
    const bool is_snorm16 = is_16bit_snorm_format(fmt);
    const bool is_snorm8 = is_snorm8_format(fmt);
    for (int i = 0; i < 4; ++i) {
        if (clear_ifmt == R2D_INT8 || clear_ifmt == R2D_INT16 || clear_ifmt == R2D_INT32) {
            out_dw[i] = clear_bits[i];
            continue;
        }
        float f = std::bit_cast<float>(clear_bits[i]);
        if (is_snorm8) {
            // Mesa tu_clear_blit.cc:421-429 (#240.4): SNORM8 uses R2D_UNORM8 ifmt with snorm8 packing.
            out_dw[i] = f32_to_snorm8(f);
        } else if (clear_ifmt == R2D_UNORM8) {
            if (is_srgb && i < 3) {
                f = linear_to_srgb_f32(f);
            }
            out_dw[i] = f32_to_unorm8(f);
        } else if (clear_ifmt == R2D_FLOAT16) {
            out_dw[i] = f32_to_f16_bits(f);
        } else if (clear_ifmt == R2D_FLOAT32 && is_unorm16) {
            out_dw[i] = f32_quantize_unorm16_bits(f);
        } else if (clear_ifmt == R2D_FLOAT32 && is_snorm16) {
            out_dw[i] = f32_quantize_snorm16_bits(f);
        } else {
            out_dw[i] = clear_bits[i];
        }
    }
}

enum a6xx_format map_color_format(uint16_t fmt, enum a3xx_color_swap &swap_out,
                                  enum a6xx_2d_ifmt &ifmt_out, bool &srgb_out) {
    swap_out = WZYX;
    ifmt_out = R2D_UNORM8;
    srgb_out = false;
    switch (fmt) {
        case NM_FMT_A8_UNORM:
            return FMT6_A8_UNORM;
        case NM_FMT_R8_UNORM:
            return FMT6_8_UNORM;
        case NM_FMT_R8_UNORM_SRGB:
            ifmt_out = R2D_UNORM8_SRGB;
            srgb_out = true;
            return FMT6_8_UNORM;
        case NM_FMT_R8_SNORM:
            // Mesa tu_clear_blit.cc:196-197 (#240.4): SNORM8 uses R2D_UNORM8 (never R2D_SNORM8).
            return FMT6_8_SNORM;
        case NM_FMT_R8_UINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_UINT;
        case NM_FMT_R8_SINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_SINT;
        case NM_FMT_R16_UNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_UNORM;
        case NM_FMT_R16_SNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_SNORM;
        case NM_FMT_R16_UINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_UINT;
        case NM_FMT_R16_SINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_SINT;
        case NM_FMT_R16_FLOAT:
            ifmt_out = R2D_FLOAT16;
            return FMT6_16_FLOAT;
        case NM_FMT_RG8_UNORM:
            return FMT6_8_8_UNORM;
        case NM_FMT_RG8_UNORM_SRGB:
            ifmt_out = R2D_UNORM8_SRGB;
            srgb_out = true;
            return FMT6_8_8_UNORM;
        case NM_FMT_RG8_SNORM:
            return FMT6_8_8_SNORM;
        case NM_FMT_RG8_UINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_8_UINT;
        case NM_FMT_RG8_SINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_8_SINT;
        // Packed 16-bit formats clear through R2D_UNORM8 (Mesa format_to_ifmt: 4/5-bit -> UNORM8).
        case NM_FMT_B5G6R5_UNORM:
            swap_out = WXYZ;
            return FMT6_5_6_5_UNORM;
        case NM_FMT_A1BGR5_UNORM:
            swap_out = XYZW;
            return FMT6_5_5_5_1_UNORM;
        case NM_FMT_ABGR4_UNORM:
            swap_out = XYZW;
            return FMT6_4_4_4_4_UNORM;
        case NM_FMT_BGR5A1_UNORM:
            swap_out = WXYZ;
            return FMT6_5_5_5_1_UNORM;
        case NM_FMT_R32_UINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_UINT;
        case NM_FMT_R32_SINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_SINT;
        case NM_FMT_R32_FLOAT:
            ifmt_out = R2D_FLOAT32;
            return FMT6_32_FLOAT;
        case NM_FMT_RG16_UNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_16_UNORM;
        case NM_FMT_RG16_SNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_16_SNORM;
        case NM_FMT_RG16_UINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_16_UINT;
        case NM_FMT_RG16_SINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_16_SINT;
        case NM_FMT_RG16_FLOAT:
            ifmt_out = R2D_FLOAT16;
            return FMT6_16_16_FLOAT;
        case NM_FMT_RGBA8_UNORM:
            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_UNORM_SRGB:
            ifmt_out = R2D_UNORM8_SRGB;
            srgb_out = true;
            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_SNORM:
            return FMT6_8_8_8_8_SNORM;
        case NM_FMT_RGBA8_UINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_8_8_8_UINT;
        case NM_FMT_RGBA8_SINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_8_8_8_SINT;
        case NM_FMT_BGRA8_UNORM:
            swap_out = WXYZ;
            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_BGRA8_UNORM_SRGB:
            swap_out = WXYZ;
            ifmt_out = R2D_UNORM8_SRGB;
            srgb_out = true;
            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGB10A2_UNORM:
            ifmt_out = R2D_FLOAT16;
            return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RGB10A2_UINT:
            ifmt_out = R2D_INT16;
            return FMT6_10_10_10_2_UINT;
        case NM_FMT_BGR10A2_UNORM:
            swap_out = WXYZ;
            ifmt_out = R2D_FLOAT16;
            return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RG11B10_FLOAT:
            ifmt_out = R2D_FLOAT16;
            return FMT6_11_11_10_FLOAT;
        case NM_FMT_RGB9E5_FLOAT:
            ifmt_out = R2D_FLOAT32;
            return FMT6_9_9_9_E5_FLOAT;
        case NM_FMT_RG32_UINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_32_UINT;
        case NM_FMT_RG32_SINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_32_SINT;
        case NM_FMT_RG32_FLOAT:
            ifmt_out = R2D_FLOAT32;
            return FMT6_32_32_FLOAT;
        case NM_FMT_RGBA16_UNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_16_16_16_UNORM;
        case NM_FMT_RGBA16_SNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_16_16_16_SNORM;
        case NM_FMT_RGBA16_UINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_16_16_16_UINT;
        case NM_FMT_RGBA16_SINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_16_16_16_SINT;
        case NM_FMT_RGBA16_FLOAT:
            ifmt_out = R2D_FLOAT16;
            return FMT6_16_16_16_16_FLOAT;
        case NM_FMT_RGBA32_UINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_32_32_32_UINT;
        case NM_FMT_RGBA32_SINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_32_32_32_SINT;
        case NM_FMT_RGBA32_FLOAT:
            ifmt_out = R2D_FLOAT32;
            return FMT6_32_32_32_32_FLOAT;
        default:
            return FMT6_NONE;
    }
}

enum a6xx_depth_format map_depth_format(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_DEPTH16_UNORM:
            return DEPTH6_16;
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8:
            return DEPTH6_32;
        default:
            return DEPTH6_NONE;
    }
}

void extract_sysmem_stencil_actions(const NmRenderPassAttachmentDesc &ds,
                                    uint32_t &s_load, uint32_t &s_store) {
    if ((ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) != 0u) {
        s_load = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK;
        s_store = (ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK;
    } else {
        s_load = ds.load_action;
        s_store = ds.store_action;
    }
}

enum a3xx_msaa_samples map_samples(uint32_t sample_count, bool &msaa_disable_out) {
    switch (sample_count) {
        case 2:
            msaa_disable_out = false;
            return MSAA_TWO;
        case 4:
            msaa_disable_out = false;
            return MSAA_FOUR;
        default:
            msaa_disable_out = true;
            return MSAA_ONE;
    }
}

enum pc_di_primtype map_prim_type(uint32_t pt, bool &valid) {
    valid = true;
    switch (pt) {
        case NM_PRIM_POINT_LIST:
            return DI_PT_POINTLIST;
        case NM_PRIM_LINE_LIST:
            return DI_PT_LINELIST;
        case NM_PRIM_LINE_STRIP:
            return DI_PT_LINESTRIP;
        case NM_PRIM_TRIANGLE_LIST:
            return DI_PT_TRILIST;
        case NM_PRIM_TRIANGLE_STRIP:
            return DI_PT_TRISTRIP;
        case NM_PRIM_LINE_LOOP:
            return DI_PT_LINELOOP;
        case NM_PRIM_TRIANGLE_FAN:
            return DI_PT_TRIFAN;
        default:
            valid = false;
            return DI_PT_NONE;
    }
}

enum adreno_compare_func map_compare_func(uint32_t f) {
    switch (f) {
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

enum adreno_rb_blend_factor map_blend_factor(uint32_t bf) {
    switch (bf) {
        case NM_BLEND_ZERO:                  return FACTOR_ZERO;
        case NM_BLEND_ONE:                   return FACTOR_ONE;
        case NM_BLEND_SRC_COLOR:             return FACTOR_SRC_COLOR;
        case NM_BLEND_ONE_MINUS_SRC_COLOR:   return FACTOR_ONE_MINUS_SRC_COLOR;
        case NM_BLEND_SRC_ALPHA:             return FACTOR_SRC_ALPHA;
        case NM_BLEND_ONE_MINUS_SRC_ALPHA:   return FACTOR_ONE_MINUS_SRC_ALPHA;
        case NM_BLEND_DST_COLOR:             return FACTOR_DST_COLOR;
        case NM_BLEND_ONE_MINUS_DST_COLOR:   return FACTOR_ONE_MINUS_DST_COLOR;
        case NM_BLEND_DST_ALPHA:             return FACTOR_DST_ALPHA;
        case NM_BLEND_ONE_MINUS_DST_ALPHA:   return FACTOR_ONE_MINUS_DST_ALPHA;
        case NM_BLEND_SRC_ALPHA_SATURATED:   return FACTOR_SRC_ALPHA_SATURATE;
        case NM_BLEND_BLEND_COLOR:           return FACTOR_CONSTANT_COLOR;
        case NM_BLEND_ONE_MINUS_BLEND_COLOR: return FACTOR_ONE_MINUS_CONSTANT_COLOR;
        case NM_BLEND_BLEND_ALPHA:           return FACTOR_CONSTANT_ALPHA;
        case NM_BLEND_ONE_MINUS_BLEND_ALPHA: return FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        case NM_BLEND_SRC1_COLOR:            return FACTOR_SRC1_COLOR;
        case NM_BLEND_ONE_MINUS_SRC1_COLOR:  return FACTOR_ONE_MINUS_SRC1_COLOR;
        case NM_BLEND_SRC1_ALPHA:            return FACTOR_SRC1_ALPHA;
        case NM_BLEND_ONE_MINUS_SRC1_ALPHA:  return FACTOR_ONE_MINUS_SRC1_ALPHA;
        default:                             return FACTOR_ONE;
    }
}

bool is_dual_src_blend_factor(uint32_t bf) {
    return bf == NM_BLEND_SRC1_COLOR || bf == NM_BLEND_ONE_MINUS_SRC1_COLOR ||
           bf == NM_BLEND_SRC1_ALPHA || bf == NM_BLEND_ONE_MINUS_SRC1_ALPHA;
}

enum a3xx_rb_blend_opcode map_blend_op(uint32_t op) {
    switch (op) {
        case NM_BLEND_OP_SUBTRACT:         return BLEND_SRC_MINUS_DST;
        case NM_BLEND_OP_REVERSE_SUBTRACT: return BLEND_DST_MINUS_SRC;
        case NM_BLEND_OP_MIN:              return BLEND_MIN_DST_SRC;
        case NM_BLEND_OP_MAX:              return BLEND_MAX_DST_SRC;
        default:                           return BLEND_DST_PLUS_SRC;
    }
}

enum adreno_stencil_op map_stencil_op(uint32_t op) {
    switch (op & 0x7u) {
        case 1:  return STENCIL_ZERO;
        case 2:  return STENCIL_REPLACE;
        case 3:  return STENCIL_INCR_CLAMP;
        case 4:  return STENCIL_DECR_CLAMP;
        case 5:  return STENCIL_INVERT;
        case 6:  return STENCIL_INCR_WRAP;
        case 7:  return STENCIL_DECR_WRAP;
        default: return STENCIL_KEEP;
    }
}

enum a6xx_format map_vertex_format(uint32_t vfmt, bool &is_float_out, uint32_t &writemask_out,
                                   enum a3xx_color_swap &swap_out) {
    is_float_out = true;
    writemask_out = 0xFu;
    swap_out = WZYX;
    switch (vfmt) {
        case NM_VTX_FMT_FLOAT:             writemask_out = 0x1u; return FMT6_32_FLOAT;
        case NM_VTX_FMT_FLOAT2:            writemask_out = 0x3u; return FMT6_32_32_FLOAT;
        case NM_VTX_FMT_FLOAT3:            writemask_out = 0x7u; return FMT6_32_32_32_FLOAT;
        case NM_VTX_FMT_FLOAT4:            writemask_out = 0xFu; return FMT6_32_32_32_32_FLOAT;
        case NM_VTX_FMT_UCHAR4_NORM:       writemask_out = 0xFu; return FMT6_8_8_8_8_UNORM;
        case NM_VTX_FMT_UCHAR4_NORM_BGRA:  writemask_out = 0xFu; swap_out = WXYZ; return FMT6_8_8_8_8_UNORM;
        case NM_VTX_FMT_HALF:              writemask_out = 0x1u; return FMT6_16_FLOAT;
        case NM_VTX_FMT_HALF2:             writemask_out = 0x3u; return FMT6_16_16_FLOAT;
        case NM_VTX_FMT_HALF3:             writemask_out = 0x7u; return FMT6_16_16_16_FLOAT;
        case NM_VTX_FMT_HALF4:             writemask_out = 0xFu; return FMT6_16_16_16_16_FLOAT;
        case NM_VTX_FMT_UCHAR:             is_float_out = false; writemask_out = 0x1u; return FMT6_8_UINT;
        case NM_VTX_FMT_UCHAR_NORM:        writemask_out = 0x1u; return FMT6_8_UNORM;
        case NM_VTX_FMT_UCHAR2:            is_float_out = false; writemask_out = 0x3u; return FMT6_8_8_UINT;
        case NM_VTX_FMT_UCHAR2_NORM:       writemask_out = 0x3u; return FMT6_8_8_UNORM;
        case NM_VTX_FMT_UCHAR3:            is_float_out = false; writemask_out = 0x7u; return FMT6_8_8_8_UINT;
        case NM_VTX_FMT_UCHAR3_NORM:       writemask_out = 0x7u; return FMT6_8_8_8_UNORM;
        case NM_VTX_FMT_UCHAR4:            is_float_out = false; writemask_out = 0xFu; return FMT6_8_8_8_8_UINT;
        case NM_VTX_FMT_CHAR:              is_float_out = false; writemask_out = 0x1u; return FMT6_8_SINT;
        case NM_VTX_FMT_CHAR_NORM:         writemask_out = 0x1u; return FMT6_8_SNORM;
        case NM_VTX_FMT_CHAR2:             is_float_out = false; writemask_out = 0x3u; return FMT6_8_8_SINT;
        case NM_VTX_FMT_CHAR2_NORM:        writemask_out = 0x3u; return FMT6_8_8_SNORM;
        case NM_VTX_FMT_CHAR3:             is_float_out = false; writemask_out = 0x7u; return FMT6_8_8_8_SINT;
        case NM_VTX_FMT_CHAR3_NORM:        writemask_out = 0x7u; return FMT6_8_8_8_SNORM;
        case NM_VTX_FMT_CHAR4:             is_float_out = false; writemask_out = 0xFu; return FMT6_8_8_8_8_SINT;
        case NM_VTX_FMT_CHAR4_NORM:        writemask_out = 0xFu; return FMT6_8_8_8_8_SNORM;
        case NM_VTX_FMT_USHORT:            is_float_out = false; writemask_out = 0x1u; return FMT6_16_UINT;
        case NM_VTX_FMT_USHORT_NORM:       writemask_out = 0x1u; return FMT6_16_UNORM;
        case NM_VTX_FMT_USHORT2:           is_float_out = false; writemask_out = 0x3u; return FMT6_16_16_UINT;
        case NM_VTX_FMT_USHORT2_NORM:      writemask_out = 0x3u; return FMT6_16_16_UNORM;
        case NM_VTX_FMT_USHORT3:           is_float_out = false; writemask_out = 0x7u; return FMT6_16_16_16_UINT;
        case NM_VTX_FMT_USHORT3_NORM:      writemask_out = 0x7u; return FMT6_16_16_16_UNORM;
        case NM_VTX_FMT_USHORT4:           is_float_out = false; writemask_out = 0xFu; return FMT6_16_16_16_16_UINT;
        case NM_VTX_FMT_USHORT4_NORM:      writemask_out = 0xFu; return FMT6_16_16_16_16_UNORM;
        case NM_VTX_FMT_SHORT:             is_float_out = false; writemask_out = 0x1u; return FMT6_16_SINT;
        case NM_VTX_FMT_SHORT_NORM:        writemask_out = 0x1u; return FMT6_16_SNORM;
        case NM_VTX_FMT_SHORT2:            is_float_out = false; writemask_out = 0x3u; return FMT6_16_16_SINT;
        case NM_VTX_FMT_SHORT2_NORM:       writemask_out = 0x3u; return FMT6_16_16_SNORM;
        case NM_VTX_FMT_SHORT3:            is_float_out = false; writemask_out = 0x7u; return FMT6_16_16_16_SINT;
        case NM_VTX_FMT_SHORT3_NORM:       writemask_out = 0x7u; return FMT6_16_16_16_SNORM;
        case NM_VTX_FMT_SHORT4:            is_float_out = false; writemask_out = 0xFu; return FMT6_16_16_16_16_SINT;
        case NM_VTX_FMT_SHORT4_NORM:       writemask_out = 0xFu; return FMT6_16_16_16_16_SNORM;
        case NM_VTX_FMT_INT:               is_float_out = false; writemask_out = 0x1u; return FMT6_32_SINT;
        case NM_VTX_FMT_INT2:              is_float_out = false; writemask_out = 0x3u; return FMT6_32_32_SINT;
        case NM_VTX_FMT_INT3:              is_float_out = false; writemask_out = 0x7u; return FMT6_32_32_32_SINT;
        case NM_VTX_FMT_INT4:              is_float_out = false; writemask_out = 0xFu; return FMT6_32_32_32_32_SINT;
        case NM_VTX_FMT_UINT:              is_float_out = false; writemask_out = 0x1u; return FMT6_32_UINT;
        case NM_VTX_FMT_UINT2:             is_float_out = false; writemask_out = 0x3u; return FMT6_32_32_UINT;
        case NM_VTX_FMT_UINT3:             is_float_out = false; writemask_out = 0x7u; return FMT6_32_32_32_UINT;
        case NM_VTX_FMT_UINT4:             is_float_out = false; writemask_out = 0xFu; return FMT6_32_32_32_32_UINT;
        case NM_VTX_FMT_UINT1010102_NORM:  writemask_out = 0xFu; return FMT6_10_10_10_2_UNORM;
        case NM_VTX_FMT_INT1010102_NORM:   writemask_out = 0xFu; return FMT6_10_10_10_2_SNORM;
        default:
            writemask_out = 0u;
            return FMT6_NONE;
    }
}

bool is_sysmem_r8g8_format(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_UNORM_SRGB:
        case NM_FMT_RG8_SNORM:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
            return true;
        default:
            return false;
    }
}

bool is_sysmem_pure_int_format(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_RGB10A2_UINT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
            return true;
        default:
            return false;
    }
}

// A750 hardware generic clear (Mesa freedreno_devices.py:849 has_generic_clear = True,
// tu_clear_blit.cc:4423 use_generic_clear_for_image_clear):
// Uses BLIT_EVENT_CLEAR in CLEAR_MODE_SYSMEM (hardware UBWC fast-clear + concurrent MRT/DS
// resolve group with zero post-clear WFI). Excludes RG8_* (r8g8_faulty_fast_clear_quirk),
// RGB9E5 (which uses A2D R2D_INT32), and partial sub-rect clears whose extents are not
// aligned to UBWC/tile block boundaries (which must use pixel-exact A2D scissor clear).
bool generic_clear_rect_aligned(const NmRenderPassAttachmentDesc &att,
                                uint32_t render_w, uint32_t render_h,
                                uint32_t samples) {
    const uint32_t clear_w =
        (render_w != 0u && render_w < att.width) ? render_w : att.width;
    const uint32_t clear_h =
        (render_h != 0u && render_h < att.height) ? render_h : att.height;
    if (clear_w == att.width && clear_h == att.height) {
        return true;
    }
    if (att.layout == NM_LAYOUT_UBWC_4) {
        NmA740Ubwc4Layout u{};
        const uint32_t eff_samples = samples > 0u ? samples : 1u;
        if (nm_a740_compute_ubwc4_layout(att.width, att.height, att.pixel_format,
                                         eff_samples, 1u, 1u, &u) != NM_EMIT_OK ||
            u.block_width == 0u || u.block_height == 0u) {
            return false;
        }
        return (clear_w % u.block_width) == 0u && (clear_h % u.block_height) == 0u;
    }
    if (att.layout == NM_LAYOUT_TILED_6_3) {
        return (clear_w % 16u) == 0u && (clear_h % 4u) == 0u;
    }
    return true;
}

bool can_use_a750_generic_clear_color(const NmRenderPassAttachmentDesc &att,
                                      uint32_t render_w, uint32_t render_h,
                                      uint32_t samples) {
    if (att.pixel_format == NM_FMT_NONE || att.pixel_format == NM_FMT_RGB9E5_FLOAT) {
        return false;
    }
    if (is_sysmem_r8g8_format(att.pixel_format)) {
        return false;
    }
    if (att.layout == NM_LAYOUT_LINEAR && (att.stride_bytes & 63u) != 0u) {
        return false;
    }
    if (!generic_clear_rect_aligned(att, render_w, render_h, samples)) {
        return false;
    }
    return true;
}

uint32_t pack_marker(enum a6xx_marker mode) {
    return A6XX_CP_SET_MARKER_0_MODE(mode);
}

bool mrt_skip_disabled() {
    static const bool sDisabled = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_MRT_SKIP");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

bool sysmem_fast_chain_disabled() {
    static const bool sDisabled = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_SYSMEM_FAST_CHAIN");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

uint32_t sysmem_color_bpp(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_A8_UNORM:
        case NM_FMT_R8_UNORM:
        case NM_FMT_R8_UNORM_SRGB:
        case NM_FMT_R8_SNORM:
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:           return 1u;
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
        case NM_FMT_BGR5A1_UNORM:      return 2u;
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
        case NM_FMT_RGB9E5_FLOAT:      return 4u;
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_RGBA16_SNORM:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA16_FLOAT:      return 8u;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:      return 16u;
        default:                       return 0u;
    }
}

} // namespace

NmEmitStatus emit_sysmem_render_pass_begin(IbWriter &writer, const NmRenderPassBeginPayload &pl,
                                           const NmRenderPassAttachmentDesc *resolve_color0) {
    NmRenderPassAttachmentDesc resolves[8]{};
    uint32_t mask = 0u;
    if (resolve_color0) {
        resolves[0] = *resolve_color0;
        mask = 1u;
    }
    return emit_sysmem_render_pass_begin_mrt(writer, pl, mask ? resolves : nullptr, mask);
}

template <chip CHIP>
static NmEmitStatus emit_sysmem_render_pass_begin_mrt_for(IbWriter &writer, const NmRenderPassBeginPayload &pl,
                                               const NmRenderPassAttachmentDesc *resolve_colors,
                                               uint32_t resolve_mask,
                                               bool raster_order_feedback,
                                               const NmRenderPassAttachmentDesc *sep_stencil,
                                               bool pass_has_draws) {
    // Phase 3 Layer 1/5/7: Sysmem direct rendering (Multi-MRT 1..8, MSAA 2x/4x + post-pass A2D resolve).
    if (pl.render_mode != NM_RENDER_MODE_SYSMEM || pl.color_count > 8u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    if (pl.render_width == 0 || pl.render_height == 0 ||
        pl.render_width > 0x4000u || pl.render_height > 0x4000u ||
        (pl.sample_count != 0 && pl.sample_count != 1 && pl.sample_count != 2 && pl.sample_count != 4)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    const uint32_t samples = pl.sample_count ? pl.sample_count : 1u;
    bool msaa_disable = true;
    const auto hw_samples = map_samples(samples, msaa_disable);

    NmA740Ubwc4Layout color_ubwc[8]{};
    uint64_t color_pixel_va[8]{};
    uint64_t color_flag_va[8]{};
    NmA740Tiled63Layout color_tiled[8]{};
    bool color_is_ubwc[8]{};
    NmA740Ubwc4Layout ds_ubwc{};
    uint64_t ds_pixel_va = 0ULL;
    uint64_t ds_flag_va_resolved = 0ULL;
    NmA740Tiled63Layout ds_tiled{};
    bool ds_is_ubwc = false;

    // Validate all attachments before emitting any packets (no partial UBWC/misaligned writes!).
    for (uint32_t i = 0; i < pl.color_count; ++i) {
        const auto &att = pl.colors[i];
        if (att.pixel_format == NM_FMT_NONE) {
            continue; // Sparse unused MRT slot
        }
        if (att.layout != NM_LAYOUT_LINEAR &&
            att.layout != NM_LAYOUT_TILED_6_3 &&
            att.layout != NM_LAYOUT_UBWC_4) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        // Contract 7 (#228.1): A740 A2D (CP_BLIT) cannot write dst.samples > 1
        // (Mesa fd6_view.cc:560-566, tu_clear_blit.cc:5310). Reject Sysmem MSAA CLEAR;
        // MSAA CLEAR passes use GMEM (BLIT_EVENT_CLEAR + BLIT_EVENT_STORE / store_cp_blit).
        if (samples > 1u && att.load_action == NM_LOAD_ACTION_CLEAR) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (att.store_action != NM_STORE_ACTION_DONT_CARE &&
            att.store_action != NM_STORE_ACTION_STORE &&
            att.store_action != NM_STORE_ACTION_MULTISAMPLE_RESOLVE &&
            att.store_action != NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        enum a3xx_color_swap sw{};
        enum a6xx_2d_ifmt ifmt{};
        bool srgb = false;
        if (map_color_format(att.pixel_format, sw, ifmt, srgb) == FMT6_NONE) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (att.layout == NM_LAYOUT_UBWC_4) {
            NmEmitStatus ust = nm_a740_resolve_att_ubwc4(
                &att, samples, &color_pixel_va[i], &color_flag_va[i], &color_ubwc[i]);
            if (ust != NM_EMIT_OK) {
                return ust;
            }
            color_is_ubwc[i] = true;
        } else if (att.layout == NM_LAYOUT_TILED_6_3) {
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u /* check_size */,
                att.width, att.height, att.stride_bytes,
                att.pixel_format, samples, 1u, &color_tiled[i]);
            if (tst != NM_EMIT_OK) {
                return tst;
            }
        } else {
            const uint64_t min_row = static_cast<uint64_t>(att.width) *
                                     static_cast<uint64_t>(sysmem_color_bpp(att.pixel_format)) *
                                     static_cast<uint64_t>(samples);
            if (att.va == 0 || (att.va & 0x3Fu) != 0 || att.width == 0 || att.height == 0 ||
                att.stride_bytes == 0 || (att.stride_bytes & 0x3Fu) != 0 ||
                static_cast<uint64_t>(att.stride_bytes) < min_row) {
                return NM_EMIT_ERR_INVALID_ALIGNMENT;
            }
            const uint64_t req_bytes =
                static_cast<uint64_t>(att.height - 1u) * static_cast<uint64_t>(att.stride_bytes) + min_row;
            if (att.size_bytes < req_bytes) {
                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            }
        }
        const bool wants_resolve =
            (att.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        if (wants_resolve) {
            const bool has_res = (resolve_colors != nullptr) && ((resolve_mask & (1u << i)) != 0u);
            if (samples <= 1u || !has_res) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
            }
            const auto &res = resolve_colors[i];
            if ((res.sample_count != 0u && res.sample_count != 1u) ||
                res.pixel_format != att.pixel_format ||
                res.width < pl.render_width ||
                res.height < pl.render_height) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (res.layout == NM_LAYOUT_UBWC_4) {
                NmA740Ubwc4Layout res_ubwc{};
                uint64_t rpva = 0ULL, rfva = 0ULL;
                NmEmitStatus rst = nm_a740_resolve_att_ubwc4(&res, 1u, &rpva, &rfva, &res_ubwc);
                if (rst != NM_EMIT_OK) return rst;
            } else if (res.layout == NM_LAYOUT_TILED_6_3) {
                NmA740Tiled63Layout res_tiled{};
                NmEmitStatus rst = nm_a740_validate_tiled63_surface(
                    res.va, res.size_bytes, 1u,
                    res.width, res.height, res.stride_bytes,
                    res.pixel_format, 1u, 1u, &res_tiled);
                if (rst != NM_EMIT_OK) return rst;
            } else if (res.layout == NM_LAYOUT_LINEAR) {
                const uint64_t res_min_row = static_cast<uint64_t>(res.width) *
                                             static_cast<uint64_t>(sysmem_color_bpp(res.pixel_format));
                if (res.va == 0 || (res.va & 0x3Fu) != 0 ||
                    res.stride_bytes == 0 || (res.stride_bytes & 0x3Fu) != 0 ||
                    static_cast<uint64_t>(res.stride_bytes) < res_min_row) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                const uint64_t res_req_bytes =
                    static_cast<uint64_t>(res.height - 1u) * static_cast<uint64_t>(res.stride_bytes) +
                    res_min_row;
                if (res.size_bytes < res_req_bytes) {
                    return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                }
            } else {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
        }
    }
    bool ds_has_stencil = false;
    bool ds_is_s8_only = false;
    bool ds_has_sep_stencil = false;
    uint32_t ds_s_load = NM_LOAD_ACTION_DONT_CARE;
    uint32_t ds_s_store = NM_STORE_ACTION_DONT_CARE;
    uint64_t ds_stencil_va = 0ULL;
    uint32_t ds_stencil_arr_pitch = 0u;
    uint32_t ds_stencil_w = 0u;
    uint32_t ds_stencil_h = 0u;
    NmA740Tiled63Layout ds_stencil_tiled{};
    if (pl.has_depth_stencil) {
        const auto &ds = pl.depth_stencil;
        if (ds.layout != NM_LAYOUT_LINEAR &&
            ds.layout != NM_LAYOUT_TILED_6_3 &&
            ds.layout != NM_LAYOUT_UBWC_4) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ds.width == 0 || ds.height == 0) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        ds_is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        ds_has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        const bool ds_embedded_stencil = ds_is_s8_only || (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8);
        ds_has_stencil = ds_embedded_stencil || ds_has_sep_stencil;
        if (ds_has_sep_stencil && (!sep_stencil || ds_is_s8_only)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ds_has_stencil) {
            extract_sysmem_stencil_actions(ds, ds_s_load, ds_s_store);
        }
        // Contract 7 (#228.1 & #228.2 + Stage B Run #8):
        // - Linear Depth/Stencil (TILE6_LINEAR) is unsupported by A740 HW (Mesa fd6_layout.c:158,163;
        //   tu_cmd_buffer.cc:798; 1163/1163 TILE6_3 in golden captures).
        // - Sysmem supports TILE6_3/UBWC4 D16/D32F and TILE6_3 STENCIL8 / DEPTH32_FLOAT_STENCIL8.
        // - A2D clear cannot write dst.samples > 1.
        if (ds.layout == NM_LAYOUT_LINEAR ||
            (ds.pixel_format != NM_FMT_DEPTH32_FLOAT &&
             ds.pixel_format != NM_FMT_DEPTH16_UNORM &&
             ds.pixel_format != NM_FMT_STENCIL8 &&
             ds.pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8)) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (ds_is_s8_only && ds.layout == NM_LAYOUT_UBWC_4) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        const bool depth_clears = !ds_is_s8_only && (ds.load_action == NM_LOAD_ACTION_CLEAR);
        const bool stencil_clears = ds_has_stencil && (ds_s_load == NM_LOAD_ACTION_CLEAR);
        if (samples > 1u && (depth_clears || stencil_clears)) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (ds.layout == NM_LAYOUT_UBWC_4) {
            NmEmitStatus ust = nm_a740_resolve_att_ubwc4(
                &ds, samples, &ds_pixel_va, &ds_flag_va_resolved, &ds_ubwc);
            if (ust != NM_EMIT_OK) {
                return ust;
            }
            ds_is_ubwc = true;
            if (!ds_has_sep_stencil && ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                uint64_t st_off = 0ULL;
                NmEmitStatus sst = nm_a740_compute_d32s8_stencil_plane_ubwc(
                    ds.width, ds.height, samples, &st_off, &ds_stencil_tiled);
                if (sst != NM_EMIT_OK) {
                    return sst;
                }
                if (ds.size_bytes < st_off + ds_stencil_tiled.layer_size) {
                    return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                }
                ds_stencil_va = ds.va + st_off;
                ds_stencil_arr_pitch = ds_stencil_tiled.layer_size;
                ds_stencil_w = ds.width;
                ds_stencil_h = ds.height;
            }
        } else {
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                ds.va, ds.size_bytes, 1u /* check_size */,
                ds.width, ds.height, ds.stride_bytes,
                ds.pixel_format, samples, 1u, &ds_tiled);
            if (tst != NM_EMIT_OK) {
                return tst;
            }
            if (!ds_has_sep_stencil) {
                if (ds_is_s8_only) {
                    ds_stencil_va = ds.va;
                    ds_stencil_tiled = ds_tiled;
                    ds_stencil_arr_pitch = ds_tiled.layer_size;
                    ds_stencil_w = ds.width;
                    ds_stencil_h = ds.height;
                } else if (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                    uint64_t st_off = 0ULL;
                    NmEmitStatus sst = nm_a740_compute_d32s8_stencil_plane(
                        ds.width, ds.height, ds.stride_bytes, samples, &st_off, &ds_stencil_tiled);
                    if (sst != NM_EMIT_OK) {
                        return sst;
                    }
                    if (ds.size_bytes < st_off + ds_stencil_tiled.layer_size) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                    ds_stencil_va = ds.va + st_off;
                    ds_stencil_arr_pitch = ds_tiled.layer_size;
                    ds_stencil_w = ds.width;
                    ds_stencil_h = ds.height;
                }
            }
        }
        if (ds_has_sep_stencil) {
            const bool sep_is_d32s8_ubwc =
                (sep_stencil->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 &&
                 sep_stencil->layout == NM_LAYOUT_UBWC_4);
            if ((sep_stencil->layout != NM_LAYOUT_TILED_6_3 && !sep_is_d32s8_ubwc) ||
                sep_stencil->width == 0 || sep_stencil->height == 0 ||
                (sep_stencil->pixel_format != NM_FMT_STENCIL8 &&
                 sep_stencil->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            if (sep_is_d32s8_ubwc) {
                NmA740Ubwc4Layout sep_base_ubwc{};
                NmEmitStatus st_ust = nm_a740_validate_ubwc4_surface(
                    sep_stencil->va, sep_stencil->size_bytes, 1u /* check_size */,
                    sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                    sep_stencil->pixel_format, samples, 1u, 1u, &sep_base_ubwc);
                if (st_ust != NM_EMIT_OK) {
                    return st_ust;
                }
                uint64_t st_off = 0ULL;
                NmEmitStatus sst = nm_a740_compute_d32s8_stencil_plane_ubwc(
                    sep_stencil->width, sep_stencil->height, samples, &st_off, &ds_stencil_tiled);
                if (sst != NM_EMIT_OK) {
                    return sst;
                }
                if (sep_stencil->size_bytes < st_off + ds_stencil_tiled.layer_size) {
                    return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                }
                ds_stencil_va = sep_stencil->va + st_off;
                ds_stencil_arr_pitch = ds_stencil_tiled.layer_size;
            } else {
                NmA740Tiled63Layout sep_base_tiled{};
                NmEmitStatus st_tst = nm_a740_validate_tiled63_surface(
                    sep_stencil->va, sep_stencil->size_bytes, 1u /* check_size */,
                    sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                    sep_stencil->pixel_format, samples, 1u, &sep_base_tiled);
                if (st_tst != NM_EMIT_OK) {
                    return st_tst;
                }
                if (sep_stencil->pixel_format == NM_FMT_STENCIL8) {
                    ds_stencil_va = sep_stencil->va;
                    ds_stencil_tiled = sep_base_tiled;
                    ds_stencil_arr_pitch = sep_base_tiled.layer_size;
                } else {
                    uint64_t st_off = 0ULL;
                    NmEmitStatus sst = nm_a740_compute_d32s8_stencil_plane(
                        sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                        samples, &st_off, &ds_stencil_tiled);
                    if (sst != NM_EMIT_OK) {
                        return sst;
                    }
                    if (sep_stencil->size_bytes < st_off + ds_stencil_tiled.layer_size) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                    ds_stencil_va = sep_stencil->va + st_off;
                    ds_stencil_arr_pitch = sep_base_tiled.layer_size;
                }
            }
            ds_stencil_w = sep_stencil->width;
            ds_stencil_h = sep_stencil->height;
        }
    }

    // 0. Ensure mandatory A740 3D static non-context + context init has been emitted in this IB1 segment
    //    before any A2D clear or RM6_DIRECT_RENDER draw (Stage B Run #4 BR/BV + 3D init fix).
    NmEmitStatus init_st = writer.ensure_a740_3d_static_init();
    if (init_st != NM_EMIT_OK) return init_st;

    // 1. Emit A2D clear for any attachment with NM_LOAD_ACTION_CLEAR that cannot use gen3+
    //    hardware generic clear (BLIT_EVENT_CLEAR + CLEAR_MODE_SYSMEM, Mesa has_generic_clear).
    //    On Adreno 750/830, eligible UBWC/TILED/64B-aligned color & depth/stencil clears execute
    //    inside RM6_DIRECT_RENDER as a single hardware resolve group (Step 2.5 below) with
    //    hardware UBWC fast-clear and zero post-clear WFI before 3D draws.
    static const bool sDisableA750GenericClear = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_A750_GENERIC_CLEAR");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const bool use_a750_generic_clear = writer.has_generic_clear() && !sDisableA750GenericClear;
    bool color_uses_generic_clear[8] = {};
    bool gen_color_clear = false;
    const uint32_t eff_samples = pl.sample_count > 0u ? pl.sample_count : 1u;
    for (uint32_t i = 0; i < pl.color_count; ++i) {
        const auto &att = pl.colors[i];
        if (att.pixel_format != NM_FMT_NONE && att.load_action == NM_LOAD_ACTION_CLEAR &&
            use_a750_generic_clear &&
            can_use_a750_generic_clear_color(att, pl.render_width, pl.render_height, eff_samples)) {
            color_uses_generic_clear[i] = true;
            gen_color_clear = true;
        }
    }
    const bool will_z_clear =
        pl.has_depth_stencil && !ds_is_s8_only && pl.depth_stencil.load_action == NM_LOAD_ACTION_CLEAR;
    const bool will_s_clear =
        pl.has_depth_stencil && ds_has_stencil && ds_s_load == NM_LOAD_ACTION_CLEAR;
    const bool ds_clear_rect_ok =
        !pl.has_depth_stencil ||
        generic_clear_rect_aligned(pl.depth_stencil, pl.render_width, pl.render_height, eff_samples);
    const bool z_uses_generic_clear =
        will_z_clear && use_a750_generic_clear && ds_clear_rect_ok &&
        (pl.depth_stencil.pixel_format == NM_FMT_DEPTH16_UNORM ||
         pl.depth_stencil.pixel_format == NM_FMT_DEPTH32_FLOAT ||
         pl.depth_stencil.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8);
    const bool s_uses_generic_clear = will_s_clear && use_a750_generic_clear && ds_clear_rect_ok;
    const bool gen_ds_clear = z_uses_generic_clear || s_uses_generic_clear;

    static const bool sDisableSysmemClearClip = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_SYSMEM_CLEAR_CLIP");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    bool emitted_clear = false;
    bool emitted_color_clear = false;
    for (uint32_t i = 0; i < pl.color_count; ++i) {
        const auto &att = pl.colors[i];
        if (att.pixel_format == NM_FMT_NONE || att.load_action != NM_LOAD_ACTION_CLEAR ||
            color_uses_generic_clear[i]) {
            continue;
        }
        if (!emitted_clear) {
            NmEmitStatus pre_st = writer.emit_a740_sysmem_pre_color_clear_sync();
            if (pre_st != NM_EMIT_OK) return pre_st;
        }
        emitted_clear = true;
        emitted_color_clear = true;
        enum a3xx_color_swap sw{};
        enum a6xx_2d_ifmt ifmt{};
        bool srgb = false;
        const auto hw_fmt = map_color_format(att.pixel_format, sw, ifmt, srgb);
        const bool rgb9e5_as_u32 = (att.pixel_format == NM_FMT_RGB9E5_FLOAT);
        const auto clear_hw_fmt = rgb9e5_as_u32 ? FMT6_32_UINT : hw_fmt;
        // Solid-color A2D clears always use non-sRGB R2D_UNORM8 (after CPU linear->sRGB transfer)
        // matching all 170 golden A740 Turnip captures.
        const auto clear_ifmt = rgb9e5_as_u32 ? R2D_INT32 : ((ifmt == R2D_UNORM8_SRGB) ? R2D_UNORM8 : ifmt);
        const bool ubwc = color_is_ubwc[i];
        const auto tile = (ubwc || att.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
        // Mesa fd6_pipe2swap (#225.1): tiled/UBWC always uses WZYX so CCU & TPL1 agree.
        const enum a3xx_color_swap eff_sw = (tile != TILE6_LINEAR) ? WZYX : sw;
        const uint64_t pixel_va = ubwc ? color_pixel_va[i] : att.va;
        const uint64_t flag_va = ubwc ? color_flag_va[i] : 0ULL;

        const uint32_t m_blit = pack_marker(RM6_BLIT2DSCALE);
        NmEmitStatus st = writer.emit_pkt7(CP_SET_MARKER, &m_blit, 1);
        if (st != NM_EMIT_OK) return st;

        st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
            .rotate = ROTATE_0, .solid_color = true, .color_format = clear_hw_fmt,
            .mask = 0xFu, .ifmt = clear_ifmt, .raster_mode = TYPE_TILED));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
            CHIP, .rotate = ROTATE_0, .solid_color = true, .color_format = clear_hw_fmt,
            .mask = 0xFu, .ifmt = clear_ifmt, .raster_mode = TYPE_TILED));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(
            CHIP, .type = A6XX_TEX_2D, .start_offset_texels = 0));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
            CHIP,
            .half_precision = !rgb9e5_as_u32 && a2d_is_half_precision(att.pixel_format),
            .ifmt_type = rgb9e5_as_u32 ? OUTPUT_IFMT_2D_UINT : a2d_output_ifmt_type(att.pixel_format),
            .color_format = a2d_sp_fmt(clear_hw_fmt),
            .mask = 0xFu));
        if (st != NM_EMIT_OK) return st;

        uint32_t clear_dw[4] = {0, 0, 0, 0};
        pack_a2d_clear_color(att.pixel_format, att.clear_value, clear_ifmt, srgb, clear_dw);
        const auto clr0 = A6XX_RB_A2D_CLEAR_COLOR_DW0(.dword = clear_dw[0]);
        st = writer.emit_pkt4(clr0.reg, clear_dw, 4);
        if (st != NM_EMIT_OK) return st;

        // A2D clear is strictly 1x (samples > 1 rejected above per Mesa fd6_view.cc:560-566, #228.1).
        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
            .color_format = clear_hw_fmt, .tile_mode = tile, .color_swap = eff_sw,
            .flags = ubwc, .srgb = false);
        const auto dst_pitch = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = att.stride_bytes);
        const uint32_t dst_regs[4] = {
            static_cast<uint32_t>(dst_info.value),
            static_cast<uint32_t>(pixel_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((pixel_va >> 32) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dst_pitch.value),
        };
        st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
        if (st != NM_EMIT_OK) return st;

        const uint32_t dst_flag_regs[3] = {
            ubwc ? static_cast<uint32_t>(flag_va & 0xFFFFFFFFu) : 0u,
            ubwc ? static_cast<uint32_t>((flag_va >> 32) & 0xFFFFFFFFu) : 0u,
            ubwc ? color_ubwc[i].flag_pitch_reg_val : 0u,
        };
        st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flag_regs, 3);
        if (st != NM_EMIT_OK) return st;

        // Metal spec: MTLRenderPassDescriptor.renderTargetWidth/Height bounds the clear area.
        // Clamping to pl.render_width/height prevents 2,600x over-clears when CoreAnimation
        // targets a small sub-rect (e.g. 29x54 / 75x57 / 1157x79) of a pooled 2048x2048 RT!
        const uint32_t clear_w = (!sDisableSysmemClearClip && pl.render_width != 0u && pl.render_width < att.width) ? pl.render_width : att.width;
        const uint32_t clear_h = (!sDisableSysmemClearClip && pl.render_height != 0u && pl.render_height < att.height) ? pl.render_height : att.height;

        const auto tl = GRAS_A2D_DEST_TL(CHIP, .x = 0, .y = 0);
        const auto br = GRAS_A2D_DEST_BR(CHIP, .x = clear_w - 1, .y = clear_h - 1);
        const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
        st = writer.emit_pkt4(tl.reg, rect, 2);
        if (st != NM_EMIT_OK) return st;

        const auto sx0 = GRAS_A2D_SRC_XMIN(CHIP, .gras_a2d_src_xmin = 0);
        const auto sx1 = GRAS_A2D_SRC_XMAX(CHIP, .gras_a2d_src_xmax = static_cast<int32_t>(clear_w - 1));
        const auto sy0 = GRAS_A2D_SRC_YMIN(CHIP, .gras_a2d_src_ymin = 0);
        const auto sy1 = GRAS_A2D_SRC_YMAX(CHIP, .gras_a2d_src_ymax = static_cast<int32_t>(clear_h - 1));
        const uint32_t src_win[4] = {
            static_cast<uint32_t>(sx0.value),
            static_cast<uint32_t>(sx1.value),
            static_cast<uint32_t>(sy0.value),
            static_cast<uint32_t>(sy1.value),
        };
        st = writer.emit_pkt4(sx0.reg, src_win, 4);
        if (st != NM_EMIT_OK) return st;

        const auto sc_tl = GRAS_A2D_SCISSOR_TL(CHIP, .x = 0, .y = 0);
        const auto sc_br = GRAS_A2D_SCISSOR_BR(CHIP, .x = clear_w - 1, .y = clear_h - 1);
        const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
        st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
        if (st != NM_EMIT_OK) return st;

        const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
        st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
        if (st != NM_EMIT_OK) return st;
    }
    bool emitted_ds_clear = false;
    const bool a2d_z_clear = will_z_clear && !z_uses_generic_clear;
    const bool a2d_s_clear = will_s_clear && !s_uses_generic_clear;
    if (a2d_z_clear || a2d_s_clear) {
        NmEmitStatus pre_st = writer.emit_a740_sysmem_pre_ds_clear_sync();
        if (pre_st != NM_EMIT_OK) return pre_st;
    }
    if (a2d_z_clear) {
        const auto &ds = pl.depth_stencil;
        const bool ubwc = ds_is_ubwc;
        // A740 HW depth is always TILE6_3 (TILE6_LINEAR rejected above, #228.2).
        const auto dtile = TILE6_3;
        const uint64_t ds_flag_va = ubwc ? ds_flag_va_resolved : 0ULL;
        const uint64_t pixel_va = ubwc ? ds_pixel_va : ds.va;
        uint32_t d_w = ds.width ? ds.width : pl.render_width;
        uint32_t d_h = ds.height ? ds.height : pl.render_height;
        if (!sDisableSysmemClearClip && pl.render_width != 0u && pl.render_width < d_w) d_w = pl.render_width;
        if (!sDisableSysmemClearClip && pl.render_height != 0u && pl.render_height < d_h) d_h = pl.render_height;
        emitted_clear = true;
        emitted_ds_clear = true;

        const uint32_t m_blit = pack_marker(RM6_BLIT2DSCALE);
        NmEmitStatus st = writer.emit_pkt7(CP_SET_MARKER, &m_blit, 1);
        if (st != NM_EMIT_OK) return st;

        const bool is_d16 = (ds.pixel_format == NM_FMT_DEPTH16_UNORM);
        const enum a6xx_format ds_a2d_fmt = is_d16 ? FMT6_16_UNORM : FMT6_32_FLOAT;
        st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
            .rotate = ROTATE_0, .solid_color = true, .color_format = ds_a2d_fmt,
            .mask = 0xFu, .ifmt = R2D_FLOAT32, .raster_mode = TYPE_TILED));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
            CHIP, .rotate = ROTATE_0, .solid_color = true, .color_format = ds_a2d_fmt,
            .mask = 0xFu, .ifmt = R2D_FLOAT32, .raster_mode = TYPE_TILED));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(
            CHIP, .type = A6XX_TEX_2D, .start_offset_texels = 0));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
            CHIP,
            .half_precision = false,
            .ifmt_type = OUTPUT_IFMT_2D_FLOAT,
            .color_format = ds_a2d_fmt,
            .mask = 0xFu));
        if (st != NM_EMIT_OK) return st;

        const uint32_t z0 = is_d16
            ? f32_quantize_unorm16_bits(std::bit_cast<float>(ds.clear_value[0]))
            : ds.clear_value[0];
        const uint32_t zclear[4] = {z0, 0u, 0u, 0u};
        const auto clr0 = A6XX_RB_A2D_CLEAR_COLOR_DW0(.dword = zclear[0]);
        st = writer.emit_pkt4(clr0.reg, zclear, 4);
        if (st != NM_EMIT_OK) return st;

        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
            .color_format = ds_a2d_fmt, .tile_mode = dtile, .color_swap = WZYX,
            .flags = ubwc, .srgb = false);
        const auto dst_pitch = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = ds.stride_bytes);
        const uint32_t dst_regs[4] = {
            static_cast<uint32_t>(dst_info.value),
            static_cast<uint32_t>(pixel_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((pixel_va >> 32) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dst_pitch.value),
        };
        st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
        if (st != NM_EMIT_OK) return st;

        const uint32_t dst_flag_regs[3] = {
            ubwc ? static_cast<uint32_t>(ds_flag_va & 0xFFFFFFFFu) : 0u,
            ubwc ? static_cast<uint32_t>((ds_flag_va >> 32) & 0xFFFFFFFFu) : 0u,
            ubwc ? ds_ubwc.flag_pitch_reg_val : 0u,
        };
        st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flag_regs, 3);
        if (st != NM_EMIT_OK) return st;

        const auto tl = GRAS_A2D_DEST_TL(CHIP, .x = 0, .y = 0);
        const auto br = GRAS_A2D_DEST_BR(CHIP, .x = d_w - 1, .y = d_h - 1);
        const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
        st = writer.emit_pkt4(tl.reg, rect, 2);
        if (st != NM_EMIT_OK) return st;

        const auto sc_tl = GRAS_A2D_SCISSOR_TL(CHIP, .x = 0, .y = 0);
        const auto sc_br = GRAS_A2D_SCISSOR_BR(CHIP, .x = d_w - 1, .y = d_h - 1);
        const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
        st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
        if (st != NM_EMIT_OK) return st;

        const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
        st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
        if (st != NM_EMIT_OK) return st;
    }
    if (a2d_s_clear) {
        // Mesa tu_clear_blit.cc:186,400,5384: Sysmem S8 clear uses A2D FMT6_8_UINT / R2D_INT8 / TILE6_3.
        uint32_t d_w = ds_stencil_w ? ds_stencil_w : pl.render_width;
        uint32_t d_h = ds_stencil_h ? ds_stencil_h : pl.render_height;
        if (!sDisableSysmemClearClip && pl.render_width != 0u && pl.render_width < d_w) d_w = pl.render_width;
        if (!sDisableSysmemClearClip && pl.render_height != 0u && pl.render_height < d_h) d_h = pl.render_height;
        emitted_clear = true;
        emitted_ds_clear = true;

        const uint32_t m_blit = pack_marker(RM6_BLIT2DSCALE);
        NmEmitStatus st = writer.emit_pkt7(CP_SET_MARKER, &m_blit, 1);
        if (st != NM_EMIT_OK) return st;

        st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
            .rotate = ROTATE_0, .solid_color = true, .color_format = FMT6_8_UINT,
            .mask = 0xFu, .ifmt = R2D_INT8, .raster_mode = TYPE_TILED));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
            CHIP, .rotate = ROTATE_0, .solid_color = true, .color_format = FMT6_8_UINT,
            .mask = 0xFu, .ifmt = R2D_INT8, .raster_mode = TYPE_TILED));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(
            CHIP, .type = A6XX_TEX_2D, .start_offset_texels = 0));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
            CHIP,
            .half_precision = false,
            .ifmt_type = OUTPUT_IFMT_2D_UINT,
            .color_format = FMT6_8_UINT,
            .mask = 0xFu));
        if (st != NM_EMIT_OK) return st;

        const uint32_t sclear[4] = {pl.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
        const auto clr0 = A6XX_RB_A2D_CLEAR_COLOR_DW0(.dword = sclear[0]);
        st = writer.emit_pkt4(clr0.reg, sclear, 4);
        if (st != NM_EMIT_OK) return st;

        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
            .color_format = FMT6_8_UINT, .tile_mode = TILE6_3, .color_swap = WZYX,
            .flags = false, .srgb = false);
        const auto dst_pitch = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = ds_stencil_tiled.pixel_pitch);
        const uint32_t dst_regs[4] = {
            static_cast<uint32_t>(dst_info.value),
            static_cast<uint32_t>(ds_stencil_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((ds_stencil_va >> 32) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dst_pitch.value),
        };
        st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
        if (st != NM_EMIT_OK) return st;

        const uint32_t dst_flag_regs[3] = {0u, 0u, 0u};
        st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flag_regs, 3);
        if (st != NM_EMIT_OK) return st;

        const auto tl = GRAS_A2D_DEST_TL(CHIP, .x = 0, .y = 0);
        const auto br = GRAS_A2D_DEST_BR(CHIP, .x = d_w - 1, .y = d_h - 1);
        const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
        st = writer.emit_pkt4(tl.reg, rect, 2);
        if (st != NM_EMIT_OK) return st;

        const auto sc_tl = GRAS_A2D_SCISSOR_TL(CHIP, .x = 0, .y = 0);
        const auto sc_br = GRAS_A2D_SCISSOR_BR(CHIP, .x = d_w - 1, .y = d_h - 1);
        const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
        st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
        if (st != NM_EMIT_OK) return st;

        const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
        st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
        if (st != NM_EMIT_OK) return st;
    }
    if (emitted_clear) {
        if (!pass_has_draws && writer.has_generic_clear() && !emitted_ds_clear) {
            // Clear-only SYSMEM pass (0 draws): defer A2D->3D CCU flush/invalidate until a
            // subsequent barrier actually consumes this RT, keeping hot Color CCU intact.
            writer.mark_a2d_clear_dirty(emitted_color_clear, emitted_ds_clear);
        } else {
            NmEmitStatus st = writer.emit_a740_sysmem_clear_sync(emitted_color_clear, emitted_ds_clear);
            if (st != NM_EMIT_OK) return st;
        }
    }

    // Fast-chain consecutive 1x single-MRT color-only non-layered SYSMEM passes:
    // skip ~80 dwords of static SYSMEM registers + CP_SET_MARKER(RM6_DIRECT_RENDER) +
    // LRZ_Q_CACHE_INVALIDATE + CP_SKIP_IB2_ENABLE_GLOBAL(0) when already in direct-render state.
    const bool sysmem_fast_chain_state_ok =
        !sysmem_fast_chain_disabled() && !mrt_skip_disabled() &&
        !pl.has_depth_stencil && (samples == 1u) &&
        (pl.reserved <= 1u) &&
        (pl.color_count == 1u) && (pl.colors[0].pixel_format != NM_FMT_NONE);
    const bool use_fast_chain =
        sysmem_fast_chain_state_ok &&
        !emitted_clear && !gen_color_clear && !gen_ds_clear &&
        (writer.sysmem_mrt_dirty_mask() == 1u) &&
        writer.sysmem_fast_chain();
    if (use_fast_chain) {
        // A830 keeps FLUSH_PER_OVERLAP_AND_OVERWRITE, as validated on hardware.
        const enum a6xx_single_prim_mode fc_rof_mode = (writer.is_a750() || writer.is_a8xx())
                                                           ? FLUSH_PER_OVERLAP_AND_OVERWRITE
                                                           : FLUSH_PER_OVERLAP;
        const auto gras_sc_fc = GRAS_SC_CNTL(
            CHIP,
            .single_prim_mode = raster_order_feedback ? fc_rof_mode : NO_FLUSH,
            .raster_mode = TYPE_TILED,
            .raster_direction = LR_TB,
            .sequenced_thread_distribution = DIST_SCREEN_COORD,
            .ccusinglecachelinesize = 2,
        );
        if (static_cast<uint32_t>(gras_sc_fc.value) != writer.sysmem_fast_gras_sc()) {
            NmEmitStatus fst = writer.emit_reg32(gras_sc_fc);
            if (fst != NM_EMIT_OK) return fst;
            writer.set_sysmem_fast_gras_sc(static_cast<uint32_t>(gras_sc_fc.value));
        }
        const auto win_tl_fc = GRAS_SC_WINDOW_SCISSOR_TL(CHIP, .x = 0, .y = 0);
        const auto win_br_fc = GRAS_SC_WINDOW_SCISSOR_BR(
            CHIP, .x = pl.render_width - 1, .y = pl.render_height - 1);
        const auto &att0 = pl.colors[0];
        enum a3xx_color_swap sw0{};
        enum a6xx_2d_ifmt ifmt0{};
        bool srgb0 = false;
        const auto hw_fmt0 = map_color_format(att0.pixel_format, sw0, ifmt0, srgb0);
        const bool ubwc0 = color_is_ubwc[0];
        const auto tile0 = (ubwc0 || att0.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
        const enum a3xx_color_swap eff_sw0 = (tile0 != TILE6_LINEAR) ? WZYX : sw0;
        const uint64_t pixel_va0 = ubwc0 ? color_pixel_va[0] : att0.va;
        const uint64_t flag_va0 = ubwc0 ? color_flag_va[0] : 0ULL;
        const auto info0 = RB_MRT_BUF_INFO(
            CHIP, 0, .color_format = hw_fmt0, .color_tile_mode = tile0,
            .color_swap = eff_sw0, .losslesscompen = ubwc0);
        const auto pitch0 = A6XX_RB_MRT_PITCH(0, .rb_mrt_pitch = att0.stride_bytes);
        const uint32_t arr_pitch0 = ubwc0
            ? color_ubwc[0].pixel_layer_size
            : (att0.layout == NM_LAYOUT_TILED_6_3
                ? (att0.array_pitch_bytes ? att0.array_pitch_bytes : color_tiled[0].layer_size)
                : (att0.array_pitch_bytes ? att0.array_pitch_bytes : (att0.stride_bytes * att0.height)));
        const auto apitch0 = A6XX_RB_MRT_ARRAY_PITCH(0, .rb_mrt_array_pitch = arr_pitch0);
        const auto base0 = pack_A6XX_RB_MRT_BASE(0, {.qword = pixel_va0});
        const auto gmem0 = A6XX_RB_MRT_BASE_GMEM(0, .dword = 0);
        const auto cflag_addr0 = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(0, {.qword = flag_va0});
        const auto cflag_pitch0 = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(
            0, .dword = ubwc0 ? color_ubwc[0].flag_pitch_reg_val : 0u);
        const auto lrz_mrt0_fc = GRAS_LRZ_MRT_BUFFER_INFO_0(CHIP, .color_format = hw_fmt0);
        // The MRT mask can stay constant across single-layer and layered passes.
        const uint32_t arr_sz_fc = (pl.reserved > 1u) ? std::min<uint32_t>(pl.reserved - 1u, 2047u) : 0u;
        const auto cl_arr_fc = GRAS_CL_ARRAY_SIZE(CHIP, .gras_cl_array_size = arr_sz_fc);
        const std::pair<uint32_t, uint32_t> fc_bunch[] = {
            {cl_arr_fc.reg, static_cast<uint32_t>(cl_arr_fc.value)},
            {win_tl_fc.reg, static_cast<uint32_t>(win_tl_fc.value)},
            {win_br_fc.reg, static_cast<uint32_t>(win_br_fc.value)},
            {info0.reg, static_cast<uint32_t>(info0.value)},
            {pitch0.reg, static_cast<uint32_t>(pitch0.value)},
            {apitch0.reg, static_cast<uint32_t>(apitch0.value)},
            {base0.reg, static_cast<uint32_t>(base0.value & 0xFFFFFFFFu)},
            {base0.reg + 1, static_cast<uint32_t>((base0.value >> 32) & 0xFFFFFFFFu)},
            {gmem0.reg, static_cast<uint32_t>(gmem0.value)},
            {cflag_addr0.reg, static_cast<uint32_t>(cflag_addr0.value & 0xFFFFFFFFu)},
            {cflag_addr0.reg + 1, static_cast<uint32_t>((cflag_addr0.value >> 32) & 0xFFFFFFFFu)},
            {cflag_pitch0.reg, static_cast<uint32_t>(cflag_pitch0.value)},
            {lrz_mrt0_fc.reg, static_cast<uint32_t>(lrz_mrt0_fc.value)},
        };
        NmEmitStatus fst = writer.emit_context_reg_bunch(fc_bunch, sizeof(fc_bunch) / sizeof(fc_bunch[0]));
        if (fst != NM_EMIT_OK) return fst;
        return emit_metal_default_dynamic_state(writer, pl.render_width, pl.render_height);
    }
    writer.invalidate_sysmem_fast_chain();

    // 2. Align Sysmem 3D pass begin 1:1 with Mesa Turnip tu6_sysmem_render_begin (tu_cmd_buffer.cc:3295-3326):
    //    On A7XX, RB_CCU_CNTL (0x8e07) is a static non-context reg written once in static 3D init
    //    (ensure_a740_3d_static_init), while RB_CCU_CACHE_CNTL is pipelined and needs no WFI
    //    (Mesa tu_cmd_buffer.cc:714-716). Only emit WFI + RB_CCU_CNTL if not yet written in this segment.
    NmEmitStatus st = NM_EMIT_OK;
    // A8XX: RB_CCU_CNTL is KMD-owned (Turnip only writes it on A7XX).
    if (CHIP == A7XX && !writer.ccu_cntl_emitted()) {
        const auto ccu_cntl = RB_CCU_CNTL(
            CHIP,
            .concurrent_resolve_mode = CONCURRENT_RESOLVE_MODE_2,
            .concurrent_unresolve_mode = CONCURRENT_UNRESOLVE_MODE_FULL,
        );
        // A7XX RB_CCU_CNTL (0x8e07) is a non-context static reg requiring WFI + PKT4, NEVER CRB
        // (Mesa tu_cmd_buffer.cc:2169-2189, golden sub1.txt:500, #214.1).
        if (!writer.last_pkt_was_wfi()) {
            st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_reg32(ccu_cntl);
        if (st != NM_EMIT_OK) return st;
        writer.mark_ccu_cntl_emitted();
    }

    // Canonical A740 Sysmem CCU layout (0x180000 FULL, matching Mesa tu_cmd_buffer.cc:660-678,
    // gmem_a740.cpp:1840, and 360/360 golden Sysmem captures — NEVER GMEM carveout 0x2f4000!);
    // A8XX uses the Adreno 830 sysmem carve-outs (chip_gmem.hpp).
    const auto ccu_cache = nm::pm4::rb_ccu_cache_cntl<CHIP>(false, 0x180000u, CCU_CACHE_SIZE_FULL);
    // All targets in SYSMEM (golden sub1:3077 RB_BUFFER_CNTL = 0x3ff).
    const auto buf_cntl = RB_BUFFER_CNTL(
        CHIP,
        .z_sysmem = true,
        .s_sysmem = true,
        .rt0_sysmem = true,
        .rt1_sysmem = true,
        .rt2_sysmem = true,
        .rt3_sysmem = true,
        .rt4_sysmem = true,
        .rt5_sysmem = true,
        .rt6_sysmem = true,
        .rt7_sysmem = true,
    );
    const auto rb_render = RB_RENDER_CNTL(
        CHIP,
        .fs_disable = false,
        .raster_mode = TYPE_TILED,
        .raster_direction = LR_TB,
    );
    const auto gras_render_init = GRAS_SU_RENDER_CNTL(CHIP, .fs_disable = false);
    const auto sp_render_init = SP_RENDER_CNTL(CHIP, .fs_disable = false);
    // Mesa Turnip tu_pipeline.cc (a7xx has_coherent_ubwc_flag_caches): Adreno 740 uses
    // FLUSH_PER_OVERLAP (0x3) for feedback loops rather than FLUSH_PER_OVERLAP_AND_OVERWRITE (0x1).
    // A830 keeps FLUSH_PER_OVERLAP_AND_OVERWRITE, as validated on hardware.
    const auto fb_prim_mode = (writer.is_a750() || writer.is_a8xx()) ? FLUSH_PER_OVERLAP_AND_OVERWRITE
                                                                     : FLUSH_PER_OVERLAP;
    const auto gras_sc = GRAS_SC_CNTL(
        CHIP,
        .single_prim_mode = raster_order_feedback ? fb_prim_mode : NO_FLUSH,
        .raster_mode = TYPE_TILED,
        .raster_direction = LR_TB,
        .sequenced_thread_distribution = DIST_SCREEN_COORD,
        .ccusinglecachelinesize = 2,
    );
    const auto win_tl = GRAS_SC_WINDOW_SCISSOR_TL(CHIP, .x = 0, .y = 0);
    const auto win_br = GRAS_SC_WINDOW_SCISSOR_BR(
        CHIP, .x = pl.render_width - 1, .y = pl.render_height - 1);
    const auto a2d_tl = GRAS_A2D_SCISSOR_TL(CHIP, .x = 0, .y = 0);
    const auto a2d_br = GRAS_A2D_SCISSOR_BR(
        CHIP, .x = pl.render_width - 1, .y = pl.render_height - 1);

    const auto gras_ras_msaa = GRAS_SC_RAS_MSAA_CNTL(CHIP, .samples = hw_samples);
    const auto gras_dst_msaa = GRAS_SC_DEST_MSAA_CNTL(CHIP, .samples = hw_samples, .msaa_disable = msaa_disable);
    const auto rb_ras_msaa = A6XX_RB_RAS_MSAA_CNTL(.samples = hw_samples);
    const auto rb_dst_msaa = A6XX_RB_DEST_MSAA_CNTL(.samples = hw_samples, .msaa_disable = msaa_disable);
    const auto tpl_ras_msaa = A6XX_TPL1_RAS_MSAA_CNTL(.samples = hw_samples);
    const auto tpl_dst_msaa = A6XX_TPL1_DEST_MSAA_CNTL(.samples = hw_samples, .msaa_disable = msaa_disable);
    const auto gras_spos = GRAS_SC_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = false);
    const auto rb_spos = A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = false);
    const auto tpl_spos = NM_A7XX_ONLY(CHIP, TPL1_MSAA_SAMPLE_POS_CNTL, .location_enable = false);
    const auto rb_sfreq = A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false);
    const auto gras_sfreq = A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false);

    const auto rb_mrt_cntl = A6XX_RB_PS_MRT_CNTL(.mrt = pl.color_count);
    auto rt_active = [&](uint32_t idx) -> uint32_t {
        return (idx < pl.color_count && pl.colors[idx].pixel_format != NM_FMT_NONE) ? 0xFu : 0u;
    };
    const auto rb_out_mask = A6XX_RB_PS_OUTPUT_MASK(
        .rt0 = rt_active(0),
        .rt1 = rt_active(1),
        .rt2 = rt_active(2),
        .rt3 = rt_active(3),
        .rt4 = rt_active(4),
        .rt5 = rt_active(5),
        .rt6 = rt_active(6),
        .rt7 = rt_active(7),
    );
    const auto init_z_mode = ds_is_s8_only ? A6XX_LATE_Z : A6XX_EARLY_Z;
    const auto rb_z_plane = A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = init_z_mode);
    const auto gras_z_plane = GRAS_SU_DEPTH_PLANE_CNTL(CHIP, .z_mode = init_z_mode);
    // Explicitly reset bin/window/resolve/clear-mode state to SYSMEM so a Sysmem pass
    // following a Layer 2 GMEM pass never inherits stale tile BINW/BINH or window offsets.
    const auto clear_tgt = RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_SYSMEM);
    const auto gras_bin_sys = GRAS_SC_BIN_CNTL(
        CHIP, .binw = 0, .binh = 0, .render_mode = RENDERING_PASS,
        .buffers_location = BUFFERS_IN_SYSMEM,
        .lrz_feedback_zmode_mask = LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z);
    const auto rb_cntl_sys = RB_CNTL(
        CHIP, .binw = 0, .binh = 0, .render_mode = RENDERING_PASS,
        .buffers_location = BUFFERS_IN_SYSMEM,
        .lrz_feedback_zmode_mask = LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z);
    const auto res_cntl3_sys = RB_RESOLVE_CNTL_3(CHIP, .binw = 0, .binh = 0);
    const auto rb_wo_sys = A6XX_RB_WINDOW_OFFSET(.x = 0, .y = 0);
    const auto rbr_wo_sys = A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = 0, .y = 0);
    const auto sp_wo_sys = SP_WINDOW_OFFSET(CHIP, .x = 0, .y = 0);
    const auto tpl_wo_sys = A6XX_TPL1_WINDOW_OFFSET(.x = 0, .y = 0);
    const auto tpla_wo_sys = TPL1_A2D_WINDOW_OFFSET(CHIP, .x = 0, .y = 0);
    const auto vfd_rm_sys = A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS);
    const auto rb_dither_sys = A6XX_RB_DITHER_CNTL(.dword = 0u);
    const auto sp_dither_sys = SP_DITHER_CNTL(CHIP, .dword = 0u);
    const uint32_t arr_sz = (pl.reserved > 1u) ? std::min<uint32_t>(pl.reserved - 1u, 2047u) : 0u;
    const auto cl_arr_sys = GRAS_CL_ARRAY_SIZE(CHIP, .gras_cl_array_size = arr_sz);

    // Emit window scissor, A2D scissor, window offsets, bin size, buffer/clear/CCU regs via PKT4
    // BEFORE RM6_DIRECT_RENDER (exact Mesa Turnip tu6_sysmem_render_begin sequence).
    const uint32_t win_sc[2] = {static_cast<uint32_t>(win_tl.value), static_cast<uint32_t>(win_br.value)};
    st = writer.emit_pkt4(win_tl.reg, win_sc, 2);
    if (st != NM_EMIT_OK) return st;
    const uint32_t a2d_sc[2] = {static_cast<uint32_t>(a2d_tl.value), static_cast<uint32_t>(a2d_br.value)};
    st = writer.emit_pkt4(a2d_tl.reg, a2d_sc, 2);
    if (st != NM_EMIT_OK) return st;

    const std::pair<uint32_t, uint32_t> wo_bunch[5] = {
        {rb_wo_sys.reg, static_cast<uint32_t>(rb_wo_sys.value)},
        {rbr_wo_sys.reg, static_cast<uint32_t>(rbr_wo_sys.value)},
        {sp_wo_sys.reg, static_cast<uint32_t>(sp_wo_sys.value)},
        {tpl_wo_sys.reg, static_cast<uint32_t>(tpl_wo_sys.value)},
        {tpla_wo_sys.reg, static_cast<uint32_t>(tpla_wo_sys.value)},
    };
    st = writer.emit_context_reg_bunch(wo_bunch, 5);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(gras_bin_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(rb_cntl_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_bin_size_extras<CHIP>(0, 0);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(res_cntl3_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(vfd_rm_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(buf_cntl);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(clear_tgt);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(ccu_cache);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_a750_vpc_attr_buf(false);
    if (st != NM_EMIT_OK) return st;

    const uint32_t m_direct = pack_marker(RM6_DIRECT_RENDER);
    st = writer.emit_pkt7(CP_SET_MARKER, &m_direct, 1);
    if (st != NM_EMIT_OK) return st;

    const uint32_t skip_ib2_off = 0u;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &skip_ib2_off, 1);
    if (st != NM_EMIT_OK) return st;
    const uint32_t vis_override_on = 1u;
    st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_override_on, 1);
    if (st != NM_EMIT_OK) return st;
    const uint32_t mode0 = 0u;
    st = writer.emit_pkt7(CP_SET_MODE, &mode0, 1);
    if (st != NM_EMIT_OK) return st;
    const auto ev_lrz_q = CP_EVENT_WRITE7_0(
        .event = LRZ_Q_CACHE_INVALIDATE, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
    const uint32_t w_lrz_q = static_cast<uint32_t>(ev_lrz_q.value);
    st = writer.emit_pkt7(CP_EVENT_WRITE7, &w_lrz_q, 1);
    if (st != NM_EMIT_OK) return st;

    // 2.5 Adreno 750 Hardware Generic Clear (Mesa tu_cmd_buffer.cc:7162 tu7_emit_subpass_clear,
    //     tu_clear_blit.cc:2400-2530, 5437-5491):
    //     Executes inside RM6_DIRECT_RENDER with RB_CLEAR_TARGET(CLEAR_MODE_SYSMEM) already set.
    //     All cleared MRTs + D/S share ONE CCU_END_RESOLVE_GROUP with hardware UBWC fast-clear
    //     and ZERO post-clear CCU flush / WFI before 3D draws!
    if (gen_color_clear || gen_ds_clear) {
        st = writer.emit_a750_pre_generic_clear_sync(gen_color_clear, gen_ds_clear);
        if (st != NM_EMIT_OK) return st;

        st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(.samples = hw_samples));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(A6XX_RB_RESOLVE_CNTL_0(.yuv_plane_id = 0));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(.dword = 0u));
        if (st != NM_EMIT_OK) return st;

        uint32_t color_buf_id = 0u;
        for (uint32_t i = 0; i < pl.color_count; ++i) {
            if (!color_uses_generic_clear[i]) continue;
            const auto &att = pl.colors[i];
            enum a3xx_color_swap sw{};
            enum a6xx_2d_ifmt ifmt{};
            bool srgb = false;
            const auto hw_fmt = map_color_format(att.pixel_format, sw, ifmt, srgb);
            const bool ubwc = color_is_ubwc[i];
            const auto tile = (ubwc || att.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
            const enum a3xx_color_swap eff_sw = (tile != TILE6_LINEAR) ? WZYX : sw;
            const uint64_t pixel_va = ubwc ? color_pixel_va[i] : att.va;
            const uint64_t flag_va = ubwc ? color_flag_va[i] : 0ULL;
            const uint32_t clear_w =
                (pl.render_width != 0u && pl.render_width < att.width) ? pl.render_width : att.width;
            const uint32_t clear_h =
                (pl.render_height != 0u && pl.render_height < att.height) ? pl.render_height : att.height;

            const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = 0, .y = 0);
            const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = clear_w - 1u, .y = clear_h - 1u);
            const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
            st = writer.emit_pkt4(rc1.reg, rc12, 2);
            if (st != NM_EMIT_OK) return st;

            uint32_t clear_dw[4] = {0u, 0u, 0u, 0u};
            nm_a740_pack_resolve_clear_color(att.pixel_format, att.clear_value, clear_dw);
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, clear_dw, 4);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
                .type = BLIT_EVENT_CLEAR,
                .sample_0 = is_sysmem_pure_int_format(att.pixel_format),
                .depth = false,
                .clear_mask = 0xFu,
                .buffer_id = (color_buf_id++) & 0x7u,
            ));
            if (st != NM_EMIT_OK) return st;

            const auto sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(
                .tile_mode = tile,
                .flags = ubwc,
                .samples = hw_samples,
                .color_swap = eff_sw,
                .color_format = hw_fmt,
            );
            const auto sys_base = pack_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE({.qword = pixel_va});
            const auto sys_pitch = A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(
                .rb_resolve_system_buffer_pitch = att.stride_bytes);
            const uint32_t sys_words[4] = {
                static_cast<uint32_t>(sys_info.value),
                static_cast<uint32_t>(sys_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((sys_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(sys_pitch.value),
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, sys_words, 4);
            if (st != NM_EMIT_OK) return st;

            const uint32_t flag_words[3] = {
                ubwc ? static_cast<uint32_t>(flag_va & 0xFFFFFFFFu) : 0u,
                ubwc ? static_cast<uint32_t>((flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
                ubwc ? color_ubwc[i].flag_pitch_reg_val : 0u,
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, flag_words, 3);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_a750_generic_clear_event(false /* CCU_RESOLVE */);
            if (st != NM_EMIT_OK) return st;
        }
        if (z_uses_generic_clear) {
            const auto &ds = pl.depth_stencil;
            const bool ubwc = ds_is_ubwc;
            const uint64_t ds_flag_va = ubwc ? ds_flag_va_resolved : 0ULL;
            const uint64_t pixel_va = ubwc ? ds_pixel_va : ds.va;
            uint32_t d_w = ds.width ? ds.width : pl.render_width;
            uint32_t d_h = ds.height ? ds.height : pl.render_height;
            if (pl.render_width != 0u && pl.render_width < d_w) d_w = pl.render_width;
            if (pl.render_height != 0u && pl.render_height < d_h) d_h = pl.render_height;

            const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = 0, .y = 0);
            const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = d_w - 1u, .y = d_h - 1u);
            const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
            st = writer.emit_pkt4(rc1.reg, rc12, 2);
            if (st != NM_EMIT_OK) return st;

            uint32_t dvals[4] = {0u, 0u, 0u, 0u};
            nm_a740_pack_resolve_clear_color(ds.pixel_format, ds.clear_value, dvals);
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, dvals, 4);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
                .type = BLIT_EVENT_CLEAR,
                .sample_0 = true,
                .depth = true,
                .clear_mask = 0xFu,
                .buffer_id = 0x8u,
            ));
            if (st != NM_EMIT_OK) return st;

            const bool is_d16 = (ds.pixel_format == NM_FMT_DEPTH16_UNORM);
            const auto sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(
                .tile_mode = TILE6_3,
                .flags = ubwc,
                .samples = hw_samples,
                .color_swap = WZYX,
                .color_format = is_d16 ? FMT6_16_UNORM : FMT6_32_FLOAT,
            );
            const auto sys_base = pack_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE({.qword = pixel_va});
            const auto sys_pitch = A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(
                .rb_resolve_system_buffer_pitch = ds.stride_bytes);
            const uint32_t sys_words[4] = {
                static_cast<uint32_t>(sys_info.value),
                static_cast<uint32_t>(sys_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((sys_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(sys_pitch.value),
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, sys_words, 4);
            if (st != NM_EMIT_OK) return st;

            const uint32_t flag_words[3] = {
                ubwc ? static_cast<uint32_t>(ds_flag_va & 0xFFFFFFFFu) : 0u,
                ubwc ? static_cast<uint32_t>((ds_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
                ubwc ? ds_ubwc.flag_pitch_reg_val : 0u,
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, flag_words, 3);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_a750_generic_clear_event(false /* CCU_RESOLVE */);
            if (st != NM_EMIT_OK) return st;
        }
        if (s_uses_generic_clear) {
            uint32_t d_w = ds_stencil_w ? ds_stencil_w : pl.render_width;
            uint32_t d_h = ds_stencil_h ? ds_stencil_h : pl.render_height;
            if (pl.render_width != 0u && pl.render_width < d_w) d_w = pl.render_width;
            if (pl.render_height != 0u && pl.render_height < d_h) d_h = pl.render_height;

            const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = 0, .y = 0);
            const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = d_w - 1u, .y = d_h - 1u);
            const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
            st = writer.emit_pkt4(rc1.reg, rc12, 2);
            if (st != NM_EMIT_OK) return st;

            const uint32_t sclear[4] = {pl.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, sclear, 4);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
                .type = BLIT_EVENT_CLEAR,
                .sample_0 = true,
                .depth = true,
                .clear_mask = 0xFu,
                .buffer_id = 0x9u,
            ));
            if (st != NM_EMIT_OK) return st;

            const auto sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(
                .tile_mode = TILE6_3,
                .flags = false,
                .samples = hw_samples,
                .color_swap = WZYX,
                .color_format = FMT6_8_UINT,
            );
            const auto sys_base = pack_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE({.qword = ds_stencil_va});
            const auto sys_pitch = A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(
                .rb_resolve_system_buffer_pitch = ds_stencil_tiled.pixel_pitch);
            const uint32_t sys_words[4] = {
                static_cast<uint32_t>(sys_info.value),
                static_cast<uint32_t>(sys_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((sys_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(sys_pitch.value),
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, sys_words, 4);
            if (st != NM_EMIT_OK) return st;

            const uint32_t flag_words[3] = {0u, 0u, 0u};
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, flag_words, 3);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_a750_generic_clear_event(false /* CCU_RESOLVE */);
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_a750_generic_clear_event(true /* CCU_END_RESOLVE_GROUP */);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_a750_post_generic_clear_sync();
        if (st != NM_EMIT_OK) return st;
    }

    // Emit PKT4-only renderpass control registers via PKT4 (matching golden Turnip 100%).
    const struct fd_reg_pair rp_pkt4[] = {
        rb_render,
        gras_render_init,
        sp_render_init,
        gras_sc,
        rb_sfreq,
        gras_sfreq,
        rb_mrt_cntl,
        rb_out_mask,
        rb_z_plane,
        gras_z_plane,
    };
    for (const auto &r : rp_pkt4) {
        st = writer.emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }

    // Program Depth/Stencil buffer via PKT4 (golden Turnip 280/280 PKT4, 0 CRB).
    if (pl.has_depth_stencil) {
        const auto &ds = pl.depth_stencil;
        // Exact Mesa Turnip (tu_util.h:378, tu_cmd_buffer.cc:780-813): standalone STENCIL8 uses
        // DEPTH6_32 + TILE6_3 on RB/GRAS depth registers paired with separate TILE6_3 stencil plane.
        const auto dfmt = ds_is_s8_only ? DEPTH6_32 : map_depth_format(ds.pixel_format);
        const bool ubwc = !ds_is_s8_only && ds_is_ubwc;
        // A740 HW depth is always TILE6_3 (Mesa tu_cmd_buffer.cc:798, #228.2).
        const auto dtile = TILE6_3;
        const uint64_t ds_flag_va = ubwc ? ds_flag_va_resolved : 0ULL;
        const uint64_t pixel_va = ds_is_s8_only
            ? ds_stencil_va
            : (ubwc ? ds_pixel_va : ds.va);
        const uint32_t dpitch_val = ds_is_s8_only ? ds_stencil_tiled.pixel_pitch : ds.stride_bytes;
        const uint32_t darr = ds_is_s8_only
            ? ds_stencil_tiled.layer_size
            : (ubwc ? ds_ubwc.pixel_layer_size : ds_tiled.layer_size);
        const auto dinfo = RB_DEPTH_BUFFER_INFO(
            CHIP, .depth_format = dfmt, .tilemode = dtile, .losslesscompen = ubwc);
        const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = dfmt);
        const auto dpitch = A6XX_RB_DEPTH_BUFFER_PITCH(.rb_depth_buffer_pitch = dpitch_val);
        const auto dapitch = A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(.rb_depth_buffer_array_pitch = darr);
        const auto dbase = pack_A6XX_RB_DEPTH_BUFFER_BASE({.qword = pixel_va});
        const auto dflag_base = pack_A6XX_RB_DEPTH_FLAG_BUFFER_BASE({.qword = ds_flag_va});
        const auto dflag_pitch = A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
            .dword = ubwc ? ds_ubwc.flag_pitch_reg_val : 0u);
        st = writer.emit_reg32(gras_dinfo);
        if (st != NM_EMIT_OK) return st;
        const uint32_t d_regs[5] = {
            static_cast<uint32_t>(dinfo.value),
            static_cast<uint32_t>(dpitch.value),
            static_cast<uint32_t>(dapitch.value),
            static_cast<uint32_t>(dbase.value & 0xFFFFFFFFu),
            static_cast<uint32_t>((dbase.value >> 32) & 0xFFFFFFFFu),
        };
        st = writer.emit_pkt4(dinfo.reg, d_regs, 5);
        if (st != NM_EMIT_OK) return st;
        const uint32_t df_regs[3] = {
            static_cast<uint32_t>(dflag_base.value & 0xFFFFFFFFu),
            static_cast<uint32_t>((dflag_base.value >> 32) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dflag_pitch.value),
        };
        st = writer.emit_pkt4(dflag_base.reg, df_regs, 3);
        if (st != NM_EMIT_OK) return st;
    } else {
        const auto dinfo = RB_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE, .tilemode = TILE6_LINEAR);
        const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE);
        const auto dflag_base = pack_A6XX_RB_DEPTH_FLAG_BUFFER_BASE({.qword = 0u});
        st = writer.emit_reg32(dinfo);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(gras_dinfo);
        if (st != NM_EMIT_OK) return st;
        const uint32_t df_zero[3] = {0u, 0u, 0u};
        st = writer.emit_pkt4(dflag_base.reg, df_zero, 3);
        if (st != NM_EMIT_OK) return st;
    }
    if (pl.has_depth_stencil && ds_has_stencil) {
        // Mesa tu_cmd_buffer.cc:832-841: separate TILE6_3 stencil plane in SYSMEM.
        // ubwc_a740.cpp:404-418 interleaves multi-slice D32S8 as [D0 S0][D1 S1], so D32S8 slice-to-slice
        // stencil stride equals `ds_tiled.layer_size`, while standalone S8 uses `ds_stencil_tiled.layer_size`.
        const uint32_t st_arr = ds_stencil_arr_pitch;
        const auto st_info = RB_STENCIL_BUFFER_INFO(
            CHIP, .separate_stencil = true, .tilemode = TILE6_3);
        const auto st_pitch = A6XX_RB_STENCIL_BUFFER_PITCH(
            .rb_stencil_buffer_pitch = ds_stencil_tiled.pixel_pitch);
        const auto st_apitch = A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(
            .rb_stencil_buffer_array_pitch = st_arr);
        const auto st_base = pack_A6XX_RB_STENCIL_BUFFER_BASE({.qword = ds_stencil_va});
        const uint32_t st_regs[6] = {
            static_cast<uint32_t>(st_info.value),
            static_cast<uint32_t>(st_pitch.value),
            static_cast<uint32_t>(st_apitch.value),
            static_cast<uint32_t>(st_base.value & 0xFFFFFFFFu),
            static_cast<uint32_t>((st_base.value >> 32u) & 0xFFFFFFFFu),
            0u, // RB_STENCIL_GMEM_BASE = 0 in SYSMEM
        };
        st = writer.emit_pkt4(st_info.reg, st_regs, 6);
        if (st != NM_EMIT_OK) return st;
    } else {
        st = writer.emit_reg32(RB_STENCIL_BUFFER_INFO(CHIP, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
    }

    // Emit strictly CRB-proven renderpass MSAA/dither/MRT-buffer regs via CP_CONTEXT_REG_BUNCH (stack buffer, zero heap alloc).
    std::pair<uint32_t, uint32_t> bunch[100];
    size_t bunch_n = 0;
    auto push_bunch = [&](uint32_t reg, uint32_t val) { bunch[bunch_n++] = {reg, val}; };
    push_bunch(gras_ras_msaa.reg, static_cast<uint32_t>(gras_ras_msaa.value));
    push_bunch(gras_dst_msaa.reg, static_cast<uint32_t>(gras_dst_msaa.value));
    push_bunch(rb_ras_msaa.reg, static_cast<uint32_t>(rb_ras_msaa.value));
    push_bunch(rb_dst_msaa.reg, static_cast<uint32_t>(rb_dst_msaa.value));
    push_bunch(tpl_ras_msaa.reg, static_cast<uint32_t>(tpl_ras_msaa.value));
    push_bunch(tpl_dst_msaa.reg, static_cast<uint32_t>(tpl_dst_msaa.value));
    push_bunch(gras_spos.reg, static_cast<uint32_t>(gras_spos.value));
    push_bunch(rb_spos.reg, static_cast<uint32_t>(rb_spos.value));
    if constexpr (CHIP <= A7XX) {  // TPL1_MSAA_SAMPLE_POS_CNTL is gone on A8XX (Turnip skips it)
        push_bunch(tpl_spos.reg, static_cast<uint32_t>(tpl_spos.value));
    }
    push_bunch(rb_dither_sys.reg, static_cast<uint32_t>(rb_dither_sys.value));
    push_bunch(sp_dither_sys.reg, static_cast<uint32_t>(sp_dither_sys.value));
    push_bunch(cl_arr_sys.reg, static_cast<uint32_t>(cl_arr_sys.value));

    // Program active RB_MRT[0..7] Sysmem buffers and zero inactive/sparse MRTs that may be dirty (#225.2).
    const bool disable_mrt_skip = mrt_skip_disabled();
    const uint8_t prev_mrt_dirty_mask = writer.sysmem_mrt_dirty_mask();
    uint8_t active_mrt_mask = 0u;
    enum a6xx_format mrt0_hw_fmt = FMT6_NONE;
    for (uint32_t i = 0; i < 8u; ++i) {
        const bool active = (i < pl.color_count && pl.colors[i].pixel_format != NM_FMT_NONE);
        if (active) {
            active_mrt_mask |= static_cast<uint8_t>(1u << i);
            const auto &att = pl.colors[i];
            enum a3xx_color_swap sw{};
            enum a6xx_2d_ifmt ifmt{};
            bool srgb = false;
            const auto hw_fmt = map_color_format(att.pixel_format, sw, ifmt, srgb);
            if (i == 0) mrt0_hw_fmt = hw_fmt;
            const bool ubwc = color_is_ubwc[i];
            const auto tile = (ubwc || att.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
            // Mesa fd6_pipe2swap (#225.1): tiled/UBWC always uses WZYX so CCU & TPL1 agree.
            const enum a3xx_color_swap eff_sw = (tile != TILE6_LINEAR) ? WZYX : sw;
            const uint64_t pixel_va = ubwc ? color_pixel_va[i] : att.va;
            const uint64_t flag_va = ubwc ? color_flag_va[i] : 0ULL;
            const auto info = RB_MRT_BUF_INFO(
                CHIP, i, .color_format = hw_fmt, .color_tile_mode = tile,
                .color_swap = eff_sw, .losslesscompen = ubwc);
            const auto pitch = A6XX_RB_MRT_PITCH(i, .rb_mrt_pitch = att.stride_bytes);
            const uint32_t arr_pitch = ubwc
                ? color_ubwc[i].pixel_layer_size
                : (att.layout == NM_LAYOUT_TILED_6_3
                    ? (att.array_pitch_bytes ? att.array_pitch_bytes : color_tiled[i].layer_size)
                    : (att.array_pitch_bytes ? att.array_pitch_bytes : (att.stride_bytes * att.height)));
            const auto apitch = A6XX_RB_MRT_ARRAY_PITCH(i, .rb_mrt_array_pitch = arr_pitch);
            const auto base = pack_A6XX_RB_MRT_BASE(i, {.qword = pixel_va});
            const auto gmem = A6XX_RB_MRT_BASE_GMEM(i, .dword = 0);
            const auto cflag_addr = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, {.qword = flag_va});
            const auto cflag_pitch = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(
                i, .dword = ubwc ? color_ubwc[i].flag_pitch_reg_val : 0u);

            push_bunch(info.reg, static_cast<uint32_t>(info.value));
            push_bunch(pitch.reg, static_cast<uint32_t>(pitch.value));
            push_bunch(apitch.reg, static_cast<uint32_t>(apitch.value));
            push_bunch(base.reg, static_cast<uint32_t>(base.value & 0xFFFFFFFFu));
            push_bunch(base.reg + 1, static_cast<uint32_t>((base.value >> 32) & 0xFFFFFFFFu));
            push_bunch(gmem.reg, static_cast<uint32_t>(gmem.value));
            push_bunch(cflag_addr.reg, static_cast<uint32_t>(cflag_addr.value & 0xFFFFFFFFu));
            push_bunch(cflag_addr.reg + 1, static_cast<uint32_t>((cflag_addr.value >> 32) & 0xFFFFFFFFu));
            push_bunch(cflag_pitch.reg, static_cast<uint32_t>(cflag_pitch.value));
        } else if (disable_mrt_skip || (prev_mrt_dirty_mask & (1u << i)) != 0u) {
            const auto info = RB_MRT_BUF_INFO(CHIP, i, .dword = 0u);
            const auto pitch = A6XX_RB_MRT_PITCH(i, .dword = 0u);
            const auto apitch = A6XX_RB_MRT_ARRAY_PITCH(i, .dword = 0u);
            const auto base = pack_A6XX_RB_MRT_BASE(i, {.qword = 0u});
            const auto gmem = A6XX_RB_MRT_BASE_GMEM(i, .dword = 0u);
            const auto cflag_addr = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, {.qword = 0u});
            const auto cflag_pitch = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(i, .dword = 0u);
            push_bunch(info.reg, static_cast<uint32_t>(info.value));
            push_bunch(pitch.reg, 0u);
            push_bunch(apitch.reg, 0u);
            push_bunch(base.reg, 0u);
            push_bunch(base.reg + 1, 0u);
            push_bunch(gmem.reg, static_cast<uint32_t>(gmem.value));
            push_bunch(cflag_addr.reg, 0u);
            push_bunch(cflag_addr.reg + 1, 0u);
            push_bunch(cflag_pitch.reg, 0u);
        }
    }
    const auto lrz_mrt0 = GRAS_LRZ_MRT_BUFFER_INFO_0(CHIP, .color_format = mrt0_hw_fmt);
    push_bunch(lrz_mrt0.reg, static_cast<uint32_t>(lrz_mrt0.value));

    st = writer.emit_context_reg_bunch(bunch, bunch_n);
    if (st != NM_EMIT_OK) return st;

    if (!disable_mrt_skip) {
        writer.set_sysmem_mrt_dirty_mask(active_mrt_mask);
    }
    if (sysmem_fast_chain_state_ok && (writer.sysmem_mrt_dirty_mask() == 1u)) {
        writer.set_sysmem_fast_chain(true, static_cast<uint32_t>(gras_sc.value));
    }

    if (pl.color_count > 1u || pl.reserved > 1u) {
        writer.mark_ccu_color_multi_mrt_or_layered();
    }

    // Reset full Metal default dynamic render-encoder state at every Sysmem pass begin
    // so zero depth/stencil/blend-color/depth-bias/cull/winding/clip/viewport/prefetch/restart
    // state can ever leak from a preceding pass in the same command buffer.
    return emit_metal_default_dynamic_state(writer, pl.render_width, pl.render_height);
}

NmEmitStatus emit_sysmem_render_pass_begin_mrt(IbWriter &writer, const NmRenderPassBeginPayload &pl,
                                               const NmRenderPassAttachmentDesc *resolve_colors,
                                               uint32_t resolve_mask,
                                               bool raster_order_feedback,
                                               const NmRenderPassAttachmentDesc *sep_stencil,
                                               bool pass_has_draws) {
    return NM_CHIP_DISPATCH(writer, emit_sysmem_render_pass_begin_mrt_for, writer, pl, resolve_colors, resolve_mask, raster_order_feedback, sep_stencil, pass_has_draws);
}

NmEmitStatus emit_sysmem_render_pass_end(IbWriter &writer) {
    // Mesa Turnip tu6_sysmem_render_end (tu_cmd_buffer.cc:3341-3385):
    // Do NOT unconditionally flush/wipe CCU + L2 UCHE at the end of every SYSMEM render pass!
    // Inter-pass hazard barriers (NM_CMD_BARRIER), MSAA resolve, GMEM preamble, OQ epilogue,
    // and close_current_segment() already emit the exact minimal cache sync required.
    // NEVER emit RM6_BIN_END_OF_DRAWS on Sysmem (HW-binning GMEM only)!
    static const bool sDisableFastSysmemEnd = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_FAST_SYSMEM_END");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    NmEmitStatus st = NM_EMIT_OK;
    if (sDisableFastSysmemEnd) {
        BarrierOriginScope origin(writer, NmBarrierOrigin::SysmemPass);
        st = writer.emit_a740_barrier(true, true, true);
        if (st != NM_EMIT_OK) return st;
    }

    if (sDisableFastSysmemEnd || !writer.sysmem_fast_chain() || sysmem_fast_chain_disabled()) {
        const uint32_t skip_ib2_off = 0u;
        st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &skip_ib2_off, 1);
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t dis_ds[3] = {
        static_cast<uint32_t>(CP_SET_DRAW_STATE__0(0, .count = 0, .disable_all_groups = true, .group_id = 0).value),
        0u,
        0u,
    };
    return writer.emit_pkt7(CP_SET_DRAW_STATE, dis_ds, 3);
}

// Phase 3 Layer 5: Sysmem A2D hardware MSAA 2x/4x -> 1x resolve (Mesa tu_clear_blit.cc:4110
// `resolve_sysmem` -> `r2d_ops` + `fd6_view.cc:433-448` SAMPLES_AVERAGE). Supports ALL color
// formats including EDR RGBA16_FLOAT and Linear or UBWC 4.0 resolve targets.
template <chip CHIP>
static NmEmitStatus emit_sysmem_msaa_resolve_for(IbWriter &writer,
                                      const NmRenderPassAttachmentDesc &src_msaa,
                                      const NmRenderPassAttachmentDesc &dst_1x,
                                      uint32_t render_w, uint32_t render_h,
                                      uint32_t sample_count) {
    if ((sample_count != 2u && sample_count != 4u) ||
        render_w == 0 || render_h == 0 ||
        src_msaa.width < render_w || src_msaa.height < render_h ||
        dst_1x.width < render_w || dst_1x.height < render_h ||
        src_msaa.pixel_format != dst_1x.pixel_format) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    enum a3xx_color_swap sw{};
    enum a6xx_2d_ifmt ifmt{};
    bool srgb = false;
    const auto hw_fmt = map_color_format(src_msaa.pixel_format, sw, ifmt, srgb);
    if (hw_fmt == FMT6_NONE) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    const bool src_ubwc = (src_msaa.layout == NM_LAYOUT_UBWC_4);
    const bool dst_ubwc = (dst_1x.layout == NM_LAYOUT_UBWC_4);
    NmA740Ubwc4Layout src_ubwc_layout{};
    NmA740Ubwc4Layout dst_ubwc_layout{};
    uint64_t src_ubwc_pva = src_msaa.va, src_ubwc_fva = 0ULL;
    uint64_t dst_ubwc_pva = dst_1x.va, dst_ubwc_fva = 0ULL;
    if (src_ubwc) {
        NmEmitStatus ust = nm_a740_resolve_att_ubwc4(
            &src_msaa, sample_count, &src_ubwc_pva, &src_ubwc_fva, &src_ubwc_layout);
        if (ust != NM_EMIT_OK) return ust;
    } else if (src_msaa.layout == NM_LAYOUT_TILED_6_3) {
        NmA740Tiled63Layout src_tiled{};
        NmEmitStatus tst = nm_a740_validate_tiled63_surface(
            src_msaa.va, src_msaa.size_bytes, 1u,
            src_msaa.width, src_msaa.height, src_msaa.stride_bytes,
            src_msaa.pixel_format, sample_count, 1u, &src_tiled);
        if (tst != NM_EMIT_OK) return tst;
    } else if (src_msaa.layout == NM_LAYOUT_LINEAR) {
        const uint64_t min_row = static_cast<uint64_t>(src_msaa.width) *
                                 static_cast<uint64_t>(sysmem_color_bpp(src_msaa.pixel_format)) *
                                 static_cast<uint64_t>(sample_count);
        if (src_msaa.va == 0 || (src_msaa.va & 0x3Fu) != 0 ||
            src_msaa.stride_bytes == 0 || (src_msaa.stride_bytes & 0x3Fu) != 0 ||
            static_cast<uint64_t>(src_msaa.stride_bytes) < min_row) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint64_t req_bytes =
            static_cast<uint64_t>(src_msaa.height - 1u) * static_cast<uint64_t>(src_msaa.stride_bytes) + min_row;
        if (src_msaa.size_bytes < req_bytes) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
    } else {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (dst_ubwc) {
        NmEmitStatus ust = nm_a740_resolve_att_ubwc4(
            &dst_1x, 1u, &dst_ubwc_pva, &dst_ubwc_fva, &dst_ubwc_layout);
        if (ust != NM_EMIT_OK) return ust;
    } else if (dst_1x.layout == NM_LAYOUT_TILED_6_3) {
        NmA740Tiled63Layout dst_tiled{};
        NmEmitStatus tst = nm_a740_validate_tiled63_surface(
            dst_1x.va, dst_1x.size_bytes, 1u,
            dst_1x.width, dst_1x.height, dst_1x.stride_bytes,
            dst_1x.pixel_format, 1u, 1u, &dst_tiled);
        if (tst != NM_EMIT_OK) return tst;
    } else if (dst_1x.layout == NM_LAYOUT_LINEAR) {
        const uint64_t min_row = static_cast<uint64_t>(dst_1x.width) *
                                 static_cast<uint64_t>(sysmem_color_bpp(dst_1x.pixel_format));
        if (dst_1x.va == 0 || (dst_1x.va & 0x3Fu) != 0 ||
            dst_1x.stride_bytes == 0 || (dst_1x.stride_bytes & 0x3Fu) != 0 ||
            static_cast<uint64_t>(dst_1x.stride_bytes) < min_row) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint64_t req_bytes =
            static_cast<uint64_t>(dst_1x.height - 1u) * static_cast<uint64_t>(dst_1x.stride_bytes) + min_row;
        if (dst_1x.size_bytes < req_bytes) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
    } else {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    bool dummy_dis = false;
    const auto hw_src_samples = map_samples(sample_count, dummy_dis);
    const auto src_tile = (src_ubwc || src_msaa.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
    const auto dst_tile = (dst_ubwc || dst_1x.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
    // Mesa fd6_pipe2swap (#225.1): tiled/UBWC always uses WZYX; linear preserves format swap.
    const enum a3xx_color_swap eff_src_sw = (src_tile != TILE6_LINEAR) ? WZYX : sw;
    const enum a3xx_color_swap eff_dst_sw = (dst_tile != TILE6_LINEAR) ? WZYX : sw;
    const uint64_t src_pixel_va = src_ubwc ? src_ubwc_pva : src_msaa.va;
    const uint64_t dst_pixel_va = dst_ubwc ? dst_ubwc_pva : dst_1x.va;

    const uint32_t m_blit = pack_marker(RM6_BLIT2DSCALE);
    NmEmitStatus st = writer.emit_pkt7(CP_SET_MARKER, &m_blit, 1);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
        .rotate = ROTATE_0, .color_format = hw_fmt, .mask = 0xFu,
        .ifmt = ifmt, .raster_mode = TYPE_TILED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
        CHIP, .rotate = ROTATE_0, .color_format = hw_fmt, .mask = 0xFu,
        .ifmt = ifmt, .raster_mode = TYPE_TILED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(CHIP, .type = A6XX_TEX_2D, .start_offset_texels = 0));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
        CHIP,
        .half_precision = a2d_is_half_precision(src_msaa.pixel_format),
        .ifmt_type = a2d_output_ifmt_type(src_msaa.pixel_format),
        .color_format = a2d_sp_fmt(hw_fmt),
        .srgb = srgb,
        .mask = 0xFu));
    if (st != NM_EMIT_OK) return st;

    const bool is_pure_int = is_pure_int_format(src_msaa.pixel_format);
    const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
        CHIP,
        .color_format = a2d_src_fmt(hw_fmt),
        .tile_mode = src_tile,
        .color_swap = eff_src_sw,
        .flags = src_ubwc,
        .srgb = srgb,
        .samples = hw_src_samples,
        // Mesa tu_clear_blit.cc:6052-6053 (#240.2): pure integer MSAA resolves pick sample 0.
        .samples_average = !is_pure_int,
        .unk20 = true,
        .unk22 = true,
    );
    const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(CHIP, .width = src_msaa.width, .height = src_msaa.height);
    const auto src_pitch = TPL1_A2D_SRC_TEXTURE_PITCH(CHIP, .pitch = src_msaa.stride_bytes);
    const uint32_t src_regs[5] = {
        static_cast<uint32_t>(src_info.value),
        static_cast<uint32_t>(src_size.value),
        static_cast<uint32_t>(src_pixel_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((src_pixel_va >> 32) & 0xFFFFFFFFu),
        static_cast<uint32_t>(src_pitch.value),
    };
    st = writer.emit_pkt4(src_info.reg, src_regs, 5);
    if (st != NM_EMIT_OK) return st;

    const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<CHIP>({}).reg;
    const uint32_t src_flag_words[3] = {
        src_ubwc ? static_cast<uint32_t>(src_ubwc_fva & 0xFFFFFFFFu) : 0u,
        src_ubwc ? static_cast<uint32_t>((src_ubwc_fva >> 32) & 0xFFFFFFFFu) : 0u,
        src_ubwc ? src_ubwc_layout.flag_pitch_reg_val : 0u,
    };
    st = writer.emit_pkt4(src_flag_reg, src_flag_words, 3);
    if (st != NM_EMIT_OK) return st;

    const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
        .color_format = hw_fmt,
        .tile_mode = dst_tile,
        .color_swap = eff_dst_sw,
        .flags = dst_ubwc,
        .srgb = srgb,
        .samples = MSAA_ONE,
    );
    const auto dst_pitch = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_1x.stride_bytes);
    const uint32_t dst_regs[4] = {
        static_cast<uint32_t>(dst_info.value),
        static_cast<uint32_t>(dst_pixel_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((dst_pixel_va >> 32) & 0xFFFFFFFFu),
        static_cast<uint32_t>(dst_pitch.value),
    };
    st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
    if (st != NM_EMIT_OK) return st;

    const uint32_t dst_flag_words[3] = {
        dst_ubwc ? static_cast<uint32_t>(dst_ubwc_fva & 0xFFFFFFFFu) : 0u,
        dst_ubwc ? static_cast<uint32_t>((dst_ubwc_fva >> 32) & 0xFFFFFFFFu) : 0u,
        dst_ubwc ? dst_ubwc_layout.flag_pitch_reg_val : 0u,
    };
    st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flag_words, 3);
    if (st != NM_EMIT_OK) return st;

    const auto tl = GRAS_A2D_DEST_TL(CHIP, .x = 0, .y = 0);
    const auto br = GRAS_A2D_DEST_BR(CHIP, .x = render_w - 1u, .y = render_h - 1u);
    const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
    st = writer.emit_pkt4(tl.reg, rect, 2);
    if (st != NM_EMIT_OK) return st;

    const auto sx0 = GRAS_A2D_SRC_XMIN(CHIP, .gras_a2d_src_xmin = 0);
    const uint32_t src_win[4] = {
        0u,
        static_cast<uint32_t>((render_w - 1u) << 8),
        0u,
        static_cast<uint32_t>((render_h - 1u) << 8),
    };
    st = writer.emit_pkt4(sx0.reg, src_win, 4);
    if (st != NM_EMIT_OK) return st;

    const auto sc_tl = GRAS_A2D_SCISSOR_TL(CHIP, .x = 0, .y = 0);
    const auto sc_br = GRAS_A2D_SCISSOR_BR(CHIP, .x = render_w - 1u, .y = render_h - 1u);
    const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
    st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
    if (st != NM_EMIT_OK) return st;

    const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
    st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
    if (st != NM_EMIT_OK) return st;

    BarrierOriginScope origin(writer, NmBarrierOrigin::SysmemPass);
    return writer.emit_a740_barrier(true, true, true);
}

NmEmitStatus emit_sysmem_msaa_resolve(IbWriter &writer,
                                      const NmRenderPassAttachmentDesc &src_msaa,
                                      const NmRenderPassAttachmentDesc &dst_1x,
                                      uint32_t render_w, uint32_t render_h,
                                      uint32_t sample_count) {
    return NM_CHIP_DISPATCH(writer, emit_sysmem_msaa_resolve_for, writer, src_msaa, dst_1x, render_w, render_h, sample_count);
}

namespace {

template <chip CHIP>
static NmEmitStatus emit_render_pipeline_state_impl_for(IbWriter &writer, const NmRenderPipelinePayload &pl,
                                             const NmRenderPipelineMrtExtPayload *mrt_ext,
                                             const NmRenderPipelineLinkageExtPayload *link_ext,
                                             const NmRenderPipelineExt2Payload *ext2,
                                             bool emit_immutable,
                                             bool emit_dynamic,
                                             bool binning_only = false) {
    // A740 SP_{VS,PS}_BASE requires 128-byte (icache block) alignment (`tu_shader.cc:1892`, #199.4).
    if (pl.vs_va == 0 || (pl.vs_va & 0x7Fu) != 0 || pl.fs_va == 0 || (pl.fs_va & 0x7Fu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (pl.vs_constlen_vec4s > 512u || pl.fs_constlen_vec4s > 512u ||
        pl.vs_full_regs > 63u || pl.vs_half_regs > 63u || pl.vs_branchstack > NM_MAX_BRANCHSTACK_HW ||
        pl.fs_full_regs > 63u || pl.fs_half_regs > 63u || pl.fs_branchstack > NM_MAX_BRANCHSTACK_HW ||
        pl.ps_sysval_regs > 255u || pl.num_nonpos_var > 127u ||
        pl.vpc_stride > 128u || pl.vs_out_count > 32u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t eff_vs_out_cnt_chk = pl.vs_out_count ? pl.vs_out_count : 1u;
    const uint32_t min_sp_out_regs = (eff_vs_out_cnt_chk + 1u) / 2u;
    const uint32_t min_sp_vpc_regs = (eff_vs_out_cnt_chk + 3u) / 4u;
    if (link_ext) {
        if (link_ext->sp_out_reg_count > 16u || link_ext->sp_vpc_dst_count > 8u ||
            link_ext->fs_fragcoord_compmask > 0xFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if ((link_ext->sp_out_reg_count != 0u && link_ext->sp_out_reg_count < min_sp_out_regs) ||
            (link_ext->sp_vpc_dst_count != 0u && link_ext->sp_vpc_dst_count < min_sp_vpc_regs)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    } else if (pl.vs_out_count > 8u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    auto validate_pvtmem = [](uint64_t va, uint32_t per_item, uint32_t total_sp) -> bool {
        if (va == 0ULL && per_item == 0u && total_sp == 0u) return true;
        if (va == 0ULL || per_item == 0u || total_sp == 0u) return false;
        if ((per_item & 0x1FFu) != 0u || (total_sp & 0xFFFu) != 0u) return false;
        if ((per_item >> 9u) > 0xFFu || (total_sp >> 12u) > 0x3FFFFu || (total_sp >> 11u) > 0x7FFFFu) {
            return false;
        }
        return true;
    };
    if (ext2) {
        if (!validate_pvtmem(ext2->vs_pvtmem_va, ext2->vs_pvtmem_size_per_item, ext2->vs_pvtmem_total_size) ||
            !validate_pvtmem(ext2->fs_pvtmem_va, ext2->fs_pvtmem_size_per_item, ext2->fs_pvtmem_total_size)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ext2->clip_mask > 0xFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ext2->vs_driver_param_dwords > 0u && ext2->vs_driver_param_offset_vec4 >= 512u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }

    // Build effective Multi-MRT (0..8) state table from mrt_ext (Layer 7) or legacy single-MRT fields.
    uint32_t eff_mrt_count = 0u;
    uint32_t fs_depth_regid = 0xFCu;
    uint32_t fs_smask_regid = 0xFCu;
    NmRenderPipelineMrtState mrts[8]{};
    for (uint32_t i = 0; i < 8u; ++i) {
        mrts[i].ps_output_regid = 0xFCu;
    }
    if (mrt_ext) {
        if (mrt_ext->mrt_count > 8u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        eff_mrt_count = mrt_ext->mrt_count;
        fs_depth_regid = (mrt_ext->fs_depth_regid <= 0xFFu) ? mrt_ext->fs_depth_regid : 0xFCu;
        fs_smask_regid = (mrt_ext->fs_smask_regid <= 0xFFu) ? mrt_ext->fs_smask_regid : 0xFCu;
        for (uint32_t i = 0; i < 8u; ++i) {
            mrts[i] = mrt_ext->mrts[i];
        }
    } else if (pl.mrt0_format != NM_FMT_NONE) {
        eff_mrt_count = 1u;
        mrts[0].pixel_format = static_cast<uint16_t>(pl.mrt0_format);
        mrts[0].color_write_mask = static_cast<uint8_t>(pl.color_write_mask & 0xFu);
        mrts[0].blend_enable = pl.blend_enable ? 1u : 0u;
        mrts[0].src_rgb_factor = static_cast<uint8_t>(pl.src_rgb_factor);
        mrts[0].dst_rgb_factor = static_cast<uint8_t>(pl.dst_rgb_factor);
        mrts[0].rgb_blend_op = static_cast<uint8_t>(pl.rgb_blend_op);
        mrts[0].src_alpha_factor = static_cast<uint8_t>(pl.src_alpha_factor);
        mrts[0].dst_alpha_factor = static_cast<uint8_t>(pl.dst_alpha_factor);
        mrts[0].alpha_blend_op = static_cast<uint8_t>(pl.alpha_blend_op);
        mrts[0].ps_output_regid = static_cast<uint8_t>(pl.ps_output_regid & 0xFFu);
        mrts[0].ps_output_half = ((pl.fs_flags & (1u << 2)) != 0u) ? 1u : 0u;
    } else {
        mrts[0].ps_output_regid = static_cast<uint8_t>(pl.ps_output_regid & 0xFFu);
        mrts[0].ps_output_half = ((pl.fs_flags & (1u << 2)) != 0u) ? 1u : 0u;
        mrts[0].color_write_mask = static_cast<uint8_t>(pl.color_write_mask & 0xFu);
    }

    enum a6xx_format mrt_hw_fmt[8]{};
    bool mrt_srgb[8]{};
    bool mrt_active[8]{};
    const bool logic_op_en = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_LOGIC_OP_ENABLE) != 0u);
    // Apple Metal/OpenGL/Vulkan logic-op 0..15 -> Adreno a3xx_rop_code (4-bit reversed, Mesa tu_util.h:186).
    static constexpr enum a3xx_rop_code kLogicOpToRop[16] = {
        ROP_CLEAR,         // 0: Clear
        ROP_AND,           // 1: And
        ROP_AND_REVERSE,   // 2: AndReverse
        ROP_COPY,          // 3: Copy
        ROP_AND_INVERTED,  // 4: AndInverted
        ROP_NOOP,          // 5: NoOp
        ROP_XOR,           // 6: Xor
        ROP_OR,            // 7: Or
        ROP_NOR,           // 8: Nor
        ROP_EQUIV,         // 9: Equiv
        ROP_INVERT,        // 10: Invert
        ROP_OR_REVERSE,    // 11: OrReverse
        ROP_COPY_INVERTED, // 12: CopyInverted
        ROP_OR_INVERTED,   // 13: OrInverted
        ROP_NAND,          // 14: Nand
        ROP_SET,           // 15: Set
    };
    const uint32_t logic_op_raw =
        ext2 ? ((ext2->ext2_flags & NM_EXT2_FLAG_LOGIC_OP_MASK) >> NM_EXT2_FLAG_LOGIC_OP_SHIFT) : 3u;
    const enum a3xx_rop_code logic_rop = logic_op_en ? kLogicOpToRop[logic_op_raw & 0xFu] : ROP_COPY;
    const bool rop_reads_dst =
        logic_op_en &&
        (logic_rop != ROP_CLEAR && logic_rop != ROP_COPY &&
         logic_rop != ROP_COPY_INVERTED && logic_rop != ROP_SET);
    auto is_float_color_fmt = [](uint16_t pf) -> bool {
        switch (pf) {
            case NM_FMT_R16_FLOAT:
            case NM_FMT_RG16_FLOAT:
            case NM_FMT_RGBA16_FLOAT:
            case NM_FMT_R32_FLOAT:
            case NM_FMT_RG32_FLOAT:
            case NM_FMT_RGBA32_FLOAT:
            case NM_FMT_RG11B10_FLOAT:
            case NM_FMT_RGB9E5_FLOAT:
                return true;
            default:
                return false;
        }
    };
    bool mrt_logic_ok[8]{};
    uint32_t blend_mask = 0u;
    for (uint32_t i = 0; i < 8u; ++i) {
        mrt_hw_fmt[i] = FMT6_NONE;
        if (i < eff_mrt_count && mrts[i].pixel_format != NM_FMT_NONE) {
            enum a3xx_color_swap sw{};
            enum a6xx_2d_ifmt ifmt{};
            bool srgb = false;
            const auto fmt = map_color_format(mrts[i].pixel_format, sw, ifmt, srgb);
            if (fmt == FMT6_NONE) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            mrt_hw_fmt[i] = fmt;
            mrt_srgb[i] = srgb;
            mrt_active[i] = true;
            const bool is_float_or_srgb = srgb || is_float_color_fmt(mrts[i].pixel_format);
            mrt_logic_ok[i] = logic_op_en && !is_float_or_srgb;
            const bool eff_bl = (mrts[i].blend_enable != 0u) && !logic_op_en;
            if (eff_bl || (rop_reads_dst && !is_float_or_srgb)) {
                blend_mask |= (1u << i);
            }
        }
    }

    auto sanitize_regid = [](uint32_t r) -> uint32_t {
        return (r <= 0xFFu) ? r : 0xFCu;
    };
    auto sanitize_out_regid = [](uint32_t r) -> uint32_t {
        return (r <= 0x1FFu && (r & 0xFFu) != 0xFCu) ? (r & 0xFFu) : 0xFCu;
    };
    auto valid_regid = [](uint32_t r) -> bool {
        return r != 0xFCu && r <= 0xFFu;
    };
    auto sanitize_loc = [](uint32_t loc) -> uint32_t {
        return (loc <= 0xFFu) ? loc : 255u;
    };

    // Full A740 FS sysval & barycentric register map (Mesa tu_shader.cc:2317-2514, P0-1).
    uint32_t ij_regid[7] = {
        sanitize_regid(pl.ps_ij_persp_pixel_regid),
        0xFCu, 0xFCu, 0xFCu, 0xFCu, 0xFCu, 0xFCu,
    };
    uint32_t face_regid = 0xFCu;
    uint32_t samp_id_regid = 0xFCu;
    uint32_t smask_in_regid = 0xFCu;
    uint32_t coord_xy_regid = 0xFCu;
    uint32_t coord_zw_regid = 0xFCu;
    uint32_t stencilref_regid = 0xFCu;
    uint32_t fragcoord_compmask = 0u;
    bool frag_face = false;
    bool sample_shading = false;
    bool post_depth_cov = false;
    bool need_pixlod = false;
    bool need_full_quad = false;
    const bool blend_uses_dual_src =
        mrt_active[0] && !logic_op_en && mrts[0].blend_enable != 0u &&
        (is_dual_src_blend_factor(mrts[0].src_rgb_factor) ||
         is_dual_src_blend_factor(mrts[0].dst_rgb_factor) ||
         is_dual_src_blend_factor(mrts[0].src_alpha_factor) ||
         is_dual_src_blend_factor(mrts[0].dst_alpha_factor));
    bool fs_dual_src_blend = blend_uses_dual_src;
    uint32_t layer_loc = 255u;
    uint32_t viewport_loc = 255u;
    uint32_t primid_loc = 255u;
    uint32_t viewid_loc = 255u;
    uint32_t eff_sysval_regs = pl.ps_sysval_regs;

    if (link_ext) {
        for (uint32_t i = 0; i < 7u; ++i) {
            ij_regid[i] = sanitize_regid(link_ext->fs_ij_regid[i]);
        }
        face_regid = sanitize_regid(link_ext->fs_face_regid);
        samp_id_regid = sanitize_regid(link_ext->fs_sample_id_regid);
        smask_in_regid = sanitize_regid(link_ext->fs_sample_mask_in_regid);
        coord_xy_regid = sanitize_regid(link_ext->fs_coord_xy_regid);
        coord_zw_regid = sanitize_regid(link_ext->fs_coord_zw_regid);
        stencilref_regid = sanitize_out_regid(link_ext->fs_stencilref_regid);
        fragcoord_compmask = link_ext->fs_fragcoord_compmask & 0xFu;
        frag_face = ((link_ext->flags & NM_LINK_FLAG_FRAG_FACE) != 0u) || valid_regid(face_regid);
        sample_shading = ((link_ext->flags & NM_LINK_FLAG_SAMPLE_SHADING) != 0u);
        post_depth_cov = ((link_ext->flags & NM_LINK_FLAG_POST_DEPTH_COVERAGE) != 0u);
        need_pixlod = ((link_ext->flags & NM_LINK_FLAG_NEED_PIXLOD) != 0u);
        need_full_quad = ((link_ext->flags & NM_LINK_FLAG_NEED_FULL_QUAD) != 0u);
        fs_dual_src_blend = ((link_ext->flags & NM_LINK_FLAG_DUAL_SRC_BLEND) != 0u);
        layer_loc = sanitize_loc(link_ext->layer_loc);
        viewport_loc = sanitize_loc(link_ext->viewport_loc);
        primid_loc = sanitize_loc(link_ext->primid_loc);
        viewid_loc = sanitize_loc(link_ext->viewid_loc);

        // Exact A7XX SP_PS_CNTL_1.SYSVAL_REGS_COUNT formula (Mesa tu_shader.cc:2395-2414):
        uint32_t sv = 0u;
        for (uint32_t i = 0; i < 7u; ++i) {
            if (valid_regid(ij_regid[i])) {
                sv += (i == 3u /* IJ_PERSP_CENTER_RHW */) ? 1u : 2u;
            }
        }
        if (valid_regid(face_regid)) sv += 1u;
        if (valid_regid(samp_id_regid)) sv += 1u;
        if (valid_regid(smask_in_regid)) sv += 1u;
        if (valid_regid(coord_xy_regid)) sv += 2u;
        if (valid_regid(coord_zw_regid)) sv += 2u;
        eff_sysval_regs = sv;
    }

    const bool has_varyings = pl.num_nonpos_var > 0u;
    const bool uses_ij_persp = valid_regid(ij_regid[0]);
    const bool enable_varyings = link_ext ? has_varyings : (has_varyings || uses_ij_persp);
    // A-P0.1 / B2-P0.1 (Mesa tu_shader.cc:2423): for AIR-compiled pipelines (link_ext != nullptr),
    // strictly honor IR3's reflected DOUBLE_THREADSIZE bit (pl.fs_flags bit 1) so full=16 / subgroup
    // THREAD64 shaders are NEVER overridden to THREAD128; cap legacy fallback at <= 12 full regs.
    // Gen8 has no double threadsize (a8xx_base supports_double_threadsize = false; SP_PS_WAVE_CNTL
    // lost its THREADSIZE bit), so ir3 never reflects DOUBLE_THREADSIZE for an A8XX shader and Turnip
    // always programs THREAD64 there: a pipeline asking for it was compiled for another chip, which
    // is refused the same way as a THREAD128 compute reflection.
    const bool fs_double_threadsize = (pl.fs_flags & (1u << 1)) != 0u;
    if constexpr (CHIP >= A8XX) {
        if (fs_double_threadsize) return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const enum a6xx_threadsize ps_ts = (CHIP >= A8XX) ? THREAD64
        : link_ext ? (fs_double_threadsize ? THREAD128 : THREAD64)
        : ((fs_double_threadsize || pl.fs_full_regs <= 12u) ? THREAD128 : THREAD64);

    const auto sp_mode = A6XX_SP_MODE_CNTL(.constant_demotion_enable = true, .isammode = ISAMMODE_GL);
    // Match Mesa Turnip tu_pipeline.cc:1370 (0x0000009f): NEVER set gfx_bindless=0xff inside
    // pipeline CRB (bindless invalidation uses standalone PKT4 when SP_GFX_BINDLESS_BASE changes).
    const auto sp_upd = SP_UPDATE_CNTL(
        CHIP,
        .vs_state = true, .hs_state = true, .ds_state = true, .gs_state = true,
        .fs_state = !binning_only, .gfx_uav = true,
    );

    // ---- Vertex Shader (SP_VS_*) ----
    const auto vs_cntl0 = A6XX_SP_VS_CNTL_0(
        .threadmode = MULTI,
        .halfregfootprint = pl.vs_half_regs,
        .fullregfootprint = pl.vs_full_regs,
        .branchstack = pl.vs_branchstack,
        .mergedregs = true,
        .earlypreamble = (pl.vs_flags & 1u) != 0,
    );
    const auto vs_cfg = A6XX_SP_VS_CONFIG(
        .bindless_tex = true,
        .bindless_samp = true,
        .bindless_uav = true,
        .bindless_ubo = true,
        .enabled = true,
    );
    // Mesa freedreno_devices.py:822 (a7xx_gen2 A740 fs_must_have_non_zero_constlen_quirk) &
    // ir3_compiler_nir.c:6229-6236 (#240.3): enforce 4-vec4 alignment and VS constlen >= 8, FS constlen >= 4.
    const uint32_t aligned_vs_cl = (pl.vs_constlen_vec4s + 3u) & ~3u;
    const uint32_t eff_vs_constlen = (aligned_vs_cl < 8u) ? 8u : aligned_vs_cl;
    const auto vs_ccfg = SP_VS_CONST_CONFIG(CHIP, .constlen = eff_vs_constlen, .enabled = true);
    const auto vs_isz = A6XX_SP_VS_INSTR_SIZE(.sp_vs_instr_size = pl.vs_instrlen ? pl.vs_instrlen : 1u);
    const auto vs_pc = A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(.sp_vs_program_counter_offset = 0);
    const auto vs_base = pack_A6XX_SP_VS_BASE({.qword = pl.vs_va});
    const auto vs_out_cntl = A6XX_SP_VS_OUTPUT_CNTL(.out = pl.vs_out_count ? pl.vs_out_count : 1u);
    const uint64_t vs_pvt_va = ext2 ? ext2->vs_pvtmem_va : 0ULL;
    const uint32_t vs_pvt_item = ext2 ? ext2->vs_pvtmem_size_per_item : 0u;
    const uint32_t vs_pvt_sp = ext2 ? ext2->vs_pvtmem_total_size : 0u;
    const bool vs_pvt_wave = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_VS_PVT_PER_WAVE) != 0u);
    const auto vs_pvt_param = A6XX_SP_VS_PVT_MEM_PARAM(.memsizeperitem = vs_pvt_item, .hwstacksizeperthread = 0);
    const auto vs_pvt_base = pack_A6XX_SP_VS_PVT_MEM_BASE({.qword = vs_pvt_va});
    const auto vs_pvt_size = A6XX_SP_VS_PVT_MEM_SIZE(.totalpvtmemsize = vs_pvt_sp, .perwavememlayout = vs_pvt_wave);
    const auto vs_pvt_off = A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = vs_pvt_sp);

    // Disable unused HS/DS/GS stages cleanly (SP_{HS,DS,GS}_CONST_CONFIG & SP_{VS,PS}_VGS_CNTL
    // are initialized to 0 once per IB1 segment in ensure_a740_3d_static_init()).
    const auto hs_cfg = A6XX_SP_HS_CONFIG(.enabled = false);
    const auto ds_cfg = A6XX_SP_DS_CONFIG(.enabled = false);
    const auto gs_cfg = A6XX_SP_GS_CONFIG(.enabled = false);

    // ---- Fragment Shader (SP_PS_*) ----
    const auto ps_cntl0 = A6XX_SP_PS_CNTL_0(
        .threadmode = MULTI,
        .halfregfootprint = pl.fs_half_regs,
        .fullregfootprint = pl.fs_full_regs,
        .branchstack = pl.fs_branchstack,
        .threadsize = ps_ts,
        .varying = enable_varyings,
        .lodpixmask = need_full_quad,
        .inoutregoverlap = true,
        .pixlodenable = need_pixlod,
        .earlypreamble = (pl.fs_flags & 1u) != 0,
        .mergedregs = true,
    );
    // A8XX duplicates SP_PS_CNTL_0.PIXLODENABLE/LODPIXMASK into RB_PS_CNTL (Turnip tu6_emit_xs, FS).
    const auto rb_ps_cntl = NM_A8XX_ONLY(CHIP, RB_PS_CNTL, .pixlodenable = need_pixlod,
                                         .lodpixmask = need_full_quad);
    const auto ps_cntl1 = SP_PS_CNTL_1(
        CHIP,
        .sysval_regs_count = eff_sysval_regs,
        .defer_wave_alloc_dis = true,
        .evict_buf_mode = 1,
    );
    const auto ps_wave = SP_PS_WAVE_CNTL(
        CHIP, .threadsize = ps_ts, .varyings = enable_varyings);
    const uint32_t fb_fetch_mask = (pl.fs_flags >> 8u) & 0xFFu;
    uint32_t ps_ntex = 0u;
    if (fb_fetch_mask != 0u) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            if ((fb_fetch_mask & (1u << b)) != 0u) {
                ps_ntex = b + 1u;
            }
        }
    }
    const auto ps_cfg = binning_only
        ? A6XX_SP_PS_CONFIG(.enabled = false)
        : A6XX_SP_PS_CONFIG(
              .bindless_tex = true,
              .bindless_samp = true,
              .bindless_uav = true,
              .bindless_ubo = true,
              .enabled = true,
              .ntex = ps_ntex,
          );
    const uint32_t aligned_fs_cl = (pl.fs_constlen_vec4s + 3u) & ~3u;
    const uint32_t eff_fs_constlen = (aligned_fs_cl < 4u) ? 4u : aligned_fs_cl;
    const auto ps_ccfg = binning_only
        ? SP_PS_CONST_CONFIG(CHIP, .constlen = 4u, .enabled = false)
        : SP_PS_CONST_CONFIG(CHIP, .constlen = eff_fs_constlen, .enabled = true);
    const auto ps_isz = A6XX_SP_PS_INSTR_SIZE(.sp_ps_instr_size = pl.fs_instrlen ? pl.fs_instrlen : 1u);
    const auto ps_pc = A6XX_SP_PS_PROGRAM_COUNTER_OFFSET(.sp_ps_program_counter_offset = 0);
    const auto ps_base = pack_A6XX_SP_PS_BASE({.qword = pl.fs_va});
    const uint64_t ps_pvt_va = ext2 ? ext2->fs_pvtmem_va : 0ULL;
    const uint32_t ps_pvt_item = ext2 ? ext2->fs_pvtmem_size_per_item : 0u;
    const uint32_t ps_pvt_sp = ext2 ? ext2->fs_pvtmem_total_size : 0u;
    const bool ps_pvt_wave = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_FS_PVT_PER_WAVE) != 0u);
    const auto ps_pvt_param = A6XX_SP_PS_PVT_MEM_PARAM(.memsizeperitem = ps_pvt_item, .hwstacksizeperthread = 0);
    const auto ps_pvt_base = pack_A6XX_SP_PS_PVT_MEM_BASE({.qword = ps_pvt_va});
    const auto ps_pvt_size = A6XX_SP_PS_PVT_MEM_SIZE(.totalpvtmemsize = ps_pvt_sp, .perwavememlayout = ps_pvt_wave);
    const auto ps_pvt_off = A6XX_SP_PS_PVT_MEM_STACK_OFFSET(.offset = ps_pvt_sp);

    // Mandatory SP/RB Multi-MRT (1..8) Output / Blend / sRGB twins (golden 02_window_drag:4089-4112, 4481-4495,
    // Mesa tu_pipeline.cc:3393-3414 & tu_shader.cc:2559,2597):
    //   SP_BLEND_CNTL / RB_BLEND_CNTL follow blend state (`blend_uses_dual_src`), while
    //   SP_PS_OUTPUT_CNTL / RB_PS_OUTPUT_CNTL / OUTPUT_MASK follow shader outputs (`fs_dual_src_blend`).
    const auto sp_blend = SP_BLEND_CNTL(
        CHIP,
        .enable_blend = blend_mask,
        .independent_blend_en = true,
        .dual_color_in_enable = blend_uses_dual_src,
        .alpha_to_coverage = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u),
        .alpha_to_one = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_ONE) != 0u),
    );
    const auto sp_srgb = A6XX_SP_SRGB_CNTL(
        .srgb_mrt0 = mrt_srgb[0], .srgb_mrt1 = mrt_srgb[1],
        .srgb_mrt2 = mrt_srgb[2], .srgb_mrt3 = mrt_srgb[3],
        .srgb_mrt4 = mrt_srgb[4], .srgb_mrt5 = mrt_srgb[5],
        .srgb_mrt6 = mrt_srgb[6], .srgb_mrt7 = mrt_srgb[7],
    );
    const auto rb_srgb = A6XX_RB_SRGB_CNTL(
        .srgb_mrt0 = mrt_srgb[0], .srgb_mrt1 = mrt_srgb[1],
        .srgb_mrt2 = mrt_srgb[2], .srgb_mrt3 = mrt_srgb[3],
        .srgb_mrt4 = mrt_srgb[4], .srgb_mrt5 = mrt_srgb[5],
        .srgb_mrt6 = mrt_srgb[6], .srgb_mrt7 = mrt_srgb[7],
    );
    const auto sp_ps_mrt_cntl = A6XX_SP_PS_MRT_CNTL(.mrt = eff_mrt_count);
    const auto rb_ps_mrt_cntl = A6XX_RB_PS_MRT_CNTL(.mrt = eff_mrt_count);
    const uint32_t raw_out_const_mask = ext2 ? ext2->reserved0 : 0u;
    auto sp_rt_const_mask = [&](uint32_t idx) -> uint32_t {
        return (raw_out_const_mask >> (idx * 4u)) & 0xFu;
    };
    auto sp_rt_active = [&](uint32_t idx) -> bool {
        return mrt_active[idx] ||
               (fs_dual_src_blend && idx == 1u &&
                (mrts[1].ps_output_regid != 0xFCu || sp_rt_const_mask(1) != 0u));
    };
    auto sp_rt_mask = [&](uint32_t idx) -> uint32_t {
        return (sp_rt_active(idx) &&
                (mrts[idx].ps_output_regid != 0xFCu || sp_rt_const_mask(idx) != 0u))
                   ? 0xFu
                   : 0u;
    };
    uint32_t eff_out_const_mask = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (sp_rt_active(i)) {
            eff_out_const_mask |= (sp_rt_const_mask(i) << (i * 4u));
        }
    }
    const auto sp_ps_out_mask = A6XX_SP_PS_OUTPUT_MASK(
        .rt0 = sp_rt_mask(0), .rt1 = sp_rt_mask(1),
        .rt2 = sp_rt_mask(2), .rt3 = sp_rt_mask(3),
        .rt4 = sp_rt_mask(4), .rt5 = sp_rt_mask(5),
        .rt6 = sp_rt_mask(6), .rt7 = sp_rt_mask(7),
    );
    const auto sp_ps_out_const_cntl = SP_PS_OUTPUT_CONST_CNTL(
        CHIP, .enabled = (eff_out_const_mask != 0u));
    const auto sp_ps_out_const_mask = SP_PS_OUTPUT_CONST_MASK(
        CHIP, .dword = eff_out_const_mask);
    // Sync RB_PS_OUTPUT_MASK & RB_PS_MRT_CNTL with SP on every PSO bind (#354 #2, Mesa tu_shader.cc:2600,
    // golden 03_liquid_glass & 04_system_apps:8221-8222) so sparse/empty-output or dual-src PSOs never stall RB.
    const auto rb_ps_out_mask = A6XX_RB_PS_OUTPUT_MASK(.dword = static_cast<uint32_t>(sp_ps_out_mask.value));
    const auto sp_ps_out_cntl = A6XX_SP_PS_OUTPUT_CNTL(
        .dual_color_in_enable = fs_dual_src_blend,
        .depth_regid = fs_depth_regid,
        .sampmask_regid = fs_smask_regid,
        .stencilref_regid = stencilref_regid,
    );
    const auto rb_ps_out_cntl = A6XX_RB_PS_OUTPUT_CNTL(
        .dual_color_in_enable = fs_dual_src_blend,
        .frag_writes_z = valid_regid(fs_depth_regid),
        .frag_writes_sampmask = valid_regid(fs_smask_regid),
        .frag_writes_stencilref = valid_regid(stencilref_regid),
    );
    const bool force_late_z =
        (link_ext && (link_ext->flags & (NM_LINK_FLAG_FORCE_LATE_Z | NM_LINK_FLAG_FS_HAS_KILL)) != 0u) ||
        valid_regid(fs_depth_regid) || valid_regid(fs_smask_regid) || valid_regid(stencilref_regid) ||
        (ext2 && (ext2->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u);
    static const bool sDisableFastZ = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_FAST_Z");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    bool has_enabled_color_writes = false;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (mrt_active[i] && (mrts[i].color_write_mask & 0xFu) != 0u) {
            has_enabled_color_writes = true;
            break;
        }
    }
    const bool fs_no_side_effects =
        link_ext && ((link_ext->flags & NM_LINK_FLAG_FS_NO_SIDE_EFFECTS) != 0u);
    const bool fs_empty =
        link_ext && ((link_ext->flags & NM_LINK_FLAG_FS_EMPTY) != 0u);
    // Mesa Turnip tu_pipeline.cc:3211-3241, 3603-3620: engage Adreno 2x Fast-Z hardware mode
    // (FS_DISABLE=1 on RB/GRAS_SU/SP_RENDER_CNTL) on depth/stencil-only draws with no FS side
    // effects, no color writes (or empty FS), and early-Z depth/stencil mode.
    const bool disable_fs =
        !sDisableFastZ &&
        !binning_only &&
        !force_late_z &&
        !sample_shading &&
        fs_no_side_effects &&
        (fs_empty || !has_enabled_color_writes);
    const auto rb_render_pso = RB_RENDER_CNTL(
        CHIP,
        .fs_disable = disable_fs,
        .raster_mode = TYPE_TILED,
        .raster_direction = LR_TB,
    );
    const auto gras_render_pso = GRAS_SU_RENDER_CNTL(CHIP, .fs_disable = disable_fs);
    const auto sp_render_pso = SP_RENDER_CNTL(CHIP, .fs_disable = disable_fs);
    const bool prefetch_eoq =
        link_ext && ((link_ext->flags & NM_LINK_FLAG_PREFETCH_END_OF_QUAD) != 0u);
    const auto rb_z_plane = A6XX_RB_DEPTH_PLANE_CNTL(
        .z_mode = force_late_z ? A6XX_LATE_Z : A6XX_EARLY_Z);
    const auto gras_z_plane = GRAS_SU_DEPTH_PLANE_CNTL(
        CHIP, .z_mode = force_late_z ? A6XX_LATE_Z : A6XX_EARLY_Z);
    const auto sp_init_tex = A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL(
        .count = 0u,
        .ij_write_disable = !uses_ij_persp,
        .endofquad = prefetch_eoq,
        .constslotid = 0x1FFu,
        .constslotid4coord = 0x1FFu,
    );
    const auto sp_lb_limit = SP_LB_PARAM_LIMIT(CHIP, .primallocthreshold = 7u);
    // A8XX adds the RB copy of the threshold (Turnip tu6_emit_fs_inputs: prim_alloc_threshold, 0x7
    // for FD830 through a7xx_base).
    const auto rb_lb_limit = NM_A8XX_ONLY(CHIP, RB_LB_PARAM_LIMIT, .primallocthreshold = 7u);

    const auto prog0 = SP_REG_PROG_ID_0(
        CHIP,
        .faceregid = face_regid,
        .sampleid = samp_id_regid,
        .samplemask = smask_in_regid,
        .centerrhw = ij_regid[3],
    );
    const auto prog1 = SP_REG_PROG_ID_1(
        CHIP,
        .ij_persp_pixel = ij_regid[0],
        .ij_linear_pixel = ij_regid[4],
        .ij_persp_centroid = ij_regid[2],
        .ij_linear_centroid = ij_regid[5],
    );
    const auto prog2 = SP_REG_PROG_ID_2(
        CHIP,
        .ij_persp_sample = ij_regid[1],
        .ij_linear_sample = ij_regid[6],
        .xycoordregid = coord_xy_regid,
        .zwcoordregid = coord_zw_regid,
    );
    const auto prog3 = SP_REG_PROG_ID_3(CHIP, .linelengthregid = 0xFC, .foveationqualityregid = 0xFC);

    // ---- VPC & PC Linkage ----
    const uint32_t vpc_stride = pl.vpc_stride ? pl.vpc_stride : 4u;
    const auto vpc_vs = VPC_VS_CNTL(
        CHIP,
        .stride_in_vpc = vpc_stride,
        .positionloc = pl.pos_loc,
        .psizeloc = pl.psize_loc,
        .extrapos = 0,
    );
    const auto vpc_ps = VPC_PS_CNTL(
        CHIP,
        .numnonposvar = pl.num_nonpos_var,
        .primidloc = primid_loc,
        .varying = enable_varyings,
        .viewidloc = viewid_loc,
    );
    const uint32_t clip_mask = ext2 ? (ext2->clip_mask & 0xFFu) : 0u;
    const uint32_t clip0_loc = ext2 ? sanitize_loc(ext2->clip_dist_03_loc) : 255u;
    const uint32_t clip1_loc = ext2 ? sanitize_loc(ext2->clip_dist_47_loc) : 255u;
    const bool has_psize = ext2
        ? (((ext2->ext2_flags & NM_EXT2_FLAG_HAS_PSIZE) != 0u) || pl.psize_loc != 255u)
        : (link_ext ? (pl.psize_loc != 255u) : (pl.psize_loc != 255u && pl.psize_loc != 0u));
    const enum a6xx_polygon_mode poly_mode =
        (pl.fill_mode == 1u) ? POLYMODE6_LINES : POLYMODE6_TRIANGLES;
    const bool rast_discard = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_RASTER_DISCARD) != 0u);
    const auto vpc_clip = VPC_VS_CLIP_CULL_CNTL(
        CHIP, .clip_mask = clip_mask, .clip_dist_03_loc = clip0_loc, .clip_dist_47_loc = clip1_loc);
    // The *_V2 VPC copies are gone on A8XX (Turnip: `if (CHIP <= A7XX)`).
    const auto vpc_clip2 = NM_A7XX_ONLY(
        CHIP, VPC_VS_CLIP_CULL_CNTL_V2, .clip_mask = clip_mask, .clip_dist_03_loc = clip0_loc,
        .clip_dist_47_loc = clip1_loc);
    const auto gras_clip = GRAS_CL_VS_CLIP_CULL_DISTANCE(
        CHIP, .clip_mask = clip_mask, .cull_mask = 0u);
    const auto vpc_siv = VPC_VS_SIV_CNTL(CHIP, .layerloc = layer_loc, .viewloc = viewport_loc, .shadingrateloc = 255);
    const auto vpc_siv2 = NM_A7XX_ONLY(CHIP, VPC_VS_SIV_CNTL_V2, .layerloc = layer_loc, .viewloc = viewport_loc,
                                       .shadingrateloc = 255);
    const auto gras_siv = GRAS_SU_VS_SIV_CNTL(
        CHIP, .writes_layer = (layer_loc != 255u), .writes_view = (viewport_loc != 255u));
    const auto vpc_rast = VPC_RAST_CNTL(CHIP, .mode = poly_mode);
    const auto vpc_ps_rast = VPC_PS_RAST_CNTL(CHIP, .mode = poly_mode);
    const auto vpc_rast_stream = VPC_RAST_STREAM_CNTL(CHIP, .discard = rast_discard);
    const auto vpc_rast_stream2 = NM_A7XX_ONLY(CHIP, VPC_RAST_STREAM_CNTL_V2, .discard = rast_discard);
    const auto vpc_stereo = VPC_STEREO_RENDERING_CNTL(CHIP, .disablemultipos = true, .views = 1);
    const auto vpc_so = VPC_SO_OVERRIDE(CHIP, .disable = true);

    const auto pc_vs = PC_VS_CNTL(
        CHIP,
        .stride_in_vpc = vpc_stride,
        .psize = has_psize,
        .layer = (layer_loc != 255u),
        .view = (viewport_loc != 255u),
        .clip_mask = clip_mask,
    );
    const auto pc_rast = PC_DGEN_RAST_CNTL(CHIP, .mode = poly_mode);
    // A8XX adds a GRAS copy of the polygon mode (Turnip tu6_emit_rast<A8XX>).
    const auto gras_rast = NM_A8XX_ONLY(CHIP, GRAS_RAST_CNTL, .mode = poly_mode);
    const auto pc_stereo = PC_STEREO_RENDERING_CNTL(CHIP, .disablemultipos = true, .views = 1);
    const auto pc_ps = PC_PS_CNTL(CHIP, .primitiveiden = (primid_loc != 255u));

    // ---- VFD system-value register IDs + reset VFD_CNTL_0 for bufferless draws (#199.1) ----
    const auto vfd0 = A6XX_VFD_CNTL_0(.fetch_cnt = 0, .decode_cnt = 0);
    // A8XX: PC_VS_INPUT_CNTL follows VFD_CNTL_0 everywhere it is written (see emit_vertex_input_state).
    const auto pc_vs_in0 = NM_A8XX_ONLY(CHIP, PC_VS_INPUT_CNTL, .instr_cnt = 0u,
                                        .sideband_cnt = a8xx_vs_sideband_cnt(pl));
    const auto vfd1 = A6XX_VFD_CNTL_1(
        .regid4vtx = pl.vfd_vertex_regid,
        .regid4inst = pl.vfd_instance_regid,
        .regid4primid = 0xFC,
        .regid4viewid = 0xFC,
    );
    const auto vfd2 = A6XX_VFD_CNTL_2(.regid_hsrelpatchid = 0xFC, .regid_invocationid = 0xFC);
    const auto vfd3 = A6XX_VFD_CNTL_3(.regid_dsprimid = 0xFC, .regid_dsrelpatchid = 0xFC, .regid_tessx = 0xFC, .regid_tessy = 0xFC);
    const auto vfd4 = A6XX_VFD_CNTL_4(.regid_dsviewid = 0xFC);
    const auto vfd5 = A6XX_VFD_CNTL_5(.regid_gsheader = 0xFC, .regid_gsviewid = 0xFC);
    const auto vfd6 = A6XX_VFD_CNTL_6(.primid4psen = (primid_loc != 255u));
    const auto vfd_stereo = A6XX_VFD_STEREO_RENDERING_CNTL(.disablemultipos = true, .views = 1);

    // ---- GRAS Raster + Interpolation + LRZ disable + Point Size + RB Blend ----
    const auto gras_su = GRAS_SU_CNTL(
        CHIP,
        .cull_front = (pl.cull_mode == NM_CULL_FRONT),
        .cull_back = (pl.cull_mode == NM_CULL_BACK),
        .front_cw = (pl.front_facing_cw != 0),
        .linehalfwidth = 0.5f,
        .line_mode = RECTANGULAR,
    );
    const auto gras_pt_mm = GRAS_SU_POINT_MINMAX(CHIP, .min = 0.0625f, .max = 4092.0f);
    const auto gras_pt_sz = GRAS_SU_POINT_SIZE(CHIP, .gras_su_point_size = 1.0f);
    const bool neg1_to_1 = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_DEPTH_CLIP_NEG1_TO_1) != 0u);
    const auto gras_cl = GRAS_CL_CNTL(
        CHIP,
        .z_clamp_enable = true,
        .zero_gb_scale_z = !neg1_to_1,
        .vp_clip_code_ignore = true,
    );

    // A740 (a7xx_gen2) has `has_implicit_fragface_fragcoord_ij_linear = True` (freedreno_devices.py:820,
    // tu_shader.cc:2426-2485): only IJ_PERSP_CENTER_RHW forces ij_linear_{pixel,sample}, NOT frag_face/fragcoord!
    const bool need_size = valid_regid(ij_regid[3]) && !sample_shading;
    const bool need_size_persamp = valid_regid(ij_regid[3]) && sample_shading;
    const bool interp_ij_persp_pixel = link_ext ? valid_regid(ij_regid[0]) : (uses_ij_persp || has_varyings);
    const auto gras_interp = GRAS_CL_INTERP_CNTL(
        CHIP,
        .ij_persp_pixel = interp_ij_persp_pixel,
        .ij_persp_centroid = valid_regid(ij_regid[2]),
        .ij_persp_sample = valid_regid(ij_regid[1]),
        .ij_linear_pixel = valid_regid(ij_regid[4]) || need_size,
        .ij_linear_centroid = valid_regid(ij_regid[5]),
        .ij_linear_sample = valid_regid(ij_regid[6]) || need_size_persamp,
        .coord_mask = fragcoord_compmask,
        .faceness = frag_face,
        .centerrhw = valid_regid(ij_regid[3]),
    );
    const auto rb_interp = A6XX_RB_INTERP_CNTL(
        .ij_persp_pixel = interp_ij_persp_pixel,
        .ij_persp_centroid = valid_regid(ij_regid[2]),
        .ij_persp_sample = valid_regid(ij_regid[1]),
        .ij_linear_pixel = valid_regid(ij_regid[4]) || need_size,
        .ij_linear_centroid = valid_regid(ij_regid[5]),
        .ij_linear_sample = valid_regid(ij_regid[6]) || need_size_persamp,
        .coord_mask = fragcoord_compmask,
        .interp_en = enable_varyings,
    );
    const enum a6xx_fragcoord_sample_mode fc_mode =
        sample_shading ? FRAGCOORD_SAMPLE : FRAGCOORD_CENTER;
    const auto rb_ps_in = A6XX_RB_PS_INPUT_CNTL(
        .samplemask = valid_regid(smask_in_regid),
        .postdepthcoverage = post_depth_cov,
        .faceness = frag_face,
        .sampleid = valid_regid(samp_id_regid),
        .fragcoordsamplemode = fc_mode,
        .centerrhw = valid_regid(ij_regid[3]),
        .foveation = false,
    );
    const auto rb_ps_sf = A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = sample_shading);
    const auto gras_lrz_ps_in = GRAS_LRZ_PS_INPUT_CNTL(
        CHIP,
        .sampleid = valid_regid(samp_id_regid),
        .fragcoordsamplemode = fc_mode,
    );
    const auto gras_lrz_ps_sf = A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(.per_samp_mode = sample_shading);

    const auto rb_blend = A6XX_RB_BLEND_CNTL(
        .blend_reads_dest = blend_mask,
        .independent_blend = true,
        .dual_color_in_enable = blend_uses_dual_src,
        .alpha_to_coverage = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u),
        .alpha_to_one = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_ONE) != 0u),
        .sample_mask = 0xFFFFu,
    );

    const auto hs_ccfg = SP_HS_CONST_CONFIG(CHIP, .dword = 0u);
    const auto ds_ccfg = SP_DS_CONST_CONFIG(CHIP, .dword = 0u);
    const auto gs_ccfg = SP_GS_CONST_CONFIG(CHIP, .dword = 0u);
    const auto vs_vgs = SP_VS_VGS_CNTL(CHIP, .dword = 0u);
    const auto ps_vgs = SP_PS_VGS_CNTL(CHIP, .dword = 0u);

    NmEmitStatus st = NM_EMIT_OK;

    // 1. CRB #1: Exact Mesa Turnip tu6_emit_program_config (tu_pipeline.cc:1370-1383):
    //    SP_MODE_CNTL -> SP_UPDATE_CNTL(0x9f, gfx_bindless=0) -> CONST_CONFIGs -> CONFIGs.
    //    MUST stay inline (`emit_dynamic`) so subsequent inline CP_LOAD_STATE6 constants/UBOs
    //    observe the new SP_*_CONST_CONFIG immediately and SP_UPDATE_CNTL(.gfx_bindless=0xFF)
    //    is never clobbered by a deferred SDS execution at draw time.
    if (emit_dynamic) {
        const std::pair<uint32_t, uint32_t> prog_cfg_crb[] = {
            {sp_mode.reg, static_cast<uint32_t>(sp_mode.value)},
            {sp_upd.reg, static_cast<uint32_t>(sp_upd.value)},
            {vs_ccfg.reg, static_cast<uint32_t>(vs_ccfg.value)},
            {hs_ccfg.reg, static_cast<uint32_t>(hs_ccfg.value)},
            {ds_ccfg.reg, static_cast<uint32_t>(ds_ccfg.value)},
            {gs_ccfg.reg, static_cast<uint32_t>(gs_ccfg.value)},
            {ps_ccfg.reg, static_cast<uint32_t>(ps_ccfg.value)},
            {vs_cfg.reg, static_cast<uint32_t>(vs_cfg.value)},
            {hs_cfg.reg, static_cast<uint32_t>(hs_cfg.value)},
            {ds_cfg.reg, static_cast<uint32_t>(ds_cfg.value)},
            {gs_cfg.reg, static_cast<uint32_t>(gs_cfg.value)},
            {ps_cfg.reg, static_cast<uint32_t>(ps_cfg.value)},
        };
        st = writer.emit_context_reg_bunch(prog_cfg_crb, sizeof(prog_cfg_crb) / sizeof(prog_cfg_crb[0]));
        if (st != NM_EMIT_OK) return st;
    }

    if (emit_immutable) {
        // 2. CRB #2: Exact Mesa Turnip tu6_emit_xs (VS) (tu_shader.cc:1899-1916).
        const std::pair<uint32_t, uint32_t> xs_vs_crb[] = {
            {vs_cntl0.reg, static_cast<uint32_t>(vs_cntl0.value)},
            {vs_isz.reg, static_cast<uint32_t>(vs_isz.value)},
            {vs_pc.reg, static_cast<uint32_t>(vs_pc.value)},
            {vs_base.reg, static_cast<uint32_t>(vs_base.value & 0xFFFFFFFFu)},
            {vs_base.reg + 1, static_cast<uint32_t>((vs_base.value >> 32) & 0xFFFFFFFFu)},
            {vs_pvt_param.reg, static_cast<uint32_t>(vs_pvt_param.value)},
            {vs_pvt_base.reg, static_cast<uint32_t>(vs_pvt_base.value & 0xFFFFFFFFu)},
            {vs_pvt_base.reg + 1, static_cast<uint32_t>((vs_pvt_base.value >> 32) & 0xFFFFFFFFu)},
            {vs_pvt_size.reg, static_cast<uint32_t>(vs_pvt_size.value)},
            {vs_pvt_off.reg, static_cast<uint32_t>(vs_pvt_off.value)},
            {vs_vgs.reg, static_cast<uint32_t>(vs_vgs.value)},
        };
        st = writer.emit_context_reg_bunch(xs_vs_crb, sizeof(xs_vs_crb) / sizeof(xs_vs_crb[0]));
        if (st != NM_EMIT_OK) return st;

        // 3. CRB #3: Exact Mesa Turnip tu6_emit_xs (FS) (tu_shader.cc:1899-1916), plus RB_PS_CNTL
        //    on A8XX (last entry, left out of the count on A7XX).
        const std::pair<uint32_t, uint32_t> xs_ps_crb[] = {
            {ps_cntl0.reg, static_cast<uint32_t>(ps_cntl0.value)},
            {ps_isz.reg, static_cast<uint32_t>(ps_isz.value)},
            {ps_pc.reg, static_cast<uint32_t>(ps_pc.value)},
            {ps_base.reg, static_cast<uint32_t>(ps_base.value & 0xFFFFFFFFu)},
            {ps_base.reg + 1, static_cast<uint32_t>((ps_base.value >> 32) & 0xFFFFFFFFu)},
            {ps_pvt_param.reg, static_cast<uint32_t>(ps_pvt_param.value)},
            {ps_pvt_base.reg, static_cast<uint32_t>(ps_pvt_base.value & 0xFFFFFFFFu)},
            {ps_pvt_base.reg + 1, static_cast<uint32_t>((ps_pvt_base.value >> 32) & 0xFFFFFFFFu)},
            {ps_pvt_size.reg, static_cast<uint32_t>(ps_pvt_size.value)},
            {ps_pvt_off.reg, static_cast<uint32_t>(ps_pvt_off.value)},
            {ps_vgs.reg, static_cast<uint32_t>(ps_vgs.value)},
            {rb_ps_cntl.reg, static_cast<uint32_t>(rb_ps_cntl.value)},
        };
        constexpr size_t xs_ps_crb_n = sizeof(xs_ps_crb) / sizeof(xs_ps_crb[0]) - (CHIP >= A8XX ? 0u : 1u);
        st = writer.emit_context_reg_bunch(xs_ps_crb, xs_ps_crb_n);
        if (st != NM_EMIT_OK) return st;

        // 4. CRB #4: Strictly CRB-proven VS/VPC linkage, sRGB twins, and SP_PS_MRT_REG[0..7]
        //    (100% CRB in golden A740 Turnip captures). Max 11 + 16 + 8 + 8 = 43 entries (stack-allocated).
        std::pair<uint32_t, uint32_t> vpc_crb[48];
        size_t vpc_crb_n = 0;
        vpc_crb[vpc_crb_n++] = {vs_out_cntl.reg, static_cast<uint32_t>(vs_out_cntl.value)};
        vpc_crb[vpc_crb_n++] = {vpc_vs.reg, static_cast<uint32_t>(vpc_vs.value)};
        vpc_crb[vpc_crb_n++] = {vpc_clip.reg, static_cast<uint32_t>(vpc_clip.value)};
        if constexpr (CHIP <= A7XX) {
            vpc_crb[vpc_crb_n++] = {vpc_clip2.reg, static_cast<uint32_t>(vpc_clip2.value)};
        }
        vpc_crb[vpc_crb_n++] = {gras_clip.reg, static_cast<uint32_t>(gras_clip.value)};
        vpc_crb[vpc_crb_n++] = {vpc_siv.reg, static_cast<uint32_t>(vpc_siv.value)};
        if constexpr (CHIP <= A7XX) {
            vpc_crb[vpc_crb_n++] = {vpc_siv2.reg, static_cast<uint32_t>(vpc_siv2.value)};
        }
        vpc_crb[vpc_crb_n++] = {gras_siv.reg, static_cast<uint32_t>(gras_siv.value)};
        vpc_crb[vpc_crb_n++] = {pc_vs.reg, static_cast<uint32_t>(pc_vs.value)};
        vpc_crb[vpc_crb_n++] = {sp_srgb.reg, static_cast<uint32_t>(sp_srgb.value)};
        vpc_crb[vpc_crb_n++] = {rb_srgb.reg, static_cast<uint32_t>(rb_srgb.value)};
        // Full VS -> VPC linkage (tu_pipeline.cc:910-935, P0-1): emit up to 16 SP_VS_OUTPUT_REG & 8 SP_VS_VPC_DEST_REG
        // so pipelines with >8 VS outputs never truncate trailing outputs (such as [[position]]).
        if (link_ext) {
            const uint32_t eff_vs_out_cnt = pl.vs_out_count ? pl.vs_out_count : 1u;
            const uint32_t sp_out_cnt = link_ext->sp_out_reg_count
                ? link_ext->sp_out_reg_count
                : ((eff_vs_out_cnt + 1u) / 2u);
            const uint32_t sp_vpc_cnt = link_ext->sp_vpc_dst_count
                ? link_ext->sp_vpc_dst_count
                : ((eff_vs_out_cnt + 3u) / 4u);
            for (uint32_t i = 0; i < sp_out_cnt; ++i) {
                const auto out_r = A6XX_SP_VS_OUTPUT_REG(i, .dword = link_ext->vs_out_reg[i]);
                vpc_crb[vpc_crb_n++] = {out_r.reg, static_cast<uint32_t>(out_r.value)};
            }
            for (uint32_t i = 0; i < sp_vpc_cnt; ++i) {
                const auto dst_r = A6XX_SP_VS_VPC_DEST_REG(i, .dword = link_ext->vs_vpc_dst[i]);
                vpc_crb[vpc_crb_n++] = {dst_r.reg, static_cast<uint32_t>(dst_r.value)};
            }
        } else {
            for (uint32_t i = 0; i < 4u; ++i) {
                if (pl.vs_out_reg[i] != 0 || i == 0) {
                    const auto out_r = A6XX_SP_VS_OUTPUT_REG(i, .dword = pl.vs_out_reg[i]);
                    vpc_crb[vpc_crb_n++] = {out_r.reg, static_cast<uint32_t>(out_r.value)};
                }
                if (pl.vs_vpc_dst[i] != 0 || i == 0) {
                    const auto dst_r = A6XX_SP_VS_VPC_DEST_REG(i, .dword = pl.vs_vpc_dst[i]);
                    vpc_crb[vpc_crb_n++] = {dst_r.reg, static_cast<uint32_t>(dst_r.value)};
                }
            }
        }
        for (uint32_t i = 0; i < 8u; ++i) {
            // Mesa fd6_view.cc:555-558 & tu_clear_blit.cc:2063-2066 (#240.1):
            // SP_PS_MRT_REG must set .color_sint / .color_uint on pure integer MRTs.
            const auto sp_mrt = A6XX_SP_PS_MRT_REG(
                i,
                .color_format = mrt_active[i] ? mrt_hw_fmt[i] : FMT6_NONE,
                .color_sint = mrt_active[i] && is_pure_sint_format(mrts[i].pixel_format),
                .color_uint = mrt_active[i] && is_pure_uint_format(mrts[i].pixel_format),
            );
            vpc_crb[vpc_crb_n++] = {sp_mrt.reg, static_cast<uint32_t>(sp_mrt.value)};
        }
        st = writer.emit_context_reg_bunch(vpc_crb, vpc_crb_n);
        if (st != NM_EMIT_OK) return st;

        // 5a. Immutable PKT4 pipeline registers (100% disjoint from all non-PSO dynamic writers).
        const struct fd_reg_pair pipe_pkt4_imm[] = {
            ps_cntl1,
            ps_wave,
            sp_blend,
            sp_ps_mrt_cntl,
            rb_ps_mrt_cntl,
            sp_ps_out_mask,
            sp_ps_out_const_cntl,
            sp_ps_out_const_mask,
            rb_ps_out_mask,
            sp_ps_out_cntl,
            rb_ps_out_cntl,
            sp_lb_limit,
            rb_lb_limit,
            vpc_ps,
            vpc_rast_stream,
            vpc_rast_stream2,
            vpc_stereo,
            vpc_so,
            pc_stereo,
            pc_ps,
            vfd_stereo,
            gras_pt_mm,
            gras_pt_sz,
            gras_interp,
            rb_interp,
            rb_ps_in,
            rb_ps_sf,
            gras_lrz_ps_in,
            gras_lrz_ps_sf,
            rb_blend,
        };
        for (const auto &r : pipe_pkt4_imm) {
            if (r.reg == 0u) continue;  // NM_A7XX_ONLY / NM_A8XX_ONLY register absent on this chip
            st = writer.emit_reg32(r);
            if (st != NM_EMIT_OK) return st;
        }
    }

    if (emit_dynamic) {
        // 5b. Inline-only dynamic/shared pipeline registers (written by set_fs_prefetch, set_depth_bias,
        //     set_vertex_buffers, fill_mode, or S8-only late-Z override — NEVER in prebaked PSO SDS).
        const struct fd_reg_pair pipe_pkt4_dyn[] = {
            sp_init_tex,
            vpc_rast,
            vpc_ps_rast,
            pc_rast,
            gras_rast,
            gras_su,
            gras_cl,
            rb_z_plane,
            gras_z_plane,
            rb_render_pso,
            gras_render_pso,
            sp_render_pso,
        };
        for (const auto &r : pipe_pkt4_dyn) {
            if (r.reg == 0u) continue;  // NM_A8XX_ONLY register absent on this chip
            st = writer.emit_reg32(r);
            if (st != NM_EMIT_OK) return st;
        }
        if (!emit_immutable) {
            // Reset VFD_CNTL_0 inline for bufferless draws (VFD_CNTL_1..6 live in immutable PSO SDS).
            st = writer.emit_reg32(vfd0);
            if (st != NM_EMIT_OK) return st;
            if constexpr (CHIP >= A8XX) {
                st = writer.emit_reg32(pc_vs_in0);
                if (st != NM_EMIT_OK) return st;
            }
        }
    }

    if (!emit_immutable) {
        return NM_EMIT_OK;
    }

    // Contiguous PKT4: SP_REG_PROG_ID_0..3 (0xa9c8..0xa9cb)
    const uint32_t prog_ids[4] = {
        static_cast<uint32_t>(prog0.value),
        static_cast<uint32_t>(prog1.value),
        static_cast<uint32_t>(prog2.value),
        static_cast<uint32_t>(prog3.value),
    };
    st = writer.emit_pkt4(prog0.reg, prog_ids, 4);
    if (st != NM_EMIT_OK) return st;

    // Contiguous PKT4: VFD_CNTL_0..6 (legacy full inline) OR VFD_CNTL_1..6 (immutable SDS only,
    // keeping VFD_CNTL_0 inline so set_vertex_buffers is never clobbered at draw time).
    const uint32_t vfd_cntls[7] = {
        static_cast<uint32_t>(vfd0.value),
        static_cast<uint32_t>(vfd1.value),
        static_cast<uint32_t>(vfd2.value),
        static_cast<uint32_t>(vfd3.value),
        static_cast<uint32_t>(vfd4.value),
        static_cast<uint32_t>(vfd5.value),
        static_cast<uint32_t>(vfd6.value),
    };
    if (emit_dynamic) {
        st = writer.emit_pkt4(vfd0.reg, vfd_cntls, 7);
        if constexpr (CHIP >= A8XX) {
            if (st == NM_EMIT_OK) st = writer.emit_reg32(pc_vs_in0);
        }
    } else {
        st = writer.emit_pkt4(vfd1.reg, vfd_cntls + 1, 6);
    }
    if (st != NM_EMIT_OK) return st;

    // Contiguous PKT4: SP_PS_OUTPUT_REG(0..7) (0xa98e..0xa995) + per-MRT RB_MRT_CONTROL/BLEND_CONTROL.
    // Always emit all 8 MRT slots (even on depth-only or single-MRT PSOs) so switching from Multi-MRT
    // to a 1-MRT or depth-only PSO never leaks stale MRT1..7 state (#237.2).
    uint32_t sp_out_vals[8]{};
    uint32_t sp_out0_reg = 0u;
    for (uint32_t i = 0; i < 8u; ++i) {
        const bool sp_out_active = sp_rt_active(i);
        const auto sp_out = A6XX_SP_PS_OUTPUT_REG(
            i,
            .regid = sp_out_active ? mrts[i].ps_output_regid : 0xFCu,
            .half_precision = sp_out_active && (mrts[i].ps_output_half != 0u),
        );
        if (i == 0u) sp_out0_reg = sp_out.reg;
        sp_out_vals[i] = static_cast<uint32_t>(sp_out.value);
    }
    st = writer.emit_pkt4(sp_out0_reg, sp_out_vals, 8);
    if (st != NM_EMIT_OK) return st;

    // A8XX moves the blend enables and the colour write mask into SP too: SP_MRT_BLEND_CNTL[i]
    // (Turnip tu6_emit_blend<A8XX>), written for all 8 slots like RB_MRT_CONTROL.
    uint32_t sp_mrt_blend_vals[8]{};
    uint32_t sp_mrt_blend0_reg = 0u;
    for (uint32_t i = 0; i < 8u; ++i) {
        const bool bl = mrt_active[i] && !logic_op_en && (mrts[i].blend_enable != 0u);
        const bool rop_en = mrt_active[i] && mrt_logic_ok[i];
        if constexpr (CHIP >= A8XX) {
            const auto sp_mrt_blend = SP_MRT_BLEND_CNTL_REG(
                CHIP, i,
                .color_blend_en = bl,
                .alpha_blend_en = bl,
                .component_write_mask = mrt_active[i] ? (mrts[i].color_write_mask & 0xFu) : 0u,
            );
            if (i == 0u) sp_mrt_blend0_reg = sp_mrt_blend.reg;
            sp_mrt_blend_vals[i] = static_cast<uint32_t>(sp_mrt_blend.value);
        }
        const auto rb_cntl = A6XX_RB_MRT_CONTROL(
            i,
            .color_blend_en = bl,
            .alpha_blend_en = bl,
            .rop_enable = rop_en,
            .rop_code = rop_en ? logic_rop : ROP_COPY,
            .component_enable = mrt_active[i] ? (mrts[i].color_write_mask & 0xFu) : 0u,
        );
        if (bl) {
            const auto rb_bl = A6XX_RB_MRT_BLEND_CONTROL(
                i,
                .rgb_src_factor = map_blend_factor(mrts[i].src_rgb_factor),
                .rgb_blend_opcode = map_blend_op(mrts[i].rgb_blend_op),
                .rgb_dest_factor = map_blend_factor(mrts[i].dst_rgb_factor),
                .alpha_src_factor = map_blend_factor(mrts[i].src_alpha_factor),
                .alpha_blend_opcode = map_blend_op(mrts[i].alpha_blend_op),
                .alpha_dest_factor = map_blend_factor(mrts[i].dst_alpha_factor),
            );
            const uint32_t pair[2] = {
                static_cast<uint32_t>(rb_cntl.value),
                static_cast<uint32_t>(rb_bl.value),
            };
            st = writer.emit_pkt4(rb_cntl.reg, pair, 2);
        } else {
            st = writer.emit_reg32(rb_cntl);
        }
        if (st != NM_EMIT_OK) return st;
    }
    if constexpr (CHIP >= A8XX) {
        st = writer.emit_pkt4(sp_mrt_blend0_reg, sp_mrt_blend_vals, 8);
        if (st != NM_EMIT_OK) return st;
    } else {
        (void)sp_mrt_blend0_reg;
        (void)sp_mrt_blend_vals;
    }

    // Contiguous PKT4: VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(0..3) (0x9212..0x9215).
    // Match golden 07_api_boundary__pid2909__sub1.txt:3154-3157 & tu_shader.cc:2491-2505 (#203.3, P0-1).
    uint32_t lm_vals[4]{};
    uint32_t lm0_reg = 0u;
    for (uint32_t i = 0; i < 4u; ++i) {
        uint32_t disable_mask = 0xFFFFFFFFu;
        if (link_ext && (link_ext->flags & NM_LINK_FLAG_HAS_VARMASK) != 0u) {
            disable_mask = ~link_ext->varmask[i];
        } else {
            const uint32_t base_comp = i * 32u;
            uint32_t enable_mask = 0u;
            if (pl.num_nonpos_var > base_comp) {
                const uint32_t rem = pl.num_nonpos_var - base_comp;
                enable_mask = (rem >= 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            }
            disable_mask = ~enable_mask;
        }
        const auto lm_dis = VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, i, .dword = disable_mask);
        if (i == 0u) lm0_reg = lm_dis.reg;
        lm_vals[i] = static_cast<uint32_t>(lm_dis.value);
    }
    st = writer.emit_pkt4(lm0_reg, lm_vals, 4);
    if (st != NM_EMIT_OK) return st;

    // Contiguous PKT4: VPC_VARYING_INTERP_MODE[0..7] (0x9200..0x9207) & REPLACE_MODE[0..7] (0x9208..0x920f).
    uint32_t interp_vals[8]{};
    uint32_t repl_vals[8]{};
    uint32_t interp0_reg = 0u;
    uint32_t repl0_reg = 0u;
    for (uint32_t i = 0; i < 8u; ++i) {
        const auto interp = VPC_VARYING_INTERP_MODE_MODE(
            CHIP, i, .dword = link_ext ? link_ext->vpc_interp_mode[i] : 0u);
        const auto repl = VPC_VARYING_REPLACE_MODE_MODE(
            CHIP, i, .dword = link_ext ? link_ext->vpc_ps_repl_mode[i] : 0u);
        if (i == 0u) {
            interp0_reg = interp.reg;
            repl0_reg = repl.reg;
        }
        interp_vals[i] = static_cast<uint32_t>(interp.value);
        repl_vals[i] = static_cast<uint32_t>(repl.value);
    }
    st = writer.emit_pkt4(interp0_reg, interp_vals, 8);
    if (st != NM_EMIT_OK) return st;
    return writer.emit_pkt4(repl0_reg, repl_vals, 8);
}

NmEmitStatus emit_render_pipeline_state_impl(IbWriter &writer, const NmRenderPipelinePayload &pl,
                                             const NmRenderPipelineMrtExtPayload *mrt_ext,
                                             const NmRenderPipelineLinkageExtPayload *link_ext,
                                             const NmRenderPipelineExt2Payload *ext2,
                                             bool emit_immutable,
                                             bool emit_dynamic,
                                             bool binning_only = false) {
    return NM_CHIP_DISPATCH(writer, emit_render_pipeline_state_impl_for, writer, pl, mrt_ext, link_ext, ext2, emit_immutable, emit_dynamic, binning_only);
}

} // namespace

NmEmitStatus emit_render_pipeline_state(IbWriter &writer, const NmRenderPipelinePayload &pl,
                                        const NmRenderPipelineMrtExtPayload *mrt_ext,
                                        const NmRenderPipelineLinkageExtPayload *link_ext,
                                        const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_impl(writer, pl, mrt_ext, link_ext, ext2, true, true);
}

NmEmitStatus emit_render_pipeline_state_immutable(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_impl(writer, pl, mrt_ext, link_ext, ext2, true, false);
}

NmEmitStatus emit_render_pipeline_state_dynamic(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    bool binning_only) {
    return emit_render_pipeline_state_impl(writer, pl, mrt_ext, link_ext, ext2, false, true, binning_only);
}

namespace {

template <chip CHIP>
static NmEmitStatus emit_render_pipeline_state_binning_impl_for(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    bool emit_immutable,
    bool emit_dynamic) {
    // A740 SP_VS_BASE requires 128-byte (icache block) alignment (`tu_shader.cc:1892`).
    if (pl.vs_va == 0 || (pl.vs_va & 0x7Fu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (pl.vs_constlen_vec4s > 512u ||
        pl.vs_full_regs > 63u || pl.vs_half_regs > 63u || pl.vs_branchstack > NM_MAX_BRANCHSTACK_HW ||
        pl.vpc_stride > 128u || pl.vs_out_count > 32u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t eff_vs_out_cnt_chk = pl.vs_out_count ? pl.vs_out_count : 1u;
    const uint32_t min_sp_out_regs = (eff_vs_out_cnt_chk + 1u) / 2u;
    const uint32_t min_sp_vpc_regs = (eff_vs_out_cnt_chk + 3u) / 4u;
    if (link_ext) {
        if (link_ext->sp_out_reg_count > 16u || link_ext->sp_vpc_dst_count > 8u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if ((link_ext->sp_out_reg_count != 0u && link_ext->sp_out_reg_count < min_sp_out_regs) ||
            (link_ext->sp_vpc_dst_count != 0u && link_ext->sp_vpc_dst_count < min_sp_vpc_regs)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    } else if (pl.vs_out_count > 8u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    auto validate_pvtmem = [](uint64_t va, uint32_t per_item, uint32_t total_sp) -> bool {
        if (va == 0ULL && per_item == 0u && total_sp == 0u) return true;
        if (va == 0ULL || per_item == 0u || total_sp == 0u) return false;
        if ((per_item & 0x1FFu) != 0u || (total_sp & 0xFFFu) != 0u) return false;
        if ((per_item >> 9u) > 0xFFu || (total_sp >> 12u) > 0x3FFFFu || (total_sp >> 11u) > 0x7FFFFu) {
            return false;
        }
        return true;
    };
    if (ext2) {
        if (!validate_pvtmem(ext2->vs_pvtmem_va, ext2->vs_pvtmem_size_per_item, ext2->vs_pvtmem_total_size)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ext2->clip_mask > 0xFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ext2->vs_driver_param_dwords > 0u && ext2->vs_driver_param_offset_vec4 >= 512u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }

    auto valid_regid = [](uint32_t r) -> bool {
        return r != 0xFCu && r <= 0xFFu;
    };
    auto sanitize_out_regid = [](uint32_t r) -> uint32_t {
        return (r <= 0x1FFu && (r & 0xFFu) != 0xFCu) ? (r & 0xFFu) : 0xFCu;
    };
    auto sanitize_loc = [](uint32_t loc) -> uint32_t {
        return (loc <= 0xFFu) ? loc : 255u;
    };

    const uint32_t fs_depth_regid = (mrt_ext && mrt_ext->fs_depth_regid <= 0xFFu) ? mrt_ext->fs_depth_regid : 0xFCu;
    const uint32_t fs_smask_regid = (mrt_ext && mrt_ext->fs_smask_regid <= 0xFFu) ? mrt_ext->fs_smask_regid : 0xFCu;
    const uint32_t stencilref_regid = link_ext ? sanitize_out_regid(link_ext->fs_stencilref_regid) : 0xFCu;
    const uint32_t layer_loc = link_ext ? sanitize_loc(link_ext->layer_loc) : 255u;
    const uint32_t viewport_loc = link_ext ? sanitize_loc(link_ext->viewport_loc) : 255u;

    const auto sp_mode = A6XX_SP_MODE_CNTL(.constant_demotion_enable = true, .isammode = ISAMMODE_GL);
    // Strictly disable FS state updates & FS execution inside BINNING_PASS (Mesa tu_cmd_buffer.cc:1180-1195).
    const auto sp_upd = SP_UPDATE_CNTL(
        CHIP,
        .vs_state = true, .hs_state = true, .ds_state = true, .gs_state = true,
        .fs_state = false, .gfx_uav = true,
    );

    const auto vs_cntl0 = A6XX_SP_VS_CNTL_0(
        .threadmode = MULTI,
        .halfregfootprint = pl.vs_half_regs,
        .fullregfootprint = pl.vs_full_regs,
        .branchstack = pl.vs_branchstack,
        .mergedregs = true,
        .earlypreamble = (pl.vs_flags & 1u) != 0,
    );
    const auto vs_cfg = A6XX_SP_VS_CONFIG(
        .bindless_tex = true,
        .bindless_samp = true,
        .bindless_uav = true,
        .bindless_ubo = true,
        .enabled = true,
    );
    const uint32_t aligned_vs_cl = (pl.vs_constlen_vec4s + 3u) & ~3u;
    const uint32_t eff_vs_constlen = (aligned_vs_cl < 8u) ? 8u : aligned_vs_cl;
    const auto vs_ccfg = SP_VS_CONST_CONFIG(CHIP, .constlen = eff_vs_constlen, .enabled = true);
    const auto vs_isz = A6XX_SP_VS_INSTR_SIZE(.sp_vs_instr_size = pl.vs_instrlen ? pl.vs_instrlen : 1u);
    const auto vs_pc = A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(.sp_vs_program_counter_offset = 0);
    const auto vs_base = pack_A6XX_SP_VS_BASE({.qword = pl.vs_va});
    const auto vs_out_cntl = A6XX_SP_VS_OUTPUT_CNTL(.out = pl.vs_out_count ? pl.vs_out_count : 1u);
    const uint64_t vs_pvt_va = ext2 ? ext2->vs_pvtmem_va : 0ULL;
    const uint32_t vs_pvt_item = ext2 ? ext2->vs_pvtmem_size_per_item : 0u;
    const uint32_t vs_pvt_sp = ext2 ? ext2->vs_pvtmem_total_size : 0u;
    const bool vs_pvt_wave = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_VS_PVT_PER_WAVE) != 0u);
    const auto vs_pvt_param = A6XX_SP_VS_PVT_MEM_PARAM(.memsizeperitem = vs_pvt_item, .hwstacksizeperthread = 0);
    const auto vs_pvt_base = pack_A6XX_SP_VS_PVT_MEM_BASE({.qword = vs_pvt_va});
    const auto vs_pvt_size = A6XX_SP_VS_PVT_MEM_SIZE(.totalpvtmemsize = vs_pvt_sp, .perwavememlayout = vs_pvt_wave);
    const auto vs_pvt_off = A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = vs_pvt_sp);

    const auto hs_cfg = A6XX_SP_HS_CONFIG(.enabled = false);
    const auto ds_cfg = A6XX_SP_DS_CONFIG(.enabled = false);
    const auto gs_cfg = A6XX_SP_GS_CONFIG(.enabled = false);
    const auto ps_cfg = A6XX_SP_PS_CONFIG(.enabled = false);
    const auto hs_ccfg = SP_HS_CONST_CONFIG(CHIP, .dword = 0u);
    const auto ds_ccfg = SP_DS_CONST_CONFIG(CHIP, .dword = 0u);
    const auto gs_ccfg = SP_GS_CONST_CONFIG(CHIP, .dword = 0u);
    const auto ps_ccfg = SP_PS_CONST_CONFIG(CHIP, .constlen = 4u, .enabled = false);
    const auto vs_vgs = SP_VS_VGS_CNTL(CHIP, .dword = 0u);

    const uint32_t vpc_stride = pl.vpc_stride ? pl.vpc_stride : 4u;
    const auto vpc_vs = VPC_VS_CNTL(
        CHIP,
        .stride_in_vpc = vpc_stride,
        .positionloc = pl.pos_loc,
        .psizeloc = pl.psize_loc,
        .extrapos = 0,
    );
    const uint32_t clip_mask = ext2 ? (ext2->clip_mask & 0xFFu) : 0u;
    const uint32_t clip0_loc = ext2 ? sanitize_loc(ext2->clip_dist_03_loc) : 255u;
    const uint32_t clip1_loc = ext2 ? sanitize_loc(ext2->clip_dist_47_loc) : 255u;
    const bool has_psize = ext2
        ? (((ext2->ext2_flags & NM_EXT2_FLAG_HAS_PSIZE) != 0u) || pl.psize_loc != 255u)
        : (link_ext ? (pl.psize_loc != 255u) : (pl.psize_loc != 255u && pl.psize_loc != 0u));
    const enum a6xx_polygon_mode poly_mode =
        (pl.fill_mode == 1u) ? POLYMODE6_LINES : POLYMODE6_TRIANGLES;
    const bool rast_discard = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_RASTER_DISCARD) != 0u);
    const auto vpc_clip = VPC_VS_CLIP_CULL_CNTL(
        CHIP, .clip_mask = clip_mask, .clip_dist_03_loc = clip0_loc, .clip_dist_47_loc = clip1_loc);
    // The *_V2 VPC copies are gone on A8XX (Turnip: `if (CHIP <= A7XX)`).
    const auto vpc_clip2 = NM_A7XX_ONLY(
        CHIP, VPC_VS_CLIP_CULL_CNTL_V2, .clip_mask = clip_mask, .clip_dist_03_loc = clip0_loc,
        .clip_dist_47_loc = clip1_loc);
    const auto gras_clip = GRAS_CL_VS_CLIP_CULL_DISTANCE(
        CHIP, .clip_mask = clip_mask, .cull_mask = 0u);
    const auto vpc_siv = VPC_VS_SIV_CNTL(CHIP, .layerloc = layer_loc, .viewloc = viewport_loc, .shadingrateloc = 255);
    const auto vpc_siv2 = NM_A7XX_ONLY(CHIP, VPC_VS_SIV_CNTL_V2, .layerloc = layer_loc, .viewloc = viewport_loc,
                                       .shadingrateloc = 255);
    const auto gras_siv = GRAS_SU_VS_SIV_CNTL(
        CHIP, .writes_layer = (layer_loc != 255u), .writes_view = (viewport_loc != 255u));
    const auto vpc_rast = VPC_RAST_CNTL(CHIP, .mode = poly_mode);
    const auto vpc_ps_rast = VPC_PS_RAST_CNTL(CHIP, .mode = poly_mode);
    const auto vpc_rast_stream = VPC_RAST_STREAM_CNTL(CHIP, .discard = rast_discard);
    const auto vpc_rast_stream2 = NM_A7XX_ONLY(CHIP, VPC_RAST_STREAM_CNTL_V2, .discard = rast_discard);
    const auto vpc_stereo = VPC_STEREO_RENDERING_CNTL(CHIP, .disablemultipos = true, .views = 1);

    const auto pc_vs = PC_VS_CNTL(
        CHIP,
        .stride_in_vpc = vpc_stride,
        .psize = has_psize,
        .layer = (layer_loc != 255u),
        .view = (viewport_loc != 255u),
        .clip_mask = clip_mask,
    );
    const auto pc_rast = PC_DGEN_RAST_CNTL(CHIP, .mode = poly_mode);
    const auto gras_rast = NM_A8XX_ONLY(CHIP, GRAS_RAST_CNTL, .mode = poly_mode);
    const auto pc_stereo = PC_STEREO_RENDERING_CNTL(CHIP, .disablemultipos = true, .views = 1);

    const auto vfd0 = A6XX_VFD_CNTL_0(.fetch_cnt = 0, .decode_cnt = 0);
    const auto pc_vs_in0 = NM_A8XX_ONLY(CHIP, PC_VS_INPUT_CNTL, .instr_cnt = 0u,
                                        .sideband_cnt = a8xx_vs_sideband_cnt(pl));
    const auto vfd1 = A6XX_VFD_CNTL_1(
        .regid4vtx = pl.vfd_vertex_regid,
        .regid4inst = pl.vfd_instance_regid,
        .regid4primid = 0xFC,
        .regid4viewid = 0xFC,
    );
    const auto vfd2 = A6XX_VFD_CNTL_2(.regid_hsrelpatchid = 0xFC, .regid_invocationid = 0xFC);
    const auto vfd3 = A6XX_VFD_CNTL_3(.regid_dsprimid = 0xFC, .regid_dsrelpatchid = 0xFC, .regid_tessx = 0xFC, .regid_tessy = 0xFC);
    const auto vfd4 = A6XX_VFD_CNTL_4(.regid_dsviewid = 0xFC);
    const auto vfd5 = A6XX_VFD_CNTL_5(.regid_gsheader = 0xFC, .regid_gsviewid = 0xFC);
    const auto vfd6 = A6XX_VFD_CNTL_6(.primid4psen = false);
    const auto vfd_stereo = A6XX_VFD_STEREO_RENDERING_CNTL(.disablemultipos = true, .views = 1);

    const auto gras_su = GRAS_SU_CNTL(
        CHIP,
        .cull_front = (pl.cull_mode == NM_CULL_FRONT),
        .cull_back = (pl.cull_mode == NM_CULL_BACK),
        .front_cw = (pl.front_facing_cw != 0),
        .linehalfwidth = 0.5f,
        .line_mode = RECTANGULAR,
    );
    const auto gras_pt_mm = GRAS_SU_POINT_MINMAX(CHIP, .min = 0.0625f, .max = 4092.0f);
    const auto gras_pt_sz = GRAS_SU_POINT_SIZE(CHIP, .gras_su_point_size = 1.0f);
    const bool neg1_to_1 = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_DEPTH_CLIP_NEG1_TO_1) != 0u);
    const auto gras_cl = GRAS_CL_CNTL(
        CHIP,
        .z_clamp_enable = true,
        .zero_gb_scale_z = !neg1_to_1,
        .vp_clip_code_ignore = true,
    );
    const bool force_late_z =
        (link_ext && (link_ext->flags & (NM_LINK_FLAG_FORCE_LATE_Z | NM_LINK_FLAG_FS_HAS_KILL)) != 0u) ||
        valid_regid(fs_depth_regid) || valid_regid(fs_smask_regid) || valid_regid(stencilref_regid) ||
        (ext2 && (ext2->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u);
    const auto rb_z_plane = A6XX_RB_DEPTH_PLANE_CNTL(
        .z_mode = force_late_z ? A6XX_LATE_Z : A6XX_EARLY_Z);
    const auto gras_z_plane = GRAS_SU_DEPTH_PLANE_CNTL(
        CHIP, .z_mode = force_late_z ? A6XX_LATE_Z : A6XX_EARLY_Z);

    NmEmitStatus st = NM_EMIT_OK;
    if (emit_dynamic) {
        // 1. VS-only program config CRB (FS disabled, fs_state=0; zero SP_PS_CNTL_0 / SP_PS_BASE).
        // Emitted inline even with binning SDS so CP_LOAD_STATE6_GEOM sees the new VS constlen immediately.
        const std::pair<uint32_t, uint32_t> prog_cfg_crb[] = {
            {sp_mode.reg, static_cast<uint32_t>(sp_mode.value)},
            {sp_upd.reg, static_cast<uint32_t>(sp_upd.value)},
            {vs_ccfg.reg, static_cast<uint32_t>(vs_ccfg.value)},
            {hs_ccfg.reg, static_cast<uint32_t>(hs_ccfg.value)},
            {ds_ccfg.reg, static_cast<uint32_t>(ds_ccfg.value)},
            {gs_ccfg.reg, static_cast<uint32_t>(gs_ccfg.value)},
            {ps_ccfg.reg, static_cast<uint32_t>(ps_ccfg.value)},
            {vs_cfg.reg, static_cast<uint32_t>(vs_cfg.value)},
            {hs_cfg.reg, static_cast<uint32_t>(hs_cfg.value)},
            {ds_cfg.reg, static_cast<uint32_t>(ds_cfg.value)},
            {gs_cfg.reg, static_cast<uint32_t>(gs_cfg.value)},
            {ps_cfg.reg, static_cast<uint32_t>(ps_cfg.value)},
        };
        st = writer.emit_context_reg_bunch(prog_cfg_crb, sizeof(prog_cfg_crb) / sizeof(prog_cfg_crb[0]));
        if (st != NM_EMIT_OK) return st;

        // 4. Geometry / primitive / LRZ depth-plane PKT4 registers.
        const struct fd_reg_pair bin_pkt4[] = {
            vpc_rast,
            vpc_ps_rast,
            pc_rast,
            gras_rast,
            vpc_rast_stream,
            vpc_rast_stream2,
            vpc_stereo,
            pc_stereo,
            vfd_stereo,
            gras_su,
            gras_cl,
            gras_pt_mm,
            gras_pt_sz,
            rb_z_plane,
            gras_z_plane,
        };
        for (const auto &r : bin_pkt4) {
            if (r.reg == 0u) continue;  // NM_A7XX_ONLY / NM_A8XX_ONLY register absent on this chip
            st = writer.emit_reg32(r);
            if (st != NM_EMIT_OK) return st;
        }
        if (!emit_immutable) {
            // Reset VFD_CNTL_0 inline for bufferless draws (VFD_CNTL_1..6 live in binning SDS).
            st = writer.emit_reg32(vfd0);
            if (st != NM_EMIT_OK) return st;
            if constexpr (CHIP >= A8XX) {
                st = writer.emit_reg32(pc_vs_in0);
                if (st != NM_EMIT_OK) return st;
            }
        }
    }

    if (!emit_immutable) {
        return NM_EMIT_OK;
    }

    // 2. VS shader state CRB (no FS shader state CRB in BINNING_PASS).
    const std::pair<uint32_t, uint32_t> xs_vs_crb[] = {
        {vs_cntl0.reg, static_cast<uint32_t>(vs_cntl0.value)},
        {vs_isz.reg, static_cast<uint32_t>(vs_isz.value)},
        {vs_pc.reg, static_cast<uint32_t>(vs_pc.value)},
        {vs_base.reg, static_cast<uint32_t>(vs_base.value & 0xFFFFFFFFu)},
        {vs_base.reg + 1, static_cast<uint32_t>((vs_base.value >> 32) & 0xFFFFFFFFu)},
        {vs_pvt_param.reg, static_cast<uint32_t>(vs_pvt_param.value)},
        {vs_pvt_base.reg, static_cast<uint32_t>(vs_pvt_base.value & 0xFFFFFFFFu)},
        {vs_pvt_base.reg + 1, static_cast<uint32_t>((vs_pvt_base.value >> 32) & 0xFFFFFFFFu)},
        {vs_pvt_size.reg, static_cast<uint32_t>(vs_pvt_size.value)},
        {vs_pvt_off.reg, static_cast<uint32_t>(vs_pvt_off.value)},
        {vs_vgs.reg, static_cast<uint32_t>(vs_vgs.value)},
    };
    st = writer.emit_context_reg_bunch(xs_vs_crb, sizeof(xs_vs_crb) / sizeof(xs_vs_crb[0]));
    if (st != NM_EMIT_OK) return st;

    // 3. VS/VPC/PC/GRAS linkage CRB (max 9 + 16 + 8 = 33 entries).
    std::pair<uint32_t, uint32_t> vpc_crb[40];
    size_t vpc_crb_n = 0;
    vpc_crb[vpc_crb_n++] = {vs_out_cntl.reg, static_cast<uint32_t>(vs_out_cntl.value)};
    vpc_crb[vpc_crb_n++] = {vpc_vs.reg, static_cast<uint32_t>(vpc_vs.value)};
    vpc_crb[vpc_crb_n++] = {vpc_clip.reg, static_cast<uint32_t>(vpc_clip.value)};
    if constexpr (CHIP <= A7XX) {
        vpc_crb[vpc_crb_n++] = {vpc_clip2.reg, static_cast<uint32_t>(vpc_clip2.value)};
    }
    vpc_crb[vpc_crb_n++] = {gras_clip.reg, static_cast<uint32_t>(gras_clip.value)};
    vpc_crb[vpc_crb_n++] = {vpc_siv.reg, static_cast<uint32_t>(vpc_siv.value)};
    if constexpr (CHIP <= A7XX) {
        vpc_crb[vpc_crb_n++] = {vpc_siv2.reg, static_cast<uint32_t>(vpc_siv2.value)};
    }
    vpc_crb[vpc_crb_n++] = {gras_siv.reg, static_cast<uint32_t>(gras_siv.value)};
    vpc_crb[vpc_crb_n++] = {pc_vs.reg, static_cast<uint32_t>(pc_vs.value)};
    if (link_ext) {
        const uint32_t eff_vs_out_cnt = pl.vs_out_count ? pl.vs_out_count : 1u;
        const uint32_t sp_out_cnt = link_ext->sp_out_reg_count
            ? link_ext->sp_out_reg_count
            : ((eff_vs_out_cnt + 1u) / 2u);
        const uint32_t sp_vpc_cnt = link_ext->sp_vpc_dst_count
            ? link_ext->sp_vpc_dst_count
            : ((eff_vs_out_cnt + 3u) / 4u);
        for (uint32_t i = 0; i < sp_out_cnt; ++i) {
            const auto out_r = A6XX_SP_VS_OUTPUT_REG(i, .dword = link_ext->vs_out_reg[i]);
            vpc_crb[vpc_crb_n++] = {out_r.reg, static_cast<uint32_t>(out_r.value)};
        }
        for (uint32_t i = 0; i < sp_vpc_cnt; ++i) {
            const auto dst_r = A6XX_SP_VS_VPC_DEST_REG(i, .dword = link_ext->vs_vpc_dst[i]);
            vpc_crb[vpc_crb_n++] = {dst_r.reg, static_cast<uint32_t>(dst_r.value)};
        }
    } else {
        for (uint32_t i = 0; i < 4u; ++i) {
            if (pl.vs_out_reg[i] != 0 || i == 0) {
                const auto out_r = A6XX_SP_VS_OUTPUT_REG(i, .dword = pl.vs_out_reg[i]);
                vpc_crb[vpc_crb_n++] = {out_r.reg, static_cast<uint32_t>(out_r.value)};
            }
            if (pl.vs_vpc_dst[i] != 0 || i == 0) {
                const auto dst_r = A6XX_SP_VS_VPC_DEST_REG(i, .dword = pl.vs_vpc_dst[i]);
                vpc_crb[vpc_crb_n++] = {dst_r.reg, static_cast<uint32_t>(dst_r.value)};
            }
        }
    }
    st = writer.emit_context_reg_bunch(vpc_crb, vpc_crb_n);
    if (st != NM_EMIT_OK) return st;

    // 4b. Clear SP_REG_PROG_ID_0..3 (0xa9c8..0xa9cb) to 0xFC so stale FS sysval GPR slots never leak.
    const auto prog0 = SP_REG_PROG_ID_0(CHIP, .faceregid = 0xFC, .sampleid = 0xFC, .samplemask = 0xFC, .centerrhw = 0xFC);
    const auto prog1 = SP_REG_PROG_ID_1(CHIP, .ij_persp_pixel = 0xFC, .ij_linear_pixel = 0xFC,
                                        .ij_persp_centroid = 0xFC, .ij_linear_centroid = 0xFC);
    const auto prog2 = SP_REG_PROG_ID_2(CHIP, .ij_persp_sample = 0xFC, .ij_linear_sample = 0xFC,
                                        .xycoordregid = 0xFC, .zwcoordregid = 0xFC);
    const auto prog3 = SP_REG_PROG_ID_3(CHIP, .linelengthregid = 0xFC, .foveationqualityregid = 0xFC);
    const uint32_t prog_ids[4] = {
        static_cast<uint32_t>(prog0.value),
        static_cast<uint32_t>(prog1.value),
        static_cast<uint32_t>(prog2.value),
        static_cast<uint32_t>(prog3.value),
    };
    st = writer.emit_pkt4(prog0.reg, prog_ids, 4);
    if (st != NM_EMIT_OK) return st;

    // 5. Contiguous PKT4: VFD_CNTL_0..6 (full inline) or VFD_CNTL_1..6 (immutable binning SDS).
    const uint32_t vfd_cntls[7] = {
        static_cast<uint32_t>(vfd0.value),
        static_cast<uint32_t>(vfd1.value),
        static_cast<uint32_t>(vfd2.value),
        static_cast<uint32_t>(vfd3.value),
        static_cast<uint32_t>(vfd4.value),
        static_cast<uint32_t>(vfd5.value),
        static_cast<uint32_t>(vfd6.value),
    };
    if (emit_dynamic) {
        st = writer.emit_pkt4(vfd0.reg, vfd_cntls, 7);
        if constexpr (CHIP >= A8XX) {
            if (st == NM_EMIT_OK) st = writer.emit_reg32(pc_vs_in0);
        }
        return st;
    }
    return writer.emit_pkt4(vfd1.reg, vfd_cntls + 1, 6);
}

NmEmitStatus emit_render_pipeline_state_binning_impl(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    bool emit_immutable,
    bool emit_dynamic) {
    return NM_CHIP_DISPATCH(writer, emit_render_pipeline_state_binning_impl_for, writer, pl, mrt_ext, link_ext, ext2, emit_immutable, emit_dynamic);
}

} // namespace

NmEmitStatus emit_render_pipeline_state_binning_vs_only(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_binning_impl(writer, pl, mrt_ext, link_ext, ext2, true, true);
}

NmEmitStatus emit_render_pipeline_state_binning_immutable(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_binning_impl(writer, pl, mrt_ext, link_ext, ext2, true, false);
}

NmEmitStatus emit_render_pipeline_state_binning_dynamic(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_binning_impl(writer, pl, mrt_ext, link_ext, ext2, false, true);
}

namespace {

// Exact Mesa freedreno_guardband.h: fd_calc_guardband(offset, scale, false) for A4xx+/A740.
// Computes the largest 3.6 floating-point GRAS_CL_GUARDBAND_CLIP_ADJ field (0..511) whose
// NDC range [-gb_adj, +gb_adj] maps within Adreno's 16-bit signed GRAS bounds [-32768, 32767].
uint32_t calc_guardband_a740(float offset, float scale) {
    constexpr uint32_t kMaxGb = 0x1ffu;
    constexpr float kGbMin = -32768.0f;
    constexpr float kGbMax = 32767.0f;

    if (!std::isfinite(offset) || !std::isfinite(scale)) {
        return kMaxGb;
    }
    const float abs_scale = std::fabs(scale);
    if (!(abs_scale > 0.0f)) {
        return kMaxGb;
    }
    const float gb_min_ndc = (kGbMin - offset) / abs_scale;
    const float gb_max_ndc = (kGbMax - offset) / abs_scale;
    const float gb_adj = std::fmin(-gb_min_ndc, gb_max_ndc);

    if (!(gb_adj >= 1.0f) || std::isinf(gb_adj)) {
        return kMaxGb;
    }

    int gb_adj_exp = 0;
    const float gb_adj_mantissa = std::frexp(gb_adj, &gb_adj_exp);
    if (gb_adj_exp <= 0 || gb_adj_exp > 8) {
        return kMaxGb;
    }

    const uint32_t exp_bits = static_cast<uint32_t>(gb_adj_exp - 1);
    const uint32_t mant_bits = static_cast<uint32_t>(std::trunc(gb_adj_mantissa * 128.0f)) - 64u;
    return (exp_bits << 6u) | mant_bits;
}

} // namespace

// Phase 3 Layer 5: Multi-Viewport + Multi-Scissor (1..16) matching golden silicon capture
// `07_api_boundary__pid2909__sub3.txt:3340-3545` and Mesa `tu6_emit_viewport` + `tu6_emit_scissor`:
//   1. Single CP_CONTEXT_REG_BUNCH: GRAS_CL_VIEWPORT[idx] + GRAS_SC_VIEWPORT_SCISSOR[idx]
//      + GRAS_CL_VIEWPORT_ZCLAMP[idx] + RB_VIEWPORT_ZCLAMP_{MIN,MAX} + GRAS_CL_GUARDBAND_CLIP_ADJ
//   2. Contiguous PKT4 (or per-slot PKT4): GRAS_SC_SCREEN_SCISSOR[idx].{TL,BR}
template <chip CHIP>
static NmEmitStatus emit_viewports_scissors_state_for(IbWriter &writer, const NmViewportScissorPayload *pls,
                                           uint32_t count, uint32_t max_rt_w, uint32_t max_rt_h) {
    if (!pls || count == 0u || count > 16u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    // Fast path for the dominant single-viewport case: single pass, no 1.5 KiB stack bunch array,
    // and one pre-validated register-word append (bit-identical to the general loop below).
    if (__builtin_expect(count == 1u, 1)) {
        const auto &pl = pls[0];
        if (__builtin_expect(
                pl.viewport_index >= 16u ||
                !std::isfinite(pl.origin_x) || !std::isfinite(pl.origin_y) ||
                !std::isfinite(pl.width) || !std::isfinite(pl.height) ||
                !std::isfinite(pl.znear) || !std::isfinite(pl.zfar),
                0)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const bool empty_scissor = (pl.scissor_w == 0u || pl.scissor_h == 0u);
        uint32_t sx0 = 1u, sy0 = 1u, sx1 = 0u, sy1 = 0u;
        if (!empty_scissor) {
            const uint64_t sx1_64 = static_cast<uint64_t>(pl.scissor_x) + pl.scissor_w - 1u;
            const uint64_t sy1_64 = static_cast<uint64_t>(pl.scissor_y) + pl.scissor_h - 1u;
            if (__builtin_expect(
                    pl.scissor_x > 0x3FFFu || pl.scissor_y > 0x3FFFu || sx1_64 > 0x3FFFu || sy1_64 > 0x3FFFu,
                    0)) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (max_rt_w > 0u && max_rt_h > 0u) {
                if (__builtin_expect(
                        static_cast<uint64_t>(pl.scissor_x) + pl.scissor_w > max_rt_w ||
                        static_cast<uint64_t>(pl.scissor_y) + pl.scissor_h > max_rt_h,
                        0)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
            }
            sx0 = pl.scissor_x;
            sy0 = pl.scissor_y;
            sx1 = static_cast<uint32_t>(sx1_64);
            sy1 = static_cast<uint32_t>(sy1_64);
        }
        const uint32_t idx = pl.viewport_index;
        const float xscale = pl.width * 0.5f;
        const float xoffset = pl.origin_x + xscale;
        const float yscale = -pl.height * 0.5f;
        const float yoffset = pl.origin_y + pl.height * 0.5f;
        const bool empty_vp = (pl.width == 0.0f || pl.height == 0.0f);
        uint32_t gbh = 511u;
        uint32_t gbv = 511u;
        const float zmin = std::min(pl.znear, pl.zfar);
        const float zmax = std::max(pl.znear, pl.zfar);
        float rb_zmin = 0.0f;
        float rb_zmax = 1.0f;
        uint32_t tl_x = 1u, tl_y = 1u, br_x = 0u, br_y = 0u;
        if (!empty_vp) {
            if (__builtin_expect(
                    !std::isfinite(xoffset) || !std::isfinite(yoffset) ||
                    !std::isfinite(xscale) || !std::isfinite(yscale),
                    0)) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const uint32_t safe_h = calc_guardband_a740(xoffset, xscale);
            const uint32_t safe_v = calc_guardband_a740(yoffset, yscale);
            gbh = (pl.guardband_horz && pl.guardband_horz <= 511u) ? std::min(pl.guardband_horz, safe_h) : safe_h;
            gbv = (pl.guardband_vert && pl.guardband_vert <= 511u) ? std::min(pl.guardband_vert, safe_v) : safe_v;
            rb_zmin = zmin;
            rb_zmax = zmax;
            const float vx0 = (pl.width >= 0.0f) ? pl.origin_x : (pl.origin_x + pl.width);
            const float vx1 = (pl.width >= 0.0f) ? (pl.origin_x + pl.width) : pl.origin_x;
            const float vy0 = (pl.height >= 0.0f) ? pl.origin_y : (pl.origin_y + pl.height);
            const float vy1 = (pl.height >= 0.0f) ? (pl.origin_y + pl.height) : pl.origin_y;
            if (vx1 > 0.0f && vx0 < 16384.0f && vy1 > 0.0f && vy0 < 16384.0f) {
                int32_t min_x = static_cast<int32_t>(std::floor(std::clamp(vx0, 0.0f, 16383.0f)));
                int32_t max_x = static_cast<int32_t>(std::ceil(std::clamp(vx1, 0.0f, 16384.0f)));
                int32_t min_y = static_cast<int32_t>(std::floor(std::clamp(vy0, 0.0f, 16383.0f)));
                int32_t max_y = static_cast<int32_t>(std::ceil(std::clamp(vy1, 0.0f, 16384.0f)));
                if (min_x == max_x) max_x += 1;
                if (min_y == max_y) max_y += 1;
                if (min_x < 0) min_x = 0;
                if (min_y < 0) min_y = 0;
                if (max_x < 1) max_x = 1;
                if (max_y < 1) max_y = 1;
                if (min_x > 16383) min_x = 16383;
                if (min_y > 16383) min_y = 16383;
                if (max_x > 16384) max_x = 16384;
                if (max_y > 16384) max_y = 16384;
                if (min_x >= max_x) min_x = max_x - 1;
                if (min_y >= max_y) min_y = max_y - 1;
                tl_x = static_cast<uint32_t>(min_x);
                tl_y = static_cast<uint32_t>(min_y);
                br_x = static_cast<uint32_t>(max_x - 1);
                br_y = static_cast<uint32_t>(max_y - 1);
            }
        }
        const bool neg1_to_1 = ((pl.flags & NM_VIEWPORT_FLAG_DEPTH_CLIP_NEG1_TO_1) != 0u);
        const float zscale = neg1_to_1 ? (0.5f * (pl.zfar - pl.znear)) : (pl.zfar - pl.znear);
        const float zoffset = neg1_to_1 ? (0.5f * (pl.znear + pl.zfar)) : pl.znear;

        const auto vxoff = GRAS_CL_VIEWPORT_XOFFSET(CHIP, idx, .gras_cl_viewport_xoffset = xoffset);
        const auto vxsc = GRAS_CL_VIEWPORT_XSCALE(CHIP, idx, .gras_cl_viewport_xscale = xscale);
        const auto vyoff = GRAS_CL_VIEWPORT_YOFFSET(CHIP, idx, .gras_cl_viewport_yoffset = yoffset);
        const auto vysc = GRAS_CL_VIEWPORT_YSCALE(CHIP, idx, .gras_cl_viewport_yscale = yscale);
        const auto vzoff = GRAS_CL_VIEWPORT_ZOFFSET(CHIP, idx, .gras_cl_viewport_zoffset = zoffset);
        const auto vzsc = GRAS_CL_VIEWPORT_ZSCALE(CHIP, idx, .gras_cl_viewport_zscale = zscale);
        const auto vp_tl = GRAS_SC_VIEWPORT_SCISSOR_TL(CHIP, idx, .x = tl_x, .y = tl_y);
        const auto vp_br = GRAS_SC_VIEWPORT_SCISSOR_BR(CHIP, idx, .x = br_x, .y = br_y);
        const auto vzmin = GRAS_CL_VIEWPORT_ZCLAMP_MIN(CHIP, idx, .gras_cl_viewport_zclamp_min = zmin);
        const auto vzmax = GRAS_CL_VIEWPORT_ZCLAMP_MAX(CHIP, idx, .gras_cl_viewport_zclamp_max = zmax);
        const auto gb = GRAS_CL_GUARDBAND_CLIP_ADJ(CHIP, .horz = gbh, .vert = gbv);
        const auto sc_tl = GRAS_SC_SCREEN_SCISSOR_TL(CHIP, idx, .x = sx0, .y = sy0);
        const auto sc_br = GRAS_SC_SCREEN_SCISSOR_BR(CHIP, idx, .x = sx1, .y = sy1);

        // 13 context reg pairs (27 dwords with PKT7 hdr) + 3 dwords PKT4 screen scissor = 30 dwords.
        uint32_t words[30];
        uint32_t w = 0u;
        words[w++] = pm4_pkt7_hdr(static_cast<uint8_t>(CP_CONTEXT_REG_BUNCH), 26u);
        words[w++] = vxoff.reg; words[w++] = static_cast<uint32_t>(vxoff.value);
        words[w++] = vxsc.reg;  words[w++] = static_cast<uint32_t>(vxsc.value);
        words[w++] = vyoff.reg; words[w++] = static_cast<uint32_t>(vyoff.value);
        words[w++] = vysc.reg;  words[w++] = static_cast<uint32_t>(vysc.value);
        words[w++] = vzoff.reg; words[w++] = static_cast<uint32_t>(vzoff.value);
        words[w++] = vzsc.reg;  words[w++] = static_cast<uint32_t>(vzsc.value);
        words[w++] = vp_tl.reg; words[w++] = static_cast<uint32_t>(vp_tl.value);
        words[w++] = vp_br.reg; words[w++] = static_cast<uint32_t>(vp_br.value);
        words[w++] = vzmin.reg; words[w++] = static_cast<uint32_t>(vzmin.value);
        words[w++] = vzmax.reg; words[w++] = static_cast<uint32_t>(vzmax.value);
        if constexpr (CHIP >= A8XX) {
            const auto rbzmin_i = RB_VIEWPORT_ZCLAMP_MIN_REG(CHIP, idx, .rb_viewport_zclamp_min_reg = zmin);
            const auto rbzmax_i = RB_VIEWPORT_ZCLAMP_MAX_REG(CHIP, idx, .rb_viewport_zclamp_max_reg = zmax);
            words[w++] = rbzmin_i.reg; words[w++] = static_cast<uint32_t>(rbzmin_i.value);
            words[w++] = rbzmax_i.reg; words[w++] = static_cast<uint32_t>(rbzmax_i.value);
        } else {
            const auto rbzmin = RB_VIEWPORT_ZCLAMP_MIN(CHIP, .rb_viewport_zclamp_min = rb_zmin);
            const auto rbzmax = RB_VIEWPORT_ZCLAMP_MAX(CHIP, .rb_viewport_zclamp_max = rb_zmax);
            words[w++] = rbzmin.reg; words[w++] = static_cast<uint32_t>(rbzmin.value);
            words[w++] = rbzmax.reg; words[w++] = static_cast<uint32_t>(rbzmax.value);
        }
        words[w++] = gb.reg; words[w++] = static_cast<uint32_t>(gb.value);
        words[w++] = pm4_pkt4_hdr(static_cast<uint16_t>(sc_tl.reg), 2u);
        words[w++] = static_cast<uint32_t>(sc_tl.value);
        words[w++] = static_cast<uint32_t>(sc_br.value);
        return writer.emit_reg_words(words, w);
    }

    uint32_t gbh = 511u;
    uint32_t gbv = 511u;
    bool has_zclamp = false;
    float rb_zmin = 0.0f;
    float rb_zmax = 1.0f;
    bool contiguous_from_zero = true;

    for (uint32_t i = 0; i < count; ++i) {
        const auto &pl = pls[i];
        if (pl.viewport_index >= 16u ||
            !std::isfinite(pl.origin_x) || !std::isfinite(pl.origin_y) ||
            !std::isfinite(pl.width) || !std::isfinite(pl.height) ||
            !std::isfinite(pl.znear) || !std::isfinite(pl.zfar)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const bool empty_scissor = (pl.scissor_w == 0u || pl.scissor_h == 0u);
        if (!empty_scissor) {
            const uint64_t sx1_64 = static_cast<uint64_t>(pl.scissor_x) + pl.scissor_w - 1u;
            const uint64_t sy1_64 = static_cast<uint64_t>(pl.scissor_y) + pl.scissor_h - 1u;
            if (pl.scissor_x > 0x3FFFu || pl.scissor_y > 0x3FFFu || sx1_64 > 0x3FFFu || sy1_64 > 0x3FFFu) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (max_rt_w > 0u && max_rt_h > 0u) {
                if (static_cast<uint64_t>(pl.scissor_x) + pl.scissor_w > max_rt_w ||
                    static_cast<uint64_t>(pl.scissor_y) + pl.scissor_h > max_rt_h) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
            }
        }
        if (pl.viewport_index != i) {
            contiguous_from_zero = false;
        }
        const bool empty_vp = (pl.width == 0.0f || pl.height == 0.0f);
        if (!empty_vp) {
            const float xscale = pl.width * 0.5f;
            const float xoffset = pl.origin_x + xscale;
            const float yscale = -pl.height * 0.5f;
            const float yoffset = pl.origin_y + pl.height * 0.5f;
            if (!std::isfinite(xoffset) || !std::isfinite(yoffset) ||
                !std::isfinite(xscale) || !std::isfinite(yscale)) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const uint32_t safe_h = calc_guardband_a740(xoffset, xscale);
            const uint32_t safe_v = calc_guardband_a740(yoffset, yscale);
            const uint32_t cur_h =
                (pl.guardband_horz && pl.guardband_horz <= 511u) ? std::min(pl.guardband_horz, safe_h) : safe_h;
            const uint32_t cur_v =
                (pl.guardband_vert && pl.guardband_vert <= 511u) ? std::min(pl.guardband_vert, safe_v) : safe_v;
            gbh = std::min(gbh, cur_h);
            gbv = std::min(gbv, cur_v);
            const float zmin = std::min(pl.znear, pl.zfar);
            const float zmax = std::max(pl.znear, pl.zfar);
            if (!has_zclamp) {
                rb_zmin = zmin;
                rb_zmax = zmax;
                has_zclamp = true;
            } else {
                rb_zmin = std::min(rb_zmin, zmin);
                rb_zmax = std::max(rb_zmax, zmax);
            }
        }
    }

    // Up to 16 viewports x (6 xform + 2 scissor + 2 zclamp, + 2 per-viewport RB zclamp on A8XX)
    // + global RB zclamp pair (A7XX only) + guardband.
    std::pair<uint32_t, uint32_t> bunch[CHIP >= A8XX ? 16 * 12 + 1 : 164];
    size_t bunch_n = 0;

    // 1. GRAS_CL_VIEWPORT[idx] (XOFFSET, XSCALE, YOFFSET, YSCALE, ZOFFSET, ZSCALE)
    for (uint32_t i = 0; i < count; ++i) {
        const auto &pl = pls[i];
        const uint32_t idx = pl.viewport_index;
        const float xscale = pl.width * 0.5f;
        const float xoffset = pl.origin_x + xscale;
        // Metal clip-space Y points up while screen Y points down -> negative YSCALE (golden sub1:2811).
        const float yscale = -pl.height * 0.5f;
        const float yoffset = pl.origin_y + pl.height * 0.5f;
        const bool neg1_to_1 = ((pl.flags & NM_VIEWPORT_FLAG_DEPTH_CLIP_NEG1_TO_1) != 0u);
        const float zscale = neg1_to_1 ? (0.5f * (pl.zfar - pl.znear)) : (pl.zfar - pl.znear);
        const float zoffset = neg1_to_1 ? (0.5f * (pl.znear + pl.zfar)) : pl.znear;

        const auto vxoff = GRAS_CL_VIEWPORT_XOFFSET(CHIP, idx, .gras_cl_viewport_xoffset = xoffset);
        const auto vxsc = GRAS_CL_VIEWPORT_XSCALE(CHIP, idx, .gras_cl_viewport_xscale = xscale);
        const auto vyoff = GRAS_CL_VIEWPORT_YOFFSET(CHIP, idx, .gras_cl_viewport_yoffset = yoffset);
        const auto vysc = GRAS_CL_VIEWPORT_YSCALE(CHIP, idx, .gras_cl_viewport_yscale = yscale);
        const auto vzoff = GRAS_CL_VIEWPORT_ZOFFSET(CHIP, idx, .gras_cl_viewport_zoffset = zoffset);
        const auto vzsc = GRAS_CL_VIEWPORT_ZSCALE(CHIP, idx, .gras_cl_viewport_zscale = zscale);
        bunch[bunch_n++] = {vxoff.reg, static_cast<uint32_t>(vxoff.value)};
        bunch[bunch_n++] = {vxsc.reg, static_cast<uint32_t>(vxsc.value)};
        bunch[bunch_n++] = {vyoff.reg, static_cast<uint32_t>(vyoff.value)};
        bunch[bunch_n++] = {vysc.reg, static_cast<uint32_t>(vysc.value)};
        bunch[bunch_n++] = {vzoff.reg, static_cast<uint32_t>(vzoff.value)};
        bunch[bunch_n++] = {vzsc.reg, static_cast<uint32_t>(vzsc.value)};
    }

    // 2. GRAS_SC_VIEWPORT_SCISSOR[idx].{TL,BR} — derived from viewport bounds [origin, origin + size],
    //    matching Mesa 85fda3b36405 tu_pipeline.cc:2666-2696 (#228.3); GRAS_SC_SCREEN_SCISSOR holds
    //    the scissor rect so Metal's full-RT default scissor still clamps to smaller sub-viewports.
    for (uint32_t i = 0; i < count; ++i) {
        const auto &pl = pls[i];
        const uint32_t idx = pl.viewport_index;
        uint32_t tl_x = 1u, tl_y = 1u, br_x = 0u, br_y = 0u;
        if (pl.width != 0.0f && pl.height != 0.0f) {
            const float vx0 = (pl.width >= 0.0f) ? pl.origin_x : (pl.origin_x + pl.width);
            const float vx1 = (pl.width >= 0.0f) ? (pl.origin_x + pl.width) : pl.origin_x;
            const float vy0 = (pl.height >= 0.0f) ? pl.origin_y : (pl.origin_y + pl.height);
            const float vy1 = (pl.height >= 0.0f) ? (pl.origin_y + pl.height) : pl.origin_y;
            if (vx1 > 0.0f && vx0 < 16384.0f && vy1 > 0.0f && vy0 < 16384.0f) {
                int32_t min_x = static_cast<int32_t>(std::floor(std::clamp(vx0, 0.0f, 16383.0f)));
                int32_t max_x = static_cast<int32_t>(std::ceil(std::clamp(vx1, 0.0f, 16384.0f)));
                int32_t min_y = static_cast<int32_t>(std::floor(std::clamp(vy0, 0.0f, 16383.0f)));
                int32_t max_y = static_cast<int32_t>(std::ceil(std::clamp(vy1, 0.0f, 16384.0f)));
                if (min_x == max_x) max_x += 1;
                if (min_y == max_y) max_y += 1;
                if (min_x < 0) min_x = 0;
                if (min_y < 0) min_y = 0;
                if (max_x < 1) max_x = 1;
                if (max_y < 1) max_y = 1;
                if (min_x > 16383) min_x = 16383;
                if (min_y > 16383) min_y = 16383;
                if (max_x > 16384) max_x = 16384;
                if (max_y > 16384) max_y = 16384;
                if (min_x >= max_x) min_x = max_x - 1;
                if (min_y >= max_y) min_y = max_y - 1;
                tl_x = static_cast<uint32_t>(min_x);
                tl_y = static_cast<uint32_t>(min_y);
                br_x = static_cast<uint32_t>(max_x - 1);
                br_y = static_cast<uint32_t>(max_y - 1);
            }
        }
        const auto vp_tl = GRAS_SC_VIEWPORT_SCISSOR_TL(CHIP, idx, .x = tl_x, .y = tl_y);
        const auto vp_br = GRAS_SC_VIEWPORT_SCISSOR_BR(CHIP, idx, .x = br_x, .y = br_y);
        bunch[bunch_n++] = {vp_tl.reg, static_cast<uint32_t>(vp_tl.value)};
        bunch[bunch_n++] = {vp_br.reg, static_cast<uint32_t>(vp_br.value)};
    }

    // 3. GRAS_CL_VIEWPORT_ZCLAMP[idx].{MIN,MAX} + RB_VIEWPORT_ZCLAMP_{MIN,MAX} + GUARDBAND
    for (uint32_t i = 0; i < count; ++i) {
        const auto &pl = pls[i];
        const uint32_t idx = pl.viewport_index;
        const float zmin = std::min(pl.znear, pl.zfar);
        const float zmax = std::max(pl.znear, pl.zfar);
        const auto vzmin = GRAS_CL_VIEWPORT_ZCLAMP_MIN(CHIP, idx, .gras_cl_viewport_zclamp_min = zmin);
        const auto vzmax = GRAS_CL_VIEWPORT_ZCLAMP_MAX(CHIP, idx, .gras_cl_viewport_zclamp_max = zmax);
        bunch[bunch_n++] = {vzmin.reg, static_cast<uint32_t>(vzmin.value)};
        bunch[bunch_n++] = {vzmax.reg, static_cast<uint32_t>(vzmax.value)};
        if constexpr (CHIP >= A8XX) {
            // A8XX replaces the single RB_VIEWPORT_ZCLAMP pair with a per-viewport array
            // (Mesa tu_pipeline.cc tu6_emit_viewport: RB_VIEWPORT_ZCLAMP_{MIN,MAX}_REG(i)).
            const auto rbzmin_i = RB_VIEWPORT_ZCLAMP_MIN_REG(CHIP, idx, .rb_viewport_zclamp_min_reg = zmin);
            const auto rbzmax_i = RB_VIEWPORT_ZCLAMP_MAX_REG(CHIP, idx, .rb_viewport_zclamp_max_reg = zmax);
            bunch[bunch_n++] = {rbzmin_i.reg, static_cast<uint32_t>(rbzmin_i.value)};
            bunch[bunch_n++] = {rbzmax_i.reg, static_cast<uint32_t>(rbzmax_i.value)};
        }
    }
    if constexpr (CHIP <= A7XX) {
        const auto rbzmin = RB_VIEWPORT_ZCLAMP_MIN(CHIP, .rb_viewport_zclamp_min = rb_zmin);
        const auto rbzmax = RB_VIEWPORT_ZCLAMP_MAX(CHIP, .rb_viewport_zclamp_max = rb_zmax);
        bunch[bunch_n++] = {rbzmin.reg, static_cast<uint32_t>(rbzmin.value)};
        bunch[bunch_n++] = {rbzmax.reg, static_cast<uint32_t>(rbzmax.value)};
    }
    const auto gb = GRAS_CL_GUARDBAND_CLIP_ADJ(CHIP, .horz = gbh, .vert = gbv);
    bunch[bunch_n++] = {gb.reg, static_cast<uint32_t>(gb.value)};

    NmEmitStatus st = writer.emit_context_reg_bunch(bunch, bunch_n);
    if (st != NM_EMIT_OK) return st;

    // 4. GRAS_SC_SCREEN_SCISSOR[idx].{TL,BR} via PKT4 (matching golden sub3.txt:3511 and
    //    Mesa tu6_emit_scissor empty scissor encoding TL=(1,1), BR=(0,0)).
    auto encode_screen_scissor = [](const NmViewportScissorPayload &pl, uint32_t idx,
                                    uint32_t &out_reg, uint32_t &out_tl, uint32_t &out_br) {
        const bool empty = (pl.scissor_w == 0u || pl.scissor_h == 0u);
        const uint32_t sx0 = empty ? 1u : pl.scissor_x;
        const uint32_t sy0 = empty ? 1u : pl.scissor_y;
        const uint32_t sx1 = empty ? 0u : (pl.scissor_x + pl.scissor_w - 1u);
        const uint32_t sy1 = empty ? 0u : (pl.scissor_y + pl.scissor_h - 1u);
        const auto sc_tl = GRAS_SC_SCREEN_SCISSOR_TL(CHIP, idx, .x = sx0, .y = sy0);
        const auto sc_br = GRAS_SC_SCREEN_SCISSOR_BR(CHIP, idx, .x = sx1, .y = sy1);
        out_reg = sc_tl.reg;
        out_tl = static_cast<uint32_t>(sc_tl.value);
        out_br = static_cast<uint32_t>(sc_br.value);
    };
    if (contiguous_from_zero) {
        uint32_t sc_words[32]{};
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t reg = 0u;
            encode_screen_scissor(pls[i], i, reg, sc_words[i * 2u], sc_words[i * 2u + 1u]);
        }
        const auto sc0 = GRAS_SC_SCREEN_SCISSOR_TL(CHIP, 0, .x = 0, .y = 0);
        return writer.emit_pkt4(sc0.reg, sc_words, count * 2u);
    }
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t reg = 0u;
        uint32_t pair[2] = {};
        encode_screen_scissor(pls[i], pls[i].viewport_index, reg, pair[0], pair[1]);
        st = writer.emit_pkt4(reg, pair, 2u);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_viewports_scissors_state(IbWriter &writer, const NmViewportScissorPayload *pls,
                                           uint32_t count, uint32_t max_rt_w, uint32_t max_rt_h) {
    return NM_CHIP_DISPATCH(writer, emit_viewports_scissors_state_for, writer, pls, count, max_rt_w, max_rt_h);
}

NmEmitStatus emit_viewport_scissor_state(IbWriter &writer, const NmViewportScissorPayload &pl) {
    return emit_viewports_scissors_state(writer, &pl, 1u);
}

uint32_t a8xx_vs_sideband_cnt(const NmRenderPipelinePayload &pl) {
    // Turnip tu6_emit_vfd_dest<A8XX>: the VS system values VFD writes besides the fetched
    // attributes (vertex id, instance id; NativeMetal never uses the view id).
    return ((pl.vfd_vertex_regid & 0xFFu) != 0xFCu ? 1u : 0u) +
           ((pl.vfd_instance_regid & 0xFFu) != 0xFCu ? 1u : 0u);
}

template <chip CHIP>
static NmEmitStatus emit_vertex_input_state_for(IbWriter &writer, const NmVertexInputPayload &pl,
                                                uint32_t vs_sideband_cnt) {
    if (pl.binding_count > 16 || pl.attr_count > 16) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    // Validate all bindings and attributes before emitting any PM4 words.
    for (uint32_t i = 0; i < pl.binding_count; ++i) {
        const auto &b = pl.bindings[i];
        if (b.va == 0 || b.size_bytes == 0 || b.size_bytes > UINT32_MAX) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }
    struct ResolvedAttr {
        uint32_t instr_reg;
        uint32_t instr_val;
        uint32_t step_val;
        uint32_t dest_reg;
        uint32_t dest_val;
    } attrs[16]{};
    for (uint32_t i = 0; i < pl.attr_count; ++i) {
        const auto &a = pl.attrs[i];
        const uint32_t dst_reg = a.dst_regid & 0xFFu;
        const uint32_t shader_wrmask = (a.dst_regid >> 8u) & 0xFu;
        if (a.buffer_index >= pl.binding_count || a.offset > 0xFFFu || (a.dst_regid & ~0xFFFu) != 0u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        bool is_float = true;
        uint32_t writemask = 0xFu;
        enum a3xx_color_swap vswap = WZYX;
        const auto hw_vfmt = map_vertex_format(a.vertex_format, is_float, writemask, vswap);
        if (hw_vfmt == FMT6_NONE) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        const bool instanced = pl.bindings[a.buffer_index].step_function != 0;
        // Golden A740 Turnip sets VFD_FETCH_INSTR.UNK30 = 1 on 2,378/2,378 (100%) fetches
        // (Mesa tu_pipeline.cc:1985) and emits all VFD regs via PKT4 (never CRB).
        const auto finstr = A6XX_VFD_FETCH_INSTR_INSTR(
            i,
            .idx = a.buffer_index,
            .offset = a.offset,
            .instanced = instanced,
            .format = hw_vfmt,
            .swap = vswap,
            .unk30 = true,
            ._float = is_float,
        );
        const auto fstep = A6XX_VFD_FETCH_INSTR_STEP_RATE(i, .dword = 1u);
        // Match Mesa Turnip tu_shader.cc:2294-2299: VFD_DEST_CNTL_INSTR.WRITEMASK must be the VS
        // shader input's compmask so VFD writes hardware-expanded default (0,0,0,1) components
        // when the vertex format has fewer channels than the shader input, never clobbers adjacent
        // packed registers when narrower, and emits (writemask=0, regid=0xFC) for dead/stripped
        // attributes (e.g. position-only binning VS).
        const uint32_t eff_writemask =
            (dst_reg == 0xFCu && shader_wrmask == 0u)
                ? 0u
                : ((shader_wrmask != 0u) ? shader_wrmask : writemask);
        const auto fdest = A6XX_VFD_DEST_CNTL_INSTR(i, .writemask = eff_writemask, .regid = dst_reg);
        attrs[i] = {
            finstr.reg,
            static_cast<uint32_t>(finstr.value),
            static_cast<uint32_t>(fstep.value),
            fdest.reg,
            static_cast<uint32_t>(fdest.value),
        };
    }

    const auto vfd0 = A6XX_VFD_CNTL_0(.fetch_cnt = pl.attr_count, .decode_cnt = pl.attr_count);
    NmEmitStatus st = writer.emit_reg32(vfd0);
    if (st != NM_EMIT_OK) return st;
    if constexpr (CHIP >= A8XX) {
        // A8XX PC needs the VFD decode count and the VS sideband (system value) count, Turnip
        // tu6_emit_vfd_dest<A8XX>. The sideband count belongs to the bound pipeline, which writes the
        // same register with instr_cnt 0 when it resets VFD_CNTL_0.
        st = writer.emit_reg32(PC_VS_INPUT_CNTL(CHIP, .instr_cnt = pl.attr_count,
                                                .sideband_cnt = vs_sideband_cnt));
        if (st != NM_EMIT_OK) return st;
    } else {
        (void)vs_sideband_cnt;
    }

    // All VFD_VERTEX_BUFFER(i) regs are contiguous at REG_A6XX_VFD_VERTEX_BUFFER_BASE(0) + 4*i
    // (BASE_LO, BASE_HI, SIZE, STRIDE). Coalesce into one PKT4 (max 64 dwords < 127 PKT4 limit).
    if (pl.binding_count > 0) {
        uint32_t vb_all[16 * 4];
        for (uint32_t i = 0; i < pl.binding_count; ++i) {
            const auto &b = pl.bindings[i];
            const auto vbase = pack_A6XX_VFD_VERTEX_BUFFER_BASE(i, {.qword = b.va});
            const auto vsize = A6XX_VFD_VERTEX_BUFFER_SIZE(i, .dword = static_cast<uint32_t>(b.size_bytes));
            const auto vstride = A6XX_VFD_VERTEX_BUFFER_STRIDE(i, .dword = b.stride);
            vb_all[i * 4u + 0u] = static_cast<uint32_t>(vbase.value & 0xFFFFFFFFu);
            vb_all[i * 4u + 1u] = static_cast<uint32_t>((vbase.value >> 32) & 0xFFFFFFFFu);
            vb_all[i * 4u + 2u] = static_cast<uint32_t>(vsize.value);
            vb_all[i * 4u + 3u] = static_cast<uint32_t>(vstride.value);
        }
        st = writer.emit_pkt4(REG_A6XX_VFD_VERTEX_BUFFER_BASE(0), vb_all, pl.binding_count * 4u);
        if (st != NM_EMIT_OK) return st;
    }

    // All VFD_FETCH_INSTR(i) regs are contiguous at REG_A6XX_VFD_FETCH_INSTR_INSTR(0) + 2*i
    // (INSTR, STEP_RATE). Coalesce into one PKT4 (max 32 dwords < 127 PKT4 limit).
    if (pl.attr_count > 0) {
        uint32_t fi_all[16 * 2];
        uint32_t dest_vals[16];
        for (uint32_t i = 0; i < pl.attr_count; ++i) {
            fi_all[i * 2u + 0u] = attrs[i].instr_val;
            fi_all[i * 2u + 1u] = attrs[i].step_val;
            dest_vals[i] = attrs[i].dest_val;
        }
        st = writer.emit_pkt4(attrs[0].instr_reg, fi_all, pl.attr_count * 2u);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt4(attrs[0].dest_reg, dest_vals, pl.attr_count);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_vertex_input_state(IbWriter &writer, const NmVertexInputPayload &pl,
                                     uint32_t vs_sideband_cnt) {
    return NM_CHIP_DISPATCH(writer, emit_vertex_input_state_for, writer, pl, vs_sideband_cnt);
}

NmEmitStatus emit_vertex_input_buffers_only(IbWriter &writer, const NmVertexInputPayload &pl) {
    if (pl.binding_count > 16 || pl.attr_count > 16) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0; i < pl.binding_count; ++i) {
        const auto &b = pl.bindings[i];
        if (b.va == 0 || b.size_bytes == 0 || b.size_bytes > UINT32_MAX) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }
    if (pl.binding_count > 0) {
        uint32_t vb_all[16 * 4];
        for (uint32_t i = 0; i < pl.binding_count; ++i) {
            const auto &b = pl.bindings[i];
            const auto vbase = pack_A6XX_VFD_VERTEX_BUFFER_BASE(i, {.qword = b.va});
            const auto vsize = A6XX_VFD_VERTEX_BUFFER_SIZE(i, .dword = static_cast<uint32_t>(b.size_bytes));
            const auto vstride = A6XX_VFD_VERTEX_BUFFER_STRIDE(i, .dword = b.stride);
            vb_all[i * 4u + 0u] = static_cast<uint32_t>(vbase.value & 0xFFFFFFFFu);
            vb_all[i * 4u + 1u] = static_cast<uint32_t>((vbase.value >> 32) & 0xFFFFFFFFu);
            vb_all[i * 4u + 2u] = static_cast<uint32_t>(vsize.value);
            vb_all[i * 4u + 3u] = static_cast<uint32_t>(vstride.value);
        }
        return writer.emit_pkt4(REG_A6XX_VFD_VERTEX_BUFFER_BASE(0), vb_all, pl.binding_count * 4u);
    }
    return NM_EMIT_OK;
}

template <chip CHIP>
static NmEmitStatus emit_depth_stencil_state_for(IbWriter &writer, const NmDepthStencilPayload &pl) {
    const bool ztest = pl.depth_test_enable != 0;
    const bool zwrite = pl.depth_write_enable != 0;
    const bool sten = pl.stencil_enable != 0;

    const auto rb_dc = A6XX_RB_DEPTH_CNTL(
        .z_test_enable = ztest,
        .z_write_enable = zwrite,
        .zfunc = map_compare_func(pl.depth_compare_func),
        .z_clamp_enable = true,
        .z_read_enable = ztest,
        .o_depth_01_clamp_en = CHIP >= A8XX,
    );
    const auto gras_dc = GRAS_SU_DEPTH_CNTL(CHIP, .z_test_enable = ztest);
    // Decode front/back stencil compare func & fail/zpass/zfail ops (#199.4):
    // Packed bit layout: [2:0]=compare_func, [6:4]=fail_op, [10:8]=zpass_op, [14:12]=zfail_op,
    // [16]=valid_ops_bit (when 0, default to FUNC_ALWAYS / STENCIL_KEEP for backward compat).
    const bool front_valid = (pl.stencil_front_word & (1u << 16)) != 0;
    const bool back_valid = (pl.stencil_back_word & (1u << 16)) != 0;
    const enum adreno_compare_func f_func =
        front_valid ? map_compare_func(pl.stencil_front_word & 0x7u) : FUNC_ALWAYS;
    const enum adreno_stencil_op f_fail =
        front_valid ? map_stencil_op((pl.stencil_front_word >> 4) & 0x7u) : STENCIL_KEEP;
    const enum adreno_stencil_op f_zpass =
        front_valid ? map_stencil_op((pl.stencil_front_word >> 8) & 0x7u) : STENCIL_KEEP;
    const enum adreno_stencil_op f_zfail =
        front_valid ? map_stencil_op((pl.stencil_front_word >> 12) & 0x7u) : STENCIL_KEEP;
    // Stage B Run #8 (#385.2): NEVER mirror front stencil ops onto back when back_valid == false!
    // Metal specifies backFaceStencil == nil as ALWAYS/KEEP/writeMask=0, and Adreno RB_STENCIL_CNTL
    // needs stencil_enable_bf = sten so HW uses the independent *_bf no-op fields instead of front.
    const enum adreno_compare_func b_func =
        back_valid ? map_compare_func(pl.stencil_back_word & 0x7u) : FUNC_ALWAYS;
    const enum adreno_stencil_op b_fail =
        back_valid ? map_stencil_op((pl.stencil_back_word >> 4) & 0x7u) : STENCIL_KEEP;
    const enum adreno_stencil_op b_zpass =
        back_valid ? map_stencil_op((pl.stencil_back_word >> 8) & 0x7u) : STENCIL_KEEP;
    const enum adreno_stencil_op b_zfail =
        back_valid ? map_stencil_op((pl.stencil_back_word >> 12) & 0x7u) : STENCIL_KEEP;

    const auto rb_sc = A6XX_RB_STENCIL_CNTL(
        .stencil_enable = sten,
        .stencil_enable_bf = sten,
        .stencil_read = sten,
        .func = f_func,
        .fail = f_fail,
        .zpass = f_zpass,
        .zfail = f_zfail,
        .func_bf = b_func,
        .fail_bf = b_fail,
        .zpass_bf = b_zpass,
        .zfail_bf = b_zfail,
    );
    const auto gras_sc = GRAS_SU_STENCIL_CNTL(CHIP, .stencil_enable = sten);
    const auto rb_smask = A6XX_RB_STENCIL_MASK(
        .mask = pl.stencil_read_write_mask & 0xFFu,
        .bfmask = (pl.stencil_read_write_mask >> 8) & 0xFFu,
    );
    const auto rb_swmask = A6XX_RB_STENCIL_WRITE_MASK(
        .wrmask = (pl.stencil_read_write_mask >> 16) & 0xFFu,
        .bfwrmask = (pl.stencil_read_write_mask >> 24) & 0xFFu,
    );
    const auto rb_sref = A6XX_RB_STENCIL_REF_CNTL(
        .ref = pl.stencil_ref & 0xFFu,
        .bfref = (pl.stencil_ref >> 8) & 0xFFu,
    );

    // Golden A740 Turnip emits all depth/stencil control & mask/ref regs via PKT4 (never CRB).
    const struct fd_reg_pair ds_pkt4[] = {rb_dc, gras_dc, rb_sc, gras_sc};
    for (const auto &r : ds_pkt4) {
        const NmEmitStatus st = writer.emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }
    // Contiguous PKT4: RB_STENCIL_REF_CNTL (0x8887), MASK (0x8888), WRITE_MASK (0x8889).
    const uint32_t sref_masks[3] = {
        static_cast<uint32_t>(rb_sref.value),
        static_cast<uint32_t>(rb_smask.value),
        static_cast<uint32_t>(rb_swmask.value),
    };
    return writer.emit_pkt4(rb_sref.reg, sref_masks, 3);
}

NmEmitStatus emit_depth_stencil_state(IbWriter &writer, const NmDepthStencilPayload &pl) {
    return NM_CHIP_DISPATCH(writer, emit_depth_stencil_state_for, writer, pl);
}

// Phase 3 Layer 8A: Dynamic polygon depth bias (GRAS_SU_POLY_OFFSET_{SCALE,OFFSET,CLAMP} +
// GRAS_SU_CNTL.POLY_OFFSET) and depth clip/clamp mode (GRAS_CL_CNTL.ZNEAR/ZFAR_CLIP_DISABLE)
// cross-checked against Mesa 85fda3b36405 tu_pipeline.cc:3127-3133, 3562-3571.
template <chip CHIP>
static NmEmitStatus emit_depth_bias_state_for(IbWriter &writer, float depth_bias, float slope_scale,
                                   float clamp, uint32_t depth_clip_clamp, uint32_t flags,
                                   uint32_t fallback_cull_mode, bool fallback_front_cw) {
    const bool poly_en = (flags & NM_DEPTH_BIAS_FLAG_POLY_OFFSET_EN) != 0u;
    const bool has_cull = (flags & NM_DEPTH_BIAS_FLAG_HAS_CULL_STATE) != 0u;
    const uint32_t eff_cull = has_cull
        ? ((flags >> NM_DEPTH_BIAS_CULL_SHIFT) & NM_DEPTH_BIAS_CULL_MASK)
        : fallback_cull_mode;
    const bool eff_front_cw = has_cull
        ? ((flags & NM_DEPTH_BIAS_FLAG_FRONT_CW) != 0u)
        : fallback_front_cw;

    const auto po_scale = GRAS_SU_POLY_OFFSET_SCALE(CHIP, .gras_su_poly_offset_scale = slope_scale);
    const auto po_offset = GRAS_SU_POLY_OFFSET_OFFSET(CHIP, .gras_su_poly_offset_offset = depth_bias);
    const auto po_clamp = GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(CHIP, .gras_su_poly_offset_offset_clamp = clamp);
    const auto gras_su = GRAS_SU_CNTL(
        CHIP,
        .cull_front = (eff_cull == NM_CULL_FRONT),
        .cull_back = (eff_cull == NM_CULL_BACK),
        .front_cw = eff_front_cw,
        .linehalfwidth = 0.5f,
        .poly_offset = poly_en,
        .line_mode = RECTANGULAR,
    );

    // Golden A740 Turnip emits all polygon offset / GRAS_SU_CNTL / GRAS_CL_CNTL via PKT4 (never CRB).
    const struct fd_reg_pair db_pkt4[] = {po_scale, po_offset, po_clamp, gras_su};
    for (const auto &r : db_pkt4) {
        const NmEmitStatus st = writer.emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }
    if ((flags & NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE) != 0u) {
        const bool clamp_mode = (depth_clip_clamp != 0u);
        const bool neg1_to_1 = ((flags & NM_DEPTH_BIAS_FLAG_DEPTH_CLIP_NEG1_TO_1) != 0u);
        const bool vp_xform_dis = ((flags & NM_DEPTH_BIAS_FLAG_VP_XFORM_DISABLE) != 0u);
        const auto gras_cl = GRAS_CL_CNTL(
            CHIP,
            .clip_disable = vp_xform_dis,
            .znear_clip_disable = clamp_mode || vp_xform_dis,
            .zfar_clip_disable = clamp_mode || vp_xform_dis,
            .z_clamp_enable = !vp_xform_dis,
            .zero_gb_scale_z = !neg1_to_1,
            .vp_clip_code_ignore = true,
            .vp_xform_disable = vp_xform_dis,
            .persp_division_disable = vp_xform_dis,
        );
        return writer.emit_reg32(gras_cl);
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_depth_bias_state(IbWriter &writer, float depth_bias, float slope_scale,
                                   float clamp, uint32_t depth_clip_clamp, uint32_t flags,
                                   uint32_t fallback_cull_mode, bool fallback_front_cw) {
    return NM_CHIP_DISPATCH(writer, emit_depth_bias_state_for, writer, depth_bias, slope_scale, clamp, depth_clip_clamp, flags, fallback_cull_mode, fallback_front_cw);
}

NmEmitStatus emit_blend_color_state(IbWriter &writer, float r, float g, float b, float a) {
    const auto r_reg = A6XX_RB_BLEND_CONSTANT_RED_FP32(.rb_blend_constant_red_fp32 = r);
    const uint32_t rgba[4] = {
        std::bit_cast<uint32_t>(r),
        std::bit_cast<uint32_t>(g),
        std::bit_cast<uint32_t>(b),
        std::bit_cast<uint32_t>(a),
    };
    return writer.emit_pkt4(r_reg.reg, rgba, 4);
}

// Restore Metal default dynamic render-encoder state for the requested categories (`reset_mask`).
// Called with NM_DYN_RESET_ALL at Sysmem pass begin, GMEM pass preamble, and fused GMEM pass seams,
// and with the exact per-pass dirty mask before replaying body_batch on GMEM tiles k >= 1 so
// late-pass stencil/depth/blend-color/depth-bias/cull/winding/viewport/scissor/prefetch state
// NEVER leaks into Draw #1 of subsequent tiles while adding 0 dwords/tile for untouched categories.
template <chip CHIP>
static NmEmitStatus emit_metal_default_dynamic_state_for(IbWriter &writer, uint32_t render_w, uint32_t render_h,
                                              uint32_t reset_mask) {
    NmEmitStatus st = NM_EMIT_OK;
    if ((reset_mask & NM_DYN_RESET_DEPTH_STENCIL) != 0u) {
        NmDepthStencilPayload def_ds{};
        def_ds.depth_compare_func = NM_COMPARE_ALWAYS;
        def_ds.stencil_read_write_mask = 0xFFFFFFFFu;
        st = emit_depth_stencil_state(writer, def_ds);
        if (st != NM_EMIT_OK) return st;
    }
    if ((reset_mask & NM_DYN_RESET_BLEND_COLOR) != 0u) {
        st = emit_blend_color_state(writer, 0.0f, 0.0f, 0.0f, 0.0f);
        if (st != NM_EMIT_OK) return st;
    }
    if ((reset_mask & NM_DYN_RESET_DEPTH_BIAS) != 0u) {
        st = emit_depth_bias_state(
            writer, 0.0f, 0.0f, 0.0f, 0u,
            NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE | NM_DEPTH_BIAS_FLAG_HAS_CULL_STATE | NM_DEPTH_BIAS_FLAG_FRONT_CW,
            NM_CULL_NONE, true);
        if (st != NM_EMIT_OK) return st;
    }
    if ((reset_mask & NM_DYN_RESET_VIEWPORT) != 0u && render_w > 0u && render_h > 0u) {
        NmViewportScissorPayload def_vp{};
        def_vp.width = static_cast<float>(render_w);
        def_vp.height = static_cast<float>(render_h);
        def_vp.zfar = 1.0f;
        def_vp.scissor_w = render_w;
        def_vp.scissor_h = render_h;
        def_vp.viewport_count = 1u;
        st = emit_viewport_scissor_state(writer, def_vp);
        if (st != NM_EMIT_OK) return st;
    }
    if ((reset_mask & NM_DYN_RESET_FS_PREFETCH) != 0u) {
        NmFsPrefetchPayload def_pf{};
        st = emit_fs_prefetch_state(writer, def_pf);
        if (st != NM_EMIT_OK) return st;
    }
    if ((reset_mask & NM_DYN_RESET_PRIM_RESTART) != 0u) {
        st = writer.emit_reg32(PC_CNTL(CHIP, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(CHIP, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
    }
    if (reset_mask == NM_DYN_RESET_ALL) {
        // Ensure LRZ starts explicitly disabled at every render pass begin (both GMEM and Sysmem)
        // since GRAS_LRZ_CNTL / RB_LRZ_CNTL are managed dynamically outside precompiled PSO SDS.
        st = writer.emit_reg32(GRAS_LRZ_CNTL(CHIP, .enable = false));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_LRZ_CNTL2(CHIP, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(A6XX_RB_LRZ_CNTL(.enable = false));
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_metal_default_dynamic_state(IbWriter &writer, uint32_t render_w, uint32_t render_h,
                                              uint32_t reset_mask) {
    return NM_CHIP_DISPATCH(writer, emit_metal_default_dynamic_state_for, writer, render_w, render_h, reset_mask);
}

template <chip CHIP>
static NmEmitStatus emit_sysmem_lrz_clear_event_only_for(IbWriter &writer) {
    NmEmitStatus st = writer.emit_reg32(GRAS_LRZ_CNTL(CHIP, .enable = true));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_LRZ_CNTL2(CHIP, .disable_on_wrong_dir = true, .fc_enable = true));
    if (st != NM_EMIT_OK) return st;
    const auto ev_clr = CP_EVENT_WRITE7_0(
        .event = LRZ_CLEAR, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
    const uint32_t w_clr = static_cast<uint32_t>(ev_clr.value);
    return writer.emit_pkt7(CP_EVENT_WRITE7, &w_clr, 1);
}

NmEmitStatus emit_sysmem_lrz_clear_event_only(IbWriter &writer) {
    return NM_CHIP_DISPATCH(writer, emit_sysmem_lrz_clear_event_only_for, writer);
}

// Mesa fdl6_lrz_layout_init<CHIP> + fdl6_lrz_get_fc_size<CHIP> for a single-sampled, single-layer
// depth buffer. False when LRZ cannot be used (fast-clear buffer over the HW limit, or a clear
// height the blitter cannot do in one go). A8XX is Adreno 830's layout: num_slices 3 gives
// 192x128-pixel LRZ blocks of 8x16 tiles per slice, a 64-aligned pitch, one slice-pitch block per
// slice in every layer, and the larger gen8 fast-clear / metadata area.
struct LrzLayout1x {
    uint32_t pitch;           // LRZ texels (uint16) per row
    uint32_t height;          // rows, as the fallback blitter clear sees them
    uint32_t slice_pitch;     // bytes between slices (A8XX only)
    uint64_t layer_size;      // bytes; one LRZ buffer, double-buffered after it
    uint32_t fc_bytes;        // used part of the fast-clear buffer
    uint32_t fc_layout_bytes; // sizeof(fd_lrzfc_layout<CHIP>)
};

template <chip CHIP>
static bool lrz_layout_1x(uint32_t w, uint32_t h, LrzLayout1x &l) {
    const uint32_t nbx = ((w + 7u) / 8u + 15u) / 16u;
    const uint32_t nby = ((h + 7u) / 8u + 3u) / 4u;
    l.fc_bytes = (nbx * nby + 7u) / 8u;
    uint32_t fc_max = 0u;
    if constexpr (CHIP >= A8XX) {
        constexpr uint32_t kSlices = 3u;   // FD830 num_slices
        constexpr uint32_t kBlockW = 192u; // lrz_block_sizes[num_slices - 1][MSAA_ONE]
        constexpr uint32_t kBlockH = 128u;
        const uint32_t sw = (w + kBlockW - 1u) / kBlockW;
        const uint32_t sh = (h + kBlockH - 1u) / kBlockH;
        l.pitch = (sw * 8u + 63u) & ~63u;
        l.height = kSlices * sh * 16u;
        l.slice_pitch = sh * 16u * l.pitch * 2u;
        l.layer_size = static_cast<uint64_t>(l.slice_pitch) * kSlices;
        l.fc_layout_bytes = 0x7F40u; // fc1 + fc2 + metadata + wrdisbuf[2] + compmaskidx[2]
        fc_max = 2048u;              // fd_lrzfc_layout<A8XX>::FC_SIZE
    } else {
        l.pitch = ((w + 7u) / 8u + 31u) & ~31u;
        l.height = ((h + 7u) / 8u + 31u) & ~31u;
        l.slice_pitch = 0u;
        l.layer_size = static_cast<uint64_t>(l.pitch) * l.height * 2ULL;
        l.fc_layout_bytes = 0x1800u;
        fc_max = 1024u;
    }
    return l.fc_bytes != 0u && l.fc_bytes <= fc_max && ((l.height - 1u) >> 14u) == 0u;
}

template <chip CHIP>
static NmEmitStatus emit_sysmem_lrz_begin_for(IbWriter &writer, uint64_t lrz_scratch_va,
                                   uint32_t lrz_scratch_bytes,
                                   const NmRenderPassBeginPayload &rp,
                                   NmSysmemLrzState &lrz_out,
                                   bool is_reuse,
                                   uint32_t saved_clear_depth_bits,
                                   bool defer_lrz_clear_event) {
    lrz_out = NmSysmemLrzState{};
    if (lrz_scratch_va == 0ULL || (lrz_scratch_va & 0xFFFu) != 0ULL || lrz_scratch_bytes < 0x2000u) {
        return NM_EMIT_OK;
    }
    if (!rp.has_depth_stencil || (rp.sample_count > 1u) || (rp.reserved > 1u)) {
        return NM_EMIT_OK;
    }
    const auto &ds = rp.depth_stencil;
    if (ds.pixel_format == NM_FMT_STENCIL8) {
        return NM_EMIT_OK;
    }
    if (!is_reuse && ds.load_action != NM_LOAD_ACTION_CLEAR) {
        return NM_EMIT_OK;
    }
    if (is_reuse && ds.load_action != NM_LOAD_ACTION_LOAD) {
        return NM_EMIT_OK;
    }
    const enum a6xx_depth_format dfmt = map_depth_format(ds.pixel_format);
    if (dfmt == DEPTH6_NONE) {
        return NM_EMIT_OK;
    }
    const uint32_t w = rp.render_width;
    const uint32_t h = rp.render_height;
    if (w == 0u || h == 0u) {
        return NM_EMIT_OK;
    }
    LrzLayout1x lrz{};
    if (!lrz_layout_1x<CHIP>(w, h, lrz)) {
        return NM_EMIT_OK;
    }
    const uint64_t lrz_dbl_size = lrz.layer_size * 2ULL;
    const uint64_t lrz_total_size = lrz_dbl_size + lrz.fc_layout_bytes;
    if (lrz_total_size > static_cast<uint64_t>(lrz_scratch_bytes)) {
        return NM_EMIT_OK;
    }

    const uint64_t lrz_va = lrz_scratch_va;
    const uint64_t lrz_fc_va = lrz_scratch_va + lrz_dbl_size;
    const auto lrz_base = __GRAS_LRZ_BUFFER_BASE<CHIP>({.qword = lrz_va});
    const auto lrz_pitch_reg = GRAS_LRZ_BUFFER_PITCH(
        CHIP,
        .pitch = lrz.pitch * 2u,
        .array_pitch = static_cast<uint32_t>(lrz.layer_size),
    );
    const auto lrz_fc_base = pack_A6XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE({.qword = lrz_fc_va});
    const auto lrz_dinfo = GRAS_LRZ_DEPTH_BUFFER_INFO(CHIP, .depth_format = dfmt);
    const auto lrz_cb = GRAS_LRZ_CB_CNTL(
        CHIP, .double_buffer_pitch = static_cast<uint32_t>(lrz.layer_size));
    // A8XX: per-slice LRZ (Turnip tu6_emit_lrz_buffer<A8XX>).
    const auto lrz_slice = NM_A8XX_ONLY(CHIP, GRAS_LRZ_BUFFER_SLICE_PITCH,
                                        .gras_lrz_buffer_slice_pitch = lrz.slice_pitch);

    const std::pair<uint32_t, uint32_t> lrz_buf_crb[] = {
        {lrz_base.reg, static_cast<uint32_t>(lrz_base.value & 0xFFFFFFFFu)},
        {lrz_base.reg + 1u, static_cast<uint32_t>((lrz_base.value >> 32u) & 0xFFFFFFFFu)},
        {lrz_pitch_reg.reg, static_cast<uint32_t>(lrz_pitch_reg.value)},
        {lrz_fc_base.reg, static_cast<uint32_t>(lrz_fc_base.value & 0xFFFFFFFFu)},
        {lrz_fc_base.reg + 1u, static_cast<uint32_t>((lrz_fc_base.value >> 32u) & 0xFFFFFFFFu)},
        {lrz_dinfo.reg, static_cast<uint32_t>(lrz_dinfo.value)},
        {lrz_cb.reg, static_cast<uint32_t>(lrz_cb.value)},
        {lrz_slice.reg, static_cast<uint32_t>(lrz_slice.value)}, // last: left out on A7XX
    };
    constexpr size_t lrz_buf_crb_n =
        sizeof(lrz_buf_crb) / sizeof(lrz_buf_crb[0]) - (CHIP >= A8XX ? 0u : 1u);
    NmEmitStatus st = writer.emit_context_reg_bunch(lrz_buf_crb, lrz_buf_crb_n);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_GRAS_LRZ_VIEW_INFO(
        .base_layer = 0u, .layer_count = 1u, .base_mip_level = 0u));
    if (st != NM_EMIT_OK) return st;

    if (!is_reuse) {
        if (!defer_lrz_clear_event) {
            st = writer.emit_reg32(GRAS_LRZ_CNTL(CHIP, .enable = true));
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_reg32(GRAS_LRZ_CNTL2(CHIP, .disable_on_wrong_dir = true, .fc_enable = true));
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_reg32(GRAS_LRZ_DEPTH_CLEAR(
            CHIP, .gras_lrz_depth_clear = std::bit_cast<float>(ds.clear_value[0])));
        if (st != NM_EMIT_OK) return st;

        if (!defer_lrz_clear_event) {
            const auto ev_clr = CP_EVENT_WRITE7_0(
                .event = LRZ_CLEAR, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
            const uint32_t w_clr = static_cast<uint32_t>(ev_clr.value);
            st = writer.emit_pkt7(CP_EVENT_WRITE7, &w_clr, 1);
            if (st != NM_EMIT_OK) return st;
        }
    } else {
        // Cross-pass reuse (Mesa tu_lrz_tiling_begin reuse + tu_lrz_before_sysmem_br errata fix):
        // LRZ buffer + fast-clear metadata were flushed by the producer pass; re-program
        // GRAS_LRZ_DEPTH_CLEAR for A7XX HW errata when lrz_write is disabled on LOAD draws.
        st = writer.emit_reg32(GRAS_LRZ_DEPTH_CLEAR(
            CHIP, .gras_lrz_depth_clear = std::bit_cast<float>(saved_clear_depth_bits)));
        if (st != NM_EMIT_OK) return st;
    }

    lrz_out.active = true;
    lrz_out.valid = true;
    lrz_out.dirty = true;
    lrz_out.last_regs_valid = false;
    return NM_EMIT_OK;
}

NmEmitStatus emit_sysmem_lrz_begin(IbWriter &writer, uint64_t lrz_scratch_va,
                                   uint32_t lrz_scratch_bytes,
                                   const NmRenderPassBeginPayload &rp,
                                   NmSysmemLrzState &lrz_out,
                                   bool is_reuse,
                                   uint32_t saved_clear_depth_bits,
                                   bool defer_lrz_clear_event) {
    return NM_CHIP_DISPATCH(writer, emit_sysmem_lrz_begin_for, writer, lrz_scratch_va, lrz_scratch_bytes, rp, lrz_out, is_reuse, saved_clear_depth_bits, defer_lrz_clear_event);
}

template <chip CHIP>
static NmEmitStatus emit_sysmem_lrz_update_for_draw_for(IbWriter &writer, NmSysmemLrzState &lrz,
                                             const NmDepthStencilPayload &ds, bool ds_valid) {
    const bool do_lrz = lrz.active && lrz.dirty;
    const bool do_zmode = lrz.zmode_dirty;
    if (!do_lrz && !do_zmode) {
        return NM_EMIT_OK;
    }
    lrz.dirty = false;
    lrz.zmode_dirty = false;

    const bool z_test = ds_valid && (ds.depth_test_enable != 0u);
    const bool z_write = ds_valid && (ds.depth_write_enable != 0u);
    const bool sten = ds_valid && (ds.stencil_enable != 0u);
    static const bool sDisableLrzV126 = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_LRZ_V126");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    // Decode stencil state once for both LRZ and DEPTH_PLANE_CNTL (EARLY_Z_LATE_Z) checks.
    bool f_on_dfail = false;
    bool b_on_dfail = false;
    bool sten_may_kill = false;
    bool sten_dep_depth = false;
    bool sten_writes = false;
    if (sten) {
        const bool front_valid = (ds.stencil_front_word & (1u << 16)) != 0u;
        const bool back_valid = (ds.stencil_back_word & (1u << 16)) != 0u;
        const enum adreno_compare_func f_func =
            front_valid ? map_compare_func(ds.stencil_front_word & 0x7u) : FUNC_ALWAYS;
        const enum adreno_stencil_op f_fail =
            front_valid ? map_stencil_op((ds.stencil_front_word >> 4) & 0x7u) : STENCIL_KEEP;
        const enum adreno_stencil_op f_zpass =
            front_valid ? map_stencil_op((ds.stencil_front_word >> 8) & 0x7u) : STENCIL_KEEP;
        const enum adreno_stencil_op f_zfail =
            front_valid ? map_stencil_op((ds.stencil_front_word >> 12) & 0x7u) : STENCIL_KEEP;
        const enum adreno_compare_func b_func =
            back_valid ? map_compare_func(ds.stencil_back_word & 0x7u) : FUNC_ALWAYS;
        const enum adreno_stencil_op b_fail =
            back_valid ? map_stencil_op((ds.stencil_back_word >> 4) & 0x7u) : STENCIL_KEEP;
        const enum adreno_stencil_op b_zpass =
            back_valid ? map_stencil_op((ds.stencil_back_word >> 8) & 0x7u) : STENCIL_KEEP;
        const enum adreno_stencil_op b_zfail =
            back_valid ? map_stencil_op((ds.stencil_back_word >> 12) & 0x7u) : STENCIL_KEEP;
        const uint32_t f_wrmask = (ds.stencil_read_write_mask >> 16) & 0xFFu;
        const uint32_t b_wrmask = (ds.stencil_read_write_mask >> 24) & 0xFFu;

        sten_may_kill = (f_func != FUNC_ALWAYS || b_func != FUNC_ALWAYS);
        f_on_dfail = (f_wrmask != 0u) && (f_fail != STENCIL_KEEP || f_zfail != STENCIL_KEEP);
        b_on_dfail = (b_wrmask != 0u) && (b_fail != STENCIL_KEEP || b_zfail != STENCIL_KEEP);
        sten_dep_depth = ((f_wrmask != 0u) && (f_zpass != f_zfail)) ||
                         ((b_wrmask != 0u) && (b_zpass != b_zfail));
        sten_writes = ((f_wrmask != 0u) && (f_fail != STENCIL_KEEP || f_zpass != STENCIL_KEEP || f_zfail != STENCIL_KEEP)) ||
                      ((b_wrmask != 0u) && (b_fail != STENCIL_KEEP || b_zpass != STENCIL_KEEP || b_zfail != STENCIL_KEEP));
    }

    uint32_t cntl_val = 0u;
    uint32_t cntl2_val = 0u;
    uint32_t rb_val = 0u;

    if (do_lrz && lrz.valid && z_test) {
        bool disable_lrz = false;
        bool temporary_disable_lrz = false;
        bool draw_disable_lrz_write = false;
        uint8_t cur_dir = 0u; // 0=UNKNOWN, 1=LESS, 2=GREATER
        bool greater = false;
        enum a6xx_lrz_dir_status hw_dir = static_cast<enum a6xx_lrz_dir_status>(0);

        // Exact Mesa tu_shader.cc:3819-3834 & tu6_calculate_lrz_state<A7XX> (tu_lrz.cc:1291-1521):
        // - no_earlyz / writes_depth / writes_sref -> pipe_force_late_z (TU_LRZ_FORCE_DISABLE_LRZ)
        // - discard / kill / writes_smask -> pipe_fs_kill_fragments (TU_LRZ_FORCE_DISABLE_WRITE only;
        //   LRZ stays valid & enabled with EARLY_Z_LATE_Z, never poisoning Depth Pre-Pass or G-Buffer!).
        const bool eff_force_late_z = lrz.pipe_force_late_z ||
            (sDisableLrzV126 && lrz.pipe_fs_kill_fragments);
        if (eff_force_late_z) {
            if (z_write && lrz.prev_dir == 0u) {
                disable_lrz = true;
            } else {
                temporary_disable_lrz = true;
            }
        }
        if (lrz.pipe_fs_kill_fragments || lrz.pipe_alpha_to_coverage) {
            draw_disable_lrz_write = true;
        }

        const enum adreno_compare_func hw_zfunc = map_compare_func(ds.depth_compare_func);
        switch (ds.depth_compare_func) {
            case NM_COMPARE_ALWAYS:
            case NM_COMPARE_NOT_EQUAL:
                if (z_write) {
                    disable_lrz = true;
                    hw_dir = LRZ_DIR_INVALID;
                } else {
                    temporary_disable_lrz = true;
                }
                break;
            case NM_COMPARE_EQUAL:
            case NM_COMPARE_NEVER:
                temporary_disable_lrz = true;
                break;
            case NM_COMPARE_GREATER:
            case NM_COMPARE_GREATER_EQUAL:
                cur_dir = 2u;
                greater = true;
                hw_dir = LRZ_DIR_GE;
                break;
            case NM_COMPARE_LESS:
            case NM_COMPARE_LESS_EQUAL:
                cur_dir = 1u;
                greater = false;
                hw_dir = LRZ_DIR_LE;
                break;
            default:
                temporary_disable_lrz = true;
                break;
        }

        if (lrz.prev_dir != 0u && cur_dir != 0u && lrz.prev_dir != cur_dir) {
            if (z_write) {
                disable_lrz = true;
            } else {
                temporary_disable_lrz = true;
            }
        }
        if (z_write && cur_dir != 0u) {
            lrz.prev_dir = cur_dir;
        }

        if (sten) {
            if (sten_may_kill) {
                // Stencil test happens after LRZ is written, so if stencil could reject fragments
                // we cannot write LRZ on this draw.
                draw_disable_lrz_write = true;
                if (sDisableLrzV126) {
                    lrz.disable_write_for_rp = true;
                }
            }
            if (f_on_dfail || b_on_dfail) {
                temporary_disable_lrz = true;
            }
            // In SYSMEM direct rendering (RM6_DIRECT_RENDER, no binning pass), draws execute strictly
            // in-order, so stencil tagging (FUNC_ALWAYS, ZFAIL=KEEP, ZPASS=REPLACE) never retroactively
            // alters earlier draws' depth (cf. Mesa tu_lrz.cc:1111 & tu_lrz_track_stencil_tag_state).
            if ((sDisableLrzV126 || lrz.is_gmem_binning) && sten_dep_depth) {
                lrz.disable_write_for_rp = true;
            }
        }

        if (sDisableLrzV126 || lrz.is_gmem_binning) {
            if (lrz.pipe_blend_reads_or_partial && z_write) {
                if (lrz.is_gmem_binning) {
                    draw_disable_lrz_write = true;
                } else {
                    lrz.disable_write_for_rp = true;
                }
            }
            if (lrz.pipe_all_color_writes_skipped && z_write) {
                if (lrz.color_written_with_z_test) {
                    lrz.disable_write_for_rp = true;
                }
            }
        }
        if (!lrz.pipe_all_color_writes_skipped) {
            lrz.color_written_with_z_test = true;
        }

        if (disable_lrz) {
            lrz.valid = false;
        }

        const bool lrz_enabled = lrz.valid && !temporary_disable_lrz;
        if (lrz_enabled) {
            const bool lrz_write =
                z_write && !lrz.disable_write_for_rp && !draw_disable_lrz_write;
            const auto g_cntl = GRAS_LRZ_CNTL(
                CHIP,
                .enable = true,
                .lrz_write = lrz_write,
                .greater = greater,
                .z_write_enable = z_write,
                .dir = hw_dir,
                .dir_write = sDisableLrzV126 ? true : z_write,
                .z_func = hw_zfunc,
            );
            const auto g_cntl2 = GRAS_LRZ_CNTL2(
                CHIP,
                .disable_on_wrong_dir = true,
                .fc_enable = true,
            );
            const auto r_cntl = A6XX_RB_LRZ_CNTL(.enable = true);
            cntl_val = static_cast<uint32_t>(g_cntl.value);
            cntl2_val = static_cast<uint32_t>(g_cntl2.value);
            rb_val = static_cast<uint32_t>(r_cntl.value);
        }
    } else if (do_lrz && lrz.valid && z_write) {
        // Depth write without depth test writes arbitrary depth -> invalidate LRZ for rest of pass.
        lrz.valid = false;
    }

    // Dynamic DEPTH_PLANE_CNTL (exact Mesa tu6_build_depth_plane_z_mode, tu_cmd_buffer.cc:8327-8410):
    // Upgrade discard/kill / alpha-to-coverage draws from A6XX_LATE_Z to A6XX_EARLY_Z_LATE_Z on A7XX
    // when legal so both Early-LRZ and Early-Z reject occluded fragments while depth/stencil still write late.
    if (!sDisableLrzV126 && lrz.has_depth_plane && !lrz.ds_is_s8_only) {
        const bool ds_test_enable = z_test || sten;
        const bool fs_kill = lrz.pipe_fs_kill_fragments || lrz.pipe_alpha_to_coverage;
        enum a6xx_ztest_mode want_z_mode = A6XX_EARLY_Z;
        if (lrz.ds_is_s8_only || (ds_test_enable && lrz.pipe_force_late_z)) {
            want_z_mode = A6XX_LATE_Z;
        } else if (fs_kill) {
            const bool z_always_or_never =
                z_test && (ds.depth_compare_func == NM_COMPARE_ALWAYS ||
                           ds.depth_compare_func == NM_COMPARE_NEVER);
            if (!lrz.has_depth_plane || !ds_test_enable || f_on_dfail || b_on_dfail ||
                lrz.pipe_sample_shading || (!z_write && !sten_writes && z_always_or_never)) {
                want_z_mode = A6XX_LATE_Z;
            } else {
                want_z_mode = A6XX_EARLY_Z_LATE_Z;
            }
        }
        const uint32_t want_z_u32 = static_cast<uint32_t>(want_z_mode);
        if (!lrz.last_z_mode_valid || lrz.last_z_mode != want_z_u32) {
            lrz.last_z_mode_valid = true;
            lrz.last_z_mode = want_z_u32;
            NmEmitStatus zst = writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = want_z_mode));
            if (zst != NM_EMIT_OK) return zst;
            zst = writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(CHIP, .z_mode = want_z_mode));
            if (zst != NM_EMIT_OK) return zst;
        }
    }

    if (!do_lrz) {
        return NM_EMIT_OK;
    }

    if (lrz.last_regs_valid &&
        lrz.last_gras_lrz_cntl == cntl_val &&
        lrz.last_gras_lrz_cntl2 == cntl2_val &&
        lrz.last_rb_lrz_cntl == rb_val) {
        return NM_EMIT_OK;
    }
    lrz.last_regs_valid = true;
    lrz.last_gras_lrz_cntl = cntl_val;
    lrz.last_gras_lrz_cntl2 = cntl2_val;
    lrz.last_rb_lrz_cntl = rb_val;

    NmEmitStatus st = writer.emit_reg32(GRAS_LRZ_CNTL(CHIP, .dword = cntl_val));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_LRZ_CNTL2(CHIP, .dword = cntl2_val));
    if (st != NM_EMIT_OK) return st;
    return writer.emit_reg32(A6XX_RB_LRZ_CNTL(.dword = rb_val));
}

NmEmitStatus emit_sysmem_lrz_update_for_draw(IbWriter &writer, NmSysmemLrzState &lrz,
                                             const NmDepthStencilPayload &ds, bool ds_valid) {
    return NM_CHIP_DISPATCH(writer, emit_sysmem_lrz_update_for_draw_for, writer, lrz, ds, ds_valid);
}

template <chip CHIP>
static NmEmitStatus emit_sysmem_lrz_end_for(IbWriter &writer, NmSysmemLrzState &lrz) {
    if (!lrz.active) {
        return NM_EMIT_OK;
    }
    const bool flush_for_reuse = lrz.keep_for_next_pass && lrz.valid;
    lrz.active = false;
    lrz.dirty = false;
    NmEmitStatus st = NM_EMIT_OK;
    if (flush_for_reuse) {
        // Exact Mesa tu_lrz_tiling_end (tu_lrz.cc:795-800): keep enable + fc_enable + disable_on_wrong_dir
        // set during LRZ_FLUSH_INVALIDATE so HW writes out fast-clear + direction metadata to DDR!
        st = writer.emit_reg32(GRAS_LRZ_CNTL(CHIP, .enable = true));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_LRZ_CNTL2(CHIP, .disable_on_wrong_dir = true, .fc_enable = true));
        if (st != NM_EMIT_OK) return st;
        const auto ev_flush = CP_EVENT_WRITE7_0(
            .event = LRZ_FLUSH_INVALIDATE, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
        const uint32_t w_flush = static_cast<uint32_t>(ev_flush.value);
        st = writer.emit_pkt7(CP_EVENT_WRITE7, &w_flush, 1);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_LRZ_CNTL(CHIP, .enable = false));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_LRZ_CNTL2(CHIP, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
        return writer.emit_reg32(A6XX_RB_LRZ_CNTL(.enable = false));
    }
    lrz.valid = false;
    st = writer.emit_reg32(GRAS_LRZ_CNTL(CHIP, .enable = false));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_LRZ_CNTL2(CHIP, .dword = 0u));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_LRZ_CNTL(.enable = false));
    if (st != NM_EMIT_OK) return st;
    const auto ev_flush = CP_EVENT_WRITE7_0(
        .event = LRZ_FLUSH_INVALIDATE, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
    const uint32_t w_flush = static_cast<uint32_t>(ev_flush.value);
    return writer.emit_pkt7(CP_EVENT_WRITE7, &w_flush, 1);
}

NmEmitStatus emit_sysmem_lrz_end(IbWriter &writer, NmSysmemLrzState &lrz) {
    return NM_CHIP_DISPATCH(writer, emit_sysmem_lrz_end_for, writer, lrz);
}

NmEmitStatus emit_graphics_constants(IbWriter &writer, uint32_t stage, uint32_t dst_off_vec4s,
                                     const uint8_t *data, uint32_t byte_len) {
    if (byte_len == 0 || !data) {
        return NM_EMIT_OK;
    }
    enum a6xx_state_block blk = SB6_VS_SHADER;
    enum adreno_pm4_type3_packets pkt_op = CP_LOAD_STATE6_GEOM;
    if (stage == 0) {
        blk = SB6_VS_SHADER;
        pkt_op = CP_LOAD_STATE6_GEOM;
    } else if (stage == 4) {
        blk = SB6_FS_SHADER;
        pkt_op = CP_LOAD_STATE6_FRAG;
    } else if (stage == 5) {
        // Compute stage immediate constants (SB6_CS_SHADER, #203.2).
        blk = SB6_CS_SHADER;
        pkt_op = CP_LOAD_STATE6_FRAG;
    } else {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t num_vec4s = (byte_len + 15u) / 16u;
    if (dst_off_vec4s >= 512u || num_vec4s > 512u || dst_off_vec4s + num_vec4s > 512u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t dwords = num_vec4s * 4u;
    const auto ls0 = CP_LOAD_STATE6_0(
        .dst_off = dst_off_vec4s,
        .state_type = ST6_CONSTANTS,
        .state_src = SS6_DIRECT,
        .state_block = blk,
        .num_unit = num_vec4s,
    );
    const uint32_t pkt_words = 3u + dwords;
    if (pkt_words <= 256u) {
        uint32_t stack_pkt[256];
        stack_pkt[0] = static_cast<uint32_t>(ls0.value);
        stack_pkt[1] = 0u;
        stack_pkt[2] = 0u;
        std::memcpy(stack_pkt + 3, data, byte_len);
        const uint32_t tail_rem = byte_len & 15u;
        if (tail_rem != 0u) {
            std::memset(reinterpret_cast<uint8_t *>(stack_pkt + 3) + byte_len, 0, 16u - tail_rem);
        }
        return writer.emit_pkt7(pkt_op, stack_pkt, pkt_words);
    }
    std::vector<uint32_t> pkt(pkt_words, 0);
    pkt[0] = static_cast<uint32_t>(ls0.value);
    std::memcpy(pkt.data() + 3, data, byte_len);
    return writer.emit_pkt7(pkt_op, pkt.data(), pkt_words);
}

NmEmitStatus emit_graphics_constants_indirect(IbWriter &writer, uint32_t stage, uint32_t dst_off_vec4s,
                                              uint64_t src_va, uint32_t num_vec4s) {
    if (num_vec4s == 0u) return NM_EMIT_OK;
    // Adreno A6xx/A7xx CP_LOAD_STATE6(ST6_CONSTANTS, SS6_INDIRECT) transfers in 4-vec4 (64B)
    // const_upload_unit bursts (Mesa fd6_const.cc:112-114, tu_clear_blit.cc:1315).
    if (src_va == 0ULL || (src_va & 0x3FULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if ((dst_off_vec4s & 3u) != 0u || (num_vec4s & 3u) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    a6xx_state_block blk = SB6_VS_SHADER;
    adreno_pm4_type3_packets pkt_op = CP_LOAD_STATE6_GEOM;
    if (stage == 0u) {
        blk = SB6_VS_SHADER;
        pkt_op = CP_LOAD_STATE6_GEOM;
    } else if (stage == 4u) {
        blk = SB6_FS_SHADER;
        pkt_op = CP_LOAD_STATE6_FRAG;
    } else if (stage == 5u) {
        blk = SB6_CS_SHADER;
        pkt_op = CP_LOAD_STATE6_FRAG;
    } else {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (dst_off_vec4s >= 512u || num_vec4s > 512u || dst_off_vec4s + num_vec4s > 512u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const auto ls0 = CP_LOAD_STATE6_0(
        .dst_off = dst_off_vec4s,
        .state_type = ST6_CONSTANTS,
        .state_src = SS6_INDIRECT,
        .state_block = blk,
        .num_unit = num_vec4s,
    );
    const uint32_t pkt[3] = {
        static_cast<uint32_t>(ls0.value),
        static_cast<uint32_t>(src_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((src_va >> 32u) & 0xFFFFFFFFu),
    };
    return writer.emit_pkt7(pkt_op, pkt, 3u);
}

template <chip CHIP>
static NmEmitStatus emit_graphics_bindless_for(IbWriter &writer, uint32_t slot, uint64_t bindless_va,
                                    bool emit_update_cntl) {
    if (slot >= 8 || bindless_va == 0 || (bindless_va & 0x3Fu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    const auto bl = __SP_GFX_BINDLESS_BASE_DESCRIPTOR<CHIP>(
        slot, {.desc_size = BINDLESS_DESCRIPTOR_64B, .qword = bindless_va});
    NmEmitStatus st = writer.emit_reg64(bl, 0);
    if (st != NM_EMIT_OK) return st;
    if (!emit_update_cntl) return NM_EMIT_OK;
    return emit_graphics_bindless_update(writer, static_cast<uint8_t>(1u << slot));
}

NmEmitStatus emit_graphics_bindless(IbWriter &writer, uint32_t slot, uint64_t bindless_va,
                                    bool emit_update_cntl) {
    return NM_CHIP_DISPATCH(writer, emit_graphics_bindless_for, writer, slot, bindless_va, emit_update_cntl);
}

template <chip CHIP>
static NmEmitStatus emit_graphics_bindless_update_for(IbWriter &writer, uint8_t slot_mask) {
    static const bool sBindlessUpdAll = []() {
        const char *e = std::getenv("NATIVE_METAL_BINDLESS_UPD_ALL");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const uint32_t eff_mask = (sBindlessUpdAll || slot_mask == 0u) ? 0xFFu : static_cast<uint32_t>(slot_mask);
    return writer.emit_reg32(SP_UPDATE_CNTL(CHIP, .gfx_bindless = eff_mask));
}

NmEmitStatus emit_graphics_bindless_update(IbWriter &writer, uint8_t slot_mask) {
    return NM_CHIP_DISPATCH(writer, emit_graphics_bindless_update_for, writer, slot_mask);
}

template <chip CHIP>
static NmEmitStatus emit_compute_bindless_for(IbWriter &writer, uint32_t slot, uint64_t bindless_va) {
    if (slot >= 8 || bindless_va == 0 || (bindless_va & 0x3Fu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    const auto bl = __SP_CS_BINDLESS_BASE_DESCRIPTOR<CHIP>(
        slot, {.desc_size = BINDLESS_DESCRIPTOR_64B, .qword = bindless_va});
    NmEmitStatus st = writer.emit_reg64(bl, 0);
    if (st != NM_EMIT_OK) return st;
    return writer.emit_reg32(SP_UPDATE_CNTL(CHIP, .cs_bindless = 0xFFu));
}

NmEmitStatus emit_compute_bindless(IbWriter &writer, uint32_t slot, uint64_t bindless_va) {
    return NM_CHIP_DISPATCH(writer, emit_compute_bindless_for, writer, slot, bindless_va);
}

NmEmitStatus emit_shader_ubo_state(IbWriter &writer, uint32_t stage, uint32_t ubo_idx,
                                   uint64_t va, uint64_t size_bytes) {
    if (ubo_idx >= 16u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (va != 0 && size_bytes != 0 && (va & 0xFu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    enum a6xx_state_block blk = SB6_VS_SHADER;
    enum adreno_pm4_type3_packets pkt_op = CP_LOAD_STATE6_GEOM;
    if (stage == 0) {
        blk = SB6_VS_SHADER;
        pkt_op = CP_LOAD_STATE6_GEOM;
    } else if (stage == 4) {
        blk = SB6_FS_SHADER;
        pkt_op = CP_LOAD_STATE6_FRAG;
    } else if (stage == 5) {
        blk = SB6_CS_SHADER;
        pkt_op = CP_LOAD_STATE6_FRAG;
    } else {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    uint32_t ubo0 = 0u;
    uint32_t ubo1 = 0u;
    if (va != 0 && size_bytes != 0) {
        uint64_t vec4s = (size_bytes + 15ULL) / 16ULL;
        if (vec4s > 0x7FFFULL) vec4s = 0x7FFFULL;
        ubo0 = A6XX_UBO_0_BASE_LO(static_cast<uint32_t>(va & 0xFFFFFFFFULL));
        ubo1 = A6XX_UBO_1_BASE_HI(static_cast<uint32_t>((va >> 32u) & 0x1FFFFULL)) |
               A6XX_UBO_1_SIZE(static_cast<uint32_t>(vec4s));
    }
    const auto ls0 = CP_LOAD_STATE6_0(
        .dst_off = ubo_idx,
        .state_type = ST6_UBO,
        .state_src = SS6_DIRECT,
        .state_block = blk,
        .num_unit = 1,
    );
    const uint32_t pkt[5] = {
        static_cast<uint32_t>(ls0.value),
        0u,
        0u,
        ubo0,
        ubo1,
    };
    return writer.emit_pkt7(pkt_op, pkt, 5);
}

template <chip CHIP>
static NmEmitStatus emit_fs_prefetch_state_for(IbWriter &writer, const NmFsPrefetchPayload &pl) {
    if (pl.count > 4u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const auto cntl = A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL(
        .count = pl.count,
        .ij_write_disable = (pl.ij_write_disable != 0),
        .endofquad = (pl.end_of_quad != 0),
        .constslotid = 0x1FFu,
        .constslotid4coord = 0x1FFu,
    );
    uint32_t load_words[5] = {static_cast<uint32_t>(cntl.value), 0, 0, 0, 0};
    for (uint32_t i = 0; i < pl.count; ++i) {
        const auto &c = pl.cmds[i];
        // Tighten samp_id/tex_id to exact 3-bit A7XX fields (a6xx.xml:4088-4089, #203.6).
        if (c.src > 0x7Fu || c.samp_id > 7u || c.tex_id > 7u || c.dst > 0x3Fu ||
            c.wrmask > 0xFu || c.cmd > 7u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const auto cmd_reg = SP_PS_INITIAL_TEX_LOAD_CMD(
            CHIP, static_cast<int>(i),
            .src = c.src,
            .samp_id = c.samp_id,
            .tex_id = c.tex_id,
            .dst = c.dst,
            .wrmask = c.wrmask,
            .half = (c.half_precision != 0),
            .bindless = (c.bindless != 0),
            .cmd = static_cast<enum a6xx_tex_prefetch_cmd>(c.cmd),
        );
        load_words[1 + i] = static_cast<uint32_t>(cmd_reg.value);
    }
    NmEmitStatus st = writer.emit_pkt4(cntl.reg, load_words, 1u + pl.count);
    if (st != NM_EMIT_OK) return st;

    if (pl.count > 0) {
        uint32_t idx_words[4] = {0, 0, 0, 0};
        for (uint32_t i = 0; i < pl.count; ++i) {
            const auto &c = pl.cmds[i];
            const auto idx_reg = A6XX_SP_PS_INITIAL_TEX_INDEX_CMD(
                i,
                .samp_id = c.samp_bindless_id,
                .tex_id = c.tex_bindless_id,
            );
            idx_words[i] = static_cast<uint32_t>(idx_reg.value);
        }
        st = writer.emit_pkt4(REG_A6XX_SP_PS_INITIAL_TEX_INDEX_CMD(0), idx_words, pl.count);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_fs_prefetch_state(IbWriter &writer, const NmFsPrefetchPayload &pl) {
    return NM_CHIP_DISPATCH(writer, emit_fs_prefetch_state_for, writer, pl);
}

static NmEmitStatus emit_vs_driver_params(IbWriter &writer, uint32_t dst_off_vec4,
                                          uint32_t dp_dwords, uint32_t draw_id,
                                          uint32_t vtxid_base, uint32_t instid_base) {
    if (dp_dwords == 0u) return NM_EMIT_OK;
    if (dst_off_vec4 >= 512u) return NM_EMIT_ERR_INVALID_ARGUMENT;
    // Match Mesa tu_cmd_buffer.cc:8959-8961 (IR3_DP_VS: draw_id=0, vtxid_base=1, instid_base=2).
    const auto ls0 = CP_LOAD_STATE6_0(
        .dst_off = dst_off_vec4,
        .state_type = ST6_CONSTANTS,
        .state_src = SS6_DIRECT,
        .state_block = SB6_VS_SHADER,
        .num_unit = 1,
    );
    const uint32_t pkt[7] = {
        static_cast<uint32_t>(ls0.value),
        0u,
        0u,
        draw_id,
        vtxid_base,
        instid_base,
        0u,
    };
    return writer.emit_pkt7(CP_LOAD_STATE6_GEOM, pkt, 7);
}

template <chip CHIP>
static NmEmitStatus emit_draw_primitives_for(IbWriter &writer, uint32_t prim_type, uint32_t vertex_start,
                                  uint32_t vertex_count, uint32_t instance_count,
                                  uint32_t base_instance, uint32_t vs_dp_offset_vec4,
                                  uint32_t vs_dp_dwords, bool emit_prim_restart,
                                  bool emit_vfd_idx_off, bool emit_vfd_inst_off,
                                  bool emit_vs_dp) {
    if (vertex_count == 0 || instance_count == 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    bool valid = false;
    const auto pt = map_prim_type(prim_type, valid);
    if (!valid) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmEmitStatus st = NM_EMIT_OK;
    if (emit_vfd_idx_off) {
        st = writer.emit_reg32(A6XX_VFD_INDEX_OFFSET(.dword = vertex_start));
        if (st != NM_EMIT_OK) return st;
    }
    if (emit_vfd_inst_off) {
        st = writer.emit_reg32(A6XX_VFD_INSTANCE_START_OFFSET(.dword = base_instance));
        if (st != NM_EMIT_OK) return st;
    }
    if (emit_vs_dp) {
        st = emit_vs_driver_params(writer, vs_dp_offset_vec4, vs_dp_dwords, 0u, vertex_start, base_instance);
        if (st != NM_EMIT_OK) return st;
    }
    // Non-indexed draws (DI_SRC_SEL_AUTO_INDEX): disable primitive restart so auto-index >= 65535
    // never spuriously cuts primitives if a prior indexed draw left PC_CNTL.PRIMITIVE_RESTART = 1.
    if (emit_prim_restart) {
        st = writer.emit_reg32(PC_CNTL(CHIP, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(CHIP, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
    }

    const auto d0 = CP_DRAW_INDX_OFFSET_0(
        .prim_type = pt,
        .source_select = DI_SRC_SEL_AUTO_INDEX,
        .vis_cull = USE_VISIBILITY,
    );
    const uint32_t pkt[3] = {
        static_cast<uint32_t>(d0.value),
        instance_count,
        vertex_count,
    };
    return writer.emit_pkt7(CP_DRAW_INDX_OFFSET, pkt, 3);
}

NmEmitStatus emit_draw_primitives(IbWriter &writer, uint32_t prim_type, uint32_t vertex_start,
                                  uint32_t vertex_count, uint32_t instance_count,
                                  uint32_t base_instance, uint32_t vs_dp_offset_vec4,
                                  uint32_t vs_dp_dwords, bool emit_prim_restart,
                                  bool emit_vfd_idx_off, bool emit_vfd_inst_off,
                                  bool emit_vs_dp) {
    return NM_CHIP_DISPATCH(writer, emit_draw_primitives_for, writer, prim_type, vertex_start, vertex_count, instance_count, base_instance, vs_dp_offset_vec4, vs_dp_dwords, emit_prim_restart, emit_vfd_idx_off, emit_vfd_inst_off, emit_vs_dp);
}

template <chip CHIP>
static NmEmitStatus emit_draw_indexed_primitives_for(IbWriter &writer, uint32_t prim_type, uint64_t idx_va,
                                          uint32_t index_type, uint32_t index_count,
                                          uint32_t instance_count, int32_t vertex_offset,
                                          uint32_t base_instance, uint64_t idx_bytes,
                                          uint32_t vs_dp_offset_vec4, uint32_t vs_dp_dwords,
                                          bool prim_restart_enable,
                                          bool has_custom_restart_index,
                                          uint32_t custom_restart_index,
                                          bool emit_prim_restart,
                                          bool emit_vfd_idx_off,
                                          bool emit_vfd_inst_off,
                                          bool emit_vs_dp) {
    if (index_count == 0 || instance_count == 0 || idx_va == 0 || idx_bytes == 0 ||
        idx_bytes > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const bool is_u32 = (index_type == NM_INDEX_TYPE_UINT32);
    if (index_type != NM_INDEX_TYPE_UINT16 && !is_u32) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t elem_bytes = is_u32 ? 4u : 2u;
    const uint64_t max_indices = idx_bytes / elem_bytes;
    if (max_indices == 0 || max_indices > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((is_u32 && (idx_va & 3u) != 0) || (!is_u32 && (idx_va & 1u) != 0)) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    bool valid = false;
    const auto pt = map_prim_type(prim_type, valid);
    if (!valid) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    NmEmitStatus st = NM_EMIT_OK;
    if (emit_vfd_idx_off) {
        st = writer.emit_reg32(A6XX_VFD_INDEX_OFFSET(.dword = static_cast<uint32_t>(vertex_offset)));
        if (st != NM_EMIT_OK) return st;
    }
    if (emit_vfd_inst_off) {
        st = writer.emit_reg32(A6XX_VFD_INSTANCE_START_OFFSET(.dword = base_instance));
        if (st != NM_EMIT_OK) return st;
    }
    if (emit_vs_dp) {
        st = emit_vs_driver_params(writer, vs_dp_offset_vec4, vs_dp_dwords, 0u,
                                   static_cast<uint32_t>(vertex_offset), base_instance);
        if (st != NM_EMIT_OK) return st;
    }

    // Adreno 740 HW Primitive Restart (golden 04_system_apps__pid417__sub2.txt:2799-2807):
    // Metal enables primitive restart by default for all indexed draws (0xFFFF for U16, 0xFFFFFFFF
    // for U32) with optional SPI override via setPrimitiveRestartEnabled[:index:].
    if (emit_prim_restart) {
        if (prim_restart_enable) {
            const uint32_t restart_idx = has_custom_restart_index
                ? (is_u32 ? custom_restart_index : (custom_restart_index & 0xFFFFu))
                : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu);
            st = writer.emit_reg32(PC_RESTART_INDEX(CHIP, .pc_restart_index = restart_idx));
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_reg32(PC_CNTL(CHIP, .primitive_restart = prim_restart_enable));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(CHIP, .primitive_restart = prim_restart_enable));
        if (st != NM_EMIT_OK) return st;
    }

    const auto d0 = CP_DRAW_INDX_OFFSET_0(
        .prim_type = pt,
        .source_select = DI_SRC_SEL_DMA,
        .vis_cull = USE_VISIBILITY,
        .index_size = is_u32 ? INDEX4_SIZE_32_BIT : INDEX4_SIZE_16_BIT,
    );
    // Word 6 is MAX_INDICES (element count, NOT byte length; Mesa tu_cmd_buffer.cc:9085, #336 P0 #4).
    const uint32_t pkt[7] = {
        static_cast<uint32_t>(d0.value),
        instance_count,
        index_count,
        0, // FIRST_INDX (already baked into idx_va)
        static_cast<uint32_t>(idx_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((idx_va >> 32) & 0xFFFFFFFFu),
        static_cast<uint32_t>(max_indices),
    };
    return writer.emit_pkt7(CP_DRAW_INDX_OFFSET, pkt, 7);
}

NmEmitStatus emit_draw_indexed_primitives(IbWriter &writer, uint32_t prim_type, uint64_t idx_va,
                                          uint32_t index_type, uint32_t index_count,
                                          uint32_t instance_count, int32_t vertex_offset,
                                          uint32_t base_instance, uint64_t idx_bytes,
                                          uint32_t vs_dp_offset_vec4, uint32_t vs_dp_dwords,
                                          bool prim_restart_enable,
                                          bool has_custom_restart_index,
                                          uint32_t custom_restart_index,
                                          bool emit_prim_restart,
                                          bool emit_vfd_idx_off,
                                          bool emit_vfd_inst_off,
                                          bool emit_vs_dp) {
    return NM_CHIP_DISPATCH(writer, emit_draw_indexed_primitives_for, writer, prim_type, idx_va, index_type, index_count, instance_count, vertex_offset, base_instance, idx_bytes, vs_dp_offset_vec4, vs_dp_dwords, prim_restart_enable, has_custom_restart_index, custom_restart_index, emit_prim_restart, emit_vfd_idx_off, emit_vfd_inst_off, emit_vs_dp);
}

// Phase 3 Layer 6: Adreno 740 non-indexed indirect draw via CP_DRAW_INDIRECT_MULTI
// (INDIRECT_OP_NORMAL), matching Mesa 85fda3b36405 tu_cmd_buffer.cc:9257-9264 & fd6_draw.cc:178.
// Consumes standard 16B MTLDrawPrimitivesIndirectArguments {vertexCount, instanceCount, vertexStart, baseInstance}.
template <chip CHIP>
static NmEmitStatus emit_draw_primitives_indirect_for(IbWriter &writer, uint32_t prim_type,
                                           uint64_t indirect_va, uint32_t draw_count,
                                           uint32_t stride, uint32_t vs_dp_dst_off,
                                           bool emit_wfm, bool emit_prim_restart) {
    if (indirect_va == 0 || draw_count == 0 || stride < 16u || vs_dp_dst_off >= 512u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((indirect_va & 3u) != 0u || (stride & 3u) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    bool valid = false;
    const auto pt = map_prim_type(prim_type, valid);
    if (!valid) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmEmitStatus st = NM_EMIT_OK;
    if (emit_wfm) {
        // Wait for ME writes so compute-generated indirect args are visible to CP PFP.
        st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    if (emit_prim_restart) {
        st = writer.emit_reg32(PC_CNTL(CHIP, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(CHIP, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t w0 =
        A6XX_CP_DRAW_INDIRECT_MULTI_0_PRIM_TYPE(pt) |
        A6XX_CP_DRAW_INDIRECT_MULTI_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
        A6XX_CP_DRAW_INDIRECT_MULTI_0_VIS_CULL(USE_VISIBILITY);
    const uint32_t w1 =
        A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_NORMAL) |
        A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(vs_dp_dst_off);
    const uint32_t pkt[6] = {
        w0,
        w1,
        draw_count,
        static_cast<uint32_t>(indirect_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((indirect_va >> 32u) & 0xFFFFFFFFu),
        stride,
    };
    return writer.emit_pkt7(CP_DRAW_INDIRECT_MULTI, pkt, 6);
}

NmEmitStatus emit_draw_primitives_indirect(IbWriter &writer, uint32_t prim_type,
                                           uint64_t indirect_va, uint32_t draw_count,
                                           uint32_t stride, uint32_t vs_dp_dst_off,
                                           bool emit_wfm, bool emit_prim_restart) {
    return NM_CHIP_DISPATCH(writer, emit_draw_primitives_indirect_for, writer, prim_type, indirect_va, draw_count, stride, vs_dp_dst_off, emit_wfm, emit_prim_restart);
}

// Phase 3 Layer 6: Adreno 740 indexed indirect draw via CP_DRAW_INDIRECT_MULTI
// (INDIRECT_OP_INDEXED), matching Mesa 85fda3b36405 tu_cmd_buffer.cc:9288-9297 & fd6_draw.cc:137.
// Consumes standard 20B MTLDrawIndexedPrimitivesIndirectArguments
// {indexCount, instanceCount, indexStart, baseVertex, baseInstance}.
template <chip CHIP>
static NmEmitStatus emit_draw_indexed_primitives_indirect_for(IbWriter &writer, uint32_t prim_type,
                                                   uint64_t idx_va, uint32_t index_type,
                                                   uint32_t max_indices, uint64_t indirect_va,
                                                   uint32_t draw_count, uint32_t stride,
                                                   uint32_t vs_dp_dst_off,
                                                   bool prim_restart_enable,
                                                   bool has_custom_restart_index,
                                                   uint32_t custom_restart_index,
                                                   bool emit_wfm, bool emit_prim_restart) {
    if (idx_va == 0 || max_indices == 0 || indirect_va == 0 || draw_count == 0 || stride < 20u ||
        vs_dp_dst_off >= 512u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const bool is_u32 = (index_type == NM_INDEX_TYPE_UINT32);
    if (index_type != NM_INDEX_TYPE_UINT16 && !is_u32) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((is_u32 && (idx_va & 3u) != 0u) || (!is_u32 && (idx_va & 1u) != 0u) ||
        (indirect_va & 3u) != 0u || (stride & 3u) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    bool valid = false;
    const auto pt = map_prim_type(prim_type, valid);
    if (!valid) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmEmitStatus st = NM_EMIT_OK;
    if (emit_wfm) {
        st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    if (emit_prim_restart) {
        if (prim_restart_enable) {
            const uint32_t restart_idx = has_custom_restart_index
                ? (is_u32 ? custom_restart_index : (custom_restart_index & 0xFFFFu))
                : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu);
            st = writer.emit_reg32(PC_RESTART_INDEX(CHIP, .pc_restart_index = restart_idx));
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_reg32(PC_CNTL(CHIP, .primitive_restart = prim_restart_enable));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(CHIP, .primitive_restart = prim_restart_enable));
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t w0 =
        A6XX_CP_DRAW_INDIRECT_MULTI_0_PRIM_TYPE(pt) |
        A6XX_CP_DRAW_INDIRECT_MULTI_0_SOURCE_SELECT(DI_SRC_SEL_DMA) |
        A6XX_CP_DRAW_INDIRECT_MULTI_0_VIS_CULL(USE_VISIBILITY) |
        A6XX_CP_DRAW_INDIRECT_MULTI_0_INDEX_SIZE(is_u32 ? INDEX4_SIZE_32_BIT : INDEX4_SIZE_16_BIT);
    const uint32_t w1 =
        A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_INDEXED) |
        A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(vs_dp_dst_off);
    const uint32_t pkt[9] = {
        w0,
        w1,
        draw_count,
        static_cast<uint32_t>(idx_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((idx_va >> 32u) & 0xFFFFFFFFu),
        max_indices,
        static_cast<uint32_t>(indirect_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((indirect_va >> 32u) & 0xFFFFFFFFu),
        stride,
    };
    return writer.emit_pkt7(CP_DRAW_INDIRECT_MULTI, pkt, 9);
}

NmEmitStatus emit_draw_indexed_primitives_indirect(IbWriter &writer, uint32_t prim_type,
                                                   uint64_t idx_va, uint32_t index_type,
                                                   uint32_t max_indices, uint64_t indirect_va,
                                                   uint32_t draw_count, uint32_t stride,
                                                   uint32_t vs_dp_dst_off,
                                                   bool prim_restart_enable,
                                                   bool has_custom_restart_index,
                                                   uint32_t custom_restart_index,
                                                   bool emit_wfm, bool emit_prim_restart) {
    return NM_CHIP_DISPATCH(writer, emit_draw_indexed_primitives_indirect_for, writer, prim_type, idx_va, index_type, max_indices, indirect_va, draw_count, stride, vs_dp_dst_off, prim_restart_enable, has_custom_restart_index, custom_restart_index, emit_wfm, emit_prim_restart);
}

NmEmitStatus emit_oq_init(IbWriter &writer, uint64_t oq_scratch_va, uint32_t slot_count,
                          bool wait_mem_writes) {
    if (slot_count == 0u) return NM_EMIT_OK;
    if (oq_scratch_va == 0ULL || (oq_scratch_va & 31ULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    for (uint32_t k = 0u; k < slot_count; ++k) {
        const uint64_t accum_va = oq_scratch_va + static_cast<uint64_t>(k) * 32ULL + 8ULL;
        const uint32_t mw_pkt[4] = {
            static_cast<uint32_t>(accum_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((accum_va >> 32u) & 0xFFFFFFFFu),
            0u,
            0u,
        };
        const NmEmitStatus st = writer.emit_pkt7(CP_MEM_WRITE, mw_pkt, 4);
        if (st != NM_EMIT_OK) return st;
    }
    if (wait_mem_writes) {
        return writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_oq_begin(IbWriter &writer, uint64_t slot_va, bool need_wfi) {
    if (slot_va == 0ULL || (slot_va & 31ULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (need_wfi) {
        const NmEmitStatus st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    NmEmitStatus st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.copy = true));
    if (st != NM_EMIT_OK) return st;
    const auto ev0 = CP_EVENT_WRITE7_0(
        .event = ZPASS_DONE,
        .write_sample_count = true,
    );
    const uint32_t pkt[3] = {
        static_cast<uint32_t>(ev0.value),
        static_cast<uint32_t>(slot_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((slot_va >> 32u) & 0xFFFFFFFFu),
    };
    return writer.emit_pkt7(CP_EVENT_WRITE7, pkt, 3);
}

NmEmitStatus emit_oq_end(IbWriter &writer, uint64_t slot_va) {
    if (slot_va == 0ULL || (slot_va & 31ULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    const auto ev0 = CP_EVENT_WRITE7_0(
        .event = ZPASS_DONE,
        .write_sample_count = true,
        .sample_count_end_offset = true,
        .write_accum_sample_count_diff = true,
    );
    const uint32_t pkt[3] = {
        static_cast<uint32_t>(ev0.value),
        static_cast<uint32_t>(slot_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((slot_va >> 32u) & 0xFFFFFFFFu),
    };
    return writer.emit_pkt7(CP_EVENT_WRITE7, pkt, 3);
}

NmEmitStatus emit_oq_epilogue(IbWriter &writer, uint64_t oq_scratch_va, uint64_t vis_buf_va,
                              bool vis_accumulate, const NmOqSlotDesc *slots, uint32_t slot_count) {
    if (slot_count == 0u) return NM_EMIT_OK;
    if (!slots || oq_scratch_va == 0ULL || (oq_scratch_va & 31ULL) != 0ULL ||
        vis_buf_va == 0ULL || (vis_buf_va & 7ULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmEmitStatus st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    // The ZPASS_DONE accumulators are read below (Turnip emit_end_occlusion_query: emit_counter_barrier).
    st = writer.emit_counter_barrier();
    if (st != NM_EMIT_OK) return st;

    // Pre-zero Reset Boolean slots together so a single CP_WAIT_MEM_WRITES covers all of them
    // before CP_COND_WRITE5 conditionally writes 1u on nonzero 64-bit accum counts.
    if (!vis_accumulate) {
        bool zeroed_any = false;
        for (uint32_t k = 0u; k < slot_count; ++k) {
            if (slots[k].mode != NM_VISIBILITY_RESULT_BOOLEAN) continue;
            const uint64_t dst_va = vis_buf_va + slots[k].offset;
            const uint32_t mw_pkt[4] = {
                static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
                static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
                0u,
                0u,
            };
            st = writer.emit_pkt7(CP_MEM_WRITE, mw_pkt, 4);
            if (st != NM_EMIT_OK) return st;
            zeroed_any = true;
        }
        if (zeroed_any) {
            st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
    }

    for (uint32_t k = 0u; k < slot_count; ++k) {
        const uint64_t accum_va = oq_scratch_va + static_cast<uint64_t>(k) * 32ULL + 8ULL;
        const uint64_t dst_va = vis_buf_va + slots[k].offset;
        if (slots[k].mode == NM_VISIBILITY_RESULT_COUNTING) {
            if (!vis_accumulate) {
                const auto m2m0 = CP_MEM_TO_MEM_0(._double = true, .wait_for_mem_writes = false);
                const uint32_t pkt[5] = {
                    static_cast<uint32_t>(m2m0.value),
                    static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
                    static_cast<uint32_t>(accum_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((accum_va >> 32u) & 0xFFFFFFFFu),
                };
                st = writer.emit_pkt7(CP_MEM_TO_MEM, pkt, 5);
                if (st != NM_EMIT_OK) return st;
            } else {
                const auto m2m0 = CP_MEM_TO_MEM_0(._double = true, .wait_for_mem_writes = false);
                const uint32_t pkt[7] = {
                    static_cast<uint32_t>(m2m0.value),
                    static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
                    static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
                    static_cast<uint32_t>(accum_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((accum_va >> 32u) & 0xFFFFFFFFu),
                };
                st = writer.emit_pkt7(CP_MEM_TO_MEM, pkt, 7);
                if (st != NM_EMIT_OK) return st;
            }
        } else if (slots[k].mode == NM_VISIBILITY_RESULT_BOOLEAN) {
            const auto cw0 = CP_COND_WRITE5_0(
                .function = WRITE_NE,
                .signed_compare = false,
                .poll = POLL_MEMORY,
                .write_memory = true,
            );
            for (uint64_t half = 0ULL; half <= 4ULL; half += 4ULL) {
                const uint64_t poll_va = accum_va + half;
                const uint32_t cw_pkt[8] = {
                    static_cast<uint32_t>(cw0.value),
                    static_cast<uint32_t>(poll_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((poll_va >> 32u) & 0xFFFFFFFFu),
                    0u,
                    0xFFFFFFFFu,
                    static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
                    1u,
                };
                st = writer.emit_pkt7(CP_COND_WRITE5, cw_pkt, 8);
                if (st != NM_EMIT_OK) return st;
            }
        } else {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }

    // Restore default sample counter state and drain writes + invalidate UCHE so subsequent
    // compute/indirect/shader consumers never observe stale cached lines.
    st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.disable = false, .copy = false));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_a740_safe_uche_invalidate();
    if (st != NM_EMIT_OK) return st;
    return writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
}

} // namespace nm::pm4
