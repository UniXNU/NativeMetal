// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adreno 830 (Gen8 / 0x44050001) Sysmem 3D Graphics PM4 Emitter (Phase 3).
// Cross-checked against Mesa 6faf5977d56f (tu_cmd_buffer.cc, tu_pipeline.cc, tu_shader.cc,
// tu_clear_blit.cc, tu_query_pool.cc, fd6_gmem_cache.h, a6xx.xml).
// Strictly isolated from A740/A750 paths and CP_PROTECT-clean against Sm8750Gpu A830HwInit.h.

#include "sysmem_3d_a830.hpp"

#include "pm4_a740/gmem_a740.h"
#include "pm4_a740/ubwc_a830.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace nm::pm4::a830 {
namespace {

bool a830_sysmem_fast_chain_disabled() {
    static const bool sDisabled = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_SYSMEM_FAST_CHAIN");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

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

uint32_t f32_to_f16_bits(float v) {
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 128) {
        return sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u);
    }
    if (exp > 15) return sign | 0x7C00u;
    if (exp < -14) {
        if (exp < -24) return sign;
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return sign | h;
    }
    uint32_t h = (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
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
        case NM_FMT_RGB10A2_UINT:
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

bool is_float_color_format(uint16_t fmt) {
    switch (fmt) {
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
}

bool is_color_render_format(uint16_t fmt) {
    if (fmt == NM_FMT_NONE || fmt == NM_FMT_DEPTH16_UNORM ||
        fmt == NM_FMT_DEPTH32_FLOAT || fmt == NM_FMT_STENCIL8 ||
        fmt == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        return false;
    }
    enum a3xx_color_swap sw{};
    enum adreno_2d_ifmt ifmt{};
    bool srgb = false;
    return map_a830_pixel_format(fmt, sw, ifmt, srgb) != FMT6_NONE;
}

void pack_a2d_clear_color(uint16_t fmt, const uint32_t clear_bits[4],
                          enum adreno_2d_ifmt clear_ifmt, bool is_srgb, uint32_t out_dw[4]) {
    if (fmt == NM_FMT_A8_UNORM) {
        out_dw[0] = 0u;
        out_dw[1] = 0u;
        out_dw[2] = 0u;
        out_dw[3] = f32_to_unorm8(std::bit_cast<float>(clear_bits[3]));
        return;
    }
    if (fmt == NM_FMT_RGB9E5_FLOAT) {
        out_dw[0] = nm::pm4::pack_rgb9e5(std::bit_cast<float>(clear_bits[0]),
                                         std::bit_cast<float>(clear_bits[1]),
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

enum a6xx_depth_format map_depth_format(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_DEPTH16_UNORM:          return DEPTH6_16;
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8: return DEPTH6_32;
        default:                            return DEPTH6_NONE;
    }
}

void extract_stencil_actions(const NmRenderPassAttachmentDesc &ds,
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
        case 2u: msaa_disable_out = false; return MSAA_TWO;
        case 4u: msaa_disable_out = false; return MSAA_FOUR;
        default: msaa_disable_out = true; return MSAA_ONE;
    }
}

enum pc_di_primtype map_prim_type(uint32_t pt, bool &valid) {
    valid = true;
    switch (pt) {
        case NM_PRIM_POINT_LIST:     return DI_PT_POINTLIST;
        case NM_PRIM_LINE_LIST:      return DI_PT_LINELIST;
        case NM_PRIM_LINE_STRIP:     return DI_PT_LINESTRIP;
        case NM_PRIM_TRIANGLE_LIST:  return DI_PT_TRILIST;
        case NM_PRIM_TRIANGLE_STRIP: return DI_PT_TRISTRIP;
        case NM_PRIM_LINE_LOOP:      return DI_PT_LINELOOP;
        case NM_PRIM_TRIANGLE_FAN:   return DI_PT_TRIFAN;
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

uint32_t calc_guardband_a830(float offset, float scale) {
    constexpr uint32_t kMaxGb = 0x1ffu;
    constexpr float kGbMin = -32768.0f;
    constexpr float kGbMax = 32767.0f;
    if (!std::isfinite(offset) || !std::isfinite(scale)) return kMaxGb;
    const float abs_scale = std::fabs(scale);
    if (!(abs_scale > 0.0f)) return kMaxGb;
    const float gb_min_ndc = (kGbMin - offset) / abs_scale;
    const float gb_max_ndc = (kGbMax - offset) / abs_scale;
    const float gb_adj = std::fmin(-gb_min_ndc, gb_max_ndc);
    if (!(gb_adj >= 1.0f) || std::isinf(gb_adj)) return kMaxGb;
    int gb_adj_exp = 0;
    const float gb_adj_mantissa = std::frexp(gb_adj, &gb_adj_exp);
    if (gb_adj_exp <= 0 || gb_adj_exp > 8) return kMaxGb;
    const uint32_t exp_bits = static_cast<uint32_t>(gb_adj_exp - 1);
    const uint32_t mant_bits = static_cast<uint32_t>(std::trunc(gb_adj_mantissa * 128.0f)) - 64u;
    return (exp_bits << 6u) | mant_bits;
}

NmEmitStatus emit_a830_a2d_clear_rect(Gen8IbWriter &writer, uint64_t dst_va, uint32_t dst_pitch,
                                      uint32_t clear_w, uint32_t clear_h,
                                      enum a6xx_format hw_fmt, enum a3xx_color_swap eff_sw,
                                      enum adreno_2d_ifmt clear_ifmt, enum a6xx_tile_mode tile,
                                      bool half_prec, enum adreno_2d_output_ifmt_type out_ifmt,
                                      const uint32_t clear_dw[4],
                                      bool ubwc_flags = false, uint64_t flag_va = 0ULL,
                                      uint32_t flag_pitch_reg_val = 0u) {
    const uint32_t m_blit = pack_a830_set_marker(RM6_BLIT2DSCALE);
    NmEmitStatus st = writer.emit_pkt7(CP_SET_MARKER, &m_blit, 1u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
        .rotate = ROTATE_0, .solid_color = true, .color_format = hw_fmt,
        .mask = 0xFu, .ifmt = clear_ifmt, .raster_mode = TYPE_TILED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
        A8XX, .rotate = ROTATE_0, .solid_color = true, .color_format = hw_fmt,
        .mask = 0xFu, .ifmt = clear_ifmt, .raster_mode = TYPE_TILED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(A8XX, .raw_copy = false, .type = A6XX_TEX_2D));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
        A8XX, .half_precision = half_prec, .ifmt_type = out_ifmt,
        .color_format = map_a830_a2d_sp_fmt(hw_fmt), .mask = 0xFu));
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_pkt4(REG_A6XX_RB_A2D_CLEAR_COLOR_DW0, clear_dw, 4u);
    if (st != NM_EMIT_OK) return st;

    const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
        .color_format = hw_fmt, .tile_mode = tile, .color_swap = eff_sw,
        .flags = ubwc_flags, .srgb = false, .samples = MSAA_ONE);
    const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_pitch);
    const uint32_t dst_regs[4] = {
        static_cast<uint32_t>(dst_info.value),
        static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
        static_cast<uint32_t>(dst_pitch_r.value),
    };
    st = writer.emit_pkt4(dst_info.reg, dst_regs, 4u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t dst_flags[3] = {
        ubwc_flags ? static_cast<uint32_t>(flag_va & 0xFFFFFFFFu) : 0u,
        ubwc_flags ? static_cast<uint32_t>((flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
        ubwc_flags ? flag_pitch_reg_val : 0u,
    };
    st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flags, 3u);
    if (st != NM_EMIT_OK) return st;

    const auto tl = GRAS_A2D_DEST_TL(A8XX, .x = 0u, .y = 0u);
    const auto br = GRAS_A2D_DEST_BR(A8XX, .x = clear_w - 1u, .y = clear_h - 1u);
    const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
    st = writer.emit_pkt4(tl.reg, rect, 2u);
    if (st != NM_EMIT_OK) return st;

    const auto sx0 = GRAS_A2D_SRC_XMIN(A8XX, .gras_a2d_src_xmin = 0);
    const auto sx1 = GRAS_A2D_SRC_XMAX(A8XX, .gras_a2d_src_xmax = static_cast<int32_t>(clear_w - 1u));
    const auto sy0 = GRAS_A2D_SRC_YMIN(A8XX, .gras_a2d_src_ymin = 0);
    const auto sy1 = GRAS_A2D_SRC_YMAX(A8XX, .gras_a2d_src_ymax = static_cast<int32_t>(clear_h - 1u));
    const uint32_t src_win[4] = {
        static_cast<uint32_t>(sx0.value), static_cast<uint32_t>(sx1.value),
        static_cast<uint32_t>(sy0.value), static_cast<uint32_t>(sy1.value),
    };
    st = writer.emit_pkt4(sx0.reg, src_win, 4u);
    if (st != NM_EMIT_OK) return st;

    const auto sc_tl = GRAS_A2D_SCISSOR_TL(A8XX, .x = 0u, .y = 0u);
    const auto sc_br = GRAS_A2D_SCISSOR_BR(A8XX, .x = clear_w - 1u, .y = clear_h - 1u);
    const uint32_t sc_regs[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
    st = writer.emit_pkt4(sc_tl.reg, sc_regs, 2u);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_wfi();
    if (st != NM_EMIT_OK) return st;
    const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
    return writer.emit_pkt7(CP_BLIT, &blit_w, 1u);
}

NmEmitStatus emit_vs_driver_params(Gen8IbWriter &writer, uint32_t dst_off_vec4,
                                   uint32_t dp_dwords, uint32_t draw_id,
                                   uint32_t vtxid_base, uint32_t instid_base) {
    if (dp_dwords == 0u) return NM_EMIT_OK;
    if (dst_off_vec4 >= 512u) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const auto ls0 = CP_LOAD_STATE6_0(
        .dst_off = dst_off_vec4,
        .state_type = ST6_CONSTANTS,
        .state_src = SS6_DIRECT,
        .state_block = SB6_VS_SHADER,
        .num_unit = 1u,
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
    return writer.emit_pkt7(CP_LOAD_STATE6_GEOM, pkt, 7u);
}

// Mesa 6faf5977 tu_cmd_buffer.cc:9441 tu_indirect_draw_max_count<A8XX>:
// On A8XX, CP_DRAW_INDIRECT_MULTI fetch window is capped at ((1 << 20) - 1) * 4 bytes.
uint32_t a830_indirect_draw_max_count(uint32_t stride) {
    if (stride == 0u) return UINT32_MAX;
    constexpr uint32_t kMaxFetchSize = ((1u << 20u) - 1u) * 4u;
    return std::max<uint32_t>(kMaxFetchSize / stride, 1u);
}

NmEmitStatus emit_render_pipeline_state_impl(Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
                                             const NmRenderPipelineMrtExtPayload *mrt_ext,
                                             const NmRenderPipelineLinkageExtPayload *link_ext,
                                             const NmRenderPipelineExt2Payload *ext2,
                                             bool emit_immutable,
                                             bool emit_dynamic) {
    // SP_{VS,PS}_BASE require 128-byte (icache line) alignment (Mesa tu_shader.cc:2192).
    if (pl.vs_va == 0ULL || (pl.vs_va & 0x7FULL) != 0ULL ||
        pl.fs_va == 0ULL || (pl.fs_va & 0x7FULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (pl.vs_constlen_vec4s > 512u || pl.fs_constlen_vec4s > 512u ||
        pl.vs_full_regs > 63u || pl.vs_half_regs > 63u || pl.vs_branchstack > 64u ||
        pl.fs_full_regs > 63u || pl.fs_half_regs > 63u || pl.fs_branchstack > 64u ||
        pl.ps_sysval_regs > 255u || pl.num_nonpos_var > 127u ||
        pl.vpc_stride > 128u || pl.vs_out_count > 32u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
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

    auto validate_a830_pvtmem = [](uint64_t va, uint32_t per_item, uint32_t total_sp,
                                   bool per_wave) -> NmEmitStatus {
        if (va == 0ULL && per_item == 0u && total_sp == 0u) return NM_EMIT_OK;
        if (va == 0ULL || (va & 0x1FULL) != 0ULL || per_item == 0u || total_sp == 0u ||
            (per_item & 0x1FFu) != 0u || (total_sp & 0xFFFu) != 0u ||
            (per_item >> 9u) > 0xFFu || (total_sp >> 12u) > 0x3FFFFu ||
            (total_sp >> 11u) > 0x7FFFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        // QCTDD10982019 (a8xx_gen1 / Adreno 830): per-wave pvtmem requires 2x per_sp_size.
        const uint32_t min_per_sp = min_pvtmem_per_sp_bytes(per_item, per_wave);
        if (min_per_sp == 0u || total_sp < min_per_sp) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_BOUNDS_OVERFLOW);
        }
        return NM_EMIT_OK;
    };
    if (ext2) {
        const bool vs_pw = (ext2->ext2_flags & NM_EXT2_FLAG_VS_PVT_PER_WAVE) != 0u;
        const bool fs_pw = (ext2->ext2_flags & NM_EXT2_FLAG_FS_PVT_PER_WAVE) != 0u;
        NmEmitStatus pst = validate_a830_pvtmem(
            ext2->vs_pvtmem_va, ext2->vs_pvtmem_size_per_item, ext2->vs_pvtmem_total_size, vs_pw);
        if (pst != NM_EMIT_OK) return pst;
        pst = validate_a830_pvtmem(
            ext2->fs_pvtmem_va, ext2->fs_pvtmem_size_per_item, ext2->fs_pvtmem_total_size, fs_pw);
        if (pst != NM_EMIT_OK) return pst;
        if (ext2->clip_mask > 0xFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ext2->vs_driver_param_dwords > 0u && ext2->vs_driver_param_offset_vec4 >= 512u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }

    uint32_t eff_mrt_count = 0u;
    uint32_t fs_depth_regid = 0xFCu;
    uint32_t fs_smask_regid = 0xFCu;
    NmRenderPipelineMrtState mrts[8]{};
    for (uint32_t i = 0u; i < 8u; ++i) mrts[i].ps_output_regid = 0xFCu;
    if (mrt_ext) {
        if (mrt_ext->mrt_count > 8u) return NM_EMIT_ERR_INVALID_ARGUMENT;
        eff_mrt_count = mrt_ext->mrt_count;
        fs_depth_regid = (mrt_ext->fs_depth_regid <= 0xFFu) ? mrt_ext->fs_depth_regid : 0xFCu;
        fs_smask_regid = (mrt_ext->fs_smask_regid <= 0xFFu) ? mrt_ext->fs_smask_regid : 0xFCu;
        for (uint32_t i = 0u; i < 8u; ++i) mrts[i] = mrt_ext->mrts[i];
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
        mrts[0].ps_output_half = ((pl.fs_flags & (1u << 2u)) != 0u) ? 1u : 0u;
    } else {
        mrts[0].ps_output_regid = static_cast<uint8_t>(pl.ps_output_regid & 0xFFu);
        mrts[0].ps_output_half = ((pl.fs_flags & (1u << 2u)) != 0u) ? 1u : 0u;
        mrts[0].color_write_mask = static_cast<uint8_t>(pl.color_write_mask & 0xFu);
    }

    static constexpr enum a3xx_rop_code kLogicOpToRop[16] = {
        ROP_CLEAR, ROP_AND, ROP_AND_REVERSE, ROP_COPY,
        ROP_AND_INVERTED, ROP_NOOP, ROP_XOR, ROP_OR,
        ROP_NOR, ROP_EQUIV, ROP_INVERT, ROP_OR_REVERSE,
        ROP_COPY_INVERTED, ROP_OR_INVERTED, ROP_NAND, ROP_SET,
    };
    const bool logic_op_en = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_LOGIC_OP_ENABLE) != 0u);
    const uint32_t logic_op_raw =
        ext2 ? ((ext2->ext2_flags & NM_EXT2_FLAG_LOGIC_OP_MASK) >> NM_EXT2_FLAG_LOGIC_OP_SHIFT) : 3u;
    const enum a3xx_rop_code logic_rop = logic_op_en ? kLogicOpToRop[logic_op_raw & 0xFu] : ROP_COPY;
    const bool rop_reads_dst =
        logic_op_en &&
        (logic_rop != ROP_CLEAR && logic_rop != ROP_COPY &&
         logic_rop != ROP_COPY_INVERTED && logic_rop != ROP_SET);

    enum a6xx_format mrt_hw_fmt[8]{};
    bool mrt_srgb[8]{};
    bool mrt_active[8]{};
    bool mrt_logic_ok[8]{};
    uint32_t blend_mask = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        mrt_hw_fmt[i] = FMT6_NONE;
        if (i < eff_mrt_count && mrts[i].pixel_format != NM_FMT_NONE) {
            if (!is_color_render_format(mrts[i].pixel_format)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            enum a3xx_color_swap sw{};
            enum adreno_2d_ifmt ifmt{};
            bool srgb = false;
            const auto fmt = map_a830_pixel_format(mrts[i].pixel_format, sw, ifmt, srgb);
            if (fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            mrt_hw_fmt[i] = fmt;
            mrt_srgb[i] = srgb;
            mrt_active[i] = true;
            const bool is_float_or_srgb = srgb || is_float_color_format(mrts[i].pixel_format);
            mrt_logic_ok[i] = logic_op_en && !is_float_or_srgb;
            const bool eff_bl = (mrts[i].blend_enable != 0u) && !logic_op_en;
            if (eff_bl || (rop_reads_dst && !is_float_or_srgb)) {
                blend_mask |= (1u << i);
            }
        }
    }

    auto sanitize_regid = [](uint32_t r) -> uint32_t { return (r <= 0xFFu) ? r : 0xFCu; };
    auto sanitize_out_regid = [](uint32_t r) -> uint32_t {
        return (r <= 0x1FFu && (r & 0xFFu) != 0xFCu) ? (r & 0xFFu) : 0xFCu;
    };
    auto valid_regid = [](uint32_t r) -> bool { return r != 0xFCu && r <= 0xFFu; };
    auto sanitize_loc = [](uint32_t loc) -> uint32_t { return (loc <= 0xFFu) ? loc : 255u; };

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
        for (uint32_t i = 0u; i < 7u; ++i) ij_regid[i] = sanitize_regid(link_ext->fs_ij_regid[i]);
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

        uint32_t sv = 0u;
        for (uint32_t i = 0u; i < 7u; ++i) {
            if (valid_regid(ij_regid[i])) {
                sv += (i == 3u) ? 1u : 2u;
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

    // Mesa 6faf5977 freedreno_devices.py (a8xx_base): supports_double_threadsize = False.
    // On Adreno 830, FS SP_PS_CNTL_0.THREADSIZE is always THREAD64 (wave64 dual-wave dispatch).
    constexpr enum a6xx_threadsize kPsThrsz = THREAD64;

    const auto sp_mode = A6XX_SP_MODE_CNTL(
        .constant_demotion_enable = true, .isammode = ISAMMODE_GL, .shared_consts_enable = false);
    const auto sp_upd = SP_UPDATE_CNTL(
        A8XX,
        .vs_state = true, .hs_state = true, .ds_state = true, .gs_state = true, .fs_state = true);

    // ---- Vertex Shader (SP_VS_*) ----
    const auto vs_cntl0 = A6XX_SP_VS_CNTL_0(
        .threadmode = MULTI,
        .halfregfootprint = pl.vs_half_regs,
        .fullregfootprint = pl.vs_full_regs,
        .branchstack = pl.vs_branchstack,
        .mergedregs = true,
        .earlypreamble = (pl.vs_flags & 1u) != 0u,
    );
    const auto vs_cfg = A6XX_SP_VS_CONFIG(
        .bindless_tex = true, .bindless_samp = true, .bindless_uav = true,
        .bindless_ubo = true, .enabled = true);
    const uint32_t aligned_vs_cl = (pl.vs_constlen_vec4s + 3u) & ~3u;
    const uint32_t eff_vs_constlen = (aligned_vs_cl < 8u) ? 8u : aligned_vs_cl;
    const auto vs_ccfg = SP_VS_CONST_CONFIG(A8XX, .constlen = eff_vs_constlen, .enabled = true);
    const auto vs_isz = A6XX_SP_VS_INSTR_SIZE(.sp_vs_instr_size = pl.vs_instrlen ? pl.vs_instrlen : 1u);
    const auto vs_pc = A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(.sp_vs_program_counter_offset = 0u);
    const auto vs_base = pack_A6XX_SP_VS_BASE({.qword = pl.vs_va});
    const auto vs_out_cntl = A6XX_SP_VS_OUTPUT_CNTL(.out = pl.vs_out_count ? pl.vs_out_count : 1u);
    const uint64_t vs_pvt_va = ext2 ? ext2->vs_pvtmem_va : 0ULL;
    const uint32_t vs_pvt_item = ext2 ? ext2->vs_pvtmem_size_per_item : 0u;
    const uint32_t vs_pvt_sp = ext2 ? ext2->vs_pvtmem_total_size : 0u;
    const bool vs_pvt_wave = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_VS_PVT_PER_WAVE) != 0u);
    const auto vs_pvt_param = A6XX_SP_VS_PVT_MEM_PARAM(.memsizeperitem = vs_pvt_item, .hwstacksizeperthread = 0u);
    const auto vs_pvt_base = pack_A6XX_SP_VS_PVT_MEM_BASE({.qword = vs_pvt_va});
    const auto vs_pvt_size = A6XX_SP_VS_PVT_MEM_SIZE(.totalpvtmemsize = vs_pvt_sp, .perwavememlayout = vs_pvt_wave);
    const auto vs_pvt_off = A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = vs_pvt_sp);
    const auto vs_vgs = SP_VS_VGS_CNTL(A8XX, .dword = 0u);
    const auto vs_hyst = SP_VS_HYSTERESIS(A8XX, .dword = 0u);

    const auto hs_cfg = A6XX_SP_HS_CONFIG(.enabled = false);
    const auto ds_cfg = A6XX_SP_DS_CONFIG(.enabled = false);
    const auto gs_cfg = A6XX_SP_GS_CONFIG(.enabled = false);
    const auto hs_ccfg = SP_HS_CONST_CONFIG(A8XX, .dword = 0u);
    const auto ds_ccfg = SP_DS_CONST_CONFIG(A8XX, .dword = 0u);
    const auto gs_ccfg = SP_GS_CONST_CONFIG(A8XX, .dword = 0u);

    // ---- Fragment Shader (SP_PS_* + A8XX RB_PS_CNTL) ----
    const auto ps_cntl0 = A6XX_SP_PS_CNTL_0(
        .threadmode = MULTI,
        .halfregfootprint = pl.fs_half_regs,
        .fullregfootprint = pl.fs_full_regs,
        .branchstack = pl.fs_branchstack,
        .threadsize = kPsThrsz,
        .varying = enable_varyings,
        .lodpixmask = need_full_quad,
        .inoutregoverlap = true,
        .pixlodenable = need_pixlod,
        .earlypreamble = (pl.fs_flags & 1u) != 0u,
        .mergedregs = true,
    );
    const auto rb_ps_cntl = RB_PS_CNTL(
        A8XX, .pixlodenable = need_pixlod, .lodpixmask = need_full_quad);
    const auto ps_cntl1 = SP_PS_CNTL_1(
        A8XX,
        .sysval_regs_count = eff_sysval_regs,
        .defer_wave_alloc_dis = true,
        .evict_buf_mode = 1u,
    );
    const auto ps_wave = SP_PS_WAVE_CNTL(A8XX, .varyings = enable_varyings);
    const uint32_t fb_fetch_mask = (pl.fs_flags >> 8u) & 0xFFu;
    uint32_t ps_ntex = 0u;
    if (fb_fetch_mask != 0u) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            if ((fb_fetch_mask & (1u << b)) != 0u) ps_ntex = b + 1u;
        }
    }
    const auto ps_cfg = A6XX_SP_PS_CONFIG(
        .bindless_tex = true, .bindless_samp = true, .bindless_uav = true,
        .bindless_ubo = true, .enabled = true, .ntex = ps_ntex);
    const uint32_t aligned_fs_cl = (pl.fs_constlen_vec4s + 3u) & ~3u;
    const uint32_t eff_fs_constlen = (aligned_fs_cl < 4u) ? 4u : aligned_fs_cl;
    const auto ps_ccfg = SP_PS_CONST_CONFIG(A8XX, .constlen = eff_fs_constlen, .enabled = true);
    const auto ps_isz = A6XX_SP_PS_INSTR_SIZE(.sp_ps_instr_size = pl.fs_instrlen ? pl.fs_instrlen : 1u);
    const auto ps_pc = A6XX_SP_PS_PROGRAM_COUNTER_OFFSET(.sp_ps_program_counter_offset = 0u);
    const auto ps_base = pack_A6XX_SP_PS_BASE({.qword = pl.fs_va});
    const uint64_t ps_pvt_va = ext2 ? ext2->fs_pvtmem_va : 0ULL;
    const uint32_t ps_pvt_item = ext2 ? ext2->fs_pvtmem_size_per_item : 0u;
    const uint32_t ps_pvt_sp = ext2 ? ext2->fs_pvtmem_total_size : 0u;
    const bool ps_pvt_wave = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_FS_PVT_PER_WAVE) != 0u);
    const auto ps_pvt_param = A6XX_SP_PS_PVT_MEM_PARAM(.memsizeperitem = ps_pvt_item, .hwstacksizeperthread = 0u);
    const auto ps_pvt_base = pack_A6XX_SP_PS_PVT_MEM_BASE({.qword = ps_pvt_va});
    const auto ps_pvt_size = A6XX_SP_PS_PVT_MEM_SIZE(.totalpvtmemsize = ps_pvt_sp, .perwavememlayout = ps_pvt_wave);
    const auto ps_pvt_off = A6XX_SP_PS_PVT_MEM_STACK_OFFSET(.offset = ps_pvt_sp);
    const auto ps_vgs = SP_PS_VGS_CNTL(A8XX, .dword = 0u);
    const auto ps_hyst = SP_PS_HYSTERESIS(A8XX, .dword = 0u);

    // ---- SP/RB Output, Blend, sRGB twins ----
    const auto sp_blend = SP_BLEND_CNTL(
        A8XX,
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
        if (sp_rt_active(i)) eff_out_const_mask |= (sp_rt_const_mask(i) << (i * 4u));
    }
    const auto sp_ps_out_mask = A6XX_SP_PS_OUTPUT_MASK(
        .rt0 = sp_rt_mask(0), .rt1 = sp_rt_mask(1),
        .rt2 = sp_rt_mask(2), .rt3 = sp_rt_mask(3),
        .rt4 = sp_rt_mask(4), .rt5 = sp_rt_mask(5),
        .rt6 = sp_rt_mask(6), .rt7 = sp_rt_mask(7),
    );
    const auto sp_ps_out_const_cntl = SP_PS_OUTPUT_CONST_CNTL(
        A8XX, .enabled = (eff_out_const_mask != 0u));
    const auto sp_ps_out_const_mask = SP_PS_OUTPUT_CONST_MASK(
        A8XX, .dword = eff_out_const_mask);
    const auto rb_ps_out_mask = A6XX_RB_PS_OUTPUT_MASK(
        .dword = static_cast<uint32_t>(sp_ps_out_mask.value));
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
    bool has_enabled_color_writes = false;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (mrt_active[i] && (mrts[i].color_write_mask & 0xFu) != 0u) {
            has_enabled_color_writes = true;
            break;
        }
    }
    const bool fs_no_side_effects =
        link_ext && ((link_ext->flags & NM_LINK_FLAG_FS_NO_SIDE_EFFECTS) != 0u);
    const bool fs_empty = link_ext && ((link_ext->flags & NM_LINK_FLAG_FS_EMPTY) != 0u);
    const bool disable_fs =
        !force_late_z && !sample_shading && fs_no_side_effects &&
        (fs_empty || !has_enabled_color_writes);

    const auto rb_render_pso = RB_RENDER_CNTL(
        A8XX, .fs_disable = disable_fs, .raster_mode = TYPE_TILED, .raster_direction = LR_TB);
    const auto gras_render_pso = GRAS_SU_RENDER_CNTL(A8XX, .fs_disable = disable_fs);
    const auto sp_render_pso = SP_RENDER_CNTL(A8XX, .fs_disable = disable_fs);
    const bool prefetch_eoq =
        link_ext && ((link_ext->flags & NM_LINK_FLAG_PREFETCH_END_OF_QUAD) != 0u);
    const auto rb_z_plane = A6XX_RB_DEPTH_PLANE_CNTL(
        .z_mode = force_late_z ? A6XX_LATE_Z : A6XX_EARLY_Z);
    const auto gras_z_plane = GRAS_SU_DEPTH_PLANE_CNTL(
        A8XX, .z_mode = force_late_z ? A6XX_LATE_Z : A6XX_EARLY_Z);
    const auto sp_init_tex = A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL(
        .count = 0u,
        .ij_write_disable = !uses_ij_persp,
        .endofquad = prefetch_eoq,
        .constslotid = 0x1FFu,
        .constslotid4coord = 0x1FFu,
    );
    // Mesa 6faf5977 tu_shader.cc:2673-2694: A830 sets both SP_LB_PARAM_LIMIT and RB_LB_PARAM_LIMIT = 7.
    const auto sp_lb_limit = SP_LB_PARAM_LIMIT(A8XX, .primallocthreshold = 7u);
    const auto rb_lb_limit = RB_LB_PARAM_LIMIT(A8XX, .primallocthreshold = 7u);

    const auto prog0 = SP_REG_PROG_ID_0(
        A8XX, .faceregid = face_regid, .sampleid = samp_id_regid,
        .samplemask = smask_in_regid, .centerrhw = ij_regid[3]);
    const auto prog1 = SP_REG_PROG_ID_1(
        A8XX, .ij_persp_pixel = ij_regid[0], .ij_linear_pixel = ij_regid[4],
        .ij_persp_centroid = ij_regid[2], .ij_linear_centroid = ij_regid[5]);
    const auto prog2 = SP_REG_PROG_ID_2(
        A8XX, .ij_persp_sample = ij_regid[1], .ij_linear_sample = ij_regid[6],
        .xycoordregid = coord_xy_regid, .zwcoordregid = coord_zw_regid);
    const auto prog3 = SP_REG_PROG_ID_3(A8XX, .linelengthregid = 0xFCu, .foveationqualityregid = 0xFCu);

    // ---- VPC & PC Linkage (strictly A8XX: NO *_V2 registers!) ----
    const uint32_t vpc_stride = pl.vpc_stride ? pl.vpc_stride : 4u;
    const auto vpc_vs = VPC_VS_CNTL(
        A8XX, .stride_in_vpc = vpc_stride, .positionloc = pl.pos_loc,
        .psizeloc = pl.psize_loc, .extrapos = 0u);
    const auto vpc_ps = VPC_PS_CNTL(
        A8XX, .numnonposvar = pl.num_nonpos_var, .primidloc = primid_loc,
        .varying = enable_varyings, .viewidloc = viewid_loc);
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
        A8XX, .clip_mask = clip_mask, .clip_dist_03_loc = clip0_loc, .clip_dist_47_loc = clip1_loc);
    const auto gras_clip = GRAS_CL_VS_CLIP_CULL_DISTANCE(
        A8XX, .clip_mask = clip_mask, .cull_mask = 0u);
    const auto vpc_siv = VPC_VS_SIV_CNTL(
        A8XX, .layerloc = layer_loc, .viewloc = viewport_loc, .shadingrateloc = 255u);
    const auto gras_siv = GRAS_SU_VS_SIV_CNTL(
        A8XX, .writes_layer = (layer_loc != 255u), .writes_view = (viewport_loc != 255u));
    const auto vpc_rast = VPC_RAST_CNTL(A8XX, .mode = poly_mode);
    const auto vpc_ps_rast = VPC_PS_RAST_CNTL(A8XX, .mode = poly_mode);
    const auto gras_rast = GRAS_RAST_CNTL(A8XX, .mode = poly_mode);
    const auto pc_rast = PC_DGEN_RAST_CNTL(A8XX, .mode = poly_mode);
    const auto vpc_rast_stream = VPC_RAST_STREAM_CNTL(A8XX, .discard = rast_discard);
    const auto vpc_stereo = VPC_STEREO_RENDERING_CNTL(A8XX, .disablemultipos = true, .views = 1u);
    const auto vpc_so = VPC_SO_OVERRIDE(A8XX, .disable = true);

    const auto pc_vs = PC_VS_CNTL(
        A8XX, .stride_in_vpc = vpc_stride, .psize = has_psize,
        .layer = (layer_loc != 255u), .view = (viewport_loc != 255u), .clip_mask = clip_mask);
    const auto pc_stereo = PC_STEREO_RENDERING_CNTL(A8XX, .disablemultipos = true, .views = 1u);
    const auto pc_ps = PC_PS_CNTL(A8XX, .primitiveiden = (primid_loc != 255u));
    const uint32_t vs_sideband_cnt = compute_vs_sideband_cnt(pl);
    const auto pc_vs_in = PC_VS_INPUT_CNTL(A8XX, .instr_cnt = 0u, .sideband_cnt = vs_sideband_cnt);

    // ---- VFD system-value register IDs ----
    const auto vfd0 = A6XX_VFD_CNTL_0(.fetch_cnt = 0u, .decode_cnt = 0u);
    const auto vfd1 = A6XX_VFD_CNTL_1(
        .regid4vtx = pl.vfd_vertex_regid, .regid4inst = pl.vfd_instance_regid,
        .regid4primid = 0xFCu, .regid4viewid = 0xFCu);
    const auto vfd2 = A6XX_VFD_CNTL_2(.regid_hsrelpatchid = 0xFCu, .regid_invocationid = 0xFCu);
    const auto vfd3 = A6XX_VFD_CNTL_3(
        .regid_dsprimid = 0xFCu, .regid_dsrelpatchid = 0xFCu, .regid_tessx = 0xFCu, .regid_tessy = 0xFCu);
    const auto vfd4 = A6XX_VFD_CNTL_4(.regid_dsviewid = 0xFCu);
    const auto vfd5 = A6XX_VFD_CNTL_5(.regid_gsheader = 0xFCu, .regid_gsviewid = 0xFCu);
    const auto vfd6 = A6XX_VFD_CNTL_6(.primid4psen = (primid_loc != 255u));
    const auto vfd_stereo = A6XX_VFD_STEREO_RENDERING_CNTL(.disablemultipos = true, .views = 1u);

    // ---- GRAS Raster + Stereo + Interpolation + RB Blend ----
    const auto gras_su = GRAS_SU_CNTL(
        A8XX,
        .cull_front = (pl.cull_mode == NM_CULL_FRONT),
        .cull_back = (pl.cull_mode == NM_CULL_BACK),
        .front_cw = (pl.front_facing_cw != 0u),
        .linehalfwidth = 0.5f,
        .line_mode = RECTANGULAR,
    );
    const auto gras_su_stereo = GRAS_SU_STEREO_CNTL(
        A8XX, .rendertargetindexincr = false, .viewportindexincr = false);
    const auto gras_pt_mm = GRAS_SU_POINT_MINMAX(A8XX, .min = 0.0625f, .max = 4092.0f);
    const auto gras_pt_sz = GRAS_SU_POINT_SIZE(A8XX, .gras_su_point_size = 1.0f);
    const bool neg1_to_1 = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_DEPTH_CLIP_NEG1_TO_1) != 0u);
    const auto gras_cl = GRAS_CL_CNTL(
        A8XX, .z_clamp_enable = true, .zero_gb_scale_z = !neg1_to_1, .vp_clip_code_ignore = true);

    const bool need_size = valid_regid(ij_regid[3]) && !sample_shading;
    const bool need_size_persamp = valid_regid(ij_regid[3]) && sample_shading;
    const bool interp_ij_persp_pixel = link_ext ? valid_regid(ij_regid[0]) : (uses_ij_persp || has_varyings);
    const auto gras_interp = GRAS_CL_INTERP_CNTL(
        A8XX,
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
        A8XX, .sampleid = valid_regid(samp_id_regid), .fragcoordsamplemode = fc_mode);
    const auto gras_lrz_ps_sf = A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(.per_samp_mode = sample_shading);

    const auto rb_blend = A6XX_RB_BLEND_CNTL(
        .blend_reads_dest = blend_mask,
        .independent_blend = true,
        .dual_color_in_enable = blend_uses_dual_src,
        .alpha_to_coverage = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u),
        .alpha_to_one = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_ONE) != 0u),
        .sample_mask = 0xFFFFu,
    );

    NmEmitStatus st = NM_EMIT_OK;

    // 1. Inline Program Config CRB (must execute immediately before inline CP_LOAD_STATE6).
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
        // 2. VS Shader CRB (tu6_emit_xs<A8XX>(VS) + SP_VS_HYSTERESIS).
        const std::pair<uint32_t, uint32_t> xs_vs_crb[] = {
            {vs_cntl0.reg, static_cast<uint32_t>(vs_cntl0.value)},
            {vs_isz.reg, static_cast<uint32_t>(vs_isz.value)},
            {vs_pc.reg, static_cast<uint32_t>(vs_pc.value)},
            {vs_base.reg, static_cast<uint32_t>(vs_base.value & 0xFFFFFFFFu)},
            {vs_base.reg + 1u, static_cast<uint32_t>((vs_base.value >> 32u) & 0xFFFFFFFFu)},
            {vs_pvt_param.reg, static_cast<uint32_t>(vs_pvt_param.value)},
            {vs_pvt_base.reg, static_cast<uint32_t>(vs_pvt_base.value & 0xFFFFFFFFu)},
            {vs_pvt_base.reg + 1u, static_cast<uint32_t>((vs_pvt_base.value >> 32u) & 0xFFFFFFFFu)},
            {vs_pvt_size.reg, static_cast<uint32_t>(vs_pvt_size.value)},
            {vs_pvt_off.reg, static_cast<uint32_t>(vs_pvt_off.value)},
            {vs_vgs.reg, static_cast<uint32_t>(vs_vgs.value)},
            {vs_hyst.reg, static_cast<uint32_t>(vs_hyst.value)},
        };
        st = writer.emit_context_reg_bunch(xs_vs_crb, sizeof(xs_vs_crb) / sizeof(xs_vs_crb[0]));
        if (st != NM_EMIT_OK) return st;

        // 3. FS Shader CRB (tu6_emit_xs<A8XX>(FS) incl. A8XX RB_PS_CNTL + SP_PS_HYSTERESIS).
        const std::pair<uint32_t, uint32_t> xs_ps_crb[] = {
            {ps_cntl0.reg, static_cast<uint32_t>(ps_cntl0.value)},
            {rb_ps_cntl.reg, static_cast<uint32_t>(rb_ps_cntl.value)},
            {ps_isz.reg, static_cast<uint32_t>(ps_isz.value)},
            {ps_pc.reg, static_cast<uint32_t>(ps_pc.value)},
            {ps_base.reg, static_cast<uint32_t>(ps_base.value & 0xFFFFFFFFu)},
            {ps_base.reg + 1u, static_cast<uint32_t>((ps_base.value >> 32u) & 0xFFFFFFFFu)},
            {ps_pvt_param.reg, static_cast<uint32_t>(ps_pvt_param.value)},
            {ps_pvt_base.reg, static_cast<uint32_t>(ps_pvt_base.value & 0xFFFFFFFFu)},
            {ps_pvt_base.reg + 1u, static_cast<uint32_t>((ps_pvt_base.value >> 32u) & 0xFFFFFFFFu)},
            {ps_pvt_size.reg, static_cast<uint32_t>(ps_pvt_size.value)},
            {ps_pvt_off.reg, static_cast<uint32_t>(ps_pvt_off.value)},
            {ps_vgs.reg, static_cast<uint32_t>(ps_vgs.value)},
            {ps_hyst.reg, static_cast<uint32_t>(ps_hyst.value)},
        };
        st = writer.emit_context_reg_bunch(xs_ps_crb, sizeof(xs_ps_crb) / sizeof(xs_ps_crb[0]));
        if (st != NM_EMIT_OK) return st;

        // 4. VS/VPC/PC linkage, sRGB twins, SP_PS_MRT_REG[0..7] (strictly NO *_V2 regs on A8XX!).
        std::pair<uint32_t, uint32_t> vpc_crb[48];
        size_t vpc_crb_n = 0u;
        vpc_crb[vpc_crb_n++] = {vs_out_cntl.reg, static_cast<uint32_t>(vs_out_cntl.value)};
        vpc_crb[vpc_crb_n++] = {vpc_vs.reg, static_cast<uint32_t>(vpc_vs.value)};
        vpc_crb[vpc_crb_n++] = {vpc_clip.reg, static_cast<uint32_t>(vpc_clip.value)};
        vpc_crb[vpc_crb_n++] = {gras_clip.reg, static_cast<uint32_t>(gras_clip.value)};
        vpc_crb[vpc_crb_n++] = {vpc_siv.reg, static_cast<uint32_t>(vpc_siv.value)};
        vpc_crb[vpc_crb_n++] = {gras_siv.reg, static_cast<uint32_t>(gras_siv.value)};
        vpc_crb[vpc_crb_n++] = {pc_vs.reg, static_cast<uint32_t>(pc_vs.value)};
        vpc_crb[vpc_crb_n++] = {sp_srgb.reg, static_cast<uint32_t>(sp_srgb.value)};
        vpc_crb[vpc_crb_n++] = {rb_srgb.reg, static_cast<uint32_t>(rb_srgb.value)};
        if (link_ext) {
            const uint32_t eff_vs_out_cnt = pl.vs_out_count ? pl.vs_out_count : 1u;
            const uint32_t sp_out_cnt = link_ext->sp_out_reg_count
                ? link_ext->sp_out_reg_count
                : ((eff_vs_out_cnt + 1u) / 2u);
            const uint32_t sp_vpc_cnt = link_ext->sp_vpc_dst_count
                ? link_ext->sp_vpc_dst_count
                : ((eff_vs_out_cnt + 3u) / 4u);
            for (uint32_t i = 0u; i < sp_out_cnt; ++i) {
                const auto out_r = A6XX_SP_VS_OUTPUT_REG(i, .dword = link_ext->vs_out_reg[i]);
                vpc_crb[vpc_crb_n++] = {out_r.reg, static_cast<uint32_t>(out_r.value)};
            }
            for (uint32_t i = 0u; i < sp_vpc_cnt; ++i) {
                const auto dst_r = A6XX_SP_VS_VPC_DEST_REG(i, .dword = link_ext->vs_vpc_dst[i]);
                vpc_crb[vpc_crb_n++] = {dst_r.reg, static_cast<uint32_t>(dst_r.value)};
            }
        } else {
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (pl.vs_out_reg[i] != 0u || i == 0u) {
                    const auto out_r = A6XX_SP_VS_OUTPUT_REG(i, .dword = pl.vs_out_reg[i]);
                    vpc_crb[vpc_crb_n++] = {out_r.reg, static_cast<uint32_t>(out_r.value)};
                }
                if (pl.vs_vpc_dst[i] != 0u || i == 0u) {
                    const auto dst_r = A6XX_SP_VS_VPC_DEST_REG(i, .dword = pl.vs_vpc_dst[i]);
                    vpc_crb[vpc_crb_n++] = {dst_r.reg, static_cast<uint32_t>(dst_r.value)};
                }
            }
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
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

        // 5a. Immutable pipeline PKT4 registers (including A8XX RB_LB_PARAM_LIMIT; no VPC_RAST_STREAM_CNTL_V2!).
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
            st = writer.emit_reg32(r);
            if (st != NM_EMIT_OK) return st;
        }
    }

    if (emit_dynamic) {
        // 5b. Inline dynamic/shared pipeline regs (including A8XX GRAS_RAST_CNTL & GRAS_SU_STEREO_CNTL).
        const struct fd_reg_pair pipe_pkt4_dyn[] = {
            sp_init_tex,
            vpc_rast,
            vpc_ps_rast,
            gras_rast,
            pc_rast,
            gras_su,
            gras_su_stereo,
            gras_cl,
            rb_z_plane,
            gras_z_plane,
            rb_render_pso,
            gras_render_pso,
            sp_render_pso,
        };
        for (const auto &r : pipe_pkt4_dyn) {
            st = writer.emit_reg32(r);
            if (st != NM_EMIT_OK) return st;
        }
        // Reset VFD_CNTL_0 & A8XX PC_VS_INPUT_CNTL inline for bufferless draws (and whenever
        // dynamic-only accompanies prebaked PSO SDS).
        if (!emit_immutable) {
            st = writer.emit_reg32(vfd0);
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_reg32(pc_vs_in);
            if (st != NM_EMIT_OK) return st;
        }
    }

    if (!emit_immutable) {
        return NM_EMIT_OK;
    }

    // SP_REG_PROG_ID_0..3
    const uint32_t prog_ids[4] = {
        static_cast<uint32_t>(prog0.value),
        static_cast<uint32_t>(prog1.value),
        static_cast<uint32_t>(prog2.value),
        static_cast<uint32_t>(prog3.value),
    };
    st = writer.emit_pkt4(prog0.reg, prog_ids, 4u);
    if (st != NM_EMIT_OK) return st;

    // VFD_CNTL_0..6 (+ A8XX PC_VS_INPUT_CNTL when emit_dynamic is true)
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
        st = writer.emit_pkt4(vfd0.reg, vfd_cntls, 7u);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(pc_vs_in);
    } else {
        st = writer.emit_pkt4(vfd1.reg, vfd_cntls + 1u, 6u);
    }
    if (st != NM_EMIT_OK) return st;

    // SP_PS_OUTPUT_REG[0..7]
    uint32_t sp_out_vals[8]{};
    uint32_t sp_out0_reg = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        const bool sp_out_active = sp_rt_active(i);
        const auto sp_out = A6XX_SP_PS_OUTPUT_REG(
            i,
            .regid = sp_out_active ? mrts[i].ps_output_regid : 0xFCu,
            .half_precision = sp_out_active && (mrts[i].ps_output_half != 0u),
        );
        if (i == 0u) sp_out0_reg = sp_out.reg;
        sp_out_vals[i] = static_cast<uint32_t>(sp_out.value);
    }
    st = writer.emit_pkt4(sp_out0_reg, sp_out_vals, 8u);
    if (st != NM_EMIT_OK) return st;

    // Per-MRT RB_MRT_CONTROL / RB_MRT_BLEND_CONTROL AND mandatory A8XX SP_MRT_BLEND_CNTL[0..7]!
    uint32_t sp_mrt_bl_vals[8]{};
    uint32_t sp_mrt_bl0_reg = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        const bool bl = mrt_active[i] && !logic_op_en && (mrts[i].blend_enable != 0u);
        const bool rop_en = mrt_active[i] && mrt_logic_ok[i];
        const uint32_t wmask = mrt_active[i] ? (mrts[i].color_write_mask & 0xFu) : 0u;
        const auto rb_cntl = A6XX_RB_MRT_CONTROL(
            i,
            .color_blend_en = bl,
            .alpha_blend_en = bl,
            .rop_enable = rop_en,
            .rop_code = rop_en ? logic_rop : ROP_COPY,
            .component_enable = wmask,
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
            st = writer.emit_pkt4(rb_cntl.reg, pair, 2u);
        } else {
            const uint32_t pair[2] = {static_cast<uint32_t>(rb_cntl.value), 0u};
            st = writer.emit_pkt4(rb_cntl.reg, pair, 2u);
        }
        if (st != NM_EMIT_OK) return st;

        const auto sp_mbl = SP_MRT_BLEND_CNTL_REG(
            A8XX, i,
            .color_blend_en = bl,
            .alpha_blend_en = bl,
            .component_write_mask = wmask,
        );
        if (i == 0u) sp_mrt_bl0_reg = sp_mbl.reg;
        sp_mrt_bl_vals[i] = static_cast<uint32_t>(sp_mbl.value);
    }
    st = writer.emit_pkt4(sp_mrt_bl0_reg, sp_mrt_bl_vals, 8u);
    if (st != NM_EMIT_OK) return st;

    // A8XX VPC_VARYING_LM_TRANSFER_CNTL_DISABLE[0..3] (0x9252..0x9255)
    uint32_t lm_vals[4]{};
    uint32_t lm0_reg = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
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
        const auto lm_dis = VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(A8XX, i, .dword = disable_mask);
        if (i == 0u) lm0_reg = lm_dis.reg;
        lm_vals[i] = static_cast<uint32_t>(lm_dis.value);
    }
    st = writer.emit_pkt4(lm0_reg, lm_vals, 4u);
    if (st != NM_EMIT_OK) return st;

    // A8XX VPC_VARYING_INTERP_MODE[0..7] (0x9240..0x9247) & REPLACE_MODE[0..7] (0x9248..0x924f)
    uint32_t interp_vals[8]{};
    uint32_t repl_vals[8]{};
    uint32_t interp0_reg = 0u;
    uint32_t repl0_reg = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        const auto interp = VPC_VARYING_INTERP_MODE_MODE(
            A8XX, i, .dword = link_ext ? link_ext->vpc_interp_mode[i] : 0u);
        const auto repl = VPC_VARYING_REPLACE_MODE_MODE(
            A8XX, i, .dword = link_ext ? link_ext->vpc_ps_repl_mode[i] : 0u);
        if (i == 0u) {
            interp0_reg = interp.reg;
            repl0_reg = repl.reg;
        }
        interp_vals[i] = static_cast<uint32_t>(interp.value);
        repl_vals[i] = static_cast<uint32_t>(repl.value);
    }
    st = writer.emit_pkt4(interp0_reg, interp_vals, 8u);
    if (st != NM_EMIT_OK) return st;
    return writer.emit_pkt4(repl0_reg, repl_vals, 8u);
}

} // namespace

uint32_t compute_vs_sideband_cnt(const NmRenderPipelinePayload &pl) {
    uint32_t cnt = 0u;
    if (pl.vfd_vertex_regid != 0xFCu && pl.vfd_vertex_regid <= 0xFFu) cnt += 1u;
    if (pl.vfd_instance_regid != 0xFCu && pl.vfd_instance_regid <= 0xFFu) cnt += 1u;
    return cnt;
}

NmEmitStatus emit_sysmem_render_pass_begin_mrt(
    Gen8IbWriter &writer, const NmRenderPassBeginPayload &pl,
    const NmRenderPassAttachmentDesc *resolve_colors,
    uint32_t resolve_mask,
    bool raster_order_feedback,
    const NmRenderPassAttachmentDesc *sep_stencil) {
    // Contract 7: Phase 3 is Sysmem 3D only; GMEM stays explicitly rejected until Phase 4.
    if (pl.render_mode != NM_RENDER_MODE_SYSMEM || pl.color_count > 8u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    if (pl.render_width == 0u || pl.render_height == 0u ||
        pl.render_width > 0x4000u || pl.render_height > 0x4000u ||
        (pl.sample_count != 0u && pl.sample_count != 1u &&
         pl.sample_count != 2u && pl.sample_count != 4u)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    const uint32_t samples = pl.sample_count ? pl.sample_count : 1u;
    bool msaa_disable = true;
    const auto hw_samples = map_samples(samples, msaa_disable);

    NmA740Tiled63Layout color_tiled[8]{};
    bool color_is_ubwc[8]{};
    uint64_t color_pixel_va[8]{};
    uint64_t color_flag_va[8]{};
    NmA830Ubwc5Layout color_ubwc[8]{};
    NmA740Tiled63Layout ds_tiled{};
    bool ds_is_ubwc = false;
    uint64_t ds_pixel_va = 0ULL;
    uint64_t ds_flag_va = 0ULL;
    NmA830Ubwc5Layout ds_ubwc{};

    // Validate all color & resolve attachments before emitting any PM4 words.
    for (uint32_t i = 0u; i < pl.color_count; ++i) {
        const auto &att = pl.colors[i];
        if (att.pixel_format == NM_FMT_NONE) continue;
        if (att.layout != NM_LAYOUT_LINEAR && att.layout != NM_LAYOUT_TILED_6_3 &&
            att.layout != NM_LAYOUT_UBWC_4) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (att.store_action != NM_STORE_ACTION_DONT_CARE &&
            att.store_action != NM_STORE_ACTION_STORE &&
            att.store_action != NM_STORE_ACTION_MULTISAMPLE_RESOLVE &&
            att.store_action != NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (!is_color_render_format(att.pixel_format)) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (att.layout == NM_LAYOUT_UBWC_4) {
            NmEmitStatus ust = nm_a830_resolve_att_ubwc5(
                &att, samples, &color_pixel_va[i], &color_flag_va[i], &color_ubwc[i]);
            if (ust != NM_EMIT_OK) return ust;
            color_is_ubwc[i] = true;
        } else if (att.layout == NM_LAYOUT_TILED_6_3) {
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u, att.width, att.height, att.stride_bytes,
                att.pixel_format, samples, 1u, &color_tiled[i]);
            if (tst != NM_EMIT_OK) return tst;
            color_pixel_va[i] = att.va;
        } else {
            const uint64_t min_row = static_cast<uint64_t>(att.width) *
                                     static_cast<uint64_t>(a830_pixel_format_bpp(att.pixel_format)) *
                                     static_cast<uint64_t>(samples);
            if (att.va == 0ULL || (att.va & 0x3FULL) != 0ULL || att.width == 0u || att.height == 0u ||
                att.stride_bytes == 0u || (att.stride_bytes & 0x3Fu) != 0u ||
                static_cast<uint64_t>(att.stride_bytes) < min_row) {
                return NM_EMIT_ERR_INVALID_ALIGNMENT;
            }
            const uint64_t req_bytes =
                static_cast<uint64_t>(att.height - 1u) * static_cast<uint64_t>(att.stride_bytes) + min_row;
            if (att.size_bytes < req_bytes) {
                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            }
            color_pixel_va[i] = att.va;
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
                res.width < pl.render_width || res.height < pl.render_height) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (res.layout == NM_LAYOUT_UBWC_4) {
                uint64_t res_px = 0ULL, res_fl = 0ULL;
                NmA830Ubwc5Layout res_ubwc{};
                NmEmitStatus rst = nm_a830_resolve_att_ubwc5(&res, 1u, &res_px, &res_fl, &res_ubwc);
                if (rst != NM_EMIT_OK) return rst;
            } else if (res.layout == NM_LAYOUT_TILED_6_3) {
                NmA740Tiled63Layout res_tiled{};
                NmEmitStatus rst = nm_a740_validate_tiled63_surface(
                    res.va, res.size_bytes, 1u, res.width, res.height, res.stride_bytes,
                    res.pixel_format, 1u, 1u, &res_tiled);
                if (rst != NM_EMIT_OK) return rst;
            } else if (res.layout == NM_LAYOUT_LINEAR) {
                const uint64_t res_min_row = static_cast<uint64_t>(res.width) *
                                             static_cast<uint64_t>(a830_pixel_format_bpp(res.pixel_format));
                if (res.va == 0ULL || (res.va & 0x3FULL) != 0ULL ||
                    res.stride_bytes == 0u || (res.stride_bytes & 0x3Fu) != 0u ||
                    static_cast<uint64_t>(res.stride_bytes) < res_min_row) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                const uint64_t res_req =
                    static_cast<uint64_t>(res.height - 1u) * static_cast<uint64_t>(res.stride_bytes) +
                    res_min_row;
                if (res.size_bytes < res_req) return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            } else {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
        }
    }

    // Validate Depth/Stencil & optional separate stencil plane.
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
        if (ds.layout != NM_LAYOUT_LINEAR && ds.layout != NM_LAYOUT_TILED_6_3 &&
            ds.layout != NM_LAYOUT_UBWC_4) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ds.width == 0u || ds.height == 0u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        ds_is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        ds_has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        const bool ds_embedded_stencil =
            ds_is_s8_only || (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8);
        ds_has_stencil = ds_embedded_stencil || ds_has_sep_stencil;
        if (ds_has_sep_stencil && (!sep_stencil || ds_is_s8_only)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ds_has_stencil) {
            extract_stencil_actions(ds, ds_s_load, ds_s_store);
        }
        // Adreno HW depth/stencil is always TILE6_3 (or UBWC 5.0 for D16/D32F/D32F_S8; never linear/S8-UBWC).
        if (ds.layout == NM_LAYOUT_LINEAR ||
            (ds_is_s8_only && ds.layout == NM_LAYOUT_UBWC_4) ||
            (ds.pixel_format != NM_FMT_DEPTH32_FLOAT &&
             ds.pixel_format != NM_FMT_DEPTH16_UNORM &&
             ds.pixel_format != NM_FMT_STENCIL8 &&
             ds.pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8)) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        if (ds.layout == NM_LAYOUT_UBWC_4) {
            if (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 &&
                (ds.flags & NM_ATT_FLAG_HAS_EXPLICIT_UBWC) != 0u) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
            }
            NmEmitStatus ust = nm_a830_resolve_att_ubwc5(
                &ds, samples, &ds_pixel_va, &ds_flag_va, &ds_ubwc);
            if (ust != NM_EMIT_OK) return ust;
            ds_is_ubwc = true;
        } else {
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                ds.va, ds.size_bytes, 1u, ds.width, ds.height, ds.stride_bytes,
                ds.pixel_format, samples, 1u, &ds_tiled);
            if (tst != NM_EMIT_OK) return tst;
            ds_pixel_va = ds.va;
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
                if (ds_is_ubwc) {
                    NmEmitStatus sst = nm_a830_compute_d32s8_stencil_plane_ubwc5(
                        ds.width, ds.height, samples, &st_off, &ds_stencil_tiled);
                    if (sst != NM_EMIT_OK) return sst;
                    if (ds.size_bytes < st_off + ds_stencil_tiled.layer_size) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                    ds_stencil_va = ds.va + st_off;
                    ds_stencil_arr_pitch = ds_stencil_tiled.layer_size;
                } else {
                    NmEmitStatus sst = nm_a740_compute_d32s8_stencil_plane(
                        ds.width, ds.height, ds.stride_bytes, samples, &st_off, &ds_stencil_tiled);
                    if (sst != NM_EMIT_OK) return sst;
                    if (ds.size_bytes < st_off + ds_stencil_tiled.layer_size) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                    ds_stencil_va = ds.va + st_off;
                    ds_stencil_arr_pitch = ds_tiled.layer_size;
                }
                ds_stencil_w = ds.width;
                ds_stencil_h = ds.height;
            }
        } else {
            if ((sep_stencil->layout != NM_LAYOUT_TILED_6_3 &&
                 sep_stencil->layout != NM_LAYOUT_UBWC_4) ||
                sep_stencil->width == 0u || sep_stencil->height == 0u ||
                (sep_stencil->pixel_format != NM_FMT_STENCIL8 &&
                 sep_stencil->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                (sep_stencil->pixel_format == NM_FMT_STENCIL8 &&
                 sep_stencil->layout == NM_LAYOUT_UBWC_4)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            if (sep_stencil->layout == NM_LAYOUT_UBWC_4) {
                if ((sep_stencil->flags & NM_ATT_FLAG_HAS_EXPLICIT_UBWC) != 0u) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                uint64_t sep_px = 0ULL, sep_fl = 0ULL;
                NmA830Ubwc5Layout sep_ubwc{};
                NmEmitStatus ust = nm_a830_resolve_att_ubwc5(
                    sep_stencil, samples, &sep_px, &sep_fl, &sep_ubwc);
                if (ust != NM_EMIT_OK) return ust;
                uint64_t st_off = 0ULL;
                NmEmitStatus sst = nm_a830_compute_d32s8_stencil_plane_ubwc5(
                    sep_stencil->width, sep_stencil->height, samples, &st_off, &ds_stencil_tiled);
                if (sst != NM_EMIT_OK) return sst;
                if (sep_stencil->size_bytes < st_off + ds_stencil_tiled.layer_size) {
                    return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                }
                ds_stencil_va = sep_stencil->va + st_off;
                ds_stencil_arr_pitch = ds_stencil_tiled.layer_size;
            } else {
                NmA740Tiled63Layout sep_base_tiled{};
                NmEmitStatus st_tst = nm_a740_validate_tiled63_surface(
                    sep_stencil->va, sep_stencil->size_bytes, 1u,
                    sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                    sep_stencil->pixel_format, samples, 1u, &sep_base_tiled);
                if (st_tst != NM_EMIT_OK) return st_tst;
                if (sep_stencil->pixel_format == NM_FMT_STENCIL8) {
                    ds_stencil_va = sep_stencil->va;
                    ds_stencil_tiled = sep_base_tiled;
                    ds_stencil_arr_pitch = sep_base_tiled.layer_size;
                } else {
                    uint64_t st_off = 0ULL;
                    NmEmitStatus sst = nm_a740_compute_d32s8_stencil_plane(
                        sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                        samples, &st_off, &ds_stencil_tiled);
                    if (sst != NM_EMIT_OK) return sst;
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

    // 0. Ensure Gen8 3D static context init + Sysmem VPC attr/pos/bv_pos GMEM buffers are emitted.
    NmEmitStatus st = writer.ensure_a830_3d_static_init();
    if (st != NM_EMIT_OK) return st;

    // 1. Determine clear path:
    //    - 1x color/depth/stencil clears use A8XX A2D solid clear (proven bit-exact in Phase 2).
    //    - MSAA 2x/4x color/depth/stencil clears use A8XX hardware generic clear
    //      (BLIT_EVENT_CLEAR in CLEAR_MODE_SYSMEM inside RM6_DIRECT_RENDER, Mesa has_generic_clear).
    const bool use_generic_clear = (samples > 1u);
    const bool will_z_clear =
        pl.has_depth_stencil && !ds_is_s8_only && (pl.depth_stencil.load_action == NM_LOAD_ACTION_CLEAR);
    const bool will_s_clear =
        pl.has_depth_stencil && ds_has_stencil && (ds_s_load == NM_LOAD_ACTION_CLEAR);
    bool gen_color_clear = false;
    bool emitted_a2d_clear = false;
    bool emitted_a2d_ds_clear = false;

    for (uint32_t i = 0u; i < pl.color_count; ++i) {
        const auto &att = pl.colors[i];
        if (att.pixel_format == NM_FMT_NONE || att.load_action != NM_LOAD_ACTION_CLEAR) continue;
        if (use_generic_clear) {
            gen_color_clear = true;
            continue;
        }
        enum a3xx_color_swap sw{};
        enum adreno_2d_ifmt ifmt{};
        bool srgb = false;
        const auto hw_fmt = map_a830_pixel_format(att.pixel_format, sw, ifmt, srgb);
        const bool rgb9e5_as_u32 = (att.pixel_format == NM_FMT_RGB9E5_FLOAT);
        const auto clear_hw_fmt = rgb9e5_as_u32 ? FMT6_32_UINT : hw_fmt;
        const auto clear_ifmt =
            rgb9e5_as_u32 ? R2D_INT32 : ((ifmt == R2D_UNORM8_SRGB) ? R2D_UNORM8 : ifmt);
        const auto tile =
            (att.layout == NM_LAYOUT_TILED_6_3 || color_is_ubwc[i]) ? TILE6_3 : TILE6_LINEAR;
        const enum a3xx_color_swap eff_sw = (tile != TILE6_LINEAR) ? WZYX : sw;
        const uint32_t clear_w = (pl.render_width < att.width) ? pl.render_width : att.width;
        const uint32_t clear_h = (pl.render_height < att.height) ? pl.render_height : att.height;

        uint32_t clear_dw[4] = {0u, 0u, 0u, 0u};
        pack_a2d_clear_color(att.pixel_format, att.clear_value, clear_ifmt, srgb, clear_dw);
        st = emit_a830_a2d_clear_rect(
            writer, color_pixel_va[i], att.stride_bytes, clear_w, clear_h,
            clear_hw_fmt, eff_sw, clear_ifmt, tile,
            !rgb9e5_as_u32 && map_a830_a2d_half_precision(att.pixel_format),
            rgb9e5_as_u32 ? OUTPUT_IFMT_2D_UINT : map_a830_a2d_output_ifmt(att.pixel_format),
            clear_dw, color_is_ubwc[i], color_flag_va[i], color_ubwc[i].flag_pitch_reg_val);
        if (st != NM_EMIT_OK) return st;
        emitted_a2d_clear = true;
    }

    if (will_z_clear && !use_generic_clear) {
        const auto &ds = pl.depth_stencil;
        const uint32_t d_w = (pl.render_width < ds.width) ? pl.render_width : ds.width;
        const uint32_t d_h = (pl.render_height < ds.height) ? pl.render_height : ds.height;
        const bool is_d16 = (ds.pixel_format == NM_FMT_DEPTH16_UNORM);
        const enum a6xx_format ds_a2d_fmt = is_d16 ? FMT6_16_UNORM : FMT6_32_FLOAT;
        const uint32_t z0 = is_d16
            ? f32_quantize_unorm16_bits(std::bit_cast<float>(ds.clear_value[0]))
            : ds.clear_value[0];
        const uint32_t zclear[4] = {z0, 0u, 0u, 0u};
        st = emit_a830_a2d_clear_rect(
            writer, ds_pixel_va, ds.stride_bytes, d_w, d_h,
            ds_a2d_fmt, WZYX, R2D_FLOAT32, TILE6_3, false, OUTPUT_IFMT_2D_FLOAT, zclear,
            ds_is_ubwc, ds_flag_va, ds_ubwc.flag_pitch_reg_val);
        if (st != NM_EMIT_OK) return st;
        emitted_a2d_clear = true;
        emitted_a2d_ds_clear = true;
    }

    if (will_s_clear && !use_generic_clear) {
        const uint32_t d_w = (ds_stencil_w && pl.render_width < ds_stencil_w)
            ? pl.render_width : (ds_stencil_w ? ds_stencil_w : pl.render_width);
        const uint32_t d_h = (ds_stencil_h && pl.render_height < ds_stencil_h)
            ? pl.render_height : (ds_stencil_h ? ds_stencil_h : pl.render_height);
        const uint32_t sclear[4] = {pl.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
        st = emit_a830_a2d_clear_rect(
            writer, ds_stencil_va, ds_stencil_tiled.pixel_pitch, d_w, d_h,
            FMT6_8_UINT, WZYX, R2D_INT8, TILE6_3, false, OUTPUT_IFMT_2D_UINT, sclear);
        if (st != NM_EMIT_OK) return st;
        emitted_a2d_clear = true;
        emitted_a2d_ds_clear = true;
    }

    if (emitted_a2d_clear) {
        st = writer.emit_barrier(true, true, true, emitted_a2d_ds_clear);
        if (st != NM_EMIT_OK) return st;
    }

    // Fast-chain consecutive 1x single-MRT color-only non-layered SYSMEM passes:
    // skip ~240 dwords of static SYSMEM state, 7 unused MRT writes, CP_SET_MARKER,
    // CP_SKIP_IB2_ENABLE_GLOBAL, and LRZ_Q_CACHE_INVALIDATE when already in direct-render mode.
    const bool sysmem_fast_chain_state_ok =
        !a830_sysmem_fast_chain_disabled() &&
        !pl.has_depth_stencil && (samples == 1u) &&
        (pl.reserved <= 1u) &&
        (pl.color_count == 1u) && (pl.colors[0].pixel_format != NM_FMT_NONE);
    const bool use_fast_chain =
        sysmem_fast_chain_state_ok &&
        !emitted_a2d_clear && !gen_color_clear &&
        (writer.sysmem_mrt_dirty_mask() == 1u) &&
        writer.sysmem_fast_chain();
    if (use_fast_chain) {
        const auto gras_sc_fc = GRAS_SC_CNTL(
            A8XX,
            .single_prim_mode = raster_order_feedback ? FLUSH_PER_OVERLAP_AND_OVERWRITE : NO_FLUSH,
            .raster_mode = TYPE_TILED,
            .raster_direction = LR_TB,
            .sequenced_thread_distribution = DIST_SCREEN_COORD,
        );
        if (static_cast<uint32_t>(gras_sc_fc.value) != writer.sysmem_fast_gras_sc()) {
            NmEmitStatus fst = writer.emit_reg32(gras_sc_fc);
            if (fst != NM_EMIT_OK) return fst;
            writer.set_sysmem_fast_gras_sc(static_cast<uint32_t>(gras_sc_fc.value));
        }
        const auto win_tl_fc = GRAS_SC_WINDOW_SCISSOR_TL(A8XX, .x = 0u, .y = 0u);
        const auto win_br_fc = GRAS_SC_WINDOW_SCISSOR_BR(
            A8XX, .x = pl.render_width - 1u, .y = pl.render_height - 1u);
        // GRAS_A2D_SCISSOR_TL/BR (0x8507..0x8508) are usage="blit" non-context registers on A8XX
        // and MUST be emitted via Type-4 packet, NEVER inside CP_CONTEXT_REG_BUNCH!
        const auto a2d_tl_fc = GRAS_A2D_SCISSOR_TL(A8XX, .x = 0u, .y = 0u);
        const auto a2d_br_fc = GRAS_A2D_SCISSOR_BR(
            A8XX, .x = pl.render_width - 1u, .y = pl.render_height - 1u);
        const uint32_t a2d_sc_fc[2] = {
            static_cast<uint32_t>(a2d_tl_fc.value), static_cast<uint32_t>(a2d_br_fc.value)};
        NmEmitStatus a2d_st = writer.emit_pkt4(a2d_tl_fc.reg, a2d_sc_fc, 2u);
        if (a2d_st != NM_EMIT_OK) return a2d_st;
        const auto cl_arr_fc = GRAS_CL_ARRAY_SIZE(A8XX, .gras_cl_array_size = 0u);
        const auto &att0 = pl.colors[0];
        enum a3xx_color_swap sw0{};
        enum adreno_2d_ifmt ifmt0{};
        bool srgb0 = false;
        const auto hw_fmt0 = map_a830_pixel_format(att0.pixel_format, sw0, ifmt0, srgb0);
        const auto tile0 =
            (att0.layout == NM_LAYOUT_TILED_6_3 || color_is_ubwc[0]) ? TILE6_3 : TILE6_LINEAR;
        const enum a3xx_color_swap eff_sw0 = (tile0 != TILE6_LINEAR) ? WZYX : sw0;
        const auto info0 = RB_MRT_BUF_INFO(
            A8XX, 0, .color_format = hw_fmt0, .color_tile_mode = tile0,
            .color_swap = eff_sw0, .losslesscompen = color_is_ubwc[0]);
        const auto pitch0 = A6XX_RB_MRT_PITCH(0, .rb_mrt_pitch = att0.stride_bytes);
        const uint32_t arr_pitch0 = color_is_ubwc[0]
            ? color_ubwc[0].pixel_layer_size
            : ((att0.layout == NM_LAYOUT_TILED_6_3)
                   ? (att0.array_pitch_bytes ? att0.array_pitch_bytes : color_tiled[0].layer_size)
                   : (att0.array_pitch_bytes ? att0.array_pitch_bytes : (att0.stride_bytes * att0.height)));
        const auto apitch0 = A6XX_RB_MRT_ARRAY_PITCH(0, .rb_mrt_array_pitch = arr_pitch0);
        const auto base0 = pack_A6XX_RB_MRT_BASE(0, {.qword = color_pixel_va[0]});
        const auto gmem0 = A6XX_RB_MRT_BASE_GMEM(0, .dword = 0u);
        const auto cflag_addr0 = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(
            0, {.qword = color_is_ubwc[0] ? color_flag_va[0] : 0ULL});
        const auto cflag_pitch0 = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(
            0, .dword = color_is_ubwc[0] ? color_ubwc[0].flag_pitch_reg_val : 0u);
        const auto lrz_mrt0_fc = GRAS_LRZ_MRT_BUFFER_INFO_0(A8XX, .color_format = hw_fmt0);
        const std::pair<uint32_t, uint32_t> fc_bunch[] = {
            {cl_arr_fc.reg, static_cast<uint32_t>(cl_arr_fc.value)},
            {win_tl_fc.reg, static_cast<uint32_t>(win_tl_fc.value)},
            {win_br_fc.reg, static_cast<uint32_t>(win_br_fc.value)},
            {info0.reg, static_cast<uint32_t>(info0.value)},
            {pitch0.reg, static_cast<uint32_t>(pitch0.value)},
            {apitch0.reg, static_cast<uint32_t>(apitch0.value)},
            {base0.reg, static_cast<uint32_t>(base0.value & 0xFFFFFFFFu)},
            {base0.reg + 1u, static_cast<uint32_t>((base0.value >> 32u) & 0xFFFFFFFFu)},
            {gmem0.reg, static_cast<uint32_t>(gmem0.value)},
            {cflag_addr0.reg, static_cast<uint32_t>(cflag_addr0.value & 0xFFFFFFFFu)},
            {cflag_addr0.reg + 1u, static_cast<uint32_t>((cflag_addr0.value >> 32u) & 0xFFFFFFFFu)},
            {cflag_pitch0.reg, static_cast<uint32_t>(cflag_pitch0.value)},
            {lrz_mrt0_fc.reg, static_cast<uint32_t>(lrz_mrt0_fc.value)},
        };
        writer.mark_ccu_color_dirty();
        NmEmitStatus fst = writer.emit_context_reg_bunch(fc_bunch, sizeof(fc_bunch) / sizeof(fc_bunch[0]));
        if (fst != NM_EMIT_OK) return fst;
        return emit_metal_default_dynamic_state(writer, pl.render_width, pl.render_height);
    }
    writer.invalidate_sysmem_fast_chain();

    // 2. Mesa 6faf5977 tu6_sysmem_render_begin<A8XX> sequence:
    //    window scissor -> A2D scissor -> window offsets -> bin size (A8XX 13+ regs) ->
    //    VFD_RENDER_MODE -> RB_BUFFER_CNTL(0x3ff) -> RB_CLEAR_TARGET(SYSMEM) ->
    //    RB_CCU_CACHE_CNTL(0x087009F0) -> CP_SET_MARKER(A8XX, RM6_DIRECT_RENDER) ->
    //    CP_SKIP_IB2_ENABLE_GLOBAL(0) -> CP_SET_VISIBILITY_OVERRIDE(1) -> CP_SET_MODE(0) ->
    //    GRAS/RB_BIN_FOVEAT(0) -> LRZ_Q_CACHE_INVALIDATE.
    const auto win_tl = GRAS_SC_WINDOW_SCISSOR_TL(A8XX, .x = 0u, .y = 0u);
    const auto win_br = GRAS_SC_WINDOW_SCISSOR_BR(
        A8XX, .x = pl.render_width - 1u, .y = pl.render_height - 1u);
    const uint32_t win_sc[2] = {static_cast<uint32_t>(win_tl.value), static_cast<uint32_t>(win_br.value)};
    st = writer.emit_pkt4(win_tl.reg, win_sc, 2u);
    if (st != NM_EMIT_OK) return st;

    const auto a2d_tl = GRAS_A2D_SCISSOR_TL(A8XX, .x = 0u, .y = 0u);
    const auto a2d_br = GRAS_A2D_SCISSOR_BR(
        A8XX, .x = pl.render_width - 1u, .y = pl.render_height - 1u);
    const uint32_t a2d_sc[2] = {static_cast<uint32_t>(a2d_tl.value), static_cast<uint32_t>(a2d_br.value)};
    st = writer.emit_pkt4(a2d_tl.reg, a2d_sc, 2u);
    if (st != NM_EMIT_OK) return st;

    const auto rb_wo = A6XX_RB_WINDOW_OFFSET(.x = 0u, .y = 0u);
    const auto rbr_wo = A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = 0u, .y = 0u);
    const auto sp_wo = SP_WINDOW_OFFSET(A8XX, .x = 0u, .y = 0u);
    const auto tpl_wo = A6XX_TPL1_WINDOW_OFFSET(.x = 0u, .y = 0u);
    const auto tpla_wo = TPL1_A2D_WINDOW_OFFSET(A8XX, .x = 0u, .y = 0u);
    const std::pair<uint32_t, uint32_t> wo_bunch[5] = {
        {rb_wo.reg, static_cast<uint32_t>(rb_wo.value)},
        {rbr_wo.reg, static_cast<uint32_t>(rbr_wo.value)},
        {sp_wo.reg, static_cast<uint32_t>(sp_wo.value)},
        {tpl_wo.reg, static_cast<uint32_t>(tpl_wo.value)},
        {tpla_wo.reg, static_cast<uint32_t>(tpla_wo.value)},
    };
    st = writer.emit_context_reg_bunch(wo_bunch, 5u);
    if (st != NM_EMIT_OK) return st;

    // A8XX tu6_emit_bin_size<A8XX>(0, 0, RENDERING_PASS)
    const auto gras_bin_sys = GRAS_SC_BIN_CNTL(
        A8XX, .binw = 0u, .binh = 0u, .render_mode = RENDERING_PASS,
        .force_lrz_write_dis = true, .lrz_feedback_zmode_mask = LRZ_FEEDBACK_NONE,
        .force_lrz_dis = true);
    const auto rb_cntl_sys = RB_CNTL(
        A8XX, .binw = 0u, .binh = 0u, .render_mode = RENDERING_PASS,
        .force_lrz_write_dis = true, .lrz_feedback_zmode_mask = LRZ_FEEDBACK_NONE);
    st = writer.emit_reg32(gras_bin_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(rb_cntl_sys);
    if (st != NM_EMIT_OK) return st;

    const auto tpl_bin = TPL1_BIN_SIZE(A8XX, .binw = 0u, .binh = 0u);
    const auto tpla_bin = TPL1_A2D_BIN_SIZE(A8XX, .binw = 0u, .binh = 0u);
    const auto sp_bin = SP_BIN_SIZE(A8XX, .binw = 0u, .binh = 0u);
    const auto depth_dim = RB_DEPTH_GMEM_DIMENSION(A8XX, .width = 0u, .height = 0u);
    const auto sten_dim = RB_STENCIL_GMEM_DIMENSION(A8XX, .width = 0u, .height = 0u);
    std::pair<uint32_t, uint32_t> bin_crb[13];
    size_t bin_crb_n = 0u;
    bin_crb[bin_crb_n++] = {tpl_bin.reg, static_cast<uint32_t>(tpl_bin.value)};
    bin_crb[bin_crb_n++] = {tpla_bin.reg, static_cast<uint32_t>(tpla_bin.value)};
    bin_crb[bin_crb_n++] = {sp_bin.reg, static_cast<uint32_t>(sp_bin.value)};
    for (uint32_t i = 0u; i < 8u; ++i) {
        const auto mdim = RB_MRT_GMEM_DIMENSION_REG(A8XX, i, .width = 0u, .height = 0u);
        bin_crb[bin_crb_n++] = {mdim.reg, static_cast<uint32_t>(mdim.value)};
    }
    bin_crb[bin_crb_n++] = {depth_dim.reg, static_cast<uint32_t>(depth_dim.value)};
    bin_crb[bin_crb_n++] = {sten_dim.reg, static_cast<uint32_t>(sten_dim.value)};
    st = writer.emit_context_reg_bunch(bin_crb, bin_crb_n);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(RB_RESOLVE_CNTL_3(A8XX, .binw = 0u, .binh = 0u));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_BUFFER_CNTL(
        A8XX, .z_sysmem = true, .s_sysmem = true,
        .rt0_sysmem = true, .rt1_sysmem = true, .rt2_sysmem = true, .rt3_sysmem = true,
        .rt4_sysmem = true, .rt5_sysmem = true, .rt6_sysmem = true, .rt7_sysmem = true));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_CLEAR_TARGET(A8XX, .clear_mode = CLEAR_MODE_SYSMEM));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_CCU_CACHE_CNTL(
        A8XX,
        .depth_cache_size = CCU_CACHE_SIZE_FULL, .depth_offset = kSysmemCcuDepthOffset,
        .color_cache_size = CCU_CACHE_SIZE_FULL, .color_offset = kSysmemCcuColorOffset));
    if (st != NM_EMIT_OK) return st;

    const uint32_t m_direct = pack_a830_set_marker(RM6_DIRECT_RENDER);
    st = writer.emit_pkt7(CP_SET_MARKER, &m_direct, 1u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t skip_ib2_off = 0u;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &skip_ib2_off, 1u);
    if (st != NM_EMIT_OK) return st;
    const uint32_t vis_override_on = 1u;
    st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_override_on, 1u);
    if (st != NM_EMIT_OK) return st;
    const uint32_t mode0 = 0u;
    st = writer.emit_pkt7(CP_SET_MODE, &mode0, 1u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_BIN_FOVEAT(A8XX, .dword = 0u));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_BIN_FOVEAT(A8XX, .dword = 0u));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_event(LRZ_Q_CACHE_INVALIDATE);
    if (st != NM_EMIT_OK) return st;

    // 2.5. Hardware Generic Clear (BLIT_EVENT_CLEAR in CLEAR_MODE_SYSMEM) for MSAA 2x/4x clears.
    const bool gen_z_clear = use_generic_clear && will_z_clear;
    const bool gen_s_clear = use_generic_clear && will_s_clear;
    if (gen_color_clear || gen_z_clear || gen_s_clear) {
        st = writer.emit_barrier(true, true, true, gen_z_clear || gen_s_clear);
        if (st != NM_EMIT_OK) return st;

        st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(.samples = hw_samples));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(A6XX_RB_RESOLVE_CNTL_0(.yuv_plane_id = 0u));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(.dword = 0u));
        if (st != NM_EMIT_OK) return st;

        uint32_t color_buf_id = 0u;
        for (uint32_t i = 0u; i < pl.color_count; ++i) {
            const auto &att = pl.colors[i];
            if (att.pixel_format == NM_FMT_NONE || att.load_action != NM_LOAD_ACTION_CLEAR) continue;
            enum a3xx_color_swap sw{};
            enum adreno_2d_ifmt ifmt{};
            bool srgb = false;
            const auto hw_fmt = map_a830_pixel_format(att.pixel_format, sw, ifmt, srgb);
            const auto tile =
                (att.layout == NM_LAYOUT_TILED_6_3 || color_is_ubwc[i]) ? TILE6_3 : TILE6_LINEAR;
            const enum a3xx_color_swap eff_sw = (tile != TILE6_LINEAR) ? WZYX : sw;
            const uint32_t clear_w = (pl.render_width < att.width) ? pl.render_width : att.width;
            const uint32_t clear_h = (pl.render_height < att.height) ? pl.render_height : att.height;

            const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = 0u, .y = 0u);
            const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = clear_w - 1u, .y = clear_h - 1u);
            const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
            st = writer.emit_pkt4(rc1.reg, rc12, 2u);
            if (st != NM_EMIT_OK) return st;

            uint32_t clear_dw[4] = {0u, 0u, 0u, 0u};
            nm_a740_pack_resolve_clear_color(att.pixel_format, att.clear_value, clear_dw);
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, clear_dw, 4u);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
                .type = BLIT_EVENT_CLEAR,
                .sample_0 = is_pure_int_format(att.pixel_format),
                .depth = false,
                .clear_mask = 0xFu,
                .buffer_id = (color_buf_id++) & 0x7u,
            ));
            if (st != NM_EMIT_OK) return st;

            const auto sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(
                .tile_mode = tile, .flags = color_is_ubwc[i], .samples = hw_samples,
                .color_swap = eff_sw, .color_format = hw_fmt);
            const auto sys_base = pack_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE({.qword = color_pixel_va[i]});
            const auto sys_pitch = A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(
                .rb_resolve_system_buffer_pitch = att.stride_bytes);
            const uint32_t sys_words[4] = {
                static_cast<uint32_t>(sys_info.value),
                static_cast<uint32_t>(sys_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((sys_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(sys_pitch.value),
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, sys_words, 4u);
            if (st != NM_EMIT_OK) return st;

            const uint32_t sys_flags[3] = {
                color_is_ubwc[i] ? static_cast<uint32_t>(color_flag_va[i] & 0xFFFFFFFFu) : 0u,
                color_is_ubwc[i] ? static_cast<uint32_t>((color_flag_va[i] >> 32u) & 0xFFFFFFFFu) : 0u,
                color_is_ubwc[i] ? color_ubwc[i].flag_pitch_reg_val : 0u,
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, sys_flags, 3u);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_event(CCU_RESOLVE);
            if (st != NM_EMIT_OK) return st;
        }
        if (gen_z_clear) {
            const auto &ds = pl.depth_stencil;
            const uint32_t d_w = (pl.render_width < ds.width) ? pl.render_width : ds.width;
            const uint32_t d_h = (pl.render_height < ds.height) ? pl.render_height : ds.height;
            const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = 0u, .y = 0u);
            const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = d_w - 1u, .y = d_h - 1u);
            const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
            st = writer.emit_pkt4(rc1.reg, rc12, 2u);
            if (st != NM_EMIT_OK) return st;

            uint32_t dvals[4] = {0u, 0u, 0u, 0u};
            nm_a740_pack_resolve_clear_color(ds.pixel_format, ds.clear_value, dvals);
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, dvals, 4u);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
                .type = BLIT_EVENT_CLEAR, .sample_0 = true, .depth = true,
                .clear_mask = 0xFu, .buffer_id = 0x8u));
            if (st != NM_EMIT_OK) return st;

            const bool is_d16 = (ds.pixel_format == NM_FMT_DEPTH16_UNORM);
            const auto sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(
                .tile_mode = TILE6_3, .flags = ds_is_ubwc, .samples = hw_samples,
                .color_swap = WZYX, .color_format = is_d16 ? FMT6_16_UNORM : FMT6_32_FLOAT);
            const auto sys_base = pack_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE({.qword = ds_pixel_va});
            const auto sys_pitch = A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(
                .rb_resolve_system_buffer_pitch = ds.stride_bytes);
            const uint32_t sys_words[4] = {
                static_cast<uint32_t>(sys_info.value),
                static_cast<uint32_t>(sys_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((sys_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(sys_pitch.value),
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, sys_words, 4u);
            if (st != NM_EMIT_OK) return st;

            const uint32_t dsys_flags[3] = {
                ds_is_ubwc ? static_cast<uint32_t>(ds_flag_va & 0xFFFFFFFFu) : 0u,
                ds_is_ubwc ? static_cast<uint32_t>((ds_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
                ds_is_ubwc ? ds_ubwc.flag_pitch_reg_val : 0u,
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, dsys_flags, 3u);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_event(CCU_RESOLVE);
            if (st != NM_EMIT_OK) return st;
        }
        if (gen_s_clear) {
            const uint32_t d_w = (ds_stencil_w && pl.render_width < ds_stencil_w)
                ? pl.render_width : (ds_stencil_w ? ds_stencil_w : pl.render_width);
            const uint32_t d_h = (ds_stencil_h && pl.render_height < ds_stencil_h)
                ? pl.render_height : (ds_stencil_h ? ds_stencil_h : pl.render_height);
            const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = 0u, .y = 0u);
            const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = d_w - 1u, .y = d_h - 1u);
            const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
            st = writer.emit_pkt4(rc1.reg, rc12, 2u);
            if (st != NM_EMIT_OK) return st;

            const uint32_t sclear[4] = {pl.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, sclear, 4u);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
                .type = BLIT_EVENT_CLEAR, .sample_0 = true, .depth = true,
                .clear_mask = 0xFu, .buffer_id = 0x9u));
            if (st != NM_EMIT_OK) return st;

            const auto sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(
                .tile_mode = TILE6_3, .flags = false, .samples = hw_samples,
                .color_swap = WZYX, .color_format = FMT6_8_UINT);
            const auto sys_base = pack_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE({.qword = ds_stencil_va});
            const auto sys_pitch = A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(
                .rb_resolve_system_buffer_pitch = ds_stencil_tiled.pixel_pitch);
            const uint32_t sys_words[4] = {
                static_cast<uint32_t>(sys_info.value),
                static_cast<uint32_t>(sys_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((sys_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(sys_pitch.value),
            };
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, sys_words, 4u);
            if (st != NM_EMIT_OK) return st;

            const uint32_t zero_flags[3] = {0u, 0u, 0u};
            st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, zero_flags, 3u);
            if (st != NM_EMIT_OK) return st;

            st = writer.emit_event(CCU_RESOLVE);
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_event(CCU_END_RESOLVE_GROUP);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_barrier(true, true, true, gen_z_clear || gen_s_clear);
        if (st != NM_EMIT_OK) return st;
    }

    // 3. Render pass control regs (A8XX GRAS_SC_CNTL has no ccusinglecachelinesize field).
    const auto rb_render = RB_RENDER_CNTL(
        A8XX, .fs_disable = false, .raster_mode = TYPE_TILED, .raster_direction = LR_TB);
    const auto gras_render_init = GRAS_SU_RENDER_CNTL(A8XX, .fs_disable = false);
    const auto sp_render_init = SP_RENDER_CNTL(A8XX, .fs_disable = false);
    const auto gras_sc = GRAS_SC_CNTL(
        A8XX,
        .single_prim_mode = raster_order_feedback ? FLUSH_PER_OVERLAP_AND_OVERWRITE : NO_FLUSH,
        .raster_mode = TYPE_TILED,
        .raster_direction = LR_TB,
        .sequenced_thread_distribution = DIST_SCREEN_COORD,
    );
    const auto rb_sfreq = A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false);
    const auto gras_sfreq = A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false);
    const auto rb_mrt_cntl = A6XX_RB_PS_MRT_CNTL(.mrt = pl.color_count);
    auto rt_active = [&](uint32_t idx) -> uint32_t {
        return (idx < pl.color_count && pl.colors[idx].pixel_format != NM_FMT_NONE) ? 0xFu : 0u;
    };
    const auto rb_out_mask = A6XX_RB_PS_OUTPUT_MASK(
        .rt0 = rt_active(0), .rt1 = rt_active(1),
        .rt2 = rt_active(2), .rt3 = rt_active(3),
        .rt4 = rt_active(4), .rt5 = rt_active(5),
        .rt6 = rt_active(6), .rt7 = rt_active(7),
    );
    const auto init_z_mode = ds_is_s8_only ? A6XX_LATE_Z : A6XX_EARLY_Z;
    const auto rb_z_plane = A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = init_z_mode);
    const auto gras_z_plane = GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = init_z_mode);

    const struct fd_reg_pair rp_pkt4[] = {
        rb_render, gras_render_init, sp_render_init, gras_sc,
        rb_sfreq, gras_sfreq, rb_mrt_cntl, rb_out_mask, rb_z_plane, gras_z_plane,
    };
    for (const auto &r : rp_pkt4) {
        st = writer.emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }

    // 4. Depth/Stencil buffer descriptors.
    if (pl.has_depth_stencil) {
        writer.mark_ccu_depth_dirty();
        const auto &ds = pl.depth_stencil;
        const auto dfmt = ds_is_s8_only ? DEPTH6_32 : map_depth_format(ds.pixel_format);
        const bool d_ubwc = !ds_is_s8_only && ds_is_ubwc;
        const uint64_t pixel_va = ds_is_s8_only ? ds_stencil_va : ds_pixel_va;
        const uint32_t dpitch_val = ds_is_s8_only ? ds_stencil_tiled.pixel_pitch : ds.stride_bytes;
        const uint32_t darr = ds_is_s8_only
            ? ds_stencil_tiled.layer_size
            : (d_ubwc ? ds_ubwc.pixel_layer_size : ds_tiled.layer_size);
        const auto dinfo = RB_DEPTH_BUFFER_INFO(
            A8XX, .depth_format = dfmt, .tilemode = TILE6_3, .losslesscompen = d_ubwc);
        const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(A8XX, .depth_format = dfmt);
        const auto dpitch = A6XX_RB_DEPTH_BUFFER_PITCH(.rb_depth_buffer_pitch = dpitch_val);
        const auto dapitch = A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(.rb_depth_buffer_array_pitch = darr);
        const auto dbase = pack_A6XX_RB_DEPTH_BUFFER_BASE({.qword = pixel_va});
        const auto dflag_base = pack_A6XX_RB_DEPTH_FLAG_BUFFER_BASE({.qword = d_ubwc ? ds_flag_va : 0ULL});
        st = writer.emit_reg32(gras_dinfo);
        if (st != NM_EMIT_OK) return st;
        const uint32_t d_regs[6] = {
            static_cast<uint32_t>(dinfo.value),
            static_cast<uint32_t>(dpitch.value),
            static_cast<uint32_t>(dapitch.value),
            static_cast<uint32_t>(dbase.value & 0xFFFFFFFFu),
            static_cast<uint32_t>((dbase.value >> 32u) & 0xFFFFFFFFu),
            0u, // RB_DEPTH_GMEM_BASE = 0 in SYSMEM
        };
        st = writer.emit_pkt4(dinfo.reg, d_regs, 6u);
        if (st != NM_EMIT_OK) return st;
        const uint32_t df_regs[3] = {
            d_ubwc ? static_cast<uint32_t>(ds_flag_va & 0xFFFFFFFFu) : 0u,
            d_ubwc ? static_cast<uint32_t>((ds_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
            d_ubwc ? ds_ubwc.flag_pitch_reg_val : 0u,
        };
        st = writer.emit_pkt4(dflag_base.reg, df_regs, 3u);
        if (st != NM_EMIT_OK) return st;
    } else {
        const auto dinfo = RB_DEPTH_BUFFER_INFO(A8XX, .depth_format = DEPTH6_NONE, .tilemode = TILE6_LINEAR);
        const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(A8XX, .depth_format = DEPTH6_NONE);
        const auto dflag_base = pack_A6XX_RB_DEPTH_FLAG_BUFFER_BASE({.qword = 0ULL});
        st = writer.emit_reg32(dinfo);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(gras_dinfo);
        if (st != NM_EMIT_OK) return st;
        const uint32_t df_zero[3] = {0u, 0u, 0u};
        st = writer.emit_pkt4(dflag_base.reg, df_zero, 3u);
        if (st != NM_EMIT_OK) return st;
    }
    if (pl.has_depth_stencil && ds_has_stencil) {
        const auto st_info = RB_STENCIL_BUFFER_INFO(
            A8XX, .separate_stencil = true, .tilemode = TILE6_3);
        const auto st_pitch = A6XX_RB_STENCIL_BUFFER_PITCH(
            .rb_stencil_buffer_pitch = ds_stencil_tiled.pixel_pitch);
        const auto st_apitch = A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(
            .rb_stencil_buffer_array_pitch = ds_stencil_arr_pitch);
        const auto st_base = pack_A6XX_RB_STENCIL_BUFFER_BASE({.qword = ds_stencil_va});
        const uint32_t st_regs[6] = {
            static_cast<uint32_t>(st_info.value),
            static_cast<uint32_t>(st_pitch.value),
            static_cast<uint32_t>(st_apitch.value),
            static_cast<uint32_t>(st_base.value & 0xFFFFFFFFu),
            static_cast<uint32_t>((st_base.value >> 32u) & 0xFFFFFFFFu),
            0u, // RB_STENCIL_GMEM_BASE = 0 in SYSMEM
        };
        st = writer.emit_pkt4(st_info.reg, st_regs, 6u);
        if (st != NM_EMIT_OK) return st;
    } else {
        st = writer.emit_reg32(RB_STENCIL_BUFFER_INFO(A8XX, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
    }

    // 5. MSAA + Dither + Array Size + MRT[0..7] Sysmem descriptors via CP_CONTEXT_REG_BUNCH.
    //    NOTE: On A8XX, TPL1_MSAA_SAMPLE_POS_CNTL was removed (0xb304 is TPL1_BIN_SIZE!).
    const auto gras_ras_msaa = GRAS_SC_RAS_MSAA_CNTL(A8XX, .samples = hw_samples);
    const auto gras_dst_msaa = GRAS_SC_DEST_MSAA_CNTL(A8XX, .samples = hw_samples, .msaa_disable = msaa_disable);
    const auto rb_ras_msaa = A6XX_RB_RAS_MSAA_CNTL(.samples = hw_samples);
    const auto rb_dst_msaa = A6XX_RB_DEST_MSAA_CNTL(.samples = hw_samples, .msaa_disable = msaa_disable);
    const auto tpl_ras_msaa = A6XX_TPL1_RAS_MSAA_CNTL(.samples = hw_samples);
    const auto tpl_dst_msaa = A6XX_TPL1_DEST_MSAA_CNTL(.samples = hw_samples, .msaa_disable = msaa_disable);
    const auto gras_spos = GRAS_SC_MSAA_SAMPLE_POS_CNTL(A8XX, .location_enable = false);
    const auto rb_spos = A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = false);
    const auto rb_dither = A6XX_RB_DITHER_CNTL(.dword = 0u);
    const auto sp_dither = SP_DITHER_CNTL(A8XX, .dword = 0u);
    const uint32_t arr_sz = (pl.reserved > 1u) ? std::min<uint32_t>(pl.reserved - 1u, 2047u) : 0u;
    const auto cl_arr = GRAS_CL_ARRAY_SIZE(A8XX, .gras_cl_array_size = arr_sz);

    std::pair<uint32_t, uint32_t> bunch[96];
    size_t bunch_n = 0u;
    auto push_b = [&](uint32_t reg, uint32_t val) { bunch[bunch_n++] = {reg, val}; };
    push_b(gras_ras_msaa.reg, static_cast<uint32_t>(gras_ras_msaa.value));
    push_b(gras_dst_msaa.reg, static_cast<uint32_t>(gras_dst_msaa.value));
    push_b(rb_ras_msaa.reg, static_cast<uint32_t>(rb_ras_msaa.value));
    push_b(rb_dst_msaa.reg, static_cast<uint32_t>(rb_dst_msaa.value));
    push_b(tpl_ras_msaa.reg, static_cast<uint32_t>(tpl_ras_msaa.value));
    push_b(tpl_dst_msaa.reg, static_cast<uint32_t>(tpl_dst_msaa.value));
    push_b(gras_spos.reg, static_cast<uint32_t>(gras_spos.value));
    push_b(rb_spos.reg, static_cast<uint32_t>(rb_spos.value));
    push_b(rb_dither.reg, static_cast<uint32_t>(rb_dither.value));
    push_b(sp_dither.reg, static_cast<uint32_t>(sp_dither.value));
    push_b(cl_arr.reg, static_cast<uint32_t>(cl_arr.value));

    enum a6xx_format mrt0_hw_fmt = FMT6_NONE;
    uint8_t active_mrt_mask = 0u;
    const uint8_t prev_dirty_mrt_mask = writer.sysmem_mrt_dirty_mask();
    for (uint32_t i = 0u; i < 8u; ++i) {
        const bool active = (i < pl.color_count && pl.colors[i].pixel_format != NM_FMT_NONE);
        if (active) {
            active_mrt_mask |= static_cast<uint8_t>(1u << i);
            writer.mark_ccu_color_dirty();
            const auto &att = pl.colors[i];
            enum a3xx_color_swap sw{};
            enum adreno_2d_ifmt ifmt{};
            bool srgb = false;
            const auto hw_fmt = map_a830_pixel_format(att.pixel_format, sw, ifmt, srgb);
            if (i == 0u) mrt0_hw_fmt = hw_fmt;
            const auto tile =
                (att.layout == NM_LAYOUT_TILED_6_3 || color_is_ubwc[i]) ? TILE6_3 : TILE6_LINEAR;
            const enum a3xx_color_swap eff_sw = (tile != TILE6_LINEAR) ? WZYX : sw;
            const auto info = RB_MRT_BUF_INFO(
                A8XX, i, .color_format = hw_fmt, .color_tile_mode = tile,
                .color_swap = eff_sw, .losslesscompen = color_is_ubwc[i]);
            const auto pitch = A6XX_RB_MRT_PITCH(i, .rb_mrt_pitch = att.stride_bytes);
            const uint32_t arr_pitch = color_is_ubwc[i]
                ? color_ubwc[i].pixel_layer_size
                : ((att.layout == NM_LAYOUT_TILED_6_3)
                       ? (att.array_pitch_bytes ? att.array_pitch_bytes : color_tiled[i].layer_size)
                       : (att.array_pitch_bytes ? att.array_pitch_bytes : (att.stride_bytes * att.height)));
            const auto apitch = A6XX_RB_MRT_ARRAY_PITCH(i, .rb_mrt_array_pitch = arr_pitch);
            const auto base = pack_A6XX_RB_MRT_BASE(i, {.qword = color_pixel_va[i]});
            const auto gmem = A6XX_RB_MRT_BASE_GMEM(i, .dword = 0u);
            const auto cflag_addr = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(
                i, {.qword = color_is_ubwc[i] ? color_flag_va[i] : 0ULL});
            const auto cflag_pitch = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(
                i, .dword = color_is_ubwc[i] ? color_ubwc[i].flag_pitch_reg_val : 0u);
            push_b(info.reg, static_cast<uint32_t>(info.value));
            push_b(pitch.reg, static_cast<uint32_t>(pitch.value));
            push_b(apitch.reg, static_cast<uint32_t>(apitch.value));
            push_b(base.reg, static_cast<uint32_t>(base.value & 0xFFFFFFFFu));
            push_b(base.reg + 1u, static_cast<uint32_t>((base.value >> 32u) & 0xFFFFFFFFu));
            push_b(gmem.reg, static_cast<uint32_t>(gmem.value));
            push_b(cflag_addr.reg, static_cast<uint32_t>(cflag_addr.value & 0xFFFFFFFFu));
            push_b(cflag_addr.reg + 1u, static_cast<uint32_t>((cflag_addr.value >> 32u) & 0xFFFFFFFFu));
            push_b(cflag_pitch.reg, static_cast<uint32_t>(cflag_pitch.value));
        } else if ((prev_dirty_mrt_mask & (1u << i)) != 0u) {
            const auto info = RB_MRT_BUF_INFO(A8XX, i, .dword = 0u);
            const auto pitch = A6XX_RB_MRT_PITCH(i, .dword = 0u);
            const auto apitch = A6XX_RB_MRT_ARRAY_PITCH(i, .dword = 0u);
            const auto base = pack_A6XX_RB_MRT_BASE(i, {.qword = 0ULL});
            const auto gmem = A6XX_RB_MRT_BASE_GMEM(i, .dword = 0u);
            const auto cflag_addr = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, {.qword = 0ULL});
            const auto cflag_pitch = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(i, .dword = 0u);
            push_b(info.reg, 0u);
            push_b(pitch.reg, 0u);
            push_b(apitch.reg, 0u);
            push_b(base.reg, 0u);
            push_b(base.reg + 1u, 0u);
            push_b(gmem.reg, 0u);
            push_b(cflag_addr.reg, 0u);
            push_b(cflag_addr.reg + 1u, 0u);
            push_b(cflag_pitch.reg, 0u);
        }
    }
    const auto lrz_mrt0 = GRAS_LRZ_MRT_BUFFER_INFO_0(A8XX, .color_format = mrt0_hw_fmt);
    push_b(lrz_mrt0.reg, static_cast<uint32_t>(lrz_mrt0.value));

    st = writer.emit_context_reg_bunch(bunch, bunch_n);
    if (st != NM_EMIT_OK) return st;

    writer.set_sysmem_mrt_dirty_mask(active_mrt_mask);
    if (sysmem_fast_chain_state_ok && (active_mrt_mask == 1u)) {
        writer.set_sysmem_fast_chain(true, static_cast<uint32_t>(gras_sc.value));
    }

    return emit_metal_default_dynamic_state(writer, pl.render_width, pl.render_height);
}

NmEmitStatus emit_sysmem_render_pass_end(Gen8IbWriter &writer) {
    if (!writer.sysmem_fast_chain() || a830_sysmem_fast_chain_disabled()) {
        const uint32_t skip_ib2_off = 0u;
        NmEmitStatus st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &skip_ib2_off, 1u);
        if (st != NM_EMIT_OK) return st;
    }
    return writer.emit_disable_all_draw_states();
}

NmEmitStatus emit_sysmem_msaa_resolve(Gen8IbWriter &writer,
                                      const NmRenderPassAttachmentDesc &src_msaa,
                                      const NmRenderPassAttachmentDesc &dst_1x,
                                      uint32_t render_w, uint32_t render_h,
                                      uint32_t sample_count) {
    if ((sample_count != 2u && sample_count != 4u) ||
        render_w == 0u || render_h == 0u ||
        src_msaa.width < render_w || src_msaa.height < render_h ||
        dst_1x.width < render_w || dst_1x.height < render_h ||
        src_msaa.pixel_format != dst_1x.pixel_format) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (!is_color_render_format(src_msaa.pixel_format)) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    enum a3xx_color_swap sw{};
    enum adreno_2d_ifmt ifmt{};
    bool srgb = false;
    const auto hw_fmt = map_a830_pixel_format(src_msaa.pixel_format, sw, ifmt, srgb);
    if (hw_fmt == FMT6_NONE) return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);

    bool src_is_ubwc = false;
    uint64_t src_pixel_va = src_msaa.va;
    uint64_t src_flag_va = 0ULL;
    NmA830Ubwc5Layout src_ubwc{};
    if (src_msaa.layout == NM_LAYOUT_UBWC_4) {
        NmEmitStatus ust = nm_a830_resolve_att_ubwc5(
            &src_msaa, sample_count, &src_pixel_va, &src_flag_va, &src_ubwc);
        if (ust != NM_EMIT_OK) return ust;
        src_is_ubwc = true;
    } else if (src_msaa.layout == NM_LAYOUT_TILED_6_3) {
        NmA740Tiled63Layout src_tiled{};
        NmEmitStatus tst = nm_a740_validate_tiled63_surface(
            src_msaa.va, src_msaa.size_bytes, 1u, src_msaa.width, src_msaa.height,
            src_msaa.stride_bytes, src_msaa.pixel_format, sample_count, 1u, &src_tiled);
        if (tst != NM_EMIT_OK) return tst;
    } else if (src_msaa.layout == NM_LAYOUT_LINEAR) {
        const uint64_t min_row = static_cast<uint64_t>(src_msaa.width) *
                                 static_cast<uint64_t>(a830_pixel_format_bpp(src_msaa.pixel_format)) *
                                 static_cast<uint64_t>(sample_count);
        if (src_msaa.va == 0ULL || (src_msaa.va & 0x3FULL) != 0ULL ||
            src_msaa.stride_bytes == 0u || (src_msaa.stride_bytes & 0x3Fu) != 0u ||
            static_cast<uint64_t>(src_msaa.stride_bytes) < min_row) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint64_t req =
            static_cast<uint64_t>(src_msaa.height - 1u) * static_cast<uint64_t>(src_msaa.stride_bytes) + min_row;
        if (src_msaa.size_bytes < req) return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    } else {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    bool dst_is_ubwc = false;
    uint64_t dst_pixel_va = dst_1x.va;
    uint64_t dst_flag_va = 0ULL;
    NmA830Ubwc5Layout dst_ubwc{};
    if (dst_1x.layout == NM_LAYOUT_UBWC_4) {
        NmEmitStatus ust = nm_a830_resolve_att_ubwc5(
            &dst_1x, 1u, &dst_pixel_va, &dst_flag_va, &dst_ubwc);
        if (ust != NM_EMIT_OK) return ust;
        dst_is_ubwc = true;
    } else if (dst_1x.layout == NM_LAYOUT_TILED_6_3) {
        NmA740Tiled63Layout dst_tiled{};
        NmEmitStatus tst = nm_a740_validate_tiled63_surface(
            dst_1x.va, dst_1x.size_bytes, 1u, dst_1x.width, dst_1x.height,
            dst_1x.stride_bytes, dst_1x.pixel_format, 1u, 1u, &dst_tiled);
        if (tst != NM_EMIT_OK) return tst;
    } else if (dst_1x.layout == NM_LAYOUT_LINEAR) {
        const uint64_t min_row = static_cast<uint64_t>(dst_1x.width) *
                                 static_cast<uint64_t>(a830_pixel_format_bpp(dst_1x.pixel_format));
        if (dst_1x.va == 0ULL || (dst_1x.va & 0x3FULL) != 0ULL ||
            dst_1x.stride_bytes == 0u || (dst_1x.stride_bytes & 0x3Fu) != 0u ||
            static_cast<uint64_t>(dst_1x.stride_bytes) < min_row) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint64_t req =
            static_cast<uint64_t>(dst_1x.height - 1u) * static_cast<uint64_t>(dst_1x.stride_bytes) + min_row;
        if (dst_1x.size_bytes < req) return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    } else {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    bool dummy_dis = false;
    const auto hw_src_samples = map_samples(sample_count, dummy_dis);
    const auto src_tile =
        (src_msaa.layout == NM_LAYOUT_TILED_6_3 || src_is_ubwc) ? TILE6_3 : TILE6_LINEAR;
    const auto dst_tile =
        (dst_1x.layout == NM_LAYOUT_TILED_6_3 || dst_is_ubwc) ? TILE6_3 : TILE6_LINEAR;
    enum a3xx_color_swap eff_src_sw = (src_tile != TILE6_LINEAR) ? WZYX : sw;
    const enum a3xx_color_swap eff_dst_sw = (dst_tile != TILE6_LINEAR) ? WZYX : sw;
    const auto tpl_src_fmt = map_a830_a2d_src_fmt(src_msaa.pixel_format, src_tile, hw_fmt, eff_src_sw);

    const uint32_t m_blit = pack_a830_set_marker(RM6_BLIT2DSCALE);
    NmEmitStatus st = writer.emit_pkt7(CP_SET_MARKER, &m_blit, 1u);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
        .rotate = ROTATE_0, .color_format = hw_fmt, .mask = 0xFu,
        .ifmt = ifmt, .raster_mode = TYPE_TILED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
        A8XX, .rotate = ROTATE_0, .color_format = hw_fmt, .mask = 0xFu,
        .ifmt = ifmt, .raster_mode = TYPE_TILED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(A8XX, .raw_copy = false, .type = A6XX_TEX_2D));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
        A8XX,
        .half_precision = map_a830_a2d_half_precision(src_msaa.pixel_format),
        .ifmt_type = map_a830_a2d_output_ifmt(src_msaa.pixel_format),
        .color_format = map_a830_a2d_sp_fmt(hw_fmt),
        .srgb = srgb,
        .mask = 0xFu));
    if (st != NM_EMIT_OK) return st;

    const bool is_pure_int = is_pure_int_format(src_msaa.pixel_format);
    const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
        A8XX,
        .color_format = tpl_src_fmt,
        .tile_mode = src_tile,
        .color_swap = eff_src_sw,
        .flags = src_is_ubwc,
        .srgb = srgb,
        .samples = hw_src_samples,
        .samples_average = !is_pure_int,
        .unk20 = true,
        .unk22 = true,
    );
    const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A8XX, .width = src_msaa.width, .height = src_msaa.height);
    const auto src_pitch = TPL1_A2D_SRC_TEXTURE_PITCH(A8XX, .pitch = src_msaa.stride_bytes);
    const uint32_t src_regs[5] = {
        static_cast<uint32_t>(src_info.value),
        static_cast<uint32_t>(src_size.value),
        static_cast<uint32_t>(src_pixel_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((src_pixel_va >> 32u) & 0xFFFFFFFFu),
        static_cast<uint32_t>(src_pitch.value),
    };
    st = writer.emit_pkt4(src_info.reg, src_regs, 5u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t src_flags[3] = {
        src_is_ubwc ? static_cast<uint32_t>(src_flag_va & 0xFFFFFFFFu) : 0u,
        src_is_ubwc ? static_cast<uint32_t>((src_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
        src_is_ubwc ? src_ubwc.tpl_flag_pitch_reg_val : 0u,
    };
    const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg;
    st = writer.emit_pkt4(src_flag_reg, src_flags, 3u);
    if (st != NM_EMIT_OK) return st;

    const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
        .color_format = hw_fmt, .tile_mode = dst_tile, .color_swap = eff_dst_sw,
        .flags = dst_is_ubwc, .srgb = srgb, .samples = MSAA_ONE);
    const auto dst_pitch = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_1x.stride_bytes);
    const uint32_t dst_regs[4] = {
        static_cast<uint32_t>(dst_info.value),
        static_cast<uint32_t>(dst_pixel_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((dst_pixel_va >> 32u) & 0xFFFFFFFFu),
        static_cast<uint32_t>(dst_pitch.value),
    };
    st = writer.emit_pkt4(dst_info.reg, dst_regs, 4u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t dst_flags[3] = {
        dst_is_ubwc ? static_cast<uint32_t>(dst_flag_va & 0xFFFFFFFFu) : 0u,
        dst_is_ubwc ? static_cast<uint32_t>((dst_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
        dst_is_ubwc ? dst_ubwc.flag_pitch_reg_val : 0u,
    };
    st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flags, 3u);
    if (st != NM_EMIT_OK) return st;

    const auto tl = GRAS_A2D_DEST_TL(A8XX, .x = 0u, .y = 0u);
    const auto br = GRAS_A2D_DEST_BR(A8XX, .x = render_w - 1u, .y = render_h - 1u);
    const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
    st = writer.emit_pkt4(tl.reg, rect, 2u);
    if (st != NM_EMIT_OK) return st;

    const auto sx0 = GRAS_A2D_SRC_XMIN(A8XX, .gras_a2d_src_xmin = 0);
    const uint32_t src_win[4] = {
        0u,
        static_cast<uint32_t>((render_w - 1u) << 8u),
        0u,
        static_cast<uint32_t>((render_h - 1u) << 8u),
    };
    st = writer.emit_pkt4(sx0.reg, src_win, 4u);
    if (st != NM_EMIT_OK) return st;

    const auto sc_tl = GRAS_A2D_SCISSOR_TL(A8XX, .x = 0u, .y = 0u);
    const auto sc_br = GRAS_A2D_SCISSOR_BR(A8XX, .x = render_w - 1u, .y = render_h - 1u);
    const uint32_t sc_regs[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
    st = writer.emit_pkt4(sc_tl.reg, sc_regs, 2u);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_wfi();
    if (st != NM_EMIT_OK) return st;
    const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
    st = writer.emit_pkt7(CP_BLIT, &blit_w, 1u);
    if (st != NM_EMIT_OK) return st;
    return writer.emit_barrier(true, true, true, false);
}

NmEmitStatus emit_render_pipeline_state(Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
                                        const NmRenderPipelineMrtExtPayload *mrt_ext,
                                        const NmRenderPipelineLinkageExtPayload *link_ext,
                                        const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_impl(writer, pl, mrt_ext, link_ext, ext2, true, true);
}

NmEmitStatus emit_render_pipeline_state_immutable(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_impl(writer, pl, mrt_ext, link_ext, ext2, true, false);
}

NmEmitStatus emit_render_pipeline_state_dynamic(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_impl(writer, pl, mrt_ext, link_ext, ext2, false, true);
}

namespace {

NmEmitStatus emit_render_pipeline_state_binning_impl(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    bool emit_immutable,
    bool emit_dynamic) {
    if (pl.vs_va == 0ULL || (pl.vs_va & 0x7FULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (pl.vs_constlen_vec4s > 512u ||
        pl.vs_full_regs > 63u || pl.vs_half_regs > 63u || pl.vs_branchstack > 64u ||
        pl.vpc_stride > 128u || pl.vs_out_count > 32u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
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
    if (ext2) {
        const uint64_t va = ext2->vs_pvtmem_va;
        const uint32_t per_item = ext2->vs_pvtmem_size_per_item;
        const uint32_t total_sp = ext2->vs_pvtmem_total_size;
        if (va != 0ULL || per_item != 0u || total_sp != 0u) {
            if (va == 0ULL || (va & 0x1FULL) != 0ULL || per_item == 0u || total_sp == 0u ||
                (per_item & 0x1FFu) != 0u || (total_sp & 0xFFFu) != 0u ||
                (per_item >> 9u) > 0xFFu || (total_sp >> 12u) > 0x3FFFFu ||
                (total_sp >> 11u) > 0x7FFFFu) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const bool vs_pw = (ext2->ext2_flags & NM_EXT2_FLAG_VS_PVT_PER_WAVE) != 0u;
            const uint32_t min_per_sp = min_pvtmem_per_sp_bytes(per_item, vs_pw);
            if (min_per_sp == 0u || total_sp < min_per_sp) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_BOUNDS_OVERFLOW);
            }
        }
        if (ext2->clip_mask > 0xFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (ext2->vs_driver_param_dwords > 0u && ext2->vs_driver_param_offset_vec4 >= 512u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }

    auto valid_regid = [](uint32_t r) -> bool { return r != 0xFCu && r <= 0xFFu; };
    auto sanitize_out_regid = [](uint32_t r) -> uint32_t {
        return (r <= 0x1FFu && (r & 0xFFu) != 0xFCu) ? (r & 0xFFu) : 0xFCu;
    };
    auto sanitize_loc = [](uint32_t loc) -> uint32_t { return (loc <= 0xFFu) ? loc : 255u; };

    const uint32_t fs_depth_regid =
        (mrt_ext && mrt_ext->fs_depth_regid <= 0xFFu) ? mrt_ext->fs_depth_regid : 0xFCu;
    const uint32_t fs_smask_regid =
        (mrt_ext && mrt_ext->fs_smask_regid <= 0xFFu) ? mrt_ext->fs_smask_regid : 0xFCu;
    const uint32_t stencilref_regid =
        link_ext ? sanitize_out_regid(link_ext->fs_stencilref_regid) : 0xFCu;
    const uint32_t layer_loc = link_ext ? sanitize_loc(link_ext->layer_loc) : 255u;
    const uint32_t viewport_loc = link_ext ? sanitize_loc(link_ext->viewport_loc) : 255u;

    const auto sp_mode = A6XX_SP_MODE_CNTL(
        .constant_demotion_enable = true, .isammode = ISAMMODE_GL, .shared_consts_enable = false);
    const auto sp_upd = SP_UPDATE_CNTL(
        A8XX, .vs_state = true, .hs_state = true, .ds_state = true, .gs_state = true,
        .fs_state = false);

    const auto vs_cntl0 = A6XX_SP_VS_CNTL_0(
        .threadmode = MULTI,
        .halfregfootprint = pl.vs_half_regs,
        .fullregfootprint = pl.vs_full_regs,
        .branchstack = pl.vs_branchstack,
        .mergedregs = true,
        .earlypreamble = (pl.vs_flags & 1u) != 0u,
    );
    const auto vs_cfg = A6XX_SP_VS_CONFIG(
        .bindless_tex = true, .bindless_samp = true, .bindless_uav = true,
        .bindless_ubo = true, .enabled = true);
    const uint32_t aligned_vs_cl = (pl.vs_constlen_vec4s + 3u) & ~3u;
    const uint32_t eff_vs_constlen = (aligned_vs_cl < 8u) ? 8u : aligned_vs_cl;
    const auto vs_ccfg = SP_VS_CONST_CONFIG(A8XX, .constlen = eff_vs_constlen, .enabled = true);
    const auto vs_isz = A6XX_SP_VS_INSTR_SIZE(.sp_vs_instr_size = pl.vs_instrlen ? pl.vs_instrlen : 1u);
    const auto vs_pc = A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(.sp_vs_program_counter_offset = 0u);
    const auto vs_base = pack_A6XX_SP_VS_BASE({.qword = pl.vs_va});
    const auto vs_out_cntl = A6XX_SP_VS_OUTPUT_CNTL(.out = pl.vs_out_count ? pl.vs_out_count : 1u);
    const uint64_t vs_pvt_va = ext2 ? ext2->vs_pvtmem_va : 0ULL;
    const uint32_t vs_pvt_item = ext2 ? ext2->vs_pvtmem_size_per_item : 0u;
    const uint32_t vs_pvt_sp = ext2 ? ext2->vs_pvtmem_total_size : 0u;
    const bool vs_pvt_wave = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_VS_PVT_PER_WAVE) != 0u);
    const auto vs_pvt_param = A6XX_SP_VS_PVT_MEM_PARAM(.memsizeperitem = vs_pvt_item, .hwstacksizeperthread = 0u);
    const auto vs_pvt_base = pack_A6XX_SP_VS_PVT_MEM_BASE({.qword = vs_pvt_va});
    const auto vs_pvt_size = A6XX_SP_VS_PVT_MEM_SIZE(.totalpvtmemsize = vs_pvt_sp, .perwavememlayout = vs_pvt_wave);
    const auto vs_pvt_off = A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = vs_pvt_sp);
    const auto vs_vgs = SP_VS_VGS_CNTL(A8XX, .dword = 0u);
    const auto vs_hyst = SP_VS_HYSTERESIS(A8XX, .dword = 0u);

    const auto hs_cfg = A6XX_SP_HS_CONFIG(.enabled = false);
    const auto ds_cfg = A6XX_SP_DS_CONFIG(.enabled = false);
    const auto gs_cfg = A6XX_SP_GS_CONFIG(.enabled = false);
    const auto ps_cfg = A6XX_SP_PS_CONFIG(.enabled = false);
    const auto hs_ccfg = SP_HS_CONST_CONFIG(A8XX, .dword = 0u);
    const auto ds_ccfg = SP_DS_CONST_CONFIG(A8XX, .dword = 0u);
    const auto gs_ccfg = SP_GS_CONST_CONFIG(A8XX, .dword = 0u);
    const auto ps_ccfg = SP_PS_CONST_CONFIG(A8XX, .constlen = 4u, .enabled = false);

    const uint32_t vpc_stride = pl.vpc_stride ? pl.vpc_stride : 4u;
    const auto vpc_vs = VPC_VS_CNTL(
        A8XX, .stride_in_vpc = vpc_stride, .positionloc = pl.pos_loc,
        .psizeloc = pl.psize_loc, .extrapos = 0u);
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
        A8XX, .clip_mask = clip_mask, .clip_dist_03_loc = clip0_loc, .clip_dist_47_loc = clip1_loc);
    const auto gras_clip = GRAS_CL_VS_CLIP_CULL_DISTANCE(
        A8XX, .clip_mask = clip_mask, .cull_mask = 0u);
    const auto vpc_siv = VPC_VS_SIV_CNTL(
        A8XX, .layerloc = layer_loc, .viewloc = viewport_loc, .shadingrateloc = 255u);
    const auto gras_siv = GRAS_SU_VS_SIV_CNTL(
        A8XX, .writes_layer = (layer_loc != 255u), .writes_view = (viewport_loc != 255u));
    const auto vpc_rast = VPC_RAST_CNTL(A8XX, .mode = poly_mode);
    const auto vpc_ps_rast = VPC_PS_RAST_CNTL(A8XX, .mode = poly_mode);
    const auto gras_rast = GRAS_RAST_CNTL(A8XX, .mode = poly_mode);
    const auto pc_rast = PC_DGEN_RAST_CNTL(A8XX, .mode = poly_mode);
    const auto vpc_rast_stream = VPC_RAST_STREAM_CNTL(A8XX, .discard = rast_discard);
    const auto vpc_stereo = VPC_STEREO_RENDERING_CNTL(A8XX, .disablemultipos = true, .views = 1u);

    const auto pc_vs = PC_VS_CNTL(
        A8XX, .stride_in_vpc = vpc_stride, .psize = has_psize,
        .layer = (layer_loc != 255u), .view = (viewport_loc != 255u), .clip_mask = clip_mask);
    const auto pc_stereo = PC_STEREO_RENDERING_CNTL(A8XX, .disablemultipos = true, .views = 1u);
    const uint32_t vs_sideband_cnt = compute_vs_sideband_cnt(pl);
    const auto pc_vs_in = PC_VS_INPUT_CNTL(A8XX, .instr_cnt = 0u, .sideband_cnt = vs_sideband_cnt);

    const auto vfd0 = A6XX_VFD_CNTL_0(.fetch_cnt = 0u, .decode_cnt = 0u);
    const auto vfd1 = A6XX_VFD_CNTL_1(
        .regid4vtx = pl.vfd_vertex_regid, .regid4inst = pl.vfd_instance_regid,
        .regid4primid = 0xFCu, .regid4viewid = 0xFCu);
    const auto vfd2 = A6XX_VFD_CNTL_2(.regid_hsrelpatchid = 0xFCu, .regid_invocationid = 0xFCu);
    const auto vfd3 = A6XX_VFD_CNTL_3(
        .regid_dsprimid = 0xFCu, .regid_dsrelpatchid = 0xFCu, .regid_tessx = 0xFCu, .regid_tessy = 0xFCu);
    const auto vfd4 = A6XX_VFD_CNTL_4(.regid_dsviewid = 0xFCu);
    const auto vfd5 = A6XX_VFD_CNTL_5(.regid_gsheader = 0xFCu, .regid_gsviewid = 0xFCu);
    const auto vfd6 = A6XX_VFD_CNTL_6(.primid4psen = false);
    const auto vfd_stereo = A6XX_VFD_STEREO_RENDERING_CNTL(.disablemultipos = true, .views = 1u);

    const auto gras_su = GRAS_SU_CNTL(
        A8XX,
        .cull_front = (pl.cull_mode == NM_CULL_FRONT),
        .cull_back = (pl.cull_mode == NM_CULL_BACK),
        .front_cw = (pl.front_facing_cw != 0u),
        .linehalfwidth = 0.5f,
        .line_mode = RECTANGULAR,
    );
    const auto gras_su_stereo = GRAS_SU_STEREO_CNTL(
        A8XX, .rendertargetindexincr = false, .viewportindexincr = false);
    const auto gras_pt_mm = GRAS_SU_POINT_MINMAX(A8XX, .min = 0.0625f, .max = 4092.0f);
    const auto gras_pt_sz = GRAS_SU_POINT_SIZE(A8XX, .gras_su_point_size = 1.0f);
    const bool neg1_to_1 = ext2 && ((ext2->ext2_flags & NM_EXT2_FLAG_DEPTH_CLIP_NEG1_TO_1) != 0u);
    const auto gras_cl = GRAS_CL_CNTL(
        A8XX, .z_clamp_enable = true, .zero_gb_scale_z = !neg1_to_1, .vp_clip_code_ignore = true);
    const bool force_late_z =
        (link_ext && (link_ext->flags & (NM_LINK_FLAG_FORCE_LATE_Z | NM_LINK_FLAG_FS_HAS_KILL)) != 0u) ||
        valid_regid(fs_depth_regid) || valid_regid(fs_smask_regid) || valid_regid(stencilref_regid) ||
        (ext2 && (ext2->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u);
    const auto rb_z_plane = A6XX_RB_DEPTH_PLANE_CNTL(
        .z_mode = force_late_z ? A6XX_LATE_Z : A6XX_EARLY_Z);
    const auto gras_z_plane = GRAS_SU_DEPTH_PLANE_CNTL(
        A8XX, .z_mode = force_late_z ? A6XX_LATE_Z : A6XX_EARLY_Z);

    NmEmitStatus st = NM_EMIT_OK;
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

        const struct fd_reg_pair bin_pkt4[] = {
            vpc_rast,
            vpc_ps_rast,
            gras_rast,
            pc_rast,
            vpc_rast_stream,
            vpc_stereo,
            pc_stereo,
            vfd_stereo,
            gras_su,
            gras_su_stereo,
            gras_cl,
            gras_pt_mm,
            gras_pt_sz,
            rb_z_plane,
            gras_z_plane,
        };
        for (const auto &r : bin_pkt4) {
            st = writer.emit_reg32(r);
            if (st != NM_EMIT_OK) return st;
        }
        if (!emit_immutable) {
            st = writer.emit_reg32(vfd0);
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_reg32(pc_vs_in);
            if (st != NM_EMIT_OK) return st;
        }
    }

    if (!emit_immutable) {
        return NM_EMIT_OK;
    }

    const std::pair<uint32_t, uint32_t> xs_vs_crb[] = {
        {vs_cntl0.reg, static_cast<uint32_t>(vs_cntl0.value)},
        {vs_isz.reg, static_cast<uint32_t>(vs_isz.value)},
        {vs_pc.reg, static_cast<uint32_t>(vs_pc.value)},
        {vs_base.reg, static_cast<uint32_t>(vs_base.value & 0xFFFFFFFFu)},
        {vs_base.reg + 1u, static_cast<uint32_t>((vs_base.value >> 32u) & 0xFFFFFFFFu)},
        {vs_pvt_param.reg, static_cast<uint32_t>(vs_pvt_param.value)},
        {vs_pvt_base.reg, static_cast<uint32_t>(vs_pvt_base.value & 0xFFFFFFFFu)},
        {vs_pvt_base.reg + 1u, static_cast<uint32_t>((vs_pvt_base.value >> 32u) & 0xFFFFFFFFu)},
        {vs_pvt_size.reg, static_cast<uint32_t>(vs_pvt_size.value)},
        {vs_pvt_off.reg, static_cast<uint32_t>(vs_pvt_off.value)},
        {vs_vgs.reg, static_cast<uint32_t>(vs_vgs.value)},
        {vs_hyst.reg, static_cast<uint32_t>(vs_hyst.value)},
    };
    st = writer.emit_context_reg_bunch(xs_vs_crb, sizeof(xs_vs_crb) / sizeof(xs_vs_crb[0]));
    if (st != NM_EMIT_OK) return st;

    std::pair<uint32_t, uint32_t> vpc_crb[36];
    size_t vpc_crb_n = 0u;
    vpc_crb[vpc_crb_n++] = {vs_out_cntl.reg, static_cast<uint32_t>(vs_out_cntl.value)};
    vpc_crb[vpc_crb_n++] = {vpc_vs.reg, static_cast<uint32_t>(vpc_vs.value)};
    vpc_crb[vpc_crb_n++] = {vpc_clip.reg, static_cast<uint32_t>(vpc_clip.value)};
    vpc_crb[vpc_crb_n++] = {gras_clip.reg, static_cast<uint32_t>(gras_clip.value)};
    vpc_crb[vpc_crb_n++] = {vpc_siv.reg, static_cast<uint32_t>(vpc_siv.value)};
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
        for (uint32_t i = 0u; i < sp_out_cnt; ++i) {
            const auto out_r = A6XX_SP_VS_OUTPUT_REG(i, .dword = link_ext->vs_out_reg[i]);
            vpc_crb[vpc_crb_n++] = {out_r.reg, static_cast<uint32_t>(out_r.value)};
        }
        for (uint32_t i = 0u; i < sp_vpc_cnt; ++i) {
            const auto dst_r = A6XX_SP_VS_VPC_DEST_REG(i, .dword = link_ext->vs_vpc_dst[i]);
            vpc_crb[vpc_crb_n++] = {dst_r.reg, static_cast<uint32_t>(dst_r.value)};
        }
    } else {
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (pl.vs_out_reg[i] != 0u || i == 0u) {
                const auto out_r = A6XX_SP_VS_OUTPUT_REG(i, .dword = pl.vs_out_reg[i]);
                vpc_crb[vpc_crb_n++] = {out_r.reg, static_cast<uint32_t>(out_r.value)};
            }
            if (pl.vs_vpc_dst[i] != 0u || i == 0u) {
                const auto dst_r = A6XX_SP_VS_VPC_DEST_REG(i, .dword = pl.vs_vpc_dst[i]);
                vpc_crb[vpc_crb_n++] = {dst_r.reg, static_cast<uint32_t>(dst_r.value)};
            }
        }
    }
    st = writer.emit_context_reg_bunch(vpc_crb, vpc_crb_n);
    if (st != NM_EMIT_OK) return st;

    const auto prog0 = SP_REG_PROG_ID_0(
        A8XX, .faceregid = 0xFCu, .sampleid = 0xFCu, .samplemask = 0xFCu, .centerrhw = 0xFCu);
    const auto prog1 = SP_REG_PROG_ID_1(
        A8XX, .ij_persp_pixel = 0xFCu, .ij_linear_pixel = 0xFCu,
        .ij_persp_centroid = 0xFCu, .ij_linear_centroid = 0xFCu);
    const auto prog2 = SP_REG_PROG_ID_2(
        A8XX, .ij_persp_sample = 0xFCu, .ij_linear_sample = 0xFCu,
        .xycoordregid = 0xFCu, .zwcoordregid = 0xFCu);
    const auto prog3 = SP_REG_PROG_ID_3(
        A8XX, .linelengthregid = 0xFCu, .foveationqualityregid = 0xFCu);
    const uint32_t prog_ids[4] = {
        static_cast<uint32_t>(prog0.value),
        static_cast<uint32_t>(prog1.value),
        static_cast<uint32_t>(prog2.value),
        static_cast<uint32_t>(prog3.value),
    };
    st = writer.emit_pkt4(prog0.reg, prog_ids, 4u);
    if (st != NM_EMIT_OK) return st;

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
        st = writer.emit_pkt4(vfd0.reg, vfd_cntls, 7u);
        if (st != NM_EMIT_OK) return st;
        return writer.emit_reg32(pc_vs_in);
    }
    return writer.emit_pkt4(vfd1.reg, vfd_cntls + 1u, 6u);
}

} // namespace

NmEmitStatus emit_render_pipeline_state_binning_vs_only(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_binning_impl(writer, pl, mrt_ext, link_ext, ext2, true, true);
}

NmEmitStatus emit_render_pipeline_state_binning_immutable(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_binning_impl(writer, pl, mrt_ext, link_ext, ext2, true, false);
}

NmEmitStatus emit_render_pipeline_state_binning_dynamic(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2) {
    return emit_render_pipeline_state_binning_impl(writer, pl, mrt_ext, link_ext, ext2, false, true);
}

NmEmitStatus emit_viewports_scissors_state(Gen8IbWriter &writer,
                                           const NmViewportScissorPayload *pls,
                                           uint32_t count,
                                           uint32_t max_rt_w,
                                           uint32_t max_rt_h) {
    if (!pls || count == 0u || count > 16u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    uint32_t gbh = 511u;
    uint32_t gbv = 511u;
    bool contiguous_from_zero = true;

    for (uint32_t i = 0u; i < count; ++i) {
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
            if (pl.scissor_x > 0x3FFFu || pl.scissor_y > 0x3FFFu ||
                sx1_64 > 0x3FFFu || sy1_64 > 0x3FFFu) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (max_rt_w > 0u && max_rt_h > 0u) {
                if (static_cast<uint64_t>(pl.scissor_x) + pl.scissor_w > max_rt_w ||
                    static_cast<uint64_t>(pl.scissor_y) + pl.scissor_h > max_rt_h) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
            }
        }
        if (pl.viewport_index != i) contiguous_from_zero = false;
        if (pl.width != 0.0f && pl.height != 0.0f) {
            const float xscale = pl.width * 0.5f;
            const float xoffset = pl.origin_x + xscale;
            const float yscale = -pl.height * 0.5f;
            const float yoffset = pl.origin_y + pl.height * 0.5f;
            if (!std::isfinite(xoffset) || !std::isfinite(yoffset) ||
                !std::isfinite(xscale) || !std::isfinite(yscale)) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const uint32_t safe_h = calc_guardband_a830(xoffset, xscale);
            const uint32_t safe_v = calc_guardband_a830(yoffset, yscale);
            const uint32_t cur_h =
                (pl.guardband_horz && pl.guardband_horz <= 511u) ? std::min(pl.guardband_horz, safe_h) : safe_h;
            const uint32_t cur_v =
                (pl.guardband_vert && pl.guardband_vert <= 511u) ? std::min(pl.guardband_vert, safe_v) : safe_v;
            gbh = std::min(gbh, cur_h);
            gbv = std::min(gbv, cur_v);
        }
    }

    // Mesa 6faf5977 tu_pipeline.cc:2595: on A8XX, viewport CRB has 12*count + 1 pairs
    // (6 GRAS_CL_VIEWPORT + 2 GRAS_SC_VIEWPORT_SCISSOR + 2 GRAS_CL_VIEWPORT_ZCLAMP +
    //  2 per-viewport RB_VIEWPORT_ZCLAMP_{MIN,MAX}_REG + 1 GRAS_CL_GUARDBAND_CLIP_ADJ).
    std::pair<uint32_t, uint32_t> bunch[196];
    size_t bunch_n = 0u;

    for (uint32_t i = 0u; i < count; ++i) {
        const auto &pl = pls[i];
        const uint32_t idx = pl.viewport_index;
        const float xscale = pl.width * 0.5f;
        const float xoffset = pl.origin_x + xscale;
        const float yscale = -pl.height * 0.5f;
        const float yoffset = pl.origin_y + pl.height * 0.5f;
        const bool neg1_to_1 = ((pl.flags & NM_VIEWPORT_FLAG_DEPTH_CLIP_NEG1_TO_1) != 0u);
        const float zscale = neg1_to_1 ? (0.5f * (pl.zfar - pl.znear)) : (pl.zfar - pl.znear);
        const float zoffset = neg1_to_1 ? (0.5f * (pl.znear + pl.zfar)) : pl.znear;

        const auto vxoff = GRAS_CL_VIEWPORT_XOFFSET(A8XX, idx, .gras_cl_viewport_xoffset = xoffset);
        const auto vxsc = GRAS_CL_VIEWPORT_XSCALE(A8XX, idx, .gras_cl_viewport_xscale = xscale);
        const auto vyoff = GRAS_CL_VIEWPORT_YOFFSET(A8XX, idx, .gras_cl_viewport_yoffset = yoffset);
        const auto vysc = GRAS_CL_VIEWPORT_YSCALE(A8XX, idx, .gras_cl_viewport_yscale = yscale);
        const auto vzoff = GRAS_CL_VIEWPORT_ZOFFSET(A8XX, idx, .gras_cl_viewport_zoffset = zoffset);
        const auto vzsc = GRAS_CL_VIEWPORT_ZSCALE(A8XX, idx, .gras_cl_viewport_zscale = zscale);
        bunch[bunch_n++] = {vxoff.reg, static_cast<uint32_t>(vxoff.value)};
        bunch[bunch_n++] = {vxsc.reg, static_cast<uint32_t>(vxsc.value)};
        bunch[bunch_n++] = {vyoff.reg, static_cast<uint32_t>(vyoff.value)};
        bunch[bunch_n++] = {vysc.reg, static_cast<uint32_t>(vysc.value)};
        bunch[bunch_n++] = {vzoff.reg, static_cast<uint32_t>(vzoff.value)};
        bunch[bunch_n++] = {vzsc.reg, static_cast<uint32_t>(vzsc.value)};
    }

    for (uint32_t i = 0u; i < count; ++i) {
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
                min_x = std::clamp(min_x, 0, 16383);
                min_y = std::clamp(min_y, 0, 16383);
                max_x = std::clamp(max_x, 1, 16384);
                max_y = std::clamp(max_y, 1, 16384);
                if (min_x >= max_x) min_x = max_x - 1;
                if (min_y >= max_y) min_y = max_y - 1;
                tl_x = static_cast<uint32_t>(min_x);
                tl_y = static_cast<uint32_t>(min_y);
                br_x = static_cast<uint32_t>(max_x - 1);
                br_y = static_cast<uint32_t>(max_y - 1);
            }
        }
        const auto vp_tl = GRAS_SC_VIEWPORT_SCISSOR_TL(A8XX, idx, .x = tl_x, .y = tl_y);
        const auto vp_br = GRAS_SC_VIEWPORT_SCISSOR_BR(A8XX, idx, .x = br_x, .y = br_y);
        bunch[bunch_n++] = {vp_tl.reg, static_cast<uint32_t>(vp_tl.value)};
        bunch[bunch_n++] = {vp_br.reg, static_cast<uint32_t>(vp_br.value)};
    }

    for (uint32_t i = 0u; i < count; ++i) {
        const auto &pl = pls[i];
        const uint32_t idx = pl.viewport_index;
        const float zmin = std::min(pl.znear, pl.zfar);
        const float zmax = std::max(pl.znear, pl.zfar);
        const auto vzmin = GRAS_CL_VIEWPORT_ZCLAMP_MIN(A8XX, idx, .gras_cl_viewport_zclamp_min = zmin);
        const auto vzmax = GRAS_CL_VIEWPORT_ZCLAMP_MAX(A8XX, idx, .gras_cl_viewport_zclamp_max = zmax);
        const auto rbzmin = RB_VIEWPORT_ZCLAMP_MIN_REG(A8XX, idx, .rb_viewport_zclamp_min_reg = zmin);
        const auto rbzmax = RB_VIEWPORT_ZCLAMP_MAX_REG(A8XX, idx, .rb_viewport_zclamp_max_reg = zmax);
        bunch[bunch_n++] = {vzmin.reg, static_cast<uint32_t>(vzmin.value)};
        bunch[bunch_n++] = {vzmax.reg, static_cast<uint32_t>(vzmax.value)};
        bunch[bunch_n++] = {rbzmin.reg, static_cast<uint32_t>(rbzmin.value)};
        bunch[bunch_n++] = {rbzmax.reg, static_cast<uint32_t>(rbzmax.value)};
    }

    const auto gb = GRAS_CL_GUARDBAND_CLIP_ADJ(A8XX, .horz = gbh, .vert = gbv);
    bunch[bunch_n++] = {gb.reg, static_cast<uint32_t>(gb.value)};

    NmEmitStatus st = writer.emit_context_reg_bunch(bunch, bunch_n);
    if (st != NM_EMIT_OK) return st;

    auto encode_screen_scissor = [](const NmViewportScissorPayload &pl, uint32_t idx,
                                    uint32_t &out_reg, uint32_t &out_tl, uint32_t &out_br) {
        const bool empty = (pl.scissor_w == 0u || pl.scissor_h == 0u);
        const uint32_t sx0 = empty ? 1u : pl.scissor_x;
        const uint32_t sy0 = empty ? 1u : pl.scissor_y;
        const uint32_t sx1 = empty ? 0u : (pl.scissor_x + pl.scissor_w - 1u);
        const uint32_t sy1 = empty ? 0u : (pl.scissor_y + pl.scissor_h - 1u);
        const auto sc_tl = GRAS_SC_SCREEN_SCISSOR_TL(A8XX, idx, .x = sx0, .y = sy0);
        const auto sc_br = GRAS_SC_SCREEN_SCISSOR_BR(A8XX, idx, .x = sx1, .y = sy1);
        out_reg = sc_tl.reg;
        out_tl = static_cast<uint32_t>(sc_tl.value);
        out_br = static_cast<uint32_t>(sc_br.value);
    };
    if (contiguous_from_zero) {
        uint32_t sc_words[32]{};
        for (uint32_t i = 0u; i < count; ++i) {
            uint32_t reg = 0u;
            encode_screen_scissor(pls[i], i, reg, sc_words[i * 2u], sc_words[i * 2u + 1u]);
        }
        const auto sc0 = GRAS_SC_SCREEN_SCISSOR_TL(A8XX, 0, .x = 0u, .y = 0u);
        return writer.emit_pkt4(sc0.reg, sc_words, count * 2u);
    }
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t reg = 0u;
        uint32_t pair[2] = {};
        encode_screen_scissor(pls[i], pls[i].viewport_index, reg, pair[0], pair[1]);
        st = writer.emit_pkt4(reg, pair, 2u);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_vertex_input_state(Gen8IbWriter &writer, const NmVertexInputPayload &pl,
                                     uint32_t vs_sideband_cnt) {
    if (pl.binding_count > 16u || pl.attr_count > 16u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0u; i < pl.binding_count; ++i) {
        const auto &b = pl.bindings[i];
        if (b.va == 0ULL || b.size_bytes == 0ULL || b.size_bytes > UINT32_MAX) {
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
    for (uint32_t i = 0u; i < pl.attr_count; ++i) {
        const auto &a = pl.attrs[i];
        const uint32_t dst_reg = a.dst_regid & 0xFFu;
        const uint32_t shader_wrmask = (a.dst_regid >> 8u) & 0xFu;
        const bool convert_to_float = (a.dst_regid & NM_VTX_DST_REGID_FLOAT_CONVERT) != 0u;
        if (a.buffer_index >= pl.binding_count || a.offset > 0xFFFu || (a.dst_regid & ~0x1FFFu) != 0u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        bool is_float = true;
        uint32_t writemask = 0xFu;
        enum a3xx_color_swap vswap = WZYX;
        const auto hw_vfmt = map_vertex_format(a.vertex_format, is_float, writemask, vswap);
        if (hw_vfmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        if (convert_to_float) {
            is_float = true;
        }
        const bool instanced = pl.bindings[a.buffer_index].step_function != 0u;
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

    NmEmitStatus st = writer.emit_reg32(
        A6XX_VFD_CNTL_0(.fetch_cnt = pl.attr_count, .decode_cnt = pl.attr_count));
    if (st != NM_EMIT_OK) return st;

    // Mandatory A8XX PC_VS_INPUT_CNTL (Mesa 6faf5977 tu_shader.cc:2583):
    // pairs VFD attribute decode count with VS sideband system-value count.
    st = writer.emit_reg32(PC_VS_INPUT_CNTL(
        A8XX, .instr_cnt = pl.attr_count, .sideband_cnt = vs_sideband_cnt & 0x7u));
    if (st != NM_EMIT_OK) return st;

    if (pl.binding_count > 0u) {
        uint32_t vb_all[16 * 4];
        for (uint32_t i = 0u; i < pl.binding_count; ++i) {
            const auto &b = pl.bindings[i];
            const auto vbase = pack_A6XX_VFD_VERTEX_BUFFER_BASE(i, {.qword = b.va});
            const auto vsize = A6XX_VFD_VERTEX_BUFFER_SIZE(i, .dword = static_cast<uint32_t>(b.size_bytes));
            const auto vstride = A6XX_VFD_VERTEX_BUFFER_STRIDE(i, .dword = b.stride);
            vb_all[i * 4u + 0u] = static_cast<uint32_t>(vbase.value & 0xFFFFFFFFu);
            vb_all[i * 4u + 1u] = static_cast<uint32_t>((vbase.value >> 32u) & 0xFFFFFFFFu);
            vb_all[i * 4u + 2u] = static_cast<uint32_t>(vsize.value);
            vb_all[i * 4u + 3u] = static_cast<uint32_t>(vstride.value);
        }
        st = writer.emit_pkt4(REG_A6XX_VFD_VERTEX_BUFFER_BASE(0), vb_all, pl.binding_count * 4u);
        if (st != NM_EMIT_OK) return st;
    }

    if (pl.attr_count > 0u) {
        uint32_t fi_all[16 * 2];
        uint32_t dest_vals[16];
        for (uint32_t i = 0u; i < pl.attr_count; ++i) {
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

NmEmitStatus emit_vertex_input_buffers_only(Gen8IbWriter &writer, const NmVertexInputPayload &pl) {
    if (pl.binding_count > 16u || pl.attr_count > 16u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0u; i < pl.binding_count; ++i) {
        const auto &b = pl.bindings[i];
        if (b.va == 0ULL || b.size_bytes == 0ULL || b.size_bytes > UINT32_MAX) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }
    if (pl.binding_count > 0u) {
        uint32_t vb_all[16 * 4];
        for (uint32_t i = 0u; i < pl.binding_count; ++i) {
            const auto &b = pl.bindings[i];
            const auto vbase = pack_A6XX_VFD_VERTEX_BUFFER_BASE(i, {.qword = b.va});
            const auto vsize = A6XX_VFD_VERTEX_BUFFER_SIZE(i, .dword = static_cast<uint32_t>(b.size_bytes));
            const auto vstride = A6XX_VFD_VERTEX_BUFFER_STRIDE(i, .dword = b.stride);
            vb_all[i * 4u + 0u] = static_cast<uint32_t>(vbase.value & 0xFFFFFFFFu);
            vb_all[i * 4u + 1u] = static_cast<uint32_t>((vbase.value >> 32u) & 0xFFFFFFFFu);
            vb_all[i * 4u + 2u] = static_cast<uint32_t>(vsize.value);
            vb_all[i * 4u + 3u] = static_cast<uint32_t>(vstride.value);
        }
        return writer.emit_pkt4(REG_A6XX_VFD_VERTEX_BUFFER_BASE(0), vb_all, pl.binding_count * 4u);
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_depth_stencil_state(Gen8IbWriter &writer, const NmDepthStencilPayload &pl) {
    const bool ztest = pl.depth_test_enable != 0u;
    const bool zwrite = pl.depth_write_enable != 0u;
    const bool sten = pl.stencil_enable != 0u;

    // Mesa 6faf5977 tu_pipeline.cc:3800: A8XX sets o_depth_01_clamp_en = true on RB_DEPTH_CNTL.
    const auto rb_dc = A6XX_RB_DEPTH_CNTL(
        .z_test_enable = ztest,
        .z_write_enable = zwrite,
        .zfunc = map_compare_func(pl.depth_compare_func),
        .z_clamp_enable = true,
        .z_read_enable = ztest,
        .o_depth_01_clamp_en = true,
    );
    const auto gras_dc = GRAS_SU_DEPTH_CNTL(A8XX, .z_test_enable = ztest);

    const bool front_valid = (pl.stencil_front_word & (1u << 16u)) != 0u;
    const bool back_valid = (pl.stencil_back_word & (1u << 16u)) != 0u;
    const enum adreno_compare_func f_func =
        front_valid ? map_compare_func(pl.stencil_front_word & 0x7u) : FUNC_ALWAYS;
    const enum adreno_stencil_op f_fail =
        front_valid ? map_stencil_op((pl.stencil_front_word >> 4u) & 0x7u) : STENCIL_KEEP;
    const enum adreno_stencil_op f_zpass =
        front_valid ? map_stencil_op((pl.stencil_front_word >> 8u) & 0x7u) : STENCIL_KEEP;
    const enum adreno_stencil_op f_zfail =
        front_valid ? map_stencil_op((pl.stencil_front_word >> 12u) & 0x7u) : STENCIL_KEEP;
    const enum adreno_compare_func b_func =
        back_valid ? map_compare_func(pl.stencil_back_word & 0x7u) : FUNC_ALWAYS;
    const enum adreno_stencil_op b_fail =
        back_valid ? map_stencil_op((pl.stencil_back_word >> 4u) & 0x7u) : STENCIL_KEEP;
    const enum adreno_stencil_op b_zpass =
        back_valid ? map_stencil_op((pl.stencil_back_word >> 8u) & 0x7u) : STENCIL_KEEP;
    const enum adreno_stencil_op b_zfail =
        back_valid ? map_stencil_op((pl.stencil_back_word >> 12u) & 0x7u) : STENCIL_KEEP;

    const auto rb_sc = A6XX_RB_STENCIL_CNTL(
        .stencil_enable = sten,
        .stencil_enable_bf = sten,
        .stencil_read = sten,
        .func = f_func, .fail = f_fail, .zpass = f_zpass, .zfail = f_zfail,
        .func_bf = b_func, .fail_bf = b_fail, .zpass_bf = b_zpass, .zfail_bf = b_zfail,
    );
    const auto gras_sc = GRAS_SU_STENCIL_CNTL(A8XX, .stencil_enable = sten);
    const auto rb_smask = A6XX_RB_STENCIL_MASK(
        .mask = pl.stencil_read_write_mask & 0xFFu,
        .bfmask = (pl.stencil_read_write_mask >> 8u) & 0xFFu,
    );
    const auto rb_swmask = A6XX_RB_STENCIL_WRITE_MASK(
        .wrmask = (pl.stencil_read_write_mask >> 16u) & 0xFFu,
        .bfwrmask = (pl.stencil_read_write_mask >> 24u) & 0xFFu,
    );
    const auto rb_sref = A6XX_RB_STENCIL_REF_CNTL(
        .ref = pl.stencil_ref & 0xFFu,
        .bfref = (pl.stencil_ref >> 8u) & 0xFFu,
    );

    const struct fd_reg_pair ds_pkt4[] = {rb_dc, gras_dc, rb_sc, gras_sc};
    for (const auto &r : ds_pkt4) {
        NmEmitStatus st = writer.emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }
    const uint32_t sref_masks[3] = {
        static_cast<uint32_t>(rb_sref.value),
        static_cast<uint32_t>(rb_smask.value),
        static_cast<uint32_t>(rb_swmask.value),
    };
    return writer.emit_pkt4(rb_sref.reg, sref_masks, 3u);
}

NmEmitStatus emit_depth_bias_state(Gen8IbWriter &writer, float depth_bias, float slope_scale,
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

    const auto po_scale = GRAS_SU_POLY_OFFSET_SCALE(A8XX, .gras_su_poly_offset_scale = slope_scale);
    const auto po_offset = GRAS_SU_POLY_OFFSET_OFFSET(A8XX, .gras_su_poly_offset_offset = depth_bias);
    const auto po_clamp = GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(A8XX, .gras_su_poly_offset_offset_clamp = clamp);
    const auto gras_su = GRAS_SU_CNTL(
        A8XX,
        .cull_front = (eff_cull == NM_CULL_FRONT),
        .cull_back = (eff_cull == NM_CULL_BACK),
        .front_cw = eff_front_cw,
        .linehalfwidth = 0.5f,
        .poly_offset = poly_en,
        .line_mode = RECTANGULAR,
    );
    const auto gras_su_stereo = GRAS_SU_STEREO_CNTL(
        A8XX, .rendertargetindexincr = false, .viewportindexincr = false);

    const struct fd_reg_pair db_pkt4[] = {po_scale, po_offset, po_clamp, gras_su, gras_su_stereo};
    for (const auto &r : db_pkt4) {
        NmEmitStatus st = writer.emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }
    if ((flags & NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE) != 0u) {
        const bool clamp_mode = (depth_clip_clamp != 0u);
        const bool neg1_to_1 = ((flags & NM_DEPTH_BIAS_FLAG_DEPTH_CLIP_NEG1_TO_1) != 0u);
        const bool vp_xform_dis = ((flags & NM_DEPTH_BIAS_FLAG_VP_XFORM_DISABLE) != 0u);
        const auto gras_cl = GRAS_CL_CNTL(
            A8XX,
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

NmEmitStatus emit_blend_color_state(Gen8IbWriter &writer, float r, float g, float b, float a) {
    const auto r_reg = A6XX_RB_BLEND_CONSTANT_RED_FP32(.rb_blend_constant_red_fp32 = r);
    const uint32_t rgba[4] = {
        std::bit_cast<uint32_t>(r),
        std::bit_cast<uint32_t>(g),
        std::bit_cast<uint32_t>(b),
        std::bit_cast<uint32_t>(a),
    };
    return writer.emit_pkt4(r_reg.reg, rgba, 4u);
}

NmEmitStatus emit_metal_default_dynamic_state(Gen8IbWriter &writer, uint32_t render_w,
                                              uint32_t render_h, uint32_t reset_mask) {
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
        st = emit_viewports_scissors_state(writer, &def_vp, 1u);
        if (st != NM_EMIT_OK) return st;
    }
    if ((reset_mask & NM_DYN_RESET_FS_PREFETCH) != 0u) {
        NmFsPrefetchPayload def_pf{};
        st = emit_fs_prefetch_state(writer, def_pf);
        if (st != NM_EMIT_OK) return st;
    }
    if ((reset_mask & NM_DYN_RESET_PRIM_RESTART) != 0u) {
        st = writer.emit_reg32(PC_CNTL(A8XX, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(A8XX, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
    }
    if (reset_mask == NM_DYN_RESET_ALL) {
        st = writer.emit_reg32(GRAS_LRZ_CNTL(A8XX, .enable = false));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_LRZ_CNTL2(A8XX, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(A6XX_RB_LRZ_CNTL(.enable = false));
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_graphics_constants(Gen8IbWriter &writer, uint32_t stage, uint32_t dst_off_vec4s,
                                     const uint8_t *data, uint32_t byte_len) {
    if (byte_len == 0u || !data) return NM_EMIT_OK;
    enum a6xx_state_block blk = SB6_VS_SHADER;
    enum adreno_pm4_type3_packets pkt_op = CP_LOAD_STATE6_GEOM;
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
        uint32_t stack_pkt[256]{};
        stack_pkt[0] = static_cast<uint32_t>(ls0.value);
        std::memcpy(stack_pkt + 3u, data, byte_len);
        return writer.emit_pkt7(pkt_op, stack_pkt, pkt_words);
    }
    std::vector<uint32_t> pkt(pkt_words, 0u);
    pkt[0] = static_cast<uint32_t>(ls0.value);
    std::memcpy(pkt.data() + 3u, data, byte_len);
    return writer.emit_pkt7(pkt_op, pkt.data(), pkt_words);
}

NmEmitStatus emit_graphics_constants_indirect(Gen8IbWriter &writer, uint32_t stage,
                                              uint32_t dst_off_vec4s, uint64_t src_va,
                                              uint32_t num_vec4s) {
    if (num_vec4s == 0u) return NM_EMIT_OK;
    if (src_va == 0ULL || (src_va & 0x3FULL) != 0ULL ||
        (dst_off_vec4s & 3u) != 0u || (num_vec4s & 3u) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    enum a6xx_state_block blk = SB6_VS_SHADER;
    enum adreno_pm4_type3_packets pkt_op = CP_LOAD_STATE6_GEOM;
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

NmEmitStatus emit_graphics_bindless(Gen8IbWriter &writer, uint32_t slot, uint64_t bindless_va,
                                    bool emit_invalidate) {
    if (slot >= 8u || bindless_va == 0ULL || (bindless_va & 0x3FULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    const auto bl = __SP_GFX_BINDLESS_BASE_DESCRIPTOR<A8XX>(
        slot, {.desc_size = BINDLESS_DESCRIPTOR_64B, .qword = bindless_va});
    NmEmitStatus st = writer.emit_reg64(bl, 0ULL);
    if (st != NM_EMIT_OK) return st;
    if (!emit_invalidate) return NM_EMIT_OK;
    return emit_graphics_bindless_invalidate(writer);
}

NmEmitStatus emit_graphics_bindless_invalidate(Gen8IbWriter &writer) {
    // Mesa 6faf5977 tu_cmd_buffer.cc:423: A8XX replaces SP_UPDATE_CNTL.gfx_bindless with
    // standalone SP_GFX_BINDLESS_INVALIDATE (0xab08).
    return writer.emit_reg32(A6XX_SP_GFX_BINDLESS_INVALIDATE(.dword = 1u));
}

NmEmitStatus emit_shader_ubo_state(Gen8IbWriter &writer, uint32_t stage, uint32_t ubo_idx,
                                   uint64_t va, uint64_t size_bytes) {
    if (ubo_idx >= 16u) return NM_EMIT_ERR_INVALID_ARGUMENT;
    if (va != 0ULL && size_bytes != 0ULL && (va & 0xFULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    enum a6xx_state_block blk = SB6_VS_SHADER;
    enum adreno_pm4_type3_packets pkt_op = CP_LOAD_STATE6_GEOM;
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
    uint32_t ubo0 = 0u, ubo1 = 0u;
    if (va != 0ULL && size_bytes != 0ULL) {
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
        .num_unit = 1u,
    );
    const uint32_t pkt[5] = {
        static_cast<uint32_t>(ls0.value), 0u, 0u, ubo0, ubo1,
    };
    return writer.emit_pkt7(pkt_op, pkt, 5u);
}

NmEmitStatus emit_fs_prefetch_state(Gen8IbWriter &writer, const NmFsPrefetchPayload &pl) {
    if (pl.count > 4u) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const auto cntl = A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL(
        .count = pl.count,
        .ij_write_disable = (pl.ij_write_disable != 0u),
        .endofquad = (pl.end_of_quad != 0u),
        .constslotid = 0x1FFu,
        .constslotid4coord = 0x1FFu,
    );
    uint32_t load_words[5] = {static_cast<uint32_t>(cntl.value), 0u, 0u, 0u, 0u};
    for (uint32_t i = 0u; i < pl.count; ++i) {
        const auto &c = pl.cmds[i];
        if (c.src > 0x7Fu || c.samp_id > 7u || c.tex_id > 7u || c.dst > 0x3Fu ||
            c.wrmask > 0xFu || c.cmd > 7u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const auto cmd_reg = SP_PS_INITIAL_TEX_LOAD_CMD(
            A8XX, static_cast<int>(i),
            .src = c.src, .samp_id = c.samp_id, .tex_id = c.tex_id,
            .dst = c.dst, .wrmask = c.wrmask,
            .half = (c.half_precision != 0u), .bindless = (c.bindless != 0u),
            .cmd = static_cast<enum a6xx_tex_prefetch_cmd>(c.cmd),
        );
        load_words[1u + i] = static_cast<uint32_t>(cmd_reg.value);
    }
    NmEmitStatus st = writer.emit_pkt4(cntl.reg, load_words, 1u + pl.count);
    if (st != NM_EMIT_OK) return st;

    if (pl.count > 0u) {
        uint32_t idx_words[4] = {0u, 0u, 0u, 0u};
        for (uint32_t i = 0u; i < pl.count; ++i) {
            const auto &c = pl.cmds[i];
            const auto idx_reg = A6XX_SP_PS_INITIAL_TEX_INDEX_CMD(
                i, .samp_id = c.samp_bindless_id, .tex_id = c.tex_bindless_id);
            idx_words[i] = static_cast<uint32_t>(idx_reg.value);
        }
        st = writer.emit_pkt4(REG_A6XX_SP_PS_INITIAL_TEX_INDEX_CMD(0), idx_words, pl.count);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_draw_primitives(Gen8IbWriter &writer, uint32_t prim_type, uint32_t vertex_start,
                                  uint32_t vertex_count, uint32_t instance_count,
                                  uint32_t base_instance, uint32_t vs_dp_offset_vec4,
                                  uint32_t vs_dp_dwords, bool emit_prim_restart,
                                  bool emit_vfd_idx_off, bool emit_vfd_inst_off,
                                  bool emit_vs_dp) {
    if (vertex_count == 0u || instance_count == 0u) return NM_EMIT_ERR_INVALID_ARGUMENT;
    bool valid = false;
    const auto pt = map_prim_type(prim_type, valid);
    if (!valid) return NM_EMIT_ERR_INVALID_ARGUMENT;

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
    if (emit_prim_restart) {
        st = writer.emit_reg32(PC_CNTL(A8XX, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(A8XX, .primitive_restart = false));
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
    return writer.emit_pkt7(CP_DRAW_INDX_OFFSET, pkt, 3u);
}

NmEmitStatus emit_draw_indexed_primitives(Gen8IbWriter &writer, uint32_t prim_type,
                                          uint64_t idx_va, uint32_t index_type,
                                          uint32_t index_count, uint32_t instance_count,
                                          int32_t vertex_offset, uint32_t base_instance,
                                          uint64_t idx_bytes,
                                          uint32_t vs_dp_offset_vec4, uint32_t vs_dp_dwords,
                                          bool prim_restart_enable,
                                          bool has_custom_restart_index,
                                          uint32_t custom_restart_index,
                                          bool emit_prim_restart,
                                          bool emit_vfd_idx_off,
                                          bool emit_vfd_inst_off,
                                          bool emit_vs_dp) {
    if (index_count == 0u || instance_count == 0u || idx_va == 0ULL || idx_bytes == 0ULL ||
        idx_bytes > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const bool is_u32 = (index_type == NM_INDEX_TYPE_UINT32);
    if (index_type != NM_INDEX_TYPE_UINT16 && !is_u32) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t elem_bytes = is_u32 ? 4u : 2u;
    const uint64_t max_indices = idx_bytes / elem_bytes;
    if (max_indices == 0ULL || max_indices > UINT32_MAX) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((is_u32 && (idx_va & 3ULL) != 0ULL) || (!is_u32 && (idx_va & 1ULL) != 0ULL)) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    bool valid = false;
    const auto pt = map_prim_type(prim_type, valid);
    if (!valid) return NM_EMIT_ERR_INVALID_ARGUMENT;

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
    if (emit_prim_restart) {
        if (prim_restart_enable) {
            const uint32_t restart_idx = has_custom_restart_index
                ? (is_u32 ? custom_restart_index : (custom_restart_index & 0xFFFFu))
                : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu);
            st = writer.emit_reg32(PC_RESTART_INDEX(A8XX, .pc_restart_index = restart_idx));
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_reg32(PC_CNTL(A8XX, .primitive_restart = prim_restart_enable));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(A8XX, .primitive_restart = prim_restart_enable));
        if (st != NM_EMIT_OK) return st;
    }

    const auto d0 = CP_DRAW_INDX_OFFSET_0(
        .prim_type = pt,
        .source_select = DI_SRC_SEL_DMA,
        .vis_cull = USE_VISIBILITY,
        .index_size = is_u32 ? INDEX4_SIZE_32_BIT : INDEX4_SIZE_16_BIT,
    );
    const uint32_t pkt[7] = {
        static_cast<uint32_t>(d0.value),
        instance_count,
        index_count,
        0u,
        static_cast<uint32_t>(idx_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((idx_va >> 32u) & 0xFFFFFFFFu),
        static_cast<uint32_t>(max_indices),
    };
    return writer.emit_pkt7(CP_DRAW_INDX_OFFSET, pkt, 7u);
}

NmEmitStatus emit_draw_primitives_indirect(Gen8IbWriter &writer, uint32_t prim_type,
                                           uint64_t indirect_va, uint32_t draw_count,
                                           uint32_t stride, uint32_t vs_dp_dst_off,
                                           bool emit_wfm, bool emit_prim_restart) {
    if (indirect_va == 0ULL || draw_count == 0u || stride < 16u || vs_dp_dst_off >= 512u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((indirect_va & 3ULL) != 0ULL || (stride & 3u) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    bool valid = false;
    const auto pt = map_prim_type(prim_type, valid);
    if (!valid) return NM_EMIT_ERR_INVALID_ARGUMENT;

    NmEmitStatus st = NM_EMIT_OK;
    if (emit_wfm) {
        st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;
    }
    if (emit_prim_restart) {
        st = writer.emit_reg32(PC_CNTL(A8XX, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(A8XX, .primitive_restart = false));
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t w0 =
        A6XX_CP_DRAW_INDIRECT_MULTI_0_PRIM_TYPE(pt) |
        A6XX_CP_DRAW_INDIRECT_MULTI_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
        A6XX_CP_DRAW_INDIRECT_MULTI_0_VIS_CULL(USE_VISIBILITY);
    const uint32_t w1 =
        A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_NORMAL) |
        A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(vs_dp_dst_off);

    const uint32_t limit = a830_indirect_draw_max_count(stride);
    uint32_t remaining = draw_count;
    uint64_t cur_va = indirect_va;
    uint32_t draw_id_offset = 0u;
    while (remaining > 0u) {
        const uint32_t chunk = std::min(remaining, limit);
        if (vs_dp_dst_off != 0u && draw_id_offset > 0u) {
            st = emit_vs_driver_params(writer, vs_dp_dst_off, 4u, draw_id_offset, 0u, 0u);
            if (st != NM_EMIT_OK) return st;
        }
        const uint32_t pkt[6] = {
            w0,
            w1,
            chunk,
            static_cast<uint32_t>(cur_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((cur_va >> 32u) & 0xFFFFFFFFu),
            stride,
        };
        st = writer.emit_pkt7(CP_DRAW_INDIRECT_MULTI, pkt, 6u);
        if (st != NM_EMIT_OK) return st;
        remaining -= chunk;
        cur_va += static_cast<uint64_t>(chunk) * stride;
        draw_id_offset += chunk;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_draw_indexed_primitives_indirect(
    Gen8IbWriter &writer, uint32_t prim_type, uint64_t idx_va, uint32_t index_type,
    uint32_t max_indices, uint64_t indirect_va, uint32_t draw_count, uint32_t stride,
    uint32_t vs_dp_dst_off, bool prim_restart_enable, bool has_custom_restart_index,
    uint32_t custom_restart_index, bool emit_wfm, bool emit_prim_restart) {
    if (idx_va == 0ULL || max_indices == 0u || indirect_va == 0ULL ||
        draw_count == 0u || stride < 20u || vs_dp_dst_off >= 512u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const bool is_u32 = (index_type == NM_INDEX_TYPE_UINT32);
    if (index_type != NM_INDEX_TYPE_UINT16 && !is_u32) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if ((is_u32 && (idx_va & 3ULL) != 0ULL) || (!is_u32 && (idx_va & 1ULL) != 0ULL) ||
        (indirect_va & 3ULL) != 0ULL || (stride & 3u) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    bool valid = false;
    const auto pt = map_prim_type(prim_type, valid);
    if (!valid) return NM_EMIT_ERR_INVALID_ARGUMENT;

    NmEmitStatus st = NM_EMIT_OK;
    if (emit_wfm) {
        st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;
    }
    if (emit_prim_restart) {
        if (prim_restart_enable) {
            const uint32_t restart_idx = has_custom_restart_index
                ? (is_u32 ? custom_restart_index : (custom_restart_index & 0xFFFFu))
                : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu);
            st = writer.emit_reg32(PC_RESTART_INDEX(A8XX, .pc_restart_index = restart_idx));
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_reg32(PC_CNTL(A8XX, .primitive_restart = prim_restart_enable));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(VPC_PC_CNTL(A8XX, .primitive_restart = prim_restart_enable));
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

    const uint32_t limit = a830_indirect_draw_max_count(stride);
    uint32_t remaining = draw_count;
    uint64_t cur_va = indirect_va;
    uint32_t draw_id_offset = 0u;
    while (remaining > 0u) {
        const uint32_t chunk = std::min(remaining, limit);
        if (vs_dp_dst_off != 0u && draw_id_offset > 0u) {
            st = emit_vs_driver_params(writer, vs_dp_dst_off, 4u, draw_id_offset, 0u, 0u);
            if (st != NM_EMIT_OK) return st;
        }
        const uint32_t pkt[9] = {
            w0,
            w1,
            chunk,
            static_cast<uint32_t>(idx_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((idx_va >> 32u) & 0xFFFFFFFFu),
            max_indices,
            static_cast<uint32_t>(cur_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((cur_va >> 32u) & 0xFFFFFFFFu),
            stride,
        };
        st = writer.emit_pkt7(CP_DRAW_INDIRECT_MULTI, pkt, 9u);
        if (st != NM_EMIT_OK) return st;
        remaining -= chunk;
        cur_va += static_cast<uint64_t>(chunk) * stride;
        draw_id_offset += chunk;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_oq_init(Gen8IbWriter &writer, uint64_t oq_scratch_va, uint32_t slot_count,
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
        NmEmitStatus st = writer.emit_pkt7(CP_MEM_WRITE, mw_pkt, 4u);
        if (st != NM_EMIT_OK) return st;
    }
    if (wait_mem_writes) {
        return writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_oq_begin(Gen8IbWriter &writer, uint64_t slot_va, bool need_wfi) {
    if (slot_va == 0ULL || (slot_va & 31ULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (need_wfi) {
        NmEmitStatus st = writer.emit_wfi();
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
    return writer.emit_pkt7(CP_EVENT_WRITE7, pkt, 3u);
}

NmEmitStatus emit_oq_end(Gen8IbWriter &writer, uint64_t slot_va) {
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
    NmEmitStatus st = writer.emit_pkt7(CP_EVENT_WRITE7, pkt, 3u);
    if (st != NM_EMIT_OK) return st;

    // Mesa 6faf5977 tu_query_pool.cc:610,1589 emit_counter_barrier<A8XX>:
    // WFI + CP_BARRIER(1) ensures ZPASS_DONE diff accumulation completes cleanly on Gen8.
    st = writer.emit_wfi();
    if (st != NM_EMIT_OK) return st;
    const uint32_t barrier_arg = 1u;
    return writer.emit_pkt7(CP_BARRIER, &barrier_arg, 1u);
}

NmEmitStatus emit_oq_epilogue(Gen8IbWriter &writer, uint64_t oq_scratch_va, uint64_t vis_buf_va,
                              bool vis_accumulate, const NmOqSlotDesc *slots, uint32_t slot_count) {
    if (slot_count == 0u) return NM_EMIT_OK;
    if (!slots || oq_scratch_va == 0ULL || (oq_scratch_va & 31ULL) != 0ULL ||
        vis_buf_va == 0ULL || (vis_buf_va & 7ULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmEmitStatus st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_wfi();
    if (st != NM_EMIT_OK) return st;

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
            st = writer.emit_pkt7(CP_MEM_WRITE, mw_pkt, 4u);
            if (st != NM_EMIT_OK) return st;
            zeroed_any = true;
        }
        if (zeroed_any) {
            st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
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
                st = writer.emit_pkt7(CP_MEM_TO_MEM, pkt, 5u);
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
                st = writer.emit_pkt7(CP_MEM_TO_MEM, pkt, 7u);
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
                st = writer.emit_pkt7(CP_COND_WRITE5, cw_pkt, 8u);
                if (st != NM_EMIT_OK) return st;
            }
        } else {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }

    st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.disable = false, .copy = false));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
    if (st != NM_EMIT_OK) return st;
    return writer.emit_barrier(true, true, false, false);
}

} // namespace nm::pm4::a830
