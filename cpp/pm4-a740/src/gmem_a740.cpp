// SPDX-License-Identifier: BSD-2-Clause-Patent
// Phase 3 Layer 2: Adreno 740 (0x43050a01) GMEM Binning & Resolve PM4 Emitter.
// Hardware sequences cross-checked word-for-word against pinned Mesa 85fda3b36405
// (`tu_cmd_buffer.cc`, `tu_clear_blit.cc`, `tu_pass.cc`, `fd6_gmem_cache.h`, `freedreno_devices.py`)
// and golden A740 captures (`05_ycbcr_video__pid661__sub1.txt:481`).

#include "pm4_a740/gmem_a740.h"
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/ubwc_a740.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

uint32_t pixel_format_cpp(uint16_t fmt) {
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
        case NM_FMT_DEPTH32_FLOAT:          return 4u;
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_RGBA16_SNORM:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA16_FLOAT:           return 8u;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:           return 16u;
        case NM_FMT_DEPTH32_FLOAT_STENCIL8: return 4u; // depth plane = 4B (separate stencil = 1B)
        default:                            return 0u;
    }
}

bool is_gmem_pure_uint_format(uint16_t fmt) {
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

bool is_gmem_pure_sint_format(uint16_t fmt) {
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

bool is_gmem_pure_int_format(uint16_t fmt) {
    return is_gmem_pure_uint_format(fmt) || is_gmem_pure_sint_format(fmt);
}

enum a6xx_format map_gmem_color_format(uint16_t fmt, enum a3xx_color_swap &swap, bool &srgb) {
    swap = WZYX;
    srgb = false;
    switch (fmt) {
        case NM_FMT_A8_UNORM:          return FMT6_A8_UNORM;
        case NM_FMT_R8_UNORM:          return FMT6_8_UNORM;
        case NM_FMT_R8_UNORM_SRGB:     srgb = true; return FMT6_8_UNORM;
        case NM_FMT_R8_SNORM:          return FMT6_8_SNORM;
        case NM_FMT_R8_UINT:           return FMT6_8_UINT;
        case NM_FMT_R8_SINT:           return FMT6_8_SINT;
        case NM_FMT_R16_UNORM:         return FMT6_16_UNORM;
        case NM_FMT_R16_SNORM:         return FMT6_16_SNORM;
        case NM_FMT_R16_UINT:          return FMT6_16_UINT;
        case NM_FMT_R16_SINT:          return FMT6_16_SINT;
        case NM_FMT_R16_FLOAT:         return FMT6_16_FLOAT;
        case NM_FMT_RG8_UNORM:         return FMT6_8_8_UNORM;
        case NM_FMT_RG8_UNORM_SRGB:    srgb = true; return FMT6_8_8_UNORM;
        case NM_FMT_RG8_SNORM:         return FMT6_8_8_SNORM;
        case NM_FMT_RG8_UINT:          return FMT6_8_8_UINT;
        case NM_FMT_RG8_SINT:          return FMT6_8_8_SINT;
        case NM_FMT_B5G6R5_UNORM:      swap = WXYZ; return FMT6_5_6_5_UNORM;
        case NM_FMT_A1BGR5_UNORM:      swap = XYZW; return FMT6_5_5_5_1_UNORM;
        case NM_FMT_ABGR4_UNORM:       swap = XYZW; return FMT6_4_4_4_4_UNORM;
        case NM_FMT_BGR5A1_UNORM:      swap = WXYZ; return FMT6_5_5_5_1_UNORM;
        case NM_FMT_R32_UINT:          return FMT6_32_UINT;
        case NM_FMT_R32_SINT:          return FMT6_32_SINT;
        case NM_FMT_R32_FLOAT:         return FMT6_32_FLOAT;
        case NM_FMT_RG16_UNORM:        return FMT6_16_16_UNORM;
        case NM_FMT_RG16_SNORM:        return FMT6_16_16_SNORM;
        case NM_FMT_RG16_UINT:         return FMT6_16_16_UINT;
        case NM_FMT_RG16_SINT:         return FMT6_16_16_SINT;
        case NM_FMT_RG16_FLOAT:        return FMT6_16_16_FLOAT;
        case NM_FMT_RGBA8_UNORM:       return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_UNORM_SRGB:  srgb = true; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_SNORM:       return FMT6_8_8_8_8_SNORM;
        case NM_FMT_RGBA8_UINT:        return FMT6_8_8_8_8_UINT;
        case NM_FMT_RGBA8_SINT:        return FMT6_8_8_8_8_SINT;
        case NM_FMT_BGRA8_UNORM:       swap = WXYZ; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_BGRA8_UNORM_SRGB:  swap = WXYZ; srgb = true; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGB10A2_UNORM:     return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RGB10A2_UINT:      return FMT6_10_10_10_2_UINT;
        case NM_FMT_BGR10A2_UNORM:     swap = WXYZ; return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RG11B10_FLOAT:     return FMT6_11_11_10_FLOAT;
        case NM_FMT_RGB9E5_FLOAT:      return FMT6_9_9_9_E5_FLOAT;
        case NM_FMT_RG32_UINT:         return FMT6_32_32_UINT;
        case NM_FMT_RG32_SINT:         return FMT6_32_32_SINT;
        case NM_FMT_RG32_FLOAT:        return FMT6_32_32_FLOAT;
        case NM_FMT_RGBA16_UNORM:      return FMT6_16_16_16_16_UNORM;
        case NM_FMT_RGBA16_SNORM:      return FMT6_16_16_16_16_SNORM;
        case NM_FMT_RGBA16_UINT:       return FMT6_16_16_16_16_UINT;
        case NM_FMT_RGBA16_SINT:       return FMT6_16_16_16_16_SINT;
        case NM_FMT_RGBA16_FLOAT:      return FMT6_16_16_16_16_FLOAT;
        case NM_FMT_RGBA32_UINT:       return FMT6_32_32_32_32_UINT;
        case NM_FMT_RGBA32_SINT:       return FMT6_32_32_32_32_SINT;
        case NM_FMT_RGBA32_FLOAT:      return FMT6_32_32_32_32_FLOAT;
        default:                       return FMT6_NONE;
    }
}

enum a6xx_depth_format map_gmem_depth_format(uint16_t fmt) {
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

enum a3xx_msaa_samples map_gmem_samples(uint32_t sample_count, bool &msaa_disable) {
    switch (sample_count) {
        case 2: msaa_disable = false; return MSAA_TWO;
        case 4: msaa_disable = false; return MSAA_FOUR;
        default: msaa_disable = true; return MSAA_ONE;
    }
}

uint32_t pack_marker(enum a6xx_marker mode, bool uses_gmem) {
    return A6XX_CP_SET_MARKER_0_MODE(mode) |
           (uses_gmem ? A6XX_CP_SET_MARKER_0_USES_GMEM : 0u);
}

float linear_to_srgb(float c) {
    if (c <= 0.0f) return 0.0f;
    if (c >= 1.0f) return 1.0f;
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

uint16_t float32_to_fp16(float f) {
    // IEEE 754 binary32 -> binary16 with round-to-nearest-even (RNE).
    // Never encodes finite overflow (e.g. 70000.0f) as NaN (0x7c01); only f32 NaN produces NaN.
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const uint32_t raw_exp = (x >> 23u) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (raw_exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u); // +/- Inf
        }
        uint32_t nan_payload = mant >> 13u;
        if (nan_payload == 0u) nan_payload = 1u;
        return static_cast<uint16_t>(sign | 0x7E00u | nan_payload); // qNaN
    }
    const int32_t exp = static_cast<int32_t>(raw_exp) - 127 + 15;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Finite overflow -> +/- Inf
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign); // Underflow to +/- 0
        }
        const uint32_t sig = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp); // 14..24
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = sig & rem_mask;
        uint32_t rounded = sig >> shift;
        if (rem > half_bit || (rem == half_bit && (rounded & 1u) != 0u)) {
            rounded += 1u;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t out = (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u);
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u) != 0u)) {
        out += 1u;
        if ((out & 0x7C00u) == 0x7C00u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | out);
}

uint32_t float32_to_uf11(float f) {
    // IEEE round-to-nearest-even matching Mesa util/format_r11g11b10f.h (f32_to_uf11):
    // negative/zero -> 0, NaN (any sign) -> NaN, +Inf -> +Inf, finite > 65024 -> max finite 0x7BF.
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = x >> 31u;
    const int32_t raw_exp = static_cast<int32_t>((x >> 23u) & 0xFFu);
    const uint32_t mant = x & 0x007FFFFFu;
    if (raw_exp == 255) {
        if (mant != 0u) return 0x7C1u;
        return sign ? 0u : 0x7C0u;
    }
    if (sign != 0u || f <= 0.0f) return 0u;
    if (f >= 65024.0f) return 0x7BFu;
    const int32_t exp = raw_exp - 127 + 15;
    if (exp <= 0) {
        const uint32_t shift = static_cast<uint32_t>(18 - exp);
        if (shift > 24u) return 0u;
        const uint32_t full = 0x00800000u | mant;
        uint32_t out = full >> shift;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = full & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (out & 1u) != 0u)) {
            out += 1u;
        }
        return out;
    }
    uint32_t out = (static_cast<uint32_t>(exp) << 6u) | (mant >> 17u);
    const uint32_t rem = mant & 0x1FFFFu;
    if (rem > 0x10000u || (rem == 0x10000u && (out & 1u) != 0u)) {
        out += 1u;
    }
    if (out > 0x7BFu) out = 0x7BFu;
    return out;
}

uint32_t float32_to_uf10(float f) {
    // IEEE round-to-nearest-even matching Mesa util/format_r11g11b10f.h (f32_to_uf10):
    // negative/zero -> 0, NaN (any sign) -> NaN, +Inf -> +Inf, finite > 64512 -> max finite 0x3DF.
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = x >> 31u;
    const int32_t raw_exp = static_cast<int32_t>((x >> 23u) & 0xFFu);
    const uint32_t mant = x & 0x007FFFFFu;
    if (raw_exp == 255) {
        if (mant != 0u) return 0x3E1u;
        return sign ? 0u : 0x3E0u;
    }
    if (sign != 0u || f <= 0.0f) return 0u;
    if (f >= 64512.0f) return 0x3DFu;
    const int32_t exp = raw_exp - 127 + 15;
    if (exp <= 0) {
        const uint32_t shift = static_cast<uint32_t>(19 - exp);
        if (shift > 24u) return 0u;
        const uint32_t full = 0x00800000u | mant;
        uint32_t out = full >> shift;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = full & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (out & 1u) != 0u)) {
            out += 1u;
        }
        return out;
    }
    uint32_t out = (static_cast<uint32_t>(exp) << 5u) | (mant >> 18u);
    const uint32_t rem = mant & 0x3FFFFu;
    if (rem > 0x20000u || (rem == 0x20000u && (out & 1u) != 0u)) {
        out += 1u;
    }
    if (out > 0x3DFu) out = 0x3DFu;
    return out;
}

// Match Mesa 85fda3b36405 tu_clear_blit.cc:2313-2400 pack_blit_event_clear_value:
// RB_RESOLVE_CLEAR_COLOR_DW0..3 takes format-encoded pixels in canonical RGBA order
// (RB_RESOLVE_SYSTEM_BUFFER_INFO.COLOR_SWAP handles BGRA swizzle on store).
void pack_resolve_clear_color(uint16_t fmt, const uint32_t clear_bits[4], uint32_t out_dw[4]) {
    out_dw[0] = out_dw[1] = out_dw[2] = out_dw[3] = 0u;
    if (fmt == NM_FMT_DEPTH32_FLOAT || fmt == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        out_dw[0] = clear_bits[0];
        return;
    }
    float c[4] = {
        std::bit_cast<float>(clear_bits[0]),
        std::bit_cast<float>(clear_bits[1]),
        std::bit_cast<float>(clear_bits[2]),
        std::bit_cast<float>(clear_bits[3]),
    };
    if (fmt == NM_FMT_DEPTH16_UNORM) {
        const float d = std::clamp(c[0], 0.0f, 1.0f);
        out_dw[0] = static_cast<uint32_t>(d * 65535.0f + 0.5f) & 0xFFFFu;
        return;
    }
    const bool is_srgb =
        (fmt == NM_FMT_R8_UNORM_SRGB || fmt == NM_FMT_RG8_UNORM_SRGB ||
         fmt == NM_FMT_RGBA8_UNORM_SRGB || fmt == NM_FMT_BGRA8_UNORM_SRGB);
    if (is_srgb) {
        for (int i = 0; i < 3; ++i) c[i] = linear_to_srgb(c[i]);
    }
    auto u8_unorm = [](float v) -> uint32_t {
        if (!(v > 0.0f)) return 0u;  // also catches NaN, which would otherwise reach the integer cast
        if (v >= 1.0f) return 255u;
        return static_cast<uint32_t>(v * 255.0f + 0.5f);
    };
    auto s8_snorm = [](float v) -> uint32_t {
        if (std::isnan(v)) return 0u;
        const float cl = std::clamp(v, -1.0f, 1.0f);
        const int8_t s = static_cast<int8_t>(std::lround(cl * 127.0f));
        return static_cast<uint32_t>(static_cast<uint8_t>(s));
    };
    auto u16_unorm = [](float v) -> uint32_t {
        if (!(v > 0.0f)) return 0u;
        if (v >= 1.0f) return 65535u;
        return static_cast<uint32_t>(v * 65535.0f + 0.5f);
    };
    auto s16_snorm = [](float v) -> uint32_t {
        if (std::isnan(v)) return 0u;
        const float cl = std::clamp(v, -1.0f, 1.0f);
        const int16_t s = static_cast<int16_t>(std::lround(cl * 32767.0f));
        return static_cast<uint32_t>(static_cast<uint16_t>(s));
    };
    auto u10_unorm = [](float v) -> uint32_t {
        if (!(v > 0.0f)) return 0u;
        if (v >= 1.0f) return 1023u;
        return static_cast<uint32_t>(v * 1023.0f + 0.5f);
    };
    auto un_unorm = [](float v, uint32_t bits) -> uint32_t {
        const uint32_t max = (1u << bits) - 1u;
        if (!(v > 0.0f)) return 0u;
        if (v >= 1.0f) return max;
        return static_cast<uint32_t>(v * static_cast<float>(max) + 0.5f);
    };
    auto u2_unorm = [](float v) -> uint32_t {
        if (!(v > 0.0f)) return 0u;
        if (v >= 1.0f) return 3u;
        return static_cast<uint32_t>(v * 3.0f + 0.5f);
    };

    switch (fmt) {
        case NM_FMT_A8_UNORM:
            out_dw[0] = u8_unorm(c[3]);
            break;
        case NM_FMT_R8_UNORM:
        case NM_FMT_R8_UNORM_SRGB:
            out_dw[0] = u8_unorm(c[0]);
            break;
        case NM_FMT_R8_SNORM:
            out_dw[0] = s8_snorm(c[0]);
            break;
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
            out_dw[0] = clear_bits[0] & 0xFFu;
            break;
        case NM_FMT_R16_UNORM:
            out_dw[0] = u16_unorm(c[0]);
            break;
        case NM_FMT_R16_SNORM:
            out_dw[0] = s16_snorm(c[0]);
            break;
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
            out_dw[0] = clear_bits[0] & 0xFFFFu;
            break;
        case NM_FMT_R16_FLOAT:
            out_dw[0] = static_cast<uint32_t>(float32_to_fp16(c[0]));
            break;
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_UNORM_SRGB:
            out_dw[0] = u8_unorm(c[0]) | (u8_unorm(c[1]) << 8u);
            break;
        case NM_FMT_RG8_SNORM:
            out_dw[0] = s8_snorm(c[0]) | (s8_snorm(c[1]) << 8u);
            break;
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
            out_dw[0] = (clear_bits[0] & 0xFFu) | ((clear_bits[1] & 0xFFu) << 8u);
            break;
        case NM_FMT_B5G6R5_UNORM:
            out_dw[0] = un_unorm(c[0], 5u) | (un_unorm(c[1], 6u) << 5u) | (un_unorm(c[2], 5u) << 11u);
            break;
        case NM_FMT_A1BGR5_UNORM:
        case NM_FMT_BGR5A1_UNORM:
            out_dw[0] = un_unorm(c[0], 5u) | (un_unorm(c[1], 5u) << 5u) |
                        (un_unorm(c[2], 5u) << 10u) | (un_unorm(c[3], 1u) << 15u);
            break;
        case NM_FMT_ABGR4_UNORM:
            out_dw[0] = un_unorm(c[0], 4u) | (un_unorm(c[1], 4u) << 4u) |
                        (un_unorm(c[2], 4u) << 8u) | (un_unorm(c[3], 4u) << 12u);
            break;
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_R32_FLOAT:
            out_dw[0] = clear_bits[0];
            break;
        case NM_FMT_RG16_UNORM:
            out_dw[0] = u16_unorm(c[0]) | (u16_unorm(c[1]) << 16u);
            break;
        case NM_FMT_RG16_SNORM:
            out_dw[0] = s16_snorm(c[0]) | (s16_snorm(c[1]) << 16u);
            break;
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
            out_dw[0] = (clear_bits[0] & 0xFFFFu) | ((clear_bits[1] & 0xFFFFu) << 16u);
            break;
        case NM_FMT_RG16_FLOAT:
            out_dw[0] = static_cast<uint32_t>(float32_to_fp16(c[0])) |
                        (static_cast<uint32_t>(float32_to_fp16(c[1])) << 16u);
            break;
        case NM_FMT_RGBA8_UNORM:
        case NM_FMT_RGBA8_UNORM_SRGB:
        case NM_FMT_BGRA8_UNORM:
        case NM_FMT_BGRA8_UNORM_SRGB:
            out_dw[0] = u8_unorm(c[0]) | (u8_unorm(c[1]) << 8u) |
                        (u8_unorm(c[2]) << 16u) | (u8_unorm(c[3]) << 24u);
            break;
        case NM_FMT_RGBA8_SNORM:
            out_dw[0] = s8_snorm(c[0]) | (s8_snorm(c[1]) << 8u) |
                        (s8_snorm(c[2]) << 16u) | (s8_snorm(c[3]) << 24u);
            break;
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA8_SINT:
            out_dw[0] = (clear_bits[0] & 0xFFu) | ((clear_bits[1] & 0xFFu) << 8u) |
                        ((clear_bits[2] & 0xFFu) << 16u) | ((clear_bits[3] & 0xFFu) << 24u);
            break;
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_BGR10A2_UNORM:
            out_dw[0] = u10_unorm(c[0]) | (u10_unorm(c[1]) << 10u) |
                        (u10_unorm(c[2]) << 20u) | (u2_unorm(c[3]) << 30u);
            break;
        case NM_FMT_RGB10A2_UINT:
            out_dw[0] = (clear_bits[0] & 0x3FFu) | ((clear_bits[1] & 0x3FFu) << 10u) |
                        ((clear_bits[2] & 0x3FFu) << 20u) | ((clear_bits[3] & 0x3u) << 30u);
            break;
        case NM_FMT_RG11B10_FLOAT:
            out_dw[0] = float32_to_uf11(c[0]) | (float32_to_uf11(c[1]) << 11u) |
                        (float32_to_uf10(c[2]) << 22u);
            break;
        case NM_FMT_RGB9E5_FLOAT:
            out_dw[0] = nm::pm4::pack_rgb9e5(c[0], c[1], c[2]);
            break;
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
            out_dw[0] = clear_bits[0];
            out_dw[1] = clear_bits[1];
            break;
        case NM_FMT_RGBA16_UNORM:
            out_dw[0] = u16_unorm(c[0]) | (u16_unorm(c[1]) << 16u);
            out_dw[1] = u16_unorm(c[2]) | (u16_unorm(c[3]) << 16u);
            break;
        case NM_FMT_RGBA16_SNORM:
            out_dw[0] = s16_snorm(c[0]) | (s16_snorm(c[1]) << 16u);
            out_dw[1] = s16_snorm(c[2]) | (s16_snorm(c[3]) << 16u);
            break;
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
            out_dw[0] = (clear_bits[0] & 0xFFFFu) | ((clear_bits[1] & 0xFFFFu) << 16u);
            out_dw[1] = (clear_bits[2] & 0xFFFFu) | ((clear_bits[3] & 0xFFFFu) << 16u);
            break;
        case NM_FMT_RGBA16_FLOAT:
            out_dw[0] = static_cast<uint32_t>(float32_to_fp16(c[0])) |
                        (static_cast<uint32_t>(float32_to_fp16(c[1])) << 16u);
            out_dw[1] = static_cast<uint32_t>(float32_to_fp16(c[2])) |
                        (static_cast<uint32_t>(float32_to_fp16(c[3])) << 16u);
            break;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:
            out_dw[0] = clear_bits[0];
            out_dw[1] = clear_bits[1];
            out_dw[2] = clear_bits[2];
            out_dw[3] = clear_bits[3];
            break;
        default:
            break;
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

// A 1x resolve target is written with Mesa's store_cp_blit (A2D CP_BLIT, exact render rectangle) instead of the fast
// BLIT_EVENT_STORE when BLIT_EVENT_STORE cannot average its format, or when it is a linear surface that is not padded
// to the 16x4 store grid (for example a 300x150 WebGL canvas IOSurface): BLIT_EVENT_STORE writes whole 16x4 blocks and
// would run past the end of such a surface.
static bool resolve_needs_cp_blit(const NmRenderPassAttachmentDesc &dst, uint32_t render_w, uint32_t render_h) {
    if (!nm_a740_gmem_blit_can_resolve(dst.pixel_format)) return true;
    if (dst.layout != NM_LAYOUT_LINEAR) return false;
    const uint64_t cpp = pixel_format_cpp(dst.pixel_format);
    const uint64_t aligned_w = align_up_u32(render_w, NM_A740_GMEM_ALIGN_W);
    const uint64_t aligned_h = align_up_u32(render_h, NM_A740_GMEM_ALIGN_H);
    return !(dst.stride_bytes >= aligned_w * cpp &&
             dst.size_bytes >= static_cast<uint64_t>(dst.stride_bytes) * aligned_h);
}

static bool color_store_uses_cp_blit(const NmRenderPassAttachmentDesc &att,
                                     uint32_t sample_count,
                                     uint32_t render_w,
                                     uint32_t render_h) {
    if ((sample_count ? sample_count : 1u) != 1u || att.va == 0ULL) return false;
    if (att.store_action != NM_STORE_ACTION_STORE) return false;
    if (att.layout != NM_LAYOUT_LINEAR && att.layout != NM_LAYOUT_TILED_6_3 &&
        att.layout != NM_LAYOUT_UBWC_4) {
        return false;
    }
    enum a3xx_color_swap sw = WZYX;
    bool srgb = false;
    if (map_gmem_color_format(att.pixel_format, sw, srgb) == FMT6_NONE) return false;
    const uint64_t cpp = pixel_format_cpp(att.pixel_format);
    if (cpp == 0u) return false;
    const uint32_t aligned_w = align_up_u32(render_w, NM_A740_GMEM_ALIGN_W);
    const uint32_t aligned_h = align_up_u32(render_h, NM_A740_GMEM_ALIGN_H);
    if (att.layout == NM_LAYOUT_LINEAR &&
        !(att.stride_bytes >= static_cast<uint64_t>(aligned_w) * cpp &&
          att.size_bytes >= static_cast<uint64_t>(att.stride_bytes) * aligned_h)) {
        return true;
    }
    if (att.load_action == NM_LOAD_ACTION_LOAD) return false;
    return (aligned_w > render_w && att.width > render_w) ||
           (aligned_h > render_h && att.height > render_h);
}

bool attachment_safe_for_fast_gmem_resolve(const NmRenderPassAttachmentDesc &att,
                                           uint32_t render_w, uint32_t render_h,
                                           uint32_t cpp, uint32_t samples,
                                           bool is_color,
                                           bool is_resolve_target) {
    if (att.width < render_w || att.height < render_h) return false;
    if (att.layout != NM_LAYOUT_LINEAR &&
        att.layout != NM_LAYOUT_TILED_6_3 &&
        att.layout != NM_LAYOUT_UBWC_4) {
        return false;
    }
    if (cpp == 0) return false;
    const uint32_t eff_samples = samples ? samples : 1u;

    if (!is_resolve_target) {
        if (att.load_action != NM_LOAD_ACTION_DONT_CARE &&
            att.load_action != NM_LOAD_ACTION_LOAD &&
            att.load_action != NM_LOAD_ACTION_CLEAR) {
            return false;
        }
        const bool is_msaa_resolve_action =
            (att.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        if (att.store_action != NM_STORE_ACTION_DONT_CARE &&
            att.store_action != NM_STORE_ACTION_STORE &&
            !(is_msaa_resolve_action && eff_samples > 1u)) {
            return false;
        }
    }

    // Stage B Run #8 + Item 4 + v645 DS MSAA resolve: Support standalone STENCIL8 (253, TILE6_3)
    // and combined DEPTH32_FLOAT_STENCIL8 (260, TILE6_3 or dual-plane UBWC4 D32F + TILE6_3 S8)
    // in GMEM, including 1x resolve targets (`is_resolve_target == true`, `eff_samples == 1`).
    if (att.pixel_format == NM_FMT_STENCIL8 || att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        const bool is_s8_only = (att.pixel_format == NM_FMT_STENCIL8);
        if (is_s8_only && att.layout == NM_LAYOUT_UBWC_4) return false;
        bool ds_needs_io = is_resolve_target;
        if (!is_resolve_target) {
            uint32_t s_load = 0u, s_store = 0u;
            extract_stencil_actions(att, s_load, s_store);
            if (s_load != NM_LOAD_ACTION_DONT_CARE &&
                s_load != NM_LOAD_ACTION_LOAD &&
                s_load != NM_LOAD_ACTION_CLEAR) {
                return false;
            }
            const bool s_is_msaa_resolve =
                (s_store == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                 s_store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
            if (s_store != NM_STORE_ACTION_DONT_CARE &&
                s_store != NM_STORE_ACTION_STORE &&
                !(s_is_msaa_resolve && eff_samples > 1u)) {
                return false;
            }
            const bool depth_io = !is_s8_only &&
                (att.load_action == NM_LOAD_ACTION_LOAD ||
                 att.store_action == NM_STORE_ACTION_STORE ||
                 att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
            const bool stencil_io =
                (s_load == NM_LOAD_ACTION_LOAD ||
                 s_store == NM_STORE_ACTION_STORE ||
                 s_store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
            ds_needs_io = depth_io || stencil_io;
        }
        if (!ds_needs_io) {
            if ((att.va & 0x3FULL) != 0 || (att.stride_bytes & 0x3Fu) != 0) return false;
            return true;
        }
        const uint32_t aligned_w = align_up_u32(render_w, NM_A740_GMEM_ALIGN_W);
        const uint32_t aligned_h = align_up_u32(render_h, NM_A740_GMEM_ALIGN_H);
        if (!is_s8_only && att.layout == NM_LAYOUT_UBWC_4) {
            NmA740Ubwc4Layout ubwc{};
            uint64_t pva = 0ULL, fva = 0ULL;
            if (nm_a740_resolve_att_ubwc4(&att, eff_samples, &pva, &fva, &ubwc) != NM_EMIT_OK) {
                return false;
            }
            if (ubwc.pixel_pitch < static_cast<uint64_t>(aligned_w) * static_cast<uint64_t>(ubwc.cpp) ||
                ubwc.pixel_height_aligned < aligned_h) {
                return false;
            }
            uint64_t st_off = 0ULL;
            NmA740Tiled63Layout st_layout{};
            if (nm_a740_compute_d32s8_stencil_plane_ubwc(
                    att.width, att.height, eff_samples, &st_off, &st_layout) != NM_EMIT_OK) {
                return false;
            }
            if (st_layout.pixel_pitch < static_cast<uint64_t>(aligned_w) * static_cast<uint64_t>(st_layout.cpp) ||
                st_layout.pixel_height_aligned < aligned_h ||
                att.size_bytes < st_off + st_layout.layer_size) {
                return false;
            }
            return true;
        }
        if (att.layout != NM_LAYOUT_TILED_6_3) return false;
        NmA740Tiled63Layout tiled{};
        if (nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u /* check_size */,
                att.width, att.height, att.stride_bytes,
                att.pixel_format, eff_samples, 1u, &tiled) != NM_EMIT_OK) {
            return false;
        }
        if (tiled.pixel_pitch < static_cast<uint64_t>(aligned_w) * static_cast<uint64_t>(tiled.cpp) ||
            tiled.pixel_height_aligned < aligned_h) {
            return false;
        }
        if (!is_s8_only) {
            uint64_t st_off = 0ULL;
            NmA740Tiled63Layout st_layout{};
            if (nm_a740_compute_d32s8_stencil_plane(
                    att.width, att.height, att.stride_bytes, eff_samples, &st_off, &st_layout) != NM_EMIT_OK) {
                return false;
            }
            if (st_layout.pixel_pitch < static_cast<uint64_t>(aligned_w) * static_cast<uint64_t>(st_layout.cpp) ||
                st_layout.pixel_height_aligned < aligned_h ||
                att.size_bytes < st_off + st_layout.layer_size) {
                return false;
            }
        }
        return true;
    }

    // For NM_STORE_ACTION_MULTISAMPLE_RESOLVE (without LOAD), the MSAA color attachment itself
    // never touches DDR — only the 1x resolve target writes to DDR (zero 4x DDR traffic!).
    const bool needs_mem_io = is_resolve_target ||
        (att.load_action == NM_LOAD_ACTION_LOAD) ||
        (att.store_action == NM_STORE_ACTION_STORE) ||
        (att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);

    // Contract 7 (#228.2): Linear Depth/Stencil (TILE6_LINEAR) is unsupported by Adreno 740 HW
    // (Mesa fd6_layout.c:158,163; tu_cmd_buffer.cc:798; 1163/1163 TILE6_3 in golden captures).
    // Reject active DDR depth I/O when layout == NM_LAYOUT_LINEAR.
    if (!is_color && needs_mem_io && att.layout == NM_LAYOUT_LINEAR) {
        return false;
    }

    // Phase 3 Layer 3: GMEM + UBWC 4.0 combined!
    // UBWC 4.0 macrotile padding (pitch >= 128..512B, height >= 16..32) naturally exceeds
    // 16x4 CCU_RESOLVE alignment; strictly validate 4 KiB base VA, pixel_pitch, and total BO size.
    if (att.layout == NM_LAYOUT_UBWC_4) {
        if (!needs_mem_io && att.va == 0) {
            return (att.stride_bytes & 0x3Fu) == 0;
        }
        NmA740Ubwc4Layout ubwc{};
        uint64_t pva = 0ULL, fva = 0ULL;
        if (nm_a740_resolve_att_ubwc4(&att, eff_samples, &pva, &fva, &ubwc) != NM_EMIT_OK) {
            return false;
        }
        const uint32_t aligned_w = align_up_u32(render_w, NM_A740_GMEM_ALIGN_W);
        const uint32_t aligned_h = align_up_u32(render_h, NM_A740_GMEM_ALIGN_H);
        return ubwc.pixel_pitch >= static_cast<uint64_t>(aligned_w) * static_cast<uint64_t>(ubwc.cpp) &&
               ubwc.pixel_height_aligned >= aligned_h;
    }

    if (att.layout == NM_LAYOUT_TILED_6_3) {
        if (!needs_mem_io && att.va == 0) {
            return (att.stride_bytes & 0x3Fu) == 0;
        }
        NmA740Tiled63Layout tiled{};
        if (nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u /* check_size */,
                att.width, att.height, att.stride_bytes,
                att.pixel_format, eff_samples, 1u, &tiled) != NM_EMIT_OK) {
            return false;
        }
        const uint32_t aligned_w = align_up_u32(render_w, NM_A740_GMEM_ALIGN_W);
        const uint32_t aligned_h = align_up_u32(render_h, NM_A740_GMEM_ALIGN_H);
        return tiled.pixel_pitch >= static_cast<uint64_t>(aligned_w) * static_cast<uint64_t>(tiled.cpp) &&
               tiled.pixel_height_aligned >= aligned_h;
    }

    if (!needs_mem_io) {
        // Transient / memoryless attachment (DONT_CARE/CLEAR load + DONT_CARE/MULTISAMPLE_RESOLVE):
        // never touches DDR! Allow va==0 / stride==0, validate 64B alignment if non-zero.
        if ((att.va & 0x3FULL) != 0 || (att.stride_bytes & 0x3Fu) != 0) return false;
        return true;
    }
    if (att.va == 0 || (att.va & 0x3FULL) != 0) return false;
    if (att.stride_bytes == 0 || (att.stride_bytes & 0x3Fu) != 0) return false;

    // For GMEM store_cp_blit resolve targets (formats where !blit_can_resolve, e.g. RGBA16F),
    // CP_BLIT clips cleanly to the exact render area without 16x4 over-fetch padding.
    // Unpadded linear resolve targets are accepted via cp_blit_ok in nm_a740_plan_gmem_tiles_mrt_for_chip
    // and routed to store_cp_blit via resolve_needs_cp_blit in emit_gmem_tile_end_mrt.
    if (is_resolve_target && !nm_a740_gmem_blit_can_resolve(att.pixel_format)) {
        const uint64_t min_row = static_cast<uint64_t>(render_w) * static_cast<uint64_t>(cpp);
        const uint64_t min_bytes = static_cast<uint64_t>(att.stride_bytes) * static_cast<uint64_t>(render_h);
        return att.stride_bytes >= min_row && att.size_bytes >= min_bytes;
    }

    // 1x linear colour attachments that are not loaded are stored with the exact-rect
    // store_cp_blit (color_store_uses_cp_blit), so they need room for the render rect only.
    if (!is_resolve_target && is_color && eff_samples == 1u && att.layout == NM_LAYOUT_LINEAR &&
        att.load_action != NM_LOAD_ACTION_LOAD && att.store_action == NM_STORE_ACTION_STORE) {
        const uint64_t row_bytes = static_cast<uint64_t>(render_w) * static_cast<uint64_t>(cpp);
        const uint64_t min_bytes =
            static_cast<uint64_t>(render_h - 1u) * static_cast<uint64_t>(att.stride_bytes) + row_bytes;
        return att.stride_bytes >= row_bytes && att.size_bytes >= min_bytes;
    }

    // Per Mesa tu_clear_blit.cc:5765, CCU_RESOLVE moves whole 16x4 blocks.
    // For MSAA DDR I/O, linear cpp is multiplied by sample count (fd6_layout.c:116).
    const uint64_t eff_cpp = static_cast<uint64_t>(cpp) * static_cast<uint64_t>(eff_samples);
    const uint32_t aligned_w = align_up_u32(render_w, NM_A740_GMEM_ALIGN_W);
    const uint32_t aligned_h = align_up_u32(render_h, NM_A740_GMEM_ALIGN_H);
    if ((render_w % NM_A740_GMEM_ALIGN_W == 0) && (render_h % NM_A740_GMEM_ALIGN_H == 0)) {
        const uint64_t min_bytes = static_cast<uint64_t>(att.stride_bytes) * static_cast<uint64_t>(render_h);
        return att.stride_bytes >= static_cast<uint64_t>(render_w) * eff_cpp &&
               att.size_bytes >= min_bytes;
    }
    const uint64_t padded_row = static_cast<uint64_t>(aligned_w) * eff_cpp;
    const uint64_t padded_bytes = static_cast<uint64_t>(att.stride_bytes) * static_cast<uint64_t>(aligned_h);
    return att.stride_bytes >= padded_row && att.size_bytes >= padded_bytes;
}

NmEmitStatus emit_event_write7(nm::pm4::IbWriter &writer, enum vgt_event_type ev) {
    const auto ew = CP_EVENT_WRITE7_0(
        .event = ev, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
    const uint32_t w = static_cast<uint32_t>(ew.value);
    return writer.emit_pkt7(CP_EVENT_WRITE7, &w, 1);
}

enum class ResolveClearAspect { Color, Depth, Stencil };

// Match Mesa 85fda3b36405 tu_clear_blit.cc:4858-4986 clear_gmem_attachment:
// Clears GMEM in place (RB_CLEAR_TARGET = CLEAR_MODE_GMEM) with ZERO DDR accesses —
// works cleanly even for transient/memoryless attachments with va == 0!
NmEmitStatus emit_resolve_clear(nm::pm4::IbWriter &writer,
                                const NmRenderPassAttachmentDesc &att,
                                uint32_t gmem_offset,
                                uint32_t sample_count,
                                uint32_t buffer_id,
                                ResolveClearAspect aspect,
                                const uint32_t clear_vals[4],
                                uint32_t x0,
                                uint32_t y0,
                                uint32_t x2,
                                uint32_t y2) {
    bool msaa_disable = true;
    const auto hw_samples = map_gmem_samples(sample_count ? sample_count : 1u, msaa_disable);

    enum a3xx_color_swap sw = WZYX;
    bool srgb = false;
    enum a6xx_format hw_fmt = FMT6_NONE;
    if (aspect == ResolveClearAspect::Stencil) {
        // Mesa tu_clear_blit.cc:4981-4985: PIPE_FORMAT_S8_UINT -> FMT6_8_UINT, buffer_id=0x9, clear_mask=0xF.
        hw_fmt = FMT6_8_UINT;
    } else if (aspect == ResolveClearAspect::Depth) {
        if (att.pixel_format == NM_FMT_DEPTH16_UNORM) {
            hw_fmt = FMT6_16_UNORM;
        } else if (att.pixel_format == NM_FMT_DEPTH32_FLOAT ||
                   att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
            hw_fmt = FMT6_32_FLOAT;
        } else {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
    } else {
        hw_fmt = map_gmem_color_format(att.pixel_format, sw, srgb);
        if (hw_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }

    // 1. Exact render-area scissor (unaligned for GMEM clear), inclusive [x0, x2] x [y0, y2].
    const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = x0, .y = y0);
    const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = x2, .y = y2);
    const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
    NmEmitStatus st = writer.emit_pkt4(rc1.reg, rc12, 2);
    if (st != NM_EMIT_OK) return st;

    // 2. GMEM samples + color_format-only RB_RESOLVE_SYSTEM_BUFFER_INFO (no BASE/PITCH/SWAP).
    st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(.samples = hw_samples));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(.color_format = hw_fmt));
    if (st != NM_EMIT_OK) return st;

    // 3. BLIT_EVENT_CLEAR (clear_mask = 0xF for both color and Z32_FLOAT per tu_clear_blit.cc:4978).
    st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
        .type = BLIT_EVENT_CLEAR,
        .clear_mask = 0xFu,
        .buffer_id = buffer_id,
    ));
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(.dword = gmem_offset));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_RESOLVE_CNTL_0(.yuv_plane_id = 0));
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, clear_vals, 4);
    if (st != NM_EMIT_OK) return st;

    return emit_event_write7(writer, CCU_RESOLVE);
}

// Match Mesa 85fda3b36405 tu_clear_blit.cc:2401-2503 event_blit_setup + event_blit_run:
// Moves 16x4 aligned blocks between GMEM and SYSMEM (BLIT_EVENT_LOAD / BLIT_EVENT_STORE).
// When gmem_sample_count > 1 and sys_sample_count == 1 (Layer 5 MSAA resolve), hardware
// automatically averages all samples in GMEM straight into the 1x system target (Linear or UBWC 4.0).
NmEmitStatus emit_resolve_mem_blit(nm::pm4::IbWriter &writer,
                                   const NmRenderPassAttachmentDesc &att,
                                   uint32_t gmem_offset,
                                   uint32_t gmem_sample_count,
                                   uint32_t sys_sample_count,
                                   uint32_t buffer_id,
                                   ResolveClearAspect aspect,
                                   enum a6xx_blit_event_type op_type,
                                   uint32_t scissor_x0,
                                   uint32_t scissor_y0,
                                   uint32_t scissor_x2,
                                   uint32_t scissor_y2) {
    bool gmem_msaa_disable = true;
    const auto gmem_hw_samples = map_gmem_samples(gmem_sample_count ? gmem_sample_count : 1u, gmem_msaa_disable);
    bool sys_msaa_disable = true;
    const uint32_t eff_sys_samples = sys_sample_count ? sys_sample_count : 1u;
    const auto sys_hw_samples = map_gmem_samples(eff_sys_samples, sys_msaa_disable);

    const bool is_ds = (aspect != ResolveClearAspect::Color);
    enum a3xx_color_swap sw = WZYX;
    bool srgb = false;
    enum a6xx_format hw_fmt = FMT6_NONE;
    bool is_ubwc = false;
    uint64_t pixel_va = att.va;
    uint64_t flag_va = att.va;
    uint32_t eff_pitch = att.stride_bytes;
    NmA740Ubwc4Layout ubwc{};

    if (aspect == ResolveClearAspect::Stencil) {
        if (att.layout != NM_LAYOUT_TILED_6_3 &&
            !(att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 && att.layout == NM_LAYOUT_UBWC_4)) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        hw_fmt = FMT6_8_UINT;
        sw = WZYX;
        if (att.pixel_format == NM_FMT_STENCIL8) {
            NmA740Tiled63Layout tiled{};
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u /* check_size */,
                att.width, att.height, att.stride_bytes,
                NM_FMT_STENCIL8, eff_sys_samples, 1u, &tiled);
            if (tst != NM_EMIT_OK) return tst;
            pixel_va = att.va;
            eff_pitch = tiled.pixel_pitch;
        } else if (att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 && att.layout == NM_LAYOUT_UBWC_4) {
            NmA740Ubwc4Layout d32s8_ubwc{};
            NmEmitStatus ust = nm_a740_validate_ubwc4_surface(
                att.va, att.size_bytes, 1u /* check_size */,
                att.width, att.height, att.stride_bytes,
                NM_FMT_DEPTH32_FLOAT_STENCIL8, eff_sys_samples, 1u, 1u, &d32s8_ubwc);
            if (ust != NM_EMIT_OK) return ust;
            uint64_t st_off = 0ULL;
            NmA740Tiled63Layout st_layout{};
            NmEmitStatus sst = nm_a740_compute_d32s8_stencil_plane_ubwc(
                att.width, att.height, eff_sys_samples, &st_off, &st_layout);
            if (sst != NM_EMIT_OK) return sst;
            pixel_va = att.va + st_off;
            eff_pitch = st_layout.pixel_pitch;
        } else if (att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
            NmA740Tiled63Layout d32s8{};
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u /* check_size */,
                att.width, att.height, att.stride_bytes,
                NM_FMT_DEPTH32_FLOAT_STENCIL8, eff_sys_samples, 1u, &d32s8);
            if (tst != NM_EMIT_OK) return tst;
            uint64_t st_off = 0ULL;
            NmA740Tiled63Layout st_layout{};
            NmEmitStatus sst = nm_a740_compute_d32s8_stencil_plane(
                att.width, att.height, att.stride_bytes, eff_sys_samples, &st_off, &st_layout);
            if (sst != NM_EMIT_OK) return sst;
            pixel_va = att.va + st_off;
            eff_pitch = st_layout.pixel_pitch;
        } else {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
    } else if (aspect == ResolveClearAspect::Depth) {
        // Contract 7 (#228.2): Linear D/S is unsupported on Adreno 740 HW.
        if (att.layout == NM_LAYOUT_LINEAR) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        if (att.pixel_format == NM_FMT_DEPTH16_UNORM) {
            hw_fmt = FMT6_16_UNORM;
            sw = WZYX;
        } else if (att.pixel_format == NM_FMT_DEPTH32_FLOAT ||
                   att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
            hw_fmt = FMT6_32_FLOAT;
            sw = WZYX;
        } else {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        is_ubwc = (att.layout == NM_LAYOUT_UBWC_4);
        if (is_ubwc) {
            NmEmitStatus ust = nm_a740_resolve_att_ubwc4(
                &att, eff_sys_samples, &pixel_va, &flag_va, &ubwc);
            if (ust != NM_EMIT_OK) return ust;
        } else if (att.layout == NM_LAYOUT_TILED_6_3) {
            NmA740Tiled63Layout tiled{};
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u /* check_size */,
                att.width, att.height, att.stride_bytes,
                att.pixel_format, eff_sys_samples, 1u, &tiled);
            if (tst != NM_EMIT_OK) return tst;
        }
    } else {
        hw_fmt = map_gmem_color_format(att.pixel_format, sw, srgb);
        if (hw_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        is_ubwc = (att.layout == NM_LAYOUT_UBWC_4);
        if (is_ubwc) {
            NmEmitStatus ust = nm_a740_resolve_att_ubwc4(
                &att, eff_sys_samples, &pixel_va, &flag_va, &ubwc);
            if (ust != NM_EMIT_OK) return ust;
        } else if (att.layout == NM_LAYOUT_TILED_6_3) {
            NmA740Tiled63Layout tiled{};
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u /* check_size */,
                att.width, att.height, att.stride_bytes,
                att.pixel_format, eff_sys_samples, 1u, &tiled);
            if (tst != NM_EMIT_OK) return tst;
        }
    }
    const auto tile_mode = (is_ds || is_ubwc || att.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
    // Mesa fd6_pipe2swap (#225.1): tiled/UBWC always uses WZYX so CCU & TPL1 agree.
    const enum a3xx_color_swap eff_sw = (tile_mode != TILE6_LINEAR) ? WZYX : sw;

    // 1. 16x4-aligned resolve scissor, inclusive [x0, x2] x [y0, y2].
    const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = scissor_x0, .y = scissor_y0);
    const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = scissor_x2, .y = scissor_y2);
    const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
    NmEmitStatus st = writer.emit_pkt4(rc1.reg, rc12, 2);
    if (st != NM_EMIT_OK) return st;

    // 2. event_blit_setup.
    st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(.samples = gmem_hw_samples));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_RESOLVE_CNTL_0(.yuv_plane_id = 0));
    if (st != NM_EMIT_OK) return st;
    const bool is_pure_int = !is_ds && is_gmem_pure_int_format(att.pixel_format);
    st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
        .type = op_type,
        // Mesa tu_clear_blit.cc:2416-2420 (#240.2): integer & depth/stencil resolves pick sample 0.
        .sample_0 = is_ds || is_pure_int,
        .depth = is_ds,
        .clear_mask = 0u,
        .buffer_id = buffer_id,
    ));
    if (st != NM_EMIT_OK) return st;

    // 3. event_blit_run: SYSTEM_BUFFER_{INFO,BASE,PITCH} + FLAG(ubwc or 0) + GMEM_BASE + CCU_RESOLVE.
    const auto sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(
        .tile_mode = tile_mode,
        .flags = is_ubwc,
        .samples = sys_hw_samples,
        .color_swap = eff_sw,
        .color_format = hw_fmt,
    );
    const auto sys_base = pack_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE({.qword = pixel_va});
    const auto sys_pitch = A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(
        .rb_resolve_system_buffer_pitch = eff_pitch);
    const uint32_t sys_words[4] = {
        static_cast<uint32_t>(sys_info.value),
        static_cast<uint32_t>(sys_base.value & 0xFFFFFFFFu),
        static_cast<uint32_t>((sys_base.value >> 32u) & 0xFFFFFFFFu),
        static_cast<uint32_t>(sys_pitch.value),
    };
    st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, sys_words, 4);
    if (st != NM_EMIT_OK) return st;

    const uint32_t flag_words[3] = {
        is_ubwc ? static_cast<uint32_t>(flag_va & 0xFFFFFFFFu) : 0u,
        is_ubwc ? static_cast<uint32_t>((flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
        is_ubwc ? ubwc.flag_pitch_reg_val : 0u,
    };
    st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, flag_words, 3);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(.dword = gmem_offset));
    if (st != NM_EMIT_OK) return st;

    return emit_event_write7(writer, CCU_RESOLVE);
}

enum a6xx_2d_ifmt map_gmem_a2d_ifmt(uint16_t fmt, bool srgb) {
    if (srgb) return R2D_UNORM8_SRGB;
    switch (fmt) {
        case NM_FMT_R8_SNORM:
        case NM_FMT_RG8_SNORM:
        case NM_FMT_RGBA8_SNORM:
            // Mesa tu_clear_blit.cc:196-197 (#240.4): SNORM8 uses R2D_UNORM8 (never R2D_SNORM8).
            return R2D_UNORM8;
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA8_SINT:
            return R2D_INT8;
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
            return R2D_INT16;
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
            return R2D_INT32;
        case NM_FMT_R16_FLOAT:
        case NM_FMT_RG16_FLOAT:
        case NM_FMT_RGBA16_FLOAT:
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_BGR10A2_UNORM:
        case NM_FMT_RG11B10_FLOAT:
            return R2D_FLOAT16;
        case NM_FMT_R16_UNORM:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA32_FLOAT:
            return R2D_FLOAT32;
        default:
            return R2D_UNORM8;
    }
}

enum a6xx_sp_a2d_output_ifmt_type map_gmem_a2d_output_ifmt_type(uint16_t fmt) {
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
            return OUTPUT_IFMT_2D_UINT;
        case NM_FMT_R8_SINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA32_SINT:
            return OUTPUT_IFMT_2D_SINT;
        default:
            return OUTPUT_IFMT_2D_FLOAT;
    }
}

// Match Mesa 85fda3b36405 tu_clear_blit.cc:5983-6081 (`store_cp_blit`):
// Resolves MSAA GMEM (TILE6_2 @ NM_ADRENO740_GMEM_BASE + gmem_offset) into a 1x Sysmem target
// (Linear, TILE6_3, or UBWC 4.0) via A2D CP_BLIT with SAMPLES_AVERAGE = true.
// Used for formats that BLIT_EVENT_STORE cannot hardware-average (e.g. EDR RGBA16_FLOAT, RG8_UNORM),
// keeping MSAA CLEAR in GMEM (BLIT_EVENT_CLEAR) so A2D never writes dst.samples > 1 (#228.1).
// Note: GMEM usable window is already capped at 0x2F4000 (avoiding the top 48 KiB color CCU @ 0x2F4000).
NmEmitStatus emit_gmem_store_cp_blit_resolve(nm::pm4::IbWriter &writer,
                                             const NmRenderPassAttachmentDesc &dst_1x,
                                             uint32_t gmem_offset,
                                             uint32_t gmem_sample_count,
                                             uint32_t gmem_cpp,
                                             uint32_t bin_w,
                                             uint32_t render_w,
                                             uint32_t render_h) {
    nm::pm4::BarrierOriginScope origin(writer, nm::pm4::NmBarrierOrigin::GmemPass);
    if (gmem_sample_count == 0u || render_w == 0 || render_h == 0 ||
        dst_1x.width < render_w || dst_1x.height < render_h) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    enum a3xx_color_swap dst_sw = WZYX;
    bool dst_srgb = false;
    const auto dst_hw_fmt = map_gmem_color_format(dst_1x.pixel_format, dst_sw, dst_srgb);
    if (dst_hw_fmt == FMT6_NONE) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    const auto src_hw_fmt = (dst_hw_fmt == FMT6_10_10_10_2_UNORM_DEST)
        ? FMT6_10_10_10_2_UNORM
        : dst_hw_fmt;
    const auto sp_hw_fmt = (dst_hw_fmt == FMT6_10_10_10_2_UNORM_DEST)
        ? FMT6_16_16_16_16_FLOAT
        : dst_hw_fmt;
    const auto dst_ifmt = map_gmem_a2d_ifmt(dst_1x.pixel_format, dst_srgb);

    const bool dst_ubwc = (dst_1x.layout == NM_LAYOUT_UBWC_4);
    NmA740Ubwc4Layout ubwc{};
    uint64_t dst_ubwc_pva = dst_1x.va, dst_ubwc_fva = 0ULL;
    if (dst_ubwc) {
        NmEmitStatus ust = nm_a740_resolve_att_ubwc4(
            &dst_1x, 1u, &dst_ubwc_pva, &dst_ubwc_fva, &ubwc);
        if (ust != NM_EMIT_OK) return ust;
    } else if (dst_1x.layout == NM_LAYOUT_TILED_6_3) {
        NmA740Tiled63Layout tiled{};
        NmEmitStatus tst = nm_a740_validate_tiled63_surface(
            dst_1x.va, dst_1x.size_bytes, 1u /* check_size */,
            dst_1x.width, dst_1x.height, dst_1x.stride_bytes,
            dst_1x.pixel_format, 1u, 1u, &tiled);
        if (tst != NM_EMIT_OK) return tst;
    } else if (dst_1x.va == 0 || (dst_1x.va & 0x3Fu) != 0 ||
               dst_1x.stride_bytes == 0 || (dst_1x.stride_bytes & 0x3Fu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }

    const auto dst_tile = (dst_ubwc || dst_1x.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
    // Mesa fd6_pipe2swap (#225.1): tiled/UBWC uses WZYX; linear preserves format swap.
    const enum a3xx_color_swap dst_eff_sw = (dst_tile != TILE6_LINEAR) ? WZYX : dst_sw;
    const uint64_t dst_pixel_va = dst_ubwc ? dst_ubwc_pva : dst_1x.va;

    bool dummy_dis = false;
    const auto gmem_hw_samples = map_gmem_samples(gmem_sample_count, dummy_dis);
    const uint64_t gmem_va = NM_ADRENO740_GMEM_BASE + static_cast<uint64_t>(gmem_offset);

    // 1. r2d_coords (full render area; clipped per-tile by GRAS_A2D_SCISSOR + TPL1_A2D_WINDOW_OFFSET).
    const auto d_tl = GRAS_A2D_DEST_TL(A7XX, .x = 0, .y = 0);
    const auto d_br = GRAS_A2D_DEST_BR(A7XX, .x = render_w - 1u, .y = render_h - 1u);
    const uint32_t dest_rect[2] = {static_cast<uint32_t>(d_tl.value), static_cast<uint32_t>(d_br.value)};
    NmEmitStatus st = writer.emit_pkt4(d_tl.reg, dest_rect, 2);
    if (st != NM_EMIT_OK) return st;

    const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = 0);
    const auto sx1 = GRAS_A2D_SRC_XMAX(A7XX, .gras_a2d_src_xmax = static_cast<int32_t>(render_w - 1u));
    const auto sy0 = GRAS_A2D_SRC_YMIN(A7XX, .gras_a2d_src_ymin = 0);
    const auto sy1 = GRAS_A2D_SRC_YMAX(A7XX, .gras_a2d_src_ymax = static_cast<int32_t>(render_h - 1u));
    const uint32_t src_rect[4] = {
        static_cast<uint32_t>(sx0.value),
        static_cast<uint32_t>(sx1.value),
        static_cast<uint32_t>(sy0.value),
        static_cast<uint32_t>(sy1.value),
    };
    st = writer.emit_pkt4(sx0.reg, src_rect, 4);
    if (st != NM_EMIT_OK) return st;

    // 2. r2d_setup_common (tu_clear_blit.cc:713-803, scissor=true).
    st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
        .rotate = ROTATE_0, .solid_color = false, .color_format = dst_hw_fmt,
        .scissor = true, .mask = 0xFu, .ifmt = dst_ifmt));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
        A7XX, .rotate = ROTATE_0, .solid_color = false, .color_format = dst_hw_fmt,
        .scissor = true, .mask = 0xFu, .ifmt = dst_ifmt));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(A7XX, .raw_copy = false, .type = A6XX_TEX_2D));
    if (st != NM_EMIT_OK) return st;
    // Mesa tu_clear_blit.cc:798 (#240.4): half_precision is strictly fp16 / rg11b10f (false for RGB10A2_UNORM).
    const bool dst_half_prec =
        (dst_1x.pixel_format == NM_FMT_R16_FLOAT ||
         dst_1x.pixel_format == NM_FMT_RG16_FLOAT ||
         dst_1x.pixel_format == NM_FMT_RGBA16_FLOAT ||
         dst_1x.pixel_format == NM_FMT_RG11B10_FLOAT);
    st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
        A7XX,
        .half_precision = dst_half_prec,
        .ifmt_type = map_gmem_a2d_output_ifmt_type(dst_1x.pixel_format),
        .color_format = sp_hw_fmt,
        .srgb = dst_srgb,
        .mask = 0xFu));
    if (st != NM_EMIT_OK) return st;

    // 3. 1x Sysmem destination (MSAA_ONE, never MSAA!).
    const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
        .color_format = dst_hw_fmt, .tile_mode = dst_tile, .color_swap = dst_eff_sw,
        .flags = dst_ubwc, .srgb = dst_srgb);
    const auto dst_pitch = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_1x.stride_bytes);
    const uint32_t dst_regs[4] = {
        static_cast<uint32_t>(dst_info.value),
        static_cast<uint32_t>(dst_pixel_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((dst_pixel_va >> 32u) & 0xFFFFFFFFu),
        static_cast<uint32_t>(dst_pitch.value),
    };
    st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
    if (st != NM_EMIT_OK) return st;

    const uint32_t dst_flag_regs[3] = {
        dst_ubwc ? static_cast<uint32_t>(dst_ubwc_fva & 0xFFFFFFFFu) : 0u,
        dst_ubwc ? static_cast<uint32_t>((dst_ubwc_fva >> 32u) & 0xFFFFFFFFu) : 0u,
        dst_ubwc ? ubwc.flag_pitch_reg_val : 0u,
    };
    st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flag_regs, 3);
    if (st != NM_EMIT_OK) return st;

    // 4. MSAA GMEM source (TILE6_2 @ NM_ADRENO740_GMEM_BASE + gmem_offset, pitch = bin_w * gmem_cpp).
    const bool is_pure_int = is_gmem_pure_int_format(dst_1x.pixel_format);
    const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
        A7XX,
        .color_format = src_hw_fmt,
        .tile_mode = TILE6_2,
        .color_swap = WZYX,
        .flags = false,
        .srgb = dst_srgb,
        .samples = gmem_hw_samples,
        // Mesa tu_clear_blit.cc:6052-6053 (#240.2): pure integer resolves pick sample 0; a 1x
        // source (exact-rect store of a 1x attachment) has nothing to average.
        .samples_average = (gmem_sample_count > 1u) && !is_pure_int,
        .unk20 = true,
        .unk22 = true,
    );
    const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = render_w, .height = render_h);
    const auto src_pitch = TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = bin_w * gmem_cpp);
    const uint32_t src_regs[5] = {
        static_cast<uint32_t>(src_info.value),
        static_cast<uint32_t>(src_size.value),
        static_cast<uint32_t>(gmem_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((gmem_va >> 32u) & 0xFFFFFFFFu),
        static_cast<uint32_t>(src_pitch.value),
    };
    st = writer.emit_pkt4(src_info.reg, src_regs, 5);
    if (st != NM_EMIT_OK) return st;

    const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A7XX>({}).reg;
    const uint32_t zero_flags[3] = {0u, 0u, 0u};
    st = writer.emit_pkt4(src_flag_reg, zero_flags, 3);
    if (st != NM_EMIT_OK) return st;

    // 5. Sync GMEM writes with TPL1/cache, run CP_BLIT, then clean color CCU to sysmem
    //    (exact Mesa tu_clear_blit.cc:6064-6080). Use safe UCHE invalidate so A750 cleans
    //    any dirty UAV lines in UCHE before CACHE_INVALIDATE7.
    st = writer.emit_a740_safe_uche_invalidate();
    if (st != NM_EMIT_OK) return st;
    st = emit_event_write7(writer, CCU_RESOLVE_CLEAN);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;

    const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
    st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
    if (st != NM_EMIT_OK) return st;

    // On Adreno 750, GMEM tile RAM [0..0x2ABFFF] is strictly disjoint from GMEM-mode Color CCU
    // [0x2AC000..0x2B7FFF], and each tile resolves a disjoint rect of dst_1x through the write-back
    // A2D Color CCU. Deferring CCU_CLEAN_COLOR to pass-end emit_gmem_pass_epilogue / inter-pass sync
    // eliminates N-1 redundant per-tile CCU flushes (e.g. 97/frame on 2560x1686 4x MSAA RGBA16F).
    // Kill-switch: NATIVE_METAL_CP_BLIT_PER_TILE_CCU_CLEAN=1.
    static const bool sPerTileCcuClean = []() {
        const char *e = getenv("NATIVE_METAL_CP_BLIT_PER_TILE_CCU_CLEAN");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (writer.is_a750() && !sPerTileCcuClean) {
        writer.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
        return NM_EMIT_OK;
    }
    return emit_event_write7(writer, CCU_CLEAN_COLOR);
}

} // namespace

extern "C" {

int nm_a740_gmem_color_store_uses_cp_blit(const NmRenderPassAttachmentDesc *att,
                                          uint32_t sample_count,
                                          uint32_t render_w,
                                          uint32_t render_h) {
    return (att != nullptr && color_store_uses_cp_blit(*att, sample_count, render_w, render_h)) ? 1 : 0;
}

int nm_a740_gmem_blit_can_resolve(uint16_t pixel_format) {
    // The event blit averages the stored values, so not sRGB (Mesa tu_clear_blit.cc, blit_can_resolve).
    // Exact match to Mesa 85fda3b36405 tu_clear_blit.cc:5690-5722 (`blit_can_resolve`):
    // BLIT_EVENT_STORE hardware averages <= 10-bit unsigned normalized color formats only
    // (excludes RGBA16_FLOAT > 10b and RG8_UNORM HW quirk — those use A2D MSAA resolve).
    switch (pixel_format) {
        case NM_FMT_A8_UNORM:
        case NM_FMT_R8_UNORM:
        case NM_FMT_RGBA8_UNORM:
        case NM_FMT_BGRA8_UNORM:
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_BGR10A2_UNORM:
            return 1;
        default:
            return 0;
    }
}

NmEmitStatus nm_a740_plan_gmem_tiles(const NmRenderPassBeginPayload *rp,
                                     NmA740GmemTilePlan *out_plan) {
    return nm_a740_plan_gmem_tiles_ex(rp, nullptr, out_plan);
}

NmEmitStatus nm_a740_plan_gmem_tiles_ex(const NmRenderPassBeginPayload *rp,
                                        const NmRenderPassAttachmentDesc *resolve_color0,
                                        NmA740GmemTilePlan *out_plan) {
    NmRenderPassAttachmentDesc resolves[8]{};
    uint32_t mask = 0u;
    if (resolve_color0) {
        resolves[0] = *resolve_color0;
        mask = 1u;
    }
    return nm_a740_plan_gmem_tiles_mrt(rp, mask ? resolves : nullptr, mask, out_plan);
}

NmEmitStatus nm_a740_plan_gmem_tiles_mrt(const NmRenderPassBeginPayload *rp,
                                         const NmRenderPassAttachmentDesc *resolve_colors,
                                         uint32_t resolve_mask,
                                         NmA740GmemTilePlan *out_plan) {
    return nm_a740_plan_gmem_tiles_mrt_for_chip(
        NM_ADRENO740_CHIP_ID, rp, resolve_colors, resolve_mask, out_plan);
}

NmEmitStatus nm_a740_plan_gmem_tiles_mrt_for_chip(uint32_t chip_id,
                                                  const NmRenderPassBeginPayload *rp,
                                                  const NmRenderPassAttachmentDesc *resolve_colors,
                                                  uint32_t resolve_mask,
                                                  NmA740GmemTilePlan *out_plan) {
    return nm_a740_plan_gmem_tiles_mrt_for_chip_ex(
        chip_id, rp, resolve_colors, resolve_mask, nullptr, out_plan);
}

NmEmitStatus nm_a740_plan_gmem_tiles_mrt_for_chip_ex(uint32_t chip_id,
                                                     const NmRenderPassBeginPayload *rp,
                                                     const NmRenderPassAttachmentDesc *resolve_colors,
                                                     uint32_t resolve_mask,
                                                     const NmRenderPassAttachmentDesc *sep_stencil,
                                                     NmA740GmemTilePlan *out_plan) {
    return nm_a740_plan_gmem_tiles_mrt_for_chip_ex2(
        chip_id, rp, resolve_colors, resolve_mask, sep_stencil, nullptr, nullptr, out_plan);
}

NmEmitStatus nm_a740_plan_gmem_tiles_mrt_for_chip_ex2(uint32_t chip_id,
                                                      const NmRenderPassBeginPayload *rp,
                                                      const NmRenderPassAttachmentDesc *resolve_colors,
                                                      uint32_t resolve_mask,
                                                      const NmRenderPassAttachmentDesc *sep_stencil,
                                                      const NmRenderPassAttachmentDesc *depth_resolve,
                                                      const NmRenderPassAttachmentDesc *stencil_resolve,
                                                      NmA740GmemTilePlan *out_plan) {
    if (!rp || !out_plan) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_plan, 0, sizeof(*out_plan));

    if (rp->color_count > 8u) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    if (rp->color_count == 0 && rp->has_depth_stencil == 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (rp->render_width == 0 || rp->render_height == 0 ||
        rp->render_width > 16384u || rp->render_height > 16384u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t samples = rp->sample_count ? rp->sample_count : 1u;
    if (samples != 1u && samples != 2u && samples != 4u) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }

    uint32_t c_cpp[8]{};
    uint32_t ds_cpp = 0u;
    uint32_t stencil_cpp = 0u;
    uint32_t min_cpp = 256u;
    uint32_t cpp_total = 0u;

    for (uint32_t i = 0; i < rp->color_count; ++i) {
        const auto &ci = rp->colors[i];
        if (ci.pixel_format == NM_FMT_NONE) {
            continue; // Sparse unused MRT slot
        }
        enum a3xx_color_swap sw{};
        bool srgb = false;
        if (map_gmem_color_format(ci.pixel_format, sw, srgb) == FMT6_NONE) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        const uint32_t base_cpp = pixel_format_cpp(ci.pixel_format);
        c_cpp[i] = base_cpp * samples;
        if (!attachment_safe_for_fast_gmem_resolve(ci, rp->render_width, rp->render_height,
                                                   base_cpp, samples, true, false)) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        const bool wants_resolve =
            (ci.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             ci.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        if (wants_resolve) {
            const bool has_res = (resolve_colors != nullptr) && ((resolve_mask & (1u << i)) != 0u);
            if (samples <= 1u || !has_res) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            const auto &res = resolve_colors[i];
            if ((res.sample_count != 0u && res.sample_count != 1u) ||
                res.pixel_format != ci.pixel_format) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (!attachment_safe_for_fast_gmem_resolve(res, rp->render_width, rp->render_height,
                                                       base_cpp, 1u, true, true)) {
                // Allow unpadded / imported 1x targets via Mesa store_cp_blit (TILE6_2 -> 1x with
                // GRAS_A2D_SCISSOR clamped to render_width x render_height).
                bool cp_blit_ok = false;
                if (base_cpp > 0u && res.width >= rp->render_width && res.height >= rp->render_height) {
                    if (res.layout == NM_LAYOUT_UBWC_4) {
                        NmA740Ubwc4Layout ubwc{};
                        uint64_t rpva = 0ULL, rfva = 0ULL;
                        cp_blit_ok = (nm_a740_resolve_att_ubwc4(&res, 1u, &rpva, &rfva, &ubwc) == NM_EMIT_OK);
                    } else if (res.layout == NM_LAYOUT_TILED_6_3) {
                        NmA740Tiled63Layout tiled{};
                        cp_blit_ok = (nm_a740_validate_tiled63_surface(
                                          res.va, res.size_bytes, 1u, res.width, res.height,
                                          res.stride_bytes, res.pixel_format, 1u, 1u, &tiled) == NM_EMIT_OK);
                    } else if (res.layout == NM_LAYOUT_LINEAR &&
                               res.va != 0 && (res.va & 0x3Fu) == 0 &&
                               res.stride_bytes != 0 && (res.stride_bytes & 0x3Fu) == 0) {
                        const uint64_t row_bytes = static_cast<uint64_t>(rp->render_width) * base_cpp;
                        const uint64_t min_bytes =
                            static_cast<uint64_t>(rp->render_height - 1u) * static_cast<uint64_t>(res.stride_bytes) +
                            row_bytes;
                        cp_blit_ok = (static_cast<uint64_t>(res.stride_bytes) >= row_bytes) &&
                                     (res.size_bytes >= min_bytes);
                    }
                }
                if (!cp_blit_ok) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
            }
        }
        min_cpp = std::min(min_cpp, c_cpp[i]);
        cpp_total += c_cpp[i];
    }

    if (rp->has_depth_stencil) {
        const auto &ds = rp->depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (!is_s8_only && map_gmem_depth_format(ds.pixel_format) == DEPTH6_NONE) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        if (has_sep_stencil) {
            if (is_s8_only || !sep_stencil ||
                (sep_stencil->pixel_format != NM_FMT_STENCIL8 &&
                 sep_stencil->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            NmRenderPassAttachmentDesc ds_check = ds;
            ds_check.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                             ((static_cast<uint32_t>(NM_LOAD_ACTION_DONT_CARE) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                              << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                             ((static_cast<uint32_t>(NM_STORE_ACTION_DONT_CARE) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                              << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
            if (!attachment_safe_for_fast_gmem_resolve(ds_check, rp->render_width, rp->render_height,
                                                       pixel_format_cpp(ds.pixel_format), samples, false, false)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            NmRenderPassAttachmentDesc st_check = *sep_stencil;
            st_check.load_action = NM_LOAD_ACTION_DONT_CARE;
            st_check.store_action = NM_STORE_ACTION_DONT_CARE;
            st_check.flags = (ds.flags & ~NM_ATT_FLAG_HAS_SEPARATE_STENCIL);
            if (!attachment_safe_for_fast_gmem_resolve(st_check, rp->render_width, rp->render_height,
                                                       1u, samples, false, false)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
        } else {
            if (!attachment_safe_for_fast_gmem_resolve(ds, rp->render_width, rp->render_height,
                                                       pixel_format_cpp(ds.pixel_format), samples, false, false)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
        }
        const uint32_t aligned_w = align_up_u32(rp->render_width, NM_A740_GMEM_ALIGN_W);
        const uint32_t aligned_h = align_up_u32(rp->render_height, NM_A740_GMEM_ALIGN_H);
        const bool depth_wants_resolve = !is_s8_only &&
            (ds.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             ds.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        const bool flag_has_depth_res =
            ((rp->stencil_clear_value & NM_RP_FLAG_HAS_DEPTH_RESOLVE) != 0u);
        if (depth_wants_resolve || flag_has_depth_res) {
            if (!depth_wants_resolve || !flag_has_depth_res || !depth_resolve || samples <= 1u) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            if ((depth_resolve->sample_count != 0u && depth_resolve->sample_count != 1u) ||
                depth_resolve->va == 0ULL) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const bool dr_fmt_ok =
                (ds.pixel_format == NM_FMT_DEPTH16_UNORM &&
                 depth_resolve->pixel_format == NM_FMT_DEPTH16_UNORM) ||
                ((ds.pixel_format == NM_FMT_DEPTH32_FLOAT ||
                  ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) &&
                 (depth_resolve->pixel_format == NM_FMT_DEPTH32_FLOAT ||
                  depth_resolve->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8));
            if (!dr_fmt_ok) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const bool dr_spill =
                ((aligned_w > rp->render_width) && (depth_resolve->width > rp->render_width)) ||
                ((aligned_h > rp->render_height) && (depth_resolve->height > rp->render_height));
            if (dr_spill ||
                !attachment_safe_for_fast_gmem_resolve(
                    *depth_resolve, rp->render_width, rp->render_height,
                    pixel_format_cpp(depth_resolve->pixel_format), 1u, false, true)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
        }
        const bool has_s_plane =
            (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil);
        uint32_t s_load_chk = 0u, s_store_chk = 0u;
        extract_stencil_actions(ds, s_load_chk, s_store_chk);
        (void)s_load_chk;
        const bool stencil_wants_resolve = has_s_plane &&
            (s_store_chk == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             s_store_chk == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        const bool flag_has_stencil_res =
            ((rp->stencil_clear_value & NM_RP_FLAG_HAS_STENCIL_RESOLVE) != 0u);
        if (stencil_wants_resolve || flag_has_stencil_res) {
            if (!stencil_wants_resolve || !flag_has_stencil_res || !stencil_resolve || samples <= 1u) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            if ((stencil_resolve->sample_count != 0u && stencil_resolve->sample_count != 1u) ||
                stencil_resolve->va == 0ULL ||
                (stencil_resolve->pixel_format != NM_FMT_STENCIL8 &&
                 stencil_resolve->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8)) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const bool sr_spill =
                ((aligned_w > rp->render_width) && (stencil_resolve->width > rp->render_width)) ||
                ((aligned_h > rp->render_height) && (stencil_resolve->height > rp->render_height));
            if (sr_spill ||
                !attachment_safe_for_fast_gmem_resolve(
                    *stencil_resolve, rp->render_width, rp->render_height,
                    1u, 1u, false, true)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
        }
        if (!is_s8_only) {
            ds_cpp = pixel_format_cpp(ds.pixel_format) * samples;
            min_cpp = std::min(min_cpp, ds_cpp);
            cpp_total += ds_cpp;
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            // Allocate separate 1B/px * samples stencil plane in GMEM (Mesa tu_pass.cc).
            stencil_cpp = 1u * samples;
            min_cpp = std::min(min_cpp, stencil_cpp);
            cpp_total += stencil_cpp;
        }
    }

    if (cpp_total == 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    // Exact Mesa 85fda3b36405 tu_pass.cc:748-835 A740 GMEM layout math:
    // tile_align_w = 96 (192 if 1bpp), tile_align_h = 32, gmem_align = 8 * 96 * 32 = 24576 B (0x6000).
    uint32_t tile_align_w = NM_A740_TILE_ALIGN_W;
    uint32_t block_align_shift = 3u;
    if (min_cpp == 1u && (tile_align_w % 64u) != 0u) {
        tile_align_w *= 2u;
        block_align_shift -= 1u;
    }
    const uint32_t tile_align_h = NM_A740_TILE_ALIGN_H;
    const uint32_t gmem_align = (1u << block_align_shift) * tile_align_w * tile_align_h;
    // Mesa tu_choose_gmem_layout (tu_clear_blit.cc:6204-6245): the colour CCU carveout is only
    // needed when a store or resolve goes through CP_BLIT; other passes tile over all of GMEM.
    const bool a750 = (chip_id == NM_ADRENO750_CHIP_ID);
    static const bool sFullLayout = nm_pm4_a740_feature_enabled("gmem-full") != 0;
    bool avoid_ccu = !sFullLayout || (samples > 1u && resolve_mask != 0u);
    for (uint32_t i = 0; i < rp->color_count && !avoid_ccu; ++i) {
        avoid_ccu = rp->colors[i].pixel_format != NM_FMT_NONE &&
                    color_store_uses_cp_blit(rp->colors[i], samples, rp->render_width, rp->render_height);
    }
    const uint32_t usable_gmem_bytes =
        avoid_ccu ? (a750 ? NM_A750_GMEM_USABLE_BYTES : NM_A740_GMEM_USABLE_BYTES)
                  : (a750 ? NM_A750_GMEM_VPC_ATTR_OFFSET : NM_A740_GMEM_TOTAL_BYTES);
    uint32_t gmem_blocks = usable_gmem_bytes / gmem_align;

    uint32_t rem_cpp = cpp_total;
    uint32_t offset = 0u;
    uint32_t max_pixels = UINT32_MAX;
    uint32_t c_off[8]{};
    uint32_t ds_off = 0u;
    uint32_t st_off = 0u;

    auto alloc_att = [&](uint32_t cpp, uint32_t &out_off) -> bool {
        if (cpp == 0u) return true;
        const uint32_t align = std::max<uint32_t>(1u, cpp >> block_align_shift);
        const uint32_t raw_blocks = (gmem_blocks * cpp) / rem_cpp;
        const uint32_t nblocks = std::max<uint32_t>(raw_blocks & ~(align - 1u), align);
        if (nblocks > gmem_blocks) return false;
        out_off = offset;
        offset += nblocks * gmem_align;
        gmem_blocks -= nblocks;
        rem_cpp -= cpp;
        max_pixels = std::min(max_pixels, (nblocks * gmem_align) / cpp);
        return true;
    };

    for (uint32_t i = 0; i < rp->color_count; ++i) {
        if (!alloc_att(c_cpp[i], c_off[i])) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
    }
    if (!alloc_att(ds_cpp, ds_off) || !alloc_att(stencil_cpp, st_off) || max_pixels == UINT32_MAX) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }

    // Choose largest square-ish (bin_w, bin_h) aligned to (tile_align_w, tile_align_h)
    // fitting within max_pixels and clamped to A740 tile_max_w (2016) x tile_max_h (2032).
    // Floor max_h down to a multiple of tile_align_h (32 -> max 2016, never 2032 % 32 == 16;
    // Mesa freedreno_devices.py:1079-1082 & tu_util.cc:296-304).
    const uint32_t max_w =
        (std::min(NM_A740_TILE_MAX_W, align_up_u32(rp->render_width, tile_align_w)) / tile_align_w) *
        tile_align_w;
    const uint32_t max_h =
        (std::min(NM_A740_TILE_MAX_H, align_up_u32(rp->render_height, tile_align_h)) / tile_align_h) *
        tile_align_h;

    static const bool sLinearWideTiles = []() {
        const char *e = getenv("NM_A750_LINEAR_WIDE_TILES");
        // v339: default off — v338 A/B showed 672x1088 is 55 us/f faster on WLE 3000x2120
        // LINEAR present (1082 vs 1137 us @ 903 MHz) and tied on SNL (1147 vs 1143 us).
        return e && e[0] != '\0' && e[0] != '0';
    }();
    // v338: For single-RT uncompressed LINEAR passes (e.g. 3000x2120 present pass),
    // prefer wide horizontal strips matching Android Qualcomm A750's 1536x448 (2x5)
    // layout instead of narrow 672x1088 (5x2) tiles, reducing LINEAR DRAM row breaks
    // by 2.5x during GMEM store resolve.
    const bool prefer_wide_linear =
        sLinearWideTiles && (rp->color_count == 1u) && !rp->has_depth_stencil &&
        (rp->colors[0].layout == NM_LAYOUT_LINEAR);

    uint32_t best_w = 0u;
    uint32_t best_h = 0u;
    uint32_t best_tiles = UINT32_MAX;
    uint32_t best_aspect = UINT32_MAX;
    uint32_t best_tx = UINT32_MAX;

    for (uint32_t bw = tile_align_w; bw <= max_w; bw += tile_align_w) {
        const uint32_t bh_cap =
            (std::min(max_h, max_pixels / bw) / tile_align_h) * tile_align_h;
        if (bh_cap < tile_align_h) continue;
        const uint32_t tx = (rp->render_width + bw - 1u) / bw;
        const uint32_t ty = (rp->render_height + bh_cap - 1u) / bh_cap;
        // Drop the height so the rows split the surface evenly at the same tile count
        // (Mesa tu_util.cc:315-319).
        const uint32_t bh = align_up_u32((rp->render_height + ty - 1u) / ty, tile_align_h);
        const uint32_t n_tiles = tx * ty;
        const uint32_t aspect = (bw > bh) ? (bw - bh) : (bh - bw);
        bool better = (n_tiles < best_tiles);
        if (!better && n_tiles == best_tiles) {
            if (prefer_wide_linear) {
                // Minimize horizontal tile splits (tx) for longest contiguous LINEAR
                // scanline bursts; on tied tx pick smallest balanced bw (e.g. 1536 for
                // 3000px -> 1536+1464 rather than 1728+1272).
                better = (tx < best_tx) || (tx == best_tx && bw < best_w);
            } else {
                better = (aspect < best_aspect);
            }
        }
        if (better) {
            best_w = bw;
            best_h = bh;
            best_tiles = n_tiles;
            best_aspect = aspect;
            best_tx = tx;
        }
    }
    if (best_w == 0u || best_h == 0u || best_tiles == 0u || best_tiles > NM_A740_GMEM_MAX_TILES) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    // Verify A740 tile_align_w (96 -> multiple of 32) and tile_align_h (32) hardware constraints.
    if ((best_w % tile_align_w) != 0u || (best_h % tile_align_h) != 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    out_plan->bin_w = best_w;
    out_plan->bin_h = best_h;
    out_plan->tile_count_x = (rp->render_width + best_w - 1u) / best_w;
    out_plan->tile_count_y = (rp->render_height + best_h - 1u) / best_h;
    out_plan->total_tiles = best_tiles;
    out_plan->color0_gmem_offset = c_off[0];
    out_plan->depth_gmem_offset = ds_off;
    out_plan->stencil_gmem_offset = st_off;
    out_plan->gmem_bytes_used = offset;
    out_plan->color0_cpp = c_cpp[0];
    out_plan->depth_cpp = ds_cpp;
    out_plan->resolve_w_aligned = align_up_u32(rp->render_width, NM_A740_GMEM_ALIGN_W);
    out_plan->resolve_h_aligned = align_up_u32(rp->render_height, NM_A740_GMEM_ALIGN_H);
    out_plan->color_count = rp->color_count;
    for (uint32_t i = 0; i < 8u; ++i) {
        out_plan->color_gmem_offset[i] = c_off[i];
        out_plan->color_cpp[i] = c_cpp[i];
    }
    return NM_EMIT_OK;
}

} // extern "C"

namespace nm::pm4 {

uint32_t pack_rgb9e5(float r, float g, float b) {
    constexpr uint32_t kMantissaBits = 9u;
    constexpr int32_t kExpBias = 15;
    const uint32_t max_bits = std::bit_cast<uint32_t>(511.0f / 512.0f * static_cast<float>(1u << 16u));
    auto clamp_range = [&](float x) -> uint32_t {
        const uint32_t u = std::bit_cast<uint32_t>(x);
        if (u > 0x7F800000u) return 0u; // negative or NaN
        return (u >= max_bits) ? max_bits : u;
    };
    const uint32_t rc = clamp_range(r);
    const uint32_t gc = clamp_range(g);
    const uint32_t bc = clamp_range(b);
    uint32_t maxrgb = std::max({rc, gc, bc});
    maxrgb += maxrgb & (1u << (23u - kMantissaBits));
    const int32_t biased = std::max(static_cast<int32_t>(maxrgb >> 23u), -kExpBias - 1 + 127);
    const uint32_t exp_shared = static_cast<uint32_t>(biased + 1 + kExpBias - 127);
    const uint32_t revdenom_biasedexp =
        static_cast<uint32_t>(127 - (static_cast<int32_t>(exp_shared) - kExpBias -
                                     static_cast<int32_t>(kMantissaBits)) + 1);
    const float revdenom = std::bit_cast<float>(revdenom_biasedexp << 23u);
    auto mantissa = [&](uint32_t c) -> uint32_t {
        const uint32_t m = static_cast<uint32_t>(std::bit_cast<float>(c) * revdenom);
        return (m & 1u) + (m >> 1u);
    };
    return (exp_shared << 27u) | (mantissa(bc) << 18u) | (mantissa(gc) << 9u) | mantissa(rc);
}

NmEmitStatus emit_gmem_pass_preamble(IbWriter &writer,
                                     const NmRenderPassBeginPayload &rp,
                                     const NmA740GmemTilePlan &plan,
                                     bool raster_order_feedback,
                                     bool skip_ccu_setup,
                                     const NmRenderPassAttachmentDesc *sep_stencil,
                                     bool concurrent_bin) {
    writer.reset_sysmem_mrt_dirty_mask();
    writer.invalidate_sysmem_fast_chain();
    NmEmitStatus st = NM_EMIT_OK;
    if (!skip_ccu_setup) {
        // 1. Clean & invalidate CCU (+ blit/resolve cache if dirty) on BR before switching
        //    RB_CCU_CACHE_CNTL to GMEM layout (tu_cmd_buffer.cc:717-740, 3541).
        //    v455: On Adreno 750, SYSMEM CCU Color (0x180000..0x2FFFFF) overlaps GMEM tile RAM
        //    (0x000000..0x2ABFFF); always drain CCU_CLEAN_* with CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE
        //    BEFORE CCU_INVALIDATE_* and wait for CCU_INVALIDATE_* before reprogramming RB_CCU_CACHE_CNTL
        //    so dirty 16x4 SYSMEM CCU lines can never be discarded/clobbered before reaching DDR.
        const bool a750_ccu_dirty =
            !writer.is_a750() ||
            ((writer.dirty_domains() &
              (IbWriter::NM_DIRTY_CCU_COLOR | IbWriter::NM_DIRTY_CCU_DEPTH | IbWriter::NM_DIRTY_BLIT_CACHE)) != 0u);
        if (a750_ccu_dirty) {
            st = emit_event_write7(writer, CCU_CLEAN_COLOR);
            if (st != NM_EMIT_OK) return st;
            st = emit_event_write7(writer, CCU_CLEAN_DEPTH);
            if (st != NM_EMIT_OK) return st;
            if (!writer.is_a750() || (writer.dirty_domains() & IbWriter::NM_DIRTY_BLIT_CACHE) != 0u) {
                st = emit_event_write7(writer, CCU_RESOLVE_CLEAN);
                if (st != NM_EMIT_OK) return st;
            }
            st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        st = emit_event_write7(writer, CCU_INVALIDATE_COLOR);
        if (st != NM_EMIT_OK) return st;
        st = emit_event_write7(writer, CCU_INVALIDATE_DEPTH);
        if (st != NM_EMIT_OK) return st;
        if (writer.is_a750()) {
            st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
    }

    bool msaa_disable = true;
    const auto hw_samples = map_gmem_samples(rp.sample_count ? rp.sample_count : 1u, msaa_disable);

    if (!skip_ccu_setup) {
        if (!writer.ccu_cntl_emitted()) {
            const auto ccu_cntl = RB_CCU_CNTL(
                A7XX,
                .concurrent_resolve_mode = CONCURRENT_RESOLVE_MODE_2,
                .concurrent_unresolve_mode = CONCURRENT_UNRESOLVE_MODE_FULL,
            );
            // A7XX RB_CCU_CNTL (0x8e07) is a non-context static reg requiring WFI + PKT4, NEVER CRB
            // (Mesa tu_cmd_buffer.cc:2169-2189, golden sub1.txt:500, #214.1).
            st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_reg32(ccu_cntl);
            if (st != NM_EMIT_OK) return st;
            writer.mark_ccu_cntl_emitted();
        }

        // Bit-exact A740 (0x2F4000) / A750 (0x2AC000, below 6*0xC000 VPC attr buf @ 0x2B8000) GMEM CCU carveout.
        // Mesa Turnip (tu_cmd_buffer.cc:671,1564-1565,3566-3567) emits RB_CCU_CACHE_CNTL on BR only.
        const uint32_t gmem_ccu_offset =
            writer.is_a750() ? NM_A750_GMEM_COLOR_CCU_OFFSET : NM_A740_GMEM_COLOR_CCU_OFFSET;
        const auto ccu_cache = RB_CCU_CACHE_CNTL(
            A7XX,
            .depth_offset_hi = 0,
            .color_offset_hi = gmem_ccu_offset >> 21u,
            .depth_cache_size = CCU_CACHE_SIZE_FULL,
            .depth_offset = 0,
            .color_cache_size = CCU_CACHE_SIZE_EIGHTH,
            .color_offset = gmem_ccu_offset & 0x1FFFFFu,
        );
        st = writer.emit_reg32(ccu_cache);
        if (st != NM_EMIT_OK) return st;
    }

    // Under Adreno 750 Concurrent Binning, switch to BOTH threads AFTER BR-only CCU setup so
    // BOTH BV and BR receive VPC_ATTR_BUF, SKIP_IB2=0, default dynamic state, MSAA, GRAS_CL_ARRAY_SIZE,
    // GRAS_LRZ_MRT_BUFFER_INFO_0, and GRAS_SU_DEPTH_BUFFER_INFO. Caller stays in BOTH for LRZ base setup,
    // then switches to BV for binning.
    if (concurrent_bin) {
        const uint32_t both_thr = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH);
        st = writer.emit_pkt7(CP_THREAD_CONTROL, &both_thr, 1);
        if (st != NM_EMIT_OK) return st;
    }

    if (!skip_ccu_setup) {
        // tu7_emit_tile_render_begin_regs (tu_cmd_buffer.cc:1562-1566): ALL targets in GMEM!
        const auto buf_cntl = RB_BUFFER_CNTL(A7XX, .dword = 0u);
        const auto clear_tgt = RB_CLEAR_TARGET(A7XX, .clear_mode = CLEAR_MODE_GMEM);
        const auto gras_fov = GRAS_BIN_FOVEAT(A7XX, .dword = 0u);
        const auto rb_fov = RB_BIN_FOVEAT(A7XX, .dword = 0u);
        st = writer.emit_a750_vpc_attr_buf(true, concurrent_bin);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(buf_cntl);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(clear_tgt);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(gras_fov);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(rb_fov);
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t skip_ib2_off = 0u;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &skip_ib2_off, 1);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_LOCAL, &skip_ib2_off, 1);
    if (st != NM_EMIT_OK) return st;

    const auto rb_render = RB_RENDER_CNTL(
        A7XX,
        .fs_disable = false,
        .raster_mode = TYPE_TILED,
        .raster_direction = LR_TB,
    );
    const auto gras_render_init = GRAS_SU_RENDER_CNTL(A7XX, .fs_disable = false);
    const auto sp_render_init = SP_RENDER_CNTL(A7XX, .fs_disable = false);
    const auto fb_prim_mode =
        writer.is_a750() ? FLUSH_PER_OVERLAP_AND_OVERWRITE : FLUSH_PER_OVERLAP;
    const auto gras_sc = GRAS_SC_CNTL(
        A7XX,
        .single_prim_mode = raster_order_feedback ? fb_prim_mode : NO_FLUSH,
        .raster_mode = TYPE_TILED,
        .raster_direction = LR_TB,
        .sequenced_thread_distribution = DIST_SCREEN_COORD,
        .ccusinglecachelinesize = 2,
    );
    const auto gras_ras_msaa = GRAS_SC_RAS_MSAA_CNTL(A7XX, .samples = hw_samples);
    const auto gras_dst_msaa = GRAS_SC_DEST_MSAA_CNTL(A7XX, .samples = hw_samples, .msaa_disable = msaa_disable);
    const auto rb_ras_msaa = A6XX_RB_RAS_MSAA_CNTL(.samples = hw_samples);
    const auto rb_dst_msaa = A6XX_RB_DEST_MSAA_CNTL(.samples = hw_samples, .msaa_disable = msaa_disable);
    const auto tpl_ras_msaa = A6XX_TPL1_RAS_MSAA_CNTL(.samples = hw_samples);
    const auto tpl_dst_msaa = A6XX_TPL1_DEST_MSAA_CNTL(.samples = hw_samples, .msaa_disable = msaa_disable);
    // Standard hardware MSAA sample positions + pixel-rate shading (Mesa tu_pipeline.cc:3055).
    const auto gras_spos = GRAS_SC_MSAA_SAMPLE_POS_CNTL(A7XX, .location_enable = false);
    const auto rb_spos = A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = false);
    const auto tpl_spos = TPL1_MSAA_SAMPLE_POS_CNTL(A7XX, .location_enable = false);
    const auto rb_sfreq = A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false);
    const auto gras_sfreq = A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false);
    const auto rb_mrt_cntl = A6XX_RB_PS_MRT_CNTL(.mrt = rp.color_count);
    auto rt_active = [&](uint32_t idx) -> uint32_t {
        return (idx < rp.color_count && rp.colors[idx].pixel_format != NM_FMT_NONE) ? 0xFu : 0u;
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
    const bool gmem_s8_only = rp.has_depth_stencil && (rp.depth_stencil.pixel_format == NM_FMT_STENCIL8);
    const auto gmem_init_z_mode = gmem_s8_only ? A6XX_LATE_Z : A6XX_EARLY_Z;
    const auto rb_z_plane = A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = gmem_init_z_mode);
    const auto gras_z_plane = GRAS_SU_DEPTH_PLANE_CNTL(A7XX, .z_mode = gmem_init_z_mode);
    // Reset complete Metal default dynamic render-encoder state once at pass begin (covers Tile 0
    // against any prior pass in the IB; subsequent tiles k >= 1 reset only categories mutated by the pass).
    st = emit_metal_default_dynamic_state(writer, rp.render_width, rp.render_height, NM_DYN_RESET_ALL);
    if (st != NM_EMIT_OK) return st;
    const auto rb_dither = A6XX_RB_DITHER_CNTL(.dword = 0u);
    const auto sp_dither = SP_DITHER_CNTL(A7XX, .dword = 0u);
    const uint32_t arr_sz = (rp.reserved > 1u) ? std::min<uint32_t>(rp.reserved - 1u, 2047u) : 0u;
    const auto array_sz = GRAS_CL_ARRAY_SIZE(A7XX, .gras_cl_array_size = arr_sz);

    // Emit PKT4-only renderpass control registers via PKT4 (matching golden A740 Turnip 100%).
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

    // Emit strictly CRB-proven MSAA/dither/MRT-buffer regs via CP_CONTEXT_REG_BUNCH (stack buffer, zero heap alloc).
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
    push_bunch(tpl_spos.reg, static_cast<uint32_t>(tpl_spos.value));
    push_bunch(rb_dither.reg, static_cast<uint32_t>(rb_dither.value));
    push_bunch(sp_dither.reg, static_cast<uint32_t>(sp_dither.value));
    push_bunch(array_sz.reg, static_cast<uint32_t>(array_sz.value));

    const uint32_t samples = rp.sample_count ? rp.sample_count : 1u;
    enum a6xx_format mrt0_hw_fmt = FMT6_NONE;
    for (uint32_t i = 0; i < 8u; ++i) {
        const bool active = (i < rp.color_count && rp.colors[i].pixel_format != NM_FMT_NONE);
        if (active) {
            const auto &att = rp.colors[i];
            enum a3xx_color_swap sw{};
            bool srgb = false;
            const auto hw_fmt = map_gmem_color_format(att.pixel_format, sw, srgb);
            if (i == 0) mrt0_hw_fmt = hw_fmt;
            const bool is_ubwc = (att.layout == NM_LAYOUT_UBWC_4 && att.va != 0);
            NmA740Ubwc4Layout ubwc{};
            uint64_t c_pixel_va = att.va, c_flag_va = 0ULL;
            if (is_ubwc) {
                st = nm_a740_resolve_att_ubwc4(&att, samples, &c_pixel_va, &c_flag_va, &ubwc);
                if (st != NM_EMIT_OK) return st;
            }
            const auto tile = (is_ubwc || att.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
            // Mesa fd6_pipe2swap (#225.1): tiled/UBWC always uses WZYX so CCU & TPL1 agree.
            const enum a3xx_color_swap eff_sw = (tile != TILE6_LINEAR) ? WZYX : sw;
            const uint64_t pixel_va = is_ubwc ? c_pixel_va : att.va;
            const auto info = RB_MRT_BUF_INFO(
                A7XX, i, .color_format = hw_fmt, .color_tile_mode = tile,
                .color_swap = eff_sw, .losslesscompen = is_ubwc);
            const auto pitch = A6XX_RB_MRT_PITCH(i, .rb_mrt_pitch = att.stride_bytes);
            const uint32_t arr_pitch = is_ubwc
                ? ubwc.pixel_layer_size
                : (att.array_pitch_bytes ? att.array_pitch_bytes : (att.stride_bytes * att.height));
            const auto apitch = A6XX_RB_MRT_ARRAY_PITCH(i, .rb_mrt_array_pitch = arr_pitch);
            const auto base = pack_A6XX_RB_MRT_BASE(i, {.qword = pixel_va});
            const auto gmem = A6XX_RB_MRT_BASE_GMEM(i, .dword = plan.color_gmem_offset[i]);
            // Mesa fd6_view.cc:555-558 & tu_clear_blit.cc:2063-2066 (#240.1):
            // SP_PS_MRT_REG must set .color_sint / .color_uint on pure integer MRTs.
            const auto sp_mrt = A6XX_SP_PS_MRT_REG(
                i,
                .color_format = hw_fmt,
                .color_sint = is_gmem_pure_sint_format(att.pixel_format),
                .color_uint = is_gmem_pure_uint_format(att.pixel_format),
            );
            const auto cflag_addr = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, {.qword = is_ubwc ? c_flag_va : 0u});
            const auto cflag_pitch = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(
                i, .dword = is_ubwc ? ubwc.flag_pitch_reg_val : 0u);

            push_bunch(info.reg, static_cast<uint32_t>(info.value));
            push_bunch(pitch.reg, static_cast<uint32_t>(pitch.value));
            push_bunch(apitch.reg, static_cast<uint32_t>(apitch.value));
            push_bunch(base.reg, static_cast<uint32_t>(base.value & 0xFFFFFFFFu));
            push_bunch(base.reg + 1, static_cast<uint32_t>((base.value >> 32u) & 0xFFFFFFFFu));
            push_bunch(gmem.reg, static_cast<uint32_t>(gmem.value));
            push_bunch(sp_mrt.reg, static_cast<uint32_t>(sp_mrt.value));
            push_bunch(cflag_addr.reg, static_cast<uint32_t>(cflag_addr.value & 0xFFFFFFFFu));
            push_bunch(cflag_addr.reg + 1, static_cast<uint32_t>((cflag_addr.value >> 32u) & 0xFFFFFFFFu));
            push_bunch(cflag_pitch.reg, static_cast<uint32_t>(cflag_pitch.value));
        } else {
            // Explicitly clear unused/sparse MRTs & color UBWC flag regs (tu6_emit_mrt:892-918, #225.2).
            const auto info = RB_MRT_BUF_INFO(A7XX, i, .dword = 0u);
            const auto gmem = A6XX_RB_MRT_BASE_GMEM(i, .dword = 0u);
            const auto sp_mrt = A6XX_SP_PS_MRT_REG(i, .dword = 0u);
            const auto cflag_addr = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, {.qword = 0u});
            const auto cflag_pitch = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(i, .dword = 0u);
            push_bunch(info.reg, static_cast<uint32_t>(info.value));
            push_bunch(gmem.reg, static_cast<uint32_t>(gmem.value));
            push_bunch(sp_mrt.reg, static_cast<uint32_t>(sp_mrt.value));
            push_bunch(cflag_addr.reg, 0u);
            push_bunch(cflag_addr.reg + 1, 0u);
            push_bunch(cflag_pitch.reg, 0u);
        }
    }
    const auto lrz_mrt0 = GRAS_LRZ_MRT_BUFFER_INFO_0(A7XX, .color_format = mrt0_hw_fmt);
    push_bunch(lrz_mrt0.reg, static_cast<uint32_t>(lrz_mrt0.value));

    st = writer.emit_context_reg_bunch(bunch, bunch_n);
    if (st != NM_EMIT_OK) return st;

    // Program Depth/Stencil buffer via PKT4 (golden Turnip 280/280 PKT4, 0 CRB).
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (has_sep_stencil && (!sep_stencil || is_s8_only)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const bool ds_embedded_stencil = is_s8_only || (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8);
        const bool has_stencil = ds_embedded_stencil || has_sep_stencil;
        const auto dfmt = map_gmem_depth_format(ds.pixel_format);
        const bool is_ubwc = (!is_s8_only && ds.layout == NM_LAYOUT_UBWC_4 && ds.va != 0);
        const bool is_tiled63 = (!is_ubwc && ds.layout == NM_LAYOUT_TILED_6_3 && ds.va != 0);
        NmA740Ubwc4Layout ubwc{};
        NmA740Tiled63Layout tiled{};
        uint64_t ds_ubwc_pva = ds.va, ds_ubwc_fva = 0ULL;
        if (is_ubwc) {
            st = nm_a740_resolve_att_ubwc4(&ds, samples, &ds_ubwc_pva, &ds_ubwc_fva, &ubwc);
            if (st != NM_EMIT_OK) return st;
        } else if (is_tiled63) {
            st = nm_a740_validate_tiled63_surface(
                ds.va, ds.size_bytes, 0u /* check_size=0 for transient partial BOs */,
                ds.width, ds.height, ds.stride_bytes,
                ds.pixel_format, samples, 1u, &tiled);
            if (st != NM_EMIT_OK) return st;
        }

        if (is_s8_only) {
            // Standalone STENCIL8 (253): exact Mesa Turnip (tu_util.h:378, tu_cmd_buffer.cc:780-841,
            // fd6_gmem.cc:150-163) — A740 HW implements S8 as DEPTH6_32 + TILE6_3 on RB/GRAS depth
            // registers paired with separate TILE6_3 stencil plane (with depth test/write disabled).
            const uint64_t st_va = is_tiled63 ? ds.va : 0ULL;
            const uint32_t st_pitch_val = is_tiled63 ? tiled.pixel_pitch : 0u;
            const uint32_t st_apitch_val = is_tiled63 ? tiled.layer_size : 0u;

            const auto dinfo = RB_DEPTH_BUFFER_INFO(
                A7XX, .depth_format = DEPTH6_32, .tilemode = TILE6_3, .losslesscompen = false);
            const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(A7XX, .depth_format = DEPTH6_32);
            const auto dpitch = A6XX_RB_DEPTH_BUFFER_PITCH(.rb_depth_buffer_pitch = st_pitch_val);
            const auto dapitch = A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(.rb_depth_buffer_array_pitch = st_apitch_val);
            const auto dbase = pack_A6XX_RB_DEPTH_BUFFER_BASE({.qword = st_va});
            const auto dgmem = A6XX_RB_DEPTH_GMEM_BASE(.dword = plan.stencil_gmem_offset);
            const auto dflag_base = pack_A6XX_RB_DEPTH_FLAG_BUFFER_BASE({.qword = 0u});
            st = writer.emit_reg32(gras_dinfo);
            if (st != NM_EMIT_OK) return st;
            const uint32_t d_regs[6] = {
                static_cast<uint32_t>(dinfo.value),
                static_cast<uint32_t>(dpitch.value),
                static_cast<uint32_t>(dapitch.value),
                static_cast<uint32_t>(dbase.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((dbase.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(dgmem.value),
            };
            st = writer.emit_pkt4(dinfo.reg, d_regs, 6);
            if (st != NM_EMIT_OK) return st;
            const uint32_t df_zero[3] = {0u, 0u, 0u};
            st = writer.emit_pkt4(dflag_base.reg, df_zero, 3);
            if (st != NM_EMIT_OK) return st;

            const auto st_info = RB_STENCIL_BUFFER_INFO(
                A7XX, .separate_stencil = true, .tilemode = TILE6_3);
            const auto st_pitch = A6XX_RB_STENCIL_BUFFER_PITCH(.rb_stencil_buffer_pitch = st_pitch_val);
            const auto st_apitch = A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(.rb_stencil_buffer_array_pitch = st_apitch_val);
            const auto st_base = pack_A6XX_RB_STENCIL_BUFFER_BASE({.qword = st_va});
            const auto st_gmem = A6XX_RB_STENCIL_GMEM_BASE(.dword = plan.stencil_gmem_offset);
            const uint32_t st_regs[6] = {
                static_cast<uint32_t>(st_info.value),
                static_cast<uint32_t>(st_pitch.value),
                static_cast<uint32_t>(st_apitch.value),
                static_cast<uint32_t>(st_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((st_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(st_gmem.value),
            };
            return writer.emit_pkt4(st_info.reg, st_regs, 6);
        }

        // Mesa tu_cmd_buffer.cc:798 & fd6_layout.c:158,163 (#228.2): active RB_DEPTH_BUFFER_INFO
        // ALWAYS uses TILE6_3 on Adreno 740 HW (TILE6_LINEAR D/S is unsupported).
        const auto dtile = TILE6_3;
        const uint64_t flag_va = is_ubwc ? ds_ubwc_fva : 0ULL;
        const uint64_t pixel_va = is_ubwc ? ds_ubwc_pva : ds.va;
        const auto dinfo = RB_DEPTH_BUFFER_INFO(
            A7XX, .depth_format = dfmt, .tilemode = dtile, .losslesscompen = is_ubwc);
        const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(A7XX, .depth_format = dfmt);
        const auto dpitch = A6XX_RB_DEPTH_BUFFER_PITCH(.rb_depth_buffer_pitch = ds.stride_bytes);
        const uint32_t darr = is_ubwc
            ? ubwc.pixel_layer_size
            : (is_tiled63
                ? tiled.layer_size
                : (ds.array_pitch_bytes ? ds.array_pitch_bytes : (ds.stride_bytes * ds.height)));
        const auto dapitch = A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(.rb_depth_buffer_array_pitch = darr);
        const auto dbase = pack_A6XX_RB_DEPTH_BUFFER_BASE({.qword = pixel_va});
        const auto dgmem = A6XX_RB_DEPTH_GMEM_BASE(.dword = plan.depth_gmem_offset);
        const auto dflag_base = pack_A6XX_RB_DEPTH_FLAG_BUFFER_BASE({.qword = flag_va});
        const auto dflag_pitch = A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
            .dword = is_ubwc ? ubwc.flag_pitch_reg_val : 0u);
        st = writer.emit_reg32(gras_dinfo);
        if (st != NM_EMIT_OK) return st;
        // Contiguous PKT4: RB_DEPTH_BUFFER_INFO..RB_DEPTH_GMEM_BASE (0x8872..0x8877).
        const uint32_t d_regs[6] = {
            static_cast<uint32_t>(dinfo.value),
            static_cast<uint32_t>(dpitch.value),
            static_cast<uint32_t>(dapitch.value),
            static_cast<uint32_t>(dbase.value & 0xFFFFFFFFu),
            static_cast<uint32_t>((dbase.value >> 32u) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dgmem.value),
        };
        st = writer.emit_pkt4(dinfo.reg, d_regs, 6);
        if (st != NM_EMIT_OK) return st;
        const uint32_t df_regs[3] = {
            static_cast<uint32_t>(dflag_base.value & 0xFFFFFFFFu),
            static_cast<uint32_t>((dflag_base.value >> 32u) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dflag_pitch.value),
        };
        st = writer.emit_pkt4(dflag_base.reg, df_regs, 3);
        if (st != NM_EMIT_OK) return st;

        if (has_stencil) {
            // Separate stencil plane in GMEM + optional TILE6_3 DDR backing (Mesa tu_cmd_buffer.cc:832-841).
            uint64_t st_va = 0ULL;
            uint32_t st_pitch_val = 0u;
            uint32_t st_apitch_val = 0u;
            if (has_sep_stencil) {
                if (sep_stencil->layout == NM_LAYOUT_TILED_6_3 && sep_stencil->va != 0ULL) {
                    NmA740Tiled63Layout st_base_tiled{};
                    if (nm_a740_validate_tiled63_surface(
                            sep_stencil->va, sep_stencil->size_bytes, 0u,
                            sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                            sep_stencil->pixel_format, samples, 1u, &st_base_tiled) == NM_EMIT_OK) {
                        if (sep_stencil->pixel_format == NM_FMT_STENCIL8) {
                            st_va = sep_stencil->va;
                            st_pitch_val = st_base_tiled.pixel_pitch;
                            st_apitch_val = st_base_tiled.layer_size;
                        } else if (sep_stencil->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                            uint64_t st_off = 0ULL;
                            NmA740Tiled63Layout st_layout{};
                            if (nm_a740_compute_d32s8_stencil_plane(
                                    sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                                    samples, &st_off, &st_layout) == NM_EMIT_OK &&
                                sep_stencil->size_bytes >= st_off + st_layout.layer_size) {
                                st_va = sep_stencil->va + st_off;
                                st_pitch_val = st_layout.pixel_pitch;
                                st_apitch_val = st_base_tiled.layer_size;
                            }
                        }
                    }
                } else if (sep_stencil->layout == NM_LAYOUT_UBWC_4 &&
                           sep_stencil->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 &&
                           sep_stencil->va != 0ULL) {
                    NmA740Ubwc4Layout st_base_ubwc{};
                    uint64_t st_off = 0ULL;
                    NmA740Tiled63Layout st_layout{};
                    if (nm_a740_validate_ubwc4_surface(
                            sep_stencil->va, sep_stencil->size_bytes, 1u,
                            sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                            sep_stencil->pixel_format, samples, 1u, 1u, &st_base_ubwc) == NM_EMIT_OK &&
                        nm_a740_compute_d32s8_stencil_plane_ubwc(
                            sep_stencil->width, sep_stencil->height, samples, &st_off, &st_layout) == NM_EMIT_OK &&
                        sep_stencil->size_bytes >= st_off + st_layout.layer_size) {
                        st_va = sep_stencil->va + st_off;
                        st_pitch_val = st_layout.pixel_pitch;
                        st_apitch_val = st_layout.layer_size;
                    }
                }
            } else if (is_ubwc && ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                uint64_t st_off = 0ULL;
                NmA740Tiled63Layout st_layout{};
                if (nm_a740_compute_d32s8_stencil_plane_ubwc(
                        ds.width, ds.height, samples, &st_off, &st_layout) == NM_EMIT_OK &&
                    ds.size_bytes >= st_off + st_layout.layer_size) {
                    st_va = ds.va + st_off;
                    st_pitch_val = st_layout.pixel_pitch;
                    st_apitch_val = st_layout.layer_size;
                }
            } else if (is_tiled63) {
                uint64_t st_off = 0ULL;
                NmA740Tiled63Layout st_layout{};
                if (nm_a740_compute_d32s8_stencil_plane(
                        ds.width, ds.height, ds.stride_bytes, samples, &st_off, &st_layout) == NM_EMIT_OK &&
                    ds.size_bytes >= st_off + st_layout.layer_size) {
                    st_va = ds.va + st_off;
                    st_pitch_val = st_layout.pixel_pitch;
                    // ubwc_a740.cpp:404-418 interleaves multi-slice D32S8 as [D0 S0][D1 S1],
                    // so slice-to-slice stencil array pitch equals the full slice stride `tiled.layer_size`.
                    st_apitch_val = tiled.layer_size;
                }
            }
            const auto st_info = RB_STENCIL_BUFFER_INFO(
                A7XX, .separate_stencil = true, .tilemode = TILE6_3);
            const auto st_pitch = A6XX_RB_STENCIL_BUFFER_PITCH(.rb_stencil_buffer_pitch = st_pitch_val);
            const auto st_apitch = A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(.rb_stencil_buffer_array_pitch = st_apitch_val);
            const auto st_base = pack_A6XX_RB_STENCIL_BUFFER_BASE({.qword = st_va});
            const auto st_gmem = A6XX_RB_STENCIL_GMEM_BASE(.dword = plan.stencil_gmem_offset);
            // Contiguous PKT4: RB_STENCIL_BUFFER_INFO..RB_STENCIL_GMEM_BASE (0x8881..0x8886).
            const uint32_t st_regs[6] = {
                static_cast<uint32_t>(st_info.value),
                static_cast<uint32_t>(st_pitch.value),
                static_cast<uint32_t>(st_apitch.value),
                static_cast<uint32_t>(st_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((st_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(st_gmem.value),
            };
            return writer.emit_pkt4(st_info.reg, st_regs, 6);
        } else {
            st = writer.emit_reg32(RB_STENCIL_BUFFER_INFO(A7XX, .dword = 0u));
            if (st != NM_EMIT_OK) return st;
            return writer.emit_reg32(A6XX_RB_STENCIL_GMEM_BASE(.dword = 0u));
        }
    } else {
        const auto dinfo = RB_DEPTH_BUFFER_INFO(A7XX, .depth_format = DEPTH6_NONE, .tilemode = TILE6_LINEAR);
        const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(A7XX, .depth_format = DEPTH6_NONE);
        const auto dgmem = A6XX_RB_DEPTH_GMEM_BASE(.dword = 0u);
        const auto dflag_base = pack_A6XX_RB_DEPTH_FLAG_BUFFER_BASE({.qword = 0u});
        st = writer.emit_reg32(dinfo);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(gras_dinfo);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(dgmem);
        if (st != NM_EMIT_OK) return st;
        const uint32_t df_zero[3] = {0u, 0u, 0u};
        st = writer.emit_pkt4(dflag_base.reg, df_zero, 3);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(RB_STENCIL_BUFFER_INFO(A7XX, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
        return writer.emit_reg32(A6XX_RB_STENCIL_GMEM_BASE(.dword = 0u));
    }
}

struct GmemResolveRects {
    struct Rect {
        uint32_t x0, y0, x2, y2;
    };
    Rect mem;
    Rect clr;
};

static bool gmem_resolve_rects(const NmRenderPassBeginPayload &rp,
                               const NmA740GmemTilePlan &plan,
                               const NmA740GmemClipRect *clip,
                               GmemResolveRects &out) {
    if (rp.render_width == 0u || rp.render_height == 0u ||
        plan.resolve_w_aligned == 0u || plan.resolve_h_aligned == 0u) {
        return false;
    }
    if (clip == nullptr) {
        out.mem = {0u, 0u, plan.resolve_w_aligned - 1u, plan.resolve_h_aligned - 1u};
        out.clr = {0u, 0u, rp.render_width - 1u, rp.render_height - 1u};
        return true;
    }
    if (clip->x0 >= clip->x1 || clip->y0 >= clip->y1 ||
        (clip->x0 % NM_A740_GMEM_ALIGN_W) != 0u || (clip->x1 % NM_A740_GMEM_ALIGN_W) != 0u ||
        (clip->y0 % NM_A740_GMEM_ALIGN_H) != 0u || (clip->y1 % NM_A740_GMEM_ALIGN_H) != 0u ||
        clip->x1 > plan.resolve_w_aligned || clip->y1 > plan.resolve_h_aligned ||
        clip->x0 >= rp.render_width || clip->y0 >= rp.render_height) {
        return false;
    }
    out.mem = {clip->x0, clip->y0, clip->x1 - 1u, clip->y1 - 1u};
    out.clr = {clip->x0, clip->y0,
               std::min(clip->x1, rp.render_width) - 1u,
               std::min(clip->y1, rp.render_height) - 1u};
    return true;
}

bool plan_gmem_vsc_pipes(const NmA740GmemTilePlan &plan,
                         NmA740VscPlan &out_vsc,
                         uint32_t vsc_bo_bytes,
                         uint32_t chip_id) {
    out_vsc = {};
    const bool is_a750 = (chip_id == NM_ADRENO750_CHIP_ID);
    const uint32_t min_bo_bytes = is_a750 ? NM_A750_VSC_MIN_BO_BYTES : NM_A740_VSC_MIN_BO_BYTES;
    if (plan.tile_count_x == 0u || plan.tile_count_y == 0u || plan.total_tiles < 2u ||
        vsc_bo_bytes < min_bo_bytes) {
        return false;
    }
    uint32_t prim_pitch = 0u;
    uint32_t draw_pitch = 0u;
    uint32_t prim_offset = 0u;
    uint32_t draw_offset = 0u;
    uint32_t size_offset = 0u;
    if (is_a750) {
        // Adreno 750 fixed 40 MiB/slot layout (1 MiB prim / 256 KiB draw, no dynamic pitch scaling).
        prim_pitch = NM_A750_VSC_PRIM_STRM_PITCH;
        draw_pitch = NM_A750_VSC_DRAW_STRM_PITCH;
        prim_offset = NM_A750_VSC_PRIM_OFFSET;
        draw_offset = NM_A750_VSC_DRAW_OFFSET;
        size_offset = NM_A750_VSC_SIZE_OFFSET;
    } else {
        // Adreno 740: scale per-pipe VSC stream pitches proportionally when NATIVE_METAL_VSC_BO_MB > 8 MiB
        // (default 8 MiB or NM_A740_VSC_MIN_BO_BYTES gives scale=1 -> bit-exact 128 KiB / 64 KiB layout).
        uint32_t scale = vsc_bo_bytes / (8u * 1024u * 1024u);
        if (scale < 1u) scale = 1u;
        if (scale > 8u) scale = 8u;
        prim_pitch = NM_A740_VSC_PRIM_STRM_PITCH * scale;
        draw_pitch = NM_A740_VSC_DRAW_STRM_PITCH * scale;
        prim_offset = 0u;
        draw_offset = NM_A740_VSC_MAX_PIPES * prim_pitch;
        size_offset = draw_offset + NM_A740_VSC_MAX_PIPES * draw_pitch;
        if (size_offset + 0x2000u > vsc_bo_bytes) {
            return false;
        }
    }
    uint32_t pipe_w = 1u;
    uint32_t pipe_h = 1u;
    uint32_t pipe_cnt_x = plan.tile_count_x;
    uint32_t pipe_cnt_y = plan.tile_count_y;
    while (pipe_cnt_x * pipe_cnt_y > NM_A740_VSC_MAX_PIPES) {
        if (pipe_w < pipe_h) {
            pipe_w += 1u;
            pipe_cnt_x = (plan.tile_count_x + pipe_w - 1u) / pipe_w;
        } else {
            pipe_h += 1u;
            pipe_cnt_y = (plan.tile_count_y + pipe_h - 1u) / pipe_h;
        }
        if (pipe_w * pipe_h > 32u) {
            return false;
        }
    }
    const uint32_t used_pipes = pipe_cnt_x * pipe_cnt_y;
    if (used_pipes == 0u || used_pipes > NM_A740_VSC_MAX_PIPES || (pipe_w * pipe_h) > 32u) {
        return false;
    }
    const uint32_t last_w = ((plan.tile_count_x - 1u) % pipe_w) + 1u;
    const uint32_t last_h = ((plan.tile_count_y - 1u) % pipe_h) + 1u;
    for (uint32_t py = 0u; py < pipe_cnt_y; ++py) {
        for (uint32_t px = 0u; px < pipe_cnt_x; ++px) {
            const uint32_t n = py * pipe_cnt_x + px;
            const uint32_t x0 = px * pipe_w;
            const uint32_t y0 = py * pipe_h;
            const uint32_t w = (px + 1u == pipe_cnt_x) ? last_w : pipe_w;
            const uint32_t h = (py + 1u == pipe_cnt_y) ? last_h : pipe_h;
            if (x0 >= 1024u || y0 >= 1024u || w >= 64u || h >= 64u) {
                return false;
            }
            const auto pc = A6XX_VSC_PIPE_CONFIG_REG(n, .x = x0, .y = y0, .w = w, .h = h);
            out_vsc.pipe_config[n] = static_cast<uint32_t>(pc.value);
            out_vsc.pipe_sizes[n] = CP_SET_BIN_DATA5_0_VSC_SIZE(w * h);
        }
    }
    out_vsc.pipe_w = pipe_w;
    out_vsc.pipe_h = pipe_h;
    out_vsc.pipe_count_x = pipe_cnt_x;
    out_vsc.pipe_count_y = pipe_cnt_y;
    out_vsc.used_pipes = used_pipes;
    out_vsc.prim_strm_pitch = prim_pitch;
    out_vsc.draw_strm_pitch = draw_pitch;
    out_vsc.prim_offset = prim_offset;
    out_vsc.draw_offset = draw_offset;
    out_vsc.size_offset = size_offset;
    return true;
}

NmEmitStatus emit_gmem_vsc_pseudo_regs(IbWriter &writer, uint64_t vsc_bo_va, const NmA740VscPlan *vsc) {
    if (vsc_bo_va == 0ULL) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const bool a750 = writer.is_a750();
    const uint32_t prim_off = (vsc && vsc->prim_strm_pitch)
        ? vsc->prim_offset
        : (a750 ? NM_A750_VSC_PRIM_OFFSET : NM_A740_VSC_PRIM_OFFSET);
    const uint32_t draw_off = (vsc && vsc->prim_strm_pitch)
        ? vsc->draw_offset
        : (a750 ? NM_A750_VSC_DRAW_OFFSET : NM_A740_VSC_DRAW_OFFSET);
    const uint32_t size_off = (vsc && vsc->size_offset)
        ? vsc->size_offset
        : (a750 ? NM_A750_VSC_SIZE_OFFSET : NM_A740_VSC_SIZE_OFFSET);
    const uint64_t prim_base = vsc_bo_va + prim_off;
    const uint64_t draw_base = vsc_bo_va + draw_off;
    const uint64_t size_base = vsc_bo_va + size_off;
    const uint32_t pseudo_pkt[9] = {
        A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_DRAW_BASE),
        static_cast<uint32_t>(draw_base & 0xFFFFFFFFu),
        static_cast<uint32_t>((draw_base >> 32u) & 0xFFFFFFFFu),
        A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_SIZE_BASE),
        static_cast<uint32_t>(size_base & 0xFFFFFFFFu),
        static_cast<uint32_t>((size_base >> 32u) & 0xFFFFFFFFu),
        A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_PRIM_BASE),
        static_cast<uint32_t>(prim_base & 0xFFFFFFFFu),
        static_cast<uint32_t>((prim_base >> 32u) & 0xFFFFFFFFu),
    };
    return writer.emit_pkt7(CP_SET_PSEUDO_REG, pseudo_pkt, 9);
}

NmEmitStatus emit_gmem_binning_pass_begin(IbWriter &writer,
                                          const NmRenderPassBeginPayload &rp,
                                          const NmA740GmemTilePlan &plan,
                                          const NmA740VscPlan &vsc,
                                          uint64_t vsc_bo_va) {
    if (vsc_bo_va == 0ULL || vsc.used_pipes == 0u || rp.render_width == 0u || rp.render_height == 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const bool a750 = writer.is_a750();
    const uint32_t prim_pitch = vsc.prim_strm_pitch
        ? vsc.prim_strm_pitch
        : (a750 ? NM_A750_VSC_PRIM_STRM_PITCH : NM_A740_VSC_PRIM_STRM_PITCH);
    const uint32_t draw_pitch = vsc.draw_strm_pitch
        ? vsc.draw_strm_pitch
        : (a750 ? NM_A750_VSC_DRAW_STRM_PITCH : NM_A740_VSC_DRAW_STRM_PITCH);
    if (prim_pitch <= NM_A740_VSC_PAD_BYTES || draw_pitch <= NM_A740_VSC_PAD_BYTES) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    // 1. Program A7XX VSC pseudo-registers (Mesa tu_cmd_buffer.cc:295-303).
    NmEmitStatus st = emit_gmem_vsc_pseudo_regs(writer, vsc_bo_va, &vsc);
    if (st != NM_EMIT_OK) return st;

    // 2. Configure BINNING_PASS bin size & full-framebuffer scissor (Mesa fd6_gmem.cc:1013-1035,1254-1261).
    st = writer.emit_reg32(VPC_SO_OVERRIDE(A7XX, .disable = false));
    if (st != NM_EMIT_OK) return st;

    const auto gras_bin = GRAS_SC_BIN_CNTL(
        A7XX,
        .binw = plan.bin_w,
        .binh = plan.bin_h,
        .render_mode = BINNING_PASS,
        .buffers_location = BUFFERS_IN_GMEM,
        .lrz_feedback_zmode_mask = LRZ_FEEDBACK_EARLY_Z_LATE_Z,
    );
    const auto rb_cntl = RB_CNTL(
        A7XX,
        .binw = plan.bin_w,
        .binh = plan.bin_h,
        .render_mode = BINNING_PASS,
        .buffers_location = BUFFERS_IN_GMEM,
        .lrz_feedback_zmode_mask = LRZ_FEEDBACK_EARLY_Z_LATE_Z,
    );
    const auto res_cntl3 = RB_RESOLVE_CNTL_3(A7XX, .binw = plan.bin_w, .binh = plan.bin_h);
    st = writer.emit_reg32(gras_bin);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(rb_cntl);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(res_cntl3);
    if (st != NM_EMIT_OK) return st;

    const uint32_t wx2 = std::min<uint32_t>(rp.render_width, 16384u) - 1u;
    const uint32_t wy2 = std::min<uint32_t>(rp.render_height, 16384u) - 1u;
    const auto win_tl = GRAS_SC_WINDOW_SCISSOR_TL(A7XX, .x = 0, .y = 0);
    const auto win_br = GRAS_SC_WINDOW_SCISSOR_BR(A7XX, .x = wx2, .y = wy2);
    const auto a2d_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = 0, .y = 0);
    const auto a2d_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = wx2, .y = wy2);
    const uint32_t win_sc[2] = {static_cast<uint32_t>(win_tl.value), static_cast<uint32_t>(win_br.value)};
    const uint32_t a2d_sc[2] = {static_cast<uint32_t>(a2d_tl.value), static_cast<uint32_t>(a2d_br.value)};
    st = writer.emit_pkt4(win_tl.reg, win_sc, 2);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt4(a2d_tl.reg, a2d_sc, 2);
    if (st != NM_EMIT_OK) return st;

    const uint32_t m_vis = pack_marker(RM6_BIN_VISIBILITY, false);
    st = writer.emit_pkt7(CP_SET_MARKER, &m_vis, 1);
    if (st != NM_EMIT_OK) return st;

    const uint32_t one = 1u;
    st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &one, 1);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_SET_MODE, &one, 1);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_VFD_RENDER_MODE(.render_mode = BINNING_PASS));
    if (st != NM_EMIT_OK) return st;

    // 3. Emit VSC pipe table & stream strides/lengths (Mesa tu_cmd_buffer.cc:2621-2642).
    st = writer.emit_reg32(VSC_BIN_SIZE(A7XX, .binw = plan.bin_w, .binh = plan.bin_h));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_EXPANDED_BIN_CNTL(.nx = plan.tile_count_x, .ny = plan.tile_count_y));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt4(REG_A6XX_VSC_PIPE_CONFIG_REG(0), vsc.pipe_config, NM_A740_VSC_MAX_PIPES);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_PIPE_DATA_PRIM_STRIDE(.dword = prim_pitch));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_PIPE_DATA_PRIM_LENGTH(.dword = prim_pitch - NM_A740_VSC_PAD_BYTES));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_PIPE_DATA_DRAW_STRIDE(.dword = draw_pitch));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_PIPE_DATA_DRAW_LENGTH(.dword = draw_pitch - NM_A740_VSC_PAD_BYTES));
    if (st != NM_EMIT_OK) return st;
    // REG_A7XX_VSC_UNKNOWN_0D08 (0x0d08): Mesa tu_cmd_buffer.cc:2835 clears to 0 on A7XX.
    const uint32_t vsc_0d08_zero = 0u;
    st = writer.emit_pkt4(0x0d08u, &vsc_0d08_zero, 1u);
    if (st != NM_EMIT_OK) return st;

    // Disable FS execution & FS early preamble before VSC_BINNING_START so BINNING_PASS
    // never runs stale/cross-process FS preambles against unprogrammed SP_GFX_BINDLESS_BASE[1].
    // The texture state load of a framebuffer-fetch draw (SB6_FS_TEX) in an earlier pass stays queued until FS_STATE is written. It has to be
    // cleared before the FS is switched off: left queued, it corrupts the varyings of the tiles that follow.
    if (!writer.is_a750()) {
        st = writer.emit_reg32(SP_UPDATE_CNTL(A7XX, .fs_state = true));
        if (st != NM_EMIT_OK) return st;
    }
    st = writer.emit_reg32(A6XX_SP_PS_CNTL_0(.dword = 0u));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_SP_PS_CONFIG(.enabled = false));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(SP_PS_CONST_CONFIG(A7XX, .constlen = 4u, .enabled = false));
    if (st != NM_EMIT_OK) return st;

    st = emit_event_write7(writer, VSC_BINNING_START);
    if (st != NM_EMIT_OK) return st;

    const auto rb_wo = A6XX_RB_WINDOW_OFFSET(.x = 0, .y = 0);
    const auto tpl_wo = A6XX_TPL1_WINDOW_OFFSET(.x = 0, .y = 0);
    const std::pair<uint32_t, uint32_t> bin_wo[2] = {
        {rb_wo.reg, static_cast<uint32_t>(rb_wo.value)},
        {tpl_wo.reg, static_cast<uint32_t>(tpl_wo.value)},
    };
    return writer.emit_context_reg_bunch(bin_wo, 2);
}

NmEmitStatus emit_gmem_binning_pass_end(IbWriter &writer, uint64_t vsc_bo_va,
                                        bool flush_lrz, const NmA740VscPlan *vsc,
                                        bool concurrent_bin) {
    if (vsc_bo_va == 0ULL) return NM_EMIT_ERR_INVALID_ARGUMENT;

    // 1. Disable draw-state groups so Tile #0 re-binds fresh full VS+FS state (Mesa fd6_gmem.cc:1044).
    const uint32_t dis_ds[3] = {
        static_cast<uint32_t>(CP_SET_DRAW_STATE__0(0, .count = 0, .disable_all_groups = true, .group_id = 0).value),
        0u,
        0u,
    };
    NmEmitStatus st = writer.emit_pkt7(CP_SET_DRAW_STATE, dis_ds, 3);
    if (st != NM_EMIT_OK) return st;

    // 2. Finish VSC stream generation and flush UCHE (+ LRZ cache when active) -> RAM
    //    so CP reads visibility streams and BR tiles see binning-populated LRZ (Mesa tu_lrz.cc:592).
    if (flush_lrz) {
        st = emit_event_write7(writer, LRZ_FLUSH_INVALIDATE);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_event_write7(writer, VSC_BINNING_END);
    if (st != NM_EMIT_OK) return st;
    st = emit_event_write7(writer, CACHE_CLEAN);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
    if (st != NM_EMIT_OK) return st;

    // 3. Adreno 740 non-concurrent-binning: Mesa Turnip emit_vsc_overflow_test
    //    (tu_cmd_buffer.cc:2645-2675, 2814). Record per-pipe draw/prim stream overflow into
    //    vsc_bo + state_offset + 0x100/0x104 so the host driver can grow stream pitches cleanly.
    //    Adreno 750 uses fixed 40 MiB/slot VSC streams and skips this overflow test.
    if (!writer.is_a750() && !concurrent_bin && vsc != nullptr && vsc->used_pipes > 0u) {
        static const bool sDisableOverflowTest = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_VSC_OVERFLOW_TEST");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        if (!sDisableOverflowTest) {
            const uint32_t draw_pitch = vsc->draw_strm_pitch ? vsc->draw_strm_pitch : NM_A740_VSC_DRAW_STRM_PITCH;
            const uint32_t prim_pitch = vsc->prim_strm_pitch ? vsc->prim_strm_pitch : NM_A740_VSC_PRIM_STRM_PITCH;
            const uint32_t state_off = vsc->size_offset ? (vsc->size_offset + 0x1000u) : NM_A740_VSC_STATE_OFFSET;
            const uint64_t draw_ovf_va = vsc_bo_va + static_cast<uint64_t>(state_off) + 0x100ULL;
            const uint64_t prim_ovf_va = vsc_bo_va + static_cast<uint64_t>(state_off) + 0x104ULL;
            const uint32_t cw0 = CP_COND_WRITE5_0_FUNCTION(WRITE_GE) | CP_COND_WRITE5_0_WRITE_MEMORY;
            for (uint32_t i = 0u; i < vsc->used_pipes; ++i) {
                const uint32_t draw_pkt[8] = {
                    cw0,
                    REG_A6XX_VSC_PIPE_DATA_DRAW_SIZE(i),
                    0u,
                    draw_pitch - NM_A740_VSC_PAD_BYTES,
                    0xFFFFFFFFu,
                    static_cast<uint32_t>(draw_ovf_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((draw_ovf_va >> 32u) & 0xFFFFFFFFu),
                    draw_pitch,
                };
                st = writer.emit_pkt7(CP_COND_WRITE5, draw_pkt, 8);
                if (st != NM_EMIT_OK) return st;

                const uint32_t prim_pkt[8] = {
                    cw0,
                    REG_A6XX_VSC_PIPE_DATA_PRIM_SIZE(i),
                    0u,
                    prim_pitch - NM_A740_VSC_PAD_BYTES,
                    0xFFFFFFFFu,
                    static_cast<uint32_t>(prim_ovf_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((prim_ovf_va >> 32u) & 0xFFFFFFFFu),
                    prim_pitch,
                };
                st = writer.emit_pkt7(CP_COND_WRITE5, prim_pkt, 8);
                if (st != NM_EMIT_OK) return st;
            }
            st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
    }

    const uint32_t zero = 0u;
    st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &zero, 1);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_SET_MODE, &zero, 1);
    if (st != NM_EMIT_OK) return st;

    // Mesa tu_cmd_buffer.cc:3882-3943 (all a7xx): snapshot VSC_CHANNEL_VISIBILITY(0..31)
    // to VSC state memory and load it into CP scratch memory so per-tile CP_REG_TEST
    // (SOURCE_SCRATCH_MEM) can skip empty tiles safely across Level-1 preemption.
    {
        const uint32_t state_off = (vsc && vsc->size_offset)
            ? (vsc->size_offset + 0x1000u)
            : (writer.is_a750() ? NM_A750_VSC_STATE_OFFSET : NM_A740_VSC_STATE_OFFSET);
        const uint64_t vsc_state_va = vsc_bo_va + state_off;
        const uint32_t reg2mem[3] = {
            CP_REG_TO_MEM_0_REG(REG_A6XX_VSC_CHANNEL_VISIBILITY(0)) |
                CP_REG_TO_MEM_0_CNT(NM_A740_VSC_MAX_PIPES),
            static_cast<uint32_t>(vsc_state_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((vsc_state_va >> 32u) & 0xFFFFFFFFu),
        };
        st = writer.emit_pkt7(CP_REG_TO_MEM, reg2mem, 3);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
        if (st != NM_EMIT_OK) return st;

        if (concurrent_bin) {
            // Exact Mesa Turnip (tu_cmd_buffer.cc:3658-3694):
            // Finish BV pass (INC_BV_COUNT + RM7_BIN_VISIBILITY_END), switch to BR, wait for BV,
            // program BR's VSC pseudo-regs to this pass's VSC slot, load VSC state into BR scratch
            // memory, and invalidate BR's LRZ cache if BV populated LRZ!
            st = writer.emit_reg32(VPC_SO_OVERRIDE(A7XX, .disable = true));
            if (st != NM_EMIT_OK) return st;
            const uint32_t inc_bv =
                static_cast<uint32_t>(CP_EVENT_WRITE7_0(
                    .event = DUMMY_EVENT,
                    .write_src = EV_WRITE_USER_32B,
                    .write_dst = EV_DST_RAM).value) |
                CP_EVENT_WRITE7_0_INC_BV_COUNT;
            st = writer.emit_pkt7(CP_EVENT_WRITE7, &inc_bv, 1);
            if (st != NM_EMIT_OK) return st;
            const uint32_t m_vis_end = pack_marker(RM7_BIN_VISIBILITY_END, false);
            st = writer.emit_pkt7(CP_SET_MARKER, &m_vis_end, 1);
            if (st != NM_EMIT_OK) return st;

            const uint32_t br_thr = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR);
            st = writer.emit_pkt7(CP_THREAD_CONTROL, &br_thr, 1);
            if (st != NM_EMIT_OK) return st;
            const uint32_t wait_bv = CP_BV_BR_COUNT_OPS_0_OP(PIPE_BR_WAIT_FOR_BV);
            st = writer.emit_pkt7(CP_BV_BR_COUNT_OPS, &wait_bv, 1);
            if (st != NM_EMIT_OK) return st;
            st = emit_gmem_vsc_pseudo_regs(writer, vsc_bo_va, vsc);
            if (st != NM_EMIT_OK) return st;
        }

        const uint32_t mem2scratch[4] = {
            NM_A740_VSC_MAX_PIPES,
            0u,
            static_cast<uint32_t>(vsc_state_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((vsc_state_va >> 32u) & 0xFFFFFFFFu),
        };
        st = writer.emit_pkt7(CP_MEM_TO_SCRATCH_MEM, mem2scratch, 4);
        if (st != NM_EMIT_OK) return st;

        if (concurrent_bin && flush_lrz) {
            // BV flushed its LRZ cache to RAM; invalidate BR's separate LRZ cache so tiles
            // read BV's fresh LRZ blocks rather than any older cached lines.
            st = emit_event_write7(writer, LRZ_CACHE_INVALIDATE);
            if (st != NM_EMIT_OK) return st;
        }
    }

    // Non-concurrent BR binning (CONCURRENT_BIN_DISABLE): do NOT emit BV-only RM7_BIN_VISIBILITY_END
    // (Mesa tu_cmd_buffer.cc:3672 notes RM7_BIN_VISIBILITY_END is BV-only).
    return writer.emit_reg32(VPC_SO_OVERRIDE(A7XX, .disable = true));
}

NmEmitStatus emit_gmem_concurrent_br_done(IbWriter &writer) {
    // Mesa tu_cmd_buffer.cc:3798-3800: signal that BR finished reading this pass's VSC slot.
    const uint32_t inc_br =
        static_cast<uint32_t>(CP_EVENT_WRITE7_0(
            .event = DUMMY_EVENT,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM).value) |
        CP_EVENT_WRITE7_0_INC_BR_COUNT;
    return writer.emit_pkt7(CP_EVENT_WRITE7, &inc_br, 1);
}

NmEmitStatus emit_gmem_tile_begin(IbWriter &writer,
                                  const NmRenderPassBeginPayload &rp,
                                  const NmA740GmemTilePlan &plan,
                                  uint32_t tx,
                                  uint32_t ty,
                                  uint32_t dynamic_reset_mask,
                                  uint32_t fb_fetch_desc_off,
                                  uint32_t fb_fetch_tex_count,
                                  bool emit_fb_fetch_load,
                                  const NmA740GmemClipRect *clip,
                                  const NmA740VscPlan *vsc,
                                  bool disable_sample_counter,
                                  const NmRenderPassAttachmentDesc *sep_stencil,
                                  bool skip_fb_tile_begin_sync,
                                  bool emit_a2d_scissor,
                                  NmGmemTileCondSkip *partial_cond_skip) {
    BarrierOriginScope origin(writer, NmBarrierOrigin::GmemPass);
    GmemResolveRects rects{};
    if (!gmem_resolve_rects(rp, plan, clip, rects)) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const auto &mem = rects.mem;
    const auto &clr = rects.clr;

    // 1. RM6_BIN_RENDER_START | USES_GMEM (tu6_emit_tile_select:1601).
    const uint32_t m_start = pack_marker(RM6_BIN_RENDER_START, true);
    NmEmitStatus st = writer.emit_pkt7(CP_SET_MARKER, &m_start, 1);
    if (st != NM_EMIT_OK) return st;

    // 2. Bin size + GMEM buffer location + VFD rendering pass (tu6_emit_bin_size:960-1005,
    //    tu6_emit_tile_select:1657-1685).
    //    Mesa Turnip emits bin/cntl/scissor regs via PKT4 (never CRB) and uses the full
    //    tile extents (clamped to MAX_VIEWPORT_SIZE) for GRAS_SC/A2D window scissors.
    const uint32_t x1 = tx * plan.bin_w;
    const uint32_t y1 = ty * plan.bin_h;
    const uint32_t x2 = std::min<uint32_t>(x1 + plan.bin_w, 16384u) - 1u;
    const uint32_t y2 = std::min<uint32_t>(y1 + plan.bin_h, 16384u) - 1u;

    // Match Mesa Turnip tu6_emit_bin_size_gmem (tu_cmd_buffer.cc:1549-1553):
    // enable LRZ feedback for both EARLY_Z and EARLY_Z_LATE_Z when HW binning (VSC) is active.
    const auto gmem_lrz_feedback_mask =
        (vsc != nullptr) ? LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z : LRZ_FEEDBACK_EARLY_Z_LATE_Z;
    const auto gras_bin = GRAS_SC_BIN_CNTL(
        A7XX,
        .binw = plan.bin_w,
        .binh = plan.bin_h,
        .render_mode = RENDERING_PASS,
        .buffers_location = BUFFERS_IN_GMEM,
        .lrz_feedback_zmode_mask = gmem_lrz_feedback_mask,
    );
    const auto rb_cntl = RB_CNTL(
        A7XX,
        .binw = plan.bin_w,
        .binh = plan.bin_h,
        .render_mode = RENDERING_PASS,
        .buffers_location = BUFFERS_IN_GMEM,
        .lrz_feedback_zmode_mask = gmem_lrz_feedback_mask,
    );
    const auto res_cntl3 = RB_RESOLVE_CNTL_3(A7XX, .binw = plan.bin_w, .binh = plan.bin_h);
    const auto vfd_mode = A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS);

    const auto win_tl = GRAS_SC_WINDOW_SCISSOR_TL(A7XX, .x = x1, .y = y1);
    const auto win_br = GRAS_SC_WINDOW_SCISSOR_BR(A7XX, .x = x2, .y = y2);
    const auto a2d_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = x1, .y = y1);
    const auto a2d_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = x2, .y = y2);

    const auto rb_wo = A6XX_RB_WINDOW_OFFSET(.x = x1, .y = y1);
    const auto rbr_wo = A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = x1, .y = y1);
    const auto sp_wo = SP_WINDOW_OFFSET(A7XX, .x = x1, .y = y1);
    const auto tpl_wo = A6XX_TPL1_WINDOW_OFFSET(.x = x1, .y = y1);
    const auto tpla_wo = TPL1_A2D_WINDOW_OFFSET(A7XX, .x = x1, .y = y1);

    st = writer.emit_reg32(gras_bin);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(rb_cntl);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(res_cntl3);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(vfd_mode);
    if (st != NM_EMIT_OK) return st;

    const uint32_t win_scissor[2] = {
        static_cast<uint32_t>(win_tl.value),
        static_cast<uint32_t>(win_br.value),
    };
    st = writer.emit_pkt4(win_tl.reg, win_scissor, 2);
    if (st != NM_EMIT_OK) return st;

    // GRAS_A2D_SCISSOR_{TL,BR} (0x840a..0x840b) are A2D non-context regs (bit 10 set) — MUST use PKT4,
    // NEVER CP_CONTEXT_REG_BUNCH (Mesa tu_cmd_buffer.cc:1140-1142; faults CP protected mode on A740!).
    // Only emit when this GMEM pass actually performs A2D cp_blit stores/resolves so non-context
    // writes never stall A750 CONCURRENT_RESOLVE_MODE_2 across tiles!
    if (emit_a2d_scissor) {
        const uint32_t a2d_scissor[2] = {
            static_cast<uint32_t>(a2d_tl.value),
            static_cast<uint32_t>(a2d_br.value),
        };
        st = writer.emit_pkt4(a2d_tl.reg, a2d_scissor, 2);
        if (st != NM_EMIT_OK) return st;
    }

    // tu6_emit_window_offset (tu_cmd_buffer.cc:1150-1158): 5-reg CRB for window offsets only.
    const std::pair<uint32_t, uint32_t> win_offsets[5] = {
        {rb_wo.reg, static_cast<uint32_t>(rb_wo.value)},
        {rbr_wo.reg, static_cast<uint32_t>(rbr_wo.value)},
        {sp_wo.reg, static_cast<uint32_t>(sp_wo.value)},
        {tpl_wo.reg, static_cast<uint32_t>(tpl_wo.value)},
        {tpla_wo.reg, static_cast<uint32_t>(tpla_wo.value)},
    };
    st = writer.emit_context_reg_bunch(win_offsets, 5);
    if (st != NM_EMIT_OK) return st;

    auto emit_vsc_tile_select = [&]() -> NmEmitStatus {
        const uint32_t px = tx / vsc->pipe_w;
        const uint32_t py = ty / vsc->pipe_h;
        const uint32_t pipe = py * vsc->pipe_count_x + px;
        const uint32_t local_x = tx % vsc->pipe_w;
        const uint32_t local_y = ty % vsc->pipe_h;
        const uint32_t last_w = ((plan.tile_count_x - 1u) % vsc->pipe_w) + 1u;
        const uint32_t pw = (px + 1u == vsc->pipe_count_x) ? last_w : vsc->pipe_w;
        const uint32_t slot = local_y * pw + local_x;
        const uint32_t slot_mask = 1u << slot;

        NmEmitStatus vst = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
        if (vst != NM_EMIT_OK) return vst;
        const uint32_t mode0_vsc = 0u;
        vst = writer.emit_pkt7(CP_SET_MODE, &mode0_vsc, 1);
        if (vst != NM_EMIT_OK) return vst;

        const bool a750 = writer.is_a750();
        const uint32_t draw_pitch = vsc->draw_strm_pitch
            ? vsc->draw_strm_pitch
            : (a750 ? NM_A750_VSC_DRAW_STRM_PITCH : NM_A740_VSC_DRAW_STRM_PITCH);
        const uint32_t prim_pitch = vsc->prim_strm_pitch
            ? vsc->prim_strm_pitch
            : (a750 ? NM_A750_VSC_PRIM_STRM_PITCH : NM_A740_VSC_PRIM_STRM_PITCH);
        // Adreno 750 (a7xx_gen3, has_abs_bin_mask=true) uses 5-dword CP_SET_BIN_DATA5_OFFSET with ABS_MASK.
        // Adreno 740 (a7xx_gen2, has_abs_bin_mask=false) uses 4-dword CP_SET_BIN_DATA5_OFFSET (Mesa tu_cmd_buffer.cc:1664).
        if (a750) {
            const uint32_t bin_pkt[5] = {
                vsc->pipe_sizes[pipe] |
                    CP_SET_BIN_DATA5_0_VSC_N(slot) |
                    CP_SET_BIN_DATA5_0_VSC_MASK(1u) |
                    CP_SET_BIN_DATA5_0_ABS_MASK(ABS_MASK),
                slot_mask,
                pipe * draw_pitch,
                pipe * 4u,
                pipe * prim_pitch,
            };
            vst = writer.emit_pkt7(CP_SET_BIN_DATA5_OFFSET, bin_pkt, 5);
        } else {
            const uint32_t bin_pkt[4] = {
                vsc->pipe_sizes[pipe] |
                    CP_SET_BIN_DATA5_0_VSC_N(slot) |
                    CP_SET_BIN_DATA5_0_VSC_MASK(1u),
                pipe * draw_pitch,
                pipe * 4u,
                pipe * prim_pitch,
            };
            vst = writer.emit_pkt7(CP_SET_BIN_DATA5_OFFSET, bin_pkt, 4);
        }
        if (vst != NM_EMIT_OK) return vst;

        const uint32_t vis_off = 0u;
        vst = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_off, 1);
        if (vst != NM_EMIT_OK) return vst;
        return writer.emit_pkt7(CP_SET_MODE, &mode0_vsc, 1);
    };

    static const bool sLateVscTileSelect = []() {
        const char *e = getenv("NATIVE_METAL_LATE_VSC_TILE_SELECT");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    static const bool sPartialSkipNoBody = []() {
        const char *e = getenv("NATIVE_METAL_PARTIAL_SKIP_NO_BODY");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const bool use_partial_skip = (partial_cond_skip != nullptr && vsc != nullptr && vsc->used_pipes > 0u);
    const bool early_vsc_select = ((use_partial_skip || !sLateVscTileSelect) && vsc != nullptr && vsc->used_pipes > 0u);

    // 3. Tile visibility setup (Mesa Turnip tu6_emit_tile_select:1689-1718):
    //    ALWAYS emit CP_WAIT_FOR_ME + CP_SET_BIN_DATA5_OFFSET + CP_SET_VISIBILITY_OVERRIDE(0)
    //    UNCONDITIONALLY BEFORE BLIT_EVENT_LOAD/CLEAR (including partial VSC skip passes!) so
    //    PC's VSC state machine stays 100% in sync with RM6_BIN_RENDER_START/RM6_BIN_END_OF_DRAWS
    //    and PFP never stalls waiting for ME to drain loads/clears before prefetching body_batch IB2!
    if (early_vsc_select) {
        st = emit_vsc_tile_select();
        if (st != NM_EMIT_OK) return st;
    } else {
        const uint32_t vis_override = 1u;
        st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_override, 1);
        if (st != NM_EMIT_OK) return st;
        const uint32_t mode0 = 0u;
        st = writer.emit_pkt7(CP_SET_MODE, &mode0, 1);
        if (st != NM_EMIT_OK) return st;
    }

    if (disable_sample_counter) {
        st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.disable = true));
        if (st != NM_EMIT_OK) return st;
    }

    if (use_partial_skip) {
        // v331 Turnip-exact Partial VSC Empty-Tile Skip (tu_cmd_buffer.cc:1689-1718, tu_clear_blit.cc:5874):
        // emit_vsc_tile_select() already ran unconditionally above (ZERO CP_WAIT_FOR_ME or
        // CP_SET_BIN_DATA5_OFFSET inside CP_COND_REG_EXEC!).
        // (1) Unconditionally clear ONLY CLEAR+STORE attachments (so empty tiles get the clear color).
        auto att_stores = [](uint32_t store_act) -> bool {
            return store_act == NM_STORE_ACTION_STORE ||
                   store_act == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
        };
        bool emitted_uncond_clear = false;
        for (uint32_t i = 0; i < rp.color_count; ++i) {
            const auto &ci = rp.colors[i];
            if (ci.pixel_format == NM_FMT_NONE) continue;
            if (ci.load_action == NM_LOAD_ACTION_CLEAR && att_stores(ci.store_action)) {
                uint32_t cvals[4]{};
                pack_resolve_clear_color(ci.pixel_format, ci.clear_value, cvals);
                st = emit_resolve_clear(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                        i, ResolveClearAspect::Color, cvals,
                                        clr.x0, clr.y0, clr.x2, clr.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_uncond_clear = true;
            }
        }
        if (rp.has_depth_stencil) {
            const auto &ds = rp.depth_stencil;
            const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
            const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
            if (has_sep_stencil && (!sep_stencil || is_s8_only)) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (!is_s8_only && ds.load_action == NM_LOAD_ACTION_CLEAR && att_stores(ds.store_action)) {
                uint32_t dvals[4]{};
                pack_resolve_clear_color(ds.pixel_format, ds.clear_value, dvals);
                st = emit_resolve_clear(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                        0x8u, ResolveClearAspect::Depth, dvals,
                                        clr.x0, clr.y0, clr.x2, clr.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_uncond_clear = true;
            }
            if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
                const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
                uint32_t s_load = 0u, s_store = 0u;
                extract_stencil_actions(ds, s_load, s_store);
                if (s_load == NM_LOAD_ACTION_CLEAR && att_stores(s_store)) {
                    const uint32_t svals[4] = {rp.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
                    st = emit_resolve_clear(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                            0x9u, ResolveClearAspect::Stencil, svals,
                                            clr.x0, clr.y0, clr.x2, clr.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_uncond_clear = true;
                }
            }
        }
        if (emitted_uncond_clear) {
            st = emit_event_write7(writer, CCU_END_RESOLVE_GROUP);
            if (st != NM_EMIT_OK) return st;
        }

        // (2) Set PRED_TEST from VSC scratch-mem visibility bit & open CP_COND_REG_EXEC(PRED_TEST)
        //     to skip BLIT_EVENT_LOADs, CLEAR+DONT_CARE, dynamic_reset_mask, and (unless opted out)
        //     body_batch IB2 on empty tiles!
        const uint32_t px = tx / vsc->pipe_w;
        const uint32_t py = ty / vsc->pipe_h;
        const uint32_t pipe = py * vsc->pipe_count_x + px;
        const uint32_t local_x = tx % vsc->pipe_w;
        const uint32_t local_y = ty % vsc->pipe_h;
        const uint32_t last_w = ((plan.tile_count_x - 1u) % vsc->pipe_w) + 1u;
        const uint32_t pw = (px + 1u == vsc->pipe_count_x) ? last_w : vsc->pipe_w;
        const uint32_t slot = local_y * pw + local_x;
        partial_cond_skip->pipe = pipe;
        partial_cond_skip->slot = slot;

        const uint32_t reg_test =
            A6XX_CP_REG_TEST_0_SCRATCH_MEM_OFFSET(pipe) |
            A6XX_CP_REG_TEST_0_SOURCE(SOURCE_SCRATCH_MEM) |
            A6XX_CP_REG_TEST_0_BIT(slot) |
            A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME;
        st = writer.emit_pkt7(CP_REG_TEST, &reg_test, 1);
        if (st != NM_EMIT_OK) return st;
        const uint32_t cond_hdr[2] = {
            CP_COND_REG_EXEC_0_MODE(PRED_TEST),
            0u,
        };
        st = writer.emit_pkt7(CP_COND_REG_EXEC, cond_hdr, 2);
        if (st != NM_EMIT_OK) return st;
        const uint32_t cond_dw_idx = writer.word_count() - 1u;
        const uint32_t cond_start_wc = writer.word_count();

        // (3) Conditionally emit all BLIT_EVENT_LOADs and CLEAR+DONT_CARE clears on non-empty tiles.
        bool emitted_cond_ops = false;
        for (uint32_t i = 0; i < rp.color_count; ++i) {
            const auto &ci = rp.colors[i];
            if (ci.pixel_format == NM_FMT_NONE) continue;
            if (ci.load_action == NM_LOAD_ACTION_LOAD) {
                st = emit_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                           rp.sample_count, i, ResolveClearAspect::Color, BLIT_EVENT_LOAD,
                                           mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_cond_ops = true;
            } else if (ci.load_action == NM_LOAD_ACTION_CLEAR && !att_stores(ci.store_action)) {
                uint32_t cvals[4]{};
                pack_resolve_clear_color(ci.pixel_format, ci.clear_value, cvals);
                st = emit_resolve_clear(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                        i, ResolveClearAspect::Color, cvals,
                                        clr.x0, clr.y0, clr.x2, clr.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_cond_ops = true;
            }
        }
        if (rp.has_depth_stencil) {
            const auto &ds = rp.depth_stencil;
            const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
            const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
            if (!is_s8_only) {
                if (ds.load_action == NM_LOAD_ACTION_LOAD) {
                    st = emit_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                               rp.sample_count, 0x8u, ResolveClearAspect::Depth, BLIT_EVENT_LOAD,
                                               mem.x0, mem.y0, mem.x2, mem.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_cond_ops = true;
                } else if (ds.load_action == NM_LOAD_ACTION_CLEAR && !att_stores(ds.store_action)) {
                    uint32_t dvals[4]{};
                    pack_resolve_clear_color(ds.pixel_format, ds.clear_value, dvals);
                    st = emit_resolve_clear(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                            0x8u, ResolveClearAspect::Depth, dvals,
                                            clr.x0, clr.y0, clr.x2, clr.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_cond_ops = true;
                }
            }
            if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
                const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
                uint32_t s_load = 0u, s_store = 0u;
                extract_stencil_actions(ds, s_load, s_store);
                if (s_load == NM_LOAD_ACTION_LOAD) {
                    st = emit_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                               rp.sample_count, 0x9u, ResolveClearAspect::Stencil, BLIT_EVENT_LOAD,
                                               mem.x0, mem.y0, mem.x2, mem.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_cond_ops = true;
                } else if (s_load == NM_LOAD_ACTION_CLEAR && !att_stores(s_store)) {
                    const uint32_t svals[4] = {rp.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
                    st = emit_resolve_clear(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                            0x9u, ResolveClearAspect::Stencil, svals,
                                            clr.x0, clr.y0, clr.x2, clr.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_cond_ops = true;
                }
            }
        }
        if (emitted_cond_ops) {
            st = emit_event_write7(writer, CCU_END_RESOLVE_GROUP);
            if (st != NM_EMIT_OK) return st;
        }
        if (fb_fetch_tex_count > 0u && !skip_fb_tile_begin_sync) {
            if (emitted_uncond_clear || emitted_cond_ops) {
                st = emit_event_write7(writer, CCU_RESOLVE_CLEAN);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                if (st != NM_EMIT_OK) return st;
            }
            st = writer.emit_a740_safe_uche_invalidate();
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            if (emit_fb_fetch_load) {
                st = writer.emit_fs_tex_indirect_load(fb_fetch_desc_off, fb_fetch_tex_count);
                if (st != NM_EMIT_OK) return st;
            }
        }
        if (sPartialSkipNoBody) {
            writer.patch_word(cond_dw_idx, writer.word_count() - cond_start_wc);
            partial_cond_skip->cond_dwords_idx = UINT32_MAX;
            partial_cond_skip->cond_start_wc = 0u;
            if (dynamic_reset_mask != 0u) {
                st = emit_metal_default_dynamic_state(writer, rp.render_width, rp.render_height, dynamic_reset_mask);
                if (st != NM_EMIT_OK) return st;
            }
        } else {
            if (dynamic_reset_mask != 0u) {
                st = emit_metal_default_dynamic_state(writer, rp.render_width, rp.render_height, dynamic_reset_mask);
                if (st != NM_EMIT_OK) return st;
            }
            partial_cond_skip->cond_dwords_idx = cond_dw_idx;
            partial_cond_skip->cond_start_wc = cond_start_wc;
        }
        return NM_EMIT_OK;
    }

    // 4. Per-tile GMEM Load / Unaligned Pre-load / Clear via A7XX CCU_RESOLVE + CCU_END_RESOLVE_GROUP.
    //    Turnip force_load rule (tu_cmd_buffer.cc / tu_clear_blit.cc): BLIT_EVENT_STORE writes whole
    //    16x4 aligned blocks (`resolve_w_aligned x resolve_h_aligned`), whereas BLIT_EVENT_CLEAR only
    //    clears `render_width x render_height`. Whenever a stored attachment has valid pixels outside
    //    `(render_width, render_height)` inside the aligned store rect (checked independently on X & Y),
    //    pre-load the aligned rect into GMEM via BLIT_EVENT_LOAD strictly BEFORE BLIT_EVENT_CLEAR
    //    (separated by CCU_END_RESOLVE_GROUP) so edge pixels outside renderArea are preserved!
    auto needs_unaligned_gmem_preload = [&](const NmRenderPassAttachmentDesc &att,
                                            uint32_t load_act,
                                            uint32_t store_act) -> bool {
        if (att.va == 0ULL) return false;
        const bool stores_att =
            (store_act == NM_STORE_ACTION_STORE ||
             store_act == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        if (!stores_att || load_act == NM_LOAD_ACTION_LOAD) return false;
        const bool x_spills = (plan.resolve_w_aligned > rp.render_width) && (att.width > rp.render_width);
        const bool y_spills = (plan.resolve_h_aligned > rp.render_height) && (att.height > rp.render_height);
        return x_spills || y_spills;
    };

    bool any_preload_clear_conflict = false;
    bool color_preload[8]{};
    bool depth_preload = false;
    bool stencil_preload = false;
    bool has_any_clear = false;
    for (uint32_t i = 0; i < rp.color_count; ++i) {
        const auto &ci = rp.colors[i];
        if (ci.pixel_format == NM_FMT_NONE) continue;
        color_preload[i] = needs_unaligned_gmem_preload(ci, ci.load_action, ci.store_action) &&
                           !color_store_uses_cp_blit(ci, rp.sample_count, rp.render_width, rp.render_height);
        if (ci.load_action == NM_LOAD_ACTION_CLEAR) {
            has_any_clear = true;
            if (color_preload[i]) any_preload_clear_conflict = true;
        }
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (has_sep_stencil && (!sep_stencil || is_s8_only)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (!is_s8_only) {
            depth_preload = needs_unaligned_gmem_preload(ds, ds.load_action, ds.store_action);
            if (ds.load_action == NM_LOAD_ACTION_CLEAR) {
                has_any_clear = true;
                if (depth_preload) any_preload_clear_conflict = true;
            }
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
            uint32_t s_load = 0u, s_store = 0u;
            extract_stencil_actions(ds, s_load, s_store);
            stencil_preload = needs_unaligned_gmem_preload(st_att, s_load, s_store);
            if (s_load == NM_LOAD_ACTION_CLEAR) {
                has_any_clear = true;
                if (stencil_preload) any_preload_clear_conflict = true;
            }
        }
    }

    // 4a. Emit all BLIT_EVENT_LOAD operations first (regular LOAD + unaligned force_load preloads).
    bool emitted_load_group = false;
    for (uint32_t i = 0; i < rp.color_count; ++i) {
        const auto &ci = rp.colors[i];
        if (ci.pixel_format == NM_FMT_NONE) continue;
        if (ci.load_action == NM_LOAD_ACTION_LOAD || color_preload[i]) {
            st = emit_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                       rp.sample_count, i /* color buffer_id 0..7 */, ResolveClearAspect::Color, BLIT_EVENT_LOAD,
                                       mem.x0, mem.y0, mem.x2, mem.y2);
            if (st != NM_EMIT_OK) return st;
            emitted_load_group = true;
        }
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (!is_s8_only && (ds.load_action == NM_LOAD_ACTION_LOAD || depth_preload)) {
            st = emit_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                       rp.sample_count, 0x8u /* depth buffer_id 0x8 */, ResolveClearAspect::Depth, BLIT_EVENT_LOAD,
                                       mem.x0, mem.y0, mem.x2, mem.y2);
            if (st != NM_EMIT_OK) return st;
            emitted_load_group = true;
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
            uint32_t s_load = 0u, s_store = 0u;
            extract_stencil_actions(ds, s_load, s_store);
            (void)s_store;
            if (s_load == NM_LOAD_ACTION_LOAD || stencil_preload) {
                st = emit_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                           rp.sample_count, 0x9u /* stencil buffer_id 0x9 */, ResolveClearAspect::Stencil,
                                           BLIT_EVENT_LOAD, mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_load_group = true;
            }
        }
    }
    // Serialize LOAD group before CLEAR group whenever any buffer_id needs both LOAD and CLEAR.
    if (emitted_load_group && any_preload_clear_conflict && has_any_clear) {
        st = emit_event_write7(writer, CCU_END_RESOLVE_GROUP);
        if (st != NM_EMIT_OK) return st;
    }

    // 4b. Emit all BLIT_EVENT_CLEAR operations on the exact unaligned render area (or its clipped part).
    bool emitted_clear_group = false;
    for (uint32_t i = 0; i < rp.color_count; ++i) {
        const auto &ci = rp.colors[i];
        if (ci.pixel_format == NM_FMT_NONE) continue;
        if (ci.load_action == NM_LOAD_ACTION_CLEAR) {
            uint32_t cvals[4]{};
            pack_resolve_clear_color(ci.pixel_format, ci.clear_value, cvals);
            st = emit_resolve_clear(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                    i /* color buffer_id 0..7 */, ResolveClearAspect::Color, cvals,
                                    clr.x0, clr.y0, clr.x2, clr.y2);
            if (st != NM_EMIT_OK) return st;
            emitted_clear_group = true;
        }
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (!is_s8_only && ds.load_action == NM_LOAD_ACTION_CLEAR) {
            uint32_t dvals[4]{};
            pack_resolve_clear_color(ds.pixel_format, ds.clear_value, dvals);
            st = emit_resolve_clear(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                    0x8u /* depth buffer_id 0x8 */, ResolveClearAspect::Depth, dvals,
                                    clr.x0, clr.y0, clr.x2, clr.y2);
            if (st != NM_EMIT_OK) return st;
            emitted_clear_group = true;
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
            uint32_t s_load = 0u, s_store = 0u;
            extract_stencil_actions(ds, s_load, s_store);
            (void)s_store;
            if (s_load == NM_LOAD_ACTION_CLEAR) {
                const uint32_t svals[4] = {rp.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
                st = emit_resolve_clear(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                        0x9u /* stencil buffer_id 0x9 */, ResolveClearAspect::Stencil,
                                        svals, clr.x0, clr.y0, clr.x2, clr.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_clear_group = true;
            }
        }
    }
    const bool emitted_resolve = emitted_load_group || emitted_clear_group;
    if (emitted_clear_group || (emitted_load_group && !(any_preload_clear_conflict && has_any_clear))) {
        st = emit_event_write7(writer, CCU_END_RESOLVE_GROUP);
        if (st != NM_EMIT_OK) return st;
    }

    // OPT-NM1 Turnip Guards #1 & #2 (tu_cmd_buffer.cc:2977-2988, 7297-7301):
    // 1. After GMEM BLIT_EVENT_LOAD/CLEAR and before draw #0 on every tile, flush blit cache
    //    and invalidate UCHE so TPL1 never sees stale lines from the previous tile's GMEM_BASE!
    // 2. Reload SB6_FS_TEX (CP_LOAD_STATE6_FRAG + SP_PS_TEXMEMOBJ_BASE + SP_PS_TSIZE) per tile
    //    so Level-1 preemption between bins never drops non-bindless input attachment state.
    //    A pipeline bind's SP_UPDATE_CNTL(.fs_state = 1) drops a load queued before it, so when
    //    the body binds framebuffer-fetch pipelines the emitter passes `emit_fb_fetch_load =
    //    false` and replays the load from IB1 after each such bind on every tile instead.
    if (fb_fetch_tex_count > 0u && !skip_fb_tile_begin_sync) {
        static const bool sNoSubpassFenceTile = []() {
            const char *e = getenv("NM_A750_NO_SUBPASS_FENCE");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        static const bool sA740SubpassFenceTile = nm_pm4_a740_feature_enabled("subpass-fence") != 0;
        if (!writer.has_dirty_uche() && !sNoSubpassFenceTile && (writer.is_a750() || sA740SubpassFenceTile)) {
            // SUBPASS_FENCE invalidates only the GMEM UCHE aperture with a slice-local wait. On
            // Adreno 750 (subpass_fence_cleans_resolve) it also cleans resolve/blit writes; Adreno 740
            // needs CCU_RESOLVE_CLEAN first (Mesa tu_cmd_buffer.cc:478-489).
            if (emitted_resolve && !writer.is_a750()) {
                st = emit_event_write7(writer, CCU_RESOLVE_CLEAN);
                if (st != NM_EMIT_OK) return st;
            }
            st = emit_event_write7(writer, SUBPASS_FENCE);
            if (st != NM_EMIT_OK) return st;
        } else {
            if (emitted_resolve) {
                st = emit_event_write7(writer, CCU_RESOLVE_CLEAN);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                if (st != NM_EMIT_OK) return st;
            }
            st = writer.emit_a740_safe_uche_invalidate();
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        if (emit_fb_fetch_load) {
            st = writer.emit_fs_tex_indirect_load(fb_fetch_desc_off, fb_fetch_tex_count);
            if (st != NM_EMIT_OK) return st;
        }
    }

    if (disable_sample_counter) {
        st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.disable = false));
        if (st != NM_EMIT_OK) return st;
    }

    // Reset mutated Metal default dynamic render-encoder state before replaying body_batch on
    // GMEM tiles k >= 1 (or all tiles after HW VSC binning pass) so late-pass stencil/depth/
    // blend-color/depth-bias/cull/winding/viewport/scissor/prefetch state NEVER leaks into Draw #1.
    if (dynamic_reset_mask != 0u) {
        st = emit_metal_default_dynamic_state(writer, rp.render_width, rp.render_height, dynamic_reset_mask);
        if (st != NM_EMIT_OK) return st;
    }

    // 4. Hardware VSC Tile Visibility select fallback (when NATIVE_METAL_LATE_VSC_TILE_SELECT=1).
    if (!early_vsc_select && vsc != nullptr && vsc->used_pipes > 0u) {
        st = emit_vsc_tile_select();
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_gmem_tile_end_mrt(IbWriter &writer,
                                    const NmRenderPassBeginPayload &rp,
                                    const NmA740GmemTilePlan &plan,
                                    const NmRenderPassAttachmentDesc *resolve_colors,
                                    uint32_t resolve_mask,
                                    const NmA740GmemClipRect *clip,
                                    bool hw_vsc_active,
                                    bool disable_sample_counter,
                                    const NmRenderPassAttachmentDesc *sep_stencil,
                                    bool has_fb_fetch,
                                    NmGmemTileCondSkip *partial_cond_skip,
                                    const NmRenderPassAttachmentDesc *depth_resolve,
                                    const NmRenderPassAttachmentDesc *stencil_resolve) {
    // MSAA resolves (BLIT_EVENT_STORE or store_cp_blit) write the whole render area of every tile;
    // a clipped pass loaded only the clip, so it cannot resolve.
    const bool has_ds_resolve =
        (depth_resolve != nullptr || stencil_resolve != nullptr ||
         (rp.stencil_clear_value & (NM_RP_FLAG_HAS_DEPTH_RESOLVE | NM_RP_FLAG_HAS_STENCIL_RESOLVE)) != 0u);
    if (clip != nullptr && (resolve_mask != 0u || has_ds_resolve)) return NM_EMIT_ERR_INVALID_ARGUMENT;
    if (partial_cond_skip != nullptr && has_ds_resolve) return NM_EMIT_ERR_INVALID_ARGUMENT;
    GmemResolveRects rects{};
    if (!gmem_resolve_rects(rp, plan, clip, rects)) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const auto &mem = rects.mem;

    NmEmitStatus st = NM_EMIT_OK;
    if (partial_cond_skip != nullptr && partial_cond_skip->cond_dwords_idx != UINT32_MAX) {
        // Close draw-state groups & conditional body skip BEFORE unconditional RM6_BIN_END_OF_DRAWS
        // so empty tiles still emit the exact legal A750 marker sequence
        // RM6_BIN_RENDER_START -> RM6_BIN_END_OF_DRAWS -> RM6_BIN_RESOLVE -> RM6_BIN_RENDER_END!
        st = writer.emit_disable_all_draw_states();
        if (st != NM_EMIT_OK) return st;
        const uint32_t cur_wc = writer.word_count();
        if (cur_wc >= partial_cond_skip->cond_start_wc) {
            writer.patch_word(partial_cond_skip->cond_dwords_idx, cur_wc - partial_cond_skip->cond_start_wc);
        }
        partial_cond_skip->cond_dwords_idx = UINT32_MAX;
        if (hw_vsc_active) {
            const uint32_t m_eod = pack_marker(RM6_BIN_END_OF_DRAWS, true);
            st = writer.emit_pkt7(CP_SET_MARKER, &m_eod, 1);
            if (st != NM_EMIT_OK) return st;
            const uint32_t vis_on = 1u;
            st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_on, 1);
            if (st != NM_EMIT_OK) return st;
        }
    } else {
        if (hw_vsc_active) {
            // Close HW VSC draw phase before unconditional tile store/resolve.
            const uint32_t m_eod = pack_marker(RM6_BIN_END_OF_DRAWS, true);
            st = writer.emit_pkt7(CP_SET_MARKER, &m_eod, 1);
            if (st != NM_EMIT_OK) return st;
            const uint32_t vis_on = 1u;
            st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_on, 1);
            if (st != NM_EMIT_OK) return st;
        }

        // 1. Disable draw-state groups once (fd6_gmem.cc:1964).
        st = writer.emit_disable_all_draw_states();
        if (st != NM_EMIT_OK) return st;
    }

    if (disable_sample_counter) {
        st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.disable = true));
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t m_resolve = pack_marker(RM6_BIN_RESOLVE, true);
    st = writer.emit_pkt7(CP_SET_MARKER, &m_resolve, 1);
    if (st != NM_EMIT_OK) return st;

    if (partial_cond_skip != nullptr) {
        // v330 Partial VSC Empty-Tile Skip store split (Mesa tu_clear_blit.cc:6443-6449):
        // (1) Unconditionally store ONLY CLEAR+STORE attachments (so empty tiles write clear color).
        // (2) Conditionally store NON-CLEAR+STORE attachments (e.g. LOAD+STORE depth) ONLY on
        //     non-empty tiles — leaving untouched DRAM contents bit-identical on empty tiles!
        auto att_stores = [](uint32_t store_act) -> bool {
            return store_act == NM_STORE_ACTION_STORE ||
                   store_act == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
        };
        bool emitted_uncond_store = false;
        bool has_cond_store = false;
        for (uint32_t i = 0; i < rp.color_count; ++i) {
            const auto &ci = rp.colors[i];
            if (ci.pixel_format == NM_FMT_NONE || !att_stores(ci.store_action)) continue;
            if (ci.load_action == NM_LOAD_ACTION_CLEAR) {
                st = emit_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                           rp.sample_count, i, ResolveClearAspect::Color, BLIT_EVENT_STORE,
                                           mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_uncond_store = true;
            } else {
                has_cond_store = true;
            }
        }
        if (rp.has_depth_stencil) {
            const auto &ds = rp.depth_stencil;
            const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
            const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
            if (has_sep_stencil && (!sep_stencil || is_s8_only)) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (!is_s8_only && ds.store_action == NM_STORE_ACTION_STORE) {
                if (ds.load_action == NM_LOAD_ACTION_CLEAR) {
                    st = emit_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                               rp.sample_count, 0x8u, ResolveClearAspect::Depth, BLIT_EVENT_STORE,
                                               mem.x0, mem.y0, mem.x2, mem.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_uncond_store = true;
                } else {
                    has_cond_store = true;
                }
            }
            if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
                const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
                uint32_t s_load = 0u, s_store = 0u;
                extract_stencil_actions(ds, s_load, s_store);
                if (s_store == NM_STORE_ACTION_STORE) {
                    if (s_load == NM_LOAD_ACTION_CLEAR) {
                        st = emit_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                                   rp.sample_count, 0x9u, ResolveClearAspect::Stencil, BLIT_EVENT_STORE,
                                                   mem.x0, mem.y0, mem.x2, mem.y2);
                        if (st != NM_EMIT_OK) return st;
                        emitted_uncond_store = true;
                    } else {
                        has_cond_store = true;
                    }
                }
            }
        }
        if (emitted_uncond_store) {
            st = emit_event_write7(writer, CCU_END_RESOLVE_GROUP);
            if (st != NM_EMIT_OK) return st;
        }
        if (has_cond_store) {
            const uint32_t reg_test =
                A6XX_CP_REG_TEST_0_SCRATCH_MEM_OFFSET(partial_cond_skip->pipe) |
                A6XX_CP_REG_TEST_0_SOURCE(SOURCE_SCRATCH_MEM) |
                A6XX_CP_REG_TEST_0_BIT(partial_cond_skip->slot) |
                A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME;
            st = writer.emit_pkt7(CP_REG_TEST, &reg_test, 1);
            if (st != NM_EMIT_OK) return st;
            const uint32_t cond_hdr[2] = {
                CP_COND_REG_EXEC_0_MODE(PRED_TEST),
                0u,
            };
            st = writer.emit_pkt7(CP_COND_REG_EXEC, cond_hdr, 2);
            if (st != NM_EMIT_OK) return st;
            const uint32_t cs_dw_idx = writer.word_count() - 1u;
            const uint32_t cs_start_wc = writer.word_count();
            for (uint32_t i = 0; i < rp.color_count; ++i) {
                const auto &ci = rp.colors[i];
                if (ci.pixel_format == NM_FMT_NONE || !att_stores(ci.store_action) ||
                    ci.load_action == NM_LOAD_ACTION_CLEAR) continue;
                st = emit_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                           rp.sample_count, i, ResolveClearAspect::Color, BLIT_EVENT_STORE,
                                           mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
            }
            if (rp.has_depth_stencil) {
                const auto &ds = rp.depth_stencil;
                const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
                const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
                if (!is_s8_only && ds.store_action == NM_STORE_ACTION_STORE &&
                    ds.load_action != NM_LOAD_ACTION_CLEAR) {
                    st = emit_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                               rp.sample_count, 0x8u, ResolveClearAspect::Depth, BLIT_EVENT_STORE,
                                               mem.x0, mem.y0, mem.x2, mem.y2);
                    if (st != NM_EMIT_OK) return st;
                }
                if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
                    const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
                    uint32_t s_load = 0u, s_store = 0u;
                    extract_stencil_actions(ds, s_load, s_store);
                    if (s_store == NM_STORE_ACTION_STORE && s_load != NM_LOAD_ACTION_CLEAR) {
                        st = emit_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                                   rp.sample_count, 0x9u, ResolveClearAspect::Stencil, BLIT_EVENT_STORE,
                                                   mem.x0, mem.y0, mem.x2, mem.y2);
                        if (st != NM_EMIT_OK) return st;
                    }
                }
            }
            st = emit_event_write7(writer, CCU_END_RESOLVE_GROUP);
            if (st != NM_EMIT_OK) return st;
            writer.patch_word(cs_dw_idx, writer.word_count() - cs_start_wc);
        }
        const uint32_t m_end = pack_marker(RM6_BIN_RENDER_END, false);
        return writer.emit_pkt7(CP_SET_MARKER, &m_end, 1);
    }

    bool emitted_group1 = false;
    bool need_group2_resolve = false;
    bool need_group2_depth_resolve = false;
    bool need_group2_stencil_resolve = false;
    uint32_t cp_blit_store_mask = 0u;
    uint32_t cp_blit_resolve_mask = 0u;

    for (uint32_t i = 0; i < rp.color_count; ++i) {
        const auto &ci = rp.colors[i];
        if (ci.pixel_format == NM_FMT_NONE) continue;
        const bool do_store =
            (ci.store_action == NM_STORE_ACTION_STORE ||
             ci.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        const bool do_resolve =
            (ci.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             ci.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);

        if (do_store) {
            if (color_store_uses_cp_blit(ci, rp.sample_count, rp.render_width, rp.render_height)) {
                cp_blit_store_mask |= (1u << i);
            } else {
                st = emit_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                           rp.sample_count, i, ResolveClearAspect::Color, BLIT_EVENT_STORE,
                                           mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_group1 = true;
            }
        }
        if (do_resolve) {
            if (!resolve_colors || (resolve_mask & (1u << i)) == 0u) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const uint32_t base_cpp = pixel_format_cpp(ci.pixel_format);
            const bool resolve_unaligned_spill =
                ((plan.resolve_w_aligned > rp.render_width) && (resolve_colors[i].width > rp.render_width)) ||
                ((plan.resolve_h_aligned > rp.render_height) && (resolve_colors[i].height > rp.render_height));
            const bool can_fast_resolve =
                !resolve_unaligned_spill &&
                !resolve_needs_cp_blit(resolve_colors[i], rp.render_width, rp.render_height) &&
                attachment_safe_for_fast_gmem_resolve(resolve_colors[i], rp.render_width, rp.render_height,
                                                      base_cpp, 1u, true, true);
            if (!can_fast_resolve) {
                cp_blit_resolve_mask |= (1u << i);
            } else if (!do_store) {
                st = emit_resolve_mem_blit(writer, resolve_colors[i], plan.color_gmem_offset[i],
                                           rp.sample_count, 1u /* resolve to MSAA_ONE */,
                                           i, ResolveClearAspect::Color, BLIT_EVENT_STORE,
                                           mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_group1 = true;
            } else if (rp.color_count == 1u) {
                st = emit_resolve_mem_blit(writer, resolve_colors[0], plan.color_gmem_offset[0],
                                           rp.sample_count, 1u /* resolve to MSAA_ONE */,
                                           1u, ResolveClearAspect::Color, BLIT_EVENT_STORE,
                                           mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_group1 = true;
            } else {
                need_group2_resolve = true;
            }
        }
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (has_sep_stencil && (!sep_stencil || is_s8_only)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (!is_s8_only) {
            const bool d_do_store =
                (ds.store_action == NM_STORE_ACTION_STORE ||
                 ds.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
            const bool d_do_resolve =
                (ds.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                 ds.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
            if (d_do_store) {
                st = emit_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                           rp.sample_count, 0x8u, ResolveClearAspect::Depth, BLIT_EVENT_STORE,
                                           mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_group1 = true;
            }
            if (d_do_resolve) {
                if (!depth_resolve || rp.sample_count <= 1u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (!d_do_store) {
                    st = emit_resolve_mem_blit(writer, *depth_resolve, plan.depth_gmem_offset,
                                               rp.sample_count, 1u /* resolve to MSAA_ONE */,
                                               0x8u, ResolveClearAspect::Depth, BLIT_EVENT_STORE,
                                               mem.x0, mem.y0, mem.x2, mem.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_group1 = true;
                } else {
                    need_group2_resolve = true;
                    need_group2_depth_resolve = true;
                }
            }
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
            uint32_t s_load = 0u, s_store = 0u;
            extract_stencil_actions(ds, s_load, s_store);
            (void)s_load;
            const bool s_do_store =
                (s_store == NM_STORE_ACTION_STORE ||
                 s_store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
            const bool s_do_resolve =
                (s_store == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                 s_store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
            if (s_do_store) {
                st = emit_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                           rp.sample_count, 0x9u, ResolveClearAspect::Stencil, BLIT_EVENT_STORE,
                                           mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_group1 = true;
            }
            if (s_do_resolve) {
                if (!stencil_resolve || rp.sample_count <= 1u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (!s_do_store) {
                    st = emit_resolve_mem_blit(writer, *stencil_resolve, plan.stencil_gmem_offset,
                                               rp.sample_count, 1u /* resolve to MSAA_ONE */,
                                               0x9u, ResolveClearAspect::Stencil, BLIT_EVENT_STORE,
                                               mem.x0, mem.y0, mem.x2, mem.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_group1 = true;
                } else {
                    need_group2_resolve = true;
                    need_group2_stencil_resolve = true;
                }
            }
        }
    }
    if (emitted_group1) {
        st = emit_event_write7(writer, CCU_END_RESOLVE_GROUP);
        if (st != NM_EMIT_OK) return st;
    }
    if (need_group2_resolve) {
        for (uint32_t i = 0; i < rp.color_count; ++i) {
            const auto &ci = rp.colors[i];
            if (ci.pixel_format == NM_FMT_NONE) continue;
            if (ci.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE &&
                (cp_blit_resolve_mask & (1u << i)) == 0u) {
                st = emit_resolve_mem_blit(writer, resolve_colors[i], plan.color_gmem_offset[i],
                                           rp.sample_count, 1u /* resolve to MSAA_ONE */,
                                           i, ResolveClearAspect::Color, BLIT_EVENT_STORE,
                                           mem.x0, mem.y0, mem.x2, mem.y2);
                if (st != NM_EMIT_OK) return st;
            }
        }
        if (need_group2_depth_resolve) {
            st = emit_resolve_mem_blit(writer, *depth_resolve, plan.depth_gmem_offset,
                                       rp.sample_count, 1u /* resolve to MSAA_ONE */,
                                       0x8u, ResolveClearAspect::Depth, BLIT_EVENT_STORE,
                                       mem.x0, mem.y0, mem.x2, mem.y2);
            if (st != NM_EMIT_OK) return st;
        }
        if (need_group2_stencil_resolve) {
            st = emit_resolve_mem_blit(writer, *stencil_resolve, plan.stencil_gmem_offset,
                                       rp.sample_count, 1u /* resolve to MSAA_ONE */,
                                       0x9u, ResolveClearAspect::Stencil, BLIT_EVENT_STORE,
                                       mem.x0, mem.y0, mem.x2, mem.y2);
            if (st != NM_EMIT_OK) return st;
        }
        st = emit_event_write7(writer, CCU_END_RESOLVE_GROUP);
        if (st != NM_EMIT_OK) return st;
    }
    // Exact-rect 1x colour stores (1x GMEM source, so the CP_BLIT copies without averaging).
    for (uint32_t i = 0; i < rp.color_count && cp_blit_store_mask != 0u; ++i) {
        if ((cp_blit_store_mask & (1u << i)) == 0u) continue;
        st = emit_gmem_store_cp_blit_resolve(writer, rp.colors[i], plan.color_gmem_offset[i], 1u,
                                             plan.color_cpp[i], plan.bin_w, rp.render_width, rp.render_height);
        if (st != NM_EMIT_OK) return st;
    }
    if (cp_blit_resolve_mask != 0u) {
        const uint32_t eff_samples = rp.sample_count ? rp.sample_count : 1u;
        for (uint32_t i = 0; i < rp.color_count; ++i) {
            if ((cp_blit_resolve_mask & (1u << i)) == 0u) continue;
            st = emit_gmem_store_cp_blit_resolve(
                writer, resolve_colors[i], plan.color_gmem_offset[i],
                eff_samples, plan.color_cpp[i],
                plan.bin_w, rp.render_width, rp.render_height);
            if (st != NM_EMIT_OK) return st;
        }
    }

    // 3. RM6_BIN_RENDER_END (fd6_gmem.cc:1979): on Adreno 750 with CONCURRENT_RESOLVE_MODE_2 and
    //    CONCURRENT_UNRESOLVE_MODE_FULL, omitting per-tile CP_WAIT_FOR_IDLE lets Tile T's
    //    BLIT_EVENT_STORE overlap Tile T+1's BLIT_EVENT_LOAD/CLEAR and 3D shading (eliminating
    //    85x/60x/54x per-tile pipeline drains!). Keep WFI when cp_blit/OQ/A740 or requested via
    //    NATIVE_METAL_TILE_END_WFI (1=all, 2=fb_fetch only, 0=skip all eligible).
    static const int sTileEndWfiMode = []() -> int {
        const char *e = getenv("NATIVE_METAL_TILE_END_WFI");
        if (!e || e[0] == '\0') return 0;
        return atoi(e);
    }();
    const bool need_tile_end_wfi =
        !writer.is_a750() ||
        cp_blit_store_mask != 0u ||
        cp_blit_resolve_mask != 0u ||
        disable_sample_counter ||
        (sTileEndWfiMode == 1) ||
        (sTileEndWfiMode == 2 && has_fb_fetch);
    if (need_tile_end_wfi) {
        st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t m_end = pack_marker(RM6_BIN_RENDER_END, false);
    return writer.emit_pkt7(CP_SET_MARKER, &m_end, 1);
}

NmEmitStatus emit_gmem_tile_end(IbWriter &writer,
                                const NmRenderPassBeginPayload &rp,
                                const NmA740GmemTilePlan &plan,
                                const NmRenderPassAttachmentDesc *resolve_color0,
                                const NmA740GmemClipRect *clip) {
    NmRenderPassAttachmentDesc resolves[8]{};
    uint32_t mask = 0u;
    if (resolve_color0) {
        resolves[0] = *resolve_color0;
        mask = 1u;
    }
    return emit_gmem_tile_end_mrt(writer, rp, plan, mask ? resolves : nullptr, mask, clip);
}

NmEmitStatus emit_gmem_inter_pass_sync(IbWriter &writer) {
    BarrierOriginScope origin(writer, NmBarrierOrigin::GmemPass);
    // Phase A + nm04a + FastSync (Mesa tu_cmd_buffer.cc:350-420, 717): Transition directly from
    // GMEM pass #k to GMEM pass #(k+1) without bouncing RB_CCU_CACHE_CNTL back to SYSMEM and
    // immediately back to GMEM. Only mark CCU/Blit dirty here; real shader UAV writes already
    // marked NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE so pure-RT passes avoid full L2 CACHE_CLEAN.
    writer.mark_dirty(IbWriter::NM_DIRTY_CCU_COLOR | IbWriter::NM_DIRTY_CCU_DEPTH |
                      IbWriter::NM_DIRTY_BLIT_CACHE);
    return writer.emit_a740_barrier(true, true, true);
}

NmEmitStatus emit_gmem_pass_epilogue(IbWriter &writer) {
    BarrierOriginScope origin(writer, NmBarrierOrigin::GmemPass);
    // 1+2. Clean all dirty caches (CCU color/depth + A7XX resolve/blit + A750 CACHE_CLEAN) ->
    //      CP_WAIT_MEM_WRITES + WFI -> invalidate CCU & UCHE -> WFI, updating IbWriter barrier
    //      state so trailing SIGNAL_FENCE / close_current_segment coalesce cleanly.
    NmEmitStatus st = writer.emit_a740_barrier(true, true, true);
    if (st != NM_EMIT_OK) return st;

    // Disable IB2 skip and restore VPC_SO_OVERRIDE before leaving GMEM pass.
    const uint32_t skip_off = 0u;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &skip_off, 1);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_LOCAL, &skip_off, 1);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(VPC_SO_OVERRIDE(A7XX, .disable = false));
    if (st != NM_EMIT_OK) return st;

    // 3. Restore canonical SYSMEM bin/window/CCU state so any subsequent Sysmem pass or A2D blit
    //    never inherits stale GMEM tile offsets or BINW/BINH.
    const auto ccu_sys = RB_CCU_CACHE_CNTL(
        A7XX,
        .depth_offset_hi = 0,
        .color_offset_hi = 0,
        .depth_cache_size = CCU_CACHE_SIZE_FULL,
        .depth_offset = 0,
        .color_cache_size = CCU_CACHE_SIZE_FULL,
        .color_offset = 0x180000u,
    );
    const auto buf_sys = RB_BUFFER_CNTL(
        A7XX,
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
    const auto clear_sys = RB_CLEAR_TARGET(A7XX, .clear_mode = CLEAR_MODE_SYSMEM);
    const auto gras_bin_sys = GRAS_SC_BIN_CNTL(
        A7XX,
        .binw = 0,
        .binh = 0,
        .render_mode = RENDERING_PASS,
        .buffers_location = BUFFERS_IN_SYSMEM,
        .lrz_feedback_zmode_mask = LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z,
    );
    const auto rb_cntl_sys = RB_CNTL(
        A7XX,
        .binw = 0,
        .binh = 0,
        .render_mode = RENDERING_PASS,
        .buffers_location = BUFFERS_IN_SYSMEM,
        .lrz_feedback_zmode_mask = LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z,
    );
    const auto res_cntl3_sys = RB_RESOLVE_CNTL_3(A7XX, .binw = 0, .binh = 0);
    const auto rb_wo = A6XX_RB_WINDOW_OFFSET(.x = 0, .y = 0);
    const auto rbr_wo = A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = 0, .y = 0);
    const auto sp_wo = SP_WINDOW_OFFSET(A7XX, .x = 0, .y = 0);
    const auto tpl_wo = A6XX_TPL1_WINDOW_OFFSET(.x = 0, .y = 0);
    const auto tpla_wo = TPL1_A2D_WINDOW_OFFSET(A7XX, .x = 0, .y = 0);

    st = writer.emit_reg32(ccu_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_a750_vpc_attr_buf(false);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(buf_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(clear_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(gras_bin_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(rb_cntl_sys);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(res_cntl3_sys);
    if (st != NM_EMIT_OK) return st;

    const std::pair<uint32_t, uint32_t> restore_wo[5] = {
        {rb_wo.reg, static_cast<uint32_t>(rb_wo.value)},
        {rbr_wo.reg, static_cast<uint32_t>(rbr_wo.value)},
        {sp_wo.reg, static_cast<uint32_t>(sp_wo.value)},
        {tpl_wo.reg, static_cast<uint32_t>(tpl_wo.value)},
        {tpla_wo.reg, static_cast<uint32_t>(tpla_wo.value)},
    };
    st = writer.emit_context_reg_bunch(restore_wo, 5);
    if (st != NM_EMIT_OK) return st;

    // Restore visibility override = 1 and RM6_DIRECT_RENDER (USES_GMEM = 0) so IB1 end /
    // subsequent SYSMEM draws / TTBR0 switch never inherit VISIBILITY_OVERRIDE=0 or RM6_BIN_RENDER_END.
    const uint32_t vis_on = 1u;
    st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_on, 1);
    if (st != NM_EMIT_OK) return st;
    const uint32_t m_direct = pack_marker(RM6_DIRECT_RENDER, false);
    return writer.emit_pkt7(CP_SET_MARKER, &m_direct, 1);
}

} // namespace nm::pm4

extern "C" void nm_a740_pack_resolve_clear_color(uint16_t pixel_format,
                                                 const uint32_t clear_bits[4],
                                                 uint32_t out_dw[4]) {
    pack_resolve_clear_color(pixel_format, clear_bits, out_dw);
}
