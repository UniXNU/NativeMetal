// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// MTLPixelFormat 540..545 (private RGB8/RGB10_420/422/444_2P): colour attachments over a two-plane surface without a
// colour matrix. The fragment's R is Cr, G is Y and B is Cb. Measured on an Apple M1 Pro (macOS 27.2):
// - The attachment is full resolution on tile, RGBA8Unorm for the 8-bit formats and RGBA16Float for the 10-bit ones;
//   blending, write masks, alpha and clears act on that.
// - A store quantizes every pixel, then writes round(mean) of each chroma block; a load interpolates chroma linearly
//   between samples centred on their blocks. Sampling uses the same siting and returns (Cr, Y, Cb, 1).
// - Only sizes that are whole chroma blocks and views of the same format are accepted.
// The kernels are in planar/planar_transfer.metal.
namespace nm_v2_planar {

constexpr bool isPlanarRgb(uint64_t format) { return format >= 540u && format <= 545u; }

// The same formats over a packed 10-bit surface (CoreVideo 'p4xx' video range, 'pfxx' full range): three samples in
// each 32-bit word from bit 0 up, in both planes. 546..548 RGB10_4xx_2P_PACKED return (Cr, Y, Cb, 1); 508..510
// YCBCR10_4xx_2P_PACKED return RGB, converted with the surface's matrix and range and clamped to [0, 1].
constexpr bool isPackedRgb(uint64_t format) { return format >= 546u && format <= 548u; }
constexpr bool isPackedYcbcr(uint64_t format) { return format >= 508u && format <= 510u; }
constexpr bool isPacked(uint64_t format) { return isPackedRgb(format) || isPackedYcbcr(format); }

// Subsampling of a packed format: 0 for 4:2:0, 1 for 4:2:2, 2 for 4:4:4.
constexpr uint32_t packedLayout(uint64_t format) {
    return static_cast<uint32_t>(format - (isPackedRgb(format) ? 546u : 508u));
}

constexpr bool packedSurfaceMatches(uint64_t format, uint32_t fourcc) {
    constexpr uint32_t sampling[] = {0x3230u /* '20' */, 0x3232u /* '22' */, 0x3434u /* '44' */};
    return isPacked(format) && (fourcc & 0xffffu) == sampling[packedLayout(format)] &&
        ((fourcc >> 16) == 0x7034u /* 'p4' */ || (fourcc >> 16) == 0x7066u /* 'pf' */);
}

// One plane of such a surface: 588 R10Unorm_PACKED for luma, 589 RG10Unorm_PACKED for chroma. The GPU works on R16Unorm or
// RG16Unorm, so neighbours in one word are separate texels, and the rows are converted when a command buffer starts and
// ends its use of the surface. A row is a sequence of 10-bit samples; three of them fill a word.
constexpr bool isPackedPlane(uint64_t format) { return format == 588u || format == 589u; }
constexpr uint32_t packedPlaneSamples(uint64_t format) { return format == 589u ? 2u : 1u; } // per pixel
constexpr uint32_t packedPlaneBlockBytes(uint64_t format) { return 4u * packedPlaneSamples(format); } // three pixels
constexpr uint64_t packedRowBytes(uint64_t format, uint64_t width) {
    return (width + 2u) / 3u * packedPlaneBlockBytes(format);
}
constexpr bool packedPlaneSurface(uint64_t format, uint32_t fourcc, size_t planes, size_t plane) {
    return planes == 2 && plane == packedPlaneSamples(format) - 1u &&
        ((fourcc >> 16) == 0x7034u /* 'p4' */ || (fourcc >> 16) == 0x7066u /* 'pf' */);
}

// value / 65535 equals sample / 1023 to within half a 16-bit step.
constexpr uint16_t expand10(uint32_t v) { return static_cast<uint16_t>(v << 6 | v >> 4); }
constexpr uint32_t reduce10(uint32_t v) { return (v * 1023u + 32767u) / 65535u; }

inline void unpackRow(uint16_t *dst, const uint8_t *src, size_t samples) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint32x4_t mask = vdupq_n_u32(0x3ffu);
    for (; i + 24 <= samples; i += 24, src += 32) {
        const uint32x4_t a = vreinterpretq_u32_u8(vld1q_u8(src)), b = vreinterpretq_u32_u8(vld1q_u8(src + 16));
        uint16x8x3_t v;
        v.val[0] = vcombine_u16(vmovn_u32(vandq_u32(a, mask)), vmovn_u32(vandq_u32(b, mask)));
        v.val[1] = vcombine_u16(vmovn_u32(vandq_u32(vshrq_n_u32(a, 10), mask)), vmovn_u32(vandq_u32(vshrq_n_u32(b, 10), mask)));
        v.val[2] = vcombine_u16(vmovn_u32(vandq_u32(vshrq_n_u32(a, 20), mask)), vmovn_u32(vandq_u32(vshrq_n_u32(b, 20), mask)));
        for (auto &c : v.val) c = vorrq_u16(vshlq_n_u16(c, 6), vshrq_n_u16(c, 4));
        vst3q_u16(dst + i, v);
    }
#endif
    for (; i < samples; src += 4) {
        uint32_t word;
        memcpy(&word, src, 4);
        for (int shift = 0; shift < 30 && i < samples; shift += 10) dst[i++] = expand10((word >> shift) & 0x3ffu);
    }
}

// Samples past the end of the row, in its last word, keep their value.
inline void packRow(uint8_t *dst, const uint16_t *src, size_t samples) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint16x4_t scale = vdup_n_u16(1023u);
    const uint32x4_t half = vdupq_n_u32(32768u);
    // (t + (t >> 16)) >> 16 with t = v * 1023 + 32768 is the rounded quotient by 65535 for every 16-bit v.
    const auto reduce = [&](uint16x4_t v) {
        const uint32x4_t t = vmlal_u16(half, v, scale);
        return vshrq_n_u32(vsraq_n_u32(t, t, 16), 16);
    };
    for (; i + 24 <= samples; i += 24, dst += 32) {
        const uint16x8x3_t v = vld3q_u16(src + i);
        const auto words = [&](uint16x4_t a, uint16x4_t b, uint16x4_t c) {
            return vorrq_u32(vorrq_u32(reduce(a), vshlq_n_u32(reduce(b), 10)), vshlq_n_u32(reduce(c), 20));
        };
        vst1q_u8(dst, vreinterpretq_u8_u32(words(vget_low_u16(v.val[0]), vget_low_u16(v.val[1]), vget_low_u16(v.val[2]))));
        vst1q_u8(dst + 16, vreinterpretq_u8_u32(words(vget_high_u16(v.val[0]), vget_high_u16(v.val[1]), vget_high_u16(v.val[2]))));
    }
#endif
    for (; i < samples; dst += 4) {
        uint32_t word = 0;
        if (samples - i < 3) memcpy(&word, dst, 4);
        for (int shift = 0; shift < 30 && i < samples; shift += 10) {
            word = (word & ~(0x3ffu << shift)) | reduce10(src[i++]) << shift;
        }
        memcpy(dst, &word, 4);
    }
}

enum Kernel : uint32_t {
    Store, StoreLoaded, Load, PackedStore, PackedStoreLoaded, PackedLoad, PackedUnpack, PackedExpand, KernelCount
};

constexpr const char *kernelName(Kernel kernel) {
    constexpr const char *names[KernelCount] = {
        "nm_planar_store", "nm_planar_store_loaded", "nm_planar_load",
        "nm_packed_store", "nm_packed_store_loaded", "nm_packed_load", "nm_packed_unpack", "nm_packed_expand",
    };
    return names[kernel];
}

// struct PlanarTransfer of planar_transfer.metal.
struct Transfer {
    uint32_t size[2];
    uint32_t subsample[2];
    uint32_t chromaMax[2];
    float scale;
    uint32_t shift;
};

constexpr Transfer transfer(uint64_t format, uint32_t width, uint32_t height) {
    const bool packed = isPacked(format);
    const uint32_t layout = packed ? packedLayout(format)
                                   : static_cast<uint32_t>((format - 540u) % 3u); // 0: 4:2:0, 1: 4:2:2, 2: 4:4:4
    const uint32_t sx = layout == 2u ? 1u : 2u;
    const uint32_t sy = layout == 0u ? 2u : 1u;
    const bool tenBit = packed || format >= 543u;
    return {{width, height}, {sx, sy}, {(width + sx - 1u) / sx - 1u, (height + sy - 1u) / sy - 1u},
            tenBit ? 1023.0f : 255.0f, tenBit && !packed ? 6u : 0u};
}

} // namespace nm_v2_planar
