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
// each 32-bit word from bit 0 up, in both planes. 546..548 RGB10_4xx_2P_PACKED return (Cr, Y, Cb, 1).
constexpr bool isPackedRgb(uint64_t format) { return format >= 546u && format <= 548u; }

// YCBCR formats that a kernel converts to a full resolution texture. Measured on an Apple M1 Pro (macOS 27.2), each
// texel is built before the sampler filters: chroma is interpolated between samples placed by the surface's
// IOSurfaceChromaLocationTopField, converted with the surface's matrix and range, and then
// - Unorm: clamped to [0, 1];
// - Srgb: clamped to [0, 1] and decoded with the sRGB transfer function;
// - ExtendedRange (_XR): clamped to [-0.75, 1.25] and decoded with that function extended to negative values.
enum Samples : uint32_t { Bytes, HighBits, Words }; // 8 bits, 10 bits at the top of 16, or packed words
enum Decode : uint32_t { Unorm, Srgb, ExtendedRange };
struct Ycbcr {
    uint32_t first; // the 4:2:0 format; 4:2:2 and 4:4:4 follow, except that 501 and 521 are single-plane formats
    Samples samples;
    Decode decode;
};
constexpr Ycbcr kYcbcr[] = {
    {508u, Words, Unorm},   {528u, Words, Srgb},    {594u, Words, ExtendedRange},
    {525u, HighBits, Srgb}, {591u, HighBits, ExtendedRange},
};
constexpr bool ycbcrInfo(uint64_t format, Ycbcr &info, uint32_t &layout) {
    for (const Ycbcr &e : kYcbcr) {
        if (format >= e.first && format < e.first + 3u) {
            info = e;
            layout = static_cast<uint32_t>(format - e.first);
            return true;
        }
    }
    const bool srgb = format >= 520u && format <= 523u;
    if (srgb ? format != 521u : (format == 502u || format == 503u)) {
        info = {srgb ? 520u : 500u, Bytes, srgb ? Srgb : Unorm};
        layout = format == info.first ? 0u : static_cast<uint32_t>(format - info.first) - 1u;
        return true;
    }
    if (format == 506u || format == 507u) {
        info = {505u, HighBits, Unorm};
        layout = static_cast<uint32_t>(format - 505u);
        return true;
    }
    return false;
}
constexpr bool isConvertedYcbcr(uint64_t format) {
    Ycbcr info{};
    uint32_t layout = 0u;
    return ycbcrInfo(format, info, layout);
}
constexpr Samples samplesOf(uint64_t format) {
    Ycbcr info{0u, Words, Unorm};
    uint32_t layout = 0u;
    ycbcrInfo(format, info, layout);
    return info.samples;
}
constexpr Decode decodeOf(uint64_t format) {
    Ycbcr info{0u, Words, Unorm};
    uint32_t layout = 0u;
    ycbcrInfo(format, info, layout);
    return info.decode;
}

// Formats whose planes a kernel reads, instead of the texture unit.
constexpr bool isKernelRead(uint64_t format) { return isPackedRgb(format) || isConvertedYcbcr(format); }

// Subsampling of such a format: 0 for 4:2:0, 1 for 4:2:2, 2 for 4:4:4.
constexpr uint32_t kernelLayout(uint64_t format) {
    Ycbcr info{};
    uint32_t layout = 0u;
    return ycbcrInfo(format, info, layout) ? layout : static_cast<uint32_t>(format - 546u);
}

constexpr bool isFullRange(uint32_t fourcc) {
    return (fourcc & 0xffu) == 0x66u /* '4xxf' */ || ((fourcc >> 16) & 0xffu) == 0x66u /* 'xfxx', 'pfxx' */;
}

constexpr bool kernelSurfaceMatches(uint64_t format, uint32_t fourcc) {
    constexpr uint32_t sampling[] = {0x3230u /* '20' */, 0x3232u /* '22' */, 0x3434u /* '44' */};
    if (!isKernelRead(format)) return false;
    const uint32_t pair = sampling[kernelLayout(format)];
    if (samplesOf(format) == Bytes) { // '420v', '420f', ...
        return (fourcc >> 24) == 0x34u && ((fourcc >> 8) & 0xffffu) == pair &&
            ((fourcc & 0xffu) == 0x76u || (fourcc & 0xffu) == 0x66u);
    }
    const uint32_t kind = fourcc >> 16;
    return (fourcc & 0xffffu) == pair && (samplesOf(format) == Words
        ? kind == 0x7034u /* 'p4' */ || kind == 0x7066u /* 'pf' */
        : kind == 0x7834u /* 'x4' */ || kind == 0x7866u /* 'xf' */);
}

// struct PlanarExpand of planar_transfer.metal.
struct Expand {
    float matrix[3][4];
    float chromaOffset[2];
    uint32_t samples;
    uint32_t decode;
};
static_assert(sizeof(Expand) == 64);

// YCbCr matrix of an IOSurface for the still frames of the camera: BT.601 with the black level at 132 / 1024 of Y. A
// texture keeps the matrix the surface had when it was made. The rows are those of NRFV4 (24A446, 0x2be9c1820), which it
// uses when it converts itself; an Apple M1 Pro (macOS 27.2) returns the same RGB to within 0.0003 for this matrix.
constexpr uint8_t kBlackLevelMatrix = 250u;
constexpr float kBlackLevelRows[3][4] = {
    {0x1.26561ap+0f, 0.0f, 0x1.6776dep+0f, -0x1.b3b350p-1f},
    {0x1.26561ap+0f, -0x1.60f110p-2f, -0x1.6e33cep-1f, 0x1.876f26p-2f},
    {0x1.26561ap+0f, 0x1.c65480p+0f, 0.0f, -0x1.095458p+0f},
};

// One plane of such a surface: 588 R10Unorm_PACKED for luma, 589 RG10Unorm_PACKED for chroma. The GPU works on R16Unorm or
// RG16Unorm, so neighbours in one word are separate texels. Kernels fill that texture before a command buffer that uses the
// plane and write the plane at its end. A row is a sequence of 10-bit samples; three of them fill a word.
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
    Store, StoreLoaded, Load, PackedStore, PackedStoreLoaded, PackedLoad, PackedUnpack, PlanarExpand, PlaneUnpack, PlanePack, KernelCount
};

constexpr const char *kernelName(Kernel kernel) {
    constexpr const char *names[KernelCount] = {
        "nm_planar_store", "nm_planar_store_loaded", "nm_planar_load",
        "nm_packed_store", "nm_packed_store_loaded", "nm_packed_load", "nm_packed_unpack", "nm_planar_expand",
        "nm_plane_unpack", "nm_plane_pack",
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
    const bool kernelRead = isKernelRead(format);
    const uint32_t layout = kernelRead ? kernelLayout(format)
                                       : static_cast<uint32_t>((format - 540u) % 3u); // 0: 4:2:0, 1: 4:2:2, 2: 4:4:4
    const uint32_t sx = layout == 2u ? 1u : 2u;
    const uint32_t sy = layout == 0u ? 2u : 1u;
    const Samples samples = kernelRead ? samplesOf(format) : format >= 543u ? HighBits : Bytes;
    return {{width, height}, {sx, sy}, {(width + sx - 1u) / sx - 1u, (height + sy - 1u) / sy - 1u},
            samples == Bytes ? 255.0f : 1023.0f, samples == HighBits ? 6u : 0u};
}

} // namespace nm_v2_planar
