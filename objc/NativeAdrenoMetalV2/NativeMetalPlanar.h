// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <stdint.h>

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

// Formats that have a pipeline but no texture. Clients create a pipeline for every format they know up front and
// give up when one fails (VideoStabilizationV2 -[affineGPUMetal _createRenderPipelinesForShaders:]).
constexpr uint64_t pipelineFormat(uint64_t format) {
    return format == 588u /* R10Unorm_PACKED */ ? 25u /* R16Float */
        : format == 589u /* RG10Unorm_PACKED */ ? 65u /* RG16Float */ : format;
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
