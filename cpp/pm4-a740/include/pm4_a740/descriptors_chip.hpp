// SPDX-License-Identifier: BSD-2-Clause-Patent
// Chip-templated bindless descriptor packing (Mesa `enum chip`: A7XX = Adreno 740/750, A8XX =
// Adreno 830). A8XX rearranges the 64-byte texture/image/buffer descriptor and the sampler words
// (Mesa 85fda3b a8xx_descriptors.xml, fd6_view.cc fdl6_view_init / fdl6_buffer_view_init,
// tu_sampler.cc). The C ABI in descriptors_a740.h is the A7XX instantiation plus *_for_chip
// entry points; C++ emit paths templated on CHIP call these directly.
#ifndef NATIVE_METAL_DESCRIPTORS_CHIP_HPP
#define NATIVE_METAL_DESCRIPTORS_CHIP_HPP

#include <cstdint>

#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/mesa_a740_regs.hpp"

namespace nm::pm4 {

// Instantiated for A7XX, and for A8XX in NM_PM4_ENABLE_A8XX builds.
template <chip CHIP>
NmEmitStatus pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]);
template <chip CHIP>
NmEmitStatus pack_buffer_u8_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]);
template <chip CHIP>
NmEmitStatus pack_texture_descriptor(const NmA740TextureDescParams *params, const uint8_t swizzle_rgba[4],
                                     float min_lod_clamp, uint32_t out_dwords[16]);
template <chip CHIP>
NmEmitStatus pack_sampler_descriptor(const NmA740SamplerDescParams *params, uint32_t out_dwords[16]);

// Address of a GMEM surface read as TILE6_2 (texture descriptor base, TPL1_A2D_SRC_TEXTURE_BASE).
// A7XX reads GMEM through the NM_ADRENO740_GMEM_BASE aperture; A8XX takes the bare GMEM offset
// (Turnip tu_emit_input_attachments / r2d_src_gmem: "For gen8, address is simply gmem_offset if
// tile_mode is gmem tiling (TILE6_2)").
template <chip CHIP>
constexpr uint64_t gmem_tile2_va(uint32_t gmem_offset) {
    return (CHIP >= A8XX) ? static_cast<uint64_t>(gmem_offset)
                          : NM_ADRENO740_GMEM_BASE + static_cast<uint64_t>(gmem_offset);
}

// In-place descriptor field patches (Mesa tu_descriptor_set.h tu_desc_set_*).
template <chip CHIP>
inline void desc_set_tile_mode(uint32_t *d, enum a6xx_tile_mode mode) {
    if constexpr (CHIP >= A8XX) {
        d[4] = (d[4] & ~A8XX_TEX_MEMOBJ_4_TILE_MODE__MASK) | A8XX_TEX_MEMOBJ_4_TILE_MODE(mode);
    } else {
        d[0] = (d[0] & ~A6XX_TEX_MEMOBJ_0_TILE_MODE__MASK) | A6XX_TEX_MEMOBJ_0_TILE_MODE(mode);
    }
}

template <chip CHIP>
inline void desc_set_swap(uint32_t *d, enum a3xx_color_swap swap) {
    if constexpr (CHIP >= A8XX) {
        d[3] = (d[3] & ~A8XX_TEX_MEMOBJ_3_SWAP__MASK) | A8XX_TEX_MEMOBJ_3_SWAP(swap);
    } else {
        d[0] = (d[0] & ~A6XX_TEX_MEMOBJ_0_SWAP__MASK) | A6XX_TEX_MEMOBJ_0_SWAP(swap);
    }
}

template <chip CHIP>
inline void desc_set_format(uint32_t *d, enum a6xx_format fmt) {
    if constexpr (CHIP >= A8XX) {
        d[3] = (d[3] & ~A8XX_TEX_MEMOBJ_3_FMT__MASK) | A8XX_TEX_MEMOBJ_3_FMT(fmt);
    } else {
        d[0] = (d[0] & ~A6XX_TEX_MEMOBJ_0_FMT__MASK) | A6XX_TEX_MEMOBJ_0_FMT(fmt);
    }
}

// Layer stride in bytes (4 KiB multiple): A7XX TEX_MEMOBJ_3_ARRAY_PITCH, A8XX
// TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET.
template <chip CHIP>
inline void desc_set_array_pitch(uint32_t *d, uint32_t bytes) {
    if constexpr (CHIP >= A8XX) {
        d[7] = (d[7] & ~A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET__MASK) | A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET(bytes);
    } else {
        d[3] = (d[3] & ~A6XX_TEX_MEMOBJ_3_ARRAY_PITCH__MASK) | A6XX_TEX_MEMOBJ_3_ARRAY_PITCH(bytes);
    }
}

// Image base address (not the A8XX buffer-view INSTANCE_DESC_BASE).
template <chip CHIP>
inline void desc_set_addr(uint32_t *d, uint64_t va) {
    const uint32_t lo = static_cast<uint32_t>(va);
    const uint32_t hi = static_cast<uint32_t>(va >> 32u);
    if constexpr (CHIP >= A8XX) {
        d[0] = (d[0] & ~A8XX_TEX_MEMOBJ_0_BASE_LO__MASK) | A8XX_TEX_MEMOBJ_0_BASE_LO(lo);
        d[1] = (d[1] & ~A8XX_TEX_MEMOBJ_1_BASE_HI__MASK) | A8XX_TEX_MEMOBJ_1_BASE_HI(hi);
    } else {
        d[4] = (d[4] & ~A6XX_TEX_MEMOBJ_4_BASE_LO__MASK) | A6XX_TEX_MEMOBJ_4_BASE_LO(lo);
        d[5] = (d[5] & ~A6XX_TEX_MEMOBJ_5_BASE_HI__MASK) | A6XX_TEX_MEMOBJ_5_BASE_HI(hi);
    }
}

} // namespace nm::pm4

#endif // NATIVE_METAL_DESCRIPTORS_CHIP_HPP
