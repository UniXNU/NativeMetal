/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Adreno 830 (0x44050001 / Gen8) 64-byte Bindless Descriptor Packer (C11/C++20/ObjC++ ABI).
 * Uses Mesa 6faf5977d56f generated a8xx_descriptors.xml.h & a8xx_enums.xml.h builders exclusively.
 * Matches the deterministic desc_set=0 bindless slot map shared across A7xx/A8xx.
 */
#ifndef NATIVE_METAL_DESCRIPTORS_A830_H
#define NATIVE_METAL_DESCRIPTORS_A830_H

#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/descriptors_a740.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Adreno 830 hardware max texel buffer elements (Mesa freedreno_devices.py: (1 << 29) - 1). */
#define NM_A830_MAX_BUFFER_ELEMENTS UINT32_C(0x1FFFFFFF)

/* Pack a 64B A830 SSBO buffer descriptor (A8XX_TEX_MEMOBJ_0..4, FMT6_16_UINT, full 32-bit
 * NUM_ELEMENTS, unaligned byte VA in INSTANCE_DESC_BASE_LO/BASE_HI, zero A7XX emulation words,
 * per Mesa 6faf5977 fd6_view.cc:683-694). */
NmEmitStatus nm_a830_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                            uint32_t out_dwords[16]);

/* Pack a 64B A830 1D R8_UINT buffer texture descriptor (FMT6_8_UINT + A6XX_TEX_BUFFER)
 * for byte-addressed TPL1 reads (Mesa 6faf5977 fd6_view.cc:683-694). */
NmEmitStatus nm_a830_pack_buffer_u8_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                               uint32_t out_dwords[16]);

/* Pack a 64B A830 UBO descriptor (A6XX_UBO_0/1 for bindless ldc.u/ldc.k, identical across
 * A6xx/A7xx/A8xx per Mesa 6faf5977 tu_descriptor_set.cc:1193-1209). */
NmEmitStatus nm_a830_pack_ubo_descriptor(uint64_t gpu_va, uint64_t size_bytes,
                                         uint32_t out_dwords[16]);

/* Pack a 64B A830 texture/image/YCbCr descriptor (A8XX_TEX_MEMOBJ_0..9, identity swizzle,
 * min_lod=0). Rejects UBWC layouts until Phase 4 (UBWC 5.0). */
NmEmitStatus nm_a830_pack_texture_descriptor(const NmA740TextureDescParams *params,
                                             uint32_t out_dwords[16]);

/* Pack a 64B A830 texture descriptor with explicit channel swizzle (NmA740TexSwizzle[4];
 * NULL => identity) and min_lod_clamp. Rejects UBWC layouts until Phase 4 (UBWC 5.0). */
NmEmitStatus nm_a830_pack_texture_descriptor_ex(const NmA740TextureDescParams *params,
                                                const uint8_t swizzle_rgba[4],
                                                float min_lod_clamp,
                                                uint32_t out_dwords[16]);

/* Pack a 64B A830 safe null texture descriptor (FMT6_8_8_8_8_UNORM + TILE6_LINEAR +
 * A6XX_TEX_BUFFER + A8XX_SWIZ_ZERO x4 + NUM_ELEMENTS=0/BASE=0) so unbound slots never
 * expose FMT6_NONE (0) to Gen8 TPL1. */
NmEmitStatus nm_a830_pack_null_texture_descriptor(uint32_t out_dwords[16]);

/* Pack a 16B A830 sampler descriptor (A8XX_TEX_SAMP_0..3) into a 64B bindless slot
 * (words 4..15 zeroed, per Mesa 6faf5977 tu_sampler.cc:116-148). */
NmEmitStatus nm_a830_pack_sampler_descriptor(const NmA740SamplerDescParams *params,
                                             uint32_t out_dwords[16]);

/* Chip-dispatched descriptor packers (Gen7 A740/A750 -> A740 builders; Gen8 A830 -> A830 builders).
 * chip_id == 0 defaults to A740 for backwards compatibility. Unknown chip_ids fail cleanly. */
NmEmitStatus nm_pack_buffer_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                                uint64_t size_bytes, uint32_t out_dwords[16]);
NmEmitStatus nm_pack_buffer_u8_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                                   uint64_t size_bytes, uint32_t out_dwords[16]);
NmEmitStatus nm_pack_ubo_descriptor_for_chip(uint32_t chip_id, uint64_t gpu_va,
                                             uint64_t size_bytes, uint32_t out_dwords[16]);
NmEmitStatus nm_pack_texture_descriptor_for_chip(uint32_t chip_id,
                                                 const NmA740TextureDescParams *params,
                                                 uint32_t out_dwords[16]);
NmEmitStatus nm_pack_texture_descriptor_ex_for_chip(uint32_t chip_id,
                                                    const NmA740TextureDescParams *params,
                                                    const uint8_t swizzle_rgba[4],
                                                    float min_lod_clamp,
                                                    uint32_t out_dwords[16]);
NmEmitStatus nm_pack_null_texture_descriptor_for_chip(uint32_t chip_id,
                                                      uint32_t out_dwords[16]);
NmEmitStatus nm_pack_sampler_descriptor_for_chip(uint32_t chip_id,
                                                 const NmA740SamplerDescParams *params,
                                                 uint32_t out_dwords[16]);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_DESCRIPTORS_A830_H */
