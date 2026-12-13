/* SPDX-License-Identifier: MIT */
/* M3b: gen8 (A830 / A840) bindless descriptors for the NativeMetal front end, and the per-chip routing of
 * every descriptor packer call (`nm_chip_pack_*`: A7XX chips keep the pm4-a740 packers, byte-identical).
 *
 *  - samplers, UBOs, SSBO buffers: Elden's pm4-a830 packers (descriptors_a830.cpp, the a8xx_descriptors.xml
 *    layout shared by A830 and A840); the A740 parameter structs have the same fields and enum values.
 *  - textures: the pm4-a740 packer computes the descriptor (format / swizzle / tile mode / pitch alignment /
 *    array pitch / 3D min layer size / BC / depth / YCbCr: everything the front end relies on), then each
 *    field is re-encoded in the A8XX_TEX_MEMOBJ layout (Mesa fd6_view.cc fdl6_view_init / fdl6_buffer_view_init,
 *    `CHIP >= A8XX`). The fdl6 layout math is chip-neutral (fd6_layout.c reads no per-chip property outside
 *    UBWC), so the A740 TILE6_3 / linear layouts are the A8XX ones. The UBWC layout is chip-neutral as well
 *    (one fdl6 layout for a6xx..a8xx; the UBWC version only sets the kernel's mode registers), so a UBWC
 *    descriptor is the A740 one with its flag buffer fields moved to the A8XX words 4, 5 and 8.
 * Same 64-byte slot (16 dwords) as A7XX. */
#ifndef NATIVE_METAL_DESCRIPTORS_A8XX_H
#define NATIVE_METAL_DESCRIPTORS_A8XX_H

#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/descriptors_a740.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Gen8 chips (mirrors schema/rust is_gen8_adreno_chip): A830, A830 (KGSL id), A840. */
static inline int nm_chip_is_gen8(uint32_t chip_id) {
    return chip_id == NM_ADRENO830_CHIP_ID || chip_id == NM_ADRENO830_CHIP_ID_KGSL ||
           chip_id == NM_ADRENO840_CHIP_ID;
}

/* Re-encode a 64-byte A6XX/A7XX texture descriptor (as packed by nm_a740_pack_texture_descriptor*) in the
 * A8XX layout. `buffer_va` is the exact element VA of an A6XX_TEX_BUFFER descriptor (A8XX addresses it
 * directly instead of a 64-byte base + STARTOFFSETTEXELS); ignored for other types. */
NmEmitStatus nm_a8xx_texture_descriptor_from_a6xx(const uint32_t a6xx_dwords[16], uint64_t buffer_va,
                                                  uint32_t out_dwords[16]);

/* A8XX texture descriptor from the A740 parameters (see above). */
NmEmitStatus nm_a8xx_pack_texture_descriptor_ex(const NmA740TextureDescParams *params,
                                                const uint8_t swizzle_rgba[4],
                                                float min_lod_clamp,
                                                uint32_t out_dwords[16]);
NmEmitStatus nm_a8xx_pack_texture_descriptor(const NmA740TextureDescParams *params, uint32_t out_dwords[16]);

/* A8XX sampler / UBO / SSBO descriptors (pm4-a830 packers). */
NmEmitStatus nm_a8xx_pack_sampler_descriptor(const NmA740SamplerDescParams *params, uint32_t out_dwords[16]);
/* iceland NMF3 (NM_A840_BORDER): one 128-byte TPL1 border-colour table entry (pm4-a830 packer). */
NmEmitStatus nm_a8xx_pack_border_color_entry(const float rgba[4], uint32_t out_dwords[32]);
NmEmitStatus nm_a8xx_pack_ubo_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]);
NmEmitStatus nm_a8xx_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]);

/* Turn an A8XX texture descriptor into a GMEM (TILE6_2) read of one tile, as Turnip patches input
 * attachments / A2D GMEM sources for CHIP >= A8XX (tu_cmd_buffer.cc tu_emit_input_attachments,
 * tu_clear_blit.cc): TILE6_2, swap WZYX, 2D, MIN_LINE_OFFSET 0, line offset = tile pitch, no flag buffer,
 * no array slice offset, depth 1, TILE_ALL off, and the address is the raw GMEM offset (no GMEM base on gen8). */
void nm_a8xx_texture_descriptor_patch_gmem_read(uint32_t dwords[16], uint32_t gmem_offset, uint32_t tile_pitch_bytes);

/* Per-chip routing used by the front end: gen8 chips get the A8XX encodings, every other chip the
 * pm4-a740 packers unchanged. */
static inline NmEmitStatus nm_chip_pack_texture_descriptor_ex(uint32_t chip_id, const NmA740TextureDescParams *params,
                                                              const uint8_t swizzle_rgba[4], float min_lod_clamp,
                                                              uint32_t out_dwords[16]) {
    return nm_chip_is_gen8(chip_id)
        ? nm_a8xx_pack_texture_descriptor_ex(params, swizzle_rgba, min_lod_clamp, out_dwords)
        : nm_a740_pack_texture_descriptor_ex(params, swizzle_rgba, min_lod_clamp, out_dwords);
}
static inline NmEmitStatus nm_chip_pack_texture_descriptor(uint32_t chip_id, const NmA740TextureDescParams *params,
                                                           uint32_t out_dwords[16]) {
    return nm_chip_is_gen8(chip_id) ? nm_a8xx_pack_texture_descriptor(params, out_dwords)
                                    : nm_a740_pack_texture_descriptor(params, out_dwords);
}
static inline NmEmitStatus nm_chip_pack_sampler_descriptor(uint32_t chip_id, const NmA740SamplerDescParams *params,
                                                           uint32_t out_dwords[16]) {
    return nm_chip_is_gen8(chip_id) ? nm_a8xx_pack_sampler_descriptor(params, out_dwords)
                                    : nm_a740_pack_sampler_descriptor(params, out_dwords);
}
static inline NmEmitStatus nm_chip_pack_ubo_descriptor(uint32_t chip_id, uint64_t gpu_va, uint64_t size_bytes,
                                                       uint32_t out_dwords[16]) {
    return nm_chip_is_gen8(chip_id) ? nm_a8xx_pack_ubo_descriptor(gpu_va, size_bytes, out_dwords)
                                    : nm_a740_pack_ubo_descriptor(gpu_va, size_bytes, out_dwords);
}
static inline NmEmitStatus nm_chip_pack_buffer_descriptor(uint32_t chip_id, uint64_t gpu_va, uint64_t size_bytes,
                                                          uint32_t out_dwords[16]) {
    return nm_chip_is_gen8(chip_id) ? nm_a8xx_pack_buffer_descriptor(gpu_va, size_bytes, out_dwords)
                                    : nm_a740_pack_buffer_descriptor(gpu_va, size_bytes, out_dwords);
}

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_DESCRIPTORS_A8XX_H */
