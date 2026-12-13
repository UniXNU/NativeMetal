// SPDX-License-Identifier: MIT
// M3b: gen8 (A830 / A840) bindless descriptors (see pm4_a8xx/descriptors_a8xx.h).
// Field placement: Mesa fd6_view.cc fdl6_view_init / fdl6_buffer_view_init for CHIP >= A8XX and the
// a6xx_descriptors.xml / a8xx_descriptors.xml headers of the pinned Mesa (85fda3b36405).

#include "pm4_a8xx/descriptors_a8xx.h"

#include "pm4_a830/descriptors_a830.h"
#include "pm4_a830/mesa_a830_regs.hpp"

#include <cstring>

namespace {

constexpr uint32_t field(uint32_t word, uint32_t mask, uint32_t shift) {
    return (word & mask) >> shift;
}

// enum a6xx_tex_swiz (X, Y, Z, W, ZERO, ONE = 0..5) -> enum a8xx_tex_swiz (Mesa fdl8_swiz).
bool map_swiz(uint32_t a6, uint32_t &a8) {
    switch (a6) {
        case A6XX_TEX_X:    a8 = A8XX_SWIZ_X; return true;
        case A6XX_TEX_Y:    a8 = A8XX_SWIZ_Y; return true;
        case A6XX_TEX_Z:    a8 = A8XX_SWIZ_Z; return true;
        case A6XX_TEX_W:    a8 = A8XX_SWIZ_W; return true;
        case A6XX_TEX_ZERO: a8 = A8XX_SWIZ_ZERO; return true;
        case A6XX_TEX_ONE:  a8 = A8XX_SWIZ_ONE; return true;
        default:            return false;
    }
}

} // namespace

extern "C" {

NmEmitStatus nm_a8xx_texture_descriptor_from_a6xx(const uint32_t a6[16], uint64_t buffer_va, uint32_t out[16]) {
    if (!a6 || !out) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const uint32_t w0 = a6[0], w1 = a6[1], w2 = a6[2], w3 = a6[3];

    // UBWC: the flag buffer fields move to words 4, 5 and 8 (below). Mesa computes one fdl6 UBWC layout for
    // every a6xx..a8xx chip (fd6_layout.c reads no UBWC version), so the A6XX words carry the A8XX values.
    const bool ubwc = (w3 & A6XX_TEX_MEMOBJ_3_FLAG) != 0u;

    const uint32_t tile = field(w0, A6XX_TEX_MEMOBJ_0_TILE_MODE__MASK, A6XX_TEX_MEMOBJ_0_TILE_MODE__SHIFT);
    const bool srgb = (w0 & A6XX_TEX_MEMOBJ_0_SRGB) != 0u;
    const uint32_t samples = field(w0, A6XX_TEX_MEMOBJ_0_SAMPLES__MASK, A6XX_TEX_MEMOBJ_0_SAMPLES__SHIFT);
    const uint32_t fmt = field(w0, A6XX_TEX_MEMOBJ_0_FMT__MASK, A6XX_TEX_MEMOBJ_0_FMT__SHIFT);
    const uint32_t swap = field(w0, A6XX_TEX_MEMOBJ_0_SWAP__MASK, A6XX_TEX_MEMOBJ_0_SWAP__SHIFT);
    uint32_t sx = 0, sy = 0, sz = 0, sw = 0;
    if (!map_swiz(field(w0, A6XX_TEX_MEMOBJ_0_SWIZ_X__MASK, A6XX_TEX_MEMOBJ_0_SWIZ_X__SHIFT), sx) ||
        !map_swiz(field(w0, A6XX_TEX_MEMOBJ_0_SWIZ_Y__MASK, A6XX_TEX_MEMOBJ_0_SWIZ_Y__SHIFT), sy) ||
        !map_swiz(field(w0, A6XX_TEX_MEMOBJ_0_SWIZ_Z__MASK, A6XX_TEX_MEMOBJ_0_SWIZ_Z__SHIFT), sz) ||
        !map_swiz(field(w0, A6XX_TEX_MEMOBJ_0_SWIZ_W__MASK, A6XX_TEX_MEMOBJ_0_SWIZ_W__SHIFT), sw)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t type = field(w2, A6XX_TEX_MEMOBJ_2_TYPE__MASK, A6XX_TEX_MEMOBJ_2_TYPE__SHIFT);
    const uint32_t fmt_swiz =
        A8XX_TEX_MEMOBJ_3_FMT(static_cast<enum a6xx_format>(fmt)) |
        A8XX_TEX_MEMOBJ_3_SWAP(static_cast<enum a3xx_color_swap>(swap)) |
        A8XX_TEX_MEMOBJ_3_SWIZ_X(static_cast<enum a8xx_tex_swiz>(sx)) |
        A8XX_TEX_MEMOBJ_3_SWIZ_Y(static_cast<enum a8xx_tex_swiz>(sy)) |
        A8XX_TEX_MEMOBJ_3_SWIZ_Z(static_cast<enum a8xx_tex_swiz>(sz)) |
        A8XX_TEX_MEMOBJ_3_SWIZ_W(static_cast<enum a8xx_tex_swiz>(sw));
    // WIDTH / HEIGHT (or the buffer element count split across them) sit at the same bits in both layouts.
    const uint32_t dims = w1 & (A6XX_TEX_MEMOBJ_1_WIDTH__MASK | A6XX_TEX_MEMOBJ_1_HEIGHT__MASK);
    const uint32_t mutableen = (w1 & A6XX_TEX_MEMOBJ_1_MUTABLEEN) ? A8XX_TEX_MEMOBJ_5_MUTABLEEN : 0u;

    std::memset(out, 0, NM_A740_BINDLESS_DESC_BYTES);

    if (type == A6XX_TEX_BUFFER) {
        // fdl6_buffer_view_init<A8XX>: exact element VA, no STARTOFFSETTEXELS.
        if (buffer_va == 0ULL) return NM_EMIT_ERR_INVALID_ARGUMENT;
        const uint32_t struct_size =
            field(w2, A6XX_TEX_MEMOBJ_2_STRUCTSIZETEXELS__MASK, A6XX_TEX_MEMOBJ_2_STRUCTSIZETEXELS__SHIFT);
        out[0] = A8XX_TEX_MEMOBJ_0_INSTANCE_DESC_BASE_LO(static_cast<uint32_t>(buffer_va & 0xFFFFFFFFULL));
        out[1] = A8XX_TEX_MEMOBJ_1_INSTANCE_DESC_BASE_HI(static_cast<uint32_t>((buffer_va >> 32u) & 0x1FFFFULL)) |
                 A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) |
                 A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(struct_size);
        out[2] = dims | A8XX_TEX_MEMOBJ_2_SAMPLES(MSAA_ONE);
        out[3] = fmt_swiz;
        out[4] = A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_LINEAR) | (srgb ? A8XX_TEX_MEMOBJ_4_SRGB : 0u);
        return NM_EMIT_OK;
    }

    const uint64_t base = (static_cast<uint64_t>(a6[5] & A6XX_TEX_MEMOBJ_5_BASE_HI__MASK) << 32u) |
                          static_cast<uint64_t>(a6[4] & A6XX_TEX_MEMOBJ_4_BASE_LO__MASK);
    if ((base & 0x3FULL) != 0ULL) return NM_EMIT_ERR_INVALID_ALIGNMENT;  // A8XX BASE_LO is 64-byte aligned
    const uint32_t pitch = field(w2, A6XX_TEX_MEMOBJ_2_PITCH__MASK, A6XX_TEX_MEMOBJ_2_PITCH__SHIFT);
    if (static_cast<uint64_t>(pitch) * 8ULL > A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET__MASK) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;  // TEX_LINE_OFFSET is 24 bits, in bits
    }
    const bool tile_all = (w3 & A6XX_TEX_MEMOBJ_3_TILE_ALL) != 0u;
    const uint32_t mip_or_chroma = field(w0, A6XX_TEX_MEMOBJ_0_MIPLVLS__MASK, A6XX_TEX_MEMOBJ_0_MIPLVLS__SHIFT);

    out[0] = A8XX_TEX_MEMOBJ_0_BASE_LO(static_cast<uint32_t>(base & 0xFFFFFFFFULL));
    out[1] = A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((base >> 32u) & 0x1FFFFULL)) |
             A8XX_TEX_MEMOBJ_1_TYPE(static_cast<enum a6xx_tex_type>(type));
    out[2] = dims | A8XX_TEX_MEMOBJ_2_SAMPLES(static_cast<enum a3xx_msaa_samples>(samples));
    out[3] = fmt_swiz;
    out[4] = A8XX_TEX_MEMOBJ_4_TILE_MODE(static_cast<enum a6xx_tile_mode>(tile)) |
             (tile_all ? A8XX_TEX_MEMOBJ_4_TILE_ALL : 0u) |
             (srgb ? A8XX_TEX_MEMOBJ_4_SRGB : 0u);
    out[5] = mutableen;

    const bool two_plane = (fmt == FMT6_R8_G8B8_2PLANE_420_UNORM || fmt == FMT6_P010);
    if (two_plane && ubwc) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;  // the A740 packer never builds this
    if (two_plane) {
        // DESC multi-plane: no DEPTH / MIN_LINE_OFFSET / array slice / LOD clamp; chroma offsets in word 7.
        const uint64_t plane1 = (static_cast<uint64_t>(a6[8] & A6XX_TEX_MEMOBJ_8_BASE_U_HI__MASK) << 32u) |
                                static_cast<uint64_t>(a6[7] & A6XX_TEX_MEMOBJ_7_BASE_U_LO__MASK);
        const uint32_t plane1_pitch =
            field(a6[6], A6XX_TEX_MEMOBJ_6_PLANE_PITCH__MASK, A6XX_TEX_MEMOBJ_6_PLANE_PITCH__SHIFT);
        if ((plane1 & 0x3FULL) != 0ULL || (plane1_pitch & 0x3Fu) != 0u ||
            (plane1_pitch >> 6u) > (A8XX_TEX_MEMOBJ_9_UV_PITCH__MASK >> A8XX_TEX_MEMOBJ_9_UV_PITCH__SHIFT)) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        out[4] |= A8XX_TEX_MEMOBJ_4_BASE_U_LO(static_cast<uint32_t>(plane1 & 0xFFFFFFFFULL));
        out[5] |= A8XX_TEX_MEMOBJ_5_BASE_U_HI(static_cast<uint32_t>((plane1 >> 32u) & 0x1FFFFULL));
        out[6] = A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET(pitch * 8u) | A8XX_TEX_MEMOBJ_6_MIPLVLS(0u);
        // FDL_CHROMA_LOCATION_MIDPOINT -> UV_OFFSET 0.25 (Mesa fd6_view.cc, CHIP >= A8XX).
        if (w0 & A6XX_TEX_MEMOBJ_0_CHROMA_MIDPOINT_X) out[7] |= A8XX_TEX_MEMOBJ_7_UV_OFFSET_H(0.25f);
        if (w0 & A6XX_TEX_MEMOBJ_0_CHROMA_MIDPOINT_Y) out[7] |= A8XX_TEX_MEMOBJ_7_UV_OFFSET_V(0.25f);
        out[9] = A8XX_TEX_MEMOBJ_9_UV_PITCH(plane1_pitch);  // 2-plane: no V plane (BASE_V = 0)
        return NM_EMIT_OK;
    }

    const uint32_t depth = field(a6[5], A6XX_TEX_MEMOBJ_5_DEPTH__MASK, A6XX_TEX_MEMOBJ_5_DEPTH__SHIFT);
    if (depth > (A8XX_TEX_MEMOBJ_1_DEPTH__MASK >> A8XX_TEX_MEMOBJ_1_DEPTH__SHIFT)) return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    const uint32_t pitchalign = field(w2, A6XX_TEX_MEMOBJ_2_PITCHALIGN__MASK, A6XX_TEX_MEMOBJ_2_PITCHALIGN__SHIFT);
    // ARRAY_PITCH / ARRAY_SLICE_OFFSET and MIN_LAYERSZ / MIN_ARRAY_SLIZE_OFFSET are both 4 KiB units,
    // MIN_LOD_CLAMP is 1/256 in both: the raw field values carry over.
    const uint32_t array_pitch_raw =
        field(w3, A6XX_TEX_MEMOBJ_3_ARRAY_PITCH__MASK, A6XX_TEX_MEMOBJ_3_ARRAY_PITCH__SHIFT);
    const uint32_t min_layersz_raw =
        field(w3, A6XX_TEX_MEMOBJ_3_MIN_LAYERSZ__MASK, A6XX_TEX_MEMOBJ_3_MIN_LAYERSZ__SHIFT);
    const uint32_t min_lod_raw =
        field(a6[6], A6XX_TEX_MEMOBJ_6_MIN_LOD_CLAMP__MASK, A6XX_TEX_MEMOBJ_6_MIN_LOD_CLAMP__SHIFT);

    out[1] |= A8XX_TEX_MEMOBJ_1_DEPTH(depth);
    out[6] = A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET(pitch * 8u) |
             A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET(pitchalign) |
             A8XX_TEX_MEMOBJ_6_MIPLVLS(mip_or_chroma);
    out[7] = ((array_pitch_raw << A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET__SHIFT) &
              A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET__MASK);
    if (type == A6XX_TEX_3D) {
        out[7] |= ((min_layersz_raw << A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET__SHIFT) &
                   A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET__MASK);
    }
    out[9] = (min_lod_raw << A8XX_TEX_MEMOBJ_9_MIN_LOD_CLAMP__SHIFT) & A8XX_TEX_MEMOBJ_9_MIN_LOD_CLAMP__MASK;
    if (ubwc) {
        // Mesa fd6_view.cc fdl6_view_init, CHIP >= A8XX, ubwc_enabled (MIT): FLAG + FLAG_LO in word 4, FLAG_HI +
        // FLAG_BUFFER_PITCH in word 5, FLAG_ARRAY_PITCH + FLAG_BUFFER_LOGW / LOGH in word 8. The A6XX words hold
        // the flag address in 7 / 8, the flag layer size in 64-byte units in 9 (A8XX: 4 KiB units), and the flag
        // pitch (64-byte units in both) with LOGW / LOGH in 10.
        const uint64_t flag = (static_cast<uint64_t>(a6[8] & A6XX_TEX_MEMOBJ_8_FLAG_HI__MASK) << 32u) |
                              static_cast<uint64_t>(a6[7]);
        const uint32_t flag_pitch_raw =
            field(a6[10], A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_PITCH__MASK, A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_PITCH__SHIFT);
        const uint32_t flag_layer_raw = field(a6[9], A6XX_TEX_MEMOBJ_9_FLAG_BUFFER_ARRAY_PITCH__MASK,
                                              A6XX_TEX_MEMOBJ_9_FLAG_BUFFER_ARRAY_PITCH__SHIFT);
        if ((flag & 0x3FULL) != 0ULL || (flag_layer_raw & 0x3Fu) != 0u) return NM_EMIT_ERR_INVALID_ALIGNMENT;
        if (flag_pitch_raw >
                (A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH__MASK >> A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH__SHIFT) ||
            (flag_layer_raw >> 6u) >
                (A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH__MASK >> A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH__SHIFT)) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        out[4] |= A8XX_TEX_MEMOBJ_4_FLAG | A8XX_TEX_MEMOBJ_4_FLAG_LO(static_cast<uint32_t>(flag & 0xFFFFFFFFULL));
        out[5] |= A8XX_TEX_MEMOBJ_5_FLAG_HI(static_cast<uint32_t>((flag >> 32u) & 0x1FFFFULL)) |
                  A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH(flag_pitch_raw << 6u);
        out[8] |= A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH(flag_layer_raw << 6u) |
                  A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGW(field(a6[10], A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_LOGW__MASK,
                                                           A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_LOGW__SHIFT)) |
                  A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGH(field(a6[10], A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_LOGH__MASK,
                                                           A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_LOGH__SHIFT));
    }
    return NM_EMIT_OK;
}

NmEmitStatus nm_a8xx_pack_texture_descriptor_ex(const NmA740TextureDescParams *params,
                                                const uint8_t swizzle_rgba[4],
                                                float min_lod_clamp,
                                                uint32_t out_dwords[16]) {
    if (!params || !out_dwords) return NM_EMIT_ERR_INVALID_ARGUMENT;
    uint32_t a6[16];
    const NmEmitStatus st = nm_a740_pack_texture_descriptor_ex(params, swizzle_rgba, min_lod_clamp, a6);
    if (st != NM_EMIT_OK) return st;
    return nm_a8xx_texture_descriptor_from_a6xx(a6, params->gpu_va, out_dwords);
}

NmEmitStatus nm_a8xx_pack_texture_descriptor(const NmA740TextureDescParams *params, uint32_t out_dwords[16]) {
    return nm_a8xx_pack_texture_descriptor_ex(params, nullptr, 0.0f, out_dwords);
}

NmEmitStatus nm_a8xx_pack_sampler_descriptor(const NmA740SamplerDescParams *params, uint32_t out_dwords[16]) {
    if (!params) return NM_EMIT_ERR_INVALID_ARGUMENT;
    // Same fields, same enum values (NM_A740_* == NM_A830_*: static_asserts below).
    NmA830SamplerDescParams p{};
    p.min_filter = params->min_filter;
    p.mag_filter = params->mag_filter;
    p.mip_filter = params->mip_filter;
    p.max_anisotropy = params->max_anisotropy;
    p.addr_s = params->addr_s;
    p.addr_t = params->addr_t;
    p.addr_r = params->addr_r;
    p.compare_enable = params->compare_enable;
    p.compare_func = params->compare_func;
    p.unnormalized_coords = params->unnormalized_coords;
    p.border_color = params->border_color;
    p.chroma_linear = params->chroma_linear;
    p.lod_min_clamp = params->lod_min_clamp;
    p.lod_max_clamp = params->lod_max_clamp;
    p.lod_bias = params->lod_bias;
    p.border_custom = params->border_custom;
    p.border_index = params->border_index;
    for (int i = 0; i < 4; ++i) p.border_rgba[i] = params->border_rgba[i];
    return nm_a830_pack_sampler_descriptor(&p, out_dwords);
}

NmEmitStatus nm_a8xx_pack_border_color_entry(const float rgba[4], uint32_t out_dwords[32]) {
    return nm_a830_pack_border_color_entry(rgba, out_dwords);
}

NmEmitStatus nm_a8xx_pack_ubo_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]) {
    return nm_a830_pack_ubo_descriptor(gpu_va, size_bytes, out_dwords);
}

NmEmitStatus nm_a8xx_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]) {
    return nm_a830_pack_buffer_descriptor(gpu_va, size_bytes, out_dwords);
}

void nm_a8xx_texture_descriptor_patch_gmem_read(uint32_t d[16], uint32_t gmem_offset, uint32_t tile_pitch_bytes) {
    if (!d) return;
    d[4] = (d[4] & ~(A8XX_TEX_MEMOBJ_4_TILE_MODE__MASK | A8XX_TEX_MEMOBJ_4_FLAG | A8XX_TEX_MEMOBJ_4_TILE_ALL |
                     A8XX_TEX_MEMOBJ_4_FLAG_LO__MASK)) |
           A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_2);
    d[5] &= ~(A8XX_TEX_MEMOBJ_5_FLAG_HI__MASK | A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH__MASK);
    d[3] = (d[3] & ~A8XX_TEX_MEMOBJ_3_SWAP__MASK) | A8XX_TEX_MEMOBJ_3_SWAP(WZYX);
    d[1] = (d[1] & ~(A8XX_TEX_MEMOBJ_1_TYPE__MASK | A8XX_TEX_MEMOBJ_1_DEPTH__MASK | A8XX_TEX_MEMOBJ_1_BASE_HI__MASK)) |
           A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_2D) | A8XX_TEX_MEMOBJ_1_DEPTH(1u);
    d[0] = A8XX_TEX_MEMOBJ_0_BASE_LO(gmem_offset);
    d[6] = (d[6] & ~(A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__MASK | A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET__MASK)) |
           A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET(tile_pitch_bytes * 8u);
    d[7] &= ~A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET__MASK;
    d[8] &= ~(A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH__MASK | A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGW__MASK |
              A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGH__MASK);
}

} // extern "C"

#define NM_SAME_ENUM(x, y) (static_cast<int>(x) == static_cast<int>(y))
static_assert(NM_SAME_ENUM(NM_A740_FILTER_LINEAR, NM_A830_FILTER_LINEAR) &&
              NM_SAME_ENUM(NM_A740_MIP_LINEAR, NM_A830_MIP_LINEAR) && NM_SAME_ENUM(NM_A740_MIP_NONE, NM_A830_MIP_NONE) &&
              NM_SAME_ENUM(NM_A740_ADDR_REPEAT, NM_A830_ADDR_REPEAT) &&
              NM_SAME_ENUM(NM_A740_ADDR_MIRROR_REPEAT, NM_A830_ADDR_MIRROR_REPEAT) &&
              NM_SAME_ENUM(NM_A740_ADDR_CLAMP_TO_BORDER, NM_A830_ADDR_CLAMP_TO_BORDER) &&
              NM_SAME_ENUM(NM_A740_ADDR_MIRROR_CLAMP, NM_A830_ADDR_MIRROR_CLAMP) &&
              NM_SAME_ENUM(NM_A740_BORDER_OPAQUE_BLACK, NM_A830_BORDER_OPAQUE_BLACK) &&
              NM_SAME_ENUM(NM_A740_BORDER_OPAQUE_WHITE, NM_A830_BORDER_OPAQUE_WHITE),
              "A740 and A830 sampler enums must share values");
#undef NM_SAME_ENUM
static_assert(NM_A740_BINDLESS_DESC_BYTES == NM_A830_BINDLESS_DESC_BYTES, "one 64-byte slot for both layouts");
