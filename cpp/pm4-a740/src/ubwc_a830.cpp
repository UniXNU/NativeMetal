// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adreno 830 (0x44050001 / Gen8 / a8xx_gen1) UBWC 5.0 Macrotile & Flag-Buffer Layout Calculator.
// Cross-checked bit-for-bit against pinned Mesa 6faf5977d56f (`fd6_layout.c`, `fd6_view.cc`,
// `tu_image.cc`, `freedreno_devices.py`) and Sm8750Gpu `A830Regs.h` / `A830Cp.cpp`.

#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/ubwc_a830.h"

#include <algorithm>
#include <cstring>

namespace {

constexpr uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1u) / a * a;
}

constexpr uint32_t ceil_div_u32(uint32_t v, uint32_t d) {
    return (v + d - 1u) / d;
}

uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p <= (1u << 30u)) {
        p <<= 1u;
    }
    return p;
}

uint32_t ceil_log2_u32(uint32_t v) {
    if (v <= 1u) return 0u;
    uint32_t bits = 0u;
    uint32_t x = v - 1u;
    while (x > 0u) {
        x >>= 1u;
        bits += 1u;
    }
    return bits;
}

uint32_t ctz_u32(uint32_t v) {
    uint32_t s = 0u;
    while ((v & 1u) == 0u && s < 32u) {
        v >>= 1u;
        s += 1u;
    }
    return s;
}

bool is_r8g8_2comp_format(uint16_t fmt) {
    return fmt == NM_FMT_RG8_UNORM || fmt == NM_FMT_RG8_UNORM_SRGB ||
           fmt == NM_FMT_RG8_SNORM || fmt == NM_FMT_RG8_UINT || fmt == NM_FMT_RG8_SINT;
}

uint32_t base_cpp_ubwc5(uint16_t fmt) {
    // Match Mesa 6faf5977 tu_image.cc:347-366 & freedreno_devices.py (`a830` = a7xx_gen3 + a8xx_gen1):
    // - `has_8bpp_ubwc = false` (A8/R8*/Stencil8 single-plane 8bpp formats never use UBWC).
    // - `ubwc_unorm_snorm_int_compatible = true`, `ubwc_all_formats_compatible = true`,
    //   `supports_uav_ubwc = true`, and Sm8750Gpu enables `rgb565=1, amsbc=1, mode=4` (UBWC 5.0).
    // - Compressed formats, RGB9E5_FLOAT, YUV 422, and STENCIL8 never use UBWC.
    switch (fmt) {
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
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8: return 4u;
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
        default:                            return 0u;
    }
}

bool get_ubwc5_blocksize(uint16_t fmt, uint32_t base_cpp, uint32_t samples,
                         uint32_t &bw_out, uint32_t &bh_out) {
    // Exact match to Mesa 6faf5977 fd6_layout.c:17-76 `fdl6_get_ubwc_blockwidth`.
    if (is_r8g8_2comp_format(fmt) && samples == 1u) {
        bw_out = 16u;
        bh_out = 8u;
        return true;
    }
    if (base_cpp <= 2u && samples > 1u) {
        if (samples == 2u) {
            bw_out = 8u;
            bh_out = 4u;
            return true;
        }
        if (samples == 4u) {
            bw_out = 4u;
            bh_out = 4u;
            return true;
        }
        return false;
    }
    const uint32_t cpp = base_cpp * samples;
    switch (cpp) {
        case 1u:  bw_out = 16u; bh_out = 4u; return true;
        case 2u:  bw_out = 16u; bh_out = 4u; return true;
        case 4u:  bw_out = 16u; bh_out = 4u; return true;
        case 8u:  bw_out = 8u;  bh_out = 4u; return true;
        case 16u: bw_out = 4u;  bh_out = 4u; return true;
        case 32u: bw_out = 4u;  bh_out = 2u; return true;
        default:  return false;
    }
}

NmA830Ubwc5Config default_ubwc5_cfg() {
    return NmA830Ubwc5Config{
        NM_A830_UBWC_VERSION,
        NM_A830_UBWC_HIGHEST_BANK_BIT,
        NM_A830_UBWC_SWIZZLE,
        NM_A830_UBWC_MACROTILE_MODE,
        NM_A830_UBWC_MIN_ACCESS_LENGTH,
    };
}

} // namespace

extern "C" {

void nm_a830_ubwc5_default_config(NmA830Ubwc5Config *out_cfg) {
    if (!out_cfg) return;
    *out_cfg = default_ubwc5_cfg();
}

NmEmitStatus nm_a830_ubwc5_format_info(uint16_t pixel_format,
                                       uint32_t sample_count,
                                       uint32_t *out_bw,
                                       uint32_t *out_bh,
                                       uint32_t *out_cpp,
                                       uint32_t *out_pitchalign_rel,
                                       uint32_t *out_height_align) {
    const uint32_t samples = sample_count ? sample_count : 1u;
    if (samples != 1u && samples != 2u && samples != 4u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t base_cpp = base_cpp_ubwc5(pixel_format);
    if (base_cpp == 0u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    uint32_t bw = 0u, bh = 0u;
    if (!get_ubwc5_blocksize(pixel_format, base_cpp, samples, bw, bh)) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t cpp = base_cpp * samples;
    const uint32_t cpp_shift = ctz_u32(cpp);
    uint32_t pitchalign_rel = cpp_shift;
    uint32_t height_align = 16u;
    if ((is_r8g8_2comp_format(pixel_format) && samples == 1u) || cpp == 1u) {
        pitchalign_rel = 1u;
        height_align = 32u;
    } else if (cpp == 2u) {
        pitchalign_rel = 2u;
    }
    if (out_bw) *out_bw = bw;
    if (out_bh) *out_bh = bh;
    if (out_cpp) *out_cpp = cpp;
    if (out_pitchalign_rel) *out_pitchalign_rel = pitchalign_rel;
    if (out_height_align) *out_height_align = height_align;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_compute_ubwc5_mip_layout(uint32_t width,
                                              uint32_t height,
                                              uint16_t pixel_format,
                                              uint32_t sample_count,
                                              uint32_t mip_levels,
                                              uint32_t layers,
                                              NmA830Ubwc5MipLayout *out_mip_layout) {
    if (!out_mip_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_mip_layout, 0, sizeof(*out_mip_layout));

    if (width == 0u || height == 0u || width > 16384u || height > 16384u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (width < NM_A830_UBWC_MIN_WIDTH) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t samples = sample_count ? sample_count : 1u;
    if (samples != 1u && samples != 2u && samples != 4u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t mips = mip_levels ? mip_levels : 1u;
    const uint32_t nlayers = layers ? layers : 1u;
    if (mips > NM_A830_UBWC_MAX_MIP_LEVELS || nlayers > 2048u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 && (mips > 1u || nlayers > 1u)) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    if (mips > 1u && samples > 1u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    uint32_t bw = 0u, bh = 0u, cpp = 0u, pitchalign_rel = 0u, height_align = 0u;
    NmEmitStatus fst = nm_a830_ubwc5_format_info(
        pixel_format, samples, &bw, &bh, &cpp, &pitchalign_rel, &height_align);
    if (fst != NM_EMIT_OK) {
        return fst;
    }
    const uint32_t pitch_align_bytes = 1u << (pitchalign_rel + 6u);
    const uint64_t raw_row0 = static_cast<uint64_t>(width) * static_cast<uint64_t>(cpp);
    const uint64_t pitch0_64 = align_up_u64(raw_row0, pitch_align_bytes);
    // A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET takes pitch * 8 in 24 bits (max 0x1FFFFF bytes -> 0x1FFFC0 aligned).
    if (pitch0_64 > 0x1FFFC0ULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    const uint32_t pitch0 = static_cast<uint32_t>(pitch0_64);

    // Match Mesa 6faf5977 fd6_layout.c:225-339 (TILE_ALL across all mip levels).
    const uint32_t ubwc_w0_tex = (mips > 1u) ? next_pow2_u32(width) : width;
    const uint32_t ubwc_h0_tex = (mips > 1u) ? next_pow2_u32(height) : height;
    const uint32_t ubwc_h_align =
        (mips > 1u) ? NM_A830_UBWC_FLAG_MIP_H_ALIGN : NM_A830_UBWC_FLAG_HEIGHT_ALIGN;

    const uint32_t ubwc_width0 =
        align_up_u32(ceil_div_u32(ubwc_w0_tex, bw), NM_A830_UBWC_FLAG_PITCH_ALIGN);
    const uint32_t ubwc_height0 =
        align_up_u32(ceil_div_u32(ubwc_h0_tex, bh), ubwc_h_align);

    uint64_t pixel_layer_size = 0ULL;
    uint64_t flag_layer_size = 0ULL;
    uint32_t h0_aligned = 0u;
    for (uint32_t lvl = 0u; lvl < mips; ++lvl) {
        const uint32_t lh = std::max<uint32_t>(1u, height >> lvl);
        const uint32_t l_pitch = align_up_u32(std::max<uint32_t>(1u, pitch0 >> lvl), pitch_align_bytes);
        uint32_t l_h = align_up_u32(lh, height_align);
        if (lvl + 1u == mips) {
            l_h = align_up_u32(l_h, 4u);
        }
        if (lvl == 0u) {
            h0_aligned = l_h;
        }
        const uint64_t l_sz = align_up_u64(
            static_cast<uint64_t>(l_h) * static_cast<uint64_t>(l_pitch),
            NM_A830_UBWC_BASE_ALIGN);
        if (pixel_layer_size > UINT32_MAX || l_sz > UINT32_MAX) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        out_mip_layout->pixel_level_offset[lvl] = static_cast<uint32_t>(pixel_layer_size);
        out_mip_layout->pixel_level_pitch[lvl] = l_pitch;
        out_mip_layout->pixel_level_size[lvl] = static_cast<uint32_t>(l_sz);
        out_mip_layout->pixel_level_height_aligned[lvl] = l_h;
        pixel_layer_size += l_sz;

        const uint32_t mp =
            align_up_u32(std::max<uint32_t>(1u, ubwc_width0 >> lvl), NM_A830_UBWC_FLAG_PITCH_ALIGN);
        const uint32_t mh =
            align_up_u32(std::max<uint32_t>(1u, ubwc_height0 >> lvl), ubwc_h_align);
        const uint64_t m_sz = align_up_u64(
            static_cast<uint64_t>(mp) * static_cast<uint64_t>(mh),
            NM_A830_UBWC_FLAG_PLANE_ALIGN);
        if (flag_layer_size > UINT32_MAX || m_sz > UINT32_MAX) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        out_mip_layout->flag_level_offset[lvl] = static_cast<uint32_t>(flag_layer_size);
        out_mip_layout->flag_level_pitch[lvl] = mp;
        out_mip_layout->flag_level_size[lvl] = static_cast<uint32_t>(m_sz);
        flag_layer_size += m_sz;
    }
    pixel_layer_size = align_up_u64(pixel_layer_size, NM_A830_UBWC_BASE_ALIGN);

    // Hardware bitfield bounds across RB & A8XX TPL1:
    // - RB_DEPTH_FLAG_BUFFER_PITCH.PITCH: 7 bits (ubwc_width0 >> 6 <= 0x7F)
    // - RB_DEPTH_FLAG_BUFFER_PITCH.ARRAY_PITCH: 17 bits ((flag_layer_size >> 2) >> 7 <= 0x1FFFF)
    // - A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH & TPL1_A2D_SRC_TEXTURE_FLAG_PITCH: 8 bits
    // - A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH: 15 bits (flag_layer_size >> 12 <= 0x7FFF)
    if (pixel_layer_size > UINT32_MAX || flag_layer_size > UINT32_MAX ||
        ((ubwc_width0 >> 6u) & 0xFFFFFF80u) != 0u ||
        ((flag_layer_size >> 9u) & 0xFFFE0000ULL) != 0ULL ||
        ((flag_layer_size >> 12u) & 0xFFFF8000ULL) != 0ULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    const uint64_t flag_total = flag_layer_size * static_cast<uint64_t>(nlayers);
    const uint64_t pixel_total = pixel_layer_size * static_cast<uint64_t>(nlayers);
    if (flag_total > UINT64_MAX - pixel_total) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    uint64_t total_bo_bytes = flag_total + pixel_total;
    if (pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        NmA740Tiled63Layout st_layout{};
        NmEmitStatus sst = nm_a740_compute_tiled63_layout(
            width, height, NM_FMT_STENCIL8, samples, 1u, &st_layout);
        if (sst != NM_EMIT_OK) {
            return sst;
        }
        if (total_bo_bytes > UINT64_MAX - static_cast<uint64_t>(st_layout.layer_size)) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        total_bo_bytes += static_cast<uint64_t>(st_layout.layer_size);
    }

    const auto rb_pitch_reg = A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
        .pitch = ubwc_width0,
        .array_pitch = static_cast<uint32_t>(flag_layer_size >> 2u),
    );
    const auto tpl_pitch_reg = TPL1_A2D_SRC_TEXTURE_FLAG_PITCH(
        A8XX, .tpl1_a2d_src_texture_flag_pitch = ubwc_width0);

    out_mip_layout->width0 = width;
    out_mip_layout->height0 = height;
    out_mip_layout->mip_levels = mips;
    out_mip_layout->layers = nlayers;
    out_mip_layout->base.config = default_ubwc5_cfg();
    out_mip_layout->base.block_width = bw;
    out_mip_layout->base.block_height = bh;
    out_mip_layout->base.cpp = cpp;
    out_mip_layout->base.pitchalign_rel = pitchalign_rel;
    out_mip_layout->base.pixel_pitch = pitch0;
    out_mip_layout->base.pixel_height_aligned = h0_aligned;
    out_mip_layout->base.pixel_layer_size = static_cast<uint32_t>(pixel_layer_size);
    out_mip_layout->base.pixel_offset = flag_total;
    out_mip_layout->base.flag_pitch = ubwc_width0;
    out_mip_layout->base.flag_height_aligned = ubwc_height0;
    out_mip_layout->base.flag_layer_size = static_cast<uint32_t>(flag_layer_size);
    out_mip_layout->base.flag_total_bytes = flag_total;
    out_mip_layout->base.flag_logw = ceil_log2_u32(ceil_div_u32(width, bw));
    out_mip_layout->base.flag_logh = ceil_log2_u32(ceil_div_u32(height, bh));
    out_mip_layout->base.flag_pitch_reg_val = static_cast<uint32_t>(rb_pitch_reg.value);
    out_mip_layout->base.tpl_flag_pitch_reg_val = static_cast<uint32_t>(tpl_pitch_reg.value);
    out_mip_layout->base.total_bo_bytes = total_bo_bytes;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_compute_ubwc5_layout(uint32_t width,
                                          uint32_t height,
                                          uint16_t pixel_format,
                                          uint32_t sample_count,
                                          uint32_t mip_levels,
                                          uint32_t layers,
                                          NmA830Ubwc5Layout *out_layout) {
    if (!out_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmA830Ubwc5MipLayout mip{};
    NmEmitStatus st = nm_a830_compute_ubwc5_mip_layout(
        width, height, pixel_format, sample_count, mip_levels, layers, &mip);
    if (st != NM_EMIT_OK) {
        std::memset(out_layout, 0, sizeof(*out_layout));
        return st;
    }
    *out_layout = mip.base;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_validate_ubwc5_surface(uint64_t bo_va,
                                            uint64_t size_bytes,
                                            uint32_t check_size,
                                            uint32_t width,
                                            uint32_t height,
                                            uint32_t stride_bytes,
                                            uint16_t pixel_format,
                                            uint32_t sample_count,
                                            uint32_t mip_levels,
                                            uint32_t layers,
                                            NmA830Ubwc5Layout *out_layout) {
    if (bo_va == 0ULL || (bo_va & (NM_A830_UBWC_BASE_ALIGN - 1u)) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    struct Ubwc5CacheEntry {
        uint32_t width;
        uint32_t height;
        uint16_t pixel_format;
        uint16_t sample_count;
        uint32_t mip_levels;
        uint32_t layers;
        NmA830Ubwc5Layout layout;
        uint8_t valid;
    };
    static thread_local Ubwc5CacheEntry s_cache[8]{};
    const uint32_t h = ((width * 2654435761u) ^ (height * 2246822519u) ^
                        (static_cast<uint32_t>(pixel_format) * 3266489917u) ^
                        (sample_count * 668265263u) ^ (mip_levels << 4u) ^ layers) &
                       7u;
    NmA830Ubwc5Layout tmp{};
    NmA830Ubwc5Layout *dst = out_layout ? out_layout : &tmp;
    auto &ce = s_cache[h];
    if (ce.valid && ce.width == width && ce.height == height &&
        ce.pixel_format == pixel_format && ce.sample_count == static_cast<uint16_t>(sample_count) &&
        ce.mip_levels == mip_levels && ce.layers == layers) {
        *dst = ce.layout;
    } else {
        NmEmitStatus st = nm_a830_compute_ubwc5_layout(
            width, height, pixel_format, sample_count, mip_levels, layers, dst);
        if (st != NM_EMIT_OK) {
            return st;
        }
        ce = {width, height, pixel_format, static_cast<uint16_t>(sample_count),
              mip_levels, layers, *dst, 1u};
    }
    if (stride_bytes != dst->pixel_pitch) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (check_size && size_bytes < dst->total_bo_bytes) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_resolve_att_ubwc5(const NmRenderPassAttachmentDesc *att,
                                       uint32_t sample_count,
                                       uint64_t *out_pixel_va,
                                       uint64_t *out_flag_va,
                                       NmA830Ubwc5Layout *out_layout) {
    if (!att || !out_pixel_va || !out_flag_va || !out_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t samples =
        sample_count ? sample_count : (att->sample_count ? att->sample_count : 1u);
    if ((att->flags & NM_ATT_FLAG_HAS_UBWC_SLICE) == 0u &&
        (att->flags & NM_ATT_FLAG_HAS_EXPLICIT_UBWC) != 0u) {
        if (att->width == 0u || att->height == 0u || att->width > 16384u || att->height > 16384u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (att->va == 0ULL || (att->va & (NM_A830_UBWC_BASE_ALIGN - 1u)) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint32_t flag_delta = att->array_pitch_bytes;
        if (flag_delta == 0u || (flag_delta & (NM_A830_UBWC_BASE_ALIGN - 1u)) != 0u ||
            att->va <= static_cast<uint64_t>(flag_delta)) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        uint32_t bw = 0u, bh = 0u, cpp = 0u, pitchalign_rel = 0u, height_align = 0u;
        NmEmitStatus fst = nm_a830_ubwc5_format_info(
            att->pixel_format, samples, &bw, &bh, &cpp, &pitchalign_rel, &height_align);
        if (fst != NM_EMIT_OK) {
            return fst;
        }
        const uint32_t pitch_align_bytes = 1u << (pitchalign_rel + 6u);
        const uint64_t min_pitch = align_up_u64(
            static_cast<uint64_t>(att->width) * static_cast<uint64_t>(cpp), pitch_align_bytes);
        if (att->stride_bytes < min_pitch || (att->stride_bytes % pitch_align_bytes) != 0u ||
            att->stride_bytes > 0x1FFFC0u) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const uint32_t h_aligned = align_up_u32(att->height, height_align);
        const uint64_t slice_bytes = align_up_u64(
            static_cast<uint64_t>(h_aligned) * static_cast<uint64_t>(att->stride_bytes),
            NM_A830_UBWC_BASE_ALIGN);
        if (slice_bytes > UINT32_MAX || att->size_bytes < slice_bytes) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        const uint32_t flag_pitch =
            ((att->flags >> NM_ATT_FLAG_EXPLICIT_UBWC_PITCH_SHIFT) &
             NM_ATT_FLAG_EXPLICIT_UBWC_PITCH_MASK)
            << 6u;
        const uint32_t flag_layer_size =
            ((att->flags >> NM_ATT_FLAG_EXPLICIT_UBWC_LAYSZ_SHIFT) &
             NM_ATT_FLAG_EXPLICIT_UBWC_LAYSZ_MASK)
            << 12u;
        if (flag_pitch == 0u || ((flag_pitch >> 6u) & 0xFFFFFF80u) != 0u ||
            flag_layer_size == 0u ||
            ((static_cast<uint64_t>(flag_layer_size) >> 9u) & 0xFFFE0000ULL) != 0ULL ||
            ((static_cast<uint64_t>(flag_layer_size) >> 12u) & 0xFFFF8000ULL) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const auto rb_pitch_reg = A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
            .pitch = flag_pitch,
            .array_pitch = flag_layer_size >> 2u,
        );
        const auto tpl_pitch_reg = TPL1_A2D_SRC_TEXTURE_FLAG_PITCH(
            A8XX, .tpl1_a2d_src_texture_flag_pitch = flag_pitch);
        std::memset(out_layout, 0, sizeof(*out_layout));
        out_layout->config = default_ubwc5_cfg();
        out_layout->block_width = bw;
        out_layout->block_height = bh;
        out_layout->cpp = cpp;
        out_layout->pitchalign_rel = pitchalign_rel;
        out_layout->pixel_pitch = att->stride_bytes;
        out_layout->pixel_height_aligned = h_aligned;
        out_layout->pixel_layer_size = static_cast<uint32_t>(slice_bytes);
        out_layout->pixel_offset = flag_delta;
        out_layout->flag_pitch = flag_pitch;
        out_layout->flag_layer_size = flag_layer_size;
        out_layout->flag_total_bytes = flag_layer_size;
        out_layout->flag_logw = ceil_log2_u32(ceil_div_u32(att->width, bw));
        out_layout->flag_logh = ceil_log2_u32(ceil_div_u32(att->height, bh));
        out_layout->flag_pitch_reg_val = static_cast<uint32_t>(rb_pitch_reg.value);
        out_layout->tpl_flag_pitch_reg_val = static_cast<uint32_t>(tpl_pitch_reg.value);
        out_layout->total_bo_bytes = static_cast<uint64_t>(flag_delta) + slice_bytes;
        *out_pixel_va = att->va;
        *out_flag_va = att->va - static_cast<uint64_t>(flag_delta);
        return NM_EMIT_OK;
    }

    uint32_t ubwc_slice = 0u;
    uint32_t ubwc_layers = 1u;
    if ((att->flags & NM_ATT_FLAG_HAS_UBWC_SLICE) != 0u) {
        ubwc_slice = (att->flags >> NM_ATT_FLAG_UBWC_SLICE_SHIFT) & NM_ATT_FLAG_UBWC_SLICE_MASK;
        ubwc_layers = (att->flags >> NM_ATT_FLAG_UBWC_LAYERS_SHIFT) & NM_ATT_FLAG_UBWC_LAYERS_MASK;
        if (ubwc_layers == 0u || ubwc_slice >= ubwc_layers) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }
    NmEmitStatus ust = nm_a830_validate_ubwc5_surface(
        att->va, att->size_bytes, 1u /* check_size */,
        att->width, att->height, att->stride_bytes,
        att->pixel_format, samples, 1u, ubwc_layers, out_layout);
    if (ust != NM_EMIT_OK) {
        return ust;
    }
    *out_flag_va = att->va + static_cast<uint64_t>(ubwc_slice) * out_layout->flag_layer_size;
    *out_pixel_va = att->va + out_layout->pixel_offset +
                    static_cast<uint64_t>(ubwc_slice) * out_layout->pixel_layer_size;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a830_compute_d32s8_stencil_plane_ubwc5(uint32_t width,
                                                       uint32_t height,
                                                       uint32_t sample_count,
                                                       uint64_t *out_stencil_offset,
                                                       NmA740Tiled63Layout *out_stencil_layout) {
    if (!out_stencil_offset || !out_stencil_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmA830Ubwc5Layout d_ubwc{};
    NmEmitStatus dst = nm_a830_compute_ubwc5_layout(
        width, height, NM_FMT_DEPTH32_FLOAT, sample_count, 1u, 1u, &d_ubwc);
    if (dst != NM_EMIT_OK) {
        return dst;
    }
    NmEmitStatus sst = nm_a740_compute_tiled63_layout(
        width, height, NM_FMT_STENCIL8, sample_count, 1u, out_stencil_layout);
    if (sst != NM_EMIT_OK) {
        return sst;
    }
    *out_stencil_offset = d_ubwc.pixel_offset + static_cast<uint64_t>(d_ubwc.pixel_layer_size);
    return NM_EMIT_OK;
}

static void copy_ubwc5_to_common_layout(const NmA830Ubwc5Layout &src, NmA740Ubwc4Layout *dst) {
    dst->block_width = src.block_width;
    dst->block_height = src.block_height;
    dst->cpp = src.cpp;
    dst->pitchalign_rel = src.pitchalign_rel;
    dst->pixel_pitch = src.pixel_pitch;
    dst->pixel_height_aligned = src.pixel_height_aligned;
    dst->pixel_layer_size = src.pixel_layer_size;
    dst->pixel_offset = src.pixel_offset;
    dst->flag_pitch = src.flag_pitch;
    dst->flag_height_aligned = src.flag_height_aligned;
    dst->flag_layer_size = src.flag_layer_size;
    dst->flag_total_bytes = src.flag_total_bytes;
    dst->flag_logw = src.flag_logw;
    dst->flag_logh = src.flag_logh;
    dst->flag_pitch_reg_val = src.flag_pitch_reg_val;
    dst->total_bo_bytes = src.total_bo_bytes;
}

NmEmitStatus nm_compute_ubwc_mip_layout_for_chip(uint32_t chip_id,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 uint16_t pixel_format,
                                                 uint32_t sample_count,
                                                 uint32_t mip_levels,
                                                 uint32_t layers,
                                                 NmA740Ubwc4MipLayout *out_mip_layout) {
    if (!out_mip_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t eff_chip = chip_id ? chip_id : NM_ADRENO740_CHIP_ID;
    const NmGpuProfile *prof = nm_gpu_profile_for_chip(eff_chip);
    if (!prof || !nm_gpu_profile_supports(prof, NM_GPU_SUPPORT_UBWC_DIRECT)) {
        std::memset(out_mip_layout, 0, sizeof(*out_mip_layout));
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    if (prof->gpu_gen == NM_GPU_GEN_A8XX) {
        NmA830Ubwc5MipLayout m5{};
        NmEmitStatus st = nm_a830_compute_ubwc5_mip_layout(
            width, height, pixel_format, sample_count, mip_levels, layers, &m5);
        if (st != NM_EMIT_OK) {
            std::memset(out_mip_layout, 0, sizeof(*out_mip_layout));
            return st;
        }
        std::memset(out_mip_layout, 0, sizeof(*out_mip_layout));
        copy_ubwc5_to_common_layout(m5.base, &out_mip_layout->base);
        out_mip_layout->width0 = m5.width0;
        out_mip_layout->height0 = m5.height0;
        out_mip_layout->mip_levels = m5.mip_levels;
        out_mip_layout->layers = m5.layers;
        static_assert(NM_A830_UBWC_MAX_MIP_LEVELS == NM_A740_UBWC_MAX_MIP_LEVELS,
                      "UBWC max mip levels must match");
        std::memcpy(out_mip_layout->pixel_level_offset, m5.pixel_level_offset,
                    sizeof(out_mip_layout->pixel_level_offset));
        std::memcpy(out_mip_layout->pixel_level_pitch, m5.pixel_level_pitch,
                    sizeof(out_mip_layout->pixel_level_pitch));
        std::memcpy(out_mip_layout->pixel_level_size, m5.pixel_level_size,
                    sizeof(out_mip_layout->pixel_level_size));
        std::memcpy(out_mip_layout->pixel_level_height_aligned, m5.pixel_level_height_aligned,
                    sizeof(out_mip_layout->pixel_level_height_aligned));
        std::memcpy(out_mip_layout->flag_level_offset, m5.flag_level_offset,
                    sizeof(out_mip_layout->flag_level_offset));
        std::memcpy(out_mip_layout->flag_level_pitch, m5.flag_level_pitch,
                    sizeof(out_mip_layout->flag_level_pitch));
        std::memcpy(out_mip_layout->flag_level_size, m5.flag_level_size,
                    sizeof(out_mip_layout->flag_level_size));
        return NM_EMIT_OK;
    }
    return nm_a740_compute_ubwc4_mip_layout(
        width, height, pixel_format, sample_count, mip_levels, layers, out_mip_layout);
}

NmEmitStatus nm_compute_ubwc_layout_for_chip(uint32_t chip_id,
                                             uint32_t width,
                                             uint32_t height,
                                             uint16_t pixel_format,
                                             uint32_t sample_count,
                                             uint32_t mip_levels,
                                             uint32_t layers,
                                             NmA740Ubwc4Layout *out_layout) {
    if (!out_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmA740Ubwc4MipLayout mip{};
    NmEmitStatus st = nm_compute_ubwc_mip_layout_for_chip(
        chip_id, width, height, pixel_format, sample_count, mip_levels, layers, &mip);
    if (st != NM_EMIT_OK) {
        std::memset(out_layout, 0, sizeof(*out_layout));
        return st;
    }
    *out_layout = mip.base;
    return NM_EMIT_OK;
}

NmEmitStatus nm_compute_d32s8_stencil_plane_ubwc_for_chip(uint32_t chip_id,
                                                          uint32_t width,
                                                          uint32_t height,
                                                          uint32_t sample_count,
                                                          uint64_t *out_stencil_offset,
                                                          NmA740Tiled63Layout *out_stencil_layout) {
    const uint32_t eff_chip = chip_id ? chip_id : NM_ADRENO740_CHIP_ID;
    const NmGpuProfile *prof = nm_gpu_profile_for_chip(eff_chip);
    if (!prof || !nm_gpu_profile_supports(prof, NM_GPU_SUPPORT_UBWC_DIRECT)) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    if (prof->gpu_gen == NM_GPU_GEN_A8XX) {
        return nm_a830_compute_d32s8_stencil_plane_ubwc5(
            width, height, sample_count, out_stencil_offset, out_stencil_layout);
    }
    return nm_a740_compute_d32s8_stencil_plane_ubwc(
        width, height, sample_count, out_stencil_offset, out_stencil_layout);
}

} // extern "C"
