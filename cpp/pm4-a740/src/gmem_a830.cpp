// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adreno 830 (Gen8 / 0x44050001) 12 MiB GMEM Binning, HW VSC & 3-Slice LRZ PM4 Emitter (Phase 4A).
// Cross-checked against Mesa 6faf5977d56f (tu_cmd_buffer.cc, tu_clear_blit.cc, tu_lrz.cc,
// tu_pass.cc, fd6_gmem_cache.h, freedreno_lrz_layout.h, freedreno_devices.py, a6xx.xml).
// Strictly isolated from A740/A750 paths and CP_PROTECT-clean against Sm8750Gpu A830HwInit.h.

#include "gmem_a830.hpp"
#include "sysmem_3d_a830.hpp"

#include "pm4_a740/ubwc_a740.h"
#include "pm4_a740/ubwc_a830.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace {

constexpr uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

constexpr uint32_t ceil_div_u32(uint32_t v, uint32_t d) {
    return (v + d - 1u) / d;
}

uint32_t a830_gmem_format_cpp(uint16_t fmt) {
    if (fmt == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        return 4u; // depth plane = 4B; separate stencil plane = 1B
    }
    return nm::pm4::a830::a830_pixel_format_bpp(fmt);
}

bool a830_is_pure_uint(uint16_t fmt) {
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

bool a830_is_pure_sint(uint16_t fmt) {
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

bool a830_is_pure_int(uint16_t fmt) {
    return a830_is_pure_uint(fmt) || a830_is_pure_sint(fmt);
}

enum a6xx_format a830_map_color_fmt(uint16_t fmt, enum a3xx_color_swap &swap, bool &srgb) {
    enum adreno_2d_ifmt dummy_ifmt{};
    if (fmt == NM_FMT_DEPTH16_UNORM || fmt == NM_FMT_DEPTH32_FLOAT ||
        fmt == NM_FMT_STENCIL8 || fmt == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        swap = WZYX;
        srgb = false;
        return FMT6_NONE;
    }
    return nm::pm4::a830::map_a830_pixel_format(fmt, swap, dummy_ifmt, srgb);
}

enum a6xx_depth_format a830_map_depth_fmt(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_DEPTH16_UNORM:          return DEPTH6_16;
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8: return DEPTH6_32;
        default:                            return DEPTH6_NONE;
    }
}

enum a3xx_msaa_samples a830_map_samples(uint32_t sample_count, bool &msaa_disable) {
    switch (sample_count) {
        case 2u: msaa_disable = false; return MSAA_TWO;
        case 4u: msaa_disable = false; return MSAA_FOUR;
        default: msaa_disable = true; return MSAA_ONE;
    }
}

enum adreno_compare_func a830_map_compare_func(uint32_t f) {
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

enum adreno_stencil_op a830_map_stencil_op(uint32_t op) {
    switch (op & 0x7u) {
        case 1u: return STENCIL_ZERO;
        case 2u: return STENCIL_REPLACE;
        case 3u: return STENCIL_INCR_CLAMP;
        case 4u: return STENCIL_DECR_CLAMP;
        case 5u: return STENCIL_INVERT;
        case 6u: return STENCIL_INCR_WRAP;
        case 7u: return STENCIL_DECR_WRAP;
        default: return STENCIL_KEEP;
    }
}

void a830_extract_stencil_actions(const NmRenderPassAttachmentDesc &ds,
                                  uint32_t &s_load, uint32_t &s_store) {
    if ((ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) != 0u) {
        s_load = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK;
        s_store = (ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK;
    } else {
        s_load = ds.load_action;
        s_store = ds.store_action;
    }
}

bool a830_resolve_needs_cp_blit(const NmRenderPassAttachmentDesc &dst,
                                uint32_t render_w, uint32_t render_h) {
    if (!nm_a830_gmem_blit_can_resolve(dst.pixel_format)) return true;
    if (dst.layout != NM_LAYOUT_LINEAR) return false;
    const uint64_t cpp = a830_gmem_format_cpp(dst.pixel_format);
    const uint64_t aligned_w = align_up_u32(render_w, NM_A830_GMEM_ALIGN_W);
    const uint64_t aligned_h = align_up_u32(render_h, NM_A830_GMEM_ALIGN_H);
    return !(dst.stride_bytes >= aligned_w * cpp &&
             dst.size_bytes >= static_cast<uint64_t>(dst.stride_bytes) * aligned_h);
}

bool a830_color_store_uses_cp_blit(const NmRenderPassAttachmentDesc &att,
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
    if (a830_map_color_fmt(att.pixel_format, sw, srgb) == FMT6_NONE) return false;
    const uint64_t cpp = a830_gmem_format_cpp(att.pixel_format);
    if (cpp == 0u) return false;
    const uint32_t aligned_w = align_up_u32(render_w, NM_A830_GMEM_ALIGN_W);
    const uint32_t aligned_h = align_up_u32(render_h, NM_A830_GMEM_ALIGN_H);
    if (att.layout == NM_LAYOUT_LINEAR &&
        !(att.stride_bytes >= static_cast<uint64_t>(aligned_w) * cpp &&
          att.size_bytes >= static_cast<uint64_t>(att.stride_bytes) * aligned_h)) {
        return true;
    }
    if (att.load_action == NM_LOAD_ACTION_LOAD) return false;
    return (aligned_w > render_w && att.width > render_w) ||
           (aligned_h > render_h && att.height > render_h);
}

bool a830_att_safe_for_gmem(const NmRenderPassAttachmentDesc &att,
                            uint32_t render_w, uint32_t render_h,
                            uint32_t cpp, uint32_t samples,
                            bool is_color, bool is_resolve_target) {
    if (att.width < render_w || att.height < render_h || cpp == 0u) return false;
    if (att.layout != NM_LAYOUT_LINEAR && att.layout != NM_LAYOUT_TILED_6_3 &&
        att.layout != NM_LAYOUT_UBWC_4) {
        return false;
    }
    const uint32_t eff_samples = samples ? samples : 1u;

    if (!is_resolve_target) {
        if (att.load_action != NM_LOAD_ACTION_DONT_CARE &&
            att.load_action != NM_LOAD_ACTION_LOAD &&
            att.load_action != NM_LOAD_ACTION_CLEAR) {
            return false;
        }
        const bool is_msaa_res =
            (att.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        if (att.store_action != NM_STORE_ACTION_DONT_CARE &&
            att.store_action != NM_STORE_ACTION_STORE &&
            !(is_color && is_msaa_res && eff_samples > 1u)) {
            return false;
        }
    }

    if (att.pixel_format == NM_FMT_STENCIL8 || att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        const bool is_s8_only = (att.pixel_format == NM_FMT_STENCIL8);
        if (is_resolve_target) return false;
        if (is_s8_only && att.layout == NM_LAYOUT_UBWC_4) return false;
        uint32_t s_load = 0u, s_store = 0u;
        a830_extract_stencil_actions(att, s_load, s_store);
        if (s_load != NM_LOAD_ACTION_DONT_CARE &&
            s_load != NM_LOAD_ACTION_LOAD &&
            s_load != NM_LOAD_ACTION_CLEAR) {
            return false;
        }
        if (s_store != NM_STORE_ACTION_DONT_CARE && s_store != NM_STORE_ACTION_STORE) {
            return false;
        }
        const bool depth_io = !is_s8_only &&
            (att.load_action == NM_LOAD_ACTION_LOAD || att.store_action == NM_STORE_ACTION_STORE);
        const bool stencil_io = (s_load == NM_LOAD_ACTION_LOAD || s_store == NM_STORE_ACTION_STORE);
        if (!depth_io && !stencil_io) {
            return (att.va & 0x3FULL) == 0ULL && (att.stride_bytes & 0x3Fu) == 0u;
        }
        const uint32_t aligned_w = align_up_u32(render_w, NM_A830_GMEM_ALIGN_W);
        const uint32_t aligned_h = align_up_u32(render_h, NM_A830_GMEM_ALIGN_H);
        if (!is_s8_only && att.layout == NM_LAYOUT_UBWC_4) {
            NmA830Ubwc5Layout ubwc{};
            uint64_t pva = 0ULL, fva = 0ULL;
            if (nm_a830_resolve_att_ubwc5(&att, eff_samples, &pva, &fva, &ubwc) != NM_EMIT_OK) {
                return false;
            }
            if (ubwc.pixel_pitch < static_cast<uint64_t>(aligned_w) * ubwc.cpp ||
                ubwc.pixel_height_aligned < aligned_h) {
                return false;
            }
            uint64_t st_off = 0ULL;
            NmA740Tiled63Layout st_layout{};
            if (nm_a830_compute_d32s8_stencil_plane_ubwc5(
                    att.width, att.height, eff_samples, &st_off, &st_layout) != NM_EMIT_OK) {
                return false;
            }
            return st_layout.pixel_pitch >= static_cast<uint64_t>(aligned_w) * st_layout.cpp &&
                   st_layout.pixel_height_aligned >= aligned_h &&
                   att.size_bytes >= st_off + st_layout.layer_size;
        }
        if (att.layout != NM_LAYOUT_TILED_6_3) return false;
        NmA740Tiled63Layout tiled{};
        if (nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u, att.width, att.height, att.stride_bytes,
                att.pixel_format, eff_samples, 1u, &tiled) != NM_EMIT_OK) {
            return false;
        }
        if (tiled.pixel_pitch < static_cast<uint64_t>(aligned_w) * tiled.cpp ||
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
            if (st_layout.pixel_pitch < static_cast<uint64_t>(aligned_w) * st_layout.cpp ||
                st_layout.pixel_height_aligned < aligned_h ||
                att.size_bytes < st_off + st_layout.layer_size) {
                return false;
            }
        }
        return true;
    }

    const bool needs_mem_io = is_resolve_target ||
        (att.load_action == NM_LOAD_ACTION_LOAD) ||
        (att.store_action == NM_STORE_ACTION_STORE) ||
        (att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);

    if (!is_color && needs_mem_io && att.layout == NM_LAYOUT_LINEAR) {
        return false;
    }

    if (att.layout == NM_LAYOUT_UBWC_4) {
        if (!needs_mem_io && att.va == 0ULL) {
            return (att.stride_bytes & 0x3Fu) == 0u;
        }
        NmA830Ubwc5Layout ubwc{};
        uint64_t pva = 0ULL, fva = 0ULL;
        if (nm_a830_resolve_att_ubwc5(&att, eff_samples, &pva, &fva, &ubwc) != NM_EMIT_OK) {
            return false;
        }
        const uint32_t aligned_w = align_up_u32(render_w, NM_A830_GMEM_ALIGN_W);
        const uint32_t aligned_h = align_up_u32(render_h, NM_A830_GMEM_ALIGN_H);
        return ubwc.pixel_pitch >= static_cast<uint64_t>(aligned_w) * ubwc.cpp &&
               ubwc.pixel_height_aligned >= aligned_h;
    }

    if (att.layout == NM_LAYOUT_TILED_6_3) {
        if (!needs_mem_io && att.va == 0ULL) {
            return (att.stride_bytes & 0x3Fu) == 0u;
        }
        NmA740Tiled63Layout tiled{};
        if (nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u, att.width, att.height, att.stride_bytes,
                att.pixel_format, eff_samples, 1u, &tiled) != NM_EMIT_OK) {
            return false;
        }
        const uint32_t aligned_w = align_up_u32(render_w, NM_A830_GMEM_ALIGN_W);
        const uint32_t aligned_h = align_up_u32(render_h, NM_A830_GMEM_ALIGN_H);
        return tiled.pixel_pitch >= static_cast<uint64_t>(aligned_w) * tiled.cpp &&
               tiled.pixel_height_aligned >= aligned_h;
    }

    if (!needs_mem_io) {
        return (att.va & 0x3FULL) == 0ULL && (att.stride_bytes & 0x3Fu) == 0u;
    }
    if (att.va == 0ULL || (att.va & 0x3FULL) != 0ULL) return false;
    if (att.stride_bytes == 0u || (att.stride_bytes & 0x3Fu) != 0u) return false;

    if (is_resolve_target && !nm_a830_gmem_blit_can_resolve(att.pixel_format)) {
        const uint64_t min_row = static_cast<uint64_t>(render_w) * cpp;
        const uint64_t min_bytes = static_cast<uint64_t>(att.stride_bytes) * render_h;
        return att.stride_bytes >= min_row && att.size_bytes >= min_bytes;
    }
    if (!is_resolve_target && is_color && eff_samples == 1u &&
        att.load_action != NM_LOAD_ACTION_LOAD && att.store_action == NM_STORE_ACTION_STORE) {
        const uint64_t row_bytes = static_cast<uint64_t>(render_w) * cpp;
        const uint64_t min_bytes =
            static_cast<uint64_t>(render_h - 1u) * att.stride_bytes + row_bytes;
        return att.stride_bytes >= row_bytes && att.size_bytes >= min_bytes;
    }

    const uint64_t eff_cpp = static_cast<uint64_t>(cpp) * eff_samples;
    const uint32_t aligned_w = align_up_u32(render_w, NM_A830_GMEM_ALIGN_W);
    const uint32_t aligned_h = align_up_u32(render_h, NM_A830_GMEM_ALIGN_H);
    if ((render_w % NM_A830_GMEM_ALIGN_W == 0u) && (render_h % NM_A830_GMEM_ALIGN_H == 0u)) {
        const uint64_t min_bytes = static_cast<uint64_t>(att.stride_bytes) * render_h;
        return att.stride_bytes >= static_cast<uint64_t>(render_w) * eff_cpp &&
               att.size_bytes >= min_bytes;
    }
    const uint64_t padded_row = static_cast<uint64_t>(aligned_w) * eff_cpp;
    const uint64_t padded_bytes = static_cast<uint64_t>(att.stride_bytes) * aligned_h;
    return att.stride_bytes >= padded_row && att.size_bytes >= padded_bytes;
}

enum class A830ResolveAspect { Color, Depth, Stencil };

// Match Mesa 6faf5977 tu_clear_blit.cc:4890-4919 clear_gmem_attachment<A8XX>.
NmEmitStatus emit_a830_resolve_clear(nm::pm4::a830::Gen8IbWriter &writer,
                                     const NmRenderPassAttachmentDesc &att,
                                     uint32_t gmem_offset,
                                     uint32_t sample_count,
                                     uint32_t buffer_id,
                                     A830ResolveAspect aspect,
                                     const uint32_t clear_vals[4],
                                     uint32_t x0, uint32_t y0,
                                     uint32_t x2, uint32_t y2) {
    bool msaa_dis = true;
    const auto hw_samples = a830_map_samples(sample_count ? sample_count : 1u, msaa_dis);

    enum a3xx_color_swap sw = WZYX;
    bool srgb = false;
    enum a6xx_format hw_fmt = FMT6_NONE;
    if (aspect == A830ResolveAspect::Stencil) {
        hw_fmt = FMT6_8_UINT;
    } else if (aspect == A830ResolveAspect::Depth) {
        if (att.pixel_format == NM_FMT_DEPTH16_UNORM) {
            hw_fmt = FMT6_16_UNORM;
        } else if (att.pixel_format == NM_FMT_DEPTH32_FLOAT ||
                   att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
            hw_fmt = FMT6_32_FLOAT;
        } else {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
    } else {
        hw_fmt = a830_map_color_fmt(att.pixel_format, sw, srgb);
        if (hw_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }

    const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = x0, .y = y0);
    const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = x2, .y = y2);
    const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
    NmEmitStatus st = writer.emit_pkt4(rc1.reg, rc12, 2u);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(.samples = hw_samples));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(.color_format = hw_fmt));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
        .type = BLIT_EVENT_CLEAR,
        .clear_mask = 0xFu,
        .buffer_id = buffer_id,
    ));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(.dword = gmem_offset));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_RESOLVE_CNTL_0(.yuv_plane_id = 0u));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, clear_vals, 4u);
    if (st != NM_EMIT_OK) return st;

    return writer.emit_event(CCU_RESOLVE);
}

// Match Mesa 6faf5977 tu_clear_blit.cc:2346-2397 event_blit_setup + event_blit_run<A8XX>.
NmEmitStatus emit_a830_resolve_mem_blit(nm::pm4::a830::Gen8IbWriter &writer,
                                        const NmRenderPassAttachmentDesc &att,
                                        uint32_t gmem_offset,
                                        uint32_t gmem_sample_count,
                                        uint32_t sys_sample_count,
                                        uint32_t buffer_id,
                                        A830ResolveAspect aspect,
                                        enum a6xx_blit_event_type op_type,
                                        uint32_t scissor_x0, uint32_t scissor_y0,
                                        uint32_t scissor_x2, uint32_t scissor_y2) {
    bool gmem_msaa_dis = true;
    const auto gmem_hw_samples = a830_map_samples(gmem_sample_count ? gmem_sample_count : 1u, gmem_msaa_dis);
    bool sys_msaa_dis = true;
    const uint32_t eff_sys_samples = sys_sample_count ? sys_sample_count : 1u;
    const auto sys_hw_samples = a830_map_samples(eff_sys_samples, sys_msaa_dis);

    const bool is_ds = (aspect != A830ResolveAspect::Color);
    enum a3xx_color_swap sw = WZYX;
    bool srgb = false;
    enum a6xx_format hw_fmt = FMT6_NONE;
    bool is_ubwc = false;
    uint64_t pixel_va = att.va;
    uint64_t flag_va = 0ULL;
    uint32_t eff_pitch = att.stride_bytes;
    NmA830Ubwc5Layout ubwc{};

    if (aspect == A830ResolveAspect::Stencil) {
        if (att.layout != NM_LAYOUT_TILED_6_3 &&
            !(att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 && att.layout == NM_LAYOUT_UBWC_4)) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        hw_fmt = FMT6_8_UINT;
        sw = WZYX;
        if (att.pixel_format == NM_FMT_STENCIL8) {
            NmA740Tiled63Layout tiled{};
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u, att.width, att.height, att.stride_bytes,
                NM_FMT_STENCIL8, eff_sys_samples, 1u, &tiled);
            if (tst != NM_EMIT_OK) return tst;
            pixel_va = att.va;
            eff_pitch = tiled.pixel_pitch;
        } else if (att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
            uint64_t st_off = 0ULL;
            NmA740Tiled63Layout st_layout{};
            if (att.layout == NM_LAYOUT_UBWC_4) {
                uint64_t dpva = 0ULL, dfva = 0ULL;
                NmEmitStatus ust = nm_a830_resolve_att_ubwc5(&att, eff_sys_samples, &dpva, &dfva, &ubwc);
                if (ust != NM_EMIT_OK) return ust;
                NmEmitStatus sst = nm_a830_compute_d32s8_stencil_plane_ubwc5(
                    att.width, att.height, eff_sys_samples, &st_off, &st_layout);
                if (sst != NM_EMIT_OK) return sst;
            } else {
                NmA740Tiled63Layout d32s8{};
                NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                    att.va, att.size_bytes, 1u, att.width, att.height, att.stride_bytes,
                    NM_FMT_DEPTH32_FLOAT_STENCIL8, eff_sys_samples, 1u, &d32s8);
                if (tst != NM_EMIT_OK) return tst;
                NmEmitStatus sst = nm_a740_compute_d32s8_stencil_plane(
                    att.width, att.height, att.stride_bytes, eff_sys_samples, &st_off, &st_layout);
                if (sst != NM_EMIT_OK) return sst;
            }
            if (att.size_bytes < st_off + st_layout.layer_size) return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            pixel_va = att.va + st_off;
            eff_pitch = st_layout.pixel_pitch;
        } else {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
    } else if (aspect == A830ResolveAspect::Depth) {
        if (att.layout == NM_LAYOUT_LINEAR) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        if (att.pixel_format == NM_FMT_DEPTH16_UNORM) {
            hw_fmt = FMT6_16_UNORM;
        } else if (att.pixel_format == NM_FMT_DEPTH32_FLOAT ||
                   att.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
            hw_fmt = FMT6_32_FLOAT;
        } else {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        is_ubwc = (att.layout == NM_LAYOUT_UBWC_4);
        if (is_ubwc) {
            NmEmitStatus ust = nm_a830_resolve_att_ubwc5(
                &att, eff_sys_samples, &pixel_va, &flag_va, &ubwc);
            if (ust != NM_EMIT_OK) return ust;
            eff_pitch = ubwc.pixel_pitch;
        } else if (att.layout == NM_LAYOUT_TILED_6_3) {
            NmA740Tiled63Layout tiled{};
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u, att.width, att.height, att.stride_bytes,
                att.pixel_format, eff_sys_samples, 1u, &tiled);
            if (tst != NM_EMIT_OK) return tst;
            eff_pitch = tiled.pixel_pitch;
        } else {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    } else {
        hw_fmt = a830_map_color_fmt(att.pixel_format, sw, srgb);
        if (hw_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        is_ubwc = (att.layout == NM_LAYOUT_UBWC_4);
        if (is_ubwc) {
            NmEmitStatus ust = nm_a830_resolve_att_ubwc5(
                &att, eff_sys_samples, &pixel_va, &flag_va, &ubwc);
            if (ust != NM_EMIT_OK) return ust;
            eff_pitch = ubwc.pixel_pitch;
        } else if (att.layout == NM_LAYOUT_TILED_6_3) {
            NmA740Tiled63Layout tiled{};
            NmEmitStatus tst = nm_a740_validate_tiled63_surface(
                att.va, att.size_bytes, 1u, att.width, att.height, att.stride_bytes,
                att.pixel_format, eff_sys_samples, 1u, &tiled);
            if (tst != NM_EMIT_OK) return tst;
            eff_pitch = tiled.pixel_pitch;
        }
    }

    const enum a6xx_tile_mode tile_mode =
        (is_ds || is_ubwc || att.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
    const enum a3xx_color_swap eff_sw = (tile_mode != TILE6_LINEAR) ? WZYX : sw;

    const auto rc1 = A6XX_RB_RESOLVE_CNTL_1(.x = scissor_x0, .y = scissor_y0);
    const auto rc2 = A6XX_RB_RESOLVE_CNTL_2(.x = scissor_x2, .y = scissor_y2);
    const uint32_t rc12[2] = {static_cast<uint32_t>(rc1.value), static_cast<uint32_t>(rc2.value)};
    NmEmitStatus st = writer.emit_pkt4(rc1.reg, rc12, 2u);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(.samples = gmem_hw_samples));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_RESOLVE_CNTL_0(.yuv_plane_id = 0u));
    if (st != NM_EMIT_OK) return st;

    const bool is_pure_int = !is_ds && a830_is_pure_int(att.pixel_format);
    st = writer.emit_reg32(A6XX_RB_RESOLVE_OPERATION(
        .type = op_type,
        .sample_0 = is_ds || is_pure_int,
        .depth = is_ds,
        .clear_mask = 0u,
        .buffer_id = buffer_id,
    ));
    if (st != NM_EMIT_OK) return st;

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
    st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, sys_words, 4u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t sys_flags[3] = {
        is_ubwc ? static_cast<uint32_t>(flag_va & 0xFFFFFFFFu) : 0u,
        is_ubwc ? static_cast<uint32_t>((flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
        is_ubwc ? ubwc.flag_pitch_reg_val : 0u,
    };
    st = writer.emit_pkt4(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, sys_flags, 3u);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(.dword = gmem_offset));
    if (st != NM_EMIT_OK) return st;

    return writer.emit_event(CCU_RESOLVE);
}

// Match Mesa 6faf5977 tu_clear_blit.cc:5975-6064 store_cp_blit<A8XX>:
// CRITICAL GEN8 DIFFERENCE (line 6020-6026):
// For Gen8 (A8XX), when tile_mode == TILE6_2 (GMEM tiling), TPL1_A2D_SRC_TEXTURE_BASE
// takes raw `gmem_offset` WITHOUT adding `gmem_base` (0x04000000)!
NmEmitStatus emit_a830_gmem_store_cp_blit(nm::pm4::a830::Gen8IbWriter &writer,
                                          const NmRenderPassAttachmentDesc &dst_1x,
                                          uint32_t gmem_offset,
                                          uint32_t gmem_sample_count,
                                          uint32_t gmem_cpp,
                                          uint32_t bin_w,
                                          uint32_t render_w,
                                          uint32_t render_h) {
    if (gmem_sample_count == 0u || render_w == 0u || render_h == 0u ||
        dst_1x.width < render_w || dst_1x.height < render_h) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    enum a3xx_color_swap dst_sw = WZYX;
    enum adreno_2d_ifmt dst_ifmt = R2D_UNORM8;
    bool dst_srgb = false;
    const auto dst_hw_fmt =
        nm::pm4::a830::map_a830_pixel_format(dst_1x.pixel_format, dst_sw, dst_ifmt, dst_srgb);
    if (dst_hw_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;

    const auto src_hw_fmt =
        (dst_hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_10_10_10_2_UNORM : dst_hw_fmt;
    const auto sp_hw_fmt = nm::pm4::a830::map_a830_a2d_sp_fmt(dst_hw_fmt);

    const bool dst_is_ubwc = (dst_1x.layout == NM_LAYOUT_UBWC_4);
    uint64_t dst_pixel_va = dst_1x.va;
    uint64_t dst_flag_va = 0ULL;
    uint32_t dst_eff_pitch = dst_1x.stride_bytes;
    NmA830Ubwc5Layout dst_ubwc{};
    if (dst_is_ubwc) {
        NmEmitStatus ust = nm_a830_resolve_att_ubwc5(
            &dst_1x, 1u, &dst_pixel_va, &dst_flag_va, &dst_ubwc);
        if (ust != NM_EMIT_OK) return ust;
        dst_eff_pitch = dst_ubwc.pixel_pitch;
    } else if (dst_1x.layout == NM_LAYOUT_TILED_6_3) {
        NmA740Tiled63Layout tiled{};
        NmEmitStatus tst = nm_a740_validate_tiled63_surface(
            dst_1x.va, dst_1x.size_bytes, 1u, dst_1x.width, dst_1x.height, dst_1x.stride_bytes,
            dst_1x.pixel_format, 1u, 1u, &tiled);
        if (tst != NM_EMIT_OK) return tst;
        dst_eff_pitch = tiled.pixel_pitch;
    } else if (dst_1x.va == 0ULL || (dst_1x.va & 0x3FULL) != 0ULL ||
               dst_1x.stride_bytes == 0u || (dst_1x.stride_bytes & 0x3Fu) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }

    const enum a6xx_tile_mode dst_tile =
        (dst_is_ubwc || dst_1x.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
    const enum a3xx_color_swap dst_eff_sw = (dst_tile != TILE6_LINEAR) ? WZYX : dst_sw;
    bool dummy_dis = false;
    const auto gmem_hw_samples = a830_map_samples(gmem_sample_count, dummy_dis);

    // Gen8 TILE6_2 GMEM address: raw gmem_offset (NO gmem_base!).
    const uint64_t gmem_src_addr = static_cast<uint64_t>(gmem_offset);

    const auto d_tl = GRAS_A2D_DEST_TL(A8XX, .x = 0u, .y = 0u);
    const auto d_br = GRAS_A2D_DEST_BR(A8XX, .x = render_w - 1u, .y = render_h - 1u);
    const uint32_t dest_rect[2] = {static_cast<uint32_t>(d_tl.value), static_cast<uint32_t>(d_br.value)};
    NmEmitStatus st = writer.emit_pkt4(d_tl.reg, dest_rect, 2u);
    if (st != NM_EMIT_OK) return st;

    const auto sx0 = GRAS_A2D_SRC_XMIN(A8XX, .gras_a2d_src_xmin = 0);
    const auto sx1 = GRAS_A2D_SRC_XMAX(A8XX, .gras_a2d_src_xmax = static_cast<int32_t>(render_w - 1u));
    const auto sy0 = GRAS_A2D_SRC_YMIN(A8XX, .gras_a2d_src_ymin = 0);
    const auto sy1 = GRAS_A2D_SRC_YMAX(A8XX, .gras_a2d_src_ymax = static_cast<int32_t>(render_h - 1u));
    const uint32_t src_rect[4] = {
        static_cast<uint32_t>(sx0.value), static_cast<uint32_t>(sx1.value),
        static_cast<uint32_t>(sy0.value), static_cast<uint32_t>(sy1.value),
    };
    st = writer.emit_pkt4(sx0.reg, src_rect, 4u);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
        .rotate = ROTATE_0, .solid_color = false, .color_format = dst_hw_fmt,
        .scissor = true, .mask = 0xFu, .ifmt = dst_ifmt, .raster_mode = TYPE_TILED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
        A8XX, .rotate = ROTATE_0, .solid_color = false, .color_format = dst_hw_fmt,
        .scissor = true, .mask = 0xFu, .ifmt = dst_ifmt, .raster_mode = TYPE_TILED));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(A8XX, .raw_copy = false, .type = A6XX_TEX_2D));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
        A8XX,
        .half_precision = nm::pm4::a830::map_a830_a2d_half_precision(dst_1x.pixel_format),
        .ifmt_type = nm::pm4::a830::map_a830_a2d_output_ifmt(dst_1x.pixel_format),
        .color_format = sp_hw_fmt,
        .srgb = dst_srgb,
        .mask = 0xFu));
    if (st != NM_EMIT_OK) return st;

    const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
        .color_format = dst_hw_fmt, .tile_mode = dst_tile, .color_swap = dst_eff_sw,
        .flags = dst_is_ubwc, .srgb = dst_srgb, .samples = MSAA_ONE);
    const auto dst_pitch = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_eff_pitch);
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

    const uint32_t zero_flags[3] = {0u, 0u, 0u};

    const bool is_pure_int = a830_is_pure_int(dst_1x.pixel_format);
    const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
        A8XX,
        .color_format = src_hw_fmt,
        .tile_mode = TILE6_2,
        .color_swap = WZYX,
        .flags = false,
        .srgb = dst_srgb,
        .samples = gmem_hw_samples,
        .samples_average = (gmem_sample_count > 1u) && !is_pure_int,
        .unk20 = true,
        .unk22 = true,
    );
    const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A8XX, .width = render_w, .height = render_h);
    const auto src_pitch = TPL1_A2D_SRC_TEXTURE_PITCH(A8XX, .pitch = bin_w * gmem_cpp);
    const uint32_t src_regs[5] = {
        static_cast<uint32_t>(src_info.value),
        static_cast<uint32_t>(src_size.value),
        static_cast<uint32_t>(gmem_src_addr & 0xFFFFFFFFu),
        static_cast<uint32_t>((gmem_src_addr >> 32u) & 0xFFFFFFFFu),
        static_cast<uint32_t>(src_pitch.value),
    };
    st = writer.emit_pkt4(src_info.reg, src_regs, 5u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg;
    st = writer.emit_pkt4(src_flag_reg, zero_flags, 3u);
    if (st != NM_EMIT_OK) return st;

    // Sync GMEM writes with UCHE/resolve cache, run CP_BLIT, clean color CCU to sysmem.
    st = writer.emit_event(CACHE_CLEAN);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_event(CACHE_INVALIDATE7);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_event(CCU_RESOLVE_CLEAN);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_wfi();
    if (st != NM_EMIT_OK) return st;

    const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
    st = writer.emit_pkt7(CP_BLIT, &blit_w, 1u);
    if (st != NM_EMIT_OK) return st;

    return writer.emit_event(CCU_CLEAN_COLOR);
}

} // namespace

extern "C" {

int nm_a830_gmem_blit_can_resolve(uint16_t pixel_format) {
    switch (pixel_format) {
        case NM_FMT_A8_UNORM:
        case NM_FMT_R8_UNORM:
        case NM_FMT_RGBA8_UNORM:
        case NM_FMT_RGBA8_UNORM_SRGB:
        case NM_FMT_BGRA8_UNORM:
        case NM_FMT_BGRA8_UNORM_SRGB:
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_BGR10A2_UNORM:
            return 1;
        default:
            return 0;
    }
}

int nm_a830_gmem_color_store_uses_cp_blit(const NmRenderPassAttachmentDesc *att,
                                          uint32_t sample_count,
                                          uint32_t render_w,
                                          uint32_t render_h) {
    return (att != nullptr && a830_color_store_uses_cp_blit(*att, sample_count, render_w, render_h)) ? 1 : 0;
}

NmEmitStatus nm_a830_plan_gmem_tiles_mrt_ex(const NmRenderPassBeginPayload *rp,
                                            const NmRenderPassAttachmentDesc *resolve_colors,
                                            uint32_t resolve_mask,
                                            const NmRenderPassAttachmentDesc *sep_stencil,
                                            NmA740GmemTilePlan *out_plan) {
    if (!rp || !out_plan) return NM_EMIT_ERR_INVALID_ARGUMENT;
    std::memset(out_plan, 0, sizeof(*out_plan));

    if (rp->color_count > 8u) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    if (rp->color_count == 0u && rp->has_depth_stencil == 0u) return NM_EMIT_ERR_INVALID_ARGUMENT;
    if (rp->render_width == 0u || rp->render_height == 0u ||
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

    for (uint32_t i = 0u; i < rp->color_count; ++i) {
        const auto &ci = rp->colors[i];
        if (ci.pixel_format == NM_FMT_NONE) continue;
        enum a3xx_color_swap sw{};
        bool srgb = false;
        if (a830_map_color_fmt(ci.pixel_format, sw, srgb) == FMT6_NONE) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        const uint32_t base_cpp = a830_gmem_format_cpp(ci.pixel_format);
        c_cpp[i] = base_cpp * samples;
        if (!a830_att_safe_for_gmem(ci, rp->render_width, rp->render_height,
                                    base_cpp, samples, true, false)) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        const bool wants_resolve =
            (ci.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             ci.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        if (wants_resolve) {
            const bool has_res = (resolve_colors != nullptr) && ((resolve_mask & (1u << i)) != 0u);
            if (samples <= 1u || !has_res) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            const auto &res = resolve_colors[i];
            if ((res.sample_count != 0u && res.sample_count != 1u) ||
                res.pixel_format != ci.pixel_format) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (!a830_att_safe_for_gmem(res, rp->render_width, rp->render_height,
                                        base_cpp, 1u, true, true)) {
                bool cp_blit_ok = false;
                if (base_cpp > 0u && res.width >= rp->render_width && res.height >= rp->render_height) {
                    if (res.layout == NM_LAYOUT_UBWC_4) {
                        uint64_t rpva = 0ULL, rfva = 0ULL;
                        NmA830Ubwc5Layout rubwc{};
                        cp_blit_ok = (nm_a830_resolve_att_ubwc5(&res, 1u, &rpva, &rfva, &rubwc) == NM_EMIT_OK);
                    } else if (res.layout == NM_LAYOUT_TILED_6_3) {
                        NmA740Tiled63Layout tiled{};
                        cp_blit_ok = (nm_a740_validate_tiled63_surface(
                                          res.va, res.size_bytes, 1u, res.width, res.height,
                                          res.stride_bytes, res.pixel_format, 1u, 1u, &tiled) == NM_EMIT_OK);
                    } else if (res.layout == NM_LAYOUT_LINEAR &&
                               res.va != 0ULL && (res.va & 0x3FULL) == 0ULL &&
                               res.stride_bytes != 0u && (res.stride_bytes & 0x3Fu) == 0u) {
                        const uint64_t row_bytes = static_cast<uint64_t>(rp->render_width) * base_cpp;
                        const uint64_t min_bytes =
                            static_cast<uint64_t>(rp->render_height - 1u) * res.stride_bytes + row_bytes;
                        cp_blit_ok = (res.stride_bytes >= row_bytes) && (res.size_bytes >= min_bytes);
                    }
                }
                if (!cp_blit_ok) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
        }
        min_cpp = std::min(min_cpp, c_cpp[i]);
        cpp_total += c_cpp[i];
    }

    if (rp->has_depth_stencil) {
        const auto &ds = rp->depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (!is_s8_only && a830_map_depth_fmt(ds.pixel_format) == DEPTH6_NONE) {
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        }
        if (has_sep_stencil) {
            if (is_s8_only || !sep_stencil ||
                (sep_stencil->pixel_format != NM_FMT_STENCIL8 &&
                 sep_stencil->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                (sep_stencil->pixel_format == NM_FMT_STENCIL8 && sep_stencil->layout == NM_LAYOUT_UBWC_4)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            NmRenderPassAttachmentDesc ds_chk = ds;
            ds_chk.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                           ((static_cast<uint32_t>(NM_LOAD_ACTION_DONT_CARE) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                            << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                           ((static_cast<uint32_t>(NM_STORE_ACTION_DONT_CARE) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                            << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
            if (!a830_att_safe_for_gmem(ds_chk, rp->render_width, rp->render_height,
                                        a830_gmem_format_cpp(ds.pixel_format), samples, false, false)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
            NmRenderPassAttachmentDesc st_chk = *sep_stencil;
            st_chk.load_action = NM_LOAD_ACTION_DONT_CARE;
            st_chk.store_action = NM_STORE_ACTION_DONT_CARE;
            st_chk.flags = (ds.flags & ~NM_ATT_FLAG_HAS_SEPARATE_STENCIL);
            if (!a830_att_safe_for_gmem(st_chk, rp->render_width, rp->render_height,
                                        1u, samples, false, false)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
        } else {
            if (!a830_att_safe_for_gmem(ds, rp->render_width, rp->render_height,
                                        a830_gmem_format_cpp(ds.pixel_format), samples, false, false)) {
                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            }
        }
        if (!is_s8_only) {
            ds_cpp = a830_gmem_format_cpp(ds.pixel_format) * samples;
            min_cpp = std::min(min_cpp, ds_cpp);
            cpp_total += ds_cpp;
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            stencil_cpp = 1u * samples;
            min_cpp = std::min(min_cpp, stencil_cpp);
            cpp_total += stencil_cpp;
        }
    }

    if (cpp_total == 0u) return NM_EMIT_ERR_INVALID_ARGUMENT;

    // Exact Mesa 6faf5977 tu_pass.cc:792-880 GMEM block layout math for Adreno 830 (0x9CC000 usable).
    uint32_t tile_align_w = NM_A830_TILE_ALIGN_W;
    uint32_t block_align_shift = 3u;
    if (min_cpp == 1u && (tile_align_w % 64u) != 0u) {
        tile_align_w *= 2u;
        block_align_shift -= 1u;
    }
    const uint32_t tile_align_h = NM_A830_TILE_ALIGN_H;
    const uint32_t gmem_align = (1u << block_align_shift) * tile_align_w * tile_align_h;
    uint32_t gmem_blocks = NM_A830_GMEM_USABLE_BYTES / gmem_align;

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

    for (uint32_t i = 0u; i < rp->color_count; ++i) {
        if (!alloc_att(c_cpp[i], c_off[i])) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    if (!alloc_att(ds_cpp, ds_off) || !alloc_att(stencil_cpp, st_off) || max_pixels == UINT32_MAX) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }

    const uint32_t max_w =
        (std::min(NM_A830_TILE_MAX_W, align_up_u32(rp->render_width, tile_align_w)) / tile_align_w) *
        tile_align_w;
    const uint32_t max_h =
        (std::min(NM_A830_TILE_MAX_H, align_up_u32(rp->render_height, tile_align_h)) / tile_align_h) *
        tile_align_h;

    uint32_t best_w = 0u;
    uint32_t best_h = 0u;
    uint32_t best_tiles = UINT32_MAX;
    uint32_t best_aspect = UINT32_MAX;

    for (uint32_t bw = tile_align_w; bw <= max_w; bw += tile_align_w) {
        const uint32_t bh =
            (std::min(max_h, max_pixels / bw) / tile_align_h) * tile_align_h;
        if (bh < tile_align_h) continue;
        const uint32_t tx = ceil_div_u32(rp->render_width, bw);
        const uint32_t ty = ceil_div_u32(rp->render_height, bh);
        const uint32_t n_tiles = tx * ty;
        const uint32_t aspect = (bw > bh) ? (bw - bh) : (bh - bw);
        if (n_tiles < best_tiles || (n_tiles == best_tiles && aspect < best_aspect)) {
            best_w = bw;
            best_h = bh;
            best_tiles = n_tiles;
            best_aspect = aspect;
        }
    }

    if (best_w == 0u || best_h == 0u || best_tiles == 0u || best_tiles > NM_A830_GMEM_MAX_TILES) {
        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    if ((best_w % tile_align_w) != 0u || (best_h % tile_align_h) != 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    out_plan->bin_w = best_w;
    out_plan->bin_h = best_h;
    out_plan->tile_count_x = ceil_div_u32(rp->render_width, best_w);
    out_plan->tile_count_y = ceil_div_u32(rp->render_height, best_h);
    out_plan->total_tiles = best_tiles;
    out_plan->color0_gmem_offset = c_off[0];
    out_plan->depth_gmem_offset = ds_off;
    out_plan->stencil_gmem_offset = st_off;
    out_plan->gmem_bytes_used = offset;
    out_plan->color0_cpp = c_cpp[0];
    out_plan->depth_cpp = ds_cpp;
    out_plan->resolve_w_aligned = align_up_u32(rp->render_width, NM_A830_GMEM_ALIGN_W);
    out_plan->resolve_h_aligned = align_up_u32(rp->render_height, NM_A830_GMEM_ALIGN_H);
    out_plan->color_count = rp->color_count;
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_plan->color_gmem_offset[i] = c_off[i];
        out_plan->color_cpp[i] = c_cpp[i];
    }
    return NM_EMIT_OK;
}

int nm_a830_plan_vsc_pipes(const NmA740GmemTilePlan *plan,
                           uint32_t vsc_bo_bytes,
                           NmA740VscPlan *out_vsc) {
    if (!plan || !out_vsc) return 0;
    std::memset(out_vsc, 0, sizeof(*out_vsc));
    if (plan->tile_count_x == 0u || plan->tile_count_y == 0u || plan->total_tiles < 2u ||
        vsc_bo_bytes < NM_A830_VSC_MIN_BO_BYTES) {
        return 0;
    }

    uint32_t prim_pitch = 0u;
    uint32_t draw_pitch = 0u;
    uint32_t prim_offset = 0u;
    uint32_t draw_offset = 0u;
    uint32_t size_offset = 0u;
    if (vsc_bo_bytes >= NM_A750_VSC_MIN_BO_BYTES) {
        // Large VSC BO (>= 40 MiB): 1 MiB prim + 256 KiB draw per pipe.
        prim_pitch = NM_A750_VSC_PRIM_STRM_PITCH;
        draw_pitch = NM_A750_VSC_DRAW_STRM_PITCH;
        prim_offset = NM_A750_VSC_PRIM_OFFSET;
        draw_offset = NM_A750_VSC_DRAW_OFFSET;
        size_offset = NM_A750_VSC_SIZE_OFFSET;
    } else {
        uint32_t scale = vsc_bo_bytes / (8u * 1024u * 1024u);
        if (scale < 1u) scale = 1u;
        if (scale > 4u) scale = 4u;
        prim_pitch = NM_A740_VSC_PRIM_STRM_PITCH * scale;
        draw_pitch = NM_A740_VSC_DRAW_STRM_PITCH * scale;
        prim_offset = 0u;
        draw_offset = NM_A830_VSC_MAX_PIPES * prim_pitch;
        size_offset = draw_offset + NM_A830_VSC_MAX_PIPES * draw_pitch;
        if (size_offset + 0x2000u > vsc_bo_bytes) return 0;
    }

    uint32_t pipe_w = 1u;
    uint32_t pipe_h = 1u;
    uint32_t pipe_cnt_x = plan->tile_count_x;
    uint32_t pipe_cnt_y = plan->tile_count_y;
    while (pipe_cnt_x * pipe_cnt_y > NM_A830_VSC_MAX_PIPES) {
        if (pipe_w < pipe_h) {
            pipe_w += 1u;
            pipe_cnt_x = ceil_div_u32(plan->tile_count_x, pipe_w);
        } else {
            pipe_h += 1u;
            pipe_cnt_y = ceil_div_u32(plan->tile_count_y, pipe_h);
        }
        if (pipe_w * pipe_h > 32u) return 0;
    }
    const uint32_t used_pipes = pipe_cnt_x * pipe_cnt_y;
    if (used_pipes == 0u || used_pipes > NM_A830_VSC_MAX_PIPES || (pipe_w * pipe_h) > 32u) {
        return 0;
    }
    const uint32_t last_w = ((plan->tile_count_x - 1u) % pipe_w) + 1u;
    const uint32_t last_h = ((plan->tile_count_y - 1u) % pipe_h) + 1u;
    for (uint32_t py = 0u; py < pipe_cnt_y; ++py) {
        for (uint32_t px = 0u; px < pipe_cnt_x; ++px) {
            const uint32_t n = py * pipe_cnt_x + px;
            const uint32_t x0 = px * pipe_w;
            const uint32_t y0 = py * pipe_h;
            const uint32_t w = (px + 1u == pipe_cnt_x) ? last_w : pipe_w;
            const uint32_t h = (py + 1u == pipe_cnt_y) ? last_h : pipe_h;
            if (x0 >= 1024u || y0 >= 1024u || w >= 64u || h >= 64u) return 0;
            const auto pc = A6XX_VSC_PIPE_CONFIG_REG(n, .x = x0, .y = y0, .w = w, .h = h);
            out_vsc->pipe_config[n] = static_cast<uint32_t>(pc.value);
            out_vsc->pipe_sizes[n] = CP_SET_BIN_DATA5_0_VSC_SIZE(w * h);
        }
    }
    out_vsc->pipe_w = pipe_w;
    out_vsc->pipe_h = pipe_h;
    out_vsc->pipe_count_x = pipe_cnt_x;
    out_vsc->pipe_count_y = pipe_cnt_y;
    out_vsc->used_pipes = used_pipes;
    out_vsc->prim_strm_pitch = prim_pitch;
    out_vsc->draw_strm_pitch = draw_pitch;
    out_vsc->prim_offset = prim_offset;
    out_vsc->draw_offset = draw_offset;
    out_vsc->size_offset = size_offset;
    return 1;
}

NmEmitStatus nm_a830_compute_lrz_layout(uint32_t width,
                                        uint32_t height,
                                        uint32_t sample_count,
                                        uint32_t array_layers,
                                        NmA830LrzLayout *out_layout) {
    if (!out_layout || width == 0u || height == 0u || width > 16384u || height > 16384u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_layout, 0, sizeof(*out_layout));
    const uint32_t samples = sample_count ? sample_count : 1u;
    const uint32_t layers = array_layers ? array_layers : 1u;
    if (layers > 2048u) return NM_EMIT_ERR_INVALID_ARGUMENT;

    // Exact Mesa 6faf5977 fdl/freedreno_lrz_layout.h:187-223 for num_slices = 3 (Adreno 830):
    //   1x: {192, 128}, 2x: {192, 64}, 4x: {96, 64}
    uint32_t blk_w = 0u;
    uint32_t blk_h = 0u;
    switch (samples) {
        case 1u: blk_w = 192u; blk_h = 128u; break;
        case 2u: blk_w = 192u; blk_h =  64u; break;
        case 4u: blk_w =  96u; blk_h =  64u; break;
        default: return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }

    constexpr uint32_t kNumSlices = NM_A830_NUM_SLICES; // 3
    constexpr uint32_t kPerSliceBlkWInTiles = 8u;
    constexpr uint32_t kPerSliceBlkHInTiles = 16u;

    const uint32_t surf_w_blks = ceil_div_u32(width, blk_w);
    const uint32_t surf_h_blks = ceil_div_u32(height, blk_h);
    const uint32_t lrz_pitch = align_up_u32(surf_w_blks * kPerSliceBlkWInTiles, 32u);
    const uint32_t lrz_height = kNumSlices * surf_h_blks * kPerSliceBlkHInTiles;

    const uint64_t clear_h = static_cast<uint64_t>(lrz_height) * layers;
    if (clear_h == 0ULL || ((clear_h - 1ULL) >> 14u) != 0ULL) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    }

    const uint64_t slice_pitch_64 =
        static_cast<uint64_t>(surf_h_blks) * kPerSliceBlkHInTiles * lrz_pitch * 2ULL;
    const uint64_t layer_size_64 = slice_pitch_64 * kNumSlices;
    const uint64_t buf_size_64 = layer_size_64 * layers;
    const uint64_t dbl_size_64 = buf_size_64 * 2ULL;
    const uint64_t total_size_64 = dbl_size_64 + NM_A830_LRZ_FC_LAYOUT_BYTES;

    // Validate A8XX register bitfield bounds (GRAS_LRZ_BUFFER_PITCH / SLICE_PITCH / CB_CNTL).
    if (((lrz_pitch * 2u) >> 6u) > 0xFFu ||
        (layer_size_64 >> 8u) > 0x7FFFFULL ||
        (slice_pitch_64 >> 8u) > 0xFFFFFFULL ||
        (buf_size_64 >> 8u) > 0xFFFFFFULL ||
        total_size_64 > UINT32_MAX) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    }

    const uint32_t lrz_slice_pitch = static_cast<uint32_t>(slice_pitch_64);
    const uint32_t lrz_layer_size = static_cast<uint32_t>(layer_size_64);
    const uint32_t lrz_buffer_size = static_cast<uint32_t>(buf_size_64);
    // Mesa fdl6_lrz_get_fc_slice_pitch<A8XX>: 2 FC bits per 256B block, aligned to 256 bits -> /8 bytes.
    const uint32_t fc_slice_pitch = align_up_u32((lrz_slice_pitch * 2u) / 256u, 256u) / 8u;
    const uint32_t fc_layer_pitch = align_up_u32(fc_slice_pitch * kNumSlices, 64u);
    const uint32_t fc_full_size = fc_layer_pitch * layers;

    out_layout->lrz_pitch = lrz_pitch;
    out_layout->lrz_height = lrz_height;
    out_layout->lrz_slice_pitch = lrz_slice_pitch;
    out_layout->lrz_layer_size = lrz_layer_size;
    out_layout->lrz_buffer_size = lrz_buffer_size;
    out_layout->lrz_fc_slice_pitch = fc_slice_pitch;
    out_layout->lrz_fc_layer_pitch = fc_layer_pitch;
    out_layout->lrz_fc_full_size = fc_full_size;
    out_layout->lrz_fc_offset = static_cast<uint32_t>(dbl_size_64);
    out_layout->lrz_total_size = static_cast<uint32_t>(total_size_64);
    out_layout->fc_fully_covered = (fc_full_size > 0u && fc_full_size <= NM_A830_LRZ_FC_RAM_MAX_BYTES) ? 1u : 0u;
    return NM_EMIT_OK;
}

} // extern "C"

namespace nm::pm4::a830 {

NmEmitStatus emit_a830_bin_size(Gen8IbWriter &writer,
                                uint32_t bin_w,
                                uint32_t bin_h,
                                enum a6xx_render_mode render_mode,
                                bool force_lrz_write_dis,
                                enum a6xx_lrz_feedback_mask lrz_feedback_mask,
                                bool force_lrz_dis) {
    const auto gras_bin = GRAS_SC_BIN_CNTL(
        A8XX,
        .binw = bin_w,
        .binh = bin_h,
        .render_mode = render_mode,
        .force_lrz_write_dis = force_lrz_write_dis,
        .lrz_feedback_zmode_mask = lrz_feedback_mask,
        .force_lrz_dis = force_lrz_dis,
    );
    const auto rb_cntl = RB_CNTL(
        A8XX,
        .binw = bin_w,
        .binh = bin_h,
        .render_mode = render_mode,
        .force_lrz_write_dis = force_lrz_write_dis,
        .lrz_feedback_zmode_mask = lrz_feedback_mask,
    );
    NmEmitStatus st = writer.emit_reg32(gras_bin);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(rb_cntl);
    if (st != NM_EMIT_OK) return st;

    // Mesa 6faf5977 tu_cmd_buffer.cc:1031-1055: A8XX mandatory 13-reg bin/GMEM dimension CRB.
    const auto tpl_bin = TPL1_BIN_SIZE(A8XX, .binw = bin_w, .binh = bin_h);
    const auto tpla_bin = TPL1_A2D_BIN_SIZE(A8XX, .binw = bin_w, .binh = bin_h);
    const auto sp_bin = SP_BIN_SIZE(A8XX, .binw = bin_w, .binh = bin_h);
    const auto depth_dim = RB_DEPTH_GMEM_DIMENSION(A8XX, .width = bin_w, .height = bin_h);
    const auto sten_dim = RB_STENCIL_GMEM_DIMENSION(A8XX, .width = bin_w, .height = bin_h);
    std::pair<uint32_t, uint32_t> crb[13];
    size_t n = 0u;
    crb[n++] = {tpl_bin.reg, static_cast<uint32_t>(tpl_bin.value)};
    crb[n++] = {tpla_bin.reg, static_cast<uint32_t>(tpla_bin.value)};
    crb[n++] = {sp_bin.reg, static_cast<uint32_t>(sp_bin.value)};
    for (uint32_t i = 0u; i < 8u; ++i) {
        const auto mdim = RB_MRT_GMEM_DIMENSION_REG(A8XX, i, .width = bin_w, .height = bin_h);
        crb[n++] = {mdim.reg, static_cast<uint32_t>(mdim.value)};
    }
    crb[n++] = {depth_dim.reg, static_cast<uint32_t>(depth_dim.value)};
    crb[n++] = {sten_dim.reg, static_cast<uint32_t>(sten_dim.value)};
    st = writer.emit_context_reg_bunch(crb, n);
    if (st != NM_EMIT_OK) return st;

    return writer.emit_reg32(RB_RESOLVE_CNTL_3(A8XX, .binw = bin_w, .binh = bin_h));
}

NmEmitStatus emit_a830_vpc_gmem_buffers(Gen8IbWriter &writer, bool gmem) {
    const uint32_t attr_sz = gmem ? NM_A830_GMEM_VPC_ATTR_SIZE : kSysmemVpcAttrBufSize;
    const uint32_t attr_off = gmem ? NM_A830_GMEM_VPC_ATTR_OFFSET : kSysmemVpcAttrBufOffset;
    const uint32_t pos_sz = gmem ? NM_A830_GMEM_VPC_POS_SIZE : kSysmemVpcPosBufSize;
    const uint32_t pos_off = gmem ? NM_A830_GMEM_VPC_POS_OFFSET : kSysmemVpcPosBufOffset;
    const uint32_t bv_sz = gmem ? NM_A830_GMEM_VPC_BV_POS_SIZE : kSysmemVpcBvPosBufSize;
    const uint32_t bv_off = gmem ? NM_A830_GMEM_VPC_BV_POS_OFFSET : kSysmemVpcBvPosBufOffset;

    const auto v_attr_sz = VPC_ATTR_BUF_GMEM_SIZE(A8XX, .vpc_attr_buf_gmem_size = attr_sz);
    const auto v_attr_base = VPC_ATTR_BUF_GMEM_BASE(A8XX, .vpc_attr_buf_gmem_base = attr_off);
    const auto p_attr_sz = PC_ATTR_BUF_GMEM_SIZE(A8XX, .pc_attr_buf_gmem_size = attr_sz);
    const auto v_pos_sz = VPC_POS_BUF_GMEM_SIZE(A8XX, .vpc_pos_buf_gmem_size = pos_sz);
    const auto v_pos_base = VPC_POS_BUF_GMEM_BASE(A8XX, .vpc_pos_buf_gmem_base = pos_off);
    const auto p_pos_sz = PC_POS_BUF_GMEM_SIZE(A8XX, .pc_pos_buf_gmem_size = pos_sz);
    const auto v_bv_base = VPC_BV_POS_BUF_GMEM_BASE(A8XX, .vpc_bv_pos_buf_gmem_base = bv_off);
    const auto v_bv_sz = VPC_BV_POS_BUF_GMEM_SIZE(A8XX, .vpc_bv_pos_buf_gmem_size = bv_sz);
    const auto p_bv_sz = PC_BV_POS_BUF_GMEM_SIZE(A8XX, .pc_bv_pos_buf_gmem_size = bv_sz);

    const std::pair<uint32_t, uint32_t> vpc_crb[9] = {
        {v_attr_sz.reg, static_cast<uint32_t>(v_attr_sz.value)},
        {v_attr_base.reg, static_cast<uint32_t>(v_attr_base.value)},
        {p_attr_sz.reg, static_cast<uint32_t>(p_attr_sz.value)},
        {v_pos_sz.reg, static_cast<uint32_t>(v_pos_sz.value)},
        {v_pos_base.reg, static_cast<uint32_t>(v_pos_base.value)},
        {p_pos_sz.reg, static_cast<uint32_t>(p_pos_sz.value)},
        {v_bv_base.reg, static_cast<uint32_t>(v_bv_base.value)},
        {v_bv_sz.reg, static_cast<uint32_t>(v_bv_sz.value)},
        {p_bv_sz.reg, static_cast<uint32_t>(p_bv_sz.value)},
    };
    return writer.emit_context_reg_bunch(vpc_crb, 9u);
}

NmEmitStatus emit_a830_gmem_pass_preamble(Gen8IbWriter &writer,
                                          const NmRenderPassBeginPayload &rp,
                                          const NmA740GmemTilePlan &plan,
                                          bool raster_order_feedback,
                                          const NmRenderPassAttachmentDesc *sep_stencil) {
    NmEmitStatus st = writer.ensure_a830_3d_static_init();
    if (st != NM_EMIT_OK) return st;

    // 1. Clean & invalidate CCU color/depth + resolve cache before switching RB_CCU_CACHE_CNTL
    //    from Sysmem (0x870000/0x9F0000) to GMEM (0x9CC000/0xB4C000) because Sysmem CCU overlaps
    //    the 0..0x9CC000 GMEM tile window.
    st = writer.emit_event(CCU_CLEAN_COLOR);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_event(CCU_CLEAN_DEPTH);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_event(CCU_RESOLVE_CLEAN);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_wfi();
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_event(CCU_INVALIDATE_COLOR);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_event(CCU_INVALIDATE_DEPTH);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_wfi();
    if (st != NM_EMIT_OK) return st;

    // 2. Program A830 GMEM RB_CCU_CACHE_CNTL (NEVER write CP_PROTECT-blocked RB_CCU_CNTL 0x8e07!).
    const auto ccu_gmem = RB_CCU_CACHE_CNTL(
        A8XX,
        .depth_cache_size = CCU_CACHE_SIZE_FULL,
        .depth_offset = NM_A830_GMEM_DEPTH_CCU_OFFSET,
        .color_cache_size = CCU_CACHE_SIZE_EIGHTH,
        .color_offset = NM_A830_GMEM_COLOR_CCU_OFFSET,
    );
    static_assert(
        RB_CCU_CACHE_CNTL(A8XX, .depth_cache_size = CCU_CACHE_SIZE_FULL,
                          .depth_offset = NM_A830_GMEM_DEPTH_CCU_OFFSET,
                          .color_cache_size = CCU_CACHE_SIZE_EIGHTH,
                          .color_offset = NM_A830_GMEM_COLOR_CCU_OFFSET)
            .value == kGmemRbCcuCacheCntl,
        "A830 GMEM RB_CCU_CACHE_CNTL must match 0x09CCCB4C");
    st = writer.emit_reg32(ccu_gmem);
    if (st != NM_EMIT_OK) return st;

    // 3. Switch 9-reg A8XX VPC/PC buffers to GMEM carveouts & configure GMEM buffer/clear modes.
    st = emit_a830_vpc_gmem_buffers(writer, true);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_BUFFER_CNTL(A8XX, .dword = 0u));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_CLEAR_TARGET(A8XX, .clear_mode = CLEAR_MODE_GMEM));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(GRAS_BIN_FOVEAT(A8XX, .dword = 0u));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_BIN_FOVEAT(A8XX, .dword = 0u));
    if (st != NM_EMIT_OK) return st;

    const uint32_t skip_off = 0u;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &skip_off, 1u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_LOCAL, &skip_off, 1u);
    if (st != NM_EMIT_OK) return st;

    // 4. Reset Metal default dynamic state once before Tile 0.
    st = emit_metal_default_dynamic_state(writer, rp.render_width, rp.render_height, NM_DYN_RESET_ALL);
    if (st != NM_EMIT_OK) return st;

    bool msaa_disable = true;
    const uint32_t samples = rp.sample_count ? rp.sample_count : 1u;
    const auto hw_samples = a830_map_samples(samples, msaa_disable);

    const auto rb_render = RB_RENDER_CNTL(
        A8XX, .fs_disable = false, .raster_mode = TYPE_TILED, .raster_direction = LR_TB);
    const auto gras_render = GRAS_SU_RENDER_CNTL(A8XX, .fs_disable = false);
    const auto sp_render = SP_RENDER_CNTL(A8XX, .fs_disable = false);
    const auto gras_sc = GRAS_SC_CNTL(
        A8XX,
        .single_prim_mode = raster_order_feedback ? FLUSH_PER_OVERLAP_AND_OVERWRITE : NO_FLUSH,
        .raster_mode = TYPE_TILED,
        .raster_direction = LR_TB,
        .sequenced_thread_distribution = DIST_SCREEN_COORD,
        .ccusinglecachelinesize = 2u,
    );
    const auto rb_sfreq = A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false);
    const auto gras_sfreq = A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false);
    const auto rb_mrt_cntl = A6XX_RB_PS_MRT_CNTL(.mrt = rp.color_count);
    auto rt_active = [&](uint32_t idx) -> uint32_t {
        return (idx < rp.color_count && rp.colors[idx].pixel_format != NM_FMT_NONE) ? 0xFu : 0u;
    };
    const auto rb_out_mask = A6XX_RB_PS_OUTPUT_MASK(
        .rt0 = rt_active(0u), .rt1 = rt_active(1u), .rt2 = rt_active(2u), .rt3 = rt_active(3u),
        .rt4 = rt_active(4u), .rt5 = rt_active(5u), .rt6 = rt_active(6u), .rt7 = rt_active(7u));
    const bool s8_only = rp.has_depth_stencil && (rp.depth_stencil.pixel_format == NM_FMT_STENCIL8);
    const auto init_z_mode = s8_only ? A6XX_LATE_Z : A6XX_EARLY_Z;
    const auto rb_z_plane = A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = init_z_mode);
    const auto gras_z_plane = GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = init_z_mode);
    const auto rb_lb = RB_LB_PARAM_LIMIT(A8XX, .primallocthreshold = 7u);

    const struct fd_reg_pair rp_pkt4[] = {
        rb_render, gras_render, sp_render, gras_sc,
        rb_sfreq, gras_sfreq, rb_mrt_cntl, rb_out_mask,
        rb_z_plane, gras_z_plane, rb_lb,
    };
    for (const auto &r : rp_pkt4) {
        st = writer.emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }

    // 5. MSAA + dither + array_size + 8 MRT buffers + GRAS_LRZ_MRT_BUFFER_INFO_0 in one CRB.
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
    const uint32_t arr_sz = (rp.reserved > 1u) ? std::min<uint32_t>(rp.reserved - 1u, 2047u) : 0u;
    const auto array_sz = GRAS_CL_ARRAY_SIZE(A8XX, .gras_cl_array_size = arr_sz);

    std::pair<uint32_t, uint32_t> bunch[108];
    size_t bunch_n = 0u;
    auto push = [&](uint32_t reg, uint32_t val) { bunch[bunch_n++] = {reg, val}; };
    push(gras_ras_msaa.reg, static_cast<uint32_t>(gras_ras_msaa.value));
    push(gras_dst_msaa.reg, static_cast<uint32_t>(gras_dst_msaa.value));
    push(rb_ras_msaa.reg, static_cast<uint32_t>(rb_ras_msaa.value));
    push(rb_dst_msaa.reg, static_cast<uint32_t>(rb_dst_msaa.value));
    push(tpl_ras_msaa.reg, static_cast<uint32_t>(tpl_ras_msaa.value));
    push(tpl_dst_msaa.reg, static_cast<uint32_t>(tpl_dst_msaa.value));
    push(gras_spos.reg, static_cast<uint32_t>(gras_spos.value));
    push(rb_spos.reg, static_cast<uint32_t>(rb_spos.value));
    push(rb_dither.reg, static_cast<uint32_t>(rb_dither.value));
    push(sp_dither.reg, static_cast<uint32_t>(sp_dither.value));
    push(array_sz.reg, static_cast<uint32_t>(array_sz.value));

    enum a6xx_format mrt0_hw_fmt = FMT6_NONE;
    uint32_t srgb_mask = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        const bool active = (i < rp.color_count && rp.colors[i].pixel_format != NM_FMT_NONE);
        if (active) {
            const auto &att = rp.colors[i];
            enum a3xx_color_swap sw = WZYX;
            bool srgb = false;
            const auto hw_fmt = a830_map_color_fmt(att.pixel_format, sw, srgb);
            if (hw_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
            if (i == 0u) mrt0_hw_fmt = hw_fmt;
            if (srgb) srgb_mask |= (1u << i);
            const bool is_ubwc = (att.layout == NM_LAYOUT_UBWC_4 && att.va != 0ULL);
            const auto tile =
                (att.layout == NM_LAYOUT_UBWC_4 || att.layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
            const enum a3xx_color_swap eff_sw = (tile != TILE6_LINEAR) ? WZYX : sw;
            uint64_t c_pixel_va = att.va;
            uint64_t c_flag_va = 0ULL;
            uint32_t c_flag_pitch_reg = 0u;
            uint32_t eff_pitch = att.stride_bytes;
            uint32_t arr_pitch =
                att.array_pitch_bytes ? att.array_pitch_bytes : (att.stride_bytes * att.height);
            if (is_ubwc) {
                NmA830Ubwc5Layout cubwc{};
                st = nm_a830_resolve_att_ubwc5(&att, samples, &c_pixel_va, &c_flag_va, &cubwc);
                if (st != NM_EMIT_OK) return st;
                eff_pitch = cubwc.pixel_pitch;
                arr_pitch = cubwc.pixel_layer_size;
                c_flag_pitch_reg = cubwc.flag_pitch_reg_val;
            } else if (tile == TILE6_3 && att.va != 0ULL) {
                NmA740Tiled63Layout ctiled{};
                st = nm_a740_validate_tiled63_surface(
                    att.va, att.size_bytes, 0u, att.width, att.height, att.stride_bytes,
                    att.pixel_format, samples, 1u, &ctiled);
                if (st != NM_EMIT_OK) return st;
                eff_pitch = ctiled.pixel_pitch;
                arr_pitch = ctiled.layer_size;
            }
            const auto info = RB_MRT_BUF_INFO(
                A8XX, i, .color_format = hw_fmt, .color_tile_mode = tile,
                .color_swap = eff_sw, .losslesscompen = is_ubwc);
            const auto pitch = A6XX_RB_MRT_PITCH(i, .rb_mrt_pitch = eff_pitch);
            const auto apitch = A6XX_RB_MRT_ARRAY_PITCH(i, .rb_mrt_array_pitch = arr_pitch);
            const auto base = pack_A6XX_RB_MRT_BASE(i, {.qword = c_pixel_va});
            const auto gmem = A6XX_RB_MRT_BASE_GMEM(i, .dword = plan.color_gmem_offset[i]);
            const auto sp_mrt = A6XX_SP_PS_MRT_REG(
                i,
                .color_format = hw_fmt,
                .color_sint = a830_is_pure_sint(att.pixel_format),
                .color_uint = a830_is_pure_uint(att.pixel_format),
            );
            const auto cflag_addr = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, {.qword = c_flag_va});
            const auto cflag_pitch = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(i, .dword = c_flag_pitch_reg);
            push(info.reg, static_cast<uint32_t>(info.value));
            push(pitch.reg, static_cast<uint32_t>(pitch.value));
            push(apitch.reg, static_cast<uint32_t>(apitch.value));
            push(base.reg, static_cast<uint32_t>(base.value & 0xFFFFFFFFu));
            push(base.reg + 1u, static_cast<uint32_t>((base.value >> 32u) & 0xFFFFFFFFu));
            push(gmem.reg, static_cast<uint32_t>(gmem.value));
            push(sp_mrt.reg, static_cast<uint32_t>(sp_mrt.value));
            push(cflag_addr.reg, static_cast<uint32_t>(cflag_addr.value & 0xFFFFFFFFu));
            push(cflag_addr.reg + 1u, static_cast<uint32_t>((cflag_addr.value >> 32u) & 0xFFFFFFFFu));
            push(cflag_pitch.reg, static_cast<uint32_t>(cflag_pitch.value));
        } else {
            const auto info = RB_MRT_BUF_INFO(A8XX, i, .dword = 0u);
            const auto gmem = A6XX_RB_MRT_BASE_GMEM(i, .dword = 0u);
            const auto sp_mrt = A6XX_SP_PS_MRT_REG(i, .dword = 0u);
            const auto cflag_addr = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, {.qword = 0u});
            const auto cflag_pitch = A6XX_RB_COLOR_FLAG_BUFFER_PITCH(i, .dword = 0u);
            push(info.reg, 0u);
            push(gmem.reg, 0u);
            push(sp_mrt.reg, 0u);
            push(cflag_addr.reg, 0u);
            push(cflag_addr.reg + 1u, 0u);
            push(cflag_pitch.reg, 0u);
        }
    }
    const auto lrz_mrt0 = GRAS_LRZ_MRT_BUFFER_INFO_0(A8XX, .color_format = mrt0_hw_fmt);
    push(lrz_mrt0.reg, static_cast<uint32_t>(lrz_mrt0.value));
    push(REG_A6XX_RB_SRGB_CNTL, srgb_mask);
    push(REG_A6XX_SP_SRGB_CNTL, srgb_mask);

    st = writer.emit_context_reg_bunch(bunch, bunch_n);
    if (st != NM_EMIT_OK) return st;

    // 6. Depth/Stencil buffer registers (PKT4).
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        if (is_s8_only && ds.layout == NM_LAYOUT_UBWC_4) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (has_sep_stencil && (!sep_stencil || is_s8_only ||
                                (sep_stencil->pixel_format == NM_FMT_STENCIL8 &&
                                 sep_stencil->layout == NM_LAYOUT_UBWC_4))) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const bool has_stencil =
            is_s8_only || (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) || has_sep_stencil;
        const auto dfmt = a830_map_depth_fmt(ds.pixel_format);
        const bool ds_is_ubwc = (!is_s8_only && ds.layout == NM_LAYOUT_UBWC_4 && ds.va != 0ULL);
        const bool is_tiled63 = (ds.layout == NM_LAYOUT_TILED_6_3 && ds.va != 0ULL);
        NmA830Ubwc5Layout ds_ubwc{};
        uint64_t ds_pixel_va = ds.va;
        uint64_t ds_flag_va = 0ULL;
        NmA740Tiled63Layout tiled{};
        if (ds_is_ubwc) {
            st = nm_a830_resolve_att_ubwc5(&ds, samples, &ds_pixel_va, &ds_flag_va, &ds_ubwc);
            if (st != NM_EMIT_OK) return st;
        } else if (is_tiled63) {
            st = nm_a740_validate_tiled63_surface(
                ds.va, ds.size_bytes, 0u, ds.width, ds.height, ds.stride_bytes,
                ds.pixel_format, samples, 1u, &tiled);
            if (st != NM_EMIT_OK) return st;
        }

        if (is_s8_only) {
            const uint64_t st_va = is_tiled63 ? ds.va : 0ULL;
            const uint32_t st_pitch_v = is_tiled63 ? tiled.pixel_pitch : 0u;
            const uint32_t st_apitch_v = is_tiled63 ? tiled.layer_size : 0u;
            const auto dinfo = RB_DEPTH_BUFFER_INFO(A8XX, .depth_format = DEPTH6_32, .tilemode = TILE6_3);
            const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(A8XX, .depth_format = DEPTH6_32);
            const auto dpitch = A6XX_RB_DEPTH_BUFFER_PITCH(.rb_depth_buffer_pitch = st_pitch_v);
            const auto dapitch = A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(.rb_depth_buffer_array_pitch = st_apitch_v);
            const auto dbase = pack_A6XX_RB_DEPTH_BUFFER_BASE({.qword = st_va});
            const auto dgmem = A6XX_RB_DEPTH_GMEM_BASE(.dword = plan.stencil_gmem_offset);
            st = writer.emit_reg32(gras_dinfo);
            if (st != NM_EMIT_OK) return st;
            const uint32_t d_regs[6] = {
                static_cast<uint32_t>(dinfo.value), static_cast<uint32_t>(dpitch.value),
                static_cast<uint32_t>(dapitch.value),
                static_cast<uint32_t>(dbase.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((dbase.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(dgmem.value),
            };
            st = writer.emit_pkt4(dinfo.reg, d_regs, 6u);
            if (st != NM_EMIT_OK) return st;
            const uint32_t df_zero[3] = {0u, 0u, 0u};
            st = writer.emit_pkt4(REG_A6XX_RB_DEPTH_FLAG_BUFFER_BASE, df_zero, 3u);
            if (st != NM_EMIT_OK) return st;

            const auto st_info = RB_STENCIL_BUFFER_INFO(A8XX, .separate_stencil = true, .tilemode = TILE6_3);
            const auto st_pitch = A6XX_RB_STENCIL_BUFFER_PITCH(.rb_stencil_buffer_pitch = st_pitch_v);
            const auto st_apitch = A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(.rb_stencil_buffer_array_pitch = st_apitch_v);
            const auto st_base = pack_A6XX_RB_STENCIL_BUFFER_BASE({.qword = st_va});
            const auto st_gmem = A6XX_RB_STENCIL_GMEM_BASE(.dword = plan.stencil_gmem_offset);
            const uint32_t st_regs[6] = {
                static_cast<uint32_t>(st_info.value), static_cast<uint32_t>(st_pitch.value),
                static_cast<uint32_t>(st_apitch.value),
                static_cast<uint32_t>(st_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((st_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(st_gmem.value),
            };
            return writer.emit_pkt4(st_info.reg, st_regs, 6u);
        }

        const auto dinfo = RB_DEPTH_BUFFER_INFO(
            A8XX, .depth_format = dfmt, .tilemode = TILE6_3, .losslesscompen = ds_is_ubwc);
        const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(A8XX, .depth_format = dfmt);
        const uint32_t dpitch_v = ds_is_ubwc ? ds_ubwc.pixel_pitch
                                             : (is_tiled63 ? tiled.pixel_pitch : ds.stride_bytes);
        const auto dpitch = A6XX_RB_DEPTH_BUFFER_PITCH(.rb_depth_buffer_pitch = dpitch_v);
        const uint32_t darr = ds_is_ubwc
            ? ds_ubwc.pixel_layer_size
            : (is_tiled63
                ? tiled.layer_size
                : (ds.array_pitch_bytes ? ds.array_pitch_bytes : (ds.stride_bytes * ds.height)));
        const auto dapitch = A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(.rb_depth_buffer_array_pitch = darr);
        const auto dbase = pack_A6XX_RB_DEPTH_BUFFER_BASE({.qword = ds_pixel_va});
        const auto dgmem = A6XX_RB_DEPTH_GMEM_BASE(.dword = plan.depth_gmem_offset);
        st = writer.emit_reg32(gras_dinfo);
        if (st != NM_EMIT_OK) return st;
        const uint32_t d_regs[6] = {
            static_cast<uint32_t>(dinfo.value), static_cast<uint32_t>(dpitch.value),
            static_cast<uint32_t>(dapitch.value),
            static_cast<uint32_t>(dbase.value & 0xFFFFFFFFu),
            static_cast<uint32_t>((dbase.value >> 32u) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dgmem.value),
        };
        st = writer.emit_pkt4(dinfo.reg, d_regs, 6u);
        if (st != NM_EMIT_OK) return st;
        const uint32_t dflag_regs[3] = {
            ds_is_ubwc ? static_cast<uint32_t>(ds_flag_va & 0xFFFFFFFFu) : 0u,
            ds_is_ubwc ? static_cast<uint32_t>((ds_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
            ds_is_ubwc ? ds_ubwc.flag_pitch_reg_val : 0u,
        };
        st = writer.emit_pkt4(REG_A6XX_RB_DEPTH_FLAG_BUFFER_BASE, dflag_regs, 3u);
        if (st != NM_EMIT_OK) return st;

        if (has_stencil) {
            uint64_t st_va = 0ULL;
            uint32_t st_pitch_v = 0u;
            uint32_t st_apitch_v = 0u;
            if (has_sep_stencil && sep_stencil->va != 0ULL) {
                if (sep_stencil->layout == NM_LAYOUT_UBWC_4 &&
                    sep_stencil->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                    uint64_t st_off = 0ULL;
                    NmA740Tiled63Layout stl{};
                    if (nm_a830_compute_d32s8_stencil_plane_ubwc5(
                            sep_stencil->width, sep_stencil->height, samples, &st_off, &stl) == NM_EMIT_OK &&
                        sep_stencil->size_bytes >= st_off + stl.layer_size) {
                        st_va = sep_stencil->va + st_off;
                        st_pitch_v = stl.pixel_pitch;
                        st_apitch_v = stl.layer_size;
                    }
                } else if (sep_stencil->layout == NM_LAYOUT_TILED_6_3) {
                    NmA740Tiled63Layout sb{};
                    if (nm_a740_validate_tiled63_surface(
                            sep_stencil->va, sep_stencil->size_bytes, 0u,
                            sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                            sep_stencil->pixel_format, samples, 1u, &sb) == NM_EMIT_OK) {
                        if (sep_stencil->pixel_format == NM_FMT_STENCIL8) {
                            st_va = sep_stencil->va;
                            st_pitch_v = sb.pixel_pitch;
                            st_apitch_v = sb.layer_size;
                        } else if (sep_stencil->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                            uint64_t st_off = 0ULL;
                            NmA740Tiled63Layout stl{};
                            if (nm_a740_compute_d32s8_stencil_plane(
                                    sep_stencil->width, sep_stencil->height, sep_stencil->stride_bytes,
                                    samples, &st_off, &stl) == NM_EMIT_OK &&
                                sep_stencil->size_bytes >= st_off + stl.layer_size) {
                                st_va = sep_stencil->va + st_off;
                                st_pitch_v = stl.pixel_pitch;
                                st_apitch_v = sb.layer_size;
                            }
                        }
                    }
                }
            } else if (!has_sep_stencil && ds_is_ubwc && ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                uint64_t st_off = 0ULL;
                NmA740Tiled63Layout stl{};
                if (nm_a830_compute_d32s8_stencil_plane_ubwc5(
                        ds.width, ds.height, samples, &st_off, &stl) == NM_EMIT_OK &&
                    ds.size_bytes >= st_off + stl.layer_size) {
                    st_va = ds.va + st_off;
                    st_pitch_v = stl.pixel_pitch;
                    st_apitch_v = stl.layer_size;
                }
            } else if (!has_sep_stencil && is_tiled63 && ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                uint64_t st_off = 0ULL;
                NmA740Tiled63Layout stl{};
                if (nm_a740_compute_d32s8_stencil_plane(
                        ds.width, ds.height, ds.stride_bytes, samples, &st_off, &stl) == NM_EMIT_OK &&
                    ds.size_bytes >= st_off + stl.layer_size) {
                    st_va = ds.va + st_off;
                    st_pitch_v = stl.pixel_pitch;
                    st_apitch_v = tiled.layer_size;
                }
            }
            const auto st_info = RB_STENCIL_BUFFER_INFO(A8XX, .separate_stencil = true, .tilemode = TILE6_3);
            const auto st_pitch = A6XX_RB_STENCIL_BUFFER_PITCH(.rb_stencil_buffer_pitch = st_pitch_v);
            const auto st_apitch = A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(.rb_stencil_buffer_array_pitch = st_apitch_v);
            const auto st_base = pack_A6XX_RB_STENCIL_BUFFER_BASE({.qword = st_va});
            const auto st_gmem = A6XX_RB_STENCIL_GMEM_BASE(.dword = plan.stencil_gmem_offset);
            const uint32_t st_regs[6] = {
                static_cast<uint32_t>(st_info.value), static_cast<uint32_t>(st_pitch.value),
                static_cast<uint32_t>(st_apitch.value),
                static_cast<uint32_t>(st_base.value & 0xFFFFFFFFu),
                static_cast<uint32_t>((st_base.value >> 32u) & 0xFFFFFFFFu),
                static_cast<uint32_t>(st_gmem.value),
            };
            return writer.emit_pkt4(st_info.reg, st_regs, 6u);
        }
        st = writer.emit_reg32(RB_STENCIL_BUFFER_INFO(A8XX, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
        return writer.emit_reg32(A6XX_RB_STENCIL_GMEM_BASE(.dword = 0u));
    }

    const auto dinfo = RB_DEPTH_BUFFER_INFO(A8XX, .depth_format = DEPTH6_NONE, .tilemode = TILE6_LINEAR);
    const auto gras_dinfo = GRAS_SU_DEPTH_BUFFER_INFO(A8XX, .depth_format = DEPTH6_NONE);
    st = writer.emit_reg32(dinfo);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(gras_dinfo);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_RB_DEPTH_GMEM_BASE(.dword = 0u));
    if (st != NM_EMIT_OK) return st;
    const uint32_t df_zero[3] = {0u, 0u, 0u};
    st = writer.emit_pkt4(REG_A6XX_RB_DEPTH_FLAG_BUFFER_BASE, df_zero, 3u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_STENCIL_BUFFER_INFO(A8XX, .dword = 0u));
    if (st != NM_EMIT_OK) return st;
    return writer.emit_reg32(A6XX_RB_STENCIL_GMEM_BASE(.dword = 0u));
}

NmEmitStatus emit_a830_lrz_disable_buffer(Gen8IbWriter &writer) {
    const auto lrz_base = __GRAS_LRZ_BUFFER_BASE<A8XX>({.qword = 0ULL});
    const auto lrz_pitch = GRAS_LRZ_BUFFER_PITCH(A8XX, .dword = 0u);
    const auto lrz_fc = pack_A6XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE({.qword = 0ULL});
    const auto lrz_dinfo = GRAS_LRZ_DEPTH_BUFFER_INFO(A8XX, .dword = 0u);
    const auto lrz_cb = GRAS_LRZ_CB_CNTL(A8XX, .dword = 0u);
    const auto lrz_sp = GRAS_LRZ_BUFFER_SLICE_PITCH(A8XX, .dword = 0u);
    const auto lrz_cntl = GRAS_LRZ_CNTL(A8XX, .dword = 0u);
    const auto lrz_cntl2 = GRAS_LRZ_CNTL2(A8XX, .dword = 0u);
    const auto rb_lrz = A6XX_RB_LRZ_CNTL(.dword = 0u);
    const std::pair<uint32_t, uint32_t> crb[11] = {
        {lrz_cntl.reg, 0u},
        {lrz_cntl2.reg, 0u},
        {rb_lrz.reg, 0u},
        {lrz_base.reg, 0u},
        {lrz_base.reg + 1u, 0u},
        {lrz_pitch.reg, 0u},
        {lrz_fc.reg, 0u},
        {lrz_fc.reg + 1u, 0u},
        {lrz_dinfo.reg, 0u},
        {lrz_cb.reg, 0u},
        {lrz_sp.reg, 0u},
    };
    return writer.emit_context_reg_bunch(crb, 11u);
}

NmEmitStatus emit_a830_lrz_begin(Gen8IbWriter &writer,
                                 uint64_t lrz_scratch_va,
                                 uint32_t lrz_scratch_bytes,
                                 const NmRenderPassBeginPayload &rp,
                                 A830LrzState &lrz_out,
                                 bool is_reuse,
                                 uint32_t saved_clear_depth_bits) {
    lrz_out = A830LrzState{};
    if (lrz_scratch_va == 0ULL || (lrz_scratch_va & 0xFFFULL) != 0ULL ||
        lrz_scratch_bytes < NM_A830_LRZ_FC_LAYOUT_BYTES + 0x2000u) {
        return NM_EMIT_OK;
    }
    if (!rp.has_depth_stencil || rp.reserved > 1u) return NM_EMIT_OK;
    const auto &ds = rp.depth_stencil;
    if (ds.pixel_format == NM_FMT_STENCIL8) return NM_EMIT_OK;
    if (!is_reuse && ds.load_action != NM_LOAD_ACTION_CLEAR) return NM_EMIT_OK;
    if (is_reuse && ds.load_action != NM_LOAD_ACTION_LOAD) return NM_EMIT_OK;

    const enum a6xx_depth_format dfmt = a830_map_depth_fmt(ds.pixel_format);
    if (dfmt == DEPTH6_NONE) return NM_EMIT_OK;

    const uint32_t samples = rp.sample_count ? rp.sample_count : 1u;
    NmA830LrzLayout layout{};
    if (nm_a830_compute_lrz_layout(rp.render_width, rp.render_height, samples, 1u, &layout) != NM_EMIT_OK) {
        return NM_EMIT_OK;
    }
    // Require full LRZ fast-clear flag-RAM coverage (<= 2048 B) and sufficient scratch slot capacity.
    if (!layout.fc_fully_covered || layout.lrz_total_size > lrz_scratch_bytes) {
        return NM_EMIT_OK;
    }

    const uint64_t lrz_va = lrz_scratch_va;
    const uint64_t lrz_fc_va = lrz_scratch_va + layout.lrz_fc_offset;

    const auto lrz_base = __GRAS_LRZ_BUFFER_BASE<A8XX>({.qword = lrz_va});
    const auto lrz_pitch = GRAS_LRZ_BUFFER_PITCH(
        A8XX, .pitch = layout.lrz_pitch * 2u, .array_pitch = layout.lrz_layer_size);
    const auto lrz_fc_base = pack_A6XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE({.qword = lrz_fc_va});
    const auto lrz_dinfo = GRAS_LRZ_DEPTH_BUFFER_INFO(A8XX, .depth_format = dfmt);
    const auto lrz_cb = GRAS_LRZ_CB_CNTL(A8XX, .double_buffer_pitch = layout.lrz_buffer_size);
    const auto lrz_slice_pitch = GRAS_LRZ_BUFFER_SLICE_PITCH(
        A8XX, .gras_lrz_buffer_slice_pitch = layout.lrz_slice_pitch);

    const std::pair<uint32_t, uint32_t> lrz_crb[8] = {
        {lrz_base.reg, static_cast<uint32_t>(lrz_base.value & 0xFFFFFFFFu)},
        {lrz_base.reg + 1u, static_cast<uint32_t>((lrz_base.value >> 32u) & 0xFFFFFFFFu)},
        {lrz_pitch.reg, static_cast<uint32_t>(lrz_pitch.value)},
        {lrz_fc_base.reg, static_cast<uint32_t>(lrz_fc_base.value & 0xFFFFFFFFu)},
        {lrz_fc_base.reg + 1u, static_cast<uint32_t>((lrz_fc_base.value >> 32u) & 0xFFFFFFFFu)},
        {lrz_dinfo.reg, static_cast<uint32_t>(lrz_dinfo.value)},
        {lrz_cb.reg, static_cast<uint32_t>(lrz_cb.value)},
        {lrz_slice_pitch.reg, static_cast<uint32_t>(lrz_slice_pitch.value)},
    };
    NmEmitStatus st = writer.emit_context_reg_bunch(lrz_crb, 8u);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_GRAS_LRZ_VIEW_INFO(
        .base_layer = 0u, .layer_count = 1u, .base_mip_level = 0u));
    if (st != NM_EMIT_OK) return st;

    if (!is_reuse) {
        st = writer.emit_reg32(GRAS_LRZ_CNTL(A8XX, .enable = true));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_LRZ_CNTL2(A8XX, .disable_on_wrong_dir = true, .fc_enable = true));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_reg32(GRAS_LRZ_DEPTH_CLEAR(
            A8XX, .gras_lrz_depth_clear = std::bit_cast<float>(ds.clear_value[0])));
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_event(LRZ_CLEAR);
        if (st != NM_EMIT_OK) return st;
    } else {
        st = writer.emit_reg32(GRAS_LRZ_DEPTH_CLEAR(
            A8XX, .gras_lrz_depth_clear = std::bit_cast<float>(saved_clear_depth_bits)));
        if (st != NM_EMIT_OK) return st;
    }

    lrz_out.active = true;
    lrz_out.valid = true;
    lrz_out.dirty = true;
    lrz_out.last_regs_valid = false;
    return NM_EMIT_OK;
}

NmEmitStatus emit_a830_lrz_update_for_draw(Gen8IbWriter &writer,
                                           A830LrzState &lrz,
                                           const NmDepthStencilPayload &ds,
                                           bool ds_valid) {
    const bool do_lrz = lrz.active && lrz.dirty;
    const bool do_zmode = lrz.zmode_dirty;
    if (!do_lrz && !do_zmode) return NM_EMIT_OK;
    lrz.dirty = false;
    lrz.zmode_dirty = false;

    const bool z_test = ds_valid && (ds.depth_test_enable != 0u);
    const bool z_write = ds_valid && (ds.depth_write_enable != 0u);
    const bool sten = ds_valid && (ds.stencil_enable != 0u);

    bool f_on_dfail = false;
    bool b_on_dfail = false;
    bool sten_may_kill = false;
    bool sten_dep_depth = false;
    bool sten_writes = false;
    if (sten) {
        const bool front_valid = (ds.stencil_front_word & (1u << 16u)) != 0u;
        const bool back_valid = (ds.stencil_back_word & (1u << 16u)) != 0u;
        const auto f_func = front_valid ? a830_map_compare_func(ds.stencil_front_word & 0x7u) : FUNC_ALWAYS;
        const auto f_fail = front_valid ? a830_map_stencil_op((ds.stencil_front_word >> 4u) & 0x7u) : STENCIL_KEEP;
        const auto f_zpass = front_valid ? a830_map_stencil_op((ds.stencil_front_word >> 8u) & 0x7u) : STENCIL_KEEP;
        const auto f_zfail = front_valid ? a830_map_stencil_op((ds.stencil_front_word >> 12u) & 0x7u) : STENCIL_KEEP;
        const auto b_func = back_valid ? a830_map_compare_func(ds.stencil_back_word & 0x7u) : FUNC_ALWAYS;
        const auto b_fail = back_valid ? a830_map_stencil_op((ds.stencil_back_word >> 4u) & 0x7u) : STENCIL_KEEP;
        const auto b_zpass = back_valid ? a830_map_stencil_op((ds.stencil_back_word >> 8u) & 0x7u) : STENCIL_KEEP;
        const auto b_zfail = back_valid ? a830_map_stencil_op((ds.stencil_back_word >> 12u) & 0x7u) : STENCIL_KEEP;
        const uint32_t f_wrmask = (ds.stencil_read_write_mask >> 16u) & 0xFFu;
        const uint32_t b_wrmask = (ds.stencil_read_write_mask >> 24u) & 0xFFu;

        sten_may_kill = (f_func != FUNC_ALWAYS || b_func != FUNC_ALWAYS);
        f_on_dfail = (f_wrmask != 0u) && (f_fail != STENCIL_KEEP || f_zfail != STENCIL_KEEP);
        b_on_dfail = (b_wrmask != 0u) && (b_fail != STENCIL_KEEP || b_zfail != STENCIL_KEEP);
        sten_dep_depth = ((f_wrmask != 0u) && (f_zpass != f_zfail)) ||
                         ((b_wrmask != 0u) && (b_zpass != b_zfail));
        sten_writes = ((f_wrmask != 0u) && (f_fail != STENCIL_KEEP || f_zpass != STENCIL_KEEP || f_zfail != STENCIL_KEEP)) ||
                      ((b_wrmask != 0u) && (b_fail != STENCIL_KEEP || b_zpass != STENCIL_KEEP || b_zfail != STENCIL_KEEP));
    }

    uint32_t cntl_val = 0u;
    uint32_t cntl2_val = 0u;
    uint32_t rb_val = 0u;

    if (do_lrz && lrz.valid && z_test) {
        bool disable_lrz = false;
        bool temp_disable = false;
        bool draw_disable_write = false;
        uint8_t cur_dir = 0u;
        bool greater = false;
        enum a6xx_lrz_dir_status hw_dir = static_cast<enum a6xx_lrz_dir_status>(0);

        if (lrz.pipe_force_late_z) {
            if (z_write && lrz.prev_dir == 0u) disable_lrz = true;
            else temp_disable = true;
        }
        if (lrz.pipe_fs_kill_fragments || lrz.pipe_alpha_to_coverage) {
            draw_disable_write = true;
        }

        const auto hw_zfunc = a830_map_compare_func(ds.depth_compare_func);
        switch (ds.depth_compare_func) {
            case NM_COMPARE_ALWAYS:
            case NM_COMPARE_NOT_EQUAL:
                if (z_write) {
                    disable_lrz = true;
                    hw_dir = LRZ_DIR_INVALID;
                } else {
                    temp_disable = true;
                }
                break;
            case NM_COMPARE_EQUAL:
            case NM_COMPARE_NEVER:
                temp_disable = true;
                break;
            case NM_COMPARE_GREATER:
            case NM_COMPARE_GREATER_EQUAL:
                cur_dir = 2u;
                greater = true;
                hw_dir = LRZ_DIR_GE;
                break;
            case NM_COMPARE_LESS:
            case NM_COMPARE_LESS_EQUAL:
                cur_dir = 1u;
                greater = false;
                hw_dir = LRZ_DIR_LE;
                break;
            default:
                temp_disable = true;
                break;
        }

        if (lrz.prev_dir != 0u && cur_dir != 0u && lrz.prev_dir != cur_dir) {
            if (z_write) disable_lrz = true;
            else temp_disable = true;
        }
        if (z_write && cur_dir != 0u) lrz.prev_dir = cur_dir;

        if (sten) {
            if (sten_may_kill) draw_disable_write = true;
            if (f_on_dfail || b_on_dfail) temp_disable = true;
            if (lrz.is_gmem_binning && sten_dep_depth) lrz.disable_write_for_rp = true;
        }
        if (lrz.is_gmem_binning) {
            if (lrz.pipe_blend_reads_or_partial && z_write) draw_disable_write = true;
            if (lrz.pipe_all_color_writes_skipped && z_write && lrz.color_written_with_z_test) {
                lrz.disable_write_for_rp = true;
            }
        }
        if (!lrz.pipe_all_color_writes_skipped) lrz.color_written_with_z_test = true;
        if (disable_lrz) lrz.valid = false;

        if (lrz.valid && !temp_disable) {
            const bool lrz_write = z_write && !lrz.disable_write_for_rp && !draw_disable_write;
            const auto g_cntl = GRAS_LRZ_CNTL(
                A8XX,
                .enable = true,
                .lrz_write = lrz_write,
                .greater = greater,
                .z_write_enable = z_write,
                .dir = hw_dir,
                .dir_write = z_write,
                .z_func = hw_zfunc,
            );
            const auto g_cntl2 = GRAS_LRZ_CNTL2(
                A8XX,
                .disable_on_wrong_dir = true,
                .fc_enable = true,
            );
            const auto r_cntl = A6XX_RB_LRZ_CNTL(.enable = true);
            cntl_val = static_cast<uint32_t>(g_cntl.value);
            cntl2_val = static_cast<uint32_t>(g_cntl2.value);
            rb_val = static_cast<uint32_t>(r_cntl.value);
        }
    }

    NmEmitStatus st = NM_EMIT_OK;
    if (do_lrz) {
        if (!lrz.last_regs_valid ||
            cntl_val != lrz.last_cntl_val ||
            cntl2_val != lrz.last_cntl2_val ||
            rb_val != lrz.last_rb_val) {
            st = writer.emit_reg32(GRAS_LRZ_CNTL(A8XX, .dword = cntl_val));
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_reg32(GRAS_LRZ_CNTL2(A8XX, .dword = cntl2_val));
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_reg32(A6XX_RB_LRZ_CNTL(.dword = rb_val));
            if (st != NM_EMIT_OK) return st;
            lrz.last_cntl_val = cntl_val;
            lrz.last_cntl2_val = cntl2_val;
            lrz.last_rb_val = rb_val;
            lrz.last_regs_valid = true;
        }
    }

    if (do_zmode) {
        enum a6xx_ztest_mode zmode = A6XX_EARLY_Z;
        if (lrz.pipe_force_late_z) {
            zmode = A6XX_LATE_Z;
        } else if (lrz.pipe_fs_kill_fragments || lrz.pipe_alpha_to_coverage) {
            zmode = (z_write || sten_writes) ? A6XX_EARLY_Z_LATE_Z : A6XX_EARLY_Z;
        }
        const uint32_t zm_u = static_cast<uint32_t>(zmode);
        if (zm_u != lrz.last_zmode) {
            st = writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = zmode));
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = zmode));
            if (st != NM_EMIT_OK) return st;
            lrz.last_zmode = zm_u;
        }
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_a830_vsc_pseudo_regs(Gen8IbWriter &writer,
                                       uint64_t vsc_bo_va,
                                       const NmA740VscPlan &vsc) {
    if (vsc_bo_va == 0ULL || vsc.prim_strm_pitch == 0u || vsc.draw_strm_pitch == 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint64_t prim_base = vsc_bo_va + vsc.prim_offset;
    const uint64_t draw_base = vsc_bo_va + vsc.draw_offset;
    const uint64_t size_base = vsc_bo_va + vsc.size_offset;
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
    return writer.emit_pkt7(CP_SET_PSEUDO_REG, pseudo_pkt, 9u);
}

NmEmitStatus emit_a830_binning_pass_begin(Gen8IbWriter &writer,
                                          const NmRenderPassBeginPayload &rp,
                                          const NmA740GmemTilePlan &plan,
                                          const NmA740VscPlan &vsc,
                                          uint64_t vsc_bo_va,
                                          bool lrz_active) {
    if (vsc_bo_va == 0ULL || vsc.used_pipes == 0u ||
        rp.render_width == 0u || rp.render_height == 0u ||
        vsc.prim_strm_pitch <= NM_A830_VSC_PAD_BYTES ||
        vsc.draw_strm_pitch <= NM_A830_VSC_PAD_BYTES) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    NmEmitStatus st = emit_a830_vsc_pseudo_regs(writer, vsc_bo_va, vsc);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(VPC_SO_OVERRIDE(A8XX, .disable = false));
    if (st != NM_EMIT_OK) return st;

    st = emit_a830_bin_size(writer, plan.bin_w, plan.bin_h, BINNING_PASS,
                            /*force_lrz_write_dis=*/false,
                            LRZ_FEEDBACK_EARLY_Z_LATE_Z,
                            /*force_lrz_dis=*/!lrz_active);
    if (st != NM_EMIT_OK) return st;

    const uint32_t wx2 = std::min<uint32_t>(rp.render_width, 16384u) - 1u;
    const uint32_t wy2 = std::min<uint32_t>(rp.render_height, 16384u) - 1u;
    const auto win_tl = GRAS_SC_WINDOW_SCISSOR_TL(A8XX, .x = 0u, .y = 0u);
    const auto win_br = GRAS_SC_WINDOW_SCISSOR_BR(A8XX, .x = wx2, .y = wy2);
    const auto a2d_tl = GRAS_A2D_SCISSOR_TL(A8XX, .x = 0u, .y = 0u);
    const auto a2d_br = GRAS_A2D_SCISSOR_BR(A8XX, .x = wx2, .y = wy2);
    const uint32_t win_sc[2] = {static_cast<uint32_t>(win_tl.value), static_cast<uint32_t>(win_br.value)};
    const uint32_t a2d_sc[2] = {static_cast<uint32_t>(a2d_tl.value), static_cast<uint32_t>(a2d_br.value)};
    st = writer.emit_pkt4(win_tl.reg, win_sc, 2u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt4(a2d_tl.reg, a2d_sc, 2u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t m_vis = pack_a830_set_marker(RM6_BIN_VISIBILITY, false);
    st = writer.emit_pkt7(CP_SET_MARKER, &m_vis, 1u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t one = 1u;
    st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &one, 1u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_SET_MODE, &one, 1u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_wfi();
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_VFD_RENDER_MODE(.render_mode = BINNING_PASS));
    if (st != NM_EMIT_OK) return st;

    // A8XX VSC pipe config & stream pitches (VSC_BIN_SIZE(A8XX) shifts binh << 16).
    st = writer.emit_reg32(VSC_BIN_SIZE(A8XX, .binw = plan.bin_w, .binh = plan.bin_h));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_EXPANDED_BIN_CNTL(.nx = plan.tile_count_x, .ny = plan.tile_count_y));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt4(REG_A6XX_VSC_PIPE_CONFIG_REG(0), vsc.pipe_config, NM_A830_VSC_MAX_PIPES);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_PIPE_DATA_PRIM_STRIDE(.dword = vsc.prim_strm_pitch));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_PIPE_DATA_PRIM_LENGTH(.dword = vsc.prim_strm_pitch - NM_A830_VSC_PAD_BYTES));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_PIPE_DATA_DRAW_STRIDE(.dword = vsc.draw_strm_pitch));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_VSC_PIPE_DATA_DRAW_LENGTH(.dword = vsc.draw_strm_pitch - NM_A830_VSC_PAD_BYTES));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(VSC_UNKNOWN_0D08(A8XX, .dword = 0u));
    if (st != NM_EMIT_OK) return st;

    // Disable FS & FS preamble during BINNING_PASS.
    st = writer.emit_reg32(A6XX_SP_PS_CNTL_0(.dword = 0u));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(A6XX_SP_PS_CONFIG(.enabled = false));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(SP_PS_CONST_CONFIG(A8XX, .constlen = 4u, .enabled = false));
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_event(VSC_BINNING_START);
    if (st != NM_EMIT_OK) return st;

    const auto rb_wo = A6XX_RB_WINDOW_OFFSET(.x = 0u, .y = 0u);
    const auto tpl_wo = A6XX_TPL1_WINDOW_OFFSET(.x = 0u, .y = 0u);
    const std::pair<uint32_t, uint32_t> bin_wo[2] = {
        {rb_wo.reg, static_cast<uint32_t>(rb_wo.value)},
        {tpl_wo.reg, static_cast<uint32_t>(tpl_wo.value)},
    };
    return writer.emit_context_reg_bunch(bin_wo, 2u);
}

NmEmitStatus emit_a830_binning_pass_end(Gen8IbWriter &writer,
                                        uint64_t vsc_bo_va,
                                        const NmA740VscPlan &vsc,
                                        bool flush_lrz) {
    if (vsc_bo_va == 0ULL || vsc.size_offset == 0u) return NM_EMIT_ERR_INVALID_ARGUMENT;

    NmEmitStatus st = writer.emit_disable_all_draw_states();
    if (st != NM_EMIT_OK) return st;

    if (flush_lrz) {
        st = writer.emit_event(LRZ_FLUSH_INVALIDATE);
        if (st != NM_EMIT_OK) return st;
    }
    st = writer.emit_event(VSC_BINNING_END);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_event(CACHE_CLEAN);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_wfi();
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t zero = 0u;
    st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &zero, 1u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_SET_MODE, &zero, 1u);
    if (st != NM_EMIT_OK) return st;

    // Snapshot VSC_CHANNEL_VISIBILITY(0..31) to VSC state memory and load into CP on-chip memory
    // (Mesa 6faf5977 tu_cmd_buffer.cc:3736-3787) for CP_REG_TEST(SOURCE_OC_MEM).
    const uint64_t vsc_state_va = vsc_bo_va + static_cast<uint64_t>(vsc.size_offset) + 0x1000ULL;
    const uint32_t reg2mem[3] = {
        CP_REG_TO_MEM_0_REG(REG_A6XX_VSC_CHANNEL_VISIBILITY(0)) |
            CP_REG_TO_MEM_0_CNT(NM_A830_VSC_MAX_PIPES),
        static_cast<uint32_t>(vsc_state_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((vsc_state_va >> 32u) & 0xFFFFFFFFu),
    };
    st = writer.emit_pkt7(CP_REG_TO_MEM, reg2mem, 3u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t mem2oc[4] = {
        NM_A830_VSC_MAX_PIPES,
        0u,
        static_cast<uint32_t>(vsc_state_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((vsc_state_va >> 32u) & 0xFFFFFFFFu),
    };
    st = writer.emit_pkt7(CP_MEM_TO_OC_MEM, mem2oc, 4u);
    if (st != NM_EMIT_OK) return st;

    return writer.emit_reg32(VPC_SO_OVERRIDE(A8XX, .disable = true));
}

struct A830GmemResolveRects {
    struct Rect {
        uint32_t x0 = 0u;
        uint32_t y0 = 0u;
        uint32_t x2 = 0u;
        uint32_t y2 = 0u;
    };
    Rect mem;
    Rect clr;
};

static bool a830_gmem_resolve_rects(const NmRenderPassBeginPayload &rp,
                                    const NmA740GmemTilePlan &plan,
                                    const A830GmemClipRect *clip,
                                    A830GmemResolveRects &out) {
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
        (clip->x0 % NM_A830_GMEM_ALIGN_W) != 0u || (clip->x1 % NM_A830_GMEM_ALIGN_W) != 0u ||
        (clip->y0 % NM_A830_GMEM_ALIGN_H) != 0u || (clip->y1 % NM_A830_GMEM_ALIGN_H) != 0u ||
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

static bool a830_need_tile_end_wfi(uint32_t cp_blit_store_mask,
                                   uint32_t cp_blit_resolve_mask,
                                   bool disable_sample_counter,
                                   bool fb_fetch_active) {
    // Sm8750Gpu A830HwInit.h programs RB_CCU_CNTL = 0x68 (CONCURRENT_RESOLVE_MODE_2 |
    // CONCURRENT_UNRESOLVE_MODE_FULL). Omitting per-tile CP_WAIT_FOR_IDLE lets Tile T's
    // BLIT_EVENT_STORE overlap Tile T+1's BLIT_EVENT_LOAD/CLEAR and 3D shading across all 6 CCUs.
    // NATIVE_METAL_TILE_END_WFI: 0=skip all eligible (default), 1=always WFI, 2=WFI on FB-fetch.
    static const int sTileEndWfiMode = []() -> int {
        const char *e = std::getenv("NATIVE_METAL_TILE_END_WFI");
        if (!e || e[0] == '\0') return 0;
        return std::atoi(e);
    }();
    return cp_blit_store_mask != 0u ||
           cp_blit_resolve_mask != 0u ||
           disable_sample_counter ||
           (sTileEndWfiMode == 1) ||
           (sTileEndWfiMode == 2 && fb_fetch_active);
}

NmEmitStatus emit_a830_gmem_tile_begin(Gen8IbWriter &writer,
                                       const NmRenderPassBeginPayload &rp,
                                       const NmA740GmemTilePlan &plan,
                                       uint32_t tx,
                                       uint32_t ty,
                                       uint32_t dynamic_reset_mask,
                                       const NmA740VscPlan *vsc,
                                       bool lrz_active,
                                       bool disable_sample_counter,
                                       const NmRenderPassAttachmentDesc *sep_stencil,
                                       bool emit_a2d_scissor,
                                       A830GmemTileCondSkip *partial_cond_skip,
                                       bool fb_fetch_active,
                                       const A830GmemClipRect *clip) {
    A830GmemResolveRects rects{};
    if (!a830_gmem_resolve_rects(rp, plan, clip, rects)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    // 1. RM6_BIN_RENDER_START | A8XX_CP_SET_MARKER_0_USES_GMEM (0x80).
    const uint32_t m_start = pack_a830_set_marker(RM6_BIN_RENDER_START, true);
    NmEmitStatus st = writer.emit_pkt7(CP_SET_MARKER, &m_start, 1u);
    if (st != NM_EMIT_OK) return st;

    const bool hw_vsc = (vsc != nullptr && vsc->used_pipes > 0u);
    const auto lrz_fb_mask =
        hw_vsc ? LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z : LRZ_FEEDBACK_EARLY_Z_LATE_Z;
    st = emit_a830_bin_size(writer, plan.bin_w, plan.bin_h, RENDERING_PASS,
                            /*force_lrz_write_dis=*/false,
                            lrz_fb_mask,
                            /*force_lrz_dis=*/!lrz_active);
    if (st != NM_EMIT_OK) return st;

    st = writer.emit_reg32(A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS));
    if (st != NM_EMIT_OK) return st;

    const uint32_t x1 = tx * plan.bin_w;
    const uint32_t y1 = ty * plan.bin_h;
    const uint32_t x2 = std::min<uint32_t>(x1 + plan.bin_w, 16384u) - 1u;
    const uint32_t y2 = std::min<uint32_t>(y1 + plan.bin_h, 16384u) - 1u;

    const auto win_tl = GRAS_SC_WINDOW_SCISSOR_TL(A8XX, .x = x1, .y = y1);
    const auto win_br = GRAS_SC_WINDOW_SCISSOR_BR(A8XX, .x = x2, .y = y2);
    const uint32_t win_sc[2] = {static_cast<uint32_t>(win_tl.value), static_cast<uint32_t>(win_br.value)};
    st = writer.emit_pkt4(win_tl.reg, win_sc, 2u);
    if (st != NM_EMIT_OK) return st;

    if (emit_a2d_scissor) {
        const uint32_t ax1 = clip ? std::max(x1, rects.clr.x0) : x1;
        const uint32_t ay1 = clip ? std::max(y1, rects.clr.y0) : y1;
        const uint32_t ax2 = clip ? std::min(x2, rects.clr.x2) : x2;
        const uint32_t ay2 = clip ? std::min(y2, rects.clr.y2) : y2;
        const auto a2d_tl = GRAS_A2D_SCISSOR_TL(A8XX, .x = ax1, .y = ay1);
        const auto a2d_br = GRAS_A2D_SCISSOR_BR(A8XX, .x = std::max(ax1, ax2), .y = std::max(ay1, ay2));
        const uint32_t a2d_sc[2] = {static_cast<uint32_t>(a2d_tl.value), static_cast<uint32_t>(a2d_br.value)};
        st = writer.emit_pkt4(a2d_tl.reg, a2d_sc, 2u);
        if (st != NM_EMIT_OK) return st;
    }

    const auto rb_wo = A6XX_RB_WINDOW_OFFSET(.x = x1, .y = y1);
    const auto rbr_wo = A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = x1, .y = y1);
    const auto sp_wo = SP_WINDOW_OFFSET(A8XX, .x = x1, .y = y1);
    const auto tpl_wo = A6XX_TPL1_WINDOW_OFFSET(.x = x1, .y = y1);
    const auto tpla_wo = TPL1_A2D_WINDOW_OFFSET(A8XX, .x = x1, .y = y1);
    const std::pair<uint32_t, uint32_t> win_offsets[5] = {
        {rb_wo.reg, static_cast<uint32_t>(rb_wo.value)},
        {rbr_wo.reg, static_cast<uint32_t>(rbr_wo.value)},
        {sp_wo.reg, static_cast<uint32_t>(sp_wo.value)},
        {tpl_wo.reg, static_cast<uint32_t>(tpl_wo.value)},
        {tpla_wo.reg, static_cast<uint32_t>(tpla_wo.value)},
    };
    st = writer.emit_context_reg_bunch(win_offsets, 5u);
    if (st != NM_EMIT_OK) return st;

    // 2. HW VSC tile visibility select (A830 has_abs_bin_mask=true -> 5-dword CP_SET_BIN_DATA5_OFFSET).
    uint32_t tile_pipe = 0u;
    uint32_t tile_slot = 0u;
    if (hw_vsc) {
        const uint32_t px = tx / vsc->pipe_w;
        const uint32_t py = ty / vsc->pipe_h;
        tile_pipe = py * vsc->pipe_count_x + px;
        const uint32_t local_x = tx % vsc->pipe_w;
        const uint32_t local_y = ty % vsc->pipe_h;
        const uint32_t last_w = ((plan.tile_count_x - 1u) % vsc->pipe_w) + 1u;
        const uint32_t pw = (px + 1u == vsc->pipe_count_x) ? last_w : vsc->pipe_w;
        tile_slot = local_y * pw + local_x;
        const uint32_t slot_mask = 1u << tile_slot;

        st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;
        const uint32_t mode0 = 0u;
        st = writer.emit_pkt7(CP_SET_MODE, &mode0, 1u);
        if (st != NM_EMIT_OK) return st;

        const uint32_t bin_pkt[5] = {
            vsc->pipe_sizes[tile_pipe] |
                CP_SET_BIN_DATA5_0_VSC_N(tile_slot) |
                CP_SET_BIN_DATA5_0_VSC_MASK(1u) |
                CP_SET_BIN_DATA5_0_ABS_MASK(ABS_MASK),
            slot_mask,
            tile_pipe * vsc->draw_strm_pitch,
            tile_pipe * 4u,
            tile_pipe * vsc->prim_strm_pitch,
        };
        st = writer.emit_pkt7(CP_SET_BIN_DATA5_OFFSET, bin_pkt, 5u);
        if (st != NM_EMIT_OK) return st;

        const uint32_t vis_off = 0u;
        st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_off, 1u);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt7(CP_SET_MODE, &mode0, 1u);
        if (st != NM_EMIT_OK) return st;
    } else {
        const uint32_t vis_on = 1u;
        st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_on, 1u);
        if (st != NM_EMIT_OK) return st;
        const uint32_t mode0 = 0u;
        st = writer.emit_pkt7(CP_SET_MODE, &mode0, 1u);
        if (st != NM_EMIT_OK) return st;
    }

    if (disable_sample_counter) {
        st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.disable = true));
        if (st != NM_EMIT_OK) return st;
    }

    const bool use_partial_skip = (partial_cond_skip != nullptr && hw_vsc);
    if (use_partial_skip) {
        auto att_stores = [](uint32_t store_act) -> bool {
            return store_act == NM_STORE_ACTION_STORE ||
                   store_act == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
        };
        bool emitted_uncond_clear = false;
        for (uint32_t i = 0u; i < rp.color_count; ++i) {
            const auto &ci = rp.colors[i];
            if (ci.pixel_format == NM_FMT_NONE) continue;
            if (ci.load_action == NM_LOAD_ACTION_CLEAR && att_stores(ci.store_action)) {
                uint32_t cvals[4]{};
                nm_a740_pack_resolve_clear_color(ci.pixel_format, ci.clear_value, cvals);
                st = emit_a830_resolve_clear(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                             i, A830ResolveAspect::Color, cvals,
                                             rects.clr.x0, rects.clr.y0, rects.clr.x2, rects.clr.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_uncond_clear = true;
            }
        }
        if (rp.has_depth_stencil) {
            const auto &ds = rp.depth_stencil;
            const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
            const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
            if (has_sep_stencil && (!sep_stencil || is_s8_only)) return NM_EMIT_ERR_INVALID_ARGUMENT;
            if (!is_s8_only && ds.load_action == NM_LOAD_ACTION_CLEAR && att_stores(ds.store_action)) {
                uint32_t dvals[4]{};
                nm_a740_pack_resolve_clear_color(ds.pixel_format, ds.clear_value, dvals);
                st = emit_a830_resolve_clear(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                             0x8u, A830ResolveAspect::Depth, dvals,
                                             rects.clr.x0, rects.clr.y0, rects.clr.x2, rects.clr.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_uncond_clear = true;
            }
            if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
                const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
                uint32_t s_load = 0u, s_store = 0u;
                a830_extract_stencil_actions(ds, s_load, s_store);
                if (s_load == NM_LOAD_ACTION_CLEAR && att_stores(s_store)) {
                    const uint32_t svals[4] = {rp.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
                    st = emit_a830_resolve_clear(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                                 0x9u, A830ResolveAspect::Stencil, svals,
                                                 rects.clr.x0, rects.clr.y0, rects.clr.x2, rects.clr.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_uncond_clear = true;
                }
            }
        }
        if (emitted_uncond_clear) {
            st = writer.emit_event(CCU_END_RESOLVE_GROUP);
            if (st != NM_EMIT_OK) return st;
        }

        partial_cond_skip->pipe = tile_pipe;
        partial_cond_skip->slot = tile_slot;
        const uint32_t reg_test =
            A6XX_CP_REG_TEST_0_OC_MEM_OFFSET(tile_pipe) |
            A6XX_CP_REG_TEST_0_SOURCE(SOURCE_OC_MEM) |
            A6XX_CP_REG_TEST_0_BIT(tile_slot) |
            A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME;
        st = writer.emit_pkt7(CP_REG_TEST, &reg_test, 1u);
        if (st != NM_EMIT_OK) return st;
        const uint32_t cond_hdr[2] = {CP_COND_REG_EXEC_0_MODE(PRED_TEST), 0u};
        st = writer.emit_pkt7(CP_COND_REG_EXEC, cond_hdr, 2u);
        if (st != NM_EMIT_OK) return st;
        partial_cond_skip->cond_dwords_idx = writer.word_count() - 1u;
        partial_cond_skip->cond_start_wc = writer.word_count();

        bool emitted_cond = false;
        for (uint32_t i = 0u; i < rp.color_count; ++i) {
            const auto &ci = rp.colors[i];
            if (ci.pixel_format == NM_FMT_NONE) continue;
            if (ci.load_action == NM_LOAD_ACTION_LOAD) {
                st = emit_a830_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                                rp.sample_count, i, A830ResolveAspect::Color, BLIT_EVENT_LOAD,
                                                rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_cond = true;
            } else if (ci.load_action == NM_LOAD_ACTION_CLEAR && !att_stores(ci.store_action)) {
                uint32_t cvals[4]{};
                nm_a740_pack_resolve_clear_color(ci.pixel_format, ci.clear_value, cvals);
                st = emit_a830_resolve_clear(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                             i, A830ResolveAspect::Color, cvals,
                                             rects.clr.x0, rects.clr.y0, rects.clr.x2, rects.clr.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_cond = true;
            }
        }
        if (rp.has_depth_stencil) {
            const auto &ds = rp.depth_stencil;
            const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
            const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
            if (!is_s8_only) {
                if (ds.load_action == NM_LOAD_ACTION_LOAD) {
                    st = emit_a830_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                                    rp.sample_count, 0x8u, A830ResolveAspect::Depth, BLIT_EVENT_LOAD,
                                                    rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_cond = true;
                } else if (ds.load_action == NM_LOAD_ACTION_CLEAR && !att_stores(ds.store_action)) {
                    uint32_t dvals[4]{};
                    nm_a740_pack_resolve_clear_color(ds.pixel_format, ds.clear_value, dvals);
                    st = emit_a830_resolve_clear(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                                 0x8u, A830ResolveAspect::Depth, dvals,
                                                 rects.clr.x0, rects.clr.y0, rects.clr.x2, rects.clr.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_cond = true;
                }
            }
            if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
                const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
                uint32_t s_load = 0u, s_store = 0u;
                a830_extract_stencil_actions(ds, s_load, s_store);
                if (s_load == NM_LOAD_ACTION_LOAD) {
                    st = emit_a830_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                                    rp.sample_count, 0x9u, A830ResolveAspect::Stencil, BLIT_EVENT_LOAD,
                                                    rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_cond = true;
                } else if (s_load == NM_LOAD_ACTION_CLEAR && !att_stores(s_store)) {
                    const uint32_t svals[4] = {rp.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
                    st = emit_a830_resolve_clear(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                                 0x9u, A830ResolveAspect::Stencil, svals,
                                                 rects.clr.x0, rects.clr.y0, rects.clr.x2, rects.clr.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_cond = true;
                }
            }
        }
        if (emitted_cond) {
            st = writer.emit_event(CCU_END_RESOLVE_GROUP);
            if (st != NM_EMIT_OK) return st;
        }
        if (fb_fetch_active) {
            if (emitted_uncond_clear || emitted_cond) {
                st = writer.emit_event(CCU_RESOLVE_CLEAN);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
                if (st != NM_EMIT_OK) return st;
            }
            st = writer.emit_event(CACHE_INVALIDATE7);
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_wfi();
            if (st != NM_EMIT_OK) return st;
        }
        if (disable_sample_counter) {
            st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.disable = false));
            if (st != NM_EMIT_OK) return st;
        }
        if (dynamic_reset_mask != 0u) {
            st = emit_metal_default_dynamic_state(writer, rp.render_width, rp.render_height, dynamic_reset_mask);
            if (st != NM_EMIT_OK) return st;
        }
        return NM_EMIT_OK;
    }

    // 3. Unconditional per-tile GMEM LOAD / unaligned force_load / CLEAR.
    auto needs_unaligned_preload = [&](const NmRenderPassAttachmentDesc &att,
                                       uint32_t load_act, uint32_t store_act) -> bool {
        if (att.va == 0ULL) return false;
        const bool stores = (store_act == NM_STORE_ACTION_STORE ||
                             store_act == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        if (!stores || load_act == NM_LOAD_ACTION_LOAD) return false;
        return ((plan.resolve_w_aligned > rp.render_width) && (att.width > rp.render_width)) ||
               ((plan.resolve_h_aligned > rp.render_height) && (att.height > rp.render_height));
    };

    bool any_conflict = false;
    bool color_preload[8]{};
    bool depth_preload = false;
    bool stencil_preload = false;
    bool has_any_clear = false;
    for (uint32_t i = 0u; i < rp.color_count; ++i) {
        const auto &ci = rp.colors[i];
        if (ci.pixel_format == NM_FMT_NONE) continue;
        color_preload[i] = needs_unaligned_preload(ci, ci.load_action, ci.store_action) &&
                           !a830_color_store_uses_cp_blit(ci, rp.sample_count, rp.render_width, rp.render_height);
        if (ci.load_action == NM_LOAD_ACTION_CLEAR) {
            has_any_clear = true;
            if (color_preload[i]) any_conflict = true;
        }
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (has_sep_stencil && (!sep_stencil || is_s8_only)) return NM_EMIT_ERR_INVALID_ARGUMENT;
        if (!is_s8_only) {
            depth_preload = needs_unaligned_preload(ds, ds.load_action, ds.store_action);
            if (ds.load_action == NM_LOAD_ACTION_CLEAR) {
                has_any_clear = true;
                if (depth_preload) any_conflict = true;
            }
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
            uint32_t s_load = 0u, s_store = 0u;
            a830_extract_stencil_actions(ds, s_load, s_store);
            stencil_preload = needs_unaligned_preload(st_att, s_load, s_store);
            if (s_load == NM_LOAD_ACTION_CLEAR) {
                has_any_clear = true;
                if (stencil_preload) any_conflict = true;
            }
        }
    }

    bool emitted_load = false;
    for (uint32_t i = 0u; i < rp.color_count; ++i) {
        const auto &ci = rp.colors[i];
        if (ci.pixel_format == NM_FMT_NONE) continue;
        if (ci.load_action == NM_LOAD_ACTION_LOAD || color_preload[i]) {
            st = emit_a830_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                            rp.sample_count, i, A830ResolveAspect::Color, BLIT_EVENT_LOAD,
                                            rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
            if (st != NM_EMIT_OK) return st;
            emitted_load = true;
        }
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (!is_s8_only && (ds.load_action == NM_LOAD_ACTION_LOAD || depth_preload)) {
            st = emit_a830_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                            rp.sample_count, 0x8u, A830ResolveAspect::Depth, BLIT_EVENT_LOAD,
                                            rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
            if (st != NM_EMIT_OK) return st;
            emitted_load = true;
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
            uint32_t s_load = 0u, s_store = 0u;
            a830_extract_stencil_actions(ds, s_load, s_store);
            if (s_load == NM_LOAD_ACTION_LOAD || stencil_preload) {
                st = emit_a830_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                                rp.sample_count, 0x9u, A830ResolveAspect::Stencil, BLIT_EVENT_LOAD,
                                                rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_load = true;
            }
        }
    }
    if (emitted_load && any_conflict && has_any_clear) {
        st = writer.emit_event(CCU_END_RESOLVE_GROUP);
        if (st != NM_EMIT_OK) return st;
    }

    bool emitted_clear = false;
    for (uint32_t i = 0u; i < rp.color_count; ++i) {
        const auto &ci = rp.colors[i];
        if (ci.pixel_format == NM_FMT_NONE) continue;
        if (ci.load_action == NM_LOAD_ACTION_CLEAR) {
            uint32_t cvals[4]{};
            nm_a740_pack_resolve_clear_color(ci.pixel_format, ci.clear_value, cvals);
            st = emit_a830_resolve_clear(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                         i, A830ResolveAspect::Color, cvals,
                                         rects.clr.x0, rects.clr.y0, rects.clr.x2, rects.clr.y2);
            if (st != NM_EMIT_OK) return st;
            emitted_clear = true;
        }
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (!is_s8_only && ds.load_action == NM_LOAD_ACTION_CLEAR) {
            uint32_t dvals[4]{};
            nm_a740_pack_resolve_clear_color(ds.pixel_format, ds.clear_value, dvals);
            st = emit_a830_resolve_clear(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                         0x8u, A830ResolveAspect::Depth, dvals,
                                         rects.clr.x0, rects.clr.y0, rects.clr.x2, rects.clr.y2);
            if (st != NM_EMIT_OK) return st;
            emitted_clear = true;
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
            uint32_t s_load = 0u, s_store = 0u;
            a830_extract_stencil_actions(ds, s_load, s_store);
            if (s_load == NM_LOAD_ACTION_CLEAR) {
                const uint32_t svals[4] = {rp.stencil_clear_value & 0xFFu, 0u, 0u, 0u};
                st = emit_a830_resolve_clear(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                             0x9u, A830ResolveAspect::Stencil, svals,
                                             rects.clr.x0, rects.clr.y0, rects.clr.x2, rects.clr.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_clear = true;
            }
        }
    }
    if (emitted_clear || (emitted_load && !(any_conflict && has_any_clear))) {
        st = writer.emit_event(CCU_END_RESOLVE_GROUP);
        if (st != NM_EMIT_OK) return st;
    }

    // OPT-NM1 Turnip Guard #1: After GMEM BLIT_EVENT_LOAD/CLEAR and before draw #0 on every tile,
    // clean CCU resolve writes and invalidate UCHE so TPL1 never sees stale lines from the
    // previous tile's GMEM offset when reading [[color(0..7)]] through TILE6_2.
    if (fb_fetch_active) {
        if (emitted_clear || emitted_load) {
            st = writer.emit_event(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_event(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_wfi();
        if (st != NM_EMIT_OK) return st;
    }

    if (disable_sample_counter) {
        st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.disable = false));
        if (st != NM_EMIT_OK) return st;
    }

    if (dynamic_reset_mask != 0u) {
        st = emit_metal_default_dynamic_state(writer, rp.render_width, rp.render_height, dynamic_reset_mask);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_a830_gmem_tile_end_mrt(Gen8IbWriter &writer,
                                         const NmRenderPassBeginPayload &rp,
                                         const NmA740GmemTilePlan &plan,
                                         const NmRenderPassAttachmentDesc *resolve_colors,
                                         uint32_t resolve_mask,
                                         bool hw_vsc_active,
                                         bool disable_sample_counter,
                                         const NmRenderPassAttachmentDesc *sep_stencil,
                                         A830GmemTileCondSkip *partial_cond_skip,
                                         const A830GmemClipRect *clip,
                                         bool fb_fetch_active) {
    A830GmemResolveRects rects{};
    if (!a830_gmem_resolve_rects(rp, plan, clip, rects)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    NmEmitStatus st = NM_EMIT_OK;
    if (partial_cond_skip != nullptr && partial_cond_skip->cond_dwords_idx != UINT32_MAX) {
        st = writer.emit_disable_all_draw_states();
        if (st != NM_EMIT_OK) return st;
        const uint32_t cur_wc = writer.word_count();
        if (cur_wc >= partial_cond_skip->cond_start_wc) {
            writer.patch_word(partial_cond_skip->cond_dwords_idx, cur_wc - partial_cond_skip->cond_start_wc);
        }
        partial_cond_skip->cond_dwords_idx = UINT32_MAX;
        if (hw_vsc_active) {
            const uint32_t m_eod = pack_a830_set_marker(RM6_BIN_END_OF_DRAWS, true);
            st = writer.emit_pkt7(CP_SET_MARKER, &m_eod, 1u);
            if (st != NM_EMIT_OK) return st;
            const uint32_t vis_on = 1u;
            st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_on, 1u);
            if (st != NM_EMIT_OK) return st;
        }
    } else {
        if (hw_vsc_active) {
            const uint32_t m_eod = pack_a830_set_marker(RM6_BIN_END_OF_DRAWS, true);
            st = writer.emit_pkt7(CP_SET_MARKER, &m_eod, 1u);
            if (st != NM_EMIT_OK) return st;
            const uint32_t vis_on = 1u;
            st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_on, 1u);
            if (st != NM_EMIT_OK) return st;
        }
        st = writer.emit_disable_all_draw_states();
        if (st != NM_EMIT_OK) return st;
    }

    if (disable_sample_counter) {
        st = writer.emit_reg32(A6XX_RB_SAMPLE_COUNTER_CNTL(.disable = true));
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t m_resolve = pack_a830_set_marker(RM6_BIN_RESOLVE, true);
    st = writer.emit_pkt7(CP_SET_MARKER, &m_resolve, 1u);
    if (st != NM_EMIT_OK) return st;

    if (partial_cond_skip != nullptr) {
        auto att_stores = [](uint32_t store_act) -> bool {
            return store_act == NM_STORE_ACTION_STORE ||
                   store_act == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
        };
        bool emitted_uncond = false;
        bool has_cond = false;
        for (uint32_t i = 0u; i < rp.color_count; ++i) {
            const auto &ci = rp.colors[i];
            if (ci.pixel_format == NM_FMT_NONE || !att_stores(ci.store_action)) continue;
            if (ci.load_action == NM_LOAD_ACTION_CLEAR) {
                st = emit_a830_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                                rp.sample_count, i, A830ResolveAspect::Color, BLIT_EVENT_STORE,
                                                rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_uncond = true;
            } else {
                has_cond = true;
            }
        }
        if (rp.has_depth_stencil) {
            const auto &ds = rp.depth_stencil;
            const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
            const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
            if (has_sep_stencil && (!sep_stencil || is_s8_only)) return NM_EMIT_ERR_INVALID_ARGUMENT;
            if (!is_s8_only && ds.store_action == NM_STORE_ACTION_STORE) {
                if (ds.load_action == NM_LOAD_ACTION_CLEAR) {
                    st = emit_a830_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                                    rp.sample_count, 0x8u, A830ResolveAspect::Depth, BLIT_EVENT_STORE,
                                                    rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                    if (st != NM_EMIT_OK) return st;
                    emitted_uncond = true;
                } else {
                    has_cond = true;
                }
            }
            if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
                const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
                uint32_t s_load = 0u, s_store = 0u;
                a830_extract_stencil_actions(ds, s_load, s_store);
                if (s_store == NM_STORE_ACTION_STORE) {
                    if (s_load == NM_LOAD_ACTION_CLEAR) {
                        st = emit_a830_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                                        rp.sample_count, 0x9u, A830ResolveAspect::Stencil, BLIT_EVENT_STORE,
                                                        rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                        if (st != NM_EMIT_OK) return st;
                        emitted_uncond = true;
                    } else {
                        has_cond = true;
                    }
                }
            }
        }
        if (emitted_uncond) {
            st = writer.emit_event(CCU_END_RESOLVE_GROUP);
            if (st != NM_EMIT_OK) return st;
        }
        if (has_cond) {
            const uint32_t reg_test =
                A6XX_CP_REG_TEST_0_OC_MEM_OFFSET(partial_cond_skip->pipe) |
                A6XX_CP_REG_TEST_0_SOURCE(SOURCE_OC_MEM) |
                A6XX_CP_REG_TEST_0_BIT(partial_cond_skip->slot) |
                A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME;
            st = writer.emit_pkt7(CP_REG_TEST, &reg_test, 1u);
            if (st != NM_EMIT_OK) return st;
            const uint32_t cond_hdr[2] = {CP_COND_REG_EXEC_0_MODE(PRED_TEST), 0u};
            st = writer.emit_pkt7(CP_COND_REG_EXEC, cond_hdr, 2u);
            if (st != NM_EMIT_OK) return st;
            const uint32_t cs_dw_idx = writer.word_count() - 1u;
            const uint32_t cs_start_wc = writer.word_count();
            for (uint32_t i = 0u; i < rp.color_count; ++i) {
                const auto &ci = rp.colors[i];
                if (ci.pixel_format == NM_FMT_NONE || !att_stores(ci.store_action) ||
                    ci.load_action == NM_LOAD_ACTION_CLEAR) continue;
                st = emit_a830_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                                rp.sample_count, i, A830ResolveAspect::Color, BLIT_EVENT_STORE,
                                                rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                if (st != NM_EMIT_OK) return st;
            }
            if (rp.has_depth_stencil) {
                const auto &ds = rp.depth_stencil;
                const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
                const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
                if (!is_s8_only && ds.store_action == NM_STORE_ACTION_STORE &&
                    ds.load_action != NM_LOAD_ACTION_CLEAR) {
                    st = emit_a830_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                                    rp.sample_count, 0x8u, A830ResolveAspect::Depth, BLIT_EVENT_STORE,
                                                    rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                    if (st != NM_EMIT_OK) return st;
                }
                if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
                    const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
                    uint32_t s_load = 0u, s_store = 0u;
                    a830_extract_stencil_actions(ds, s_load, s_store);
                    if (s_store == NM_STORE_ACTION_STORE && s_load != NM_LOAD_ACTION_CLEAR) {
                        st = emit_a830_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                                        rp.sample_count, 0x9u, A830ResolveAspect::Stencil, BLIT_EVENT_STORE,
                                                        rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                        if (st != NM_EMIT_OK) return st;
                    }
                }
            }
            st = writer.emit_event(CCU_END_RESOLVE_GROUP);
            if (st != NM_EMIT_OK) return st;
            writer.patch_word(cs_dw_idx, writer.word_count() - cs_start_wc);
        }
        if (a830_need_tile_end_wfi(0u, 0u, disable_sample_counter, fb_fetch_active)) {
            st = writer.emit_wfi();
            if (st != NM_EMIT_OK) return st;
        }
        const uint32_t m_end = pack_a830_set_marker(RM6_BIN_RENDER_END, false);
        return writer.emit_pkt7(CP_SET_MARKER, &m_end, 1u);
    }

    bool emitted_g1 = false;
    bool need_g2_resolve = false;
    uint32_t cp_blit_store_mask = 0u;
    uint32_t cp_blit_resolve_mask = 0u;

    for (uint32_t i = 0u; i < rp.color_count; ++i) {
        const auto &ci = rp.colors[i];
        if (ci.pixel_format == NM_FMT_NONE) continue;
        const bool do_store =
            (ci.store_action == NM_STORE_ACTION_STORE ||
             ci.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        const bool do_resolve =
            (ci.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             ci.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);

        if (do_store) {
            if (a830_color_store_uses_cp_blit(ci, rp.sample_count, rp.render_width, rp.render_height)) {
                cp_blit_store_mask |= (1u << i);
            } else {
                st = emit_a830_resolve_mem_blit(writer, ci, plan.color_gmem_offset[i], rp.sample_count,
                                                rp.sample_count, i, A830ResolveAspect::Color, BLIT_EVENT_STORE,
                                                rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_g1 = true;
            }
        }
        if (do_resolve) {
            if (!resolve_colors || (resolve_mask & (1u << i)) == 0u) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const uint32_t base_cpp = a830_gmem_format_cpp(ci.pixel_format);
            const bool resolve_unaligned_spill =
                ((plan.resolve_w_aligned > rp.render_width) && (resolve_colors[i].width > rp.render_width)) ||
                ((plan.resolve_h_aligned > rp.render_height) && (resolve_colors[i].height > rp.render_height));
            const bool can_fast_resolve =
                !resolve_unaligned_spill &&
                !a830_resolve_needs_cp_blit(resolve_colors[i], rp.render_width, rp.render_height) &&
                a830_att_safe_for_gmem(resolve_colors[i], rp.render_width, rp.render_height,
                                       base_cpp, 1u, true, true);
            if (!can_fast_resolve) {
                cp_blit_resolve_mask |= (1u << i);
            } else if (!do_store) {
                st = emit_a830_resolve_mem_blit(writer, resolve_colors[i], plan.color_gmem_offset[i],
                                                rp.sample_count, 1u, i, A830ResolveAspect::Color,
                                                BLIT_EVENT_STORE,
                                                rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_g1 = true;
            } else if (rp.color_count == 1u) {
                st = emit_a830_resolve_mem_blit(writer, resolve_colors[0], plan.color_gmem_offset[0],
                                                rp.sample_count, 1u, 1u, A830ResolveAspect::Color,
                                                BLIT_EVENT_STORE,
                                                rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_g1 = true;
            } else {
                need_g2_resolve = true;
            }
        }
    }

    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep_stencil = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if (has_sep_stencil && (!sep_stencil || is_s8_only)) return NM_EMIT_ERR_INVALID_ARGUMENT;
        if (!is_s8_only && ds.store_action == NM_STORE_ACTION_STORE) {
            st = emit_a830_resolve_mem_blit(writer, ds, plan.depth_gmem_offset, rp.sample_count,
                                            rp.sample_count, 0x8u, A830ResolveAspect::Depth, BLIT_EVENT_STORE,
                                            rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
            if (st != NM_EMIT_OK) return st;
            emitted_g1 = true;
        }
        if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) {
            const auto &st_att = has_sep_stencil ? *sep_stencil : ds;
            uint32_t s_load = 0u, s_store = 0u;
            a830_extract_stencil_actions(ds, s_load, s_store);
            if (s_store == NM_STORE_ACTION_STORE) {
                st = emit_a830_resolve_mem_blit(writer, st_att, plan.stencil_gmem_offset, rp.sample_count,
                                                rp.sample_count, 0x9u, A830ResolveAspect::Stencil, BLIT_EVENT_STORE,
                                                rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                if (st != NM_EMIT_OK) return st;
                emitted_g1 = true;
            }
        }
    }

    if (emitted_g1) {
        st = writer.emit_event(CCU_END_RESOLVE_GROUP);
        if (st != NM_EMIT_OK) return st;
    }
    if (need_g2_resolve) {
        for (uint32_t i = 0u; i < rp.color_count; ++i) {
            const auto &ci = rp.colors[i];
            if (ci.pixel_format == NM_FMT_NONE) continue;
            if (ci.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE &&
                (cp_blit_resolve_mask & (1u << i)) == 0u) {
                st = emit_a830_resolve_mem_blit(writer, resolve_colors[i], plan.color_gmem_offset[i],
                                                rp.sample_count, 1u, i, A830ResolveAspect::Color,
                                                BLIT_EVENT_STORE,
                                                rects.mem.x0, rects.mem.y0, rects.mem.x2, rects.mem.y2);
                if (st != NM_EMIT_OK) return st;
            }
        }
        st = writer.emit_event(CCU_END_RESOLVE_GROUP);
        if (st != NM_EMIT_OK) return st;
    }

    for (uint32_t i = 0u; i < rp.color_count && cp_blit_store_mask != 0u; ++i) {
        if ((cp_blit_store_mask & (1u << i)) == 0u) continue;
        st = emit_a830_gmem_store_cp_blit(writer, rp.colors[i], plan.color_gmem_offset[i], 1u,
                                          plan.color_cpp[i], plan.bin_w, rp.render_width, rp.render_height);
        if (st != NM_EMIT_OK) return st;
    }
    if (cp_blit_resolve_mask != 0u) {
        const uint32_t eff_samples = rp.sample_count ? rp.sample_count : 1u;
        for (uint32_t i = 0u; i < rp.color_count; ++i) {
            if ((cp_blit_resolve_mask & (1u << i)) == 0u) continue;
            st = emit_a830_gmem_store_cp_blit(writer, resolve_colors[i], plan.color_gmem_offset[i],
                                              eff_samples, plan.color_cpp[i], plan.bin_w,
                                              rp.render_width, rp.render_height);
            if (st != NM_EMIT_OK) return st;
        }
    }

    if (a830_need_tile_end_wfi(cp_blit_store_mask, cp_blit_resolve_mask,
                               disable_sample_counter, fb_fetch_active)) {
        st = writer.emit_wfi();
        if (st != NM_EMIT_OK) return st;
    }
    const uint32_t m_end = pack_a830_set_marker(RM6_BIN_RENDER_END, false);
    return writer.emit_pkt7(CP_SET_MARKER, &m_end, 1u);
}

NmEmitStatus emit_a830_gmem_pass_epilogue(Gen8IbWriter &writer, bool lrz_active) {
    NmEmitStatus st = NM_EMIT_OK;
    if (lrz_active) {
        st = writer.emit_event(LRZ_FLUSH_INVALIDATE);
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_event(LRZ_CACHE_INVALIDATE);
        if (st != NM_EMIT_OK) return st;
        st = emit_a830_lrz_disable_buffer(writer);
        if (st != NM_EMIT_OK) return st;
    }

    st = writer.emit_barrier(true, true, true, lrz_active || writer.dirty_ccu_depth());
    if (st != NM_EMIT_OK) return st;
    writer.invalidate_sysmem_fast_chain();
    writer.reset_sysmem_mrt_dirty_mask();

    const uint32_t skip_off = 0u;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &skip_off, 1u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_SKIP_IB2_ENABLE_LOCAL, &skip_off, 1u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(VPC_SO_OVERRIDE(A8XX, .disable = false));
    if (st != NM_EMIT_OK) return st;

    // Restore canonical A830 12 MiB Sysmem CCU + 9-reg VPC/PC carveouts + buffer/bin/window state.
    const auto ccu_sys = RB_CCU_CACHE_CNTL(
        A8XX,
        .depth_cache_size = CCU_CACHE_SIZE_FULL,
        .depth_offset = kSysmemCcuDepthOffset,
        .color_cache_size = CCU_CACHE_SIZE_FULL,
        .color_offset = kSysmemCcuColorOffset,
    );
    st = writer.emit_reg32(ccu_sys);
    if (st != NM_EMIT_OK) return st;
    st = emit_a830_vpc_gmem_buffers(writer, false);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_BUFFER_CNTL(
        A8XX, .z_sysmem = true, .s_sysmem = true,
        .rt0_sysmem = true, .rt1_sysmem = true, .rt2_sysmem = true, .rt3_sysmem = true,
        .rt4_sysmem = true, .rt5_sysmem = true, .rt6_sysmem = true, .rt7_sysmem = true));
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_reg32(RB_CLEAR_TARGET(A8XX, .clear_mode = CLEAR_MODE_SYSMEM));
    if (st != NM_EMIT_OK) return st;
    st = emit_a830_bin_size(writer, 0u, 0u, RENDERING_PASS,
                            /*force_lrz_write_dis=*/true, LRZ_FEEDBACK_NONE, /*force_lrz_dis=*/true);
    if (st != NM_EMIT_OK) return st;

    const auto rb_wo = A6XX_RB_WINDOW_OFFSET(.x = 0u, .y = 0u);
    const auto rbr_wo = A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = 0u, .y = 0u);
    const auto sp_wo = SP_WINDOW_OFFSET(A8XX, .x = 0u, .y = 0u);
    const auto tpl_wo = A6XX_TPL1_WINDOW_OFFSET(.x = 0u, .y = 0u);
    const auto tpla_wo = TPL1_A2D_WINDOW_OFFSET(A8XX, .x = 0u, .y = 0u);
    const std::pair<uint32_t, uint32_t> restore_wo[5] = {
        {rb_wo.reg, static_cast<uint32_t>(rb_wo.value)},
        {rbr_wo.reg, static_cast<uint32_t>(rbr_wo.value)},
        {sp_wo.reg, static_cast<uint32_t>(sp_wo.value)},
        {tpl_wo.reg, static_cast<uint32_t>(tpl_wo.value)},
        {tpla_wo.reg, static_cast<uint32_t>(tpla_wo.value)},
    };
    st = writer.emit_context_reg_bunch(restore_wo, 5u);
    if (st != NM_EMIT_OK) return st;

    const uint32_t vis_on = 1u;
    st = writer.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_on, 1u);
    if (st != NM_EMIT_OK) return st;
    const uint32_t m_direct = pack_a830_set_marker(RM6_DIRECT_RENDER, false);
    return writer.emit_pkt7(CP_SET_MARKER, &m_direct, 1u);
}

} // namespace nm::pm4::a830
