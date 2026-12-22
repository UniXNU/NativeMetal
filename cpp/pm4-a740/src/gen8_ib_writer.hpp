// SPDX-License-Identifier: BSD-2-Clause-Patent
// Internal shared Gen8 (Adreno 830 / 0x44050001) IB writer & A2D helpers used by
// emitter_a830.cpp and sysmem_3d_a830.cpp. Strictly CP_PROTECT-clean against the
// 48-entry Sm8750Gpu A830HwInitProtectRegs table; zero shared mutable state with A740/A750.
#pragma once

#include "pm4_a740/emitter_a830.hpp"
#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/ubwc_a740.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace nm::pm4::a830 {

// Exact 12 MiB A830 Sysmem GMEM cache partition from Mesa 6faf5977
// fd6_gmem_cache.h (__calc_gmem_cache_offsets) + freedreno_devices.py (a8xx_gen1 + a8xx_vpc_cache_lg,
// num_ccu = 6, gmem_size = 12 MiB = 0xC00000):
//   0x870000..0x9F0000 : Depth CCU  (6 * 256 KiB = 1536 KiB)
//   0x9F0000..0xAB0000 : Color CCU  (6 * 128 KiB =  768 KiB)
//   0xAB0000..0xB10000 : VPC Pos    (6 *  64 KiB =  384 KiB)
//   0xB10000..0xBD0000 : VPC Attr   (6 * 128 KiB =  768 KiB)
//   0xBD0000..0xC00000 : VPC BV Pos (6 *  32 KiB =  192 KiB)
inline constexpr uint32_t kSysmemVpcAttrBufSize = 0x00020000u;   // 128 KiB
inline constexpr uint32_t kSysmemVpcAttrBufOffset = 0x00B10000u;
inline constexpr uint32_t kSysmemVpcPosBufSize = 0x00010000u;    // 64 KiB
inline constexpr uint32_t kSysmemVpcPosBufOffset = 0x00AB0000u;
inline constexpr uint32_t kSysmemVpcBvPosBufSize = 0x00008000u;  // 32 KiB
inline constexpr uint32_t kSysmemVpcBvPosBufOffset = 0x00BD0000u;

inline constexpr uint32_t kA830PreambleDwords = 64u;
inline constexpr uint32_t kA830PostBarrierReserveDwords = 28u;
inline constexpr uint32_t kA8303dStaticInitDwords = 140u;

inline uint32_t pack_a830_set_marker(enum a6xx_marker mode, bool uses_gmem = false) {
    return A8XX_CP_SET_MARKER_0_MODE(mode) |
           (uses_gmem ? A8XX_CP_SET_MARKER_0_USES_GMEM : 0u);
}

inline enum a6xx_format map_a830_pixel_format(uint16_t fmt, enum a3xx_color_swap &swap_out,
                                              enum adreno_2d_ifmt &ifmt_out, bool &srgb_out) {
    swap_out = WZYX;
    ifmt_out = R2D_UNORM8;
    srgb_out = false;
    switch (fmt) {
        case NM_FMT_A8_UNORM:               return FMT6_A8_UNORM;
        case NM_FMT_R8_UNORM:               return FMT6_8_UNORM;
        case NM_FMT_R8_UNORM_SRGB:          ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_UNORM;
        case NM_FMT_R8_SNORM:               return FMT6_8_SNORM;
        case NM_FMT_R8_UINT:
        case NM_FMT_STENCIL8:               ifmt_out = R2D_INT8; return FMT6_8_UINT;
        case NM_FMT_R8_SINT:                ifmt_out = R2D_INT8; return FMT6_8_SINT;
        case NM_FMT_R16_UNORM:
        case NM_FMT_DEPTH16_UNORM:          ifmt_out = R2D_FLOAT32; return FMT6_16_UNORM;
        case NM_FMT_R16_SNORM:              ifmt_out = R2D_FLOAT32; return FMT6_16_SNORM;
        case NM_FMT_R16_UINT:               ifmt_out = R2D_INT16; return FMT6_16_UINT;
        case NM_FMT_R16_SINT:               ifmt_out = R2D_INT16; return FMT6_16_SINT;
        case NM_FMT_R16_FLOAT:              ifmt_out = R2D_FLOAT16; return FMT6_16_FLOAT;
        case NM_FMT_RG8_UNORM:              return FMT6_8_8_UNORM;
        case NM_FMT_RG8_UNORM_SRGB:         ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_8_UNORM;
        case NM_FMT_RG8_SNORM:              return FMT6_8_8_SNORM;
        case NM_FMT_RG8_UINT:               ifmt_out = R2D_INT8; return FMT6_8_8_UINT;
        case NM_FMT_RG8_SINT:               ifmt_out = R2D_INT8; return FMT6_8_8_SINT;
        case NM_FMT_B5G6R5_UNORM:           swap_out = WXYZ; return FMT6_5_6_5_UNORM;
        case NM_FMT_A1BGR5_UNORM:           swap_out = XYZW; return FMT6_5_5_5_1_UNORM;
        case NM_FMT_ABGR4_UNORM:            swap_out = XYZW; return FMT6_4_4_4_4_UNORM;
        case NM_FMT_BGR5A1_UNORM:           swap_out = WXYZ; return FMT6_5_5_5_1_UNORM;
        case NM_FMT_R32_UINT:               ifmt_out = R2D_INT32; return FMT6_32_UINT;
        case NM_FMT_R32_SINT:               ifmt_out = R2D_INT32; return FMT6_32_SINT;
        case NM_FMT_R32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:          ifmt_out = R2D_FLOAT32; return FMT6_32_FLOAT;
        case NM_FMT_RG16_UNORM:             ifmt_out = R2D_FLOAT32; return FMT6_16_16_UNORM;
        case NM_FMT_RG16_SNORM:             ifmt_out = R2D_FLOAT32; return FMT6_16_16_SNORM;
        case NM_FMT_RG16_UINT:              ifmt_out = R2D_INT16; return FMT6_16_16_UINT;
        case NM_FMT_RG16_SINT:              ifmt_out = R2D_INT16; return FMT6_16_16_SINT;
        case NM_FMT_RG16_FLOAT:             ifmt_out = R2D_FLOAT16; return FMT6_16_16_FLOAT;
        case NM_FMT_RGBA8_UNORM:            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_UNORM_SRGB:       ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_SNORM:            return FMT6_8_8_8_8_SNORM;
        case NM_FMT_RGBA8_UINT:             ifmt_out = R2D_INT8; return FMT6_8_8_8_8_UINT;
        case NM_FMT_RGBA8_SINT:             ifmt_out = R2D_INT8; return FMT6_8_8_8_8_SINT;
        case NM_FMT_BGRA8_UNORM:            swap_out = WXYZ; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_BGRA8_UNORM_SRGB:       swap_out = WXYZ; ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGB10A2_UNORM:          ifmt_out = R2D_FLOAT16; return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RGB10A2_UINT:           ifmt_out = R2D_INT16; return FMT6_10_10_10_2_UINT;
        case NM_FMT_BGR10A2_UNORM:          swap_out = WXYZ; ifmt_out = R2D_FLOAT16; return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RG11B10_FLOAT:          ifmt_out = R2D_FLOAT16; return FMT6_11_11_10_FLOAT;
        case NM_FMT_RGB9E5_FLOAT:           ifmt_out = R2D_FLOAT32; return FMT6_9_9_9_E5_FLOAT;
        case NM_FMT_RG32_UINT:              ifmt_out = R2D_INT32; return FMT6_32_32_UINT;
        case NM_FMT_RG32_SINT:              ifmt_out = R2D_INT32; return FMT6_32_32_SINT;
        case NM_FMT_RG32_FLOAT:             ifmt_out = R2D_FLOAT32; return FMT6_32_32_FLOAT;
        case NM_FMT_RGBA16_UNORM:           ifmt_out = R2D_FLOAT32; return FMT6_16_16_16_16_UNORM;
        case NM_FMT_RGBA16_SNORM:           ifmt_out = R2D_FLOAT32; return FMT6_16_16_16_16_SNORM;
        case NM_FMT_RGBA16_UINT:            ifmt_out = R2D_INT16; return FMT6_16_16_16_16_UINT;
        case NM_FMT_RGBA16_SINT:            ifmt_out = R2D_INT16; return FMT6_16_16_16_16_SINT;
        case NM_FMT_RGBA16_FLOAT:           ifmt_out = R2D_FLOAT16; return FMT6_16_16_16_16_FLOAT;
        case NM_FMT_RGBA32_UINT:            ifmt_out = R2D_INT32; return FMT6_32_32_32_32_UINT;
        case NM_FMT_RGBA32_SINT:            ifmt_out = R2D_INT32; return FMT6_32_32_32_32_SINT;
        case NM_FMT_RGBA32_FLOAT:           ifmt_out = R2D_FLOAT32; return FMT6_32_32_32_32_FLOAT;
        default:                            return FMT6_NONE;
    }
}

inline uint32_t a830_pixel_format_bpp(uint16_t fmt) {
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
        default:                            return 0u;
    }
}

inline enum adreno_2d_output_ifmt_type map_a830_a2d_output_ifmt(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_UINT:
        case NM_FMT_STENCIL8:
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

inline bool map_a830_a2d_half_precision(uint16_t fmt) {
    return fmt == NM_FMT_R16_FLOAT || fmt == NM_FMT_RG16_FLOAT ||
           fmt == NM_FMT_RGBA16_FLOAT || fmt == NM_FMT_RG11B10_FLOAT;
}

inline enum a6xx_format map_a830_a2d_raw_copy_fmt(enum a6xx_format hw_fmt) {
    switch (hw_fmt) {
        case FMT6_8_SNORM:       return FMT6_8_UNORM;
        case FMT6_8_8_SNORM:     return FMT6_8_8_UNORM;
        case FMT6_8_8_8_8_SNORM: return FMT6_8_8_8_8_UNORM;
        default:                 return hw_fmt;
    }
}

inline enum a6xx_format map_a830_a2d_src_fmt(uint16_t nm_fmt, enum a6xx_tile_mode tile,
                                             enum a6xx_format hw_fmt, enum a3xx_color_swap &swap) {
    if (nm_fmt == NM_FMT_A1BGR5_UNORM && tile == TILE6_LINEAR && hw_fmt == FMT6_5_5_5_1_UNORM) {
        swap = WXYZ;
        return FMT6_1_5_5_5_UNORM;
    }
    return (hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_10_10_10_2_UNORM : hw_fmt;
}

inline enum a6xx_format map_a830_a2d_sp_fmt(enum a6xx_format hw_fmt) {
    return (hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_16_16_16_16_FLOAT : hw_fmt;
}

class Gen8IbWriter {
public:
    explicit Gen8IbWriter(const IbLimits &limits) : limits_(limits) {
        if (limits_.max_dwords_per_ib == 0u) limits_.max_dwords_per_ib = 16384u;
        if (limits_.max_bo_refs_per_ib == 0u) limits_.max_bo_refs_per_ib = 256u;
        if (limits_.max_relocs_per_ib == 0u) limits_.max_relocs_per_ib = 1024u;
        if (limits_.max_segments == 0u) limits_.max_segments = NM_MAX_IB_SEGMENTS_PER_SUBMIT;
    }

    [[nodiscard]] uint32_t segment_count() const {
        return static_cast<uint32_t>(batch_.segments.size());
    }
    [[nodiscard]] uint32_t word_count() const {
        return static_cast<uint32_t>(batch_.words.size());
    }
    [[nodiscard]] const IbLimits &limits() const { return limits_; }
    void patch_word(uint32_t word_index, uint32_t value) {
        if (word_index < batch_.words.size()) {
            batch_.words[word_index] = value;
        }
    }
    [[nodiscard]] bool in_pass() const { return active_pass_id_ != 0u; }
    [[nodiscard]] bool in_unsplittable_pass() const {
        return active_pass_id_ != 0u && pass_unsplittable_;
    }
    [[nodiscard]] const PersistentComputeState &compute_state() const {
        return compute_state_;
    }
    void set_compute_state(const PersistentComputeState &cs) {
        compute_state_ = cs;
    }
    void set_compute_bindless(uint32_t slot, uint64_t va, const NmResourceToken &tok) {
        if (slot < 8u) {
            compute_state_.bindless_va[slot] = va;
            compute_state_.bindless_tokens[slot] = tok;
        }
    }

    NmEmitStatus begin_pass(uint32_t pass_id, bool unsplittable) {
        if (pass_id == 0u || active_pass_id_ != 0u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        active_pass_id_ = pass_id;
        pass_unsplittable_ = unsplittable;
        pass_has_depth_ = true;
        pass_has_uav_write_ = true;
        return NM_EMIT_OK;
    }

    NmEmitStatus end_pass(uint32_t pass_id) {
        if (active_pass_id_ == 0u || active_pass_id_ != pass_id) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        active_pass_id_ = 0u;
        pass_unsplittable_ = false;
        pass_has_depth_ = false;
        pass_has_uav_write_ = false;
        return NM_EMIT_OK;
    }

    void set_pass_dirty_profile(bool has_depth, bool has_uav_write) {
        pass_has_depth_ = has_depth;
        pass_has_uav_write_ = has_uav_write;
    }

    [[nodiscard]] bool sysmem_fast_chain() const { return sysmem_fast_chain_; }
    [[nodiscard]] uint32_t sysmem_fast_gras_sc() const { return sysmem_fast_gras_sc_; }
    void set_sysmem_fast_chain(bool enabled, uint32_t gras_sc) {
        sysmem_fast_chain_ = enabled;
        sysmem_fast_gras_sc_ = gras_sc;
    }
    void set_sysmem_fast_gras_sc(uint32_t gras_sc) { sysmem_fast_gras_sc_ = gras_sc; }
    void invalidate_sysmem_fast_chain() { sysmem_fast_chain_ = false; }

    [[nodiscard]] uint8_t sysmem_mrt_dirty_mask() const { return sysmem_mrt_dirty_mask_; }
    void set_sysmem_mrt_dirty_mask(uint8_t mask) { sysmem_mrt_dirty_mask_ = mask; }
    void reset_sysmem_mrt_dirty_mask() { sysmem_mrt_dirty_mask_ = 0xFFu; }

    [[nodiscard]] bool dirty_ccu_depth() const { return dirty_ccu_depth_; }
    [[nodiscard]] bool any_dirty() const {
        return dirty_ccu_ || dirty_ccu_depth_ || dirty_blit_ || dirty_uche_ || dirty_cp_mem_;
    }

    // Legal pass-boundary pre-split: if an open segment already contains earlier commands and
    // cannot hold the upcoming render pass, split cleanly BEFORE begin_pass().
    NmEmitStatus prepare_segment_for_pass(uint32_t est_dwords, uint32_t new_bo_refs,
                                          uint32_t new_relocs, uint32_t seg_kind_flag) {
        if (active_pass_id_ != 0u) {
            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
        }
        if (!segment_open_) {
            return ensure_budget(est_dwords, new_bo_refs, new_relocs, seg_kind_flag);
        }
        const uint32_t post_ovh = limits_.emit_ib1_preamble ? kA830PostBarrierReserveDwords : 0u;
        const auto &seg = batch_.segments.back();
        const uint32_t init_ovh = static_3d_init_done_ ? 0u : kA8303dStaticInitDwords;
        if (static_cast<uint64_t>(seg.word_count) + est_dwords + init_ovh + post_ovh <=
                limits_.max_dwords_per_ib &&
            static_cast<uint64_t>(seg.bo_ref_count) + new_bo_refs <= limits_.max_bo_refs_per_ib &&
            static_cast<uint64_t>(seg.reloc_count) + new_relocs <= limits_.max_relocs_per_ib) {
            batch_.segments.back().flags |= seg_kind_flag;
            return NM_EMIT_OK;
        }
        if (batch_.segments.size() >= limits_.max_segments) {
            return NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED;
        }
        NmEmitStatus st = close_current_segment(true, false);
        if (st != NM_EMIT_OK) return st;
        st = open_segment(true);
        if (st != NM_EMIT_OK) return st;
        auto &next_seg = batch_.segments.back();
        if (static_cast<uint64_t>(next_seg.word_count) + est_dwords + kA8303dStaticInitDwords +
                    post_ovh >
                limits_.max_dwords_per_ib ||
            new_bo_refs > limits_.max_bo_refs_per_ib ||
            new_relocs > limits_.max_relocs_per_ib) {
            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
        }
        next_seg.flags |= seg_kind_flag;
        return NM_EMIT_OK;
    }

    NmEmitStatus ensure_budget(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                               uint32_t new_relocs, uint32_t seg_kind_flag) {
        const uint32_t pre_ovh = limits_.emit_ib1_preamble ? kA830PreambleDwords : 0u;
        const uint32_t post_ovh = limits_.emit_ib1_preamble ? kA830PostBarrierReserveDwords : 0u;

        if (!segment_open_) {
            if (static_cast<uint64_t>(pre_ovh) + worst_case_dwords + post_ovh >
                    limits_.max_dwords_per_ib ||
                new_bo_refs > limits_.max_bo_refs_per_ib ||
                new_relocs > limits_.max_relocs_per_ib) {
                return active_pass_id_ != 0u ? NM_EMIT_ERR_UNSPLITTABLE_PASS
                                             : NM_EMIT_ERR_OUT_OF_CAPACITY;
            }
            NmEmitStatus st = open_segment(false);
            if (st != NM_EMIT_OK) return st;
            batch_.segments.back().flags |= seg_kind_flag;
            return NM_EMIT_OK;
        }

        auto &seg = batch_.segments.back();
        if (static_cast<uint64_t>(seg.word_count) + worst_case_dwords + post_ovh <=
                limits_.max_dwords_per_ib &&
            static_cast<uint64_t>(seg.bo_ref_count) + new_bo_refs <= limits_.max_bo_refs_per_ib &&
            static_cast<uint64_t>(seg.reloc_count) + new_relocs <= limits_.max_relocs_per_ib) {
            seg.flags |= seg_kind_flag;
            return NM_EMIT_OK;
        }

        // Contract 3: never split mid-render-pass.
        if (active_pass_id_ != 0u) {
            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
        }

        // Legal segment split at command boundary.
        if (batch_.segments.size() >= limits_.max_segments) {
            return NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED;
        }
        NmEmitStatus st = close_current_segment(true, false);
        if (st != NM_EMIT_OK) return st;

        st = open_segment(true);
        if (st != NM_EMIT_OK) return st;

        auto &next_seg = batch_.segments.back();
        if (static_cast<uint64_t>(next_seg.word_count) + worst_case_dwords + post_ovh >
                limits_.max_dwords_per_ib ||
            static_cast<uint64_t>(next_seg.bo_ref_count) + new_bo_refs >
                limits_.max_bo_refs_per_ib ||
            static_cast<uint64_t>(next_seg.reloc_count) + new_relocs >
                limits_.max_relocs_per_ib) {
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        next_seg.flags |= seg_kind_flag;
        return NM_EMIT_OK;
    }

    NmEmitStatus add_bo_ref(const NmResourceToken &tok) {
        if (!segment_open_ || batch_.segments.empty() || tok.id == 0ULL) {
            return NM_EMIT_OK;
        }
        auto &seg = batch_.segments.back();
        const NmResourceToken *base = batch_.bo_refs.data() + seg.bo_ref_start;
        if (bo_index_.find(base, seg.bo_ref_count, tok) != UINT32_MAX) {
            return NM_EMIT_OK;
        }
        if (seg.bo_ref_count >= limits_.max_bo_refs_per_ib) {
            return active_pass_id_ != 0u ? NM_EMIT_ERR_UNSPLITTABLE_PASS
                                         : NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        batch_.bo_refs.push_back(tok);
        seg.bo_ref_count += 1u;
        bo_index_.note_appended(batch_.bo_refs.data() + seg.bo_ref_start, seg.bo_ref_count);
        return NM_EMIT_OK;
    }

    NmEmitStatus add_reloc(const NmRelocEntry &reloc) {
        if (!segment_open_ || batch_.segments.empty() || limits_.skip_reloc_tables) {
            return NM_EMIT_OK;
        }
        auto &seg = batch_.segments.back();
        if (seg.reloc_count >= limits_.max_relocs_per_ib) {
            return active_pass_id_ != 0u ? NM_EMIT_ERR_UNSPLITTABLE_PASS
                                         : NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        batch_.relocs.push_back(reloc);
        seg.reloc_count += 1u;
        return NM_EMIT_OK;
    }

    void add_fence(const NmFenceDependency &fence) {
        if (!limits_.skip_reloc_tables) {
            batch_.fences.push_back(fence);
        }
    }

    NmEmitStatus emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count) {
        if (reg == 0u || reg > 0xFFFFu || count == 0u || count >= 0x7Fu || !values) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            if (is_reg_write_protected(reg + i)) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
            }
        }
        NmEmitStatus st = claim_words(1u + count);
        if (st != NM_EMIT_OK) return st;
        batch_.words.push_back(pm4_pkt4_hdr(static_cast<uint16_t>(reg), static_cast<uint16_t>(count)));
        batch_.words.insert(batch_.words.end(), values, values + count);
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_reg32(struct fd_reg_pair reg) {
        const uint32_t v = static_cast<uint32_t>(reg.value & 0xFFFFFFFFu);
        return emit_pkt4(reg.reg, &v, 1u);
    }

    NmEmitStatus emit_reg64(struct fd_reg_pair reg_lo, uint64_t value) {
        const uint64_t combined = value | reg_lo.value;
        const uint32_t v[2] = {
            static_cast<uint32_t>(combined & 0xFFFFFFFFu),
            static_cast<uint32_t>((combined >> 32u) & 0xFFFFFFFFu),
        };
        return emit_pkt4(reg_lo.reg, v, 2u);
    }

    NmEmitStatus emit_pkt7(enum adreno_pm4_type3_packets opcode, const uint32_t *payload,
                           uint32_t count) {
        if (count > 0x3FFFu || (count > 0u && !payload)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        NmEmitStatus st = claim_words(1u + count);
        if (st != NM_EMIT_OK) return st;
        batch_.words.push_back(
            pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(count)));
        if (count > 0u) {
            batch_.words.insert(batch_.words.end(), payload, payload + count);
        }
        switch (opcode) {
            case CP_EXEC_CS:
            case CP_EXEC_CS_INDIRECT:
                dirty_uche_ = true;
                has_prior_work_ = true;
                sysmem_fast_chain_ = false;
                break;
            case CP_BLIT:
                dirty_ccu_ = true;
                dirty_blit_ = true;
                has_prior_work_ = true;
                sysmem_fast_chain_ = false;
                break;
            case CP_DRAW_INDX_OFFSET:
            case CP_DRAW_INDIRECT_MULTI:
                dirty_ccu_ = true;
                if (!in_pass() || pass_has_depth_) {
                    dirty_ccu_depth_ = true;
                }
                if (!in_pass() || pass_has_uav_write_) {
                    dirty_uche_ = true;
                }
                has_prior_work_ = true;
                break;
            case CP_MEM_WRITE:
            case CP_MEM_TO_MEM:
                dirty_cp_mem_ = true;
                has_prior_work_ = true;
                break;
            default:
                break;
        }
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_context_reg_bunch(const std::pair<uint32_t, uint32_t> *pairs, size_t count) {
        if (!pairs || count == 0u || count > 0x1FFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t reg = pairs[i].first;
            // A2D blit-domain registers (0x8400..0x85FF, e.g. GRAS_A2D_SCISSOR_TL/BR 0x8507..0x8508)
            // are non-context registers on Gen8 and hang the CP if packed into CP_CONTEXT_REG_BUNCH.
            if (reg == 0u || reg > 0xFFFFu ||
                (reg >= 0x8400u && reg <= 0x85FFu) ||
                is_reg_write_protected(reg)) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
            }
        }
        const uint32_t payload_words = static_cast<uint32_t>(count * 2u);
        NmEmitStatus st = claim_words(1u + payload_words);
        if (st != NM_EMIT_OK) return st;
        batch_.words.push_back(
            pm4_pkt7_hdr(static_cast<uint8_t>(CP_CONTEXT_REG_BUNCH),
                         static_cast<uint16_t>(payload_words)));
        for (size_t i = 0u; i < count; ++i) {
            batch_.words.push_back(pairs[i].first);
            batch_.words.push_back(pairs[i].second);
        }
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_event(enum vgt_event_type ev) {
        const auto ew0 = CP_EVENT_WRITE7_0(
            .event = ev,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ew0.value);
        return emit_pkt7(CP_EVENT_WRITE7, &w0, 1u);
    }

    NmEmitStatus emit_wfi() {
        return emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0u);
    }

    void mark_ccu_depth_dirty() {
        dirty_ccu_depth_ = true;
        has_prior_work_ = true;
    }
    void mark_ccu_color_dirty() {
        dirty_ccu_ = true;
        has_prior_work_ = true;
    }
    void mark_uche_dirty() {
        dirty_uche_ = true;
        has_prior_work_ = true;
    }

    NmEmitStatus emit_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu,
                              bool clean_depth = false) {
        NmEmitStatus st = NM_EMIT_OK;
        if (clean_ccu) {
            st = emit_event(CCU_CLEAN_COLOR);
            if (st != NM_EMIT_OK) return st;
            if (clean_depth || dirty_ccu_depth_) {
                st = emit_event(CCU_CLEAN_DEPTH);
                if (st != NM_EMIT_OK) return st;
            }
            st = emit_event(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            if (invalidate_reads) {
                st = emit_event(CCU_INVALIDATE_COLOR);
                if (st != NM_EMIT_OK) return st;
                if (clean_depth || dirty_ccu_depth_) {
                    st = emit_event(CCU_INVALIDATE_DEPTH);
                    if (st != NM_EMIT_OK) return st;
                }
            }
            dirty_ccu_ = false;
            dirty_ccu_depth_ = false;
            dirty_blit_ = false;
        }
        if (flush_writes) {
            st = emit_event(CACHE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            dirty_uche_ = false;
        }
        if (invalidate_reads) {
            st = emit_event(CACHE_INVALIDATE7);
            if (st != NM_EMIT_OK) return st;
        }
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;
        dirty_cp_mem_ = false;
        return emit_wfi();
    }

    // Domain-aware inter-pass barrier for A830: skips Depth CCU flush/invalidate on color-only
    // passes, skips all 5 CCU events on pure Compute/SP barriers when CCU/Blit are clean, and
    // elides redundant back-to-back full flushes immediately following a GMEM epilogue when no
    // untracked explicit barrier is requested. Respects A830 ubwc_coherency_quirk whenever
    // UCHE or UBWC writes are active.
    NmEmitStatus emit_barrier_ex(bool flush_writes, bool invalidate_reads,
                                 uint32_t src_stages, uint32_t dst_stages,
                                 uint32_t resource_hints) {
        (void)dst_stages;
        const bool is_explicit_untracked = (resource_hints & 128u) != 0u;
        const bool has_ubwc_hint = (resource_hints & 2u) != 0u;
        const bool any_ccu_dirty = dirty_ccu_ || dirty_ccu_depth_ || dirty_blit_;
        if (has_prior_work_ && !any_dirty() && !is_explicit_untracked) {
            // Prior pass/epilogue already flushed & invalidated all dirty cache domains.
            return NM_EMIT_OK;
        }
        // Preserve conservative full barrier when no prior work was observed in this segment
        // (e.g. standalone barrier batches or cross-submit explicit barriers).
        if (!has_prior_work_ || is_explicit_untracked) {
            return emit_barrier(flush_writes || !invalidate_reads,
                                invalidate_reads || !flush_writes,
                                true,
                                true);
        }
        constexpr uint32_t kSpStages = NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT;
        const bool pure_sp_src =
            (src_stages != 0u) && ((src_stages & ~kSpStages) == 0u) && !any_ccu_dirty;
        const bool do_clean_ccu = !pure_sp_src && (dirty_ccu_ || dirty_blit_ || dirty_ccu_depth_);
        const bool do_clean_depth = dirty_ccu_depth_;
        const bool do_flush_uche =
            (flush_writes || !invalidate_reads) &&
            (dirty_uche_ || has_ubwc_hint || (src_stages == 0u && !do_clean_ccu));
        const bool do_inv_reads = invalidate_reads || !flush_writes;

        NmEmitStatus st = NM_EMIT_OK;
        if (do_clean_ccu) {
            if (dirty_ccu_ || dirty_blit_) {
                st = emit_event(CCU_CLEAN_COLOR);
                if (st != NM_EMIT_OK) return st;
                st = emit_event(CCU_RESOLVE_CLEAN);
                if (st != NM_EMIT_OK) return st;
            }
            if (do_clean_depth) {
                st = emit_event(CCU_CLEAN_DEPTH);
                if (st != NM_EMIT_OK) return st;
            }
            if (do_inv_reads) {
                if (dirty_ccu_ || dirty_blit_) {
                    st = emit_event(CCU_INVALIDATE_COLOR);
                    if (st != NM_EMIT_OK) return st;
                }
                if (do_clean_depth) {
                    st = emit_event(CCU_INVALIDATE_DEPTH);
                    if (st != NM_EMIT_OK) return st;
                }
            }
            dirty_ccu_ = false;
            dirty_ccu_depth_ = false;
            dirty_blit_ = false;
        }
        if (do_flush_uche) {
            st = emit_event(CACHE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            dirty_uche_ = false;
        }
        if (do_inv_reads) {
            st = emit_event(CACHE_INVALIDATE7);
            if (st != NM_EMIT_OK) return st;
        }
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;
        dirty_cp_mem_ = false;
        return emit_wfi();
    }

    // On-chip GMEM tile FB-fetch barrier: invalidate UCHE (TPL1 reads GMEM through UCHE)
    // without flushing CCU to SYSMEM mid-tile (zero DDR roundtrip).
    NmEmitStatus emit_gmem_fb_fetch_barrier() {
        NmEmitStatus st = emit_wfi();
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;
        return emit_wfi();
    }

    // Load 1..8 non-bindless SB6_FS_TEX descriptors from the IB2 descriptor tail for
    // Metal [[color(0..7)]] framebuffer fetch (exact 9-dword Mesa 6faf5977 tu_cmd_buffer.cc:3011-3023).
    NmEmitStatus emit_fs_tex_indirect_load(uint32_t ib2_desc_word_offset, uint32_t num_tex) {
        if (!segment_open_ || batch_.segments.empty() || num_tex == 0u || num_tex > 8u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t desc_words = num_tex * 16u;
        if (static_cast<uint64_t>(ib2_desc_word_offset) + desc_words > batch_.ib2_words.size()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t seg_idx = static_cast<uint32_t>(batch_.segments.size() - 1u);
        const uint32_t state0 =
            CP_LOAD_STATE6_0_DST_OFF(0u) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX) |
            CP_LOAD_STATE6_0_NUM_UNIT(num_tex);
        const uint32_t load_patch_off = batch_.segments.back().word_count + 2u;
        const uint32_t load_payload[3] = {state0, 0u, 0u};
        NmEmitStatus st = emit_pkt7(CP_LOAD_STATE6_FRAG, load_payload, 3u);
        if (st != NM_EMIT_OK) return st;

        NmPm4Ib2Patch load_patch{};
        load_patch.segment_index = seg_idx;
        load_patch.ib1_word_offset = load_patch_off;
        load_patch.ib2_word_offset = ib2_desc_word_offset;
        load_patch.ib2_word_count = desc_words;
        batch_.ib2_patches.push_back(load_patch);

        const uint32_t base_patch_off = batch_.segments.back().word_count + 1u;
        const uint32_t zero_qw[2] = {0u, 0u};
        st = emit_pkt4(REG_A6XX_SP_PS_TEXMEMOBJ_BASE, zero_qw, 2u);
        if (st != NM_EMIT_OK) return st;

        NmPm4Ib2Patch base_patch{};
        base_patch.segment_index = seg_idx;
        base_patch.ib1_word_offset = base_patch_off;
        base_patch.ib2_word_offset = ib2_desc_word_offset;
        base_patch.ib2_word_count = desc_words;
        batch_.ib2_patches.push_back(base_patch);

        return emit_reg32(A6XX_SP_PS_TSIZE(.sp_ps_tsize = num_tex));
    }

    // Turnip 0029-turnip-darwin-sysmem-feedback-flush.patch + Mesa a7xx_gen3/a830
    // `ubwc_coherency_quirk`: clean CCU color/depth, clean + invalidate UCHE (required for
    // UBWC UAV-write -> texture-read coherency), clean blit cache, and drain writes + WFI + WFM.
    NmEmitStatus emit_sysmem_feedback_barrier() {
        NmEmitStatus st = emit_event(CCU_CLEAN_COLOR);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CCU_CLEAN_DEPTH);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CACHE_CLEAN);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CCU_RESOLVE_CLEAN);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;
        st = emit_wfi();
        if (st != NM_EMIT_OK) return st;
        return emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
    }

    // Lazily emit Gen8 CP_PROTECT-clean 3D static context init once per IB1 segment before any
    // 3D render pass (Mesa 6faf5977 tu6_init_static_regs<A8XX> + a8xx_base_raw_magic_regs +
    // emit_vpc_attr_buf<A8XX>(sysmem) + tu_init_hw_rp<A8XX>).
    NmEmitStatus ensure_a830_3d_static_init() {
        if (static_3d_init_done_) {
            return NM_EMIT_OK;
        }
        static_3d_init_done_ = true;

        const auto gras_foveat_fdm0 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 0, .dword = 0u);
        const auto gras_foveat_fdm1 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 1, .dword = 0u);
        const auto gras_foveat_fdm2 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 2, .dword = 0u);
        const auto gras_foveat_fdm3 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 3, .dword = 0u);
        const auto gras_foveat_fdm4 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 4, .dword = 0u);
        const auto gras_foveat_fdm5 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 5, .dword = 0u);

        const auto rb_lrz2 = RB_LRZ_CNTL2(A8XX, .dword = 0u);
        const auto pc_980b = PC_UNKNOWN_980B(A8XX, .dword = 0x00800280u);
        const auto pc_mode = PC_MODE_CNTL(A8XX, .dword = 0x00003f00u);
        const auto sp_usize = SP_GFX_USIZE(A8XX, .dword = 0u);
        const auto vfd_mode = A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true);
        const auto gras_mode = GRAS_MODE_CNTL(A8XX, .dword = 0x2u);
        const auto vpc_repl = VPC_REPLACE_MODE_CNTL(A8XX, .dword = 0u);
        const auto vpc_rot = VPC_ROTATION_CNTL(A8XX, .dword = 0u);
        const auto vpc_so = VPC_SO_OVERRIDE(A8XX, .disable = true);
        const auto gras_sc_sc_cntl = GRAS_SC_SCREEN_SCISSOR_CNTL(A8XX, .dword = 0u);
        const auto sp_prog3 = SP_REG_PROG_ID_3(A8XX, .dword = 0xfcu);
        const auto vfd_rm = A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS);
        const auto rb_alpha = A6XX_RB_ALPHA_TEST_CNTL(.dword = 0u);
        const auto sp_alpha = SP_ALPHA_TEST_CNTL(A8XX, .alpha_test = false);
        const auto sp_ps0 = A6XX_SP_PS_CNTL_0(.dword = 0u);
        const auto sp_vs_ccfg = SP_VS_CONST_CONFIG(A8XX, .constlen = 8u, .enabled = true);
        const auto sp_hs_ccfg = SP_HS_CONST_CONFIG(A8XX, .dword = 0u);
        const auto sp_ds_ccfg = SP_DS_CONST_CONFIG(A8XX, .dword = 0u);
        const auto sp_gs_ccfg = SP_GS_CONST_CONFIG(A8XX, .dword = 0u);
        const auto sp_vs_hyst = SP_VS_HYSTERESIS(A8XX, .dword = 0u);
        const auto sp_ps_hyst = SP_PS_HYSTERESIS(A8XX, .dword = 0u);
        const auto sp_vs_vgs = SP_VS_VGS_CNTL(A8XX, .dword = 0u);
        const auto sp_ps_vgs = SP_PS_VGS_CNTL(A8XX, .dword = 0u);
        const auto vpc_unk = VPC_UNKNOWN_CNTL(A8XX, .dword = 0u);
        const auto rb_a2d_ap = RB_A2D_DEST_BUFFER_ARRAY_PITCH(A8XX, .dword = 0u);
        const auto gfx_bl_inv = A6XX_SP_GFX_BINDLESS_INVALIDATE(.dword = 1u);

        // Exact A830 12 MiB Sysmem VPC + PC GMEM buffer carveouts (Mesa fd6_gmem_cache.h).
        const auto vpc_attr_sz = VPC_ATTR_BUF_GMEM_SIZE(A8XX, .vpc_attr_buf_gmem_size = kSysmemVpcAttrBufSize);
        const auto vpc_attr_base = VPC_ATTR_BUF_GMEM_BASE(A8XX, .vpc_attr_buf_gmem_base = kSysmemVpcAttrBufOffset);
        const auto pc_attr_sz = PC_ATTR_BUF_GMEM_SIZE(A8XX, .pc_attr_buf_gmem_size = kSysmemVpcAttrBufSize);
        const auto vpc_pos_sz = VPC_POS_BUF_GMEM_SIZE(A8XX, .vpc_pos_buf_gmem_size = kSysmemVpcPosBufSize);
        const auto vpc_pos_base = VPC_POS_BUF_GMEM_BASE(A8XX, .vpc_pos_buf_gmem_base = kSysmemVpcPosBufOffset);
        const auto pc_pos_sz = PC_POS_BUF_GMEM_SIZE(A8XX, .pc_pos_buf_gmem_size = kSysmemVpcPosBufSize);
        const auto vpc_bv_pos_base = VPC_BV_POS_BUF_GMEM_BASE(A8XX, .vpc_bv_pos_buf_gmem_base = kSysmemVpcBvPosBufOffset);
        const auto vpc_bv_pos_sz = VPC_BV_POS_BUF_GMEM_SIZE(A8XX, .vpc_bv_pos_buf_gmem_size = kSysmemVpcBvPosBufSize);
        const auto pc_bv_pos_sz = PC_BV_POS_BUF_GMEM_SIZE(A8XX, .pc_bv_pos_buf_gmem_size = kSysmemVpcBvPosBufSize);

        const std::pair<uint32_t, uint32_t> init_3d[] = {
            {gras_foveat_fdm0.reg, static_cast<uint32_t>(gras_foveat_fdm0.value)},
            {gras_foveat_fdm1.reg, static_cast<uint32_t>(gras_foveat_fdm1.value)},
            {gras_foveat_fdm2.reg, static_cast<uint32_t>(gras_foveat_fdm2.value)},
            {gras_foveat_fdm3.reg, static_cast<uint32_t>(gras_foveat_fdm3.value)},
            {gras_foveat_fdm4.reg, static_cast<uint32_t>(gras_foveat_fdm4.value)},
            {gras_foveat_fdm5.reg, static_cast<uint32_t>(gras_foveat_fdm5.value)},
            {REG_A6XX_RB_UNKNOWN_8818, 0u},
            {REG_A6XX_RB_UNKNOWN_8819, 0u},
            {REG_A6XX_RB_UNKNOWN_881A, 0u},
            {REG_A6XX_RB_UNKNOWN_881B, 0u},
            {REG_A6XX_RB_UNKNOWN_881C, 0u},
            {REG_A6XX_RB_UNKNOWN_881D, 0u},
            {REG_A6XX_RB_UNKNOWN_881E, 0u},
            {rb_lrz2.reg, static_cast<uint32_t>(rb_lrz2.value)},
            {pc_980b.reg, static_cast<uint32_t>(pc_980b.value)},
            {pc_mode.reg, static_cast<uint32_t>(pc_mode.value)},
            {REG_A6XX_SP_PERFCTR_SHADER_MASK, 0x3fu},
            {sp_usize.reg, static_cast<uint32_t>(sp_usize.value)},
            {vfd_mode.reg, static_cast<uint32_t>(vfd_mode.value)},
            {gras_mode.reg, static_cast<uint32_t>(gras_mode.value)},
            {vpc_repl.reg, static_cast<uint32_t>(vpc_repl.value)},
            {vpc_rot.reg, static_cast<uint32_t>(vpc_rot.value)},
            {vpc_so.reg, static_cast<uint32_t>(vpc_so.value)},
            {gras_sc_sc_cntl.reg, static_cast<uint32_t>(gras_sc_sc_cntl.value)},
            {sp_prog3.reg, static_cast<uint32_t>(sp_prog3.value)},
            {vfd_rm.reg, static_cast<uint32_t>(vfd_rm.value)},
            {rb_alpha.reg, static_cast<uint32_t>(rb_alpha.value)},
            {sp_alpha.reg, static_cast<uint32_t>(sp_alpha.value)},
            {sp_ps0.reg, static_cast<uint32_t>(sp_ps0.value)},
            {sp_vs_ccfg.reg, static_cast<uint32_t>(sp_vs_ccfg.value)},
            {sp_hs_ccfg.reg, static_cast<uint32_t>(sp_hs_ccfg.value)},
            {sp_ds_ccfg.reg, static_cast<uint32_t>(sp_ds_ccfg.value)},
            {sp_gs_ccfg.reg, static_cast<uint32_t>(sp_gs_ccfg.value)},
            {sp_vs_hyst.reg, static_cast<uint32_t>(sp_vs_hyst.value)},
            {sp_ps_hyst.reg, static_cast<uint32_t>(sp_ps_hyst.value)},
            {sp_vs_vgs.reg, static_cast<uint32_t>(sp_vs_vgs.value)},
            {sp_ps_vgs.reg, static_cast<uint32_t>(sp_ps_vgs.value)},
            {vpc_unk.reg, static_cast<uint32_t>(vpc_unk.value)},
            {rb_a2d_ap.reg, static_cast<uint32_t>(rb_a2d_ap.value)},
            {gfx_bl_inv.reg, static_cast<uint32_t>(gfx_bl_inv.value)},
            {vpc_attr_sz.reg, static_cast<uint32_t>(vpc_attr_sz.value)},
            {vpc_attr_base.reg, static_cast<uint32_t>(vpc_attr_base.value)},
            {pc_attr_sz.reg, static_cast<uint32_t>(pc_attr_sz.value)},
            {vpc_pos_sz.reg, static_cast<uint32_t>(vpc_pos_sz.value)},
            {vpc_pos_base.reg, static_cast<uint32_t>(vpc_pos_base.value)},
            {pc_pos_sz.reg, static_cast<uint32_t>(pc_pos_sz.value)},
            {vpc_bv_pos_base.reg, static_cast<uint32_t>(vpc_bv_pos_base.value)},
            {vpc_bv_pos_sz.reg, static_cast<uint32_t>(vpc_bv_pos_sz.value)},
            {pc_bv_pos_sz.reg, static_cast<uint32_t>(pc_bv_pos_sz.value)},
        };
        return emit_context_reg_bunch(init_3d, sizeof(init_3d) / sizeof(init_3d[0]));
    }

    NmEmitStatus emit_raw_words(const uint32_t *words, uint32_t count) {
        if (count == 0u) return NM_EMIT_OK;
        if (!words) return NM_EMIT_ERR_INVALID_ARGUMENT;
        NmEmitStatus st = claim_words(count);
        if (st != NM_EMIT_OK) return st;
        batch_.words.insert(batch_.words.end(), words, words + count);
        dirty_ccu_ = true;
        dirty_ccu_depth_ = true;
        dirty_uche_ = true;
        return NM_EMIT_OK;
    }

    NmEmitStatus append_ib2_words(const uint32_t *words, uint32_t count,
                                  uint32_t *out_ib2_word_offset) {
        if (!words || count == 0u || !out_ib2_word_offset) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (batch_.ib2_words.size() > UINT32_MAX - count) {
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        // Align each IB2 stream to 16 dwords (64 bytes) for clean CP prefetch.
        while ((batch_.ib2_words.size() & 0xFu) != 0u) {
            batch_.ib2_words.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(CP_NOP), 0u));
        }
        *out_ib2_word_offset = static_cast<uint32_t>(batch_.ib2_words.size());
        batch_.ib2_words.insert(batch_.ib2_words.end(), words, words + count);
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_ib2_call(uint32_t ib2_word_offset, uint32_t ib2_word_count) {
        if (!segment_open_ || batch_.segments.empty() || ib2_word_count == 0u ||
            ib2_word_count > 0xFFFFFu ||
            static_cast<uint64_t>(ib2_word_offset) + ib2_word_count > batch_.ib2_words.size()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t seg_idx = static_cast<uint32_t>(batch_.segments.size() - 1u);
        const uint32_t ib1_payload_off = batch_.segments.back().word_count + 1u;
        const uint32_t payload[3] = {0u, 0u, ib2_word_count};
        NmEmitStatus st = emit_pkt7(CP_INDIRECT_BUFFER, payload, 3u);
        if (st != NM_EMIT_OK) return st;
        NmPm4Ib2Patch patch{};
        patch.segment_index = seg_idx;
        patch.ib1_word_offset = ib1_payload_off;
        patch.ib2_word_offset = ib2_word_offset;
        patch.ib2_word_count = ib2_word_count;
        batch_.ib2_patches.push_back(patch);
        dirty_ccu_ = true;
        dirty_ccu_depth_ = true;
        dirty_uche_ = true;
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_draw_state_group(uint32_t group_id, uint64_t va, uint32_t dwords,
                                       bool binning = true, bool gmem = true,
                                       bool sysmem = true) {
        if (group_id >= 32u || va == 0ULL || (va & 0xFULL) != 0ULL ||
            dwords == 0u || dwords > 0xFFFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t w0 = static_cast<uint32_t>(CP_SET_DRAW_STATE__0(
            0,
            .count = dwords,
            .dirty = true,
            .binning = binning,
            .gmem = gmem,
            .sysmem = sysmem,
            .group_id = group_id,
        ).value);
        const uint32_t pkt[3] = {
            w0,
            static_cast<uint32_t>(va & 0xFFFFFFFFu),
            static_cast<uint32_t>((va >> 32u) & 0xFFFFFFFFu),
        };
        return emit_pkt7(CP_SET_DRAW_STATE, pkt, 3u);
    }

    NmEmitStatus emit_disable_all_draw_states() {
        const uint32_t sds_disable[3] = {
            CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS,
            0u,
            0u,
        };
        return emit_pkt7(CP_SET_DRAW_STATE, sds_disable, 3u);
    }

    NmEmitStatus emit_compute_bindless(uint32_t slot, uint64_t va) {
        if (slot >= 8u || va == 0ULL || (va & 0x3FULL) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const auto bl_desc = __SP_CS_BINDLESS_BASE_DESCRIPTOR<A8XX>(
            slot, {
                      .desc_size = BINDLESS_DESCRIPTOR_64B,
                      .qword = va,
                  });
        NmEmitStatus st = emit_reg64(bl_desc, 0ULL);
        if (st != NM_EMIT_OK) return st;
        // On A8XX, SP_UPDATE_CNTL no longer has cs_bindless; invalidate via SP_CS_BINDLESS_INVALIDATE (0xa9c0).
        return emit_reg32(A6XX_SP_CS_BINDLESS_INVALIDATE(.dword = 1u));
    }

    NmEmitStatus emit_compute_pipeline_state(const PersistentComputeState &state) {
        if (state.shared_size_blocks > 31u || state.ntex > 255u || state.nsamp > 31u ||
            state.nuav > 127u || state.constlen_vec4s > 512u || state.full_regs > 63u ||
            state.half_regs > 63u || state.branchstack > 64u) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
        }
        uint32_t eff_stack_offset = state.pvtmem_stack_offset;
        if (state.pvtmem_size_per_item != 0u || state.pvtmem_total_size != 0u ||
            state.pvtmem_va != 0ULL) {
            if (state.pvtmem_va == 0ULL || (state.pvtmem_va & 0x1FULL) != 0ULL ||
                state.pvtmem_size_per_item == 0u || state.pvtmem_total_size == 0u ||
                (state.pvtmem_size_per_item & 0x1FFu) != 0u ||
                (state.pvtmem_total_size & 0xFFFu) != 0u ||
                (state.pvtmem_size_per_item >> 9u) > 0xFFu ||
                (state.pvtmem_total_size >> 12u) > 0x3FFFFu) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const uint32_t min_per_sp =
                min_pvtmem_per_sp_bytes(state.pvtmem_size_per_item, state.pvtmem_per_wave);
            if (min_per_sp == 0u || state.pvtmem_total_size < min_per_sp) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_BOUNDS_OVERFLOW);
            }
            if (eff_stack_offset == 0u) {
                eff_stack_offset = state.pvtmem_total_size;
            }
            if ((eff_stack_offset & 0x7FFu) != 0u || (eff_stack_offset >> 11u) > 0x7FFFFu) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
        }

        auto is_valid_wie_gpr = [](uint32_t reg) {
            return reg == 0xFCu || (reg >= 0xC0u && reg < 0xE0u);
        };
        if (!is_valid_wie_gpr(state.wgid_constid) ||
            !is_valid_wie_gpr(state.wgsize_constid) ||
            !is_valid_wie_gpr(state.wgoffset_constid)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }

        constexpr enum a6xx_threadsize kCsThrsz = THREAD128;
        enum a6xx_const_ram_mode ram_mode = CONSTLEN_128;
        if (state.constlen_vec4s > 256u) {
            ram_mode = CONSTLEN_512;
        } else if (state.constlen_vec4s > 192u) {
            ram_mode = CONSTLEN_256;
        } else if (state.constlen_vec4s > 128u) {
            ram_mode = CONSTLEN_192;
        }

        const auto sp_update = SP_UPDATE_CNTL(A8XX, .cs_state = true);
        const auto sp_mode = A6XX_SP_MODE_CNTL(
            .constant_demotion_enable = true,
            .isammode = ISAMMODE_GL,
            .shared_consts_enable = false,
        );
        const auto cs_const_cfg = SP_CS_CONST_CONFIG(
            A8XX,
            .constlen = state.constlen_vec4s,
            .enabled = true,
            .read_imm_shared_consts = true,
        );
        const auto cs_config = A6XX_SP_CS_CONFIG(
            .bindless_tex = state.bindless_tex,
            .bindless_samp = state.bindless_samp,
            .bindless_uav = state.bindless_uav,
            .bindless_ubo = state.bindless_ubo,
            .enabled = true,
            .ntex = state.ntex,
            .nsamp = state.nsamp,
            .nuav = state.nuav,
        );
        const auto cs_cntl_0 = A6XX_SP_CS_CNTL_0(
            .threadmode = MULTI,
            .halfregfootprint = state.half_regs,
            .fullregfootprint = state.full_regs,
            .branchstack = state.branchstack,
            .threadsize = kCsThrsz,
            .computerrmodeen = state.round_robin_mode,
            .earlypreamble = state.early_preamble,
            .mergedregs = true,
        );
        const auto cs_instr_size = A6XX_SP_CS_INSTR_SIZE(
            .sp_cs_instr_size = state.instrlen > 0u ? state.instrlen : 1u,
        );
        const auto cs_pc_offset = A6XX_SP_CS_PROGRAM_COUNTER_OFFSET(
            .sp_cs_program_counter_offset = 0u,
        );
        const auto cs_base = pack_A6XX_SP_CS_BASE({.qword = state.shader_va});
        const auto cs_pvt_param = A6XX_SP_CS_PVT_MEM_PARAM(
            .memsizeperitem = state.pvtmem_size_per_item,
            .hwstacksizeperthread = state.pvtmem_hw_stack_size,
        );
        const auto cs_pvt_base = pack_A6XX_SP_CS_PVT_MEM_BASE({.qword = state.pvtmem_va});
        const auto cs_pvt_size = A6XX_SP_CS_PVT_MEM_SIZE(
            .totalpvtmemsize = state.pvtmem_total_size,
            .perwavememlayout = state.pvtmem_per_wave,
        );
        const auto cs_pvt_stack = A6XX_SP_CS_PVT_MEM_STACK_OFFSET(.offset = eff_stack_offset);
        const auto cs_vgs = SP_CS_VGS_CNTL(A8XX, .dword = 0u);
        const auto cs_cntl_1 = A6XX_SP_CS_CNTL_1(
            .shared_size = state.shared_size_blocks,
            .constantrammode = ram_mode,
        );
        const auto cs_wge = SP_CS_WGE_CNTL(
            A8XX,
            .linearlocalidregid = state.linear_local_id_regid,
            .threadsize = kCsThrsz,
            .workgrouprastorderzfirsten = state.wg_rast_z_first,
            .wgtilewidth = state.wg_tile_width > 0u ? state.wg_tile_width : 4u,
            .wgtileheight = state.wg_tile_height > 0u ? state.wg_tile_height : 4u,
        );
        const auto ps_wave = SP_PS_WAVE_CNTL(A8XX, .varyings = false);
        const auto cs_wie_0 = A6XX_SP_CS_WIE_CNTL_0(
            .wgidconstid = state.wgid_constid,
            .wgsizeconstid = state.wgsize_constid,
            .wgoffsetconstid = state.wgoffset_constid,
            .localidregid = state.local_id_regid,
        );
        const auto cs_wie_1 = SP_CS_WIE_CNTL_1(
            A8XX,
            .linearlocalidregid = state.linear_local_id_regid,
            .threadsize = kCsThrsz,
            .workitemrastorder = state.workitem_rast_tiled
                ? WORKITEMRASTORDER_TILED
                : WORKITEMRASTORDER_LINEAR,
        );
        const auto cs_hyst = SP_CS_HYSTERESIS(A8XX, .dword = 0u);

        const std::pair<uint32_t, uint32_t> bunch[21] = {
            {sp_update.reg, static_cast<uint32_t>(sp_update.value)},
            {sp_mode.reg, static_cast<uint32_t>(sp_mode.value)},
            {cs_const_cfg.reg, static_cast<uint32_t>(cs_const_cfg.value)},
            {cs_config.reg, static_cast<uint32_t>(cs_config.value)},
            {cs_cntl_0.reg, static_cast<uint32_t>(cs_cntl_0.value)},
            {cs_instr_size.reg, static_cast<uint32_t>(cs_instr_size.value)},
            {cs_pc_offset.reg, static_cast<uint32_t>(cs_pc_offset.value)},
            {cs_base.reg, static_cast<uint32_t>(cs_base.value & 0xFFFFFFFFu)},
            {cs_base.reg + 1u, static_cast<uint32_t>((cs_base.value >> 32u) & 0xFFFFFFFFu)},
            {cs_pvt_param.reg, static_cast<uint32_t>(cs_pvt_param.value)},
            {cs_pvt_base.reg, static_cast<uint32_t>(cs_pvt_base.value & 0xFFFFFFFFu)},
            {cs_pvt_base.reg + 1u, static_cast<uint32_t>((cs_pvt_base.value >> 32u) & 0xFFFFFFFFu)},
            {cs_pvt_size.reg, static_cast<uint32_t>(cs_pvt_size.value)},
            {cs_pvt_stack.reg, static_cast<uint32_t>(cs_pvt_stack.value)},
            {cs_vgs.reg, static_cast<uint32_t>(cs_vgs.value)},
            {cs_cntl_1.reg, static_cast<uint32_t>(cs_cntl_1.value)},
            {cs_wge.reg, static_cast<uint32_t>(cs_wge.value)},
            {ps_wave.reg, static_cast<uint32_t>(ps_wave.value)},
            {cs_wie_0.reg, static_cast<uint32_t>(cs_wie_0.value)},
            {cs_wie_1.reg, static_cast<uint32_t>(cs_wie_1.value)},
            {cs_hyst.reg, static_cast<uint32_t>(cs_hyst.value)},
        };
        return emit_context_reg_bunch(bunch, 21u);
    }

    NmEmitStatus finish(SegmentedBatch &out) {
        if (active_pass_id_ != 0u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (segment_open_) {
            NmEmitStatus st = close_current_segment(limits_.emit_ib1_preamble, true);
            if (st != NM_EMIT_OK) return st;
        }
        out = std::move(batch_);
        return NM_EMIT_OK;
    }

private:
    NmEmitStatus claim_words(uint32_t count) {
        if (!segment_open_ || batch_.segments.empty()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        auto &seg = batch_.segments.back();
        if (static_cast<uint64_t>(seg.word_count) + count > limits_.max_dwords_per_ib) {
            return active_pass_id_ != 0u ? NM_EMIT_ERR_UNSPLITTABLE_PASS
                                         : NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        seg.word_count += count;
        return NM_EMIT_OK;
    }

    NmEmitStatus open_segment(bool is_continuation) {
        if (batch_.segments.size() >= limits_.max_segments) {
            return NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED;
        }
        NmIbSegmentDesc seg{};
        seg.ib_index = static_cast<uint32_t>(batch_.segments.size());
        seg.word_offset = static_cast<uint32_t>(batch_.words.size());
        seg.word_count = 0u;
        seg.bo_ref_start = static_cast<uint32_t>(batch_.bo_refs.size());
        seg.bo_ref_count = 0u;
        seg.reloc_start = static_cast<uint32_t>(batch_.relocs.size());
        seg.reloc_count = 0u;
        seg.flags = is_continuation
            ? (NM_IB_SEG_HAS_PRE_BARRIER | NM_IB_SEG_REQUIRES_STATE_RESTORE)
            : 0u;
        batch_.segments.push_back(seg);
        bo_index_.reset();
        segment_open_ = true;
        static_3d_init_done_ = false;
        dirty_ccu_ = false;
        dirty_ccu_depth_ = false;
        dirty_blit_ = false;
        dirty_uche_ = false;
        dirty_cp_mem_ = false;
        has_prior_work_ = false;
        sysmem_fast_chain_ = false;
        sysmem_fast_gras_sc_ = 0u;
        sysmem_mrt_dirty_mask_ = 0xFFu;

        if (!limits_.emit_ib1_preamble) {
            return NM_EMIT_OK;
        }

        const uint32_t set_mode0 = 0u;
        NmEmitStatus st = emit_pkt7(CP_SET_MODE, &set_mode0, 1u);
        if (st != NM_EMIT_OK) return st;

        const uint32_t tc0 =
            CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
            CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
        st = emit_pkt7(CP_THREAD_CONTROL, &tc0, 1u);
        if (st != NM_EMIT_OK) return st;

        st = emit_event(CCU_INVALIDATE_COLOR);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CCU_INVALIDATE_DEPTH);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(LRZ_CACHE_INVALIDATE);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;
        st = emit_wfi();
        if (st != NM_EMIT_OK) return st;

        const auto sp_upd_all = SP_UPDATE_CNTL(
            A8XX,
            .vs_state = true,
            .hs_state = true,
            .ds_state = true,
            .gs_state = true,
            .fs_state = true,
            .cs_state = true,
        );
        st = emit_reg32(sp_upd_all);
        if (st != NM_EMIT_OK) return st;
        st = emit_reg32(A6XX_SP_CS_BINDLESS_INVALIDATE(.dword = 1u));
        if (st != NM_EMIT_OK) return st;
        st = emit_wfi();
        if (st != NM_EMIT_OK) return st;

        const auto sp_mode = A6XX_SP_MODE_CNTL(
            .constant_demotion_enable = true,
            .isammode = ISAMMODE_GL,
            .shared_consts_enable = false,
        );
        const auto tpl_mode = TPL1_MODE_CNTL(
            A8XX,
            .isammode = ISAMMODE_GL,
            .texcoordroundmode = COORD_TRUNCATE,
            .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
            .destdatatypeoverride = true,
            .clamp_disable = true,
        );
        const auto rb_ccu = RB_CCU_CACHE_CNTL(
            A8XX,
            .depth_cache_size = CCU_CACHE_SIZE_FULL,
            .depth_offset = kSysmemCcuDepthOffset,
            .color_cache_size = CCU_CACHE_SIZE_FULL,
            .color_offset = kSysmemCcuColorOffset,
        );
        static_assert(
            RB_CCU_CACHE_CNTL(A8XX, .depth_cache_size = CCU_CACHE_SIZE_FULL,
                              .depth_offset = kSysmemCcuDepthOffset,
                              .color_cache_size = CCU_CACHE_SIZE_FULL,
                              .color_offset = kSysmemCcuColorOffset)
                .value == kSysmemRbCcuCacheCntl,
            "A830 sysmem RB_CCU_CACHE_CNTL must match 0x087009F0");
        const auto rb_res5 = RB_RESOLVE_CNTL_5(A8XX, .dword = 1u);
        const auto sp_ab01 = SP_UNKNOWN_AB01(A8XX, .dword = 0u);
        const auto sp_ab23 = SP_UNKNOWN_AB23(A8XX, .dword = 0u);
        const auto sp_hlsq_mode = SP_HLSQ_MODE_CNTL(A8XX, .shared_consts_enable = false);

        const std::pair<uint32_t, uint32_t> init_regs[11] = {
            {sp_ab01.reg, static_cast<uint32_t>(sp_ab01.value)},
            {sp_hlsq_mode.reg, static_cast<uint32_t>(sp_hlsq_mode.value)},
            {sp_ab23.reg, static_cast<uint32_t>(sp_ab23.value)},
            {REG_A6XX_SP_UNKNOWN_A9A8, 0u},
            {sp_mode.reg, static_cast<uint32_t>(sp_mode.value)},
            {REG_A6XX_TPL1_PS_ROTATION_CNTL, 0u},
            {REG_A6XX_TPL1_PS_SWIZZLE_CNTL, 0u},
            {tpl_mode.reg, static_cast<uint32_t>(tpl_mode.value)},
            {REG_A6XX_RB_MODE_CNTL, 0x10u},
            {rb_res5.reg, static_cast<uint32_t>(rb_res5.value)},
            {rb_ccu.reg, static_cast<uint32_t>(rb_ccu.value)},
        };
        st = emit_context_reg_bunch(init_regs, 11u);
        if (st != NM_EMIT_OK) return st;

        st = emit_disable_all_draw_states();
        if (st != NM_EMIT_OK) return st;
        st = emit_wfi();
        if (st != NM_EMIT_OK) return st;

        if (is_continuation && compute_state_.valid) {
            if (compute_state_.shader_token.id != 0ULL) {
                st = add_bo_ref(compute_state_.shader_token);
                if (st != NM_EMIT_OK) return st;
            }
            st = emit_compute_pipeline_state(compute_state_);
            if (st != NM_EMIT_OK) return st;
            for (uint32_t slot = 0u; slot < 8u; ++slot) {
                if (compute_state_.bindless_va[slot] != 0ULL) {
                    if (compute_state_.bindless_tokens[slot].id != 0ULL) {
                        st = add_bo_ref(compute_state_.bindless_tokens[slot]);
                        if (st != NM_EMIT_OK) return st;
                    }
                    st = emit_compute_bindless(slot, compute_state_.bindless_va[slot]);
                    if (st != NM_EMIT_OK) return st;
                }
            }
        }
        return NM_EMIT_OK;
    }

    NmEmitStatus close_current_segment(bool emit_post_barrier, bool is_final) {
        if (!segment_open_) return NM_EMIT_OK;
        if (emit_post_barrier &&
            (dirty_ccu_ || dirty_ccu_depth_ || dirty_blit_ || dirty_uche_ || dirty_cp_mem_ || !is_final)) {
            NmEmitStatus st = emit_barrier(
                dirty_uche_ || !is_final,
                !is_final,
                dirty_ccu_ || dirty_ccu_depth_ || dirty_blit_ || !is_final,
                dirty_ccu_depth_ || !is_final);
            if (st != NM_EMIT_OK) return st;
            batch_.segments.back().flags |= NM_IB_SEG_HAS_POST_BARRIER;
        }
        segment_open_ = false;
        return NM_EMIT_OK;
    }

    IbLimits limits_;
    SegmentedBatch batch_;
    TokenIndex bo_index_;
    PersistentComputeState compute_state_;
    uint32_t active_pass_id_ = 0u;
    bool pass_unsplittable_ = false;
    bool segment_open_ = false;
    bool static_3d_init_done_ = false;
    bool dirty_ccu_ = false;
    bool dirty_ccu_depth_ = false;
    bool dirty_blit_ = false;
    bool dirty_uche_ = false;
    bool dirty_cp_mem_ = false;
    bool has_prior_work_ = false;
    bool pass_has_depth_ = false;
    bool pass_has_uav_write_ = false;
    bool sysmem_fast_chain_ = false;
    uint32_t sysmem_fast_gras_sc_ = 0u;
    uint8_t sysmem_mrt_dirty_mask_ = 0xFFu;
};

} // namespace nm::pm4::a830
