// SPDX-License-Identifier: BSD-2-Clause-Patent
// Independent Adreno 830 (Gen8 / 0x44050001) Compute + 2D Blit PM4 Emitter (Phase 2).
// Cross-checked against Mesa 6faf5977d56f (tu_cmd_buffer.cc, tu_shader.cc, tu_clear_blit.cc,
// freedreno_gpu_event.h, freedreno_devices.py) and Sm8750Gpu (A830HwInit.h, A830Regs.h,
// A830SelfTest.cpp). Strictly CP_PROTECT-clean and zero shared mutable state with A740/A750.

#include "pm4_a740/emitter_a830.hpp"
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/ubwc_a740.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

namespace nm::pm4::a830 {
namespace {

// Exact 48-entry CP_PROTECT_GLOBAL table from Sm8750Gpu A830HwInit.h (KGSL gen8_0_0_protected_regs).
// value = start | ((end - start) << 18) | (noaccess << 31).
constexpr CpProtectRange kA830ProtectTable[] = {
    { 0u, 0x00000u, 0x003a3u, false},
    { 1u, 0x003b4u, 0x0043fu, false},
    { 2u, 0x00440u, 0x0045fu, true },
    { 3u, 0x00580u, 0x005dfu, false},
    { 4u, 0x005e0u, 0x006ffu, true },
    { 5u, 0x0074au, 0x0074fu, false},
    { 6u, 0x00759u, 0x0077fu, false},
    { 7u, 0x00789u, 0x00789u, false},
    { 8u, 0x0078cu, 0x0079fu, false},
    { 9u, 0x00800u, 0x00829u, true },
    {10u, 0x00837u, 0x008e6u, true },
    {11u, 0x008e7u, 0x009b0u, false},
    {12u, 0x008ecu, 0x009afu, true },
    {13u, 0x009b1u, 0x00c01u, true },
    {14u, 0x00ce0u, 0x00ce1u, false},
    {15u, 0x00df0u, 0x00df0u, false},
    {16u, 0x00df1u, 0x00df1u, true },
    {17u, 0x00e01u, 0x00e01u, true },
    {18u, 0x00e03u, 0x02e02u, true },
    {19u, 0x03c00u, 0x03cc5u, true },
    {20u, 0x03cc6u, 0x05cc5u, false},
    {21u, 0x08600u, 0x087ffu, true },
    {22u, 0x08e00u, 0x08effu, true },
    {23u, 0x08f00u, 0x08f00u, false},
    {24u, 0x08f01u, 0x090bfu, true },
    {25u, 0x09600u, 0x097ffu, true },
    {26u, 0x0981au, 0x09affu, false},
    {27u, 0x09e00u, 0x09fffu, true },
    {28u, 0x0a600u, 0x0a7ffu, true },
    {29u, 0x0ae00u, 0x0ae00u, true },
    {30u, 0x0ae02u, 0x0ae06u, true },
    {31u, 0x0ae08u, 0x0ae0eu, true },
    {32u, 0x0ae10u, 0x0b17fu, true },
    {33u, 0x0b600u, 0x0d5ffu, true },
    {34u, 0x0dc00u, 0x0fbffu, true },
    {35u, 0x0fc00u, 0x11bffu, false},
    {36u, 0x18400u, 0x1843fu, true },
    {37u, 0x18440u, 0x1857fu, false},
    {38u, 0x18580u, 0x1a57fu, true },
    {39u, 0x1b400u, 0x1d3ffu, true },
    {40u, 0x1f400u, 0x1f877u, true },
    {41u, 0x1f878u, 0x1ffffu, false},
    {42u, 0x1f930u, 0x1fc59u, true },
    {43u, 0x20000u, 0x21fffu, true },
    {44u, 0x27800u, 0x2787fu, true },
    {45u, 0x27880u, 0x27c01u, false},
    {46u, 0x27882u, 0x27883u, true },
    {63u, 0x27c02u, 0x3ffffu, true }, // LAST_SPAN_INF_RANGE
};

static_assert(sizeof(kA830ProtectTable) / sizeof(kA830ProtectTable[0]) == 48u,
              "A830 CP_PROTECT_GLOBAL count");

constexpr uint32_t kA830PreambleDwords = 64u;
constexpr uint32_t kA830PostBarrierReserveDwords = 24u;

inline uint32_t pack_a830_set_marker(enum a6xx_marker mode) {
    return A8XX_CP_SET_MARKER_0_MODE(mode);
}

enum a6xx_format map_a830_pixel_format(uint16_t fmt, enum a3xx_color_swap &swap_out,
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

uint32_t a830_pixel_format_bpp(uint16_t fmt) {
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

uint16_t a830_bc_raw_copy_alias(uint16_t fmt, uint32_t &bw_out, uint32_t &bh_out) {
    bw_out = 1u;
    bh_out = 1u;
    switch (fmt) {
        case NM_FMT_BC1_RGBA:
        case NM_FMT_BC1_RGBA_SRGB:
        case NM_FMT_BC4_R_UNORM:
        case NM_FMT_BC4_R_SNORM:
        case NM_FMT_EAC_R11_UNORM:
        case NM_FMT_EAC_R11_SNORM:
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
        case NM_FMT_ETC2_RGB8A1:
        case NM_FMT_ETC2_RGB8A1_SRGB:
            bw_out = 4u; bh_out = 4u;
            return NM_FMT_RG32_UINT;
        case NM_FMT_BC2_RGBA:
        case NM_FMT_BC2_RGBA_SRGB:
        case NM_FMT_BC3_RGBA:
        case NM_FMT_BC3_RGBA_SRGB:
        case NM_FMT_BC5_RG_UNORM:
        case NM_FMT_BC5_RG_SNORM:
        case NM_FMT_BC6H_RGB_FLOAT:
        case NM_FMT_BC6H_RGB_UFLOAT:
        case NM_FMT_BC7_RGBA_UNORM:
        case NM_FMT_BC7_RGBA_UNORM_SRGB:
        case NM_FMT_EAC_RG11_UNORM:
        case NM_FMT_EAC_RG11_SNORM:
        case NM_FMT_EAC_RGBA8:
        case NM_FMT_EAC_RGBA8_SRGB:
        case NM_FMT_ASTC_4X4_SRGB:
        case NM_FMT_ASTC_4X4_LDR:
        case NM_FMT_ASTC_4X4_HDR:
            bw_out = 4u; bh_out = 4u;
            return NM_FMT_RGBA32_UINT;
        default:
            return NM_FMT_NONE;
    }
}

enum adreno_2d_output_ifmt_type map_a830_a2d_output_ifmt(uint16_t fmt) {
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

bool map_a830_a2d_half_precision(uint16_t fmt) {
    return fmt == NM_FMT_R16_FLOAT || fmt == NM_FMT_RG16_FLOAT ||
           fmt == NM_FMT_RGBA16_FLOAT || fmt == NM_FMT_RG11B10_FLOAT;
}

enum a6xx_format map_a830_a2d_raw_copy_fmt(enum a6xx_format hw_fmt) {
    switch (hw_fmt) {
        case FMT6_8_SNORM:       return FMT6_8_UNORM;
        case FMT6_8_8_SNORM:     return FMT6_8_8_UNORM;
        case FMT6_8_8_8_8_SNORM: return FMT6_8_8_8_8_UNORM;
        default:                 return hw_fmt;
    }
}

enum a6xx_format map_a830_a2d_src_fmt(uint16_t nm_fmt, enum a6xx_tile_mode tile,
                                      enum a6xx_format hw_fmt, enum a3xx_color_swap &swap) {
    if (nm_fmt == NM_FMT_A1BGR5_UNORM && tile == TILE6_LINEAR && hw_fmt == FMT6_5_5_5_1_UNORM) {
        swap = WXYZ;
        return FMT6_1_5_5_5_UNORM;
    }
    return (hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_10_10_10_2_UNORM : hw_fmt;
}

enum a6xx_format map_a830_a2d_sp_fmt(enum a6xx_format hw_fmt) {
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

    NmEmitStatus ensure_budget(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                               uint32_t new_relocs, uint32_t seg_kind_flag) {
        const uint32_t pre_ovh = limits_.emit_ib1_preamble ? kA830PreambleDwords : 0u;
        const uint32_t post_ovh = limits_.emit_ib1_preamble ? kA830PostBarrierReserveDwords : 0u;

        if (!segment_open_) {
            if (static_cast<uint64_t>(pre_ovh) + worst_case_dwords + post_ovh >
                    limits_.max_dwords_per_ib ||
                new_bo_refs > limits_.max_bo_refs_per_ib ||
                new_relocs > limits_.max_relocs_per_ib) {
                return NM_EMIT_ERR_OUT_OF_CAPACITY;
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
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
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
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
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
                break;
            case CP_BLIT:
                dirty_ccu_ = true;
                dirty_blit_ = true;
                break;
            case CP_MEM_WRITE:
            case CP_MEM_TO_MEM:
                dirty_cp_mem_ = true;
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
            if (pairs[i].first == 0u || pairs[i].first > 0xFFFFu ||
                is_reg_write_protected(pairs[i].first)) {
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

    NmEmitStatus emit_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu) {
        NmEmitStatus st = NM_EMIT_OK;
        if (clean_ccu) {
            st = emit_event(CCU_CLEAN_COLOR);
            if (st != NM_EMIT_OK) return st;
            st = emit_event(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            if (invalidate_reads) {
                st = emit_event(CCU_INVALIDATE_COLOR);
                if (st != NM_EMIT_OK) return st;
            }
            dirty_ccu_ = false;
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
            state.half_regs > 63u || state.branchstack > 63u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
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
            // QCTDD10982019 (a8xx_gen1 / Adreno 830): per-wave private memory requires 2x per_sp_size.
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

        // Validate SP_CS_WIE_CNTL_0 shared GPR targets (r48..r55 = 0xC0..0xDF or disabled 0xFC).
        auto is_valid_wie_gpr = [](uint32_t reg) {
            return reg == 0xFCu || (reg >= 0xC0u && reg < 0xE0u);
        };
        if (!is_valid_wie_gpr(state.wgid_constid) ||
            !is_valid_wie_gpr(state.wgsize_constid) ||
            !is_valid_wie_gpr(state.wgoffset_constid)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }

        // Mesa 6faf5977 tu_shader.cc:2311, 2494-2540:
        // On Adreno 830 (supports_double_threadsize = false), SP_CS_CNTL_0 / SP_CS_WGE_CNTL /
        // SP_CS_WIE_CNTL_1 MUST program THREAD128 while SP_PS_WAVE_CNTL (0xa9c6) is set to 0.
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
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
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
        dirty_ccu_ = false;
        dirty_blit_ = false;
        dirty_uche_ = false;
        dirty_cp_mem_ = false;

        if (!limits_.emit_ib1_preamble) {
            return NM_EMIT_OK;
        }

        // Gen8 CP_PROTECT-clean IB1 static preamble (Mesa 6faf5977 tu_init_hw<A8XX> +
        // tu6_init_static_regs<A8XX> + A830SelfTest.cpp).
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

        // Disable all CP_SET_DRAW_STATE groups cleanly.
        const uint32_t sds_disable[3] = {
            CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS,
            0u,
            0u,
        };
        st = emit_pkt7(CP_SET_DRAW_STATE, sds_disable, 3u);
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
        if (emit_post_barrier && (dirty_ccu_ || dirty_blit_ || dirty_uche_ || dirty_cp_mem_ || !is_final)) {
            NmEmitStatus st = emit_barrier(
                dirty_uche_ || !is_final,
                !is_final,
                dirty_ccu_ || dirty_blit_ || !is_final);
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
    bool segment_open_ = false;
    bool dirty_ccu_ = false;
    bool dirty_blit_ = false;
    bool dirty_uche_ = false;
    bool dirty_cp_mem_ = false;
};

void append_rd_section(std::vector<uint8_t> &out, uint32_t type, const void *data, uint32_t size) {
    const uint32_t hdr[2] = {type, size};
    const size_t off = out.size();
    out.resize(off + sizeof(hdr) + size);
    std::memcpy(out.data() + off, hdr, sizeof(hdr));
    if (size > 0u && data) {
        std::memcpy(out.data() + off + sizeof(hdr), data, size);
    }
}

template <typename T>
bool alloc_copy_vec(const std::vector<T> &vec, T **dst_ptr, uint32_t *dst_cnt) {
    *dst_ptr = nullptr;
    *dst_cnt = static_cast<uint32_t>(vec.size());
    if (vec.empty()) return true;
    const size_t bytes = vec.size() * sizeof(T);
    void *mem = std::malloc(bytes);
    if (!mem) return false;
    std::memcpy(mem, vec.data(), bytes);
    *dst_ptr = static_cast<T *>(mem);
    return true;
}

NmEmitStatus copy_batch_to_c_result(const SegmentedBatch &batch, NmPm4SegmentedResult *out) {
    std::memset(out, 0, sizeof(*out));
    if (!alloc_copy_vec(batch.words, &out->words, &out->word_count) ||
        !alloc_copy_vec(batch.segments, &out->segments, &out->segment_count) ||
        !alloc_copy_vec(batch.bo_refs, &out->bo_refs, &out->bo_ref_count) ||
        !alloc_copy_vec(batch.relocs, &out->relocs, &out->reloc_count) ||
        !alloc_copy_vec(batch.fences, &out->fences, &out->fence_count) ||
        !alloc_copy_vec(batch.ib2_words, &out->ib2_words, &out->ib2_word_count) ||
        !alloc_copy_vec(batch.ib2_patches, &out->ib2_patches, &out->ib2_patch_count)) {
        nm_pm4_a740_result_free(out);
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    }
    return NM_EMIT_OK;
}

} // namespace

const CpProtectRange *cp_protect_ranges(size_t *out_count) {
    if (out_count) {
        *out_count = sizeof(kA830ProtectTable) / sizeof(kA830ProtectTable[0]);
    }
    return kA830ProtectTable;
}

bool is_reg_write_protected(uint32_t reg) {
    for (const auto &r : kA830ProtectTable) {
        if (reg >= r.start && reg <= r.end) {
            return true;
        }
    }
    return false;
}

bool is_reg_read_protected(uint32_t reg) {
    for (const auto &r : kA830ProtectTable) {
        if (reg >= r.start && reg <= r.end && r.no_access) {
            return true;
        }
    }
    return false;
}

uint32_t min_pvtmem_per_sp_bytes(uint32_t per_fiber_bytes, bool per_wave) {
    if (per_fiber_bytes == 0u) return 0u;
    const uint64_t base =
        ((static_cast<uint64_t>(per_fiber_bytes) * static_cast<uint64_t>(kFibersPerSp)) + 4095ULL) &
        ~4095ULL;
    const uint64_t eff = per_wave ? (base * 2ULL) : base;
    if (eff > UINT32_MAX) return 0u;
    return static_cast<uint32_t>(eff);
}

NmEmitStatus emit_command_batch(const uint8_t *batch_bytes, size_t batch_len,
                                uint64_t expected_as_generation, const IbLimits &limits,
                                int verify_checksum, SegmentedBatch &out) {
    emit_fail_reset();
    NmEmitStatus st = nm_command_batch_validate_opts(
        batch_bytes, batch_len, expected_as_generation, verify_checksum);
    if (st != NM_EMIT_OK) {
        return NM_EMIT_FAIL(st);
    }

    NmCommandBatchHeader hdr{};
    std::memcpy(&hdr, batch_bytes, sizeof(hdr));
    const auto *commands = reinterpret_cast<const NmCommandRecord *>(batch_bytes + hdr.commands_offset);
    const auto *resources = reinterpret_cast<const NmResourceDescriptor *>(batch_bytes + hdr.resources_offset);
    const auto *relocs = reinterpret_cast<const NmRelocEntry *>(batch_bytes + hdr.relocs_offset);
    const auto *fences = reinterpret_cast<const NmFenceDependency *>(batch_bytes + hdr.fences_offset);

    Gen8IbWriter writer(limits);
    for (uint32_t fi = 0u; fi < hdr.fence_count; ++fi) {
        writer.add_fence(fences[fi]);
    }

    std::vector<uint32_t> cmd_reloc_start(hdr.command_count, 0u);
    std::vector<uint32_t> cmd_reloc_count(hdr.command_count, 0u);
    for (uint32_t ri = 0u; ri < hdr.reloc_count; ++ri) {
        const uint32_t ci = relocs[ri].command_index;
        if (ci < hdr.command_count) {
            if (cmd_reloc_count[ci] == 0u) cmd_reloc_start[ci] = ri;
            cmd_reloc_count[ci] += 1u;
        }
    }

    auto find_token_for_va = [&](uint32_t ci, uint64_t va) -> NmResourceToken {
        const auto &c = commands[ci];
        for (uint32_t r = 0u; r < c.resource_count; ++r) {
            const auto &res = resources[c.resource_start + r];
            if (res.gpu_addr.va != 0ULL &&
                va >= res.gpu_addr.va &&
                (res.gpu_addr.size_bytes == 0ULL || va < res.gpu_addr.va + res.gpu_addr.size_bytes)) {
                return res.token;
            }
        }
        return NmResourceToken{};
    };

    auto attach_refs_for = [&](uint32_t ci) -> NmEmitStatus {
        const auto &c = commands[ci];
        for (uint32_t r = 0u; r < c.resource_count; ++r) {
            NmEmitStatus s = writer.add_bo_ref(resources[c.resource_start + r].token);
            if (s != NM_EMIT_OK) return s;
        }
        const uint32_t r0 = cmd_reloc_start[ci];
        const uint32_t rc = cmd_reloc_count[ci];
        for (uint32_t k = 0u; k < rc; ++k) {
            NmEmitStatus s = writer.add_reloc(relocs[r0 + k]);
            if (s != NM_EMIT_OK) return s;
        }
        return NM_EMIT_OK;
    };

    auto emit_a830_a2d_solid_rect = [&](uint64_t dst_va, uint32_t dst_pitch,
                                        uint32_t dst_x, uint32_t dst_y,
                                        uint32_t w, uint32_t h,
                                        enum a6xx_format hw_fmt, enum a3xx_color_swap swap,
                                        enum adreno_2d_ifmt ifmt, enum a6xx_tile_mode tile,
                                        bool srgb, bool half_prec,
                                        enum adreno_2d_output_ifmt_type out_ifmt,
                                        const uint32_t clear_dw[4], bool use_scissor) -> NmEmitStatus {
        const uint32_t marker = pack_a830_set_marker(RM6_BLIT2DSCALE);
        NmEmitStatus s = writer.emit_pkt7(CP_SET_MARKER, &marker, 1u);
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
            .rotate = ROTATE_0, .solid_color = true, .color_format = hw_fmt,
            .scissor = use_scissor, .mask = 0xFu, .ifmt = ifmt, .raster_mode = TYPE_TILED));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
            A8XX, .rotate = ROTATE_0, .solid_color = true, .color_format = hw_fmt,
            .scissor = use_scissor, .mask = 0xFu, .ifmt = ifmt, .raster_mode = TYPE_TILED));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(TPL1_A2D_BLT_CNTL(A8XX, .raw_copy = false, .type = A6XX_TEX_2D));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
            A8XX, .half_precision = half_prec, .ifmt_type = out_ifmt,
            .color_format = map_a830_a2d_sp_fmt(hw_fmt), .srgb = srgb, .mask = 0xFu));
        if (s != NM_EMIT_OK) return s;

        s = writer.emit_pkt4(REG_A6XX_RB_A2D_CLEAR_COLOR_DW0, clear_dw, 4u);
        if (s != NM_EMIT_OK) return s;

        const enum a3xx_color_swap eff_swap = (tile != TILE6_LINEAR) ? WZYX : swap;
        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
            .color_format = hw_fmt, .tile_mode = tile, .color_swap = eff_swap,
            .flags = false, .srgb = srgb, .samples = MSAA_ONE);
        const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_pitch);
        const uint32_t dst_regs[4] = {
            static_cast<uint32_t>(dst_info.value),
            static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dst_pitch_r.value),
        };
        s = writer.emit_pkt4(dst_info.reg, dst_regs, 4u);
        if (s != NM_EMIT_OK) return s;

        const uint32_t zero_flags[3] = {0u, 0u, 0u};
        s = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, zero_flags, 3u);
        if (s != NM_EMIT_OK) return s;

        const auto tl = GRAS_A2D_DEST_TL(A8XX, .x = dst_x, .y = dst_y);
        const auto br = GRAS_A2D_DEST_BR(A8XX, .x = dst_x + w - 1u, .y = dst_y + h - 1u);
        const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
        s = writer.emit_pkt4(tl.reg, rect, 2u);
        if (s != NM_EMIT_OK) return s;

        const auto sx0 = GRAS_A2D_SRC_XMIN(A8XX, .gras_a2d_src_xmin = 0);
        const auto sx1 = GRAS_A2D_SRC_XMAX(A8XX, .gras_a2d_src_xmax = static_cast<int32_t>(w - 1u));
        const auto sy0 = GRAS_A2D_SRC_YMIN(A8XX, .gras_a2d_src_ymin = 0);
        const auto sy1 = GRAS_A2D_SRC_YMAX(A8XX, .gras_a2d_src_ymax = static_cast<int32_t>(h - 1u));
        const uint32_t src_win[4] = {
            static_cast<uint32_t>(sx0.value), static_cast<uint32_t>(sx1.value),
            static_cast<uint32_t>(sy0.value), static_cast<uint32_t>(sy1.value),
        };
        s = writer.emit_pkt4(sx0.reg, src_win, 4u);
        if (s != NM_EMIT_OK) return s;

        const auto sc_tl = GRAS_A2D_SCISSOR_TL(A8XX, .x = dst_x, .y = dst_y);
        const auto sc_br = GRAS_A2D_SCISSOR_BR(A8XX, .x = dst_x + w - 1u, .y = dst_y + h - 1u);
        const uint32_t sc_regs[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
        s = writer.emit_pkt4(sc_tl.reg, sc_regs, 2u);
        if (s != NM_EMIT_OK) return s;

        s = writer.emit_wfi();
        if (s != NM_EMIT_OK) return s;
        const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
        s = writer.emit_pkt7(CP_BLIT, &blit_w, 1u);
        if (s != NM_EMIT_OK) return s;
        return writer.emit_wfi();
    };

    auto emit_a830_a2d_copy_rect = [&](uint64_t src_va, uint32_t src_w, uint32_t src_h,
                                       uint32_t src_pitch, uint32_t src_x, uint32_t src_y,
                                       uint32_t src_copy_w, uint32_t src_copy_h,
                                       enum a6xx_format hw_src_fmt, enum a3xx_color_swap src_swap,
                                       enum a6xx_tile_mode src_tile, bool src_srgb,
                                       uint64_t dst_va, uint32_t dst_pitch,
                                       uint32_t dst_x, uint32_t dst_y,
                                       uint32_t dst_copy_w, uint32_t dst_copy_h,
                                       enum a6xx_format hw_dst_fmt, enum a3xx_color_swap dst_swap,
                                       enum a6xx_tile_mode dst_tile, bool dst_srgb,
                                       enum adreno_2d_ifmt dst_ifmt, bool half_prec,
                                       enum adreno_2d_output_ifmt_type out_ifmt,
                                       bool filter_bilinear, bool use_scissor) -> NmEmitStatus {
        const uint32_t marker = pack_a830_set_marker(RM6_BLIT2DSCALE);
        NmEmitStatus s = writer.emit_pkt7(CP_SET_MARKER, &marker, 1u);
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
            .rotate = ROTATE_0, .color_format = hw_dst_fmt, .scissor = use_scissor,
            .mask = 0xFu, .ifmt = dst_ifmt, .raster_mode = TYPE_TILED));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
            A8XX, .rotate = ROTATE_0, .color_format = hw_dst_fmt, .scissor = use_scissor,
            .mask = 0xFu, .ifmt = dst_ifmt, .raster_mode = TYPE_TILED));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(TPL1_A2D_BLT_CNTL(A8XX, .raw_copy = false, .type = A6XX_TEX_2D));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
            A8XX, .half_precision = half_prec, .ifmt_type = out_ifmt,
            .color_format = map_a830_a2d_sp_fmt(hw_dst_fmt), .srgb = dst_srgb, .mask = 0xFu));
        if (s != NM_EMIT_OK) return s;

        const enum a3xx_color_swap eff_src_swap = (src_tile != TILE6_LINEAR) ? WZYX : src_swap;
        const enum a3xx_color_swap eff_dst_swap = (dst_tile != TILE6_LINEAR) ? WZYX : dst_swap;
        const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
            A8XX, .color_format = hw_src_fmt, .tile_mode = src_tile,
            .color_swap = eff_src_swap, .flags = false, .srgb = src_srgb,
            .samples = MSAA_ONE, .filter = filter_bilinear, .unk20 = true, .unk22 = true);
        const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A8XX, .width = src_w, .height = src_h);
        const auto src_pitch_r = TPL1_A2D_SRC_TEXTURE_PITCH(A8XX, .pitch = src_pitch);
        const uint32_t src_regs[5] = {
            static_cast<uint32_t>(src_info.value),
            static_cast<uint32_t>(src_size.value),
            static_cast<uint32_t>(src_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((src_va >> 32u) & 0xFFFFFFFFu),
            static_cast<uint32_t>(src_pitch_r.value),
        };
        s = writer.emit_pkt4(src_info.reg, src_regs, 5u);
        if (s != NM_EMIT_OK) return s;

        const uint32_t zero_flags[3] = {0u, 0u, 0u};
        const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg;
        s = writer.emit_pkt4(src_flag_reg, zero_flags, 3u);
        if (s != NM_EMIT_OK) return s;

        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
            .color_format = hw_dst_fmt, .tile_mode = dst_tile, .color_swap = eff_dst_swap,
            .flags = false, .srgb = dst_srgb, .samples = MSAA_ONE);
        const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_pitch);
        const uint32_t dst_regs[4] = {
            static_cast<uint32_t>(dst_info.value),
            static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dst_pitch_r.value),
        };
        s = writer.emit_pkt4(dst_info.reg, dst_regs, 4u);
        if (s != NM_EMIT_OK) return s;

        s = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, zero_flags, 3u);
        if (s != NM_EMIT_OK) return s;

        const auto tl = GRAS_A2D_DEST_TL(A8XX, .x = dst_x, .y = dst_y);
        const auto br = GRAS_A2D_DEST_BR(A8XX, .x = dst_x + dst_copy_w - 1u, .y = dst_y + dst_copy_h - 1u);
        const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
        s = writer.emit_pkt4(tl.reg, rect, 2u);
        if (s != NM_EMIT_OK) return s;

        const auto sx0 = GRAS_A2D_SRC_XMIN(A8XX, .gras_a2d_src_xmin = static_cast<int32_t>(src_x));
        const auto sx1 = GRAS_A2D_SRC_XMAX(A8XX, .gras_a2d_src_xmax = static_cast<int32_t>(src_x + src_copy_w - 1u));
        const auto sy0 = GRAS_A2D_SRC_YMIN(A8XX, .gras_a2d_src_ymin = static_cast<int32_t>(src_y));
        const auto sy1 = GRAS_A2D_SRC_YMAX(A8XX, .gras_a2d_src_ymax = static_cast<int32_t>(src_y + src_copy_h - 1u));
        const uint32_t src_win[4] = {
            static_cast<uint32_t>(sx0.value), static_cast<uint32_t>(sx1.value),
            static_cast<uint32_t>(sy0.value), static_cast<uint32_t>(sy1.value),
        };
        s = writer.emit_pkt4(sx0.reg, src_win, 4u);
        if (s != NM_EMIT_OK) return s;

        const auto sc_tl = GRAS_A2D_SCISSOR_TL(A8XX, .x = dst_x, .y = dst_y);
        const auto sc_br = GRAS_A2D_SCISSOR_BR(A8XX, .x = dst_x + dst_copy_w - 1u, .y = dst_y + dst_copy_h - 1u);
        const uint32_t sc_regs[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
        s = writer.emit_pkt4(sc_tl.reg, sc_regs, 2u);
        if (s != NM_EMIT_OK) return s;

        s = writer.emit_wfi();
        if (s != NM_EMIT_OK) return s;
        const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
        s = writer.emit_pkt7(CP_BLIT, &blit_w, 1u);
        if (s != NM_EMIT_OK) return s;
        return writer.emit_wfi();
    };

    for (uint32_t ci = 0u; ci < hdr.command_count; ++ci) {
        const auto &cmd = commands[ci];
        emit_set_current_command(ci, cmd.opcode);
        const uint32_t n_bos = cmd.resource_count;
        const uint32_t n_relocs = cmd_reloc_count[ci];

        switch (cmd.opcode) {
            case NM_CMD_NOP:
                break;

            // Contract 7: Phase 3-5 opcodes (3D render passes, GMEM, scanout) remain explicitly
            // rejected until their dedicated phases are implemented and verified.
            case NM_CMD_BEGIN_PASS:
            case NM_CMD_END_PASS:
            case NM_CMD_DRAW_PRIMITIVES:
            case NM_CMD_DRAW_INDEXED_PRIMITIVES:
            case NM_CMD_BIND_RENDER_PIPELINE:
            case NM_CMD_SET_VIEWPORT_SCISSOR:
            case NM_CMD_SET_VERTEX_BUFFERS:
            case NM_CMD_SET_DEPTH_STENCIL_STATE:
            case NM_CMD_SET_BLEND_COLOR:
            case NM_CMD_SET_GRAPHICS_BINDLESS:
            case NM_CMD_PRESENT_SCANOUT:
            case NM_CMD_SET_FS_PREFETCH:
            case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
            case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT:
            case NM_CMD_SET_DEPTH_BIAS:
            case NM_CMD_SET_VISIBILITY_RESULT:
                return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);

            case NM_CMD_SET_GRAPHICS_CONSTANTS: {
                // Phase 2 supports compute-stage (SB6_CS_SHADER == 5) immediate constants & driver
                // params; graphics stages (VS/FS) stay rejected until Phase 3 per Contract 7.
                const uint32_t stage = static_cast<uint32_t>(cmd.inline_args[0]);
                if (stage != 5u) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }
                const uint32_t dst_off = static_cast<uint32_t>(cmd.inline_args[1]);
                const bool is_indirect =
                    (cmd.payload_bytes == 0u && cmd.inline_args[2] != 0ULL && cmd.inline_args[3] != 0ULL);
                if (is_indirect) {
                    const uint64_t src_va = cmd.inline_args[2];
                    const uint32_t num_vec4s = static_cast<uint32_t>(cmd.inline_args[3]);
                    if (src_va == 0ULL || (src_va & 0x3FULL) != 0ULL ||
                        (dst_off & 3u) != 0u || (num_vec4s & 3u) != 0u) {
                        return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ALIGNMENT);
                    }
                    if (dst_off >= 512u || num_vec4s > 512u || dst_off + num_vec4s > 512u) {
                        return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
                    }
                    st = writer.ensure_budget(10u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    const auto ls0 = CP_LOAD_STATE6_0(
                        .dst_off = dst_off,
                        .state_type = ST6_CONSTANTS,
                        .state_src = SS6_INDIRECT,
                        .state_block = SB6_CS_SHADER,
                        .num_unit = num_vec4s,
                    );
                    const uint32_t pkt[3] = {
                        static_cast<uint32_t>(ls0.value),
                        static_cast<uint32_t>(src_va & 0xFFFFFFFFu),
                        static_cast<uint32_t>((src_va >> 32u) & 0xFFFFFFFFu),
                    };
                    st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, pkt, 3u);
                    if (st != NM_EMIT_OK) return st;
                } else if (cmd.payload_bytes > 0u) {
                    const uint32_t num_vec4s = (cmd.payload_bytes + 15u) / 16u;
                    if (dst_off >= 512u || num_vec4s > 512u || dst_off + num_vec4s > 512u) {
                        return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
                    }
                    const uint32_t dwords = num_vec4s * 4u;
                    st = writer.ensure_budget(10u + dwords, n_bos, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    const auto ls0 = CP_LOAD_STATE6_0(
                        .dst_off = dst_off,
                        .state_type = ST6_CONSTANTS,
                        .state_src = SS6_DIRECT,
                        .state_block = SB6_CS_SHADER,
                        .num_unit = num_vec4s,
                    );
                    std::vector<uint32_t> pkt(3u + dwords, 0u);
                    pkt[0] = static_cast<uint32_t>(ls0.value);
                    std::memcpy(pkt.data() + 3u,
                                batch_bytes + hdr.payload_offset + cmd.payload_offset,
                                cmd.payload_bytes);
                    st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, pkt.data(),
                                          static_cast<uint32_t>(pkt.size()));
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_SET_SHADER_UBO: {
                // Phase 2 supports compute-stage (SB6_CS_SHADER == 5) embedded constant-data UBO;
                // graphics stages (VS/FS) stay rejected until Phase 3 per Contract 7.
                const uint32_t stage = static_cast<uint32_t>(cmd.inline_args[0]);
                if (stage != 5u) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }
                const uint32_t ubo_idx = static_cast<uint32_t>(cmd.inline_args[1]);
                const uint64_t ubo_va = cmd.inline_args[2];
                const uint64_t ubo_bytes = cmd.inline_args[3];
                if (ubo_idx >= 16u) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
                }
                if (ubo_va != 0ULL && ubo_bytes != 0ULL && (ubo_va & 0xFULL) != 0ULL) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ALIGNMENT);
                }
                st = writer.ensure_budget(10u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                uint32_t ubo0 = 0u, ubo1 = 0u;
                if (ubo_va != 0ULL && ubo_bytes != 0ULL) {
                    uint64_t vec4s = (ubo_bytes + 15ULL) / 16ULL;
                    if (vec4s > 0x7FFFULL) vec4s = 0x7FFFULL;
                    ubo0 = A6XX_UBO_0_BASE_LO(static_cast<uint32_t>(ubo_va & 0xFFFFFFFFULL));
                    ubo1 = A6XX_UBO_1_BASE_HI(static_cast<uint32_t>((ubo_va >> 32u) & 0x1FFFFULL)) |
                           A6XX_UBO_1_SIZE(static_cast<uint32_t>(vec4s));
                }
                const auto ls0 = CP_LOAD_STATE6_0(
                    .dst_off = ubo_idx,
                    .state_type = ST6_UBO,
                    .state_src = SS6_DIRECT,
                    .state_block = SB6_CS_SHADER,
                    .num_unit = 1u,
                );
                const uint32_t pkt[5] = {
                    static_cast<uint32_t>(ls0.value), 0u, 0u, ubo0, ubo1,
                };
                st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, pkt, 5u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_SET_COMPUTE_BINDLESS: {
                const uint32_t slot = static_cast<uint32_t>(cmd.inline_args[0]);
                const uint64_t bl_va = cmd.inline_args[1];
                st = writer.ensure_budget(10u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_compute_bindless(slot, bl_va);
                if (st != NM_EMIT_OK) return st;
                writer.set_compute_bindless(slot, bl_va, find_token_for_va(ci, bl_va));
                break;
            }

            case NM_CMD_BIND_COMPUTE_PIPELINE: {
                if (cmd.resource_count < 1u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t shader_va = cmd.inline_args[0];
                if (shader_va == 0ULL || (shader_va & 0x1FULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                const auto &shader_desc = resources[cmd.resource_start];
                PersistentComputeState cs{};
                cs.valid = true;
                cs.shader_va = shader_va;
                cs.constlen_vec4s = static_cast<uint32_t>(cmd.inline_args[1]);
                cs.full_regs = static_cast<uint32_t>(cmd.inline_args[2]);
                cs.half_regs = static_cast<uint32_t>(cmd.inline_args[3]);
                cs.branchstack = static_cast<uint32_t>(cmd.inline_args[4]);
                if (cs.constlen_vec4s > 512u || cs.full_regs > 63u ||
                    cs.half_regs > 63u || cs.branchstack > 63u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                cs.shader_token = shader_desc.token;
                const uint64_t default_blocks = (shader_desc.gpu_addr.size_bytes + 127ULL) / 128ULL;
                cs.instrlen = default_blocks > 0ULL
                    ? static_cast<uint32_t>(std::min<uint64_t>(default_blocks, 0xFFFFULL))
                    : 1u;
                cs.bindless_tex = true;
                cs.bindless_samp = true;
                cs.bindless_uav = true;
                cs.bindless_ubo = true;
                cs.thread128 = true; // A830 hardware CS registers always program THREAD128.
                cs.compiled_thread128 = true;

                if (cmd.payload_bytes > 0u) {
                    if (cmd.payload_bytes < sizeof(NmComputePipelineReflection)) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    NmComputePipelineReflection refl{};
                    std::memcpy(&refl, batch_bytes + hdr.payload_offset + cmd.payload_offset,
                                sizeof(refl));
                    if (refl.instrlen > 0u) cs.instrlen = refl.instrlen;
                    if (refl.shared_size_bytes > 32768u) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    cs.shared_size_blocks = (refl.shared_size_bytes <= 2048u)
                        ? 1u
                        : ((refl.shared_size_bytes - 1u) / 1024u);
                    cs.uses_subgroups = (refl.flags & NM_CS_REFLECT_USES_SUBGROUPS) != 0u;
                    cs.early_preamble = (refl.flags & NM_CS_REFLECT_EARLY_PREAMBLE) != 0u;
                    cs.bindless_tex = (refl.flags & NM_CS_REFLECT_BINDLESS_TEX) != 0u;
                    cs.bindless_samp = (refl.flags & NM_CS_REFLECT_BINDLESS_SAMP) != 0u;
                    cs.bindless_uav = (refl.flags & NM_CS_REFLECT_BINDLESS_UAV) != 0u;
                    cs.bindless_ubo = (refl.flags & NM_CS_REFLECT_BINDLESS_UBO) != 0u;
                    cs.wg_rast_z_first = (refl.flags & NM_CS_REFLECT_WG_Z_FIRST) != 0u;
                    cs.compiled_wg_rast_z_first = cs.wg_rast_z_first;
                    cs.writes_3d_image = (refl.flags & NM_CS_REFLECT_WRITES_3D_IMG) != 0u;
                    cs.workitem_rast_tiled = (refl.flags & NM_CS_REFLECT_WI_TILED) != 0u;
                    cs.pvtmem_per_wave = (refl.flags & NM_CS_REFLECT_PVT_PER_WAVE) != 0u;
                    cs.round_robin_mode = (refl.flags & NM_CS_REFLECT_ROUND_ROBIN) != 0u;
                    cs.local_id_regid = refl.local_id_regid;
                    cs.linear_local_id_regid = refl.linear_local_id_regid;
                    cs.wgid_constid = refl.wgid_constid;
                    cs.wgsize_constid = refl.wgsize_constid;
                    cs.wgoffset_constid = refl.wgoffset_constid;
                    if (refl.wg_tile_width > 0u) cs.wg_tile_width = refl.wg_tile_width;
                    if (refl.wg_tile_height > 0u) cs.wg_tile_height = refl.wg_tile_height;
                    cs.ntex = refl.ntex_nsamp_nuav & 0xFFu;
                    cs.nsamp = (refl.ntex_nsamp_nuav >> 8u) & 0xFFu;
                    cs.nuav = (refl.ntex_nsamp_nuav >> 16u) & 0xFFu;
                    if (cs.nsamp > 31u || cs.nuav > 127u) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    cs.pvtmem_va = refl.pvtmem_va;
                    cs.pvtmem_size_per_item = refl.pvtmem_size_per_item;
                    cs.pvtmem_hw_stack_size = refl.pvtmem_hw_stack_size;
                    cs.pvtmem_total_size = refl.pvtmem_total_size;
                    cs.pvtmem_stack_offset = refl.pvtmem_stack_offset;
                }

                // Verify backing BO capacity for all 6 A830 SP cores when pvtmem is bound.
                if (cs.pvtmem_va != 0ULL && cs.pvtmem_total_size != 0u) {
                    const uint64_t required_bo_bytes =
                        static_cast<uint64_t>(cs.pvtmem_total_size) * static_cast<uint64_t>(kNumSpCores);
                    for (uint32_t r = 0u; r < cmd.resource_count; ++r) {
                        const auto &res = resources[cmd.resource_start + r];
                        if (res.gpu_addr.va != 0ULL && res.gpu_addr.size_bytes != 0ULL &&
                            cs.pvtmem_va >= res.gpu_addr.va &&
                            cs.pvtmem_va < res.gpu_addr.va + res.gpu_addr.size_bytes) {
                            const uint64_t rem =
                                res.gpu_addr.size_bytes - (cs.pvtmem_va - res.gpu_addr.va);
                            if (rem < required_bo_bytes) {
                                return NM_EMIT_FAIL(NM_EMIT_ERR_BOUNDS_OVERFLOW);
                            }
                        }
                    }
                }

                st = writer.ensure_budget(60u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                writer.set_compute_state(cs);
                st = writer.emit_compute_pipeline_state(cs);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_DISPATCH_COMPUTE: {
                if (!writer.compute_state().valid) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t gx = static_cast<uint32_t>(cmd.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t gy = static_cast<uint32_t>(cmd.inline_args[0] >> 32u);
                const uint32_t gz = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t raw_llx = static_cast<uint32_t>((cmd.inline_args[1] >> 32u) & 0xFFFFu);
                const uint32_t raw_lly = static_cast<uint32_t>((cmd.inline_args[1] >> 48u) & 0xFFFFu);
                const uint32_t lx = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t ly = static_cast<uint32_t>(cmd.inline_args[2] >> 32u);
                const uint32_t lz = static_cast<uint32_t>(cmd.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t raw_llz = static_cast<uint32_t>((cmd.inline_args[3] >> 32u) & 0xFFFFu);
                if ((cmd.inline_args[3] >> 48u) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t bindless_va = cmd.inline_args[4];

                if (gx == 0u || gy == 0u || gz == 0u || lx == 0u || ly == 0u || lz == 0u ||
                    lx > 1024u || ly > 1024u || lz > 64u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (static_cast<uint64_t>(lx) * ly * lz > 1024ULL) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t llx = raw_llx ? raw_llx : lx;
                const uint32_t lly = raw_lly ? raw_lly : ly;
                const uint32_t llz = raw_llz ? raw_llz : lz;
                if (llx > lx || lly > ly || llz > lz) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t gsx = static_cast<uint64_t>(gx - 1u) * lx + llx;
                const uint64_t gsy = static_cast<uint64_t>(gy - 1u) * ly + lly;
                const uint64_t gsz = static_cast<uint64_t>(gz - 1u) * lz + llz;
                if (gsx > UINT32_MAX || gsy > UINT32_MAX || gsz > UINT32_MAX) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (bindless_va != 0ULL && (bindless_va & 0x3FULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }

                const uint32_t const_vec4s = (cmd.payload_bytes + 15u) / 16u;
                const uint32_t const_dwords = const_vec4s * 4u;
                const uint32_t worst_case = 36u + (const_vec4s > 0u ? (4u + const_dwords) : 0u);
                st = writer.ensure_budget(worst_case, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;

                if (const_vec4s > 0u) {
                    const auto ls0 = CP_LOAD_STATE6_0(
                        .dst_off = 0u,
                        .state_type = ST6_CONSTANTS,
                        .state_src = SS6_DIRECT,
                        .state_block = SB6_CS_SHADER,
                        .num_unit = const_vec4s,
                    );
                    std::vector<uint32_t> pkt(3u + const_dwords, 0u);
                    pkt[0] = static_cast<uint32_t>(ls0.value);
                    std::memcpy(pkt.data() + 3u,
                                batch_bytes + hdr.payload_offset + cmd.payload_offset,
                                cmd.payload_bytes);
                    st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, pkt.data(),
                                          static_cast<uint32_t>(pkt.size()));
                    if (st != NM_EMIT_OK) return st;
                }

                if (bindless_va != 0ULL) {
                    st = writer.emit_compute_bindless(0u, bindless_va);
                    if (st != NM_EMIT_OK) return st;
                    writer.set_compute_bindless(0u, bindless_va, find_token_for_va(ci, bindless_va));
                }

                const uint32_t marker = pack_a830_set_marker(RM6_COMPUTE);
                st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1u);
                if (st != NM_EMIT_OK) return st;

                const auto nd0 = SP_CS_NDRANGE_0(
                    A8XX,
                    .kerneldim = 3u,
                    .localsizex = lx - 1u,
                    .localsizey = ly - 1u,
                    .localsizez = lz - 1u,
                );
                const uint32_t ndrange[7] = {
                    static_cast<uint32_t>(nd0.value),
                    static_cast<uint32_t>(gsx),
                    0u,
                    static_cast<uint32_t>(gsy),
                    0u,
                    static_cast<uint32_t>(gsz),
                    0u,
                };
                st = writer.emit_pkt4(nd0.reg, ndrange, 7u);
                if (st != NM_EMIT_OK) return st;

                const auto nd7 = SP_CS_NDRANGE_7(
                    A8XX,
                    .localsizex = llx - 1u,
                    .localsizey = lly - 1u,
                    .localsizez = llz - 1u,
                );
                st = writer.emit_reg32(nd7);
                if (st != NM_EMIT_OK) return st;

                const uint32_t exec_cs[4] = {0u, gx, gy, gz};
                st = writer.emit_pkt7(CP_EXEC_CS, exec_cs, 4u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_DISPATCH_COMPUTE_INDIRECT: {
                if (!writer.compute_state().valid) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t indirect_va = cmd.inline_args[0];
                const uint32_t lx = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t ly = static_cast<uint32_t>(cmd.inline_args[1] >> 32u);
                const uint32_t lz = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t num_wg_constid = static_cast<uint32_t>(cmd.inline_args[2] >> 32u);
                const uint64_t bindless_va = cmd.inline_args[3];
                const uint64_t scratch_va = cmd.inline_args[4];

                if (indirect_va == 0ULL || (indirect_va & 3ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                if (lx == 0u || ly == 0u || lz == 0u || lx > 1024u || ly > 1024u || lz > 64u ||
                    static_cast<uint64_t>(lx) * ly * lz > 1024ULL) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (bindless_va != 0ULL && (bindless_va & 0x3FULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }

                const bool need_wg_load = (num_wg_constid != 0xFCu && num_wg_constid < 512u);
                bool need_scratch_copy = false;
                if (need_wg_load) {
                    bool has_16b_room = true;
                    for (uint32_t r = 0u; r < cmd.resource_count; ++r) {
                        const auto &res = resources[cmd.resource_start + r];
                        if (res.gpu_addr.va != 0ULL && res.gpu_addr.size_bytes != 0ULL &&
                            indirect_va >= res.gpu_addr.va &&
                            indirect_va < res.gpu_addr.va + res.gpu_addr.size_bytes) {
                            const uint64_t rem =
                                res.gpu_addr.size_bytes - (indirect_va - res.gpu_addr.va);
                            if (rem < 12ULL) return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                            if (rem < 16ULL) has_16b_room = false;
                        }
                    }
                    if ((indirect_va & 0xFULL) != 0ULL || !has_16b_room) {
                        if (scratch_va == 0ULL) {
                            return !has_16b_room ? NM_EMIT_ERR_BOUNDS_OVERFLOW
                                                 : NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        if ((scratch_va & 0xFULL) != 0ULL) return NM_EMIT_ERR_INVALID_ALIGNMENT;
                        need_scratch_copy = true;
                    }
                }

                const uint32_t const_vec4s = (cmd.payload_bytes + 15u) / 16u;
                const uint32_t const_dwords = const_vec4s * 4u;
                const uint32_t worst_case =
                    48u + (const_vec4s > 0u ? (4u + const_dwords) : 0u) +
                    (need_scratch_copy ? 32u : 0u);
                st = writer.ensure_budget(worst_case, n_bos + 3u, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;

                st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
                if (st != NM_EMIT_OK) return st;

                if (const_vec4s > 0u) {
                    const auto ls0 = CP_LOAD_STATE6_0(
                        .dst_off = 0u,
                        .state_type = ST6_CONSTANTS,
                        .state_src = SS6_DIRECT,
                        .state_block = SB6_CS_SHADER,
                        .num_unit = const_vec4s,
                    );
                    std::vector<uint32_t> pkt(3u + const_dwords, 0u);
                    pkt[0] = static_cast<uint32_t>(ls0.value);
                    std::memcpy(pkt.data() + 3u,
                                batch_bytes + hdr.payload_offset + cmd.payload_offset,
                                cmd.payload_bytes);
                    st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, pkt.data(),
                                          static_cast<uint32_t>(pkt.size()));
                    if (st != NM_EMIT_OK) return st;
                }

                if (need_wg_load) {
                    uint64_t wg_src_va = indirect_va;
                    if (need_scratch_copy) {
                        st = writer.emit_wfi();
                        if (st != NM_EMIT_OK) return st;
                        for (uint32_t wi = 0u; wi < 3u; ++wi) {
                            const uint64_t dw = scratch_va + wi * 4ULL;
                            const uint64_t sw = indirect_va + wi * 4ULL;
                            const uint32_t m2m[5] = {
                                0u,
                                static_cast<uint32_t>(dw & 0xFFFFFFFFu),
                                static_cast<uint32_t>((dw >> 32u) & 0xFFFFFFFFu),
                                static_cast<uint32_t>(sw & 0xFFFFFFFFu),
                                static_cast<uint32_t>((sw >> 32u) & 0xFFFFFFFFu),
                            };
                            st = writer.emit_pkt7(CP_MEM_TO_MEM, m2m, 5u);
                            if (st != NM_EMIT_OK) return st;
                        }
                        st = writer.emit_barrier(true, true, false);
                        if (st != NM_EMIT_OK) return st;
                        wg_src_va = scratch_va;
                    }
                    const auto ls_wg = CP_LOAD_STATE6_0(
                        .dst_off = num_wg_constid,
                        .state_type = ST6_CONSTANTS,
                        .state_src = SS6_INDIRECT,
                        .state_block = SB6_CS_SHADER,
                        .num_unit = 1u,
                    );
                    const uint32_t wg_pkt[3] = {
                        static_cast<uint32_t>(ls_wg.value),
                        static_cast<uint32_t>(wg_src_va & 0xFFFFFFFFu),
                        static_cast<uint32_t>((wg_src_va >> 32u) & 0xFFFFFFFFu),
                    };
                    st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, wg_pkt, 3u);
                    if (st != NM_EMIT_OK) return st;
                }

                if (bindless_va != 0ULL) {
                    st = writer.emit_compute_bindless(0u, bindless_va);
                    if (st != NM_EMIT_OK) return st;
                    writer.set_compute_bindless(0u, bindless_va, find_token_for_va(ci, bindless_va));
                }

                const uint32_t marker = pack_a830_set_marker(RM6_COMPUTE);
                st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1u);
                if (st != NM_EMIT_OK) return st;

                const auto nd0 = SP_CS_NDRANGE_0(
                    A8XX, .kerneldim = 3u,
                    .localsizex = lx - 1u, .localsizey = ly - 1u, .localsizez = lz - 1u);
                const uint32_t ndrange[7] = {
                    static_cast<uint32_t>(nd0.value), 0u, 0u, 0u, 0u, 0u, 0u,
                };
                st = writer.emit_pkt4(nd0.reg, ndrange, 7u);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_reg32(SP_CS_NDRANGE_7(
                    A8XX, .localsizex = lx - 1u, .localsizey = ly - 1u, .localsizez = lz - 1u));
                if (st != NM_EMIT_OK) return st;

                const uint32_t exec_ind[4] = {
                    0u,
                    static_cast<uint32_t>(indirect_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((indirect_va >> 32u) & 0xFFFFFFFFu),
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEX(lx - 1u) |
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEY(ly - 1u) |
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEZ(lz - 1u),
                };
                st = writer.emit_pkt7(CP_EXEC_CS_INDIRECT, exec_ind, 4u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BLIT_FILL_BUFFER: {
                const uint64_t dst_va = cmd.inline_args[0];
                const uint64_t size_bytes = cmd.inline_args[1];
                const uint32_t fill_dword = static_cast<uint32_t>(cmd.inline_args[2]);
                if (dst_va == 0ULL || size_bytes == 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }

                if (((dst_va | size_bytes) & 3ULL) != 0ULL) {
                    // Arbitrary 1-byte fill via A8XX A2D (FMT6_8_UINT).
                    const uint32_t fb = fill_dword & 0xFFu;
                    const uint32_t clr[4] = {fb, fb, fb, fb};
                    uint64_t cur = dst_va;
                    uint64_t rem = size_bytes;
                    while (rem > 0ULL) {
                        const uint64_t base = cur & ~63ULL;
                        const uint32_t dx = static_cast<uint32_t>(cur & 63ULL);
                        uint32_t w = 0u, h = 1u, pitch = 0u;
                        if (dx == 0u && rem >= 4096ULL) {
                            w = 4096u;
                            h = static_cast<uint32_t>(std::min<uint64_t>(rem / 4096ULL, 4096ULL));
                            pitch = 4096u;
                        } else if (dx > 0u && rem >= 4096ULL) {
                            w = 64u - dx;
                            h = 1u;
                            pitch = 64u;
                        } else {
                            w = static_cast<uint32_t>(std::min<uint64_t>(rem, 8192ULL));
                            h = 1u;
                            pitch = (dx + w + 63u) & ~63u;
                        }
                        st = writer.ensure_budget(64u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = attach_refs_for(ci);
                        if (st != NM_EMIT_OK) return st;
                        st = emit_a830_a2d_solid_rect(
                            base, pitch, dx, 0u, w, h, FMT6_8_UINT, WZYX, R2D_INT8,
                            TILE6_LINEAR, false, false, OUTPUT_IFMT_2D_UINT, clr, true);
                        if (st != NM_EMIT_OK) return st;
                        const uint64_t chunk = static_cast<uint64_t>(w) * h;
                        cur += chunk;
                        rem -= chunk;
                    }
                    st = writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_barrier(true, true, true);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }

                auto emit_mem_write_span = [&](uint64_t span_va, uint64_t span_bytes) -> NmEmitStatus {
                    const uint64_t total_dw = span_bytes / 4ULL;
                    uint64_t done = 0ULL;
                    uint32_t pkt[2 + 64];
                    while (done < total_dw) {
                        const uint32_t chunk =
                            static_cast<uint32_t>(std::min<uint64_t>(total_dw - done, 64ULL));
                        const uint32_t sb = writer.segment_count();
                        NmEmitStatus s =
                            writer.ensure_budget(4u + chunk, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (s != NM_EMIT_OK) return s;
                        if (done == 0ULL || writer.segment_count() != sb) {
                            s = attach_refs_for(ci);
                            if (s != NM_EMIT_OK) return s;
                        }
                        const uint64_t va = span_va + done * 4ULL;
                        pkt[0] = static_cast<uint32_t>(va & 0xFFFFFFFFu);
                        pkt[1] = static_cast<uint32_t>((va >> 32u) & 0xFFFFFFFFu);
                        for (uint32_t k = 0u; k < chunk; ++k) pkt[2u + k] = fill_dword;
                        s = writer.emit_pkt7(CP_MEM_WRITE, pkt, 2u + chunk);
                        if (s != NM_EMIT_OK) return s;
                        done += chunk;
                    }
                    return NM_EMIT_OK;
                };

                if (size_bytes < 512ULL) {
                    st = emit_mem_write_span(dst_va, size_bytes);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }

                uint64_t cur = dst_va;
                uint64_t rem = size_bytes;
                const uint64_t head = (64ULL - (cur & 63ULL)) & 63ULL;
                if (head > 0ULL && head <= rem) {
                    st = writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_barrier(true, false, true);
                    if (st != NM_EMIT_OK) return st;
                    st = emit_mem_write_span(cur, head);
                    if (st != NM_EMIT_OK) return st;
                    cur += head;
                    rem -= head;
                    if (rem >= 64ULL) {
                        st = writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_barrier(true, true, true);
                        if (st != NM_EMIT_OK) return st;
                    }
                }
                const uint32_t clr[4] = {fill_dword, fill_dword, fill_dword, fill_dword};
                bool used_a2d = false;
                while (rem >= 64ULL) {
                    const uint32_t row_bytes = (rem >= 4096ULL) ? 4096u : 64u;
                    const uint32_t w = row_bytes / 4u;
                    const uint32_t h = static_cast<uint32_t>(std::min<uint64_t>(rem / row_bytes, 4096ULL));
                    st = writer.ensure_budget(64u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    st = emit_a830_a2d_solid_rect(
                        cur, row_bytes, 0u, 0u, w, h, FMT6_32_UINT, WZYX, R2D_INT32,
                        TILE6_LINEAR, false, false, OUTPUT_IFMT_2D_UINT, clr, false);
                    if (st != NM_EMIT_OK) return st;
                    used_a2d = true;
                    const uint64_t chunk = static_cast<uint64_t>(row_bytes) * h;
                    cur += chunk;
                    rem -= chunk;
                }
                if (used_a2d) {
                    st = writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_barrier(true, true, true);
                    if (st != NM_EMIT_OK) return st;
                }
                if (rem > 0ULL) {
                    st = emit_mem_write_span(cur, rem);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.ensure_budget(16u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_barrier(false, true, false);
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_BLIT_COPY_BUFFER: {
                const uint64_t src_va = cmd.inline_args[0];
                const uint64_t dst_va = cmd.inline_args[1];
                const uint64_t size_bytes = cmd.inline_args[2];
                if (src_va == 0ULL || dst_va == 0ULL || size_bytes == 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                const bool non_overlapping =
                    (dst_va >= src_va + size_bytes) || (src_va >= dst_va + size_bytes);

                auto emit_m2m_span = [&](uint64_t s_va, uint64_t d_va, uint64_t bytes) -> NmEmitStatus {
                    uint64_t copied = 0ULL;
                    while (copied < bytes) {
                        const bool use_64 = (((s_va + copied) & 7ULL) == 0ULL) &&
                                            (((d_va + copied) & 7ULL) == 0ULL) &&
                                            (bytes - copied >= 8ULL);
                        const uint64_t step = use_64 ? 8ULL : 4ULL;
                        const uint32_t sb = writer.segment_count();
                        NmEmitStatus s = writer.ensure_budget(8u, n_bos + 2u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (s != NM_EMIT_OK) return s;
                        if (copied == 0ULL || writer.segment_count() != sb) {
                            s = attach_refs_for(ci);
                            if (s != NM_EMIT_OK) return s;
                        }
                        const auto m2m0 = CP_MEM_TO_MEM_0(._double = use_64, .wait_for_mem_writes = (copied == 0ULL));
                        const uint64_t cd = d_va + copied;
                        const uint64_t cs = s_va + copied;
                        const uint32_t pkt[5] = {
                            static_cast<uint32_t>(m2m0.value),
                            static_cast<uint32_t>(cd & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cd >> 32u) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(cs & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cs >> 32u) & 0xFFFFFFFFu),
                        };
                        s = writer.emit_pkt7(CP_MEM_TO_MEM, pkt, 5u);
                        if (s != NM_EMIT_OK) return s;
                        copied += step;
                    }
                    return NM_EMIT_OK;
                };

                const bool aligned4 = (((src_va | dst_va | size_bytes) & 3ULL) == 0ULL);
                if (!aligned4 || (non_overlapping && size_bytes >= 4096ULL && (src_va & 63ULL) != (dst_va & 63ULL))) {
                    if (!non_overlapping) {
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    // Byte-granularity A8XX A2D copy (FMT6_8_UINT) with 64B-aligned bases + src_x/dst_x.
                    uint64_t cur_s = src_va;
                    uint64_t cur_d = dst_va;
                    uint64_t rem = size_bytes;
                    while (rem > 0ULL) {
                        const uint64_t sb_va = cur_s & ~63ULL;
                        const uint64_t db_va = cur_d & ~63ULL;
                        const uint32_t sx = static_cast<uint32_t>(cur_s & 63ULL);
                        const uint32_t dx = static_cast<uint32_t>(cur_d & 63ULL);
                        uint32_t w = 0u, h = 1u, sp = 0u, dp = 0u;
                        if (sx == 0u && dx == 0u && rem >= 4096ULL) {
                            w = 4096u;
                            h = static_cast<uint32_t>(std::min<uint64_t>(rem / 4096ULL, 4096ULL));
                            sp = 4096u;
                            dp = 4096u;
                        } else if (sx == dx && sx > 0u && rem >= 4096ULL) {
                            w = 64u - sx;
                            h = 1u;
                            sp = 64u;
                            dp = 64u;
                        } else {
                            w = static_cast<uint32_t>(std::min<uint64_t>(rem, 8192ULL));
                            h = 1u;
                            sp = (sx + w + 63u) & ~63u;
                            dp = (dx + w + 63u) & ~63u;
                        }
                        st = writer.ensure_budget(80u, n_bos + 2u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = attach_refs_for(ci);
                        if (st != NM_EMIT_OK) return st;
                        st = emit_a830_a2d_copy_rect(
                            sb_va, sx + w, h, sp, sx, 0u, w, h,
                            FMT6_8_UINT, WZYX, TILE6_LINEAR, false,
                            db_va, dp, dx, 0u, w, h,
                            FMT6_8_UINT, WZYX, TILE6_LINEAR, false,
                            R2D_INT8, false, OUTPUT_IFMT_2D_UINT, false, true);
                        if (st != NM_EMIT_OK) return st;
                        const uint64_t chunk = static_cast<uint64_t>(w) * h;
                        cur_s += chunk;
                        cur_d += chunk;
                        rem -= chunk;
                    }
                    st = writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_barrier(true, true, true);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }

                if (non_overlapping && size_bytes >= 4096ULL && (src_va & 63ULL) == (dst_va & 63ULL)) {
                    // High-bandwidth 16B/px A8XX A2D copy (FMT6_32_32_32_32_UINT).
                    uint64_t cur_s = src_va;
                    uint64_t cur_d = dst_va;
                    uint64_t rem = size_bytes;
                    const uint64_t head = (64ULL - (cur_d & 63ULL)) & 63ULL;
                    if (head > 0ULL && head <= rem) {
                        st = emit_m2m_span(cur_s, cur_d, head);
                        if (st != NM_EMIT_OK) return st;
                        cur_s += head;
                        cur_d += head;
                        rem -= head;
                        st = writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_barrier(true, true, true);
                        if (st != NM_EMIT_OK) return st;
                    }
                    while (rem >= 64ULL) {
                        const uint32_t row_bytes =
                            (rem >= 4096ULL) ? 4096u : static_cast<uint32_t>(rem & ~63ULL);
                        const uint32_t w = row_bytes / 16u;
                        const uint32_t h = (rem >= 4096ULL)
                            ? static_cast<uint32_t>(std::min<uint64_t>(rem / 4096ULL, 4096ULL))
                            : 1u;
                        st = writer.ensure_budget(80u, n_bos + 2u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = attach_refs_for(ci);
                        if (st != NM_EMIT_OK) return st;
                        st = emit_a830_a2d_copy_rect(
                            cur_s, w, h, row_bytes, 0u, 0u, w, h,
                            FMT6_32_32_32_32_UINT, WZYX, TILE6_LINEAR, false,
                            cur_d, row_bytes, 0u, 0u, w, h,
                            FMT6_32_32_32_32_UINT, WZYX, TILE6_LINEAR, false,
                            R2D_INT32, false, OUTPUT_IFMT_2D_UINT, false, true);
                        if (st != NM_EMIT_OK) return st;
                        const uint64_t chunk = static_cast<uint64_t>(row_bytes) * h;
                        cur_s += chunk;
                        cur_d += chunk;
                        rem -= chunk;
                    }
                    st = writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_barrier(true, true, true);
                    if (st != NM_EMIT_OK) return st;
                    if (rem > 0ULL) {
                        st = emit_m2m_span(cur_s, cur_d, rem);
                        if (st != NM_EMIT_OK) return st;
                    }
                    break;
                }

                // Small or overlapping 4B-aligned copy via CP_MEM_TO_MEM.
                st = emit_m2m_span(src_va, dst_va, size_bytes);
                if (st != NM_EMIT_OK) return st;
                st = writer.ensure_budget(16u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BLIT_CLEAR_TEXTURE: {
                const uint64_t dst_va = cmd.inline_args[0];
                const uint32_t width = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t height = static_cast<uint32_t>(cmd.inline_args[1] >> 32u);
                const uint32_t stride = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint16_t fmt = static_cast<uint16_t>((cmd.inline_args[2] >> 32u) & 0xFFFFu);
                const uint16_t layout = static_cast<uint16_t>((cmd.inline_args[2] >> 48u) & 0xFFFFu);
                const uint32_t clear_dw[4] = {
                    static_cast<uint32_t>(cmd.inline_args[3] & 0xFFFFFFFFu),
                    static_cast<uint32_t>(cmd.inline_args[3] >> 32u),
                    static_cast<uint32_t>(cmd.inline_args[4] & 0xFFFFFFFFu),
                    static_cast<uint32_t>(cmd.inline_args[4] >> 32u),
                };

                if (layout == NM_LAYOUT_UBWC_4) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }
                if (layout != NM_LAYOUT_LINEAR && layout != NM_LAYOUT_TILED_6_3) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (dst_va == 0ULL || (dst_va & 0x3FULL) != 0ULL || width == 0u || height == 0u ||
                    stride == 0u || (stride & 0x3Fu) != 0u) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                enum a3xx_color_swap swap{};
                enum adreno_2d_ifmt ifmt{};
                bool srgb = false;
                const enum a6xx_format hw_fmt = map_a830_pixel_format(fmt, swap, ifmt, srgb);
                if (hw_fmt == FMT6_NONE) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }
                if (layout == NM_LAYOUT_TILED_6_3) {
                    NmA740Tiled63Layout tiled{};
                    st = nm_a740_validate_tiled63_surface(
                        dst_va, 0u, 0u, width, height, stride, fmt, 1u, 1u, &tiled);
                    if (st != NM_EMIT_OK) return st;
                }
                const enum a6xx_tile_mode tile =
                    (layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;

                st = writer.ensure_budget(64u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = emit_a830_a2d_solid_rect(
                    dst_va, stride, 0u, 0u, width, height, hw_fmt, swap, ifmt, tile, srgb,
                    map_a830_a2d_half_precision(fmt), map_a830_a2d_output_ifmt(fmt),
                    clear_dw, false);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BLIT_COPY_TEXTURE: {
                const uint64_t src_va = cmd.inline_args[0];
                const uint64_t dst_va = cmd.inline_args[1];
                uint32_t width = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                uint32_t height = static_cast<uint32_t>(cmd.inline_args[2] >> 32u);
                const uint32_t src_stride = static_cast<uint32_t>(cmd.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t dst_stride = static_cast<uint32_t>(cmd.inline_args[3] >> 32u);
                uint16_t src_fmt = static_cast<uint16_t>(cmd.inline_args[4] & 0xFFFFu);
                uint16_t dst_fmt = static_cast<uint16_t>((cmd.inline_args[4] >> 16u) & 0xFFFFu);
                const uint16_t src_layout = static_cast<uint16_t>((cmd.inline_args[4] >> 32u) & 0xFFFFu);
                const uint16_t dst_layout = static_cast<uint16_t>((cmd.inline_args[4] >> 48u) & 0xFFFFu);

                if (src_layout == NM_LAYOUT_UBWC_4 || dst_layout == NM_LAYOUT_UBWC_4) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }
                if ((src_layout != NM_LAYOUT_LINEAR && src_layout != NM_LAYOUT_TILED_6_3) ||
                    (dst_layout != NM_LAYOUT_LINEAR && dst_layout != NM_LAYOUT_TILED_6_3)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (src_va == 0ULL || dst_va == 0ULL || (src_va & 0x3FULL) != 0ULL ||
                    (dst_va & 0x3FULL) != 0ULL || width == 0u || height == 0u ||
                    src_stride == 0u || dst_stride == 0u ||
                    (src_stride & 0x3Fu) != 0u || (dst_stride & 0x3Fu) != 0u) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }

                uint32_t sbw = 1u, sbh = 1u, dbw = 1u, dbh = 1u;
                const uint16_t s_alias = a830_bc_raw_copy_alias(src_fmt, sbw, sbh);
                const uint16_t d_alias = a830_bc_raw_copy_alias(dst_fmt, dbw, dbh);
                if (s_alias != NM_FMT_NONE || d_alias != NM_FMT_NONE) {
                    if (s_alias == NM_FMT_NONE || d_alias == NM_FMT_NONE ||
                        s_alias != d_alias || sbw != dbw || sbh != dbh) {
                        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                    }
                    src_fmt = s_alias;
                    dst_fmt = d_alias;
                    width = (width + sbw - 1u) / sbw;
                    height = (height + sbh - 1u) / sbh;
                }

                enum a3xx_color_swap src_swap{}, dst_swap{};
                enum adreno_2d_ifmt src_ifmt{}, dst_ifmt{};
                bool src_srgb = false, dst_srgb = false;
                const auto raw_src_fmt = map_a830_pixel_format(src_fmt, src_swap, src_ifmt, src_srgb);
                const auto raw_dst_fmt = map_a830_pixel_format(dst_fmt, dst_swap, dst_ifmt, dst_srgb);
                if (raw_src_fmt == FMT6_NONE || raw_dst_fmt == FMT6_NONE) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }

                const bool same_raw = (raw_src_fmt == raw_dst_fmt);
                const auto hw_src_fmt = same_raw ? map_a830_a2d_raw_copy_fmt(raw_src_fmt) : raw_src_fmt;
                const auto hw_dst_fmt = same_raw ? map_a830_a2d_raw_copy_fmt(raw_dst_fmt) : raw_dst_fmt;
                const enum a6xx_tile_mode src_tile =
                    (src_layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
                const enum a6xx_tile_mode dst_tile =
                    (dst_layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
                enum a3xx_color_swap eff_src_swap = (src_tile != TILE6_LINEAR) ? WZYX : src_swap;
                const enum a6xx_format tpl_src_fmt =
                    map_a830_a2d_src_fmt(src_fmt, src_tile, hw_src_fmt, eff_src_swap);

                st = writer.ensure_budget(80u, n_bos + 2u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = emit_a830_a2d_copy_rect(
                    src_va, width, height, src_stride, 0u, 0u, width, height,
                    tpl_src_fmt, eff_src_swap, src_tile, src_srgb,
                    dst_va, dst_stride, 0u, 0u, width, height,
                    hw_dst_fmt, dst_swap, dst_tile, dst_srgb,
                    dst_ifmt, map_a830_a2d_half_precision(dst_fmt),
                    map_a830_a2d_output_ifmt(dst_fmt), false, false);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE:
            case NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER: {
                if (cmd.payload_bytes < sizeof(NmBufferTextureCopyPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmBufferTextureCopyPayload cp{};
                std::memcpy(&cp, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(cp));
                if (cp.tex_layout == NM_LAYOUT_UBWC_4) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }
                if (cp.tex_layout != NM_LAYOUT_LINEAR && cp.tex_layout != NM_LAYOUT_TILED_6_3) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (cp.buf_va == 0ULL || cp.tex_va == 0ULL || cp.copy_width == 0u ||
                    cp.copy_height == 0u || cp.tex_width == 0u || cp.tex_height == 0u ||
                    cp.origin_x + cp.copy_width > cp.tex_width ||
                    cp.origin_y + cp.copy_height > cp.tex_height) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }

                uint32_t bc_bw = 1u, bc_bh = 1u;
                uint16_t eff_fmt = cp.pixel_format;
                const uint16_t bc_alias = a830_bc_raw_copy_alias(cp.pixel_format, bc_bw, bc_bh);
                if (bc_alias != NM_FMT_NONE) {
                    if ((cp.origin_x % bc_bw) != 0u || (cp.origin_y % bc_bh) != 0u) {
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    eff_fmt = bc_alias;
                    cp.origin_x /= bc_bw;
                    cp.origin_y /= bc_bh;
                    cp.copy_width = (cp.copy_width + bc_bw - 1u) / bc_bw;
                    cp.copy_height = (cp.copy_height + bc_bh - 1u) / bc_bh;
                    cp.tex_width = (cp.tex_width + bc_bw - 1u) / bc_bw;
                    cp.tex_height = (cp.tex_height + bc_bh - 1u) / bc_bh;
                }

                enum a3xx_color_swap fmt_swap{};
                enum adreno_2d_ifmt fmt_ifmt{};
                bool fmt_srgb = false;
                const enum a6xx_format hw_fmt =
                    map_a830_pixel_format(eff_fmt, fmt_swap, fmt_ifmt, fmt_srgb);
                const uint32_t bpp = a830_pixel_format_bpp(eff_fmt);
                if (hw_fmt == FMT6_NONE || bpp == 0u) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }
                const uint64_t row_bytes = static_cast<uint64_t>(cp.copy_width) * bpp;
                if (cp.buf_bytes_per_row < row_bytes ||
                    cp.tex_bytes_per_row < static_cast<uint64_t>(cp.origin_x + cp.copy_width) * bpp) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }

                const bool b2t = (cmd.opcode == NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE);
                const bool a2d_aligned =
                    ((cp.buf_va & 0x3FULL) == 0ULL) &&
                    ((cp.tex_va & 0x3FULL) == 0ULL) &&
                    ((cp.buf_bytes_per_row & 0x3Fu) == 0u) &&
                    ((cp.tex_bytes_per_row & 0x3Fu) == 0u);

                if (a2d_aligned) {
                    const enum a6xx_tile_mode tex_tile =
                        (cp.tex_layout == NM_LAYOUT_TILED_6_3) ? TILE6_3 : TILE6_LINEAR;
                    const enum a6xx_format copy_hw_fmt = map_a830_a2d_raw_copy_fmt(hw_fmt);
                    const enum adreno_2d_ifmt raw_ifmt =
                        (fmt_ifmt == R2D_UNORM8_SRGB) ? R2D_UNORM8 : fmt_ifmt;
                    const enum a3xx_color_swap tex_swap =
                        (tex_tile != TILE6_LINEAR) ? WZYX : fmt_swap;
                    enum a3xx_color_swap src_swap = b2t ? fmt_swap : tex_swap;
                    const enum a3xx_color_swap dst_swap = b2t ? tex_swap : fmt_swap;
                    const enum a6xx_tile_mode src_tile = b2t ? TILE6_LINEAR : tex_tile;
                    const enum a6xx_tile_mode dst_tile = b2t ? tex_tile : TILE6_LINEAR;
                    const enum a6xx_format tpl_src_fmt =
                        map_a830_a2d_src_fmt(eff_fmt, src_tile, copy_hw_fmt, src_swap);

                    st = writer.ensure_budget(80u, n_bos + 2u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    st = emit_a830_a2d_copy_rect(
                        b2t ? cp.buf_va : cp.tex_va,
                        b2t ? cp.copy_width : cp.tex_width,
                        b2t ? cp.copy_height : cp.tex_height,
                        b2t ? cp.buf_bytes_per_row : cp.tex_bytes_per_row,
                        b2t ? 0u : cp.origin_x,
                        b2t ? 0u : cp.origin_y,
                        cp.copy_width, cp.copy_height,
                        tpl_src_fmt, src_swap, src_tile, false,
                        b2t ? cp.tex_va : cp.buf_va,
                        b2t ? cp.tex_bytes_per_row : cp.buf_bytes_per_row,
                        b2t ? cp.origin_x : 0u,
                        b2t ? cp.origin_y : 0u,
                        cp.copy_width, cp.copy_height,
                        copy_hw_fmt, dst_swap, dst_tile, false,
                        raw_ifmt, map_a830_a2d_half_precision(eff_fmt),
                        map_a830_a2d_output_ifmt(eff_fmt), false, true);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }

                // Non-64B-aligned fallback: Linear <-> Linear 4B-aligned CP_MEM_TO_MEM row copy.
                const uint64_t x_off = static_cast<uint64_t>(cp.origin_x) * bpp;
                if (cp.tex_layout != NM_LAYOUT_LINEAR ||
                    ((cp.buf_va | cp.tex_va | x_off | row_bytes |
                      static_cast<uint64_t>(cp.buf_bytes_per_row) |
                      static_cast<uint64_t>(cp.tex_bytes_per_row)) & 3ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                bool attached_once = false;
                for (uint32_t y = 0u; y < cp.copy_height; ++y) {
                    const uint64_t r_buf = cp.buf_va + static_cast<uint64_t>(y) * cp.buf_bytes_per_row;
                    const uint64_t r_tex =
                        cp.tex_va + static_cast<uint64_t>(cp.origin_y + y) * cp.tex_bytes_per_row + x_off;
                    const uint64_t s_row = b2t ? r_buf : r_tex;
                    const uint64_t d_row = b2t ? r_tex : r_buf;
                    uint64_t off = 0ULL;
                    while (off < row_bytes) {
                        const bool use_64 = (((s_row + off) & 7ULL) == 0ULL) &&
                                            (((d_row + off) & 7ULL) == 0ULL) &&
                                            (row_bytes - off >= 8ULL);
                        const uint64_t step = use_64 ? 8ULL : 4ULL;
                        const uint32_t sb = writer.segment_count();
                        st = writer.ensure_budget(8u, n_bos + 2u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        if (!attached_once || writer.segment_count() != sb) {
                            st = attach_refs_for(ci);
                            if (st != NM_EMIT_OK) return st;
                            attached_once = true;
                        }
                        const auto m2m0 = CP_MEM_TO_MEM_0(
                            ._double = use_64, .wait_for_mem_writes = (y == 0u && off == 0ULL));
                        const uint64_t cd = d_row + off;
                        const uint64_t cs = s_row + off;
                        const uint32_t pkt[5] = {
                            static_cast<uint32_t>(m2m0.value),
                            static_cast<uint32_t>(cd & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cd >> 32u) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(cs & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cs >> 32u) & 0xFFFFFFFFu),
                        };
                        st = writer.emit_pkt7(CP_MEM_TO_MEM, pkt, 5u);
                        if (st != NM_EMIT_OK) return st;
                        off += step;
                    }
                }
                st = writer.ensure_budget(4u, 0u, 0u, NM_IB_SEG_CONTAINS_BLIT);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BLIT_GENERATE_MIPMAPS: {
                if (cmd.payload_bytes < sizeof(NmMipmapGenPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmMipmapGenPayload mp{};
                std::memcpy(&mp, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(mp));
                if (mp.layout == NM_LAYOUT_UBWC_4) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }
                if (mp.layout != NM_LAYOUT_LINEAR && mp.layout != NM_LAYOUT_TILED_6_3) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                if (mp.mip_levels < 2u || mp.mip_levels > 15u || mp.array_layers == 0u ||
                    mp.width0 == 0u || mp.height0 == 0u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (mp.base_va == 0ULL || (mp.base_va & 0x3FULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                enum a3xx_color_swap sw{};
                enum adreno_2d_ifmt ifmt{};
                bool srgb = false;
                const enum a6xx_format hw_fmt = map_a830_pixel_format(mp.pixel_format, sw, ifmt, srgb);
                if (hw_fmt == FMT6_NONE) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }
                const bool is_tiled = (mp.layout == NM_LAYOUT_TILED_6_3);
                const enum a6xx_tile_mode mip_tile = is_tiled ? TILE6_3 : TILE6_LINEAR;
                NmA740LinearMipLayout lay{};
                st = is_tiled
                    ? nm_a740_compute_tiled63_mip_layout_ex(
                          mp.width0, mp.height0, mp.pixel_format, mp.mip_levels, mp.array_layers,
                          mp.pitch0, &lay)
                    : nm_a740_compute_linear_mip_layout_ex(
                          mp.width0, mp.height0, mp.pixel_format, mp.mip_levels, mp.array_layers,
                          mp.pitch0, &lay);
                if (st != NM_EMIT_OK) return st;
                const uint32_t layer_stride =
                    mp.layer_size_bytes ? mp.layer_size_bytes : lay.layer_size_bytes;
                enum a3xx_color_swap eff_src_sw = is_tiled ? WZYX : sw;
                const enum a6xx_format tpl_src_fmt =
                    map_a830_a2d_src_fmt(mp.pixel_format, mip_tile, hw_fmt, eff_src_sw);

                for (uint32_t layer = 0u; layer < mp.array_layers; ++layer) {
                    const uint64_t layer_base =
                        mp.base_va + static_cast<uint64_t>(layer) * layer_stride;
                    for (uint32_t lvl = 0u; lvl + 1u < mp.mip_levels; ++lvl) {
                        const uint32_t sw_px = std::max<uint32_t>(1u, mp.width0 >> lvl);
                        const uint32_t sh_px = std::max<uint32_t>(1u, mp.height0 >> lvl);
                        const uint32_t dw_px = std::max<uint32_t>(1u, mp.width0 >> (lvl + 1u));
                        const uint32_t dh_px = std::max<uint32_t>(1u, mp.height0 >> (lvl + 1u));
                        st = writer.ensure_budget(104u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = attach_refs_for(ci);
                        if (st != NM_EMIT_OK) return st;
                        st = emit_a830_a2d_copy_rect(
                            layer_base + lay.level_offset[lvl], sw_px, sh_px, lay.level_pitch[lvl],
                            0u, 0u, sw_px, sh_px, tpl_src_fmt, eff_src_sw, mip_tile, srgb,
                            layer_base + lay.level_offset[lvl + 1u], lay.level_pitch[lvl + 1u],
                            0u, 0u, dw_px, dh_px, hw_fmt, sw, mip_tile, srgb,
                            ifmt, map_a830_a2d_half_precision(mp.pixel_format),
                            map_a830_a2d_output_ifmt(mp.pixel_format), true, false);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_barrier(true, true, true);
                        if (st != NM_EMIT_OK) return st;
                    }
                }
                break;
            }

            case NM_CMD_BARRIER: {
                const bool flush = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_FLUSH) != 0u;
                const bool inv = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE) != 0u;
                st = writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_barrier(flush || !inv, inv || !flush, true);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_WRITE_TIMESTAMP: {
                const uint64_t dst_va = cmd.inline_args[0];
                if (dst_va == 0ULL || (dst_va & 7ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                st = writer.ensure_budget(8u, n_bos + 1u, n_relocs, 0u);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;

                // Critical A8XX difference: CP_ALWAYS_ON_COUNTER moved from 0x0980 (protected
                // NO ACCESS on A830!) to 0x08e7 (REG_A8XX_CP_ALWAYS_ON_COUNTER, read-only).
                const auto r2m0 = CP_REG_TO_MEM_0(
                    .reg = REG_A8XX_CP_ALWAYS_ON_COUNTER,
                    .cnt = 2u,
                    .is_64b = true,
                );
                const uint32_t pkt[3] = {
                    static_cast<uint32_t>(r2m0.value),
                    static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
                };
                st = writer.emit_pkt7(CP_REG_TO_MEM, pkt, 3u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_SIGNAL_FENCE: {
                const uint64_t event_va = cmd.inline_args[0];
                const uint64_t event_val = cmd.inline_args[1];
                if (event_va == 0ULL) {
                    break;
                }
                if ((event_va & 7ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                st = writer.ensure_budget(32u, n_bos + 1u, n_relocs, NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_barrier(true, true, true);
                if (st != NM_EMIT_OK) return st;
                const uint32_t mw_pkt[4] = {
                    static_cast<uint32_t>(event_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((event_va >> 32u) & 0xFFFFFFFFu),
                    static_cast<uint32_t>(event_val & 0xFFFFFFFFu),
                    static_cast<uint32_t>((event_val >> 32u) & 0xFFFFFFFFu),
                };
                st = writer.emit_pkt7(CP_MEM_WRITE, mw_pkt, 4u);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_WAIT_FENCE: {
                const uint64_t event_va = cmd.inline_args[0];
                const uint64_t event_val = cmd.inline_args[1];
                const bool gpu_poll = (cmd.inline_args[2] & 1ULL) != 0ULL;
                if (event_va != 0ULL && (event_va & 7ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                if (event_va != 0ULL && gpu_poll && event_val > UINT32_MAX) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                st = writer.ensure_budget(36u, n_bos + (event_va ? 1u : 0u), n_relocs,
                                          NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                if (event_va != 0ULL && gpu_poll) {
                    const uint32_t wrm[6] = {
                        CP_WAIT_REG_MEM_0_FUNCTION(WRITE_GE) | CP_WAIT_REG_MEM_0_POLL(POLL_MEMORY),
                        static_cast<uint32_t>(event_va & 0xFFFFFFFFu),
                        static_cast<uint32_t>((event_va >> 32u) & 0xFFFFFFFFu),
                        static_cast<uint32_t>(event_val & 0xFFFFFFFFu),
                        0xFFFFFFFFu,
                        16u,
                    };
                    st = writer.emit_pkt7(CP_WAIT_REG_MEM, wrm, 6u);
                    if (st != NM_EMIT_OK) return st;
                }
                st = writer.emit_barrier(true, true, true);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            default:
                return NM_EMIT_ERR_INVALID_COMMAND_OPCODE;
        }
    }

    return writer.finish(out);
}

NmEmitStatus serialize_segmented_batch_to_rd(const SegmentedBatch &batch, uint64_t base_ib_va,
                                             std::vector<uint8_t> &rd_out) {
    if (base_ib_va == 0ULL || (base_ib_va & 0xFFFULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    rd_out.clear();

    // RD_CHIP_ID = 14 (uint64_t 0x44050001 -> Mesa cffdump decodes in A8XX mode!)
    const uint64_t chip_id = NM_ADRENO830_CHIP_ID;
    append_rd_section(rd_out, 14u, &chip_id, sizeof(chip_id));

    // RD_CMD = 2 (ASCII tag)
    const char tag[] = "NativeMetal-pm4-a830";
    append_rd_section(rd_out, 2u, tag, static_cast<uint32_t>(sizeof(tag)));

    uint64_t cur_va = base_ib_va;
    std::vector<std::pair<uint64_t, uint32_t>> cs_entries;
    for (const auto &seg : batch.segments) {
        if (seg.word_count == 0u) continue;
        if (static_cast<uint64_t>(seg.word_offset) + seg.word_count > batch.words.size()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t byte_len = seg.word_count * 4u;
        const uint32_t aligned_len = (byte_len + 4095u) & ~4095u;

        // RD_GPUADDR = 3 (uint32_t lo, uint32_t size, uint32_t hi)
        const uint32_t gpuaddr[3] = {
            static_cast<uint32_t>(cur_va & 0xFFFFFFFFu),
            aligned_len,
            static_cast<uint32_t>((cur_va >> 32u) & 0xFFFFFFFFu),
        };
        append_rd_section(rd_out, 3u, gpuaddr, sizeof(gpuaddr));

        // RD_BUFFER_CONTENTS = 12
        std::vector<uint8_t> bo_data(aligned_len, 0u);
        std::memcpy(bo_data.data(), batch.words.data() + seg.word_offset, byte_len);
        append_rd_section(rd_out, 12u, bo_data.data(), aligned_len);

        cs_entries.emplace_back(cur_va, seg.word_count);
        cur_va += aligned_len;
    }

    // RD_CMDSTREAM_ADDR = 6 (uint32_t lo, uint32_t sizedwords, uint32_t hi)
    for (const auto &[va, dwords] : cs_entries) {
        const uint32_t cs_addr[3] = {
            static_cast<uint32_t>(va & 0xFFFFFFFFu),
            dwords,
            static_cast<uint32_t>((va >> 32u) & 0xFFFFFFFFu),
        };
        append_rd_section(rd_out, 6u, cs_addr, sizeof(cs_addr));
    }
    return NM_EMIT_OK;
}

} // namespace nm::pm4::a830

extern "C" {

static NmEmitStatus emit_a830_c_impl(const uint8_t *batch_bytes, size_t batch_len,
                                     uint64_t expected_as_generation,
                                     const NmPm4EmitConfig *config,
                                     int verify_checksum,
                                     NmPm4SegmentedResult *out_result) {
    if (!batch_bytes || !out_result) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_result, 0, sizeof(*out_result));
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    try {
#endif
        nm::pm4::IbLimits lim{};
        lim.chip_id = NM_ADRENO830_CHIP_ID;
        if (config) {
            if (config->max_dwords_per_ib > 0u) lim.max_dwords_per_ib = config->max_dwords_per_ib;
            if (config->max_bo_refs_per_ib > 0u) lim.max_bo_refs_per_ib = config->max_bo_refs_per_ib;
            if (config->max_relocs_per_ib > 0u) lim.max_relocs_per_ib = config->max_relocs_per_ib;
            if (config->max_segments > 0u) lim.max_segments = config->max_segments;
            lim.skip_reloc_tables = (config->flags & NM_PM4_EMIT_FLAG_NO_RELOC_TABLES) != 0u;
        }
        nm::pm4::SegmentedBatch batch{};
        NmEmitStatus st = nm::pm4::a830::emit_command_batch(
            batch_bytes, batch_len, expected_as_generation, lim, verify_checksum, batch);
        if (st != NM_EMIT_OK) {
            return st;
        }
        return nm::pm4::a830::copy_batch_to_c_result(batch, out_result);
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    } catch (const std::bad_alloc &) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    } catch (...) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
#endif
}

NmEmitStatus nm_pm4_a830_emit_batch(const uint8_t *batch_bytes, size_t batch_len,
                                    uint64_t expected_as_generation,
                                    const NmPm4EmitConfig *config,
                                    NmPm4SegmentedResult *out_result) {
    return emit_a830_c_impl(batch_bytes, batch_len, expected_as_generation, config, 1, out_result);
}

NmEmitStatus nm_pm4_a830_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result) {
    return emit_a830_c_impl(batch_bytes, batch_len, expected_as_generation, config, 0, out_result);
}

NmEmitStatus nm_pm4_a830_write_rd(const NmPm4SegmentedResult *result, uint64_t base_ib_va,
                                  const char *out_path) {
    if (!result || !out_path) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    nm::pm4::SegmentedBatch batch{};
    if (result->word_count > 0u && result->words) {
        batch.words.assign(result->words, result->words + result->word_count);
    }
    if (result->segment_count > 0u && result->segments) {
        batch.segments.assign(result->segments, result->segments + result->segment_count);
    }
    std::vector<uint8_t> rd;
    NmEmitStatus st = nm::pm4::a830::serialize_segmented_batch_to_rd(batch, base_ib_va, rd);
    if (st != NM_EMIT_OK) return st;

    std::FILE *fp = std::fopen(out_path, "wb");
    if (!fp) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const size_t n = std::fwrite(rd.data(), 1u, rd.size(), fp);
    std::fclose(fp);
    return (n == rd.size()) ? NM_EMIT_OK : NM_EMIT_ERR_OUT_OF_CAPACITY;
}

} // extern "C"
