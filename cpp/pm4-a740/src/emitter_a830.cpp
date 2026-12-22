// SPDX-License-Identifier: BSD-2-Clause-Patent
// Independent Adreno 830 (Gen8 / 0x44050001) Compute + 2D Blit + 3D + GMEM + UBWC 5.0 + Present PM4 Emitter.
// Cross-checked against Mesa 6faf5977d56f (tu_cmd_buffer.cc, tu_pipeline.cc, tu_shader.cc,
// tu_clear_blit.cc, tu_query_pool.cc, freedreno_gpu_event.h, freedreno_devices.py) and
// Sm8750Gpu (A830HwInit.h, A830Regs.h, A830SelfTest.cpp).
// Strictly CP_PROTECT-clean and zero shared mutable state with A740/A750.

#include "gen8_ib_writer.hpp"
#include "gmem_a830.hpp"
#include "sysmem_3d_a830.hpp"

#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/descriptors_a830.h"
#include "pm4_a740/ubwc_a830.h"

#include <algorithm>
#include <bit>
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

struct A830PassOqState {
    uint64_t vis_buf_va = 0ULL;
    uint64_t vis_buf_size = 0ULL;
    bool vis_accumulate = false;
    std::vector<NmOqSlotDesc> slots;

    int32_t find_slot(uint64_t offset) const {
        for (size_t i = 0u; i < slots.size(); ++i) {
            if (slots[i].offset == offset) return static_cast<int32_t>(i);
        }
        return -1;
    }
    uint32_t extra_epilogue_dwords() const {
        return 32u + static_cast<uint32_t>(slots.size()) * 24u;
    }
};

struct A830PassState {
    bool pipe_bound = false;
    uint32_t rt_w = 0u;
    uint32_t rt_h = 0u;
    uint32_t samples = 1u;
    bool has_depth_plane = false;
    bool has_stencil_plane = false;
    bool ds_is_s8_only = false;
    bool pass_raster_order_feedback = false;
    bool cur_pipe_reads_fb = false;
    uint32_t cull_mode = NM_CULL_NONE;
    bool front_cw = true;
    uint32_t vs_sideband_cnt = 0u;
    uint32_t vs_dp_offset = 0u;
    uint32_t vs_dp_dwords = 0u;
    bool bin_vfd_active = false;
    uint32_t bin_vfd_attr_count = 0u;
    uint16_t bin_vfd_dst_regid[16]{};
    bool pipe_has_a2c_or_ss = false;
    bool pipe_base_late_z = false;

    uint64_t last_sds_va = 0ULL;
    uint32_t last_sds_dwords = 0u;
    bool last_pipe_valid = false;
    uint32_t last_pipe_off = 0u;
    uint32_t last_pipe_len = 0u;

    bool last_vp_valid = false;
    uint32_t last_vp_off = 0u;
    uint32_t last_vp_len = 0u;

    bool last_vi_valid = false;
    uint32_t last_vi_off = 0u;
    uint32_t last_vi_len = 0u;
    uint32_t last_vi_attr_count = 0u;
    uint16_t last_vi_instanced_mask = 0u;
    NmVertexAttributeDesc last_vi_attrs[16]{};

    bool last_ds_valid = false;
    NmDepthStencilPayload last_ds{};

    bool last_dbias_valid = false;
    uint64_t last_dbias_a0 = 0ULL;
    uint64_t last_dbias_a1 = 0ULL;
    uint64_t last_dbias_a2 = 0ULL;

    bool last_blend_valid = false;
    uint64_t last_blend_a0 = 0ULL;
    uint64_t last_blend_a1 = 0ULL;

    bool last_pf_valid = false;
    uint32_t last_pf_off = 0u;
    uint32_t last_pf_len = 0u;

    bool gfx_bindless_dirty = false;
    bool indirect_wfm_done = false;
    bool last_pr_valid = false;
    bool last_pr_en = false;
    uint32_t last_pr_idx = 0u;
    bool last_vfd_idx_valid = false;
    uint32_t last_vfd_idx_off = 0u;
    bool last_vfd_inst_valid = false;
    uint32_t last_vfd_inst_off = 0u;
    bool last_vs_dp_valid = false;
    uint32_t last_vs_dp_off = 0u;
    uint32_t last_vs_dp_vtx = 0u;
    uint32_t last_vs_dp_inst = 0u;

    // Occlusion query live state inside render pass
    uint32_t oq_mode = NM_VISIBILITY_RESULT_DISABLED;
    uint64_t oq_offset = 0ULL;
    int32_t oq_slot_idx = -1;
    bool oq_hw_open = false;

    // Active post-pass MSAA resolve targets
    uint32_t resolve_mask = 0u;
    NmRenderPassAttachmentDesc resolve_src[8]{};
    NmRenderPassAttachmentDesc resolve_dst[8]{};

    // Phase 4A: GMEM Binning / 3-Slice LRZ state
    bool binning_only = false;
    bool in_gmem_record = false;
    A830LrzState lrz{};

    // OPT-NM1: Framebuffer-fetch SB6_FS_TEX state
    uint32_t fb_tex_desc_off = 0u;
    uint32_t fb_tex_count = 0u;
    std::vector<uint32_t> *fb_load_offsets = nullptr;
};

// OPT-NM1 (Mesa 6faf5977 tu_cmd_buffer.cc:2959-3025): Pack 1..8 non-bindless A8XX_TEX_MEMOBJ
// descriptors into SB6_FS_TEX for Metal [[color(0..7)]] framebuffer fetch.
// - SYSMEM (gmem_plan == nullptr): packs direct LINEAR / TILE6_3 / UBWC 5.0 / MSAA backing.
// - GMEM (gmem_plan != nullptr, single-sample): packs TILE6_2 + WZYX + raw color_gmem_offset[i]
//   (Gen8 TPL1 takes raw GMEM offset without gmem_base, per Mesa tu_cmd_buffer.cc:2996).
bool pack_a830_fb_fetch_descriptors(const NmRenderPassBeginPayload &rp,
                                    const NmA740GmemTilePlan *gmem_plan,
                                    uint32_t fb_fetch_mask,
                                    std::vector<uint32_t> &out_words,
                                    uint32_t &out_num_tex) {
    out_words.clear();
    out_num_tex = 0u;
    if (fb_fetch_mask == 0u || rp.color_count == 0u || rp.reserved > 1u) {
        return false;
    }
    uint32_t num_tex = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((fb_fetch_mask & (1u << i)) != 0u &&
            i < rp.color_count &&
            rp.colors[i].pixel_format != NM_FMT_NONE) {
            num_tex = i + 1u;
        }
    }
    if (num_tex == 0u || num_tex > 8u) {
        return false;
    }
    const uint32_t samples = rp.sample_count ? rp.sample_count : 1u;
    if (gmem_plan && samples > 1u) {
        return false;
    }
    out_words.assign(static_cast<size_t>(num_tex) * NM_A740_BINDLESS_DESC_DWORDS, 0u);
    for (uint32_t i = 0u; i < num_tex; ++i) {
        if ((fb_fetch_mask & (1u << i)) == 0u) continue;
        if (i >= rp.color_count || rp.colors[i].pixel_format == NM_FMT_NONE) continue;
        const auto &att = rp.colors[i];
        NmA740TextureDescParams tp{};
        if (gmem_plan) {
            const uint32_t cpp = gmem_plan->color_cpp[i];
            const uint32_t gmem_pitch = gmem_plan->bin_w * cpp;
            if (cpp == 0u || gmem_pitch == 0u || (gmem_pitch & 0x3Fu) != 0u) {
                return false;
            }
            // Use non-zero aligned placeholder VA so nm_a830_pack_texture_descriptor accepts
            // offset 0; BASE_LO/BASE_HI are overwritten below with raw color_gmem_offset[i].
            tp.gpu_va = 0x1000ULL;
            tp.width = rp.render_width;
            tp.height = rp.render_height;
            tp.depth_or_layers = 1u;
            tp.stride_bytes = gmem_pitch;
            tp.array_pitch_bytes = 0u;
            tp.mip_levels = 1u;
            tp.sample_count = 1u;
            tp.pixel_format = att.pixel_format;
            tp.layout = NM_LAYOUT_LINEAR;
            tp.tex_type = NM_A740_TEX_2D;
        } else {
            tp.gpu_va = att.va;
            tp.width = att.width ? att.width : rp.render_width;
            tp.height = att.height ? att.height : rp.render_height;
            tp.depth_or_layers = 1u;
            tp.stride_bytes = att.stride_bytes;
            tp.array_pitch_bytes = 0u;
            tp.mip_levels = 1u;
            tp.sample_count = samples;
            tp.pixel_format = att.pixel_format;
            tp.layout = att.layout;
            tp.tex_type = (samples > 1u) ? NM_A740_TEX_2D_MS : NM_A740_TEX_2D;
            if (att.layout == NM_LAYOUT_UBWC_4) {
                uint64_t pva = 0ULL, fva = 0ULL;
                NmA830Ubwc5Layout u5{};
                if (nm_a830_resolve_att_ubwc5(&att, samples, &pva, &fva, &u5) != NM_EMIT_OK) {
                    return false;
                }
                tp.gpu_va = pva;
                tp.stride_bytes = u5.pixel_pitch;
                tp.ubwc_flag_va = fva;
                tp.ubwc_flag_pitch = u5.flag_pitch;
                tp.ubwc_flag_array_pitch = u5.flag_layer_size;
                tp.array_pitch_bytes = u5.pixel_layer_size;
            }
        }
        uint32_t *dst = out_words.data() + static_cast<size_t>(i) * NM_A740_BINDLESS_DESC_DWORDS;
        if (nm_a830_pack_texture_descriptor(&tp, dst) != NM_EMIT_OK) {
            return false;
        }
        if (gmem_plan) {
            const uint64_t gva = static_cast<uint64_t>(gmem_plan->color_gmem_offset[i]);
            dst[0] = A8XX_TEX_MEMOBJ_0_BASE_LO(static_cast<uint32_t>(gva & 0xFFFFFFFFULL));
            dst[1] = (dst[1] & ~A8XX_TEX_MEMOBJ_1_BASE_HI__MASK) |
                     A8XX_TEX_MEMOBJ_1_BASE_HI(static_cast<uint32_t>((gva >> 32u) & 0x1FFFFULL));
            dst[3] = (dst[3] & ~A8XX_TEX_MEMOBJ_3_SWAP__MASK) |
                     A8XX_TEX_MEMOBJ_3_SWAP(WZYX);
            if (att.pixel_format == NM_FMT_A1BGR5_UNORM) {
                dst[3] = (dst[3] & ~A8XX_TEX_MEMOBJ_3_FMT__MASK) |
                         A8XX_TEX_MEMOBJ_3_FMT(FMT6_5_5_5_1_UNORM);
            }
            dst[4] = (dst[4] & ~(A8XX_TEX_MEMOBJ_4_TILE_MODE__MASK |
                                 A8XX_TEX_MEMOBJ_4_TILE_ALL |
                                 A8XX_TEX_MEMOBJ_4_FLAG)) |
                     A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_2);
            dst[5] = 0u;
            dst[7] = 0u;
        }
    }
    out_num_tex = num_tex;
    return true;
}

// Validate whether a GMEM render pass can legally demote to Adreno 830 SYSMEM 3D.
bool can_a830_fallback_to_sysmem(const NmRenderPassBeginPayload &rp,
                                 const NmRenderPassAttachmentDesc resolve_colors[8],
                                 uint32_t resolve_mask,
                                 const NmRenderPassAttachmentDesc *sep_stencil_ptr) {
    const uint32_t eff_samples = rp.sample_count ? rp.sample_count : 1u;
    if (eff_samples != 1u && eff_samples != 2u && eff_samples != 4u) return false;
    uint64_t tmp_pva = 0ULL, tmp_fva = 0ULL;
    NmA830Ubwc5Layout tmp_u5{};
    NmA740Tiled63Layout tmp_t63{};
    for (uint32_t i = 0u; i < rp.color_count; ++i) {
        const auto &att = rp.colors[i];
        if (att.pixel_format == NM_FMT_NONE) continue;
        if (att.va == 0ULL || (att.va & 0x3FULL) != 0ULL ||
            att.stride_bytes == 0u || (att.stride_bytes & 0x3Fu) != 0u) {
            return false;
        }
        if (att.layout == NM_LAYOUT_UBWC_4) {
            if (nm_a830_resolve_att_ubwc5(&att, eff_samples, &tmp_pva, &tmp_fva, &tmp_u5) != NM_EMIT_OK) {
                return false;
            }
        } else if (att.layout == NM_LAYOUT_TILED_6_3) {
            if (nm_a740_validate_tiled63_surface(
                    att.va, att.size_bytes, 1u, att.width, att.height,
                    att.stride_bytes, att.pixel_format, eff_samples, 1u, &tmp_t63) != NM_EMIT_OK) {
                return false;
            }
        } else if (att.layout != NM_LAYOUT_LINEAR) {
            return false;
        }
        const bool wants_resolve =
            (att.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        if (wants_resolve) {
            if (eff_samples <= 1u || ((resolve_mask & (1u << i)) == 0u)) return false;
            const auto &res = resolve_colors[i];
            if (res.va == 0ULL || (res.va & 0x3FULL) != 0ULL ||
                res.stride_bytes == 0u || (res.stride_bytes & 0x3Fu) != 0u) {
                return false;
            }
            if (res.layout == NM_LAYOUT_UBWC_4) {
                if (nm_a830_resolve_att_ubwc5(&res, 1u, &tmp_pva, &tmp_fva, &tmp_u5) != NM_EMIT_OK) {
                    return false;
                }
            } else if (res.layout == NM_LAYOUT_TILED_6_3) {
                if (nm_a740_validate_tiled63_surface(
                        res.va, res.size_bytes, 1u, res.width, res.height,
                        res.stride_bytes, res.pixel_format, 1u, 1u, &tmp_t63) != NM_EMIT_OK) {
                    return false;
                }
            } else if (res.layout != NM_LAYOUT_LINEAR) {
                return false;
            }
        }
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
        const bool has_sep = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
        if ((ds.pixel_format != NM_FMT_DEPTH32_FLOAT &&
             ds.pixel_format != NM_FMT_DEPTH16_UNORM &&
             ds.pixel_format != NM_FMT_STENCIL8 &&
             ds.pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
            ds.layout == NM_LAYOUT_LINEAR ||
            (is_s8_only && ds.layout == NM_LAYOUT_UBWC_4)) {
            return false;
        }
        if (ds.va == 0ULL || (ds.va & 0x3FULL) != 0ULL ||
            ds.stride_bytes == 0u || (ds.stride_bytes & 0x3Fu) != 0u) {
            return false;
        }
        if (ds.layout == NM_LAYOUT_UBWC_4) {
            if (nm_a830_resolve_att_ubwc5(&ds, eff_samples, &tmp_pva, &tmp_fva, &tmp_u5) != NM_EMIT_OK) {
                return false;
            }
            if (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                uint64_t st_off = 0ULL;
                NmA740Tiled63Layout s8_lay{};
                if (nm_a830_compute_d32s8_stencil_plane_ubwc5(
                        ds.width, ds.height, eff_samples, &st_off, &s8_lay) != NM_EMIT_OK ||
                    ds.size_bytes < st_off + s8_lay.layer_size) {
                    return false;
                }
            }
        } else if (nm_a740_validate_tiled63_surface(
                       ds.va, ds.size_bytes, 1u, ds.width, ds.height,
                       ds.stride_bytes, ds.pixel_format, eff_samples, 1u, &tmp_t63) != NM_EMIT_OK) {
            return false;
        }
        if (has_sep) {
            if (!sep_stencil_ptr || is_s8_only ||
                (sep_stencil_ptr->pixel_format != NM_FMT_STENCIL8 &&
                 sep_stencil_ptr->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                sep_stencil_ptr->va == 0ULL || (sep_stencil_ptr->va & 0x3FULL) != 0ULL ||
                sep_stencil_ptr->stride_bytes == 0u || (sep_stencil_ptr->stride_bytes & 0x3Fu) != 0u) {
                return false;
            }
            if (sep_stencil_ptr->layout == NM_LAYOUT_UBWC_4) {
                if (sep_stencil_ptr->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8 ||
                    nm_a830_resolve_att_ubwc5(sep_stencil_ptr, eff_samples, &tmp_pva, &tmp_fva, &tmp_u5) != NM_EMIT_OK) {
                    return false;
                }
            } else if (sep_stencil_ptr->layout != NM_LAYOUT_TILED_6_3 ||
                       nm_a740_validate_tiled63_surface(
                           sep_stencil_ptr->va, sep_stencil_ptr->size_bytes, 1u,
                           sep_stencil_ptr->width, sep_stencil_ptr->height,
                           sep_stencil_ptr->stride_bytes, sep_stencil_ptr->pixel_format,
                           eff_samples, 1u, &tmp_t63) != NM_EMIT_OK) {
                return false;
            }
        }
    }
    return true;
}

bool a830_lrz_depth_fmts_compat(uint16_t a, uint16_t b) {
    if (a == b) return true;
    const bool a32 = (a == NM_FMT_DEPTH32_FLOAT || a == NM_FMT_DEPTH32_FLOAT_STENCIL8);
    const bool b32 = (b == NM_FMT_DEPTH32_FLOAT || b == NM_FMT_DEPTH32_FLOAT_STENCIL8);
    return a32 && b32;
}

void a830_lrz_tracker_invalidate(NmPm4LrzTracker *tracker, uint64_t depth_va) {
    if (!tracker || depth_va == 0ULL) return;
    const uint32_t n = std::min<uint32_t>(
        nm_pm4_lrz_active_slots(NM_ADRENO830_CHIP_ID), NM_PM4_LRZ_MAX_SLOTS);
    for (uint32_t i = 0u; i < n; ++i) {
        if (tracker->slots[i].valid && tracker->slots[i].depth_va == depth_va) {
            tracker->slots[i].valid = 0u;
        }
    }
}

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
    uint64_t batch_gmem_emitted = 0ULL;
    uint64_t batch_sysmem_emitted = 0ULL;
    uint64_t batch_msaa_gmem_emitted = 0ULL;
    uint64_t batch_fb_gmem_kept = 0ULL;
    uint64_t batch_fb_sysmem_demoted = 0ULL;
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

    auto attach_refs_to = [&](Gen8IbWriter &dst_writer, uint32_t ci) -> NmEmitStatus {
        const auto &c = commands[ci];
        for (uint32_t r = 0u; r < c.resource_count; ++r) {
            NmEmitStatus s = dst_writer.add_bo_ref(resources[c.resource_start + r].token);
            if (s != NM_EMIT_OK) return s;
        }
        const uint32_t r0 = cmd_reloc_start[ci];
        const uint32_t rc = cmd_reloc_count[ci];
        for (uint32_t k = 0u; k < rc; ++k) {
            NmEmitStatus s = dst_writer.add_reloc(relocs[r0 + k]);
            if (s != NM_EMIT_OK) return s;
        }
        return NM_EMIT_OK;
    };

    auto attach_refs_for = [&](uint32_t ci) -> NmEmitStatus {
        return attach_refs_to(writer, ci);
    };

    auto emit_a830_a2d_solid_rect = [&](uint64_t dst_va, uint32_t dst_pitch,
                                        uint32_t dst_x, uint32_t dst_y,
                                        uint32_t w, uint32_t h,
                                        enum a6xx_format hw_fmt, enum a3xx_color_swap swap,
                                        enum adreno_2d_ifmt ifmt, enum a6xx_tile_mode tile,
                                        bool srgb, bool half_prec,
                                        enum adreno_2d_output_ifmt_type out_ifmt,
                                        const uint32_t clear_dw[4], bool use_scissor,
                                        bool dst_ubwc = false, uint64_t dst_flag_va = 0ULL,
                                        uint32_t dst_flag_pitch_reg = 0u) -> NmEmitStatus {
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
            .flags = dst_ubwc, .srgb = srgb, .samples = MSAA_ONE);
        const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_pitch);
        const uint32_t dst_regs[4] = {
            static_cast<uint32_t>(dst_info.value),
            static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dst_pitch_r.value),
        };
        s = writer.emit_pkt4(dst_info.reg, dst_regs, 4u);
        if (s != NM_EMIT_OK) return s;

        const uint32_t dst_flags[3] = {
            dst_ubwc ? static_cast<uint32_t>(dst_flag_va & 0xFFFFFFFFu) : 0u,
            dst_ubwc ? static_cast<uint32_t>((dst_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
            dst_ubwc ? dst_flag_pitch_reg : 0u,
        };
        s = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flags, 3u);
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
                                       bool filter_bilinear, bool use_scissor,
                                       bool src_ubwc = false, uint64_t src_flag_va = 0ULL,
                                       uint32_t src_tpl_flag_pitch_reg = 0u,
                                       bool dst_ubwc = false, uint64_t dst_flag_va = 0ULL,
                                       uint32_t dst_flag_pitch_reg = 0u,
                                       enum a6xx_rotation hw_rot = ROTATE_0) -> NmEmitStatus {
        const uint32_t marker = pack_a830_set_marker(RM6_BLIT2DSCALE);
        NmEmitStatus s = writer.emit_pkt7(CP_SET_MARKER, &marker, 1u);
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
            .rotate = hw_rot, .color_format = hw_dst_fmt, .scissor = use_scissor,
            .mask = 0xFu, .ifmt = dst_ifmt, .raster_mode = TYPE_TILED));
        if (s != NM_EMIT_OK) return s;
        s = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
            A8XX, .rotate = hw_rot, .color_format = hw_dst_fmt, .scissor = use_scissor,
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
            .color_swap = eff_src_swap, .flags = src_ubwc, .srgb = src_srgb,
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

        const uint32_t src_flags[3] = {
            src_ubwc ? static_cast<uint32_t>(src_flag_va & 0xFFFFFFFFu) : 0u,
            src_ubwc ? static_cast<uint32_t>((src_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
            src_ubwc ? src_tpl_flag_pitch_reg : 0u,
        };
        const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg;
        s = writer.emit_pkt4(src_flag_reg, src_flags, 3u);
        if (s != NM_EMIT_OK) return s;

        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
            .color_format = hw_dst_fmt, .tile_mode = dst_tile, .color_swap = eff_dst_swap,
            .flags = dst_ubwc, .srgb = dst_srgb, .samples = MSAA_ONE);
        const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_pitch);
        const uint32_t dst_regs[4] = {
            static_cast<uint32_t>(dst_info.value),
            static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
            static_cast<uint32_t>(dst_pitch_r.value),
        };
        s = writer.emit_pkt4(dst_info.reg, dst_regs, 4u);
        if (s != NM_EMIT_OK) return s;

        const uint32_t dst_flags[3] = {
            dst_ubwc ? static_cast<uint32_t>(dst_flag_va & 0xFFFFFFFFu) : 0u,
            dst_ubwc ? static_cast<uint32_t>((dst_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
            dst_ubwc ? dst_flag_pitch_reg : 0u,
        };
        s = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flags, 3u);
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

    A830PassState pstate{};
    A830PassOqState pass_oq{};

    auto close_oq_if_open = [&](Gen8IbWriter &dst_writer, A830PassState &ps) -> NmEmitStatus {
        if (!ps.oq_hw_open || ps.oq_slot_idx < 0) return NM_EMIT_OK;
        const uint64_t slot_va =
            limits.oq_scratch_va + static_cast<uint64_t>(ps.oq_slot_idx) * 32ULL;
        NmEmitStatus s = emit_oq_end(dst_writer, slot_va);
        if (s != NM_EMIT_OK) return s;
        ps.oq_hw_open = false;
        return NM_EMIT_OK;
    };

    auto ensure_oq_open_for_draw = [&](Gen8IbWriter &dst_writer, A830PassState &ps) -> NmEmitStatus {
        if (ps.binning_only || ps.oq_slot_idx < 0 || ps.oq_hw_open) return NM_EMIT_OK;
        const uint64_t slot_va =
            limits.oq_scratch_va + static_cast<uint64_t>(ps.oq_slot_idx) * 32ULL;
        NmEmitStatus s = emit_oq_begin(dst_writer, slot_va, false);
        if (s != NM_EMIT_OK) return s;
        ps.oq_hw_open = true;
        return NM_EMIT_OK;
    };

    auto prepare_draw_common = [&](Gen8IbWriter &dst_writer, A830PassState &ps,
                                   uint32_t ci, uint32_t base_budget,
                                   bool record_only) -> NmEmitStatus {
        NmEmitStatus s = NM_EMIT_OK;
        if (!record_only) {
            const uint32_t oq_dw = (!ps.binning_only && ps.oq_slot_idx >= 0 && !ps.oq_hw_open) ? 10u : 0u;
            const uint32_t fb_dw = (!ps.binning_only && (ps.pass_raster_order_feedback || ps.cur_pipe_reads_fb)) ? 16u : 0u;
            const uint32_t bl_dw = ps.gfx_bindless_dirty ? 4u : 0u;
            const uint32_t lrz_dw = (ps.lrz.active && ps.lrz.dirty) ? 16u : 0u;
            s = dst_writer.ensure_budget(
                base_budget + oq_dw + fb_dw + bl_dw + lrz_dw,
                commands[ci].resource_count, cmd_reloc_count[ci],
                NM_IB_SEG_CONTAINS_RENDER_PASS);
            if (s != NM_EMIT_OK) return s;
            s = attach_refs_to(dst_writer, ci);
            if (s != NM_EMIT_OK) return s;
        }
        if (ps.gfx_bindless_dirty) {
            s = emit_graphics_bindless_invalidate(dst_writer);
            if (s != NM_EMIT_OK) return s;
            ps.gfx_bindless_dirty = false;
        }
        if (!record_only && !ps.binning_only &&
            (ps.pass_raster_order_feedback || ps.cur_pipe_reads_fb)) {
            s = dst_writer.emit_sysmem_feedback_barrier();
            if (s != NM_EMIT_OK) return s;
        }
        if (ps.lrz.active || ps.lrz.zmode_dirty) {
            s = emit_a830_lrz_update_for_draw(dst_writer, ps.lrz, ps.last_ds, ps.last_ds_valid);
            if (s != NM_EMIT_OK) return s;
        }
        return ensure_oq_open_for_draw(dst_writer, ps);
    };

    auto emit_render_pass_inner_cmd = [&](Gen8IbWriter &dst_writer, uint32_t idx,
                                          bool record_only, A830PassState &ps) -> NmEmitStatus {
        const auto &c = commands[idx];
        const uint32_t n_new_bo = c.resource_count;
        const uint32_t n_rel = cmd_reloc_count[idx];
        NmEmitStatus rs = NM_EMIT_OK;

        switch (c.opcode) {
            case NM_CMD_NOP:
                return NM_EMIT_OK;

            case NM_CMD_BIND_RENDER_PIPELINE: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmRenderPipelinePayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t sds_va = c.inline_args[2];
                const uint64_t sds_dw_raw = c.inline_args[3];
                const uint64_t bin_sds_dw_raw = c.inline_args[4];
                if ((sds_va != 0ULL || sds_dw_raw != 0ULL) &&
                    (sds_va == 0ULL || (sds_va & 0xFULL) != 0ULL ||
                     sds_dw_raw == 0ULL || sds_dw_raw > 0xFFFFULL)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (bin_sds_dw_raw > 0xFFFFULL || (bin_sds_dw_raw != 0ULL && sds_va == 0ULL)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t sds_dwords = static_cast<uint32_t>(sds_dw_raw);
                const uint32_t inline_bin_sds_dwords = static_cast<uint32_t>(bin_sds_dw_raw);
                const uint64_t inline_bin_sds_va = (sds_va != 0ULL && inline_bin_sds_dwords > 0u)
                    ? (sds_va + static_cast<uint64_t>((sds_dwords + 3u) & ~3u) * 4ULL)
                    : 0ULL;

                const uint8_t *cur_pipe_ptr = batch_bytes + hdr.payload_offset + c.payload_offset;
                const uint32_t off_mrt = static_cast<uint32_t>(sizeof(NmRenderPipelinePayload));
                const uint32_t off_link = off_mrt + static_cast<uint32_t>(sizeof(NmRenderPipelineMrtExtPayload));
                const uint32_t off_ext2 = off_link + static_cast<uint32_t>(sizeof(NmRenderPipelineLinkageExtPayload));
                const uint32_t off_bin = off_ext2 + static_cast<uint32_t>(sizeof(NmRenderPipelineExt2Payload));

                NmRenderPipelineBinningExtPayload bin_ext{};
                const NmRenderPipelineBinningExtPayload *bin_ext_ptr = nullptr;
                if (ps.binning_only &&
                    c.payload_bytes >= off_bin + sizeof(NmRenderPipelineBinningExtPayload)) {
                    std::memcpy(&bin_ext, cur_pipe_ptr + off_bin, sizeof(bin_ext));
                    if (bin_ext.binning_sds_va != 0ULL &&
                        (bin_ext.binning_sds_va & 0xFULL) == 0ULL &&
                        bin_ext.binning_sds_dwords > 0u &&
                        bin_ext.binning_sds_dwords <= 0xFFFFu) {
                        bin_ext_ptr = &bin_ext;
                    }
                }
                NmRenderPipelinePayload rp_pl{};
                std::memcpy(&rp_pl, cur_pipe_ptr, sizeof(rp_pl));
                const bool reads_fb = ((rp_pl.fs_flags >> 8u) & 0xFFu) != 0u;
                // Force inline emission for framebuffer-fetch pipelines so SP_UPDATE_CNTL(.fs_state=1)
                // runs strictly BEFORE CP_LOAD_STATE6_FRAG(SB6_FS_TEX) instead of deferred inside SDS.
                const uint64_t eff_sds_va = (reads_fb && !ps.binning_only)
                    ? 0ULL
                    : (ps.binning_only
                        ? (bin_ext_ptr ? bin_ext_ptr->binning_sds_va : inline_bin_sds_va)
                        : sds_va);
                const uint32_t eff_sds_dwords = (reads_fb && !ps.binning_only)
                    ? 0u
                    : (ps.binning_only
                        ? (bin_ext_ptr ? bin_ext_ptr->binning_sds_dwords : inline_bin_sds_dwords)
                        : sds_dwords);

                if (ps.last_pipe_valid &&
                    c.payload_bytes == ps.last_pipe_len &&
                    ps.last_sds_va == eff_sds_va &&
                    ps.last_sds_dwords == eff_sds_dwords &&
                    std::memcmp(cur_pipe_ptr,
                                batch_bytes + hdr.payload_offset + ps.last_pipe_off,
                                c.payload_bytes) == 0) {
                    if (!record_only) {
                        rs = attach_refs_to(dst_writer, idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return NM_EMIT_OK;
                }

                NmRenderPipelineMrtExtPayload mrt_ext{};
                const NmRenderPipelineMrtExtPayload *mrt_ext_ptr = nullptr;
                NmRenderPipelineLinkageExtPayload link_ext{};
                const NmRenderPipelineLinkageExtPayload *link_ext_ptr = nullptr;
                NmRenderPipelineExt2Payload ext2{};
                const NmRenderPipelineExt2Payload *ext2_ptr = nullptr;
                if (c.payload_bytes >= off_link) {
                    std::memcpy(&mrt_ext, cur_pipe_ptr + off_mrt, sizeof(mrt_ext));
                    mrt_ext_ptr = &mrt_ext;
                }
                if (c.payload_bytes >= off_ext2) {
                    std::memcpy(&link_ext, cur_pipe_ptr + off_link, sizeof(link_ext));
                    link_ext_ptr = &link_ext;
                }
                if (c.payload_bytes >= off_bin) {
                    std::memcpy(&ext2, cur_pipe_ptr + off_ext2, sizeof(ext2));
                    ext2_ptr = &ext2;
                }

                if (!record_only) {
                    const uint32_t pipe_budget =
                        ((eff_sds_va != 0ULL) ? 112u : 460u) + (reads_fb ? 16u : 0u);
                    rs = dst_writer.ensure_budget(pipe_budget, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_to(dst_writer, idx);
                    if (rs != NM_EMIT_OK) return rs;
                }

                if (ps.binning_only) {
                    if (eff_sds_va != 0ULL) {
                        if (ps.last_sds_va != eff_sds_va || ps.last_sds_dwords != eff_sds_dwords) {
                            rs = dst_writer.emit_draw_state_group(0u, eff_sds_va, eff_sds_dwords,
                                                                  /*binning=*/true, /*gmem=*/false,
                                                                  /*sysmem=*/false);
                            if (rs != NM_EMIT_OK) return rs;
                        }
                        rs = emit_render_pipeline_state_binning_dynamic(
                            dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                        if (rs != NM_EMIT_OK) return rs;
                        ps.last_sds_va = eff_sds_va;
                        ps.last_sds_dwords = eff_sds_dwords;
                    } else {
                        if (ps.last_sds_va != 0ULL) {
                            rs = dst_writer.emit_disable_all_draw_states();
                            if (rs != NM_EMIT_OK) return rs;
                            ps.last_sds_va = 0ULL;
                            ps.last_sds_dwords = 0u;
                        }
                        rs = emit_render_pipeline_state_binning_vs_only(
                            dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                } else if (eff_sds_va != 0ULL) {
                    if (ps.last_sds_va != eff_sds_va || ps.last_sds_dwords != eff_sds_dwords) {
                        rs = dst_writer.emit_draw_state_group(0u, eff_sds_va, eff_sds_dwords);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    rs = emit_render_pipeline_state_dynamic(
                        dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                    if (rs != NM_EMIT_OK) return rs;
                    ps.last_sds_va = eff_sds_va;
                    ps.last_sds_dwords = eff_sds_dwords;
                } else {
                    if (ps.last_sds_va != 0ULL) {
                        rs = dst_writer.emit_disable_all_draw_states();
                        if (rs != NM_EMIT_OK) return rs;
                        ps.last_sds_va = 0ULL;
                        ps.last_sds_dwords = 0u;
                    }
                    rs = emit_render_pipeline_state(
                        dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                    if (rs != NM_EMIT_OK) return rs;
                }

                if (ps.ds_is_s8_only) {
                    rs = dst_writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                    rs = dst_writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                    if (!ps.binning_only) {
                        rs = dst_writer.emit_reg32(RB_RENDER_CNTL(
                            A8XX, .fs_disable = false, .raster_mode = TYPE_TILED, .raster_direction = LR_TB));
                        if (rs != NM_EMIT_OK) return rs;
                        rs = dst_writer.emit_reg32(GRAS_SU_RENDER_CNTL(A8XX, .fs_disable = false));
                        if (rs != NM_EMIT_OK) return rs;
                        rs = dst_writer.emit_reg32(SP_RENDER_CNTL(A8XX, .fs_disable = false));
                        if (rs != NM_EMIT_OK) return rs;
                    }
                }

                const auto valid_r = [](uint32_t r) { return r < 0xFCu; };
                const uint32_t pipe_d_reg = mrt_ext_ptr ? mrt_ext_ptr->fs_depth_regid : 0xFCu;
                const uint32_t pipe_m_reg = mrt_ext_ptr ? mrt_ext_ptr->fs_smask_regid : 0xFCu;
                const uint32_t pipe_s_reg = link_ext_ptr ? link_ext_ptr->fs_stencilref_regid : 0xFCu;
                const bool pipe_has_kill =
                    (link_ext_ptr && ((link_ext_ptr->flags & NM_LINK_FLAG_FS_HAS_KILL) != 0u)) ||
                    valid_r(pipe_m_reg);
                const bool pipe_a2c =
                    ext2_ptr && ((ext2_ptr->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u);
                ps.pipe_has_a2c_or_ss =
                    pipe_a2c ||
                    (link_ext_ptr && ((link_ext_ptr->flags & NM_LINK_FLAG_SAMPLE_SHADING) != 0u));
                ps.pipe_base_late_z =
                    ps.ds_is_s8_only ||
                    (link_ext_ptr && ((link_ext_ptr->flags & NM_LINK_FLAG_FORCE_LATE_Z) != 0u)) ||
                    valid_r(pipe_d_reg) || valid_r(pipe_m_reg) || valid_r(pipe_s_reg);
                const bool emitted_late_z = ps.pipe_base_late_z || pipe_has_kill || pipe_a2c;
                if (!ps.binning_only && ps.oq_slot_idx >= 0 && ps.pipe_has_a2c_or_ss && !emitted_late_z) {
                    rs = dst_writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                    rs = dst_writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                }

                if (ps.lrz.active) {
                    const bool logic_op_en =
                        ext2_ptr && ((ext2_ptr->ext2_flags & NM_EXT2_FLAG_LOGIC_OP_ENABLE) != 0u);
                    bool any_blend_or_partial = logic_op_en;
                    bool any_color_write = false;
                    if (mrt_ext_ptr) {
                        for (uint32_t mi = 0u; mi < mrt_ext_ptr->mrt_count && mi < 8u; ++mi) {
                            const auto &m = mrt_ext_ptr->mrts[mi];
                            if (m.pixel_format == NM_FMT_NONE) continue;
                            const uint32_t wm = m.color_write_mask & 0xFu;
                            if (wm != 0u) any_color_write = true;
                            if (m.blend_enable != 0u || wm != 0xFu) any_blend_or_partial = true;
                        }
                    } else if (rp_pl.mrt0_format != NM_FMT_NONE) {
                        const uint32_t wm = rp_pl.color_write_mask & 0xFu;
                        if (wm != 0u) any_color_write = true;
                        if (rp_pl.blend_enable != 0u || wm != 0xFu) any_blend_or_partial = true;
                    }
                    ps.lrz.pipe_force_late_z = ps.pipe_base_late_z;
                    ps.lrz.pipe_fs_kill_fragments = pipe_has_kill;
                    ps.lrz.pipe_alpha_to_coverage = pipe_a2c;
                    ps.lrz.pipe_blend_reads_or_partial = any_blend_or_partial;
                    ps.lrz.pipe_all_color_writes_skipped = !any_color_write;
                    ps.lrz.last_zmode = static_cast<uint32_t>(
                        emitted_late_z ? A6XX_LATE_Z : A6XX_EARLY_Z);
                    ps.lrz.dirty = true;
                    ps.lrz.zmode_dirty = !ps.binning_only && (pipe_has_kill || pipe_a2c);
                }

                if (reads_fb && !ps.binning_only) {
                    if (ps.fb_load_offsets != nullptr) {
                        ps.fb_load_offsets->push_back(dst_writer.word_count());
                    } else if (ps.fb_tex_count > 0u) {
                        rs = dst_writer.emit_fs_tex_indirect_load(ps.fb_tex_desc_off, ps.fb_tex_count);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                }

                ps.pipe_bound = true;
                ps.cur_pipe_reads_fb = reads_fb;
                ps.cull_mode = rp_pl.cull_mode;
                ps.front_cw = (rp_pl.front_facing_cw != 0u);
                ps.vs_sideband_cnt = compute_vs_sideband_cnt(rp_pl);
                ps.vs_dp_offset = bin_ext_ptr
                    ? bin_ext_ptr->binning_vs_dp_offset
                    : (ext2_ptr ? ext2_ptr->vs_driver_param_offset_vec4 : 0u);
                ps.vs_dp_dwords = bin_ext_ptr
                    ? bin_ext_ptr->binning_vs_dp_dwords
                    : (ext2_ptr ? ext2_ptr->vs_driver_param_dwords : 0u);
                if (bin_ext_ptr && bin_ext_ptr->binning_vfd_attr_count > 0u) {
                    ps.bin_vfd_active = true;
                    ps.bin_vfd_attr_count =
                        std::min<uint32_t>(bin_ext_ptr->binning_vfd_attr_count, 16u);
                    std::memcpy(ps.bin_vfd_dst_regid, bin_ext_ptr->binning_vfd_dst_regid,
                                sizeof(ps.bin_vfd_dst_regid));
                } else {
                    ps.bin_vfd_active = false;
                    ps.bin_vfd_attr_count = 0u;
                }
                ps.last_pipe_valid = true;
                ps.last_pipe_off = c.payload_offset;
                ps.last_pipe_len = c.payload_bytes;
                ps.last_dbias_valid = false;
                ps.last_pf_valid = false;
                ps.last_vi_valid = false;
                ps.last_vs_dp_valid = false;
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_VIEWPORT_SCISSOR: {
                if (!dst_writer.in_pass() ||
                    c.payload_bytes < sizeof(NmViewportScissorPayload) ||
                    (c.payload_bytes % sizeof(NmViewportScissorPayload)) != 0u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint8_t *cur_vp_ptr = batch_bytes + hdr.payload_offset + c.payload_offset;
                if (ps.last_vp_valid &&
                    c.payload_bytes == ps.last_vp_len &&
                    std::memcmp(cur_vp_ptr,
                                batch_bytes + hdr.payload_offset + ps.last_vp_off,
                                c.payload_bytes) == 0) {
                    return NM_EMIT_OK;
                }
                const uint32_t count =
                    c.payload_bytes / static_cast<uint32_t>(sizeof(NmViewportScissorPayload));
                if (count == 0u || count > 16u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                NmViewportScissorPayload vps[16]{};
                std::memcpy(vps, cur_vp_ptr, c.payload_bytes);
                if (!record_only) {
                    rs = dst_writer.ensure_budget(32u * count + 16u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_viewports_scissors_state(dst_writer, vps, count, ps.rt_w, ps.rt_h);
                if (rs != NM_EMIT_OK) return rs;
                ps.last_vp_valid = true;
                ps.last_vp_off = c.payload_offset;
                ps.last_vp_len = c.payload_bytes;
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_VERTEX_BUFFERS: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmVertexInputPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint8_t *cur_vi_ptr = batch_bytes + hdr.payload_offset + c.payload_offset;
                if (ps.last_vi_valid &&
                    c.payload_bytes == ps.last_vi_len &&
                    std::memcmp(cur_vi_ptr,
                                batch_bytes + hdr.payload_offset + ps.last_vi_off,
                                c.payload_bytes) == 0) {
                    if (!record_only) {
                        rs = attach_refs_to(dst_writer, idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return NM_EMIT_OK;
                }
                NmVertexInputPayload vi{};
                std::memcpy(&vi, cur_vi_ptr, sizeof(vi));
                if (ps.binning_only && ps.bin_vfd_active) {
                    const uint32_t n_ov = std::min<uint32_t>(vi.attr_count, ps.bin_vfd_attr_count);
                    for (uint32_t i = 0u; i < n_ov; ++i) {
                        vi.attrs[i].dst_regid = ps.bin_vfd_dst_regid[i];
                    }
                }

                bool attrs_same = false;
                uint16_t cur_instanced_mask = 0u;
                if (vi.binding_count <= 16u && vi.attr_count <= 16u) {
                    bool attr_bi_ok = true;
                    for (uint32_t i = 0u; i < vi.attr_count; ++i) {
                        const uint32_t bi = vi.attrs[i].buffer_index;
                        if (bi >= vi.binding_count) {
                            attr_bi_ok = false;
                            break;
                        }
                        if (vi.bindings[bi].step_function != 0u) {
                            cur_instanced_mask |= static_cast<uint16_t>(1u << i);
                        }
                    }
                    if (attr_bi_ok &&
                        ps.last_vi_valid &&
                        vi.attr_count == ps.last_vi_attr_count &&
                        cur_instanced_mask == ps.last_vi_instanced_mask &&
                        (vi.attr_count == 0u ||
                         std::memcmp(vi.attrs, ps.last_vi_attrs,
                                     vi.attr_count * sizeof(NmVertexAttributeDesc)) == 0)) {
                        attrs_same = true;
                    }
                }
                if (!record_only) {
                    const uint32_t budget = attrs_same ? (vi.binding_count * 4u + 4u) : 204u;
                    rs = dst_writer.ensure_budget(budget, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_to(dst_writer, idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = attrs_same ? emit_vertex_input_buffers_only(dst_writer, vi)
                                : emit_vertex_input_state(dst_writer, vi, ps.vs_sideband_cnt);
                if (rs != NM_EMIT_OK) return rs;
                ps.last_vi_valid = true;
                ps.last_vi_off = c.payload_offset;
                ps.last_vi_len = c.payload_bytes;
                if (!attrs_same) {
                    ps.last_vi_attr_count = vi.attr_count;
                    ps.last_vi_instanced_mask = cur_instanced_mask;
                    if (vi.attr_count > 0u) {
                        std::memcpy(ps.last_vi_attrs, vi.attrs,
                                    vi.attr_count * sizeof(NmVertexAttributeDesc));
                    }
                }
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_DEPTH_STENCIL_STATE: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmDepthStencilPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmDepthStencilPayload ds{};
                std::memcpy(&ds, batch_bytes + hdr.payload_offset + c.payload_offset, sizeof(ds));
                if (!ps.has_depth_plane) {
                    ds.depth_test_enable = 0u;
                    ds.depth_write_enable = 0u;
                }
                if (!ps.has_stencil_plane) {
                    ds.stencil_enable = 0u;
                    ds.stencil_front_word = 0u;
                    ds.stencil_back_word = 0u;
                    ds.stencil_read_write_mask = 0u;
                }
                if (ps.last_ds_valid && std::memcmp(&ds, &ps.last_ds, sizeof(ds)) == 0) {
                    return NM_EMIT_OK;
                }
                if (!record_only) {
                    rs = dst_writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_depth_stencil_state(dst_writer, ds);
                if (rs != NM_EMIT_OK) return rs;
                ps.last_ds_valid = true;
                ps.last_ds = ds;
                if (ps.lrz.active) {
                    ps.lrz.dirty = true;
                    ps.lrz.zmode_dirty = !ps.binning_only &&
                        (ps.lrz.pipe_fs_kill_fragments || ps.lrz.pipe_alpha_to_coverage);
                }
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_DEPTH_BIAS: {
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (ps.last_dbias_valid &&
                    ps.last_dbias_a0 == c.inline_args[0] &&
                    ps.last_dbias_a1 == c.inline_args[1] &&
                    ps.last_dbias_a2 == c.inline_args[2]) {
                    return NM_EMIT_OK;
                }
                const uint32_t bias_u = static_cast<uint32_t>(c.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t slope_u = static_cast<uint32_t>(c.inline_args[0] >> 32u);
                const uint32_t clamp_u = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t clip_clamp = static_cast<uint32_t>(c.inline_args[1] >> 32u);
                const uint32_t db_flags = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                float bias{}, slope{}, clamp{};
                std::memcpy(&bias, &bias_u, 4u);
                std::memcpy(&slope, &slope_u, 4u);
                std::memcpy(&clamp, &clamp_u, 4u);
                if ((db_flags & NM_DEPTH_BIAS_FLAG_HAS_CULL_STATE) != 0u) {
                    ps.cull_mode = (db_flags >> NM_DEPTH_BIAS_CULL_SHIFT) & NM_DEPTH_BIAS_CULL_MASK;
                    ps.front_cw = (db_flags & NM_DEPTH_BIAS_FLAG_FRONT_CW) != 0u;
                }
                if (!record_only) {
                    rs = dst_writer.ensure_budget(18u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_depth_bias_state(dst_writer, bias, slope, clamp, clip_clamp, db_flags,
                                           ps.cull_mode, ps.front_cw);
                if (rs != NM_EMIT_OK) return rs;
                ps.last_dbias_valid = true;
                ps.last_dbias_a0 = c.inline_args[0];
                ps.last_dbias_a1 = c.inline_args[1];
                ps.last_dbias_a2 = c.inline_args[2];
                ps.last_pipe_valid = false;
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_BLEND_COLOR: {
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (ps.binning_only) return NM_EMIT_OK;
                if (ps.last_blend_valid &&
                    ps.last_blend_a0 == c.inline_args[0] &&
                    ps.last_blend_a1 == c.inline_args[1]) {
                    return NM_EMIT_OK;
                }
                const uint32_t r_u = static_cast<uint32_t>(c.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t g_u = static_cast<uint32_t>(c.inline_args[0] >> 32u);
                const uint32_t b_u = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t a_u = static_cast<uint32_t>(c.inline_args[1] >> 32u);
                float r{}, g{}, b{}, a{};
                std::memcpy(&r, &r_u, 4u);
                std::memcpy(&g, &g_u, 4u);
                std::memcpy(&b, &b_u, 4u);
                std::memcpy(&a, &a_u, 4u);
                if (!record_only) {
                    rs = dst_writer.ensure_budget(8u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_blend_color_state(dst_writer, r, g, b, a);
                if (rs != NM_EMIT_OK) return rs;
                ps.last_blend_valid = true;
                ps.last_blend_a0 = c.inline_args[0];
                ps.last_blend_a1 = c.inline_args[1];
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_GRAPHICS_BINDLESS: {
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t slot = static_cast<uint32_t>(c.inline_args[0]);
                const uint64_t bl_va = c.inline_args[1];
                if (ps.binning_only && slot == 1u) return NM_EMIT_OK;
                if (!record_only) {
                    rs = dst_writer.ensure_budget(10u, n_new_bo + 1u, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_to(dst_writer, idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_graphics_bindless(dst_writer, slot, bl_va, false);
                if (rs != NM_EMIT_OK) return rs;
                ps.gfx_bindless_dirty = true;
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_FS_PREFETCH: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmFsPrefetchPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (ps.binning_only) return NM_EMIT_OK;
                const uint8_t *pf_ptr = batch_bytes + hdr.payload_offset + c.payload_offset;
                if (ps.last_pf_valid &&
                    c.payload_bytes == ps.last_pf_len &&
                    std::memcmp(pf_ptr,
                                batch_bytes + hdr.payload_offset + ps.last_pf_off,
                                c.payload_bytes) == 0) {
                    return NM_EMIT_OK;
                }
                NmFsPrefetchPayload pf{};
                std::memcpy(&pf, pf_ptr, sizeof(pf));
                if (!record_only) {
                    rs = dst_writer.ensure_budget(16u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_fs_prefetch_state(dst_writer, pf);
                if (rs != NM_EMIT_OK) return rs;
                ps.last_pf_valid = true;
                ps.last_pf_off = c.payload_offset;
                ps.last_pf_len = c.payload_bytes;
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_VISIBILITY_RESULT: {
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (ps.binning_only) return NM_EMIT_OK;
                const uint32_t new_mode = static_cast<uint32_t>(c.inline_args[0] & 0xFFFFFFFFu);
                const uint64_t new_offset = c.inline_args[1];
                if (new_mode > NM_VISIBILITY_RESULT_COUNTING) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (new_mode != NM_VISIBILITY_RESULT_DISABLED) {
                    if (pass_oq.vis_buf_va == 0ULL) return NM_EMIT_ERR_INVALID_ARGUMENT;
                    if ((new_offset & 7ULL) != 0ULL) return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    if (new_offset > pass_oq.vis_buf_size || pass_oq.vis_buf_size - new_offset < 8ULL) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                }
                if (new_mode == ps.oq_mode &&
                    (new_mode == NM_VISIBILITY_RESULT_DISABLED || new_offset == ps.oq_offset)) {
                    return NM_EMIT_OK;
                }
                if (!record_only) {
                    rs = dst_writer.ensure_budget(20u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const bool was_active = (ps.oq_slot_idx >= 0);
                if (ps.oq_hw_open &&
                    (new_mode == NM_VISIBILITY_RESULT_DISABLED || new_offset != ps.oq_offset)) {
                    rs = close_oq_if_open(dst_writer, ps);
                    if (rs != NM_EMIT_OK) return rs;
                }
                int32_t new_slot_idx = -1;
                if (new_mode != NM_VISIBILITY_RESULT_DISABLED) {
                    new_slot_idx = pass_oq.find_slot(new_offset);
                    if (new_slot_idx < 0) return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const bool now_active = (new_slot_idx >= 0);
                ps.oq_mode = new_mode;
                ps.oq_offset = new_offset;
                ps.oq_slot_idx = new_slot_idx;
                if (ps.pipe_bound && ps.pipe_has_a2c_or_ss && !ps.pipe_base_late_z &&
                    now_active != was_active) {
                    const enum a6xx_ztest_mode zm = now_active ? A6XX_LATE_Z : A6XX_EARLY_Z;
                    rs = dst_writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = zm));
                    if (rs != NM_EMIT_OK) return rs;
                    rs = dst_writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = zm));
                    if (rs != NM_EMIT_OK) return rs;
                }
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_GRAPHICS_CONSTANTS: {
                const uint32_t stage = static_cast<uint32_t>(c.inline_args[0]);
                if (stage != 0u && stage != 4u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (ps.binning_only && stage == 4u) return NM_EMIT_OK;
                const uint32_t dst_off = static_cast<uint32_t>(c.inline_args[1]);
                const bool is_indirect =
                    (c.payload_bytes == 0u && c.inline_args[2] != 0ULL && c.inline_args[3] != 0ULL);
                if (is_indirect) {
                    const uint64_t src_va = c.inline_args[2];
                    const uint32_t num_vec4s = static_cast<uint32_t>(c.inline_args[3]);
                    if (!record_only) {
                        rs = dst_writer.ensure_budget(10u, n_new_bo + 1u, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                        if (rs != NM_EMIT_OK) return rs;
                        rs = attach_refs_to(dst_writer, idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return emit_graphics_constants_indirect(dst_writer, stage, dst_off, src_va, num_vec4s);
                }
                if (c.payload_bytes > 0u) {
                    const uint32_t num_vec4s = (c.payload_bytes + 15u) / 16u;
                    const uint32_t dwords = num_vec4s * 4u;
                    if (!record_only) {
                        rs = dst_writer.ensure_budget(10u + dwords, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                        if (rs != NM_EMIT_OK) return rs;
                        rs = attach_refs_to(dst_writer, idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return emit_graphics_constants(
                        dst_writer, stage, dst_off,
                        batch_bytes + hdr.payload_offset + c.payload_offset,
                        c.payload_bytes);
                }
                return NM_EMIT_OK;
            }

            case NM_CMD_SET_SHADER_UBO: {
                const uint32_t stage = static_cast<uint32_t>(c.inline_args[0]);
                if (stage != 0u && stage != 4u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (ps.binning_only && stage == 4u) return NM_EMIT_OK;
                const uint32_t ubo_idx = static_cast<uint32_t>(c.inline_args[1]);
                const uint64_t ubo_va = c.inline_args[2];
                const uint64_t ubo_bytes = c.inline_args[3];
                if (!record_only) {
                    rs = dst_writer.ensure_budget(10u, n_new_bo + 1u, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_to(dst_writer, idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                return emit_shader_ubo_state(dst_writer, stage, ubo_idx, ubo_va, ubo_bytes);
            }

            case NM_CMD_DRAW_PRIMITIVES: {
                if (!dst_writer.in_pass() || !ps.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t prim_type = static_cast<uint32_t>(c.inline_args[0]);
                const uint32_t vstart = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t vcount = static_cast<uint32_t>(c.inline_args[1] >> 32u);
                const uint32_t icount = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t binst = static_cast<uint32_t>(c.inline_args[2] >> 32u);

                rs = prepare_draw_common(dst_writer, ps, idx, 38u, record_only);
                if (rs != NM_EMIT_OK) return rs;

                const bool emit_pr = !ps.last_pr_valid || ps.last_pr_en;
                ps.last_pr_valid = true;
                ps.last_pr_en = false;
                const bool emit_vfd_idx = !ps.last_vfd_idx_valid || ps.last_vfd_idx_off != vstart;
                const bool emit_vfd_inst = !ps.last_vfd_inst_valid || ps.last_vfd_inst_off != binst;
                const bool emit_vs_dp = (ps.vs_dp_dwords > 0u) &&
                    (!ps.last_vs_dp_valid || ps.last_vs_dp_off != ps.vs_dp_offset ||
                     ps.last_vs_dp_vtx != vstart || ps.last_vs_dp_inst != binst);
                ps.last_vfd_idx_valid = true;
                ps.last_vfd_idx_off = vstart;
                ps.last_vfd_inst_valid = true;
                ps.last_vfd_inst_off = binst;
                if (ps.vs_dp_dwords > 0u) {
                    ps.last_vs_dp_valid = true;
                    ps.last_vs_dp_off = ps.vs_dp_offset;
                    ps.last_vs_dp_vtx = vstart;
                    ps.last_vs_dp_inst = binst;
                }
                return emit_draw_primitives(dst_writer, prim_type, vstart, vcount, icount, binst,
                                            ps.vs_dp_offset, ps.vs_dp_dwords, emit_pr,
                                            emit_vfd_idx, emit_vfd_inst, emit_vs_dp);
            }

            case NM_CMD_DRAW_INDEXED_PRIMITIVES: {
                if (!dst_writer.in_pass() || !ps.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t idx_va = c.inline_args[0];
                const uint32_t prim_type = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t idx_type = static_cast<uint32_t>(c.inline_args[1] >> 32u);
                const uint32_t icount = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t inst_cnt = static_cast<uint32_t>(c.inline_args[2] >> 32u);
                const int32_t voff = static_cast<int32_t>(c.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t binst = static_cast<uint32_t>(c.inline_args[3] >> 32u);
                const uint64_t idx_bytes = c.inline_args[4];
                bool pr_enable = true;
                bool pr_has_custom = false;
                uint32_t pr_custom_idx = 0u;
                if (c.payload_bytes > 0u) {
                    if (c.payload_bytes < 8u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                    uint32_t pr_words[2]{};
                    std::memcpy(pr_words, batch_bytes + hdr.payload_offset + c.payload_offset, 8u);
                    pr_enable = (pr_words[0] & NM_PRIM_RESTART_FLAG_DISABLE) == 0u;
                    pr_has_custom = (pr_words[0] & NM_PRIM_RESTART_FLAG_CUSTOM_INDEX) != 0u;
                    pr_custom_idx = pr_words[1];
                }

                rs = prepare_draw_common(dst_writer, ps, idx, 46u, record_only);
                if (rs != NM_EMIT_OK) return rs;

                const bool is_u32 = (idx_type == NM_INDEX_TYPE_UINT32);
                const uint32_t eff_pr_idx = pr_enable
                    ? (pr_has_custom
                           ? (is_u32 ? pr_custom_idx : (pr_custom_idx & 0xFFFFu))
                           : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu))
                    : 0u;
                const bool emit_pr = !ps.last_pr_valid ||
                                     ps.last_pr_en != pr_enable ||
                                     (pr_enable && ps.last_pr_idx != eff_pr_idx);
                ps.last_pr_valid = true;
                ps.last_pr_en = pr_enable;
                if (pr_enable) ps.last_pr_idx = eff_pr_idx;
                const uint32_t voff_u = static_cast<uint32_t>(voff);
                const bool emit_vfd_idx = !ps.last_vfd_idx_valid || ps.last_vfd_idx_off != voff_u;
                const bool emit_vfd_inst = !ps.last_vfd_inst_valid || ps.last_vfd_inst_off != binst;
                const bool emit_vs_dp = (ps.vs_dp_dwords > 0u) &&
                    (!ps.last_vs_dp_valid || ps.last_vs_dp_off != ps.vs_dp_offset ||
                     ps.last_vs_dp_vtx != voff_u || ps.last_vs_dp_inst != binst);
                ps.last_vfd_idx_valid = true;
                ps.last_vfd_idx_off = voff_u;
                ps.last_vfd_inst_valid = true;
                ps.last_vfd_inst_off = binst;
                if (ps.vs_dp_dwords > 0u) {
                    ps.last_vs_dp_valid = true;
                    ps.last_vs_dp_off = ps.vs_dp_offset;
                    ps.last_vs_dp_vtx = voff_u;
                    ps.last_vs_dp_inst = binst;
                }
                return emit_draw_indexed_primitives(
                    dst_writer, prim_type, idx_va, idx_type, icount, inst_cnt, voff, binst, idx_bytes,
                    ps.vs_dp_offset, ps.vs_dp_dwords, pr_enable, pr_has_custom,
                    pr_custom_idx, emit_pr, emit_vfd_idx, emit_vfd_inst, emit_vs_dp);
            }

            case NM_CMD_DRAW_PRIMITIVES_INDIRECT: {
                if (!dst_writer.in_pass() || !ps.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t indirect_va = c.inline_args[0];
                const uint32_t prim_type = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t draw_count = static_cast<uint32_t>(c.inline_args[1] >> 32u);
                const uint32_t stride = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);

                rs = prepare_draw_common(dst_writer, ps, idx, 40u, record_only);
                if (rs != NM_EMIT_OK) return rs;

                const uint32_t dst_off = ps.vs_dp_dwords > 0u ? ps.vs_dp_offset : 0u;
                const bool need_wfm = !ps.indirect_wfm_done;
                ps.indirect_wfm_done = true;
                const bool emit_pr = !ps.last_pr_valid || ps.last_pr_en;
                ps.last_pr_valid = true;
                ps.last_pr_en = false;
                ps.last_vfd_idx_valid = false;
                ps.last_vfd_inst_valid = false;
                ps.last_vs_dp_valid = false;

                return emit_draw_primitives_indirect(
                    dst_writer, prim_type, indirect_va, draw_count, stride, dst_off, need_wfm, emit_pr);
            }

            case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT: {
                if (!dst_writer.in_pass() || !ps.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t idx_va = c.inline_args[0];
                const uint64_t indirect_va = c.inline_args[1];
                const uint32_t prim_type = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t idx_type = static_cast<uint32_t>(c.inline_args[2] >> 32u);
                const uint32_t max_indices = static_cast<uint32_t>(c.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t draw_count = static_cast<uint32_t>(c.inline_args[3] >> 32u);
                const uint32_t stride = static_cast<uint32_t>(c.inline_args[4] & 0xFFFFFFFFu);
                bool pr_enable = true;
                bool pr_has_custom = false;
                uint32_t pr_custom_idx = 0u;
                if (c.payload_bytes > 0u) {
                    if (c.payload_bytes < 8u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                    uint32_t pr_words[2]{};
                    std::memcpy(pr_words, batch_bytes + hdr.payload_offset + c.payload_offset, 8u);
                    pr_enable = (pr_words[0] & NM_PRIM_RESTART_FLAG_DISABLE) == 0u;
                    pr_has_custom = (pr_words[0] & NM_PRIM_RESTART_FLAG_CUSTOM_INDEX) != 0u;
                    pr_custom_idx = pr_words[1];
                }

                rs = prepare_draw_common(dst_writer, ps, idx, 48u, record_only);
                if (rs != NM_EMIT_OK) return rs;

                const uint32_t dst_off = ps.vs_dp_dwords > 0u ? ps.vs_dp_offset : 0u;
                const bool need_wfm = !ps.indirect_wfm_done;
                ps.indirect_wfm_done = true;
                const bool is_u32 = (idx_type == NM_INDEX_TYPE_UINT32);
                const uint32_t eff_pr_idx = pr_enable
                    ? (pr_has_custom
                           ? (is_u32 ? pr_custom_idx : (pr_custom_idx & 0xFFFFu))
                           : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu))
                    : 0u;
                const bool emit_pr = !ps.last_pr_valid ||
                                     ps.last_pr_en != pr_enable ||
                                     (pr_enable && ps.last_pr_idx != eff_pr_idx);
                ps.last_pr_valid = true;
                ps.last_pr_en = pr_enable;
                if (pr_enable) ps.last_pr_idx = eff_pr_idx;
                ps.last_vfd_idx_valid = false;
                ps.last_vfd_inst_valid = false;
                ps.last_vs_dp_valid = false;

                return emit_draw_indexed_primitives_indirect(
                    dst_writer, prim_type, idx_va, idx_type, max_indices, indirect_va,
                    draw_count, stride, dst_off, pr_enable, pr_has_custom, pr_custom_idx,
                    need_wfm, emit_pr);
            }

            case NM_CMD_WAIT_FENCE:
            case NM_CMD_SIGNAL_FENCE: {
                if (!dst_writer.in_pass()) return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
                if (ps.binning_only) {
                    // Never flush/invalidate UCHE inside VSC BINNING_PASS (CP_SET_MODE=1,
                    // VSC_BINNING_START..END) before VSC visibility streams are cleaned out.
                    return NM_EMIT_OK;
                }
                if (c.opcode == NM_CMD_SIGNAL_FENCE && c.inline_args[0] == 0ULL) {
                    return NM_EMIT_OK;
                }
                ps.indirect_wfm_done = false;
                if (!record_only) {
                    rs = dst_writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                return dst_writer.emit_barrier(true, true, !record_only, false);
            }

            case NM_CMD_BARRIER: {
                if (!dst_writer.in_pass()) return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
                if (ps.binning_only) return NM_EMIT_OK;
                ps.indirect_wfm_done = false;
                const bool fb_fetch_only = (c.inline_args[0] == 1ULL && c.inline_args[1] == 0ULL);
                if (!record_only) {
                    rs = dst_writer.ensure_budget(16u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    return dst_writer.emit_sysmem_feedback_barrier();
                }
                if (fb_fetch_only) {
                    return dst_writer.emit_gmem_fb_fetch_barrier();
                }
                return dst_writer.emit_barrier(true, true, false, false);
            }

            default:
                return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_COMMAND_OPCODE);
        }
    };

    for (uint32_t ci = 0u; ci < hdr.command_count; ++ci) {
        const auto &cmd = commands[ci];
        emit_set_current_command(ci, cmd.opcode);
        const uint32_t n_bos = cmd.resource_count;
        const uint32_t n_relocs = cmd_reloc_count[ci];

        switch (cmd.opcode) {
            case NM_CMD_NOP:
                break;

            case NM_CMD_PRESENT_SCANOUT: {
                st = writer.ensure_budget(40u, n_bos + 1u, n_relocs, NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_barrier(true, false, true, false);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            // =========================================================================
            // Phase 3: Adreno 830 Gen8 Sysmem 3D Render Pass & Graphics Commands
            // =========================================================================
            case NM_CMD_BEGIN_PASS: {
                if (writer.in_pass()) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t pass_id = static_cast<uint32_t>(cmd.inline_args[0]);
                const bool unsplittable = (cmd.inline_args[1] != 0ULL) ||
                                          ((cmd.flags & NM_CMD_FLAG_IN_UNSPLITTABLE_PASS) != 0u);
                const bool raster_order_feedback =
                    (cmd.inline_args[2] & NM_BEGIN_PASS_FLAG_RASTER_ORDER_FEEDBACK) != 0ULL;
                const bool oq_vis_accum =
                    (cmd.inline_args[2] & NM_BEGIN_PASS_FLAG_VISIBILITY_ACCUMULATE) != 0ULL;
                const uint64_t oq_vis_va = cmd.inline_args[3];
                const uint64_t oq_vis_bytes = cmd.inline_args[4];

                pstate = A830PassState{};
                pass_oq = A830PassOqState{};

                if (cmd.payload_bytes == 0u) {
                    // Metadata-only pass marker (no render pass payload).
                    st = writer.prepare_segment_for_pass(16u, n_bos, n_relocs, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.begin_pass(pass_id, unsplittable);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }

                if (cmd.payload_bytes < sizeof(NmRenderPassBeginPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmRenderPassBeginPayload rp{};
                std::memcpy(&rp, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(rp));
                if ((rp.render_mode != NM_RENDER_MODE_SYSMEM &&
                     rp.render_mode != NM_RENDER_MODE_GMEM) ||
                    rp.color_count > 8u) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }

                // Parse trailing resolve targets & optional separate stencil attachment.
                NmRenderPassAttachmentDesc resolve_colors[8]{};
                uint32_t resolve_mask = 0u;
                uint32_t cursor = static_cast<uint32_t>(sizeof(NmRenderPassBeginPayload));
                for (uint32_t i = 0u; i < rp.color_count; ++i) {
                    if (rp.colors[i].pixel_format != NM_FMT_NONE &&
                        (rp.colors[i].flags & NM_ATT_FLAG_HAS_RESOLVE_TARGET) != 0u) {
                        if (cmd.payload_bytes < cursor + sizeof(NmRenderPassAttachmentDesc)) {
                            return NM_EMIT_ERR_INVALID_ARGUMENT;
                        }
                        std::memcpy(&resolve_colors[i],
                                    batch_bytes + hdr.payload_offset + cmd.payload_offset + cursor,
                                    sizeof(NmRenderPassAttachmentDesc));
                        cursor += static_cast<uint32_t>(sizeof(NmRenderPassAttachmentDesc));
                        resolve_mask |= (1u << i);
                    }
                }
                NmRenderPassAttachmentDesc sep_stencil{};
                bool has_sep_stencil = false;
                if (rp.has_depth_stencil &&
                    (rp.depth_stencil.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u) {
                    if (cmd.payload_bytes < cursor + sizeof(NmRenderPassAttachmentDesc)) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    std::memcpy(&sep_stencil,
                                batch_bytes + hdr.payload_offset + cmd.payload_offset + cursor,
                                sizeof(NmRenderPassAttachmentDesc));
                    cursor += static_cast<uint32_t>(sizeof(NmRenderPassAttachmentDesc));
                    has_sep_stencil = true;
                }
                const NmRenderPassAttachmentDesc *sep_stencil_ptr =
                    has_sep_stencil ? &sep_stencil : nullptr;

                // Pre-scan Occlusion Query slots when visibilityResultBuffer is bound.
                if (oq_vis_va != 0ULL) {
                    if ((oq_vis_va & 7ULL) != 0ULL) return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    if (oq_vis_bytes < 8ULL || oq_vis_va > UINT64_MAX - oq_vis_bytes) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                    pass_oq.vis_buf_va = oq_vis_va;
                    pass_oq.vis_buf_size = oq_vis_bytes;
                    pass_oq.vis_accumulate = oq_vis_accum;
                    for (uint32_t j = ci + 1u; j < hdr.command_count; ++j) {
                        const auto &oc = commands[j];
                        if (oc.opcode == NM_CMD_BEGIN_PASS) return NM_EMIT_ERR_INVALID_ARGUMENT;
                        if (oc.opcode == NM_CMD_END_PASS) {
                            if (static_cast<uint32_t>(oc.inline_args[0]) != pass_id) {
                                return NM_EMIT_ERR_INVALID_ARGUMENT;
                            }
                            break;
                        }
                        if (oc.opcode == NM_CMD_SET_VISIBILITY_RESULT) {
                            const uint32_t om = static_cast<uint32_t>(oc.inline_args[0] & 0xFFFFFFFFu);
                            const uint64_t ooff = oc.inline_args[1];
                            if (om > NM_VISIBILITY_RESULT_COUNTING) return NM_EMIT_ERR_INVALID_ARGUMENT;
                            if (om != NM_VISIBILITY_RESULT_DISABLED) {
                                if ((ooff & 7ULL) != 0ULL) return NM_EMIT_ERR_INVALID_ALIGNMENT;
                                if (ooff > oq_vis_bytes || oq_vis_bytes - ooff < 8ULL) {
                                    return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                                }
                                const int32_t ex = pass_oq.find_slot(ooff);
                                if (ex >= 0) {
                                    pass_oq.slots[static_cast<size_t>(ex)].mode = om;
                                } else {
                                    pass_oq.slots.push_back(NmOqSlotDesc{ooff, om});
                                }
                            }
                        }
                    }
                    if (!pass_oq.slots.empty()) {
                        if (limits.oq_scratch_va == 0ULL) {
                            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                        }
                        if ((limits.oq_scratch_va & 31ULL) != 0ULL) {
                            return NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        const uint64_t need_oq = static_cast<uint64_t>(pass_oq.slots.size()) * 32ULL;
                        if (need_oq > static_cast<uint64_t>(limits.oq_scratch_bytes) ||
                            limits.oq_scratch_va > UINT64_MAX - need_oq) {
                            return NM_EMIT_ERR_OUT_OF_CAPACITY;
                        }
                    }
                }

                if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                    // Phase 4A + Phase 5: Adreno 830 12 MiB GMEM Binning + HW VSC + 3-Slice LRZ +
                    // OPT-NM1 GMEM FB-fetch + automatic SYSMEM fallback (can_a830_fallback_to_sysmem).
                    const bool sysmem_fallback_ok =
                        can_a830_fallback_to_sysmem(rp, resolve_colors, resolve_mask, sep_stencil_ptr);
                    NmA740GmemTilePlan plan{};
                    st = nm_a830_plan_gmem_tiles_mrt_ex(
                        &rp, resolve_mask ? resolve_colors : nullptr, resolve_mask,
                        sep_stencil_ptr, &plan);
                    if (st != NM_EMIT_OK) {
                        if (st == NM_EMIT_ERR_UNSUPPORTED_FEATURE && sysmem_fallback_ok) {
                            rp.render_mode = NM_RENDER_MODE_SYSMEM;
                        } else {
                            return NM_EMIT_FAIL(st);
                        }
                    }

                    // Find matching NM_CMD_END_PASS and collect pass facts.
                    uint32_t end_ci = hdr.command_count;
                    uint32_t pass_draws = 0u;
                    uint32_t pass_relocs = n_relocs;
                    uint32_t tile_reset_mask = 0u;
                    bool has_general_midpass_barrier = false;
                    uint32_t fb_fetch_barriers = 0u;
                    uint32_t gmem_fb_mask = 0u;
                    bool has_unsafe_mt_op = false;
                    bool has_gmem_unhandled_op = false;
                    std::vector<NmResourceToken> pass_bos;
                    auto add_unique_bo = [&](const NmResourceToken &tok) {
                        if (tok.id == 0ULL) return;
                        for (const auto &ex : pass_bos) {
                            if (ex.id == tok.id && ex.generation == tok.generation) return;
                        }
                        pass_bos.push_back(tok);
                    };
                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                        for (uint32_t r = 0u; r < cmd.resource_count; ++r) {
                            add_unique_bo(resources[cmd.resource_start + r].token);
                        }
                        if (!pass_oq.slots.empty() && limits.oq_scratch_token.id != 0ULL) {
                            add_unique_bo(limits.oq_scratch_token);
                        }

                        for (uint32_t j = ci + 1u; j < hdr.command_count; ++j) {
                            const auto &ic = commands[j];
                            if (ic.opcode == NM_CMD_BEGIN_PASS) {
                                return NM_EMIT_ERR_INVALID_ARGUMENT;
                            }
                            for (uint32_t r = 0u; r < ic.resource_count; ++r) {
                                add_unique_bo(resources[ic.resource_start + r].token);
                            }
                            pass_relocs += cmd_reloc_count[j];
                            if (ic.opcode == NM_CMD_END_PASS) {
                                if (static_cast<uint32_t>(ic.inline_args[0]) != pass_id) {
                                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                                }
                                end_ci = j;
                                break;
                            }
                            switch (ic.opcode) {
                                case NM_CMD_DRAW_PRIMITIVES:
                                case NM_CMD_DRAW_INDEXED_PRIMITIVES:
                                case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
                                case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT:
                                    pass_draws += 1u;
                                    break;
                                case NM_CMD_BIND_RENDER_PIPELINE:
                                    tile_reset_mask |= NM_DYN_RESET_VIEWPORT | NM_DYN_RESET_DEPTH_STENCIL |
                                                       NM_DYN_RESET_DEPTH_BIAS;
                                    if (ic.payload_bytes >= sizeof(NmRenderPipelinePayload)) {
                                        NmRenderPipelinePayload peek{};
                                        std::memcpy(&peek,
                                                    batch_bytes + hdr.payload_offset + ic.payload_offset,
                                                    sizeof(peek));
                                        gmem_fb_mask |= (peek.fs_flags >> 8u) & 0xFFu;
                                    }
                                    break;
                                case NM_CMD_SET_VIEWPORT_SCISSOR:
                                    tile_reset_mask |= NM_DYN_RESET_VIEWPORT;
                                    break;
                                case NM_CMD_SET_DEPTH_STENCIL_STATE:
                                    tile_reset_mask |= NM_DYN_RESET_DEPTH_STENCIL;
                                    break;
                                case NM_CMD_SET_DEPTH_BIAS:
                                    tile_reset_mask |= NM_DYN_RESET_DEPTH_BIAS;
                                    break;
                                case NM_CMD_SET_BLEND_COLOR:
                                    tile_reset_mask |= NM_DYN_RESET_BLEND_COLOR;
                                    break;
                                case NM_CMD_BARRIER:
                                    if (ic.inline_args[0] == 1ULL && ic.inline_args[1] == 0ULL) {
                                        fb_fetch_barriers += 1u;
                                    } else {
                                        has_general_midpass_barrier = true;
                                    }
                                    break;
                                case NM_CMD_WRITE_TIMESTAMP:
                                case NM_CMD_PRESENT_SCANOUT:
                                    has_unsafe_mt_op = true;
                                    has_gmem_unhandled_op = true;
                                    break;
                                case NM_CMD_SIGNAL_FENCE:
                                case NM_CMD_WAIT_FENCE:
                                    has_unsafe_mt_op = true;
                                    if (ic.inline_args[0] != 0ULL) {
                                        has_gmem_unhandled_op = true;
                                    }
                                    break;
                                default:
                                    break;
                            }
                        }
                        if (end_ci == hdr.command_count) {
                            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
                        }
                        if (has_gmem_unhandled_op ||
                            (plan.total_tiles > 1u && (has_general_midpass_barrier || has_unsafe_mt_op))) {
                            if (sysmem_fallback_ok) {
                                rp.render_mode = NM_RENDER_MODE_SYSMEM;
                            } else {
                                return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                            }
                        }
                    }

                    // Lightweight 1..2 draw single-sample color-only persistent-attachment SYSMEM
                    // short-circuit is evaluated AFTER OPT-C pass fusion so consecutive small
                    // passes on the same render target fuse on-chip in 12 MiB GMEM instead of
                    // ping-ponging GMEM <-> SYSMEM across DDR.
                    bool pass_has_uav_writes = false;
                    auto span_has_uav_write = [&](uint32_t b_ci, uint32_t e_ci) -> bool {
                        for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
                            if (commands[j].opcode == NM_CMD_BIND_RENDER_PIPELINE) continue;
                            const uint32_t r0 = cmd_reloc_start[j];
                            const uint32_t rc = cmd_reloc_count[j];
                            for (uint32_t k = 0u; k < rc; ++k) {
                                if ((relocs[r0 + k].access_flags & 2u) != 0u) return true;
                            }
                        }
                        return false;
                    };
                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                        pass_has_uav_writes = span_has_uav_write(ci, end_ci);
                    }

                    struct A830FusedSpan {
                        uint32_t begin_ci = 0u;
                        uint32_t end_ci = 0u;
                        uint32_t pass_id = 0u;
                    };
                    std::vector<A830FusedSpan> fused_spans;
                    uint32_t cur_end_ci = end_ci;
                    bool cur_unsplittable = unsplittable;
                    bool cur_raster_order_feedback = raster_order_feedback;

                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                        fused_spans.push_back({ci, end_ci, pass_id});

                        static const bool sDisableA830PassFusion = []() {
                            const char *e = std::getenv("NATIVE_METAL_DISABLE_PASS_FUSION");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();

                        auto pass_body_has_sync_or_uav_write = [&](uint32_t b_ci, uint32_t e_ci) -> bool {
                            if (commands[b_ci].inline_args[3] != 0ULL) return true;
                            for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
                                const uint16_t op = commands[j].opcode;
                                if (op == NM_CMD_WAIT_FENCE || op == NM_CMD_SIGNAL_FENCE ||
                                    op == NM_CMD_BARRIER || op == NM_CMD_WRITE_TIMESTAMP ||
                                    op == NM_CMD_PRESENT_SCANOUT ||
                                    (op == NM_CMD_SET_VISIBILITY_RESULT &&
                                     commands[j].inline_args[0] != NM_VISIBILITY_RESULT_DISABLED)) {
                                    return true;
                                }
                                if (op == NM_CMD_BIND_RENDER_PIPELINE) continue;
                                const uint32_t r0 = cmd_reloc_start[j];
                                const uint32_t rc = cmd_reloc_count[j];
                                for (uint32_t k = 0u; k < rc; ++k) {
                                    if ((relocs[r0 + k].access_flags & 2u) != 0u) return true;
                                }
                            }
                            return false;
                        };

                        auto pass_body_uses_multi_viewport = [&](uint32_t b_ci, uint32_t e_ci) -> bool {
                            for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
                                const auto &c = commands[j];
                                if (c.opcode == NM_CMD_SET_VIEWPORT_SCISSOR &&
                                    c.payload_bytes >= sizeof(NmViewportScissorPayload)) {
                                    if (c.payload_bytes > sizeof(NmViewportScissorPayload)) return true;
                                    NmViewportScissorPayload vp{};
                                    std::memcpy(&vp, batch_bytes + hdr.payload_offset + c.payload_offset,
                                                sizeof(vp));
                                    if (vp.viewport_index != 0u || vp.viewport_count > 1u) return true;
                                }
                            }
                            return false;
                        };

                        auto collect_target_ranges = [sep_stencil_ptr](
                                                         const NmRenderPassBeginPayload &r,
                                                         const NmRenderPassAttachmentDesc *res_cols,
                                                         uint32_t res_mask,
                                                         std::vector<std::pair<uint64_t, uint64_t>> &out_ranges) -> bool {
                            auto add_att = [&](const NmRenderPassAttachmentDesc &att) -> bool {
                                if (att.va == 0ULL) return true;
                                uint64_t sz = att.size_bytes;
                                if (sz == 0ULL) {
                                    if (att.stride_bytes == 0u || att.height == 0u) return false;
                                    const uint64_t est = static_cast<uint64_t>(att.stride_bytes) *
                                                         static_cast<uint64_t>(att.height);
                                    sz = (est > 4096ULL) ? est : 4096ULL;
                                }
                                const uint64_t end = (UINT64_MAX - att.va < sz) ? UINT64_MAX : (att.va + sz);
                                out_ranges.push_back({att.va, end});
                                return true;
                            };
                            for (uint32_t k = 0u; k < r.color_count; ++k) {
                                if (r.colors[k].pixel_format == NM_FMT_NONE) continue;
                                if (!add_att(r.colors[k])) return false;
                                if (res_cols && (res_mask & (1u << k)) != 0u) {
                                    if (!add_att(res_cols[k])) return false;
                                }
                            }
                            if (r.has_depth_stencil) {
                                if (!add_att(r.depth_stencil)) return false;
                                if ((r.depth_stencil.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u &&
                                    sep_stencil_ptr) {
                                    if (!add_att(*sep_stencil_ptr)) return false;
                                }
                            }
                            return true;
                        };

                        auto range_overlaps_any = [](uint64_t va, uint64_t sz,
                                                     const std::vector<std::pair<uint64_t, uint64_t>> &ranges) -> bool {
                            if (va == 0ULL || sz == 0ULL) return false;
                            const uint64_t end = (UINT64_MAX - va < sz) ? UINT64_MAX : (va + sz);
                            for (const auto &rng : ranges) {
                                if (va < rng.second && rng.first < end) return true;
                            }
                            return false;
                        };

                        auto res_eff_size = [](const NmResourceDescriptor &rd) -> uint64_t {
                            if (rd.gpu_addr.size_bytes > 0ULL) return rd.gpu_addr.size_bytes;
                            if (rd.gpu_addr.va == 0ULL) return 0ULL;
                            const uint64_t est =
                                static_cast<uint64_t>(rd.stride_bytes) * static_cast<uint64_t>(rd.height);
                            return (est > 4096ULL) ? est : 4096ULL;
                        };

                        auto pass_body_overlaps_ranges =
                            [&](uint32_t b_ci, uint32_t e_ci,
                                const std::vector<std::pair<uint64_t, uint64_t>> &ranges) -> bool {
                            if (ranges.empty()) return false;
                            for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
                                const auto &c = commands[j];
                                for (uint32_t r = 0u; r < c.resource_count; ++r) {
                                    const auto &rd = resources[c.resource_start + r];
                                    if (range_overlaps_any(rd.gpu_addr.va, res_eff_size(rd), ranges)) return true;
                                }
                                const uint32_t r0 = cmd_reloc_start[j];
                                const uint32_t rc = cmd_reloc_count[j];
                                for (uint32_t k = 0u; k < rc; ++k) {
                                    const auto &rd = resources[relocs[r0 + k].resource_index];
                                    if (range_overlaps_any(rd.gpu_addr.va, res_eff_size(rd), ranges)) return true;
                                }
                                if (c.opcode == NM_CMD_SET_SHADER_UBO) {
                                    if (range_overlaps_any(c.inline_args[2],
                                                           c.inline_args[3] ? c.inline_args[3] : 1ULL, ranges)) {
                                        return true;
                                    }
                                } else if (c.opcode == NM_CMD_SET_VERTEX_BUFFERS &&
                                           c.payload_bytes >= sizeof(NmVertexInputPayload)) {
                                    NmVertexInputPayload vi{};
                                    std::memcpy(&vi, batch_bytes + hdr.payload_offset + c.payload_offset,
                                                sizeof(vi));
                                    const uint32_t bc = (vi.binding_count <= 16u) ? vi.binding_count : 16u;
                                    for (uint32_t b = 0u; b < bc; ++b) {
                                        if (range_overlaps_any(vi.bindings[b].va, vi.bindings[b].size_bytes,
                                                               ranges)) {
                                            return true;
                                        }
                                    }
                                } else if (c.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES) {
                                    if (range_overlaps_any(c.inline_args[0],
                                                           c.inline_args[4] ? c.inline_args[4] : 1ULL, ranges)) {
                                        return true;
                                    }
                                } else if (c.opcode == NM_CMD_DRAW_PRIMITIVES_INDIRECT) {
                                    if (range_overlaps_any(c.inline_args[0], 16ULL, ranges)) return true;
                                } else if (c.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                                    if (range_overlaps_any(c.inline_args[0], 16ULL, ranges) ||
                                        range_overlaps_any(c.inline_args[1], 20ULL, ranges)) {
                                        return true;
                                    }
                                }
                            }
                            return false;
                        };

                        auto att_geom_eq = [](const NmRenderPassAttachmentDesc &a,
                                              const NmRenderPassAttachmentDesc &b) -> bool {
                            return a.va == b.va && a.size_bytes == b.size_bytes &&
                                   a.width == b.width && a.height == b.height &&
                                   a.stride_bytes == b.stride_bytes &&
                                   a.array_pitch_bytes == b.array_pitch_bytes &&
                                   a.pixel_format == b.pixel_format &&
                                   a.layout == b.layout &&
                                   a.sample_count == b.sample_count;
                        };

                        auto try_merge_a830_gmem_rp = [&](const NmRenderPassBeginPayload &r1, uint32_t rm1,
                                                          const NmRenderPassBeginPayload &r2, uint32_t rm2,
                                                          NmRenderPassBeginPayload &out_rp) -> bool {
                            const uint32_t s1 = r1.sample_count ? r1.sample_count : 1u;
                            const uint32_t s2 = r2.sample_count ? r2.sample_count : 1u;
                            if (r1.render_width != r2.render_width ||
                                r1.render_height != r2.render_height ||
                                s1 != s2 ||
                                r1.reserved != r2.reserved || r1.reserved > 1u ||
                                r1.color_count != r2.color_count ||
                                r1.has_depth_stencil != r2.has_depth_stencil) {
                                return false;
                            }
                            out_rp = r1;
                            out_rp.render_mode = NM_RENDER_MODE_GMEM;
                            bool saw_store_to_load = false;
                            for (uint32_t k = 0u; k < r1.color_count; ++k) {
                                const auto &a1 = r1.colors[k];
                                const auto &a2 = r2.colors[k];
                                if (a1.pixel_format == NM_FMT_NONE && a2.pixel_format == NM_FMT_NONE) continue;
                                if (a1.pixel_format == NM_FMT_NONE || a2.pixel_format == NM_FMT_NONE ||
                                    !att_geom_eq(a1, a2)) {
                                    return false;
                                }
                                if ((rm1 & (1u << k)) != 0u ||
                                    a1.store_action != NM_STORE_ACTION_STORE ||
                                    a2.load_action != NM_LOAD_ACTION_LOAD) {
                                    return false;
                                }
                                saw_store_to_load = true;
                                out_rp.colors[k].store_action = a2.store_action;
                                out_rp.colors[k].flags =
                                    (a1.flags & ~NM_ATT_FLAG_HAS_RESOLVE_TARGET) |
                                    ((rm2 & (1u << k)) ? NM_ATT_FLAG_HAS_RESOLVE_TARGET : 0u);
                            }
                            if (r1.has_depth_stencil) {
                                const auto &d1 = r1.depth_stencil;
                                const auto &d2 = r2.depth_stencil;
                                if (!att_geom_eq(d1, d2) ||
                                    ((d1.flags & ~0x7Fu) != (d2.flags & ~0x7Fu)) ||
                                    (d1.flags & (NM_ATT_FLAG_HAS_RESOLVE_TARGET | NM_ATT_FLAG_HAS_SEPARATE_STENCIL)) != 0u ||
                                    (d2.flags & (NM_ATT_FLAG_HAS_RESOLVE_TARGET | NM_ATT_FLAG_HAS_SEPARATE_STENCIL)) != 0u) {
                                    return false;
                                }
                                if (d1.store_action == NM_STORE_ACTION_STORE &&
                                    d2.load_action == NM_LOAD_ACTION_LOAD) {
                                    saw_store_to_load = true;
                                } else if (!(d1.store_action == NM_STORE_ACTION_DONT_CARE &&
                                             d2.load_action == NM_LOAD_ACTION_DONT_CARE)) {
                                    return false;
                                }
                                if (d1.pixel_format == NM_FMT_STENCIL8 ||
                                    d1.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                                    const uint32_t s_load1 = (d1.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((d1.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                        : d1.load_action;
                                    const uint32_t s_store1 = (d1.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((d1.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                        : d1.store_action;
                                    const uint32_t s_load2 = (d2.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((d2.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                        : d2.load_action;
                                    const uint32_t s_store2 = (d2.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((d2.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                        : d2.store_action;
                                    if (s_store1 == NM_STORE_ACTION_STORE &&
                                        s_load2 == NM_LOAD_ACTION_LOAD) {
                                        saw_store_to_load = true;
                                    } else if (!(s_store1 == NM_STORE_ACTION_DONT_CARE &&
                                                 s_load2 == NM_LOAD_ACTION_DONT_CARE)) {
                                        return false;
                                    }
                                    out_rp.depth_stencil.flags =
                                        (out_rp.depth_stencil.flags & ~0x7Fu) |
                                        NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                                        ((s_load1 & NM_ATT_FLAG_STENCIL_LOAD_MASK) << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                                        ((s_store2 & NM_ATT_FLAG_STENCIL_STORE_MASK) << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
                                }
                                out_rp.depth_stencil.store_action = d2.store_action;
                            }
                            return saw_store_to_load;
                        };

                        // A830 OPT-C Legal Intra-CB GMEM Render Pass Fusion:
                        // Fuse immediately consecutive GMEM passes targeting identical attachments
                        // (P1 STORE -> P2 LOAD) with zero intervening ops, zero syncs/UAV writes,
                        // zero self-feedback/resolve-WAR overlap, exact Metal default state resets
                        // at seams, and strict IB1/BO/reloc budget guards.
                        if (!sDisableA830PassFusion &&
                            cur_end_ci + 1u < hdr.command_count &&
                            commands[cur_end_ci + 1u].opcode == NM_CMD_BEGIN_PASS &&
                            oq_vis_va == 0ULL && pass_oq.slots.empty() &&
                            !pass_body_has_sync_or_uav_write(ci, end_ci) &&
                            !pass_body_uses_multi_viewport(ci, end_ci)) {
                            std::vector<std::pair<uint64_t, uint64_t>> p1_ranges;
                            if (collect_target_ranges(rp, resolve_colors, resolve_mask, p1_ranges) &&
                                !pass_body_overlaps_ranges(ci, end_ci, p1_ranges)) {
                                while (cur_end_ci + 1u < hdr.command_count &&
                                       commands[cur_end_ci + 1u].opcode == NM_CMD_BEGIN_PASS) {
                                    const uint32_t next_ci = cur_end_ci + 1u;
                                    const auto &next_cmd = commands[next_ci];
                                    if (next_cmd.payload_bytes < sizeof(NmRenderPassBeginPayload) ||
                                        next_cmd.inline_args[3] != 0ULL) {
                                        break;
                                    }
                                    const uint32_t next_pid = static_cast<uint32_t>(next_cmd.inline_args[0]);
                                    const bool next_unspl = (next_cmd.inline_args[1] != 0ULL) ||
                                        ((next_cmd.flags & NM_CMD_FLAG_IN_UNSPLITTABLE_PASS) != 0u);
                                    const bool next_rof =
                                        (next_cmd.inline_args[2] & NM_BEGIN_PASS_FLAG_RASTER_ORDER_FEEDBACK) != 0ULL;
                                    NmRenderPassBeginPayload rp2{};
                                    std::memcpy(&rp2,
                                                batch_bytes + hdr.payload_offset + next_cmd.payload_offset,
                                                sizeof(rp2));
                                    if (rp2.render_mode != NM_RENDER_MODE_GMEM || rp2.color_count > 8u) {
                                        break;
                                    }
                                    NmRenderPassAttachmentDesc resolve2[8]{};
                                    uint32_t resolve_mask2 = 0u;
                                    uint32_t rc2 = static_cast<uint32_t>(sizeof(NmRenderPassBeginPayload));
                                    bool res2_ok = true;
                                    for (uint32_t i = 0u; i < rp2.color_count; ++i) {
                                        if (rp2.colors[i].pixel_format != NM_FMT_NONE &&
                                            (rp2.colors[i].flags & NM_ATT_FLAG_HAS_RESOLVE_TARGET) != 0u) {
                                            if (next_cmd.payload_bytes < rc2 + sizeof(NmRenderPassAttachmentDesc)) {
                                                res2_ok = false;
                                                break;
                                            }
                                            std::memcpy(&resolve2[i],
                                                        batch_bytes + hdr.payload_offset + next_cmd.payload_offset + rc2,
                                                        sizeof(NmRenderPassAttachmentDesc));
                                            rc2 += static_cast<uint32_t>(sizeof(NmRenderPassAttachmentDesc));
                                            resolve_mask2 |= (1u << i);
                                        }
                                    }
                                    if (!res2_ok) break;

                                    uint32_t end2 = hdr.command_count;
                                    uint32_t p2_draws = 0u;
                                    uint32_t p2_fb_mask = 0u;
                                    uint32_t p2_reset_mask = 0u;
                                    for (uint32_t j = next_ci + 1u; j < hdr.command_count; ++j) {
                                        const auto &ic = commands[j];
                                        if (ic.opcode == NM_CMD_BEGIN_PASS) {
                                            end2 = hdr.command_count;
                                            break;
                                        }
                                        if (ic.opcode == NM_CMD_END_PASS) {
                                            if (static_cast<uint32_t>(ic.inline_args[0]) == next_pid) {
                                                end2 = j;
                                            }
                                            break;
                                        }
                                        switch (ic.opcode) {
                                            case NM_CMD_DRAW_PRIMITIVES:
                                            case NM_CMD_DRAW_INDEXED_PRIMITIVES:
                                            case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
                                            case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT:
                                                p2_draws += 1u;
                                                break;
                                            case NM_CMD_BIND_RENDER_PIPELINE:
                                                p2_reset_mask |= NM_DYN_RESET_VIEWPORT |
                                                                 NM_DYN_RESET_DEPTH_STENCIL |
                                                                 NM_DYN_RESET_DEPTH_BIAS;
                                                if (ic.payload_bytes >= sizeof(NmRenderPipelinePayload)) {
                                                    NmRenderPipelinePayload peek{};
                                                    std::memcpy(&peek,
                                                                batch_bytes + hdr.payload_offset + ic.payload_offset,
                                                                sizeof(peek));
                                                    p2_fb_mask |= (peek.fs_flags >> 8u) & 0xFFu;
                                                }
                                                break;
                                            case NM_CMD_SET_VIEWPORT_SCISSOR:
                                                p2_reset_mask |= NM_DYN_RESET_VIEWPORT;
                                                break;
                                            case NM_CMD_SET_DEPTH_STENCIL_STATE:
                                                p2_reset_mask |= NM_DYN_RESET_DEPTH_STENCIL;
                                                break;
                                            case NM_CMD_SET_DEPTH_BIAS:
                                                p2_reset_mask |= NM_DYN_RESET_DEPTH_BIAS;
                                                break;
                                            case NM_CMD_SET_BLEND_COLOR:
                                                p2_reset_mask |= NM_DYN_RESET_BLEND_COLOR;
                                                break;
                                            default:
                                                break;
                                        }
                                    }
                                    if (end2 >= hdr.command_count) break;
                                    if (pass_body_has_sync_or_uav_write(next_ci, end2)) break;

                                    NmRenderPassBeginPayload cand_rp{};
                                    if (!try_merge_a830_gmem_rp(rp, resolve_mask, rp2, resolve_mask2, cand_rp)) {
                                        break;
                                    }

                                    std::vector<std::pair<uint64_t, uint64_t>> cand_ranges;
                                    if (!collect_target_ranges(cand_rp, resolve2, resolve_mask2, cand_ranges) ||
                                        pass_body_overlaps_ranges(next_ci, end2, cand_ranges)) {
                                        break;
                                    }
                                    bool prev_overlaps_res2 = false;
                                    if (resolve_mask2 != 0u) {
                                        std::vector<std::pair<uint64_t, uint64_t>> res2_ranges;
                                        for (uint32_t k = 0u; k < cand_rp.color_count; ++k) {
                                            if ((resolve_mask2 & (1u << k)) != 0u && resolve2[k].va != 0ULL) {
                                                const uint64_t v = resolve2[k].va;
                                                uint64_t s = resolve2[k].size_bytes;
                                                if (s == 0ULL) {
                                                    if (resolve2[k].stride_bytes == 0u || resolve2[k].height == 0u) {
                                                        prev_overlaps_res2 = true;
                                                        break;
                                                    }
                                                    const uint64_t est =
                                                        static_cast<uint64_t>(resolve2[k].stride_bytes) *
                                                        static_cast<uint64_t>(resolve2[k].height);
                                                    s = (est > 4096ULL) ? est : 4096ULL;
                                                }
                                                res2_ranges.push_back({v, (UINT64_MAX - v < s) ? UINT64_MAX : (v + s)});
                                            }
                                        }
                                        if (!prev_overlaps_res2) {
                                            for (const auto &sp : fused_spans) {
                                                if (pass_body_overlaps_ranges(sp.begin_ci, sp.end_ci, res2_ranges)) {
                                                    prev_overlaps_res2 = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if (prev_overlaps_res2) break;

                                    NmA740GmemTilePlan cand_plan{};
                                    if (nm_a830_plan_gmem_tiles_mrt_ex(
                                            &cand_rp, resolve_mask2 ? resolve2 : nullptr, resolve_mask2,
                                            sep_stencil_ptr, &cand_plan) != NM_EMIT_OK) {
                                        break;
                                    }

                                    const uint32_t cand_fb_mask = gmem_fb_mask | p2_fb_mask;
                                    if (cand_fb_mask != 0u) {
                                        std::vector<uint32_t> tmp_fb_words;
                                        uint32_t tmp_fb_cnt = 0u;
                                        if (!pack_a830_fb_fetch_descriptors(
                                                cand_rp, &cand_plan, cand_fb_mask, tmp_fb_words, tmp_fb_cnt)) {
                                            break;
                                        }
                                    }

                                    std::vector<NmResourceToken> cand_bos = pass_bos;
                                    uint32_t cand_relocs = pass_relocs;
                                    auto add_cand_bo = [&](const NmResourceToken &tok) {
                                        if (tok.id == 0ULL) return;
                                        for (const auto &ex : cand_bos) {
                                            if (ex.id == tok.id && ex.generation == tok.generation) return;
                                        }
                                        cand_bos.push_back(tok);
                                    };
                                    for (uint32_t j = next_ci; j <= end2; ++j) {
                                        for (uint32_t r = 0u; r < commands[j].resource_count; ++r) {
                                            add_cand_bo(resources[commands[j].resource_start + r].token);
                                        }
                                        cand_relocs += cmd_reloc_count[j];
                                    }
                                    if (!limits.skip_reloc_tables &&
                                        (cand_bos.size() > limits.max_bo_refs_per_ib ||
                                         cand_relocs > limits.max_relocs_per_ib)) {
                                        break;
                                    }

                                    // Conservative IB1/IB2 budget guard so fusion NEVER forces a GMEM->SYSMEM
                                    // downgrade: account for cp_blit stores/resolves, VSC binning body, and
                                    // inline body words across all fused spans.
                                    uint64_t total_body_cmds = 0ULL;
                                    for (const auto &sp : fused_spans) {
                                        total_body_cmds += (sp.end_ci - sp.begin_ci);
                                    }
                                    total_body_cmds += (end2 - next_ci);
                                    const uint32_t cand_atts =
                                        cand_rp.color_count + (cand_rp.has_depth_stencil ? 2u : 0u);
                                    const uint64_t cand_body_est =
                                        (limits.enable_gmem_ib2 && cand_plan.total_tiles > 1u && cand_fb_mask == 0u)
                                            ? 4ULL
                                            : (total_body_cmds * 64ULL + static_cast<uint64_t>(fused_spans.size()) * 96ULL);
                                    const uint64_t cand_vsc_est =
                                        (limits.enable_gmem_ib2 || cand_plan.total_tiles <= 1u)
                                            ? 224ULL
                                            : (224ULL + total_body_cmds * 48ULL);
                                    const uint64_t cand_cp_blit_est =
                                        96ULL * static_cast<uint64_t>(cand_rp.color_count);
                                    const uint64_t cand_est =
                                        1100ULL + cand_vsc_est +
                                        static_cast<uint64_t>(cand_plan.total_tiles) *
                                            (260ULL + 120ULL * cand_atts + cand_cp_blit_est + cand_body_est);
                                    if (cand_est + 512ULL > limits.max_dwords_per_ib) {
                                        break;
                                    }

                                    // Accept A830 OPT-C fusion!
                                    rp = cand_rp;
                                    plan = cand_plan;
                                    for (uint32_t k = 0u; k < 8u; ++k) {
                                        resolve_colors[k] = resolve2[k];
                                    }
                                    resolve_mask = resolve_mask2;
                                    gmem_fb_mask = cand_fb_mask;
                                    pass_draws += p2_draws;
                                    tile_reset_mask |= p2_reset_mask;
                                    pass_bos = std::move(cand_bos);
                                    pass_relocs = cand_relocs;
                                    cur_unsplittable = cur_unsplittable || next_unspl;
                                    cur_raster_order_feedback = cur_raster_order_feedback || next_rof;
                                    fused_spans.push_back({next_ci, end2, next_pid});
                                    cur_end_ci = end2;
                                    if (pass_body_uses_multi_viewport(next_ci, end2)) {
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    // Lightweight 1..2 draw single-sample color-only persistent-attachment SYSMEM
                    // short-circuit (ONLY for unfused standalone passes; never undo an OPT-C chain!).
                    if (rp.render_mode == NM_RENDER_MODE_GMEM &&
                        fused_spans.size() == 1u &&
                        !limits.prefer_gmem_1x &&
                        sysmem_fallback_ok &&
                        !rp.has_depth_stencil &&
                        (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                        !cur_raster_order_feedback &&
                        gmem_fb_mask == 0u &&
                        fb_fetch_barriers == 0u &&
                        !has_general_midpass_barrier &&
                        pass_oq.slots.empty() &&
                        plan.total_tiles > 1u &&
                        pass_draws > 0u && pass_draws <= 2u) {
                        bool any_clear_or_transient = false;
                        for (uint32_t i = 0u; i < rp.color_count && !any_clear_or_transient; ++i) {
                            const auto &att = rp.colors[i];
                            if (att.pixel_format == NM_FMT_NONE) continue;
                            if (att.va == 0ULL ||
                                att.load_action == NM_LOAD_ACTION_CLEAR ||
                                att.store_action == NM_STORE_ACTION_DONT_CARE) {
                                any_clear_or_transient = true;
                            }
                        }
                        if (!any_clear_or_transient) {
                            rp.render_mode = NM_RENDER_MODE_SYSMEM;
                        }
                    }

                    std::vector<uint32_t> gmem_fb_desc_words;
                    uint32_t gmem_fb_tex_count = 0u;
                    if (rp.render_mode == NM_RENDER_MODE_GMEM && gmem_fb_mask != 0u) {
                        if (!pack_a830_fb_fetch_descriptors(rp, &plan, gmem_fb_mask,
                                                            gmem_fb_desc_words, gmem_fb_tex_count)) {
                            if (sysmem_fallback_ok && fused_spans.size() == 1u) {
                                rp.render_mode = NM_RENDER_MODE_SYSMEM;
                                batch_fb_sysmem_demoted += 1ULL;
                            } else {
                                return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                            }
                        } else {
                            batch_fb_gmem_kept += 1ULL;
                        }
                    }

                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {

                    // Compute A830 GmemScissorClip: tighten LOAD/STORE resolve rects and skip
                    // non-intersecting GMEM tiles whenever every stored attachment uses LOAD and
                    // all draws are bounded by explicit single-viewport scissors (works for both
                    // normal GMEM and OPT-NM1 FB-fetch Liquid Glass passes!).
                    struct A830GmemScissorClip {
                        bool active = false;
                        A830GmemClipRect rect{};
                        uint32_t tiles = 0u;
                    };
                    auto compute_a830_gmem_scissor_clip = [&]() -> A830GmemScissorClip {
                        A830GmemScissorClip out{};
                        static const bool sDisableScissorClip = []() {
                            const char *e = std::getenv("NATIVE_METAL_DISABLE_GMEM_SCISSOR_CLIP");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();
                        if (sDisableScissorClip || resolve_mask != 0u || rp.reserved > 1u ||
                            rp.render_width == 0u || rp.render_height == 0u ||
                            has_unsafe_mt_op || pass_has_uav_writes || !pass_oq.slots.empty()) {
                            return out;
                        }
                        const uint32_t samples = rp.sample_count ? rp.sample_count : 1u;
                        uint32_t align_w = NM_A830_GMEM_ALIGN_W;
                        uint32_t align_h = NM_A830_GMEM_ALIGN_H;
                        auto check_att = [&](const NmRenderPassAttachmentDesc &att, uint32_t load_act,
                                             uint32_t store_act) -> bool {
                            const bool loads = (load_act == NM_LOAD_ACTION_LOAD);
                            if (store_act != NM_STORE_ACTION_DONT_CARE && !loads) return false;
                            if ((loads || store_act != NM_STORE_ACTION_DONT_CARE) &&
                                att.layout == NM_LAYOUT_UBWC_4 && att.va != 0ULL) {
                                NmA830Ubwc5Layout u5{};
                                uint64_t pva = 0ULL, fva = 0ULL;
                                if (nm_a830_resolve_att_ubwc5(&att, samples, &pva, &fva, &u5) != NM_EMIT_OK ||
                                    u5.block_width == 0u || u5.block_height == 0u ||
                                    (u5.block_width & (u5.block_width - 1u)) != 0u ||
                                    (u5.block_height & (u5.block_height - 1u)) != 0u) {
                                    return false;
                                }
                                align_w = std::max(align_w, u5.block_width);
                                align_h = std::max(align_h, u5.block_height);
                            }
                            return true;
                        };
                        for (uint32_t k = 0u; k < rp.color_count; ++k) {
                            const auto &att = rp.colors[k];
                            if (att.pixel_format == NM_FMT_NONE) continue;
                            if (!check_att(att, att.load_action, att.store_action)) return out;
                        }
                        if (rp.has_depth_stencil) {
                            const auto &ds = rp.depth_stencil;
                            const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
                            const bool has_sep = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
                            if (!is_s8_only && !check_att(ds, ds.load_action, ds.store_action)) return out;
                            if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep) {
                                const auto &st_att = (has_sep && sep_stencil_ptr) ? *sep_stencil_ptr : ds;
                                const bool has_s = (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) != 0u;
                                const uint32_t s_load = has_s
                                    ? ((ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                    : ds.load_action;
                                const uint32_t s_store = has_s
                                    ? ((ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                    : ds.store_action;
                                if (!check_att(st_att, s_load, s_store)) return out;
                            }
                        }
                        uint32_t ux0 = rp.render_width, uy0 = rp.render_height, ux1 = 0u, uy1 = 0u;
                        uint32_t draws = 0u;
                        for (const auto &sp : fused_spans) {
                            bool sc_valid = false;
                            uint32_t sx0 = 0u, sy0 = 0u, sx1 = 0u, sy1 = 0u;
                            for (uint32_t j = sp.begin_ci + 1u; j < sp.end_ci; ++j) {
                                const auto &c = commands[j];
                                switch (c.opcode) {
                                    case NM_CMD_SET_VIEWPORT_SCISSOR: {
                                        if (c.payload_bytes != sizeof(NmViewportScissorPayload)) return out;
                                        NmViewportScissorPayload vp{};
                                        std::memcpy(&vp, batch_bytes + hdr.payload_offset + c.payload_offset,
                                                    sizeof(vp));
                                        if (vp.viewport_index != 0u || vp.viewport_count > 1u) return out;
                                        const uint64_t ex = static_cast<uint64_t>(vp.scissor_x) + vp.scissor_w;
                                        const uint64_t ey = static_cast<uint64_t>(vp.scissor_y) + vp.scissor_h;
                                        sx0 = std::min(vp.scissor_x, rp.render_width);
                                        sy0 = std::min(vp.scissor_y, rp.render_height);
                                        sx1 = static_cast<uint32_t>(std::min<uint64_t>(ex, rp.render_width));
                                        sy1 = static_cast<uint32_t>(std::min<uint64_t>(ey, rp.render_height));
                                        sc_valid = true;
                                        break;
                                    }
                                    case NM_CMD_BIND_RENDER_PIPELINE: {
                                        const uint32_t off_link = static_cast<uint32_t>(
                                            sizeof(NmRenderPipelinePayload) + sizeof(NmRenderPipelineMrtExtPayload));
                                        if (c.payload_bytes >= off_link + sizeof(NmRenderPipelineLinkageExtPayload)) {
                                            NmRenderPipelineLinkageExtPayload link{};
                                            std::memcpy(&link,
                                                        batch_bytes + hdr.payload_offset + c.payload_offset + off_link,
                                                        sizeof(link));
                                            if (link.viewport_loc < 255u) return out;
                                        }
                                        break;
                                    }
                                    case NM_CMD_DRAW_PRIMITIVES:
                                    case NM_CMD_DRAW_INDEXED_PRIMITIVES:
                                    case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
                                    case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT:
                                        if (!sc_valid) return out;
                                        draws += 1u;
                                        if (sx0 < sx1 && sy0 < sy1) {
                                            ux0 = std::min(ux0, sx0);
                                            uy0 = std::min(uy0, sy0);
                                            ux1 = std::max(ux1, sx1);
                                            uy1 = std::max(uy1, sy1);
                                        }
                                        break;
                                    case NM_CMD_NOP:
                                    case NM_CMD_SET_VERTEX_BUFFERS:
                                    case NM_CMD_SET_DEPTH_STENCIL_STATE:
                                    case NM_CMD_SET_DEPTH_BIAS:
                                    case NM_CMD_SET_VISIBILITY_RESULT:
                                    case NM_CMD_SET_BLEND_COLOR:
                                    case NM_CMD_SET_GRAPHICS_CONSTANTS:
                                    case NM_CMD_SET_GRAPHICS_BINDLESS:
                                    case NM_CMD_SET_SHADER_UBO:
                                    case NM_CMD_SET_FS_PREFETCH:
                                    case NM_CMD_WAIT_FENCE:
                                    case NM_CMD_SIGNAL_FENCE:
                                    case NM_CMD_BARRIER:
                                        break;
                                    default:
                                        return out;
                                }
                            }
                        }
                        if (draws == 0u || ux0 >= ux1 || uy0 >= uy1) return out;
                        out.rect.x0 = ux0 & ~(align_w - 1u);
                        out.rect.y0 = uy0 & ~(align_h - 1u);
                        out.rect.x1 = std::min((ux1 + align_w - 1u) & ~(align_w - 1u), plan.resolve_w_aligned);
                        out.rect.y1 = std::min((uy1 + align_h - 1u) & ~(align_h - 1u), plan.resolve_h_aligned);
                        if (out.rect.x0 >= out.rect.x1 || out.rect.y0 >= out.rect.y1) return out;
                        // Only activate clip when it actually narrows the resolve rect or skips tiles.
                        if (out.rect.x0 == 0u && out.rect.y0 == 0u &&
                            out.rect.x1 == plan.resolve_w_aligned &&
                            out.rect.y1 == plan.resolve_h_aligned) {
                            return out;
                        }
                        out.active = true;
                        for (uint32_t ty = 0u; ty < plan.tile_count_y; ++ty) {
                            for (uint32_t tx = 0u; tx < plan.tile_count_x; ++tx) {
                                if (a830_gmem_tile_hits_clip(plan, out.rect, tx, ty)) out.tiles += 1u;
                            }
                        }
                        if (out.tiles == 0u) out.active = false;
                        return out;
                    };
                    const A830GmemScissorClip scissor_clip = compute_a830_gmem_scissor_clip();
                    const uint32_t gmem_active_tiles =
                        scissor_clip.active ? scissor_clip.tiles : plan.total_tiles;

                    // Determine per-tile A2D store_cp_blit / cp_blit_resolve usage.
                    bool any_cp_blit_store = false;
                    bool any_cp_blit_resolve = false;
                    for (uint32_t i = 0u; i < rp.color_count; ++i) {
                        const auto &att = rp.colors[i];
                        if (att.pixel_format == NM_FMT_NONE) continue;
                        if ((att.store_action == NM_STORE_ACTION_STORE ||
                             att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) &&
                            nm_a830_gmem_color_store_uses_cp_blit(&att, rp.sample_count,
                                                                  rp.render_width, rp.render_height) != 0) {
                            any_cp_blit_store = true;
                        }
                        if ((att.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                             att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) &&
                            (resolve_mask & (1u << i)) != 0u) {
                            const auto &res = resolve_colors[i];
                            const bool unaligned_spill =
                                ((plan.resolve_w_aligned > rp.render_width) && (res.width > rp.render_width)) ||
                                ((plan.resolve_h_aligned > rp.render_height) && (res.height > rp.render_height));
                            if (unaligned_spill || !nm_a830_gmem_blit_can_resolve(res.pixel_format)) {
                                any_cp_blit_resolve = true;
                            } else if (res.layout == NM_LAYOUT_LINEAR) {
                                const uint64_t cpp = a830_pixel_format_bpp(res.pixel_format);
                                if (!(res.stride_bytes >= static_cast<uint64_t>(plan.resolve_w_aligned) * cpp &&
                                      res.size_bytes >= static_cast<uint64_t>(res.stride_bytes) * plan.resolve_h_aligned)) {
                                    any_cp_blit_resolve = true;
                                }
                            }
                        }
                    }
                    const bool emit_a2d_scissor = any_cp_blit_store || any_cp_blit_resolve;

                    // Determine A830 3-slice LRZ eligibility (intra-pass CLEAR or cross-pass tracker).
                    bool lrz_eligible = false;
                    bool lrz_is_reuse = false;
                    uint64_t lrz_va = 0ULL;
                    uint32_t lrz_bytes = 0u;
                    uint32_t lrz_saved_clear_bits = 0x3F800000u;
                    uint8_t lrz_init_prev_dir = 0u;
                    bool lrz_init_disable_write = false;
                    bool lrz_init_color_z = false;
                    int32_t lrz_tracker_slot = -1;

                    if (rp.has_depth_stencil && rp.depth_stencil.pixel_format != NM_FMT_STENCIL8 &&
                        rp.reserved <= 1u) {
                        const auto &ds = rp.depth_stencil;
                        const uint32_t samples = rp.sample_count ? rp.sample_count : 1u;
                        NmA830LrzLayout lrz_lay{};
                        // Binning-pass LRZ populates depth from all draws in the pass (including draws
                        // after an occlusion-query draw), which would early-reject earlier OQ draws during
                        // tile replay and under-count ZPASS_DONE. Disable LRZ whenever OQ is active in the pass.
                        if (pass_oq.slots.empty() &&
                            nm_a830_compute_lrz_layout(rp.render_width, rp.render_height, samples, 1u, &lrz_lay) == NM_EMIT_OK &&
                            lrz_lay.fc_fully_covered != 0u) {
                            if (limits.lrz_tracker != nullptr &&
                                limits.lrz_tracker->slot_bytes >= lrz_lay.lrz_total_size) {
                                auto *tr = limits.lrz_tracker;
                                const uint32_t nslots = std::min<uint32_t>(
                                    nm_pm4_lrz_active_slots(NM_ADRENO830_CHIP_ID), NM_PM4_LRZ_MAX_SLOTS);
                                if (ds.load_action == NM_LOAD_ACTION_LOAD &&
                                    (tr->flags & NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS) == 0u &&
                                    ds.va != 0ULL) {
                                    for (uint32_t si = 0u; si < nslots; ++si) {
                                        const auto &sl = tr->slots[si];
                                        if (sl.valid && sl.depth_va == ds.va &&
                                            sl.lrz_buf_va != 0ULL &&
                                            sl.width == rp.render_width && sl.height == rp.render_height &&
                                            a830_lrz_depth_fmts_compat(
                                                static_cast<uint16_t>(sl.pixel_format), ds.pixel_format)) {
                                            lrz_eligible = true;
                                            lrz_is_reuse = true;
                                            lrz_va = sl.lrz_buf_va;
                                            lrz_bytes = tr->slot_bytes;
                                            lrz_saved_clear_bits = sl.clear_depth_bits;
                                            lrz_init_prev_dir = sl.prev_dir;
                                            lrz_init_disable_write = (sl.disable_write_for_rp != 0u);
                                            lrz_init_color_z = (sl.color_written_with_z_test != 0u);
                                            lrz_tracker_slot = static_cast<int32_t>(si);
                                            break;
                                        }
                                    }
                                } else if (ds.load_action == NM_LOAD_ACTION_CLEAR) {
                                    int32_t chosen = -1;
                                    uint64_t best_seq = UINT64_MAX;
                                    for (uint32_t si = 0u; si < nslots; ++si) {
                                        const auto &sl = tr->slots[si];
                                        if (ds.va != 0ULL && sl.valid && sl.depth_va == ds.va) {
                                            chosen = static_cast<int32_t>(si);
                                            break;
                                        }
                                        if (!sl.valid && chosen < 0) {
                                            chosen = static_cast<int32_t>(si);
                                        } else if (sl.last_use_seq < best_seq) {
                                            best_seq = sl.last_use_seq;
                                            if (chosen < 0 || tr->slots[chosen].valid) {
                                                chosen = static_cast<int32_t>(si);
                                            }
                                        }
                                    }
                                    if (chosen >= 0) {
                                        uint64_t slot_va = tr->slots[chosen].lrz_buf_va;
                                        if (slot_va == 0ULL && limits.lrz_scratch_va != 0ULL &&
                                            static_cast<uint64_t>(chosen + 1) * tr->slot_bytes <= limits.lrz_scratch_bytes) {
                                            slot_va = limits.lrz_scratch_va +
                                                      static_cast<uint64_t>(chosen) * tr->slot_bytes;
                                            tr->slots[chosen].lrz_buf_va = slot_va;
                                        }
                                        if (slot_va != 0ULL && (slot_va & 0xFFFULL) == 0ULL) {
                                            lrz_eligible = true;
                                            lrz_is_reuse = false;
                                            lrz_va = slot_va;
                                            lrz_bytes = tr->slot_bytes;
                                            lrz_tracker_slot = chosen;
                                        }
                                    }
                                }
                            } else if (ds.load_action == NM_LOAD_ACTION_CLEAR &&
                                       limits.lrz_scratch_va != 0ULL &&
                                       (limits.lrz_scratch_va & 0xFFFULL) == 0ULL &&
                                       limits.lrz_scratch_bytes >= lrz_lay.lrz_total_size) {
                                lrz_eligible = true;
                                lrz_is_reuse = false;
                                lrz_va = limits.lrz_scratch_va;
                                lrz_bytes = limits.lrz_scratch_bytes;
                            }
                        }
                        if (!lrz_eligible && limits.lrz_tracker != nullptr && ds.va != 0ULL) {
                            a830_lrz_tracker_invalidate(limits.lrz_tracker, ds.va);
                        }
                    }

                    // Plan HW VSC pipes when multi-tile + draws + valid VSC BO.
                    NmA740VscPlan vsc_plan{};
                    bool run_hw_vsc =
                        (gmem_active_tiles >= 2u) &&
                        (pass_draws > 0u) &&
                        (limits.vsc_bo_va != 0ULL) &&
                        ((limits.vsc_bo_va & 0xFFFULL) == 0ULL) &&
                        (limits.vsc_bo_bytes >= NM_A830_VSC_MIN_BO_BYTES) &&
                        (nm_a830_plan_vsc_pipes(&plan, limits.vsc_bo_bytes, &vsc_plan) != 0);

                    auto init_pass_state = [&](A830PassState &ps, bool binning_pass, bool allow_lrz) {
                        ps = A830PassState{};
                        ps.rt_w = rp.render_width;
                        ps.rt_h = rp.render_height;
                        ps.samples = rp.sample_count ? rp.sample_count : 1u;
                        ps.pass_raster_order_feedback = cur_raster_order_feedback;
                        ps.binning_only = binning_pass;
                        ps.in_gmem_record = true;
                        if (rp.has_depth_stencil) {
                            const uint16_t df = rp.depth_stencil.pixel_format;
                            ps.ds_is_s8_only = (df == NM_FMT_STENCIL8);
                            ps.has_depth_plane = !ps.ds_is_s8_only;
                            ps.has_stencil_plane = ps.ds_is_s8_only ||
                                                   (df == NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                                                   has_sep_stencil;
                        }
                        if (allow_lrz && lrz_eligible) {
                            ps.lrz.active = true;
                            ps.lrz.valid = true;
                            ps.lrz.dirty = true;
                            ps.lrz.is_gmem_binning = binning_pass;
                            ps.lrz.prev_dir = lrz_init_prev_dir;
                            ps.lrz.color_written_with_z_test = lrz_init_color_z;
                            ps.lrz.disable_write_for_rp =
                                binning_pass ? lrz_init_disable_write
                                             : (lrz_init_disable_write || (plan.total_tiles >= 2u));
                        }
                    };

                    auto emit_fused_seam_reset = [&](Gen8IbWriter &dst_scratch,
                                                     bool prev_sds_active) -> NmEmitStatus {
                        NmEmitStatus sst = emit_metal_default_dynamic_state(
                            dst_scratch, rp.render_width, rp.render_height, NM_DYN_RESET_ALL);
                        if (sst != NM_EMIT_OK) return sst;
                        if (prev_sds_active) {
                            sst = dst_scratch.emit_disable_all_draw_states();
                            if (sst != NM_EMIT_OK) return sst;
                        }
                        return NM_EMIT_OK;
                    };

                    auto carry_lrz_across_seam = [&](A830PassState &ps, const A830LrzState &prev_lrz) {
                        if (!lrz_eligible) return;
                        ps.lrz = prev_lrz;
                        ps.lrz.pipe_force_late_z = false;
                        ps.lrz.pipe_fs_kill_fragments = false;
                        ps.lrz.pipe_alpha_to_coverage = false;
                        ps.lrz.pipe_blend_reads_or_partial = false;
                        ps.lrz.pipe_all_color_writes_skipped = false;
                        ps.lrz.dirty = true;
                        ps.lrz.zmode_dirty = true;
                        ps.lrz.last_regs_valid = false;
                    };

                    IbLimits scratch_lim = limits;
                    scratch_lim.max_segments = 1u;
                    scratch_lim.emit_ib1_preamble = false;
                    scratch_lim.skip_reloc_tables = true;

                    // Record HW VSC binning body (VS-only, FS disabled) across all fused spans.
                    SegmentedBatch bin_batch{};
                    A830PassState bin_pstate{};
                    if (run_hw_vsc) {
                        Gen8IbWriter bin_scratch(scratch_lim);
                        st = bin_scratch.ensure_budget(
                            scratch_lim.max_dwords_per_ib > 16u ? (scratch_lim.max_dwords_per_ib - 16u) : 0u,
                            0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                        if (st != NM_EMIT_OK) return st;
                        st = bin_scratch.begin_pass(pass_id, true);
                        if (st != NM_EMIT_OK) return st;
                        for (size_t si = 0u; si < fused_spans.size(); ++si) {
                            A830LrzState prev_lrz = bin_pstate.lrz;
                            if (si > 0u) {
                                st = emit_fused_seam_reset(bin_scratch, bin_pstate.last_sds_va != 0ULL);
                                if (st != NM_EMIT_OK) return st;
                            }
                            init_pass_state(bin_pstate, true, si == 0u);
                            if (si > 0u) carry_lrz_across_seam(bin_pstate, prev_lrz);
                            for (uint32_t j = fused_spans[si].begin_ci + 1u; j < fused_spans[si].end_ci; ++j) {
                                emit_set_current_command(j, commands[j].opcode);
                                st = emit_render_pass_inner_cmd(bin_scratch, j, true, bin_pstate);
                                if (st != NM_EMIT_OK) return st;
                            }
                        }
                        st = bin_scratch.end_pass(pass_id);
                        if (st != NM_EMIT_OK) return st;
                        st = bin_scratch.finish(bin_batch);
                        if (st != NM_EMIT_OK) return st;
                        if (bin_batch.words.empty()) {
                            run_hw_vsc = false;
                        }
                    }

                    // Record GMEM tile draw body once across all fused spans (capturing SB6_FS_TEX
                    // reload points after every framebuffer-fetch pipeline bind so SP_UPDATE_CNTL
                    // never drops the load).
                    SegmentedBatch body_batch{};
                    A830PassState body_pstate{};
                    std::vector<uint32_t> fb_load_offsets;
                    {
                        Gen8IbWriter body_scratch(scratch_lim);
                        st = body_scratch.ensure_budget(
                            scratch_lim.max_dwords_per_ib > 16u ? (scratch_lim.max_dwords_per_ib - 16u) : 0u,
                            0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                        if (st != NM_EMIT_OK) return st;
                        st = body_scratch.begin_pass(pass_id, true);
                        if (st != NM_EMIT_OK) return st;
                        for (size_t si = 0u; si < fused_spans.size(); ++si) {
                            A830LrzState prev_lrz = body_pstate.lrz;
                            if (si > 0u) {
                                st = emit_fused_seam_reset(body_scratch, body_pstate.last_sds_va != 0ULL);
                                if (st != NM_EMIT_OK) return st;
                            }
                            init_pass_state(body_pstate, false, si == 0u);
                            if (si > 0u) carry_lrz_across_seam(body_pstate, prev_lrz);
                            if (gmem_fb_tex_count > 0u) {
                                body_pstate.fb_load_offsets = &fb_load_offsets;
                            }
                            if (si == 0u && run_hw_vsc && lrz_eligible) {
                                if (!bin_pstate.lrz.valid) {
                                    body_pstate.lrz.valid = false;
                                }
                                if (bin_pstate.lrz.prev_dir != 0u) {
                                    body_pstate.lrz.prev_dir = bin_pstate.lrz.prev_dir;
                                }
                            }
                            for (uint32_t j = fused_spans[si].begin_ci + 1u; j < fused_spans[si].end_ci; ++j) {
                                emit_set_current_command(j, commands[j].opcode);
                                st = emit_render_pass_inner_cmd(body_scratch, j, true, body_pstate);
                                if (st != NM_EMIT_OK) return st;
                            }
                        }
                        st = close_oq_if_open(body_scratch, body_pstate);
                        if (st != NM_EMIT_OK) return st;
                        st = body_scratch.end_pass(pass_id);
                        if (st != NM_EMIT_OK) return st;
                        st = body_scratch.finish(body_batch);
                        if (st != NM_EMIT_OK) return st;
                    }

                    const uint32_t body_dw = static_cast<uint32_t>(body_batch.words.size());
                    const uint32_t bin_dw = static_cast<uint32_t>(bin_batch.words.size());
                    const bool split_body_for_fb = (gmem_fb_tex_count > 0u && !fb_load_offsets.empty());
                    struct GmemBodyChunk {
                        uint32_t start = 0u;
                        uint32_t count = 0u;
                        uint32_t ib2_off = 0u;
                        bool use_ib2 = false;
                        bool load_fb_after = false;
                    };
                    std::vector<GmemBodyChunk> body_chunks;
                    uint64_t per_tile_body_est = 0ULL;
                    const bool use_body_ib2 =
                        !split_body_for_fb &&
                        limits.enable_gmem_ib2 && gmem_active_tiles > 1u &&
                        body_dw > 8u && body_dw <= 0xFFFFFu;
                    if (split_body_for_fb) {
                        uint32_t prev = 0u;
                        for (uint32_t off : fb_load_offsets) {
                            GmemBodyChunk ch{};
                            ch.start = prev;
                            ch.count = (off >= prev) ? (off - prev) : 0u;
                            ch.use_ib2 = limits.enable_gmem_ib2 && gmem_active_tiles > 1u &&
                                         ch.count > 8u && ch.count <= 0xFFFFFu;
                            ch.load_fb_after = true;
                            per_tile_body_est += (ch.use_ib2 ? 4ULL : static_cast<uint64_t>(ch.count)) + 9ULL;
                            body_chunks.push_back(ch);
                            prev = off;
                        }
                        if (prev < body_dw) {
                            GmemBodyChunk tail{};
                            tail.start = prev;
                            tail.count = body_dw - prev;
                            tail.use_ib2 = limits.enable_gmem_ib2 && gmem_active_tiles > 1u &&
                                           tail.count > 8u && tail.count <= 0xFFFFFu;
                            tail.load_fb_after = false;
                            per_tile_body_est += (tail.use_ib2 ? 4ULL : static_cast<uint64_t>(tail.count));
                            body_chunks.push_back(tail);
                        }
                    } else {
                        per_tile_body_est = use_body_ib2 ? 4ULL : static_cast<uint64_t>(body_dw);
                    }
                    const bool use_bin_ib2 =
                        run_hw_vsc && limits.enable_gmem_ib2 &&
                        bin_dw > 8u && bin_dw <= 0xFFFFFu;

                    // Full-tile VSC empty-tile skip (works for LOAD passes WITH OR WITHOUT
                    // FB-fetch!): when a HW-VSC pass has no CLEAR and no resolve/OQ, wrap the
                    // entire tile begin+body+end in CP_REG_TEST + CP_COND_REG_EXEC so empty tiles
                    // skip 100% of LOAD, FB-fetch CCU clean/inv, draws, and STORE!
                    static const bool sDisableVscEmptyTileSkip = []() {
                        const char *e = std::getenv("NATIVE_METAL_DISABLE_VSC_EMPTY_TILE_SKIP");
                        return e && e[0] != '\0' && e[0] != '0';
                    }();
                    bool pass_has_any_clear = false;
                    for (uint32_t ai = 0u; ai < rp.color_count && ai < 8u; ++ai) {
                        if (rp.colors[ai].pixel_format != NM_FMT_NONE &&
                            rp.colors[ai].load_action == NM_LOAD_ACTION_CLEAR) {
                            pass_has_any_clear = true;
                        }
                    }
                    if (rp.has_depth_stencil) {
                        const auto &ds_c = rp.depth_stencil;
                        if (ds_c.pixel_format != NM_FMT_STENCIL8 &&
                            ds_c.load_action == NM_LOAD_ACTION_CLEAR) {
                            pass_has_any_clear = true;
                        }
                        const bool has_s_c = (ds_c.pixel_format == NM_FMT_STENCIL8) ||
                                             (ds_c.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                                             ((ds_c.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
                        if (has_s_c) {
                            const uint32_t s_l = (ds_c.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                ? ((ds_c.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                : ds_c.load_action;
                            if (s_l == NM_LOAD_ACTION_CLEAR) pass_has_any_clear = true;
                        }
                    }
                    const bool can_skip_empty_vsc_tiles =
                        !sDisableVscEmptyTileSkip &&
                        run_hw_vsc && vsc_plan.used_pipes > 0u &&
                        !pass_has_any_clear &&
                        pass_oq.slots.empty() &&
                        resolve_mask == 0u;
                    const bool use_partial_cond_skip =
                        !can_skip_empty_vsc_tiles &&
                        run_hw_vsc && resolve_mask == 0u &&
                        !any_cp_blit_store && !any_cp_blit_resolve &&
                        pass_oq.slots.empty() &&
                        gmem_fb_tex_count == 0u &&
                        (rp.render_width % NM_A830_GMEM_ALIGN_W) == 0u &&
                        (rp.render_height % NM_A830_GMEM_ALIGN_H) == 0u;

                    // Compute worst-case IB1 dword budget for the whole GMEM pass (Contract 3).
                    const uint32_t n_atts = rp.color_count + (rp.has_depth_stencil ? 2u : 0u);
                    const uint64_t preamble_est = 700ULL + (lrz_eligible ? 48ULL : 0ULL);
                    const uint64_t vsc_est = run_hw_vsc
                        ? (220ULL + (use_bin_ib2 ? 4ULL : static_cast<uint64_t>(bin_dw)))
                        : 0ULL;
                    const uint64_t per_tile_begin_est =
                        148ULL + 56ULL * n_atts + (gmem_fb_tex_count > 0u ? 16ULL : 0ULL);
                    const uint64_t per_tile_end_est =
                        80ULL + 48ULL * n_atts +
                        ((any_cp_blit_store || any_cp_blit_resolve) ? (96ULL * rp.color_count) : 0ULL);
                    const uint64_t tiles_est =
                        static_cast<uint64_t>(gmem_active_tiles) *
                        (per_tile_begin_est + per_tile_body_est + per_tile_end_est);
                    const uint64_t oq_est = pass_oq.slots.empty()
                        ? 0ULL
                        : (static_cast<uint64_t>(pass_oq.slots.size()) * 6ULL + 24ULL +
                           pass_oq.extra_epilogue_dwords());
                    const uint64_t epilogue_est = 220ULL;
                    const uint64_t total_est_64 =
                        preamble_est + vsc_est + tiles_est + oq_est + epilogue_est;
                    const bool gmem_fits_ib =
                        (total_est_64 <= limits.max_dwords_per_ib) &&
                        (pass_bos.size() <= limits.max_bo_refs_per_ib) &&
                        (pass_relocs <= limits.max_relocs_per_ib);
                    if (!gmem_fits_ib) {
                        if (sysmem_fallback_ok && fused_spans.size() == 1u) {
                            rp.render_mode = NM_RENDER_MODE_SYSMEM;
                        } else {
                            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
                        }
                    }

                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                        const uint32_t total_est = static_cast<uint32_t>(total_est_64);

                        st = writer.prepare_segment_for_pass(
                            total_est, static_cast<uint32_t>(pass_bos.size()), pass_relocs,
                            NM_IB_SEG_CONTAINS_RENDER_PASS);
                        if (st != NM_EMIT_OK) return st;

                        for (const auto &sp : fused_spans) {
                            for (uint32_t j = sp.begin_ci; j <= sp.end_ci; ++j) {
                                st = attach_refs_for(j);
                                if (st != NM_EMIT_OK) return st;
                            }
                        }
                        if (!pass_oq.slots.empty() && limits.oq_scratch_token.id != 0ULL) {
                            st = writer.add_bo_ref(limits.oq_scratch_token);
                            if (st != NM_EMIT_OK) return st;
                        }

                        uint32_t gmem_fb_desc_off = 0u;
                        if (gmem_fb_tex_count > 0u) {
                            st = writer.append_ib2_words(
                                gmem_fb_desc_words.data(),
                                static_cast<uint32_t>(gmem_fb_desc_words.size()),
                                &gmem_fb_desc_off);
                            if (st != NM_EMIT_OK) return st;
                        }

                        writer.invalidate_sysmem_fast_chain();
                        writer.reset_sysmem_mrt_dirty_mask();
                        st = writer.begin_pass(pass_id, cur_unsplittable);
                        if (st != NM_EMIT_OK) return st;
                        writer.set_pass_dirty_profile(rp.has_depth_stencil != 0u, pass_has_uav_writes);

                        if (!pass_oq.slots.empty()) {
                            st = emit_oq_init(writer, limits.oq_scratch_va,
                                              static_cast<uint32_t>(pass_oq.slots.size()), true);
                            if (st != NM_EMIT_OK) return st;
                        }

                        st = emit_a830_gmem_pass_preamble(
                            writer, rp, plan,
                            cur_raster_order_feedback || (gmem_fb_tex_count > 0u),
                            sep_stencil_ptr);
                        if (st != NM_EMIT_OK) return st;

                        A830LrzState lrz_init_dummy{};
                        if (lrz_eligible) {
                            st = emit_a830_lrz_begin(
                                writer, lrz_va, lrz_bytes, rp, lrz_init_dummy,
                                lrz_is_reuse, lrz_saved_clear_bits);
                            if (st != NM_EMIT_OK) return st;
                        }

                        if (run_hw_vsc) {
                            st = emit_a830_binning_pass_begin(
                                writer, rp, plan, vsc_plan, limits.vsc_bo_va, lrz_eligible);
                            if (st != NM_EMIT_OK) return st;
                            if (use_bin_ib2) {
                                uint32_t bin_ib2_off = 0u;
                                st = writer.append_ib2_words(bin_batch.words.data(), bin_dw, &bin_ib2_off);
                                if (st != NM_EMIT_OK) return st;
                                st = writer.emit_ib2_call(bin_ib2_off, bin_dw);
                                if (st != NM_EMIT_OK) return st;
                            } else {
                                st = writer.emit_raw_words(bin_batch.words.data(), bin_dw);
                                if (st != NM_EMIT_OK) return st;
                            }
                            st = emit_a830_binning_pass_end(
                                writer, limits.vsc_bo_va, vsc_plan, lrz_eligible);
                            if (st != NM_EMIT_OK) return st;
                        }

                        uint32_t body_ib2_off = 0u;
                        if (split_body_for_fb) {
                            for (auto &ch : body_chunks) {
                                if (ch.use_ib2 && ch.count > 0u) {
                                    st = writer.append_ib2_words(
                                        body_batch.words.data() + ch.start, ch.count, &ch.ib2_off);
                                    if (st != NM_EMIT_OK) return st;
                                }
                            }
                        } else if (use_body_ib2 && body_dw > 0u) {
                            st = writer.append_ib2_words(body_batch.words.data(), body_dw, &body_ib2_off);
                            if (st != NM_EMIT_OK) return st;
                        }

                        // Serpentine tile loop across active 12 MiB GMEM tiles (clipped by
                        // GmemScissorClip and guarded by VSC full empty-tile skip when eligible).
                        const A830GmemClipRect *tile_clip =
                            scissor_clip.active ? &scissor_clip.rect : nullptr;
                        const bool gmem_has_oq = !pass_oq.slots.empty();
                        uint32_t tile_idx = 0u;
                        for (uint32_t ty = 0u; ty < plan.tile_count_y; ++ty) {
                            const bool rev = ((ty & 1u) != 0u);
                            for (uint32_t step_x = 0u; step_x < plan.tile_count_x; ++step_x) {
                                const uint32_t tx = rev ? (plan.tile_count_x - 1u - step_x) : step_x;
                                if (scissor_clip.active &&
                                    !a830_gmem_tile_hits_clip(plan, scissor_clip.rect, tx, ty)) {
                                    continue;
                                }
                                uint32_t cond_skip_dw_idx = UINT32_MAX;
                                uint32_t cond_skip_start_wc = 0u;
                                if (can_skip_empty_vsc_tiles) {
                                    const uint32_t px = tx / vsc_plan.pipe_w;
                                    const uint32_t py = ty / vsc_plan.pipe_h;
                                    const uint32_t pipe = py * vsc_plan.pipe_count_x + px;
                                    const uint32_t local_x = tx % vsc_plan.pipe_w;
                                    const uint32_t local_y = ty % vsc_plan.pipe_h;
                                    const uint32_t last_w = ((plan.tile_count_x - 1u) % vsc_plan.pipe_w) + 1u;
                                    const uint32_t pw = (px + 1u == vsc_plan.pipe_count_x) ? last_w : vsc_plan.pipe_w;
                                    const uint32_t slot = local_y * pw + local_x;
                                    const uint32_t reg_test =
                                        A6XX_CP_REG_TEST_0_OC_MEM_OFFSET(pipe) |
                                        A6XX_CP_REG_TEST_0_SOURCE(SOURCE_OC_MEM) |
                                        A6XX_CP_REG_TEST_0_BIT(slot) |
                                        A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME;
                                    st = writer.emit_pkt7(CP_REG_TEST, &reg_test, 1u);
                                    if (st != NM_EMIT_OK) return st;
                                    const uint32_t cond_hdr[2] = {CP_COND_REG_EXEC_0_MODE(PRED_TEST), 0u};
                                    st = writer.emit_pkt7(CP_COND_REG_EXEC, cond_hdr, 2u);
                                    if (st != NM_EMIT_OK) return st;
                                    cond_skip_dw_idx = writer.word_count() - 1u;
                                    cond_skip_start_wc = writer.word_count();
                                }
                                const uint32_t dyn_reset =
                                    (tile_idx == 0u && !run_hw_vsc) ? 0u : tile_reset_mask;
                                A830GmemTileCondSkip cond_skip{};
                                st = emit_a830_gmem_tile_begin(
                                    writer, rp, plan, tx, ty, dyn_reset,
                                    run_hw_vsc ? &vsc_plan : nullptr,
                                    lrz_eligible, gmem_has_oq, sep_stencil_ptr, emit_a2d_scissor,
                                    use_partial_cond_skip ? &cond_skip : nullptr,
                                    gmem_fb_tex_count > 0u, tile_clip);
                                if (st != NM_EMIT_OK) return st;

                                if (split_body_for_fb) {
                                    for (const auto &ch : body_chunks) {
                                        if (ch.count > 0u) {
                                            st = ch.use_ib2
                                                ? writer.emit_ib2_call(ch.ib2_off, ch.count)
                                                : writer.emit_raw_words(body_batch.words.data() + ch.start,
                                                                        ch.count);
                                            if (st != NM_EMIT_OK) return st;
                                        }
                                        if (ch.load_fb_after) {
                                            st = writer.emit_fs_tex_indirect_load(
                                                gmem_fb_desc_off, gmem_fb_tex_count);
                                            if (st != NM_EMIT_OK) return st;
                                        }
                                    }
                                } else if (body_dw > 0u) {
                                    if (use_body_ib2) {
                                        st = writer.emit_ib2_call(body_ib2_off, body_dw);
                                    } else {
                                        st = writer.emit_raw_words(body_batch.words.data(), body_dw);
                                    }
                                    if (st != NM_EMIT_OK) return st;
                                }

                                st = emit_a830_gmem_tile_end_mrt(
                                    writer, rp, plan, resolve_mask ? resolve_colors : nullptr,
                                    resolve_mask, run_hw_vsc, gmem_has_oq, sep_stencil_ptr,
                                    use_partial_cond_skip ? &cond_skip : nullptr,
                                    tile_clip, gmem_fb_tex_count > 0u);
                                if (st != NM_EMIT_OK) return st;
                                if (cond_skip_dw_idx != UINT32_MAX) {
                                    writer.patch_word(cond_skip_dw_idx,
                                                      writer.word_count() - cond_skip_start_wc);
                                }
                                ++tile_idx;
                            }
                        }

                        if (gmem_has_oq) {
                            st = emit_oq_epilogue(writer, limits.oq_scratch_va, pass_oq.vis_buf_va,
                                                  pass_oq.vis_accumulate, pass_oq.slots.data(),
                                                  static_cast<uint32_t>(pass_oq.slots.size()));
                            if (st != NM_EMIT_OK) return st;
                        }

                        st = emit_a830_gmem_pass_epilogue(writer, lrz_eligible);
                        if (st != NM_EMIT_OK) return st;

                        st = writer.end_pass(pass_id);
                        if (st != NM_EMIT_OK) return st;

                        if (lrz_eligible && lrz_tracker_slot >= 0 && limits.lrz_tracker != nullptr) {
                            auto *tr = limits.lrz_tracker;
                            auto &sl = tr->slots[lrz_tracker_slot];
                            const auto &final_lrz = run_hw_vsc ? bin_pstate.lrz : body_pstate.lrz;
                            if (rp.depth_stencil.store_action == NM_STORE_ACTION_STORE &&
                                rp.depth_stencil.va != 0ULL && final_lrz.valid) {
                                sl.depth_va = rp.depth_stencil.va;
                                sl.lrz_buf_va = lrz_va;
                                sl.last_use_seq = ++tr->seq;
                                sl.width = rp.render_width;
                                sl.height = rp.render_height;
                                sl.pixel_format = rp.depth_stencil.pixel_format;
                                sl.clear_depth_bits = lrz_is_reuse ? lrz_saved_clear_bits
                                                                   : rp.depth_stencil.clear_value[0];
                                sl.valid = 1u;
                                sl.prev_dir = final_lrz.prev_dir;
                                sl.disable_write_for_rp = final_lrz.disable_write_for_rp ? 1u : 0u;
                                sl.color_written_with_z_test = final_lrz.color_written_with_z_test ? 1u : 0u;
                            } else {
                                sl.valid = 0u;
                            }
                        }

                        pstate = A830PassState{};
                        pass_oq = A830PassOqState{};
                        batch_gmem_emitted += 1ULL;
                        if (rp.sample_count > 1u) {
                            batch_msaa_gmem_emitted += 1ULL;
                        }
                        ci = cur_end_ci;
                        break;
                    }
                    } // end inner if (rp.render_mode == NM_RENDER_MODE_GMEM)
                }

                // Sysmem 3D pass (native OR automatic GMEM -> SYSMEM fallback):
                // invalidate any tracked LRZ slot for the depth surface.
                if (rp.has_depth_stencil && limits.lrz_tracker != nullptr &&
                    rp.depth_stencil.va != 0ULL) {
                    a830_lrz_tracker_invalidate(limits.lrz_tracker, rp.depth_stencil.va);
                }

                // Pre-scan SYSMEM pass for [[color(0..7)]] framebuffer-fetch pipelines and UAV
                // writes so SB6_FS_TEX descriptors are packed into IB2 and dirty domains stay tight.
                std::vector<uint32_t> sys_fb_desc_words;
                uint32_t sys_fb_tex_count = 0u;
                bool sys_has_uav_writes = false;
                {
                    uint32_t sys_fb_mask = 0u;
                    for (uint32_t j = ci + 1u; j < hdr.command_count; ++j) {
                        const auto &sc = commands[j];
                        if (sc.opcode == NM_CMD_END_PASS || sc.opcode == NM_CMD_BEGIN_PASS) break;
                        if (sc.opcode == NM_CMD_BIND_RENDER_PIPELINE) {
                            if (sc.payload_bytes >= sizeof(NmRenderPipelinePayload)) {
                                NmRenderPipelinePayload peek{};
                                std::memcpy(&peek, batch_bytes + hdr.payload_offset + sc.payload_offset,
                                            sizeof(peek));
                                sys_fb_mask |= (peek.fs_flags >> 8u) & 0xFFu;
                            }
                            continue;
                        }
                        const uint32_t r0 = cmd_reloc_start[j];
                        const uint32_t rc = cmd_reloc_count[j];
                        for (uint32_t k = 0u; k < rc; ++k) {
                            if ((relocs[r0 + k].access_flags & 2u) != 0u) {
                                sys_has_uav_writes = true;
                            }
                        }
                    }
                    if (sys_fb_mask != 0u) {
                        if (!pack_a830_fb_fetch_descriptors(rp, nullptr, sys_fb_mask,
                                                            sys_fb_desc_words, sys_fb_tex_count)) {
                            return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                        }
                    }
                }

                // Estimate pass budget so we pre-split BEFORE begin_pass() if current IB is near full.
                const uint32_t clear_est = 64u * (rp.color_count + (rp.has_depth_stencil ? 2u : 0u));
                const uint32_t oq_init_est = static_cast<uint32_t>(pass_oq.slots.size()) * 6u + 4u;
                const uint32_t begin_est = 420u + clear_est + oq_init_est;
                st = writer.prepare_segment_for_pass(
                    begin_est, n_bos + (pass_oq.slots.empty() ? 0u : 1u), n_relocs,
                    NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                if (!pass_oq.slots.empty() && limits.oq_scratch_token.id != 0ULL) {
                    st = writer.add_bo_ref(limits.oq_scratch_token);
                    if (st != NM_EMIT_OK) return st;
                }

                uint32_t sys_fb_desc_off = 0u;
                if (sys_fb_tex_count > 0u) {
                    st = writer.append_ib2_words(
                        sys_fb_desc_words.data(),
                        static_cast<uint32_t>(sys_fb_desc_words.size()),
                        &sys_fb_desc_off);
                    if (st != NM_EMIT_OK) return st;
                }

                st = writer.begin_pass(pass_id, unsplittable);
                if (st != NM_EMIT_OK) return st;
                writer.set_pass_dirty_profile(rp.has_depth_stencil != 0u, sys_has_uav_writes);

                st = emit_sysmem_render_pass_begin_mrt(
                    writer, rp, resolve_mask ? resolve_colors : nullptr, resolve_mask,
                    raster_order_feedback || (sys_fb_tex_count > 0u), sep_stencil_ptr);
                if (st != NM_EMIT_OK) return st;

                if (!pass_oq.slots.empty()) {
                    st = emit_oq_init(writer, limits.oq_scratch_va,
                                      static_cast<uint32_t>(pass_oq.slots.size()), true);
                    if (st != NM_EMIT_OK) return st;
                }

                pstate.rt_w = rp.render_width;
                pstate.rt_h = rp.render_height;
                pstate.samples = rp.sample_count ? rp.sample_count : 1u;
                pstate.pass_raster_order_feedback = raster_order_feedback || (sys_fb_tex_count > 0u);
                pstate.fb_tex_desc_off = sys_fb_desc_off;
                pstate.fb_tex_count = sys_fb_tex_count;
                if (rp.has_depth_stencil) {
                    const uint16_t df = rp.depth_stencil.pixel_format;
                    pstate.ds_is_s8_only = (df == NM_FMT_STENCIL8);
                    pstate.has_depth_plane = !pstate.ds_is_s8_only;
                    pstate.has_stencil_plane = pstate.ds_is_s8_only ||
                                               (df == NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                                               has_sep_stencil;
                }
                for (uint32_t i = 0u; i < rp.color_count; ++i) {
                    if ((resolve_mask & (1u << i)) != 0u &&
                        (rp.colors[i].store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                         rp.colors[i].store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE)) {
                        pstate.resolve_mask |= (1u << i);
                        pstate.resolve_src[i] = rp.colors[i];
                        pstate.resolve_dst[i] = resolve_colors[i];
                    }
                }
                break;
            }

            case NM_CMD_END_PASS: {
                if (!writer.in_pass()) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t pass_id = static_cast<uint32_t>(cmd.inline_args[0]);
                const uint32_t resolve_cnt = static_cast<uint32_t>(std::popcount(pstate.resolve_mask));
                const uint32_t oq_end_dw =
                    pass_oq.slots.empty() ? 0u : (pass_oq.extra_epilogue_dwords() + 16u);
                const uint32_t end_budget = 64u + 110u * resolve_cnt + oq_end_dw;
                st = writer.ensure_budget(end_budget, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;

                st = close_oq_if_open(writer, pstate);
                if (st != NM_EMIT_OK) return st;

                st = emit_sysmem_render_pass_end(writer);
                if (st != NM_EMIT_OK) return st;

                if (!pass_oq.slots.empty()) {
                    st = emit_oq_epilogue(writer, limits.oq_scratch_va, pass_oq.vis_buf_va,
                                          pass_oq.vis_accumulate, pass_oq.slots.data(),
                                          static_cast<uint32_t>(pass_oq.slots.size()));
                    if (st != NM_EMIT_OK) return st;
                }

                if (pstate.resolve_mask != 0u) {
                    st = writer.emit_barrier(true, true, true, false);
                    if (st != NM_EMIT_OK) return st;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if ((pstate.resolve_mask & (1u << i)) == 0u) continue;
                        st = emit_sysmem_msaa_resolve(writer, pstate.resolve_src[i],
                                                      pstate.resolve_dst[i],
                                                      pstate.rt_w, pstate.rt_h, pstate.samples);
                        if (st != NM_EMIT_OK) return st;
                    }
                }

                st = writer.end_pass(pass_id);
                if (st != NM_EMIT_OK) return st;
                batch_sysmem_emitted += 1ULL;
                pstate = A830PassState{};
                pass_oq = A830PassOqState{};
                break;
            }

            case NM_CMD_BIND_RENDER_PIPELINE:
            case NM_CMD_SET_VIEWPORT_SCISSOR:
            case NM_CMD_SET_VERTEX_BUFFERS:
            case NM_CMD_SET_DEPTH_STENCIL_STATE:
            case NM_CMD_SET_DEPTH_BIAS:
            case NM_CMD_SET_BLEND_COLOR:
            case NM_CMD_SET_GRAPHICS_BINDLESS:
            case NM_CMD_SET_FS_PREFETCH:
            case NM_CMD_SET_VISIBILITY_RESULT:
            case NM_CMD_DRAW_PRIMITIVES:
            case NM_CMD_DRAW_INDEXED_PRIMITIVES:
            case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
            case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT: {
                st = emit_render_pass_inner_cmd(writer, ci, false, pstate);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            // =========================================================================
            // Shared VS / FS / CS Constants & UBOs
            // =========================================================================
            case NM_CMD_SET_GRAPHICS_CONSTANTS: {
                const uint32_t stage = static_cast<uint32_t>(cmd.inline_args[0]);
                if (stage != 0u && stage != 4u && stage != 5u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if ((stage == 0u || stage == 4u) && !writer.in_pass()) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t seg_flag =
                    (stage == 5u) ? NM_IB_SEG_CONTAINS_COMPUTE : NM_IB_SEG_CONTAINS_RENDER_PASS;
                const uint32_t dst_off = static_cast<uint32_t>(cmd.inline_args[1]);
                const bool is_indirect =
                    (cmd.payload_bytes == 0u && cmd.inline_args[2] != 0ULL && cmd.inline_args[3] != 0ULL);
                if (is_indirect) {
                    const uint64_t src_va = cmd.inline_args[2];
                    const uint32_t num_vec4s = static_cast<uint32_t>(cmd.inline_args[3]);
                    st = writer.ensure_budget(10u, n_bos + 1u, n_relocs, seg_flag);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    st = emit_graphics_constants_indirect(writer, stage, dst_off, src_va, num_vec4s);
                    if (st != NM_EMIT_OK) return st;
                } else if (cmd.payload_bytes > 0u) {
                    const uint32_t num_vec4s = (cmd.payload_bytes + 15u) / 16u;
                    const uint32_t dwords = num_vec4s * 4u;
                    st = writer.ensure_budget(10u + dwords, n_bos, n_relocs, seg_flag);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    st = emit_graphics_constants(
                        writer, stage, dst_off,
                        batch_bytes + hdr.payload_offset + cmd.payload_offset,
                        cmd.payload_bytes);
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_SET_SHADER_UBO: {
                const uint32_t stage = static_cast<uint32_t>(cmd.inline_args[0]);
                if (stage != 0u && stage != 4u && stage != 5u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if ((stage == 0u || stage == 4u) && !writer.in_pass()) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t seg_flag =
                    (stage == 5u) ? NM_IB_SEG_CONTAINS_COMPUTE : NM_IB_SEG_CONTAINS_RENDER_PASS;
                const uint32_t ubo_idx = static_cast<uint32_t>(cmd.inline_args[1]);
                const uint64_t ubo_va = cmd.inline_args[2];
                const uint64_t ubo_bytes = cmd.inline_args[3];
                st = writer.ensure_budget(10u, n_bos + 1u, n_relocs, seg_flag);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = emit_shader_ubo_state(writer, stage, ubo_idx, ubo_va, ubo_bytes);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            // =========================================================================
            // Phase 2: Compute + 2D Blit + Barriers + Timestamps + Fences
            // =========================================================================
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
                    cs.half_regs > 63u || cs.branchstack > 64u) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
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
                cs.thread128 = true;
                cs.compiled_thread128 = true;

                if (cmd.payload_bytes > 0u) {
                    if (cmd.payload_bytes < sizeof(NmComputePipelineReflection)) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    NmComputePipelineReflection refl{};
                    std::memcpy(&refl, batch_bytes + hdr.payload_offset + cmd.payload_offset,
                                sizeof(refl));
                    if (refl.instrlen > 0u) cs.instrlen = refl.instrlen;
                    if (refl.shared_size_bytes > 32768u) return NM_EMIT_ERR_INVALID_ARGUMENT;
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
                    if (cs.nsamp > 31u || cs.nuav > 127u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                    cs.pvtmem_va = refl.pvtmem_va;
                    cs.pvtmem_size_per_item = refl.pvtmem_size_per_item;
                    cs.pvtmem_hw_stack_size = refl.pvtmem_hw_stack_size;
                    cs.pvtmem_total_size = refl.pvtmem_total_size;
                    cs.pvtmem_stack_offset = refl.pvtmem_stack_offset;
                }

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
                if (!writer.compute_state().valid) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t gx = static_cast<uint32_t>(cmd.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t gy = static_cast<uint32_t>(cmd.inline_args[0] >> 32u);
                const uint32_t gz = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t raw_llx = static_cast<uint32_t>((cmd.inline_args[1] >> 32u) & 0xFFFFu);
                const uint32_t raw_lly = static_cast<uint32_t>((cmd.inline_args[1] >> 48u) & 0xFFFFu);
                const uint32_t lx = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t ly = static_cast<uint32_t>(cmd.inline_args[2] >> 32u);
                const uint32_t lz = static_cast<uint32_t>(cmd.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t raw_llz = static_cast<uint32_t>((cmd.inline_args[3] >> 32u) & 0xFFFFu);
                if ((cmd.inline_args[3] >> 48u) != 0ULL) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t bindless_va = cmd.inline_args[4];

                if (gx == 0u || gy == 0u || gz == 0u || lx == 0u || ly == 0u || lz == 0u ||
                    lx > 1024u || ly > 1024u || lz > 64u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (static_cast<uint64_t>(lx) * ly * lz > 1024ULL) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t llx = raw_llx ? raw_llx : lx;
                const uint32_t lly = raw_lly ? raw_lly : ly;
                const uint32_t llz = raw_llz ? raw_llz : lz;
                if (llx > lx || lly > ly || llz > lz) return NM_EMIT_ERR_INVALID_ARGUMENT;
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
                    st = emit_graphics_constants(
                        writer, 5u, 0u,
                        batch_bytes + hdr.payload_offset + cmd.payload_offset,
                        cmd.payload_bytes);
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
                    static_cast<uint32_t>(nd0.value),
                    static_cast<uint32_t>(gsx), 0u,
                    static_cast<uint32_t>(gsy), 0u,
                    static_cast<uint32_t>(gsz), 0u,
                };
                st = writer.emit_pkt4(nd0.reg, ndrange, 7u);
                if (st != NM_EMIT_OK) return st;

                const auto nd7 = SP_CS_NDRANGE_7(
                    A8XX, .localsizex = llx - 1u, .localsizey = lly - 1u, .localsizez = llz - 1u);
                st = writer.emit_reg32(nd7);
                if (st != NM_EMIT_OK) return st;

                const uint32_t exec_cs[4] = {0u, gx, gy, gz};
                st = writer.emit_pkt7(CP_EXEC_CS, exec_cs, 4u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_DISPATCH_COMPUTE_INDIRECT: {
                if (!writer.compute_state().valid) return NM_EMIT_ERR_INVALID_ARGUMENT;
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
                    st = emit_graphics_constants(
                        writer, 5u, 0u,
                        batch_bytes + hdr.payload_offset + cmd.payload_offset,
                        cmd.payload_bytes);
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
                if (dst_va == 0ULL || size_bytes == 0ULL) return NM_EMIT_ERR_INVALID_ALIGNMENT;

                if (((dst_va | size_bytes) & 3ULL) != 0ULL) {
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
                    if (!non_overlapping) return NM_EMIT_ERR_INVALID_ALIGNMENT;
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

                if (layout != NM_LAYOUT_LINEAR && layout != NM_LAYOUT_TILED_6_3 &&
                    layout != NM_LAYOUT_UBWC_4) {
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
                if (hw_fmt == FMT6_NONE) return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);

                bool dst_is_ubwc = (layout == NM_LAYOUT_UBWC_4);
                NmA830Ubwc5Layout dst_ubwc{};
                uint64_t dst_pixel_va = dst_va;
                uint64_t dst_flag_va = 0ULL;
                if (dst_is_ubwc) {
                    st = nm_a830_validate_ubwc5_surface(
                        dst_va, 0ULL, 0u, width, height, stride, fmt, 1u, 1u, 1u, &dst_ubwc);
                    if (st != NM_EMIT_OK) return st;
                    for (uint32_t r = 0u; r < cmd.resource_count; ++r) {
                        const auto &res = resources[cmd.resource_start + r];
                        if (res.gpu_addr.va == dst_va && res.gpu_addr.size_bytes != 0ULL &&
                            res.gpu_addr.size_bytes < dst_ubwc.total_bo_bytes) {
                            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                        }
                    }
                    dst_pixel_va = dst_va + dst_ubwc.pixel_offset;
                    dst_flag_va = dst_va;
                } else if (layout == NM_LAYOUT_TILED_6_3) {
                    NmA740Tiled63Layout tiled{};
                    st = nm_a740_validate_tiled63_surface(
                        dst_va, 0u, 0u, width, height, stride, fmt, 1u, 1u, &tiled);
                    if (st != NM_EMIT_OK) return st;
                }
                const enum a6xx_tile_mode tile =
                    (layout == NM_LAYOUT_TILED_6_3 || dst_is_ubwc) ? TILE6_3 : TILE6_LINEAR;

                st = writer.ensure_budget(64u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = emit_a830_a2d_solid_rect(
                    dst_pixel_va, stride, 0u, 0u, width, height, hw_fmt, swap, ifmt, tile, srgb,
                    map_a830_a2d_half_precision(fmt), map_a830_a2d_output_ifmt(fmt),
                    clear_dw, false, dst_is_ubwc, dst_flag_va, dst_ubwc.flag_pitch_reg_val);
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
                const uint32_t rot_mode =
                    (static_cast<uint32_t>(cmd.flags) >> NM_CMD_FLAG_BLIT_ROTATE_SHIFT) & 3u;
                enum a6xx_rotation hw_rot = ROTATE_0;
                switch (rot_mode) {
                    case 1u: hw_rot = ROTATE_90; break;
                    case 2u: hw_rot = ROTATE_180; break;
                    case 3u: hw_rot = ROTATE_270; break;
                    default: hw_rot = ROTATE_0; break;
                }

                if ((src_layout != NM_LAYOUT_LINEAR && src_layout != NM_LAYOUT_TILED_6_3 &&
                     src_layout != NM_LAYOUT_UBWC_4) ||
                    (dst_layout != NM_LAYOUT_LINEAR && dst_layout != NM_LAYOUT_TILED_6_3 &&
                     dst_layout != NM_LAYOUT_UBWC_4)) {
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
                        s_alias != d_alias || sbw != dbw || sbh != dbh ||
                        rot_mode != 0u ||
                        src_layout == NM_LAYOUT_UBWC_4 || dst_layout == NM_LAYOUT_UBWC_4) {
                        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                    }
                    src_fmt = s_alias;
                    dst_fmt = d_alias;
                    width = (width + sbw - 1u) / sbw;
                    height = (height + sbh - 1u) / sbh;
                }
                const uint32_t dst_w = (rot_mode == 1u || rot_mode == 3u) ? height : width;
                const uint32_t dst_h = (rot_mode == 1u || rot_mode == 3u) ? width : height;

                enum a3xx_color_swap src_swap{}, dst_swap{};
                enum adreno_2d_ifmt src_ifmt{}, dst_ifmt{};
                bool src_srgb = false, dst_srgb = false;
                const auto raw_src_fmt = map_a830_pixel_format(src_fmt, src_swap, src_ifmt, src_srgb);
                const auto raw_dst_fmt = map_a830_pixel_format(dst_fmt, dst_swap, dst_ifmt, dst_srgb);
                if (raw_src_fmt == FMT6_NONE || raw_dst_fmt == FMT6_NONE) {
                    return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                }

                const bool src_is_ubwc = (src_layout == NM_LAYOUT_UBWC_4);
                const bool dst_is_ubwc = (dst_layout == NM_LAYOUT_UBWC_4);
                struct ExplicitCopyUbwc {
                    uint64_t src_pixel_va, src_flag_va, dst_pixel_va, dst_flag_va;
                    uint32_t src_flag_pitch, src_flag_layer_size, dst_flag_pitch, dst_flag_layer_size;
                };
                ExplicitCopyUbwc ex_cu{};
                if (cmd.payload_bytes >= sizeof(ExplicitCopyUbwc)) {
                    std::memcpy(&ex_cu, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(ex_cu));
                }
                uint64_t src_pixel_va = src_va;
                uint64_t src_flag_va = 0ULL;
                uint32_t src_tpl_flag_pitch_reg = 0u;
                uint64_t dst_pixel_va = dst_va;
                uint64_t dst_flag_va = 0ULL;
                uint32_t dst_flag_pitch_reg = 0u;
                if (src_is_ubwc) {
                    if (ex_cu.src_flag_va != 0ULL) {
                        uint32_t bw = 0u, bh = 0u, ucpp = 0u, pa_rel = 0u, h_al = 0u;
                        st = nm_a830_ubwc5_format_info(src_fmt, 1u, &bw, &bh, &ucpp, &pa_rel, &h_al);
                        if (st != NM_EMIT_OK) return st;
                        const uint32_t pa_bytes = 1u << (pa_rel + 6u);
                        if (ex_cu.src_pixel_va == 0ULL || (ex_cu.src_pixel_va & 0xFFFULL) != 0ULL ||
                            (ex_cu.src_flag_va & 0xFFFULL) != 0ULL ||
                            ex_cu.src_flag_pitch == 0u || (ex_cu.src_flag_pitch & 63u) != 0u ||
                            ((ex_cu.src_flag_pitch >> 6u) & 0xFFFFFF80u) != 0u ||
                            ex_cu.src_flag_layer_size == 0u || (ex_cu.src_flag_layer_size & 4095u) != 0u ||
                            (src_stride % pa_bytes) != 0u) {
                            return NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        src_pixel_va = ex_cu.src_pixel_va;
                        src_flag_va = ex_cu.src_flag_va;
                        src_tpl_flag_pitch_reg = static_cast<uint32_t>(
                            TPL1_A2D_SRC_TEXTURE_FLAG_PITCH(
                                A8XX, .tpl1_a2d_src_texture_flag_pitch = ex_cu.src_flag_pitch).value);
                    } else {
                        NmA830Ubwc5Layout src_ubwc{};
                        st = nm_a830_validate_ubwc5_surface(
                            src_va, 0ULL, 0u, width, height, src_stride, src_fmt, 1u, 1u, 1u, &src_ubwc);
                        if (st != NM_EMIT_OK) return st;
                        for (uint32_t r = 0u; r < cmd.resource_count; ++r) {
                            const auto &res = resources[cmd.resource_start + r];
                            if (res.gpu_addr.va == src_va && res.gpu_addr.size_bytes != 0ULL &&
                                res.gpu_addr.size_bytes < src_ubwc.total_bo_bytes) {
                                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                            }
                        }
                        src_pixel_va = src_va + src_ubwc.pixel_offset;
                        src_flag_va = src_va;
                        src_tpl_flag_pitch_reg = src_ubwc.tpl_flag_pitch_reg_val;
                    }
                }
                if (dst_is_ubwc) {
                    if (ex_cu.dst_flag_va != 0ULL) {
                        uint32_t bw = 0u, bh = 0u, ucpp = 0u, pa_rel = 0u, h_al = 0u;
                        st = nm_a830_ubwc5_format_info(dst_fmt, 1u, &bw, &bh, &ucpp, &pa_rel, &h_al);
                        if (st != NM_EMIT_OK) return st;
                        const uint32_t pa_bytes = 1u << (pa_rel + 6u);
                        if (ex_cu.dst_pixel_va == 0ULL || (ex_cu.dst_pixel_va & 0xFFFULL) != 0ULL ||
                            (ex_cu.dst_flag_va & 0xFFFULL) != 0ULL ||
                            ex_cu.dst_flag_pitch == 0u || (ex_cu.dst_flag_pitch & 63u) != 0u ||
                            ((ex_cu.dst_flag_pitch >> 6u) & 0xFFFFFF80u) != 0u ||
                            ex_cu.dst_flag_layer_size == 0u || (ex_cu.dst_flag_layer_size & 4095u) != 0u ||
                            (dst_stride % pa_bytes) != 0u) {
                            return NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        dst_pixel_va = ex_cu.dst_pixel_va;
                        dst_flag_va = ex_cu.dst_flag_va;
                        dst_flag_pitch_reg = static_cast<uint32_t>(
                            A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
                                .pitch = ex_cu.dst_flag_pitch,
                                .array_pitch = ex_cu.dst_flag_layer_size >> 2u).value);
                    } else {
                        NmA830Ubwc5Layout dst_ubwc{};
                        st = nm_a830_validate_ubwc5_surface(
                            dst_va, 0ULL, 0u, dst_w, dst_h, dst_stride, dst_fmt, 1u, 1u, 1u, &dst_ubwc);
                        if (st != NM_EMIT_OK) return st;
                        for (uint32_t r = 0u; r < cmd.resource_count; ++r) {
                            const auto &res = resources[cmd.resource_start + r];
                            if (res.gpu_addr.va == dst_va && res.gpu_addr.size_bytes != 0ULL &&
                                res.gpu_addr.size_bytes < dst_ubwc.total_bo_bytes) {
                                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                            }
                        }
                        dst_pixel_va = dst_va + dst_ubwc.pixel_offset;
                        dst_flag_va = dst_va;
                        dst_flag_pitch_reg = dst_ubwc.flag_pitch_reg_val;
                    }
                }

                const bool same_raw = (raw_src_fmt == raw_dst_fmt);
                const auto hw_src_fmt = same_raw ? map_a830_a2d_raw_copy_fmt(raw_src_fmt) : raw_src_fmt;
                const auto hw_dst_fmt = same_raw ? map_a830_a2d_raw_copy_fmt(raw_dst_fmt) : raw_dst_fmt;
                const enum a6xx_tile_mode src_tile =
                    (src_layout == NM_LAYOUT_TILED_6_3 || src_is_ubwc) ? TILE6_3 : TILE6_LINEAR;
                const enum a6xx_tile_mode dst_tile =
                    (dst_layout == NM_LAYOUT_TILED_6_3 || dst_is_ubwc) ? TILE6_3 : TILE6_LINEAR;
                enum a3xx_color_swap eff_src_swap = (src_tile != TILE6_LINEAR) ? WZYX : src_swap;
                const enum a6xx_format tpl_src_fmt =
                    map_a830_a2d_src_fmt(src_fmt, src_tile, hw_src_fmt, eff_src_swap);

                st = writer.ensure_budget(80u, n_bos + 2u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = emit_a830_a2d_copy_rect(
                    src_pixel_va, width, height, src_stride, 0u, 0u, width, height,
                    tpl_src_fmt, eff_src_swap, src_tile, src_srgb,
                    dst_pixel_va, dst_stride, 0u, 0u, dst_w, dst_h,
                    hw_dst_fmt, dst_swap, dst_tile, dst_srgb,
                    dst_ifmt, map_a830_a2d_half_precision(dst_fmt),
                    map_a830_a2d_output_ifmt(dst_fmt), false, false,
                    src_is_ubwc, src_flag_va, src_tpl_flag_pitch_reg,
                    dst_is_ubwc, dst_flag_va, dst_flag_pitch_reg, hw_rot);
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
                if (cp.tex_layout != NM_LAYOUT_LINEAR && cp.tex_layout != NM_LAYOUT_TILED_6_3 &&
                    cp.tex_layout != NM_LAYOUT_UBWC_4) {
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
                    if (cp.tex_layout == NM_LAYOUT_UBWC_4) {
                        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                    }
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
                const bool tex_is_ubwc = (cp.tex_layout == NM_LAYOUT_UBWC_4);
                const bool a2d_aligned =
                    ((cp.buf_va & 0x3FULL) == 0ULL) &&
                    ((cp.tex_va & 0x3FULL) == 0ULL) &&
                    ((cp.buf_bytes_per_row & 0x3Fu) == 0u) &&
                    ((cp.tex_bytes_per_row & 0x3Fu) == 0u);

                if (a2d_aligned) {
                    uint64_t tex_pixel_va = cp.tex_va;
                    uint64_t tex_flag_va = 0ULL;
                    NmA830Ubwc5Layout tex_ubwc{};
                    if (tex_is_ubwc && (cp.flags & 1u) != 0u) {
                        const uint64_t ex_px = cmd.inline_args[2];
                        const uint64_t ex_fl = cmd.inline_args[3];
                        const uint32_t ex_fp = static_cast<uint32_t>(cmd.inline_args[4] & 0xFFFFFFFFu);
                        const uint32_t ex_fls = static_cast<uint32_t>(cmd.inline_args[4] >> 32u);
                        uint32_t bw = 0u, bh = 0u, ucpp = 0u, pa_rel = 0u, h_al = 0u;
                        st = nm_a830_ubwc5_format_info(eff_fmt, 1u, &bw, &bh, &ucpp, &pa_rel, &h_al);
                        if (st != NM_EMIT_OK) return st;
                        const uint32_t pa_bytes = 1u << (pa_rel + 6u);
                        if (ex_px == 0ULL || (ex_px & 0xFFFULL) != 0ULL ||
                            ex_fl == 0ULL || (ex_fl & 0xFFFULL) != 0ULL ||
                            ex_fp == 0u || (ex_fp & 63u) != 0u || ((ex_fp >> 6u) & 0xFFFFFF80u) != 0u ||
                            ex_fls == 0u || (ex_fls & 4095u) != 0u ||
                            (cp.tex_bytes_per_row % pa_bytes) != 0u) {
                            return NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        tex_pixel_va = ex_px;
                        tex_flag_va = ex_fl;
                        tex_ubwc.flag_pitch_reg_val = static_cast<uint32_t>(
                            A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
                                .pitch = ex_fp, .array_pitch = ex_fls >> 2u).value);
                        tex_ubwc.tpl_flag_pitch_reg_val = static_cast<uint32_t>(
                            TPL1_A2D_SRC_TEXTURE_FLAG_PITCH(
                                A8XX, .tpl1_a2d_src_texture_flag_pitch = ex_fp).value);
                    } else if (tex_is_ubwc) {
                        st = nm_a830_validate_ubwc5_surface(
                            cp.tex_va, cp.tex_size_bytes, cp.tex_size_bytes != 0ULL ? 1u : 0u,
                            cp.tex_width, cp.tex_height, cp.tex_bytes_per_row,
                            eff_fmt, 1u, 1u, 1u, &tex_ubwc);
                        if (st != NM_EMIT_OK) return st;
                        tex_pixel_va = cp.tex_va + tex_ubwc.pixel_offset;
                        tex_flag_va = cp.tex_va;
                    } else if (cp.tex_layout == NM_LAYOUT_TILED_6_3) {
                        NmA740Tiled63Layout tiled{};
                        st = nm_a740_validate_tiled63_surface(
                            cp.tex_va, cp.tex_size_bytes, cp.tex_size_bytes != 0ULL ? 1u : 0u,
                            cp.tex_width, cp.tex_height, cp.tex_bytes_per_row,
                            eff_fmt, 1u, 1u, &tiled);
                        if (st != NM_EMIT_OK) return st;
                    }

                    const enum a6xx_tile_mode tex_tile =
                        (cp.tex_layout == NM_LAYOUT_TILED_6_3 || tex_is_ubwc) ? TILE6_3 : TILE6_LINEAR;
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
                    const bool src_ubwc = !b2t && tex_is_ubwc;
                    const bool dst_ubwc = b2t && tex_is_ubwc;

                    st = writer.ensure_budget(80u, n_bos + 2u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    st = emit_a830_a2d_copy_rect(
                        b2t ? cp.buf_va : tex_pixel_va,
                        b2t ? cp.copy_width : cp.tex_width,
                        b2t ? cp.copy_height : cp.tex_height,
                        b2t ? cp.buf_bytes_per_row : cp.tex_bytes_per_row,
                        b2t ? 0u : cp.origin_x,
                        b2t ? 0u : cp.origin_y,
                        cp.copy_width, cp.copy_height,
                        tpl_src_fmt, src_swap, src_tile, false,
                        b2t ? tex_pixel_va : cp.buf_va,
                        b2t ? cp.tex_bytes_per_row : cp.buf_bytes_per_row,
                        b2t ? cp.origin_x : 0u,
                        b2t ? cp.origin_y : 0u,
                        cp.copy_width, cp.copy_height,
                        copy_hw_fmt, dst_swap, dst_tile, false,
                        raw_ifmt, map_a830_a2d_half_precision(eff_fmt),
                        map_a830_a2d_output_ifmt(eff_fmt), false, true,
                        src_ubwc, src_ubwc ? tex_flag_va : 0ULL,
                        src_ubwc ? tex_ubwc.tpl_flag_pitch_reg_val : 0u,
                        dst_ubwc, dst_ubwc ? tex_flag_va : 0ULL,
                        dst_ubwc ? tex_ubwc.flag_pitch_reg_val : 0u);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }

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
                const bool is_tiled = (mp.layout == NM_LAYOUT_TILED_6_3);
                const bool is_ubwc = (mp.layout == NM_LAYOUT_UBWC_4);
                if (mp.layout != NM_LAYOUT_LINEAR && !is_tiled && !is_ubwc) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                if (mp.mip_levels < 2u || mp.mip_levels > 15u || mp.array_layers == 0u ||
                    mp.width0 == 0u || mp.height0 == 0u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (mp.base_va == 0ULL || (mp.base_va & (is_ubwc ? 0xFFFULL : 0x3FULL)) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                enum a3xx_color_swap sw{};
                enum adreno_2d_ifmt ifmt{};
                bool srgb = false;
                const enum a6xx_format hw_fmt = map_a830_pixel_format(mp.pixel_format, sw, ifmt, srgb);
                if (hw_fmt == FMT6_NONE) return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                const enum a6xx_tile_mode mip_tile =
                    (is_tiled || is_ubwc) ? TILE6_3 : TILE6_LINEAR;

                NmA740LinearMipLayout lay{};
                NmA830Ubwc5MipLayout ubwc_mip{};
                if (is_ubwc) {
                    st = nm_a830_compute_ubwc5_mip_layout(
                        mp.width0, mp.height0, mp.pixel_format, 1u,
                        mp.mip_levels, mp.array_layers, &ubwc_mip);
                    if (st != NM_EMIT_OK) return st;
                    if (mp.pitch0 != 0u && mp.pitch0 != ubwc_mip.base.pixel_pitch) {
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    if (mp.total_size_bytes != 0ULL &&
                        mp.total_size_bytes < ubwc_mip.base.total_bo_bytes) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                } else {
                    st = is_tiled
                        ? nm_a740_compute_tiled63_mip_layout_ex(
                              mp.width0, mp.height0, mp.pixel_format, mp.mip_levels, mp.array_layers,
                              mp.pitch0, &lay)
                        : nm_a740_compute_linear_mip_layout_ex(
                              mp.width0, mp.height0, mp.pixel_format, mp.mip_levels, mp.array_layers,
                              mp.pitch0, &lay);
                    if (st != NM_EMIT_OK) return st;
                    if (mp.total_size_bytes != 0ULL && mp.total_size_bytes < lay.total_bo_bytes) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                }
                const uint32_t layer_stride = is_ubwc
                    ? ubwc_mip.base.pixel_layer_size
                    : (mp.layer_size_bytes ? mp.layer_size_bytes : lay.layer_size_bytes);
                enum a3xx_color_swap eff_src_sw = (is_tiled || is_ubwc) ? WZYX : sw;
                const enum a6xx_format tpl_src_fmt =
                    map_a830_a2d_src_fmt(mp.pixel_format, mip_tile, hw_fmt, eff_src_sw);

                for (uint32_t layer = 0u; layer < mp.array_layers; ++layer) {
                    const uint64_t layer_base = is_ubwc
                        ? (mp.base_va + ubwc_mip.base.pixel_offset +
                           static_cast<uint64_t>(layer) * layer_stride)
                        : (mp.base_va + static_cast<uint64_t>(layer) * layer_stride);
                    const uint64_t flag_layer_base = is_ubwc
                        ? (mp.base_va + static_cast<uint64_t>(layer) * ubwc_mip.base.flag_layer_size)
                        : 0ULL;
                    for (uint32_t lvl = 0u; lvl + 1u < mp.mip_levels; ++lvl) {
                        const uint32_t sw_px = std::max<uint32_t>(1u, mp.width0 >> lvl);
                        const uint32_t sh_px = std::max<uint32_t>(1u, mp.height0 >> lvl);
                        const uint32_t dw_px = std::max<uint32_t>(1u, mp.width0 >> (lvl + 1u));
                        const uint32_t dh_px = std::max<uint32_t>(1u, mp.height0 >> (lvl + 1u));
                        const uint64_t src_px_va = layer_base +
                            (is_ubwc ? ubwc_mip.pixel_level_offset[lvl] : lay.level_offset[lvl]);
                        const uint64_t dst_px_va = layer_base +
                            (is_ubwc ? ubwc_mip.pixel_level_offset[lvl + 1u] : lay.level_offset[lvl + 1u]);
                        const uint32_t src_p =
                            is_ubwc ? ubwc_mip.pixel_level_pitch[lvl] : lay.level_pitch[lvl];
                        const uint32_t dst_p =
                            is_ubwc ? ubwc_mip.pixel_level_pitch[lvl + 1u] : lay.level_pitch[lvl + 1u];
                        const uint64_t src_fva =
                            is_ubwc ? (flag_layer_base + ubwc_mip.flag_level_offset[lvl]) : 0ULL;
                        const uint64_t dst_fva =
                            is_ubwc ? (flag_layer_base + ubwc_mip.flag_level_offset[lvl + 1u]) : 0ULL;
                        const uint32_t src_tpl_fp = is_ubwc
                            ? static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_FLAG_PITCH(
                                  A8XX, .tpl1_a2d_src_texture_flag_pitch = ubwc_mip.flag_level_pitch[lvl]).value)
                            : 0u;
                        const uint32_t dst_rb_fp = is_ubwc
                            ? static_cast<uint32_t>(A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
                                  .pitch = ubwc_mip.flag_level_pitch[lvl + 1u],
                                  .array_pitch = ubwc_mip.base.flag_layer_size >> 2u).value)
                            : 0u;

                        st = writer.ensure_budget(104u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = attach_refs_for(ci);
                        if (st != NM_EMIT_OK) return st;
                        st = emit_a830_a2d_copy_rect(
                            src_px_va, sw_px, sh_px, src_p,
                            0u, 0u, sw_px, sh_px, tpl_src_fmt, eff_src_sw, mip_tile, srgb,
                            dst_px_va, dst_p,
                            0u, 0u, dw_px, dh_px, hw_fmt, sw, mip_tile, srgb,
                            ifmt, map_a830_a2d_half_precision(mp.pixel_format),
                            map_a830_a2d_output_ifmt(mp.pixel_format), true, false,
                            is_ubwc, src_fva, src_tpl_fp,
                            is_ubwc, dst_fva, dst_rb_fp);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_barrier(true, true, true);
                        if (st != NM_EMIT_OK) return st;
                    }
                }
                break;
            }

            case NM_CMD_BARRIER: {
                if (writer.in_pass()) {
                    st = writer.ensure_budget(16u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_sysmem_feedback_barrier();
                    if (st != NM_EMIT_OK) return st;
                } else {
                    const bool flush = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_FLUSH) != 0u;
                    const bool inv = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE) != 0u;
                    const uint32_t src_stages = static_cast<uint32_t>(cmd.inline_args[0] & 0xFFFFFFFFu);
                    const uint32_t dst_stages = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                    const uint32_t res_hints = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                    st = writer.ensure_budget(28u, 0u, 0u, NM_IB_SEG_HAS_POST_BARRIER);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_barrier_ex(flush, inv, src_stages, dst_stages, res_hints);
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_WRITE_TIMESTAMP: {
                const uint64_t dst_va = cmd.inline_args[0];
                if (dst_va == 0ULL || (dst_va & 7ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                const uint32_t seg_flag = writer.in_pass() ? NM_IB_SEG_CONTAINS_RENDER_PASS : 0u;
                st = writer.ensure_budget(8u, n_bos + 1u, n_relocs, seg_flag);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;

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
                if (event_va == 0ULL) break;
                if ((event_va & 7ULL) != 0ULL) return NM_EMIT_ERR_INVALID_ALIGNMENT;
                const uint32_t seg_flag =
                    writer.in_pass() ? NM_IB_SEG_CONTAINS_RENDER_PASS : NM_IB_SEG_HAS_POST_BARRIER;
                st = writer.ensure_budget(36u, n_bos + 1u, n_relocs, seg_flag);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_barrier(true, true, true, true);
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
                const uint32_t seg_flag =
                    writer.in_pass() ? NM_IB_SEG_CONTAINS_RENDER_PASS : NM_IB_SEG_HAS_POST_BARRIER;
                st = writer.ensure_budget(40u, n_bos + (event_va ? 1u : 0u), n_relocs, seg_flag);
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
                st = writer.emit_barrier(true, true, true, true);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            default:
                return NM_EMIT_ERR_INVALID_COMMAND_OPCODE;
        }
    }

    NmEmitStatus finish_st = writer.finish(out);
    if (finish_st == NM_EMIT_OK) {
        record_a830_pass_emit_stats(batch_gmem_emitted, batch_sysmem_emitted,
                                    batch_msaa_gmem_emitted, batch_fb_gmem_kept,
                                    batch_fb_sysmem_demoted);
    }
    return finish_st;
}

NmEmitStatus serialize_segmented_batch_to_rd(const SegmentedBatch &batch, uint64_t base_ib_va,
                                             std::vector<uint8_t> &rd_out) {
    if (base_ib_va == 0ULL || (base_ib_va & 0xFFFULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    rd_out.clear();

    const uint64_t chip_id = NM_ADRENO830_CHIP_ID;
    append_rd_section(rd_out, 14u, &chip_id, sizeof(chip_id));

    const char tag[] = "NativeMetal-pm4-a830";
    append_rd_section(rd_out, 2u, tag, static_cast<uint32_t>(sizeof(tag)));

    uint64_t cur_va = base_ib_va;
    std::vector<std::pair<uint64_t, uint32_t>> cs_entries;
    const uint32_t ib2_pkt7_hdr = pm4_pkt7_hdr(static_cast<uint8_t>(CP_INDIRECT_BUFFER), 3u);
    size_t matched_patches_total = 0u;

    for (const auto &seg : batch.segments) {
        if (seg.word_count == 0u) continue;
        if (static_cast<uint64_t>(seg.word_offset) + seg.word_count > batch.words.size()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t ib1_byte_len = seg.word_count * 4u;

        struct PlacedIb2 {
            uint32_t src_off;
            uint32_t word_cnt;
            uint32_t bo_byte_off;
        };
        std::vector<PlacedIb2> placed;
        std::vector<const NmPm4Ib2Patch *> seg_patches;
        uint32_t cursor = ib1_byte_len;
        for (const auto &p : batch.ib2_patches) {
            if (p.segment_index != seg.ib_index) continue;
            if (p.ib2_word_count == 0u || p.ib2_word_count > 0xFFFFFu ||
                static_cast<uint64_t>(p.ib2_word_offset) + p.ib2_word_count > batch.ib2_words.size()) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (p.ib1_word_offset == 0u ||
                static_cast<uint64_t>(p.ib1_word_offset) + 2ULL > seg.word_count) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            seg_patches.push_back(&p);
            bool seen = false;
            for (const auto &pl : placed) {
                if (pl.src_off == p.ib2_word_offset && pl.word_cnt == p.ib2_word_count) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                cursor = (cursor + 63u) & ~63u;
                placed.push_back({p.ib2_word_offset, p.ib2_word_count, cursor});
                cursor += p.ib2_word_count * 4u;
            }
        }
        const uint32_t total_byte_len = placed.empty() ? ib1_byte_len : cursor;
        const uint32_t aligned_len = (total_byte_len + 4095u) & ~4095u;

        const uint32_t gpuaddr[3] = {
            static_cast<uint32_t>(cur_va & 0xFFFFFFFFu),
            aligned_len,
            static_cast<uint32_t>((cur_va >> 32u) & 0xFFFFFFFFu),
        };
        append_rd_section(rd_out, 3u, gpuaddr, sizeof(gpuaddr));

        std::vector<uint8_t> bo_data(aligned_len, 0u);
        std::memcpy(bo_data.data(), batch.words.data() + seg.word_offset, ib1_byte_len);
        for (const auto &pl : placed) {
            std::memcpy(bo_data.data() + pl.bo_byte_off,
                        batch.ib2_words.data() + pl.src_off,
                        static_cast<size_t>(pl.word_cnt) * 4u);
        }
        const uint32_t fs_tex_pkt7_hdr = pm4_pkt7_hdr(static_cast<uint8_t>(CP_LOAD_STATE6_FRAG), 3u);
        const uint32_t fs_tex_base_pkt4_hdr = pm4_pkt4_hdr(REG_A6XX_SP_PS_TEXMEMOBJ_BASE, 2u);
        for (const NmPm4Ib2Patch *p : seg_patches) {
            uint32_t prev_w = 0u;
            std::memcpy(&prev_w, bo_data.data() + (p->ib1_word_offset - 1u) * 4u, 4u);
            bool valid_patch = false;
            if (static_cast<uint64_t>(p->ib1_word_offset) + 3ULL <= seg.word_count &&
                prev_w == ib2_pkt7_hdr) {
                uint32_t sz_w = 0u;
                std::memcpy(&sz_w, bo_data.data() + (p->ib1_word_offset + 2u) * 4u, 4u);
                valid_patch = (sz_w == p->ib2_word_count);
            } else if (p->ib1_word_offset >= 2u) {
                uint32_t hdr2_w = 0u;
                std::memcpy(&hdr2_w, bo_data.data() + (p->ib1_word_offset - 2u) * 4u, 4u);
                if (hdr2_w == fs_tex_pkt7_hdr &&
                    (prev_w & 0x003FC000u) == 0x00124000u &&
                    ((prev_w >> 22u) * 16u) == p->ib2_word_count) {
                    valid_patch = true;
                }
            }
            if (!valid_patch && prev_w == fs_tex_base_pkt4_hdr &&
                (p->ib2_word_count % 16u) == 0u && p->ib2_word_count <= 128u) {
                valid_patch = true;
            }
            if (!valid_patch) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            uint64_t target_va = 0ULL;
            for (const auto &pl : placed) {
                if (pl.src_off == p->ib2_word_offset && pl.word_cnt == p->ib2_word_count) {
                    target_va = cur_va + pl.bo_byte_off;
                    break;
                }
            }
            const uint32_t va_lo = static_cast<uint32_t>(target_va & 0xFFFFFFFFu);
            const uint32_t va_hi = static_cast<uint32_t>((target_va >> 32u) & 0xFFFFFFFFu);
            std::memcpy(bo_data.data() + p->ib1_word_offset * 4u, &va_lo, 4u);
            std::memcpy(bo_data.data() + (p->ib1_word_offset + 1u) * 4u, &va_hi, 4u);
        }
        append_rd_section(rd_out, 12u, bo_data.data(), aligned_len);

        matched_patches_total += seg_patches.size();
        cs_entries.emplace_back(cur_va, seg.word_count);
        cur_va += aligned_len;
    }
    if (matched_patches_total != batch.ib2_patches.size()) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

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
                                     const NmPm4OqConfig *oq_config,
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
            lim.enable_gmem_ib2 = (config->flags & NM_PM4_EMIT_FLAG_GMEM_IB2) != 0u;
            lim.skip_reloc_tables = (config->flags & NM_PM4_EMIT_FLAG_NO_RELOC_TABLES) != 0u;
            lim.prefer_gmem_1x = (config->flags & NM_PM4_EMIT_FLAG_PREFER_GMEM_1X) != 0u;
            lim.lrz_scratch_va = config->lrz_scratch_va;
            lim.lrz_scratch_bytes = config->lrz_scratch_bytes;
            lim.lrz_tracker = config->lrz_tracker;
            lim.vsc_bo_va = config->vsc_bo_va;
            lim.vsc_bo_bytes = config->vsc_bo_bytes;
        }
        if (oq_config) {
            lim.oq_scratch_va = oq_config->scratch_va;
            lim.oq_scratch_bytes = oq_config->scratch_bytes;
            lim.oq_scratch_token = oq_config->scratch_token;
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
    return emit_a830_c_impl(batch_bytes, batch_len, expected_as_generation, config, nullptr, 1,
                            out_result);
}

NmEmitStatus nm_pm4_a830_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result) {
    return emit_a830_c_impl(batch_bytes, batch_len, expected_as_generation, config, nullptr, 0,
                            out_result);
}

NmEmitStatus nm_pm4_a830_emit_batch_with_oq(const uint8_t *batch_bytes, size_t batch_len,
                                            uint64_t expected_as_generation,
                                            const NmPm4EmitConfig *config,
                                            const NmPm4OqConfig *oq_config,
                                            NmPm4SegmentedResult *out_result) {
    return emit_a830_c_impl(batch_bytes, batch_len, expected_as_generation, config, oq_config, 1,
                            out_result);
}

NmEmitStatus nm_pm4_a830_emit_batch_inprocess_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result) {
    return emit_a830_c_impl(batch_bytes, batch_len, expected_as_generation, config, oq_config, 0,
                            out_result);
}

NmEmitStatus nm_pm4_a830_compile_pso_draw_state(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count) {
    if (!pl || !out_words || !out_word_count) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    *out_word_count = 0u;
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    try {
#endif
        nm::pm4::IbLimits lim{};
        lim.chip_id = NM_ADRENO830_CHIP_ID;
        lim.max_segments = 1u;
        lim.emit_ib1_preamble = false;
        lim.max_dwords_per_ib = 1024u;
        nm::pm4::a830::Gen8IbWriter w(lim);
        NmEmitStatus st = w.ensure_budget(512u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
        if (st != NM_EMIT_OK) return st;
        st = nm::pm4::a830::emit_render_pipeline_state_immutable(w, *pl, mrt_ext, link_ext, ext2);
        if (st != NM_EMIT_OK) return st;
        nm::pm4::SegmentedBatch batch{};
        st = w.finish(batch);
        if (st != NM_EMIT_OK) return st;
        const uint32_t cnt = static_cast<uint32_t>(batch.words.size());
        if (cnt == 0u || cnt > 0xFFFFu) return NM_EMIT_ERR_INVALID_ARGUMENT;
        if (cnt > out_capacity_words) {
            *out_word_count = cnt;
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        std::memcpy(out_words, batch.words.data(), static_cast<size_t>(cnt) * sizeof(uint32_t));
        *out_word_count = cnt;
        return NM_EMIT_OK;
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    } catch (const std::bad_alloc &) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    } catch (...) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
#endif
}

NmEmitStatus nm_pm4_a830_compile_pso_draw_state_binning(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count) {
    if (!pl || !out_words || !out_word_count) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    *out_word_count = 0u;
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    try {
#endif
        nm::pm4::IbLimits lim{};
        lim.chip_id = NM_ADRENO830_CHIP_ID;
        lim.max_segments = 1u;
        lim.emit_ib1_preamble = false;
        lim.max_dwords_per_ib = 1024u;
        nm::pm4::a830::Gen8IbWriter w(lim);
        NmEmitStatus st = w.ensure_budget(512u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
        if (st != NM_EMIT_OK) return st;
        st = nm::pm4::a830::emit_render_pipeline_state_binning_immutable(
            w, *pl, mrt_ext, link_ext, ext2);
        if (st != NM_EMIT_OK) return st;
        nm::pm4::SegmentedBatch batch{};
        st = w.finish(batch);
        if (st != NM_EMIT_OK) return st;
        const uint32_t cnt = static_cast<uint32_t>(batch.words.size());
        if (cnt == 0u || cnt > 0xFFFFu) return NM_EMIT_ERR_INVALID_ARGUMENT;
        if (cnt > out_capacity_words) {
            *out_word_count = cnt;
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        std::memcpy(out_words, batch.words.data(), static_cast<size_t>(cnt) * sizeof(uint32_t));
        *out_word_count = cnt;
        return NM_EMIT_OK;
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    } catch (const std::bad_alloc &) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    } catch (...) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
#endif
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
    if (result->ib2_word_count > 0u && result->ib2_words) {
        batch.ib2_words.assign(result->ib2_words, result->ib2_words + result->ib2_word_count);
    }
    if (result->ib2_patch_count > 0u && result->ib2_patches) {
        batch.ib2_patches.assign(result->ib2_patches, result->ib2_patches + result->ib2_patch_count);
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
