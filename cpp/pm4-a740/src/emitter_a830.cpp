// SPDX-License-Identifier: BSD-2-Clause-Patent
// Independent Adreno 830 (Gen8 / 0x44050001) Compute + 2D Blit + Sysmem 3D PM4 Emitter (Phases 2-3).
// Cross-checked against Mesa 6faf5977d56f (tu_cmd_buffer.cc, tu_pipeline.cc, tu_shader.cc,
// tu_clear_blit.cc, tu_query_pool.cc, freedreno_gpu_event.h, freedreno_devices.py) and
// Sm8750Gpu (A830HwInit.h, A830Regs.h, A830SelfTest.cpp).
// Strictly CP_PROTECT-clean and zero shared mutable state with A740/A750.

#include "gen8_ib_writer.hpp"
#include "sysmem_3d_a830.hpp"

#include "pm4_a740/descriptors_a740.h"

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

    A830PassState pstate{};
    A830PassOqState pass_oq{};

    auto close_oq_if_open = [&]() -> NmEmitStatus {
        if (!pstate.oq_hw_open || pstate.oq_slot_idx < 0) return NM_EMIT_OK;
        const uint64_t slot_va =
            limits.oq_scratch_va + static_cast<uint64_t>(pstate.oq_slot_idx) * 32ULL;
        NmEmitStatus s = emit_oq_end(writer, slot_va);
        if (s != NM_EMIT_OK) return s;
        pstate.oq_hw_open = false;
        return NM_EMIT_OK;
    };

    auto ensure_oq_open_for_draw = [&]() -> NmEmitStatus {
        if (pstate.oq_slot_idx < 0 || pstate.oq_hw_open) return NM_EMIT_OK;
        const uint64_t slot_va =
            limits.oq_scratch_va + static_cast<uint64_t>(pstate.oq_slot_idx) * 32ULL;
        NmEmitStatus s = emit_oq_begin(writer, slot_va, false);
        if (s != NM_EMIT_OK) return s;
        pstate.oq_hw_open = true;
        return NM_EMIT_OK;
    };

    auto prepare_draw_common = [&](uint32_t ci, uint32_t base_budget) -> NmEmitStatus {
        const uint32_t oq_dw = (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) ? 10u : 0u;
        const uint32_t fb_dw = (pstate.pass_raster_order_feedback || pstate.cur_pipe_reads_fb) ? 16u : 0u;
        const uint32_t bl_dw = pstate.gfx_bindless_dirty ? 4u : 0u;
        NmEmitStatus s = writer.ensure_budget(
            base_budget + oq_dw + fb_dw + bl_dw,
            commands[ci].resource_count, cmd_reloc_count[ci],
            NM_IB_SEG_CONTAINS_RENDER_PASS);
        if (s != NM_EMIT_OK) return s;
        s = attach_refs_for(ci);
        if (s != NM_EMIT_OK) return s;
        if (pstate.gfx_bindless_dirty) {
            s = emit_graphics_bindless_invalidate(writer);
            if (s != NM_EMIT_OK) return s;
            pstate.gfx_bindless_dirty = false;
        }
        if (pstate.pass_raster_order_feedback || pstate.cur_pipe_reads_fb) {
            s = writer.emit_sysmem_feedback_barrier();
            if (s != NM_EMIT_OK) return s;
        }
        return ensure_oq_open_for_draw();
    };

    for (uint32_t ci = 0u; ci < hdr.command_count; ++ci) {
        const auto &cmd = commands[ci];
        emit_set_current_command(ci, cmd.opcode);
        const uint32_t n_bos = cmd.resource_count;
        const uint32_t n_relocs = cmd_reloc_count[ci];

        switch (cmd.opcode) {
            case NM_CMD_NOP:
                break;

            // Contract 7: Scanout present stays explicitly rejected until Phase 5.
            case NM_CMD_PRESENT_SCANOUT:
                return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);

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
                if (rp.render_mode != NM_RENDER_MODE_SYSMEM || rp.color_count > 8u) {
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

                st = writer.begin_pass(pass_id, unsplittable);
                if (st != NM_EMIT_OK) return st;

                st = emit_sysmem_render_pass_begin_mrt(
                    writer, rp, resolve_mask ? resolve_colors : nullptr, resolve_mask,
                    raster_order_feedback, sep_stencil_ptr);
                if (st != NM_EMIT_OK) return st;

                if (!pass_oq.slots.empty()) {
                    st = emit_oq_init(writer, limits.oq_scratch_va,
                                      static_cast<uint32_t>(pass_oq.slots.size()), true);
                    if (st != NM_EMIT_OK) return st;
                }

                pstate.rt_w = rp.render_width;
                pstate.rt_h = rp.render_height;
                pstate.samples = rp.sample_count ? rp.sample_count : 1u;
                pstate.pass_raster_order_feedback = raster_order_feedback;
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

                st = close_oq_if_open();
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
                pstate = A830PassState{};
                pass_oq = A830PassOqState{};
                break;
            }

            case NM_CMD_BIND_RENDER_PIPELINE: {
                if (!writer.in_pass() || cmd.payload_bytes < sizeof(NmRenderPipelinePayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t sds_va = cmd.inline_args[2];
                const uint64_t sds_dw_raw = cmd.inline_args[3];
                if ((sds_va != 0ULL || sds_dw_raw != 0ULL) &&
                    (sds_va == 0ULL || (sds_va & 0xFULL) != 0ULL ||
                     sds_dw_raw == 0ULL || sds_dw_raw > 0xFFFFULL)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t sds_dwords = static_cast<uint32_t>(sds_dw_raw);
                const uint8_t *cur_pipe_ptr = batch_bytes + hdr.payload_offset + cmd.payload_offset;
                if (pstate.last_pipe_valid &&
                    cmd.payload_bytes == pstate.last_pipe_len &&
                    pstate.last_sds_va == sds_va &&
                    pstate.last_sds_dwords == sds_dwords &&
                    std::memcmp(cur_pipe_ptr,
                                batch_bytes + hdr.payload_offset + pstate.last_pipe_off,
                                cmd.payload_bytes) == 0) {
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }

                const uint32_t off_mrt = static_cast<uint32_t>(sizeof(NmRenderPipelinePayload));
                const uint32_t off_link = off_mrt + static_cast<uint32_t>(sizeof(NmRenderPipelineMrtExtPayload));
                const uint32_t off_ext2 = off_link + static_cast<uint32_t>(sizeof(NmRenderPipelineLinkageExtPayload));
                const uint32_t off_bin = off_ext2 + static_cast<uint32_t>(sizeof(NmRenderPipelineExt2Payload));

                NmRenderPipelinePayload rp_pl{};
                std::memcpy(&rp_pl, cur_pipe_ptr, sizeof(rp_pl));
                NmRenderPipelineMrtExtPayload mrt_ext{};
                const NmRenderPipelineMrtExtPayload *mrt_ext_ptr = nullptr;
                NmRenderPipelineLinkageExtPayload link_ext{};
                const NmRenderPipelineLinkageExtPayload *link_ext_ptr = nullptr;
                NmRenderPipelineExt2Payload ext2{};
                const NmRenderPipelineExt2Payload *ext2_ptr = nullptr;
                if (cmd.payload_bytes >= off_link) {
                    std::memcpy(&mrt_ext, cur_pipe_ptr + off_mrt, sizeof(mrt_ext));
                    mrt_ext_ptr = &mrt_ext;
                }
                if (cmd.payload_bytes >= off_ext2) {
                    std::memcpy(&link_ext, cur_pipe_ptr + off_link, sizeof(link_ext));
                    link_ext_ptr = &link_ext;
                }
                if (cmd.payload_bytes >= off_bin) {
                    std::memcpy(&ext2, cur_pipe_ptr + off_ext2, sizeof(ext2));
                    ext2_ptr = &ext2;
                }

                const uint32_t pipe_budget = (sds_va != 0ULL) ? 112u : 460u;
                st = writer.ensure_budget(pipe_budget, n_bos, n_relocs, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;

                if (sds_va != 0ULL) {
                    if (pstate.last_sds_va != sds_va || pstate.last_sds_dwords != sds_dwords) {
                        st = writer.emit_draw_state_group(0u, sds_va, sds_dwords);
                        if (st != NM_EMIT_OK) return st;
                    }
                    st = emit_render_pipeline_state_dynamic(writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                    if (st != NM_EMIT_OK) return st;
                    pstate.last_sds_va = sds_va;
                    pstate.last_sds_dwords = sds_dwords;
                } else {
                    if (pstate.last_sds_va != 0ULL) {
                        st = writer.emit_disable_all_draw_states();
                        if (st != NM_EMIT_OK) return st;
                        pstate.last_sds_va = 0ULL;
                        pstate.last_sds_dwords = 0u;
                    }
                    st = emit_render_pipeline_state(writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                    if (st != NM_EMIT_OK) return st;
                }

                // Standalone STENCIL8 forces LATE_Z + fs_disable=false so HW executes late stencil.
                if (pstate.ds_is_s8_only) {
                    st = writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = A6XX_LATE_Z));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = A6XX_LATE_Z));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_reg32(RB_RENDER_CNTL(
                        A8XX, .fs_disable = false, .raster_mode = TYPE_TILED, .raster_direction = LR_TB));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_reg32(GRAS_SU_RENDER_CNTL(A8XX, .fs_disable = false));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_reg32(SP_RENDER_CNTL(A8XX, .fs_disable = false));
                    if (st != NM_EMIT_OK) return st;
                }

                const auto valid_r = [](uint32_t r) { return r < 0xFCu; };
                const uint32_t pipe_d_reg = mrt_ext_ptr ? mrt_ext_ptr->fs_depth_regid : 0xFCu;
                const uint32_t pipe_m_reg = mrt_ext_ptr ? mrt_ext_ptr->fs_smask_regid : 0xFCu;
                const uint32_t pipe_s_reg = link_ext_ptr ? link_ext_ptr->fs_stencilref_regid : 0xFCu;
                pstate.pipe_has_a2c_or_ss =
                    (ext2_ptr && ((ext2_ptr->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u)) ||
                    (link_ext_ptr && ((link_ext_ptr->flags & NM_LINK_FLAG_SAMPLE_SHADING) != 0u));
                pstate.pipe_base_late_z =
                    pstate.ds_is_s8_only ||
                    (link_ext_ptr && ((link_ext_ptr->flags & NM_LINK_FLAG_FORCE_LATE_Z) != 0u)) ||
                    valid_r(pipe_d_reg) || valid_r(pipe_m_reg) || valid_r(pipe_s_reg);
                if (pstate.oq_slot_idx >= 0 && pstate.pipe_has_a2c_or_ss && !pstate.pipe_base_late_z) {
                    st = writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = A6XX_LATE_Z));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = A6XX_LATE_Z));
                    if (st != NM_EMIT_OK) return st;
                }

                pstate.pipe_bound = true;
                pstate.cur_pipe_reads_fb = ((rp_pl.fs_flags >> 8u) & 0xFFu) != 0u;
                pstate.cull_mode = rp_pl.cull_mode;
                pstate.front_cw = (rp_pl.front_facing_cw != 0u);
                pstate.vs_sideband_cnt = compute_vs_sideband_cnt(rp_pl);
                pstate.vs_dp_offset = ext2_ptr ? ext2_ptr->vs_driver_param_offset_vec4 : 0u;
                pstate.vs_dp_dwords = ext2_ptr ? ext2_ptr->vs_driver_param_dwords : 0u;
                pstate.last_pipe_valid = true;
                pstate.last_pipe_off = cmd.payload_offset;
                pstate.last_pipe_len = cmd.payload_bytes;
                pstate.last_dbias_valid = false;
                pstate.last_pf_valid = false;
                pstate.last_vi_valid = false;
                pstate.last_vs_dp_valid = false;
                break;
            }

            case NM_CMD_SET_VIEWPORT_SCISSOR: {
                if (!writer.in_pass() ||
                    cmd.payload_bytes < sizeof(NmViewportScissorPayload) ||
                    (cmd.payload_bytes % sizeof(NmViewportScissorPayload)) != 0u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint8_t *cur_vp_ptr = batch_bytes + hdr.payload_offset + cmd.payload_offset;
                if (pstate.last_vp_valid &&
                    cmd.payload_bytes == pstate.last_vp_len &&
                    std::memcmp(cur_vp_ptr,
                                batch_bytes + hdr.payload_offset + pstate.last_vp_off,
                                cmd.payload_bytes) == 0) {
                    break;
                }
                const uint32_t count =
                    cmd.payload_bytes / static_cast<uint32_t>(sizeof(NmViewportScissorPayload));
                if (count == 0u || count > 16u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                NmViewportScissorPayload vps[16]{};
                std::memcpy(vps, cur_vp_ptr, cmd.payload_bytes);
                st = writer.ensure_budget(32u * count + 16u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                st = emit_viewports_scissors_state(writer, vps, count, pstate.rt_w, pstate.rt_h);
                if (st != NM_EMIT_OK) return st;
                pstate.last_vp_valid = true;
                pstate.last_vp_off = cmd.payload_offset;
                pstate.last_vp_len = cmd.payload_bytes;
                break;
            }

            case NM_CMD_SET_VERTEX_BUFFERS: {
                if (!writer.in_pass() || cmd.payload_bytes < sizeof(NmVertexInputPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint8_t *cur_vi_ptr = batch_bytes + hdr.payload_offset + cmd.payload_offset;
                if (pstate.last_vi_valid &&
                    cmd.payload_bytes == pstate.last_vi_len &&
                    std::memcmp(cur_vi_ptr,
                                batch_bytes + hdr.payload_offset + pstate.last_vi_off,
                                cmd.payload_bytes) == 0) {
                    st = attach_refs_for(ci);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }
                NmVertexInputPayload vi{};
                std::memcpy(&vi, cur_vi_ptr, sizeof(vi));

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
                        pstate.last_vi_valid &&
                        vi.attr_count == pstate.last_vi_attr_count &&
                        cur_instanced_mask == pstate.last_vi_instanced_mask &&
                        (vi.attr_count == 0u ||
                         std::memcmp(vi.attrs, pstate.last_vi_attrs,
                                     vi.attr_count * sizeof(NmVertexAttributeDesc)) == 0)) {
                        attrs_same = true;
                    }
                }
                const uint32_t budget = attrs_same ? (vi.binding_count * 4u + 4u) : 204u;
                st = writer.ensure_budget(budget, n_bos, n_relocs, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = attrs_same ? emit_vertex_input_buffers_only(writer, vi)
                                : emit_vertex_input_state(writer, vi, pstate.vs_sideband_cnt);
                if (st != NM_EMIT_OK) return st;
                pstate.last_vi_valid = true;
                pstate.last_vi_off = cmd.payload_offset;
                pstate.last_vi_len = cmd.payload_bytes;
                if (!attrs_same) {
                    pstate.last_vi_attr_count = vi.attr_count;
                    pstate.last_vi_instanced_mask = cur_instanced_mask;
                    if (vi.attr_count > 0u) {
                        std::memcpy(pstate.last_vi_attrs, vi.attrs,
                                    vi.attr_count * sizeof(NmVertexAttributeDesc));
                    }
                }
                break;
            }

            case NM_CMD_SET_DEPTH_STENCIL_STATE: {
                if (!writer.in_pass() || cmd.payload_bytes < sizeof(NmDepthStencilPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmDepthStencilPayload ds{};
                std::memcpy(&ds, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(ds));
                if (!pstate.has_depth_plane) {
                    ds.depth_test_enable = 0u;
                    ds.depth_write_enable = 0u;
                }
                if (!pstate.has_stencil_plane) {
                    ds.stencil_enable = 0u;
                    ds.stencil_front_word = 0u;
                    ds.stencil_back_word = 0u;
                    ds.stencil_read_write_mask = 0u;
                }
                if (pstate.last_ds_valid && std::memcmp(&ds, &pstate.last_ds, sizeof(ds)) == 0) {
                    break;
                }
                st = writer.ensure_budget(24u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                st = emit_depth_stencil_state(writer, ds);
                if (st != NM_EMIT_OK) return st;
                pstate.last_ds_valid = true;
                pstate.last_ds = ds;
                break;
            }

            case NM_CMD_SET_DEPTH_BIAS: {
                if (!writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (pstate.last_dbias_valid &&
                    pstate.last_dbias_a0 == cmd.inline_args[0] &&
                    pstate.last_dbias_a1 == cmd.inline_args[1] &&
                    pstate.last_dbias_a2 == cmd.inline_args[2]) {
                    break;
                }
                const uint32_t bias_u = static_cast<uint32_t>(cmd.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t slope_u = static_cast<uint32_t>(cmd.inline_args[0] >> 32u);
                const uint32_t clamp_u = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t clip_clamp = static_cast<uint32_t>(cmd.inline_args[1] >> 32u);
                const uint32_t db_flags = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                float bias{}, slope{}, clamp{};
                std::memcpy(&bias, &bias_u, 4u);
                std::memcpy(&slope, &slope_u, 4u);
                std::memcpy(&clamp, &clamp_u, 4u);
                if ((db_flags & NM_DEPTH_BIAS_FLAG_HAS_CULL_STATE) != 0u) {
                    pstate.cull_mode = (db_flags >> NM_DEPTH_BIAS_CULL_SHIFT) & NM_DEPTH_BIAS_CULL_MASK;
                    pstate.front_cw = (db_flags & NM_DEPTH_BIAS_FLAG_FRONT_CW) != 0u;
                }
                st = writer.ensure_budget(18u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                st = emit_depth_bias_state(writer, bias, slope, clamp, clip_clamp, db_flags,
                                           pstate.cull_mode, pstate.front_cw);
                if (st != NM_EMIT_OK) return st;
                pstate.last_dbias_valid = true;
                pstate.last_dbias_a0 = cmd.inline_args[0];
                pstate.last_dbias_a1 = cmd.inline_args[1];
                pstate.last_dbias_a2 = cmd.inline_args[2];
                pstate.last_pipe_valid = false;
                break;
            }

            case NM_CMD_SET_BLEND_COLOR: {
                if (!writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (pstate.last_blend_valid &&
                    pstate.last_blend_a0 == cmd.inline_args[0] &&
                    pstate.last_blend_a1 == cmd.inline_args[1]) {
                    break;
                }
                const uint32_t r_u = static_cast<uint32_t>(cmd.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t g_u = static_cast<uint32_t>(cmd.inline_args[0] >> 32u);
                const uint32_t b_u = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t a_u = static_cast<uint32_t>(cmd.inline_args[1] >> 32u);
                float r{}, g{}, b{}, a{};
                std::memcpy(&r, &r_u, 4u);
                std::memcpy(&g, &g_u, 4u);
                std::memcpy(&b, &b_u, 4u);
                std::memcpy(&a, &a_u, 4u);
                st = writer.ensure_budget(8u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                st = emit_blend_color_state(writer, r, g, b, a);
                if (st != NM_EMIT_OK) return st;
                pstate.last_blend_valid = true;
                pstate.last_blend_a0 = cmd.inline_args[0];
                pstate.last_blend_a1 = cmd.inline_args[1];
                break;
            }

            case NM_CMD_SET_GRAPHICS_BINDLESS: {
                if (!writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t slot = static_cast<uint32_t>(cmd.inline_args[0]);
                const uint64_t bl_va = cmd.inline_args[1];
                st = writer.ensure_budget(10u, n_bos + 1u, n_relocs, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                st = attach_refs_for(ci);
                if (st != NM_EMIT_OK) return st;
                st = emit_graphics_bindless(writer, slot, bl_va, false);
                if (st != NM_EMIT_OK) return st;
                pstate.gfx_bindless_dirty = true;
                break;
            }

            case NM_CMD_SET_FS_PREFETCH: {
                if (!writer.in_pass() || cmd.payload_bytes < sizeof(NmFsPrefetchPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint8_t *pf_ptr = batch_bytes + hdr.payload_offset + cmd.payload_offset;
                if (pstate.last_pf_valid &&
                    cmd.payload_bytes == pstate.last_pf_len &&
                    std::memcmp(pf_ptr,
                                batch_bytes + hdr.payload_offset + pstate.last_pf_off,
                                cmd.payload_bytes) == 0) {
                    break;
                }
                NmFsPrefetchPayload pf{};
                std::memcpy(&pf, pf_ptr, sizeof(pf));
                st = writer.ensure_budget(16u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                st = emit_fs_prefetch_state(writer, pf);
                if (st != NM_EMIT_OK) return st;
                pstate.last_pf_valid = true;
                pstate.last_pf_off = cmd.payload_offset;
                pstate.last_pf_len = cmd.payload_bytes;
                break;
            }

            case NM_CMD_SET_VISIBILITY_RESULT: {
                if (!writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t new_mode = static_cast<uint32_t>(cmd.inline_args[0] & 0xFFFFFFFFu);
                const uint64_t new_offset = cmd.inline_args[1];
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
                if (new_mode == pstate.oq_mode &&
                    (new_mode == NM_VISIBILITY_RESULT_DISABLED || new_offset == pstate.oq_offset)) {
                    break;
                }
                st = writer.ensure_budget(20u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                const bool was_active = (pstate.oq_slot_idx >= 0);
                if (pstate.oq_hw_open &&
                    (new_mode == NM_VISIBILITY_RESULT_DISABLED || new_offset != pstate.oq_offset)) {
                    st = close_oq_if_open();
                    if (st != NM_EMIT_OK) return st;
                }
                int32_t new_slot_idx = -1;
                if (new_mode != NM_VISIBILITY_RESULT_DISABLED) {
                    new_slot_idx = pass_oq.find_slot(new_offset);
                    if (new_slot_idx < 0) return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const bool now_active = (new_slot_idx >= 0);
                pstate.oq_mode = new_mode;
                pstate.oq_offset = new_offset;
                pstate.oq_slot_idx = new_slot_idx;
                if (pstate.pipe_bound && pstate.pipe_has_a2c_or_ss && !pstate.pipe_base_late_z &&
                    now_active != was_active) {
                    const enum a6xx_ztest_mode zm = now_active ? A6XX_LATE_Z : A6XX_EARLY_Z;
                    st = writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = zm));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = zm));
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_DRAW_PRIMITIVES: {
                if (!writer.in_pass() || !pstate.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t prim_type = static_cast<uint32_t>(cmd.inline_args[0]);
                const uint32_t vstart = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t vcount = static_cast<uint32_t>(cmd.inline_args[1] >> 32u);
                const uint32_t icount = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t binst = static_cast<uint32_t>(cmd.inline_args[2] >> 32u);

                st = prepare_draw_common(ci, 38u);
                if (st != NM_EMIT_OK) return st;

                const bool emit_pr = !pstate.last_pr_valid || pstate.last_pr_en;
                pstate.last_pr_valid = true;
                pstate.last_pr_en = false;
                const bool emit_vfd_idx = !pstate.last_vfd_idx_valid || pstate.last_vfd_idx_off != vstart;
                const bool emit_vfd_inst = !pstate.last_vfd_inst_valid || pstate.last_vfd_inst_off != binst;
                const bool emit_vs_dp = (pstate.vs_dp_dwords > 0u) &&
                    (!pstate.last_vs_dp_valid || pstate.last_vs_dp_off != pstate.vs_dp_offset ||
                     pstate.last_vs_dp_vtx != vstart || pstate.last_vs_dp_inst != binst);
                pstate.last_vfd_idx_valid = true;
                pstate.last_vfd_idx_off = vstart;
                pstate.last_vfd_inst_valid = true;
                pstate.last_vfd_inst_off = binst;
                if (pstate.vs_dp_dwords > 0u) {
                    pstate.last_vs_dp_valid = true;
                    pstate.last_vs_dp_off = pstate.vs_dp_offset;
                    pstate.last_vs_dp_vtx = vstart;
                    pstate.last_vs_dp_inst = binst;
                }
                st = emit_draw_primitives(writer, prim_type, vstart, vcount, icount, binst,
                                          pstate.vs_dp_offset, pstate.vs_dp_dwords, emit_pr,
                                          emit_vfd_idx, emit_vfd_inst, emit_vs_dp);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_DRAW_INDEXED_PRIMITIVES: {
                if (!writer.in_pass() || !pstate.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t idx_va = cmd.inline_args[0];
                const uint32_t prim_type = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t idx_type = static_cast<uint32_t>(cmd.inline_args[1] >> 32u);
                const uint32_t icount = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t inst_cnt = static_cast<uint32_t>(cmd.inline_args[2] >> 32u);
                const int32_t voff = static_cast<int32_t>(cmd.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t binst = static_cast<uint32_t>(cmd.inline_args[3] >> 32u);
                const uint64_t idx_bytes = cmd.inline_args[4];
                bool pr_enable = true;
                bool pr_has_custom = false;
                uint32_t pr_custom_idx = 0u;
                if (cmd.payload_bytes > 0u) {
                    if (cmd.payload_bytes < 8u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                    uint32_t pr_words[2]{};
                    std::memcpy(pr_words, batch_bytes + hdr.payload_offset + cmd.payload_offset, 8u);
                    pr_enable = (pr_words[0] & NM_PRIM_RESTART_FLAG_DISABLE) == 0u;
                    pr_has_custom = (pr_words[0] & NM_PRIM_RESTART_FLAG_CUSTOM_INDEX) != 0u;
                    pr_custom_idx = pr_words[1];
                }

                st = prepare_draw_common(ci, 46u);
                if (st != NM_EMIT_OK) return st;

                const bool is_u32 = (idx_type == NM_INDEX_TYPE_UINT32);
                const uint32_t eff_pr_idx = pr_enable
                    ? (pr_has_custom
                           ? (is_u32 ? pr_custom_idx : (pr_custom_idx & 0xFFFFu))
                           : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu))
                    : 0u;
                const bool emit_pr = !pstate.last_pr_valid ||
                                     pstate.last_pr_en != pr_enable ||
                                     (pr_enable && pstate.last_pr_idx != eff_pr_idx);
                pstate.last_pr_valid = true;
                pstate.last_pr_en = pr_enable;
                if (pr_enable) pstate.last_pr_idx = eff_pr_idx;
                const uint32_t voff_u = static_cast<uint32_t>(voff);
                const bool emit_vfd_idx = !pstate.last_vfd_idx_valid || pstate.last_vfd_idx_off != voff_u;
                const bool emit_vfd_inst = !pstate.last_vfd_inst_valid || pstate.last_vfd_inst_off != binst;
                const bool emit_vs_dp = (pstate.vs_dp_dwords > 0u) &&
                    (!pstate.last_vs_dp_valid || pstate.last_vs_dp_off != pstate.vs_dp_offset ||
                     pstate.last_vs_dp_vtx != voff_u || pstate.last_vs_dp_inst != binst);
                pstate.last_vfd_idx_valid = true;
                pstate.last_vfd_idx_off = voff_u;
                pstate.last_vfd_inst_valid = true;
                pstate.last_vfd_inst_off = binst;
                if (pstate.vs_dp_dwords > 0u) {
                    pstate.last_vs_dp_valid = true;
                    pstate.last_vs_dp_off = pstate.vs_dp_offset;
                    pstate.last_vs_dp_vtx = voff_u;
                    pstate.last_vs_dp_inst = binst;
                }
                st = emit_draw_indexed_primitives(
                    writer, prim_type, idx_va, idx_type, icount, inst_cnt, voff, binst, idx_bytes,
                    pstate.vs_dp_offset, pstate.vs_dp_dwords, pr_enable, pr_has_custom,
                    pr_custom_idx, emit_pr, emit_vfd_idx, emit_vfd_inst, emit_vs_dp);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_DRAW_PRIMITIVES_INDIRECT: {
                if (!writer.in_pass() || !pstate.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t indirect_va = cmd.inline_args[0];
                const uint32_t prim_type = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t draw_count = static_cast<uint32_t>(cmd.inline_args[1] >> 32u);
                const uint32_t stride = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);

                st = prepare_draw_common(ci, 40u);
                if (st != NM_EMIT_OK) return st;

                const uint32_t dst_off = pstate.vs_dp_dwords > 0u ? pstate.vs_dp_offset : 0u;
                const bool need_wfm = !pstate.indirect_wfm_done;
                pstate.indirect_wfm_done = true;
                const bool emit_pr = !pstate.last_pr_valid || pstate.last_pr_en;
                pstate.last_pr_valid = true;
                pstate.last_pr_en = false;
                pstate.last_vfd_idx_valid = false;
                pstate.last_vfd_inst_valid = false;
                pstate.last_vs_dp_valid = false;

                st = emit_draw_primitives_indirect(
                    writer, prim_type, indirect_va, draw_count, stride, dst_off, need_wfm, emit_pr);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT: {
                if (!writer.in_pass() || !pstate.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t idx_va = cmd.inline_args[0];
                const uint64_t indirect_va = cmd.inline_args[1];
                const uint32_t prim_type = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t idx_type = static_cast<uint32_t>(cmd.inline_args[2] >> 32u);
                const uint32_t max_indices = static_cast<uint32_t>(cmd.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t draw_count = static_cast<uint32_t>(cmd.inline_args[3] >> 32u);
                const uint32_t stride = static_cast<uint32_t>(cmd.inline_args[4] & 0xFFFFFFFFu);
                bool pr_enable = true;
                bool pr_has_custom = false;
                uint32_t pr_custom_idx = 0u;
                if (cmd.payload_bytes > 0u) {
                    if (cmd.payload_bytes < 8u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                    uint32_t pr_words[2]{};
                    std::memcpy(pr_words, batch_bytes + hdr.payload_offset + cmd.payload_offset, 8u);
                    pr_enable = (pr_words[0] & NM_PRIM_RESTART_FLAG_DISABLE) == 0u;
                    pr_has_custom = (pr_words[0] & NM_PRIM_RESTART_FLAG_CUSTOM_INDEX) != 0u;
                    pr_custom_idx = pr_words[1];
                }

                st = prepare_draw_common(ci, 48u);
                if (st != NM_EMIT_OK) return st;

                const uint32_t dst_off = pstate.vs_dp_dwords > 0u ? pstate.vs_dp_offset : 0u;
                const bool need_wfm = !pstate.indirect_wfm_done;
                pstate.indirect_wfm_done = true;
                const bool is_u32 = (idx_type == NM_INDEX_TYPE_UINT32);
                const uint32_t eff_pr_idx = pr_enable
                    ? (pr_has_custom
                           ? (is_u32 ? pr_custom_idx : (pr_custom_idx & 0xFFFFu))
                           : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu))
                    : 0u;
                const bool emit_pr = !pstate.last_pr_valid ||
                                     pstate.last_pr_en != pr_enable ||
                                     (pr_enable && pstate.last_pr_idx != eff_pr_idx);
                pstate.last_pr_valid = true;
                pstate.last_pr_en = pr_enable;
                if (pr_enable) pstate.last_pr_idx = eff_pr_idx;
                pstate.last_vfd_idx_valid = false;
                pstate.last_vfd_inst_valid = false;
                pstate.last_vs_dp_valid = false;

                st = emit_draw_indexed_primitives_indirect(
                    writer, prim_type, idx_va, idx_type, max_indices, indirect_va,
                    draw_count, stride, dst_off, pr_enable, pr_has_custom, pr_custom_idx,
                    need_wfm, emit_pr);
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
                if (hw_fmt == FMT6_NONE) return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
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
                if (hw_fmt == FMT6_NONE) return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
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
                if (writer.in_pass()) {
                    st = writer.ensure_budget(16u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_sysmem_feedback_barrier();
                    if (st != NM_EMIT_OK) return st;
                } else {
                    const bool flush = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_FLUSH) != 0u;
                    const bool inv = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE) != 0u;
                    st = writer.ensure_budget(28u, 0u, 0u, NM_IB_SEG_HAS_POST_BARRIER);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_barrier(flush || !inv, inv || !flush, true, true);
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

    return writer.finish(out);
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
    for (const auto &seg : batch.segments) {
        if (seg.word_count == 0u) continue;
        if (static_cast<uint64_t>(seg.word_offset) + seg.word_count > batch.words.size()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t byte_len = seg.word_count * 4u;
        const uint32_t aligned_len = (byte_len + 4095u) & ~4095u;

        const uint32_t gpuaddr[3] = {
            static_cast<uint32_t>(cur_va & 0xFFFFFFFFu),
            aligned_len,
            static_cast<uint32_t>((cur_va >> 32u) & 0xFFFFFFFFu),
        };
        append_rd_section(rd_out, 3u, gpuaddr, sizeof(gpuaddr));

        std::vector<uint8_t> bo_data(aligned_len, 0u);
        std::memcpy(bo_data.data(), batch.words.data() + seg.word_offset, byte_len);
        append_rd_section(rd_out, 12u, bo_data.data(), aligned_len);

        cs_entries.emplace_back(cur_va, seg.word_count);
        cur_va += aligned_len;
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
            lim.skip_reloc_tables = (config->flags & NM_PM4_EMIT_FLAG_NO_RELOC_TABLES) != 0u;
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
