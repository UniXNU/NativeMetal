// SPDX-License-Identifier: MIT
#include "pm4_a740/ib_writer.hpp"

#include <algorithm>
#include <cstring>

namespace nm::pm4 {

IbWriter::IbWriter(IbLimits limits) : limits_(limits) {
    if (limits_.max_segments == 0 || limits_.max_segments > NM_MAX_IB_SEGMENTS_PER_SUBMIT) {
        limits_.max_segments = NM_MAX_IB_SEGMENTS_PER_SUBMIT;
    }
}

uint32_t IbWriter::current_segment_dwords() const {
    if (!segment_open_ || batch_.segments.empty()) {
        return 0;
    }
    return batch_.segments.back().word_count;
}

uint32_t IbWriter::current_segment_bo_refs() const {
    if (!segment_open_ || batch_.segments.empty()) {
        return 0;
    }
    return batch_.segments.back().bo_ref_count;
}

uint32_t IbWriter::current_segment_relocs() const {
    if (!segment_open_ || batch_.segments.empty()) {
        return 0;
    }
    return batch_.segments.back().reloc_count;
}

NmEmitStatus IbWriter::push_word(uint32_t word) {
    if (!segment_open_ || batch_.segments.empty()) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    auto &seg = batch_.segments.back();
    if (seg.word_count >= limits_.max_dwords_per_ib) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    }
    batch_.words.push_back(word);
    seg.word_count += 1;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::open_segment(bool is_continuation) {
    if (batch_.segments.size() >= limits_.max_segments) {
        return NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED;
    }
    NmIbSegmentDesc seg{};
    seg.ib_index = static_cast<uint32_t>(batch_.segments.size());
    seg.word_offset = static_cast<uint32_t>(batch_.words.size());
    seg.word_count = 0;
    seg.bo_ref_start = static_cast<uint32_t>(batch_.bo_refs.size());
    seg.bo_ref_count = 0;
    seg.reloc_start = static_cast<uint32_t>(batch_.relocs.size());
    seg.reloc_count = 0;
    seg.flags = 0;
    batch_.segments.push_back(seg);
    segment_open_ = true;

    if (is_continuation) {
        batch_.segments.back().flags |= NM_IB_SEG_HAS_PRE_BARRIER;
        // Explicit barrier on segment entry before resuming state.
        NmEmitStatus st = emit_a740_barrier(false, true, false);
        if (st != NM_EMIT_OK) {
            return st;
        }
        if (compute_state_.valid) {
            batch_.segments.back().flags |= NM_IB_SEG_REQUIRES_STATE_RESTORE;
            st = add_bo_ref(compute_state_.shader_token);
            if (st != NM_EMIT_OK) {
                return st;
            }
            st = emit_compute_pipeline_state(compute_state_);
            if (st != NM_EMIT_OK) {
                return st;
            }
        }
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::close_current_segment(bool emit_post_barrier) {
    if (!segment_open_ || batch_.segments.empty()) {
        return NM_EMIT_OK;
    }
    if (emit_post_barrier && batch_.segments.back().word_count > 0) {
        batch_.segments.back().flags |= NM_IB_SEG_HAS_POST_BARRIER;
        // Flush memory writes and wait for idle at clean segment boundary.
        NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    segment_open_ = false;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::begin_pass(uint32_t pass_id, bool unsplittable) {
    if (pass_id == 0 || active_pass_id_ != 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    active_pass_id_ = pass_id;
    pass_unsplittable_ = unsplittable;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::end_pass(uint32_t pass_id) {
    if (pass_id == 0 || active_pass_id_ != pass_id) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    active_pass_id_ = 0;
    pass_unsplittable_ = false;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::ensure_budget(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                                     uint32_t new_relocs, uint32_t segment_kind_flag) {
    const uint32_t effective_dw_limit =
        (limits_.max_dwords_per_ib > kPostBarrierReserveDwords)
            ? (limits_.max_dwords_per_ib - kPostBarrierReserveDwords)
            : 0;

    // A single command that cannot even fit into a brand-new segment fails explicitly.
    const uint32_t fresh_overhead = compute_state_.valid ? kStateRestoreReserveDwords : 6;
    if (worst_case_dwords > effective_dw_limit ||
        new_bo_refs > limits_.max_bo_refs_per_ib ||
        new_relocs > limits_.max_relocs_per_ib) {
        return in_pass() ? NM_EMIT_ERR_UNSPLITTABLE_PASS : NM_EMIT_ERR_OUT_OF_CAPACITY;
    }

    if (!segment_open_) {
        NmEmitStatus st = open_segment(false);
        if (st != NM_EMIT_OK) return st;
    }

    const uint64_t next_dw = static_cast<uint64_t>(current_segment_dwords()) + worst_case_dwords;
    const uint64_t next_bo = static_cast<uint64_t>(current_segment_bo_refs()) + new_bo_refs;
    const uint64_t next_rel = static_cast<uint64_t>(current_segment_relocs()) + new_relocs;

    const bool exceeds = (next_dw > effective_dw_limit) ||
                         (next_bo > limits_.max_bo_refs_per_ib) ||
                         (next_rel > limits_.max_relocs_per_ib);

    if (exceeds) {
        // Contract 3 iron law: NEVER split blindly inside a render pass!
        if (in_pass()) {
            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
        }
        if (static_cast<uint64_t>(worst_case_dwords) + fresh_overhead > effective_dw_limit) {
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        NmEmitStatus st = close_current_segment(true);
        if (st != NM_EMIT_OK) return st;
        st = open_segment(true);
        if (st != NM_EMIT_OK) return st;
        // Re-check after state restore overhead on the fresh segment.
        if (static_cast<uint64_t>(current_segment_dwords()) + worst_case_dwords > effective_dw_limit ||
            static_cast<uint64_t>(current_segment_bo_refs()) + new_bo_refs > limits_.max_bo_refs_per_ib ||
            static_cast<uint64_t>(current_segment_relocs()) + new_relocs > limits_.max_relocs_per_ib) {
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
    }

    batch_.segments.back().flags |= segment_kind_flag;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::add_bo_ref(const NmResourceToken &token) {
    if (!segment_open_ || batch_.segments.empty() || token.id == 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    auto &seg = batch_.segments.back();
    const uint32_t begin = seg.bo_ref_start;
    const uint32_t end = seg.bo_ref_start + seg.bo_ref_count;
    for (uint32_t i = begin; i < end; ++i) {
        if (batch_.bo_refs[i].id == token.id && batch_.bo_refs[i].generation == token.generation) {
            return NM_EMIT_OK;
        }
    }
    if (seg.bo_ref_count >= limits_.max_bo_refs_per_ib) {
        return in_pass() ? NM_EMIT_ERR_UNSPLITTABLE_PASS : NM_EMIT_ERR_OUT_OF_CAPACITY;
    }
    batch_.bo_refs.push_back(token);
    seg.bo_ref_count += 1;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::add_reloc(const NmRelocEntry &reloc) {
    if (!segment_open_ || batch_.segments.empty()) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    auto &seg = batch_.segments.back();
    if (seg.reloc_count >= limits_.max_relocs_per_ib) {
        return in_pass() ? NM_EMIT_ERR_UNSPLITTABLE_PASS : NM_EMIT_ERR_OUT_OF_CAPACITY;
    }
    batch_.relocs.push_back(reloc);
    seg.reloc_count += 1;
    return NM_EMIT_OK;
}

void IbWriter::add_fence(const NmFenceDependency &fence) {
    batch_.fences.push_back(fence);
}

void IbWriter::set_compute_state(const PersistentComputeState &state) {
    compute_state_ = state;
}

NmEmitStatus IbWriter::emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count) {
    // pm4_pkt4_hdr takes uint16_t reg offset; reject reg > 0xFFFFu instead of silently truncating.
    if (reg == 0 || reg > 0xFFFFu || count == 0 || count >= 0x7Fu || !values) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t hdr = pm4_pkt4_hdr(static_cast<uint16_t>(reg), static_cast<uint16_t>(count));
    NmEmitStatus st = push_word(hdr);
    if (st != NM_EMIT_OK) return st;
    for (uint32_t i = 0; i < count; ++i) {
        st = push_word(values[i]);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_reg32(struct fd_reg_pair reg) {
    const uint32_t val = static_cast<uint32_t>(reg.value & 0xFFFFFFFFu);
    return emit_pkt4(reg.reg, &val, 1);
}

NmEmitStatus IbWriter::emit_reg64(struct fd_reg_pair reg_lo, uint64_t value) {
    const uint64_t combined = value | reg_lo.value;
    const uint32_t words[2] = {
        static_cast<uint32_t>(combined & 0xFFFFFFFFu),
        static_cast<uint32_t>((combined >> 32) & 0xFFFFFFFFu),
    };
    return emit_pkt4(reg_lo.reg, words, 2);
}

NmEmitStatus IbWriter::emit_pkt7(enum adreno_pm4_type3_packets opcode,
                                 const uint32_t *payload, uint32_t count) {
    if (count > 0x3FFFu || (count > 0 && !payload)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t hdr = pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(count));
    NmEmitStatus st = push_word(hdr);
    if (st != NM_EMIT_OK) return st;
    for (uint32_t i = 0; i < count; ++i) {
        st = push_word(payload[i]);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_context_reg_bunch(const std::vector<std::pair<uint32_t, uint32_t>> &reg_vals) {
    if (reg_vals.empty() || reg_vals.size() * 2 > 0x3FFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::vector<uint32_t> payload;
    payload.reserve(reg_vals.size() * 2);
    for (const auto &[reg, val] : reg_vals) {
        // A6xx/A7xx CP_CONTEXT_REG_BUNCH strictly forbids non-context static registers
        // (`(reg & 0x0600) == 0x0600`, e.g. RB_CCU_CNTL 0x8e07); emitting one faults CP (#214.1).
        if (reg == 0 || reg > 0x3FFFFu || (reg & 0x0600u) == 0x0600u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        payload.push_back(reg);
        payload.push_back(val);
    }
    return emit_pkt7(CP_CONTEXT_REG_BUNCH, payload.data(), static_cast<uint32_t>(payload.size()));
}

NmEmitStatus IbWriter::emit_raw_words(const uint32_t *words, uint32_t count) {
    if (count == 0) {
        return NM_EMIT_OK;
    }
    if (!words) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0; i < count; ++i) {
        NmEmitStatus st = push_word(words[i]);
        if (st != NM_EMIT_OK) {
            return st;
        }
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu) {
    if (clean_ccu) {
        const auto ev_color = CP_EVENT_WRITE7_0(
            .event = CCU_CLEAN_COLOR,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ev_color.value);
        NmEmitStatus st = emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
        if (st != NM_EMIT_OK) return st;

        // Also flush depth CCU so UBWC/Sysmem Depth32F writes land before TPL1/A2D reads (#225).
        const auto ev_depth = CP_EVENT_WRITE7_0(
            .event = CCU_CLEAN_DEPTH,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t wd = static_cast<uint32_t>(ev_depth.value);
        st = emit_pkt7(CP_EVENT_WRITE7, &wd, 1);
        if (st != NM_EMIT_OK) return st;
    }
    if (flush_writes) {
        const auto ev_flush = CP_EVENT_WRITE7_0(
            .event = CACHE_FLUSH7,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ev_flush.value);
        NmEmitStatus st = emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
        if (st != NM_EMIT_OK) return st;
    }
    if (invalidate_reads) {
        const auto ev_inv = CP_EVENT_WRITE7_0(
            .event = CACHE_INVALIDATE7,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ev_inv.value);
        NmEmitStatus st = emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
        if (st != NM_EMIT_OK) return st;
    }
    NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    return emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
}

NmEmitStatus IbWriter::emit_compute_pipeline_state(const PersistentComputeState &state) {
    // Complete A740 compute pipeline state via Mesa A7XX/A6XX generated pack builders,
    // cross-checked against golden silicon capture 07_api_boundary__pid2909__sub11.txt.
    // Enforce exact hardware bitfield limits so Mesa pack helpers never overflow/assert (#179.5).
    if (state.shared_size_blocks > 31u || state.ntex > 255u || state.nsamp > 31u ||
        state.nuav > 127u || state.constlen_vec4s > 512u || state.full_regs > 63u ||
        state.half_regs > 63u || state.branchstack > 63u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const enum a6xx_threadsize ts = state.thread128 ? THREAD128 : THREAD64;
    enum a6xx_const_ram_mode ram_mode = CONSTLEN_128;
    if (state.constlen_vec4s > 256) {
        ram_mode = CONSTLEN_512;
    } else if (state.constlen_vec4s > 192) {
        ram_mode = CONSTLEN_256;
    } else if (state.constlen_vec4s > 128) {
        ram_mode = CONSTLEN_192;
    }

    const auto sp_mode = A6XX_SP_MODE_CNTL(
        .constant_demotion_enable = true,
        .isammode = ISAMMODE_GL,
    );
    const auto sp_update = SP_UPDATE_CNTL(
        A7XX,
        .cs_state = true,
        .cs_uav = true,
    );
    const auto cs_const_cfg = SP_CS_CONST_CONFIG(
        A7XX,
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
        .threadsize = ts,
        .earlypreamble = state.early_preamble,
        .mergedregs = true,
    );
    const auto cs_instr_size = A6XX_SP_CS_INSTR_SIZE(
        .sp_cs_instr_size = state.instrlen > 0 ? state.instrlen : 1u,
    );
    const auto cs_pc_offset = A6XX_SP_CS_PROGRAM_COUNTER_OFFSET(
        .sp_cs_program_counter_offset = 0,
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
    const auto cs_pvt_stack = A6XX_SP_CS_PVT_MEM_STACK_OFFSET(
        .offset = state.pvtmem_stack_offset,
    );
    const auto cs_vgs = SP_CS_VGS_CNTL(A7XX, .dword = 0);
    const auto cs_cntl_1 = A6XX_SP_CS_CNTL_1(
        .shared_size = state.shared_size_blocks,
        .constantrammode = ram_mode,
    );
    const auto cs_wge = SP_CS_WGE_CNTL(
        A7XX,
        .linearlocalidregid = state.linear_local_id_regid,
        .threadsize = ts,
        .workgrouprastorderzfirsten = state.wg_rast_z_first,
        .wgtilewidth = state.wg_tile_width > 0 ? state.wg_tile_width : 4u,
        .wgtileheight = state.wg_tile_height > 0 ? state.wg_tile_height : 4u,
    );
    // #237.5 (Mesa tu_shader.cc:2227-2230): SP_CS_WIE_CNTL_0 targets shared GPRs (r48..r55 = 0xC0..0xDF)
    // or disabled sentinel r63.x (0xFC) — NEVER c[] driver-param offsets (e.g. 0x00/0x08), which would
    // overwrite LOCALIDREGID (r0.x) and r2.x on real Adreno 740 silicon!
    auto is_valid_wie_shared_gpr = [](uint32_t reg) {
        return reg == 0xFCu || (reg >= 0xC0u && reg < 0xE0u);
    };
    if (!is_valid_wie_shared_gpr(state.wgid_constid) ||
        !is_valid_wie_shared_gpr(state.wgsize_constid) ||
        !is_valid_wie_shared_gpr(state.wgoffset_constid)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const auto cs_wie_0 = A6XX_SP_CS_WIE_CNTL_0(
        .wgidconstid = state.wgid_constid,
        .wgsizeconstid = state.wgsize_constid,
        .wgoffsetconstid = state.wgoffset_constid,
        .localidregid = state.local_id_regid,
    );
    const auto cs_wie_1 = SP_CS_WIE_CNTL_1(
        A7XX,
        .linearlocalidregid = state.linear_local_id_regid,
        .threadsize = ts,
        .workitemrastorder = state.workitem_rast_tiled
            ? WORKITEMRASTORDER_TILED
            : WORKITEMRASTORDER_LINEAR,
    );

    std::vector<std::pair<uint32_t, uint32_t>> bunch = {
        {sp_mode.reg, static_cast<uint32_t>(sp_mode.value)},
        {sp_update.reg, static_cast<uint32_t>(sp_update.value)},
        {cs_const_cfg.reg, static_cast<uint32_t>(cs_const_cfg.value)},
        {cs_config.reg, static_cast<uint32_t>(cs_config.value)},
        {cs_cntl_0.reg, static_cast<uint32_t>(cs_cntl_0.value)},
        {cs_instr_size.reg, static_cast<uint32_t>(cs_instr_size.value)},
        {cs_pc_offset.reg, static_cast<uint32_t>(cs_pc_offset.value)},
        {cs_base.reg, static_cast<uint32_t>(cs_base.value & 0xFFFFFFFFu)},
        {cs_base.reg + 1, static_cast<uint32_t>((cs_base.value >> 32) & 0xFFFFFFFFu)},
        {cs_pvt_param.reg, static_cast<uint32_t>(cs_pvt_param.value)},
        {cs_pvt_base.reg, static_cast<uint32_t>(cs_pvt_base.value & 0xFFFFFFFFu)},
        {cs_pvt_base.reg + 1, static_cast<uint32_t>((cs_pvt_base.value >> 32) & 0xFFFFFFFFu)},
        {cs_pvt_size.reg, static_cast<uint32_t>(cs_pvt_size.value)},
        {cs_pvt_stack.reg, static_cast<uint32_t>(cs_pvt_stack.value)},
        {cs_vgs.reg, static_cast<uint32_t>(cs_vgs.value)},
        {cs_cntl_1.reg, static_cast<uint32_t>(cs_cntl_1.value)},
        {cs_wge.reg, static_cast<uint32_t>(cs_wge.value)},
        {cs_wie_0.reg, static_cast<uint32_t>(cs_wie_0.value)},
        {cs_wie_1.reg, static_cast<uint32_t>(cs_wie_1.value)},
    };
    return emit_context_reg_bunch(bunch);
}

NmEmitStatus IbWriter::finish(SegmentedBatch &out) {
    if (in_pass()) {
        return NM_EMIT_ERR_UNSPLITTABLE_PASS;
    }
    if (segment_open_) {
        NmEmitStatus st = close_current_segment(false);
        if (st != NM_EMIT_OK) return st;
    }
    out = std::move(batch_);
    return NM_EMIT_OK;
}

} // namespace nm::pm4
