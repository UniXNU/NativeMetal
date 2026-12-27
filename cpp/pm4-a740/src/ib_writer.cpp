// SPDX-License-Identifier: MIT
#include "pm4_a740/ib_writer.hpp"
#include "native_metal/fence_contract.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace nm::pm4 {

namespace {
bool fast_sync_disabled() {
    static const bool sDisabled = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

bool log_fast_sync_enabled() {
    static const bool sLog = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_FAST_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sLog;
}

std::atomic<uint64_t> g_fs_barriers{0};
std::atomic<uint64_t> g_fs_cs_buf_only{0};
std::atomic<uint64_t> g_fs_wfi_saved{0};
std::atomic<uint64_t> g_fs_ccu_saved{0};
// Diagnostic-only miss counters (updated strictly when NATIVE_METAL_LOG_FAST_SYNC=1).
std::atomic<uint64_t> g_fs_d_zero_stg{0};
std::atomic<uint64_t> g_fs_d_cs_tex{0};
std::atomic<uint64_t> g_fs_d_cs_ubwc{0};
std::atomic<uint64_t> g_fs_d_cs_nonsp{0};
std::atomic<uint64_t> g_fs_d_noncs_src{0};
std::atomic<uint64_t> g_fs_d_uche_clean{0};
std::atomic<uint64_t> g_fs_d_uche_clean_zero{0};
std::atomic<uint64_t> g_fs_d_uche_clean_cs_tex{0};
// Zero-stage caller breakdown: 0=other, 1=close_seg, 2=fence, 3=cmd_barrier, 4=present.
std::atomic<uint64_t> g_fs_d_zero_by_tag[5] = {};
std::atomic<uint64_t> g_fs_d_uche_zero_by_tag[5] = {};
} // namespace

IbWriter::IbWriter(IbLimits limits) : limits_(limits) {
    if (limits_.max_segments == 0 || limits_.max_segments > NM_MAX_IB_SEGMENTS_PER_SUBMIT) {
        limits_.max_segments = NM_MAX_IB_SEGMENTS_PER_SUBMIT;
    }
    batch_.words.reserve(4096);
    if (!limits_.skip_reloc_tables) {
        batch_.bo_refs.reserve(64);
        batch_.relocs.reserve(128);
    }
}

IbWriter::IbWriter(IbLimits limits, SegmentedBatch &&recycled)
    : limits_(limits), batch_(std::move(recycled)) {
    if (limits_.max_segments == 0 || limits_.max_segments > NM_MAX_IB_SEGMENTS_PER_SUBMIT) {
        limits_.max_segments = NM_MAX_IB_SEGMENTS_PER_SUBMIT;
    }
    batch_.words.clear();
    batch_.segments.clear();
    batch_.bo_refs.clear();
    batch_.relocs.clear();
    batch_.fences.clear();
    batch_.ib2_words.clear();
    batch_.ib2_patches.clear();
    if (batch_.words.capacity() < 4096) batch_.words.reserve(4096);
    if (!limits_.skip_reloc_tables) {
        if (batch_.bo_refs.capacity() < 64) batch_.bo_refs.reserve(64);
        if (batch_.relocs.capacity() < 128) batch_.relocs.reserve(128);
    }
}

uint32_t IbWriter::current_segment_dwords() const {
    if (!segment_open_ || batch_.segments.empty()) {
        return 0;
    }
    return batch_.segments.back().word_count;
}

uint32_t IbWriter::current_segment_ib2_dwords() const {
    if (!segment_open_ || batch_.segments.empty()) {
        return 0;
    }
    return current_segment_ib2_dwords_;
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

NmEmitStatus IbWriter::claim_ib1_words(uint32_t count) {
    if (!segment_open_ || batch_.segments.empty()) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    auto &seg = batch_.segments.back();
    const uint64_t next_bo = segment_bo_dwords(static_cast<uint64_t>(seg.word_count) + count,
                                               current_segment_ib2_dwords_);
    if (next_bo > limits_.max_dwords_per_ib) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    }
    seg.word_count += count;
    return NM_EMIT_OK;
}

void IbWriter::append_claimed_words(const uint32_t *words, uint32_t count) {
    if (count <= 8u) {
        for (uint32_t i = 0; i < count; ++i) batch_.words.push_back(words[i]);
    } else {
        batch_.words.insert(batch_.words.end(), words, words + count);
    }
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
    hw_3d_init_emitted_ = false;
    draw_states_active_ = true;
    reset_barrier_state();
    current_segment_ib2_dwords_ = 0;
    seg_bo_index_.reset();

    // Adreno 740 Gen7 BR/BV dual-pipe contract (Mesa tu_cmd_buffer.cc:2466-2536, golden
    // 01_desktop_idle__pid169__sub1.txt:6-7,261-262): enter IB1 in CP_SET_THREAD_BOTH, run
    // shared CCU/LRZ/UCHE invalidations + static non-context/context register init on BOTH
    // threads (so compute-first, blit-first, and continuation IB1s never inherit stale
    // TPL1_DBG_ECO_CNTL*/RB_CCU_CNTL), then switch to CP_SET_THREAD_BR | CONCURRENT_BIN_DISABLE.
    if (limits_.emit_ib1_preamble) {
        const uint32_t mode0 = 0u;
        NmEmitStatus st = emit_pkt7(CP_SET_MODE, &mode0, 1);
        if (st != NM_EMIT_OK) {
            return st;
        }
        const uint32_t both_threads = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH);
        st = emit_pkt7(CP_THREAD_CONTROL, &both_threads, 1);
        if (st != NM_EMIT_OK) {
            return st;
        }
        st = ensure_a740_3d_static_init(!is_continuation);
        if (st != NM_EMIT_OK) {
            return st;
        }
    }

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
            bool restored_any_bl = false;
            for (uint32_t s = 0; s < 8u; ++s) {
                if (compute_state_.bindless_va[s] != 0ULL) {
                    if (compute_state_.bindless_tokens[s].id != 0ULL) {
                        st = add_bo_ref(compute_state_.bindless_tokens[s]);
                        if (st != NM_EMIT_OK) return st;
                    }
                    const auto bl_desc = __SP_CS_BINDLESS_BASE_DESCRIPTOR<A7XX>(
                        s, {
                               .desc_size = BINDLESS_DESCRIPTOR_64B,
                               .qword = compute_state_.bindless_va[s],
                           });
                    st = emit_reg64(bl_desc, 0);
                    if (st != NM_EMIT_OK) return st;
                    restored_any_bl = true;
                }
            }
            if (restored_any_bl) {
                if (is_a840()) {
                    st = emit_reg32_raw(SP_UPDATE_CNTL(A8XX, .dword = 0u));
                } else {
                    st = emit_reg32(SP_UPDATE_CNTL(A7XX, .cs_bindless = 0xFFu));
                }
                if (st != NM_EMIT_OK) return st;
            }
        }
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::close_current_segment(bool emit_post_barrier) {
    if (!segment_open_ || batch_.segments.empty()) {
        return NM_EMIT_OK;
    }
    if (emit_post_barrier && limits_.emit_ib1_preamble && batch_.segments.back().word_count > 0) {
        batch_.segments.back().flags |= NM_IB_SEG_HAS_POST_BARRIER;
        // Flush all dirty CCU color/depth, A7XX blit/resolve, and A750/A840 UCHE cache lines to DRAM
        // before this segment/command-buffer finishes, because the next segment/CB opens with
        // kernel prologue / ensure_a740_3d_static_init() invalidations (which would otherwise discard
        // uncleaned dirty 256-byte cache lines from A2D blits / compute!).
        // Wave 11A: Clean-only (`invalidate_reads = false`) — nothing executes after segment end,
        // so emitting trailing CCU_INVALIDATE + CACHE_INVALIDATE7 here is strictly dead work.
        set_diag_barrier_tag(1u);
        NmEmitStatus st = emit_a740_barrier(true, false, true);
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
    pass_has_shader_uav_write_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::end_pass(uint32_t pass_id) {
    if (pass_id == 0 || active_pass_id_ != pass_id) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    active_pass_id_ = 0;
    pass_unsplittable_ = false;
    pass_has_shader_uav_write_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::ensure_budget(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                                     uint32_t new_relocs, uint32_t segment_kind_flag,
                                     uint32_t extra_ib2_dwords) {
    const uint64_t extra_ib2_pad = ib2_padded_dwords(extra_ib2_dwords);

    // A single command that cannot even fit into a brand-new segment fails explicitly.
    const uint32_t preamble_ovh = limits_.emit_ib1_preamble ? ib1_preamble_dwords() : 0u;
    const uint32_t fresh_overhead = compute_state_.valid ? state_restore_reserve_dwords() : (preamble_ovh + 6u);
    const uint32_t post_ovh = post_barrier_reserve_dwords();
    const uint64_t min_fresh_bo = segment_bo_dwords(
        static_cast<uint64_t>(worst_case_dwords) + preamble_ovh + post_ovh,
        extra_ib2_pad);
    if (min_fresh_bo > limits_.max_dwords_per_ib ||
        new_bo_refs > limits_.max_bo_refs_per_ib ||
        new_relocs > limits_.max_relocs_per_ib) {
        return in_pass() ? NM_EMIT_ERR_UNSPLITTABLE_PASS : NM_EMIT_ERR_OUT_OF_CAPACITY;
    }

    if (!segment_open_) {
        NmEmitStatus st = open_segment(false);
        if (st != NM_EMIT_OK) return st;
    }

    const uint64_t next_bo_dw = segment_bo_dwords(
        static_cast<uint64_t>(current_segment_dwords()) + worst_case_dwords + post_ovh,
        static_cast<uint64_t>(current_segment_ib2_dwords()) + extra_ib2_pad);
    const uint64_t next_bo = static_cast<uint64_t>(current_segment_bo_refs()) + new_bo_refs;
    const uint64_t next_rel = static_cast<uint64_t>(current_segment_relocs()) + new_relocs;

    const bool exceeds = (next_bo_dw > limits_.max_dwords_per_ib) ||
                         (next_bo > limits_.max_bo_refs_per_ib) ||
                         (next_rel > limits_.max_relocs_per_ib);

    if (exceeds) {
        // Contract 3 iron law: NEVER split blindly inside a render pass!
        if (in_pass()) {
            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
        }
        const uint64_t fresh_bo_dw = segment_bo_dwords(
            static_cast<uint64_t>(worst_case_dwords) + fresh_overhead + post_ovh,
            extra_ib2_pad);
        if (fresh_bo_dw > limits_.max_dwords_per_ib) {
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        NmEmitStatus st = close_current_segment(true);
        if (st != NM_EMIT_OK) return st;
        st = open_segment(true);
        if (st != NM_EMIT_OK) return st;
        // Re-check after state restore overhead on the fresh segment.
        const uint64_t after_bo_dw = segment_bo_dwords(
            static_cast<uint64_t>(current_segment_dwords()) + worst_case_dwords + post_ovh,
            static_cast<uint64_t>(current_segment_ib2_dwords()) + extra_ib2_pad);
        if (after_bo_dw > limits_.max_dwords_per_ib ||
            static_cast<uint64_t>(current_segment_bo_refs()) + new_bo_refs > limits_.max_bo_refs_per_ib ||
            static_cast<uint64_t>(current_segment_relocs()) + new_relocs > limits_.max_relocs_per_ib) {
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
    }

    batch_.segments.back().flags |= segment_kind_flag;
    return NM_EMIT_OK;
}

bool IbWriter::would_exceed_current_segment(uint32_t est_dwords, uint32_t new_bo_refs,
                                            uint32_t pass_relocs,
                                            uint32_t extra_ib2_dwords) const {
    if (!segment_open_ || batch_.segments.empty()) {
        return false;
    }
    const uint64_t extra_ib2_pad = ib2_padded_dwords(extra_ib2_dwords);
    const uint64_t next_bo_dw = segment_bo_dwords(
        static_cast<uint64_t>(current_segment_dwords()) + est_dwords + post_barrier_reserve_dwords(),
        static_cast<uint64_t>(current_segment_ib2_dwords()) + extra_ib2_pad);
    return (next_bo_dw > limits_.max_dwords_per_ib) ||
           (static_cast<uint64_t>(current_segment_bo_refs()) + new_bo_refs > limits_.max_bo_refs_per_ib) ||
           (static_cast<uint64_t>(current_segment_relocs()) + pass_relocs > limits_.max_relocs_per_ib);
}

NmEmitStatus IbWriter::prepare_segment_for_pass(uint32_t est_dwords, uint32_t new_bo_refs,
                                                uint32_t pass_relocs, uint32_t segment_kind_flag,
                                                uint32_t extra_ib2_dwords) {
    if (in_pass() || !segment_open_ || batch_.segments.empty()) {
        return NM_EMIT_OK;
    }
    const uint32_t preamble_ovh = limits_.emit_ib1_preamble ? ib1_preamble_dwords() : 0u;
    const bool has_prior_work =
        (current_segment_dwords() > preamble_ovh) ||
        (current_segment_ib2_dwords() > 0u) ||
        (current_segment_bo_refs() > 0u) ||
        (current_segment_relocs() > 0u);
    if (!has_prior_work) {
        return NM_EMIT_OK;
    }
    const uint64_t extra_ib2_pad = ib2_padded_dwords(extra_ib2_dwords);
    const uint64_t next_bo_dw = segment_bo_dwords(
        static_cast<uint64_t>(current_segment_dwords()) + est_dwords + post_barrier_reserve_dwords(),
        static_cast<uint64_t>(current_segment_ib2_dwords()) + extra_ib2_pad);
    const bool exceeds_cur =
        (next_bo_dw > limits_.max_dwords_per_ib) ||
        (static_cast<uint64_t>(current_segment_bo_refs()) + new_bo_refs > limits_.max_bo_refs_per_ib) ||
        (static_cast<uint64_t>(current_segment_relocs()) + pass_relocs > limits_.max_relocs_per_ib);
    if (!exceeds_cur || batch_.segments.size() >= limits_.max_segments) {
        return NM_EMIT_OK;
    }
    NmEmitStatus st = close_current_segment(true);
    if (st != NM_EMIT_OK) return st;
    st = open_segment(true);
    if (st != NM_EMIT_OK) return st;
    batch_.segments.back().flags |= segment_kind_flag;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::append_ib2_block(const uint32_t *words, uint32_t count,
                                        uint32_t *out_ib2_word_offset) {
    if (!segment_open_ || batch_.segments.empty() || !words || !out_ib2_word_offset ||
        count == 0u || count > 0xFFFFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (batch_.ib2_words.size() > UINT32_MAX - count) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    }
    const uint64_t padded = ib2_padded_dwords(count);
    const uint64_t next_ib2 = static_cast<uint64_t>(current_segment_ib2_dwords_) + padded;
    const uint64_t next_bo = segment_bo_dwords(batch_.segments.back().word_count, next_ib2);
    if (next_ib2 > UINT32_MAX || next_bo > limits_.max_dwords_per_ib) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    }
    *out_ib2_word_offset = static_cast<uint32_t>(batch_.ib2_words.size());
    batch_.ib2_words.insert(batch_.ib2_words.end(), words, words + count);
    current_segment_ib2_dwords_ = static_cast<uint32_t>(next_ib2);
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_ib2_call(uint32_t ib2_word_offset, uint32_t ib2_word_count) {
    if (!segment_open_ || batch_.segments.empty() ||
        ib2_word_count == 0u || ib2_word_count > 0xFFFFFu ||
        static_cast<uint64_t>(ib2_word_offset) + ib2_word_count > batch_.ib2_words.size()) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t seg_idx = batch_.segments.back().ib_index;
    const uint32_t ib1_patch_off = batch_.segments.back().word_count + 1u;
    const uint32_t payload[3] = {0u, 0u, ib2_word_count};
    NmEmitStatus st = emit_pkt7(CP_INDIRECT_BUFFER, payload, 3);
    if (st != NM_EMIT_OK) {
        return st;
    }
    NmPm4Ib2Patch patch{};
    patch.segment_index = seg_idx;
    patch.ib1_word_offset = ib1_patch_off;
    patch.ib2_word_offset = ib2_word_offset;
    patch.ib2_word_count = ib2_word_count;
    batch_.ib2_patches.push_back(patch);
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_fs_tex_indirect_load(uint32_t ib2_desc_word_offset, uint32_t num_tex) {
    if (!segment_open_ || batch_.segments.empty() || num_tex == 0u || num_tex > 8u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t desc_words = num_tex * 16u;
    if (static_cast<uint64_t>(ib2_desc_word_offset) + desc_words > batch_.ib2_words.size()) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t seg_idx = batch_.segments.back().ib_index;
    const uint32_t state0 =
        CP_LOAD_STATE6_0_DST_OFF(0u) |
        CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
        CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
        CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX) |
        CP_LOAD_STATE6_0_NUM_UNIT(num_tex);
    const uint32_t load_patch_off = batch_.segments.back().word_count + 2u;
    const uint32_t load_payload[3] = {state0, 0u, 0u};
    NmEmitStatus st = emit_pkt7(CP_LOAD_STATE6_FRAG, load_payload, 3u);
    if (st != NM_EMIT_OK) {
        return st;
    }
    NmPm4Ib2Patch load_patch{};
    load_patch.segment_index = seg_idx;
    load_patch.ib1_word_offset = load_patch_off;
    load_patch.ib2_word_offset = ib2_desc_word_offset;
    load_patch.ib2_word_count = desc_words;
    batch_.ib2_patches.push_back(load_patch);

    const uint32_t base_patch_off = batch_.segments.back().word_count + 1u;
    const uint32_t zero_qw[2] = {0u, 0u};
    st = emit_pkt4(REG_A6XX_SP_PS_TEXMEMOBJ_BASE, zero_qw, 2u);
    if (st != NM_EMIT_OK) {
        return st;
    }
    NmPm4Ib2Patch base_patch{};
    base_patch.segment_index = seg_idx;
    base_patch.ib1_word_offset = base_patch_off;
    base_patch.ib2_word_offset = ib2_desc_word_offset;
    base_patch.ib2_word_count = desc_words;
    batch_.ib2_patches.push_back(base_patch);

    return emit_reg32(A6XX_SP_PS_TSIZE(.sp_ps_tsize = num_tex));
}

NmEmitStatus IbWriter::emit_draw_state_group(uint32_t group_id, uint64_t va, uint32_t dwords) {
    if (group_id >= 32u || va == 0ULL || (va & 0x3ULL) != 0ULL ||
        dwords == 0u || dwords > 0xFFFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t payload[3] = {
        static_cast<uint32_t>(CP_SET_DRAW_STATE__0(
            0,
            .count = dwords,
            .dirty = true,
            .disable = false,
            .disable_all_groups = false,
            .load_immed = false,
            .binning = true,
            .gmem = true,
            .sysmem = true,
            .group_id = group_id).value),
        static_cast<uint32_t>(va & 0xFFFFFFFFu),
        static_cast<uint32_t>((va >> 32u) & 0xFFFFFFFFu),
    };
    const NmEmitStatus st = emit_pkt7(CP_SET_DRAW_STATE, payload, 3u);
    if (st == NM_EMIT_OK) {
        draw_states_active_ = true;
    }
    return st;
}

NmEmitStatus IbWriter::emit_disable_all_draw_states() {
    if (!draw_states_active_) {
        return NM_EMIT_OK;
    }
    const uint32_t dis_ds[3] = {
        static_cast<uint32_t>(CP_SET_DRAW_STATE__0(
            0, .count = 0, .disable_all_groups = true, .group_id = 0).value),
        0u,
        0u,
    };
    const NmEmitStatus st = emit_pkt7(CP_SET_DRAW_STATE, dis_ds, 3u);
    if (st == NM_EMIT_OK) {
        draw_states_active_ = false;
    }
    return st;
}

bool IbWriter::has_bo_ref(const NmResourceToken &token) const {
    if (limits_.skip_reloc_tables) {
        return true;
    }
    if (!segment_open_ || batch_.segments.empty() || token.id == 0) {
        return false;
    }
    const auto &seg = batch_.segments.back();
    return seg_bo_index_.find(batch_.bo_refs.data() + seg.bo_ref_start, seg.bo_ref_count, token) != UINT32_MAX;
}

NmEmitStatus IbWriter::add_bo_ref(const NmResourceToken &token) {
    if (limits_.skip_reloc_tables) {
        return NM_EMIT_OK;
    }
    if (!segment_open_ || batch_.segments.empty() || token.id == 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    auto &seg = batch_.segments.back();
    if (seg_bo_index_.find(batch_.bo_refs.data() + seg.bo_ref_start, seg.bo_ref_count, token) != UINT32_MAX) {
        return NM_EMIT_OK;
    }
    if (seg.bo_ref_count >= limits_.max_bo_refs_per_ib) {
        return in_pass() ? NM_EMIT_ERR_UNSPLITTABLE_PASS : NM_EMIT_ERR_OUT_OF_CAPACITY;
    }
    batch_.bo_refs.push_back(token);
    seg.bo_ref_count += 1;
    seg_bo_index_.note_appended(batch_.bo_refs.data() + seg.bo_ref_start, seg.bo_ref_count);
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::add_reloc(const NmRelocEntry &reloc) {
    if (limits_.skip_reloc_tables) {
        return NM_EMIT_OK;
    }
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
    uint64_t saved_va[8]{};
    NmResourceToken saved_tok[8]{};
    std::memcpy(saved_va, compute_state_.bindless_va, sizeof(saved_va));
    std::memcpy(saved_tok, compute_state_.bindless_tokens, sizeof(saved_tok));
    compute_state_ = state;
    for (uint32_t s = 0; s < 8u; ++s) {
        if (compute_state_.bindless_va[s] == 0ULL && saved_va[s] != 0ULL) {
            compute_state_.bindless_va[s] = saved_va[s];
            compute_state_.bindless_tokens[s] = saved_tok[s];
        }
    }
}

void IbWriter::set_compute_bindless(uint32_t slot, uint64_t va, const NmResourceToken &token) {
    if (slot < 8u) {
        compute_state_.bindless_va[slot] = va;
        compute_state_.bindless_tokens[slot] = token;
    }
}

namespace {

// Translate Adreno 6xx/7xx context & A2D register offsets to Adreno 8xx (gen8_2_1 / Adreno 840)
// offsets, generated directly from Mesa a6xx.xml.h. Only called when IbWriter::is_a840() is true.
static constexpr uint16_t remap_a840_reg_slow(uint32_t reg) {
    // Array register ranges moved on A8XX:
    if (reg >= 0x8010u && reg < 0x8010u + 16u * 6u) {
        return static_cast<uint16_t>(0x82d0u + (reg - 0x8010u)); // GRAS_CL_VIEWPORT[0..15]
    }
    if (reg >= 0x8070u && reg < 0x8070u + 16u * 2u) {
        return static_cast<uint16_t>(0x80c0u + (reg - 0x8070u)); // GRAS_CL_VIEWPORT_ZCLAMP[0..15]
    }
    if (reg >= 0x80b0u && reg < 0x80b0u + 16u * 2u) {
        return static_cast<uint16_t>(0x8240u + (reg - 0x80b0u)); // GRAS_SC_SCREEN_SCISSOR[0..15]
    }
    if (reg >= 0x80d0u && reg < 0x80d0u + 16u * 2u) {
        return static_cast<uint16_t>(0x8270u + (reg - 0x80d0u)); // GRAS_SC_VIEWPORT_SCISSOR[0..15]
    }
    if (reg >= 0x8120u && reg < 0x8122u) {
        return static_cast<uint16_t>(0x8130u + (reg - 0x8120u)); // GRAS_LRZ_QUALITY_LOOKUP_TABLE[0..1]
    }
    if (reg >= 0x9200u && reg < 0x9208u) {
        return static_cast<uint16_t>(0x9240u + (reg - 0x9200u)); // VPC_VARYING_INTERP_MODE[0..7]
    }
    if (reg >= 0x9208u && reg < 0x9210u) {
        return static_cast<uint16_t>(0x9248u + (reg - 0x9208u)); // VPC_VARYING_REPLACE_MODE[0..7]
    }
    if (reg >= 0x9212u && reg < 0x9216u) {
        return static_cast<uint16_t>(0x9252u + (reg - 0x9212u)); // VPC_VARYING_LM_TRANSFER_CNTL[0..3]
    }
    if (reg >= 0x921au && reg < 0x921au + 4u * 7u) {
        return static_cast<uint16_t>(0x9184u + (reg - 0x921au)); // VPC_SO[0..3]
    }

    switch (reg) {
    case 0x8000u: return 0x8200u; // GRAS_CL_CNTL
    case 0x8001u: return 0x8201u; // GRAS_CL_VS_CLIP_CULL_DISTANCE
    case 0x8002u: return 0x8202u; // GRAS_CL_DS_CLIP_CULL_DISTANCE
    case 0x8003u: return 0x8203u; // GRAS_CL_GS_CLIP_CULL_DISTANCE
    case 0x8004u: return 0x8204u; // GRAS_CL_ARRAY_SIZE
    case 0x8005u: return 0x8080u; // GRAS_CL_INTERP_CNTL
    case 0x8006u: return 0x8205u; // GRAS_CL_GUARDBAND_CLIP_ADJ
    case 0x8007u: return 0x8101u; // GRAS_LRZ_CB_CNTL
    case 0x8008u: return 0x8206u; // GRAS_BIN_FOVEAT
    case 0x8090u: return 0x8209u; // GRAS_SU_CNTL
    case 0x8091u: return 0x820au; // GRAS_SU_POINT_MINMAX
    case 0x8092u: return 0x820bu; // GRAS_SU_POINT_SIZE
    case 0x8094u: return 0x8089u; // GRAS_SU_DEPTH_PLANE_CNTL
    case 0x8095u: return 0x808au; // GRAS_SU_POLY_OFFSET_SCALE
    case 0x8096u: return 0x808bu; // GRAS_SU_POLY_OFFSET_OFFSET
    case 0x8097u: return 0x808cu; // GRAS_SU_POLY_OFFSET_OFFSET_CLAMP
    case 0x8098u: return 0x808du; // GRAS_SU_DEPTH_BUFFER_INFO
    case 0x8099u: return 0x820du; // GRAS_SU_CONSERVATIVE_RAS_CNTL
    case 0x809bu: return 0x820eu; // GRAS_SU_VS_SIV_CNTL
    case 0x809cu: return 0x820fu; // GRAS_SU_GS_SIV_CNTL
    case 0x809du: return 0x8210u; // GRAS_SU_DS_SIV_CNTL
    case 0x80a0u: return 0x8230u; // GRAS_SC_CNTL
    case 0x80a1u: return 0x8231u; // GRAS_SC_BIN_CNTL
    case 0x80a2u: return 0x8232u; // GRAS_SC_RAS_MSAA_CNTL
    case 0x80a3u: return 0x8233u; // GRAS_SC_DEST_MSAA_CNTL
    case 0x80a4u: return 0x8237u; // GRAS_SC_MSAA_SAMPLE_POS_CNTL
    case 0x80a5u: return 0x8238u; // GRAS_SC_PROGRAMMABLE_MSAA_POS_0
    case 0x80a6u: return 0x8239u; // GRAS_SC_PROGRAMMABLE_MSAA_POS_1
    case 0x80a7u: return 0x8207u; // GRAS_ROTATION_CNTL
    case 0x80afu: return 0x8234u; // GRAS_SC_SCREEN_SCISSOR_CNTL
    case 0x80f0u: return 0x8235u; // GRAS_SC_WINDOW_SCISSOR_TL
    case 0x80f1u: return 0x8236u; // GRAS_SC_WINDOW_SCISSOR_BR
    case 0x80f4u: return 0x8208u; // GRAS_VRS_CONFIG
    case 0x80f5u: return 0x808eu; // GRAS_QUALITY_BUFFER_INFO
    case 0x80f6u: return 0x808fu; // GRAS_QUALITY_BUFFER_DIMENSION
    case 0x80f8u: return 0x8090u; // GRAS_QUALITY_BUFFER_BASE (LO)
    case 0x80f9u: return 0x8091u; // GRAS_QUALITY_BUFFER_BASE (HI)
    case 0x80fau: return 0x8092u; // GRAS_QUALITY_BUFFER_PITCH
    case 0x8100u: return 0x8212u; // GRAS_LRZ_CNTL
    case 0x8101u: return 0x8102u; // GRAS_LRZ_PS_INPUT_CNTL
    case 0x8102u: return 0x8103u; // GRAS_LRZ_MRT_BUFFER_INFO_0
    case 0x8103u: return 0x8104u; // GRAS_LRZ_BUFFER_BASE (LO)
    case 0x8104u: return 0x8105u; // GRAS_LRZ_BUFFER_BASE (HI)
    case 0x8105u: return 0x8108u; // GRAS_LRZ_BUFFER_PITCH
    case 0x8110u: return 0x8213u; // GRAS_MODE_CNTL
    case 0x8111u: return 0x810du; // GRAS_LRZ_DEPTH_CLEAR
    case 0x8113u: return 0x810fu; // GRAS_LRZ_DEPTH_BUFFER_INFO
    case 0x8114u: return 0x8086u; // GRAS_SU_DEPTH_CNTL
    case 0x8115u: return 0x8087u; // GRAS_SU_STENCIL_CNTL
    case 0x8116u: return 0x8088u; // GRAS_SU_RENDER_CNTL
    case 0x8400u: return 0x8500u; // GRAS_A2D_BLT_CNTL
    case 0x8401u: return 0x8501u; // GRAS_A2D_SRC_XMIN
    case 0x8402u: return 0x8502u; // GRAS_A2D_SRC_XMAX
    case 0x8403u: return 0x8503u; // GRAS_A2D_SRC_YMIN
    case 0x8404u: return 0x8504u; // GRAS_A2D_SRC_YMAX
    case 0x8405u: return 0x8505u; // GRAS_A2D_DEST_TL
    case 0x8406u: return 0x8506u; // GRAS_A2D_DEST_BR
    case 0x840au: return 0x8507u; // GRAS_A2D_SCISSOR_TL
    case 0x840bu: return 0x8508u; // GRAS_A2D_SCISSOR_BR
    case 0x9101u: return 0x9307u; // VPC_VS_CLIP_CULL_CNTL
    case 0x9102u: return 0x9308u; // VPC_GS_CLIP_CULL_CNTL
    case 0x9103u: return 0x9309u; // VPC_DS_CLIP_CULL_CNTL
    case 0x9104u: return 0x930au; // VPC_VS_SIV_CNTL
    case 0x9105u: return 0x930bu; // VPC_GS_SIV_CNTL
    case 0x9106u: return 0x930cu; // VPC_DS_SIV_CNTL
    case 0x9107u: return 0x930du; // VPC_RAST_STREAM_CNTL
    case 0x9108u: return 0x930eu; // VPC_RAST_CNTL
    case 0x9109u: return 0x930fu; // VPC_PC_CNTL
    case 0x910au: return 0x90c0u; // VPC_GS_PARAM_0
    case 0x910bu: return 0x90c1u; // VPC_STEREO_RENDERING_VIEWMASK
    case 0x910cu: return 0x931au; // VPC_STEREO_RENDERING_CNTL
    case 0x9216u: return 0x9180u; // VPC_SO_MAPPING_WPTR
    case 0x9217u: return 0x9181u; // VPC_SO_MAPPING_PORT
    case 0x9218u: return 0x9182u; // VPC_SO_QUERY_BASE (LO)
    case 0x9219u: return 0x9183u; // VPC_SO_QUERY_BASE (HI)
    case 0x9236u: return 0x9310u; // VPC_REPLACE_MODE_CNTL
    case 0x9300u: return 0x9312u; // VPC_ROTATION_CNTL
    case 0x9301u: return 0x9300u; // VPC_VS_CNTL
    case 0x9302u: return 0x9301u; // VPC_GS_CNTL
    case 0x9303u: return 0x9302u; // VPC_DS_CNTL
    case 0x9304u: return 0x9303u; // VPC_PS_CNTL
    case 0x9305u: return 0x9304u; // VPC_SO_CNTL
    case 0x9306u: return 0x9305u; // VPC_SO_OVERRIDE
    case 0x9307u: return 0x9306u; // VPC_PS_RAST_CNTL
    case 0x9308u: return 0x9314u; // VPC_ATTR_BUF_GMEM_SIZE
    case 0x9309u: return 0x9315u; // VPC_ATTR_BUF_GMEM_BASE
    case 0x930au: return 0x9313u; // VPC_UNKNOWN_CNTL
    case 0x9800u: return 0x9b10u; // PC_HS_PARAM_0
    case 0x9801u: return 0x9b11u; // PC_HS_PARAM_1
    case 0x9802u: return 0x9b12u; // PC_DS_PARAM
    case 0x9803u: return 0x9b15u; // PC_RESTART_INDEX
    case 0x9804u: return 0x9b00u; // PC_MODE_CNTL
    case 0x9806u: return 0x9b06u; // PC_PS_CNTL
    case 0x9807u: return 0x9b0au; // PC_DGEN_SO_OVERRIDE
    case 0x9808u: return 0x9b0bu; // PC_DGEN_SO_CNTL
    case 0x9809u: return 0x9812u; // PC_DGEN_RAST_CNTL
    case 0x980au: return 0x9b08u; // PC_DGEN_SU_CONSERVATIVE_RAS_CNTL
    case 0x9810u: return 0x9816u; // PC_TESS_BASE (LO)
    case 0x9811u: return 0x9817u; // PC_TESS_BASE (HI)
    case 0x9840u: return 0x9800u; // PC_DRAW_INITIATOR
    case 0x9841u: return 0x9801u; // PC_KERNEL_INITIATOR
    case 0x9842u: return 0x9802u; // PC_EVENT_INITIATOR
    case 0x9884u: return 0x9813u; // PC_HS_PATCH_SIZE
    case 0x9885u: return 0x9814u; // PC_HS_BUFFER_SIZE
    case 0x9886u: return 0x9815u; // PC_TF_BUFFER_SIZE
    case 0x9b00u: return 0x9b01u; // PC_CNTL
    case 0x9b01u: return 0x9b02u; // PC_VS_CNTL
    case 0x9b02u: return 0x9b03u; // PC_GS_CNTL
    case 0x9b03u: return 0x9b04u; // PC_HS_CNTL
    case 0x9b04u: return 0x9b05u; // PC_DS_CNTL
    case 0x9b05u: return 0x9b13u; // PC_GS_PARAM_0
    case 0x9b07u: return 0x9b09u; // PC_STEREO_RENDERING_CNTL
    case 0x9b08u: return 0x9b0du; // PC_STEREO_RENDERING_VIEWMASK
    case 0x9b09u: return 0x9b16u; // PC_ATTR_BUF_GMEM_SIZE
    case 0xab20u: return 0xab09u; // SP_GFX_USIZE
    case 0xab21u: return 0xab07u; // SP_WINDOW_OFFSET
    default: return static_cast<uint16_t>(reg);
    }
}

static constexpr uint32_t kA840LutBase = 0x8000u;
static constexpr uint32_t kA840LutSize = 0x1c00u; // 0x8000..0x9BFF (14 KiB)

static constexpr std::array<uint16_t, kA840LutSize> make_a840_reg_lut() {
    std::array<uint16_t, kA840LutSize> lut{};
    for (uint32_t i = 0; i < kA840LutSize; ++i) {
        lut[i] = remap_a840_reg_slow(kA840LutBase + i);
    }
    return lut;
}

static const std::array<uint16_t, kA840LutSize> kA840RegLut = make_a840_reg_lut();

static inline uint32_t remap_a840_reg(uint32_t reg) {
    if (reg >= kA840LutBase && reg < kA840LutBase + kA840LutSize) {
        return kA840RegLut[reg - kA840LutBase];
    }
    if (__builtin_expect(reg == 0xab20u, 0)) return 0xab09u;
    if (__builtin_expect(reg == 0xab21u, 0)) return 0xab07u;
    return reg;
}

// Adreno 840 (0x44050a31, 18 MiB GMEM, 6 CCUs, a8xx_gen2 + a8xx_vpc_cache_lg) GMEM cache layout
// computed by Mesa fd6_calc_gmem_cache_offsets():
static constexpr uint32_t kA840SysmemVpcBvPosSize   = 32u * 1024u;
static constexpr uint32_t kA840SysmemVpcBvPosOffset = 0x11d0000u;
static constexpr uint32_t kA840SysmemVpcAttrSize    = 128u * 1024u;
static constexpr uint32_t kA840SysmemVpcAttrOffset  = 0x1110000u;
static constexpr uint32_t kA840SysmemVpcPosSize     = 64u * 1024u;
static constexpr uint32_t kA840SysmemVpcPosOffset   = 0x10b0000u;
static constexpr uint32_t kA840SysmemColorCcuOffset = 0x0ff0000u;
static constexpr uint32_t kA840SysmemDepthCcuOffset = 0x0ed0000u;

static constexpr uint32_t kA840GmemVpcBvPosSize     = 32u * 1024u;
static constexpr uint32_t kA840GmemVpcBvPosOffset   = 0x11d0000u;
static constexpr uint32_t kA840GmemVpcAttrSize      = 48u * 1024u;
static constexpr uint32_t kA840GmemVpcAttrOffset    = 0x1188000u;
static constexpr uint32_t kA840GmemVpcPosSize       = 24u * 1024u;
static constexpr uint32_t kA840GmemVpcPosOffset     = 0x1164000u;
static constexpr uint32_t kA840GmemColorCcuOffset   = 0x114c000u;
static constexpr uint32_t kA840GmemDepthCcuOffset   = 0x0fcc000u;

} // namespace

NmEmitStatus IbWriter::emit_pkt4_raw(uint32_t reg, const uint32_t *values, uint32_t count) {
    // pm4_pkt4_hdr takes uint16_t reg offset; reject reg > 0xFFFFu instead of silently truncating.
    if (reg == 0 || reg > 0xFFFFu || count == 0 || count >= 0x7Fu || !values) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const NmEmitStatus st = claim_ib1_words(1u + count);
    if (st != NM_EMIT_OK) return st;
    batch_.words.push_back(pm4_pkt4_hdr(static_cast<uint16_t>(reg), static_cast<uint16_t>(count)));
    append_claimed_words(values, count);
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_reg32_raw(struct fd_reg_pair reg) {
    if (reg.reg == 0 || reg.reg > 0xFFFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const NmEmitStatus st = claim_ib1_words(2u);
    if (st != NM_EMIT_OK) return st;
    batch_.words.push_back(pm4_pkt4_hdr(static_cast<uint16_t>(reg.reg), 1u));
    batch_.words.push_back(static_cast<uint32_t>(reg.value & 0xFFFFFFFFu));
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_context_reg_bunch_raw(const std::pair<uint32_t, uint32_t> *reg_vals, size_t count) {
    if (!reg_vals || count == 0 || count * 2 > 0x3FFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (!segment_open_ || batch_.segments.empty()) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t total_dwords = 1u + static_cast<uint32_t>(count * 2u);
    auto &seg = batch_.segments.back();
    if (segment_bo_dwords(static_cast<uint64_t>(seg.word_count) + total_dwords,
                          current_segment_ib2_dwords_) > limits_.max_dwords_per_ib) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    }
    for (size_t i = 0; i < count; ++i) {
        const uint32_t reg = reg_vals[i].first;
        // A6xx/A7xx/A8xx CP_CONTEXT_REG_BUNCH strictly forbids non-context & A2D registers:
        // hardware context register banks are exclusively 0x8000..0xBFFF with bit 10 (0x0400) == 0.
        if (reg < 0x8000u || reg >= 0xC000u || (reg & 0x0400u) != 0u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }
    const uint32_t hdr = pm4_pkt7_hdr(static_cast<uint8_t>(CP_CONTEXT_REG_BUNCH),
                                      static_cast<uint16_t>(count * 2u));
    const size_t base = batch_.words.size();
    batch_.words.resize(base + total_dwords);
    uint32_t *dst = batch_.words.data() + base;
    *dst++ = hdr;
    for (size_t i = 0; i < count; ++i) {
        *dst++ = reg_vals[i].first;
        *dst++ = reg_vals[i].second;
    }
    seg.word_count += total_dwords;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count) {
    if (reg == 0 || reg > 0xFFFFu || count == 0 || count >= 0x7Fu || !values) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (!is_a840()) {
        return emit_pkt4_raw(reg, values, count);
    }
    const uint32_t reg_end = reg + count;
    if (reg_end <= kA840LutBase ||
        (reg >= kA840LutBase + kA840LutSize && (reg_end <= 0xab20u || reg > 0xab21u))) {
        return emit_pkt4_raw(reg, values, count);
    }
    // Remap each register in the run and coalesce contiguous A8XX runs into PKT4 packets.
    uint32_t i = 0;
    while (i < count) {
        const uint32_t r0 = remap_a840_reg(reg + i);
        uint32_t run = 1;
        while (i + run < count && remap_a840_reg(reg + i + run) == r0 + run) {
            ++run;
        }
        const NmEmitStatus st = emit_pkt4_raw(r0, values + i, run);
        if (st != NM_EMIT_OK) return st;
        i += run;
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_reg32(struct fd_reg_pair reg) {
    if (reg.reg == 0 || reg.reg > 0xFFFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (is_a840()) {
        reg.reg = remap_a840_reg(reg.reg);
    }
    return emit_reg32_raw(reg);
}

NmEmitStatus IbWriter::emit_reg64(struct fd_reg_pair reg_lo, uint64_t value) {
    if (reg_lo.reg == 0 || reg_lo.reg > 0xFFFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint64_t combined = value | reg_lo.value;
    const uint32_t words[2] = {
        static_cast<uint32_t>(combined & 0xFFFFFFFFu),
        static_cast<uint32_t>((combined >> 32) & 0xFFFFFFFFu),
    };
    return emit_pkt4(reg_lo.reg, words, 2u);
}

NmEmitStatus IbWriter::emit_pkt7(enum adreno_pm4_type3_packets opcode,
                                 const uint32_t *payload, uint32_t count) {
    if (count > 0x3FFFu || (count > 0 && !payload)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (!in_barrier_emit_) {
        switch (opcode) {
            case CP_NOP:
            case CP_SET_MODE:
            case CP_THREAD_CONTROL:
            case CP_SET_MARKER:
            case CP_SKIP_IB2_ENABLE_GLOBAL:
            case CP_SKIP_IB2_ENABLE_LOCAL:
            case CP_SET_VISIBILITY_OVERRIDE:
            case CP_CONTEXT_REG_BUNCH:
            case CP_WAIT_FOR_IDLE:
            case CP_WAIT_MEM_WRITES:
            case CP_WAIT_FOR_ME:
            case CP_BARRIER:
            case CP_CCHE_INVALIDATE:
            case CP_LOAD_STATE6:
            case CP_LOAD_STATE6_GEOM:
            case CP_LOAD_STATE6_FRAG:
            case CP_SET_BIN_DATA5_OFFSET:
            case CP_SET_PSEUDO_REG:
            case CP_WAIT_REG_MEM:
            case CP_REG_TO_MEM:
            case CP_COND_WRITE5:
            case CP_MEM_TO_SCRATCH_MEM:
            case CP_BV_BR_COUNT_OPS:
                break;
            case CP_SET_DRAW_STATE:
                if (count > 0u && payload && (payload[0] & CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS) == 0u) {
                    draw_states_active_ = true;
                }
                break;
            case CP_EXEC_CS:
            case CP_EXEC_CS_INDIRECT:
                reset_barrier_state();
                dirty_domains_ |= NM_DIRTY_UCHE_WRITE;
                break;
            case CP_MEMCPY:
            case CP_MEM_TO_MEM:
            case CP_MEM_WRITE:
                reset_barrier_state();
                // Adreno CP/SQE memory writes bypass UCHE and land directly in DRAM:
                // consumers need CP_WAIT_MEM_WRITES (+ reader CACHE_INVALIDATE7), not CACHE_CLEAN.
                dirty_domains_ |= NM_DIRTY_CP_MEM_WRITE;
                break;
            case CP_BLIT:
                reset_barrier_state();
                // A2D 2D blits write through RB/CCU color (and A2D blit cache), not SP/UCHE storage images.
                dirty_domains_ |= NM_DIRTY_CCU_COLOR | NM_DIRTY_BLIT_CACHE;
                break;
            case CP_DRAW_INDX_OFFSET:
            case CP_DRAW_INDIRECT_MULTI:
                reset_barrier_state();
                dirty_domains_ |= NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH;
                if (pass_has_shader_uav_write_) {
                    dirty_domains_ |= NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE;
                }
                break;
            case CP_EVENT_WRITE7: {
                const uint32_t ev = (count > 0u && payload) ? (payload[0] & 0x3Fu) : 0x3Fu;
                if (ev == CCU_RESOLVE) {
                    reset_barrier_state();
                    dirty_domains_ |= NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH |
                                      NM_DIRTY_BLIT_CACHE | NM_DIRTY_IMAGE_WRITE;
                }
                break;
            }
            default:
                reset_barrier_state();
                dirty_domains_ |= NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH |
                                  NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE;
                break;
        }
    }
    if (is_a840() && count >= 1u) {
        if (opcode == CP_SET_MARKER) {
            // A8XX_CP_SET_MARKER_0: USES_GMEM moved from bit 4 (0x10) to bit 7 (0x80).
            // Accept either bit as input so callers remain idempotent.
            const uint32_t a6_w0 = payload[0];
            const uint32_t mode = a6_w0 & A6XX_CP_SET_MARKER_0_MODE__MASK;
            const bool uses_gmem =
                (a6_w0 & (A6XX_CP_SET_MARKER_0_USES_GMEM | A8XX_CP_SET_MARKER_0_USES_GMEM)) != 0u;
            uint32_t a8_w0 =
                A8XX_CP_SET_MARKER_0_MODE(static_cast<enum a6xx_marker>(mode)) |
                (uses_gmem ? A8XX_CP_SET_MARKER_0_USES_GMEM : 0u);
            const NmEmitStatus st = claim_ib1_words(1u + count);
            if (st != NM_EMIT_OK) return st;
            batch_.words.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(count)));
            batch_.words.push_back(a8_w0);
            if (count > 1u) append_claimed_words(payload + 1, count - 1u);
            return NM_EMIT_OK;
        }
        if (opcode == CP_REG_TO_MEM && (payload[0] & 0x3FFFFu) == REG_A6XX_CP_ALWAYS_ON_COUNTER) {
            const uint32_t a8_w0 = (payload[0] & ~0x3FFFFu) | (REG_A8XX_CP_ALWAYS_ON_COUNTER & 0x3FFFFu);
            const NmEmitStatus st = claim_ib1_words(1u + count);
            if (st != NM_EMIT_OK) return st;
            batch_.words.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(count)));
            batch_.words.push_back(a8_w0);
            if (count > 1u) append_claimed_words(payload + 1, count - 1u);
            return NM_EMIT_OK;
        }
    }
    const NmEmitStatus st = claim_ib1_words(1u + count);
    if (st != NM_EMIT_OK) return st;
    batch_.words.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(count)));
    if (count > 0u) append_claimed_words(payload, count);
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_context_reg_bunch(const std::pair<uint32_t, uint32_t> *reg_vals, size_t count) {
    if (!reg_vals || count == 0 || count * 2 > 0x3FFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (!is_a840()) {
        return emit_context_reg_bunch_raw(reg_vals, count);
    }
    if (count <= 64u) {
        std::pair<uint32_t, uint32_t> stack_remapped[64];
        for (size_t i = 0; i < count; ++i) {
            stack_remapped[i] = {remap_a840_reg(reg_vals[i].first), reg_vals[i].second};
        }
        return emit_context_reg_bunch_raw(stack_remapped, count);
    }
    std::vector<std::pair<uint32_t, uint32_t>> remapped(count);
    for (size_t i = 0; i < count; ++i) {
        remapped[i] = {remap_a840_reg(reg_vals[i].first), reg_vals[i].second};
    }
    return emit_context_reg_bunch_raw(remapped.data(), remapped.size());
}

NmEmitStatus IbWriter::emit_ccu_cache_cntl(bool gmem) {
    if (is_a840()) {
        const auto ccu = gmem
            ? RB_CCU_CACHE_CNTL(
                  A8XX,
                  .depth_cache_size = CCU_CACHE_SIZE_FULL,
                  .depth_offset = kA840GmemDepthCcuOffset,
                  .color_cache_size = CCU_CACHE_SIZE_EIGHTH,
                  .color_offset = kA840GmemColorCcuOffset,
              )
            : RB_CCU_CACHE_CNTL(
                  A8XX,
                  .depth_cache_size = CCU_CACHE_SIZE_THREE_QUARTER,
                  .depth_offset = kA840SysmemDepthCcuOffset,
                  .color_cache_size = CCU_CACHE_SIZE_FULL,
                  .color_offset = kA840SysmemColorCcuOffset,
              );
        return emit_reg32_raw(ccu);
    }
    if (gmem) {
        const uint32_t gmem_ccu_offset =
            is_a750() ? NM_A750_GMEM_COLOR_CCU_OFFSET : NM_A740_GMEM_COLOR_CCU_OFFSET;
        const auto ccu = RB_CCU_CACHE_CNTL(
            A7XX,
            .depth_offset_hi = 0,
            .color_offset_hi = gmem_ccu_offset >> 21u,
            .depth_cache_size = CCU_CACHE_SIZE_FULL,
            .depth_offset = 0,
            .color_cache_size = CCU_CACHE_SIZE_EIGHTH,
            .color_offset = gmem_ccu_offset & 0x1FFFFFu,
        );
        return emit_reg32_raw(ccu);
    }
    const auto ccu = RB_CCU_CACHE_CNTL(
        A7XX,
        .depth_offset_hi = 0,
        .color_offset_hi = 0,
        .depth_cache_size = CCU_CACHE_SIZE_FULL,
        .depth_offset = 0,
        .color_cache_size = CCU_CACHE_SIZE_FULL,
        .color_offset = 0x180000u,
    );
    return emit_reg32_raw(ccu);
}

NmEmitStatus IbWriter::emit_bin_size_regs(uint32_t bin_w, uint32_t bin_h,
                                          enum a6xx_render_mode render_mode,
                                          enum a6xx_buffers_location loc,
                                          enum a6xx_lrz_feedback_mask lrz_mask) {
    if (is_a840()) {
        const auto gras_bin = GRAS_SC_BIN_CNTL(
            A8XX,
            .binw = bin_w,
            .binh = bin_h,
            .render_mode = render_mode,
            .lrz_feedback_zmode_mask = lrz_mask,
        );
        const auto rb_cntl = RB_CNTL(
            A8XX,
            .binw = bin_w,
            .binh = bin_h,
            .render_mode = render_mode,
            .lrz_feedback_zmode_mask = lrz_mask,
        );
        NmEmitStatus st = emit_reg32_raw(gras_bin);
        if (st != NM_EMIT_OK) return st;
        st = emit_reg32_raw(rb_cntl);
        if (st != NM_EMIT_OK) return st;

        // Mesa tu_cmd_buffer.cc:1068-1092: A8XX requires TPL1/SP bin size + RB GMEM dimensions.
        const auto tpl_bin = TPL1_BIN_SIZE(A8XX, .binw = bin_w, .binh = bin_h);
        const auto tpla_bin = TPL1_A2D_BIN_SIZE(A8XX, .binw = bin_w, .binh = bin_h);
        const auto sp_bin = SP_BIN_SIZE(A8XX, .binw = bin_w, .binh = bin_h);
        const auto depth_dim = RB_DEPTH_GMEM_DIMENSION(A8XX, .width = bin_w, .height = bin_h);
        const auto sten_dim = RB_STENCIL_GMEM_DIMENSION(A8XX, .width = bin_w, .height = bin_h);
        const auto res_dim = RB_RESOLVE_GMEM_DIMENSION(A8XX, .width = bin_w, .height = bin_h);
        std::pair<uint32_t, uint32_t> crb[14];
        crb[0] = {tpl_bin.reg, static_cast<uint32_t>(tpl_bin.value)};
        crb[1] = {tpla_bin.reg, static_cast<uint32_t>(tpla_bin.value)};
        crb[2] = {sp_bin.reg, static_cast<uint32_t>(sp_bin.value)};
        for (int i = 0; i < 8; ++i) {
            const auto mrt_dim = RB_MRT_GMEM_DIMENSION_REG(A8XX, i, .width = bin_w, .height = bin_h);
            crb[3 + i] = {mrt_dim.reg, static_cast<uint32_t>(mrt_dim.value)};
        }
        crb[11] = {depth_dim.reg, static_cast<uint32_t>(depth_dim.value)};
        crb[12] = {sten_dim.reg, static_cast<uint32_t>(sten_dim.value)};
        crb[13] = {res_dim.reg, static_cast<uint32_t>(res_dim.value)};
        st = emit_context_reg_bunch_raw(crb, 14);
        if (st != NM_EMIT_OK) return st;

        const auto res_cntl3 = RB_RESOLVE_CNTL_3(A8XX, .binw = bin_w, .binh = bin_h);
        return emit_reg32_raw(res_cntl3);
    }

    const auto gras_bin = GRAS_SC_BIN_CNTL(
        A7XX,
        .binw = bin_w,
        .binh = bin_h,
        .render_mode = render_mode,
        .buffers_location = loc,
        .lrz_feedback_zmode_mask = lrz_mask,
    );
    const auto rb_cntl = RB_CNTL(
        A7XX,
        .binw = bin_w,
        .binh = bin_h,
        .render_mode = render_mode,
        .buffers_location = loc,
        .lrz_feedback_zmode_mask = lrz_mask,
    );
    const auto res_cntl3 = RB_RESOLVE_CNTL_3(A7XX, .binw = bin_w, .binh = bin_h);
    NmEmitStatus st = emit_reg32_raw(gras_bin);
    if (st != NM_EMIT_OK) return st;
    st = emit_reg32_raw(rb_cntl);
    if (st != NM_EMIT_OK) return st;
    return emit_reg32_raw(res_cntl3);
}

NmEmitStatus IbWriter::emit_context_reg_bunch(const std::vector<std::pair<uint32_t, uint32_t>> &reg_vals) {
    return emit_context_reg_bunch(reg_vals.data(), reg_vals.size());
}

NmEmitStatus IbWriter::emit_raw_words(const uint32_t *words, uint32_t count) {
    if (count == 0) {
        return NM_EMIT_OK;
    }
    if (!words) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    reset_barrier_state();
    dirty_domains_ = NM_DIRTY_ALL;
    const NmEmitStatus st = claim_ib1_words(count);
    if (st != NM_EMIT_OK) return st;
    append_claimed_words(words, count);
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu) {
    return emit_a740_barrier_ex(flush_writes, invalidate_reads, clean_ccu, 0u, 0u, 0u);
}

NmEmitStatus IbWriter::emit_event_signal_write(uint64_t event_va, uint64_t event_val) {
    struct ScopedBarrierEmit {
        bool &flag;
        explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = false; }
    } scoped_guard(in_barrier_emit_);
    const uint32_t mw_pkt[4] = {
        static_cast<uint32_t>(event_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((event_va >> 32u) & 0xFFFFFFFFu),
        static_cast<uint32_t>(event_val & 0xFFFFFFFFu),
        static_cast<uint32_t>((event_val >> 32u) & 0xFFFFFFFFu),
    };
    NmEmitStatus st = emit_pkt7(CP_MEM_WRITE, mw_pkt, 4);
    if (st != NM_EMIT_OK) return st;
    return emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
}

NmEmitStatus IbWriter::emit_a740_uche_coherent_barrier() {
    if (fast_sync_disabled()) {
        return emit_a740_barrier(true, true, true);
    }
    const uint64_t b_idx = g_fs_barriers.fetch_add(1u, std::memory_order_relaxed) + 1u;
    g_fs_cs_buf_only.fetch_add(1u, std::memory_order_relaxed);
    g_fs_wfi_saved.fetch_add(1u, std::memory_order_relaxed);
    g_fs_ccu_saved.fetch_add(1u, std::memory_order_relaxed);
    if (b_idx == 2000u || b_idx == 200000u || (log_fast_sync_enabled() && (b_idx % 50000u) == 0u)) {
        if (log_fast_sync_enabled()) {
            std::fprintf(stderr,
                         "[NM-V2 pid=%d] FastSync active: barriers=%llu cs_buf_only=%llu wfi_saved=%llu ccu_saved=%llu "
                         "| zero=%llu cs_tex=%llu cs_ubwc=%llu cs_nonsp=%llu noncs=%llu | uche_clean=%llu(zero=%llu,cs_tex=%llu) "
                         "| zero_src(seg=%llu,fence=%llu,cmd=%llu,pres=%llu,oth=%llu) "
                         "uche_z(seg=%llu,fence=%llu,cmd=%llu,pres=%llu,oth=%llu)\n",
                         static_cast<int>(::getpid()),
                         static_cast<unsigned long long>(b_idx),
                         static_cast<unsigned long long>(g_fs_cs_buf_only.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_wfi_saved.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_ccu_saved.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_stg.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_cs_tex.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_cs_ubwc.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_cs_nonsp.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_noncs_src.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_clean.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_clean_zero.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_clean_cs_tex.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[1].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[2].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[3].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[4].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[0].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[1].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[2].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[3].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[4].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[0].load(std::memory_order_relaxed)));
        } else {
            std::fprintf(stderr,
                         "[NM-V2 pid=%d] FastSync active: barriers=%llu cs_buf_only=%llu wfi_saved=%llu ccu_saved=%llu\n",
                         static_cast<int>(::getpid()),
                         static_cast<unsigned long long>(b_idx),
                         static_cast<unsigned long long>(g_fs_cs_buf_only.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_wfi_saved.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_ccu_saved.load(std::memory_order_relaxed)));
        }
    }
    if (barrier_wfi_done_ && barrier_cche_invalidated_) {
        return NM_EMIT_OK;
    }
    struct ScopedBarrierEmit {
        bool &flag;
        explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = false; }
    } scoped_guard(in_barrier_emit_);
    if (!barrier_wfi_done_) {
        NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        barrier_wfi_done_ = true;
    }
    if (!barrier_cche_invalidated_) {
        NmEmitStatus st = emit_pkt7(CP_CCHE_INVALIDATE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        barrier_cche_invalidated_ = true;
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_sysmem_pre_ds_clear_sync() {
    // A2D clears write depth/stencil through CCU color, not CCU depth. If a preceding
    // SYSMEM 3D pass left dirty lines in CCU depth, clean & invalidate CCU depth first so
    // they cannot later evict and clobber the freshly cleared depth tiles.
    if ((dirty_domains_ & NM_DIRTY_CCU_DEPTH) == 0u) {
        if (!barrier_wfi_done_) {
            struct ScopedBarrierEmit {
                bool &flag;
                explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
                ~ScopedBarrierEmit() { flag = false; }
            } scoped_guard(in_barrier_emit_);
            NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            barrier_wfi_done_ = true;
        }
        return NM_EMIT_OK;
    }
    struct ScopedBarrierEmit {
        bool &flag;
        explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = false; }
    } scoped_guard(in_barrier_emit_);
    const auto emit_ev = [&](enum vgt_event_type ev) -> NmEmitStatus {
        const auto ev0 = CP_EVENT_WRITE7_0(
            .event = ev, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
        const uint32_t w0 = static_cast<uint32_t>(ev0.value);
        return emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    };
    NmEmitStatus st = emit_ev(CCU_CLEAN_DEPTH);
    if (st != NM_EMIT_OK) return st;
    st = emit_ev(CCU_INVALIDATE_DEPTH);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    dirty_domains_ &= ~NM_DIRTY_CCU_DEPTH;
    barrier_wfi_done_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_sysmem_clear_sync(bool color_cleared, bool ds_cleared) {
    static const bool sDisableFastClearSync = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_FAST_CLEAR_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (sDisableFastClearSync || fast_sync_disabled()) {
        if (ds_cleared) {
            const auto ev_z = CP_EVENT_WRITE7_0(
                .event = CCU_CLEAN_DEPTH, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
            const uint32_t wz = static_cast<uint32_t>(ev_z.value);
            NmEmitStatus st = emit_pkt7(CP_EVENT_WRITE7, &wz, 1);
            if (st != NM_EMIT_OK) return st;
        }
        return emit_a740_barrier(true, true, true);
    }
    // Mesa Turnip tu_clear_blit.cc:5401-5411 exact SYSMEM A2D clear sync:
    // A2D writes through CCU color. Flush CCU color (+ CCU depth if ds_cleared) and invalidate
    // ONLY the cleared CCU domain(s) behind a single WFI. ZERO CACHE_CLEAN and ZERO
    // CACHE_INVALIDATE7 so L2 UCHE textures/shaders/VBs and untouched CCU domains stay hot!
    struct ScopedBarrierEmit {
        bool &flag;
        explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = false; }
    } scoped_guard(in_barrier_emit_);
    const auto emit_ev = [&](enum vgt_event_type ev) -> NmEmitStatus {
        const auto ev0 = CP_EVENT_WRITE7_0(
            .event = ev, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
        const uint32_t w0 = static_cast<uint32_t>(ev0.value);
        return emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    };
    NmEmitStatus st = emit_ev(CCU_CLEAN_COLOR);
    if (st != NM_EMIT_OK) return st;
    if (ds_cleared) {
        st = emit_ev(CCU_CLEAN_DEPTH);
        if (st != NM_EMIT_OK) return st;
        st = emit_ev(CCU_INVALIDATE_DEPTH);
        if (st != NM_EMIT_OK) return st;
    }
    if (color_cleared) {
        st = emit_ev(CCU_INVALIDATE_COLOR);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    dirty_domains_ &= ~(NM_DIRTY_CCU_COLOR | NM_DIRTY_BLIT_CACHE);
    if (ds_cleared) {
        dirty_domains_ &= ~NM_DIRTY_CCU_DEPTH;
    }
    // Keep barrier_uche_invalidated_ = false so a subsequent TPL1 read of a clear-only pass
    // still invalidates stale UCHE lines on the next read barrier.
    barrier_uche_invalidated_ = false;
    barrier_wfi_done_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_barrier_ex(bool flush_writes, bool invalidate_reads, bool clean_ccu,
                                            uint32_t src_stages, uint32_t dst_stages,
                                            uint32_t resource_hints) {
    const bool fast_sync = !fast_sync_disabled();
    const uint8_t diag_tag = (diag_barrier_tag_ < 5u) ? diag_barrier_tag_ : 0u;
    diag_barrier_tag_ = 0u;
    const uint64_t b_idx = g_fs_barriers.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (log_fast_sync_enabled()) {
        if (src_stages == 0u || dst_stages == 0u) {
            g_fs_d_zero_stg.fetch_add(1u, std::memory_order_relaxed);
            g_fs_d_zero_by_tag[diag_tag].fetch_add(1u, std::memory_order_relaxed);
        } else if (src_stages == NM_STAGE_COMPUTE) {
            if ((dst_stages & ~(NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT)) != 0u) {
                g_fs_d_cs_nonsp.fetch_add(1u, std::memory_order_relaxed);
            } else if ((resource_hints & 2u) != 0u) {
                g_fs_d_cs_ubwc.fetch_add(1u, std::memory_order_relaxed);
            } else if ((resource_hints & 1u) != 0u) {
                g_fs_d_cs_tex.fetch_add(1u, std::memory_order_relaxed);
            }
        } else {
            g_fs_d_noncs_src.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    if (fast_sync && (b_idx == 2000u || b_idx == 200000u || (log_fast_sync_enabled() && (b_idx % 50000u) == 0u))) {
        if (log_fast_sync_enabled()) {
            std::fprintf(stderr,
                         "[NM-V2 pid=%d] FastSync active: barriers=%llu cs_buf_only=%llu wfi_saved=%llu ccu_saved=%llu "
                         "| zero=%llu cs_tex=%llu cs_ubwc=%llu cs_nonsp=%llu noncs=%llu | uche_clean=%llu(zero=%llu,cs_tex=%llu) "
                         "| zero_src(seg=%llu,fence=%llu,cmd=%llu,pres=%llu,oth=%llu) "
                         "uche_z(seg=%llu,fence=%llu,cmd=%llu,pres=%llu,oth=%llu)\n",
                         static_cast<int>(::getpid()),
                         static_cast<unsigned long long>(b_idx),
                         static_cast<unsigned long long>(g_fs_cs_buf_only.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_wfi_saved.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_ccu_saved.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_stg.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_cs_tex.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_cs_ubwc.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_cs_nonsp.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_noncs_src.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_clean.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_clean_zero.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_clean_cs_tex.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[1].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[2].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[3].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[4].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_zero_by_tag[0].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[1].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[2].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[3].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[4].load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_d_uche_zero_by_tag[0].load(std::memory_order_relaxed)));
        } else {
            std::fprintf(stderr,
                         "[NM-V2 pid=%d] FastSync active: barriers=%llu cs_buf_only=%llu wfi_saved=%llu ccu_saved=%llu\n",
                         static_cast<int>(::getpid()),
                         static_cast<unsigned long long>(b_idx),
                         static_cast<unsigned long long>(g_fs_cs_buf_only.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_wfi_saved.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(g_fs_ccu_saved.load(std::memory_order_relaxed)));
        }
    }

    // Fast Path A (Mesa tu_cmd_buffer.cc:5863-5923, 6056-6128): Compute -> SP
    // (Compute / Vertex / Fragment, excluding CP PFP indirect buffers which tag ALL_COMMANDS,
    // and excluding CCU color/depth attachments & Blit stages).
    // On Adreno 7xx, BOTH SP buffer writes (stg) AND SP storage image writes (stib) write into
    // L2 UCHE, and BOTH SP buffer reads (ldg) AND TP texture reads (sam/isam) read from the same
    // shared L2 UCHE coherently. Thus zero CCU flushes, zero CACHE_CLEAN (DRAM writeback), and
    // zero CACHE_INVALIDATE7 (L2 wipe) are required — only WFI + CP_CCHE_INVALIDATE!
    // Non-UBWC textures (resource_hints & 1, !(resource_hints & 2)) and heap/aliased buffers
    // (resource_hints & 8) take this path ONLY when no CCU/Blit writes are currently dirty.
    static const bool sDisableCsTexUche = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_CS_TEX_UCHE");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const uint32_t kSpStages = NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT;
    const bool sp_buffer_stages =
        src_stages != 0u &&
        ((src_stages & ~kSpStages) == 0u) &&
        dst_stages != 0u &&
        ((dst_stages & ~kSpStages) == 0u);
    const bool dirty_ccu_or_blit =
        (dirty_domains_ & (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH | NM_DIRTY_BLIT_CACHE)) != 0u;
    const bool dirty_non_buf = dirty_ccu_or_blit || ((dirty_domains_ & NM_DIRTY_IMAGE_WRITE) != 0u);
    // HazardTracker-proven Compute -> SP non-UBWC texture/image hazards (bit 0 set, bit 1 UBWC clear,
    // bit 3 explicit/unknown clear) guarantee the resource was written strictly via UCHE (stib/stg),
    // never CCU, so unrelated dirty CCU render targets do not need to force a full L2 CACHE_CLEAN +
    // CACHE_INVALIDATE7 wipe! Explicit barriers (bit 3) keep the conservative !dirty_ccu_or_blit gate.
    const bool proven_cs_non_ubwc_tex =
        !sDisableCsTexUche && ((resource_hints & 1u) != 0u) && ((resource_hints & 8u) == 0u);
    const bool cs_to_cs_buf =
        fast_sync &&
        sp_buffer_stages &&
        ((resource_hints & 2u) == 0u) &&
        ((((resource_hints & 1u) == 0u) &&
          (((resource_hints & 4u) != 0u) ||
           (((resource_hints & 8u) != 0u) && !dirty_non_buf))) ||
         proven_cs_non_ubwc_tex ||
         (!sDisableCsTexUche && !dirty_ccu_or_blit && ((resource_hints & (1u | 8u)) != 0u)));
    if (cs_to_cs_buf) {
        g_fs_cs_buf_only.fetch_add(1u, std::memory_order_relaxed);
        g_fs_wfi_saved.fetch_add(1u, std::memory_order_relaxed);
        g_fs_ccu_saved.fetch_add(1u, std::memory_order_relaxed);
        if (barrier_wfi_done_ && barrier_cche_invalidated_) {
            return NM_EMIT_OK;
        }
        struct ScopedBarrierEmit {
            bool &flag;
            explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
            ~ScopedBarrierEmit() { flag = false; }
        } scoped_guard(in_barrier_emit_);
        if (!barrier_wfi_done_) {
            NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            barrier_wfi_done_ = true;
        }
        if (!barrier_cche_invalidated_) {
            NmEmitStatus st = emit_pkt7(CP_CCHE_INVALIDATE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            barrier_cche_invalidated_ = true;
        }
        return NM_EMIT_OK;
    }

    // Fast Path A2 (Mesa tu_cmd_buffer.cc:5919-5955 `UCHE_WRITE -> CP_READ`):
    // Compute shader wrote an indirect dispatch/draw buffer (`NM_STAGE_COMPUTE -> NM_STAGE_ALL_COMMANDS`,
    // HazardTracker-proven non-UBWC resource: `(resource_hints & (2|8)) == 0`, including `MTLHeap`
    // suballocated indirect buffers which tag bit 0!). CP PFP/ME reads from DRAM, so only
    // `CACHE_CLEAN + WAIT_MEM_WRITES + WFI + CCHE_INVALIDATE` is needed — ZERO CCU clean/invalidate
    // and ZERO `CACHE_INVALIDATE7` (keeping the entire L2 UCHE cache warm for the immediately
    // following indirect compute shader, e.g. `CP_EXEC_CS_INDIRECT`!).
    const bool cs_to_cp_indirect_buf =
        fast_sync &&
        src_stages != 0u &&
        ((src_stages & ~kSpStages) == 0u) &&
        dst_stages == NM_STAGE_ALL_COMMANDS &&
        ((resource_hints & (2u | 8u)) == 0u);
    if (cs_to_cp_indirect_buf) {
        g_fs_ccu_saved.fetch_add(1u, std::memory_order_relaxed);
        const bool need_clean = flush_writes && !barrier_uche_flushed_;
        const bool need_wfi = need_clean || !barrier_wfi_done_;
        const bool need_cche = invalidate_reads && !barrier_cche_invalidated_;
        if (!need_clean && !need_wfi && !need_cche) {
            return NM_EMIT_OK;
        }
        struct ScopedBarrierEmit {
            bool &flag;
            explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
            ~ScopedBarrierEmit() { flag = false; }
        } scoped_guard(in_barrier_emit_);
        if (need_clean) {
            const auto ev0 = CP_EVENT_WRITE7_0(
                .event = (is_a750() || is_a840()) ? CACHE_CLEAN : CACHE_FLUSH7,
                .write_src = EV_WRITE_USER_32B,
                .write_dst = EV_DST_RAM,
            );
            const uint32_t w0 = static_cast<uint32_t>(ev0.value);
            NmEmitStatus st = emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
            if (st != NM_EMIT_OK) return st;
            barrier_uche_flushed_ = true;
            dirty_domains_ &= ~NM_DIRTY_UCHE_WRITE;
        }
        if (need_wfi) {
            NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            if (is_a840()) {
                // Mesa tu_cmd_buffer.cc:6408-6413: A8XX requires explicit CP_WAIT_FOR_ME before
                // CP PFP fetches the indirect dispatch/draw buffer after WFI.
                st = emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
                if (st != NM_EMIT_OK) return st;
            }
            barrier_wfi_done_ = true;
        }
        if (need_cche) {
            NmEmitStatus st = emit_pkt7(CP_CCHE_INVALIDATE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            barrier_cche_invalidated_ = true;
        }
        return NM_EMIT_OK;
    }

    static const bool sDisableFastCcuBarrier = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_FAST_CCU_BARRIER");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const bool fast_ccu = fast_sync && !sDisableFastCcuBarrier;
    const uint32_t kCcuStages = NM_STAGE_COLOR_OUTPUT | NM_STAGE_DEPTH_STENCIL;
    const uint32_t kShaderStages = NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT;
    const bool src_has_shader = (src_stages == 0u) || ((src_stages & kShaderStages) != 0u);
    const bool src_has_non_ccu = (src_stages == 0u) || ((src_stages & ~kCcuStages) != 0u);
    const bool dst_has_non_ccu = (dst_stages == 0u) || ((dst_stages & ~kCcuStages) != 0u);

    // Fast Path B (Mesa tu_cmd_buffer.cc:5863-5950): Same-domain CCU -> CCU
    // (e.g. Color->Color, Depth->Depth, or Color+Depth->Color+Depth across consecutive SYSMEM
    // passes sharing RTs/depth buffer). Both passes access the exact same 3 MiB SYSMEM CCU
    // partition coherently — only WFI is needed (ZERO CCU_CLEAN, ZERO CCU_INVALIDATE, ZERO UCHE!).
    if (fast_ccu && src_stages != 0u && dst_stages != 0u &&
        !src_has_non_ccu && !dst_has_non_ccu &&
        (src_stages & dst_stages) != 0u) {
        g_fs_ccu_saved.fetch_add(1u, std::memory_order_relaxed);
        g_fs_wfi_saved.fetch_add(1u, std::memory_order_relaxed);
        if (barrier_wfi_done_) {
            return NM_EMIT_OK;
        }
        struct ScopedBarrierEmit {
            bool &flag;
            explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
            ~ScopedBarrierEmit() { flag = false; }
        } scoped_guard(in_barrier_emit_);
        NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        barrier_wfi_done_ = true;
        return NM_EMIT_OK;
    }

    // Refine clean_ccu using actual dirty cache domains (Mesa tu_cache_state model):
    // Compute-only workloads never touch CCU color/depth/blit caches.
    const bool stages_exclude_ccu =
        (src_stages != 0u && dst_stages != 0u) &&
        ((src_stages & (NM_STAGE_COLOR_OUTPUT | NM_STAGE_DEPTH_STENCIL | NM_STAGE_BLIT)) == 0u) &&
        ((dst_stages & (NM_STAGE_COLOR_OUTPUT | NM_STAGE_DEPTH_STENCIL | NM_STAGE_BLIT)) == 0u);
    const bool has_dirty_ccu_color = !fast_sync || ((dirty_domains_ & NM_DIRTY_CCU_COLOR) != 0u);
    const bool has_dirty_ccu_depth = !fast_sync || ((dirty_domains_ & NM_DIRTY_CCU_DEPTH) != 0u);
    const bool has_dirty_blit = !fast_sync || ((dirty_domains_ & NM_DIRTY_BLIT_CACHE) != 0u);
    const bool eff_clean_ccu =
        clean_ccu && (!fast_sync || (!stages_exclude_ccu && (has_dirty_ccu_color || has_dirty_ccu_depth || has_dirty_blit)));
    if (clean_ccu && !eff_clean_ccu) {
        g_fs_ccu_saved.fetch_add(1u, std::memory_order_relaxed);
    }

    // Coalesce redundant back-to-back barriers when no GPU memory/draw/dispatch/blit work
    // has been emitted since the previous barrier satisfied the requested clean/invalidate phases.
    const bool use_cache_clean = is_a750() || is_a840();
    const bool want_ccu_clean_color =
        eff_clean_ccu && has_dirty_ccu_color && !barrier_ccu_flushed_ &&
        (!fast_ccu ||
         (dst_has_non_ccu &&
          (src_stages == 0u || (src_stages & (NM_STAGE_COLOR_OUTPUT | NM_STAGE_BLIT)) != 0u)));
    const bool want_ccu_clean_depth =
        eff_clean_ccu && has_dirty_ccu_depth && !barrier_ccu_flushed_ &&
        (!fast_ccu ||
         (dst_has_non_ccu &&
          (src_stages == 0u || (src_stages & (NM_STAGE_DEPTH_STENCIL | NM_STAGE_BLIT)) != 0u)));
    const bool want_ccu_clean_blit =
        eff_clean_ccu && has_dirty_blit && !barrier_ccu_flushed_ &&
        (!fast_ccu ||
         (dst_has_non_ccu &&
          (src_stages == 0u || (src_stages & NM_STAGE_BLIT) != 0u)));
    const bool want_ccu_clean = want_ccu_clean_color || want_ccu_clean_depth || want_ccu_clean_blit;
    // PR #93 (5c36b052) A840 optimization (silicon-verified on OPD2513 A840): when no CCU or
    // CP_MEM writes need flushing, destination is strictly SP stages, and no UBWC resource is
    // involved, all consumers read from shared L2 UCHE coherently (only WFI + CP_CCHE_INVALIDATE
    // needed). Default ON on A840; killable via NATIVE_METAL_DISABLE_FAST_SYNC=1 or
    // NATIVE_METAL_A840_SP_ONLY_NO_CCU_BARRIER=0.
    static const bool sA840SpOnlyNoCcuBarrier = []() {
        const char *e = getenv("NATIVE_METAL_A840_SP_ONLY_NO_CCU_BARRIER");
        return !e || e[0] == '\0' || e[0] != '0';
    }();
    const bool has_dirty_cp_mem = (dirty_domains_ & NM_DIRTY_CP_MEM_WRITE) != 0u;
    const bool dst_has_non_sp =
        (dst_stages == 0u) || ((dst_stages & ~kShaderStages) != 0u);
    const bool sp_only_no_ccu_barrier =
        sA840SpOnlyNoCcuBarrier && is_a840() && fast_ccu &&
        !want_ccu_clean && !has_dirty_cp_mem && !dst_has_non_sp &&
        ((resource_hints & 2u) == 0u);
    if (sp_only_no_ccu_barrier) {
        g_fs_cs_buf_only.fetch_add(1u, std::memory_order_relaxed);
        g_fs_wfi_saved.fetch_add(1u, std::memory_order_relaxed);
        g_fs_ccu_saved.fetch_add(1u, std::memory_order_relaxed);
        if (barrier_wfi_done_ && barrier_cche_invalidated_) {
            return NM_EMIT_OK;
        }
        struct ScopedBarrierEmit {
            bool &flag;
            explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
            ~ScopedBarrierEmit() { flag = false; }
        } scoped_guard(in_barrier_emit_);
        if (!barrier_wfi_done_) {
            NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            barrier_wfi_done_ = true;
        }
        if (!barrier_cche_invalidated_) {
            NmEmitStatus st = emit_pkt7(CP_CCHE_INVALIDATE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            barrier_cche_invalidated_ = true;
        }
        return NM_EMIT_OK;
    }
    // Mesa tu_cmd_buffer.cc:10298 ubwc_coherency_quirk: CACHE_CLEAN ONLY when a shader stage
    // (or generic src_stages==0) actually wrote UCHE/storage images — NEVER on pure COLOR/DEPTH -> FRAGMENT
    // or when UCHE is already clean since the last shader/blit write!
    const bool want_uche_clean =
        flush_writes && !barrier_uche_flushed_ &&
        (!fast_sync ||
         (fast_ccu
              ? (src_has_shader &&
                 ((dirty_domains_ & (NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE)) != 0u))
              : (((dirty_domains_ & (NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE)) != 0u) ||
                 ((resource_hints & 1u) != 0u))));
    const bool did_clean = want_ccu_clean || want_uche_clean;
    // Mesa tu_cmd_buffer.cc:5925: CCU_INVALIDATE ONLY when destination writes/reads via CCU
    // after a non-CCU producer (e.g. COMPUTE/BLIT -> COLOR/DEPTH), NEVER when FRAGMENT samples RTs!
    const bool dst_wants_ccu_color =
        (dst_stages == 0u) || ((dst_stages & (NM_STAGE_COLOR_OUTPUT | NM_STAGE_BLIT)) != 0u);
    const bool dst_wants_ccu_depth =
        (dst_stages == 0u) || ((dst_stages & (NM_STAGE_DEPTH_STENCIL | NM_STAGE_BLIT)) != 0u);
    const bool want_ccu_inv_color =
        invalidate_reads &&
        (fast_ccu
             ? (dst_wants_ccu_color && src_has_non_ccu && (did_clean || !barrier_ccu_invalidated_))
             : (eff_clean_ccu && has_dirty_ccu_color && (did_clean || !barrier_ccu_invalidated_)));
    const bool want_ccu_inv_depth =
        invalidate_reads &&
        (fast_ccu
             ? (dst_wants_ccu_depth &&
                (src_has_non_ccu || (dst_stages & NM_STAGE_BLIT) != 0u) &&
                (did_clean || !barrier_ccu_invalidated_))
             : (eff_clean_ccu && has_dirty_ccu_depth && (did_clean || !barrier_ccu_invalidated_)));
    const bool want_ccu_inv = want_ccu_inv_color || want_ccu_inv_depth;
    // Mesa tu_cmd_buffer.cc:5920 & 10298 (`ubwc_coherency_quirk`):
    // UCHE `CACHE_CLEAN` alone suffices when flushing pure-compute non-UBWC writes out to CCU/CP
    // OR on explicit clean-only (`invalidate_reads == false`, e.g. end-of-IB / PRESENT_SCANOUT);
    // pair `CACHE_CLEAN` with `CACHE_INVALIDATE7` only when a reader follows (`invalidate_reads`)
    // and UBWC/unknown images or generic barriers (`src_stages == 0` or `resource_hints & (2|8)`) may be involved.
    const bool ubwc_quirk_needs_inv =
        invalidate_reads && use_cache_clean && want_uche_clean &&
        (src_stages == 0u || ((resource_hints & (2u | 8u)) != 0u));
    const bool want_uche_inv =
        ((invalidate_reads && (!fast_ccu || dst_has_non_ccu)) || ubwc_quirk_needs_inv) &&
        (did_clean || !barrier_uche_invalidated_);
    if (!did_clean && !want_ccu_inv && !want_uche_inv && barrier_wfi_done_) {
        g_fs_wfi_saved.fetch_add(1u, std::memory_order_relaxed);
        return NM_EMIT_OK;
    }

    struct ScopedBarrierEmit {
        bool &flag;
        explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = false; }
    } scoped_guard(in_barrier_emit_);

    // Mesa tu6_emit_flushes (tu_cmd_buffer.cc:374-416):
    // Issue all dirty-cache cleans/flushes first so they drain in parallel.
    const auto emit_ev = [&](enum vgt_event_type ev) -> NmEmitStatus {
        const auto ev0 = CP_EVENT_WRITE7_0(
            .event = ev,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ev0.value);
        return emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    };

    bool emitted_resolve_clean = false;
    if (want_ccu_clean) {
        if (want_ccu_clean_color) {
            NmEmitStatus st = emit_ev(CCU_CLEAN_COLOR);
            if (st != NM_EMIT_OK) return st;
        }
        if (want_ccu_clean_depth) {
            NmEmitStatus st = emit_ev(CCU_CLEAN_DEPTH);
            if (st != NM_EMIT_OK) return st;
        }
        if (want_ccu_clean_blit) {
            NmEmitStatus st = emit_ev(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            emitted_resolve_clean = true;
        }
    }
    if (want_uche_clean) {
        if (!emitted_resolve_clean && has_dirty_blit && (!fast_ccu || src_stages == 0u)) {
            NmEmitStatus st = emit_ev(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            emitted_resolve_clean = true;
        }
        if (use_cache_clean) {
            if (log_fast_sync_enabled()) {
                g_fs_d_uche_clean.fetch_add(1u, std::memory_order_relaxed);
                if (src_stages == 0u || dst_stages == 0u) {
                    g_fs_d_uche_clean_zero.fetch_add(1u, std::memory_order_relaxed);
                    g_fs_d_uche_zero_by_tag[diag_tag].fetch_add(1u, std::memory_order_relaxed);
                } else if (src_stages == NM_STAGE_COMPUTE &&
                           ((dst_stages & ~(NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT)) == 0u) &&
                           (resource_hints & 2u) == 0u && (resource_hints & 1u) != 0u) {
                    g_fs_d_uche_clean_cs_tex.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            // Adreno 750 / 840 (a7xx_gen3 ubwc_coherency_quirk, Mesa tu_cmd_buffer.cc:10298 &
            // real A840 golden log): CACHE_FLUSH7 is unreliable; emit CACHE_CLEAN before WFI +
            // CACHE_INVALIDATE7.
            NmEmitStatus st = emit_ev(CACHE_CLEAN);
            if (st != NM_EMIT_OK) return st;
        } else {
            NmEmitStatus st = emit_ev(CACHE_FLUSH7);
            if (st != NM_EMIT_OK) return st;
        }
    }

    const bool need_inv = want_ccu_inv || want_uche_inv;
    if (fast_sync) {
        // Mesa Turnip tu6_emit_flushes (tu_cmd_buffer.cc:374-416):
        // On Adreno 7xx, CP_EVENT_WRITE7 cache events execute in strict pipeline FIFO order,
        // so cleans + invalidates coalesce behind a SINGLE CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE!
        if (need_inv) {
            if (want_ccu_inv_color) {
                NmEmitStatus st = emit_ev(CCU_INVALIDATE_COLOR);
                if (st != NM_EMIT_OK) return st;
            }
            if (want_ccu_inv_depth) {
                NmEmitStatus st = emit_ev(CCU_INVALIDATE_DEPTH);
                if (st != NM_EMIT_OK) return st;
            }
            if (want_uche_inv) {
                NmEmitStatus st = emit_ev(CACHE_INVALIDATE7);
                if (st != NM_EMIT_OK) return st;
            }
            if (did_clean) {
                g_fs_wfi_saved.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        if (is_a840()) {
            // Mesa tu_cmd_buffer.cc:6408-6413 & A840 golden log: A8XX removed implicit WFM
            // before CP indirect reads; follow final WFI with explicit CP_WAIT_FOR_ME.
            st = emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        if (want_ccu_clean_color) dirty_domains_ &= ~NM_DIRTY_CCU_COLOR;
        if (want_ccu_clean_depth) dirty_domains_ &= ~NM_DIRTY_CCU_DEPTH;
        if (want_ccu_clean_blit || emitted_resolve_clean) dirty_domains_ &= ~NM_DIRTY_BLIT_CACHE;
        if (want_ccu_clean &&
            (dirty_domains_ & (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH | NM_DIRTY_BLIT_CACHE)) == 0u) {
            barrier_ccu_flushed_ = true;
        }
        if (want_uche_clean) {
            barrier_uche_flushed_ = true;
            dirty_domains_ &= ~(NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE | NM_DIRTY_CP_MEM_WRITE);
        }
        if (want_uche_inv) {
            dirty_domains_ &= ~NM_DIRTY_CP_MEM_WRITE;
        }
        barrier_ccu_invalidated_ =
            (want_ccu_inv_color && want_ccu_inv_depth) ? true : (did_clean ? false : barrier_ccu_invalidated_);
        barrier_uche_invalidated_ = want_uche_inv ? true : (did_clean ? false : barrier_uche_invalidated_);
        barrier_cche_invalidated_ = want_uche_inv ? true : (did_clean ? false : barrier_cche_invalidated_);
        barrier_wfi_done_ = true;
        return NM_EMIT_OK;
    }

    // Legacy fallback path (NATIVE_METAL_DISABLE_FAST_SYNC=1): double-WFI clean-then-invalidate.
    if (did_clean) {
        NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        if (want_ccu_clean) barrier_ccu_flushed_ = true;
        if (want_uche_clean) barrier_uche_flushed_ = true;
        // Fresh clean superseded any older invalidations prior to this clean.
        barrier_ccu_invalidated_ = false;
        barrier_uche_invalidated_ = false;
        barrier_cche_invalidated_ = false;
        barrier_wfi_done_ = true;
    }

    // Phase 3: Invalidate CCU & UCHE strictly AFTER CP_WAIT_MEM_WRITES + WFI.
    if (need_inv) {
        if (want_ccu_inv) {
            NmEmitStatus st = emit_ev(CCU_INVALIDATE_COLOR);
            if (st != NM_EMIT_OK) return st;
            st = emit_ev(CCU_INVALIDATE_DEPTH);
            if (st != NM_EMIT_OK) return st;
        }
        if (want_uche_inv) {
            NmEmitStatus st = emit_ev(CACHE_INVALIDATE7);
            if (st != NM_EMIT_OK) return st;
        }
        if (!did_clean) {
            NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        if (is_a840()) {
            // Mesa tu_cmd_buffer.cc:6408-6413 & A840 golden log: A8XX removed implicit WFM
            // before CP indirect reads; follow final WFI with explicit CP_WAIT_FOR_ME.
            st = emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        if (want_ccu_inv) barrier_ccu_invalidated_ = true;
        if (want_uche_inv) {
            barrier_uche_invalidated_ = true;
            barrier_cche_invalidated_ = true;
        }
        barrier_wfi_done_ = true;
        return NM_EMIT_OK;
    }

    if (!did_clean) {
        NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        if (is_a840()) {
            st = emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        barrier_wfi_done_ = true;
        return NM_EMIT_OK;
    }
    if (is_a840()) {
        NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_fb_fetch_barrier() {
    // SYSMEM RB-color -> TPL1 framebuffer-fetch barrier (Mesa tu_cmd_buffer.cc:374-398, 10283-10310):
    // 1. Clean color CCU + A7XX/A8XX blit/resolve cache (+ A750/A840 CACHE_CLEAN for ubwc_coherency_quirk).
    // 2. Drain via CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE before any invalidation.
    // 3. Invalidate color CCU + CACHE_INVALIDATE7 + CP_WAIT_FOR_IDLE (+ A840 CP_WAIT_FOR_ME).
    const auto emit_ev = [&](enum vgt_event_type ev) -> NmEmitStatus {
        const auto ev0 = CP_EVENT_WRITE7_0(
            .event = ev,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ev0.value);
        return emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    };

    NmEmitStatus st = emit_ev(CCU_CLEAN_COLOR);
    if (st != NM_EMIT_OK) return st;
    st = emit_ev(CCU_RESOLVE_CLEAN);
    if (st != NM_EMIT_OK) return st;
    if (is_a750() || is_a840()) {
        st = emit_ev(CACHE_CLEAN);
        if (st != NM_EMIT_OK) return st;
    }

    st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;

    st = emit_ev(CCU_INVALIDATE_COLOR);
    if (st != NM_EMIT_OK) return st;
    st = emit_ev(CACHE_INVALIDATE7);
    if (st != NM_EMIT_OK) return st;

    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    if (is_a840()) {
        st = emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_gmem_fb_fetch_barrier() {
    // PR #93 (5c36b052) opt-in A840 A/B optimization: Mesa adreno_pm4.xml defines
    // SUBPASS_FENCE = 0x35 for A7XX-. Default OFF until silicon-verified on OPD2513 A840;
    // enable with NATIVE_METAL_A840_SUBPASS_FENCE=1 (killable via NM_A840_NO_SUBPASS_FENCE=1
    // or NATIVE_METAL_DISABLE_FAST_SYNC=1).
    static const bool sA840SubpassFence = []() {
        const char *en = getenv("NATIVE_METAL_A840_SUBPASS_FENCE");
        const char *dis = getenv("NM_A840_NO_SUBPASS_FENCE");
        if (dis && dis[0] != '\0' && dis[0] != '0') return false;
        return en && en[0] != '\0' && en[0] != '0';
    }();
    const bool has_dirty_uche =
        (dirty_domains_ & (NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE)) != 0u;
    if (sA840SubpassFence && is_a840() && !fast_sync_disabled() && !has_dirty_uche) {
        static constexpr uint32_t kSubpassFenceEvent = 0x35u;
        const auto ev0 = CP_EVENT_WRITE7_0(
            .event = static_cast<enum vgt_event_type>(kSubpassFenceEvent),
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ev0.value);
        return emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    }
    // OPT-NM1: On-chip GMEM RB -> TPL1/UCHE framebuffer-fetch coherency barrier
    // (Mesa tu_cmd_buffer.cc:5908-5960, 6182-6215): RB writes GMEM directly through CCU in GMEM
    // mode, so TPL1 reading TILE6_2 @ GMEM_BASE needs only WFI + UCHE invalidate + WFI (zero DDR flush!).
    NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    const auto ev0 = CP_EVENT_WRITE7_0(
        .event = CACHE_INVALIDATE7,
        .write_src = EV_WRITE_USER_32B,
        .write_dst = EV_DST_RAM,
    );
    const uint32_t w0 = static_cast<uint32_t>(ev0.value);
    st = emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    if (st != NM_EMIT_OK) return st;
    return emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
}

NmEmitStatus IbWriter::ensure_a740_3d_static_init(bool skip_a840_prologue_inv) {
    if (hw_3d_init_emitted_ || !limits_.emit_ib1_preamble) {
        return NM_EMIT_OK;
    }
    if (!segment_open_ || batch_.segments.empty()) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    auto emit_ev7 = [&](enum vgt_event_type ev) -> NmEmitStatus {
        const auto w0 = CP_EVENT_WRITE7_0(
            .event = ev,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t word = static_cast<uint32_t>(w0.value);
        return emit_pkt7(CP_EVENT_WRITE7, &word, 1);
    };

    // Wave 14B: On Adreno 840 fresh IB1 entry (`!is_continuation`), kernel `NativeAdrenoRing::emitPrologue()`
    // has ALREADY executed `CACHE_FLUSH7 + CACHE_INVALIDATE7 + CP_WAIT_FOR_IDLE` and the prior
    // `emitFramedFence()` has ALREADY executed `CCU_INVALIDATE_DEPTH + CCU_INVALIDATE_COLOR`.
    // Skip the redundant second CCU/UCHE invalidate + WFI per submit (~45 submits/frame) while
    // keeping `LRZ_CACHE_INVALIDATE` + `SP_UPDATE_CNTL` and seeding barrier state clean.
    static const bool sDisableA840PrologueDedup = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_A840_PROLOGUE_DEDUP");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    NmEmitStatus st = NM_EMIT_OK;
    if (is_a840() && skip_a840_prologue_inv && !sDisableA840PrologueDedup) {
        st = emit_ev7(LRZ_CACHE_INVALIDATE);
        if (st != NM_EMIT_OK) return st;
        dirty_domains_ = 0u;
        barrier_wfi_done_ = true;
        barrier_uche_flushed_ = true;
        barrier_ccu_flushed_ = true;
        barrier_uche_invalidated_ = true;
        barrier_ccu_invalidated_ = true;
        barrier_cche_invalidated_ = true;
    } else {
        // 1. Invalidate CCU/LRZ/UCHE + reset SP stage/bindless caches + WFI
        //    (Mesa fd6_emit.cc:1116-1140, tu_cmd_buffer.cc:2468-2489, golden sub9.txt:9-31).
        st = emit_ev7(CCU_INVALIDATE_COLOR);
        if (st != NM_EMIT_OK) return st;
        st = emit_ev7(CCU_INVALIDATE_DEPTH);
        if (st != NM_EMIT_OK) return st;
        st = emit_ev7(LRZ_CACHE_INVALIDATE);
        if (st != NM_EMIT_OK) return st;
        st = emit_ev7(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        dirty_domains_ = 0u;
    }

    if (is_a840()) {
        // Mesa tu_cmd_buffer.cc:2475 (CHIP == A8XX): SP_UPDATE_CNTL has only per-stage state bits,
        // and A840 UMD emits zero non-context registers afterward, so one WFI before SP_UPDATE_CNTL
        // suffices without a second pipeline drain on every IB1.
        st = emit_reg32_raw(SP_UPDATE_CNTL(
            A8XX,
            .vs_state = true,
            .hs_state = true,
            .ds_state = true,
            .gs_state = true,
            .fs_state = true,
            .cs_state = true,
        ));
        if (st != NM_EMIT_OK) return st;
    } else {
        st = emit_reg32(SP_UPDATE_CNTL(
            A7XX,
            .vs_state = true,
            .hs_state = true,
            .ds_state = true,
            .gs_state = true,
            .fs_state = true,
            .cs_state = true,
            .cs_uav = true,
            .gfx_uav = true,
            .cs_shared_const = true,
            .gfx_shared_const = true,
            .cs_bindless = 0xFFu,
            .gfx_bindless = 0xFFu,
        ));
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }

    // 2. Adreno 740 (0x43050a01) / Adreno 750 (0x43051401) static non-context & magic registers
    //    via PKT4 IMMEDIATELY after WFI (Mesa freedreno_devices.py FD740 / FD750 raw_magic_regs).
    //    On Adreno 840 (gen8+), non-context regs are programmed by KMD and blocked by CP_PROTECT
    //    from UMD IBs (Mesa tu_cmd_buffer.cc:2229,2283,2307).
    const bool a750 = is_a750();
    const bool a840 = is_a840();
    if (!a840) {
        const struct fd_reg_pair static_nonctx_pkt4[] = {
            RB_CCU_CNTL(
                A7XX,
                .concurrent_resolve_mode = CONCURRENT_RESOLVE_MODE_2,
                .concurrent_unresolve_mode = CONCURRENT_UNRESOLVE_MODE_FULL,
            ),
            UCHE_CACHE_WAYS(A7XX, .dword = a750 ? 0x00000000u : 0x00040004u),
            A6XX_TPL1_DBG_ECO_CNTL(.linear_mipmap_fallback_in_blocks = true, .dword = 0x11100000u),
            A6XX_TPL1_DBG_ECO_CNTL1(.dword = a750 ? 0x000c0700u : 0x00000724u),
            A6XX_SP_CHICKEN_BITS(.eolm_enable = true, .dword = a750 ? 0x10000400u : 0x10001400u),
            SP_CHICKEN_BITS_1(A7XX, .dword = a750 ? 0x00400000u : 0x00400400u),
            SP_CHICKEN_BITS_2(A7XX, .dword = a750 ? 0x00431800u : 0x00430800u),
            SP_CHICKEN_BITS_3(A7XX, .dword = a750 ? 0x00800000u : 0u),
            SP_HLSQ_DBG_ECO_CNTL(A7XX, .dword = 0u),
            A6XX_SP_DBG_ECO_CNTL(.dword = 0x10000000u),
            PC_MODE_CNTL(A7XX, .dword = a750 ? 0x00003f1fu : 0x00001f1fu),
            PC_DBG_ECO_CNTL(A7XX, .dword = 0x00100000u),
            PC_UNKNOWN_9E24(A7XX, .dword = a750 ? 0x01585600u : 0x21585600u),
            VFD_DBG_ECO_CNTL(A7XX, .dword = 0x00008000u),
            SP_ISDB_CNTL(A7XX, .dword = 0u),
            SP_UNKNOWN_AE6A(A7XX, .dword = 0u),
            SP_HLSQ_TIMEOUT_THRESHOLD_DP(A7XX, .dword = 0x00000080u),
            SP_HLSQ_DBG_ECO_CNTL_1(A7XX, .dword = 0u),
            A6XX_SP_NC_MODE_CNTL_2(.dword = 0u),
            A6XX_SP_PERFCTR_SHADER_MASK(.dword = 0x3fu),
            GRAS_DBG_ECO_CNTL(A7XX, .dword = 0x00004800u),
            A6XX_RB_DBG_ECO_CNTL(.dword = a750 ? 0x00000001u : 0u),
            A6XX_RB_RBP_CNTL(.dword = 0u),
            RB_CCU_DBG_ECO_CNTL(A7XX, .dword = a750 ? 0x02082000u : 0x02080000u),
            RB_UNKNOWN_8E09(A7XX, .dword = 0x7u),
            RB_UNKNOWN_8E79(A7XX, .dword = 0u),
            VPC_DBG_ECO_CNTL(A7XX, .dword = 0x02000000u),
            VPC_LB_MODE_CNTL(A7XX, .dword = 0u),
            PC_CONTEXT_SWITCH_GFX_PREEMPTION_MODE(A7XX, .dword = 0u),
        };
        for (const auto &r : static_nonctx_pkt4) {
            st = emit_reg32(r);
            if (st != NM_EMIT_OK) return st;
        }
        const uint32_t uche_0e10_to_0e12[3] = {
            0u,
            a750 ? 0x00000080u : 0u,
            a750 ? 0x40000000u : 0u,
        };
        st = emit_pkt4(REG_A7XX_UCHE_UNKNOWN_0E10, uche_0e10_to_0e12, 3);
        if (st != NM_EMIT_OK) return st;
        if (a750) {
            st = emit_reg32(VPC_FLATSHADE_MODE_CNTL(A7XX, .dword = 1u));
            if (st != NM_EMIT_OK) return st;
            st = emit_reg32(SP_PS_OUTPUT_CONST_CNTL(A7XX, .dword = 0u));
            if (st != NM_EMIT_OK) return st;
            st = emit_reg32(SP_PS_OUTPUT_CONST_MASK(A7XX, .dword = 0u));
            if (st != NM_EMIT_OK) return st;
        }
        const uint32_t sp_0ce2_zero6[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        st = emit_pkt4(REG_A7XX_SP_UNKNOWN_0CE2, sp_0ce2_zero6, 6);
        if (st != NM_EMIT_OK) return st;
    } else {
        // Adreno 840 (gen8_2_1) context magic registers (Mesa freedreno_devices.py
        // a8xx_base_raw_magic_regs & tu_cmd_buffer.cc:2369-2405). Emitted via _raw
        // because they are already in native A8XX register space.
        const struct fd_reg_pair a840_magic[] = {
            SP_ALPHA_TEST_CNTL(A8XX, .dword = 0u),
            PC_HS_BUFFER_SIZE(A8XX, .dword = 0x20000u),
            PC_TF_BUFFER_SIZE(A8XX, .dword = 0x2000u),
            PC_MODE_CNTL(A8XX, .dword = 0x00003f00u),
            PC_UNKNOWN_980B(A8XX, .dword = 0x00800280u),
            RB_RESOLVE_CNTL_5(A8XX, .dword = 0x00000001u),
            SP_UNKNOWN_AB23(A8XX, .dword = 0u),
            GRAS_LRZ_BUFFER_SLICE_PITCH(A8XX, .dword = 0u),
            A6XX_RB_UNKNOWN_8819(.dword = 0u),
            A6XX_RB_UNKNOWN_881A(.dword = 0u),
            A6XX_RB_UNKNOWN_881B(.dword = 0u),
            A6XX_RB_UNKNOWN_881C(.dword = 0u),
            A6XX_RB_UNKNOWN_881D(.dword = 0u),
            A6XX_RB_UNKNOWN_881E(.dword = 0u),
        };
        for (const auto &r : a840_magic) {
            st = emit_reg32_raw(r);
            if (st != NM_EMIT_OK) return st;
        }
        for (uint32_t i = 0; i < 6u; ++i) {
            st = emit_reg32_raw(GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, static_cast<int>(i), .dword = 0u));
            if (st != NM_EMIT_OK) return st;
        }
    }

    const struct fd_reg_pair static_ctx_early[] = {
        GRAS_SC_SCREEN_SCISSOR_CNTL(A7XX, .dword = 0u),
        GRAS_ROTATION_CNTL(A7XX, .dword = 0u),
        GRAS_BIN_FOVEAT(A7XX, .dword = 0u),
        RB_BIN_FOVEAT(A7XX, .dword = 0u),
        RB_A2D_DEST_BUFFER_ARRAY_PITCH(A7XX, .dword = 0u),
    };
    for (const auto &r : static_ctx_early) {
        st = emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }

    if (!a840) {
        // Mesa tu_cmd_buffer.cc:2387: TPL1_BICUBIC_WEIGHTS_TABLE (0xb608/0xb606) is A7XX-only
        // and falls inside CP_PROTECT (0xb600..0xd5ff) on Adreno 840.
        const uint32_t bicubic_weights[5] = {
            static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(A7XX, 0, .dword = 0x00000000u).value),
            static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(A7XX, 1, .dword = 0x3fe05ff4u).value),
            static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(A7XX, 2, .dword = 0x3fa0ebeeu).value),
            static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(A7XX, 3, .dword = 0x3f5193edu).value),
            static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(A7XX, 4, .dword = 0x3f0243f0u).value),
        };
        st = emit_pkt4(TPL1_BICUBIC_WEIGHTS_TABLE_REG(A7XX, 0, .dword = 0u).reg, bicubic_weights, 5);
        if (st != NM_EMIT_OK) return st;
        // SP_UNKNOWN_AB22 (0xab22) is A7XX-only; A8XX uses SP_UNKNOWN_AB23 (0xab23) above.
        st = emit_reg32(SP_UNKNOWN_AB22(A7XX, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
    }

    // 4. Adreno 740 static registers via PKT4 (matching Mesa tu6_init_static_regs & golden
    //    Turnip captures; avoids emitting PKT4-only mode/cntl regs inside CP_CONTEXT_REG_BUNCH).
    const struct fd_reg_pair static_ctx[] = {
        SP_HLSQ_MODE_CNTL(A7XX, .dword = 0u),
        SP_UNKNOWN_AB01(A7XX, .dword = 0u),
        SP_UNKNOWN_B310(A7XX, .dword = 0u),
        SP_GFX_USIZE(A7XX, .dword = 0u),
        A6XX_SP_UNKNOWN_A9A8(.dword = 0u),
        A6XX_SP_MODE_CNTL(.constant_demotion_enable = true, .isammode = ISAMMODE_GL),
        A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true),
        A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS),
        a840
            ? TPL1_MODE_CNTL(
                  A8XX,
                  .isammode = ISAMMODE_GL,
                  .texcoordroundmode = COORD_TRUNCATE,
                  .arraycoordroundmode = COORD_TRUNCATE,
                  .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
                  .destdatatypeoverride = true,
                  .clamp_disable = true,
              )
            : TPL1_MODE_CNTL(
                  A7XX,
                  .isammode = ISAMMODE_GL,
                  .texcoordroundmode = COORD_TRUNCATE,
                  .arraycoordroundmode = COORD_TRUNCATE,
                  .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
                  .destdatatypeoverride = true,
              ),
        A6XX_TPL1_PS_ROTATION_CNTL(.dword = a840 ? 4u : 0u),
        A6XX_TPL1_PS_SWIZZLE_CNTL(.dword = 0u),
        A6XX_RB_MODE_CNTL(.dword = 0x00000010u),
        GRAS_MODE_CNTL(A7XX, .dword = 0x2u),
        A6XX_RB_UNKNOWN_8818(.dword = 0u),
        A6XX_RB_ALPHA_TEST_CNTL(.dword = 0u),
        RB_LRZ_CNTL2(A7XX, .dword = 0u),
        GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(A7XX, 0, .dword = 0x09510840u),
        GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(A7XX, 1, .dword = 0x00000a62u),
        GRAS_QUALITY_BUFFER_INFO(A7XX, .dword = 0u),
        GRAS_QUALITY_BUFFER_DIMENSION(A7XX, .dword = 0u),
        GRAS_QUALITY_BUFFER_PITCH(A7XX, .dword = 0u),
        GRAS_VRS_CONFIG(A7XX, .dword = 0u),
        A6XX_RB_VRS_CONFIG(.dword = 0u),
        SP_VRS_CONFIG(A7XX, .dword = 0u),
        GRAS_SU_CONSERVATIVE_RAS_CNTL(A7XX, .dword = 0u),
        GRAS_SU_VS_SIV_CNTL(A7XX, .dword = 0u),
        GRAS_CL_VS_CLIP_CULL_DISTANCE(A7XX, .dword = 0u),
        GRAS_SU_RENDER_CNTL(A7XX, .dword = 0u),
        SP_RENDER_CNTL(A7XX, .dword = 0u),
        VPC_REPLACE_MODE_CNTL(A7XX, .dword = 0u),
        VPC_ROTATION_CNTL(A7XX, .dword = 0u),
        VPC_SO_OVERRIDE(A7XX, .disable = true),
        VPC_SO_CNTL(A7XX, .dword = 0u),
        VPC_SO_MAPPING_WPTR(A7XX, .dword = 0u),
        VPC_RAST_STREAM_CNTL(A7XX, .dword = 0u),
        VPC_PC_CNTL(A7XX, .dword = 0u),
        VPC_STEREO_RENDERING_VIEWMASK(A7XX, .dword = 0u),
        VPC_UNKNOWN_CNTL(A7XX, .dword = 0u),
        PC_CNTL(A7XX, .dword = 0u),
        PC_DS_PARAM(A7XX, .dword = 0u),
        PC_PS_CNTL(A7XX, .dword = 0u),
        PC_DGEN_SO_CNTL(A7XX, .dword = 0u),
        PC_DGEN_SU_CONSERVATIVE_RAS_CNTL(A7XX, .dword = 0u),
        SP_HS_CONST_CONFIG(A7XX, .dword = 0u),
        SP_DS_CONST_CONFIG(A7XX, .dword = 0u),
        SP_GS_CONST_CONFIG(A7XX, .dword = 0u),
        SP_VS_VGS_CNTL(A7XX, .dword = 0u),
        SP_PS_VGS_CNTL(A7XX, .dword = 0u),
        SP_PS_OUTPUT_CONST_CNTL(A7XX, .dword = 0u),
        SP_PS_OUTPUT_CONST_MASK(A7XX, .dword = 0u),
        A6XX_RB_PS_OUTPUT_CNTL(.dword = 0u),
        A6XX_SP_PS_CNTL_0(.dword = 0u),
        SP_VS_CONST_CONFIG(A7XX, .constlen = 8u, .enabled = true),
        A6XX_RB_DEPTH_BOUND_MIN(.dword = 0u),
        A6XX_RB_DEPTH_BOUND_MAX(.dword = 0u),
        GRAS_SU_POLY_OFFSET_SCALE(A7XX, .dword = 0u),
        GRAS_SU_POLY_OFFSET_OFFSET(A7XX, .dword = 0u),
        GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(A7XX, .dword = 0u),
    };
    for (const auto &r : static_ctx) {
        st = emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }
    if (!a840) {
        // On A8XX, 0x9317 is VPC_POS_BUF_GMEM_BASE (initialized below via emit_a750_vpc_attr_buf).
        st = emit_reg32(VPC_RAST_STREAM_CNTL_V2(A7XX, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
        st = emit_reg32(PC_HS_BUFFER_SIZE(A7XX, .dword = 0x20000u));
        if (st != NM_EMIT_OK) return st;
        st = emit_reg32(PC_TF_BUFFER_SIZE(A7XX, .dword = 0x2000u));
        if (st != NM_EMIT_OK) return st;
    }
    const auto qbuf_base = __GRAS_QUALITY_BUFFER_BASE<A7XX>({.qword = 0u});
    const uint32_t qbuf_zero[2] = {0u, 0u};
    st = emit_pkt4(qbuf_base.reg, qbuf_zero, 2);
    if (st != NM_EMIT_OK) return st;
    // Zero VFD_VERTEX_BUFFER[0..31].SIZE to prevent fetching inherited stale VFD bases (fd6_emit.cc:1017).
    for (uint32_t i = 0; i < 32u; ++i) {
        st = emit_reg32(A6XX_VFD_VERTEX_BUFFER_SIZE(i, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
    }

    // 4. Disable stale CP draw state groups + reset IB2 skip + visibility override
    //    (Mesa tu_cmd_buffer.cc:2152-2157, 3317-3326, golden sub9.txt:253-256).
    const uint32_t dis_ds[3] = {
        static_cast<uint32_t>(CP_SET_DRAW_STATE__0(0, .count = 0, .disable_all_groups = true, .group_id = 0).value),
        0u,
        0u,
    };
    st = emit_pkt7(CP_SET_DRAW_STATE, dis_ds, 3);
    if (st != NM_EMIT_OK) return st;

    const uint32_t skip_ib2_off = 0u;
    st = emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &skip_ib2_off, 1);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_SKIP_IB2_ENABLE_LOCAL, &skip_ib2_off, 1);
    if (st != NM_EMIT_OK) return st;

    const uint32_t vis_override_on = 1u;
    st = emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_override_on, 1);
    if (st != NM_EMIT_OK) return st;

    // On Adreno 750 (a7xx_gen3) and Adreno 840 (gen8_2_1), initialize Sysmem CCU + VPC
    // attribute/position buffer registers on CP_SET_THREAD_BOTH before switching to BR-only
    // (Mesa tu_cmd_buffer.cc:711-788, 2501-2502).
    if (a750 || a840) {
        st = emit_ccu_cache_cntl(false);
        if (st != NM_EMIT_OK) return st;
        st = emit_a750_vpc_attr_buf(false, true);
        if (st != NM_EMIT_OK) return st;
    }

    // After shared BOTH-thread static init completes, switch to BR-only with concurrent binning
    // disabled (Mesa tu_cmd_buffer.cc:2536, golden 01_desktop_idle__pid169__sub1.txt:261-262).
    const uint32_t br_only =
        CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
        CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
    st = emit_pkt7(CP_THREAD_CONTROL, &br_only, 1);
    if (st != NM_EMIT_OK) return st;

    hw_3d_init_emitted_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a750_vpc_attr_buf(bool gmem, bool already_both_threads) {
    if (!is_a750() && !is_a840()) {
        return NM_EMIT_OK;
    }
    NmEmitStatus st = NM_EMIT_OK;
    if (!already_both_threads) {
        const uint32_t both_threads = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH);
        st = emit_pkt7(CP_THREAD_CONTROL, &both_threads, 1);
        if (st != NM_EMIT_OK) return st;
    }
    if (is_a840()) {
        const uint32_t attr_sz  = gmem ? kA840GmemVpcAttrSize    : kA840SysmemVpcAttrSize;
        const uint32_t attr_off = gmem ? kA840GmemVpcAttrOffset  : kA840SysmemVpcAttrOffset;
        const uint32_t pos_sz   = gmem ? kA840GmemVpcPosSize     : kA840SysmemVpcPosSize;
        const uint32_t pos_off  = gmem ? kA840GmemVpcPosOffset   : kA840SysmemVpcPosOffset;
        const uint32_t bv_sz    = gmem ? kA840GmemVpcBvPosSize   : kA840SysmemVpcBvPosSize;
        const uint32_t bv_off   = gmem ? kA840GmemVpcBvPosOffset : kA840SysmemVpcBvPosOffset;
        const auto r_attr_sz   = VPC_ATTR_BUF_GMEM_SIZE(A8XX, .vpc_attr_buf_gmem_size = attr_sz);
        const auto r_attr_base = VPC_ATTR_BUF_GMEM_BASE(A8XX, .vpc_attr_buf_gmem_base = attr_off);
        const auto r_pc_attr   = PC_ATTR_BUF_GMEM_SIZE(A8XX, .pc_attr_buf_gmem_size = attr_sz);
        const auto r_pos_sz    = VPC_POS_BUF_GMEM_SIZE(A8XX, .vpc_pos_buf_gmem_size = pos_sz);
        const auto r_pos_base  = VPC_POS_BUF_GMEM_BASE(A8XX, .vpc_pos_buf_gmem_base = pos_off);
        const auto r_pc_pos    = PC_POS_BUF_GMEM_SIZE(A8XX, .pc_pos_buf_gmem_size = pos_sz);
        const auto r_bv_base   = VPC_BV_POS_BUF_GMEM_BASE(A8XX, .vpc_bv_pos_buf_gmem_base = bv_off);
        const auto r_bv_sz     = VPC_BV_POS_BUF_GMEM_SIZE(A8XX, .vpc_bv_pos_buf_gmem_size = bv_sz);
        const auto r_pc_bv     = PC_BV_POS_BUF_GMEM_SIZE(A8XX, .pc_bv_pos_buf_gmem_size = bv_sz);
        const std::pair<uint32_t, uint32_t> bunch[9] = {
            {r_attr_sz.reg, static_cast<uint32_t>(r_attr_sz.value)},
            {r_attr_base.reg, static_cast<uint32_t>(r_attr_base.value)},
            {r_pc_attr.reg, static_cast<uint32_t>(r_pc_attr.value)},
            {r_pos_sz.reg, static_cast<uint32_t>(r_pos_sz.value)},
            {r_pos_base.reg, static_cast<uint32_t>(r_pos_base.value)},
            {r_pc_pos.reg, static_cast<uint32_t>(r_pc_pos.value)},
            {r_bv_base.reg, static_cast<uint32_t>(r_bv_base.value)},
            {r_bv_sz.reg, static_cast<uint32_t>(r_bv_sz.value)},
            {r_pc_bv.reg, static_cast<uint32_t>(r_pc_bv.value)},
        };
        st = emit_context_reg_bunch_raw(bunch, 9);
        if (st != NM_EMIT_OK) return st;
    } else {
        const uint32_t sz = gmem ? NM_A750_GMEM_VPC_ATTR_SIZE : NM_A750_SYSMEM_VPC_ATTR_SIZE;
        const uint32_t base = gmem ? NM_A750_GMEM_VPC_ATTR_OFFSET : NM_A750_SYSMEM_VPC_ATTR_OFFSET;
        const auto r_vpc_sz = VPC_ATTR_BUF_GMEM_SIZE(A7XX, .vpc_attr_buf_gmem_size = sz);
        const auto r_vpc_base = VPC_ATTR_BUF_GMEM_BASE(A7XX, .vpc_attr_buf_gmem_base = base);
        const auto r_pc_sz = PC_ATTR_BUF_GMEM_SIZE(A7XX, .pc_attr_buf_gmem_size = sz);
        const std::pair<uint32_t, uint32_t> bunch[3] = {
            {r_vpc_sz.reg, static_cast<uint32_t>(r_vpc_sz.value)},
            {r_vpc_base.reg, static_cast<uint32_t>(r_vpc_base.value)},
            {r_pc_sz.reg, static_cast<uint32_t>(r_pc_sz.value)},
        };
        st = emit_context_reg_bunch_raw(bunch, 3);
        if (st != NM_EMIT_OK) return st;
    }
    if (!already_both_threads) {
        const uint32_t br_only =
            CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
            CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
        st = emit_pkt7(CP_THREAD_CONTROL, &br_only, 1);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_compute_pipeline_state(const PersistentComputeState &state) {
    // Complete A740 compute pipeline state via Mesa A7XX/A6XX generated pack builders,
    // cross-checked against golden silicon capture 07_api_boundary__pid2909__sub11.txt.
    // Enforce exact hardware bitfield limits so Mesa pack helpers never overflow/assert (#179.5).
    if (state.shared_size_blocks > 31u || state.ntex > 255u || state.nsamp > 31u ||
        state.nuav > 127u || state.constlen_vec4s > 512u || state.full_regs > 63u ||
        state.half_regs > 63u || state.branchstack > 127u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (state.pvtmem_size_per_item != 0u || state.pvtmem_total_size != 0u || state.pvtmem_va != 0ULL) {
        if (state.pvtmem_va == 0ULL || state.pvtmem_size_per_item == 0u ||
            state.pvtmem_total_size == 0u ||
            (state.pvtmem_size_per_item & 0x1FFu) != 0u ||
            (state.pvtmem_total_size & 0xFFFu) != 0u ||
            (state.pvtmem_stack_offset & 0x7FFu) != 0u ||
            (state.pvtmem_size_per_item >> 9u) > 0xFFu ||
            (state.pvtmem_total_size >> 12u) > 0x3FFFFu ||
            (state.pvtmem_stack_offset >> 11u) > 0x7FFFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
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
    const auto sp_update = is_a840()
        ? SP_UPDATE_CNTL(A8XX, .cs_state = true)
        : SP_UPDATE_CNTL(A7XX, .cs_state = true, .cs_uav = true);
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
    // Mesa tu_shader.cc:2010,2193: A8XX has supports_double_threadsize = false so compute
    // SP_CS_CNTL_0 / SP_CS_WGE_CNTL / SP_CS_WIE_CNTL_1 always use THREAD128.
    const enum a6xx_threadsize cs_ts = is_a840() ? THREAD128 : ts;
    const auto cs_cntl_0 = A6XX_SP_CS_CNTL_0(
        .threadmode = MULTI,
        .halfregfootprint = state.half_regs,
        .fullregfootprint = state.full_regs,
        .branchstack = state.branchstack,
        .threadsize = cs_ts,
        .computerrmodeen = state.round_robin_mode,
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
        .threadsize = cs_ts,
        .workgrouprastorderzfirsten = state.wg_rast_z_first,
        // A840 dual-wave compute dispatch uses linear workgroup launch (wgtile=0) to avoid 2D tile stalls.
        .wgtilewidth = is_a840() ? 0u : (state.wg_tile_width > 0 ? state.wg_tile_width : 4u),
        .wgtileheight = is_a840() ? 0u : (state.wg_tile_height > 0 ? state.wg_tile_height : 4u),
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
        .threadsize = cs_ts,
        .workitemrastorder = state.workitem_rast_tiled
            ? WORKITEMRASTORDER_TILED
            : WORKITEMRASTORDER_LINEAR,
    );
    // Mesa tu_shader.cc:2225,2238 & golden 07_api_boundary__pid2909__sub5.txt:2997 (A-P0.4):
    // always emit SP_PS_WAVE_CNTL = THREAD64 and SP_CS_HYSTERESIS(0) alongside compute pipeline state.
    const auto cs_hysteresis = is_a840()
        ? SP_CS_HYSTERESIS(A8XX, .dword = 0)
        : SP_CS_HYSTERESIS(A7XX, .dword = 0);
    const auto ps_wave_cs = is_a840()
        ? SP_PS_WAVE_CNTL(A8XX, .varyings = false)
        : SP_PS_WAVE_CNTL(A7XX, .threadsize = THREAD64, .varyings = false);

    const std::pair<uint32_t, uint32_t> bunch[20] = {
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
        {cs_hysteresis.reg, static_cast<uint32_t>(cs_hysteresis.value)},
    };
    NmEmitStatus st = emit_context_reg_bunch(bunch, 20);
    if (st != NM_EMIT_OK) return st;
    return emit_reg32(ps_wave_cs);
}

NmEmitStatus IbWriter::finish(SegmentedBatch &out) {
    if (in_pass()) {
        return NM_EMIT_ERR_UNSPLITTABLE_PASS;
    }
    if (segment_open_) {
        static const bool sDisableSkipFinalCsPostBarrier = []() {
            const char *e = getenv("NATIVE_METAL_DISABLE_SKIP_FINAL_CS_POST_BARRIER");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        static const bool sDisableFastSyncFinish = []() {
            const char *e = getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        // On A840, NativeAdrenoRing::emitFramedFence() already emits CP_EVENT_WRITE7(CACHE_CLEAN | IRQ)
        // immediately after the final IB returns to the ring. When no CCU color/depth or blit caches
        // are dirty (pure compute command buffers), emitting a duplicate UCHE CACHE_CLEAN + WFI + WFM
        // in close_current_segment() is redundant; keep post-barrier whenever CCU/blit is dirty or
        // on mid-batch segment splits.
        const bool dirty_ccu_or_blit =
            (dirty_domains_ & (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH | NM_DIRTY_BLIT_CACHE)) != 0u;
        const bool emit_post =
            sDisableSkipFinalCsPostBarrier || sDisableFastSyncFinish || !is_a840() || dirty_ccu_or_blit;
        NmEmitStatus st = close_current_segment(emit_post);
        if (st != NM_EMIT_OK) return st;
    }
    out = std::move(batch_);
    return NM_EMIT_OK;
}

} // namespace nm::pm4
