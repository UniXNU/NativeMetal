// SPDX-License-Identifier: MIT
#include "pm4_a740/ib_writer.hpp"
#include "native_metal/fence_contract.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#if NM_PM4_GEN8 && defined(__APPLE__)
#include <sys/sysctl.h>  // kern.bootargs (iceland I76S 0046: the boot word nm-fast-sync=0)
#endif

namespace nm::pm4 {

namespace {
bool fast_sync_disabled() {
    static const bool sDisabled = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

// W12 G11 WFI dedup (UniXNU/NativeMetal c546e5d6, BSD-2-Clause-Patent): NATIVE_METAL_DISABLE_WFI_DEDUP=1
// keeps every CP_WAIT_FOR_IDLE, byte-identical to the stream before the optimization.
bool wfi_dedup_disabled() {
    static const bool sDisabled = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_WFI_DEDUP");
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
} // namespace

#if NM_PM4_GEN8
// Barriers the Adreno 840 FastSync path emitted (nm_pm4_a8xx_get_a840_fast_sync_barriers).
std::atomic<uint64_t> g_pm4_a840_fast_sync_barriers{0};

// FastSync on the Adreno 840 is built in (iceland I76S, 0046), as upstream NativeMetal runs it by default since its
// pull request 69 was merged (47bc915, 7 Dec; ib_writer.cpp fast_sync = !fast_sync_disabled() for every chip it
// drives, the A740 and the A750). Upstream drives no gen8 chip; the gen8 method is Turnip's own: tu6_emit_flushes
// (Mesa src/freedreno/vulkan/tu_cmd_buffer.cc, MIT) emits the cleans, then the invalidates, then one
// CP_WAIT_MEM_WRITES / CP_WAIT_FOR_IDLE for every chip generation including A8XX, and Mesa forces no flush-all on
// gen8 (TU_DEBUG_FLUSHALL is a debug option only). 0035 had made it opt-in while upstream main did not run it.
// Off for one process with NATIVE_METAL_DISABLE_FAST_SYNC=1 (upstream's switch), for every process with the boot
// word nm-fast-sync=0 (read once from kern.bootargs, whole word, as nm-sysmem-first=0; it wins). Off, every A840
// barrier is upstream's emit_a740_barrier (clean, wait, invalidate, wait): the build before 0046 exactly.
// NATIVE_METAL_ENABLE_FAST_SYNC (0035's opt-in) is no longer read. The kernel cleans nothing after an IB, so the
// userland cleans stay in both paths.
bool a840_fast_sync_enabled() {
    static const bool enabled = []() {
#if defined(__APPLE__)
        char args[2048];
        size_t len = sizeof(args) - 1;
        if (sysctlbyname("kern.bootargs", args, &len, nullptr, 0) == 0) {
            args[(len < sizeof(args)) ? len : (sizeof(args) - 1)] = '\0';
            static const char kOffWord[] = "nm-fast-sync=0";
            const size_t wordLen = sizeof(kOffWord) - 1;
            for (const char *w = std::strstr(args, kOffWord); w; w = std::strstr(w + 1, kOffWord)) {
                const bool startsWord = (w == args) || (w[-1] == ' ');
                const char after = w[wordLen];
                if (startsWord && (after == '\0' || after == ' ')) return false;
            }
        }
#endif
        const char *off = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
        const bool refused = off && off[0] != '\0' && off[0] != '0';
        return !refused;
    }();
    return enabled;
}

namespace {

// The cache domains a type-7 packet may leave dirty. Draws write colour and depth through the CCUs and buffers
// or images through UCHE; a compute dispatch writes through UCHE; the cache events themselves write nothing.
// Every other packet (blits, resolves, indirect buffers, CP memory writes, events not listed) counts for all
// domains.
uint32_t a840_pkt7_dirty_domains(enum adreno_pm4_type3_packets opcode, const uint32_t *payload, uint32_t count) {
    switch (opcode) {
        case CP_DRAW_INDX_OFFSET:
        case CP_DRAW_INDIRECT:
        case CP_DRAW_INDX_INDIRECT:
        case CP_DRAW_INDIRECT_MULTI:
        case CP_DRAW_AUTO:
            return IbWriter::NM_DIRTY_CCU_COLOR | IbWriter::NM_DIRTY_CCU_DEPTH | IbWriter::NM_DIRTY_UCHE_WRITE;
        case CP_EXEC_CS:
        case CP_EXEC_CS_INDIRECT:
            return IbWriter::NM_DIRTY_UCHE_WRITE;
        case CP_EVENT_WRITE7:
            if (count == 0u) return IbWriter::NM_DIRTY_ALL;
            switch ((payload[0] & CP_EVENT_WRITE7_0_EVENT__MASK) >> CP_EVENT_WRITE7_0_EVENT__SHIFT) {
                case CCU_CLEAN_COLOR:
                case CCU_CLEAN_DEPTH:
                case CCU_INVALIDATE_COLOR:
                case CCU_INVALIDATE_DEPTH:
                case CCU_RESOLVE_CLEAN:
                case CACHE_CLEAN:
                case CACHE_INVALIDATE7:
                    return 0u;
                default:
                    return IbWriter::NM_DIRTY_ALL;
            }
        default:
            return IbWriter::NM_DIRTY_ALL;
    }
}
} // namespace
#endif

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
    last_pkt_was_wfi_ = false;  // W12 G11: any claimed run; emit_pkt7 sets it again for a bare WFI
    return NM_EMIT_OK;
}

bool IbWriter::last_pkt_was_wfi() const {
    // A830 only: the A740 / A840 streams stay byte-identical to the pre-optimization emitter (no local
    // .rd gate for them), and the A840 already has its own FastSync WFI coalescing.
    const uint32_t chip = chip_id();
    const bool a830 = chip == NM_ADRENO830_CHIP_ID || chip == NM_ADRENO830_CHIP_ID_KGSL;
    return a830 && last_pkt_was_wfi_ && !wfi_dedup_disabled();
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
        st = ensure_a740_3d_static_init();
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
                    const auto bl_desc = __SP_CS_BINDLESS_BASE_DESCRIPTOR<NM_PM4_CHIP>(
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
                st = emit_reg32(SP_UPDATE_CNTL(NM_PM4_CHIP, .cs_bindless = 0xFFu));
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
        // Flush all dirty CCU color/depth, A7XX blit/resolve, and A750 UCHE cache lines to DRAM
        // before this segment/command-buffer finishes, because the next segment/CB opens with
        // ensure_a740_3d_static_init() -> CCU_INVALIDATE_COLOR + CACHE_INVALIDATE7 (which would
        // otherwise discard uncleaned dirty 256-byte cache lines from A2D blits / compute!).
        // iceland NMUP7 (0047): gen8 keeps f884d7e's end-of-segment clean without the invalidate
        // (Mesa tu_EndCommandBuffer); upstream bd92010 went back to clean + invalidate for the A7XX.
        NmEmitStatus st = emit_a740_barrier(true, !nm::kPm4Gen8, true);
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
    return emit_pkt7(CP_SET_DRAW_STATE, payload, 3u);
}

NmEmitStatus IbWriter::emit_disable_all_draw_states() {
    const uint32_t dis_ds[3] = {
        static_cast<uint32_t>(CP_SET_DRAW_STATE__0(
            0, .count = 0, .disable_all_groups = true, .group_id = 0).value),
        0u,
        0u,
    };
    return emit_pkt7(CP_SET_DRAW_STATE, dis_ds, 3u);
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

NmEmitStatus IbWriter::emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count) {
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

NmEmitStatus IbWriter::emit_reg32(struct fd_reg_pair reg) {
    if constexpr (nm::kPm4Gen8) {
        // NM_PM4_GEN7_ONLY(...) slot: a register gen8 does not have.
        if (reg.reg == 0u) return NM_EMIT_OK;
    }
    if (reg.reg == 0 || reg.reg > 0xFFFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const NmEmitStatus st = claim_ib1_words(2u);
    if (st != NM_EMIT_OK) return st;
    batch_.words.push_back(pm4_pkt4_hdr(static_cast<uint16_t>(reg.reg), 1u));
    batch_.words.push_back(static_cast<uint32_t>(reg.value & 0xFFFFFFFFu));
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_reg64(struct fd_reg_pair reg_lo, uint64_t value) {
    if (reg_lo.reg == 0 || reg_lo.reg > 0xFFFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint64_t combined = value | reg_lo.value;
    const NmEmitStatus st = claim_ib1_words(3u);
    if (st != NM_EMIT_OK) return st;
    batch_.words.push_back(pm4_pkt4_hdr(static_cast<uint16_t>(reg_lo.reg), 2u));
    batch_.words.push_back(static_cast<uint32_t>(combined & 0xFFFFFFFFu));
    batch_.words.push_back(static_cast<uint32_t>((combined >> 32) & 0xFFFFFFFFu));
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_pkt7(enum adreno_pm4_type3_packets opcode,
                                 const uint32_t *payload, uint32_t count) {
    if (count > 0x3FFFu || (count > 0 && !payload)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (!in_barrier_emit_) {
#if NM_PM4_GEN8
        // Gen8 (patch 0025): f884d7e's packet classes. Every packet but these ends the coalescing of two
        // barriers, and the A840 FastSync domains come from a840_pkt7_dirty_domains, not from the A7XX
        // model of upstream pull request 69 below.
        switch (opcode) {
            case CP_NOP:
            case CP_SET_MODE:
            case CP_THREAD_CONTROL:
            case CP_SET_MARKER:
            case CP_SKIP_IB2_ENABLE_GLOBAL:
            case CP_SKIP_IB2_ENABLE_LOCAL:
            case CP_SET_VISIBILITY_OVERRIDE:
            case CP_SET_DRAW_STATE:
            case CP_CONTEXT_REG_BUNCH:
            case CP_WAIT_FOR_IDLE:
            case CP_WAIT_MEM_WRITES:
            case CP_WAIT_FOR_ME:
                break;
            default:
                reset_barrier_state();
                dirty_domains_ |= a840_pkt7_dirty_domains(opcode, payload, count);
                break;
        }
#else
        switch (opcode) {
            case CP_NOP:
            case CP_SET_MODE:
            case CP_THREAD_CONTROL:
            case CP_SET_MARKER:
            case CP_SKIP_IB2_ENABLE_GLOBAL:
            case CP_SKIP_IB2_ENABLE_LOCAL:
            case CP_SET_VISIBILITY_OVERRIDE:
            case CP_SET_DRAW_STATE:
            case CP_CONTEXT_REG_BUNCH:
            case CP_WAIT_FOR_IDLE:
            case CP_WAIT_MEM_WRITES:
            case CP_WAIT_FOR_ME:
            case CP_CCHE_INVALIDATE:
            case CP_LOAD_STATE6:
            case CP_LOAD_STATE6_GEOM:
            case CP_LOAD_STATE6_FRAG:
            case CP_SET_BIN_DATA5_OFFSET:
            case CP_SET_PSEUDO_REG:
            case CP_WAIT_REG_MEM:
            case CP_REG_TO_MEM:
            case CP_COND_WRITE5:
            case CP_MEM_TO_OC_MEM:  // CP_MEM_TO_SCRATCH_MEM before the 26.3 pin
            case CP_BV_BR_COUNT_OPS:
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
                dirty_domains_ |= NM_DIRTY_UCHE_WRITE | NM_DIRTY_CP_MEM_WRITE;
                break;
            case CP_BLIT:
                reset_barrier_state();
                dirty_domains_ |= NM_DIRTY_CCU_COLOR | NM_DIRTY_BLIT_CACHE | NM_DIRTY_IMAGE_WRITE;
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
#endif
    }
    const NmEmitStatus st = claim_ib1_words(1u + count);
    if (st != NM_EMIT_OK) return st;
    batch_.words.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(count)));
    if (count > 0u) append_claimed_words(payload, count);
    last_pkt_was_wfi_ = (opcode == CP_WAIT_FOR_IDLE && count == 0u);  // W12 G11
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_context_reg_bunch(const std::pair<uint32_t, uint32_t> *reg_vals, size_t count) {
    if constexpr (nm::kPm4Gen8) {
        // Drop NM_PM4_GEN7_ONLY(...) slots ({ .reg = 0 }) before packing the bunch.
        bool any_zero = false;
        for (size_t i = 0; reg_vals && i < count; ++i) any_zero |= (reg_vals[i].first == 0u);
        if (any_zero) {
            std::vector<std::pair<uint32_t, uint32_t>> kept;
            kept.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                if (reg_vals[i].first != 0u) kept.push_back(reg_vals[i]);
            }
            if (kept.empty()) return NM_EMIT_OK;
            return emit_context_reg_bunch(kept.data(), kept.size());
        }
    }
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
        // A6xx/A7xx CP_CONTEXT_REG_BUNCH strictly forbids non-context & A2D registers:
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
    last_pkt_was_wfi_ = false;  // W12 G11: this path writes words without claim_ib1_words
    return NM_EMIT_OK;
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

#if NM_PM4_GEN8
// FastSync barrier for the Adreno 840. Ported from UniXNU/NativeMetal pull request 69 ("FastSync", commit
// bd92010 by breezecz, MIT: IbWriter::emit_a740_barrier_ex and the dirty-domain tracking, written for the A750),
// which follows Turnip's tu6_emit_flushes (Mesa src/freedreno/vulkan/tu_cmd_buffer.cc, MIT): each clean event,
// then the invalidates, then one wait for all of them, instead of clean, wait, invalidate, wait.
// What is requested and what is coalesced with the previous barrier is decided exactly as in emit_a740_barrier.
// Differences from the pull request, for gen8:
//   - UCHE is cleaned with CACHE_CLEAN (patch "gen8 cleans UCHE with CACHE_CLEAN"), never CACHE_FLUSH7;
//   - a domain filter applies to the clean events only. A requested invalidate is always emitted: a clean
//     leaves the cache lines valid, so "not dirty" does not mean "holds nothing stale";
//   - Turnip's order: a CCU is cleaned before it is invalidated ("invalidating CCU while it still has data in
//     it doesn't work"), also when nothing is known to be dirty in it;
//   - the compute-to-compute path of the pull request (CP_CCHE_INVALIDATE) is not taken over.
NmEmitStatus IbWriter::emit_a840_fast_sync_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu,
                                                   uint32_t src_stages, uint32_t dst_stages,
                                                   uint32_t resource_hints) {
    // Fast Path A (iceland 0107 / upstream 0c9f0bf, gen8): hazard-tracked SP->SP barriers
    // take WFI + CP_CCHE_INVALIDATE only, even while an unrelated RT has NM_DIRTY_CCU_* set;
    // the RT's own later barrier still cleans it (dirty domains are preserved here). Bit 5
    // (32u) of resource_hints marks untracked explicit barriers, which never take this path
    // with dirty CCU. UBWC (bit 1) stays off the fast path on gen8.
    static const bool sDisableHazardSpFastSync = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_HAZARD_SP_FAST_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sDisableCsTexUche = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_CS_TEX_UCHE");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const bool is_explicit_untracked = (resource_hints & 32u) != 0u;
    const bool dirty_ccu_or_blit =
        (dirty_domains_ & (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH | NM_DIRTY_BLIT_CACHE)) != 0u;
    const bool dirty_non_buf = dirty_ccu_or_blit || ((dirty_domains_ & NM_DIRTY_IMAGE_WRITE) != 0u);
    const bool ccu_ok_for_sp =
        !dirty_ccu_or_blit ||
        (!sDisableHazardSpFastSync && !is_explicit_untracked);
    const bool sp_buffer_stages =
        src_stages == NM_STAGE_COMPUTE &&
        dst_stages != 0u &&
        ((dst_stages & ~(NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT)) == 0u);
    const bool cs_to_cs_buf =
        !sDisableHazardSpFastSync &&
        sp_buffer_stages &&
        ((resource_hints & 2u) == 0u) &&
        ((((resource_hints & 1u) == 0u) &&
          (((resource_hints & 4u) != 0u) ||
           (((resource_hints & 8u) != 0u) && ccu_ok_for_sp && !dirty_non_buf))) ||
         (!sDisableCsTexUche && ccu_ok_for_sp && ((resource_hints & (1u | 8u)) != 0u)));
    if (cs_to_cs_buf) {
        if (barrier_wfi_done_ && barrier_cche_invalidated_) {
            g_pm4_a840_fast_sync_barriers.fetch_add(1ULL, std::memory_order_relaxed);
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
        g_pm4_a840_fast_sync_barriers.fetch_add(1ULL, std::memory_order_relaxed);
        return NM_EMIT_OK;
    }

    const bool want_ccu_clean = clean_ccu && !barrier_ccu_flushed_;
    const bool want_uche_clean = flush_writes && !barrier_uche_flushed_;
    const bool did_clean = want_ccu_clean || want_uche_clean;
    const bool want_ccu_inv =
        (clean_ccu && invalidate_reads) && (did_clean || !barrier_ccu_invalidated_);
    const bool want_uche_inv =
        (invalidate_reads || want_uche_clean) && (did_clean || !barrier_uche_invalidated_);
    if (!did_clean && !want_ccu_inv && !want_uche_inv && barrier_wfi_done_) {
        return NM_EMIT_OK;
    }

    struct ScopedBarrierEmit {
        bool &flag;
        explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = false; }
    } scoped_guard(in_barrier_emit_);

    const auto emit_ev = [&](enum vgt_event_type ev) -> NmEmitStatus {
        const auto ev0 = CP_EVENT_WRITE7_0(
            .event = ev,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ev0.value);
        return emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    };

    NmEmitStatus st = NM_EMIT_OK;
    if ((want_ccu_clean && (dirty_domains_ & NM_DIRTY_CCU_COLOR) != 0u) || want_ccu_inv) {
        st = emit_ev(CCU_CLEAN_COLOR);
        if (st != NM_EMIT_OK) return st;
    }
    if ((want_ccu_clean && (dirty_domains_ & NM_DIRTY_CCU_DEPTH) != 0u) || want_ccu_inv) {
        st = emit_ev(CCU_CLEAN_DEPTH);
        if (st != NM_EMIT_OK) return st;
    }
    if (want_ccu_inv) {
        st = emit_ev(CCU_INVALIDATE_COLOR);
        if (st != NM_EMIT_OK) return st;
        st = emit_ev(CCU_INVALIDATE_DEPTH);
        if (st != NM_EMIT_OK) return st;
    }
    if (want_uche_clean && (dirty_domains_ & NM_DIRTY_UCHE_WRITE) != 0u) {
        st = emit_ev(CACHE_CLEAN);
        if (st != NM_EMIT_OK) return st;
    }
    if (want_uche_inv) {
        st = emit_ev(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;
    }
    // The blit / resolve cache: emit_a740_barrier cleans it with either kind of clean.
    if (did_clean && (dirty_domains_ & NM_DIRTY_BLIT_CACHE) != 0u) {
        st = emit_ev(CCU_RESOLVE_CLEAN);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;

    if (want_ccu_clean || want_ccu_inv) {
        dirty_domains_ &= ~(NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH);
    }
    if (want_ccu_clean) barrier_ccu_flushed_ = true;
    if (want_uche_clean) {
        barrier_uche_flushed_ = true;
        dirty_domains_ &= ~NM_DIRTY_UCHE_WRITE;
    }
    if (did_clean) {
        dirty_domains_ &= ~NM_DIRTY_BLIT_CACHE;
        // As in emit_a740_barrier: a fresh clean supersedes invalidates older than it.
        barrier_ccu_invalidated_ = false;
        barrier_uche_invalidated_ = false;
    }
    if (want_ccu_inv) barrier_ccu_invalidated_ = true;
    if (want_uche_inv) barrier_uche_invalidated_ = true;
    barrier_wfi_done_ = true;
    g_pm4_a840_fast_sync_barriers.fetch_add(1ULL, std::memory_order_relaxed);
    return NM_EMIT_OK;
}
#endif

NmEmitStatus IbWriter::emit_a740_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu) {
    return emit_a740_barrier_ex(flush_writes, invalidate_reads, clean_ccu, 0u, 0u, 0u);
}

NmEmitStatus IbWriter::emit_a740_uche_coherent_barrier() {
    if (nm::kPm4Gen8 || fast_sync_disabled()) {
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
                         "| zero=%llu cs_tex=%llu cs_ubwc=%llu cs_nonsp=%llu noncs=%llu | uche_clean=%llu(zero=%llu,cs_tex=%llu)\n",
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
                         static_cast<unsigned long long>(g_fs_d_uche_clean_cs_tex.load(std::memory_order_relaxed)));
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

NmEmitStatus IbWriter::emit_a740_barrier_ex(bool flush_writes, bool invalidate_reads, bool clean_ccu,
                                            uint32_t src_stages, uint32_t dst_stages,
                                            uint32_t resource_hints, bool a830_ordered) {
#if NM_PM4_GEN8
    if (a840_fast_sync_enabled()) {
        return emit_a840_fast_sync_barrier(flush_writes, invalidate_reads, clean_ccu,
                                           src_stages, dst_stages, resource_hints);
    }
#endif
    // Gen8 other than the A840 FastSync path above (the A830, or NATIVE_METAL_DISABLE_FAST_SYNC=1): the
    // two-wait sequence, as f884d7e. Upstream's FastSync model and its stage / resource hints are A7XX only.
    const bool fast_sync = !nm::kPm4Gen8 && !fast_sync_disabled();
    const uint64_t b_idx = g_fs_barriers.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (log_fast_sync_enabled()) {
        if (src_stages == 0u || dst_stages == 0u) {
            g_fs_d_zero_stg.fetch_add(1u, std::memory_order_relaxed);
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
                         "| zero=%llu cs_tex=%llu cs_ubwc=%llu cs_nonsp=%llu noncs=%llu | uche_clean=%llu(zero=%llu,cs_tex=%llu)\n",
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
                         static_cast<unsigned long long>(g_fs_d_uche_clean_cs_tex.load(std::memory_order_relaxed)));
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
    static const bool sDisableHazardSpFastSync = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_HAZARD_SP_FAST_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const bool sp_buffer_stages =
        src_stages == NM_STAGE_COMPUTE &&
        dst_stages != 0u &&
        ((dst_stages & ~(NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT)) == 0u);
    const bool dirty_ccu_or_blit =
        (dirty_domains_ & (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH | NM_DIRTY_BLIT_CACHE)) != 0u;
    const bool dirty_non_buf = dirty_ccu_or_blit || ((dirty_domains_ & NM_DIRTY_IMAGE_WRITE) != 0u);
    const bool is_explicit_untracked = (resource_hints & 32u) != 0u;
    const bool ccu_ok_for_sp =
        !dirty_ccu_or_blit ||
        (!sDisableHazardSpFastSync && !is_explicit_untracked &&
         (dirty_domains_ & NM_DIRTY_CP_MEM_WRITE) == 0u);
    const bool cs_to_cs_buf =
        fast_sync &&
        sp_buffer_stages &&
        ((resource_hints & 2u) == 0u) &&
        ((((resource_hints & 1u) == 0u) &&
          (((resource_hints & 4u) != 0u) ||
           (((resource_hints & 8u) != 0u) && ccu_ok_for_sp && !dirty_non_buf))) ||
         (!sDisableCsTexUche && ccu_ok_for_sp && ((resource_hints & (1u | 8u)) != 0u)));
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

    // Refine clean_ccu using actual dirty cache domains (Mesa tu_cache_state model):
    // Compute-only workloads never touch CCU color/depth/blit caches. Untracked explicit
    // barriers (bit 5) that fell out of Fast Path A with dirty CCU clean it here instead.
    const bool stages_exclude_ccu =
        !is_explicit_untracked &&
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
    const bool want_ccu_clean = eff_clean_ccu && !barrier_ccu_flushed_;
    const bool want_uche_clean = flush_writes && !barrier_uche_flushed_ &&
                                 (!fast_sync || ((dirty_domains_ & (NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE)) != 0u) ||
                                  (resource_hints & 1u) != 0u);
    const bool did_clean = want_ccu_clean || want_uche_clean;
    // If we are performing a fresh clean now, we must also re-invalidate after it lands in RAM.
    const bool want_ccu_inv =
        (eff_clean_ccu && invalidate_reads) && (did_clean || !barrier_ccu_invalidated_);
    const bool want_uche_inv =
        (invalidate_reads || (is_a7xx_gen3_or_gen8() && want_uche_clean)) &&
        (did_clean || !barrier_uche_invalidated_);
    if (!did_clean && !want_ccu_inv && !want_uche_inv && barrier_wfi_done_) {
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
        if (has_dirty_ccu_color) {
            NmEmitStatus st = emit_ev(CCU_CLEAN_COLOR);
            if (st != NM_EMIT_OK) return st;
        }
        if (has_dirty_ccu_depth) {
            NmEmitStatus st = emit_ev(CCU_CLEAN_DEPTH);
            if (st != NM_EMIT_OK) return st;
        }
        if (has_dirty_blit) {
            NmEmitStatus st = emit_ev(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            emitted_resolve_clean = true;
        }
    }
    if (want_uche_clean) {
        if (!emitted_resolve_clean && has_dirty_blit) {
            NmEmitStatus st = emit_ev(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            emitted_resolve_clean = true;
        }
        if (is_a7xx_gen3_or_gen8()) {
            if (log_fast_sync_enabled()) {
                g_fs_d_uche_clean.fetch_add(1u, std::memory_order_relaxed);
                if (src_stages == 0u || dst_stages == 0u) {
                    g_fs_d_uche_clean_zero.fetch_add(1u, std::memory_order_relaxed);
                } else if (src_stages == NM_STAGE_COMPUTE &&
                           ((dst_stages & ~(NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT)) == 0u) &&
                           (resource_hints & 2u) == 0u && (resource_hints & 1u) != 0u) {
                    g_fs_d_uche_clean_cs_tex.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            // Adreno 750 ubwc_coherency_quirk (Mesa tu_cmd_buffer.cc:10298):
            // emit CACHE_CLEAN before CACHE_INVALIDATE7.
            // M5 (0012): gen8 too. Turnip cleans UCHE with CACHE_CLEAN (fd_gpu_events<A7XX+> FD_CACHE_CLEAN,
            // MIT) and never emits CACHE_FLUSH7; its A840 cs_ssbo stream (m4kit2 20261205-033219) is
            // CCU_CLEAN_COLOR, CCU_CLEAN_DEPTH, CACHE_CLEAN after CP_EXEC_CS, and our kernel's fence event is
            // CACHE_CLEAN too. CP_MEMCPY / CP reads do not go through UCHE (Turnip TU_ACCESS_SYSMEM_READ).
            NmEmitStatus st = emit_ev(CACHE_CLEAN);
            if (st != NM_EMIT_OK) return st;
        } else {
            NmEmitStatus st = emit_ev(CACHE_FLUSH7);
            if (st != NM_EMIT_OK) return st;
        }
    }

    const bool need_inv = want_ccu_inv || want_uche_inv;
    // Only fold the intermediate wait. Keep all legacy clean and invalidate
    // events, including depth and resolve. Never use A7xx domain pruning on A830.
#if NM_PM4_GEN8
    const bool ordered = a830_ordered && (chip_id() == NM_ADRENO830_CHIP_ID ||
        chip_id() == NM_ADRENO830_CHIP_ID_KGSL) && flush_writes && invalidate_reads &&
        clean_ccu && did_clean && need_inv && a840_fast_sync_enabled();
    if (ordered) {
        static const bool trace = [] {
            const char *v = std::getenv("NM_A830_TRACE");
            return v && std::strcmp(v, "1") == 0;
        }();
        if (trace) std::fprintf(stderr, "[A830-R5] ordered=%s\n", in_pass() ? "render" : "copy");
    }
#else
    (void)a830_ordered;
    constexpr bool ordered = false;
#endif
    if (fast_sync || ordered) {
        // Mesa Turnip tu6_emit_flushes (tu_cmd_buffer.cc:374-416):
        // On Adreno 7xx, CP_EVENT_WRITE7 cache events execute in strict pipeline FIFO order,
        // so cleans + invalidates coalesce behind a SINGLE CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE!
        if (need_inv) {
            if (want_ccu_inv) {
                if (has_dirty_ccu_color) {
                    NmEmitStatus st = emit_ev(CCU_INVALIDATE_COLOR);
                    if (st != NM_EMIT_OK) return st;
                }
                if (has_dirty_ccu_depth) {
                    NmEmitStatus st = emit_ev(CCU_INVALIDATE_DEPTH);
                    if (st != NM_EMIT_OK) return st;
                }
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
        if (want_ccu_clean) {
            barrier_ccu_flushed_ = true;
            dirty_domains_ &= ~(NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH | NM_DIRTY_BLIT_CACHE);
        }
        if (want_uche_clean) {
            barrier_uche_flushed_ = true;
            dirty_domains_ &= ~(NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE | NM_DIRTY_CP_MEM_WRITE);
            if (emitted_resolve_clean) dirty_domains_ &= ~NM_DIRTY_BLIT_CACHE;
        }
        if (want_uche_inv) {
            dirty_domains_ &= ~NM_DIRTY_CP_MEM_WRITE;
        }
        barrier_ccu_invalidated_ = want_ccu_inv ? true : (did_clean ? false : barrier_ccu_invalidated_);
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
        barrier_wfi_done_ = true;
        return NM_EMIT_OK;
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_fb_fetch_barrier() {
    // SYSMEM RB-color -> TPL1 framebuffer-fetch barrier (Mesa tu_cmd_buffer.cc:374-398, 10283-10310):
    // 1. Clean color CCU + A7XX blit/resolve cache (+ A750 CACHE_CLEAN for ubwc_coherency_quirk).
    // 2. Drain via CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE before any invalidation.
    // 3. Invalidate color CCU + CACHE_INVALIDATE7 + CP_WAIT_FOR_IDLE.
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
    if (is_a7xx_gen3_or_gen8()) {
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

    return emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
}

NmEmitStatus IbWriter::emit_a740_gmem_fb_fetch_barrier() {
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

NmEmitStatus IbWriter::emit_a840_sysmem_fb_feedback_drain() {
    // iceland FBF (0038). Method of lenzhang/UniXNU-xiaomipad8pro tooling/metal/turnip-a830/mesa/
    // 0007-turnip-darwin-sysmem-feedback-flush.patch (main f51637c9, MIT): in a sysmem pass a fragment shader that
    // reads the attachment being rendered reads it through UCHE while the earlier draws' pixels may still sit in the
    // CCU; SINGLE_PRIM_MODE alone is the a6xx mechanism. Before such a draw: clean the colour and depth CCU,
    // invalidate UCHE, clean the blit / resolve cache, wait for the memory writes, for idle and for the ME.
    // Turnip's tu6_emit_flushes order for FD_CCU_CLEAN_COLOR | FD_CCU_CLEAN_DEPTH | FD_CACHE_INVALIDATE |
    // FD_CCU_CLEAN_BLIT_CACHE | WAIT_MEM_WRITES | WAIT_FOR_IDLE | WAIT_FOR_ME, with the events Turnip's
    // fd_gpu_events<A7XX+> (A8XX included) maps them to; numbers from our adreno_pm4.xml (variants "A7XX-": 0x21,
    // 0x20, 0x33, 0x1a). Every packet goes through emit_pkt7, so the barrier coalescing state is reset as after any
    // event: a later Metal barrier is never skipped because of this drain.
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
    st = emit_ev(CCU_CLEAN_DEPTH);
    if (st != NM_EMIT_OK) return st;
    st = emit_ev(CACHE_INVALIDATE7);
    if (st != NM_EMIT_OK) return st;
    st = emit_ev(CCU_RESOLVE_CLEAN);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    return emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
}

NmEmitStatus IbWriter::ensure_a740_3d_static_init() {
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

    // 1. Invalidate CCU/LRZ/UCHE + reset SP stage/bindless caches + WFI
    //    (Mesa fd6_emit.cc:1116-1140, tu_cmd_buffer.cc:2468-2489, golden sub9.txt:9-31).
    NmEmitStatus st = emit_ev7(CCU_INVALIDATE_COLOR);
    if (st != NM_EMIT_OK) return st;
    st = emit_ev7(CCU_INVALIDATE_DEPTH);
    if (st != NM_EMIT_OK) return st;
    st = emit_ev7(LRZ_CACHE_INVALIDATE);
    if (st != NM_EMIT_OK) return st;
    st = emit_ev7(CACHE_INVALIDATE7);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
#if !NM_PM4_GEN8
    dirty_domains_ = 0u;  // gen8 (patch 0025): the A840 domains stay as the packets above left them
#endif

    st = emit_reg32(SP_UPDATE_CNTL(
        NM_PM4_CHIP,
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

    const bool a750 = is_a750();
    if constexpr (nm::kPm4Gen8) {
        // NM0: Gen8 static state is Turnip's tu6_init_static_regs<A8XX>; the A7XX magic / chicken /
        // non-context registers below are KMD-owned on gen8 (Mesa freedreno_devices.py a8xx comment).
        st = emit_a8xx_static_regs();
        if (st != NM_EMIT_OK) return st;
    } else {  // A7XX static init (unchanged; not re-indented to keep the upstream diff small)
    // 2. Adreno 740 (0x43050a01) / Adreno 750 (0x43051401) static non-context & magic registers
    //    via PKT4 IMMEDIATELY after WFI (Mesa freedreno_devices.py FD740 / FD750 raw_magic_regs).
    const struct fd_reg_pair static_pkt4[] = {
        RB_CCU_CNTL(
            NM_PM4_CHIP,
            .concurrent_resolve_mode = CONCURRENT_RESOLVE_MODE_2,
            .concurrent_unresolve_mode = CONCURRENT_UNRESOLVE_MODE_FULL,
        ),
        UCHE_CACHE_WAYS(NM_PM4_CHIP, .dword = a750 ? 0x00000000u : 0x00040004u),
        A6XX_TPL1_DBG_ECO_CNTL(.linear_mipmap_fallback_in_blocks = true, .dword = 0x11100000u),
        // Preserve 0x000c0700 (TP_UBWC_FLAG_HINT | bit 19) on Adreno 750 so TPL1
        // and BLIT_OP_SCALE match RB_CMP_DBG_ECO_CNTL bit 19 when decoding UBWC 4.0 flag buffers.
        A6XX_TPL1_DBG_ECO_CNTL1(.dword = a750 ? 0x000c0700u : 0x00000724u),
        A6XX_SP_CHICKEN_BITS(.eolm_enable = true, .dword = a750 ? 0x10000400u : 0x10001400u),
        SP_CHICKEN_BITS_1(NM_PM4_CHIP, .dword = a750 ? 0x00400000u : 0x00400400u),
        SP_CHICKEN_BITS_2(NM_PM4_CHIP, .dword = a750 ? 0x00431800u : 0x00430800u),
        SP_CHICKEN_BITS_3(NM_PM4_CHIP, .dword = a750 ? 0x00800000u : 0u),
        SP_HLSQ_DBG_ECO_CNTL(NM_PM4_CHIP, .dword = 0u),
        A6XX_SP_DBG_ECO_CNTL(.dword = 0x10000000u),
        PC_MODE_CNTL(NM_PM4_CHIP, .dword = a750 ? 0x00003f1fu : 0x00001f1fu),
        PC_DBG_ECO_CNTL(NM_PM4_CHIP, .dword = 0x00100000u),
        PC_UNKNOWN_9E24(NM_PM4_CHIP, .dword = a750 ? 0x01585600u : 0x21585600u),
        VFD_DBG_ECO_CNTL(NM_PM4_CHIP, .dword = 0x00008000u),
        SP_ISDB_CNTL(NM_PM4_CHIP, .dword = 0u),
        SP_UNKNOWN_AE6A(NM_PM4_CHIP, .dword = 0u),
        SP_HLSQ_TIMEOUT_THRESHOLD_DP(NM_PM4_CHIP, .dword = 0x00000080u),
        SP_HLSQ_DBG_ECO_CNTL_1(NM_PM4_CHIP, .dword = 0u),
        A6XX_SP_NC_MODE_CNTL_2(.dword = 0u),
        A6XX_SP_PERFCTR_SHADER_MASK(.dword = 0x3fu),
        GRAS_DBG_ECO_CNTL(NM_PM4_CHIP, .dword = 0x00004800u),
        A6XX_RB_DBG_ECO_CNTL(.dword = a750 ? 0x00000001u : 0u),
        A6XX_RB_RBP_CNTL(.dword = 0u),
        RB_CCU_DBG_ECO_CNTL(NM_PM4_CHIP, .dword = a750 ? 0x02082000u : 0x02080000u),
        RB_UNKNOWN_8E09(NM_PM4_CHIP, .dword = 0x7u),
        RB_UNKNOWN_8E79(NM_PM4_CHIP, .dword = 0u),
        VPC_DBG_ECO_CNTL(NM_PM4_CHIP, .dword = 0x02000000u),
        VPC_LB_MODE_CNTL(NM_PM4_CHIP, .dword = 0u),
        PC_CONTEXT_SWITCH_GFX_PREEMPTION_MODE(NM_PM4_CHIP, .dword = 0u),
        GRAS_SC_SCREEN_SCISSOR_CNTL(NM_PM4_CHIP, .dword = 0u),
        GRAS_ROTATION_CNTL(NM_PM4_CHIP, .dword = 0u),
        GRAS_BIN_FOVEAT(NM_PM4_CHIP, .dword = 0u),
        RB_BIN_FOVEAT(NM_PM4_CHIP, .dword = 0u),
        RB_A2D_DEST_BUFFER_ARRAY_PITCH(NM_PM4_CHIP, .dword = 0u),
    };
    for (const auto &r : static_pkt4) {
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
        st = emit_reg32(VPC_FLATSHADE_MODE_CNTL(NM_PM4_CHIP, .dword = 1u));
        if (st != NM_EMIT_OK) return st;
        st = emit_reg32(SP_PS_OUTPUT_CONST_CNTL(NM_PM4_CHIP, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
        st = emit_reg32(SP_PS_OUTPUT_CONST_MASK(NM_PM4_CHIP, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t sp_0ce2_zero6[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    st = emit_pkt4(REG_A7XX_SP_UNKNOWN_0CE2, sp_0ce2_zero6, 6);
    if (st != NM_EMIT_OK) return st;

    const uint32_t bicubic_weights[5] = {
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(NM_PM4_CHIP, 0, .dword = 0x00000000u).value),
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(NM_PM4_CHIP, 1, .dword = 0x3fe05ff4u).value),
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(NM_PM4_CHIP, 2, .dword = 0x3fa0ebeeu).value),
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(NM_PM4_CHIP, 3, .dword = 0x3f5193edu).value),
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(NM_PM4_CHIP, 4, .dword = 0x3f0243f0u).value),
    };
    st = emit_pkt4(TPL1_BICUBIC_WEIGHTS_TABLE_REG(NM_PM4_CHIP, 0, .dword = 0u).reg, bicubic_weights, 5);
    if (st != NM_EMIT_OK) return st;

    // 4. Adreno 740 static registers via PKT4 (matching Mesa tu6_init_static_regs & golden
    //    Turnip captures; avoids emitting PKT4-only mode/cntl regs inside CP_CONTEXT_REG_BUNCH).
    const struct fd_reg_pair static_ctx[] = {
        SP_HLSQ_MODE_CNTL(NM_PM4_CHIP, .dword = 0u),
        SP_UNKNOWN_AB01(NM_PM4_CHIP, .dword = 0u),
        SP_UNKNOWN_AB22(NM_PM4_CHIP, .dword = 0u),
        SP_UNKNOWN_B310(NM_PM4_CHIP, .dword = 0u),
        SP_GFX_USIZE(NM_PM4_CHIP, .dword = 0u),
        A6XX_SP_UNKNOWN_A9A8(.dword = 0u),
        A6XX_SP_MODE_CNTL(.constant_demotion_enable = true, .isammode = ISAMMODE_GL),
        A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true),
        A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS),
        TPL1_MODE_CNTL(
            NM_PM4_CHIP,
            .isammode = ISAMMODE_GL,
            .texcoordroundmode = COORD_TRUNCATE,
            .arraycoordroundmode = COORD_TRUNCATE,
            .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
            .destdatatypeoverride = true,
        ),
        A6XX_TPL1_PS_ROTATION_CNTL(.dword = 0u),
        A6XX_TPL1_PS_SWIZZLE_CNTL(.dword = 0u),
        A6XX_RB_MODE_CNTL(.dword = 0x00000010u),
        GRAS_MODE_CNTL(NM_PM4_CHIP, .dword = 0x2u),
        A6XX_RB_UNKNOWN_8818(.dword = 0u),
        A6XX_RB_ALPHA_TEST_CNTL(.dword = 0u),
        RB_LRZ_CNTL2(NM_PM4_CHIP, .dword = 0u),
        GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(NM_PM4_CHIP, 0, .dword = 0x09510840u),
        GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(NM_PM4_CHIP, 1, .dword = 0x00000a62u),
        GRAS_QUALITY_BUFFER_INFO(NM_PM4_CHIP, .dword = 0u),
        GRAS_QUALITY_BUFFER_DIMENSION(NM_PM4_CHIP, .dword = 0u),
        GRAS_QUALITY_BUFFER_PITCH(NM_PM4_CHIP, .dword = 0u),
        GRAS_VRS_CONFIG(NM_PM4_CHIP, .dword = 0u),
        A6XX_RB_VRS_CONFIG(.dword = 0u),
        SP_VRS_CONFIG(NM_PM4_CHIP, .dword = 0u),
        GRAS_SU_CONSERVATIVE_RAS_CNTL(NM_PM4_CHIP, .dword = 0u),
        GRAS_SU_VS_SIV_CNTL(NM_PM4_CHIP, .dword = 0u),
        GRAS_CL_VS_CLIP_CULL_DISTANCE(NM_PM4_CHIP, .dword = 0u),
        GRAS_SU_RENDER_CNTL(NM_PM4_CHIP, .dword = 0u),
        SP_RENDER_CNTL(NM_PM4_CHIP, .dword = 0u),
        VPC_REPLACE_MODE_CNTL(NM_PM4_CHIP, .dword = 0u),
        VPC_ROTATION_CNTL(NM_PM4_CHIP, .dword = 0u),
        VPC_SO_OVERRIDE(NM_PM4_CHIP, .disable = true),
        VPC_SO_CNTL(NM_PM4_CHIP, .dword = 0u),
        VPC_SO_MAPPING_WPTR(NM_PM4_CHIP, .dword = 0u),
        VPC_RAST_STREAM_CNTL(NM_PM4_CHIP, .dword = 0u),
        VPC_RAST_STREAM_CNTL_V2(NM_PM4_CHIP, .dword = 0u),
        VPC_PC_CNTL(NM_PM4_CHIP, .dword = 0u),
        VPC_STEREO_RENDERING_VIEWMASK(NM_PM4_CHIP, .dword = 0u),
        VPC_UNKNOWN_CNTL(NM_PM4_CHIP, .dword = 0u),
        PC_CNTL(NM_PM4_CHIP, .dword = 0u),
        PC_DS_PARAM(NM_PM4_CHIP, .dword = 0u),
        PC_PS_CNTL(NM_PM4_CHIP, .dword = 0u),
        PC_DGEN_SO_CNTL(NM_PM4_CHIP, .dword = 0u),
        PC_DGEN_SU_CONSERVATIVE_RAS_CNTL(NM_PM4_CHIP, .dword = 0u),
        PC_HS_BUFFER_SIZE(NM_PM4_CHIP, .dword = 0x20000u),
        PC_TF_BUFFER_SIZE(NM_PM4_CHIP, .dword = 0x2000u),
        SP_HS_CONST_CONFIG(NM_PM4_CHIP, .dword = 0u),
        SP_DS_CONST_CONFIG(NM_PM4_CHIP, .dword = 0u),
        SP_GS_CONST_CONFIG(NM_PM4_CHIP, .dword = 0u),
        SP_VS_VGS_CNTL(NM_PM4_CHIP, .dword = 0u),
        SP_PS_VGS_CNTL(NM_PM4_CHIP, .dword = 0u),
        SP_PS_OUTPUT_CONST_CNTL(NM_PM4_CHIP, .dword = 0u),
        SP_PS_OUTPUT_CONST_MASK(NM_PM4_CHIP, .dword = 0u),
        A6XX_RB_PS_OUTPUT_CNTL(.dword = 0u),
        A6XX_SP_PS_CNTL_0(.dword = 0u),
        SP_VS_CONST_CONFIG(NM_PM4_CHIP, .constlen = 8u, .enabled = true),
        A6XX_RB_DEPTH_BOUND_MIN(.dword = 0u),
        A6XX_RB_DEPTH_BOUND_MAX(.dword = 0u),
        GRAS_SU_POLY_OFFSET_SCALE(NM_PM4_CHIP, .dword = 0u),
        GRAS_SU_POLY_OFFSET_OFFSET(NM_PM4_CHIP, .dword = 0u),
        GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(NM_PM4_CHIP, .dword = 0u),
    };
    for (const auto &r : static_ctx) {
        st = emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }
    const auto qbuf_base = __GRAS_QUALITY_BUFFER_BASE<NM_PM4_CHIP>({.qword = 0u});
    const uint32_t qbuf_zero[2] = {0u, 0u};
    st = emit_pkt4(qbuf_base.reg, qbuf_zero, 2);
    if (st != NM_EMIT_OK) return st;
    // Zero VFD_VERTEX_BUFFER[0..31].SIZE to prevent fetching inherited stale VFD bases (fd6_emit.cc:1017).
    for (uint32_t i = 0; i < 32u; ++i) {
        st = emit_reg32(A6XX_VFD_VERTEX_BUFFER_SIZE(i, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
    }
    }  // A7XX static init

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

    // On Adreno 750 (a7xx_gen3, has_gmem_vpc_attr_buf = true), initialize Sysmem CCU + VPC
    // attribute buffer registers on CP_SET_THREAD_BOTH before switching to BR-only
    // (Mesa 85fda3b36405 tu_cmd_buffer.cc:2501-2502).
    if constexpr (nm::kPm4Gen8) {
        // Gen8: tu_init_hw<A8XX> emit_rb_ccu_cntl(sysmem) + emit_vpc_attr_buf(sysmem) on BOTH threads.
        st = emit_a8xx_ccu_vpc(false, true);
        if (st != NM_EMIT_OK) return st;
    } else if (a750) {
        const auto ccu_sys = RB_CCU_CACHE_CNTL(
            NM_PM4_CHIP,
            .depth_offset_hi = 0,
            .color_offset_hi = 0,
            .depth_cache_size = CCU_CACHE_SIZE_FULL,
            .depth_offset = 0,
            .color_cache_size = CCU_CACHE_SIZE_FULL,
            .color_offset = 0x180000u,
        );
        st = emit_reg32(ccu_sys);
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

NmEmitStatus IbWriter::emit_a8xx_static_regs() {
    if constexpr (!nm::kPm4Gen8) {
        return NM_EMIT_OK;
    } else {
        NmEmitStatus st = NM_EMIT_OK;
        // (a) a8xx_base_raw_magic_regs (Mesa 85fda3b freedreno_devices.py: the A830 and A840 entries
        //     both use this list), written as raw PKT4 like tu6_init_static_regs' magic_raw loop.
        for (int i = 0; i < 6; ++i) {
            st = emit_reg32(GRAS_BIN_FOVEAT_XY_FDM_OFFSET(NM_PM4_CHIP, i, .dword = 0u));
            if (st != NM_EMIT_OK) return st;
        }
        static constexpr uint32_t kA8xxMagic[][2] = {
            {REG_A6XX_RB_UNKNOWN_8818, 0u},     {REG_A6XX_RB_UNKNOWN_8819, 0u},
            {REG_A6XX_RB_UNKNOWN_881A, 0u},     {REG_A6XX_RB_UNKNOWN_881B, 0u},
            {REG_A6XX_RB_UNKNOWN_881C, 0u},     {REG_A6XX_RB_UNKNOWN_881D, 0u},
            {REG_A6XX_RB_UNKNOWN_881E, 0u},     {REG_A7XX_RB_LRZ_CNTL2, 0u},
            {REG_A8XX_RB_RESOLVE_CNTL_5, 1u},   {REG_A7XX_SP_UNKNOWN_AB01, 0u},
            {REG_A7XX_SP_HLSQ_MODE_CNTL, 0u},   {REG_A8XX_SP_UNKNOWN_AB23, 0u},
            {REG_A6XX_TPL1_PS_ROTATION_CNTL, 4u}, {REG_A6XX_TPL1_PS_SWIZZLE_CNTL, 0u},
            {REG_A8XX_PC_UNKNOWN_980B, 0x00800280u}, {REG_A8XX_PC_MODE_CNTL, 0x00003f00u},
        };
        for (const auto &rv : kA8xxMagic) {
            st = emit_pkt4(rv[0], &rv[1], 1);
            if (st != NM_EMIT_OK) return st;
        }
        // (b) tu6_init_static_regs<A8XX> (85fda3b tu_cmd_buffer.cc:2131-2334) in its order, plus
        //     tu_init_hw_rp<A8XX>; no SP_NC_MODE_CNTL_2 / VPC_LB_MODE_CNTL / preemption mode /
        //     RB_DBG_ECO / RB_RBP / RB_UNKNOWN_8E09 / bicubic table (A7XX or KMD-owned on gen8).
        const struct fd_reg_pair tu_static[] = {
            GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(NM_PM4_CHIP, 0, .dword = 0x09510840u),
            GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(NM_PM4_CHIP, 1, .dword = 0x00000a62u),
            A6XX_SP_PERFCTR_SHADER_MASK(.dword = 0x3fu),
            SP_GFX_USIZE(NM_PM4_CHIP, .dword = 0u),
            A6XX_TPL1_PS_ROTATION_CNTL(.dword = 0u),
            A6XX_SP_UNKNOWN_A9A8(.dword = 0u),
            A6XX_SP_MODE_CNTL(.constant_demotion_enable = true, .isammode = ISAMMODE_GL,
                              .shared_consts_enable = false),
            A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true),
            A6XX_RB_MODE_CNTL(.dword = 0x00000010u),
            GRAS_MODE_CNTL(NM_PM4_CHIP, .dword = 0x2u),
            A6XX_RB_UNKNOWN_8818(.dword = 0u),
            VPC_REPLACE_MODE_CNTL(NM_PM4_CHIP, .dword = 0u),
            VPC_ROTATION_CNTL(NM_PM4_CHIP, .dword = 0u),
            VPC_SO_OVERRIDE(NM_PM4_CHIP, .disable = true),
            A6XX_TPL1_PS_SWIZZLE_CNTL(.dword = 0u),
            GRAS_SC_SCREEN_SCISSOR_CNTL(NM_PM4_CHIP, .dword = 0u),
            TPL1_MODE_CNTL(
                NM_PM4_CHIP,
                .isammode = ISAMMODE_GL,
                .texcoordroundmode = COORD_TRUNCATE,
                .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
                .destdatatypeoverride = true,
                .clamp_disable = true,
            ),
            SP_REG_PROG_ID_3(NM_PM4_CHIP, .dword = 0xfcu),
            A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS),
            A6XX_RB_ALPHA_TEST_CNTL(.dword = 0u),
            SP_ALPHA_TEST_CNTL(NM_PM4_CHIP, .dword = 0u),
            PC_HS_BUFFER_SIZE(NM_PM4_CHIP, .dword = 0x20000u),
            PC_TF_BUFFER_SIZE(NM_PM4_CHIP, .dword = 0x2000u),
            A6XX_SP_PS_CNTL_0(.dword = 0u),
            SP_VS_CONST_CONFIG(NM_PM4_CHIP, .constlen = 8u, .enabled = true),
            VPC_UNKNOWN_CNTL(NM_PM4_CHIP, .dword = 0u),
            RB_A2D_DEST_BUFFER_ARRAY_PITCH(NM_PM4_CHIP, .dword = 0u),
            // tu6_emit_program_config<A8XX>: RB_LB_PARAM_LIMIT = prim_alloc_threshold (a7xx_base 0x7),
            // constant per device, so set once here.
            RB_LB_PARAM_LIMIT(NM_PM4_CHIP, .primallocthreshold = 0x7u),
            // FS enabled (Turnip writes these with .fs_disable = false for draws and blits, CHIP >= A7XX).
            GRAS_SU_RENDER_CNTL(NM_PM4_CHIP, .dword = 0u),
            SP_RENDER_CNTL(NM_PM4_CHIP, .dword = 0u),
            // (c) NativeMetal's own deterministic zero-init of draw-state context registers (as its
            //     A7XX path does), limited to registers a6xx.xml keeps on A8XX.
            GRAS_QUALITY_BUFFER_INFO(NM_PM4_CHIP, .dword = 0u),
            GRAS_QUALITY_BUFFER_DIMENSION(NM_PM4_CHIP, .dword = 0u),
            GRAS_QUALITY_BUFFER_PITCH(NM_PM4_CHIP, .dword = 0u),
            GRAS_VRS_CONFIG(NM_PM4_CHIP, .dword = 0u),
            A6XX_RB_VRS_CONFIG(.dword = 0u),
            SP_VRS_CONFIG(NM_PM4_CHIP, .dword = 0u),
            GRAS_SU_CONSERVATIVE_RAS_CNTL(NM_PM4_CHIP, .dword = 0u),
            GRAS_SU_VS_SIV_CNTL(NM_PM4_CHIP, .dword = 0u),
            GRAS_CL_VS_CLIP_CULL_DISTANCE(NM_PM4_CHIP, .dword = 0u),
            VPC_SO_CNTL(NM_PM4_CHIP, .dword = 0u),
            VPC_SO_MAPPING_WPTR(NM_PM4_CHIP, .dword = 0u),
            VPC_RAST_STREAM_CNTL(NM_PM4_CHIP, .dword = 0u),
            VPC_PC_CNTL(NM_PM4_CHIP, .dword = 0u),
            VPC_STEREO_RENDERING_VIEWMASK(NM_PM4_CHIP, .dword = 0u),
            PC_CNTL(NM_PM4_CHIP, .dword = 0u),
            PC_DS_PARAM(NM_PM4_CHIP, .dword = 0u),
            PC_PS_CNTL(NM_PM4_CHIP, .dword = 0u),
            PC_DGEN_SO_CNTL(NM_PM4_CHIP, .dword = 0u),
            PC_DGEN_SU_CONSERVATIVE_RAS_CNTL(NM_PM4_CHIP, .dword = 0u),
            SP_HS_CONST_CONFIG(NM_PM4_CHIP, .dword = 0u),
            SP_DS_CONST_CONFIG(NM_PM4_CHIP, .dword = 0u),
            SP_GS_CONST_CONFIG(NM_PM4_CHIP, .dword = 0u),
            SP_VS_VGS_CNTL(NM_PM4_CHIP, .dword = 0u),
            SP_PS_VGS_CNTL(NM_PM4_CHIP, .dword = 0u),
            SP_PS_OUTPUT_CONST_CNTL(NM_PM4_CHIP, .dword = 0u),
            SP_PS_OUTPUT_CONST_MASK(NM_PM4_CHIP, .dword = 0u),
            A6XX_RB_PS_OUTPUT_CNTL(.dword = 0u),
            A6XX_RB_DEPTH_BOUND_MIN(.dword = 0u),
            A6XX_RB_DEPTH_BOUND_MAX(.dword = 0u),
            GRAS_SU_POLY_OFFSET_SCALE(NM_PM4_CHIP, .dword = 0u),
            GRAS_SU_POLY_OFFSET_OFFSET(NM_PM4_CHIP, .dword = 0u),
            GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(NM_PM4_CHIP, .dword = 0u),
        };
        for (const auto &r : tu_static) {
            st = emit_reg32(r);
            if (st != NM_EMIT_OK) return st;
        }
        const auto qbuf_base = __GRAS_QUALITY_BUFFER_BASE<NM_PM4_CHIP>({.qword = 0u});
        const uint32_t qbuf_zero[2] = {0u, 0u};
        st = emit_pkt4(qbuf_base.reg, qbuf_zero, 2);
        if (st != NM_EMIT_OK) return st;
        for (uint32_t i = 0; i < 32u; ++i) {
            st = emit_reg32(A6XX_VFD_VERTEX_BUFFER_SIZE(i, .dword = 0u));
            if (st != NM_EMIT_OK) return st;
        }
        // iceland NMF3 (NM_A840_BORDER): point TPL1 at the border-colour table (Turnip
        // tu_cmd_buffer.cc emits both BASE registers with the static state). Gen8 only, and
        // only when the device carries a table; otherwise the stream is unchanged.
        if (limits_.border_table_va != 0ULL) {
            const uint32_t base_lo = static_cast<uint32_t>(limits_.border_table_va & 0xFFFFFFFFu);
            const uint32_t base_hi = static_cast<uint32_t>(limits_.border_table_va >> 32u);
            const uint32_t base_words[2] = {base_lo, base_hi};
            st = emit_pkt4(REG_A6XX_TPL1_GFX_BORDER_COLOR_BASE, base_words, 2u);
            if (st != NM_EMIT_OK) return st;
            st = emit_pkt4(REG_A6XX_TPL1_CS_BORDER_COLOR_BASE, base_words, 2u);
            if (st != NM_EMIT_OK) return st;
        }
        return NM_EMIT_OK;
    }
}

NmEmitStatus IbWriter::emit_a8xx_bin_size(uint32_t bin_w, uint32_t bin_h) {
    if constexpr (!nm::kPm4Gen8) {
        (void)bin_w;
        (void)bin_h;
        return NM_EMIT_OK;
    } else {
        fd_reg_pair regs[13] = {
            TPL1_BIN_SIZE(NM_PM4_CHIP, .binw = bin_w, .binh = bin_h),
            TPL1_A2D_BIN_SIZE(NM_PM4_CHIP, .binw = bin_w, .binh = bin_h),
            SP_BIN_SIZE(NM_PM4_CHIP, .binw = bin_w, .binh = bin_h),
        };
        for (int i = 0; i < 8; ++i) {
            regs[3 + i] = RB_MRT_GMEM_DIMENSION_REG(NM_PM4_CHIP, i, .width = bin_w, .height = bin_h);
        }
        regs[11] = RB_DEPTH_GMEM_DIMENSION(NM_PM4_CHIP, .width = bin_w, .height = bin_h);
        regs[12] = RB_STENCIL_GMEM_DIMENSION(NM_PM4_CHIP, .width = bin_w, .height = bin_h);
        std::pair<uint32_t, uint32_t> bunch[13];
        for (int i = 0; i < 13; ++i) bunch[i] = {regs[i].reg, static_cast<uint32_t>(regs[i].value)};
        return emit_context_reg_bunch(bunch, 13);
    }
}

NmEmitStatus IbWriter::emit_a8xx_ccu_vpc(bool gmem, bool already_both_threads) {
    if constexpr (!nm::kPm4Gen8) {
        (void)gmem;
        (void)already_both_threads;
        return NM_EMIT_OK;
    } else {
        const nm::A8xxCcuConfig c = nm::a8xx_ccu_config(limits_.chip_id, gmem);
        NmEmitStatus st = NM_EMIT_OK;
        if (!already_both_threads) {
            const uint32_t both_threads = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH);
            st = emit_pkt7(CP_THREAD_CONTROL, &both_threads, 1);
            if (st != NM_EMIT_OK) return st;
        }
        // emit_rb_ccu_cntl<A8XX>: one register, absolute offsets, per-mode fractions.
        st = emit_reg32(RB_CCU_CACHE_CNTL(
            NM_PM4_CHIP,
            .depth_cache_size = static_cast<enum a6xx_ccu_cache_size>(c.depth_cache_fraction),
            .depth_offset = c.depth_ccu_offset,
            .color_cache_size = static_cast<enum a6xx_ccu_cache_size>(c.color_cache_fraction),
            .color_offset = c.color_ccu_offset,
        ));
        if (st != NM_EMIT_OK) return st;
        // emit_vpc_attr_buf<A8XX>: attr + pos + bv_pos buffers (CRB).
        const fd_reg_pair regs[9] = {
            VPC_ATTR_BUF_GMEM_SIZE(NM_PM4_CHIP, c.vpc_attr_buf_size),
            VPC_ATTR_BUF_GMEM_BASE(NM_PM4_CHIP, c.vpc_attr_buf_offset),
            PC_ATTR_BUF_GMEM_SIZE(NM_PM4_CHIP, c.vpc_attr_buf_size),
            VPC_POS_BUF_GMEM_SIZE(NM_PM4_CHIP, c.vpc_pos_buf_size),
            VPC_POS_BUF_GMEM_BASE(NM_PM4_CHIP, c.vpc_pos_buf_offset),
            PC_POS_BUF_GMEM_SIZE(NM_PM4_CHIP, c.vpc_pos_buf_size),
            VPC_BV_POS_BUF_GMEM_BASE(NM_PM4_CHIP, c.vpc_bv_pos_buf_offset),
            VPC_BV_POS_BUF_GMEM_SIZE(NM_PM4_CHIP, c.vpc_bv_pos_buf_size),
            PC_BV_POS_BUF_GMEM_SIZE(NM_PM4_CHIP, c.vpc_bv_pos_buf_size),
        };
        std::pair<uint32_t, uint32_t> bunch[9];
        for (int i = 0; i < 9; ++i) bunch[i] = {regs[i].reg, static_cast<uint32_t>(regs[i].value)};
        st = emit_context_reg_bunch(bunch, 9);
        if (st != NM_EMIT_OK) return st;
        if (!already_both_threads) {
            const uint32_t br_only =
                CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) | CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
            st = emit_pkt7(CP_THREAD_CONTROL, &br_only, 1);
            if (st != NM_EMIT_OK) return st;
        }
        return NM_EMIT_OK;
    }
}

NmEmitStatus IbWriter::emit_a750_vpc_attr_buf(bool gmem, bool already_both_threads) {
    if constexpr (nm::kPm4Gen8) {
        // Gen8 carries attr + pos + bv_pos together with the CCU layout.
        return emit_a8xx_ccu_vpc(gmem, already_both_threads);
    }
    if (!is_a750()) {
        return NM_EMIT_OK;
    }
    const uint32_t sz = gmem ? NM_A750_GMEM_VPC_ATTR_SIZE : NM_A750_SYSMEM_VPC_ATTR_SIZE;
    const uint32_t base = gmem ? NM_A750_GMEM_VPC_ATTR_OFFSET : NM_A750_SYSMEM_VPC_ATTR_OFFSET;
    NmEmitStatus st = NM_EMIT_OK;
    if (!already_both_threads) {
        const uint32_t both_threads = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH);
        st = emit_pkt7(CP_THREAD_CONTROL, &both_threads, 1);
        if (st != NM_EMIT_OK) return st;
    }
    const auto r_vpc_sz = VPC_ATTR_BUF_GMEM_SIZE(NM_PM4_CHIP, .vpc_attr_buf_gmem_size = sz);
    const auto r_vpc_base = VPC_ATTR_BUF_GMEM_BASE(NM_PM4_CHIP, .vpc_attr_buf_gmem_base = base);
    const auto r_pc_sz = PC_ATTR_BUF_GMEM_SIZE(NM_PM4_CHIP, .pc_attr_buf_gmem_size = sz);
    const std::pair<uint32_t, uint32_t> bunch[3] = {
        {r_vpc_sz.reg, static_cast<uint32_t>(r_vpc_sz.value)},
        {r_vpc_base.reg, static_cast<uint32_t>(r_vpc_base.value)},
        {r_pc_sz.reg, static_cast<uint32_t>(r_pc_sz.value)},
    };
    st = emit_context_reg_bunch(bunch, 3);
    if (st != NM_EMIT_OK) return st;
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
        state.half_regs > 63u || state.branchstack > kIr3MaxBranchstack) {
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
    const auto sp_update = SP_UPDATE_CNTL(
        NM_PM4_CHIP,
        .cs_state = true,
        .cs_uav = true,
    );
    const auto cs_const_cfg = SP_CS_CONST_CONFIG(
        NM_PM4_CHIP,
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
    const auto cs_vgs = SP_CS_VGS_CNTL(NM_PM4_CHIP, .dword = 0);
    const auto cs_cntl_1 = A6XX_SP_CS_CNTL_1(
        .shared_size = state.shared_size_blocks,
        .constantrammode = ram_mode,
    );
    const auto cs_wge = SP_CS_WGE_CNTL(
        NM_PM4_CHIP,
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
        NM_PM4_CHIP,
        .linearlocalidregid = state.linear_local_id_regid,
        .threadsize = ts,
        .workitemrastorder = state.workitem_rast_tiled
            ? WORKITEMRASTORDER_TILED
            : WORKITEMRASTORDER_LINEAR,
    );
    // Mesa tu_shader.cc:2225,2238 & golden 07_api_boundary__pid2909__sub5.txt:2997 (A-P0.4):
    // always emit SP_PS_WAVE_CNTL = THREAD64 and SP_CS_HYSTERESIS(A7XX, 0) alongside compute pipeline state.
    const auto cs_hysteresis = SP_CS_HYSTERESIS(NM_PM4_CHIP, .dword = 0);
    const auto ps_wave_cs = SP_PS_WAVE_CNTL(
        NM_PM4_CHIP,
        .threadsize = THREAD64,
        .varyings = false,
    );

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
        NmEmitStatus st = close_current_segment(true);
        if (st != NM_EMIT_OK) return st;
    }
    out = std::move(batch_);
    return NM_EMIT_OK;
}

} // namespace nm::pm4
