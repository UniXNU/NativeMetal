// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/chip_gmem.hpp"
#include "native_metal/fence_contract.h"

#include <algorithm>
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

bool fast_submit_end_disabled() {
    static const bool sDisabled = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SUBMIT_END");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

bool fast_static_init_disabled() {
    static const bool sDisabled = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_STATIC_INIT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

bool log_fast_sync_enabled() {
    static const bool sLog = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_FAST_SYNC");
        const bool on = e && e[0] != '\0' && e[0] != '0';
        detail::g_fast_sync_log_active.store(on ? 1u : 0u, std::memory_order_relaxed);
        return on;
    }();
    return sLog;
}

// Value for the CS threadsize fields (SP_CS_CNTL_0 / SP_CS_WGE_CNTL / SP_CS_WIE_CNTL_1). A8XX has
// no double threadsize (a8xx_base supports_double_threadsize = false; dual-wave dispatch replaces
// it), so Turnip always programs THREAD128 there and the wave size comes from SP_PS_WAVE_CNTL =
// THREAD64 (tu_shader.cc tu6_emit_xs / tu6_emit_cs_config).
template <chip CHIP>
constexpr enum a6xx_threadsize cs_threadsize_field(bool thread128) {
    return (CHIP >= A8XX || thread128) ? THREAD128 : THREAD64;
}

bool a750_concurrent_bin_enabled() {
    static const bool sEnabled = []() {
        const char *e = std::getenv("NM_A750_CONCURRENT_BIN");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sEnabled;
}

bool a750_coalesce_sds_enabled() {
    static const bool sEnabled = []() {
        const char *e = std::getenv("NM_A750_COALESCE_SDS_PKT");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return sEnabled;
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
std::atomic<uint64_t> g_fs_d_ind_clean{0};
constexpr size_t kOriginCount = static_cast<size_t>(NmBarrierOrigin::Count);
std::atomic<uint64_t> g_fs_origin_zero[kOriginCount]{};
std::atomic<uint64_t> g_fs_origin_inv7[kOriginCount]{};
const char *const kOriginNames[kOriginCount] = {
    "other", "planner", "seg_split", "seg_cont", "seg_init", "gmem", "sysmem",
    "a2d", "fb_fetch", "mipgen", "ev_sig", "ev_wait", "fence"};

void format_origin_counts(const std::atomic<uint64_t> *counts, char *buf, size_t cap) {
    size_t off = 0;
    buf[0] = '\0';
    for (size_t i = 0; i < kOriginCount && off < cap; ++i) {
        const int n = std::snprintf(buf + off, cap - off, "%s%s=%llu", i ? " " : "", kOriginNames[i],
                                    static_cast<unsigned long long>(counts[i].load(std::memory_order_relaxed)));
        if (n < 0 || static_cast<size_t>(n) >= cap - off) break;
        off += static_cast<size_t>(n);
    }
}

struct FsBarrierHistSlot {
    std::atomic<uint64_t> key{0};
    std::atomic<uint64_t> count{0};
};
constexpr size_t kFsHistSlots = 32;
FsBarrierHistSlot g_fs_hist[kFsHistSlots];

inline void record_fs_hist(uint32_t src, uint32_t dst, uint32_t hints, uint32_t dirty,
                           bool want_ccu, bool want_uche, bool fast_sp) {
    // Pack into 64 bits (nonzero):
    // [0..15]=src, [16..31]=dst, [32..39]=hints, [40..47]=dirty, [48]=ccu, [49]=uche, [50]=fast_sp, [63]=1
    const uint64_t k = (1ULL << 63) |
                       (static_cast<uint64_t>(src & 0xFFFFu)) |
                       (static_cast<uint64_t>(dst & 0xFFFFu) << 16) |
                       (static_cast<uint64_t>(hints & 0xFFu) << 32) |
                       (static_cast<uint64_t>(dirty & 0xFFu) << 40) |
                       (static_cast<uint64_t>(want_ccu ? 1u : 0u) << 48) |
                       (static_cast<uint64_t>(want_uche ? 1u : 0u) << 49) |
                       (static_cast<uint64_t>(fast_sp ? 1u : 0u) << 50);
    for (size_t i = 0; i < kFsHistSlots; ++i) {
        uint64_t cur = g_fs_hist[i].key.load(std::memory_order_relaxed);
        if (cur == k) {
            g_fs_hist[i].count.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        if (cur == 0ULL) {
            if (g_fs_hist[i].key.compare_exchange_strong(cur, k, std::memory_order_relaxed)) {
                g_fs_hist[i].count.fetch_add(1u, std::memory_order_relaxed);
                return;
            }
            if (cur == k) {
                g_fs_hist[i].count.fetch_add(1u, std::memory_order_relaxed);
                return;
            }
        }
    }
}

void dump_fs_hist() {
    struct Row { uint64_t k; uint64_t c; };
    Row rows[kFsHistSlots];
    size_t n = 0;
    for (size_t i = 0; i < kFsHistSlots; ++i) {
        const uint64_t k = g_fs_hist[i].key.load(std::memory_order_relaxed);
        const uint64_t c = g_fs_hist[i].count.load(std::memory_order_relaxed);
        if (k != 0ULL && c != 0ULL) rows[n++] = Row{k, c};
    }
    std::sort(rows, rows + n, [](const Row &a, const Row &b) { return a.c > b.c; });
    const size_t lim = std::min<size_t>(n, 16);
    std::fprintf(stderr, "[NM-V2 pid=%d] FastSync hist(top %zu):", static_cast<int>(::getpid()), lim);
    for (size_t i = 0; i < lim; ++i) {
        const uint64_t k = rows[i].k;
        const uint32_t src = static_cast<uint32_t>(k & 0xFFFFu);
        const uint32_t dst = static_cast<uint32_t>((k >> 16) & 0xFFFFu);
        const uint32_t hints = static_cast<uint32_t>((k >> 32) & 0xFFu);
        const uint32_t dirty = static_cast<uint32_t>((k >> 40) & 0xFFu);
        const uint32_t flags = static_cast<uint32_t>((k >> 48) & 0x7u);
        std::fprintf(stderr, " [%llux s=%x d=%x h=%x dm=%x f=%x]",
                     static_cast<unsigned long long>(rows[i].c), src, dst, hints, dirty, flags);
    }
    std::fprintf(stderr, "\n");
}
} // namespace

namespace detail {
std::atomic<uint8_t> g_fast_sync_log_active{0u};
void count_fast_sync_inv7(NmBarrierOrigin origin) {
    g_fs_origin_inv7[static_cast<size_t>(origin)].fetch_add(1u, std::memory_order_relaxed);
}
} // namespace detail

void fast_sync_origin_counts(uint64_t zero_out[static_cast<size_t>(NmBarrierOrigin::Count)],
                             uint64_t inv7_out[static_cast<size_t>(NmBarrierOrigin::Count)]) {
    (void)log_fast_sync_enabled();
    for (size_t i = 0; i < kOriginCount; ++i) {
        zero_out[i] = g_fs_origin_zero[i].load(std::memory_order_relaxed);
        inv7_out[i] = g_fs_origin_inv7[i].load(std::memory_order_relaxed);
    }
}

IbWriter::IbWriter(IbLimits limits) : limits_(limits) {
    (void)log_fast_sync_enabled();
    if (limits_.max_segments == 0 || limits_.max_segments > NM_MAX_IB_SEGMENTS_PER_SUBMIT) {
        limits_.max_segments = NM_MAX_IB_SEGMENTS_PER_SUBMIT;
    }
    const uint32_t init_words = limits_.skip_reloc_tables
        ? std::min<uint32_t>(limits_.max_dwords_per_ib, 4096u)
        : 4096u;
    if (init_words > 0u) batch_.words.reserve(init_words);
    if (!limits_.skip_reloc_tables) {
        batch_.bo_refs.reserve(64);
        batch_.relocs.reserve(128);
    }
}

void IbWriter::reset_scratch(uint32_t chip_id, uint32_t max_dwords) {
    present_only_ = false;
    limits_ = IbLimits{};
    limits_.chip_id = chip_id;
    limits_.max_dwords_per_ib = max_dwords;
    limits_.max_bo_refs_per_ib = 0u;
    limits_.max_relocs_per_ib = 0u;
    limits_.max_segments = 1u;
    limits_.emit_ib1_preamble = false;
    limits_.skip_reloc_tables = true;
    batch_.words.clear();
    batch_.segments.clear();
    batch_.bo_refs.clear();
    batch_.relocs.clear();
    batch_.fences.clear();
    batch_.ib2_words.clear();
    batch_.ib2_patches.clear();
    if (batch_.words.capacity() < max_dwords) {
        batch_.words.reserve(max_dwords);
    }
    segment_open_ = false;
    hw_3d_init_emitted_ = false;
    ccu_cntl_emitted_ = false;
    sysmem_mrt_dirty_mask_ = 0xFFu;
    sysmem_fast_chain_ = false;
    sysmem_fast_gras_sc_ = 0u;
    concurrent_bin_active_ = false;
    last_vpc_attr_gmem_ = -1;
    in_barrier_emit_ = false;
    barrier_origin_ = NmBarrierOrigin::Other;
    ccu_color_multi_mrt_or_layered_ = false;
    seg_had_cp_reg_to_mem_ = false;
    seg_had_lrz_flush_ = false;
    reset_barrier_state();
    dirty_domains_ = NM_DIRTY_ALL;
    current_segment_ib2_dwords_ = 0u;
    active_pass_id_ = 0u;
    pass_unsplittable_ = false;
    pass_has_color_ = true;
    pass_has_ds_ = true;
    pass_has_uav_writes_ = true;
    compute_state_.valid = false;
    std::memset(gfx_bindless_va_, 0, sizeof(gfx_bindless_va_));
    std::memset(gfx_bindless_tokens_, 0, sizeof(gfx_bindless_tokens_));
    seg_bo_index_.reset();
    break_sds_coalesce();
}

IbWriter::IbWriter(IbLimits limits, SegmentedBatch &&recycled, bool present_only)
    : limits_(limits), batch_(std::move(recycled)), present_only_(present_only) {
    (void)log_fast_sync_enabled();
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

template <chip CHIP>
NmEmitStatus IbWriter::open_segment_for(bool is_continuation) {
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
    ccu_cntl_emitted_ = false;
    sysmem_mrt_dirty_mask_ = 0xFFu;
    sysmem_fast_chain_ = false;
    sysmem_fast_gras_sc_ = 0u;
    concurrent_bin_active_ = false;
    last_vpc_attr_gmem_ = -1;
    ccu_color_multi_mrt_or_layered_ = false;
    seg_had_cp_reg_to_mem_ = false;
    seg_had_lrz_flush_ = false;
    reset_barrier_state();
    current_segment_ib2_dwords_ = 0;
    seg_bo_index_.reset();
    break_sds_coalesce();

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
        NmEmitStatus st;
        {
            BarrierOriginScope origin(*this, NmBarrierOrigin::SegCont);
            st = emit_a740_barrier(false, true, false);
        }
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
                    const auto bl_desc = __SP_CS_BINDLESS_BASE_DESCRIPTOR<CHIP>(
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
                st = emit_reg32(SP_UPDATE_CNTL(CHIP, .cs_bindless = 0xFFu));
                if (st != NM_EMIT_OK) return st;
            }
        }
        bool restored_gfx_bl = false;
        for (uint32_t s = 0; s < 8u; ++s) {
            if (gfx_bindless_va_[s] != 0ULL) {
                if (gfx_bindless_tokens_[s].id != 0ULL) {
                    st = add_bo_ref(gfx_bindless_tokens_[s]);
                    if (st != NM_EMIT_OK) return st;
                }
                const auto bl_desc = __SP_GFX_BINDLESS_BASE_DESCRIPTOR<A7XX>(
                    s, {
                           .desc_size = BINDLESS_DESCRIPTOR_64B,
                           .qword = gfx_bindless_va_[s],
                       });
                st = emit_reg64(bl_desc, 0);
                if (st != NM_EMIT_OK) return st;
                restored_gfx_bl = true;
            }
        }
        if (restored_gfx_bl) {
            batch_.segments.back().flags |= NM_IB_SEG_REQUIRES_STATE_RESTORE;
            st = emit_reg32(SP_UPDATE_CNTL(A7XX, .gfx_bindless = 0xFFu));
            if (st != NM_EMIT_OK) return st;
        }
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::open_segment(bool is_continuation) {
    return NM_CHIP_DISPATCH(*this, open_segment_for, is_continuation);
}

NmEmitStatus IbWriter::close_current_segment(bool emit_post_barrier, bool is_final_segment) {
    if (!segment_open_ || batch_.segments.empty()) {
        return NM_EMIT_OK;
    }
    if (concurrent_bin_active_) {
        // Rendezvous BV and BR cleanly before the segment post-barrier / return to kernel ringbuffer.
        const uint32_t br_disable_cb =
            CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
            CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
        NmEmitStatus st = emit_pkt7(CP_THREAD_CONTROL, &br_disable_cb, 1);
        if (st != NM_EMIT_OK) return st;
        concurrent_bin_active_ = false;
    }
    if (emit_post_barrier && limits_.emit_ib1_preamble && batch_.segments.back().word_count > 0) {
        batch_.segments.back().flags |= NM_IB_SEG_HAS_POST_BARRIER;
        if (is_final_segment && !has_ubwc_coherency_quirk() && fast_sync_enabled() && !fast_submit_end_disabled()) {
            NmEmitStatus st = emit_a740_submit_end_sync();
            if (st != NM_EMIT_OK) return st;
        } else {
            // Mid-batch continuation split, A750, or legacy fallback: flush all dirty CCU color/depth,
            // A7XX blit/resolve, and UCHE cache lines before the next segment/CB opens with
            // ensure_a740_3d_static_init() -> CCU_INVALIDATE_COLOR + CACHE_INVALIDATE7.
            BarrierOriginScope origin(*this, is_final_segment ? NmBarrierOrigin::SegInit
                                                              : NmBarrierOrigin::SegSplit);
            NmEmitStatus st = emit_a740_barrier(true, true, true);
            if (st != NM_EMIT_OK) return st;
        }
    }
    segment_open_ = false;
    break_sds_coalesce();
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::begin_pass(uint32_t pass_id, bool unsplittable) {
    if (pass_id == 0 || active_pass_id_ != 0) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    active_pass_id_ = pass_id;
    pass_unsplittable_ = unsplittable;
    break_sds_coalesce();
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::end_pass(uint32_t pass_id) {
    if (pass_id == 0 || active_pass_id_ != pass_id) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    active_pass_id_ = 0;
    pass_unsplittable_ = false;
    pass_has_color_ = true;
    pass_has_ds_ = true;
    pass_has_uav_writes_ = true;
    break_sds_coalesce();
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::ensure_budget_slow(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                                          uint32_t new_relocs, uint32_t segment_kind_flag,
                                          uint32_t extra_ib2_dwords) {
    const uint64_t extra_ib2_pad = ib2_padded_dwords(extra_ib2_dwords);

    // A single command that cannot even fit into a brand-new segment fails explicitly.
    const uint32_t preamble_ovh = limits_.emit_ib1_preamble ? ib1_preamble_dwords() : 0u;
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
        // Restoration length depends on the live bindless slots. The
        // upper bound can exceed a legal short IB. open_segment checks
        // every store and the post-restore check uses the actual length.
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
    sysmem_mrt_dirty_mask_ = 0xFFu;
    invalidate_sysmem_fast_chain();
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

NmEmitStatus IbWriter::emit_sds_entry(uint32_t group_id, const uint32_t entry[3]) {
    if (group_id >= 32u) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const uint32_t gbit = 1u << group_id;
    const bool can_coalesce =
        a750_coalesce_sds_enabled() &&
        last_sds_hdr_word_ != UINT32_MAX &&
        last_sds_end_word_ == static_cast<uint32_t>(batch_.words.size()) &&
        (last_sds_payload_dwords_ + 3u) <= 96u &&
        (last_sds_gid_mask_ & gbit) == 0u;
    if (can_coalesce) {
        const NmEmitStatus st = claim_ib1_words(3u);
        if (st != NM_EMIT_OK) return st;
        append_claimed_words(entry, 3u);
        last_sds_payload_dwords_ += 3u;
        batch_.words[last_sds_hdr_word_] =
            pm4_pkt7_hdr(static_cast<uint8_t>(CP_SET_DRAW_STATE),
                         static_cast<uint16_t>(last_sds_payload_dwords_));
        last_sds_end_word_ = static_cast<uint32_t>(batch_.words.size());
        last_sds_gid_mask_ |= gbit;
        return NM_EMIT_OK;
    }
    const uint32_t hdr_idx = static_cast<uint32_t>(batch_.words.size());
    const NmEmitStatus st = claim_ib1_words(4u);
    if (st != NM_EMIT_OK) return st;
    batch_.words.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(CP_SET_DRAW_STATE), 3u));
    append_claimed_words(entry, 3u);
    if (a750_coalesce_sds_enabled()) {
        last_sds_hdr_word_ = hdr_idx;
        last_sds_end_word_ = static_cast<uint32_t>(batch_.words.size());
        last_sds_payload_dwords_ = 3u;
        last_sds_gid_mask_ = gbit;
    } else {
        break_sds_coalesce();
    }
    return NM_EMIT_OK;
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
    return emit_sds_entry(group_id, payload);
}

NmEmitStatus IbWriter::emit_draw_state_group_placeholder(uint32_t group_id, uint32_t dwords,
                                                         bool binning, bool gmem, bool sysmem,
                                                         uint32_t *out_va_word_offset) {
    if (group_id >= 32u || dwords == 0u || dwords > 0xFFFFu || !out_va_word_offset) {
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
            .binning = binning,
            .gmem = gmem,
            .sysmem = sysmem,
            .group_id = group_id).value),
        0u,
        0u,
    };
    NmEmitStatus st = emit_sds_entry(group_id, payload);
    if (st != NM_EMIT_OK) return st;
    // Entry layout at tail: [w0, va_lo, va_hi] -> va_lo is always at word_count() - 2.
    *out_va_word_offset = word_count() - 2u;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_disable_draw_state_group(uint32_t group_id) {
    if (group_id >= 32u) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const uint32_t dis_ds[3] = {
        static_cast<uint32_t>(CP_SET_DRAW_STATE__0(
            0, .count = 0, .disable = true, .disable_all_groups = false, .group_id = group_id).value),
        0u,
        0u,
    };
    return emit_sds_entry(group_id, dis_ds);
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

NmEmitStatus IbWriter::add_ib2_in_ib2_sds_patch(uint32_t dst_ib2_word_offset,
                                                uint32_t target_ib2_word_offset,
                                                uint32_t target_dwords) {
    if (!segment_open_ || batch_.segments.empty() || target_dwords == 0u || target_dwords > 0xFFFFu ||
        (dst_ib2_word_offset & 0x80000000u) != 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmPm4Ib2Patch p{};
    p.segment_index = batch_.segments.back().ib_index;
    p.ib1_word_offset = 0x80000000u | dst_ib2_word_offset;
    p.ib2_word_offset = target_ib2_word_offset;
    p.ib2_word_count = target_dwords;
    batch_.ib2_patches.push_back(p);
    return NM_EMIT_OK;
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

void IbWriter::set_graphics_bindless(uint32_t slot, uint64_t va, const NmResourceToken &token) {
    if (slot < 8u) {
        gfx_bindless_va_[slot] = va;
        gfx_bindless_tokens_[slot] = token;
    }
}

// `emit_pkt7` and `emit_raw_words` are inlined in `ib_writer.hpp` so constant opcodes fold at compile time.

NmEmitStatus IbWriter::emit_context_reg_bunch(const std::pair<uint32_t, uint32_t> *reg_vals, size_t count) {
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
    break_sds_coalesce();
    const size_t base = batch_.words.size();
    batch_.words.resize(base + total_dwords);
    uint32_t *dst = batch_.words.data() + base;
    *dst++ = hdr;
    for (size_t i = 0; i < count; ++i) {
        *dst++ = reg_vals[i].first;
        *dst++ = reg_vals[i].second;
    }
    seg.word_count += total_dwords;
    last_pkt_was_wfi_ = false;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_context_reg_bunch(const std::vector<std::pair<uint32_t, uint32_t>> &reg_vals) {
    return emit_context_reg_bunch(reg_vals.data(), reg_vals.size());
}



NmEmitStatus IbWriter::emit_a750_bv_wait_for_br(bool force) {
    if (!concurrent_bin_active_) {
        return NM_EMIT_OK;
    }
    if (!force && barrier_bv_wait_for_br_done_) {
        return NM_EMIT_OK;
    }
    struct ScopedBarrierEmit {
        bool &flag;
        explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = false; }
    } scoped_guard(in_barrier_emit_);
    // Exact Mesa Turnip tu_emit_cache_flush (tu_cmd_buffer.cc:518-558):
    // uses CP_WAIT_REG_MEM(POLL_ON_CHIP) on BV (never CP_WAIT_TIMESTAMP on BV waiting for BR,
    // which deadlocks A7XX SQE preemption firmware).
    constexpr uint32_t kOnchipBvTimestamp = 1u; // TU_ONCHIP_CB_BV_TIMESTAMP
    constexpr uint32_t kOnchipBarrier     = 4u; // TU_ONCHIP_BARRIER
    const uint32_t thr_both = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH);
    const uint32_t thr_bv   = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BV);
    const uint32_t thr_br   = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR);
    NmEmitStatus st = emit_pkt7(CP_THREAD_CONTROL, &thr_both, 1);
    if (st != NM_EMIT_OK) return st;
    const uint32_t mod_ts =
        CP_MODIFY_TIMESTAMP_0_ADD(1u) |
        CP_MODIFY_TIMESTAMP_0_OP(MODIFY_TIMESTAMP_ADD_LOCAL);
    st = emit_pkt7(CP_MODIFY_TIMESTAMP, &mod_ts, 1);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_THREAD_CONTROL, &thr_bv, 1);
    if (st != NM_EMIT_OK) return st;
    const uint32_t write_bv_ts[2] = {
        static_cast<uint32_t>(CP_EVENT_WRITE7_0(
            .event = DUMMY_EVENT,
            .write_src = EV_WRITE_TIMESTAMP_SUM,
            .write_dst = EV_DST_ONCHIP).value) |
            CP_EVENT_WRITE7_0_WRITE_ENABLED,
        kOnchipBvTimestamp,
    };
    st = emit_pkt7(CP_EVENT_WRITE7, write_bv_ts, 2);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_THREAD_CONTROL, &thr_br, 1);
    if (st != NM_EMIT_OK) return st;
    const uint32_t wait_bv_ts[3] = {
        CP_WAIT_TIMESTAMP_0_WAIT_DST(TS_WAIT_ONCHIP) |
            CP_WAIT_TIMESTAMP_0_WAIT_VALUE_SRC(TS_WAIT_GE_TIMESTAMP_SUM),
        kOnchipBvTimestamp,
        0u,
    };
    st = emit_pkt7(CP_WAIT_TIMESTAMP, wait_bv_ts, 3);
    if (st != NM_EMIT_OK) return st;
    const uint32_t ev_onchip_32 =
        static_cast<uint32_t>(CP_EVENT_WRITE7_0(
            .event = DUMMY_EVENT,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_ONCHIP).value) |
        CP_EVENT_WRITE7_0_WRITE_ENABLED;
    const uint32_t set_bar_1[4] = {ev_onchip_32, kOnchipBarrier, 0u, 1u};
    st = emit_pkt7(CP_EVENT_WRITE7, set_bar_1, 4);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_THREAD_CONTROL, &thr_bv, 1);
    if (st != NM_EMIT_OK) return st;
    const uint32_t wait_bar_1[6] = {
        CP_WAIT_REG_MEM_0_FUNCTION(WRITE_EQ) | CP_WAIT_REG_MEM_0_POLL(POLL_ON_CHIP),
        kOnchipBarrier,
        0u,
        CP_WAIT_REG_MEM_3_REF(1u),
        CP_WAIT_REG_MEM_4_MASK(~0u),
        CP_WAIT_REG_MEM_5_DELAY_LOOP_CYCLES(0u),
    };
    st = emit_pkt7(CP_WAIT_REG_MEM, wait_bar_1, 6);
    if (st != NM_EMIT_OK) return st;
    const uint32_t set_bar_0[4] = {ev_onchip_32, kOnchipBarrier, 0u, 0u};
    st = emit_pkt7(CP_EVENT_WRITE7, set_bar_0, 4);
    if (st != NM_EMIT_OK) return st;
    const uint32_t wait_bar_0[6] = {
        CP_WAIT_REG_MEM_0_FUNCTION(WRITE_EQ) | CP_WAIT_REG_MEM_0_POLL(POLL_ON_CHIP),
        kOnchipBarrier,
        0u,
        CP_WAIT_REG_MEM_3_REF(0u),
        CP_WAIT_REG_MEM_4_MASK(~0u),
        CP_WAIT_REG_MEM_5_DELAY_LOOP_CYCLES(0u),
    };
    st = emit_pkt7(CP_WAIT_REG_MEM, wait_bar_0, 6);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_THREAD_CONTROL, &thr_br, 1);
    if (st != NM_EMIT_OK) return st;
    barrier_bv_wait_for_br_done_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::maybe_emit_bv_wait_for_br(uint32_t dst_stages) {
    if (!concurrent_bin_active_ || in_pass()) {
        return NM_EMIT_OK;
    }
    const bool dst_affects_bv =
        (dst_stages == 0u) ||
        ((dst_stages & (NM_STAGE_VERTEX | NM_STAGE_ALL_COMMANDS)) != 0u);
    if (!dst_affects_bv) {
        return NM_EMIT_OK;
    }
    return emit_a750_bv_wait_for_br(false);
}

bool IbWriter::fast_sync_enabled() const {
    if (fast_sync_disabled()) return false;
    if (is_a8xx()) {
        static const bool sA8xxFastSync = []() {
            const char *e = std::getenv("NATIVE_METAL_A8XX_FAST_SYNC");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        return sA8xxFastSync;
    }
    return true;
}

NmEmitStatus IbWriter::emit_a740_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu) {
    return emit_a740_barrier_ex(flush_writes, invalidate_reads, clean_ccu, 0u, 0u, 0u);
}

NmEmitStatus IbWriter::emit_a740_uche_coherent_barrier() {
    if (!fast_sync_enabled()) {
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
            dump_fs_hist();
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

NmEmitStatus IbWriter::emit_a740_cp_blit_pre_sync() {
    if (barrier_wfi_done_ && (dirty_domains_ & NM_DIRTY_CP_MEM_WRITE) == 0u) {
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
    return emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
}

NmEmitStatus IbWriter::emit_a740_cp_blit_post_sync() {
    struct ScopedBarrierEmit {
        bool &flag;
        bool prev;
        explicit ScopedBarrierEmit(bool &f) : flag(f), prev(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = prev; }
    } scoped_guard(in_barrier_emit_);
    NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    // Adreno 750 requires CACHE_CLEAN before CACHE_INVALIDATE7 whenever L2 UCHE is dirty.
    st = emit_a740_safe_uche_invalidate();
    in_barrier_emit_ = true;
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    dirty_domains_ &= ~NM_DIRTY_CP_MEM_WRITE;
    barrier_uche_invalidated_ = true;
    barrier_cche_invalidated_ = true;
    barrier_wfi_done_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_sysmem_pre_color_clear_sync() {
    // Because Fast Path B (COLOR_OUTPUT -> COLOR_OUTPUT) can leave dirty 3D CCU Color lines
    // resident across consecutive SYSMEM passes, clean & invalidate CCU Color before an A2D
    // CP_BLIT color clear whenever NM_DIRTY_CCU_COLOR is set so prior 3D CCU lines can never
    // evict and clobber the freshly cleared surface. Zero extra events when CCU Color is clean.
    if ((dirty_domains_ & NM_DIRTY_CCU_COLOR) == 0u) {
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
    static const bool sSplitAllBarriersPreColor = []() {
        const char *e = getenv("NATIVE_METAL_SPLIT_ALL_BARRIERS");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    NmEmitStatus st = emit_ev(CCU_CLEAN_COLOR);
    if (st != NM_EMIT_OK) return st;
    if (sSplitAllBarriersPreColor || is_a750()) {
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_ev(CCU_INVALIDATE_COLOR);
    if (st != NM_EMIT_OK) return st;
    // A750 now drains before the invalidate (above); A8XX keeps the order validated on Adreno 830.
    if (is_a8xx() && !sSplitAllBarriersPreColor) {
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    dirty_domains_ &= ~NM_DIRTY_CCU_COLOR;
    ccu_color_multi_mrt_or_layered_ = false;
    barrier_color_ccu_flushed_ = true;
    barrier_color_ccu_invalidated_ = true;
    if (barrier_depth_ccu_invalidated_) {
        barrier_ccu_invalidated_ = true;
    }
    barrier_uche_invalidated_ = false;
    barrier_wfi_done_ = true;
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
    static const bool sSplitAllBarriersPreDs = []() {
        const char *e = getenv("NATIVE_METAL_SPLIT_ALL_BARRIERS");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    NmEmitStatus st = emit_ev(CCU_CLEAN_DEPTH);
    if (st != NM_EMIT_OK) return st;
    if (sSplitAllBarriersPreDs || is_a750()) {
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_ev(CCU_INVALIDATE_DEPTH);
    if (st != NM_EMIT_OK) return st;
    if (is_a8xx() && !sSplitAllBarriersPreDs) {
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    dirty_domains_ &= ~NM_DIRTY_CCU_DEPTH;
    barrier_depth_ccu_invalidated_ = true;
    barrier_uche_invalidated_ = false;
    barrier_wfi_done_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_sysmem_clear_sync(bool color_cleared, bool ds_cleared) {
    static const bool sDisableFastClearSync = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_FAST_CLEAR_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (sDisableFastClearSync || !fast_sync_enabled()) {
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
    }
    static const bool sSplitAllBarriersClr = []() {
        const char *e = getenv("NATIVE_METAL_SPLIT_ALL_BARRIERS");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const bool split_clr_sync = sSplitAllBarriersClr || is_a750();
    if (split_clr_sync) {
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    if (ds_cleared) {
        st = emit_ev(CCU_INVALIDATE_DEPTH);
        if (st != NM_EMIT_OK) return st;
    }
    if (color_cleared) {
        st = emit_ev(CCU_INVALIDATE_COLOR);
        if (st != NM_EMIT_OK) return st;
    }
    if (is_a8xx() && !split_clr_sync) {
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    dirty_domains_ &= ~(NM_DIRTY_CCU_COLOR | NM_DIRTY_BLIT_CACHE);
    ccu_color_multi_mrt_or_layered_ = false;
    if (ds_cleared) {
        dirty_domains_ &= ~NM_DIRTY_CCU_DEPTH;
        barrier_depth_ccu_invalidated_ = true;
    }
    if (color_cleared) {
        barrier_color_ccu_invalidated_ = true;
    }
    if (barrier_color_ccu_invalidated_ && barrier_depth_ccu_invalidated_) {
        barrier_ccu_invalidated_ = true;
    }
    // Keep barrier_uche_invalidated_ = false so a subsequent TPL1 read of a clear-only pass
    // still invalidates stale UCHE lines on the next read barrier.
    barrier_uche_invalidated_ = false;
    barrier_wfi_done_ = true;
    return NM_EMIT_OK;
}

void IbWriter::mark_a2d_clear_dirty(bool color_cleared, bool ds_cleared) {
    dirty_domains_ |= NM_DIRTY_BLIT_CACHE;
    if (color_cleared) {
        dirty_domains_ |= NM_DIRTY_CCU_COLOR;
        barrier_color_ccu_invalidated_ = false;
    }
    if (ds_cleared) {
        dirty_domains_ |= NM_DIRTY_CCU_DEPTH;
        barrier_depth_ccu_invalidated_ = false;
    }
    barrier_wfi_done_ = false;
    barrier_ccu_flushed_ = false;
    barrier_color_ccu_flushed_ = false;
    barrier_ccu_invalidated_ = false;
    barrier_uche_invalidated_ = false;
}

NmEmitStatus IbWriter::emit_a750_pre_generic_clear_sync(bool color_cleared, bool ds_cleared) {
    // Mesa Turnip tu_clear_blit.cc:4467-4470, 5221-5234:
    // A750 generic clear (BLIT_EVENT_CLEAR in CLEAR_MODE_SYSMEM) bypasses CCU, so any dirty
    // or stale lines in the cleared CCU partition(s) must be cleaned + invalidated beforehand.
    const bool need_clean_c = color_cleared && ((dirty_domains_ & NM_DIRTY_CCU_COLOR) != 0u);
    const bool need_clean_d = ds_cleared && ((dirty_domains_ & NM_DIRTY_CCU_DEPTH) != 0u);
    const bool need_inv_c = color_cleared && (!barrier_color_ccu_invalidated_ || need_clean_c);
    const bool need_inv_d = ds_cleared && (!barrier_depth_ccu_invalidated_ || need_clean_d);
    if (!need_clean_c && !need_clean_d && !need_inv_c && !need_inv_d && barrier_wfi_done_) {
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
    static const bool sSplitAllBarriersGenClr = []() {
        const char *e = getenv("NATIVE_METAL_SPLIT_ALL_BARRIERS");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    NmEmitStatus st = NM_EMIT_OK;
    if (need_clean_c) {
        st = emit_ev(CCU_CLEAN_COLOR);
        if (st != NM_EMIT_OK) return st;
    }
    if (need_clean_d) {
        st = emit_ev(CCU_CLEAN_DEPTH);
        if (st != NM_EMIT_OK) return st;
    }
    const bool did_clean = need_clean_c || need_clean_d;
    const bool did_inv = need_inv_c || need_inv_d;
    if ((sSplitAllBarriersGenClr || is_a750()) && did_clean && did_inv) {
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    if (need_inv_c) {
        st = emit_ev(CCU_INVALIDATE_COLOR);
        if (st != NM_EMIT_OK) return st;
    }
    if (need_inv_d) {
        st = emit_ev(CCU_INVALIDATE_DEPTH);
        if (st != NM_EMIT_OK) return st;
    }
    if (did_clean && !((sSplitAllBarriersGenClr || is_a750()) && did_inv)) {
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    if (need_clean_c) {
        dirty_domains_ &= ~NM_DIRTY_CCU_COLOR;
        ccu_color_multi_mrt_or_layered_ = false;
        barrier_color_ccu_flushed_ = true;
    }
    if (need_clean_d) {
        dirty_domains_ &= ~NM_DIRTY_CCU_DEPTH;
    }
    if (need_inv_c) barrier_color_ccu_invalidated_ = true;
    if (need_inv_d) barrier_depth_ccu_invalidated_ = true;
    if (barrier_color_ccu_invalidated_ && barrier_depth_ccu_invalidated_) {
        barrier_ccu_invalidated_ = true;
    }
    if (did_clean) {
        barrier_uche_invalidated_ = false;
    }
    barrier_wfi_done_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a750_generic_clear_event(bool end_resolve_group) {
    struct ScopedBarrierEmit {
        bool &flag;
        explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = false; }
    } scoped_guard(in_barrier_emit_);
    const auto ev0 = CP_EVENT_WRITE7_0(
        .event = end_resolve_group ? CCU_END_RESOLVE_GROUP : CCU_RESOLVE,
        .write_src = EV_WRITE_USER_32B,
        .write_dst = EV_DST_RAM,
    );
    const uint32_t w0 = static_cast<uint32_t>(ev0.value);
    NmEmitStatus st = emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    if (st != NM_EMIT_OK) return st;
    dirty_domains_ |= NM_DIRTY_BLIT_CACHE;
    barrier_wfi_done_ = false;
    barrier_ccu_flushed_ = false;
    barrier_uche_invalidated_ = false;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a750_post_generic_clear_sync() {
    // Mesa Turnip tu_clear_blit.cc:4482-4486:
    // A750 generic clear (BLIT_EVENT_CLEAR in CLEAR_MODE_SYSMEM) executes in the resolve engine
    // bypassing CCU. Emit CCU_RESOLVE_CLEAN + CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE before
    // subsequent SYSMEM 3D draws (which render through CCU) or display scanout so an in-flight
    // resolve-engine clear can never race against CCU evictions and overwrite top scanlines.
    struct ScopedBarrierEmit {
        bool &flag;
        explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
        ~ScopedBarrierEmit() { flag = false; }
    } scoped_guard(in_barrier_emit_);
    const auto ev0 = CP_EVENT_WRITE7_0(
        .event = CCU_RESOLVE_CLEAN,
        .write_src = EV_WRITE_USER_32B,
        .write_dst = EV_DST_RAM,
    );
    const uint32_t w0 = static_cast<uint32_t>(ev0.value);
    NmEmitStatus st = emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    dirty_domains_ &= ~NM_DIRTY_BLIT_CACHE;
    barrier_wfi_done_ = true;
    barrier_uche_invalidated_ = false;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_barrier_ex(bool flush_writes, bool invalidate_reads, bool clean_ccu,
                                            uint32_t src_stages, uint32_t dst_stages,
                                            uint32_t resource_hints) {
    const bool fast_sync = fast_sync_enabled();
    const uint64_t b_idx = g_fs_barriers.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (log_fast_sync_enabled()) {
        constexpr uint32_t kDiagSpStages = NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT;
        if (src_stages == 0u || dst_stages == 0u) {
            g_fs_d_zero_stg.fetch_add(1u, std::memory_order_relaxed);
            g_fs_origin_zero[static_cast<size_t>(barrier_origin_)].fetch_add(1u, std::memory_order_relaxed);
        } else if ((src_stages & ~kDiagSpStages) == 0u) {
            if ((dst_stages & ~kDiagSpStages) != 0u) {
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
            char zsrc[384];
            char inv7src[384];
            format_origin_counts(g_fs_origin_zero, zsrc, sizeof(zsrc));
            format_origin_counts(g_fs_origin_inv7, inv7src, sizeof(inv7src));
            std::fprintf(stderr,
                         "[NM-V2 pid=%d] FastSync active: barriers=%llu cs_buf_only=%llu wfi_saved=%llu ccu_saved=%llu "
                         "| zero=%llu cs_tex=%llu cs_ubwc=%llu cs_nonsp=%llu noncs=%llu | uche_clean=%llu(zero=%llu,cs_tex=%llu,ind=%llu) | zsrc %s | inv7src %s\n",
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
                         static_cast<unsigned long long>(g_fs_d_ind_clean.load(std::memory_order_relaxed)),
                         zsrc, inv7src);
            dump_fs_hist();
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

    // Fast Path A (Mesa tu_cmd_buffer.cc:5863-5923, 6056-6128): Compute/SP -> SP
    // Unified resource_hints bitmask:
    //   bit 0 (1u):   texture/image/heap
    //   bit 1 (2u):   UBWC4 layout
    //   bit 2 (4u):   standalone buffer-only
    //   bit 3 (8u):   heap/aliased
    //   bit 4 (16u):  cs_scope_hint == 2 (A750 local)
    //   bit 5 (32u):  pure_tex_no_cche (A750 local)
    //   bit 6 (64u):  INDIRECT_READ (CACHE_CLEAN-only on indirect CS)
    //   bit 7 (128u): is_explicit_untracked (untracked explicit memoryBarrierWithScope)
    static const bool sDisableCsTexUche = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_CS_TEX_UCHE");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sDisableShaderUcheFastSync = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_SHADER_UCHE_FAST_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sDisableUbwcUcheCoherent = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_UBWC_UCHE_COHERENT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sDisableIndirectCleanOnly = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_INDIRECT_CLEAN_ONLY");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sDisableA740CacheCleanOnly = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_A740_CACHE_CLEAN_ONLY");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sDisableHazardSpFastSync = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_HAZARD_SP_FAST_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    constexpr uint32_t kSpUcheStages = NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT;
    const bool sp_buffer_stages =
        (sDisableShaderUcheFastSync
             ? (src_stages == NM_STAGE_COMPUTE)
             : (src_stages != 0u && ((src_stages & ~kSpUcheStages) == 0u))) &&
        dst_stages != 0u &&
        ((dst_stages & ~kSpUcheStages) == 0u);
    const bool dirty_ccu_or_blit =
        (dirty_domains_ &
         (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH | NM_DIRTY_BLIT_CACHE | NM_DIRTY_CP_MEM_WRITE)) != 0u;
    const bool dirty_non_buf = dirty_ccu_or_blit || ((dirty_domains_ & NM_DIRTY_IMAGE_WRITE) != 0u);
    const bool is_indirect_read = (resource_hints & 64u) != 0u;
    const bool is_explicit_untracked = (resource_hints & 128u) != 0u;
    const bool allow_a740_ubwc_uche = !has_ubwc_coherency_quirk() && !sDisableUbwcUcheCoherent;
    const bool ubwc_ok = ((resource_hints & 2u) == 0u) || allow_a740_ubwc_uche;
    const bool ccu_ok_for_sp =
        !dirty_ccu_or_blit ||
        (!sDisableHazardSpFastSync && !is_explicit_untracked &&
         (dirty_domains_ & NM_DIRTY_CP_MEM_WRITE) == 0u);
    const bool heap_ok_for_sp = has_ubwc_coherency_quirk() ? !dirty_ccu_or_blit : ccu_ok_for_sp;
    // A830 keeps the texture fast path it already had (CCU check only); A750 takes upstream's rule.
    const bool tex_ccu_ok_for_sp = is_a750() ? !dirty_ccu_or_blit : ccu_ok_for_sp;
    const bool cs_to_cs_buf =
        fast_sync &&
        sp_buffer_stages &&
        !is_indirect_read &&
        ((dirty_domains_ & NM_DIRTY_CP_MEM_WRITE) == 0u) &&
        ubwc_ok &&
        ((((resource_hints & 1u) == 0u) &&
          (((resource_hints & 4u) != 0u) ||
           (((resource_hints & 8u) != 0u) &&
            heap_ok_for_sp && (!dirty_non_buf || allow_a740_ubwc_uche)) ||
           (((resource_hints & 16u) != 0u) && !dirty_non_buf))) ||
         (!sDisableCsTexUche &&
          ((((resource_hints & 1u) != 0u) && ((resource_hints & 8u) == 0u) && tex_ccu_ok_for_sp) ||
           (!is_a750() && heap_ok_for_sp && ((resource_hints & 8u) != 0u)))));
    if (cs_to_cs_buf) {
        if (log_fast_sync_enabled()) {
            record_fs_hist(src_stages, dst_stages, resource_hints, dirty_domains_, false, false, true);
        }
        g_fs_cs_buf_only.fetch_add(1u, std::memory_order_relaxed);
        g_fs_wfi_saved.fetch_add(1u, std::memory_order_relaxed);
        g_fs_ccu_saved.fetch_add(1u, std::memory_order_relaxed);
        // Pure standalone non-UBWC, non-buffer texture CS->SP barriers (bit 5 set, no buffer/heap
        // bits 2/3/4): textures are NEVER read through Adreno's Constant Cache (CCHE), only via
        // TP L1 -> UCHE L2, so WFI alone ensures coherency without flushing CCHE!
        const bool pure_tex_no_cche =
            !is_explicit_untracked &&
            ((resource_hints & 32u) != 0u) && ((resource_hints & (4u | 8u | 16u)) == 0u);
        if (barrier_wfi_done_ && (pure_tex_no_cche || barrier_cche_invalidated_)) {
            return maybe_emit_bv_wait_for_br(dst_stages);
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
        if (!pure_tex_no_cche && !barrier_cche_invalidated_) {
            // Mesa Turnip tu_cmd_buffer.cc:405-406: WFI -> CP_CCHE_INVALIDATE only (no second WFI).
            NmEmitStatus st = emit_pkt7(CP_CCHE_INVALIDATE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            barrier_cche_invalidated_ = true;
        }
        return maybe_emit_bv_wait_for_br(dst_stages);
    }

    static const bool sDisableFastCcuBarrier = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_FAST_CCU_BARRIER");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const bool fast_ccu = fast_sync && !sDisableFastCcuBarrier;
    const uint32_t kCcuStages = NM_STAGE_COLOR_OUTPUT | NM_STAGE_DEPTH_STENCIL;
    const uint32_t kShaderStages = NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT;
    const bool src_has_shader = (src_stages == 0u) || ((src_stages & kShaderStages) != 0u);
    const bool src_has_non_ccu_color = (src_stages == 0u) || ((src_stages & ~NM_STAGE_COLOR_OUTPUT) != 0u);
    const bool src_has_non_ccu_depth = (src_stages == 0u) || ((src_stages & ~NM_STAGE_DEPTH_STENCIL) != 0u);
    const bool dst_has_non_ccu = (dst_stages == 0u) || ((dst_stages & ~kCcuStages) != 0u);
    const bool dst_has_non_ccu_color = (dst_stages == 0u) || ((dst_stages & ~NM_STAGE_COLOR_OUTPUT) != 0u);
    const bool dst_has_non_ccu_depth = (dst_stages == 0u) || ((dst_stages & ~NM_STAGE_DEPTH_STENCIL) != 0u);

    // Fast Path B (Mesa tu_cmd_buffer.cc:5863-5950): Exact same-domain CCU -> CCU
    // (Color->Color or Depth->Depth across consecutive SYSMEM passes sharing the same CCU
    // partition). Never elide clean/invalidate on cross-domain or merged CCU transitions
    // (DEPTH->COLOR, COLOR->DEPTH, COLOR|DEPTH->COLOR, COLOR|DEPTH->COLOR|DEPTH), and bypass
    // when NM_DIRTY_BLIT_CACHE is set (e.g. deferred A2D clear-only pass).
    const bool is_heap_aliased = (resource_hints & 8u) != 0u;
    const bool color_multi_mrt_incoherent =
        (!has_concurrent_resolve() && src_stages == NM_STAGE_COLOR_OUTPUT && dst_stages == NM_STAGE_COLOR_OUTPUT &&
         ccu_color_multi_mrt_or_layered_);
    if (fast_ccu && !is_heap_aliased && src_stages != 0u && src_stages == dst_stages &&
        ((src_stages == NM_STAGE_COLOR_OUTPUT && !color_multi_mrt_incoherent) ||
         src_stages == NM_STAGE_DEPTH_STENCIL) &&
        (!has_ubwc_coherency_quirk() || (dirty_domains_ & NM_DIRTY_BLIT_CACHE) == 0u)) {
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

    // Determine whether this barrier needs CCU color/depth invalidation BEFORE deciding CCU cleans,
    // so Clean-before-Invalidate protection always flushes any dirty CCU partition before invalidating
    // it (e.g. SYSMEM Color RT A -> Compute/Blit B -> SYSMEM Color C where dst_has_non_ccu == false).
    // Gated by clean_ccu so mid-GMEM-tile barriers (clean_ccu=false) never invalidate GMEM CCU.
    const bool dst_wants_ccu_color =
        (dst_stages == 0u) || ((dst_stages & (NM_STAGE_COLOR_OUTPUT | NM_STAGE_BLIT)) != 0u);
    const bool dst_wants_ccu_depth =
        (dst_stages == 0u) || ((dst_stages & (NM_STAGE_DEPTH_STENCIL | NM_STAGE_BLIT)) != 0u);
    const bool blit_dirty_for_inv = has_ubwc_coherency_quirk() && has_dirty_blit;
    const bool ccu_inv_color_needed =
        invalidate_reads && clean_ccu &&
        (fast_ccu
             ? (dst_wants_ccu_color &&
                (src_has_non_ccu_color || color_multi_mrt_incoherent || blit_dirty_for_inv || is_heap_aliased))
             : (eff_clean_ccu && has_dirty_ccu_color));
    const bool ccu_inv_depth_needed =
        invalidate_reads && clean_ccu &&
        (fast_ccu
             ? (dst_wants_ccu_depth &&
                (src_has_non_ccu_depth || blit_dirty_for_inv || is_heap_aliased || (dst_stages & NM_STAGE_BLIT) != 0u))
             : (eff_clean_ccu && has_dirty_ccu_depth));

    // Coalesce redundant back-to-back barriers when no GPU memory/draw/dispatch/blit work
    // has been emitted since the previous barrier satisfied the requested clean/invalidate phases.
    // Enforce hardware Clean-before-Invalidate invariants symmetrically for Color, Depth, and Blit:
    //  1. Never emit CCU_INVALIDATE_COLOR/DEPTH while that partition has dirty uncleaned lines.
    //  2. Always emit CCU_RESOLVE_CLEAN on BLIT -> COLOR/DEPTH (even when dst_has_non_ccu == false)
    //     or before CCU invalidation while blit cache is dirty, and clean CCU Color on
    //     BLIT -> DEPTH_STENCIL (since A2D CP_BLIT writes depth through CCU Color).
    //  3. Clean source partition on cross-CCU Depth <-> Color (including merged COLOR|DEPTH) transitions.
    const bool want_ccu_clean_color =
        eff_clean_ccu && has_dirty_ccu_color && !barrier_ccu_flushed_ &&
        (!fast_ccu ||
         is_explicit_untracked ||
         color_multi_mrt_incoherent ||
         (dst_has_non_ccu_color &&
          (src_stages == 0u || (src_stages & (NM_STAGE_COLOR_OUTPUT | NM_STAGE_BLIT)) != 0u)) ||
         ccu_inv_color_needed ||
         (ccu_inv_depth_needed && (src_stages == 0u || (src_stages & NM_STAGE_BLIT) != 0u)));
    const bool want_ccu_clean_depth =
        eff_clean_ccu && has_dirty_ccu_depth && !barrier_ccu_flushed_ &&
        (!fast_ccu ||
         is_explicit_untracked ||
         (dst_has_non_ccu_depth &&
          (src_stages == 0u || (src_stages & (NM_STAGE_DEPTH_STENCIL | NM_STAGE_BLIT)) != 0u)) ||
         ccu_inv_depth_needed);
    const bool want_ccu_clean_blit =
        eff_clean_ccu && has_dirty_blit && !barrier_ccu_flushed_ &&
        (!fast_ccu ||
         is_explicit_untracked ||
         (has_ubwc_coherency_quirk()
              ? (src_stages == 0u || dst_has_non_ccu || (src_stages & NM_STAGE_BLIT) != 0u)
              : (dst_has_non_ccu_color && (src_stages == 0u || (src_stages & NM_STAGE_BLIT) != 0u))) ||
         ccu_inv_color_needed ||
         (ccu_inv_depth_needed && (src_stages == 0u || (src_stages & NM_STAGE_BLIT) != 0u)));
    const bool want_ccu_clean = want_ccu_clean_color || want_ccu_clean_depth || want_ccu_clean_blit;
    // Mesa tu_cmd_buffer.cc:10298 ubwc_coherency_quirk: CACHE_CLEAN ONLY when a shader stage
    // (or generic src_stages==0) actually dirtied UCHE/storage images AND either:
    //  (a) a non-SP consumer (CCU/Blit/CP/Host/unknown) or UBWC texture needs UCHE writes in DRAM, or
    //  (b) a CCU/CP-mem clean is about to trigger CACHE_INVALIDATE7 while UCHE has dirty lines.
    // All safe SP->SP UCHE-coherent barriers are already handled by Fast Path A above (with its
    // A750 `heap_ok_for_sp`, `ubwc_ok`, `is_explicit_untracked`, and `sp_buffer_stages` guards);
    // never re-bypass those guards here after Fast Path A intentionally rejected the barrier.
    const bool has_dirty_uche =
        (dirty_domains_ & (NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE)) != 0u;
    // SP-only barrier without CCU work: WFI (+ CCHE invalidate). Upstream dropped this path for
    // A750 in v425-v469; A8XX keeps it as validated on Adreno 830.
    const bool has_dirty_cp_mem = (dirty_domains_ & NM_DIRTY_CP_MEM_WRITE) != 0u;
    const bool dst_has_non_sp =
        (dst_stages == 0u) || ((dst_stages & ~kShaderStages) != 0u);
    const bool sp_only_no_ccu_barrier =
        is_a8xx() && fast_ccu && !exact_dirty_domains_disabled() &&
        !is_indirect_read &&
        !want_ccu_clean && !has_dirty_cp_mem && !dst_has_non_sp &&
        ((resource_hints & 2u) == 0u);
    if (sp_only_no_ccu_barrier) {
        if (log_fast_sync_enabled()) {
            record_fs_hist(src_stages, dst_stages, resource_hints, dirty_domains_, false, false, true);
        }
        g_fs_cs_buf_only.fetch_add(1u, std::memory_order_relaxed);
        g_fs_wfi_saved.fetch_add(1u, std::memory_order_relaxed);
        g_fs_ccu_saved.fetch_add(1u, std::memory_order_relaxed);
        // Pure standalone non-UBWC, non-buffer texture CS->SP barriers (bit 5 set, no buffer/heap
        // bits 2/3/4): textures are NEVER read through Adreno's Constant Cache (CCHE), only via
        // TP L1 -> UCHE L2, so WFI alone ensures coherency without flushing CCHE!
        const bool pure_tex_no_cche =
            !is_explicit_untracked &&
            ((resource_hints & 32u) != 0u) && ((resource_hints & (4u | 8u | 16u)) == 0u);
        if (barrier_wfi_done_ && (pure_tex_no_cche || barrier_cche_invalidated_)) {
            return maybe_emit_bv_wait_for_br(dst_stages);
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
        if (!pure_tex_no_cche && !barrier_cche_invalidated_) {
            // Mesa Turnip tu_cmd_buffer.cc:405-406: WFI -> CP_CCHE_INVALIDATE only (no second WFI).
            NmEmitStatus st = emit_pkt7(CP_CCHE_INVALIDATE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            barrier_cche_invalidated_ = true;
        }
        return maybe_emit_bv_wait_for_br(dst_stages);
    }
    const bool uche_inv_needed = invalidate_reads && (!fast_ccu || dst_has_non_ccu);
    const bool want_uche_clean =
        !barrier_uche_flushed_ &&
        ((flush_writes &&
          (!fast_sync ||
           (fast_ccu
                ? ((src_has_shader || (has_ubwc_coherency_quirk() && want_ccu_clean)) &&
                   (has_dirty_uche || (exact_dirty_domains_disabled() && ((resource_hints & 1u) != 0u))))
                : (has_dirty_uche || (exact_dirty_domains_disabled() && ((resource_hints & 1u) != 0u)))))) ||
         (has_ubwc_coherency_quirk() && uche_inv_needed && has_dirty_uche));
    if (log_fast_sync_enabled()) {
        record_fs_hist(src_stages, dst_stages, resource_hints, dirty_domains_, want_ccu_clean, want_uche_clean, false);
    }
    const bool did_clean = want_ccu_clean || want_uche_clean;
    // Mesa tu_cmd_buffer.cc:5925: CCU_INVALIDATE ONLY when destination writes/reads via CCU
    // after a non-CCU producer or cross-CCU partition switch, NEVER when FRAGMENT samples RTs!
    // Mesa tu_cmd_buffer.cc:6097,6225 & freedreno_gpu_event.h:113: CP_EXEC_CS_INDIRECT reads
    // indirect_buffer directly from DDR (TU_ACCESS_SYSMEM_READ), requiring CACHE_CLEAN (0x31)
    // + WFI only — NEVER CACHE_INVALIDATE7 or CCU_INVALIDATE (keeps 2 MiB L2 UCHE hot!).
    const bool indirect_read_only =
        fast_sync && !sDisableIndirectCleanOnly && is_indirect_read;
    const bool want_ccu_inv_color = ccu_inv_color_needed && (did_clean || !barrier_ccu_invalidated_);
    const bool want_ccu_inv_depth = ccu_inv_depth_needed && (did_clean || !barrier_ccu_invalidated_);
    const bool want_ccu_inv = !indirect_read_only && (want_ccu_inv_color || want_ccu_inv_depth);
    const bool want_uche_inv =
        !indirect_read_only &&
        (uche_inv_needed || (has_ubwc_coherency_quirk() && want_uche_clean)) &&
        (did_clean || !barrier_uche_invalidated_);
    if (!did_clean && !want_ccu_inv && !want_uche_inv && barrier_wfi_done_) {
        return maybe_emit_bv_wait_for_br(dst_stages);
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
    const bool a740_clean_only =
        fast_sync && !has_ubwc_coherency_quirk() && !sDisableA740CacheCleanOnly &&
        (dirty_domains_ & NM_DIRTY_CP_MEM_WRITE) == 0u;
    if (want_uche_clean) {
        if (!emitted_resolve_clean && has_dirty_blit && (!fast_ccu || src_stages == 0u)) {
            NmEmitStatus st = emit_ev(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            emitted_resolve_clean = true;
        }
        if (log_fast_sync_enabled()) {
            g_fs_d_uche_clean.fetch_add(1u, std::memory_order_relaxed);
            if (indirect_read_only) {
                g_fs_d_ind_clean.fetch_add(1u, std::memory_order_relaxed);
            } else if (src_stages == 0u || dst_stages == 0u) {
                g_fs_d_uche_clean_zero.fetch_add(1u, std::memory_order_relaxed);
            } else if ((src_stages & ~kShaderStages) == 0u &&
                       (dst_stages & ~kShaderStages) == 0u &&
                       (resource_hints & 2u) == 0u && (resource_hints & 1u) != 0u) {
                g_fs_d_uche_clean_cs_tex.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        if (has_ubwc_coherency_quirk() || indirect_read_only || a740_clean_only) {
            // Mesa freedreno_gpu_event.h:113 (A7XX): FD_CACHE_CLEAN -> CACHE_CLEAN (0x31),
            // writing dirty UCHE lines back to DDR without invalidating L2 UCHE.
            NmEmitStatus st = emit_ev(CACHE_CLEAN);
            if (st != NM_EMIT_OK) return st;
        } else {
            NmEmitStatus st = emit_ev(CACHE_FLUSH7);
            if (st != NM_EMIT_OK) return st;
        }
    }

    const bool need_inv = want_ccu_inv || want_uche_inv;
    if (fast_sync) {
        // Match Mesa Turnip tu6_emit_flushes (tu_cmd_buffer.cc:374-416):
        // coalesce cleans + invalidates behind a single WMW+WFI, while keeping the split
        // WMW+WFI on A750 when BOTH CACHE_CLEAN and CACHE_INVALIDATE7 are emitted (avoids
        // the A750 heavy-compute PC_DCALL/HLSQ hang on SNL) or when NATIVE_METAL_SPLIT_ALL_BARRIERS=1.
        static const bool sSplitAllBarriers = []() {
            const char *e = getenv("NATIVE_METAL_SPLIT_ALL_BARRIERS");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        // v455: On A750, whenever the SAME cache domain is both cleaned and invalidated
        // (CCU_CLEAN_COLOR+CCU_INVALIDATE_COLOR, CCU_CLEAN_DEPTH+CCU_INVALIDATE_DEPTH,
        // CCU_RESOLVE_CLEAN+CCU_INVALIDATE_*, or CACHE_CLEAN+CACHE_INVALIDATE7), strictly
        // separate Clean from Invalidate with CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE so
        // invalidation can never discard dirty 16x4 cache lines before writeback completes.
        // Cross-domain COLOR_OUTPUT -> FRAGMENT (CCU_CLEAN_COLOR + CACHE_INVALIDATE7 only)
        // stays single-WFI for zero game/benchmark overhead.
        const bool same_cache_clean_inv =
            ((want_ccu_clean_color || want_ccu_clean_blit) && want_ccu_inv_color) ||
            ((want_ccu_clean_depth || want_ccu_clean_blit) && want_ccu_inv_depth) ||
            (want_uche_clean && want_uche_inv);
        const bool split_clean_inv =
            sSplitAllBarriers
                ? (did_clean && need_inv)
                : is_a750() ? same_cache_clean_inv
                            : (is_a8xx() && want_uche_clean && want_uche_inv);  // A830 as validated
        if (split_clean_inv) {
            NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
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
            if (did_clean && !split_clean_inv) {
                g_fs_wfi_saved.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        NmEmitStatus st = NM_EMIT_OK;
        if (!split_clean_inv) {
            st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        // Mesa tu_cmd_buffer.cc:415-416: When CP PFP/ME will read GPU-written memory
        // (CP_DRAW_INDIRECT_MULTI / CP_EXEC_CS_INDIRECT / SS6_INDIRECT -> ALL_COMMANDS or
        // generic dst_stages==0), emit CP_WAIT_FOR_ME strictly after WFI so PFP never
        // prefetches stale indirect counts before CACHE_CLEAN reaches DRAM.
        if (did_clean &&
            (dst_stages == 0u || (dst_stages & (NM_STAGE_ALL_COMMANDS | NM_STAGE_TOP_OF_PIPE)) != 0u)) {
            st = emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        if (want_ccu_clean_color) {
            dirty_domains_ &= ~NM_DIRTY_CCU_COLOR;
            ccu_color_multi_mrt_or_layered_ = false;
            barrier_color_ccu_flushed_ = true;
        }
        if (want_ccu_clean_depth) dirty_domains_ &= ~NM_DIRTY_CCU_DEPTH;
        if (want_ccu_clean_blit || emitted_resolve_clean) dirty_domains_ &= ~NM_DIRTY_BLIT_CACHE;
        if (want_ccu_clean &&
            (dirty_domains_ & (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH | NM_DIRTY_BLIT_CACHE)) == 0u) {
            barrier_ccu_flushed_ = true;
        }
        if (want_uche_clean) {
            barrier_uche_flushed_ = true;
            dirty_domains_ &= ~(NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE);
            if (want_uche_inv || (!indirect_read_only && !has_ubwc_coherency_quirk() && !a740_clean_only)) {
                dirty_domains_ &= ~NM_DIRTY_CP_MEM_WRITE;
            }
        }
        if (want_uche_inv) {
            dirty_domains_ &= ~NM_DIRTY_CP_MEM_WRITE;
        }
        if (want_ccu_inv_color) barrier_color_ccu_invalidated_ = true;
        if (want_ccu_inv_depth) barrier_depth_ccu_invalidated_ = true;
        barrier_ccu_invalidated_ =
            (barrier_color_ccu_invalidated_ && barrier_depth_ccu_invalidated_)
                ? true
                : (did_clean ? false : barrier_ccu_invalidated_);
        barrier_uche_invalidated_ = want_uche_inv ? true : (did_clean ? false : barrier_uche_invalidated_);
        barrier_cche_invalidated_ = want_uche_inv ? true : (did_clean ? false : barrier_cche_invalidated_);
        barrier_wfi_done_ = true;
        return maybe_emit_bv_wait_for_br(dst_stages);
    }

    // Legacy fallback path (NATIVE_METAL_DISABLE_FAST_SYNC=1): double-WFI clean-then-invalidate.
    if (did_clean) {
        NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        if (want_ccu_clean) {
            barrier_ccu_flushed_ = true;
            if (want_ccu_clean_color) barrier_color_ccu_flushed_ = true;
        }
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
        return maybe_emit_bv_wait_for_br(dst_stages);
    }

    if (!did_clean) {
        NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        barrier_wfi_done_ = true;
        return maybe_emit_bv_wait_for_br(dst_stages);
    }
    return maybe_emit_bv_wait_for_br(dst_stages);
}

NmEmitStatus IbWriter::emit_a740_fb_fetch_barrier() {
    BarrierOriginScope origin(*this, NmBarrierOrigin::FbFetch);
    // SYSMEM RB-color -> TPL1 framebuffer-fetch barrier (Mesa tu_cmd_buffer.cc:374-418, 10283-10310):
    // Unified A740+A750 slim 1-WFI path when FastSync is enabled:
    //   1. Dirty-gated coalescing: skip entirely when no color/blit/UCHE/CP-mem writes are dirty,
    //      UCHE is already invalidated, and the GPU is idle.
    //   2. Clean Color CCU (+ conditional CCU_RESOLVE_CLEAN only on NM_DIRTY_BLIT_CACHE and
    //      CACHE_CLEAN only when has_dirty_uche()).
    //   3. Invalidate UCHE/TPL1 (CACHE_INVALIDATE7) WITHOUT CCU_INVALIDATE_COLOR so RB stays
    //      coherent with its own 3 MiB Color CCU across repeated intra-pass FB-fetch draws.
    //   4. Coalesce behind a single CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE, preserving the split
    //      clean/invalidate boundary when NATIVE_METAL_SPLIT_ALL_BARRIERS=1 or (has_ubwc_coherency_quirk() && clean_uche).
    // When FastSync is disabled, keep the conservative legacy split double-WFI sequence.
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

    if (fast_sync_enabled()) {
        const bool clean_color = (dirty_domains_ & NM_DIRTY_CCU_COLOR) != 0u;
        const bool clean_blit = (dirty_domains_ & NM_DIRTY_BLIT_CACHE) != 0u;
        const bool clean_uche = has_dirty_uche();
        const bool need_cp_mem = (dirty_domains_ & NM_DIRTY_CP_MEM_WRITE) != 0u;
        const bool need_clean = clean_color || clean_blit || clean_uche;
        const bool need_uche_inv = need_clean || need_cp_mem || !barrier_uche_invalidated_;
        if (!need_clean && !need_uche_inv && barrier_wfi_done_) {
            return NM_EMIT_OK;
        }

        static const bool sSplitAllBarriers = []() {
            const char *e = getenv("NATIVE_METAL_SPLIT_ALL_BARRIERS");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        const bool split_clean_inv =
            need_clean && need_uche_inv && (sSplitAllBarriers || (has_ubwc_coherency_quirk() && clean_uche));

        NmEmitStatus st = NM_EMIT_OK;
        if (clean_color) {
            st = emit_ev(CCU_CLEAN_COLOR);
            if (st != NM_EMIT_OK) return st;
        }
        if (clean_blit) {
            st = emit_ev(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
        }
        if (clean_uche) {
            st = emit_ev(CACHE_CLEAN);
            if (st != NM_EMIT_OK) return st;
        }
        if (split_clean_inv) {
            st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
            st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        if (need_uche_inv) {
            st = emit_ev(CACHE_INVALIDATE7);
            if (st != NM_EMIT_OK) return st;
        }
        if ((need_clean || need_cp_mem) && !split_clean_inv) {
            st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
            if (st != NM_EMIT_OK) return st;
        }
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;

        if (clean_color) {
            dirty_domains_ &= ~NM_DIRTY_CCU_COLOR;
            ccu_color_multi_mrt_or_layered_ = false;
            barrier_color_ccu_flushed_ = true;
        }
        if (clean_blit) dirty_domains_ &= ~NM_DIRTY_BLIT_CACHE;
        if (clean_uche) {
            dirty_domains_ &= ~(NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE | NM_DIRTY_CP_MEM_WRITE);
            barrier_uche_flushed_ = true;
        } else {
            dirty_domains_ &= ~NM_DIRTY_CP_MEM_WRITE;
        }
        if ((dirty_domains_ & (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH | NM_DIRTY_BLIT_CACHE)) == 0u) {
            barrier_ccu_flushed_ = true;
        }
        if (need_uche_inv) {
            barrier_uche_invalidated_ = true;
            barrier_cche_invalidated_ = true;
        }
        barrier_wfi_done_ = true;
        return NM_EMIT_OK;
    }

    NmEmitStatus st = emit_ev(CCU_CLEAN_COLOR);
    if (st != NM_EMIT_OK) return st;
    st = emit_ev(CCU_RESOLVE_CLEAN);
    if (st != NM_EMIT_OK) return st;
    if (has_ubwc_coherency_quirk()) {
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
    dirty_domains_ &= ~(NM_DIRTY_CCU_COLOR | NM_DIRTY_BLIT_CACHE | NM_DIRTY_CP_MEM_WRITE);
    ccu_color_multi_mrt_or_layered_ = false;
    if (has_ubwc_coherency_quirk()) {
        dirty_domains_ &= ~(NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE);
        barrier_uche_flushed_ = true;
    }
    barrier_color_ccu_flushed_ = true;
    barrier_uche_invalidated_ = true;
    barrier_cche_invalidated_ = true;
    barrier_wfi_done_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_safe_uche_invalidate() {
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
    if (has_ubwc_coherency_quirk() && has_dirty_uche()) {
        NmEmitStatus st = emit_ev(CACHE_CLEAN);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        dirty_domains_ &= ~(NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE);
        barrier_uche_flushed_ = true;
    }
    NmEmitStatus st = emit_ev(CACHE_INVALIDATE7);
    if (st != NM_EMIT_OK) return st;
    dirty_domains_ &= ~NM_DIRTY_CP_MEM_WRITE;
    barrier_uche_invalidated_ = true;
    barrier_cche_invalidated_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a740_gmem_fb_fetch_barrier() {
    // OPT-NM1: On-chip GMEM RB -> TPL1/UCHE framebuffer-fetch coherency barrier
    // (Mesa tu_cmd_buffer.cc:5908-5960, 6182-6215): RB writes GMEM directly through CCU in GMEM
    // mode, so TPL1 reading TILE6_2 @ GMEM_BASE needs only CCU_RESOLVE_CLEAN + WFI + UCHE
    // invalidate + WFI (zero DDR flush!). Emitting CCU_RESOLVE_CLEAN right before the existing
    // WFI ensures any cleared/loaded GMEM pixels untouched by subpass 0 are visible to TPL1 even
    // when emit_gmem_tile_begin skips its redundant pre-subpass-0 WFI (restoring concurrent tile
    // resolve/unresolve overlap on Adreno 750).
    // Use emit_a740_safe_uche_invalidate() so if a GMEM fragment shader dirtied L2 UCHE via UAVs,
    // A750 cleans UCHE before CACHE_INVALIDATE7 rather than discarding dirty UAV lines.
    static const bool sSplitAllBarriersFb = []() {
        const char *e = getenv("NATIVE_METAL_SPLIT_ALL_BARRIERS");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sNoSubpassFence = []() {
        const char *e = getenv("NM_A750_NO_SUBPASS_FENCE");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (has_subpass_fence() && !has_dirty_uche() && !sSplitAllBarriersFb) {
        if (!sNoSubpassFence) {
            // Upstream Mesa Turnip (b3068ad7f0, a7xx_gen3 has_subpass_fence=true,
            // subpass_fence_cleans_resolve=true): on Adreno 750 in GMEM mode, a single
            // CP_EVENT_WRITE7(SUBPASS_FENCE) (0x35) performs:
            //   1. GMEM-only UCHE invalidation (keeps all 1 MiB UCHE L2 textures/UBOs HOT across tiles!),
            //   2. Slice-local RB->FS wait (eliminates 54x/85x full-GPU CP_WAIT_FOR_IDLE stalls!),
            //   3. Implicit CCU_RESOLVE_CLEAN for any untouched cleared/loaded GMEM pixels.
            // Do NOT mark full UCHE/CCHE invalidated or global WFI done so non-FB barriers stay exact.
            struct ScopedBarrierEmit {
                bool &flag;
                explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
                ~ScopedBarrierEmit() { flag = false; }
            } scoped_guard(in_barrier_emit_);
            const auto ev_sf = CP_EVENT_WRITE7_0(
                .event = SUBPASS_FENCE,
                .write_src = EV_WRITE_USER_32B,
                .write_dst = EV_DST_RAM,
            );
            const uint32_t w_sf = static_cast<uint32_t>(ev_sf.value);
            return emit_pkt7(CP_EVENT_WRITE7, &w_sf, 1);
        }
        // Mesa Turnip tu6_emit_flushes (tu_cmd_buffer.cc:386-414): when no UAV lines are dirty
        // in UCHE, CACHE_INVALIDATE7 + CCU_RESOLVE_CLEAN share a SINGLE CP_WAIT_FOR_IDLE across
        // every GMEM FB-fetch tile (halving mid-tile pipeline drains on 85-tile deferred passes!).
        struct ScopedBarrierEmit {
            bool &flag;
            explicit ScopedBarrierEmit(bool &f) : flag(f) { flag = true; }
            ~ScopedBarrierEmit() { flag = false; }
        } scoped_guard(in_barrier_emit_);
        const auto ev_inv = CP_EVENT_WRITE7_0(
            .event = CACHE_INVALIDATE7,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w_inv = static_cast<uint32_t>(ev_inv.value);
        NmEmitStatus st = emit_pkt7(CP_EVENT_WRITE7, &w_inv, 1);
        if (st != NM_EMIT_OK) return st;
        const auto ev0 = CP_EVENT_WRITE7_0(
            .event = CCU_RESOLVE_CLEAN,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ev0.value);
        st = emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        dirty_domains_ &= ~NM_DIRTY_CP_MEM_WRITE;
        barrier_uche_invalidated_ = true;
        barrier_cche_invalidated_ = true;
        barrier_wfi_done_ = true;
        return NM_EMIT_OK;
    }
    const auto ev0 = CP_EVENT_WRITE7_0(
        .event = CCU_RESOLVE_CLEAN,
        .write_src = EV_WRITE_USER_32B,
        .write_dst = EV_DST_RAM,
    );
    const uint32_t w0 = static_cast<uint32_t>(ev0.value);
    NmEmitStatus st = emit_pkt7(CP_EVENT_WRITE7, &w0, 1);
    if (st != NM_EMIT_OK) return st;
    st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    st = emit_a740_safe_uche_invalidate();
    if (st != NM_EMIT_OK) return st;
    return emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
}

NmEmitStatus IbWriter::emit_a740_submit_end_sync() {
    BarrierOriginScope origin(*this, NmBarrierOrigin::SegInit);
    // Pairs with UniXNU NativeAdrenoRing::emitFramedFence (CCU_INVALIDATE_DEPTH +
    // CCU_INVALIDATE_COLOR + BV CACHE_CLEAN + BR WAIT_TS + BR CACHE_CLEAN(0x31)+IRQ):
    // 1. Clean any dirty CCU Color/Depth/Blit lines + WMW + WFI strictly BEFORE kernel
    //    epilogue's CCU_INVALIDATE_DEPTH/COLOR discards CCU lines.
    // 2. Drain any pending CP_MEM_WRITE/CP_MEMCPY/CP_REG_TO_MEM/LRZ_FLUSH before fence IRQ.
    // 3. Emit ZERO CACHE_FLUSH7 / CACHE_INVALIDATE7 / CCU_INVALIDATE_* (and ZERO packets on
    //    pure-compute submits!) — kernel epilogue CACHE_CLEAN (0x31) drains UCHE in-order!
    const bool dirty_ccu_color = ((dirty_domains_ & NM_DIRTY_CCU_COLOR) != 0u) && !barrier_ccu_flushed_;
    const bool dirty_ccu_depth = ((dirty_domains_ & NM_DIRTY_CCU_DEPTH) != 0u) && !barrier_ccu_flushed_;
    const bool dirty_blit = ((dirty_domains_ & NM_DIRTY_BLIT_CACHE) != 0u) && !barrier_ccu_flushed_;
    const bool need_ccu_clean = dirty_ccu_color || dirty_ccu_depth || dirty_blit;
    const bool need_cp_wait = ((dirty_domains_ & NM_DIRTY_CP_MEM_WRITE) != 0u) || seg_had_cp_reg_to_mem_;
    const bool need_lrz_wfi = seg_had_lrz_flush_ && !barrier_wfi_done_;

    if (!need_ccu_clean && !need_cp_wait && !need_lrz_wfi) {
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

    if (need_ccu_clean) {
        if (dirty_ccu_color) {
            NmEmitStatus st = emit_ev(CCU_CLEAN_COLOR);
            if (st != NM_EMIT_OK) return st;
        }
        if (dirty_ccu_depth) {
            NmEmitStatus st = emit_ev(CCU_CLEAN_DEPTH);
            if (st != NM_EMIT_OK) return st;
        }
        if (dirty_blit) {
            NmEmitStatus st = emit_ev(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
        }
        NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        dirty_domains_ &= ~(NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH |
                            NM_DIRTY_BLIT_CACHE | NM_DIRTY_CP_MEM_WRITE);
        ccu_color_multi_mrt_or_layered_ = false;
        seg_had_cp_reg_to_mem_ = false;
        seg_had_lrz_flush_ = false;
        barrier_ccu_flushed_ = true;
        barrier_wfi_done_ = true;
        return NM_EMIT_OK;
    }

    if (need_cp_wait) {
        NmEmitStatus st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        dirty_domains_ &= ~NM_DIRTY_CP_MEM_WRITE;
        seg_had_cp_reg_to_mem_ = false;
    }
    if (need_lrz_wfi) {
        NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
        seg_had_lrz_flush_ = false;
        barrier_wfi_done_ = true;
    }
    return NM_EMIT_OK;
}

template <chip CHIP>
NmEmitStatus IbWriter::ensure_a740_3d_static_init_for() {
    BarrierOriginScope origin(*this, NmBarrierOrigin::SegInit);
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
    //    On A740 segment 0 (non-continuation), UniXNU NativeAdrenoRing prologue ALREADY ran
    //    CACHE_FLUSH7 + CACHE_INVALIDATE7 + WFI and the preceding ring epilogue ALREADY ran
    //    CCU_INVALIDATE_DEPTH + CCU_INVALIDATE_COLOR, so skip those 4 redundant packets + first
    //    WFI while keeping LRZ_CACHE_INVALIDATE + SP_UPDATE_CNTL + single WFI!
    const bool fast_prologue =
        CHIP == A7XX && !is_a750() && !present_only_ && fast_sync_enabled() && !fast_static_init_disabled() &&
        (batch_.segments.size() == 1u);
    NmEmitStatus st = NM_EMIT_OK;
    if (!fast_prologue) {
        st = emit_ev7(CCU_INVALIDATE_COLOR);
        if (st != NM_EMIT_OK) return st;
        st = emit_ev7(CCU_INVALIDATE_DEPTH);
        if (st != NM_EMIT_OK) return st;
    }
    st = emit_ev7(LRZ_CACHE_INVALIDATE);
    if (st != NM_EMIT_OK) return st;
    if (!fast_prologue) {
        st = emit_ev7(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
        if (st != NM_EMIT_OK) return st;
    }
    dirty_domains_ = 0u;
    ccu_color_multi_mrt_or_layered_ = false;
    seg_had_cp_reg_to_mem_ = false;
    seg_had_lrz_flush_ = false;
    barrier_color_ccu_invalidated_ = true;
    barrier_depth_ccu_invalidated_ = true;
    barrier_ccu_invalidated_ = true;

    if (present_only_) {
        // Same cache invalidations, WFI and final BR selection as a normal
        // IB1. The next batch owns its own complete state initialization.
        const uint32_t br = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                            CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
        return emit_pkt7(CP_THREAD_CONTROL, &br, 1);
    }
    st = emit_reg32(SP_UPDATE_CNTL(
        CHIP,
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
    if (fast_prologue) {
        barrier_ccu_invalidated_ = true;
        barrier_uche_invalidated_ = true;
        barrier_cche_invalidated_ = true;
        barrier_wfi_done_ = true;
    }

    // 2.-4. Per-generation static register tables.
    if constexpr (CHIP >= A8XX) {
        st = emit_a8xx_static_regs();
    } else {
        st = emit_a7xx_static_regs();
    }
    if (st != NM_EMIT_OK) return st;
    const bool a750 = is_a750();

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
    if (a750) {
        const auto ccu_sys = RB_CCU_CACHE_CNTL(
            CHIP,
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

    // After shared BOTH-thread static init completes:
    // - On Adreno 750/830 with a double-buffered VSC BO (>= 82 MiB) and NM_A750_CONCURRENT_BIN != 0,
    //   arm Hardware Concurrent Binning (BV + BR) with BR_OFFSET = 2, initialize shared on-chip
    //   barrier slot 4 to 0 while paused, then enter BR WITHOUT CONCURRENT_BIN_DISABLE!
    // - Otherwise switch to BR-only with CONCURRENT_BIN_DISABLE (Mesa tu_cmd_buffer.cc:2536).
    const bool enable_cb =
        (a750 || is_a8xx()) && a750_concurrent_bin_enabled() &&
        limits_.vsc_bo_va != 0ULL &&
        limits_.vsc_bo_bytes >= NM_A750_VSC_CB_MIN_BO_BYTES;
    if (enable_cb) {
        const uint32_t set_off[2] = {
            CP_BV_BR_COUNT_OPS_0_OP(PIPE_SET_BR_OFFSET),
            2u,
        };
        st = emit_pkt7(CP_BV_BR_COUNT_OPS, set_off, 2);
        if (st != NM_EMIT_OK) return st;
        const uint32_t br_pause =
            CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
            CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
        st = emit_pkt7(CP_THREAD_CONTROL, &br_pause, 1);
        if (st != NM_EMIT_OK) return st;
        constexpr uint32_t kOnchipBarrier = 4u;
        const uint32_t init_bar[4] = {
            static_cast<uint32_t>(CP_EVENT_WRITE7_0(
                .event = DUMMY_EVENT,
                .write_src = EV_WRITE_USER_32B,
                .write_dst = EV_DST_ONCHIP).value) |
                CP_EVENT_WRITE7_0_WRITE_ENABLED,
            kOnchipBarrier,
            0u,
            0u,
        };
        st = emit_pkt7(CP_EVENT_WRITE7, init_bar, 4);
        if (st != NM_EMIT_OK) return st;
        const uint32_t wait_bar[6] = {
            CP_WAIT_REG_MEM_0_FUNCTION(WRITE_EQ) | CP_WAIT_REG_MEM_0_POLL(POLL_ON_CHIP),
            kOnchipBarrier,
            0u,
            CP_WAIT_REG_MEM_3_REF(0u),
            CP_WAIT_REG_MEM_4_MASK(~0u),
            CP_WAIT_REG_MEM_5_DELAY_LOOP_CYCLES(0u),
        };
        st = emit_pkt7(CP_WAIT_REG_MEM, wait_bar, 6);
        if (st != NM_EMIT_OK) return st;
        const uint32_t br_cb = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR);
        st = emit_pkt7(CP_THREAD_CONTROL, &br_cb, 1);
        if (st != NM_EMIT_OK) return st;
        concurrent_bin_active_ = true;
        barrier_bv_wait_for_br_done_ = true;
    } else {
        const uint32_t br_only =
            CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
            CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
        st = emit_pkt7(CP_THREAD_CONTROL, &br_only, 1);
        if (st != NM_EMIT_OK) return st;
        concurrent_bin_active_ = false;
    }

    hw_3d_init_emitted_ = true;
    ccu_cntl_emitted_ = true;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::ensure_a740_3d_static_init() {
    return NM_CHIP_DISPATCH(*this, ensure_a740_3d_static_init_for);
}

NmEmitStatus IbWriter::emit_a7xx_static_regs() {
    constexpr chip CHIP = A7XX;
    NmEmitStatus st = NM_EMIT_OK;

    // 2. Adreno 740 (0x43050a01) / Adreno 750 (0x43051401) static non-context & magic registers
    //    via PKT4 IMMEDIATELY after WFI (Mesa freedreno_devices.py FD740 / FD750 raw_magic_regs).
    const bool a750 = is_a750();
    static const uint32_t sA750UcheWays = []() -> uint32_t {
        const char *e = getenv("NM_A750_UCHE_CACHE_WAYS");
        if (!e || !e[0]) return 0x00800000u; // Stock OPD2404 KGSL gen7_9_1 (1u << 23)
        return static_cast<uint32_t>(strtoul(e, nullptr, 0));
    }();
    const struct fd_reg_pair static_pkt4[] = {
        RB_CCU_CNTL(
            CHIP,
            .concurrent_resolve_mode = CONCURRENT_RESOLVE_MODE_2,
            .concurrent_unresolve_mode = CONCURRENT_UNRESOLVE_MODE_FULL,
        ),
        UCHE_CACHE_WAYS(CHIP, .dword = a750 ? sA750UcheWays : 0x00040004u),
        A6XX_TPL1_DBG_ECO_CNTL(.linear_mipmap_fallback_in_blocks = true, .dword = 0x11100000u),
        // Preserve 0x000c0700 (TP_UBWC_FLAG_HINT | bit 19) on Adreno 750 so TPL1
        // and BLIT_OP_SCALE match RB_CMP_DBG_ECO_CNTL bit 19 when decoding UBWC 4.0 flag buffers.
        A6XX_TPL1_DBG_ECO_CNTL1(.dword = a750 ? 0x000c0700u : 0x00000724u),
        A6XX_SP_CHICKEN_BITS(.eolm_enable = true, .dword = a750 ? 0x10000400u : 0x10001400u),
        SP_CHICKEN_BITS_1(CHIP, .dword = a750 ? 0x00400000u : 0x00400400u),
        SP_CHICKEN_BITS_2(CHIP, .dword = a750 ? 0x00431800u : 0x00430800u),
        SP_CHICKEN_BITS_3(CHIP, .dword = a750 ? 0x00800000u : 0u),
        SP_HLSQ_DBG_ECO_CNTL(CHIP, .dword = 0u),
        A6XX_SP_DBG_ECO_CNTL(.dword = 0x10000000u),
        PC_MODE_CNTL(CHIP, .dword = a750 ? 0x00003f1fu : 0x00001f1fu),
        PC_DBG_ECO_CNTL(CHIP, .dword = 0x00100000u),
        PC_UNKNOWN_9E24(CHIP, .dword = a750 ? 0x01585600u : 0x21585600u),
        VFD_DBG_ECO_CNTL(CHIP, .dword = 0x00008000u),
        SP_ISDB_CNTL(CHIP, .dword = 0u),
        SP_UNKNOWN_AE6A(CHIP, .dword = 0u),
        SP_HLSQ_TIMEOUT_THRESHOLD_DP(CHIP, .dword = 0x00000080u),
        SP_HLSQ_DBG_ECO_CNTL_1(CHIP, .dword = 0u),
        A6XX_SP_NC_MODE_CNTL_2(.dword = 0u),
        A6XX_SP_PERFCTR_SHADER_MASK(.dword = 0x3fu),
        GRAS_DBG_ECO_CNTL(CHIP, .dword = 0x00004800u),
        A6XX_RB_DBG_ECO_CNTL(.dword = a750 ? 0x00000001u : 0u),
        A6XX_RB_RBP_CNTL(.dword = 0u),
        RB_CCU_DBG_ECO_CNTL(CHIP, .dword = a750 ? 0x02082000u : 0x02080000u),
        RB_UNKNOWN_8E09(CHIP, .dword = 0x7u),
        RB_UNKNOWN_8E79(CHIP, .dword = 0u),
        VPC_DBG_ECO_CNTL(CHIP, .dword = 0x02000000u),
        VPC_LB_MODE_CNTL(CHIP, .dword = 0u),
        PC_CONTEXT_SWITCH_GFX_PREEMPTION_MODE(CHIP, .dword = 0u),
        GRAS_SC_SCREEN_SCISSOR_CNTL(CHIP, .dword = 0u),
        GRAS_ROTATION_CNTL(CHIP, .dword = 0u),
        GRAS_BIN_FOVEAT(CHIP, .dword = 0u),
        RB_BIN_FOVEAT(CHIP, .dword = 0u),
        RB_A2D_DEST_BUFFER_ARRAY_PITCH(CHIP, .dword = 0u),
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
        st = emit_reg32(VPC_FLATSHADE_MODE_CNTL(CHIP, .dword = 1u));
        if (st != NM_EMIT_OK) return st;
        st = emit_reg32(SP_PS_OUTPUT_CONST_CNTL(CHIP, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
        st = emit_reg32(SP_PS_OUTPUT_CONST_MASK(CHIP, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
    }

    const uint32_t sp_0ce2_zero6[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    st = emit_pkt4(REG_A7XX_SP_UNKNOWN_0CE2, sp_0ce2_zero6, 6);
    if (st != NM_EMIT_OK) return st;

    const uint32_t bicubic_weights[5] = {
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 0, .dword = 0x00000000u).value),
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 1, .dword = 0x3fe05ff4u).value),
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 2, .dword = 0x3fa0ebeeu).value),
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 3, .dword = 0x3f5193edu).value),
        static_cast<uint32_t>(TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 4, .dword = 0x3f0243f0u).value),
    };
    st = emit_pkt4(TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 0, .dword = 0u).reg, bicubic_weights, 5);
    if (st != NM_EMIT_OK) return st;

    // 4. Adreno 740 static registers via PKT4 (matching Mesa tu6_init_static_regs & golden
    //    Turnip captures; avoids emitting PKT4-only mode/cntl regs inside CP_CONTEXT_REG_BUNCH).
    const struct fd_reg_pair static_ctx[] = {
        SP_HLSQ_MODE_CNTL(CHIP, .dword = 0u),
        SP_UNKNOWN_AB01(CHIP, .dword = 0u),
        SP_UNKNOWN_AB22(CHIP, .dword = 0u),
        SP_UNKNOWN_B310(CHIP, .dword = 0u),
        SP_GFX_USIZE(CHIP, .dword = 0u),
        A6XX_SP_UNKNOWN_A9A8(.dword = 0u),
        A6XX_SP_MODE_CNTL(.constant_demotion_enable = true, .isammode = ISAMMODE_GL),
        A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true),
        A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS),
        TPL1_MODE_CNTL(
            CHIP,
            .isammode = ISAMMODE_GL,
            .texcoordroundmode = COORD_TRUNCATE,
            .arraycoordroundmode = COORD_TRUNCATE,
            .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
            .destdatatypeoverride = true,
        ),
        A6XX_TPL1_PS_ROTATION_CNTL(.dword = 0u),
        A6XX_TPL1_PS_SWIZZLE_CNTL(.dword = 0u),
        A6XX_RB_MODE_CNTL(.dword = 0x00000010u),
        GRAS_MODE_CNTL(CHIP, .dword = 0x2u),
        A6XX_RB_UNKNOWN_8818(.dword = 0u),
        A6XX_RB_ALPHA_TEST_CNTL(.dword = 0u),
        RB_LRZ_CNTL2(CHIP, .dword = 0u),
        GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(CHIP, 0, .dword = 0x09510840u),
        GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(CHIP, 1, .dword = 0x00000a62u),
        GRAS_QUALITY_BUFFER_INFO(CHIP, .dword = 0u),
        GRAS_QUALITY_BUFFER_DIMENSION(CHIP, .dword = 0u),
        GRAS_QUALITY_BUFFER_PITCH(CHIP, .dword = 0u),
        GRAS_VRS_CONFIG(CHIP, .dword = 0u),
        A6XX_RB_VRS_CONFIG(.dword = 0u),
        SP_VRS_CONFIG(CHIP, .dword = 0u),
        GRAS_SU_CONSERVATIVE_RAS_CNTL(CHIP, .dword = 0u),
        GRAS_SU_VS_SIV_CNTL(CHIP, .dword = 0u),
        GRAS_CL_VS_CLIP_CULL_DISTANCE(CHIP, .dword = 0u),
        GRAS_SU_RENDER_CNTL(CHIP, .dword = 0u),
        SP_RENDER_CNTL(CHIP, .dword = 0u),
        VPC_REPLACE_MODE_CNTL(CHIP, .dword = 0u),
        VPC_ROTATION_CNTL(CHIP, .dword = 0u),
        VPC_SO_OVERRIDE(CHIP, .disable = true),
        VPC_SO_CNTL(CHIP, .dword = 0u),
        VPC_SO_MAPPING_WPTR(CHIP, .dword = 0u),
        VPC_RAST_STREAM_CNTL(CHIP, .dword = 0u),
        VPC_RAST_STREAM_CNTL_V2(CHIP, .dword = 0u),
        VPC_PC_CNTL(CHIP, .dword = 0u),
        VPC_STEREO_RENDERING_VIEWMASK(CHIP, .dword = 0u),
        VPC_UNKNOWN_CNTL(CHIP, .dword = 0u),
        PC_CNTL(CHIP, .dword = 0u),
        PC_DS_PARAM(CHIP, .dword = 0u),
        PC_PS_CNTL(CHIP, .dword = 0u),
        PC_DGEN_SO_CNTL(CHIP, .dword = 0u),
        PC_DGEN_SU_CONSERVATIVE_RAS_CNTL(CHIP, .dword = 0u),
        PC_HS_BUFFER_SIZE(CHIP, .dword = 0x20000u),
        PC_TF_BUFFER_SIZE(CHIP, .dword = 0x2000u),
        SP_HS_CONST_CONFIG(CHIP, .dword = 0u),
        SP_DS_CONST_CONFIG(CHIP, .dword = 0u),
        SP_GS_CONST_CONFIG(CHIP, .dword = 0u),
        SP_VS_VGS_CNTL(CHIP, .dword = 0u),
        SP_PS_VGS_CNTL(CHIP, .dword = 0u),
        SP_PS_OUTPUT_CONST_CNTL(CHIP, .dword = 0u),
        SP_PS_OUTPUT_CONST_MASK(CHIP, .dword = 0u),
        A6XX_RB_PS_OUTPUT_CNTL(.dword = 0u),
        A6XX_SP_PS_CNTL_0(.dword = 0u),
        SP_VS_CONST_CONFIG(CHIP, .constlen = 8u, .enabled = true),
        A6XX_RB_DEPTH_BOUND_MIN(.dword = 0u),
        A6XX_RB_DEPTH_BOUND_MAX(.dword = 0u),
        GRAS_SU_POLY_OFFSET_SCALE(CHIP, .dword = 0u),
        GRAS_SU_POLY_OFFSET_OFFSET(CHIP, .dword = 0u),
        GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(CHIP, .dword = 0u),
    };
    for (const auto &r : static_ctx) {
        st = emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }
    const auto qbuf_base = __GRAS_QUALITY_BUFFER_BASE<CHIP>({.qword = 0u});
    const uint32_t qbuf_zero[2] = {0u, 0u};
    st = emit_pkt4(qbuf_base.reg, qbuf_zero, 2);
    if (st != NM_EMIT_OK) return st;
    // Zero VFD_VERTEX_BUFFER[0..31].SIZE to prevent fetching inherited stale VFD bases (fd6_emit.cc:1017).
    for (uint32_t i = 0; i < 32u; ++i) {
        st = emit_reg32(A6XX_VFD_VERTEX_BUFFER_SIZE(i, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a8xx_static_regs() {
    constexpr chip CHIP = A8XX;
    NmEmitStatus st = NM_EMIT_OK;

    // Adreno 830 (FD830: a7xx_base + a7xx_gen3 + a8xx_base + a8xx_gen1) static registers after
    // SP_UPDATE_CNTL + WFI, following Mesa 85fda3b Turnip tu_init_hw<A8XX>
    // (tu_cmd_buffer.cc: tu6_init_static_regs, tu_init_hw_rp, emit_rb_ccu_cntl, emit_vpc_attr_buf).
    // On gen8 the KMD owns the non-context registers (chicken bits, *_DBG_ECO_CNTL, UCHE ways,
    // RB_CCU_CNTL, RB_DBG_ECO_CNTL/RB_RBP_CNTL, ...) and blocks them from userspace, so unlike the
    // A740/A750 table nothing below writes one; the onepluspad Sm8750Gpu kext programs the KGSL
    // gen8 non-context table instead (adreno830/A830HwInit.h).

    // 1. freedreno_devices.py a8xx_base_raw_magic_regs, in table order.
    const struct fd_reg_pair magic[] = {
        GRAS_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, 0, .dword = 0u),
        GRAS_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, 1, .dword = 0u),
        GRAS_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, 2, .dword = 0u),
        GRAS_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, 3, .dword = 0u),
        GRAS_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, 4, .dword = 0u),
        GRAS_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, 5, .dword = 0u),
        A6XX_RB_UNKNOWN_8818(.dword = 0u),
        A6XX_RB_UNKNOWN_8819(.dword = 0u),
        A6XX_RB_UNKNOWN_881A(.dword = 0u),
        A6XX_RB_UNKNOWN_881B(.dword = 0u),
        A6XX_RB_UNKNOWN_881C(.dword = 0u),
        A6XX_RB_UNKNOWN_881D(.dword = 0u),
        A6XX_RB_UNKNOWN_881E(.dword = 0u),
        RB_LRZ_CNTL2(CHIP, .dword = 0u),
        RB_RESOLVE_CNTL_5(CHIP, .dword = 0x00000001u),
        SP_UNKNOWN_AB01(CHIP, .dword = 0u),
        SP_HLSQ_MODE_CNTL(CHIP, .dword = 0u),
        SP_UNKNOWN_AB23(CHIP, .dword = 0u),
        A6XX_TPL1_PS_ROTATION_CNTL(.dword = 0x00000004u),
        A6XX_TPL1_PS_SWIZZLE_CNTL(.dword = 0u),
        PC_UNKNOWN_980B(CHIP, .dword = 0x00800280u),
        PC_MODE_CNTL(CHIP, .dword = 0x00003f00u),
    };
    for (const auto &r : magic) {
        st = emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }

    // 2. tu6_init_static_regs<A8XX> (has_attachment_shading_rate + has_early_preamble from
    //    a7xx_base) and tu_init_hw_rp<A8XX>, in Turnip order. TPL1_PS_ROTATION_CNTL is
    //    deliberately rewritten to 0 after the magic table, as Turnip does.
    const struct fd_reg_pair statics[] = {
        GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(CHIP, 0, .dword = 0x09510840u),
        GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(CHIP, 1, .dword = 0x00000a62u),
        A6XX_SP_PERFCTR_SHADER_MASK(.dword = 0x3fu),
        SP_GFX_USIZE(CHIP, .dword = 0u),
        A6XX_TPL1_PS_ROTATION_CNTL(.dword = 0u),
        A6XX_SP_UNKNOWN_A9A8(.dword = 0u),
        A6XX_SP_MODE_CNTL(.constant_demotion_enable = true, .isammode = ISAMMODE_GL),
        A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true),
        A6XX_RB_MODE_CNTL(.dword = 0x00000010u),
        GRAS_MODE_CNTL(CHIP, .dword = 0x2u),
        A6XX_RB_UNKNOWN_8818(.dword = 0u),
        VPC_REPLACE_MODE_CNTL(CHIP, .dword = 0u),
        VPC_ROTATION_CNTL(CHIP, .dword = 0u),
        VPC_SO_OVERRIDE(CHIP, .disable = true),
        A6XX_TPL1_PS_SWIZZLE_CNTL(.dword = 0u),
        GRAS_SC_SCREEN_SCISSOR_CNTL(CHIP, .dword = 0u),
        TPL1_MODE_CNTL(
            CHIP,
            .isammode = ISAMMODE_GL,
            .texcoordroundmode = COORD_TRUNCATE,
            .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
            .destdatatypeoverride = true,
            .clamp_disable = true,
        ),
        SP_REG_PROG_ID_3(CHIP, .dword = 0xfcu),
        A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS),
        A6XX_RB_ALPHA_TEST_CNTL(.dword = 0u),
        SP_ALPHA_TEST_CNTL(CHIP, .dword = 0u),
        // TU_TESS<A8XX>: gen8 sizes the HS param / TF buffers for two draws. NativeMetal never
        // programs PC_TESS_BASE, so these are only the Turnip defaults.
        PC_HS_BUFFER_SIZE(CHIP, .dword = 0x40000u),
        PC_TF_BUFFER_SIZE(CHIP, .dword = 0x4040u),
        A6XX_SP_PS_CNTL_0(.dword = 0u),
        SP_VS_CONST_CONFIG(CHIP, .constlen = 8u, .enabled = true),
        VPC_UNKNOWN_CNTL(CHIP, .dword = 0u),
        RB_A2D_DEST_BUFFER_ARRAY_PITCH(CHIP, .dword = 0u),
    };
    for (const auto &r : statics) {
        st = emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }

    // 3. Context registers the A740/A750 table also clears because NativeMetal does not re-emit
    //    every draw-state group per draw (state left by another context must not leak in). Same
    //    set minus what A8XX removed (SP_UNKNOWN_AB22, VPC_RAST_STREAM_CNTL_V2) and what step 2
    //    already wrote.
    const struct fd_reg_pair ctx_resets[] = {
        SP_UNKNOWN_B310(CHIP, .dword = 0u),
        GRAS_QUALITY_BUFFER_INFO(CHIP, .dword = 0u),
        GRAS_QUALITY_BUFFER_DIMENSION(CHIP, .dword = 0u),
        GRAS_QUALITY_BUFFER_PITCH(CHIP, .dword = 0u),
        GRAS_VRS_CONFIG(CHIP, .dword = 0u),
        A6XX_RB_VRS_CONFIG(.dword = 0u),
        SP_VRS_CONFIG(CHIP, .dword = 0u),
        GRAS_SU_CONSERVATIVE_RAS_CNTL(CHIP, .dword = 0u),
        GRAS_SU_VS_SIV_CNTL(CHIP, .dword = 0u),
        GRAS_CL_VS_CLIP_CULL_DISTANCE(CHIP, .dword = 0u),
        GRAS_SU_RENDER_CNTL(CHIP, .dword = 0u),
        SP_RENDER_CNTL(CHIP, .dword = 0u),
        VPC_SO_CNTL(CHIP, .dword = 0u),
        VPC_SO_MAPPING_WPTR(CHIP, .dword = 0u),
        VPC_RAST_STREAM_CNTL(CHIP, .dword = 0u),
        VPC_PC_CNTL(CHIP, .dword = 0u),
        VPC_STEREO_RENDERING_VIEWMASK(CHIP, .dword = 0u),
        PC_CNTL(CHIP, .dword = 0u),
        PC_DS_PARAM(CHIP, .dword = 0u),
        PC_PS_CNTL(CHIP, .dword = 0u),
        PC_DGEN_SO_CNTL(CHIP, .dword = 0u),
        PC_DGEN_SU_CONSERVATIVE_RAS_CNTL(CHIP, .dword = 0u),
        SP_HS_CONST_CONFIG(CHIP, .dword = 0u),
        SP_DS_CONST_CONFIG(CHIP, .dword = 0u),
        SP_GS_CONST_CONFIG(CHIP, .dword = 0u),
        SP_VS_VGS_CNTL(CHIP, .dword = 0u),
        SP_PS_VGS_CNTL(CHIP, .dword = 0u),
        SP_PS_OUTPUT_CONST_CNTL(CHIP, .dword = 0u),
        SP_PS_OUTPUT_CONST_MASK(CHIP, .dword = 0u),
        A6XX_RB_PS_OUTPUT_CNTL(.dword = 0u),
        A6XX_RB_DEPTH_BOUND_MIN(.dword = 0u),
        A6XX_RB_DEPTH_BOUND_MAX(.dword = 0u),
        GRAS_SU_POLY_OFFSET_SCALE(CHIP, .dword = 0u),
        GRAS_SU_POLY_OFFSET_OFFSET(CHIP, .dword = 0u),
        GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(CHIP, .dword = 0u),
    };
    for (const auto &r : ctx_resets) {
        st = emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }
    const auto qbuf_base = __GRAS_QUALITY_BUFFER_BASE<CHIP>({.qword = 0u});
    const uint32_t qbuf_zero[2] = {0u, 0u};
    st = emit_pkt4(qbuf_base.reg, qbuf_zero, 2);
    if (st != NM_EMIT_OK) return st;
    for (uint32_t i = 0; i < 32u; ++i) {
        st = emit_reg32(A6XX_VFD_VERTEX_BUFFER_SIZE(i, .dword = 0u));
        if (st != NM_EMIT_OK) return st;
    }

    // 4. Sysmem GMEM carve-outs: emit_rb_ccu_cntl<A8XX>(sysmem) + emit_vpc_attr_buf<A8XX>(sysmem)
    //    (Adreno 830 offsets, chip_gmem.hpp).
    st = emit_reg32(nm::pm4::rb_ccu_cache_cntl<CHIP>(false, 0u, CCU_CACHE_SIZE_FULL));
    if (st != NM_EMIT_OK) return st;
    const auto vpc_bufs = nm::pm4::vpc_gmem_buf_regs<CHIP>(nm::pm4::kA830SysmemCache);
    for (const auto &r : vpc_bufs) {
        st = emit_reg32(r);
        if (st != NM_EMIT_OK) return st;
    }
    last_vpc_attr_gmem_ = 0;
    return NM_EMIT_OK;
}

template <chip CHIP>
NmEmitStatus IbWriter::emit_a750_vpc_attr_buf_for(bool gmem, bool already_both_threads) {
    // A750 (has_gmem_vpc_attr_buf) and A8XX move the VPC buffers between their SYSMEM and GMEM
    // carve-outs (Turnip emit_vpc_attr_buf<CHIP>); A740 has none.
    if (CHIP == A7XX && !is_a750()) {
        return NM_EMIT_OK;
    }
    const int8_t want_mode = gmem ? 1 : 0;
    if (!already_both_threads && limits_.emit_ib1_preamble && last_vpc_attr_gmem_ == want_mode) {
        return NM_EMIT_OK;
    }
    NmEmitStatus st = NM_EMIT_OK;
    if (!already_both_threads) {
        const uint32_t both_threads = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH);
        st = emit_pkt7(CP_THREAD_CONTROL, &both_threads, 1);
        if (st != NM_EMIT_OK) return st;
    }
    if constexpr (CHIP >= A8XX) {
        // Attribute, position and BV position buffers, in Turnip's CRB order.
        const auto regs = nm::pm4::vpc_gmem_buf_regs<CHIP>(nm::pm4::gmem_cache_config<CHIP>(gmem));
        std::pair<uint32_t, uint32_t> bunch[nm::pm4::kVpcGmemBufRegCount];
        for (size_t i = 0; i < nm::pm4::kVpcGmemBufRegCount; i++) {
            bunch[i] = {regs[i].reg, static_cast<uint32_t>(regs[i].value)};
        }
        st = emit_context_reg_bunch(bunch, nm::pm4::kVpcGmemBufRegCount);
    } else {
        const uint32_t sz = gmem ? NM_A750_GMEM_VPC_ATTR_SIZE : NM_A750_SYSMEM_VPC_ATTR_SIZE;
        const uint32_t base = gmem ? NM_A750_GMEM_VPC_ATTR_OFFSET : NM_A750_SYSMEM_VPC_ATTR_OFFSET;
        const auto r_vpc_sz = VPC_ATTR_BUF_GMEM_SIZE(CHIP, .vpc_attr_buf_gmem_size = sz);
        const auto r_vpc_base = VPC_ATTR_BUF_GMEM_BASE(CHIP, .vpc_attr_buf_gmem_base = base);
        const auto r_pc_sz = PC_ATTR_BUF_GMEM_SIZE(CHIP, .pc_attr_buf_gmem_size = sz);
        const std::pair<uint32_t, uint32_t> bunch[3] = {
            {r_vpc_sz.reg, static_cast<uint32_t>(r_vpc_sz.value)},
            {r_vpc_base.reg, static_cast<uint32_t>(r_vpc_base.value)},
            {r_pc_sz.reg, static_cast<uint32_t>(r_pc_sz.value)},
        };
        st = emit_context_reg_bunch(bunch, 3);
    }
    if (st != NM_EMIT_OK) return st;
    if (!already_both_threads) {
        const uint32_t br_thr = concurrent_bin_active_
            ? CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR)
            : (CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
               CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
        st = emit_pkt7(CP_THREAD_CONTROL, &br_thr, 1);
        if (st != NM_EMIT_OK) return st;
    }
    last_vpc_attr_gmem_ = want_mode;
    return NM_EMIT_OK;
}

NmEmitStatus IbWriter::emit_a750_vpc_attr_buf(bool gmem, bool already_both_threads) {
    return NM_CHIP_DISPATCH(*this, emit_a750_vpc_attr_buf_for, gmem, already_both_threads);
}

template <chip CHIP>
NmEmitStatus IbWriter::emit_compute_pipeline_state_for(const PersistentComputeState &state) {
    // Complete A740 compute pipeline state via Mesa A7XX/A6XX generated pack builders,
    // cross-checked against golden silicon capture 07_api_boundary__pid2909__sub11.txt.
    // Enforce exact hardware bitfield limits so Mesa pack helpers never overflow/assert (#179.5).
    if (state.shared_size_blocks > 31u || state.ntex > 255u || state.nsamp > 31u ||
        state.nuav > 127u || state.constlen_vec4s > 512u || state.full_regs > 63u ||
        state.half_regs > 63u || state.branchstack > NM_MAX_BRANCHSTACK_HW) {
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
    if constexpr (CHIP >= A8XX) {
        // ir3 never compiles a gen8 shader for THREAD128.
        if (state.thread128) return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const enum a6xx_threadsize ts = cs_threadsize_field<CHIP>(state.thread128);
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
        CHIP,
        .cs_state = true,
        .cs_uav = true,
    );
    const auto cs_const_cfg = SP_CS_CONST_CONFIG(
        CHIP,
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
    const auto cs_vgs = SP_CS_VGS_CNTL(CHIP, .dword = 0);
    const auto cs_cntl_1 = A6XX_SP_CS_CNTL_1(
        .shared_size = state.shared_size_blocks,
        .constantrammode = ram_mode,
    );
    const auto cs_wge = SP_CS_WGE_CNTL(
        CHIP,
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
        CHIP,
        .linearlocalidregid = state.linear_local_id_regid,
        .threadsize = ts,
        .workitemrastorder = state.workitem_rast_tiled
            ? WORKITEMRASTORDER_TILED
            : WORKITEMRASTORDER_LINEAR,
    );
    // Mesa tu_shader.cc:2225,2238 & golden 07_api_boundary__pid2909__sub5.txt:2997 (A-P0.4):
    // always emit SP_PS_WAVE_CNTL = THREAD64 and SP_CS_HYSTERESIS(A7XX, 0) alongside compute pipeline state.
    const auto cs_hysteresis = SP_CS_HYSTERESIS(CHIP, .dword = 0);
    const auto ps_wave_cs = SP_PS_WAVE_CNTL(
        CHIP,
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

NmEmitStatus IbWriter::emit_compute_pipeline_state(const PersistentComputeState &state) {
    return NM_CHIP_DISPATCH(*this, emit_compute_pipeline_state_for, state);
}

template <chip CHIP>
NmEmitStatus IbWriter::sync_compute_threadsize_for(bool thread128, uint32_t wg_tile_height,
                                               int wg_rast_z_first) {
    if (!compute_state_.valid) {
        return NM_EMIT_OK;
    }
    if constexpr (CHIP >= A8XX) {
        thread128 = false; // no double threadsize on gen8 (see cs_threadsize_field)
    }
    const uint32_t cur_h = compute_state_.wg_tile_height > 0 ? compute_state_.wg_tile_height : 4u;
    const uint32_t want_h = wg_tile_height > 0 ? wg_tile_height : cur_h;
    const bool want_z_first =
        (wg_rast_z_first >= 0) ? (wg_rast_z_first != 0) : compute_state_.wg_rast_z_first;
    if (compute_state_.thread128 == thread128 && cur_h == want_h &&
        compute_state_.wg_rast_z_first == want_z_first) {
        return NM_EMIT_OK;
    }
    compute_state_.thread128 = thread128;
    compute_state_.wg_tile_height = want_h;
    compute_state_.wg_rast_z_first = want_z_first;
    const enum a6xx_threadsize ts = cs_threadsize_field<CHIP>(compute_state_.thread128);
    const auto cs_cntl_0 = A6XX_SP_CS_CNTL_0(
        .threadmode = MULTI,
        .halfregfootprint = compute_state_.half_regs,
        .fullregfootprint = compute_state_.full_regs,
        .branchstack = compute_state_.branchstack,
        .threadsize = ts,
        .computerrmodeen = compute_state_.round_robin_mode,
        .earlypreamble = compute_state_.early_preamble,
        .mergedregs = true,
    );
    const auto cs_wge = SP_CS_WGE_CNTL(
        CHIP,
        .linearlocalidregid = compute_state_.linear_local_id_regid,
        .threadsize = ts,
        .workgrouprastorderzfirsten = compute_state_.wg_rast_z_first,
        .wgtilewidth = compute_state_.wg_tile_width > 0 ? compute_state_.wg_tile_width : 4u,
        .wgtileheight = compute_state_.wg_tile_height > 0 ? compute_state_.wg_tile_height : 4u,
    );
    const auto cs_wie_1 = SP_CS_WIE_CNTL_1(
        CHIP,
        .linearlocalidregid = compute_state_.linear_local_id_regid,
        .threadsize = ts,
        .workitemrastorder = compute_state_.workitem_rast_tiled
            ? WORKITEMRASTORDER_TILED
            : WORKITEMRASTORDER_LINEAR,
    );
    const std::pair<uint32_t, uint32_t> bunch[3] = {
        {cs_cntl_0.reg, static_cast<uint32_t>(cs_cntl_0.value)},
        {cs_wge.reg, static_cast<uint32_t>(cs_wge.value)},
        {cs_wie_1.reg, static_cast<uint32_t>(cs_wie_1.value)},
    };
    return emit_context_reg_bunch(bunch, 3);
}

NmEmitStatus IbWriter::sync_compute_threadsize(bool thread128, uint32_t wg_tile_height,
                                               int wg_rast_z_first) {
    return NM_CHIP_DISPATCH(*this, sync_compute_threadsize_for, thread128, wg_tile_height, wg_rast_z_first);
}

NmEmitStatus IbWriter::finish(SegmentedBatch &out) {
    if (in_pass()) {
        return NM_EMIT_ERR_UNSPLITTABLE_PASS;
    }
    if (segment_open_) {
        NmEmitStatus st = close_current_segment(true, true);
        if (st != NM_EMIT_OK) return st;
    }
    out = std::move(batch_);
    return NM_EMIT_OK;
}

} // namespace nm::pm4
