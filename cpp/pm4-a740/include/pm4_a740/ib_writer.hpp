// SPDX-License-Identifier: BSD-2-Clause-Patent
// Contract 3: Bounds-checked, auto-segmenting Adreno 740 IB writer.
// Zero raw pointer writes; splits only at legal pass boundaries and explicitly
// restores cross-IB hardware state + barrier.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/gmem_a740.h"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/pm4_a740_cabi.h"

#if defined(__GNUC__) || defined(__clang__)
#define NM_PM4_ALWAYS_INLINE __attribute__((always_inline)) inline
#define NM_PM4_NOINLINE __attribute__((noinline))
#else
#define NM_PM4_ALWAYS_INLINE inline
#define NM_PM4_NOINLINE
#endif

namespace nm::pm4 {

// Diagnostic attribution of zero-stage barriers / L2 UCHE invalidates to their emit site
// (counted only when NATIVE_METAL_LOG_FAST_SYNC=1).
enum class NmBarrierOrigin : uint8_t {
    Other, Planner, SegSplit, SegCont, SegInit, GmemPass, SysmemPass, A2dBlit,
    FbFetch, MipGen, EventSignal, EventWait, Fence, Count
};

namespace detail {
extern std::atomic<uint8_t> g_fast_sync_log_active;
void count_fast_sync_inv7(NmBarrierOrigin origin);
} // namespace detail

struct IbLimits {
    uint32_t max_dwords_per_ib = 16384;
    uint32_t max_bo_refs_per_ib = 256;
    uint32_t max_relocs_per_ib = 1024;
    uint32_t max_segments = NM_MAX_IB_SEGMENTS_PER_SUBMIT;
    bool emit_ib1_preamble = true;
    uint32_t chip_id = NM_ADRENO740_CHIP_ID;
    bool enable_gmem_ib2 = false;
    bool skip_reloc_tables = false;
    uint64_t lrz_scratch_va = 0ULL;
    uint32_t lrz_scratch_bytes = 0u;
    NmPm4LrzTracker *lrz_tracker = nullptr;
    uint64_t vsc_bo_va = 0ULL;
    uint32_t vsc_bo_bytes = 0u;
    uint64_t oq_scratch_va = 0ULL;
    uint32_t oq_scratch_bytes = 0u;
    NmResourceToken oq_scratch_token{};
    bool prefer_gmem_1x = false;
};

// Optional 64-byte POD compute shader reflection payload passed via
// NM_CMD_BIND_COMPUTE_PIPELINE payload_offset/payload_bytes.
struct NmComputePipelineReflection {
    uint32_t instrlen;             // Instruction length in 128B (16-instr) blocks
    uint32_t shared_size_bytes;    // Shared memory bytes (converted to 1 KiB blocks)
    uint32_t threadsize_mode;      // 0 = THREAD64, 1 = THREAD128
    uint32_t flags;                // bit0=early_preamble, bit1..4=bindless(tex/samp/uav/ubo), bit5=wg_z_first, bit6=wi_tiled, bit7=pvt_per_wave
    uint32_t local_id_regid;       // regid (0xFC = disabled)
    uint32_t linear_local_id_regid;// regid (0xFC = disabled)
    uint32_t wgid_constid;         // const regid (0xFC = disabled)
    uint32_t wgsize_constid;       // const regid (0xFC = disabled)
    uint32_t wgoffset_constid;     // const regid (0xFC = disabled)
    uint32_t wg_tile_width;        // WGTILEWIDTH (default 4)
    uint32_t wg_tile_height;       // WGTILEHEIGHT (default 4)
    uint32_t ntex_nsamp_nuav;      // ntex | (nsamp << 8) | (nuav << 16)
    uint64_t pvtmem_va;            // Private scratch VA (0 if unused)
    uint32_t pvtmem_size_per_item; // Bytes per item (512B aligned)
    uint32_t pvtmem_hw_stack_size; // HW stack size per thread
    uint32_t pvtmem_total_size;    // Total private mem bytes (4KiB aligned)
    uint32_t pvtmem_stack_offset;  // Stack offset bytes (2KiB aligned)
};
static_assert(sizeof(NmComputePipelineReflection) == 72, "NmComputePipelineReflection layout");

constexpr uint32_t NM_CS_REFLECT_EARLY_PREAMBLE = 1u << 0;
constexpr uint32_t NM_CS_REFLECT_BINDLESS_TEX   = 1u << 1;
constexpr uint32_t NM_CS_REFLECT_BINDLESS_SAMP  = 1u << 2;
constexpr uint32_t NM_CS_REFLECT_BINDLESS_UAV   = 1u << 3;
constexpr uint32_t NM_CS_REFLECT_BINDLESS_UBO   = 1u << 4;
constexpr uint32_t NM_CS_REFLECT_WG_Z_FIRST     = 1u << 5;
constexpr uint32_t NM_CS_REFLECT_WI_TILED       = 1u << 6;
constexpr uint32_t NM_CS_REFLECT_PVT_PER_WAVE   = 1u << 7;
constexpr uint32_t NM_CS_REFLECT_ROUND_ROBIN    = 1u << 8;
constexpr uint32_t NM_CS_REFLECT_USES_SUBGROUPS = 1u << 9;
constexpr uint32_t NM_CS_REFLECT_WRITES_3D_IMG  = 1u << 10;

// Largest SP_*_CNTL_0.BRANCHSTACK value ir3 emits: ir3_shader_branchstack_hw() is
// align(MIN2(branchstack, compiler->max_branchstack = 64), 2), so 64 is valid (the field is 7 bits).
// A shader whose divergence depth reaches the cap reports exactly 64.
constexpr uint32_t NM_MAX_BRANCHSTACK_HW = 64u;

struct PersistentComputeState {
    bool valid = false;
    uint64_t shader_va = 0;
    uint32_t constlen_vec4s = 0;
    uint32_t full_regs = 0;
    uint32_t half_regs = 0;
    uint32_t branchstack = 0;
    uint32_t instrlen = 1;
    uint32_t shared_size_blocks = 1; // 5-bit encoded SP_CS_CNTL_1.SHARED_SIZE: (N+1)*1 KiB (1 = 2 KiB, 31 = 32 KiB)
    bool thread128 = true;
    bool compiled_thread128 = true;
    bool uses_subgroups = false;
    bool early_preamble = false;
    bool round_robin_mode = false;
    bool bindless_tex = false;
    bool bindless_samp = false;
    bool bindless_uav = true;
    bool bindless_ubo = false;
    bool wg_rast_z_first = false;
    bool compiled_wg_rast_z_first = false;
    bool writes_3d_image = false;
    bool workitem_rast_tiled = false;
    bool pvtmem_per_wave = true;
    uint32_t local_id_regid = 0xFC;
    uint32_t linear_local_id_regid = 0xFC;
    uint32_t wgid_constid = 0xFC;
    uint32_t wgsize_constid = 0xFC;
    uint32_t wgoffset_constid = 0xFC;
    uint32_t wg_tile_width = 4;
    uint32_t wg_tile_height = 4;
    uint32_t ntex = 0;
    uint32_t nsamp = 0;
    uint32_t nuav = 0;
    uint64_t pvtmem_va = 0;
    uint32_t pvtmem_size_per_item = 0;
    uint32_t pvtmem_hw_stack_size = 0;
    uint32_t pvtmem_total_size = 0;
    uint32_t pvtmem_stack_offset = 0;
    NmResourceToken shader_token{};
    uint64_t bindless_va[8] = {};
    NmResourceToken bindless_tokens[8] = {};
};

// Lookup index over a caller-owned, append-only array of NmResourceToken (matched on id and
// generation). Up to kLinearMax entries are scanned linearly, which needs no allocation and is
// the common case (scratch writers, small passes). Past that an open-addressing table of
// positions is built from the array and grown by rehash, so lookups stay O(1) up to the desktop
// limit of 4096 BO refs per IB instead of scanning every earlier ref.
class TokenIndex {
public:
    static constexpr uint32_t kLinearMax = 32u;

    // Forget all entries; the table keeps its capacity for the next build.
    void reset() { indexed_ = 0u; }

    // Position of `tok` in base[0..count), or UINT32_MAX. `count` must be the number of entries
    // reported through note_appended() since the last reset().
    [[nodiscard]] uint32_t find(const NmResourceToken *base, uint32_t count,
                                const NmResourceToken &tok) const {
        if (indexed_ == 0u || indexed_ != count) {
            for (uint32_t i = 0; i < count; ++i) {
                if (base[i].id == tok.id && base[i].generation == tok.generation) return i;
            }
            return UINT32_MAX;
        }
        const uint32_t mask = static_cast<uint32_t>(slots_.size()) - 1u;
        for (uint32_t s = hash(tok) & mask;; s = (s + 1u) & mask) {
            const uint32_t v = slots_[s];
            if (v == 0u) return UINT32_MAX;
            const NmResourceToken &e = base[v - 1u];
            if (e.id == tok.id && e.generation == tok.generation) return v - 1u;
        }
    }

    // base[count - 1] was just appended (and is not a duplicate of an earlier entry).
    void note_appended(const NmResourceToken *base, uint32_t count) {
        if (count <= kLinearMax) return;
        if (indexed_ + 1u != count || static_cast<uint64_t>(count) * 2u > slots_.size()) {
            rebuild(base, count);
            return;
        }
        insert(base, count - 1u);
        indexed_ = count;
    }

private:
    static uint32_t hash(const NmResourceToken &tok) {
        uint64_t x = tok.id ^ (static_cast<uint64_t>(tok.generation) * 0x9E3779B97F4A7C15ULL);
        x ^= x >> 30u;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27u;
        return static_cast<uint32_t>(x ^ (x >> 31u));
    }
    void insert(const NmResourceToken *base, uint32_t pos) {
        const uint32_t mask = static_cast<uint32_t>(slots_.size()) - 1u;
        uint32_t s = hash(base[pos]) & mask;
        while (slots_[s] != 0u) s = (s + 1u) & mask;
        slots_[s] = pos + 1u;
    }
    void rebuild(const NmResourceToken *base, uint32_t count) {
        size_t cap = 2u * kLinearMax;
        while (cap < static_cast<size_t>(count) * 4u) cap *= 2u;
        slots_.assign(cap, 0u);
        for (uint32_t i = 0; i < count; ++i) insert(base, i);
        indexed_ = count;
    }

    std::vector<uint32_t> slots_; // position + 1, 0 = empty
    uint32_t indexed_ = 0u;       // entries in slots_; 0 while below kLinearMax
};

struct SegmentedBatch {
    std::vector<uint32_t> words;
    std::vector<NmIbSegmentDesc> segments;
    std::vector<NmResourceToken> bo_refs;
    std::vector<NmRelocEntry> relocs;
    std::vector<NmFenceDependency> fences;
    std::vector<uint32_t> ib2_words;
    std::vector<NmPm4Ib2Patch> ib2_patches;
};

class IbWriter {
public:
    explicit IbWriter(IbLimits limits = IbLimits{});
    IbWriter(IbLimits limits, SegmentedBatch &&recycled, bool present_only = false);
    void reserve_words(size_t n) {
        if (n > batch_.words.capacity()) batch_.words.reserve(n);
    }
    // Lightweight reset for a single-segment, preamble-free, reloc-free scratch writer
    // (e.g. PerDrawSdsCtx) so per-draw SDS group recording reuses heap capacity with zero malloc/free.
    void reset_scratch(uint32_t chip_id, uint32_t max_dwords = 512u);
    [[nodiscard]] const std::vector<uint32_t> &scratch_words() const { return batch_.words; }

    // Begin/End pass tracking for Contract 3 unsplittable-pass enforcement.
    NmEmitStatus begin_pass(uint32_t pass_id, bool unsplittable);
    NmEmitStatus end_pass(uint32_t pass_id);
    [[nodiscard]] bool in_pass() const { return active_pass_id_ != 0; }
    [[nodiscard]] bool in_unsplittable_pass() const { return active_pass_id_ != 0 && pass_unsplittable_; }

    // Pre-emission budget check. At a legal split point (not in a pass), closes the
    // current IB segment, opens a new one, emits pre-barrier and restores persistent state.
    // Inside a pass that exceeds limits, returns NM_EMIT_ERR_UNSPLITTABLE_PASS (never degrades).
    NM_PM4_ALWAYS_INLINE NmEmitStatus ensure_budget(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                                                    uint32_t new_relocs, uint32_t segment_kind_flag,
                                                    uint32_t extra_ib2_dwords = 0u) {
        if (__builtin_expect(segment_open_ && !batch_.segments.empty(), 1)) {
            auto &seg = batch_.segments.back();
            const uint32_t preamble_ovh = limits_.emit_ib1_preamble ? ib1_preamble_dwords() : 0u;
            const uint32_t post_ovh = post_barrier_reserve_dwords();
            const uint64_t next_bo_dw = segment_bo_dwords(
                static_cast<uint64_t>(seg.word_count) + worst_case_dwords + post_ovh,
                static_cast<uint64_t>(current_segment_ib2_dwords_) + ib2_padded_dwords(extra_ib2_dwords));
            if (__builtin_expect(
                    next_bo_dw + preamble_ovh <= limits_.max_dwords_per_ib &&
                    static_cast<uint64_t>(seg.bo_ref_count) + new_bo_refs <= limits_.max_bo_refs_per_ib &&
                    static_cast<uint64_t>(seg.reloc_count) + new_relocs <= limits_.max_relocs_per_ib, 1)) {
                seg.flags |= segment_kind_flag;
                return NM_EMIT_OK;
            }
        }
        return ensure_budget_slow(worst_case_dwords, new_bo_refs, new_relocs,
                                  segment_kind_flag, extra_ib2_dwords);
    }

    // Legal pass-boundary pre-split: if the current open segment already holds earlier work
    // and cannot fit an upcoming render pass, flush to a fresh segment BEFORE begin_pass().
    NmEmitStatus prepare_segment_for_pass(uint32_t est_dwords, uint32_t new_bo_refs,
                                          uint32_t pass_relocs, uint32_t segment_kind_flag,
                                          uint32_t extra_ib2_dwords = 0u);
    [[nodiscard]] bool would_exceed_current_segment(uint32_t est_dwords, uint32_t new_bo_refs,
                                                    uint32_t pass_relocs,
                                                    uint32_t extra_ib2_dwords = 0u) const;

    // Append an immutable IB2 body or 64B-aligned descriptor tail block bound to the currently
    // open segment (G2-1: only call after committing the pass to its final segment) and emit
    // patched intra-BO calls/loads (`CP_INDIRECT_BUFFER` or `SB6_FS_TEX` indirect load).
    NmEmitStatus append_ib2_block(const uint32_t *words, uint32_t count,
                                  uint32_t *out_ib2_word_offset);
    NmEmitStatus emit_ib2_call(uint32_t ib2_word_offset, uint32_t ib2_word_count);
    NmEmitStatus emit_fs_tex_indirect_load(uint32_t ib2_desc_word_offset, uint32_t num_tex);
    // Emit A740 CP_SET_DRAW_STATE for a precompiled immutable state segment (group_id 0..31)
    // enabled for BINNING|GMEM|SYSMEM with DIRTY=1 so CP always executes on bind.
    NmEmitStatus emit_draw_state_group(uint32_t group_id, uint64_t va, uint32_t dwords);
    // Emit A740 CP_SET_DRAW_STATE for a single group with explicit BINNING|GMEM|SYSMEM mask
    // and placeholder VA (0) to be patched via IB2-in-IB2 patch record.
    NmEmitStatus emit_draw_state_group_placeholder(uint32_t group_id, uint32_t dwords,
                                                   bool binning, bool gmem, bool sysmem,
                                                   uint32_t *out_va_word_offset);
    // Disable a single SDS group without affecting other groups.
    NmEmitStatus emit_disable_draw_state_group(uint32_t group_id);
    // Emit A740 CP_SET_DRAW_STATE(.disable_all_groups = true) to cleanly clear active SDS groups.
    NmEmitStatus emit_disable_all_draw_states();
    // Break consecutive CP_SET_DRAW_STATE PKT7 coalescing before recording a splice offset (e.g. FB-fetch).
    NM_PM4_ALWAYS_INLINE void break_sds_coalesce() {
        if (__builtin_expect(last_sds_hdr_word_ != UINT32_MAX, 0)) {
            last_sds_hdr_word_ = UINT32_MAX;
            last_sds_end_word_ = 0u;
            last_sds_payload_dwords_ = 0u;
            last_sds_gid_mask_ = 0u;
        }
    }
    // Register an IB2-in-IB2 CP_SET_DRAW_STATE patch (high bit set on ib1_word_offset).
    NmEmitStatus add_ib2_in_ib2_sds_patch(uint32_t dst_ib2_word_offset,
                                          uint32_t target_ib2_word_offset,
                                          uint32_t target_dwords);

    // Query whether a BO token is already deduplicated on the current open segment.
    [[nodiscard]] bool has_bo_ref(const NmResourceToken &token) const;

    // Record BO reference & reloc on current segment (deduplicating BO tokens per segment).
    NmEmitStatus add_bo_ref(const NmResourceToken &token);
    NmEmitStatus add_reloc(const NmRelocEntry &reloc);
    void add_fence(const NmFenceDependency &fence);

    // Update cached persistent compute pipeline & bindless state (re-emitted automatically across IB splits).
    void set_compute_state(const PersistentComputeState &state);
    void set_compute_bindless(uint32_t slot, uint64_t va, const NmResourceToken &token);
    void set_graphics_bindless(uint32_t slot, uint64_t va, const NmResourceToken &token);
    [[nodiscard]] const PersistentComputeState &compute_state() const { return compute_state_; }
    [[nodiscard]] uint32_t segment_count() const { return static_cast<uint32_t>(batch_.segments.size()); }
    // IB1 words emitted so far across all segments. A record-only scratch writer (one segment,
    // no preamble) uses it to mark word offsets inside a recorded GMEM draw body.
    [[nodiscard]] uint32_t word_count() const { return static_cast<uint32_t>(batch_.words.size()); }
    // The IB1 words emitted so far (`word_count()` of them), to read back what a helper just wrote.
    [[nodiscard]] const uint32_t *word_data() const { return batch_.words.data(); }
    void patch_word(uint32_t word_index, uint32_t value) {
        if (word_index < batch_.words.size()) {
            batch_.words[word_index] = value;
        }
    }

    // Safe packet emission helpers (all bounds-checked against current segment budget).
    static inline bool exact_dirty_domains_disabled() {
        static const bool sDisabled = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_EXACT_DIRTY_DOMAINS");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sDisabled;
    }
    NM_PM4_ALWAYS_INLINE NmEmitStatus emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count) {
        // pm4_pkt4_hdr takes uint16_t reg offset; reject reg > 0xFFFFu instead of silently truncating.
        if (__builtin_expect(reg == 0 || reg > 0xFFFFu || count == 0 || count >= 0x7Fu || !values, 0)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        break_sds_coalesce();
        const NmEmitStatus st = claim_ib1_words(1u + count);
        if (__builtin_expect(st != NM_EMIT_OK, 0)) return st;
        const size_t need = batch_.words.size() + 1u + static_cast<size_t>(count);
        if (__builtin_expect(need > batch_.words.capacity(), 0)) {
            grow_words_slow(need);
        }
        batch_.words.push_back(pm4_pkt4_hdr(static_cast<uint16_t>(reg), static_cast<uint16_t>(count)));
        batch_.words.insert(batch_.words.end(), values, values + count);
        return NM_EMIT_OK;
    }
    NM_PM4_ALWAYS_INLINE NmEmitStatus emit_reg32(struct fd_reg_pair reg) {
        if (__builtin_expect(reg.reg == 0 || reg.reg > 0xFFFFu, 0)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        break_sds_coalesce();
        const NmEmitStatus st = claim_ib1_words(2u);
        if (__builtin_expect(st != NM_EMIT_OK, 0)) return st;
        const size_t need = batch_.words.size() + 2u;
        if (__builtin_expect(need > batch_.words.capacity(), 0)) {
            grow_words_slow(need);
        }
        batch_.words.push_back(pm4_pkt4_hdr(static_cast<uint16_t>(reg.reg), 1u));
        batch_.words.push_back(static_cast<uint32_t>(reg.value & 0xFFFFFFFFu));
        return NM_EMIT_OK;
    }
    NM_PM4_ALWAYS_INLINE NmEmitStatus emit_reg64(struct fd_reg_pair reg_lo, uint64_t value) {
        if (__builtin_expect(reg_lo.reg == 0 || reg_lo.reg > 0xFFFFu, 0)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        break_sds_coalesce();
        const uint64_t combined = value | reg_lo.value;
        const NmEmitStatus st = claim_ib1_words(3u);
        if (__builtin_expect(st != NM_EMIT_OK, 0)) return st;
        const size_t need = batch_.words.size() + 3u;
        if (__builtin_expect(need > batch_.words.capacity(), 0)) {
            grow_words_slow(need);
        }
        batch_.words.push_back(pm4_pkt4_hdr(static_cast<uint16_t>(reg_lo.reg), 2u));
        batch_.words.push_back(static_cast<uint32_t>(combined & 0xFFFFFFFFu));
        batch_.words.push_back(static_cast<uint32_t>((combined >> 32) & 0xFFFFFFFFu));
        return NM_EMIT_OK;
    }
    NM_PM4_ALWAYS_INLINE NmEmitStatus emit_pkt7(enum adreno_pm4_type3_packets opcode, const uint32_t *payload, uint32_t count) {
        if (__builtin_expect(count > 0x3FFFu || (count > 0u && !payload), 0)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        break_sds_coalesce();
        // Guard (f): invalidate SYSMEM fast-chain state on any non-RM6_DIRECT_RENDER marker,
        // compute dispatch, blit, IB2 call, mode switch, or resolve event.
        switch (opcode) {
            case CP_SET_MARKER:
                if (count == 0u || !payload ||
                    (payload[0] & A6XX_CP_SET_MARKER_0_MODE__MASK) != A6XX_CP_SET_MARKER_0_MODE(RM6_DIRECT_RENDER)) {
                    invalidate_sysmem_fast_chain();
                }
                break;
            case CP_EXEC_CS:
            case CP_EXEC_CS_INDIRECT:
            case CP_BLIT:
            case CP_MEMCPY:
            case CP_MEM_TO_MEM:
                invalidate_sysmem_fast_chain();
                break;
            case CP_INDIRECT_BUFFER:
                invalidate_sysmem_fast_chain();
                sysmem_mrt_dirty_mask_ = 0xFFu;
                break;
            case CP_SET_MODE:
                if (count > 0u && payload && payload[0] != 0u) {
                    invalidate_sysmem_fast_chain();
                }
                break;
            case CP_SKIP_IB2_ENABLE_GLOBAL:
                if (count > 0u && payload && payload[0] != 0u) {
                    invalidate_sysmem_fast_chain();
                }
                break;
            case CP_SET_VISIBILITY_OVERRIDE:
                if (count > 0u && payload && payload[0] == 0u) {
                    invalidate_sysmem_fast_chain();
                }
                break;
            case CP_EVENT_WRITE7:
                if (count > 0u && payload) {
                    const uint32_t ev = payload[0] & 0x3Fu;
                    if (ev == CCU_RESOLVE || ev == CCU_END_RESOLVE_GROUP) {
                        invalidate_sysmem_fast_chain();
                    }
                }
                break;
            default:
                break;
        }
        if (__builtin_expect(!in_barrier_emit_, 1)) {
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
                case CP_WAIT_FOR_ME:
                case CP_CCHE_INVALIDATE:
                case CP_LOAD_STATE6:
                case CP_LOAD_STATE6_GEOM:
                case CP_LOAD_STATE6_FRAG:
                case CP_SET_BIN_DATA5_OFFSET:
                case CP_SET_PSEUDO_REG:
                case CP_WAIT_REG_MEM:
                case CP_MEM_TO_SCRATCH_MEM:
                case CP_BV_BR_COUNT_OPS:
                case CP_MODIFY_TIMESTAMP:
                case CP_WAIT_TIMESTAMP:
                case CP_COND_REG_EXEC:
                    break;
                case CP_WAIT_FOR_IDLE:
                    seg_had_lrz_flush_ = false;
                    break;
                case CP_WAIT_MEM_WRITES:
                    seg_had_cp_reg_to_mem_ = false;
                    break;
                case CP_REG_TO_MEM:
                case CP_COND_WRITE5:
                    seg_had_cp_reg_to_mem_ = true;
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
                    dirty_domains_ |= exact_dirty_domains_disabled()
                        ? (NM_DIRTY_UCHE_WRITE | NM_DIRTY_CP_MEM_WRITE)
                        : NM_DIRTY_CP_MEM_WRITE;
                    break;
                case CP_BLIT:
                    reset_barrier_state();
                    dirty_domains_ |= exact_dirty_domains_disabled()
                        ? (NM_DIRTY_CCU_COLOR | NM_DIRTY_BLIT_CACHE | NM_DIRTY_IMAGE_WRITE)
                        : (NM_DIRTY_CCU_COLOR | NM_DIRTY_BLIT_CACHE);
                    break;
                case CP_DRAW_INDX_OFFSET:
                case CP_DRAW_INDIRECT_MULTI:
                case CP_INDIRECT_BUFFER:
                    reset_barrier_state();
                    if (!exact_dirty_domains_disabled() && active_pass_id_ != 0u) {
                        if (pass_has_color_) dirty_domains_ |= NM_DIRTY_CCU_COLOR;
                        if (pass_has_ds_) dirty_domains_ |= NM_DIRTY_CCU_DEPTH;
                        if (pass_has_uav_writes_) dirty_domains_ |= (NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE);
                    } else {
                        dirty_domains_ |= NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH |
                                          NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE;
                    }
                    break;
                case CP_EVENT_WRITE7: {
                    const uint32_t ev = (count > 0u && payload) ? (payload[0] & 0x3Fu) : 0x3Fu;
                    if (__builtin_expect(detail::g_fast_sync_log_active.load(std::memory_order_relaxed) != 0u, 0)) {
                        const uint32_t ev8 = (count > 0u && payload) ? (payload[0] & 0xFFu) : 0xFFu;
                        if (ev8 == CACHE_INVALIDATE7 || ev8 == CACHE_FLUSH7) {
                            detail::count_fast_sync_inv7(barrier_origin_);
                        }
                    }
                    if (ev == CCU_RESOLVE) {
                        reset_barrier_state();
                        dirty_domains_ |= exact_dirty_domains_disabled()
                            ? (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH |
                               NM_DIRTY_BLIT_CACHE | NM_DIRTY_IMAGE_WRITE)
                            : (NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH |
                               NM_DIRTY_BLIT_CACHE);
                    } else if (ev == LRZ_FLUSH_INVALIDATE || ev == ZPASS_DONE) {
                        seg_had_lrz_flush_ = true;
                        barrier_wfi_done_ = false;
                    }
                    break;
                }
                default:
                    reset_barrier_state();
                    dirty_domains_ |= NM_DIRTY_CCU_COLOR | NM_DIRTY_CCU_DEPTH |
                                      NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE;
                    break;
            }
        } else {
            switch (opcode) {
                case CP_WAIT_MEM_WRITES:
                    seg_had_cp_reg_to_mem_ = false;
                    break;
                case CP_WAIT_FOR_IDLE:
                    seg_had_lrz_flush_ = false;
                    break;
                case CP_EVENT_WRITE7:
                    if (__builtin_expect(detail::g_fast_sync_log_active.load(std::memory_order_relaxed) != 0u, 0) &&
                        count >= 1u) {
                        const uint32_t ev8 = payload[0] & 0xFFu;
                        if (ev8 == CACHE_INVALIDATE7 || ev8 == CACHE_FLUSH7) {
                            detail::count_fast_sync_inv7(barrier_origin_);
                        }
                    }
                    break;
                default:
                    break;
            }
        }
        const NmEmitStatus st = claim_ib1_words(1u + count);
        if (__builtin_expect(st != NM_EMIT_OK, 0)) return st;
        const size_t need = batch_.words.size() + 1u + static_cast<size_t>(count);
        if (__builtin_expect(need > batch_.words.capacity(), 0)) {
            grow_words_slow(need);
        }
        batch_.words.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(count)));
        if (count > 0u) batch_.words.insert(batch_.words.end(), payload, payload + count);
        last_pkt_was_wfi_ = (opcode == CP_WAIT_FOR_IDLE && count == 0u);
        return NM_EMIT_OK;
    }
    NmEmitStatus emit_context_reg_bunch(const std::pair<uint32_t, uint32_t> *reg_vals, size_t count);
    NmEmitStatus emit_context_reg_bunch(const std::vector<std::pair<uint32_t, uint32_t>> &reg_vals);
    // Emit pre-validated register-write packets (PKT4 / CP_CONTEXT_REG_BUNCH only; no draw/barrier
    // side effects). Preserves exact IbWriter state transitions of emitting those packets individually.
    inline NmEmitStatus emit_reg_words(const uint32_t *words, uint32_t count) {
        if (__builtin_expect(count == 0u, 0)) {
            return NM_EMIT_OK;
        }
        if (__builtin_expect(!words, 0)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        break_sds_coalesce();
        const NmEmitStatus st = claim_ib1_words(count);
        if (__builtin_expect(st != NM_EMIT_OK, 0)) return st;
        append_claimed_words(words, count);
        return NM_EMIT_OK;
    }
    NM_PM4_ALWAYS_INLINE NmEmitStatus emit_raw_words(const uint32_t *words, uint32_t count) {
        if (__builtin_expect(count == 0u, 0)) {
            return NM_EMIT_OK;
        }
        if (__builtin_expect(!words, 0)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        break_sds_coalesce();
        reset_barrier_state();
        sysmem_mrt_dirty_mask_ = 0xFFu;
        invalidate_sysmem_fast_chain();
        if (!exact_dirty_domains_disabled() && active_pass_id_ != 0u) {
            if (pass_has_color_) dirty_domains_ |= NM_DIRTY_CCU_COLOR;
            if (pass_has_ds_) dirty_domains_ |= NM_DIRTY_CCU_DEPTH;
            if (pass_has_uav_writes_) dirty_domains_ |= (NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE);
        } else {
            dirty_domains_ = NM_DIRTY_ALL;
        }
        const NmEmitStatus st = claim_ib1_words(count);
        if (__builtin_expect(st != NM_EMIT_OK, 0)) return st;
        append_claimed_words(words, count);
        return NM_EMIT_OK;
    }

    // Per-domain dirty cache tracking (Mesa Turnip tu_cache_state model) for fast-sync barrier slimming.
    enum NmDirtyDomain : uint32_t {
        NM_DIRTY_CCU_COLOR    = 1u << 0,
        NM_DIRTY_CCU_DEPTH    = 1u << 1,
        NM_DIRTY_BLIT_CACHE   = 1u << 2,
        NM_DIRTY_UCHE_WRITE   = 1u << 3,
        NM_DIRTY_IMAGE_WRITE  = 1u << 4,
        NM_DIRTY_CP_MEM_WRITE = 1u << 5,
        NM_DIRTY_ALL          = 0x3Fu,
    };
    void mark_dirty(uint32_t domains) { dirty_domains_ |= domains; }
    void mark_ccu_color_multi_mrt_or_layered() { ccu_color_multi_mrt_or_layered_ = true; }
    [[nodiscard]] bool ccu_color_multi_mrt_or_layered() const { return ccu_color_multi_mrt_or_layered_; }
    void clear_dirty_domains() { dirty_domains_ = 0u; }
    void set_pass_dirty_profile(bool has_color, bool has_ds, bool has_uav_writes) {
        pass_has_color_ = has_color;
        pass_has_ds_ = has_ds;
        pass_has_uav_writes_ = has_uav_writes;
    }
    [[nodiscard]] uint32_t dirty_domains() const { return dirty_domains_; }
    [[nodiscard]] bool has_dirty_uche() const {
        return (dirty_domains_ & (NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE)) != 0u;
    }
    [[nodiscard]] bool is_pure_uche_dirty() const { return dirty_domains_ == NM_DIRTY_UCHE_WRITE; }
    [[nodiscard]] bool is_pure_uche_or_image_dirty() const {
        return dirty_domains_ != 0u &&
               (dirty_domains_ & ~(NM_DIRTY_UCHE_WRITE | NM_DIRTY_IMAGE_WRITE)) == 0u;
    }
    [[nodiscard]] bool barrier_wfi_done() const { return barrier_wfi_done_; }
    [[nodiscard]] bool last_pkt_was_wfi() const { return last_pkt_was_wfi_; }
    // Clean-before-Invalidate UCHE helper for direct (non-barrier) CACHE_INVALIDATE7 sites:
    // On Adreno 750, CACHE_INVALIDATE7 discards dirty L2 UCHE lines unless CACHE_CLEAN precedes it.
    NmEmitStatus emit_a740_safe_uche_invalidate();

    // Emit A740 barrier sequence (CP_EVENT_WRITE7 + CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE).
    NmEmitStatus emit_a740_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu);
    // Heuristic barrier elision ("fast sync"). Off when NATIVE_METAL_DISABLE_FAST_SYNC is set (legacy
    // full-barrier fallback) or on A8XX when NATIVE_METAL_A8XX_FAST_SYNC=0. UCHE/UBWC hazards on
    // A750 and A8XX remain strictly guarded by has_ubwc_coherency_quirk().
    [[nodiscard]] bool fast_sync_enabled() const;
    void set_barrier_origin(NmBarrierOrigin o) { barrier_origin_ = o; }
    [[nodiscard]] NmBarrierOrigin barrier_origin() const { return barrier_origin_; }
    NmEmitStatus emit_a740_barrier_ex(bool flush_writes, bool invalidate_reads, bool clean_ccu,
                                      uint32_t src_stages, uint32_t dst_stages, uint32_t resource_hints);
    // Mesa Turnip tu_clear_blit.cc:5401-5411 exact SYSMEM A2D clear sync:
    // flushes CCU color (+ CCU depth if ds_cleared) and invalidates only the cleared CCU domain(s)
    // with a single WFI — ZERO CACHE_CLEAN and ZERO CACHE_INVALIDATE7 (keeps L2 UCHE hot).
    NmEmitStatus emit_a740_sysmem_pre_color_clear_sync();
    NmEmitStatus emit_a740_sysmem_pre_ds_clear_sync();
    NmEmitStatus emit_a740_sysmem_clear_sync(bool color_cleared, bool ds_cleared);
    void mark_a2d_clear_dirty(bool color_cleared, bool ds_cleared);
    // Adreno 750 hardware generic clear (BLIT_EVENT_CLEAR + CLEAR_MODE_SYSMEM, Mesa tu_clear_blit.cc:4467, 5221):
    // Cleans/invalidates only cleared CCU partition(s) before generic clear (which bypasses CCU)
    // and emits CCU_RESOLVE / CCU_END_RESOLVE_GROUP while dirtying only NM_DIRTY_BLIT_CACHE.
    NmEmitStatus emit_a750_pre_generic_clear_sync(bool color_cleared, bool ds_cleared);
    NmEmitStatus emit_a750_generic_clear_event(bool end_resolve_group);
    NmEmitStatus emit_a750_post_generic_clear_sync();
    // Mesa Turnip UCHE-coherent compute->compute barrier: WFI + CP_CCHE_INVALIDATE only
    // (preserves NM_DIRTY_UCHE_WRITE so any later CCU/indirect/blit/end-of-CB boundary flushes to DRAM).
    NmEmitStatus emit_a740_uche_coherent_barrier();

    // State-aware CP_MEMCPY pre/post sync:
    // - pre_sync drains prior GPU/CP writes only when not already idle/clean (0 dwords right after a barrier).
    // - post_sync emits CP_WAIT_MEM_WRITES + emit_a740_safe_uche_invalidate() + WFI and marks UCHE
    //   invalidated / GPU idle so a trailing NM_CMD_BARRIER(src=BLIT, inv=true) coalesces cleanly.
    NmEmitStatus emit_a740_cp_blit_pre_sync();
    NmEmitStatus emit_a740_cp_blit_post_sync();

    // Emit lightweight SYSMEM RB-color -> TPL1 framebuffer-fetch barrier:
    // CCU_CLEAN_COLOR + CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE + CACHE_INVALIDATE7
    // (keeps CCU color/depth lines hot without CCU_INVALIDATE or CACHE_CLEAN).
    NmEmitStatus emit_a740_fb_fetch_barrier();

    // OPT-NM1: Emit on-chip GMEM RB -> TPL1/UCHE framebuffer-fetch barrier inside a GMEM tile
    // (Mesa tu_cmd_buffer.cc:5908-5960, 6182-6215): WFI + CACHE_INVALIDATE7 + WFI
    // (zero CCU_CLEAN_COLOR, zero DDR flush).
    NmEmitStatus emit_a740_gmem_fb_fetch_barrier();

    // A740 final-segment end-of-submit sync (pairs with NativeAdrenoRing::emitFramedFence which
    // already executes CCU_INVALIDATE_DEPTH + CCU_INVALIDATE_COLOR + BV/BR CACHE_CLEAN + IRQ):
    // cleans ONLY dirty CCU/Blit lines (+ WMW + WFI before kernel CCU_INVALIDATE_*), drains any
    // pending CP_MEM_WRITE/CP_REG_TO_MEM/LRZ_FLUSH, and emits 0 packets for pure-UCHE compute!
    NmEmitStatus emit_a740_submit_end_sync();

    // Emit mandatory Adreno 740/750 static non-context + context init
    // once per IB1 segment (matching Mesa 85fda3b36405 tu_init_hw/fd6_emit_restore).
    NmEmitStatus ensure_a740_3d_static_init();
    [[nodiscard]] bool hw_3d_init_emitted() const { return hw_3d_init_emitted_; }
    [[nodiscard]] bool ccu_cntl_emitted() const { return ccu_cntl_emitted_; }
    void mark_ccu_cntl_emitted() { ccu_cntl_emitted_ = true; }
    [[nodiscard]] uint8_t sysmem_mrt_dirty_mask() const { return sysmem_mrt_dirty_mask_; }
    void set_sysmem_mrt_dirty_mask(uint8_t mask) { sysmem_mrt_dirty_mask_ = mask; }
    void reset_sysmem_mrt_dirty_mask() { sysmem_mrt_dirty_mask_ = 0xFFu; }
    [[nodiscard]] bool sysmem_fast_chain() const { return sysmem_fast_chain_; }
    void set_sysmem_fast_chain(bool v, uint32_t gras_sc_val = 0u) {
        sysmem_fast_chain_ = v;
        if (v) sysmem_fast_gras_sc_ = gras_sc_val;
    }
    void set_sysmem_fast_gras_sc(uint32_t gras_sc_val) { sysmem_fast_gras_sc_ = gras_sc_val; }
    [[nodiscard]] uint32_t sysmem_fast_gras_sc() const { return sysmem_fast_gras_sc_; }
    void invalidate_sysmem_fast_chain() { sysmem_fast_chain_ = false; }
    [[nodiscard]] uint32_t chip_id() const { return limits_.chip_id; }
    [[nodiscard]] bool is_a750() const { return limits_.chip_id == NM_ADRENO750_CHIP_ID; }
    // Adreno 830: A8XX register layout (template <chip CHIP> = A8XX); A740/A750 are A7XX.
    [[nodiscard]] bool is_a8xx() const { return limits_.chip_id == NM_ADRENO830_CHIP_ID; }
    // Mesa a7xx_gen3 properties, which Adreno 830 inherits (FD830 = a7xx_base + a7xx_gen3 + a8xx_*):
    // - ubwc_coherency_quirk: CACHE_FLUSH does not reliably clean + invalidate UCHE (Turnip
    //   tu_cmd_buffer.cc ubwc_coherency_quirk), so UCHE is CACHE_CLEANed and then CACHE_INVALIDATE7d,
    //   UBWC data is never assumed coherent through UCHE, and the barrier code takes the A750 rules.
    // - has_abs_bin_mask: 5-dword CP_SET_BIN_DATA5_OFFSET with ABS_MASK + absolute slot mask.
    // Barrier sites where the A750 rules elide *more* than A740 keep is_a750(), so A8XX gets the
    // stricter side of every choice.
    [[nodiscard]] bool has_ubwc_coherency_quirk() const { return is_a750() || is_a8xx(); }
    [[nodiscard]] bool has_abs_bin_mask() const { return is_a750() || is_a8xx(); }
    [[nodiscard]] bool has_generic_clear() const { return is_a750() || is_a8xx(); }
    [[nodiscard]] bool has_concurrent_resolve() const { return is_a750() || is_a8xx(); }
    [[nodiscard]] bool has_subpass_fence() const { return is_a750() || is_a8xx(); }
    // CP_ALWAYS_ON_COUNTER (19.2 MHz) for CP_REG_TO_MEM timestamps: 0x980 on A6XX/A7XX, 0x8e7 on
    // A8XX (Turnip reads it as __CP_ALWAYS_ON_COUNTER<CHIP>).
    [[nodiscard]] uint32_t cp_always_on_counter_reg() const {
#if NM_PM4_ENABLE_A8XX
        if (is_a8xx()) return __CP_ALWAYS_ON_COUNTER<A8XX>({}).reg;
#endif
        return __CP_ALWAYS_ON_COUNTER<A7XX>({}).reg;
    }
    // Turnip emit_counter_barrier<CHIP>: the WFI before the CP reads a GPU counter (CP_REG_TO_MEM of
    // CP_ALWAYS_ON_COUNTER) or ZPASS_DONE sample counts; A8XX also needs CP_BARRIER(1) after it.
    // counter_barrier_dwords() is its size, for ensure_budget.
    [[nodiscard]] uint32_t counter_barrier_dwords() const {
#if NM_PM4_ENABLE_A8XX
        if (is_a8xx()) return 3u;
#endif
        return 1u;
    }
    NmEmitStatus emit_counter_barrier() {
        NmEmitStatus st = emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
#if NM_PM4_ENABLE_A8XX
        if (st == NM_EMIT_OK && is_a8xx()) {
            const uint32_t one = 1u;
            st = emit_pkt7(CP_BARRIER, &one, 1);
        }
#endif
        return st;
    }
    // A8XX bin size beyond GRAS_SC_BIN_CNTL/RB_CNTL: TPL1, A2D and SP keep their own copy and every
    // RB attachment has a GMEM dimension (Turnip tu6_emit_bin_size, CHIP >= A8XX; all eight MRTs and
    // depth/stencil get the bin extent, 0 for SYSMEM). Callers emit it between RB_CNTL and
    // RB_RESOLVE_CNTL_3 like Turnip. Nothing on A7XX.
    template <chip CHIP>
    NmEmitStatus emit_bin_size_extras(uint32_t bin_w, uint32_t bin_h) {
        if constexpr (CHIP >= A8XX) {
            NmEmitStatus st = emit_reg32(TPL1_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h));
            if (st != NM_EMIT_OK) return st;
            st = emit_reg32(TPL1_A2D_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h));
            if (st != NM_EMIT_OK) return st;
            st = emit_reg32(SP_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h));
            if (st != NM_EMIT_OK) return st;
            uint32_t mrt_dims[8];
            for (int i = 0; i < 8; i++) {
                mrt_dims[i] = static_cast<uint32_t>(
                    RB_MRT_GMEM_DIMENSION_REG(CHIP, i, .width = bin_w, .height = bin_h).value);
            }
            st = emit_pkt4(RB_MRT_GMEM_DIMENSION_REG(CHIP, 0).reg, mrt_dims, 8);
            if (st != NM_EMIT_OK) return st;
            const auto depth_dim = RB_DEPTH_GMEM_DIMENSION(CHIP, .width = bin_w, .height = bin_h);
            const auto stencil_dim = RB_STENCIL_GMEM_DIMENSION(CHIP, .width = bin_w, .height = bin_h);
            static_assert(RB_STENCIL_GMEM_DIMENSION(CHIP).reg == RB_DEPTH_GMEM_DIMENSION(CHIP).reg + 1u);
            const uint32_t zs_dims[2] = {static_cast<uint32_t>(depth_dim.value),
                                         static_cast<uint32_t>(stencil_dim.value)};
            return emit_pkt4(depth_dim.reg, zs_dims, 2);
        } else {
            (void)bin_w;
            (void)bin_h;
            return NM_EMIT_OK;
        }
    }
    [[nodiscard]] bool concurrent_bin_active() const { return concurrent_bin_active_; }
    // Adreno 750 Concurrent Binning BV->BR on-chip synchronization barrier (Mesa tu_cmd_buffer.cc:518-558):
    // stalls BV until BR has completed all preceding work/cache cleans before BV reads BR-produced buffers.
    NmEmitStatus emit_a750_bv_wait_for_br(bool force = false);

    // Adreno 750 (a7xx_gen3, has_gmem_vpc_attr_buf = true) VPC/PC attr-buf GMEM configuration
    // (Mesa 85fda3b36405 tu_cmd_buffer.cc:598-621, fd6_gmem_cache.h:97-105). No-op on A740.
    NmEmitStatus emit_a750_vpc_attr_buf(bool gmem, bool already_both_threads = false);

    // Emit compute pipeline state registers using A740 CP_CONTEXT_REG_BUNCH.
    NmEmitStatus emit_compute_pipeline_state(const PersistentComputeState &state);
    // Update dispatch-dependent compute wave-size, Z-first order, and workgroup tile height registers
    // (SP_CS_CNTL_0, SP_CS_WGE_CNTL, SP_CS_WIE_CNTL_1) only when state changes.
    NmEmitStatus sync_compute_threadsize(bool thread128, uint32_t wg_tile_height = 0u,
                                         int wg_rast_z_first = -1);

    // Finalize current segment and move out completed SegmentedBatch.
    NmEmitStatus finish(SegmentedBatch &out);

private:
    static constexpr uint32_t kPostBarrierReserveDwordsA740 = 24;
    static constexpr uint32_t kPostBarrierReserveDwordsA750 = 32;
    uint32_t post_barrier_reserve_dwords() const {
        if (!limits_.emit_ib1_preamble) return 0u;
        return has_ubwc_coherency_quirk() ? kPostBarrierReserveDwordsA750 : kPostBarrierReserveDwordsA740;
    }
    static constexpr uint32_t kIb2AlignDwords = 16; // 64-byte alignment between IB1 & IB2 blocks
    static constexpr uint32_t kIb1PreambleDwordsA740 = 338;
    static constexpr uint32_t kIb1PreambleDwordsA750 = 420;
    [[nodiscard]] static uint64_t ib2_padded_dwords(uint64_t count) {
        return count == 0ULL ? 0ULL : ((count + (kIb2AlignDwords - 1ULL)) & ~uint64_t(kIb2AlignDwords - 1ULL));
    }
    [[nodiscard]] static uint64_t segment_bo_dwords(uint64_t ib1_dw, uint64_t ib2_padded_dw) {
        if (ib2_padded_dw == 0ULL) return ib1_dw;
        return ((ib1_dw + (kIb2AlignDwords - 1ULL)) & ~uint64_t(kIb2AlignDwords - 1ULL)) + ib2_padded_dw;
    }
    [[nodiscard]] uint32_t ib1_preamble_dwords() const {
        if (present_only_) return 15;
        return (is_a750() || is_a8xx()) ? kIb1PreambleDwordsA750 : kIb1PreambleDwordsA740;
    }
    NmEmitStatus ensure_budget_slow(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                                    uint32_t new_relocs, uint32_t segment_kind_flag,
                                    uint32_t extra_ib2_dwords);
    NmEmitStatus open_segment(bool is_continuation);
    // Per-register-layout bodies of the public methods of the same name (ib_writer.cpp); the
    // non-template methods pick the instantiation with NM_CHIP_DISPATCH.
    template <chip CHIP> NmEmitStatus open_segment_for(bool is_continuation);
    template <chip CHIP> NmEmitStatus ensure_a740_3d_static_init_for();
    // Per-generation static register tables written by ensure_a740_3d_static_init_for() after
    // SP_UPDATE_CNTL + WFI (A740/A750: raw magic + non-context regs; A8XX: Turnip
    // tu6_init_static_regs<A8XX>, non-context regs are KMD-owned on gen8).
    NmEmitStatus emit_a7xx_static_regs();
    NmEmitStatus emit_a8xx_static_regs();
    template <chip CHIP> NmEmitStatus emit_a750_vpc_attr_buf_for(bool gmem, bool already_both_threads);
    template <chip CHIP> NmEmitStatus emit_compute_pipeline_state_for(const PersistentComputeState &state);
    template <chip CHIP>
    NmEmitStatus sync_compute_threadsize_for(bool thread128, uint32_t wg_tile_height, int wg_rast_z_first);
    NmEmitStatus close_current_segment(bool emit_post_barrier, bool is_final_segment = false);
    NM_PM4_NOINLINE void grow_words_slow(size_t needed) {
        size_t cap = batch_.words.capacity();
        size_t next = cap ? (cap * 2u) : 4096u;
        while (next < needed) next *= 2u;
        batch_.words.reserve(next);
    }
    NM_PM4_ALWAYS_INLINE uint32_t *alloc_words(uint32_t count) {
        const size_t base = batch_.words.size();
        const size_t need = base + static_cast<size_t>(count);
        if (__builtin_expect(need > batch_.words.capacity(), 0)) {
            grow_words_slow(need);
        }
        batch_.words.resize(need);
        return batch_.words.data() + base;
    }
    NM_PM4_ALWAYS_INLINE NmEmitStatus claim_ib1_words(uint32_t count) {
        if (__builtin_expect(!segment_open_ || batch_.segments.empty(), 0)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        auto &seg = batch_.segments.back();
        const uint64_t next_bo = segment_bo_dwords(static_cast<uint64_t>(seg.word_count) + count,
                                                   current_segment_ib2_dwords_);
        if (__builtin_expect(next_bo > limits_.max_dwords_per_ib, 0)) {
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        seg.word_count += count;
        last_pkt_was_wfi_ = false;
        return NM_EMIT_OK;
    }
    NM_PM4_ALWAYS_INLINE void append_claimed_words(const uint32_t *words, uint32_t count) {
        const size_t need = batch_.words.size() + static_cast<size_t>(count);
        if (__builtin_expect(need > batch_.words.capacity(), 0)) {
            grow_words_slow(need);
        }
        batch_.words.insert(batch_.words.end(), words, words + count);
    }
    NmEmitStatus emit_sds_entry(uint32_t group_id, const uint32_t entry[3]);
    void reset_barrier_state() {
        barrier_uche_flushed_ = false;
        barrier_ccu_flushed_ = false;
        barrier_color_ccu_flushed_ = false;
        barrier_uche_invalidated_ = false;
        barrier_ccu_invalidated_ = false;
        barrier_color_ccu_invalidated_ = false;
        barrier_depth_ccu_invalidated_ = false;
        barrier_cche_invalidated_ = false;
        barrier_wfi_done_ = false;
        last_pkt_was_wfi_ = false;
        barrier_bv_wait_for_br_done_ = false;
    }
    NmEmitStatus maybe_emit_bv_wait_for_br(uint32_t dst_stages);
    uint32_t current_segment_dwords() const;
    uint32_t current_segment_ib2_dwords() const;
    uint32_t current_segment_bo_refs() const;
    uint32_t current_segment_relocs() const;

    IbLimits limits_;
    SegmentedBatch batch_;
    bool present_only_ = false;
    bool segment_open_ = false;
    bool hw_3d_init_emitted_ = false;
    bool ccu_cntl_emitted_ = false;
    uint8_t sysmem_mrt_dirty_mask_ = 0xFFu;
    bool sysmem_fast_chain_ = false;
    uint32_t sysmem_fast_gras_sc_ = 0u;
    bool concurrent_bin_active_ = false;
    int8_t last_vpc_attr_gmem_ = -1; // -1 = unknown, 0 = sysmem, 1 = gmem (caches A750 VPC_ATTR_BUF_GMEM_* + CP_THREAD_CONTROL)
    bool in_barrier_emit_ = false;
    NmBarrierOrigin barrier_origin_ = NmBarrierOrigin::Other;
    bool barrier_uche_flushed_ = false;
    bool barrier_ccu_flushed_ = false;
    bool barrier_color_ccu_flushed_ = false;
    bool barrier_uche_invalidated_ = false;
    bool barrier_ccu_invalidated_ = false;
    bool barrier_color_ccu_invalidated_ = false;
    bool barrier_depth_ccu_invalidated_ = false;
    bool barrier_cche_invalidated_ = false;
    bool barrier_wfi_done_ = false;
    bool last_pkt_was_wfi_ = false;
    bool barrier_bv_wait_for_br_done_ = false;
    bool ccu_color_multi_mrt_or_layered_ = false;
    bool seg_had_cp_reg_to_mem_ = false;
    bool seg_had_lrz_flush_ = false;
    uint32_t dirty_domains_ = NM_DIRTY_ALL;
    uint32_t current_segment_ib2_dwords_ = 0;
    uint32_t active_pass_id_ = 0;
    bool pass_unsplittable_ = false;
    bool pass_has_color_ = true;
    bool pass_has_ds_ = true;
    bool pass_has_uav_writes_ = true;
    PersistentComputeState compute_state_{};
    uint64_t gfx_bindless_va_[8] = {};
    NmResourceToken gfx_bindless_tokens_[8] = {};
    TokenIndex seg_bo_index_{}; // over batch_.bo_refs of the open segment
    uint32_t last_sds_hdr_word_ = UINT32_MAX;
    uint32_t last_sds_end_word_ = 0u;
    uint32_t last_sds_payload_dwords_ = 0u;
    uint32_t last_sds_gid_mask_ = 0u;
};

// RAII: sets the barrier origin for its lifetime and restores the previous value.
class BarrierOriginScope {
public:
    BarrierOriginScope(IbWriter &w, NmBarrierOrigin o) : w_(w), prev_(w.barrier_origin()) {
        w_.set_barrier_origin(o);
    }
    ~BarrierOriginScope() { w_.set_barrier_origin(prev_); }
    BarrierOriginScope(const BarrierOriginScope &) = delete;
    BarrierOriginScope &operator=(const BarrierOriginScope &) = delete;

private:
    IbWriter &w_;
    NmBarrierOrigin prev_;
};

// Process-wide snapshot of per-origin counters (all zero unless NATIVE_METAL_LOG_FAST_SYNC=1).
// zero: barriers with src_stages==0 || dst_stages==0; inv7: CACHE_INVALIDATE7/CACHE_FLUSH7 events.
void fast_sync_origin_counts(uint64_t zero_out[static_cast<size_t>(NmBarrierOrigin::Count)],
                             uint64_t inv7_out[static_cast<size_t>(NmBarrierOrigin::Count)]);

// Top-level batch emitter (Contract 2 -> Contract 3).
NmEmitStatus emit_command_batch(const uint8_t *batch_bytes, size_t batch_len,
                                uint64_t expected_as_generation, const IbLimits &limits,
                                SegmentedBatch &out);

// Phase 3 Layer 1 + Layer 5 + Layer 7: Sysmem 3D graphics emission helpers (sysmem_3d.cpp),
// register-for-register cross-checked against golden A740 captures 07_api_boundary__pid2909__sub1/sub3
// and 02_window_drag__pid487__sub1 (Multi-MRT).
NmEmitStatus emit_sysmem_render_pass_begin(IbWriter &writer, const NmRenderPassBeginPayload &pl,
                                           const NmRenderPassAttachmentDesc *resolve_color0 = nullptr);
// raster_order_feedback: fragment shaders of this pass read the pass's own attachments (Metal framebuffer fetch /
// programmable blending). GRAS_SC_CNTL then serializes overlapping primitives so each fragment sees the previous
// primitive's write (FLUSH_PER_OVERLAP_AND_OVERWRITE, Mesa turnip's sysmem feedback-loop setting).
NmEmitStatus emit_sysmem_render_pass_begin_mrt(IbWriter &writer, const NmRenderPassBeginPayload &pl,
                                               const NmRenderPassAttachmentDesc *resolve_colors,
                                               uint32_t resolve_mask,
                                               bool raster_order_feedback = false,
                                               const NmRenderPassAttachmentDesc *sep_stencil = nullptr,
                                               bool pass_has_draws = true);
NmEmitStatus emit_sysmem_render_pass_end(IbWriter &writer);
NmEmitStatus emit_sysmem_msaa_resolve(IbWriter &writer,
                                      const NmRenderPassAttachmentDesc &src_msaa,
                                      const NmRenderPassAttachmentDesc &dst_1x,
                                      uint32_t render_w, uint32_t render_h,
                                      uint32_t sample_count);

// Dynamic render-encoder state category bitmask for emit_metal_default_dynamic_state()
// and per-tile GMEM dynamic state reset (avoids re-emitting untouched categories on tiles k >= 1).
constexpr uint32_t NM_DYN_RESET_DEPTH_STENCIL = 1u << 0; // 12 dwords
constexpr uint32_t NM_DYN_RESET_BLEND_COLOR   = 1u << 1; //  5 dwords
constexpr uint32_t NM_DYN_RESET_DEPTH_BIAS    = 1u << 2; // 10 dwords
constexpr uint32_t NM_DYN_RESET_VIEWPORT      = 1u << 3; // 30 dwords
constexpr uint32_t NM_DYN_RESET_FS_PREFETCH   = 1u << 4; //  2 dwords
constexpr uint32_t NM_DYN_RESET_PRIM_RESTART  = 1u << 5; //  4 dwords
constexpr uint32_t NM_DYN_RESET_ALL           = 0x3Fu;   // 63 dwords

// Optional render-area clip for the per-tile GMEM load / store / clear rectangles of a pass,
// [x0, x1) x [y0, y1) in render-target pixels.
struct NmA740GmemClipRect {
    uint32_t x0 = 0u;
    uint32_t y0 = 0u;
    uint32_t x1 = 0u;
    uint32_t y1 = 0u;
};

// Phase 3 Layer 2 + Layer 5 + Layer 7 + OPT-NM1: A740 GMEM Binning & Resolve emission helpers
// (gmem_a740.cpp), cross-checked against Mesa 85fda3b36405 and golden capture 05_ycbcr_video__pid661__sub1.
NmEmitStatus emit_gmem_pass_preamble(IbWriter &writer,
                                     const NmRenderPassBeginPayload &rp,
                                     const NmA740GmemTilePlan &plan,
                                     bool raster_order_feedback = false,
                                     bool skip_ccu_setup = false,
                                     const NmRenderPassAttachmentDesc *sep_stencil = nullptr,
                                     bool concurrent_bin = false);
// Adreno 740/750 Hardware VSC Tile Visibility Binning (Mesa tu_cmd_buffer.cc + fd6_gmem.cc):
bool plan_gmem_vsc_pipes(const NmA740GmemTilePlan &plan,
                         NmA740VscPlan &out_vsc,
                         uint32_t vsc_bo_bytes = NM_A740_VSC_MIN_BO_BYTES,
                         uint32_t chip_id = NM_ADRENO740_CHIP_ID);
NmEmitStatus emit_gmem_vsc_pseudo_regs(IbWriter &writer, uint64_t vsc_bo_va,
                                       const NmA740VscPlan *vsc = nullptr);
NmEmitStatus emit_gmem_binning_pass_begin(IbWriter &writer,
                                          const NmRenderPassBeginPayload &rp,
                                          const NmA740GmemTilePlan &plan,
                                          const NmA740VscPlan &vsc,
                                          uint64_t vsc_bo_va);
NmEmitStatus emit_gmem_binning_pass_end(IbWriter &writer, uint64_t vsc_bo_va,
                                        bool flush_lrz = false,
                                        const NmA740VscPlan *vsc = nullptr,
                                        bool concurrent_bin = false);
NmEmitStatus emit_gmem_concurrent_br_done(IbWriter &writer);
struct NmGmemTileCondSkip {
    uint32_t pipe = 0u;
    uint32_t slot = 0u;
    uint32_t cond_dwords_idx = UINT32_MAX;
    uint32_t cond_start_wc = 0u;
};

NmEmitStatus emit_gmem_tile_begin(IbWriter &writer,
                                  const NmRenderPassBeginPayload &rp,
                                  const NmA740GmemTilePlan &plan,
                                  uint32_t tx,
                                  uint32_t ty,
                                  uint32_t dynamic_reset_mask = NM_DYN_RESET_ALL,
                                  uint32_t fb_fetch_desc_off = 0u,
                                  uint32_t fb_fetch_tex_count = 0u,
                                  bool emit_fb_fetch_load = true,
                                  const NmA740GmemClipRect *clip = nullptr,
                                  const NmA740VscPlan *vsc = nullptr,
                                  bool disable_sample_counter = false,
                                  const NmRenderPassAttachmentDesc *sep_stencil = nullptr,
                                  bool skip_fb_tile_begin_sync = false,
                                  bool emit_a2d_scissor = true,
                                  NmGmemTileCondSkip *partial_cond_skip = nullptr);
NmEmitStatus emit_gmem_tile_end(IbWriter &writer,
                                const NmRenderPassBeginPayload &rp,
                                const NmA740GmemTilePlan &plan,
                                const NmRenderPassAttachmentDesc *resolve_color0 = nullptr,
                                const NmA740GmemClipRect *clip = nullptr);
NmEmitStatus emit_gmem_tile_end_mrt(IbWriter &writer,
                                    const NmRenderPassBeginPayload &rp,
                                    const NmA740GmemTilePlan &plan,
                                    const NmRenderPassAttachmentDesc *resolve_colors,
                                    uint32_t resolve_mask,
                                    const NmA740GmemClipRect *clip = nullptr,
                                    bool hw_vsc_active = false,
                                    bool disable_sample_counter = false,
                                    const NmRenderPassAttachmentDesc *sep_stencil = nullptr,
                                    bool has_fb_fetch = false,
                                    NmGmemTileCondSkip *partial_cond_skip = nullptr);
NmEmitStatus emit_gmem_inter_pass_sync(IbWriter &writer);
NmEmitStatus emit_gmem_pass_epilogue(IbWriter &writer);
NmEmitStatus emit_render_pipeline_state(IbWriter &writer, const NmRenderPipelinePayload &pl,
                                        const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
                                        const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
                                        const NmRenderPipelineExt2Payload *ext2 = nullptr);
// Split pipeline emission for A740 CP_SET_DRAW_STATE (`nm04a`):
// - `emit_render_pipeline_state_immutable`: precompilable static PSO registers (100% disjoint from
//   all dynamic/bindless/VFD0/depth-bias/prefetch/const-load inline writers).
// - `emit_render_pipeline_state_dynamic`: inline-only registers (`prog_cfg_crb` incl. SP_UPDATE_CNTL
//   & SP_*_CONST_CONFIG so subsequent CP_LOAD_STATE6 constants/UBOs see the new constlen immediately,
//   plus VFD_CNTL_0, SP_PS_INITIAL_TEX_LOAD_CNTL, GRAS_SU_CNTL, GRAS_CL_CNTL, VPC/PC RAST_CNTL,
//   RB/GRAS DEPTH_PLANE_CNTL).
NmEmitStatus emit_render_pipeline_state_immutable(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr);
NmEmitStatus emit_render_pipeline_state_dynamic(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr,
    bool binning_only = false);
// VS-only pipeline emission for Adreno 7XX HW VSC BINNING_PASS (CP_SET_MODE=1):
// emits ONLY VS/VPC/PC/VFD/primitive/LRZ-depth-plane state with FS explicitly disabled
// (SP_PS_CONFIG.enabled=0, SP_PS_CONST_CONFIG.enabled=0, SP_UPDATE_CNTL.fs_state=0) and
// NEVER emits SP_PS_CNTL_0 or binds combined VS+FS SDS (Mesa tu_cmd_buffer.cc:1180-1195).
NmEmitStatus emit_render_pipeline_state_binning_vs_only(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr);
NmEmitStatus emit_render_pipeline_state_binning_immutable(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr);
NmEmitStatus emit_render_pipeline_state_binning_dynamic(
    IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr);
NmEmitStatus emit_viewport_scissor_state(IbWriter &writer, const NmViewportScissorPayload &pl);
NmEmitStatus emit_viewports_scissors_state(IbWriter &writer, const NmViewportScissorPayload *pls,
                                           uint32_t count, uint32_t max_rt_w = 0, uint32_t max_rt_h = 0);
// A8XX PC_VS_INPUT_CNTL.SIDEBAND_CNT of a pipeline: how many VS system values (vertex id, instance
// id) VFD writes besides the fetched attributes. Pass it to emit_vertex_input_state for the bound
// pipeline; A740/A750 ignore it.
uint32_t a8xx_vs_sideband_cnt(const NmRenderPipelinePayload &pl);
NmEmitStatus emit_vertex_input_state(IbWriter &writer, const NmVertexInputPayload &pl,
                                     uint32_t vs_sideband_cnt);
NmEmitStatus emit_vertex_input_buffers_only(IbWriter &writer, const NmVertexInputPayload &pl);
NmEmitStatus emit_depth_stencil_state(IbWriter &writer, const NmDepthStencilPayload &pl);
NmEmitStatus emit_depth_bias_state(IbWriter &writer, float depth_bias, float slope_scale,
                                   float clamp, uint32_t depth_clip_clamp, uint32_t flags,
                                   uint32_t fallback_cull_mode, bool fallback_front_cw);
NmEmitStatus emit_blend_color_state(IbWriter &writer, float r, float g, float b, float a);
NmEmitStatus emit_metal_default_dynamic_state(IbWriter &writer, uint32_t render_w, uint32_t render_h,
                                              uint32_t reset_mask = NM_DYN_RESET_ALL);
// Shared-exponent RGB9E5 packing of a float clear colour (Mesa util/format_rgb9e5.h
// float3_to_rgb9e5): used for GMEM BLIT_EVENT_CLEAR and SYSMEM R32_UINT A2D clears.
uint32_t pack_rgb9e5(float r, float g, float b);

// Intra-pass Adreno 750/A7XX Sysmem Hardware LRZ (Low-Resolution Z Early Depth Rejection).
struct NmSysmemLrzState {
    bool active = false;                 // Pass has valid cleared LRZ buffer bound
    bool valid = false;                  // LRZ contents remain valid for remaining draws in pass
    bool dirty = false;                  // Re-evaluate & emit LRZ regs before next draw
    bool zmode_dirty = false;            // Re-evaluate & emit DEPTH_PLANE_CNTL (EARLY_Z_LATE_Z) before next draw
    bool disable_write_for_rp = false;   // Permanently disable lrz_write for rest of pass
    bool is_gmem_binning = false;        // VSC BINNING_PASS mode: enforce strict Mesa tu_lrz binning write guards
    bool is_reuse = false;               // Reused cross-pass LRZ slot (NM_LOAD_ACTION_LOAD)
    bool color_written_with_z_test = false;
    uint8_t prev_dir = 0u;               // 0=UNKNOWN, 1=LESS(LE), 2=GREATER(GE)
    // Pipeline-derived LRZ inputs updated on NM_CMD_BIND_RENDER_PIPELINE:
    bool pipe_force_late_z = false;      // writes_z, writes_sref, no_earlyz (disables LRZ)
    bool pipe_fs_kill_fragments = false; // discard/kill or writes_smask (disables lrz_write only, allows EARLY_Z_LATE_Z)
    bool pipe_sample_shading = false;    // per-sample FS (incompatible with EARLY_Z_LATE_Z)
    bool pipe_alpha_to_coverage = false;
    bool pipe_blend_reads_or_partial = false;
    bool pipe_all_color_writes_skipped = false;
    bool has_depth_plane = true;
    bool ds_is_s8_only = false;
    // Dedup cache for emitted GRAS_LRZ_CNTL / GRAS_LRZ_CNTL2 / RB_LRZ_CNTL / DEPTH_PLANE_CNTL:
    bool last_regs_valid = false;
    uint32_t last_gras_lrz_cntl = 0u;
    uint32_t last_gras_lrz_cntl2 = 0u;
    uint32_t last_rb_lrz_cntl = 0u;
    bool last_z_mode_valid = false;
    uint32_t last_z_mode = 0u;
    // Cross-pass persistence metadata (-1 when intra-pass-only):
    int32_t tracker_slot = -1;
    bool keep_for_next_pass = false;
};

NmEmitStatus emit_sysmem_lrz_begin(IbWriter &writer, uint64_t lrz_scratch_va,
                                   uint32_t lrz_scratch_bytes,
                                   const NmRenderPassBeginPayload &rp,
                                   NmSysmemLrzState &lrz_out,
                                   bool is_reuse = false,
                                   uint32_t saved_clear_depth_bits = 0u,
                                   bool defer_lrz_clear_event = false);
NmEmitStatus emit_sysmem_lrz_clear_event_only(IbWriter &writer);
NmEmitStatus emit_sysmem_lrz_update_for_draw(IbWriter &writer, NmSysmemLrzState &lrz,
                                             const NmDepthStencilPayload &ds, bool ds_valid);
NmEmitStatus emit_sysmem_lrz_end(IbWriter &writer, NmSysmemLrzState &lrz);

// Adreno 7xx (`a7xx_gen2` A732/A740/A750) hardware occlusion query scratch-slot helpers.
// Each unique pass offset maps to a 32B scratch slot `[begin@+0, accum@+8, end@+16]` so
// `CP_EVENT_WRITE7(ZPASS_DONE)` safely accumulates across both SYSMEM and GMEM multi-bin tiles
// without overflowing adjacent 8B Metal slots in `visibilityResultBuffer`.
struct NmOqSlotDesc {
    uint64_t offset = 0ULL;
    uint32_t mode = 0u;
    bool closed_in_pass = false;
};

NmEmitStatus emit_oq_init(IbWriter &writer, uint64_t oq_scratch_va, uint32_t slot_count,
                          bool wait_mem_writes = true);
NmEmitStatus emit_oq_begin(IbWriter &writer, uint64_t slot_va, bool need_wfi);
NmEmitStatus emit_oq_end(IbWriter &writer, uint64_t slot_va);
NmEmitStatus emit_oq_epilogue(IbWriter &writer, uint64_t oq_scratch_va, uint64_t vis_buf_va,
                              bool vis_accumulate, const NmOqSlotDesc *slots, uint32_t slot_count);
NmEmitStatus emit_graphics_constants(IbWriter &writer, uint32_t stage, uint32_t dst_off_vec4s,
                                     const uint8_t *data, uint32_t byte_len);
NmEmitStatus emit_graphics_constants_indirect(IbWriter &writer, uint32_t stage, uint32_t dst_off_vec4s,
                                              uint64_t src_va, uint32_t num_vec4s);
NmEmitStatus emit_graphics_bindless(IbWriter &writer, uint32_t slot, uint64_t bindless_va,
                                    bool emit_update_cntl = true);
NmEmitStatus emit_graphics_bindless_update(IbWriter &writer, uint8_t slot_mask = 0xFFu);
NmEmitStatus emit_compute_bindless(IbWriter &writer, uint32_t slot, uint64_t bindless_va);
NmEmitStatus emit_shader_ubo_state(IbWriter &writer, uint32_t stage, uint32_t ubo_idx,
                                   uint64_t va, uint64_t size_bytes);
NmEmitStatus emit_fs_prefetch_state(IbWriter &writer, const NmFsPrefetchPayload &pl);

// Optional 8-byte payload flags for NM_CMD_DRAW_INDEXED_PRIMITIVES[_INDIRECT] SPI overrides.
// When payload_bytes == 0 (default Metal behavior), primitive restart is ENABLED with
// index 0xFFFF (UInt16) or 0xFFFFFFFF (UInt32).
constexpr uint32_t NM_PRIM_RESTART_FLAG_DISABLE      = 1u << 0;
constexpr uint32_t NM_PRIM_RESTART_FLAG_CUSTOM_INDEX = 1u << 1;

NmEmitStatus emit_draw_primitives(IbWriter &writer, uint32_t prim_type, uint32_t vertex_start,
                                  uint32_t vertex_count, uint32_t instance_count,
                                  uint32_t base_instance, uint32_t vs_dp_offset_vec4 = 0,
                                  uint32_t vs_dp_dwords = 0,
                                  bool emit_prim_restart = true,
                                  bool emit_vfd_idx_off = true,
                                  bool emit_vfd_inst_off = true,
                                  bool emit_vs_dp = true);
NmEmitStatus emit_draw_indexed_primitives(IbWriter &writer, uint32_t prim_type, uint64_t idx_va,
                                          uint32_t index_type, uint32_t index_count,
                                          uint32_t instance_count, int32_t vertex_offset,
                                          uint32_t base_instance, uint64_t idx_bytes,
                                          uint32_t vs_dp_offset_vec4 = 0,
                                          uint32_t vs_dp_dwords = 0,
                                          bool prim_restart_enable = true,
                                          bool has_custom_restart_index = false,
                                          uint32_t custom_restart_index = 0,
                                          bool emit_prim_restart = true,
                                          bool emit_vfd_idx_off = true,
                                          bool emit_vfd_inst_off = true,
                                          bool emit_vs_dp = true);
NmEmitStatus emit_draw_primitives_indirect(IbWriter &writer, uint32_t prim_type,
                                           uint64_t indirect_va, uint32_t draw_count,
                                           uint32_t stride, uint32_t vs_dp_dst_off = 0,
                                           bool emit_wfm = true,
                                           bool emit_prim_restart = true);
NmEmitStatus emit_draw_indexed_primitives_indirect(IbWriter &writer, uint32_t prim_type,
                                                   uint64_t idx_va, uint32_t index_type,
                                                   uint32_t max_indices, uint64_t indirect_va,
                                                   uint32_t draw_count, uint32_t stride,
                                                   uint32_t vs_dp_dst_off = 0,
                                                   bool prim_restart_enable = true,
                                                   bool has_custom_restart_index = false,
                                                   uint32_t custom_restart_index = 0,
                                                   bool emit_wfm = true,
                                                   bool emit_prim_restart = true);

// Serialize a SegmentedBatch to a standard Mesa .rd file (RD_CHIP_ID = chip_id, A740 by default)
// so every unit test can cross-check emitted PM4 with cffdump.
NmEmitStatus serialize_segmented_batch_to_rd(const SegmentedBatch &batch,
                                             uint64_t base_ib_va,
                                             std::vector<uint8_t> &rd_out,
                                             uint32_t chip_id = NM_ADRENO740_CHIP_ID);

} // namespace nm::pm4
