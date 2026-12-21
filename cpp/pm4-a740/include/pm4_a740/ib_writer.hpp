// SPDX-License-Identifier: MIT
// Contract 3: Bounds-checked, auto-segmenting Adreno 740 IB writer.
// Zero raw pointer writes; splits only at legal pass boundaries and explicitly
// restores cross-IB hardware state + barrier.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/gmem_a740.h"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/pm4_a740_cabi.h"

namespace nm::pm4 {

struct IbLimits {
    uint32_t max_dwords_per_ib = 16384;
    uint32_t max_bo_refs_per_ib = 256;
    uint32_t max_relocs_per_ib = 1024;
    uint32_t max_segments = NM_MAX_IB_SEGMENTS_PER_SUBMIT;
    bool emit_ib1_preamble = true;
    uint32_t chip_id = nm::kPm4DefaultChipId;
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
    /* iceland NMF3 (NM_A840_BORDER): gen8 TPL1 border-colour table (0 = no BASE registers). */
    uint64_t border_table_va = 0ULL;
    uint32_t border_table_bytes = 0u;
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

// Largest SP_xS_CNTL_0.BRANCHSTACK a shader can carry. The field is 7 bits (a6xx.xml bits 13..19), and ir3
// programs align(MIN2(branchstack, max_branchstack), 2) with max_branchstack = 64 on every gen >= 5 (Mesa
// ir3_shader_branchstack_hw(), ir3_compiler.c; Turnip writes it unchanged). 64 is therefore a normal value for
// a shader with deep flow control, not a corrupt one.
constexpr uint32_t kIr3MaxBranchstack = 64u;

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
    bool early_preamble = false;
    bool round_robin_mode = false;
    bool bindless_tex = false;
    bool bindless_samp = false;
    bool bindless_uav = true;
    bool bindless_ubo = false;
    bool wg_rast_z_first = false;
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
    IbWriter(IbLimits limits, SegmentedBatch &&recycled);
    void reserve_words(size_t n) {
        if (n > batch_.words.capacity()) batch_.words.reserve(n);
    }

    // Begin/End pass tracking for Contract 3 unsplittable-pass enforcement.
    NmEmitStatus begin_pass(uint32_t pass_id, bool unsplittable);
    NmEmitStatus end_pass(uint32_t pass_id);
    [[nodiscard]] bool in_pass() const { return active_pass_id_ != 0; }
    [[nodiscard]] bool in_unsplittable_pass() const { return active_pass_id_ != 0 && pass_unsplittable_; }

    // Pre-emission budget check. At a legal split point (not in a pass), closes the
    // current IB segment, opens a new one, emits pre-barrier and restores persistent state.
    // Inside a pass that exceeds limits, returns NM_EMIT_ERR_UNSPLITTABLE_PASS (never degrades).
    NmEmitStatus ensure_budget(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                               uint32_t new_relocs, uint32_t segment_kind_flag,
                               uint32_t extra_ib2_dwords = 0u);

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
    // Emit A740 CP_SET_DRAW_STATE(.disable_all_groups = true) to cleanly clear active SDS groups.
    NmEmitStatus emit_disable_all_draw_states();

    // Query whether a BO token is already deduplicated on the current open segment.
    [[nodiscard]] bool has_bo_ref(const NmResourceToken &token) const;

    // Record BO reference & reloc on current segment (deduplicating BO tokens per segment).
    NmEmitStatus add_bo_ref(const NmResourceToken &token);
    NmEmitStatus add_reloc(const NmRelocEntry &reloc);
    void add_fence(const NmFenceDependency &fence);

    // Update cached persistent compute pipeline & bindless state (re-emitted automatically across IB splits).
    void set_compute_state(const PersistentComputeState &state);
    void set_compute_bindless(uint32_t slot, uint64_t va, const NmResourceToken &token);
    [[nodiscard]] const PersistentComputeState &compute_state() const { return compute_state_; }
    [[nodiscard]] uint32_t segment_count() const { return static_cast<uint32_t>(batch_.segments.size()); }
    // IB1 words emitted so far across all segments. A record-only scratch writer (one segment,
    // no preamble) uses it to mark word offsets inside a recorded GMEM draw body.
    [[nodiscard]] uint32_t word_count() const { return static_cast<uint32_t>(batch_.words.size()); }

    // Safe packet emission helpers (all bounds-checked against current segment budget).
    NmEmitStatus emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count);
    NmEmitStatus emit_reg32(struct fd_reg_pair reg);
    NmEmitStatus emit_reg64(struct fd_reg_pair reg_lo, uint64_t value);
    NmEmitStatus emit_pkt7(enum adreno_pm4_type3_packets opcode, const uint32_t *payload, uint32_t count);
    NmEmitStatus emit_context_reg_bunch(const std::pair<uint32_t, uint32_t> *reg_vals, size_t count);
    NmEmitStatus emit_context_reg_bunch(const std::vector<std::pair<uint32_t, uint32_t>> &reg_vals);
    NmEmitStatus emit_raw_words(const uint32_t *words, uint32_t count);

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
    // Gen8 (patch 0025): the A840 FastSync barrier keeps its own domain model (a840_pkt7_dirty_domains in
    // ib_writer.cpp); the A7XX callers' hints add nothing there, and the A7XX compute-to-compute shortcut
    // (emit_a740_uche_coherent_barrier, chosen when only UCHE is dirty) is never taken on gen8.
    void mark_dirty(uint32_t domains) {
        if constexpr (!nm::kPm4Gen8) dirty_domains_ |= domains;
        else (void)domains;
    }
    [[nodiscard]] uint32_t dirty_domains() const { return dirty_domains_; }
    // W12 G11 (UniXNU/NativeMetal c546e5d6, BSD-2-Clause-Patent): true when the last dword run written into
    // the current segment is a bare CP_WAIT_FOR_IDLE (pkt7, 0 payload). Every other emit clears it. Lets a
    // sysmem pass begin skip a second WFI straight after one. Off: NATIVE_METAL_DISABLE_WFI_DEDUP=1.
    [[nodiscard]] bool last_pkt_was_wfi() const;
    [[nodiscard]] bool is_pure_uche_dirty() const {
        return !nm::kPm4Gen8 && dirty_domains_ == NM_DIRTY_UCHE_WRITE;
    }
    // FastSync on the Adreno 840: the caches that packets emitted since their last clean may have written
    // (the per-domain model of UniXNU/NativeMetal pull request 69, after Turnip's tu_cache_state). A barrier
    // cleans only the domains set here; see emit_a840_fast_sync_barrier. Gen8 uses the CCU colour, CCU depth,
    // blit cache and UCHE bits of NmDirtyDomain only.

    // Emit A740 barrier sequence (CP_EVENT_WRITE7 + CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE).
    NmEmitStatus emit_a740_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu);
    NmEmitStatus emit_a740_barrier_ex(bool flush_writes, bool invalidate_reads, bool clean_ccu,
                                      uint32_t src_stages, uint32_t dst_stages, uint32_t resource_hints,
                                      bool a830_ordered = false);
    // Mesa Turnip UCHE-coherent compute->compute barrier: WFI + CP_CCHE_INVALIDATE only
    // (preserves NM_DIRTY_UCHE_WRITE so any later CCU/indirect/blit/end-of-CB boundary flushes to DRAM).
    NmEmitStatus emit_a740_uche_coherent_barrier();

    // Emit lightweight SYSMEM RB-color -> TPL1 framebuffer-fetch barrier:
    // CCU_CLEAN_COLOR + CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE + CACHE_INVALIDATE7
    // (keeps CCU color/depth lines hot without CCU_INVALIDATE or CACHE_CLEAN).
    NmEmitStatus emit_a740_fb_fetch_barrier();

    // OPT-NM1: Emit on-chip GMEM RB -> TPL1/UCHE framebuffer-fetch barrier inside a GMEM tile
    // (Mesa tu_cmd_buffer.cc:5908-5960, 6182-6215): WFI + CACHE_INVALIDATE7 + WFI
    // (zero CCU_CLEAN_COLOR, zero DDR flush).
    NmEmitStatus emit_a740_gmem_fb_fetch_barrier();

    // iceland FBF (0038), Adreno 840 sysmem passes: the drain before a draw that reads the attachments it renders to
    // (Metal framebuffer fetch), in the order of lenzhang/UniXNU-xiaomipad8pro's Turnip patch 0007 (MIT; Turnip's
    // tu6_emit_flushes order): CCU_CLEAN_COLOR, CCU_CLEAN_DEPTH, CACHE_INVALIDATE7 (UCHE), CCU_RESOLVE_CLEAN (blit
    // cache), CP_WAIT_MEM_WRITES, CP_WAIT_FOR_IDLE, CP_WAIT_FOR_ME: kA840FbFeedbackDrainDwords dwords, never coalesced.
    static constexpr uint32_t kA840FbFeedbackDrainDwords = 11u;
    NmEmitStatus emit_a840_sysmem_fb_feedback_drain();

    // Emit mandatory Adreno 740/750 static non-context + context init
    // once per IB1 segment (matching Mesa 85fda3b36405 tu_init_hw/fd6_emit_restore).
    NmEmitStatus ensure_a740_3d_static_init();
    [[nodiscard]] bool hw_3d_init_emitted() const { return hw_3d_init_emitted_; }
    [[nodiscard]] uint32_t chip_id() const { return limits_.chip_id; }
    [[nodiscard]] bool is_a750() const { return limits_.chip_id == NM_ADRENO750_CHIP_ID; }
    // a7xx_gen3 properties that A8XX inherits (a8xx devices list a7xx_gen3: ubwc_coherency_quirk,
    // has_gmem_vpc_attr_buf): the A750 paths that key on them apply on gen8 too.
    [[nodiscard]] bool is_a7xx_gen3_or_gen8() const { return nm::kPm4Gen8 || is_a750(); }
    [[nodiscard]] bool is_a840() const { return limits_.chip_id == NM_ADRENO840_CHIP_ID; }

    // Adreno 750 (a7xx_gen3, has_gmem_vpc_attr_buf = true) VPC/PC attr-buf GMEM configuration
    // (Mesa 85fda3b36405 tu_cmd_buffer.cc:598-621, fd6_gmem_cache.h:97-105). No-op on A740.
    NmEmitStatus emit_a750_vpc_attr_buf(bool gmem, bool already_both_threads = false);

    // NM0 Gen8 (A830 / A840): RB_CCU_CACHE_CNTL + VPC/PC attr / pos / bv_pos GMEM buffers for one mode
    // (Mesa 85fda3b tu_cmd_buffer.cc emit_rb_ccu_cntl<A8XX> + emit_vpc_attr_buf<A8XX>). No-op on A7XX.
    NmEmitStatus emit_a8xx_ccu_vpc(bool gmem, bool already_both_threads = false);
    // NM0 Gen8 static registers (Mesa 85fda3b tu6_init_static_regs<A8XX>: a8xx_base_raw_magic_regs, no
    // KMD-owned non-context regs). Called from ensure_a740_3d_static_init on the A8XX instance only.
    NmEmitStatus emit_a8xx_static_regs();
    // NM0 Gen8 per-bin size registers (Mesa 85fda3b tu6_emit_bin_size, CHIP >= A8XX block): TPL1 / A2D /
    // SP bin size and the RB MRT / depth / stencil GMEM dimensions (0 x 0 in sysmem). No-op on A7XX.
    NmEmitStatus emit_a8xx_bin_size(uint32_t bin_w, uint32_t bin_h);

    // Emit compute pipeline state registers using A740 CP_CONTEXT_REG_BUNCH.
    NmEmitStatus emit_compute_pipeline_state(const PersistentComputeState &state);

    // Finalize current segment and move out completed SegmentedBatch.
    NmEmitStatus finish(SegmentedBatch &out);

private:
    static constexpr uint32_t kPostBarrierReserveDwords = 24;
    uint32_t post_barrier_reserve_dwords() const {
        return limits_.emit_ib1_preamble ? kPostBarrierReserveDwords : 0u;
    }
    static constexpr uint32_t kIb2AlignDwords = 16; // 64-byte alignment between IB1 & IB2 blocks
    static constexpr uint32_t kIb1PreambleDwordsA740 = 338;
    static constexpr uint32_t kIb1PreambleDwordsA750 = 386;
    static constexpr uint32_t kStateRestoreReserveDwordsA740 = 434;
    static constexpr uint32_t kStateRestoreReserveDwordsA750 = 482;
    [[nodiscard]] static uint64_t ib2_padded_dwords(uint64_t count) {
        return count == 0ULL ? 0ULL : ((count + (kIb2AlignDwords - 1ULL)) & ~uint64_t(kIb2AlignDwords - 1ULL));
    }
    [[nodiscard]] static uint64_t segment_bo_dwords(uint64_t ib1_dw, uint64_t ib2_padded_dw) {
        if (ib2_padded_dw == 0ULL) return ib1_dw;
        return ((ib1_dw + (kIb2AlignDwords - 1ULL)) & ~uint64_t(kIb2AlignDwords - 1ULL)) + ib2_padded_dw;
    }
    // A8XX: upper bounds (checked by the host test against the emitted preamble).
    static constexpr uint32_t kIb1PreambleDwordsA8xx = 448;
    static constexpr uint32_t kStateRestoreReserveDwordsA8xx = 544;
    [[nodiscard]] uint32_t ib1_preamble_dwords() const {
        if constexpr (nm::kPm4Gen8) return kIb1PreambleDwordsA8xx;
        return is_a750() ? kIb1PreambleDwordsA750 : kIb1PreambleDwordsA740;
    }
    [[nodiscard]] uint32_t state_restore_reserve_dwords() const {
        if constexpr (nm::kPm4Gen8) return kStateRestoreReserveDwordsA8xx;
        return is_a750() ? kStateRestoreReserveDwordsA750 : kStateRestoreReserveDwordsA740;
    }

    NmEmitStatus open_segment(bool is_continuation);
    NmEmitStatus close_current_segment(bool emit_post_barrier);
    NmEmitStatus claim_ib1_words(uint32_t count);
    void append_claimed_words(const uint32_t *words, uint32_t count);
#if NM_PM4_GEN8
    // emit_a740_barrier on the Adreno 840 with FastSync (built in since iceland 0046): same decisions, the cleans
    // limited to dirty domains, cleans and invalidates behind one CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE.
    NmEmitStatus emit_a840_fast_sync_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu,
                                             uint32_t src_stages = 0u, uint32_t dst_stages = 0u,
                                             uint32_t resource_hints = 0u);
#endif
    void reset_barrier_state() {
        barrier_uche_flushed_ = false;
        barrier_ccu_flushed_ = false;
        barrier_uche_invalidated_ = false;
        barrier_ccu_invalidated_ = false;
        barrier_cche_invalidated_ = false;
        barrier_wfi_done_ = false;
        last_pkt_was_wfi_ = false;  // W12 G11
    }
    uint32_t current_segment_dwords() const;
    uint32_t current_segment_ib2_dwords() const;
    uint32_t current_segment_bo_refs() const;
    uint32_t current_segment_relocs() const;

    IbLimits limits_;
    SegmentedBatch batch_;
    bool segment_open_ = false;
    bool hw_3d_init_emitted_ = false;
    bool in_barrier_emit_ = false;
    bool barrier_uche_flushed_ = false;
    bool barrier_ccu_flushed_ = false;
    bool barrier_uche_invalidated_ = false;
    bool barrier_ccu_invalidated_ = false;
    bool barrier_cche_invalidated_ = false;
    bool barrier_wfi_done_ = false;
    bool last_pkt_was_wfi_ = false;  // W12 G11, see last_pkt_was_wfi()
    uint32_t dirty_domains_ = NM_DIRTY_ALL;
    uint32_t current_segment_ib2_dwords_ = 0;
    uint32_t active_pass_id_ = 0;
    bool pass_unsplittable_ = false;
    PersistentComputeState compute_state_{};
    TokenIndex seg_bo_index_{}; // over batch_.bo_refs of the open segment
};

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
// clear_render_area: the A2D clears of the load action Clear cover the render area (render_width x render_height,
// from the origin) instead of the whole attachment, as Mesa turnip's clear_sysmem_attachment does (its coords are
// the render area). The emitter sets it on the Adreno 840 only (iceland 0030).
NmEmitStatus emit_sysmem_render_pass_begin_mrt(IbWriter &writer, const NmRenderPassBeginPayload &pl,
                                               const NmRenderPassAttachmentDesc *resolve_colors,
                                               uint32_t resolve_mask,
                                               bool raster_order_feedback = false,
                                               const NmRenderPassAttachmentDesc *sep_stencil = nullptr,
                                               bool clear_render_area = false,
                                               bool reuse_inactive_mrt = false);
NmEmitStatus emit_sysmem_render_pass_end(IbWriter &writer, bool a830_ordered = false);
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
                                     const NmRenderPassAttachmentDesc *sep_stencil = nullptr);
// Adreno 740/750 Hardware VSC Tile Visibility Binning (Mesa tu_cmd_buffer.cc + fd6_gmem.cc):
bool plan_gmem_vsc_pipes(const NmA740GmemTilePlan &plan, NmA740VscPlan &out_vsc);
NmEmitStatus emit_gmem_binning_pass_begin(IbWriter &writer,
                                          const NmRenderPassBeginPayload &rp,
                                          const NmA740GmemTilePlan &plan,
                                          const NmA740VscPlan &vsc,
                                          uint64_t vsc_bo_va);
NmEmitStatus emit_gmem_binning_pass_end(IbWriter &writer, uint64_t vsc_bo_va, bool flush_lrz = false);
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
                                  const NmRenderPassAttachmentDesc *sep_stencil = nullptr);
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
                                    const NmRenderPassAttachmentDesc *sep_stencil = nullptr);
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
    const NmRenderPipelineExt2Payload *ext2 = nullptr);
NmEmitStatus emit_viewport_scissor_state(IbWriter &writer, const NmViewportScissorPayload &pl);
NmEmitStatus emit_viewports_scissors_state(IbWriter &writer, const NmViewportScissorPayload *pls,
                                           uint32_t count, uint32_t max_rt_w = 0, uint32_t max_rt_h = 0);
// `vs_sideband_cnt` (gen8 PC_VS_INPUT_CNTL only; see gen8_vs_sideband_cnt) is ignored on A7XX.
NmEmitStatus emit_vertex_input_state(IbWriter &writer, const NmVertexInputPayload &pl,
                                     uint32_t vs_sideband_cnt = 0u);
// Gen8 PC_VS_INPUT_CNTL.SIDEBAND_CNT of a pipeline: the VS system values VFD delivers besides the
// attributes (vertex id, instance id, view id; Turnip tu6_emit_vfd_dest CHIP >= A8XX). NativeMetal
// programs VFD_CNTL_1 REGID4VIEWID = invalid, so only vertex / instance id can count.
inline uint32_t gen8_vs_sideband_cnt(const NmRenderPipelinePayload &pl) {
    return (pl.vfd_vertex_regid < 0xFCu ? 1u : 0u) + (pl.vfd_instance_regid < 0xFCu ? 1u : 0u);
}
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
    bool is_gmem_binning = false;        // VSC BINNING_PASS mode: strict Mesa tu_lrz binning write guards (iceland 0088)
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
                                   uint32_t saved_clear_depth_bits = 0u);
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
NmEmitStatus emit_graphics_bindless_update(IbWriter &writer);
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
                                  bool emit_prim_restart = true);
NmEmitStatus emit_draw_indexed_primitives(IbWriter &writer, uint32_t prim_type, uint64_t idx_va,
                                          uint32_t index_type, uint32_t index_count,
                                          uint32_t instance_count, int32_t vertex_offset,
                                          uint32_t base_instance, uint64_t idx_bytes,
                                          uint32_t vs_dp_offset_vec4 = 0,
                                          uint32_t vs_dp_dwords = 0,
                                          bool prim_restart_enable = true,
                                          bool has_custom_restart_index = false,
                                          uint32_t custom_restart_index = 0,
                                          bool emit_prim_restart = true);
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

// Serialize a SegmentedBatch to a standard Mesa .rd file (chip_id = 0x43050a01)
// so every unit test can cross-check emitted PM4 with cffdump.
#if NM_PM4_GEN8
extern std::atomic<uint64_t> g_pm4_a840_fast_sync_barriers;
// iceland I76S (0046): FastSync on the Adreno 840, built in; off with NATIVE_METAL_DISABLE_FAST_SYNC=1 or the boot
// word nm-fast-sync=0 (ib_writer.cpp). Read once per process.
bool a840_fast_sync_enabled();
#endif
// iceland FBF (0038): the single-prim mode of a sysmem pass whose draws read its attachments (sysmem_3d.cpp;
// NATIVE_METAL_FB_FETCH_SPM=1 on the Adreno 840 picks FLUSH_PER_OVERLAP).
enum a6xx_single_prim_mode sysmem_feedback_single_prim_mode(bool a840);

NmEmitStatus serialize_segmented_batch_to_rd(const SegmentedBatch &batch,
                                             uint64_t base_ib_va,
                                             std::vector<uint8_t> &rd_out);

} // namespace nm::pm4
