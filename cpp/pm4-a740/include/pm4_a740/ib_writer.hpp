// SPDX-License-Identifier: MIT
// Contract 3: Bounds-checked, auto-segmenting Adreno 740 IB writer.
// Zero raw pointer writes; splits only at legal pass boundaries and explicitly
// restores cross-IB hardware state + barrier.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/mesa_a740_regs.hpp"

namespace nm::pm4 {

struct IbLimits {
    uint32_t max_dwords_per_ib = 16384;
    uint32_t max_bo_refs_per_ib = 256;
    uint32_t max_relocs_per_ib = 1024;
    uint32_t max_segments = NM_MAX_IB_SEGMENTS_PER_SUBMIT;
};

struct PersistentComputeState {
    bool valid = false;
    uint64_t shader_va = 0;
    uint32_t constlen_vec4s = 0;
    uint32_t full_regs = 0;
    uint32_t half_regs = 0;
    uint32_t branchstack = 0;
    NmResourceToken shader_token{};
};

struct SegmentedBatch {
    std::vector<uint32_t> words;
    std::vector<NmIbSegmentDesc> segments;
    std::vector<NmResourceToken> bo_refs;
    std::vector<NmRelocEntry> relocs;
    std::vector<NmFenceDependency> fences;
};

class IbWriter {
public:
    explicit IbWriter(IbLimits limits = IbLimits{});

    // Begin/End pass tracking for Contract 3 unsplittable-pass enforcement.
    NmEmitStatus begin_pass(uint32_t pass_id, bool unsplittable);
    NmEmitStatus end_pass(uint32_t pass_id);
    [[nodiscard]] bool in_pass() const { return active_pass_id_ != 0; }
    [[nodiscard]] bool in_unsplittable_pass() const { return active_pass_id_ != 0 && pass_unsplittable_; }

    // Pre-emission budget check. At a legal split point (not in a pass), closes the
    // current IB segment, opens a new one, emits pre-barrier and restores persistent state.
    // Inside a pass that exceeds limits, returns NM_EMIT_ERR_UNSPLITTABLE_PASS (never degrades).
    NmEmitStatus ensure_budget(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                               uint32_t new_relocs, uint32_t segment_kind_flag);

    // Record BO reference & reloc on current segment (deduplicating BO tokens per segment).
    NmEmitStatus add_bo_ref(const NmResourceToken &token);
    NmEmitStatus add_reloc(const NmRelocEntry &reloc);
    void add_fence(const NmFenceDependency &fence);

    // Update cached persistent compute pipeline state (re-emitted automatically across IB splits).
    void set_compute_state(const PersistentComputeState &state);
    [[nodiscard]] const PersistentComputeState &compute_state() const { return compute_state_; }

    // Safe packet emission helpers (all bounds-checked against current segment budget).
    NmEmitStatus emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count);
    NmEmitStatus emit_reg32(struct fd_reg_pair reg);
    NmEmitStatus emit_reg64(struct fd_reg_pair reg_lo, uint64_t value);
    NmEmitStatus emit_pkt7(enum adreno_pm4_type3_packets opcode, const uint32_t *payload, uint32_t count);
    NmEmitStatus emit_context_reg_bunch(const std::vector<std::pair<uint32_t, uint32_t>> &reg_vals);

    // Emit A740 barrier sequence (CP_EVENT_WRITE7 + CP_WAIT_MEM_WRITES + CP_WAIT_FOR_IDLE).
    NmEmitStatus emit_a740_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu);

    // Emit compute pipeline state registers using A740 CP_CONTEXT_REG_BUNCH.
    NmEmitStatus emit_compute_pipeline_state(const PersistentComputeState &state);

    // Finalize current segment and move out completed SegmentedBatch.
    NmEmitStatus finish(SegmentedBatch &out);

private:
    static constexpr uint32_t kPostBarrierReserveDwords = 6;
    static constexpr uint32_t kStateRestoreReserveDwords = 48;

    NmEmitStatus open_segment(bool is_continuation);
    NmEmitStatus close_current_segment(bool emit_post_barrier);
    NmEmitStatus push_word(uint32_t word);
    uint32_t current_segment_dwords() const;
    uint32_t current_segment_bo_refs() const;
    uint32_t current_segment_relocs() const;

    IbLimits limits_;
    SegmentedBatch batch_;
    bool segment_open_ = false;
    uint32_t active_pass_id_ = 0;
    bool pass_unsplittable_ = false;
    PersistentComputeState compute_state_{};
};

// Top-level batch emitter (Contract 2 -> Contract 3).
NmEmitStatus emit_command_batch(const uint8_t *batch_bytes, size_t batch_len,
                                uint64_t expected_as_generation, const IbLimits &limits,
                                SegmentedBatch &out);

// Serialize a SegmentedBatch to a standard Mesa .rd file (chip_id = 0x43050a01)
// so every unit test can cross-check emitted PM4 with cffdump.
NmEmitStatus serialize_segmented_batch_to_rd(const SegmentedBatch &batch,
                                             uint64_t base_ib_va,
                                             std::vector<uint8_t> &rd_out);

} // namespace nm::pm4
