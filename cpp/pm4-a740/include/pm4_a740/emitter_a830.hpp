// SPDX-License-Identifier: BSD-2-Clause-Patent
// Independent Adreno 830 (Gen8 / 0x44050001) Compute + 2D Blit + Sysmem 3D PM4 Emitter.
// Zero shared mutable state with A740/A750 paths; strictly CP_PROTECT-clean against
// the 48-entry Sm8750Gpu A830HwInitProtectRegs table.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/pm4_a830_cabi.h"

namespace nm::pm4 {
// Update shared pass-mode & FB-fetch guard telemetry counters from the A830 emitter.
void record_a830_pass_emit_stats(uint64_t gmem_emitted, uint64_t sysmem_emitted,
                                 uint64_t msaa_gmem_emitted, uint64_t fb_gmem_kept,
                                 uint64_t fb_sysmem_demoted);
} // namespace nm::pm4

namespace nm::pm4::a830 {

// Adreno 830 hardware constants from Mesa 6faf5977 freedreno_devices.py (__info43) & A830Regs.h.
inline constexpr uint32_t kNumSpCores = 6u;
inline constexpr uint32_t kFibersPerSp = 4096u; // 64 * 2 * 32
inline constexpr uint32_t kSysmemCcuDepthOffset = 0x00870000u;
inline constexpr uint32_t kSysmemCcuColorOffset = 0x009F0000u;
inline constexpr uint32_t kSysmemRbCcuCacheCntl = 0x087009F0u;

struct CpProtectRange {
    uint32_t index;
    uint32_t start;
    uint32_t end;
    bool no_access; // true = no read/write from IB1; false = read-only from IB1
};

// Authoritative 48-entry CP_PROTECT_GLOBAL table programmed by Sm8750Gpu (KGSL gen8_0_0).
const CpProtectRange *cp_protect_ranges(size_t *out_count);
bool is_reg_write_protected(uint32_t reg);
bool is_reg_read_protected(uint32_t reg);

// Compute minimum QCTDD10982019-compliant per-SP private memory size (4 KiB aligned).
// On A830 (a8xx_gen1), hardware computes per-wave private memory addresses assuming wave128
// even though A830 executes wave64, requiring 2x per_sp_size when per_wave == true.
uint32_t min_pvtmem_per_sp_bytes(uint32_t per_fiber_bytes, bool per_wave);

// Emit an Adreno 830 Compute + 2D Blit + Sysmem 3D CommandBatch into a SegmentedBatch.
// Rejects GMEM, UBWC 5.0, and scanout present opcodes per Contract 7 until Phases 4-5.
NmEmitStatus emit_command_batch(const uint8_t *batch_bytes, size_t batch_len,
                                uint64_t expected_as_generation, const IbLimits &limits,
                                int verify_checksum, SegmentedBatch &out);

// Serialize a Gen8 SegmentedBatch into a Mesa .rd capture with RD_CHIP_ID = 0x44050001.
NmEmitStatus serialize_segmented_batch_to_rd(const SegmentedBatch &batch, uint64_t base_ib_va,
                                             std::vector<uint8_t> &rd_out);

} // namespace nm::pm4::a830
