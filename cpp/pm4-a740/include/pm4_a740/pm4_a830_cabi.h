/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Pure C11/C++20 C ABI for the independent Adreno 830 (Gen8 / 0x44050001)
 * Compute + 2D Blit PM4 emitter (Phase 2). */
#ifndef NATIVE_METAL_PM4_A830_CABI_H
#define NATIVE_METAL_PM4_A830_CABI_H

#include <stddef.h>
#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/pm4_a740_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Consume a validated CommandBatch and emit Adreno 830 (Gen8) Compute + 2D Blit PM4 IBs.
 * Contract 7: rejects 3D render passes, GMEM, UBWC, and present opcodes until Phase 3-5.
 * Free result with nm_pm4_a740_result_free(). */
NmEmitStatus nm_pm4_a830_emit_batch(const uint8_t *batch_bytes, size_t batch_len,
                                    uint64_t expected_as_generation,
                                    const NmPm4EmitConfig *config,
                                    NmPm4SegmentedResult *out_result);

/* Trusted in-process variant skipping CRC32 re-verification while enforcing all structural,
 * ABI, bounds, alignment, generation, QCTDD10982019 pvtmem, and Contract 7 checks. */
NmEmitStatus nm_pm4_a830_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result);

/* Export a SegmentedResult to a Mesa .rd file tagged with RD_CHIP_ID = 0x44050001 (A830)
 * for offline Mesa cffdump verification in authentic Gen8/A8XX decode mode. */
NmEmitStatus nm_pm4_a830_write_rd(const NmPm4SegmentedResult *result, uint64_t base_ib_va,
                                  const char *out_path);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_PM4_A830_CABI_H */
