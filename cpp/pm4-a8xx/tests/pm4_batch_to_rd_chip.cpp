// SPDX-License-Identifier: MIT
// NM0: CommandBatch -> PM4 for a chosen chip -> Mesa .rd (for cffdump), A7XX or A8XX instantiation.
// usage: pm4_batch_to_rd_chip <batch.bin> <as_gen> <out.rd> [chip_id]   (chip 0 = A740)

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

#include "native_metal/resource_contract.h"
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a8xx/pm4_a8xx_cabi.h"

namespace {
bool is_gen8(uint32_t chip) {
    return chip == NM_ADRENO830_CHIP_ID || chip == NM_ADRENO830_CHIP_ID_KGSL || chip == NM_ADRENO840_CHIP_ID;
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <batch.bin> <as_gen> <out.rd> [chip_id]\n", argv[0]);
        return 2;
    }
    std::ifstream ifs(argv[1], std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "failed to open %s\n", argv[1]);
        return 1;
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const uint64_t as_gen = std::strtoull(argv[2], nullptr, 10);
    const uint32_t chip = argc > 4 ? static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 0)) : 0u;
    const bool g8 = is_gen8(chip);

    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{4096, 256, 1024, 128, chip, 0};
    if (const char *e = std::getenv("NM_PM4_MAX_DWORDS")) cfg.max_dwords_per_ib = static_cast<uint32_t>(std::strtoul(e, nullptr, 0));
    // Occlusion-query batches (metal-plan example emit_oq_batch) need the scratch VA the plan was built with.
    NmPm4OqConfig oq{};
    if (const char *e = std::getenv("NM_PM4_OQ_SCRATCH_VA")) {
        oq.scratch_va = std::strtoull(e, nullptr, 0);
        oq.scratch_bytes = 65536u;
        if (const char *b = std::getenv("NM_PM4_OQ_SCRATCH_BYTES")) oq.scratch_bytes = static_cast<uint32_t>(std::strtoul(b, nullptr, 0));
    }
    NmEmitStatus st;
    if (oq.scratch_va != 0ULL) {
        st = g8 ? nm_pm4_a8xx_emit_batch_with_oq(bytes.data(), bytes.size(), as_gen, &cfg, &oq, &res)
                : nm_pm4_a740_emit_batch_with_oq(bytes.data(), bytes.size(), as_gen, &cfg, &oq, &res);
    } else {
        st = g8 ? nm_pm4_a8xx_emit_batch(bytes.data(), bytes.size(), as_gen, &cfg, &res)
                : nm_pm4_a740_emit_batch(bytes.data(), bytes.size(), as_gen, &cfg, &res);
    }
    if (st != NM_EMIT_OK) {
        std::fprintf(stderr, "emit_batch (chip 0x%08x) failed: %d\n", chip, static_cast<int>(st));
        return 1;
    }
    st = g8 ? nm_pm4_a8xx_write_rd(&res, 0x0000000105000000ULL, argv[3])
            : nm_pm4_a740_write_rd(&res, 0x0000000105000000ULL, argv[3]);
    if (st != NM_EMIT_OK) {
        std::fprintf(stderr, "write_rd failed: %d\n", static_cast<int>(st));
        g8 ? nm_pm4_a8xx_result_free(&res) : nm_pm4_a740_result_free(&res);
        return 1;
    }
    std::printf("PASS: pm4-%s (chip 0x%08x) emitted %u words across %u IB segment(s), %u BO refs, %u relocs, %u fences -> %s\n",
                g8 ? "a8xx" : "a740", chip, res.word_count, res.segment_count, res.bo_ref_count,
                res.reloc_count, res.fence_count, argv[3]);
    g8 ? nm_pm4_a8xx_result_free(&res) : nm_pm4_a740_result_free(&res);
    return 0;
}
