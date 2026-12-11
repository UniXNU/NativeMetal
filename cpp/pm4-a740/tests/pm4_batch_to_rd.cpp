// SPDX-License-Identifier: BSD-2-Clause-Patent
// Reads a Rust-serialized CommandBatch binary file, emits A740 PM4 via C++ pm4-a740,
// and writes a Mesa .rd file for live cffdump verification.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

#include "pm4_a740/pm4_a740_cabi.h"

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <batch.bin> <as_gen> <out.rd>\n", argv[0]);
        return 2;
    }
    std::ifstream ifs(argv[1], std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "failed to open %s\n", argv[1]);
        return 1;
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                               std::istreambuf_iterator<char>());
    const uint64_t as_gen = std::strtoull(argv[2], nullptr, 10);

    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{4096, 256, 1024, 128, 0, 0};
    NmEmitStatus st = nm_pm4_a740_emit_batch(bytes.data(), bytes.size(), as_gen, &cfg, &res);
    if (st != NM_EMIT_OK) {
        std::fprintf(stderr, "nm_pm4_a740_emit_batch failed: %d\n", static_cast<int>(st));
        return 1;
    }
    st = nm_pm4_a740_write_rd(&res, 0x0000000105000000ULL, argv[3]);
    if (st != NM_EMIT_OK) {
        std::fprintf(stderr, "nm_pm4_a740_write_rd failed: %d\n", static_cast<int>(st));
        nm_pm4_a740_result_free(&res);
        return 1;
    }
    std::printf("PASS: pm4-a740 emitted %u words across %u IB segment(s), %u BO refs, %u relocs, %u fences -> %s\n",
                res.word_count, res.segment_count, res.bo_ref_count, res.reloc_count,
                res.fence_count, argv[3]);
    nm_pm4_a740_result_free(&res);
    return 0;
}
