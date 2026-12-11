// SPDX-License-Identifier: BSD-2-Clause-Patent
//
// Replay a failed in-process emit dumped by the driver (native-metal-v2-ffi emit_failure_detail) on
// the host, to see which pm4-a740 check rejected it.
//
//   build: tools/nm-emit-replay/build.sh
//   run:   tools/nm-emit-replay/out/replay_emit_dump <emit-fail-PID-N.bin> [more.bin ...]
//
// Dump layout (little endian): "NMEMITF2", u64 address-space generation, u32 status seen on the
// device, then the NmPm4EmitConfig fields as u32 (max_dwords_per_ib, max_bo_refs_per_ib,
// max_relocs_per_ib, max_segments, chip_id, flags), then the raw CommandBatch bytes. The older
// "NMEMITF1" layout has no chip_id (replayed as Adreno 740).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "pm4_a740/pm4_a740_cabi.h"

static bool read_file(const char *path, std::vector<uint8_t> &out) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return false;
    uint8_t buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.insert(out.end(), buf, buf + n);
    std::fclose(f);
    return true;
}

static uint32_t rd32(const uint8_t *p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s emit-fail-PID-N.bin ...\n", argv[0]);
        return 2;
    }
    int failures = 0;
    for (int a = 1; a < argc; ++a) {
        std::vector<uint8_t> d;
        const bool ok = read_file(argv[a], d);
        const bool v2 = ok && d.size() >= 44 && std::memcmp(d.data(), "NMEMITF2", 8) == 0;
        const bool v1 = ok && d.size() >= 40 && std::memcmp(d.data(), "NMEMITF1", 8) == 0;
        if (!v1 && !v2) {
            std::printf("%s: not an NMEMITF1/NMEMITF2 dump\n", argv[a]);
            ++failures;
            continue;
        }
        const uint64_t as_gen = rd64(d.data() + 8);
        const int32_t device_status = static_cast<int32_t>(rd32(d.data() + 16));
        NmPm4EmitConfig cfg{};
        cfg.max_dwords_per_ib = rd32(d.data() + 20);
        cfg.max_bo_refs_per_ib = rd32(d.data() + 24);
        cfg.max_relocs_per_ib = rd32(d.data() + 28);
        cfg.max_segments = rd32(d.data() + 32);
        cfg.chip_id = v2 ? rd32(d.data() + 36) : 0u;
        cfg.flags = rd32(d.data() + (v2 ? 40 : 36));
        const size_t hdr = v2 ? 44 : 40;
        const uint8_t *batch = d.data() + hdr;
        const size_t batch_len = d.size() - hdr;
        NmPm4SegmentedResult res{};
        const NmEmitStatus st = nm_pm4_a740_emit_batch_inprocess(batch, batch_len, as_gen, &cfg, &res);
        char site[96] = "-";
        uint32_t ci = UINT32_MAX, op = 0;
        const int got = nm_pm4_a740_take_last_failure(site, sizeof(site), &ci, &op);
        std::printf("%s: device_status=%d host_status=%d site=%s ci=%ld op=%u words=%u segs=%u "
                    "cfg={dw=%u bo=%u rel=%u seg=%u chip=0x%x flags=0x%x} batch_bytes=%zu\n",
                    argv[a], device_status, static_cast<int>(st), got ? site : "-",
                    got ? static_cast<long>(ci) : -1L, op, res.word_count, res.segment_count,
                    cfg.max_dwords_per_ib, cfg.max_bo_refs_per_ib, cfg.max_relocs_per_ib, cfg.max_segments,
                    cfg.chip_id, cfg.flags, batch_len);
        if (st != NM_EMIT_OK) ++failures;
        nm_pm4_a740_result_free(&res);
    }
    return failures == 0 ? 0 : 1;
}
