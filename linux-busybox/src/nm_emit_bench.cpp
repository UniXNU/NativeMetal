// SPDX-License-Identifier: BSD-2-Clause-Patent
/*
 * nm-emit-bench: time the PM4 emitter (cpp/pm4-a740) on the CPU it runs on.
 *
 *   nm-emit-bench [--iters N] [--chip 0xID] BATCH...
 *
 * Each BATCH is a frozen CommandBatch that `nm-harness --rpc-bench` wrote to $NM_BENCH_BATCH_DIR.
 * It is emitted with the macOS runtime's IB limits (native-metal-v2-ffi DESKTOP_MAX_*), the config
 * the harness uses, so `ib_fnv1a` must equal the harness's `ib_fnv1a` for the same scene: the
 * device CPU produces the very IBs the GPU ran. Built for the erhai lab (aarch64 musl, next to
 * Turnip in /opt/turnip) to compare with turnip-runner --bench-ab `record_us`, and natively on the
 * build VM to relate the harness's `host_plan_us` / `host_emit_us` to the device CPU.
 *
 * One JSON line per batch: emit_us of the first (cold) run, median and min over the timed runs.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <vector>

#include "native_metal/command_batch.h"
#include "pm4_a740/pm4_a740_cabi.h"

namespace {

constexpr int kWarmupIters = 3;

double now_us() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) / 1e3;
}

uint64_t fnv1a_64(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

bool read_file(const char *path, std::vector<uint8_t> &out) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    uint8_t buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.insert(out.end(), buf, buf + n);
    bool ok = !ferror(f);
    fclose(f);
    return ok;
}

const char *base_name(const char *path) {
    const char *s = strrchr(path, '/');
    return s ? s + 1 : path;
}

int usage() {
    fprintf(stderr, "Usage: nm-emit-bench [--iters N] [--chip 0xID] BATCH...\n");
    return 2;
}

}  // namespace

int main(int argc, char **argv) {
    int iters = 50;
    uint32_t chip_id = 0x44050001u;  // Adreno 830
    int first = 1;
    for (; first < argc && argv[first][0] == '-'; first++) {
        if (strcmp(argv[first], "--iters") == 0 && first + 1 < argc) {
            iters = atoi(argv[++first]);
        } else if (strcmp(argv[first], "--chip") == 0 && first + 1 < argc) {
            chip_id = static_cast<uint32_t>(strtoul(argv[++first], nullptr, 0));
        } else {
            return usage();
        }
    }
    if (first >= argc || iters < 1 || iters > 100000) return usage();

    // The harness's EmitLimits::DESKTOP (= native-metal-v2-ffi DESKTOP_MAX_*), flags 0.
    NmPm4EmitConfig cfg{};
    cfg.max_dwords_per_ib = 1000000u;
    cfg.max_bo_refs_per_ib = 65536u;
    cfg.max_relocs_per_ib = 1048576u;
    cfg.max_segments = 128u;
    cfg.chip_id = chip_id;

    int rc = 0;
    for (int a = first; a < argc; a++) {
        std::vector<uint8_t> batch;
        NmCommandBatchHeader hdr{};
        if (!read_file(argv[a], batch) || batch.size() < sizeof(hdr)) {
            printf("{\"batch\":\"%s\",\"ok\":false,\"detail\":\"unreadable\"}\n", base_name(argv[a]));
            rc = 1;
            continue;
        }
        memcpy(&hdr, batch.data(), sizeof(hdr));

        std::vector<double> times;
        times.reserve(static_cast<size_t>(iters));
        double cold_us = 0.0;
        uint32_t words = 0, segments = 0;
        uint64_t ib_hash = 0;
        int status = 0;
        for (int it = 0; it < kWarmupIters + iters; it++) {
            NmPm4SegmentedResult res{};
            double t0 = now_us();
            status = nm_pm4_a740_emit_batch(batch.data(), batch.size(), hdr.address_space_generation,
                                            &cfg, &res);
            double t1 = now_us();
            if (status != NM_EMIT_OK) {
                nm_pm4_a740_result_free(&res);
                break;
            }
            if (it == 0) {
                cold_us = t1 - t0;
                words = res.word_count;
                segments = res.segment_count;
                // The harness hashes its segments' words in order, as little-endian bytes.
                ib_hash = 0xcbf29ce484222325ULL;
                for (uint32_t s = 0; s < res.segment_count; s++) {
                    const NmIbSegmentDesc &d = res.segments[s];
                    ib_hash = fnv1a_64(ib_hash, reinterpret_cast<const uint8_t *>(res.words + d.word_offset),
                                       static_cast<size_t>(d.word_count) * 4u);
                }
            }
            nm_pm4_a740_result_free(&res);
            if (it >= kWarmupIters) times.push_back(t1 - t0);
        }
        if (status != NM_EMIT_OK) {
            printf("{\"batch\":\"%s\",\"ok\":false,\"detail\":\"emit status %d\"}\n", base_name(argv[a]), status);
            rc = 1;
            continue;
        }
        std::sort(times.begin(), times.end());
        printf("{\"batch\":\"%s\",\"ok\":true,\"batch_bytes\":%zu,\"commands\":%u,\"ib_segments\":%u,"
               "\"ib_words\":%u,\"iters\":%d,\"emit_us_cold\":%.1f,\"emit_us_median\":%.1f,"
               "\"emit_us_min\":%.1f,\"ib_fnv1a\":\"0x%016llx\"}\n",
               base_name(argv[a]), batch.size(), hdr.command_count, segments, words, iters, cold_us,
               times[times.size() / 2], times.front(), static_cast<unsigned long long>(ib_hash));
        fflush(stdout);
    }
    return rc;
}
