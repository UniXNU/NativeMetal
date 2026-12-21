// SPDX-License-Identifier: BSD-2-Clause-Patent
//
// Replay a failed in-process emit dumped by the driver (native-metal-v2-ffi emit_failure_detail) on
// the host, to see which pm4-a740 check rejected it.
//
//   build: tools/nm-emit-replay/build.sh
//   run:   tools/nm-emit-replay/out/replay_emit_dump <emit-fail-PID-N.bin> [more.bin ...]
//
// "NMEMITF3" (current), little endian: u64 address-space generation, i32 status seen on the device,
// three (u32 byte count, raw bytes) records: the NmPm4EmitConfig (its tracker pointer is replaced),
// the NmPm4OqConfig (0 bytes when none) and the NmPm4LrzTracker as the emit found it (0 bytes when
// none); then the linear framebuffer adaptation armed for the emit (u32 promote count, u32 cooldown
// count, u64 probe VA, 16 u64 promote and 16 u64 cooldown signatures); then the CommandBatch bytes.
//
// Older dumps: "NMEMITF2" = u64 generation, u32 status, then the first six NmPm4EmitConfig fields
// (max_dwords_per_ib, max_bo_refs_per_ib, max_relocs_per_ib, max_segments, chip_id, flags) as u32,
// then the CommandBatch bytes. "NMEMITF1" is F2 without chip_id (replayed as Adreno 740).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "pm4_a740/pm4_a740_cabi.h"

// emitter.cpp: the "[ci=.. op=.. tag=.. rp=..]" summary of the last failed emit (not in the C header).
extern "C" const char *nm_pm4_a740_last_error_detail(void);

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

namespace {

struct Dump {
    uint64_t as_gen = 0;
    int32_t device_status = 0;
    NmPm4EmitConfig cfg{};
    bool has_oq = false;
    NmPm4OqConfig oq{};
    bool has_tracker = false;
    NmPm4LrzTracker tracker{};
    uint32_t fb_promote_count = 0, fb_cooldown_count = 0;
    uint64_t fb_probe_va = 0;
    uint64_t fb_promote[16]{}, fb_cooldown[16]{};
    const uint8_t *batch = nullptr;
    size_t batch_len = 0;
    const char *format = "?";
};

// A (u32 byte count, bytes) record that must be empty or exactly sizeof(T).
template <class T>
bool take_record(const std::vector<uint8_t> &d, size_t &at, T *out, bool *present, const char *what,
                 const char *path) {
    if (at + 4 > d.size()) return false;
    const uint32_t n = rd32(d.data() + at);
    at += 4;
    if (n == 0) {
        *present = false;
        return true;
    }
    if (n != sizeof(T) || at + n > d.size()) {
        std::printf("%s: %s record is %u bytes, this build's struct is %zu\n", path, what, n, sizeof(T));
        return false;
    }
    std::memcpy(out, d.data() + at, n);
    at += n;
    *present = true;
    return true;
}

bool parse(const char *path, const std::vector<uint8_t> &d, Dump &x) {
    if (d.size() >= 20 && std::memcmp(d.data(), "NMEMITF3", 8) == 0) {
        x.format = "F3";
        x.as_gen = rd64(d.data() + 8);
        x.device_status = static_cast<int32_t>(rd32(d.data() + 16));
        size_t at = 20;
        bool has_cfg = false;
        if (!take_record(d, at, &x.cfg, &has_cfg, "NmPm4EmitConfig", path) || !has_cfg) return false;
        if (!take_record(d, at, &x.oq, &x.has_oq, "NmPm4OqConfig", path)) return false;
        if (!take_record(d, at, &x.tracker, &x.has_tracker, "NmPm4LrzTracker", path)) return false;
        if (at + 16 + 32 * 8 > d.size()) return false;
        x.fb_promote_count = rd32(d.data() + at);
        x.fb_cooldown_count = rd32(d.data() + at + 4);
        x.fb_probe_va = rd64(d.data() + at + 8);
        at += 16;
        for (int i = 0; i < 16; ++i) x.fb_promote[i] = rd64(d.data() + at + 8 * i);
        at += 128;
        for (int i = 0; i < 16; ++i) x.fb_cooldown[i] = rd64(d.data() + at + 8 * i);
        at += 128;
        x.cfg.lrz_tracker = x.has_tracker ? &x.tracker : nullptr;
        x.batch = d.data() + at;
        x.batch_len = d.size() - at;
        return true;
    }
    const bool v2 = d.size() >= 44 && std::memcmp(d.data(), "NMEMITF2", 8) == 0;
    const bool v1 = d.size() >= 40 && std::memcmp(d.data(), "NMEMITF1", 8) == 0;
    if (!v1 && !v2) return false;
    x.format = v2 ? "F2" : "F1";
    x.as_gen = rd64(d.data() + 8);
    x.device_status = static_cast<int32_t>(rd32(d.data() + 16));
    x.cfg.max_dwords_per_ib = rd32(d.data() + 20);
    x.cfg.max_bo_refs_per_ib = rd32(d.data() + 24);
    x.cfg.max_relocs_per_ib = rd32(d.data() + 28);
    x.cfg.max_segments = rd32(d.data() + 32);
    x.cfg.chip_id = v2 ? rd32(d.data() + 36) : 0u;
    x.cfg.flags = rd32(d.data() + (v2 ? 40 : 36));
    const size_t hdr = v2 ? 44 : 40;
    x.batch = d.data() + hdr;
    x.batch_len = d.size() - hdr;
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s emit-fail-PID-N.bin ...\n", argv[0]);
        return 2;
    }
    int failures = 0;
    for (int a = 1; a < argc; ++a) {
        std::vector<uint8_t> d;
        Dump x;
        if (!read_file(argv[a], d) || !parse(argv[a], d, x)) {
            std::printf("%s: not a readable NMEMITF1/F2/F3 dump\n", argv[a]);
            ++failures;
            continue;
        }
        nm_pm4_a740_linear_fb_adapt_arm(x.fb_promote, x.fb_promote_count, x.fb_cooldown, x.fb_cooldown_count,
                                        x.fb_probe_va, x.fb_probe_va != 0 ? 32u : 0u);
        NmPm4SegmentedResult res{};
        const NmEmitStatus st =
            x.has_oq ? nm_pm4_a740_emit_batch_inprocess_with_oq(x.batch, x.batch_len, x.as_gen, &x.cfg, &x.oq, &res)
                     : nm_pm4_a740_emit_batch_inprocess(x.batch, x.batch_len, x.as_gen, &x.cfg, &res);
        (void)nm_pm4_a740_linear_fb_adapt_take(nullptr, 0, nullptr);
        char site[96] = "-";
        uint32_t ci = UINT32_MAX, op = 0;
        const int got = nm_pm4_a740_take_last_failure(site, sizeof(site), &ci, &op);
        const char *detail = nm_pm4_a740_last_error_detail();
        std::printf("%s [%s]: device_status=%d host_status=%d site=%s ci=%ld op=%u words=%u segs=%u "
                    "cfg={dw=%u bo=%u rel=%u seg=%u chip=0x%x flags=0x%x lrz=0x%llx/%u tracker=%d vsc=0x%llx/%u "
                    "oq=%d fb=%u/%u@0x%llx} batch_bytes=%zu%s%s\n",
                    argv[a], x.format, x.device_status, static_cast<int>(st), got ? site : "-",
                    got ? static_cast<long>(ci) : -1L, op, res.word_count, res.segment_count,
                    x.cfg.max_dwords_per_ib, x.cfg.max_bo_refs_per_ib, x.cfg.max_relocs_per_ib, x.cfg.max_segments,
                    x.cfg.chip_id, x.cfg.flags, static_cast<unsigned long long>(x.cfg.lrz_scratch_va),
                    x.cfg.lrz_scratch_bytes, x.has_tracker ? 1 : 0, static_cast<unsigned long long>(x.cfg.vsc_bo_va),
                    x.cfg.vsc_bo_bytes, x.has_oq ? 1 : 0, x.fb_promote_count, x.fb_cooldown_count,
                    static_cast<unsigned long long>(x.fb_probe_va), x.batch_len,
                    (st != NM_EMIT_OK && detail && *detail) ? " detail=" : "",
                    (st != NM_EMIT_OK && detail && *detail) ? detail : "");
        if (st != NM_EMIT_OK) ++failures;
        nm_pm4_a740_result_free(&res);
    }
    return failures == 0 ? 0 : 1;
}
