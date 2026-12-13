// SPDX-License-Identifier: MIT
// M3b: host test of the live PM4 route the ffi takes on macOS (native-metal-v2-ffi batch_commit_impl):
// pm4_route_for_chip -> A7XX or A8XX instance, nm_pm4_*_emit_batch_inprocess_borrowed with the live config
// (desktop limits, GMEM_IB2 | NO_RELOC_TABLES, no LRZ scratch), then nm_pm4_*_release_borrowed.
//
// usage: a8xx_live_route_test <out_dir> <chip_id> <batch.bin>...
// For every batch: the borrowed emit must succeed and equal the owned in-process emit and the validating
// emit_batch (same config), with and without GMEM_IB2 (NM_V2_DISABLE_GMEM_IB2=1 path); the A8XX streams are
// written to <out_dir>/a840-<name>.rd (live flags) for cffdump / the protect check. Gen8 chips other than
// the A840 (2-slice 0x44050a21, Linux id 0x44050a01) are refused by the A8XX instance, and the A7XX instance
// refuses the A840.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "native_metal/resource_contract.h"
#include "freedreno_pm4.h" // iceland NMF3: pm4_pkt4_hdr for the border-BASE check
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a8xx/descriptors_a8xx.h"
#include "pm4_a8xx/pm4_a8xx_cabi.h"

// Defined by the A7XX instance (emitter.cpp) and declared by the ffi; pm4_a740_cabi.h does not declare it.
extern "C" const char *nm_pm4_a740_last_error_detail(void);

namespace {

// rust/native-metal-v2-ffi/src/lib.rs DESKTOP_MAX_* (the live config).
constexpr uint32_t kLiveMaxDwords = 1000000u;
constexpr uint32_t kLiveMaxBoRefs = 65536u;
constexpr uint32_t kLiveMaxRelocs = 1048576u;
constexpr uint32_t kLiveMaxSegments = 128u;

struct Copy {
    std::vector<uint32_t> words, ib2;
    std::vector<NmIbSegmentDesc> segs;
    std::vector<NmPm4Ib2Patch> patches;
};

Copy copy_of(const NmPm4SegmentedResult &r) {
    Copy c;
    if (r.words) c.words.assign(r.words, r.words + r.word_count);
    if (r.ib2_words) c.ib2.assign(r.ib2_words, r.ib2_words + r.ib2_word_count);
    if (r.segments) c.segs.assign(r.segments, r.segments + r.segment_count);
    if (r.ib2_patches) c.patches.assign(r.ib2_patches, r.ib2_patches + r.ib2_patch_count);
    return c;
}

bool same(const Copy &a, const Copy &b) {
    return a.words == b.words && a.ib2 == b.ib2 && a.segs.size() == b.segs.size() &&
           (a.segs.empty() || std::memcmp(a.segs.data(), b.segs.data(), a.segs.size() * sizeof(NmIbSegmentDesc)) == 0) &&
           a.patches.size() == b.patches.size() &&
           (a.patches.empty() ||
            std::memcmp(a.patches.data(), b.patches.data(), a.patches.size() * sizeof(NmPm4Ib2Patch)) == 0);
}

NmPm4EmitConfig live_cfg(uint32_t chip, bool ib2) {
    NmPm4EmitConfig cfg{};
    cfg.max_dwords_per_ib = kLiveMaxDwords;
    cfg.max_bo_refs_per_ib = kLiveMaxBoRefs;
    cfg.max_relocs_per_ib = kLiveMaxRelocs;
    cfg.max_segments = kLiveMaxSegments;
    cfg.chip_id = chip;
    cfg.flags = (ib2 ? NM_PM4_EMIT_FLAG_GMEM_IB2 : 0u) | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
    // No LRZ scratch / tracker here; a8xx_perf_rules_test covers the config that carries them.
    return cfg;
}

int g_fail = 0;
#define CHECK(cond, ...)                                  \
    do {                                                  \
        if (!(cond)) {                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);            \
            std::fprintf(stderr, "\n");                   \
            ++g_fail;                                     \
        }                                                 \
    } while (0)

} // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <out_dir> <chip_id> <batch.bin>...\n", argv[0]);
        return 2;
    }
    const std::string out_dir = argv[1];
    const uint32_t chip = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 0));
    const bool gen8 = nm_chip_is_gen8(chip) != 0;
    unsigned batches = 0, ib2_batches = 0;
    unsigned long long words_total = 0;
    bool border_done = false; // iceland NMF3: one border-BASE emit per run (below)

    for (int ai = 3; ai < argc; ++ai) {
        std::ifstream ifs(argv[ai], std::ios::binary);
        CHECK(static_cast<bool>(ifs), "open %s", argv[ai]);
        if (!ifs) continue;
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::string name = argv[ai];
        name = name.substr(name.find_last_of('/') + 1);
        name = name.substr(0, name.rfind(".batch"));
        const uint64_t as_gen = 7;

        for (const bool ib2 : {true, false}) {
            const NmPm4EmitConfig cfg = live_cfg(chip, ib2);
            // 1. borrowed (the live call), copied out before release.
            NmPm4SegmentedResult br{};
            const NmEmitStatus bst = gen8 ? nm_pm4_a8xx_emit_batch_inprocess_borrowed(bytes.data(), bytes.size(), as_gen, &cfg, &br)
                                          : nm_pm4_a740_emit_batch_inprocess_borrowed(bytes.data(), bytes.size(), as_gen, &cfg, &br);
            CHECK(bst == NM_EMIT_OK, "%s ib2=%d borrowed emit rc=%d [%s]", name.c_str(), ib2, static_cast<int>(bst),
                  gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
            const Copy bc = copy_of(br);
            CHECK(br.bo_refs == nullptr && br.relocs == nullptr && br.fences == nullptr,
                  "%s NO_RELOC_TABLES leaves reloc tables empty", name.c_str());
            if (gen8) nm_pm4_a8xx_release_borrowed(); else nm_pm4_a740_release_borrowed();
            // A second release is a no-op (the ffi guard drops once; the CLI may call it again).
            if (gen8) nm_pm4_a8xx_release_borrowed(); else nm_pm4_a740_release_borrowed();
            if (bst != NM_EMIT_OK) continue;
            CHECK(!bc.words.empty() && !bc.segs.empty(), "%s ib2=%d no words / segments", name.c_str(), ib2);

            // 2. owned in-process emit (what the ObjC host test helper uses) and the validating emit: same stream.
            NmPm4SegmentedResult orr{};
            const NmEmitStatus ost = gen8 ? nm_pm4_a8xx_emit_batch_inprocess(bytes.data(), bytes.size(), as_gen, &cfg, &orr)
                                          : nm_pm4_a740_emit_batch_inprocess(bytes.data(), bytes.size(), as_gen, &cfg, &orr);
            CHECK(ost == NM_EMIT_OK && same(copy_of(orr), bc), "%s ib2=%d owned in-process emit differs (rc=%d)",
                  name.c_str(), ib2, static_cast<int>(ost));
            NmPm4SegmentedResult vr{};
            const NmEmitStatus vst = gen8 ? nm_pm4_a8xx_emit_batch(bytes.data(), bytes.size(), as_gen, &cfg, &vr)
                                          : nm_pm4_a740_emit_batch(bytes.data(), bytes.size(), as_gen, &cfg, &vr);
            CHECK(vst == NM_EMIT_OK && same(copy_of(vr), bc), "%s ib2=%d validating emit differs (rc=%d)",
                  name.c_str(), ib2, static_cast<int>(vst));
            if (gen8) nm_pm4_a8xx_result_free(&vr); else nm_pm4_a740_result_free(&vr);

            if (ib2) {
                ++batches;
                words_total += bc.words.size() + bc.ib2.size();
                if (!bc.ib2.empty()) ++ib2_batches;
                const std::string rd = out_dir + "/" + (gen8 ? "a840-" : "a740-") + name + ".rd";
                const NmEmitStatus wst = gen8 ? nm_pm4_a8xx_write_rd(&orr, 0x0000000105000000ULL, rd.c_str())
                                              : nm_pm4_a740_write_rd(&orr, 0x0000000105000000ULL, rd.c_str());
                CHECK(wst == NM_EMIT_OK, "%s write_rd rc=%d", name.c_str(), static_cast<int>(wst));
                std::printf("%-26s words=%u ib2_words=%u segments=%u ib2_patches=%u -> %s\n", name.c_str(),
                            static_cast<unsigned>(bc.words.size()),
                            static_cast<unsigned>(bc.ib2.size()), static_cast<unsigned>(bc.segs.size()),
                            static_cast<unsigned>(bc.patches.size()), rd.c_str());
            }
            if (gen8) nm_pm4_a8xx_result_free(&orr); else nm_pm4_a740_result_free(&orr);
        }

        // 3. Refusals on every batch.
        if (gen8) {
            for (const uint32_t bad : {0x44050a21u, 0x44050a01u}) {
                const NmPm4EmitConfig cfg = live_cfg(bad, true);
                NmPm4SegmentedResult r{};
                const NmEmitStatus st = nm_pm4_a8xx_emit_batch_inprocess_borrowed(bytes.data(), bytes.size(), as_gen, &cfg, &r);
                nm_pm4_a8xx_release_borrowed();
                CHECK(st != NM_EMIT_OK, "%s: A8XX instance accepted chip 0x%08x", name.c_str(), bad);
            }
            const NmPm4EmitConfig cfg = live_cfg(chip, true);
            NmPm4SegmentedResult r{};
            const NmEmitStatus st = nm_pm4_a740_emit_batch_inprocess_borrowed(bytes.data(), bytes.size(), as_gen, &cfg, &r);
            nm_pm4_a740_release_borrowed();
            CHECK(st != NM_EMIT_OK, "%s: A7XX instance accepted gen8 chip 0x%08x", name.c_str(), chip);
        }
        // 4. iceland NMF3 (NM_A840_BORDER): with a border table VA the gen8 static regs carry
        // TPL1_GFX/CS_BORDER_COLOR_BASE (a6xx.xml 0xb302 / 0xb180) as PKT4 qwords; without one
        // (the streams above) they do not appear. Written to a840-borderbase.rd for cffdump /
        // the protect check.
        if (gen8 && !border_done) {
            border_done = true;
            NmPm4EmitConfig cfg = live_cfg(chip, true);
            cfg.border_table_va = 0x0000000120000000ULL;
            cfg.border_table_bytes = 36864u;
            NmPm4SegmentedResult r{};
            const NmEmitStatus st =
                nm_pm4_a8xx_emit_batch_inprocess(bytes.data(), bytes.size(), as_gen, &cfg, &r);
            CHECK(st == NM_EMIT_OK, "border-base emit rc=%d [%s]", static_cast<int>(st),
                  nm_pm4_a8xx_last_error_detail());
            if (st == NM_EMIT_OK) {
                const Copy bc = copy_of(r);
                const uint32_t hdr_gfx = pm4_pkt4_hdr(0xb302u, 2u);
                const uint32_t hdr_cs = pm4_pkt4_hdr(0xb180u, 2u);
                bool saw_gfx = false, saw_cs = false;
                for (size_t i = 0; i + 2 < bc.words.size(); ++i) {
                    if (bc.words[i] == hdr_gfx && bc.words[i + 1] == 0x20000000u && bc.words[i + 2] == 0x1u)
                        saw_gfx = true;
                    if (bc.words[i] == hdr_cs && bc.words[i + 1] == 0x20000000u && bc.words[i + 2] == 0x1u)
                        saw_cs = true;
                }
                CHECK(saw_gfx && saw_cs, "border BASE PKT4 qwords (gfx=%d cs=%d)", saw_gfx ? 1 : 0,
                      saw_cs ? 1 : 0);
                const std::string rd = out_dir + "/a840-borderbase.rd";
                CHECK(nm_pm4_a8xx_write_rd(&r, 0x0000000105000000ULL, rd.c_str()) == NM_EMIT_OK,
                      "borderbase write_rd");
                std::printf("border-base emit words=%u -> %s\n", static_cast<unsigned>(bc.words.size()), rd.c_str());
            }
            nm_pm4_a8xx_result_free(&r);
        }
    }

    if (g_fail) {
        std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: live route chip 0x%08x (%s instance): %u batches borrowed == owned == validating emit, with and "
                "without GMEM_IB2 (%u used IB2), %llu words%s\n",
                chip, gen8 ? "A8XX" : "A7XX", batches, ib2_batches, words_total,
                gen8 ? "; 0x44050a21 / 0x44050a01 refused by A8XX, A840 refused by A7XX" : "");
    return 0;
}
