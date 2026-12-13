// SPDX-License-Identifier: MIT
// iceland CACHEKEY (patch 0032): the build tag is part of the AIR compiler revision, so of the disk cache's key and of
// every cache file's header. Built twice with different -DNM_ICELAND_BUILD_TAG values, against the real air_cache.cpp
// and mtlb_parser.cpp (no Mesa: nm_air_compiler_revision() returns the real NM_AIR_COMPILER_REVISION, as
// air_to_nir_cabi.cpp does; nm_air_shader_free is that file's; nm_air_compile is never reached).
//   test_air_cache_tag write DIR            store one shader under this build's key; print "KEY <hex>"
//   test_air_cache_tag check DIR KEYHEX     the other build: its key differs; the file written under KEYHEX is refused
//                                           (NM_AIR_CACHE_ERR_MISMATCH), its own key misses (NM_AIR_CACHE_MISS)
//   test_air_cache_tag same DIR KEYHEX      the same build again: its key is KEYHEX and the file is a HIT, bytes equal
#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/compiler_revision.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" const char *nm_air_compiler_revision(void) { return NM_AIR_COMPILER_REVISION; }
// iceland RENDER (0044): the cache key reads the A840 preamble-immediates switch (air_to_nir_cabi.cpp's); the keys
// this test compares are A740 keys, which never contain it.
extern "C" int nm_air_a840_imm_preamble_enabled(void) { return 1; }

extern "C" void nm_air_shader_free(NmAirCompiledShader *shader) {   // = air_to_nir_cabi.cpp's
    if (!shader) return;
    std::free(shader->ir3_bytes);
    std::free(shader->disasm_utf8);
    std::free(shader->nir_utf8);
    std::free(shader->error_detail_utf8);
    std::free(shader->reflection.bindings);
    std::free(shader->reflection.inputs);
    std::free(shader->reflection.outputs);
    std::free(shader->reflection.func_constants);
    std::free(shader->reflection.ubo_ranges);
    std::free(shader->reflection.inline_samplers);
    std::free(shader->reflection.imm_words);
    std::memset(shader, 0, sizeof(*shader));
}

extern "C" NmAirStatus nm_air_compile(NmAirCompiler *, const NmAirCompileRequest *, NmAirCompiledShader *) {
    std::fprintf(stderr, "FAIL: nm_air_compile reached\n");
    std::exit(1);
}

extern "C" uint32_t nm_air_compiler_chip_id(const NmAirCompiler *) {   // nm_air_compile_cached only, never reached
    std::fprintf(stderr, "FAIL: nm_air_compiler_chip_id reached\n");
    std::exit(1);
}

namespace {
constexpr uint32_t kChip = 0x44050a31u;   // Adreno 840
const uint8_t kBitcode[] = {'B', 'C', 0xc0, 0xde, 'n', 'm', '-', 't', 'a', 'g', '-', 't', 'e', 's', 't'};
uint8_t gIr3[64];

bool key_for(NmAirCacheKey &k) {
    NmAirCompileRequest r{};
    r.bitcode_bytes = kBitcode;
    r.bitcode_size = sizeof(kBitcode);
    r.function_name = "tag_fs";
    return nm_air_cache_compute_key(kChip, &r, &k) == NM_AIR_OK;
}
bool hex_key(const char *hex, NmAirCacheKey &k) {
    if (std::strlen(hex) != 64) return false;
    std::memset(&k, 0, sizeof(k));
    for (int i = 0; i < 32; ++i) {
        unsigned v = 0;
        if (std::sscanf(hex + 2 * i, "%2x", &v) != 1) return false;
        k.bytes[i] = static_cast<uint8_t>(v);
    }
    std::memcpy(k.hex, hex, 64);
    k.hex[64] = '\0';
    return true;
}
const char *st(NmAirCacheStatus s) {
    switch (s) {
    case NM_AIR_CACHE_HIT: return "HIT";
    case NM_AIR_CACHE_MISS: return "MISS";
    case NM_AIR_CACHE_ERR_MISMATCH: return "MISMATCH";
    case NM_AIR_CACHE_ERR_CORRUPT: return "CORRUPT";
    default: return "OTHER";
    }
}
} // namespace

int main(int argc, char **argv) {
    for (int i = 0; i < 64; ++i) gIr3[i] = static_cast<uint8_t>(i * 7 + 1);
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc < 3) { std::fprintf(stderr, "usage: write DIR | check DIR KEYHEX | same DIR KEYHEX\n"); return 2; }
    NmAirCacheKey mine{};
    if (!key_for(mine)) { std::fprintf(stderr, "FAIL: compute_key\n"); return 1; }
    std::printf("rev %s\n", nm_air_compiler_revision());
    if (mode == "write") {
        NmAirCompiledShader sh{};
        sh.ir3_bytes = gIr3;
        sh.ir3_byte_count = sizeof(gIr3);
        sh.reflection.chip_id = kChip;
        sh.reflection.binary_bytes = sizeof(gIr3);
        const NmAirCacheStatus s = nm_air_cache_store(argv[2], &mine, &sh);
        if (s != NM_AIR_CACHE_STORED) { std::fprintf(stderr, "FAIL: store %d\n", (int)s); return 1; }
        NmAirCompiledShader back{};
        const NmAirCacheStatus l = nm_air_cache_load(argv[2], kChip, &mine, &back);
        const bool ok = l == NM_AIR_CACHE_HIT && back.ir3_byte_count == sizeof(gIr3) && std::memcmp(back.ir3_bytes, gIr3, sizeof(gIr3)) == 0;
        nm_air_shader_free(&back);
        if (!ok) { std::fprintf(stderr, "FAIL: read back under the writer's own tag: %s\n", st(l)); return 1; }
        std::printf("KEY %s\n", mine.hex);
        return 0;
    }
    if (argc < 4) return 2;
    NmAirCacheKey theirs{};
    if (!hex_key(argv[3], theirs)) { std::fprintf(stderr, "FAIL: bad key hex\n"); return 1; }
    NmAirCompiledShader out{};
    if (mode == "check") {
        const bool differ = std::memcmp(mine.bytes, theirs.bytes, 32) != 0;
        const NmAirCacheStatus a = nm_air_cache_load(argv[2], kChip, &theirs, &out);
        nm_air_shader_free(&out);
        const NmAirCacheStatus b = nm_air_cache_load(argv[2], kChip, &mine, &out);
        nm_air_shader_free(&out);
        std::printf("check: keys %s; the other tag's file under its key: %s; this tag's key: %s\n",
                    differ ? "differ" : "EQUAL", st(a), st(b));
        if (!differ || a != NM_AIR_CACHE_ERR_MISMATCH || b != NM_AIR_CACHE_MISS) { std::printf("FAIL\n"); return 1; }
        std::printf("PASS: another build tag gives another key, and a file written under tag A is refused under tag B\n");
        return 0;
    }
    if (mode == "same") {
        const bool equal = std::memcmp(mine.bytes, theirs.bytes, 32) == 0;
        const NmAirCacheStatus a = nm_air_cache_load(argv[2], kChip, &mine, &out);
        const bool bytes = a == NM_AIR_CACHE_HIT && out.ir3_byte_count == sizeof(gIr3) && std::memcmp(out.ir3_bytes, gIr3, sizeof(gIr3)) == 0;
        nm_air_shader_free(&out);
        std::printf("same: keys %s; load %s; bytes %s\n", equal ? "equal" : "DIFFER", st(a), bytes ? "equal" : "DIFFER");
        if (!equal || !bytes) { std::printf("FAIL\n"); return 1; }
        std::printf("PASS: the same build tag reads its own entry back\n");
        return 0;
    }
    return 2;
}
