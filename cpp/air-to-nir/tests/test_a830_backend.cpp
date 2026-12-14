// SPDX-License-Identifier: MIT
// No Apple SDK needed. Synthetic MTLB exercises AIR, sibling linking and the disk cache.
#include "air_to_nir/air_cache_cabi.h"
#include "cleanroom_sibling_mtlb_fixture.hpp"
#include <cstdio>
#include <cstring>

static bool check(uint32_t chip, const char *dir) {
    using namespace nm_test_fixture;
    const auto lib = build_synthetic_mtlb({
        {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), true},
        {"ColorConvert_f32", 4, kBcSiblingV1, sizeof(kBcSiblingV1), true},
        {"ScaleAlpha", 4, kBcTransitiveHelper, sizeof(kBcTransitiveHelper), true},
    });
    NmAirCompileRequest req{};
    req.metallib_bytes = lib.data();
    req.metallib_size = lib.size();
    req.function_name = "fragment_main";
    req.flags = NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1 |
                NM_AIR_FLAG_VERIFY_MTLB_SHA | NM_AIR_FLAG_CAPTURE_DISASM;
    NmAirCompiler *compiler = nullptr;
    NmAirCompiledShader cold{}, warm{};
    NmAirCacheKey key{};
    const bool ok =
        nm_air_compiler_create(chip, &compiler) == NM_AIR_OK &&
        nm_air_compiler_has_mesa_backend(compiler) &&
        nm_air_compile(compiler, &req, &cold) == NM_AIR_OK &&
        cold.reflection.chip_id == chip && cold.ir3_bytes && cold.ir3_byte_count &&
        !(cold.reflection.flags & (NM_AIR_REFL_PREAMBLE_CONSTS | NM_AIR_REFL_DOUBLE_THREADSIZE)) &&
        (cold.reflection.flags & NM_AIR_REFL_QCTDD10982019_PVTMEM2X) &&
        cold.reflection.imm_words && cold.reflection.imm_word_count == 4 &&
        cold.reflection.imm_const_offset_vec4 < cold.reflection.constlen_vec4s &&
        cold.disasm_utf8 && std::strstr(cold.disasm_utf8, "mad.f32") &&
        nm_air_cache_compute_key(chip, &req, &key) == NM_AIR_OK &&
        nm_air_cache_load(dir, chip, &key, &warm) == NM_AIR_CACHE_MISS &&
        nm_air_cache_store(dir, &key, &cold) == NM_AIR_CACHE_STORED &&
        nm_air_cache_load(dir, chip, &key, &warm) == NM_AIR_CACHE_HIT &&
        warm.reflection.chip_id == chip && warm.ir3_byte_count == cold.ir3_byte_count &&
        warm.reflection.imm_const_offset_vec4 == cold.reflection.imm_const_offset_vec4 &&
        warm.reflection.imm_word_count == cold.reflection.imm_word_count && warm.reflection.imm_words &&
        !std::memcmp(warm.reflection.imm_words, cold.reflection.imm_words, 4 * sizeof(uint32_t)) &&
        warm.ir3_bytes && !std::memcmp(warm.ir3_bytes, cold.ir3_bytes, cold.ir3_byte_count);
    std::printf("%s chip=%08x backend=%d IR3=%zu cached=%zu\n", ok ? "PASS" : "FAIL", chip,
                compiler ? nm_air_compiler_has_mesa_backend(compiler) : 0,
                cold.ir3_byte_count, warm.ir3_byte_count);
    nm_air_shader_free(&warm);
    nm_air_shader_free(&cold);
    if (compiler) nm_air_compiler_destroy(compiler);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const bool base = check(NM_AIR_CHIP_ADRENO_830, argv[1]);
    const bool kgsl = check(NM_AIR_CHIP_ADRENO_830_KGSL, argv[1]);
    return base && kgsl ? 0 : 1;
}
