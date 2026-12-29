// SPDX-License-Identifier: BSD-2-Clause-Patent
// Link once per Mesa variant. Run both against one empty directory, then
// repeat in reverse order. A foreign key must also fail explicit loads.
#include "air_to_nir/air_cache_cabi.h"

#include <cstdio>
#include <cstring>

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "usage: %s DIR ir3stock|ir3opt1 cold|warm [foreign_key]\n", argv[0]);
        return 2;
    }
    constexpr uint32_t chip = NM_AIR_CHIP_ADRENO_740;
    constexpr uint8_t data[] = {1, 2, 3, 4};
    NmAirCompileRequest req{};
    req.bitcode_bytes = data;
    req.bitcode_size = sizeof(data);
    req.function_name = "variant";
    NmAirCacheKey key{};
    if (!std::strstr(nm_air_compiler_revision(), argv[2]) ||
        nm_air_cache_compute_key(chip, &req, &key) != NM_AIR_OK) return 1;

    NmAirCompiledShader hit{};
    if (argc == 5) {
        NmAirCacheKey foreign{};
        if (std::strlen(argv[4]) != 64 || std::strcmp(argv[4], key.hex) == 0) return 1;
        std::memcpy(foreign.hex, argv[4], 65);
        for (size_t i = 0; i < sizeof(foreign.bytes); ++i) {
            if (std::sscanf(foreign.hex + i * 2, "%2hhx", &foreign.bytes[i]) != 1) return 1;
        }
        if (nm_air_cache_load(argv[1], chip, &foreign, &hit) != NM_AIR_CACHE_ERR_MISMATCH) return 1;
    }
    if (std::strcmp(argv[3], "cold") == 0) {
        if (nm_air_cache_load(argv[1], chip, &key, &hit) != NM_AIR_CACHE_MISS) return 1;
        uint8_t code[] = {5, 6, 7, 8};
        NmAirCompiledShader shader{};
        shader.ir3_bytes = code;
        shader.ir3_byte_count = shader.reflection.binary_bytes = sizeof(code);
        shader.reflection.chip_id = chip;
        if (nm_air_cache_store(argv[1], &key, &shader) != NM_AIR_CACHE_STORED) return 1;
    }
    if (nm_air_cache_load(argv[1], chip, &key, &hit) != NM_AIR_CACHE_HIT) return 1;
    const bool ok = hit.ir3_byte_count == 4 && hit.ir3_bytes[0] == 5;
    nm_air_shader_free(&hit);
    if (!ok) return 1;
    std::printf("%s\n", key.hex);
    return 0;
}
