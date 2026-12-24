// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir/air_cache_cabi.h"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3) return 2; // fixture metallib, empty cache directory
    std::ifstream file(argv[1], std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
    if (bytes.empty()) return 2;
    NmAirCompiler *compiler = nullptr;
    if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &compiler) != NM_AIR_OK) return 1;
    const char *names[] = {"float_input_vs", "half_input_vs", "uint_input_vs", "int_input_vs"};
    for (unsigned i = 0; i < 4; ++i) {
        NmAirCompileRequest req{};
        req.metallib_bytes = bytes.data(); req.metallib_size = bytes.size();
        req.function_name = names[i];
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        for (int warm = 0; warm < 2; ++warm) {
            NmAirCompiledShader shader{};
            int hit = -1;
            if (nm_air_compile_cached(compiler, argv[2], &req, &shader, &hit) != NM_AIR_OK || hit != warm) {
                std::fprintf(stderr, "FAIL compile/cache %s warm=%d hit=%d\n", names[i], warm, hit);
                return 1;
            }
            bool found = false;
            for (uint32_t j = 0; j < shader.reflection.input_count; ++j) {
                const auto &in = shader.reflection.inputs[j];
                if (!in.sysval && in.location == 3) {
                    if (in.float_input != (i < 2 ? 1u : 0u)) return 1;
                    found = true;
                }
            }
            nm_air_shader_free(&shader);
            if (!found) return 1;
        }
        std::printf("PASS %s: numeric class survives compile and warm cache\n", names[i]);
    }
    nm_air_compiler_destroy(compiler);
    return 0;
}
