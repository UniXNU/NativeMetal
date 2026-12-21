// SPDX-License-Identifier: BSD-2-Clause-Patent
// ASan/UBSan unit tests for cpp/compiler-shim (Contract 7 strict honesty + real golden .ir3.bin SHA-256 verification).

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "compiler_shim/compiler_shim_cabi.h"

namespace {

std::string hex_sha256(const uint8_t digest[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[(digest[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    return out;
}

void test_context_and_negative_gates() {
    NmCompilerContext *ctx = nullptr;
    assert(nm_compiler_create(0x12345678u, &ctx) == NM_COMPILER_ERR_UNSUPPORTED_CHIP);
    assert(ctx == nullptr);

    // Phase 1: Adreno 830 (Gen8, 0x44050001) AIR/SPIR-V -> IR3 compiler context enabled on Mesa 6faf5977.
    assert(nm_compiler_create(NM_ADRENO830_CHIP_ID, &ctx) == NM_COMPILER_OK);
    assert(ctx != nullptr);
    nm_compiler_destroy(ctx);
    ctx = nullptr;

    assert(nm_compiler_create(NM_ADRENO750_CHIP_ID, &ctx) == NM_COMPILER_OK);
    assert(ctx != nullptr);
    nm_compiler_destroy(ctx);
    ctx = nullptr;

    assert(nm_compiler_create(NM_ADRENO740_CHIP_ID, &ctx) == NM_COMPILER_OK);
    assert(ctx != nullptr);
    assert(std::strstr(nm_compiler_revision(), "6faf5977d56f") != nullptr);

    // 1. Contract 7: Missing linked function MUST error explicitly (never stubbed!)
    const uint32_t valid_spirv_hdr[5] = {NM_SPIRV_MAGIC, 0x00010500u, 0, 1, 0};
    const char *missing_fn = "unlinked_metal_helper";
    NmSpirvCompileRequest req{};
    req.spirv_words = valid_spirv_hdr;
    req.spirv_word_count = 5;
    req.entry_point = "main";
    req.stage = NM_SHADER_STAGE_COMPUTE;
    req.missing_linked_functions = &missing_fn;
    req.missing_linked_function_count = 1;

    NmCompiledShader out{};
    assert(nm_compiler_compile_spirv_to_ir3(ctx, &req, &out) == NM_COMPILER_ERR_MISSING_LINKED_FUNCTION);
    assert(out.ir3_bytes == nullptr);

    // 2. Bad SPIR-V magic rejected
    const uint32_t bad_spirv[5] = {0xDEADBEEFu, 0, 0, 0, 0};
    req.missing_linked_functions = nullptr;
    req.missing_linked_function_count = 0;
    req.spirv_words = bad_spirv;
    assert(nm_compiler_compile_spirv_to_ir3(ctx, &req, &out) == NM_COMPILER_ERR_INVALID_SPIRV);

    // 3. Without Mesa libs linked, valid SPIR-V header MUST return BACKEND_UNAVAILABLE (never fake pass!)
    req.spirv_words = valid_spirv_hdr;
    if (!nm_compiler_backend_available(ctx)) {
        assert(nm_compiler_compile_spirv_to_ir3(ctx, &req, &out) == NM_COMPILER_ERR_BACKEND_UNAVAILABLE);
        assert(out.ir3_bytes == nullptr);
    }

    nm_compiler_shader_free(&out);
    nm_compiler_destroy(ctx);
}

void test_real_golden_ir3_validation(const char *ir3_dir_path) {
    // Reject truncated / misaligned IR3 blobs
    const uint8_t bad_len[5] = {1, 2, 3, 4, 5};
    NmIr3Reflection refl{};
    assert(nm_compiler_validate_precompiled_ir3(bad_len, sizeof(bad_len), NM_SHADER_STAGE_COMPUTE, &refl) ==
           NM_COMPILER_ERR_INVALID_IR3_BINARY);

    if (!ir3_dir_path) return;
    namespace fs = std::filesystem;
    size_t checked = 0;
    for (const auto &entry : fs::directory_iterator(ir3_dir_path)) {
        if (!entry.is_regular_file()) continue;
        const std::string fname = entry.path().filename().string();
        const std::string suffix = ".ir3.bin";
        if (fname.size() != 64 + suffix.size() || fname.substr(64) != suffix) continue;

        std::ifstream ifs(entry.path(), std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                                   std::istreambuf_iterator<char>());
        assert(nm_compiler_validate_precompiled_ir3(bytes.data(), bytes.size(),
                                                    NM_SHADER_STAGE_COMPUTE, &refl) == NM_COMPILER_OK);
        assert(refl.chip_id == NM_ADRENO740_CHIP_ID);
        assert(refl.binary_bytes == bytes.size());
        assert(hex_sha256(refl.binary_sha256) == fname.substr(0, 64));
        ++checked;
    }
    assert(checked == 213);
    std::printf("PASS: compiler_shim verified all %zu/213 real A740 .ir3.bin SHA-256s\n", checked);
}

} // namespace

int main(int argc, char **argv) {
    test_context_and_negative_gates();
    test_real_golden_ir3_validation(argc >= 2 ? argv[1] : nullptr);
    std::printf("PASS: compiler_shim_test (ASan/UBSan clean)\n");
    return 0;
}
