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

#ifdef NM_COMPILER_HAS_MESA
// Minimal spirv-val-verified Vulkan 1.1 compute shader:
//   layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
//   layout(set = 0, binding = 0, std430) readonly buffer InBuf { float src[]; };
//   layout(set = 0, binding = 1, std430) writeonly buffer OutBuf { float dst[]; };
//   layout(push_constant) uniform Push { float scale; float bias; } pc;
//   void main() { uint i = gl_GlobalInvocationID.x; dst[i] = src[i] * pc.scale + pc.bias; }
static const uint32_t kMinimalComputeSpv[] = {
    0x07230203u, 0x00010300u, 0x0008000bu, 0x0000002fu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00060010u, 0x00000004u,
    0x00000011u, 0x00000040u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u,
    0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u,
    0x00000008u, 0x00000069u, 0x00080005u, 0x0000000bu, 0x475f6c67u, 0x61626f6cu,
    0x766e496cu, 0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00040005u, 0x00000012u,
    0x4274754fu, 0x00006675u, 0x00040006u, 0x00000012u, 0x00000000u, 0x00747364u,
    0x00030005u, 0x00000014u, 0x00000000u, 0x00040005u, 0x00000019u, 0x75426e49u,
    0x00000066u, 0x00040006u, 0x00000019u, 0x00000000u, 0x00637273u, 0x00030005u,
    0x0000001bu, 0x00000000u, 0x00040005u, 0x00000020u, 0x68737550u, 0x00000000u,
    0x00050006u, 0x00000020u, 0x00000000u, 0x6c616373u, 0x00000065u, 0x00050006u,
    0x00000020u, 0x00000001u, 0x73616962u, 0x00000000u, 0x00030005u, 0x00000022u,
    0x00006370u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu, 0x00040047u,
    0x00000011u, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000012u, 0x00000002u,
    0x00040048u, 0x00000012u, 0x00000000u, 0x00000019u, 0x00050048u, 0x00000012u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000014u, 0x00000019u,
    0x00040047u, 0x00000014u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000014u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000018u, 0x00000006u, 0x00000004u,
    0x00030047u, 0x00000019u, 0x00000002u, 0x00040048u, 0x00000019u, 0x00000000u,
    0x00000018u, 0x00050048u, 0x00000019u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00030047u, 0x0000001bu, 0x00000018u, 0x00040047u, 0x0000001bu, 0x00000021u,
    0x00000000u, 0x00040047u, 0x0000001bu, 0x00000022u, 0x00000000u, 0x00030047u,
    0x00000020u, 0x00000002u, 0x00050048u, 0x00000020u, 0x00000000u, 0x00000023u,
    0x00000000u, 0x00050048u, 0x00000020u, 0x00000001u, 0x00000023u, 0x00000004u,
    0x00040047u, 0x0000002eu, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u,
    0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u,
    0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00040017u,
    0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u,
    0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu,
    0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u,
    0x00000006u, 0x00030016u, 0x00000010u, 0x00000020u, 0x0003001du, 0x00000011u,
    0x00000010u, 0x0003001eu, 0x00000012u, 0x00000011u, 0x00040020u, 0x00000013u,
    0x0000000cu, 0x00000012u, 0x0004003bu, 0x00000013u, 0x00000014u, 0x0000000cu,
    0x00040015u, 0x00000015u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000015u,
    0x00000016u, 0x00000000u, 0x0003001du, 0x00000018u, 0x00000010u, 0x0003001eu,
    0x00000019u, 0x00000018u, 0x00040020u, 0x0000001au, 0x0000000cu, 0x00000019u,
    0x0004003bu, 0x0000001au, 0x0000001bu, 0x0000000cu, 0x00040020u, 0x0000001du,
    0x0000000cu, 0x00000010u, 0x0004001eu, 0x00000020u, 0x00000010u, 0x00000010u,
    0x00040020u, 0x00000021u, 0x00000009u, 0x00000020u, 0x0004003bu, 0x00000021u,
    0x00000022u, 0x00000009u, 0x00040020u, 0x00000023u, 0x00000009u, 0x00000010u,
    0x0004002bu, 0x00000015u, 0x00000027u, 0x00000001u, 0x0004002bu, 0x00000006u,
    0x0000002cu, 0x00000040u, 0x0004002bu, 0x00000006u, 0x0000002du, 0x00000001u,
    0x0006002cu, 0x00000009u, 0x0000002eu, 0x0000002cu, 0x0000002du, 0x0000002du,
    0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
    0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x00050041u,
    0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu, 0x0004003du, 0x00000006u,
    0x0000000fu, 0x0000000eu, 0x0003003eu, 0x00000008u, 0x0000000fu, 0x0004003du,
    0x00000006u, 0x00000017u, 0x00000008u, 0x0004003du, 0x00000006u, 0x0000001cu,
    0x00000008u, 0x00060041u, 0x0000001du, 0x0000001eu, 0x0000001bu, 0x00000016u,
    0x0000001cu, 0x0004003du, 0x00000010u, 0x0000001fu, 0x0000001eu, 0x00050041u,
    0x00000023u, 0x00000024u, 0x00000022u, 0x00000016u, 0x0004003du, 0x00000010u,
    0x00000025u, 0x00000024u, 0x00050085u, 0x00000010u, 0x00000026u, 0x0000001fu,
    0x00000025u, 0x00050041u, 0x00000023u, 0x00000028u, 0x00000022u, 0x00000027u,
    0x0004003du, 0x00000010u, 0x00000029u, 0x00000028u, 0x00050081u, 0x00000010u,
    0x0000002au, 0x00000026u, 0x00000029u, 0x00060041u, 0x0000001du, 0x0000002bu,
    0x00000014u, 0x00000016u, 0x00000017u, 0x0003003eu, 0x0000002bu, 0x0000002au,
    0x000100fdu, 0x00010038u,
};

void test_live_spirv_to_ir3_all_chips(const char *a830_dump_path) {
    const uint32_t chips[3] = {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID, NM_ADRENO830_CHIP_ID};
    for (uint32_t chip : chips) {
        NmCompilerContext *ctx = nullptr;
        assert(nm_compiler_create(chip, &ctx) == NM_COMPILER_OK && ctx != nullptr);
        assert(nm_compiler_backend_available(ctx) == 1);

        NmSpirvCompileRequest req{};
        req.spirv_words = kMinimalComputeSpv;
        req.spirv_word_count = sizeof(kMinimalComputeSpv) / sizeof(kMinimalComputeSpv[0]);
        req.entry_point = "main";
        req.stage = NM_SHADER_STAGE_COMPUTE;
        req.flags = NM_COMPILE_FLAG_CAPTURE_DISASM;

        NmCompiledShader out{};
        assert(nm_compiler_compile_spirv_to_ir3(ctx, &req, &out) == NM_COMPILER_OK);
        assert(out.ir3_bytes != nullptr && out.ir3_byte_count >= 8 && (out.ir3_byte_count % 8) == 0);
        assert(out.reflection.chip_id == chip);
        assert(out.reflection.stage == NM_SHADER_STAGE_COMPUTE);
        assert(out.reflection.binary_bytes == out.ir3_byte_count);
        assert(out.reflection.local_size[0] == 64 && out.reflection.local_size[1] == 1 && out.reflection.local_size[2] == 1);
        assert(out.reflection.constlen_vec4s <= 512);
        assert(out.disasm_utf8 != nullptr && std::strstr(out.disasm_utf8, "end") != nullptr);
        if (chip == NM_ADRENO830_CHIP_ID) {
            assert((out.reflection.flags & NM_IR3_REFL_DOUBLE_THREADSIZE) == 0);
            if (a830_dump_path && a830_dump_path[0]) {
                std::ofstream ofs(a830_dump_path, std::ios::binary);
                assert(static_cast<bool>(ofs));
                ofs.write(reinterpret_cast<const char *>(out.ir3_bytes),
                          static_cast<std::streamsize>(out.ir3_byte_count));
                assert(static_cast<bool>(ofs));
            }
            std::printf("PASS: compiler_shim live SPIR-V->IR3 A830 (bytes=%zu dwords=%u full_r=%d constlen=%u sha256=%.12s)\n",
                        out.ir3_byte_count, out.reflection.sizedwords, out.reflection.max_full_reg,
                        out.reflection.constlen_vec4s, hex_sha256(out.reflection.binary_sha256).c_str());
        }
        nm_compiler_shader_free(&out);
        nm_compiler_destroy(ctx);
    }
}
#endif

} // namespace

int main(int argc, char **argv) {
    test_context_and_negative_gates();
    const char *golden_dir = (argc >= 2 && argv[1][0] != '\0' && std::strcmp(argv[1], "-") != 0) ? argv[1] : nullptr;
    test_real_golden_ir3_validation(golden_dir);
#ifdef NM_COMPILER_HAS_MESA
    test_live_spirv_to_ir3_all_chips(argc >= 3 ? argv[2] : nullptr);
#endif
    std::printf("PASS: compiler_shim_test (ASan/UBSan clean)\n");
    return 0;
}
