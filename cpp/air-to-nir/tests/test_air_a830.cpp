// SPDX-License-Identifier: MIT
// Adreno 830 (chip_id = 0x44050000, Gen8 a8xx_gen1) AIR -> NIR -> IR3 automated host test.
// Verifies:
//   1. First-class chip_id = 0x44050000 (and KGSL alias 0x44050001) compiler creation & gen8 options
//   2. Compute (FP16 FMA + shared/subgroup), Vertex, and Fragment (texture + inline sampler + consts)
//      compilation from real Apple Metal AIR (.metallib) -> NIR -> A830 IR3 machine code
//   3. Gen8 reflection invariants: supports_double_threadsize=false, load_shader_consts_via_preamble=false,
//      QCTDD10982019_double_pvtmem_size=true, VS->FS linkage, trailing constant_data bounds
//   4. Chip-ID isolated atomic disk cache (A740 0x43050a01 vs A830 0x44050000 never collide)
//   5. Writes instruction binaries to <out_dir>/*.ir3.bin for independent `ir3-disasm -c 44050000` verification.

#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/air_to_nir_cabi.h"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                           \
        }                                                                       \
    } while (0)

std::vector<uint8_t> read_file_bytes(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return {};
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), sz)) return {};
    return buf;
}

bool write_file_bytes(const std::string &path, const uint8_t *data, size_t len) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(len));
    return static_cast<bool>(ofs);
}

// Return instruction-only byte length (excluding appended preamble constant_data_size)
// so `ir3-disasm -c 44050000` disassembles pure IR3 machine instructions cleanly.
size_t instr_byte_len(const NmAirCompiledShader &sh) {
    const NmAirReflection &r = sh.reflection;
    if (r.sizedwords > 0 && static_cast<size_t>(r.sizedwords) * 4u <= sh.ir3_byte_count) {
        return static_cast<size_t>(r.sizedwords) * 4u;
    }
    if (r.constant_data_size > 0 && r.constant_data_offset > 0 &&
        r.constant_data_offset <= sh.ir3_byte_count) {
        return r.constant_data_offset;
    }
    return sh.ir3_byte_count;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 4 || argc > 5 || (argc == 5 && std::strcmp(argv[4], "44050000") &&
                                 std::strcmp(argv[4], "44050001"))) {
        std::fprintf(stderr, "Usage: %s <a830_suite.metallib> <out_ir3_dir> <cache_dir> [44050000|44050001]\n", argv[0]);
        return 2;
    }
    const std::string metallib_path = argv[1];
    const std::string out_dir = argv[2];
    const std::string cache_dir = argv[3];

    const std::vector<uint8_t> metallib = read_file_bytes(metallib_path);
    CHECK(!metallib.empty(), "failed to read input metallib");

    // 1. Compiler creation checks: A830 (0x44050000), A830 KGSL (0x44050001), A740 (0x43050a01), invalid
    NmAirCompiler *bad_comp = nullptr;
    CHECK(nm_air_compiler_create(0xdeadbeefu, &bad_comp) == NM_AIR_ERR_UNSUPPORTED_CHIP,
          "bogus chip_id must fail with NM_AIR_ERR_UNSUPPORTED_CHIP");
    CHECK(bad_comp == nullptr, "bad_comp must remain null");

    const bool kgsl = argc == 5 && !std::strcmp(argv[4], "44050001");
    const auto chip = kgsl ? NM_AIR_CHIP_ADRENO_830_KGSL : NM_AIR_CHIP_ADRENO_830;
    const auto other = kgsl ? NM_AIR_CHIP_ADRENO_830 : NM_AIR_CHIP_ADRENO_830_KGSL;
    std::printf("Testing chip %08x\n", unsigned(chip));
    NmAirCompiler *comp_a830 = nullptr;
    CHECK(nm_air_compiler_create(chip, &comp_a830) == NM_AIR_OK && comp_a830,
          "A830 compiler creation failed");
    CHECK(nm_air_compiler_has_mesa_backend(comp_a830) == 1, "A830 compiler must have live Mesa backend");
    CHECK(nm_air_compiler_chip_id(comp_a830) == chip, "A830 compiler chip mismatch");

    NmAirCompiler *comp_a740 = nullptr;
    CHECK(nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &comp_a740) == NM_AIR_OK && comp_a740 != nullptr,
          "nm_air_compiler_create(0x43050a01) failed");
    CHECK(nm_air_compiler_chip_id(comp_a740) == NM_AIR_CHIP_ADRENO_740, "A740 chip_id getter mismatch");

    // 2. Compile real Metal shaders for A830: compute, vertex and fragment stages
    struct ShaderSpec {
        const char *name;
        NmAirShaderStage expected_stage;
        bool expect_fp16;
        bool expect_shared;
        bool expect_subgroups;
        bool expect_inline_sampler;
        bool expect_const_data;
    };
    const ShaderSpec specs[] = {
        {"a830_compute_fp16_fma",        NM_AIR_STAGE_COMPUTE,  true,  false, false, false, false},
        {"a830_compute_shared_subgroup", NM_AIR_STAGE_COMPUTE,  false, true,  true,  false, false},
        {"a830_vertex_lit",              NM_AIR_STAGE_VERTEX,   false, false, false, false, false},
        {"a830_fragment_lit",            NM_AIR_STAGE_FRAGMENT, true,  false, false, true,  false},
        {"a830_fragment_const_lut",      NM_AIR_STAGE_FRAGMENT, false, false, false, false, false},
        {"a830_fragment_large_lut",      NM_AIR_STAGE_FRAGMENT, false, false, false, false, true},
        {"a830_vs_slot",                NM_AIR_STAGE_VERTEX,   false, false, false, false, false},
        {"a830_fs_slot",                NM_AIR_STAGE_FRAGMENT, false, false, false, false, false},
        {"a830_fs_static",              NM_AIR_STAGE_FRAGMENT, false, false, false, false, false},
        {"a830_fs_dynamic",             NM_AIR_STAGE_FRAGMENT, false, false, false, false, false},
    };

    NmAirCompiledShader vs_saved{};
    NmAirCompiledShader fs_saved{};
    bool have_vs = false;
    bool have_fs = false;

    for (const auto &sp : specs) {
        NmAirCompileRequest req{};
        req.metallib_bytes = metallib.data();
        req.metallib_size = metallib.size();
        req.function_name = sp.name;
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS |
                    NM_AIR_FLAG_CAPTURE_DISASM | NM_AIR_FLAG_VERIFY_MTLB_SHA;
        if (sp.expected_stage == NM_AIR_STAGE_FRAGMENT)
            req.flags |= NM_AIR_FLAG_FS_DESC_SET_1;
        if (sp.expected_stage == NM_AIR_STAGE_COMPUTE) {
            req.local_size_override[0] = 64;
            req.local_size_override[1] = 1;
            req.local_size_override[2] = 1;
        }

        NmAirCompiledShader sh{};
        NmAirStatus st = nm_air_compile(comp_a830, &req, &sh);
        if (st != NM_AIR_OK) {
            std::fprintf(stderr, "FAIL compiling %s for A830: status=%d detail=%s\n",
                         sp.name, static_cast<int>(st),
                         sh.error_detail_utf8 ? sh.error_detail_utf8 : "<none>");
            nm_air_shader_free(&sh);
            nm_air_compiler_destroy(comp_a830);
            nm_air_compiler_destroy(comp_a740);
            return 1;
        }

        const NmAirReflection &r = sh.reflection;
        CHECK(r.chip_id == chip, "reflection chip mismatch");
        CHECK(r.stage == static_cast<uint32_t>(sp.expected_stage), "reflection stage mismatch");
        CHECK(sh.ir3_bytes != nullptr && sh.ir3_byte_count >= 16u && (sh.ir3_byte_count % 8u) == 0u,
              "invalid A830 IR3 binary buffer");
        CHECK(r.binary_bytes == sh.ir3_byte_count, "binary_bytes mismatch");
        CHECK(sh.disasm_utf8 != nullptr && sh.disasm_bytes > 0u, "expected captured IR3 disasm");

        // Gen8 / A830 hardware invariants
        CHECK((r.flags & NM_AIR_REFL_DOUBLE_THREADSIZE) == 0u,
              "A830 (supports_double_threadsize=false) must NEVER set DOUBLE_THREADSIZE");
        CHECK((r.flags & NM_AIR_REFL_PREAMBLE_CONSTS) == 0u,
              "A830 uses explicit constant uploads (air_to_nir_cabi.cpp)");
        CHECK((r.flags & NM_AIR_REFL_QCTDD10982019_PVTMEM2X) != 0u,
              "A830 (a8xx_gen1) must advertise QCTDD10982019_double_pvtmem_size");
        if (r.imm_word_count) {
            CHECK(r.imm_words && r.imm_word_count % 4u == 0u &&
                  r.imm_const_offset_vec4 <= r.constlen_vec4s &&
                  r.imm_word_count / 4u <= r.constlen_vec4s - r.imm_const_offset_vec4,
                  "A830 immediate upload exceeds the constant register file");
        }
        if (r.constant_data_size > 0u) {
            CHECK(r.constant_data_offset <= sh.ir3_byte_count &&
                  r.constant_data_size <= sh.ir3_byte_count - r.constant_data_offset,
                  "embedded constant_data exceeds IR3 binary buffer");
        }
        if (sp.expect_fp16) {
            CHECK((r.flags & NM_AIR_REFL_USES_FP16) != 0u, "expected native FP16 reflection flag");
        }
        if (sp.expect_shared) {
            CHECK((r.flags & NM_AIR_REFL_USES_SHARED_MEM) != 0u && r.shared_size_bytes > 0u,
                  "expected shared memory usage");
        }
        if (sp.expect_subgroups) {
            CHECK((r.flags & NM_AIR_REFL_USES_SUBGROUPS) != 0u, "expected subgroup flag");
        }
        if (sp.expect_inline_sampler) {
            CHECK(r.inline_sampler_count >= 1u, "expected inline constexpr sampler reflection");
            CHECK((r.fs_mrt_written_mask & 1u) != 0u, "expected fragment MRT0 written");
        }
        const std::string name(sp.name);
        if (name == "a830_fragment_const_lut") {
            CHECK(r.constant_data_size == 0 && r.imm_word_count > 0, "small LUT must use immediates");
            for (float value : {0.14f, 0.81f, 0.95f}) {
                bool found = false;
                for (unsigned i = 0; i < r.imm_word_count; ++i)
                    found |= r.imm_words[i] == std::bit_cast<uint32_t>(value);
                CHECK(found, "small LUT immediate missing");
            }
        }
        if (sp.expect_const_data) {
            // NIR lowers each scalar to a separate 16-byte slot.
            CHECK(r.constant_data_size == 1024 * 16 && r.constant_data_offset > 0,
                  "large LUT must have embedded constant data");
            const auto *data = sh.ir3_bytes + r.constant_data_offset;
            for (unsigned i = 0; i < 1024; ++i) {
                const float value = float(i + 1);
                CHECK(!std::memcmp(data + 16 * i, &value, sizeof(value)), "large LUT value mismatch");
            }
        }
        if (name == "a830_vs_slot" || name.starts_with("a830_fs_")) {
            const bool fs = sp.expected_stage == NM_AIR_STAGE_FRAGMENT;
            const bool dynamic = name == "a830_fs_dynamic";
            const bool indexed = dynamic || name == "a830_fs_static";
            CHECK(r.bindings && r.binding_count == (indexed ? 4u : 1u), "texture binding count");
            for (unsigned i = 0; i < r.binding_count; ++i) {
                const auto &b = r.bindings[i];
                CHECK(b.desc_set == unsigned(fs) && b.desc_slot == 32 + i, "texture set or slot mismatch");
            }
            const std::string isa(sh.disasm_utf8, sh.disasm_bytes);
            CHECK(isa.find(fs ? "isam.base1." : "isam.base0.") != std::string::npos, "IR3 texture base");
            for (unsigned i = 0; i < 4; ++i) {
                const bool used = isa.find("t#" + std::to_string(32 + i) + ",") != std::string::npos;
                CHECK(used == (dynamic || i == (indexed ? 2u : 0u)), "IR3 texture index mismatch");
            }
        }
        if (sp.expected_stage == NM_AIR_STAGE_VERTEX) {
            CHECK((r.flags & NM_AIR_REFL_WRITES_POSITION) != 0u, "VS must write position");
            CHECK(r.vs_pos_regid != NM_AIR_INVALID_REGID, "VS position regid must be valid");
        }

        const size_t ilen = instr_byte_len(sh);
        CHECK(ilen >= 8u && (ilen % 8u) == 0u, "instruction byte length must be non-zero 8B aligned");
        const std::string bin_path = out_dir + "/" + sp.name + ".a830.ir3.bin";
        CHECK(write_file_bytes(bin_path, sh.ir3_bytes, ilen), "failed to write A830 .ir3.bin");

        std::printf("[A830 COMPILE] %-28s stage=%u bytes=%zu instr_bytes=%zu constlen=%u full=%u half=%u const_data=%u@%u\n",
                    sp.name, r.stage, sh.ir3_byte_count, ilen, r.constlen_vec4s,
                    r.full_reg_footprint, r.half_reg_footprint,
                    r.constant_data_size, r.constant_data_offset);

        if (std::strcmp(sp.name, "a830_vertex_lit") == 0) {
            vs_saved = sh;
            have_vs = true;
        } else if (std::strcmp(sp.name, "a830_fragment_lit") == 0) {
            fs_saved = sh;
            have_fs = true;
        } else {
            nm_air_shader_free(&sh);
        }
    }

    // 3. VS -> VPC -> FS Linkage check on A830 compiled shaders
    CHECK(have_vs && have_fs, "must have saved VS and FS shaders");
    NmAirVsFsLinkage link{};
    CHECK(nm_air_link_vs_fs(&vs_saved.reflection, &fs_saved.reflection, &link) == NM_AIR_OK,
          "nm_air_link_vs_fs failed on A830 VS+FS");
    CHECK(link.pos_loc != 0xFFu, "linked VS+FS must have valid position VPC location");
    CHECK(link.num_nonpos_var > 0u, "linked VS+FS must carry non-position varyings");
    CHECK(link.stride_in_vpc >= link.pos_loc + 4u, "stride_in_vpc must cover position");
    CHECK(link.vpc_interp_mode[0] != 0u, "flat material_id varying must set flat interp bits");
    std::printf("[A830 LINK]    vs+fs stride_in_vpc=%u num_nonpos_var=%u pos_loc=%u vs_outs=%u\n",
                link.stride_in_vpc, link.num_nonpos_var, link.pos_loc, link.vs_out_count);
    nm_air_shader_free(&vs_saved);
    nm_air_shader_free(&fs_saved);

    // 4. Chip-ID isolated disk cache test (A740 0x43050a01 vs A830 0x44050000 MUST NOT collide!)
    {
        NmAirCompileRequest req{};
        req.metallib_bytes = metallib.data();
        req.metallib_size = metallib.size();
        req.function_name = "a830_compute_fp16_fma";
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        req.local_size_override[0] = 64;
        req.local_size_override[1] = 1;
        req.local_size_override[2] = 1;

        NmAirCacheKey key_a740{};
        NmAirCacheKey key_a830{};
        NmAirCacheKey key_a830_kgsl{};
        CHECK(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &req, &key_a740) == NM_AIR_OK,
              "compute_key A740 failed");
        CHECK(nm_air_cache_compute_key(chip, &req, &key_a830) == NM_AIR_OK,
              "compute_key A830 failed");
        CHECK(nm_air_cache_compute_key(other, &req, &key_a830_kgsl) == NM_AIR_OK,
              "compute_key A830 KGSL failed");
        CHECK(std::memcmp(key_a740.bytes, key_a830.bytes, 32) != 0,
              "A740 and A830 disk cache keys MUST NOT collide");
        CHECK(std::memcmp(key_a830.bytes, key_a830_kgsl.bytes, 32) != 0,
              "distinct chip_id cache keys must remain isolated");

        // Cold A830 compile + store
        NmAirCompiledShader a830_cold{};
        int hit = -1;
        CHECK(nm_air_compile_cached(comp_a830, cache_dir.c_str(), &req, &a830_cold, &hit) == NM_AIR_OK,
              "cold cached A830 compile failed");
        CHECK(hit == 0, "expected cold miss on A830");
        CHECK(a830_cold.reflection.chip_id == chip, "cold A830 chip_id mismatch");

        // Warm A830 hit
        NmAirCompiledShader a830_warm{};
        hit = -1;
        CHECK(nm_air_compile_cached(comp_a830, cache_dir.c_str(), &req, &a830_warm, &hit) == NM_AIR_OK,
              "warm cached A830 compile failed");
        CHECK(hit == 1, "expected warm cache hit on A830");
        CHECK(a830_warm.ir3_byte_count == a830_cold.ir3_byte_count &&
                  std::memcmp(a830_warm.ir3_bytes, a830_cold.ir3_bytes, a830_cold.ir3_byte_count) == 0,
              "warm A830 cache bytes must match cold compile bit-for-bit");
        CHECK(a830_warm.reflection.flags == a830_cold.reflection.flags,
              "warm A830 reflection flags must match cold compile");

        // Cross-chip load rejection: loading A830 cache entry under A740 chip_id must fail MISMATCH
        NmAirCompiledShader wrong_chip{};
        CHECK(nm_air_cache_load(cache_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &key_a830, &wrong_chip) ==
                  NM_AIR_CACHE_ERR_MISMATCH,
              "loading A830 entry as A740 must return NM_AIR_CACHE_ERR_MISMATCH");

        // Cold A740 compile in the SAME cache_dir must miss (zero collision with A830!) and then hit!
        NmAirCompiledShader a740_cold{};
        hit = -1;
        CHECK(nm_air_compile_cached(comp_a740, cache_dir.c_str(), &req, &a740_cold, &hit) == NM_AIR_OK,
              "cold cached A740 compile in shared cache_dir failed");
        CHECK(hit == 0, "A740 must NOT hit A830 cache entry");
        CHECK(a740_cold.reflection.chip_id == NM_AIR_CHIP_ADRENO_740, "A740 chip_id mismatch");
        CHECK((a740_cold.reflection.flags & NM_AIR_REFL_PREAMBLE_CONSTS) == 0u,
              "A740 must have load_shader_consts_via_preamble=false");
        CHECK((a740_cold.reflection.flags & NM_AIR_REFL_QCTDD10982019_PVTMEM2X) == 0u,
              "A740 must have QCTDD10982019_double_pvtmem_size=false");

        NmAirCompiledShader a740_warm{};
        hit = -1;
        CHECK(nm_air_compile_cached(comp_a740, cache_dir.c_str(), &req, &a740_warm, &hit) == NM_AIR_OK,
              "warm cached A740 compile failed");
        CHECK(hit == 1, "expected warm cache hit on A740");
        CHECK(a740_warm.reflection.chip_id == NM_AIR_CHIP_ADRENO_740, "warm A740 chip_id mismatch");

        std::printf("[A830 CACHE]   isolated keys OK (a830=%.12s... != a740=%.12s...), warm hits verified\n",
                    key_a830.hex, key_a740.hex);

        nm_air_shader_free(&a830_cold);
        nm_air_shader_free(&a830_warm);
        nm_air_shader_free(&a740_cold);
        nm_air_shader_free(&a740_warm);
    }

    nm_air_compiler_destroy(comp_a830);
    nm_air_compiler_destroy(comp_a740);
    std::printf("PASS: test_air_a830 (%d/%d checks green)\n", g_checks, g_checks);
    return 0;
}
