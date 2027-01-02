// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir/air_to_nir_cabi.h"
#ifdef NM_AIR_HAS_MESA
#include "compiler/shader_enums.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool read_file(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0);
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), sz));
}

bool write_file(const std::string &path, const uint8_t *data, size_t len) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    return static_cast<bool>(f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(len)));
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <boundary.metallib> <tier1_suite.metallib> <out_ir3_dir> [corpus_metallib ...]\n", argv[0]);
        return 2;
    }

    const std::string boundary_path = argv[1];
    const std::string suite_path = argv[2];
    const std::string out_dir = argv[3];
    std::string stage2_path;
    std::string wgpu_path;
    std::string browser_path;
    std::string fix338_path;
    std::vector<std::string> link_specs;
    std::vector<std::string> corpus_args;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--stage2" && i + 1 < argc) {
            stage2_path = argv[++i];
        } else if (a == "--wgpu" && i + 1 < argc) {
            wgpu_path = argv[++i];
        } else if (a == "--browser" && i + 1 < argc) {
            browser_path = argv[++i];
        } else if (a == "--fix338" && i + 1 < argc) {
            fix338_path = argv[++i];
        } else if (a == "--link-spec" && i + 1 < argc) {
            link_specs.push_back(argv[++i]);
        } else {
            corpus_args.push_back(std::move(a));
        }
    }

    NmAirCompiler *compiler = nullptr;
    // Contract 7 negative check: bad chip ID rejected
    if (nm_air_compiler_create(0x12345678u, &compiler) != NM_AIR_ERR_UNSUPPORTED_CHIP || compiler != nullptr) {
        std::fprintf(stderr, "FAIL: bad chip ID was not rejected!\n");
        return 1;
    }

    if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &compiler) != NM_AIR_OK || !compiler) {
        std::fprintf(stderr, "FAIL: nm_air_compiler_create(A740) failed!\n");
        return 1;
    }

    std::printf("Compiler rev: %s | mesa_backend=%d\n",
                nm_air_compiler_revision(), nm_air_compiler_has_mesa_backend(compiler));
    if (!nm_air_compiler_has_mesa_backend(compiler)) {
        std::fprintf(stderr, "FAIL: Mesa backend not enabled in this test binary\n");
        nm_air_compiler_destroy(compiler);
        return 1;
    }

    std::vector<uint8_t> boundary_bytes, suite_bytes;
    if (!read_file(boundary_path, boundary_bytes) || !read_file(suite_path, suite_bytes)) {
        std::fprintf(stderr, "FAIL: could not read input metallibs\n");
        nm_air_compiler_destroy(compiler);
        return 1;
    }

    // Contract 7 negative check: missing linked function MUST fail explicitly
    {
        const char *missing[] = {"external_unlinked_helper"};
        NmAirCompileRequest req{};
        req.metallib_bytes = boundary_bytes.data();
        req.metallib_size = boundary_bytes.size();
        req.function_name = "indirect_fill_cs";
        req.missing_linked_functions = missing;
        req.missing_linked_function_count = 1;
        NmAirCompiledShader sh{};
        NmAirStatus st = nm_air_compile(compiler, &req, &sh);
        if (st != NM_AIR_ERR_MISSING_LINKED_FUNCTION || !sh.error_detail_utf8 || sh.ir3_bytes != nullptr) {
            std::fprintf(stderr, "FAIL: missing linked function check returned %d\n", st);
            nm_air_shader_free(&sh);
            nm_air_compiler_destroy(compiler);
            return 1;
        }
        std::printf("[PASS] Contract 7 missing linked function rejected: %s\n", sh.error_detail_utf8);
        nm_air_shader_free(&sh);
    }

    // Contract 7 negative check: tampered SHA-256 rejected
    {
        std::vector<uint8_t> tampered = boundary_bytes;
        tampered[tampered.size() - 64] ^= 0x55u;
        NmAirCompileRequest req{};
        req.metallib_bytes = tampered.data();
        req.metallib_size = tampered.size();
        req.function_name = "ycbcr_fs";
        req.flags = NM_AIR_FLAG_VERIFY_MTLB_SHA;
        NmAirCompiledShader sh{};
        NmAirStatus st = nm_air_compile(compiler, &req, &sh);
        if (st != NM_AIR_ERR_INVALID_MTLB) {
            std::fprintf(stderr, "FAIL: tampered metallib SHA-256 was not rejected (st=%d)\n", st);
            nm_air_shader_free(&sh);
            nm_air_compiler_destroy(compiler);
            return 1;
        }
        std::printf("[PASS] Tampered MTLB SHA-256 rejected: %s\n", sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
        nm_air_shader_free(&sh);
    }

    // Contract 7 negative check: garbage MTLB rejected WITH non-empty error_detail_utf8
    {
        const uint8_t bad_bytes[16] = {'N', 'O', 'P', 'E', 1, 2, 3, 4};
        NmAirCompileRequest req{};
        req.metallib_bytes = bad_bytes;
        req.metallib_size = sizeof(bad_bytes);
        req.function_name = "foo";
        NmAirCompiledShader sh{};
        NmAirStatus st = nm_air_compile(compiler, &req, &sh);
        if (st != NM_AIR_ERR_INVALID_MTLB || !sh.error_detail_utf8 || sh.error_detail_utf8[0] == '\0') {
            std::fprintf(stderr, "FAIL: garbage MTLB did not return NM_AIR_ERR_INVALID_MTLB + error_detail_utf8 (st=%d)\n", st);
            nm_air_shader_free(&sh);
            nm_air_compiler_destroy(compiler);
            return 1;
        }
        std::printf("[PASS] Invalid MTLB rejected with detail: %s\n", sh.error_detail_utf8);
        nm_air_shader_free(&sh);
    }

    int failures = 0;

    // Keep VS & FS compiled shaders to test nm_air_link_vs_fs()!
    NmAirCompiledShader saved_vs{};
    NmAirCompiledShader saved_fs{};
    bool have_saved_vs = false, have_saved_fs = false;

    auto compile_and_check = [&](const std::vector<uint8_t> &blob, const char *fn_name,
                                 const char *out_tag, bool expect_fp16_mad,
                                 const NmAirFuncConstValue *fcs, uint32_t fc_cnt) {
        NmAirCompileRequest req{};
        req.metallib_bytes = blob.data();
        req.metallib_size = blob.size();
        req.function_name = fn_name;
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS |
                    NM_AIR_FLAG_CAPTURE_DISASM | NM_AIR_FLAG_CAPTURE_NIR |
                    NM_AIR_FLAG_VERIFY_MTLB_SHA;
        req.func_constants = fcs;
        req.func_constant_count = fc_cnt;

        NmAirCompiledShader sh{};
        NmAirStatus st = nm_air_compile(compiler, &req, &sh);
        if (st != NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] %s: status=%d err=%s\n",
                         out_tag, st, sh.error_detail_utf8 ? sh.error_detail_utf8 : "<none>");
            ++failures;
            nm_air_shader_free(&sh);
            return;
        }

        const auto &r = sh.reflection;
        std::printf("[PASS] %-28s stage=%u ir3=%uB (%u dw) constlen=%u max_full=%d max_half=%d "
                    "brstk=%u prefetch=%u constubo=%d(+%u/%uB) wgid=0x%x binds=%u in=%u out=%u ismp=%u flags=0x%x\n",
                    out_tag, r.stage, r.binary_bytes, r.sizedwords, r.constlen_vec4s,
                    r.max_full_reg, r.max_half_reg, r.branchstack, r.num_sampler_prefetch,
                    r.consts_ubo_idx, r.constant_data_offset, r.constant_data_size,
                    r.cs_wgid_constid, r.binding_count, r.input_count, r.output_count,
                    r.inline_sampler_count, r.flags);

        if (r.binary_bytes < 8 || (r.binary_bytes % 8) != 0) {
            std::fprintf(stderr, "[FAIL] %s: invalid IR3 byte size %u\n", out_tag, r.binary_bytes);
            ++failures;
        }
        // #198.4 hardware invariants: 2-aligned branchstack, mergedregs on A740, non-zero output compmasks, 0 imm_words (preamble)
        if ((r.branchstack & 1u) != 0) {
            std::fprintf(stderr, "[FAIL] %s: odd branchstack %u (must be 2-aligned via ir3_shader_branchstack_hw)\n",
                         out_tag, r.branchstack);
            ++failures;
        }
        if (!(r.flags & NM_AIR_REFL_MERGED_REGS)) {
            std::fprintf(stderr, "[FAIL] %s: expected NM_AIR_REFL_MERGED_REGS on A740\n", out_tag);
            ++failures;
        }
        if ((r.imm_word_count % 4u) != 0 ||
            (r.imm_word_count > 0 && r.imm_const_offset_vec4 + (r.imm_word_count / 4u) > r.constlen_vec4s)) {
            std::fprintf(stderr, "[FAIL] %s: invalid imm_word_count=%u (imm_off=%u constlen=%u)\n",
                         out_tag, r.imm_word_count, r.imm_const_offset_vec4, r.constlen_vec4s);
            ++failures;
        }
        for (uint32_t oi = 0; oi < r.output_count; ++oi) {
            if (r.outputs[oi].compmask == 0) {
                std::fprintf(stderr, "[FAIL] %s: output[%u] (slot=%u) has compmask==0!\n",
                             out_tag, oi, r.outputs[oi].slot);
                ++failures;
            }
        }
        // #198.1: CS workgroup_id regid must be r48.x (0xC0) when WGID is used
        if (r.stage == NM_AIR_STAGE_COMPUTE &&
            (std::strcmp(out_tag, "boundary_indirect_fill_cs") == 0 ||
             std::strcmp(out_tag, "suite_fp16_fma_bench_cs") == 0 ||
             std::strcmp(out_tag, "suite_tex_blit_cs") == 0 ||
             std::strcmp(out_tag, "suite_shared_atomic_loop_cs") == 0)) {
            if (r.cs_wgid_constid != 0xC0u) {
                std::fprintf(stderr, "[FAIL] %s: expected cs_wgid_constid==0xC0 (r48.x), got 0x%x\n",
                             out_tag, r.cs_wgid_constid);
                ++failures;
            }
        }
        // #198.2: FS direct texture samples hoisted to sampler_prefetch[] on A740
        if (std::strcmp(out_tag, "boundary_sample_fs") == 0 || std::strcmp(out_tag, "boundary_ycbcr_fs") == 0) {
            if (r.num_sampler_prefetch == 0 || !r.sampler_prefetch[0].bindless) {
                std::fprintf(stderr, "[FAIL] %s: expected bindless sampler_prefetch[] entries, got count=%u\n",
                             out_tag, r.num_sampler_prefetch);
                ++failures;
            }
        }
        // #198.3: boundary_tri_vs embedded constant-data UBO
        if (std::strcmp(out_tag, "boundary_tri_vs") == 0) {
            if (r.consts_ubo_idx < 0 || r.constant_data_offset == 0 || r.constant_data_size == 0) {
                std::fprintf(stderr, "[FAIL] %s: expected embedded consts_ubo (idx=%d off=%u sz=%u)\n",
                             out_tag, r.consts_ubo_idx, r.constant_data_offset, r.constant_data_size);
                ++failures;
            }
        }
        // #198.4: frag_deriv_discard_fs must report HAS_KILL + NEED_PIXLOD + USES_DISCARD
        if (std::strcmp(out_tag, "suite_frag_deriv_discard_fs") == 0) {
            if (!(r.flags & NM_AIR_REFL_HAS_KILL) || !(r.flags & NM_AIR_REFL_NEED_PIXLOD)) {
                std::fprintf(stderr, "[FAIL] %s: expected HAS_KILL and NEED_PIXLOD flags (got 0x%x)\n",
                             out_tag, r.flags);
                ++failures;
            }
        }
        // Inline constexpr sampler decoding check on QuartzCore asg_frag_lpf
        if (std::strcmp(out_tag, "corpus_asg_frag_lpf") == 0) {
            if (r.inline_sampler_count == 0 || r.inline_samplers[0].desc_slot != 176u ||
                r.inline_samplers[0].unnormalized_coords != 1u) {
                std::fprintf(stderr, "[FAIL] %s: expected inline constexpr sampler at slot 176 (pixel coords)\n", out_tag);
                ++failures;
            }
        }

        if (expect_fp16_mad) {
            const bool has_mad_f16 = sh.disasm_utf8 &&
                                     (std::strstr(sh.disasm_utf8, "mad.f16") != nullptr ||
                                      std::strstr(sh.disasm_utf8, "add.f16") != nullptr ||
                                      std::strstr(sh.disasm_utf8, "mul.f16") != nullptr);
            if (!has_mad_f16 || !(r.flags & NM_AIR_REFL_USES_FP16)) {
                std::fprintf(stderr, "[FAIL] %s: expected native FP16 mad.f16 in IR3 disasm!\n%s\n",
                             out_tag, sh.disasm_utf8 ? sh.disasm_utf8 : "<no disasm>");
                ++failures;
            } else {
                std::printf("       -> VERIFIED NATIVE A740 FP16 ALU (mad.f16 on merged hr* regs, max_full=%d, max_half=%d)!\n",
                            r.max_full_reg, r.max_half_reg);
            }
        }

        const std::string bin_path = out_dir + "/" + out_tag + ".ir3.bin";
        write_file(bin_path, sh.ir3_bytes, sh.ir3_byte_count);
        if (sh.disasm_utf8) {
            write_file(out_dir + "/" + out_tag + ".ir3.asm",
                       reinterpret_cast<const uint8_t *>(sh.disasm_utf8), sh.disasm_bytes);
        }
        if (std::strcmp(out_tag, "boundary_tri_vs") == 0) {
            saved_vs = sh;
            have_saved_vs = true;
        } else if (std::strcmp(out_tag, "boundary_sample_fs") == 0) {
            saved_fs = sh;
            have_saved_fs = true;
        } else {
            nm_air_shader_free(&sh);
        }
    };

    // 1. All 5 ShengApiBoundary shaders (including function constants specialization!)
    compile_and_check(boundary_bytes, "indirect_fill_cs", "boundary_indirect_fill_cs", false, nullptr, 0);
    compile_and_check(boundary_bytes, "tri_vs",           "boundary_tri_vs",           false, nullptr, 0);
    {
        NmAirFuncConstValue fcs[2]{};
        fcs[0].index = 0; fcs[0].type = NM_AIR_FC_UINT32; fcs[0].size = 4;
        uint32_t mode = 1u; std::memcpy(fcs[0].data, &mode, 4);
        fcs[1].index = 1; fcs[1].type = NM_AIR_FC_FLOAT; fcs[1].size = 4;
        float gain = 1.5f; std::memcpy(fcs[1].data, &gain, 4);
        compile_and_check(boundary_bytes, "solid_fs", "boundary_solid_fs_fc_mode1", false, fcs, 2);
        compile_and_check(boundary_bytes, "solid_fs", "boundary_solid_fs_default",  false, nullptr, 0);
    }
    compile_and_check(boundary_bytes, "sample_fs", "boundary_sample_fs", false, nullptr, 0);
    compile_and_check(boundary_bytes, "ycbcr_fs",  "boundary_ycbcr_fs",  false, nullptr, 0);

    // 2. Tier 1 FP16 + Blit + Shared/Atomic/Loop/Switch + Deriv/Discard/MSAA/Cube/3D suite
    compile_and_check(suite_bytes, "fp16_fma_bench_cs",     "suite_fp16_fma_bench_cs",     true,  nullptr, 0);
    compile_and_check(suite_bytes, "tex_blit_cs",           "suite_tex_blit_cs",           false, nullptr, 0);
    compile_and_check(suite_bytes, "shared_atomic_loop_cs", "suite_shared_atomic_loop_cs", false, nullptr, 0);
    compile_and_check(suite_bytes, "frag_deriv_discard_fs", "suite_frag_deriv_discard_fs", false, nullptr, 0);

    // 2b. Verify opt-in NM_AIR_FLAG_FS_DESC_SET_1 (VS desc_set=0 / FS desc_set=1 isolation)
    {
        NmAirCompileRequest req{};
        req.metallib_bytes = boundary_bytes.data();
        req.metallib_size = boundary_bytes.size();
        req.function_name = "sample_fs";
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
        NmAirCompiledShader sh{};
        NmAirStatus st = nm_air_compile(compiler, &req, &sh);
        if (st != NM_AIR_OK || sh.reflection.binding_count < 2 ||
            sh.reflection.bindings[0].desc_set != 1u || sh.reflection.bindings[1].desc_set != 1u ||
            sh.reflection.num_sampler_prefetch == 0 ||
            sh.reflection.sampler_prefetch[0].tex_id != 1u ||
            sh.reflection.sampler_prefetch[0].samp_id != 1u) {
            std::fprintf(stderr, "[FAIL] NM_AIR_FLAG_FS_DESC_SET_1 check failed (st=%d)\n", st);
            ++failures;
        } else {
            std::printf("[PASS] NM_AIR_FLAG_FS_DESC_SET_1(sample_fs): binds=%u desc_set=1 prefetch_base=(tex=1,samp=1)\n",
                        sh.reflection.binding_count);
        }
        nm_air_shader_free(&sh);
    }

    // 2c. Optional Stage 2 texture/inline-sampler probe (--stage2)
    if (!stage2_path.empty()) {
        std::vector<uint8_t> s2_bytes;
        if (!read_file(stage2_path, s2_bytes)) {
            std::fprintf(stderr, "[FAIL] could not read --stage2 metallib %s\n", stage2_path.c_str());
            ++failures;
        } else {
            NmAirCompileRequest req{};
            req.metallib_bytes = s2_bytes.data();
            req.metallib_size = s2_bytes.size();
            req.function_name = "stage2_tex_ops_fs";
            req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_DISASM;
            NmAirCompiledShader sh{};
            NmAirStatus st = nm_air_compile(compiler, &req, &sh);
            uint32_t ismp_mask = 0;
            for (uint32_t k = 0; k < sh.reflection.inline_sampler_count; ++k) {
                const uint32_t sl = sh.reflection.inline_samplers[k].desc_slot;
                if (sl >= 176u && sl < 192u) ismp_mask |= (1u << (sl - 176u));
            }
            if (st != NM_AIR_OK || sh.reflection.inline_sampler_count < 4u || (ismp_mask & 0xFu) != 0xFu) {
                std::fprintf(stderr, "[FAIL] stage2_tex_ops_fs: st=%d ismp=%u mask=0x%x err=%s\n",
                             st, sh.reflection.inline_sampler_count, ismp_mask,
                             sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                ++failures;
            } else {
                std::printf("[PASS] stage2_tex_ops_fs            ir3=%uB ismp=%u (slots mask=0x%x in 176..179)\n",
                            sh.reflection.binary_bytes, sh.reflection.inline_sampler_count, ismp_mask);
                write_file(out_dir + "/stage2_tex_ops_fs.ir3.bin", sh.ir3_bytes, sh.ir3_byte_count);
            }
            nm_air_shader_free(&sh);
        }
    }

    // 2d. Optional Stage 2 Wave B WebGPU/ANGLE subgroup + Argument Buffer + VFT probe (--wgpu)
    if (!wgpu_path.empty()) {
        std::vector<uint8_t> wg_bytes;
        if (!read_file(wgpu_path, wg_bytes)) {
            std::fprintf(stderr, "[FAIL] could not read --wgpu metallib %s\n", wgpu_path.c_str());
            ++failures;
        } else {
            // (a) Full WebGPU/ANGLE subgroup ops
            {
                NmAirCompileRequest req{};
                req.metallib_bytes = wg_bytes.data();
                req.metallib_size = wg_bytes.size();
                req.function_name = "simd_webgpu_cs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_DISASM;
                NmAirCompiledShader sh{};
                NmAirStatus st = nm_air_compile(compiler, &req, &sh);
                if (st != NM_AIR_OK || !(sh.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS)) {
                    std::fprintf(stderr, "[FAIL] wgpu_simd_webgpu_cs: st=%d flags=0x%x err=%s\n",
                                 st, sh.reflection.flags, sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] wgpu_simd_webgpu_cs          ir3=%uB sg=%u flags=0x%x\n",
                                sh.reflection.binary_bytes, sh.reflection.subgroup_size, sh.reflection.flags);
                    write_file(out_dir + "/wgpu_simd_webgpu_cs.ir3.bin", sh.ir3_bytes, sh.ir3_byte_count);
                }
                nm_air_shader_free(&sh);
            }
            // (a2) Quad broadcast, quad swap h/v/d, dynamic quad_shuffle/xor/down/up, quad_sum
            {
                NmAirCompileRequest req{};
                req.metallib_bytes = wg_bytes.data();
                req.metallib_size = wg_bytes.size();
                req.function_name = "quad_webgpu_cs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_DISASM;
                NmAirCompiledShader sh{};
                NmAirStatus st = nm_air_compile(compiler, &req, &sh);
                if (st != NM_AIR_OK || !(sh.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS)) {
                    std::fprintf(stderr, "[FAIL] wgpu_quad_webgpu_cs: st=%d flags=0x%x err=%s\n",
                                 st, sh.reflection.flags, sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] wgpu_quad_webgpu_cs          ir3=%uB sg=%u flags=0x%x\n",
                                sh.reflection.binary_bytes, sh.reflection.subgroup_size, sh.reflection.flags);
                    write_file(out_dir + "/wgpu_quad_webgpu_cs.ir3.bin", sh.ir3_bytes, sh.ir3_byte_count);
                }
                nm_air_shader_free(&sh);
            }
            // (b) Contract 7 negative check: argbuf_vft_cs WITHOUT bound VFT MUST fail with NM_AIR_ERR_MISSING_LINKED_FUNCTION
            {
                NmAirCompileRequest req{};
                req.metallib_bytes = wg_bytes.data();
                req.metallib_size = wg_bytes.size();
                req.function_name = "argbuf_vft_cs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                NmAirCompiledShader sh{};
                NmAirStatus st = nm_air_compile(compiler, &req, &sh);
                if (st != NM_AIR_ERR_MISSING_LINKED_FUNCTION || !sh.error_detail_utf8) {
                    std::fprintf(stderr, "[FAIL] argbuf_vft_cs unbound VFT returned st=%d (expected %d)\n",
                                 st, NM_AIR_ERR_MISSING_LINKED_FUNCTION);
                    ++failures;
                } else {
                    std::printf("[PASS] Contract 7 unbound VFT rejected: %s\n", sh.error_detail_utf8);
                }
                nm_air_shader_free(&sh);
            }
            // (c) argbuf_vft_cs WITH bound VFT [blend_add, blend_mul] + Argument Buffer resource slots 256..258
            {
                NmAirLinkedFunction entries[2]{};
                entries[0].symbol_name = "blend_add";
                entries[0].metallib_bytes = wg_bytes.data();
                entries[0].metallib_size = wg_bytes.size();
                entries[0].entry_name = "blend_add";
                entries[1].symbol_name = "blend_mul";
                entries[1].metallib_bytes = wg_bytes.data();
                entries[1].metallib_size = wg_bytes.size();
                entries[1].entry_name = "blend_mul";

                NmAirVisibleFunctionTable vft{};
                vft.location_index = 1;
                vft.entries = entries;
                vft.entry_count = 2;

                NmAirCompileRequest req{};
                req.metallib_bytes = wg_bytes.data();
                req.metallib_size = wg_bytes.size();
                req.function_name = "argbuf_vft_cs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_DISASM;
                req.visible_function_tables = &vft;
                req.visible_function_table_count = 1;

                NmAirCompiledShader sh{};
                NmAirStatus st = nm_air_compile(compiler, &req, &sh);
                bool has_256 = false, has_257 = false, has_258 = false;
                if (st == NM_AIR_OK) {
                    for (uint32_t bi = 0; bi < sh.reflection.binding_count; ++bi) {
                        const uint32_t sl = sh.reflection.bindings[bi].desc_slot;
                        if (sl == 256u) has_256 = true;
                        else if (sl == 257u) has_257 = true;
                        else if (sl == 258u) has_258 = true;
                    }
                }
                if (st != NM_AIR_OK || !has_256 || !has_257 || !has_258) {
                    std::fprintf(stderr, "[FAIL] wgpu_argbuf_vft_cs: st=%d binds=%u (256=%d,257=%d,258=%d) err=%s\n",
                                 st, sh.reflection.binding_count, has_256, has_257, has_258,
                                 sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] wgpu_argbuf_vft_cs           ir3=%uB binds=%u (argbuf slots 256/257/258 + VFT[1]x2)\n",
                                sh.reflection.binary_bytes, sh.reflection.binding_count);
                    write_file(out_dir + "/wgpu_argbuf_vft_cs.ir3.bin", sh.ir3_bytes, sh.ir3_byte_count);
                }
                nm_air_shader_free(&sh);
            }
        }
    }

    // 2e. Optional Browser / ANGLE-Metal / Dawn-Metal probe (--browser):
    // texture2d_array, depth2d/depth2d_array/depth2d_ms, cube_array, texture_buffer,
    // non-uniform [[threads_per_grid]] / variable workgroup_size, [[sample_id]]/[[sample_mask]] in/out,
    // [[depth(any)]] dense output regid, [[render_target_array_index]]/[[viewport_array_index]] VS+FS.
    if (!browser_path.empty()) {
        std::vector<uint8_t> br_bytes;
        if (!read_file(browser_path, br_bytes)) {
            std::fprintf(stderr, "[FAIL] could not read --browser metallib %s\n", browser_path.c_str());
            ++failures;
        } else {
            NmAirCompiledShader bvs{}, bfs{};
            bool have_bvs = false, have_bfs = false;
            {
                NmAirCompileRequest req{};
                req.metallib_bytes = br_bytes.data(); req.metallib_size = br_bytes.size();
                req.function_name = "browser_layer_vp_vs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                NmAirStatus st = nm_air_compile(compiler, &req, &bvs);
                if (st != NM_AIR_OK || bvs.reflection.vs_pos_regid == NM_AIR_INVALID_REGID ||
                    bvs.reflection.vs_layer_regid == NM_AIR_INVALID_REGID ||
                    bvs.reflection.vs_viewport_regid == NM_AIR_INVALID_REGID) {
                    std::fprintf(stderr, "[FAIL] browser_layer_vp_vs: st=%d pos=0x%x layer=0x%x vp=0x%x err=%s\n",
                                 st, bvs.reflection.vs_pos_regid, bvs.reflection.vs_layer_regid,
                                 bvs.reflection.vs_viewport_regid,
                                 bvs.error_detail_utf8 ? bvs.error_detail_utf8 : "");
                    ++failures;
                } else {
                    have_bvs = true;
                    std::printf("[PASS] browser_layer_vp_vs          ir3=%uB pos=0x%x layer=0x%x vp=0x%x\n",
                                bvs.reflection.binary_bytes, bvs.reflection.vs_pos_regid,
                                bvs.reflection.vs_layer_regid, bvs.reflection.vs_viewport_regid);
                    write_file(out_dir + "/browser_layer_vp_vs.ir3.bin", bvs.ir3_bytes, bvs.ir3_byte_count);
                }
            }
            {
                NmAirCompileRequest req{};
                req.metallib_bytes = br_bytes.data(); req.metallib_size = br_bytes.size();
                req.function_name = "browser_msaa_array_depth_fs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                NmAirStatus st = nm_air_compile(compiler, &req, &bfs);
                const auto &r = bfs.reflection;
                if (st != NM_AIR_OK || r.fs_sample_id_regid == NM_AIR_INVALID_REGID ||
                    r.fs_sample_mask_in_regid == NM_AIR_INVALID_REGID ||
                    r.fs_depth_regid == NM_AIR_INVALID_REGID ||
                    r.fs_smask_out_regid == NM_AIR_INVALID_REGID ||
                    !(r.flags & NM_AIR_REFL_WRITES_DEPTH) || r.output_count != 3u) {
                    std::fprintf(stderr, "[FAIL] browser_msaa_array_depth_fs: st=%d sid=0x%x smin=0x%x z=0x%x smout=0x%x out=%u flags=0x%x err=%s\n",
                                 st, r.fs_sample_id_regid, r.fs_sample_mask_in_regid, r.fs_depth_regid,
                                 r.fs_smask_out_regid, r.output_count, r.flags,
                                 bfs.error_detail_utf8 ? bfs.error_detail_utf8 : "");
                    ++failures;
                } else {
                    have_bfs = true;
                    std::printf("[PASS] browser_msaa_array_depth_fs  ir3=%uB sid=0x%x smin=0x%x z=0x%x smout=0x%x out=%u\n",
                                r.binary_bytes, r.fs_sample_id_regid, r.fs_sample_mask_in_regid,
                                r.fs_depth_regid, r.fs_smask_out_regid, r.output_count);
                    write_file(out_dir + "/browser_msaa_array_depth_fs.ir3.bin", bfs.ir3_bytes, bfs.ir3_byte_count);
                }
            }
            if (have_bvs && have_bfs) {
                NmAirVsFsLinkage blk{};
                if (nm_air_link_vs_fs(&bvs.reflection, &bfs.reflection, &blk) != NM_AIR_OK ||
                    blk.pos_loc == 0xFFu || blk.layer_loc == 0xFFu || blk.viewport_loc == 0xFFu) {
                    std::fprintf(stderr, "[FAIL] nm_air_link_vs_fs(browser_layer_vp_vs -> browser_msaa_array_depth_fs) failed!\n");
                    ++failures;
                } else {
                    std::printf("[PASS] nm_air_link_vs_fs(layer_vp -> msaa_depth): pos=%u layer=%u vp=%u stride=%u\n",
                                blk.pos_loc, blk.layer_loc, blk.viewport_loc, blk.stride_in_vpc);
                }
            }
            nm_air_shader_free(&bvs);
            nm_air_shader_free(&bfs);
            {
                NmAirCompileRequest req{};
                req.metallib_bytes = br_bytes.data(); req.metallib_size = br_bytes.size();
                req.function_name = "browser_cube_array_fs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                NmAirCompiledShader sh{};
                NmAirStatus st = nm_air_compile(compiler, &req, &sh);
                if (st != NM_AIR_OK) {
                    std::fprintf(stderr, "[FAIL] browser_cube_array_fs: st=%d err=%s\n",
                                 st, sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] browser_cube_array_fs        ir3=%uB in=%u out=%u\n",
                                sh.reflection.binary_bytes, sh.reflection.input_count, sh.reflection.output_count);
                    write_file(out_dir + "/browser_cube_array_fs.ir3.bin", sh.ir3_bytes, sh.ir3_byte_count);
                }
                nm_air_shader_free(&sh);
            }
            {
                NmAirCompileRequest req{};
                req.metallib_bytes = br_bytes.data(); req.metallib_size = br_bytes.size();
                req.function_name = "browser_texbuf_nonuniform_cs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                NmAirCompiledShader sh{};
                NmAirStatus st = nm_air_compile(compiler, &req, &sh);
                const auto &r = sh.reflection;
                if (st != NM_AIR_OK || r.cs_wgid_constid != 0xC0u ||
                    r.cs_wgsize_constid == NM_AIR_INVALID_REGID ||
                    r.cs_num_workgroups_constid == NM_AIR_INVALID_REGID ||
                    r.local_size[0] != 0u) {
                    std::fprintf(stderr, "[FAIL] browser_texbuf_nonuniform_cs: st=%d wgid=0x%x wgsize=0x%x nwg=0x%x ls=%u err=%s\n",
                                 st, r.cs_wgid_constid, r.cs_wgsize_constid, r.cs_num_workgroups_constid,
                                 r.local_size[0], sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] browser_texbuf_nonuniform_cs ir3=%uB wgid=0x%x wgsize=0x%x nwg=0x%x (variable local_size)\n",
                                r.binary_bytes, r.cs_wgid_constid, r.cs_wgsize_constid, r.cs_num_workgroups_constid);
                    write_file(out_dir + "/browser_texbuf_nonuniform_cs.ir3.bin", sh.ir3_bytes, sh.ir3_byte_count);
                }
                nm_air_shader_free(&sh);
            }
        }
    }

    // 3. Optional real macOS 27.3 26C5035r corpus metallib::function[::fcs|::expect_missing_linked] specs
    NmAirFuncConstValue default_fcs[64]{};
    for (uint32_t k = 0; k < 64; ++k) {
        default_fcs[k].index = k;
        default_fcs[k].type = NM_AIR_FC_UINT32;
        default_fcs[k].size = 16;
    }

    // 3a. Optional cross-module MTLLinkedFunctions specs (--link-spec host_lib::host_fn::sym::vis_lib::vis_fn)
    for (const std::string &lspec : link_specs) {
        std::vector<std::string> parts;
        size_t pos = 0;
        while (true) {
            size_t nxt = lspec.find("::", pos);
            if (nxt == std::string::npos) { parts.push_back(lspec.substr(pos)); break; }
            parts.push_back(lspec.substr(pos, nxt - pos));
            pos = nxt + 2;
        }
        if (parts.size() != 5) continue;
        std::vector<uint8_t> hblob, vblob;
        if (!read_file(parts[0], hblob) || !read_file(parts[3], vblob)) {
            std::fprintf(stderr, "[FAIL] could not read --link-spec metallibs\n");
            ++failures;
            continue;
        }
        NmAirLinkedFunction lf{};
        lf.symbol_name = parts[2].c_str();
        lf.entry_name = parts[4].c_str();
        lf.metallib_bytes = vblob.data();
        lf.metallib_size = vblob.size();
        NmAirCompileRequest req{};
        req.metallib_bytes = hblob.data();
        req.metallib_size = hblob.size();
        req.function_name = parts[1].c_str();
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        req.func_constants = default_fcs;
        req.func_constant_count = 64u;
        req.linked_functions = &lf;
        req.linked_function_count = 1u;
        NmAirCompiledShader sh{};
        NmAirStatus st = nm_air_compile(compiler, &req, &sh);
        if (st != NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] linked %s + %s: st=%d err=%s\n",
                         parts[1].c_str(), parts[4].c_str(), st,
                         sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
            ++failures;
        } else {
            std::printf("[PASS] linked %-26s + %-18s ir3=%uB\n",
                        parts[1].c_str(), parts[4].c_str(), sh.reflection.binary_bytes);
            write_file(out_dir + "/linked_" + parts[4] + ".ir3.bin", sh.ir3_bytes, sh.ir3_byte_count);
        }
        nm_air_shader_free(&sh);
    }
    for (const std::string &spec : corpus_args) {
        size_t sep = spec.find("::");
        if (sep == std::string::npos) continue;
        std::string mpath = spec.substr(0, sep);
        std::string rest = spec.substr(sep + 2);
        bool supply_fcs = false;
        bool expect_missing_linked = false;
        size_t sep2 = rest.find("::");
        std::string fname = rest;
        if (sep2 != std::string::npos) {
            fname = rest.substr(0, sep2);
            const std::string mode = rest.substr(sep2 + 2);
            supply_fcs = (mode == "fcs" || mode == "expect_missing_linked");
            expect_missing_linked = (mode == "expect_missing_linked");
        }
        std::vector<uint8_t> mblob;
        if (!read_file(mpath, mblob)) {
            std::fprintf(stderr, "[FAIL] could not read corpus metallib %s\n", mpath.c_str());
            ++failures;
            continue;
        }
        if (expect_missing_linked) {
            NmAirCompileRequest req{};
            req.metallib_bytes = mblob.data();
            req.metallib_size = mblob.size();
            req.function_name = fname.c_str();
            req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
            req.func_constants = default_fcs;
            req.func_constant_count = 64u;
            NmAirCompiledShader sh{};
            NmAirStatus st = nm_air_compile(compiler, &req, &sh);
            if (st != NM_AIR_ERR_MISSING_LINKED_FUNCTION || !sh.error_detail_utf8) {
                std::fprintf(stderr, "[FAIL] corpus_%s expected NM_AIR_ERR_MISSING_LINKED_FUNCTION, got %d\n",
                             fname.c_str(), st);
                ++failures;
            } else {
                std::printf("[PASS] Contract 7 corpus_%-26s rejected unlinked fn: %s\n",
                            fname.c_str(), sh.error_detail_utf8);
            }
            nm_air_shader_free(&sh);
            continue;
        }
        std::string tag = "corpus_" + fname;
        compile_and_check(mblob, fname.c_str(), tag.c_str(), false,
                          supply_fcs ? default_fcs : nullptr, supply_fcs ? 64u : 0u);

        // #295 live QuartzCore fixed_frag_lph_cph named & vector function constant metadata + compile check
        if (fname == "fixed_frag_lph_cph") {
            NmAirFuncConstInfo *q_fcs = nullptr;
            uint32_t q_cnt = 0;
            NmAirStatus qst = nm_air_metallib_list_function_constants(
                mblob.data(), mblob.size(), "fixed_frag_lph_cph", &q_fcs, &q_cnt);
            bool found_generic = false, found_att = false, found_opc0 = false, found_ext0 = false;
            std::vector<NmAirFuncConstValue> named_vals;
            if (qst == NM_AIR_OK && q_fcs && q_cnt == 62u) {
                for (uint32_t qi = 0; qi < q_cnt; ++qi) {
                    const NmAirFuncConstInfo &fi = q_fcs[qi];
                    const uint32_t base = NM_AIR_FC_TYPE_BASE(fi.type);
                    const uint32_t comps = NM_AIR_FC_TYPE_COMPONENTS(fi.type);
                    if (std::strcmp(fi.name, "fc_generic") == 0) {
                        found_generic = (fi.index == 0u && base == NM_AIR_FC_BOOL && comps == 1u && fi.required == 1u);
                    } else if (std::strcmp(fi.name, "fc_attachment_count") == 0) {
                        found_att = (fi.index == 5u && base == NM_AIR_FC_UINT8 && comps == 1u && fi.required == 1u);
                    } else if (std::strcmp(fi.name, "fc_color_opcodes0") == 0) {
                        found_opc0 = (fi.index == 59u && base == NM_AIR_FC_UINT8 && comps == 4u && fi.required == 0u);
                    } else if (std::strcmp(fi.name, "fc_color_opcodes_ext0") == 0) {
                        found_ext0 = (fi.index == 61u && base == NM_AIR_FC_UINT8 && comps == 2u && fi.required == 0u);
                    }
                    // Simulate NativeAdrenoMetalV2 resolving newNamedConstantArray -> index + vector FCs
                    if (fi.required || std::strcmp(fi.name, "fc_color_opcodes0") == 0 ||
                        std::strcmp(fi.name, "fc_color_opcodes_ext0") == 0) {
                        NmAirFuncConstValue v{};
                        v.index = fi.index;
                        v.type = fi.type;
                        const uint32_t elem_sz =
                            (base == NM_AIR_FC_BOOL || base == NM_AIR_FC_INT8 || base == NM_AIR_FC_UINT8) ? 1u :
                            (base == NM_AIR_FC_INT16 || base == NM_AIR_FC_UINT16 || base == NM_AIR_FC_HALF) ? 2u : 4u;
                        v.size = comps * elem_sz;
                        if (std::strcmp(fi.name, "fc_attachment_count") == 0 ||
                            std::strcmp(fi.name, "fc_has_attachment_0") == 0) {
                            v.data[0] = 1u;
                        } else if (std::strcmp(fi.name, "fc_color_opcodes0") == 0) {
                            v.data[0] = 1u; v.data[1] = 2u; v.data[2] = 3u; v.data[3] = 4u;
                        } else if (std::strcmp(fi.name, "fc_color_opcodes_ext0") == 0) {
                            v.data[0] = 5u; v.data[1] = 6u;
                        }
                        named_vals.push_back(v);
                    }
                }
            }
            NmAirCompileRequest nreq{};
            nreq.metallib_bytes = mblob.data();
            nreq.metallib_size = mblob.size();
            nreq.function_name = "fixed_frag_lph_cph";
            nreq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
            nreq.func_constants = named_vals.data();
            nreq.func_constant_count = static_cast<uint32_t>(named_vals.size());
            NmAirCompiledShader nsh{};
            NmAirStatus nst = nm_air_compile(compiler, &nreq, &nsh);
            if (qst != NM_AIR_OK || q_cnt != 62u || !found_generic || !found_att || !found_opc0 || !found_ext0 ||
                nst != NM_AIR_OK || nsh.ir3_byte_count == 0) {
                std::fprintf(stderr,
                             "[FAIL] #295 QuartzCore fixed_frag_lph_cph FC list+named/vec compile: "
                             "qst=%d q_cnt=%u flags=%d%d%d%d nst=%d err=%s\n",
                             qst, q_cnt, found_generic, found_att, found_opc0, found_ext0, nst,
                             nsh.error_detail_utf8 ? nsh.error_detail_utf8 : "");
                ++failures;
            } else {
                std::printf("[PASS] #295 nm_air_metallib_list_function_constants(QuartzCore fixed_frag_lph_cph): "
                            "cnt=%u (fc_generic=bool[1]@0, fc_color_opcodes0=uchar4@59, ext0=uchar2@61) -> "
                            "named+vec compile ir3=%uB\n",
                            q_cnt, static_cast<unsigned>(nsh.ir3_byte_count));
            }
            nm_air_shader_free(&nsh);
            nm_air_metallib_free_function_constants(q_fcs);

            // B1-P0.1 (Stage B Run #5 Hang #1-#15 smoking gun):
            // Verify ALL 3 QuartzCore [[point_coord]] fragment shaders (fixed_frag_{lph_cph,lph_cpf,lpf_cpf})
            // with fc_generic=1 AND fc=all1 preserve PERSP_PIXEL barycentric register (fs_ij_regid[0] != 0xFC),
            // have zero sysval+bary collision, and link cleanly with fixed_vert_lph_gen (single PSIZ output,
            // VPC_VARYING_REPLACE_MODE[2] == 0x00090000)!
            {
                const char *qc_pntc_fs[3] = {"fixed_frag_lph_cph", "fixed_frag_lph_cpf", "fixed_frag_lpf_cpf"};

                // Compile fixed_vert_lph_gen with fc_generic=1 (all other required FCs=0) and verify single VARYING_SLOT_PSIZ output
                NmAirFuncConstInfo *v_fcs = nullptr;
                uint32_t v_fc_cnt = 0;
                nm_air_metallib_list_function_constants(mblob.data(), mblob.size(), "fixed_vert_lph_gen", &v_fcs, &v_fc_cnt);
                std::vector<NmAirFuncConstValue> v_fc_gen1(v_fc_cnt);
                for (uint32_t k = 0; k < v_fc_cnt; ++k) {
                    v_fc_gen1[k].index = v_fcs[k].index;
                    v_fc_gen1[k].type = v_fcs[k].type;
                    v_fc_gen1[k].size = 0;
                    v_fc_gen1[k].data[0] = (v_fcs[k].index == 0u) ? 1u : 0u;
                }
                nm_air_metallib_free_function_constants(v_fcs);
                NmAirCompileRequest vreq{};
                vreq.metallib_bytes = mblob.data(); vreq.metallib_size = mblob.size();
                vreq.function_name = "fixed_vert_lph_gen";
                vreq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                vreq.func_constants = v_fc_gen1.data(); vreq.func_constant_count = static_cast<uint32_t>(v_fc_gen1.size());
                NmAirCompiledShader vsh{};
                const NmAirStatus vst = nm_air_compile(compiler, &vreq, &vsh);
                uint32_t psiz_outs = 0;
                if (vst == NM_AIR_OK) {
                    for (uint32_t oi = 0; oi < vsh.reflection.output_count; ++oi) {
                        if (vsh.reflection.outputs[oi].slot == VARYING_SLOT_PSIZ) ++psiz_outs;
                    }
                }
                if (vst != NM_AIR_OK || psiz_outs != 1u) {
                    std::fprintf(stderr, "[FAIL] B1-P0.1 QuartzCore fixed_vert_lph_gen(fc_generic=1): vst=%d psiz_outs=%u err=%s\n",
                                 vst, psiz_outs, vsh.error_detail_utf8 ? vsh.error_detail_utf8 : "");
                    ++failures;
                }

                for (int fi = 0; fi < 3; ++fi) {
                    const char *fname = qc_pntc_fs[fi];
                    NmAirFuncConstInfo *all_fcs = nullptr;
                    uint32_t all_cnt = 0;
                    nm_air_metallib_list_function_constants(mblob.data(), mblob.size(), fname, &all_fcs, &all_cnt);
                    std::vector<NmAirFuncConstValue> fc_gen1_vec(all_cnt), fc_all1(all_cnt);
                    for (uint32_t k = 0; k < all_cnt; ++k) {
                        fc_gen1_vec[k].index = all_fcs[k].index;
                        fc_gen1_vec[k].type = all_fcs[k].type;
                        fc_gen1_vec[k].size = 0;
                        fc_gen1_vec[k].data[0] = (all_fcs[k].index == 0u) ? 1u : 0u;
                        fc_all1[k].index = all_fcs[k].index;
                        fc_all1[k].type = all_fcs[k].type;
                        fc_all1[k].size = 0;
                        fc_all1[k].data[0] = 1u;
                    }
                    nm_air_metallib_free_function_constants(all_fcs);

                    for (int mode = 0; mode < 2; ++mode) {
                        NmAirCompileRequest freq{};
                        freq.metallib_bytes = mblob.data(); freq.metallib_size = mblob.size();
                        freq.function_name = fname;
                        freq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
                        if (mode == 0) {
                            freq.func_constants = fc_gen1_vec.data(); freq.func_constant_count = static_cast<uint32_t>(fc_gen1_vec.size());
                        } else {
                            freq.func_constants = fc_all1.data(); freq.func_constant_count = static_cast<uint32_t>(fc_all1.size());
                        }
                        NmAirCompiledShader fsh{};
                        const NmAirStatus fst = nm_air_compile(compiler, &freq, &fsh);
                        bool bad_slot = false;
                        if (fst == NM_AIR_OK) {
                            for (uint32_t ii = 0; ii < fsh.reflection.input_count; ++ii) {
                                const auto &inp = fsh.reflection.inputs[ii];
                                if (inp.sysval && inp.bary) bad_slot = true;
                            }
                        }
                        if (fst != NM_AIR_OK || bad_slot || fsh.reflection.fs_ij_regid[0] == 0xFCu ||
                            fsh.reflection.fs_sysval_regs_count == 0u) {
                            std::fprintf(stderr,
                                         "[FAIL] B1-P0.1 %s (mode=%d): st=%d ij0=0x%x sysval_regs=%u bad_slot=%d err=%s\n",
                                         fname, mode, fst, fsh.reflection.fs_ij_regid[0],
                                         fsh.reflection.fs_sysval_regs_count, bad_slot ? 1 : 0,
                                         fsh.error_detail_utf8 ? fsh.error_detail_utf8 : "");
                            ++failures;
                        } else if (vst == NM_AIR_OK) {
                            NmAirVsFsLinkage qlk{};
                            const NmAirStatus qst_lk = nm_air_link_vs_fs(&vsh.reflection, &fsh.reflection, &qlk);
                            const bool link_required = (fi < 2);
                            if (fsh.reflection.constlen_vec4s > 384u ||
                                (link_required ? (qst_lk != NM_AIR_OK) : (qst_lk == NM_AIR_ERR_IR3_COMPILE_FAILED))) {
                                std::fprintf(stderr,
                                             "[FAIL] B1-P0.1+const384 link(fixed_vert_lph_gen[cl=%u] -> %s[cl=%u] mode=%d): st=%d\n",
                                             vsh.reflection.constlen_vec4s, fname, fsh.reflection.constlen_vec4s, mode, qst_lk);
                                ++failures;
                            } else if (fi == 0 && mode == 0) {
                                // v7 predicates off unused varyings/dest_0..2/color1..2 -> total_in=22,
                                // VARYING_SLOT_PNTC at inloc=20 -> vpc_ps_repl_mode[1]==0x00000900,
                                // fb_fetch_mask==0, fs_mrt_written_mask==0x1!
                                if (qlk.vpc_ps_repl_mode[1] != 0x00000900u ||
                                    fsh.reflection.fb_fetch_mask != 0u || fsh.reflection.fs_mrt_written_mask != 0x1u) {
                                    std::fprintf(stderr,
                                                 "[FAIL] B1-P0.1+v7 link(fixed_vert_lph_gen -> fixed_frag_lph_cph): "
                                                 "st=%d repl[1]=0x%08x fb_mask=0x%x mrt_mask=0x%x\n",
                                                 qst_lk, qlk.vpc_ps_repl_mode[1],
                                                 fsh.reflection.fb_fetch_mask, fsh.reflection.fs_mrt_written_mask);
                                    ++failures;
                                } else {
                                    std::printf("[PASS] B1-P0.1+v7 QuartzCore %s(fc_generic=1): ij0=0x%x sysval_regs=%u total_in=%u "
                                                "cl=%u repl[1]=0x%08x mrt=0x%x fb=0x%x psiz_outs=%u\n",
                                                fname, fsh.reflection.fs_ij_regid[0], fsh.reflection.fs_sysval_regs_count,
                                                fsh.reflection.total_in, fsh.reflection.constlen_vec4s, qlk.vpc_ps_repl_mode[1],
                                                fsh.reflection.fs_mrt_written_mask, fsh.reflection.fb_fetch_mask, psiz_outs);
                                }
                            } else {
                                std::printf("[PASS] B1-P0.1+const384 fixed_vert_lph_gen[cl=%u] -> %s[cl=%u] mode=%d st=%d\n",
                                            vsh.reflection.constlen_vec4s, fname, fsh.reflection.constlen_vec4s, mode, qst_lk);
                            }
                        }
                        nm_air_shader_free(&fsh);
                    }
                }
                nm_air_shader_free(&vsh);
            }

            // v8 (#403 + BUG #1) Real QuartzCore regression suite:
            //   1. half4 VS IO (fixed_vert_lph_spc, std_vert0_lph, std_vert2_lph, path_blit_vert_lph):
            //      zero half==1 inputs/outputs and zero gl_Position/color register collision.
            //   2. flat half4 FS input (path_blit_frag_lph): half==0 flat.b + cov.f32f16.
            //   3. level(lod) -> saml (glass_background_minimal_lph, downsample_8_frag_lpf) &
            //      bias(b) -> samb (fixed_frag_lph_cph with fc_has_lod_bias=1, fc_has_image_0A=1).
            {
                const char *v8_qc_vs[4] = {"fixed_vert_lph_spc", "std_vert0_lph", "std_vert2_lph", "path_blit_vert_lph"};
                for (int vi = 0; vi < 4; ++vi) {
                    NmAirFuncConstInfo *vfcs = nullptr;
                    uint32_t vfc_cnt = 0;
                    nm_air_metallib_list_function_constants(mblob.data(), mblob.size(), v8_qc_vs[vi], &vfcs, &vfc_cnt);
                    std::vector<NmAirFuncConstValue> vfc_vals(vfc_cnt);
                    for (uint32_t k = 0; k < vfc_cnt; ++k) {
                        vfc_vals[k].index = vfcs[k].index;
                        vfc_vals[k].type = vfcs[k].type;
                        vfc_vals[k].size = 0;
                        vfc_vals[k].data[0] = (vfcs[k].index == 0u) ? 1u : 0u;
                    }
                    nm_air_metallib_free_function_constants(vfcs);
                    NmAirCompileRequest vr{};
                    vr.metallib_bytes = mblob.data(); vr.metallib_size = mblob.size();
                    vr.function_name = v8_qc_vs[vi];
                    vr.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                    vr.func_constants = vfc_vals.data(); vr.func_constant_count = vfc_cnt;
                    NmAirCompiledShader vs{};
                    const NmAirStatus vst2 = nm_air_compile(compiler, &vr, &vs);
                    bool bad = (vst2 != NM_AIR_OK || vs.ir3_byte_count == 0);
                    uint32_t pos_r = vs.reflection.vs_pos_regid;
                    if (!bad) {
                        for (uint32_t ii = 0; ii < vs.reflection.input_count; ++ii) {
                            if (!vs.reflection.inputs[ii].sysval && vs.reflection.inputs[ii].half) bad = true;
                        }
                        for (uint32_t oi = 0; oi < vs.reflection.output_count; ++oi) {
                            if (vs.reflection.outputs[oi].half) bad = true;
                            if (std::strstr(vs.reflection.outputs[oi].name, "color") != nullptr &&
                                vs.reflection.outputs[oi].regid == pos_r) bad = true;
                        }
                    }
                    if (bad) {
                        std::fprintf(stderr, "[FAIL] v8 QuartzCore VS %s failed half-IO/collision check (st=%d err=%s)\n",
                                     v8_qc_vs[vi], vst2, vs.error_detail_utf8 ? vs.error_detail_utf8 : "");
                        ++failures;
                    } else {
                        std::printf("[PASS] v8 QuartzCore VS %-20s ir3=%uB pos_reg=%u (0 half-IO, 0 color/pos collision)\n",
                                    v8_qc_vs[vi], static_cast<unsigned>(vs.ir3_byte_count), pos_r);
                    }
                    nm_air_shader_free(&vs);
                }

                // path_blit_frag_lph: flat half4 color -> flat.b + cov.f32f16
                {
                    NmAirCompileRequest fr{};
                    fr.metallib_bytes = mblob.data(); fr.metallib_size = mblob.size();
                    fr.function_name = "path_blit_frag_lph";
                    fr.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1 | NM_AIR_FLAG_CAPTURE_DISASM;
                    NmAirCompiledShader fs{};
                    const NmAirStatus fst2 = nm_air_compile(compiler, &fr, &fs);
                    const std::string d = fs.disasm_utf8 ? fs.disasm_utf8 : "";
                    if (fst2 != NM_AIR_OK || d.find("flat.b") == std::string::npos || d.find("cov.f32f16") == std::string::npos) {
                        std::fprintf(stderr, "[FAIL] v8 QuartzCore path_blit_frag_lph flat half4 check failed (st=%d)\n", fst2);
                        ++failures;
                    } else {
                        std::printf("[PASS] v8 QuartzCore FS path_blit_frag_lph  ir3=%uB (flat.b + cov.f32f16 verified)\n",
                                    static_cast<unsigned>(fs.ir3_byte_count));
                    }
                    nm_air_shader_free(&fs);
                }

                // glass_background_minimal_lph & downsample_8_frag_lpf: level(lod) -> saml
                for (const char *lfn : {"glass_background_minimal_lph", "downsample_8_frag_lpf"}) {
                    NmAirFuncConstInfo *lfcs = nullptr;
                    uint32_t lfc_cnt = 0;
                    nm_air_metallib_list_function_constants(mblob.data(), mblob.size(), lfn, &lfcs, &lfc_cnt);
                    std::vector<NmAirFuncConstValue> lfc_vals(lfc_cnt);
                    for (uint32_t k = 0; k < lfc_cnt; ++k) {
                        lfc_vals[k].index = lfcs[k].index;
                        lfc_vals[k].type = lfcs[k].type;
                        lfc_vals[k].size = 0;
                    }
                    nm_air_metallib_free_function_constants(lfcs);
                    NmAirCompileRequest lr{};
                    lr.metallib_bytes = mblob.data(); lr.metallib_size = mblob.size();
                    lr.function_name = lfn;
                    lr.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1 | NM_AIR_FLAG_CAPTURE_DISASM;
                    lr.func_constants = lfc_vals.data(); lr.func_constant_count = lfc_cnt;
                    NmAirCompiledShader ls{};
                    const NmAirStatus lst2 = nm_air_compile(compiler, &lr, &ls);
                    const std::string d = ls.disasm_utf8 ? ls.disasm_utf8 : "";
                    if (lst2 != NM_AIR_OK || d.find("saml") == std::string::npos) {
                        std::fprintf(stderr, "[FAIL] v8 QuartzCore %s expected explicit LOD saml (st=%d)\n", lfn, lst2);
                        ++failures;
                    } else {
                        std::printf("[PASS] v8 QuartzCore FS %-28s ir3=%uB (explicit level()->saml verified)\n",
                                    lfn, static_cast<unsigned>(ls.ir3_byte_count));
                    }
                    nm_air_shader_free(&ls);
                }

                // v9 (#555): QuartzCore buffer_image_blit_frag_{lph,lpf} read uchar* A8 masks via SSBO;
                // must emit ldib.b.untyped.1d.u16 (never ldib.b.typed.1d.u16 against FMT6_16_UINT).
                for (const char *bfn : {"buffer_image_blit_frag_lph", "buffer_image_blit_frag_lpf"}) {
                    NmAirCompileRequest br{};
                    br.metallib_bytes = mblob.data(); br.metallib_size = mblob.size();
                    br.function_name = bfn;
                    br.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1 | NM_AIR_FLAG_CAPTURE_DISASM;
                    NmAirCompiledShader bs{};
                    const NmAirStatus bst = nm_air_compile(compiler, &br, &bs);
                    const std::string d = bs.disasm_utf8 ? bs.disasm_utf8 : "";
                    if (bst != NM_AIR_OK ||
                        d.find("ldib.b.untyped.1d.u16") == std::string::npos ||
                        d.find("ldib.b.typed.1d") != std::string::npos ||
                        d.find("stib.b.typed.1d") != std::string::npos) {
                        std::fprintf(stderr, "[FAIL] v9 QuartzCore %s emitted typed.1d or failed (st=%d)\n", bfn, bst);
                        ++failures;
                    } else {
                        std::printf("[PASS] v9 QuartzCore FS %-28s ir3=%uB (ldib.b.untyped.1d.u16, 0 typed.1d)\n",
                                    bfn, static_cast<unsigned>(bs.ir3_byte_count));
                    }
                    nm_air_shader_free(&bs);
                }
            }
        }

        // v7 RenderBox regression suite (dynamic [[color(expr)]]/[[texture(expr)]], FC predicates,
        // per-linked-function FCs on glassBackground_v1/displacementMap_v1, and MTLFunctionStitchingGraph!)
        if (fname == "accumulator_color_fragment") {
            auto run_rb_fc = [&](const char *fn, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
                                 NmAirCompiledShader &out_s) -> NmAirStatus {
                NmAirFuncConstValue fc{};
                fc.index = 0;
                fc.type = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 4);
                fc.size = 16;
                const uint32_t vals[4] = {s0, s1, s2, s3};
                std::memcpy(fc.data, vals, 16);
                NmAirCompileRequest r{};
                r.metallib_bytes = mblob.data(); r.metallib_size = mblob.size();
                r.function_name = fn;
                r.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
                r.func_constants = &fc; r.func_constant_count = 1;
                return nm_air_compile(compiler, &r, &out_s);
            };

            // 1. Dynamic [[color(expr)]] MRT 2 + [[texture(expr)]] dest_tex=6 (slot 38) + FB-fetch color(2) (slot 194)
            {
                NmAirCompiledShader s_mrt2{}, s_dtex{}, s_fb2{}, s_d0{}, s_d1{};
                const NmAirStatus st1 = run_rb_fc("accumulator_color_fragment", 0, 0x8000u, 0, 0, s_mrt2);
                const NmAirStatus st2 = run_rb_fc("accumulator_color_fragment", 0, 0x8000u, 0, 0x20u, s_dtex);
                const NmAirStatus st3 = run_rb_fc("accumulator_color_fragment", 0, 0x8000u, 0x8000u, 0x20u, s_fb2);
                const NmAirStatus st4 = run_rb_fc("accumulator_color_fragment_depth", 0, 0, 0, 0, s_d0);
                const NmAirStatus st5 = run_rb_fc("accumulator_color_fragment_depth", 0, 0, 0, 0x80u, s_d1);

                bool found_dest_tex6 = false;
                for (uint32_t bi = 0; bi < s_dtex.reflection.binding_count; ++bi) {
                    const auto &b = s_dtex.reflection.bindings[bi];
                    if (b.kind == NM_AIR_BIND_TEXTURE && b.metal_index == 6u && b.desc_slot == 38u) found_dest_tex6 = true;
                }
                bool found_fb2 = false;
                for (uint32_t bi = 0; bi < s_fb2.reflection.binding_count; ++bi) {
                    const auto &b = s_fb2.reflection.bindings[bi];
                    if (b.kind == NM_AIR_BIND_FRAMEBUFFER_FETCH && b.metal_index == 2u && b.desc_slot == 194u) found_fb2 = true;
                }
                if (st1 != NM_AIR_OK || s_mrt2.reflection.fs_mrt_written_mask != 0x6u || s_mrt2.reflection.fb_fetch_mask != 0u ||
                    st2 != NM_AIR_OK || !found_dest_tex6 || s_dtex.reflection.fb_fetch_mask != 0u ||
                    st3 != NM_AIR_OK || !found_fb2 || s_fb2.reflection.fb_fetch_mask != 0x4u ||
                    st4 != NM_AIR_OK || (s_d0.reflection.flags & NM_AIR_REFL_WRITES_DEPTH) != 0u ||
                    st5 != NM_AIR_OK || (s_d1.reflection.flags & NM_AIR_REFL_WRITES_DEPTH) == 0u) {
                    std::fprintf(stderr,
                                 "[FAIL] v7 RenderBox dynamic attrs/preds: st=(%d,%d,%d,%d,%d) mrt2=0x%x dtex6=%d fb2=%d(0x%x) d0=0x%x d1=0x%x\n",
                                 st1, st2, st3, st4, st5, s_mrt2.reflection.fs_mrt_written_mask,
                                 found_dest_tex6 ? 1 : 0, found_fb2 ? 1 : 0, s_fb2.reflection.fb_fetch_mask,
                                 s_d0.reflection.flags, s_d1.reflection.flags);
                    ++failures;
                } else {
                    std::printf("[PASS] v7 RenderBox dynamic attrs+preds: MRT2(0x%x) dest_tex@6(slot=38) fb2@2(slot=194) depth_off=%d depth_on=%d\n",
                                s_mrt2.reflection.fs_mrt_written_mask,
                                (s_d0.reflection.flags & NM_AIR_REFL_WRITES_DEPTH) ? 1 : 0,
                                (s_d1.reflection.flags & NM_AIR_REFL_WRITES_DEPTH) ? 1 : 0);
                }
                nm_air_shader_free(&s_mrt2);
                nm_air_shader_free(&s_dtex);
                nm_air_shader_free(&s_fb2);
                nm_air_shader_free(&s_d0);
                nm_air_shader_free(&s_d1);
            }

            // 2. Per-linked-function FCs on uber_fragment + VFT(glassBackground_v1, displacementMap_v1)
            {
                NmAirFuncConstValue ufc{};
                ufc.index = 0; ufc.type = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 4); ufc.size = 16;
                const uint32_t uvals[4] = {0, 0, 0x10000u, 0}; // has_function_table=1
                std::memcpy(ufc.data, uvals, 16);

                NmAirFuncConstValue vfc0{}, vfc1{};
                vfc0.index = 1; vfc0.type = NM_AIR_FC_UINT32; vfc0.size = 4;
                vfc1.index = 1; vfc1.type = NM_AIR_FC_UINT32; vfc1.size = 4;
                const uint32_t z0 = 0u, z1 = 1u;
                std::memcpy(vfc0.data, &z0, 4);
                std::memcpy(vfc1.data, &z1, 4);

                // 2a. Missing required RB::shaderVariant on linked visible fn MUST fail under Contract 7!
                NmAirLinkedFunction bad_ent[1]{};
                bad_ent[0].symbol_name = "glassBackground_v1";
                bad_ent[0].metallib_bytes = mblob.data(); bad_ent[0].metallib_size = mblob.size();
                NmAirVisibleFunctionTable bad_vft{8u, bad_ent, 1u};
                NmAirCompileRequest breq{};
                breq.metallib_bytes = mblob.data(); breq.metallib_size = mblob.size();
                breq.function_name = "uber_fragment";
                breq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
                breq.func_constants = &ufc; breq.func_constant_count = 1u;
                breq.visible_function_tables = &bad_vft; breq.visible_function_table_count = 1u;
                NmAirCompiledShader bsh{};
                const NmAirStatus bst = nm_air_compile(compiler, &breq, &bsh);
                if (bst != NM_AIR_ERR_MISSING_REQUIRED_FC) {
                    std::fprintf(stderr, "[FAIL] v7 missing linked required FC not rejected (st=%d)\n", bst);
                    ++failures;
                }
                nm_air_shader_free(&bsh);

                // 2b. Supplying per-linked-function FCs compiles uber_fragment + both visible functions!
                NmAirLinkedFunction ok_ent[2]{};
                ok_ent[0].symbol_name = "glassBackground_v1";
                ok_ent[0].metallib_bytes = mblob.data(); ok_ent[0].metallib_size = mblob.size();
                ok_ent[0].func_constants = &vfc0; ok_ent[0].func_constant_count = 1u;
                ok_ent[1].symbol_name = "displacementMap_v1";
                ok_ent[1].metallib_bytes = mblob.data(); ok_ent[1].metallib_size = mblob.size();
                ok_ent[1].func_constants = &vfc1; ok_ent[1].func_constant_count = 1u;
                NmAirVisibleFunctionTable ok_vft{8u, ok_ent, 2u};
                breq.visible_function_tables = &ok_vft;
                NmAirCompiledShader osh{};
                const NmAirStatus ost = nm_air_compile(compiler, &breq, &osh);
                if (ost != NM_AIR_OK || osh.ir3_byte_count == 0) {
                    std::fprintf(stderr, "[FAIL] v7 uber_fragment + per-linked-FC VFT: st=%d err=%s\n",
                                 ost, osh.error_detail_utf8 ? osh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] v7 per-linked-function FCs: uber_fragment + VFT[glassBackground_v1(0), displacementMap_v1(1)] ir3=%zuB\n",
                                osh.ir3_byte_count);
                }
                nm_air_shader_free(&osh);

                // 3. In-process MTLFunctionStitchingGraph: linked VFT (C0->Llayer->Slayer + sparse nil slot), cycle check, & standalone FS!
                NmAirLinkedFunction sfns[3]{};
                sfns[0].symbol_name = "RB::stitch::C0"; sfns[0].metallib_bytes = mblob.data(); sfns[0].metallib_size = mblob.size();
                sfns[1].symbol_name = "RB::stitch::Llayer"; sfns[1].metallib_bytes = mblob.data(); sfns[1].metallib_size = mblob.size();
                sfns[2].symbol_name = "RB::stitch::Slayer"; sfns[2].metallib_bytes = mblob.data(); sfns[2].metallib_size = mblob.size();
                NmAirStitchArg a_ll[3] = {{1u, 2u}, {0u, 0u}, {1u, 4u}};
                NmAirStitchArg a_sl[2] = {{0u, 1u}, {1u, 0u}};
                NmAirStitchNode snodes[3] = {
                    {"RB::stitch::C0", nullptr, 0u},
                    {"RB::stitch::Llayer", a_ll, 3u},
                    {"RB::stitch::Slayer", a_sl, 2u},
                };
                NmAirStitchGraph sg{"rb_stitched_layer", snodes, 3u, 2u, sfns, 3u};
                NmAirLinkedFunction svft_ent[2]{};
                svft_ent[0].symbol_name = "rb_stitched_layer";
                // svft_ent[1] intentionally all-zero sparse nil slot!
                NmAirVisibleFunctionTable svft{8u, svft_ent, 2u};
                NmAirCompileRequest sreq{};
                sreq.metallib_bytes = mblob.data(); sreq.metallib_size = mblob.size();
                sreq.function_name = "uber_fragment";
                sreq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
                sreq.func_constants = &ufc; sreq.func_constant_count = 1u;
                sreq.visible_function_tables = &svft; sreq.visible_function_table_count = 1u;
                sreq.stitched_functions = &sg; sreq.stitched_function_count = 1u;
                NmAirCompiledShader ssh{};
                const NmAirStatus sst = nm_air_compile(compiler, &sreq, &ssh);
                if (sst != NM_AIR_OK || ssh.ir3_byte_count == 0) {
                    std::fprintf(stderr, "[FAIL] v7 stitched VFT (C0->Llayer->Slayer): st=%d err=%s\n",
                                 sst, ssh.error_detail_utf8 ? ssh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] v7 MTLFunctionStitchingGraph VFT: uber_fragment + stitched(C0->Llayer->Slayer) + nil slot ir3=%zuB\n",
                                ssh.ir3_byte_count);
                }
                nm_air_shader_free(&ssh);

                // 3b. Cycle detection in stitch graph
                NmAirStitchArg cyc_a[1] = {{0u, 0u}};
                NmAirStitchNode cyc_n[1] = {{"RB::stitch::C0", cyc_a, 1u}};
                NmAirStitchGraph cyc_g{"rb_cycle", cyc_n, 1u, 0u, sfns, 1u};
                NmAirCompileRequest cyc_req{};
                cyc_req.function_name = "rb_cycle";
                cyc_req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                cyc_req.stitched_functions = &cyc_g; cyc_req.stitched_function_count = 1u;
                NmAirCompiledShader cyc_sh{};
                const NmAirStatus cyc_st = nm_air_compile(compiler, &cyc_req, &cyc_sh);
                if (cyc_st != NM_AIR_ERR_INVALID_ARGUMENT) {
                    std::fprintf(stderr, "[FAIL] v7 stitch graph cycle not rejected (st=%d)\n", cyc_st);
                    ++failures;
                }
                nm_air_shader_free(&cyc_sh);

                // 3c. Standalone stitched entry FS (metallib_bytes=NULL, bitcode_bytes=NULL)
                NmAirLinkedFunction efns[2]{};
                efns[0].symbol_name = "RB::stitch::C0"; efns[0].metallib_bytes = mblob.data(); efns[0].metallib_size = mblob.size();
                efns[1].symbol_name = "RB::stitch::Lhalf4"; efns[1].metallib_bytes = mblob.data(); efns[1].metallib_size = mblob.size();
                NmAirStitchArg elh_a[2] = {{1u, 0u}, {0u, 0u}};
                NmAirStitchNode enodes[2] = {
                    {"RB::stitch::C0", nullptr, 0u},
                    {"RB::stitch::Lhalf4", elh_a, 2u},
                };
                NmAirStitchGraph eg{"rb_standalone_lhalf4_fs", enodes, 2u, 1u, efns, 2u};
                NmAirCompileRequest ereq{};
                ereq.function_name = "rb_standalone_lhalf4_fs";
                ereq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
                ereq.stitched_functions = &eg; ereq.stitched_function_count = 1u;
                NmAirCompiledShader esh{};
                const NmAirStatus est = nm_air_compile(compiler, &ereq, &esh);
                if (est != NM_AIR_OK || esh.reflection.stage != NM_AIR_STAGE_FRAGMENT ||
                    esh.reflection.binding_count != 1u || esh.reflection.fs_mrt_written_mask != 0x1u) {
                    std::fprintf(stderr, "[FAIL] v7 standalone stitched FS: st=%d stage=%u binds=%u mrt=0x%x err=%s\n",
                                 est, esh.reflection.stage, esh.reflection.binding_count,
                                 esh.reflection.fs_mrt_written_mask, esh.error_detail_utf8 ? esh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] v7 standalone stitched entry FS (C0->Lhalf4): ir3=%zuB binds=%u mrt=0x%x\n",
                                esh.ir3_byte_count, esh.reflection.binding_count, esh.reflection.fs_mrt_written_mask);
                }
                nm_air_shader_free(&esh);
            }

            // v9 (#555): RenderBox mask_* + uber_fragment read uchar* coverage masks from buffer(2);
            // verify ALL 10 compile cleanly with ldib.b.untyped.1d.u16 and ZERO ldib/stib.b.typed.1d!
            {
                const char *v9_rb_fns[10] = {
                    "mask_accumulate_fragment",
                    "mask_coverage_fragment", "mask_coverage_fragment_depth",
                    "mask_color_fragment", "mask_color_fragment_depth",
                    "mask_gradient_fragment", "mask_gradient_fragment_depth",
                    "mask_image_fragment", "mask_image_fragment_depth",
                    "uber_fragment",
                };
                int v9_rb_ok = 0;
                for (int ri = 0; ri < 10; ++ri) {
                    NmAirFuncConstInfo *rfcs = nullptr;
                    uint32_t rfc_cnt = 0;
                    nm_air_metallib_list_function_constants(mblob.data(), mblob.size(), v9_rb_fns[ri], &rfcs, &rfc_cnt);
                    std::vector<NmAirFuncConstValue> rfc_vals(rfc_cnt);
                    for (uint32_t k = 0; k < rfc_cnt; ++k) {
                        rfc_vals[k].index = rfcs[k].index;
                        rfc_vals[k].type = rfcs[k].type;
                        rfc_vals[k].size = NM_AIR_FC_TYPE_COMPONENTS(rfcs[k].type) * 4u;
                    }
                    nm_air_metallib_free_function_constants(rfcs);
                    NmAirCompileRequest mr{};
                    mr.metallib_bytes = mblob.data(); mr.metallib_size = mblob.size();
                    mr.function_name = v9_rb_fns[ri];
                    mr.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1 | NM_AIR_FLAG_CAPTURE_DISASM;
                    mr.func_constants = rfc_vals.empty() ? nullptr : rfc_vals.data();
                    mr.func_constant_count = rfc_cnt;
                    NmAirCompiledShader ms{};
                    const NmAirStatus mst = nm_air_compile(compiler, &mr, &ms);
                    const std::string d = ms.disasm_utf8 ? ms.disasm_utf8 : "";
                    if (mst != NM_AIR_OK ||
                        d.find("ldib.b.untyped.1d.u16") == std::string::npos ||
                        d.find("ldib.b.typed.1d") != std::string::npos ||
                        d.find("stib.b.typed.1d") != std::string::npos) {
                        std::fprintf(stderr, "[FAIL] v9 RenderBox %s emitted typed.1d or failed (st=%d err=%s)\n",
                                     v9_rb_fns[ri], mst, ms.error_detail_utf8 ? ms.error_detail_utf8 : "");
                        ++failures;
                    } else {
                        ++v9_rb_ok;
                    }
                    nm_air_shader_free(&ms);
                }
                if (v9_rb_ok == 10) {
                    std::printf("[PASS] v9 RenderBox mask_* + uber_fragment (10/10): ldib.b.untyped.1d.u16, 0 typed.1d\n");
                }
            }
        }
    }

    // #295 boundary.metallib nm_air_metallib_list_function_constants edge checks (2 FCs, 0 FCs, missing fn)
    {
        NmAirFuncConstInfo *bfcs = nullptr;
        uint32_t bcnt = 0;
        const NmAirStatus st_solid = nm_air_metallib_list_function_constants(
            boundary_bytes.data(), boundary_bytes.size(), "solid_fs", &bfcs, &bcnt);
        nm_air_metallib_free_function_constants(bfcs);

        NmAirFuncConstInfo *vfcs = nullptr;
        uint32_t vcnt = 99u;
        const NmAirStatus st_tri = nm_air_metallib_list_function_constants(
            boundary_bytes.data(), boundary_bytes.size(), "tri_vs", &vfcs, &vcnt);
        nm_air_metallib_free_function_constants(vfcs);

        NmAirFuncConstInfo *mfcs = nullptr;
        uint32_t mcnt = 99u;
        const NmAirStatus st_miss = nm_air_metallib_list_function_constants(
            boundary_bytes.data(), boundary_bytes.size(), "does_not_exist_fn", &mfcs, &mcnt);
        nm_air_metallib_free_function_constants(mfcs);

        if (st_solid != NM_AIR_OK || bcnt != 2u ||
            st_tri != NM_AIR_OK || vcnt != 0u || vfcs != nullptr ||
            st_miss != NM_AIR_ERR_FUNCTION_NOT_FOUND || mcnt != 0u) {
            std::fprintf(stderr, "[FAIL] #295 boundary list_function_constants edge check failed "
                         "(solid=%d/%u tri=%d/%u miss=%d/%u)\n",
                         st_solid, bcnt, st_tri, vcnt, st_miss, mcnt);
            ++failures;
        } else {
            std::printf("[PASS] #295 nm_air_metallib_list_function_constants(boundary: solid_fs=2, tri_vs=0, missing=ERR_FUNCTION_NOT_FOUND)\n");
        }
    }

    if (have_saved_vs && have_saved_fs) {
        NmAirVsFsLinkage link{};
        if (nm_air_link_vs_fs(&saved_vs.reflection, &saved_fs.reflection, &link) != NM_AIR_OK ||
            link.pos_loc == 0xFFu || link.stride_in_vpc < 4u || link.vs_out_count == 0 ||
            link.varmask[0] != saved_fs.reflection.fs_varmask[0] ||
            link.pos_loc < saved_fs.reflection.total_in) {
            std::fprintf(stderr, "[FAIL] nm_air_link_vs_fs(tri_vs, sample_fs) failed "
                         "(pos_loc=%u total_in=%u varmask=0x%x fs_varmask=0x%x)!\n",
                         link.pos_loc, saved_fs.reflection.total_in,
                         link.varmask[0], saved_fs.reflection.fs_varmask[0]);
            ++failures;
        } else {
            std::printf("[PASS] nm_air_link_vs_fs(tri_vs -> sample_fs): stride_in_vpc=%u num_nonpos_var=%u "
                        "pos_loc=%u vs_out_count=%u out_reg[0]=0x%08x vpc_dst[0]=0x%08x varmask[0]=0x%x (~0x%08x)\n",
                        link.stride_in_vpc, link.num_nonpos_var, link.pos_loc,
                        link.vs_out_count, link.vs_out_reg[0], link.vs_vpc_dst[0],
                        link.varmask[0], ~link.varmask[0]);
        }
        // #201.2 regression check: FS with varying gap / PRIMID (total_in=8) must place POS >= 8!
        NmAirReflection gap_fs = saved_fs.reflection;
        gap_fs.total_in = 8u;
        NmAirVsFsLinkage gap_link{};
        if (nm_air_link_vs_fs(&saved_vs.reflection, &gap_fs, &gap_link) != NM_AIR_OK ||
            gap_link.pos_loc < 8u || gap_link.varmask[0] != saved_fs.reflection.fs_varmask[0]) {
            std::fprintf(stderr, "[FAIL] nm_air_link_vs_fs gap check failed (pos_loc=%u varmask=0x%x)!\n",
                         gap_link.pos_loc, gap_link.varmask[0]);
            ++failures;
        } else {
            std::printf("[PASS] nm_air_link_vs_fs(gap total_in=8): pos_loc=%u varmask[0]=0x%x (no POS collision)\n",
                        gap_link.pos_loc, gap_link.varmask[0]);
        }
    }
    if (have_saved_vs) nm_air_shader_free(&saved_vs);
    if (have_saved_fs) nm_air_shader_free(&saved_fs);

#ifdef NM_AIR_HAS_MESA
    // #268 P1-3 + a6xx.xml:3036-3048 regression: sparse compmask packing in nm_air_link_vs_fs
    // (vpc_interp_mode INTERP_FLAT=1/INTERP_ZERO=2/INTERP_ONE=3 & vpc_ps_repl_mode PS_REPL_S=1/PS_REPL_T=2).
    {
        auto mode2_at = [](const uint32_t arr[8], uint32_t cloc) -> uint32_t {
            return (arr[cloc / 16u] >> ((cloc % 16u) * 2u)) & 0x3u;
        };

        NmAirIoSlot vs_outs[5]{};
        vs_outs[0].slot = VARYING_SLOT_VAR0;     vs_outs[0].regid = 4u;  vs_outs[0].compmask = 0xFu;
        vs_outs[1].slot = VARYING_SLOT_VAR0 + 1; vs_outs[1].regid = 8u;  vs_outs[1].compmask = 0x1u;
        vs_outs[2].slot = VARYING_SLOT_VAR0 + 2; vs_outs[2].regid = 12u; vs_outs[2].compmask = 0x1u;
        vs_outs[3].slot = VARYING_SLOT_VAR0 + 3; vs_outs[3].regid = 16u; vs_outs[3].compmask = 0x1u;
        vs_outs[4].slot = VARYING_SLOT_LAYER;    vs_outs[4].regid = 20u; vs_outs[4].compmask = 0x1u;

        NmAirReflection syn_vs{};
        syn_vs.stage = NM_AIR_STAGE_VERTEX;
        syn_vs.vs_pos_regid = 0u;
        syn_vs.vs_psize_regid = NM_AIR_INVALID_REGID;
        syn_vs.vs_layer_regid = 20u;
        syn_vs.vs_viewport_regid = NM_AIR_INVALID_REGID;
        syn_vs.outputs = vs_outs;
        syn_vs.output_count = 5u;

        NmAirIoSlot fs_ins[7]{};
        // 0: VARYING_SLOT_PNTC .y-only (compmask=0x2) at inloc=2 -> cloc=2 must be PS_REPL_T(2), cloc=3 untouched!
        fs_ins[0].slot = VARYING_SLOT_PNTC;      fs_ins[0].bary = 1u; fs_ins[0].compmask = 0x2u; fs_ins[0].inloc = 2u;
        // 1: smooth scalar immediately adjacent at inloc=3
        fs_ins[1].slot = VARYING_SLOT_VAR0 + 1;  fs_ins[1].bary = 1u; fs_ins[1].compmask = 0x1u; fs_ins[1].inloc = 3u;
        // 2: VARYING_SLOT_PNTC full .xyzw (compmask=0xF) at inloc=4 -> S(1),T(2) in ps_repl; ZERO(2),ONE(3) in interp
        fs_ins[2].slot = VARYING_SLOT_PNTC;      fs_ins[2].bary = 1u; fs_ins[2].compmask = 0xFu; fs_ins[2].inloc = 4u;
        // 3: VARYING_SLOT_LAYER written by VS (reg 20) at inloc=8 -> INTERP_FLAT(1)
        fs_ins[3].slot = VARYING_SLOT_LAYER;     fs_ins[3].bary = 1u; fs_ins[3].compmask = 0x1u; fs_ins[3].inloc = 8u; fs_ins[3].flat = 1u;
        // 4: VARYING_SLOT_VIEWPORT NOT written by VS at inloc=9 -> INTERP_ZERO(2)
        fs_ins[4].slot = VARYING_SLOT_VIEWPORT;  fs_ins[4].bary = 1u; fs_ins[4].compmask = 0x1u; fs_ins[4].inloc = 9u; fs_ins[4].flat = 1u;
        // 5: Sparse flat compmask=0b1010 (0xA) at inloc=15 (crosses dword boundary 15->16!) -> ONLY cloc 15,16 = INTERP_FLAT(1)
        fs_ins[5].slot = VARYING_SLOT_VAR0;      fs_ins[5].bary = 1u; fs_ins[5].compmask = 0xAu; fs_ins[5].inloc = 15u; fs_ins[5].flat = 1u;
        // 6: Smooth scalar immediately after packed 0xA at inloc=17 -> MUST remain INTERP_SMOOTH(0), never overwritten!
        fs_ins[6].slot = VARYING_SLOT_VAR0 + 2;  fs_ins[6].bary = 1u; fs_ins[6].compmask = 0x1u; fs_ins[6].inloc = 17u;

        NmAirReflection syn_fs{};
        syn_fs.stage = NM_AIR_STAGE_FRAGMENT;
        syn_fs.total_in = 19u;
        syn_fs.fs_primid_loc = 0xFFu;
        syn_fs.fs_viewid_loc = 0xFFu;
        syn_fs.inputs = fs_ins;
        syn_fs.input_count = 7u;

        NmAirVsFsLinkage sl{};
        const NmAirStatus lst = nm_air_link_vs_fs(&syn_vs, &syn_fs, &sl);
        const bool ok =
            lst == NM_AIR_OK &&
            // PNTC .y-only at inloc=2: PS_REPL_T(2) at cloc=2, cloc=3 clean
            mode2_at(sl.vpc_ps_repl_mode, 2u) == 2u &&
            mode2_at(sl.vpc_ps_repl_mode, 3u) == 0u &&
            mode2_at(sl.vpc_interp_mode, 2u) == 0u &&
            mode2_at(sl.vpc_interp_mode, 3u) == 0u &&
            // PNTC .xyzw at inloc=4..7
            mode2_at(sl.vpc_ps_repl_mode, 4u) == 1u &&
            mode2_at(sl.vpc_ps_repl_mode, 5u) == 2u &&
            mode2_at(sl.vpc_ps_repl_mode, 6u) == 0u &&
            mode2_at(sl.vpc_ps_repl_mode, 7u) == 0u &&
            mode2_at(sl.vpc_interp_mode, 4u) == 0u &&
            mode2_at(sl.vpc_interp_mode, 5u) == 0u &&
            mode2_at(sl.vpc_interp_mode, 6u) == 2u &&
            mode2_at(sl.vpc_interp_mode, 7u) == 3u &&
            // LAYER (written by VS) -> INTERP_FLAT(1); VIEWPORT (unwritten by VS) -> INTERP_ZERO(2)
            mode2_at(sl.vpc_interp_mode, 8u) == 1u &&
            mode2_at(sl.vpc_interp_mode, 9u) == 2u &&
            // Sparse flat 0b1010 at inloc=15..16 (crosses dword boundary!), adjacent cloc=17 stays SMOOTH(0)
            mode2_at(sl.vpc_interp_mode, 15u) == 1u &&
            mode2_at(sl.vpc_interp_mode, 16u) == 1u &&
            mode2_at(sl.vpc_interp_mode, 17u) == 0u &&
            mode2_at(sl.vpc_interp_mode, 18u) == 0u;
        if (!ok) {
            std::fprintf(stderr,
                         "[FAIL] P1-3 sparse compmask / VPC interp+repl linkage failed: st=%d "
                         "interp[0]=0x%08x interp[1]=0x%08x repl[0]=0x%08x\n",
                         lst, sl.vpc_interp_mode[0], sl.vpc_interp_mode[1], sl.vpc_ps_repl_mode[0]);
            ++failures;
        } else {
            std::printf("[PASS] P1-3 nm_air_link_vs_fs sparse compmask (0b1010 @15->16, PNTC .y 0x2 @2, "
                        "PNTC .xyzw @4..7, LAYER=FLAT(1), VIEWPORT=ZERO(2)): interp[0]=0x%08x interp[1]=0x%08x repl[0]=0x%08x\n",
                        sl.vpc_interp_mode[0], sl.vpc_interp_mode[1], sl.vpc_ps_repl_mode[0]);
        }

        // Also check when VS omits LAYER (must switch LAYER to INTERP_ZERO=2) and writes VIEWPORT (INTERP_FLAT=1)
        vs_outs[4].slot = VARYING_SLOT_VIEWPORT;
        syn_vs.vs_layer_regid = NM_AIR_INVALID_REGID;
        syn_vs.vs_viewport_regid = 20u;
        NmAirVsFsLinkage sl2{};
        if (nm_air_link_vs_fs(&syn_vs, &syn_fs, &sl2) != NM_AIR_OK ||
            mode2_at(sl2.vpc_interp_mode, 8u) != 2u ||
            mode2_at(sl2.vpc_interp_mode, 9u) != 1u) {
            std::fprintf(stderr, "[FAIL] P1-3 LAYER(unwritten)/VIEWPORT(written) interp check failed: "
                         "layer=%u vp=%u\n", mode2_at(sl2.vpc_interp_mode, 8u), mode2_at(sl2.vpc_interp_mode, 9u));
            ++failures;
        } else {
            std::printf("[PASS] P1-3 LAYER(unwritten)=ZERO(2) VIEWPORT(written)=FLAT(1)\n");
        }

        // #336 P0 #2 synthetic linkage regression: user(<name>) matching across mismatched positional slots!
        NmAirIoSlot u_vs_outs[2]{};
        u_vs_outs[0].slot = VARYING_SLOT_VAR0 + 0; u_vs_outs[0].regid = 4u;  u_vs_outs[0].compmask = 0xFu;
        std::snprintf(u_vs_outs[0].name, sizeof(u_vs_outs[0].name), "%s", "user(texturecoord)");
        u_vs_outs[1].slot = VARYING_SLOT_VAR0 + 1; u_vs_outs[1].regid = 8u;  u_vs_outs[1].compmask = 0xFu;
        std::snprintf(u_vs_outs[1].name, sizeof(u_vs_outs[1].name), "%s", "user(custom_norm)");
        NmAirReflection u_vs{};
        u_vs.stage = NM_AIR_STAGE_VERTEX;
        u_vs.vs_pos_regid = 0u;
        u_vs.vs_psize_regid = NM_AIR_INVALID_REGID;
        u_vs.vs_layer_regid = NM_AIR_INVALID_REGID;
        u_vs.vs_viewport_regid = NM_AIR_INVALID_REGID;
        u_vs.outputs = u_vs_outs;
        u_vs.output_count = 2u;

        NmAirIoSlot u_fs_ins[2]{};
        // Intentionally reversed positional slots (0 gets custom_norm, 1 gets texturecoord!)
        u_fs_ins[0].slot = VARYING_SLOT_VAR0 + 0; u_fs_ins[0].bary = 1u; u_fs_ins[0].compmask = 0x7u; u_fs_ins[0].inloc = 0u;
        std::snprintf(u_fs_ins[0].name, sizeof(u_fs_ins[0].name), "%s", "user(custom_norm)");
        u_fs_ins[1].slot = VARYING_SLOT_VAR0 + 1; u_fs_ins[1].bary = 1u; u_fs_ins[1].compmask = 0x3u; u_fs_ins[1].inloc = 3u;
        std::snprintf(u_fs_ins[1].name, sizeof(u_fs_ins[1].name), "%s", "user(texturecoord)");
        NmAirReflection u_fs{};
        u_fs.stage = NM_AIR_STAGE_FRAGMENT;
        u_fs.total_in = 5u;
        u_fs.fs_primid_loc = 0xFFu;
        u_fs.fs_viewid_loc = 0xFFu;
        u_fs.inputs = u_fs_ins;
        u_fs.input_count = 2u;

        NmAirVsFsLinkage ul{};
        const uint32_t reg0 = (nm_air_link_vs_fs(&u_vs, &u_fs, &ul) == NM_AIR_OK) ? (ul.vs_out_reg[0] & 0xFFu) : 0xFFu;
        const uint32_t reg1 = ((ul.vs_out_reg[0] >> 16) & 0xFFu);
        if (reg0 != 8u || reg1 != 4u) {
            std::fprintf(stderr, "[FAIL] P0 #2 user(name) linkage mismatch: expected regs 8,4 got %u,%u\n", reg0, reg1);
            ++failures;
        } else {
            std::printf("[PASS] P0 #2 nm_air_link_vs_fs user(name) tag matching across swapped slots (regs 8, 4)\n");
        }
    }

    // #336/#338 Real Apple xcrun metal regression suite (P0 #1..3, P1 #7..8)
    if (!fix338_path.empty()) {
        std::vector<uint8_t> f338;
        if (!read_file(fix338_path, f338)) {
            std::fprintf(stderr, "[FAIL] could not read --fix338 metallib %s\n", fix338_path.c_str());
            ++failures;
        } else {
            // P0 #1: Divergent loop + post-loop barrier & nested/sequential loops + barriers
            compile_and_check(f338, "div_loop_post_barrier_cs",     "fix338_div_loop_post_barrier_cs",     false, nullptr, 0);
            compile_and_check(f338, "nested_seq_loops_barrier_cs",  "fix338_nested_seq_loops_barrier_cs",  false, nullptr, 0);

            // P0 #2: Out-of-order VertexInput attribute(0), user(locnN), user(custom_norm), clip_distance[2]
            {
                NmAirCompiledShader lvs{}, lfs{};
                NmAirCompileRequest rvs{}, rfs{};
                rvs.metallib_bytes = f338.data(); rvs.metallib_size = f338.size();
                rvs.function_name = "locn_clip_vs";
                rvs.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                rfs = rvs;
                rfs.function_name = "locn_clip_fs";
                const NmAirStatus sv = nm_air_compile(compiler, &rvs, &lvs);
                const NmAirStatus sf = nm_air_compile(compiler, &rfs, &lfs);

                bool has_attr0 = false, has_attr1 = false, has_clip0 = false;
                bool has_vs_locn0 = false, has_vs_locn2 = false, has_vs_norm = false;
                if (sv == NM_AIR_OK) {
                    for (uint32_t i = 0; i < lvs.reflection.input_count; ++i) {
                        const auto &in = lvs.reflection.inputs[i];
                        if (!in.sysval && in.slot == VERT_ATTRIB_GENERIC0 + 0u) has_attr0 = true;
                        if (!in.sysval && in.slot == VERT_ATTRIB_GENERIC0 + 1u) has_attr1 = true;
                    }
                    for (uint32_t i = 0; i < lvs.reflection.output_count; ++i) {
                        const auto &o = lvs.reflection.outputs[i];
                        if (o.slot == VARYING_SLOT_CLIP_DIST0 && o.compmask == 0x3u) has_clip0 = true;
                        if (o.slot == VARYING_SLOT_VAR0 + 0u && std::strcmp(o.name, "user(locn0)") == 0) has_vs_locn0 = true;
                        if (o.slot == VARYING_SLOT_VAR0 + 2u && std::strcmp(o.name, "user(locn2)") == 0) has_vs_locn2 = true;
                        if (std::strcmp(o.name, "user(custom_norm)") == 0) has_vs_norm = true;
                    }
                }
                NmAirVsFsLinkage llk{};
                const NmAirStatus sl = (sv == NM_AIR_OK && sf == NM_AIR_OK)
                                           ? nm_air_link_vs_fs(&lvs.reflection, &lfs.reflection, &llk)
                                           : NM_AIR_ERR_INVALID_ARGUMENT;
                // Expected 3 linked varyings + 1 POS + 1 CLIP_DIST0 = 5 VS outputs (all valid regids!)
                const bool clip_ok = (lvs.reflection.vs_clip_mask == 0x3u &&
                                      lvs.reflection.vs_clip_dist0_regid != 0xFCu &&
                                      lvs.reflection.vs_clip_dist1_regid == 0xFCu &&
                                      llk.clip_mask == 0x3u &&
                                      llk.clip_dist_03_loc != 0xFFu &&
                                      llk.clip_dist_47_loc == 0xFFu);
                const bool link_ok = (sl == NM_AIR_OK && llk.vs_out_count == 5u && llk.pos_loc != 0xFFu && clip_ok);
                if (sv != NM_AIR_OK || sf != NM_AIR_OK || !has_attr0 || !has_attr1 || !has_clip0 ||
                    !has_vs_locn0 || !has_vs_locn2 || !has_vs_norm || !link_ok) {
                    std::fprintf(stderr,
                                 "[FAIL] P0 #2 locn_clip_vs/fs: sv=%d sf=%d sl=%d attr=%d%d clip0=%d clip_ok=%d "
                                 "locn0=%d locn2=%d norm=%d vs_out=%u err_vs=%s err_fs=%s\n",
                                 sv, sf, sl, has_attr0, has_attr1, has_clip0, clip_ok,
                                 has_vs_locn0, has_vs_locn2, has_vs_norm, llk.vs_out_count,
                                 lvs.error_detail_utf8 ? lvs.error_detail_utf8 : "",
                                 lfs.error_detail_utf8 ? lfs.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] P0 #2 locn_clip_vs + locn_clip_fs: attr(0,1) clip_dist0(0x3@loc=%u,reg=%u) "
                                "user(locn0,locn2,custom_norm) linked vs_out_count=%u stride=%u\n",
                                llk.clip_dist_03_loc, lvs.reflection.vs_clip_dist0_regid,
                                llk.vs_out_count, llk.stride_in_vpc);
                    write_file(out_dir + "/fix338_locn_clip_vs.ir3.bin", lvs.ir3_bytes, lvs.ir3_byte_count);
                    write_file(out_dir + "/fix338_locn_clip_fs.ir3.bin", lfs.ir3_bytes, lfs.ir3_byte_count);
                }
                nm_air_shader_free(&lvs);
                nm_air_shader_free(&lfs);
            }

            // P0 #3: Multi-base pointer PHI (buffers + textures)
            compile_and_check(f338, "phi_multibase_buf_cs", "fix338_phi_multibase_buf_cs", false, nullptr, 0);
            compile_and_check(f338, "phi_multibase_tex_fs", "fix338_phi_multibase_tex_fs", false, nullptr, 0);

            // P1 #7: Argument buffer id(32) MUST fail honestly (Contract 7, zero collision with buffer(1)!)
            {
                NmAirCompileRequest req{};
                req.metallib_bytes = f338.data(); req.metallib_size = f338.size();
                req.function_name = "argbuf_id32_overflow_cs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                NmAirCompiledShader sh{};
                const NmAirStatus st = nm_air_compile(compiler, &req, &sh);
                if (st != NM_AIR_ERR_UNSUPPORTED_INTRINSIC || !sh.error_detail_utf8 || sh.ir3_bytes != nullptr) {
                    std::fprintf(stderr, "[FAIL] P1 #7 argbuf_id32_overflow_cs expected ERR_UNSUPPORTED_INTRINSIC, got %d (%s)\n",
                                 st, sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] P1 #7 Contract 7 rejected argbuf id(32) collision: %s\n", sh.error_detail_utf8);
                }
                nm_air_shader_free(&sh);
            }

            // P1 #8: Dynamic texture+sampler select, FMA + overflow-free ldexp, FS subgroup_size, VS base_vertex/instance
            compile_and_check(f338, "dyn_tex_select_fs",   "fix338_dyn_tex_select_fs",   false, nullptr, 0);
            compile_and_check(f338, "fma_ldexp_cs",        "fix338_fma_ldexp_cs",        false, nullptr, 0);
            {
                // B2-P0.4: Verify vs_base_vtx_inst_vs exports VS driver param offset & dword count!
                NmAirCompileRequest req{};
                req.metallib_bytes = f338.data(); req.metallib_size = f338.size();
                req.function_name = "vs_base_vtx_inst_vs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                NmAirCompiledShader sh{};
                const NmAirStatus st = nm_air_compile(compiler, &req, &sh);
                const auto &r = sh.reflection;
                if (st != NM_AIR_OK || r.vs_driver_param_dwords == 0u ||
                    r.vs_driver_param_offset_vec4 >= r.constlen_vec4s) {
                    std::fprintf(stderr, "[FAIL] B2-P0.4 vs_base_vtx_inst_vs: st=%d dp_off=%u dp_dw=%u constlen=%u err=%s\n",
                                 st, r.vs_driver_param_offset_vec4, r.vs_driver_param_dwords, r.constlen_vec4s,
                                 sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] B2-P0.4 vs_base_vtx_inst_vs: dp_off_vec4=%u dp_dwords=%u constlen=%u (no-DP tri_vs=%u/%u)\n",
                                r.vs_driver_param_offset_vec4, r.vs_driver_param_dwords, r.constlen_vec4s,
                                saved_vs.reflection.vs_driver_param_offset_vec4, saved_vs.reflection.vs_driver_param_dwords);
                    if (have_saved_vs && (saved_vs.reflection.vs_driver_param_offset_vec4 != 0u ||
                                          saved_vs.reflection.vs_driver_param_dwords != 0u)) {
                        std::fprintf(stderr, "[FAIL] B2-P0.4 tri_vs unexpectedly reported VS driver params!\n");
                        ++failures;
                    }
                    write_file(out_dir + "/fix338_vs_base_vtx_inst_vs.ir3.bin", sh.ir3_bytes, sh.ir3_byte_count);
                }
                nm_air_shader_free(&sh);
            }
            {
                NmAirCompileRequest req{};
                req.metallib_bytes = f338.data(); req.metallib_size = f338.size();
                req.function_name = "fs_subgroup_size_fs";
                req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
                NmAirCompiledShader sh{};
                const NmAirStatus st = nm_air_compile(compiler, &req, &sh);
                const auto &r = sh.reflection;
                if (st != NM_AIR_OK || r.subgroup_size != 64u || (r.flags & NM_AIR_REFL_DOUBLE_THREADSIZE)) {
                    std::fprintf(stderr, "[FAIL] P1 #8 fs_subgroup_size_fs: st=%d sg=%u flags=0x%x err=%s\n",
                                 st, r.subgroup_size, r.flags, sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                    ++failures;
                } else {
                    std::printf("[PASS] P1 #8 fs_subgroup_size_fs: ir3=%uB subgroup_size=%u (IR3_SINGLE_ONLY folded)\n",
                                r.binary_bytes, r.subgroup_size);
                    write_file(out_dir + "/fix338_fs_subgroup_size_fs.ir3.bin", sh.ir3_bytes, sh.ir3_byte_count);
                }
                nm_air_shader_free(&sh);
            }
        }
    }

    // B2-P0.5 / B2-P0.6 / B2-P0.7 C ABI contract regressions:
    {
        // B2-P0.5: Unmatched user(...) tag at same numeric slot MUST NOT silently match!
        NmAirIoSlot vs_outs[2]{};
        vs_outs[0].slot = VARYING_SLOT_POS; vs_outs[0].regid = 0; vs_outs[0].compmask = 0xFu;
        vs_outs[1].slot = VARYING_SLOT_VAR0; vs_outs[1].regid = 4; vs_outs[1].compmask = 0xFu;
        std::snprintf(vs_outs[1].name, sizeof(vs_outs[1].name), "user(foo)");
        NmAirIoSlot fs_ins[1]{};
        fs_ins[0].slot = VARYING_SLOT_VAR0; fs_ins[0].inloc = 0; fs_ins[0].compmask = 0xFu; fs_ins[0].bary = 1;
        std::snprintf(fs_ins[0].name, sizeof(fs_ins[0].name), "user(bar)");
        NmAirReflection r_vs{}, r_fs{};
        r_vs.stage = NM_AIR_STAGE_VERTEX; r_vs.constlen_vec4s = 4;
        r_vs.outputs = vs_outs; r_vs.output_count = 2; r_vs.vs_pos_regid = 0;
        r_vs.vs_psize_regid = r_vs.vs_layer_regid = r_vs.vs_viewport_regid =
            r_vs.vs_clip_dist0_regid = r_vs.vs_clip_dist1_regid = NM_AIR_INVALID_REGID;
        r_fs.stage = NM_AIR_STAGE_FRAGMENT; r_fs.constlen_vec4s = 4; r_fs.total_in = 4;
        r_fs.inputs = fs_ins; r_fs.input_count = 1;
        NmAirVsFsLinkage lk{};
        if (nm_air_link_vs_fs(&r_vs, &r_fs, &lk) == NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] B2-P0.5 unmatched user(foo) vs user(bar) linked silently!\n");
            ++failures;
        } else {
            std::printf("[PASS] B2-P0.5 unmatched user(foo) vs user(bar) rejected without numeric fallback\n");
        }

        // B2-P0.6: 32 non-POS varyings + POS = 33 outputs MUST fail instead of silently dropping POS!
        std::vector<NmAirIoSlot> ov_vs(33), ov_fs(32);
        for (uint32_t k = 0; k < 32; ++k) {
            ov_vs[k].slot = VARYING_SLOT_VAR0 + k; ov_vs[k].regid = static_cast<uint8_t>(k * 4u); ov_vs[k].compmask = 0x1u;
            ov_fs[k].slot = VARYING_SLOT_VAR0 + k; ov_fs[k].inloc = static_cast<uint8_t>(k); ov_fs[k].compmask = 0x1u; ov_fs[k].bary = 1;
        }
        ov_vs[32].slot = VARYING_SLOT_POS; ov_vs[32].regid = 128; ov_vs[32].compmask = 0xFu;
        NmAirReflection ov_rvs{}, ov_rfs{};
        ov_rvs.stage = NM_AIR_STAGE_VERTEX; ov_rvs.constlen_vec4s = 4;
        ov_rvs.outputs = ov_vs.data(); ov_rvs.output_count = 33; ov_rvs.vs_pos_regid = 128;
        ov_rvs.vs_psize_regid = ov_rvs.vs_layer_regid = ov_rvs.vs_viewport_regid =
            ov_rvs.vs_clip_dist0_regid = ov_rvs.vs_clip_dist1_regid = NM_AIR_INVALID_REGID;
        ov_rfs.stage = NM_AIR_STAGE_FRAGMENT; ov_rfs.constlen_vec4s = 4; ov_rfs.total_in = 32;
        ov_rfs.inputs = ov_fs.data(); ov_rfs.input_count = 32;
        if (nm_air_link_vs_fs(&ov_rvs, &ov_rfs, &lk) == NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] B2-P0.6 33-output VS+FS overflow succeeded!\n");
            ++failures;
        } else {
            std::printf("[PASS] B2-P0.6 33-output VS+FS overflow rejected honestly\n");
        }

        // Paired VS+FS constlen > 512 vec4s check
        NmAirReflection cl_vs = r_vs, cl_fs = r_fs;
        cl_vs.constlen_vec4s = 300; cl_fs.constlen_vec4s = 220;
        cl_fs.input_count = 0; cl_fs.inputs = nullptr; cl_fs.total_in = 0;
        if (nm_air_link_vs_fs(&cl_vs, &cl_fs, &lk) == NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] VS+FS paired constlen 520 > 512 was not rejected!\n");
            ++failures;
        } else {
            std::printf("[PASS] VS+FS paired constlen > 512 vec4s rejected honestly\n");
        }

        // B2-P0.7: Wrong explicit function_name on bitcode/metallib MUST fail + non-zero count NULL guard!
        {
            NmAirCompileRequest bad_req{};
            bad_req.metallib_bytes = boundary_bytes.data(); bad_req.metallib_size = boundary_bytes.size();
            bad_req.function_name = "tri_vs";
            bad_req.func_constants = nullptr;
            bad_req.func_constant_count = 1;
            NmAirCompiledShader bad_sh{};
            if (nm_air_compile(compiler, &bad_req, &bad_sh) != NM_AIR_ERR_INVALID_ARGUMENT) {
                std::fprintf(stderr, "[FAIL] P2 null func_constants with count=1 was not rejected!\n");
                ++failures;
            }
            nm_air_shader_free(&bad_sh);

            // Extract raw bitcode from boundary_bytes[tri_vs] and request wrong explicit name!
            bad_req.func_constant_count = 0;
            bad_req.function_name = "explicitly_wrong_name_v6";
            if (nm_air_compile(compiler, &bad_req, &bad_sh) != NM_AIR_ERR_FUNCTION_NOT_FOUND) {
                std::fprintf(stderr, "[FAIL] B2-P0.7 wrong explicit function_name was not rejected!\n");
                ++failures;
            } else {
                std::printf("[PASS] B2-P0.7 strict explicit entry_name & non-zero count NULL guard verified\n");
            }
            nm_air_shader_free(&bad_sh);
        }
    }
#endif

    nm_air_compiler_destroy(compiler);
    std::printf("\nTotal failures: %d\n", failures);
    return failures == 0 ? 0 : 1;
}
