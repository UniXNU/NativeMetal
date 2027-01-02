// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir/air_cache_cabi.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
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

bool compare_shaders_exact(const NmAirCompiledShader &a, const NmAirCompiledShader &b, const char *tag) {
    if (a.ir3_byte_count != b.ir3_byte_count ||
        std::memcmp(a.ir3_bytes, b.ir3_bytes, a.ir3_byte_count) != 0) {
        std::fprintf(stderr, "[FAIL] %s: ir3_bytes mismatch (%zu vs %zu)\n",
                     tag, a.ir3_byte_count, b.ir3_byte_count);
        return false;
    }
    const auto &ra = a.reflection;
    const auto &rb = b.reflection;
    if (ra.chip_id != rb.chip_id || ra.stage != rb.stage || ra.sizedwords != rb.sizedwords ||
        ra.binary_bytes != rb.binary_bytes || ra.constlen_vec4s != rb.constlen_vec4s ||
        ra.instrlen_blocks != rb.instrlen_blocks || ra.max_full_reg != rb.max_full_reg ||
        ra.max_half_reg != rb.max_half_reg || ra.full_reg_footprint != rb.full_reg_footprint ||
        ra.half_reg_footprint != rb.half_reg_footprint || ra.branchstack != rb.branchstack ||
        ra.shared_size_bytes != rb.shared_size_bytes || ra.pvtmem_size_bytes != rb.pvtmem_size_bytes ||
        ra.subgroup_size != rb.subgroup_size || ra.max_waves != rb.max_waves || ra.flags != rb.flags ||
        std::memcmp(ra.local_size, rb.local_size, sizeof(ra.local_size)) != 0 ||
        std::memcmp(ra.binary_sha256, rb.binary_sha256, 32) != 0 ||
        ra.total_in != rb.total_in || ra.sysval_in != rb.sysval_in || ra.varying_in != rb.varying_in ||
        ra.attr_in != rb.attr_in || ra.num_uavs != rb.num_uavs || ra.num_samp != rb.num_samp ||
        ra.fb_fetch_mask != rb.fb_fetch_mask || ra.consts_ubo_idx != rb.consts_ubo_idx ||
        ra.constant_data_offset != rb.constant_data_offset || ra.constant_data_size != rb.constant_data_size ||
        ra.cs_local_id_regid != rb.cs_local_id_regid || ra.cs_wgid_constid != rb.cs_wgid_constid ||
        ra.vs_vertex_id_regid != rb.vs_vertex_id_regid || ra.vs_pos_regid != rb.vs_pos_regid ||
        ra.fs_sysval_regs_count != rb.fs_sysval_regs_count ||
        ra.fs_fragcoord_compmask != rb.fs_fragcoord_compmask ||
        std::memcmp(ra.fs_ij_regid, rb.fs_ij_regid, sizeof(ra.fs_ij_regid)) != 0 ||
        std::memcmp(ra.fs_mrt_regid, rb.fs_mrt_regid, sizeof(ra.fs_mrt_regid)) != 0 ||
        std::memcmp(ra.fs_varmask, rb.fs_varmask, sizeof(ra.fs_varmask)) != 0 ||
        ra.num_sampler_prefetch != rb.num_sampler_prefetch ||
        ra.prefetch_bary_type != rb.prefetch_bary_type ||
        ra.prefetch_end_of_quad != rb.prefetch_end_of_quad ||
        ra.imm_const_offset_vec4 != rb.imm_const_offset_vec4 ||
        ra.vs_driver_param_offset_vec4 != rb.vs_driver_param_offset_vec4 ||
        ra.vs_driver_param_dwords != rb.vs_driver_param_dwords ||
        ra.vs_clip_dist0_regid != rb.vs_clip_dist0_regid ||
        ra.vs_clip_dist1_regid != rb.vs_clip_dist1_regid ||
        ra.vs_clip_mask != rb.vs_clip_mask ||
        ra.idiv_ubo_count != rb.idiv_ubo_count ||
        std::memcmp(ra.idiv_ubo_slots, rb.idiv_ubo_slots, sizeof(ra.idiv_ubo_slots)) != 0 ||
        std::memcmp(ra.idiv_ubo_offsets, rb.idiv_ubo_offsets, sizeof(ra.idiv_ubo_offsets)) != 0) {
        std::fprintf(stderr, "[FAIL] %s: reflection scalar mismatch!\n", tag);
        return false;
    }
    for (uint32_t i = 0; i < ra.num_sampler_prefetch; ++i) {
        if (std::memcmp(&ra.sampler_prefetch[i], &rb.sampler_prefetch[i], sizeof(NmAirSamplerPrefetch)) != 0) {
            std::fprintf(stderr, "[FAIL] %s: sampler_prefetch[%u] mismatch!\n", tag, i);
            return false;
        }
    }
    if (ra.binding_count != rb.binding_count || ra.input_count != rb.input_count ||
        ra.output_count != rb.output_count || ra.func_constant_count != rb.func_constant_count ||
        ra.ubo_range_count != rb.ubo_range_count || ra.inline_sampler_count != rb.inline_sampler_count ||
        ra.imm_word_count != rb.imm_word_count) {
        std::fprintf(stderr, "[FAIL] %s: reflection array count mismatch!\n", tag);
        return false;
    }
    for (uint32_t i = 0; i < ra.binding_count; ++i) {
        if (std::memcmp(&ra.bindings[i], &rb.bindings[i], sizeof(NmAirBinding)) != 0) {
            std::fprintf(stderr, "[FAIL] %s: binding[%u] mismatch!\n", tag, i);
            return false;
        }
    }
    for (uint32_t i = 0; i < ra.input_count; ++i) {
        if (std::memcmp(&ra.inputs[i], &rb.inputs[i], sizeof(NmAirIoSlot)) != 0) {
            std::fprintf(stderr, "[FAIL] %s: input[%u] mismatch!\n", tag, i);
            return false;
        }
    }
    for (uint32_t i = 0; i < ra.output_count; ++i) {
        if (std::memcmp(&ra.outputs[i], &rb.outputs[i], sizeof(NmAirIoSlot)) != 0) {
            std::fprintf(stderr, "[FAIL] %s: output[%u] mismatch!\n", tag, i);
            return false;
        }
    }
    for (uint32_t i = 0; i < ra.ubo_range_count; ++i) {
        if (std::memcmp(&ra.ubo_ranges[i], &rb.ubo_ranges[i], sizeof(NmAirUboRange)) != 0) {
            std::fprintf(stderr, "[FAIL] %s: ubo_range[%u] mismatch!\n", tag, i);
            return false;
        }
    }
    for (uint32_t i = 0; i < ra.inline_sampler_count; ++i) {
        if (std::memcmp(&ra.inline_samplers[i], &rb.inline_samplers[i], sizeof(NmAirInlineSamplerInfo)) != 0) {
            std::fprintf(stderr, "[FAIL] %s: inline_sampler[%u] mismatch!\n", tag, i);
            return false;
        }
    }
    if (ra.imm_word_count > 0 &&
        std::memcmp(ra.imm_words, rb.imm_words, ra.imm_word_count * sizeof(uint32_t)) != 0) {
        std::fprintf(stderr, "[FAIL] %s: imm_words mismatch!\n", tag);
        return false;
    }
    return true;
}

uint32_t count_tmp_files_recursive(const std::string &dir) {
    DIR *d = ::opendir(dir.c_str());
    if (!d) return 0;
    uint32_t found = 0;
    while (struct dirent *ent = ::readdir(d)) {
        std::string n = ent->d_name;
        if (n == "." || n == "..") continue;
        std::string full = dir + "/" + n;
        struct stat st{};
        if (::stat(full.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            found += count_tmp_files_recursive(full);
        } else if (n.size() >= 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {
            ++found;
        }
    }
    ::closedir(d);
    return found;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <boundary.metallib> <tier1_suite.metallib> <cache_dir>\n", argv[0]);
        return 2;
    }
    std::vector<uint8_t> bnd, suite;
    if (!read_file(argv[1], bnd) || !read_file(argv[2], suite)) {
        std::fprintf(stderr, "FAIL: could not read metallibs\n");
        return 1;
    }
    const std::string cache_dir = argv[3];

    NmAirCompiler *comp = nullptr;
    if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &comp) != NM_AIR_OK) return 1;

    // 1. Key determinism & invariance checks
    {
        NmAirFuncConstValue fc_ab[2]{};
        fc_ab[0].index = 0; fc_ab[0].type = NM_AIR_FC_UINT32; fc_ab[0].size = 4; fc_ab[0].data[0] = 1;
        fc_ab[1].index = 1; fc_ab[1].type = NM_AIR_FC_FLOAT;  fc_ab[1].size = 4; fc_ab[1].data[0] = 2;
        NmAirFuncConstValue fc_ba[2] = {fc_ab[1], fc_ab[0]};

        NmAirCompileRequest r1{};
        r1.metallib_bytes = bnd.data(); r1.metallib_size = bnd.size();
        r1.function_name = "solid_fs";
        r1.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        r1.func_constants = fc_ab; r1.func_constant_count = 2;

        NmAirCompileRequest r2 = r1;
        r2.flags |= NM_AIR_FLAG_CAPTURE_DISASM | NM_AIR_FLAG_CAPTURE_NIR; // non-semantic flags
        r2.func_constants = fc_ba; // reversed FC order

        NmAirCompileRequest r3 = r1;
        r3.flags |= NM_AIR_FLAG_FS_DESC_SET_1; // semantic flag -> MUST change key!

        NmAirCacheKey k1{}, k2{}, k3{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r1, &k1) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r2, &k2) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r3, &k3) != NM_AIR_OK) {
            std::fprintf(stderr, "FAIL: nm_air_cache_compute_key failed\n");
            return 1;
        }
        if (std::strcmp(k1.hex, k2.hex) != 0) {
            std::fprintf(stderr, "FAIL: non-semantic flags or FC order changed cache key!\n");
            return 1;
        }
        if (std::strcmp(k1.hex, k3.hex) == 0) {
            std::fprintf(stderr, "FAIL: semantic flag NM_AIR_FLAG_FS_DESC_SET_1 did not change cache key!\n");
            return 1;
        }
        std::printf("[PASS] Cache key canonicalization & semantic isolation (%s != %s)\n", k1.hex, k3.hex);

        // #336 P1 #6 regression: fc.size == 0 must derive canonical byte width from fc.type
        // instead of hashing 0 bytes of fc.data (which collided distinct constant values!).
        NmAirFuncConstValue z_bool0{}, z_bool1{}, e_bool1{};
        z_bool0.index = 0; z_bool0.type = NM_AIR_FC_BOOL; z_bool0.size = 0; z_bool0.data[0] = 0;
        z_bool1.index = 0; z_bool1.type = NM_AIR_FC_BOOL; z_bool1.size = 0; z_bool1.data[0] = 1;
        e_bool1.index = 0; e_bool1.type = NM_AIR_FC_BOOL; e_bool1.size = 1; e_bool1.data[0] = 1;

        NmAirFuncConstValue z_u8x4_a{}, z_u8x4_b{};
        z_u8x4_a.index = 59; z_u8x4_a.type = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT8, 4); z_u8x4_a.size = 0;
        z_u8x4_a.data[0] = 1; z_u8x4_a.data[1] = 2; z_u8x4_a.data[2] = 3; z_u8x4_a.data[3] = 4;
        z_u8x4_b = z_u8x4_a;
        z_u8x4_b.data[3] = 5;

        NmAirCompileRequest rz0 = r1, rz1 = r1, re1 = r1, rv0 = r1, rv1 = r1;
        rz0.func_constants = &z_bool0; rz0.func_constant_count = 1;
        rz1.func_constants = &z_bool1; rz1.func_constant_count = 1;
        re1.func_constants = &e_bool1; re1.func_constant_count = 1;
        rv0.func_constants = &z_u8x4_a; rv0.func_constant_count = 1;
        rv1.func_constants = &z_u8x4_b; rv1.func_constant_count = 1;

        NmAirCacheKey kz0{}, kz1{}, ke1{}, kv0{}, kv1{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rz0, &kz0) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rz1, &kz1) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &re1, &ke1) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rv0, &kv0) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rv1, &kv1) != NM_AIR_OK) {
            std::fprintf(stderr, "FAIL: P1 #6 fc.size==0 cache key compute failed\n");
            return 1;
        }
        if (std::strcmp(kz0.hex, kz1.hex) == 0) {
            std::fprintf(stderr, "FAIL: P1 #6 fc.size==0 bool 0 vs 1 collided on cache key!\n");
            return 1;
        }
        if (std::strcmp(kz1.hex, ke1.hex) != 0) {
            std::fprintf(stderr, "FAIL: P1 #6 fc.size==0 bool 1 did not match explicit fc.size==1 key!\n");
            return 1;
        }
        if (std::strcmp(kv0.hex, kv1.hex) == 0) {
            std::fprintf(stderr, "FAIL: P1 #6 fc.size==0 uchar4 data[3] 4 vs 5 collided on cache key!\n");
            return 1;
        }
        // B2-P0.3: fc.size==0 with non-zero trailing byte data[1] MUST NOT collide with fc.size==1!
        NmAirFuncConstValue z_bool_trail = z_bool1;
        z_bool_trail.data[1] = 0x7Fu;
        NmAirFuncConstValue e_bool_trail = e_bool1;
        e_bool_trail.data[1] = 0x7Fu;
        NmAirCompileRequest rzt = r1, ret = r1;
        rzt.func_constants = &z_bool_trail; rzt.func_constant_count = 1;
        ret.func_constants = &e_bool_trail; ret.func_constant_count = 1;
        NmAirCacheKey kzt{}, ket{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rzt, &kzt) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &ret, &ket) != NM_AIR_OK ||
            std::strcmp(kzt.hex, kz1.hex) == 0 ||
            std::strcmp(kzt.hex, ket.hex) == 0 ||
            std::strcmp(ket.hex, ke1.hex) != 0) {
            std::fprintf(stderr, "FAIL: B2-P0.3 fc.size==0 trailing byte isolation failed!\n");
            return 1;
        }

        // B2-P0.3: IR3_SHADER_DEBUG env MUST change cache key!
        NmAirCacheKey k_dbg{};
        ::setenv("IR3_SHADER_DEBUG", "nouboopt", 1);
        const NmAirStatus st_dbg = nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r1, &k_dbg);
        ::unsetenv("IR3_SHADER_DEBUG");
        if (st_dbg != NM_AIR_OK || std::strcmp(k_dbg.hex, k1.hex) == 0) {
            std::fprintf(stderr, "FAIL: B2-P0.3 IR3_SHADER_DEBUG did not change cache key!\n");
            return 1;
        }

        // B2-P0.3: Linked function alias canonicalization (`foo.MTL_VISIBLE_FN_REF` == `foo`, last-wins)!
        NmAirLinkedFunction lf_a{}, lf_b{}, lf_dup[2]{};
        lf_a.symbol_name = "custom_fn.MTL_VISIBLE_FN_REF";
        lf_a.metallib_bytes = bnd.data(); lf_a.metallib_size = bnd.size();
        lf_a.entry_name = "tri_vs";
        lf_b = lf_a;
        lf_b.symbol_name = "custom_fn";
        lf_dup[0] = lf_a;
        lf_dup[0].entry_name = "solid_fs";
        lf_dup[1] = lf_b;
        NmAirCompileRequest rl_a = r1, rl_b = r1, rl_dup = r1;
        rl_a.linked_functions = &lf_a; rl_a.linked_function_count = 1;
        rl_b.linked_functions = &lf_b; rl_b.linked_function_count = 1;
        rl_dup.linked_functions = lf_dup; rl_dup.linked_function_count = 2;
        NmAirCacheKey kla{}, klb{}, kld{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rl_a, &kla) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rl_b, &klb) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rl_dup, &kld) != NM_AIR_OK ||
            std::strcmp(kla.hex, klb.hex) != 0 ||
            std::strcmp(kla.hex, kld.hex) != 0) {
            std::fprintf(stderr, "FAIL: B2-P0.3 linked function alias/last-wins canonicalization failed!\n");
            return 1;
        }

        // Non-zero count + NULL pointer validation
        NmAirCompileRequest r_null = r1;
        r_null.func_constants = nullptr; r_null.func_constant_count = 1;
        NmAirCacheKey knull{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r_null, &knull) != NM_AIR_ERR_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL: null func_constants with count=1 not rejected!\n");
            return 1;
        }

        // v7: Per-linked-function FCs MUST affect cache key & reject NULL fc array with count>0!
        NmAirFuncConstValue lfc0{}, lfc1{};
        lfc0.index = 1; lfc0.type = NM_AIR_FC_UINT32; lfc0.size = 4; lfc0.data[0] = 0u;
        lfc1.index = 1; lfc1.type = NM_AIR_FC_UINT32; lfc1.size = 4; lfc1.data[0] = 1u;
        NmAirLinkedFunction lf_fc0 = lf_b, lf_fc1 = lf_b, lf_fc_null = lf_b;
        lf_fc0.func_constants = &lfc0; lf_fc0.func_constant_count = 1;
        lf_fc1.func_constants = &lfc1; lf_fc1.func_constant_count = 1;
        lf_fc_null.func_constants = nullptr; lf_fc_null.func_constant_count = 1;
        NmAirCompileRequest rl_fc0 = r1, rl_fc1 = r1, rl_fcn = r1;
        rl_fc0.linked_functions = &lf_fc0; rl_fc0.linked_function_count = 1;
        rl_fc1.linked_functions = &lf_fc1; rl_fc1.linked_function_count = 1;
        rl_fcn.linked_functions = &lf_fc_null; rl_fcn.linked_function_count = 1;
        NmAirCacheKey klf0{}, klf1{}, klfn{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rl_fc0, &klf0) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rl_fc1, &klf1) != NM_AIR_OK ||
            std::strcmp(klf0.hex, klf1.hex) == 0 ||
            std::strcmp(klf0.hex, klb.hex) == 0 ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rl_fcn, &klfn) != NM_AIR_ERR_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL: v7 per-linked-function FC cache key isolation/validation failed!\n");
            return 1;
        }

        // v7: NmAirStitchGraph cache key hashing (linked + standalone + invalid graph guards)
        NmAirStitchArg sa0[1] = {{1u, 0u}};
        NmAirStitchArg sa1[1] = {{1u, 1u}};
        NmAirStitchNode sn0[1] = {{"tri_vs", sa0, 1u}};
        NmAirStitchNode sn1[1] = {{"tri_vs", sa1, 1u}};
        NmAirStitchGraph sg0{"stitched_a", sn0, 1u, 0u, &lf_fc0, 1u};
        NmAirStitchGraph sg1{"stitched_a", sn1, 1u, 0u, &lf_fc0, 1u};
        NmAirStitchGraph sg_fc{"stitched_a", sn0, 1u, 0u, &lf_fc1, 1u};
        NmAirStitchGraph sg_bad{"stitched_a", sn0, 1u, 1u, &lf_fc0, 1u}; // output_node_index OOB
        NmAirCompileRequest rsg0 = r1, rsg1 = r1, rsgf = r1, rsgb = r1, rsg_standalone{};
        rsg0.stitched_functions = &sg0; rsg0.stitched_function_count = 1;
        rsg1.stitched_functions = &sg1; rsg1.stitched_function_count = 1;
        rsgf.stitched_functions = &sg_fc; rsgf.stitched_function_count = 1;
        rsgb.stitched_functions = &sg_bad; rsgb.stitched_function_count = 1;
        rsg_standalone.function_name = "stitched_a";
        rsg_standalone.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        rsg_standalone.stitched_functions = &sg0; rsg_standalone.stitched_function_count = 1;
        NmAirCacheKey ksg0{}, ksg1{}, ksgf{}, ksgb{}, ksgs{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rsg0, &ksg0) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rsg1, &ksg1) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rsgf, &ksgf) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rsg_standalone, &ksgs) != NM_AIR_OK ||
            nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &rsgb, &ksgb) != NM_AIR_ERR_INVALID_ARGUMENT ||
            std::strcmp(ksg0.hex, ksg1.hex) == 0 ||
            std::strcmp(ksg0.hex, ksgf.hex) == 0 ||
            std::strcmp(ksg0.hex, ksgs.hex) == 0 ||
            std::strcmp(ksg0.hex, k1.hex) == 0) {
            std::fprintf(stderr, "FAIL: v7 stitched_functions cache key isolation/validation failed!\n");
            return 1;
        }
        std::printf("[PASS] P1 #6 + B2-P0.3 + v7 cache key (fc.size==0, IR3_SHADER_DEBUG, per-linked-FC, stitched graphs, null guards)\n");
    }

    // 2. Round-trip cached compile across VS (constubo), FS (prefetch), CS (FP16 mad.f16 + imm_words)
    struct Case { const std::vector<uint8_t> *blob; const char *fn; };
    const Case cases[] = {
        {&bnd,   "tri_vs"},
        {&bnd,   "ycbcr_fs"},
        {&suite, "fp16_fma_bench_cs"},
        {&suite, "shared_atomic_loop_cs"},
    };
    for (const auto &cs : cases) {
        NmAirCompileRequest req{};
        req.metallib_bytes = cs.blob->data();
        req.metallib_size = cs.blob->size();
        req.function_name = cs.fn;
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;

        NmAirCompiledShader sh_miss{}, sh_hit{};
        int hit1 = -1, hit2 = -1;
        if (nm_air_compile_cached(comp, cache_dir.c_str(), &req, &sh_miss, &hit1) != NM_AIR_OK || hit1 != 0) {
            std::fprintf(stderr, "FAIL: %s cold compile failed (hit1=%d)\n", cs.fn, hit1);
            return 1;
        }
        if (nm_air_compile_cached(comp, cache_dir.c_str(), &req, &sh_hit, &hit2) != NM_AIR_OK || hit2 != 1) {
            std::fprintf(stderr, "FAIL: %s warm cache hit failed (hit2=%d)\n", cs.fn, hit2);
            return 1;
        }
        if (!compare_shaders_exact(sh_miss, sh_hit, cs.fn)) return 1;
        std::printf("[PASS] Atomic cache round-trip exact match: %-22s (ir3=%zuB, binds=%u, ubo=%d, prefetch=%u, imm=%u)\n",
                    cs.fn, sh_hit.ir3_byte_count, sh_hit.reflection.binding_count,
                    sh_hit.reflection.consts_ubo_idx, sh_hit.reflection.num_sampler_prefetch,
                    sh_hit.reflection.imm_word_count);
        if (std::strcmp(cs.fn, "shared_atomic_loop_cs") == 0) {
            NmAirCacheKey synth_key{};
            for (int i = 0; i < 32; ++i) {
                synth_key.bytes[i] = static_cast<uint8_t>(0xA0u + i);
                std::snprintf(synth_key.hex + i * 2, 3, "%02x", synth_key.bytes[i]);
            }
            NmAirCompiledShader mod = sh_miss;
            mod.reflection.max_waves = 12u;
            mod.reflection.flags |= NM_AIR_REFL_CS_HAS_BARRIER;
            if (nm_air_cache_store(cache_dir.c_str(), &synth_key, &mod) != NM_AIR_CACHE_STORED) {
                std::fprintf(stderr, "FAIL: synthetic max_waves/CS_HAS_BARRIER store failed\n");
                return 1;
            }
            NmAirCompiledShader loaded{};
            if (nm_air_cache_load(cache_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &synth_key, &loaded) != NM_AIR_CACHE_HIT ||
                loaded.reflection.max_waves != 12u ||
                (loaded.reflection.flags & NM_AIR_REFL_CS_HAS_BARRIER) == 0u) {
                std::fprintf(stderr, "FAIL: max_waves/NM_AIR_REFL_CS_HAS_BARRIER did not survive cache round-trip (mw=%u flags=0x%x)\n",
                             loaded.reflection.max_waves, loaded.reflection.flags);
                nm_air_shader_free(&loaded);
                return 1;
            }
            nm_air_shader_free(&loaded);
            std::printf("[PASS] Atomic cache preserves max_waves=%u and NM_AIR_REFL_CS_HAS_BARRIER\n", 12u);
        }
        nm_air_shader_free(&sh_miss);
        nm_air_shader_free(&sh_hit);
    }

    // 3. Verify zero orphaned .tmp files
    const uint32_t leftover_tmps = count_tmp_files_recursive(cache_dir);
    if (leftover_tmps != 0) {
        std::fprintf(stderr, "FAIL: found %u orphaned .tmp files in cache_dir!\n", leftover_tmps);
        return 1;
    }
    std::printf("[PASS] Zero orphaned .tmp files in atomic cache directory\n");

    // 4. Adversarial header & payload tamper detection + store guards + atomic self-heal
    {
        NmAirCompileRequest req{};
        req.metallib_bytes = bnd.data();
        req.metallib_size = bnd.size();
        req.function_name = "tri_vs";
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        NmAirCacheKey key{};
        nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &req, &key);

        // 4a. Guard nm_air_cache_store against null pointers with non-zero counts & binary_bytes mismatch
        {
            NmAirCompiledShader orig{};
            if (nm_air_cache_load(cache_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &key, &orig) != NM_AIR_CACHE_HIT) {
                std::fprintf(stderr, "FAIL: expected HIT before store guard tests\n");
                return 1;
            }
            NmAirCompiledShader bad_sz = orig;
            bad_sz.reflection.binary_bytes = static_cast<uint32_t>(orig.ir3_byte_count + 4);
            if (nm_air_cache_store(cache_dir.c_str(), &key, &bad_sz) != NM_AIR_CACHE_ERR_INVALID) {
                std::fprintf(stderr, "FAIL: store did not reject binary_bytes mismatch!\n");
                return 1;
            }
            NmAirCompiledShader bad_null = orig;
            bad_null.reflection.binding_count = 1;
            bad_null.reflection.bindings = nullptr;
            if (nm_air_cache_store(cache_dir.c_str(), &key, &bad_null) != NM_AIR_CACHE_ERR_INVALID) {
                std::fprintf(stderr, "FAIL: store did not reject null bindings with count=1!\n");
                return 1;
            }
            nm_air_shader_free(&orig);
        }

        std::string fpath = cache_dir + "/" + std::string(key.hex, 2) + "/" +
                            std::string(key.hex + 2, 2) + "/" + std::string(key.hex, 64) + ".nmir3";
        std::vector<uint8_t> good_raw;
        if (!read_file(fpath, good_raw) || good_raw.size() < 200) {
            std::fprintf(stderr, "FAIL: cache file missing at %s\n", fpath.c_str());
            return 1;
        }

        auto write_raw = [&](const std::vector<uint8_t> &buf) {
            std::ofstream ofs(fpath, std::ios::binary | std::ios::trunc);
            if (!buf.empty()) {
                ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
            }
        };
        auto expect_corrupt = [&](const char *label, const std::vector<uint8_t> &mut) -> bool {
            write_raw(mut);
            NmAirCompiledShader bad{};
            NmAirCacheStatus cst = nm_air_cache_load(cache_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &key, &bad);
            if (cst != NM_AIR_CACHE_ERR_CORRUPT || bad.ir3_bytes != nullptr) {
                std::fprintf(stderr, "FAIL: tamper '%s' was not rejected as CORRUPT (st=%d)\n", label, cst);
                nm_air_shader_free(&bad);
                return false;
            }
            return true;
        };

        // 4b. flip_reserved0 (offset 56) — must be rejected by header+payload SHA-256 AND rsv0==0 check!
        {
            std::vector<uint8_t> m = good_raw;
            m[56] ^= 0x01u;
            if (!expect_corrupt("flip_reserved0", m)) return 1;
        }
        // 4c. swap_nin_nout (offset 32 n_in 2->3, offset 36 n_out 3->2) — must be rejected!
        {
            std::vector<uint8_t> m = good_raw;
            uint32_t nin = 0, nout = 0;
            std::memcpy(&nin, &m[32], 4);
            std::memcpy(&nout, &m[36], 4);
            if (nin < 1 || nout < 1) {
                std::fprintf(stderr, "FAIL: tri_vs expected non-zero in/out (%u/%u)\n", nin, nout);
                return 1;
            }
            nin += 1; nout -= 1;
            std::memcpy(&m[32], &nin, 4);
            std::memcpy(&m[36], &nout, 4);
            if (!expect_corrupt("swap_nin_nout", m)) return 1;
        }
        // 4d. zero_bytes (0-byte file)
        if (!expect_corrupt("zero_bytes", {})) return 1;
        // 4e. trunc_hdr (64-byte truncated header)
        {
            std::vector<uint8_t> m(good_raw.begin(), good_raw.begin() + 64);
            if (!expect_corrupt("trunc_hdr", m)) return 1;
        }
        // 4f. trailing_byte (1 extra byte appended)
        {
            std::vector<uint8_t> m = good_raw;
            m.push_back(0xAAu);
            if (!expect_corrupt("trailing_byte", m)) return 1;
        }
        // 4g. flip_payload (1 bit in IR3 payload)
        {
            std::vector<uint8_t> m = good_raw;
            m[m.size() - 17] ^= 0x01u;
            if (!expect_corrupt("flip_payload", m)) return 1;
        }

        // 4h. Verify nm_air_compile_cached self-heals on corrupt file (recompiles + atomically replaces!)
        NmAirCompiledShader healed{};
        int healed_hit = -1;
        if (nm_air_compile_cached(comp, cache_dir.c_str(), &req, &healed, &healed_hit) != NM_AIR_OK || healed_hit != 0) {
            std::fprintf(stderr, "FAIL: compile_cached did not self-heal corrupt entry (hit=%d)\n", healed_hit);
            return 1;
        }
        nm_air_shader_free(&healed);
        // Next load MUST succeed cleanly!
        if (nm_air_cache_load(cache_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &key, &healed) != NM_AIR_CACHE_HIT) {
            std::fprintf(stderr, "FAIL: self-healed cache entry failed reload!\n");
            return 1;
        }
        nm_air_shader_free(&healed);
        // 4i. Verify NM_AIR_FLAG_VERIFY_MTLB_SHA rejects tampered MTLB wrapper even when cache is WARM!
        {
            std::vector<uint8_t> tampered_bnd = bnd;
            // Flip a byte inside the target function's MTLB bitcode wrapper (last 32 bytes of wrapper/blob)
            if (tampered_bnd.size() > 64) {
                // Find the SHA-256 tag ("HASH") for tri_vs or mutate a byte in its wrapper region:
                // Even simpler: find "HASH" in header and flip 1 bit of the recorded SHA-256 digest!
                bool flipped = false;
                for (size_t off = 0; off + 38 < tampered_bnd.size(); ++off) {
                    if (tampered_bnd[off] == 'H' && tampered_bnd[off + 1] == 'A' &&
                        tampered_bnd[off + 2] == 'S' && tampered_bnd[off + 3] == 'H' &&
                        tampered_bnd[off + 4] == 32 && tampered_bnd[off + 5] == 0) {
                        tampered_bnd[off + 6] ^= 0x01u;
                        flipped = true;
                    }
                }
                if (!flipped) {
                    std::fprintf(stderr, "FAIL: could not locate HASH tag in boundary.metallib for warm SHA test\n");
                    return 1;
                }
                NmAirCompileRequest treq = req;
                treq.metallib_bytes = tampered_bnd.data();
                treq.metallib_size = tampered_bnd.size();
                treq.flags |= NM_AIR_FLAG_VERIFY_MTLB_SHA;
                NmAirCompiledShader tsh{};
                int thit = -1;
                const NmAirStatus tst = nm_air_compile_cached(comp, cache_dir.c_str(), &treq, &tsh, &thit);
                if (tst != NM_AIR_ERR_INVALID_MTLB || thit != 0 || tsh.ir3_bytes != nullptr) {
                    std::fprintf(stderr, "FAIL: warm cache bypassed NM_AIR_FLAG_VERIFY_MTLB_SHA tamper (st=%d hit=%d)!\n",
                                 tst, thit);
                    nm_air_shader_free(&tsh);
                    return 1;
                }
                nm_air_shader_free(&tsh);
            }
        }
        std::printf("[PASS] Adversarial tamper suite (store_guards, flip_reserved0, swap_nin_nout, zero_bytes, trunc_hdr, trailing_byte, flip_payload, warm_mtlb_sha_tamper) + atomic self-heal verified\n");
    }

    // 5. Verify NMAIRPK1 single-file read-only mmap pack loader (hit, miss, corrupt magic, bad offset, bad SHA)
    {
        NmAirCompileRequest preq{};
        preq.metallib_bytes = bnd.data();
        preq.metallib_size = bnd.size();
        preq.function_name = "tri_vs";
        preq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        NmAirCacheKey pkey{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &preq, &pkey) != NM_AIR_OK) {
            std::fprintf(stderr, "FAIL: pack test compute_key failed\n");
            return 1;
        }
        const std::string blob_path = cache_dir + "/" + std::string(pkey.hex, 2) + "/" +
                                      std::string(pkey.hex + 2, 2) + "/" + std::string(pkey.hex) + ".nmir3";
        std::vector<uint8_t> blob;
        if (!read_file(blob_path, blob) || blob.size() < 128) {
            std::fprintf(stderr, "FAIL: pack test missing stored blob at %s\n", blob_path.c_str());
            return 1;
        }
        auto write_pack = [](const std::string &path, const std::vector<uint8_t> &bytes) -> bool {
            FILE *f = std::fopen(path.c_str(), "wb");
            if (!f) return false;
            const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
            std::fclose(f);
            return ok;
        };
        auto build_pack = [](const uint8_t key32[32], uint64_t off, uint64_t sz, const std::vector<uint8_t> &data) {
            std::vector<uint8_t> out(16 + 48, 0);
            std::memcpy(out.data(), "NMAIRPK1", 8);
            const uint32_t cnt = 1u;
            std::memcpy(out.data() + 8, &cnt, 4);
            std::memcpy(out.data() + 16, key32, 32);
            std::memcpy(out.data() + 48, &off, 8);
            std::memcpy(out.data() + 56, &sz, 8);
            out.insert(out.end(), data.begin(), data.end());
            return out;
        };
        const std::string good_pack = cache_dir + "/good.nmpack";
        if (!write_pack(good_pack, build_pack(pkey.bytes, 64u, blob.size(), blob))) {
            std::fprintf(stderr, "FAIL: write good.nmpack\n");
            return 1;
        }
        NmAirCompiledShader psh{};
        if (nm_air_cache_load_pack(good_pack.c_str(), NM_AIR_CHIP_ADRENO_740, &pkey, &psh) != NM_AIR_CACHE_HIT ||
            psh.ir3_byte_count == 0) {
            std::fprintf(stderr, "FAIL: good.nmpack expected HIT\n");
            return 1;
        }
        nm_air_shader_free(&psh);

        NmAirCacheKey miss_key = pkey;
        miss_key.bytes[0] ^= 0xFFu;
        miss_key.hex[0] = (miss_key.hex[0] == 'a') ? 'b' : 'a';
        if (nm_air_cache_load_pack(good_pack.c_str(), NM_AIR_CHIP_ADRENO_740, &miss_key, &psh) != NM_AIR_CACHE_MISS) {
            std::fprintf(stderr, "FAIL: good.nmpack expected MISS\n");
            return 1;
        }
        const std::string bad_magic = cache_dir + "/bad_magic.nmpack";
        std::vector<uint8_t> bm = build_pack(pkey.bytes, 64u, blob.size(), blob);
        bm[0] = 'X';
        write_pack(bad_magic, bm);
        if (nm_air_cache_load_pack(bad_magic.c_str(), NM_AIR_CHIP_ADRENO_740, &pkey, &psh) != NM_AIR_CACHE_ERR_CORRUPT) {
            std::fprintf(stderr, "FAIL: bad_magic.nmpack expected CORRUPT\n");
            return 1;
        }
        const std::string bad_off = cache_dir + "/bad_off.nmpack";
        write_pack(bad_off, build_pack(pkey.bytes, 64u + blob.size(), blob.size(), blob));
        if (nm_air_cache_load_pack(bad_off.c_str(), NM_AIR_CHIP_ADRENO_740, &pkey, &psh) != NM_AIR_CACHE_ERR_CORRUPT) {
            std::fprintf(stderr, "FAIL: bad_off.nmpack expected CORRUPT\n");
            return 1;
        }
        const std::string bad_sha = cache_dir + "/bad_sha.nmpack";
        std::vector<uint8_t> bblob = blob;
        bblob.back() ^= 0x55u;
        write_pack(bad_sha, build_pack(pkey.bytes, 64u, bblob.size(), bblob));
        if (nm_air_cache_load_pack(bad_sha.c_str(), NM_AIR_CHIP_ADRENO_740, &pkey, &psh) != NM_AIR_CACHE_ERR_CORRUPT) {
            std::fprintf(stderr, "FAIL: bad_sha.nmpack expected CORRUPT\n");
            return 1;
        }
        std::printf("[PASS] NMAIRPK1 read-only mmap pack loader (hit, miss, bad_magic, bad_offset, bad_sha) verified\n");
    }

    // 10. Deep-copy nm_air_shader_clone() + 8-thread concurrent nm_air_compile() & cache store/load
    //     sharing the single NmAirCompiler* (Mesa Turnip immutable ir3_compiler contract).
    {
        NmAirCompileRequest creq{};
        creq.metallib_bytes = mtlb.data();
        creq.metallib_size = mtlb.size();
        creq.function_name = fn_name;
        creq.flags = 0u;

        NmAirCompiledShader ref_sh{};
        if (nm_air_compile(comp, &creq, &ref_sh) != NM_AIR_OK || ref_sh.ir3_byte_count == 0) {
            std::fprintf(stderr, "FAIL: reference compile for concurrent test failed\n");
            return 1;
        }
        // Deep-copy independence check.
        NmAirCompiledShader cloned{};
        if (nm_air_shader_clone(&ref_sh, &cloned) != NM_AIR_OK) {
            std::fprintf(stderr, "FAIL: nm_air_shader_clone failed\n");
            nm_air_shader_free(&ref_sh);
            return 1;
        }
        if (!compare_shaders_exact(ref_sh, cloned, "shader_clone")) {
            nm_air_shader_free(&cloned);
            nm_air_shader_free(&ref_sh);
            return 1;
        }
        if (nm_air_shader_clone(nullptr, &cloned) != NM_AIR_ERR_INVALID_ARGUMENT ||
            nm_air_shader_clone(&ref_sh, nullptr) != NM_AIR_ERR_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL: nm_air_shader_clone null guard failed\n");
            nm_air_shader_free(&cloned);
            nm_air_shader_free(&ref_sh);
            return 1;
        }
        // Mutating a clone must not alias ref_sh.
        cloned.ir3_bytes[0] ^= 0xFFu;
        if (cloned.ir3_bytes[0] == ref_sh.ir3_bytes[0]) {
            std::fprintf(stderr, "FAIL: nm_air_shader_clone aliased ir3_bytes\n");
            nm_air_shader_free(&cloned);
            nm_air_shader_free(&ref_sh);
            return 1;
        }
        nm_air_shader_free(&cloned);

        // Concurrent 8-thread compile + atomic cache store/load sharing `comp`.
        constexpr int kThreads = 8;
        const std::string par_dir = cache_dir + "/parallel_8t";
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t]() {
                for (int iter = 0; iter < 3; ++iter) {
                    NmAirCompiledShader out{};
                    const NmAirStatus st = nm_air_compile(comp, &creq, &out);
                    if (st != NM_AIR_OK || !compare_shaders_exact(ref_sh, out, "concurrent_compile")) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        nm_air_shader_free(&out);
                        return;
                    }
                    NmAirCacheKey k{};
                    if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &creq, &k) != NM_AIR_OK) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        nm_air_shader_free(&out);
                        return;
                    }
                    const NmAirCacheStatus cst = nm_air_cache_store(par_dir.c_str(), &k, &out);
                    if (cst != NM_AIR_CACHE_STORED && cst != NM_AIR_CACHE_HIT) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        nm_air_shader_free(&out);
                        return;
                    }
                    NmAirCompiledShader loaded{};
                    if (nm_air_cache_load(par_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &k, &loaded) != NM_AIR_CACHE_HIT ||
                        !compare_shaders_exact(ref_sh, loaded, "concurrent_cache_load")) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    nm_air_shader_free(&loaded);
                    nm_air_shader_free(&out);
                }
                (void)t;
            });
        }
        for (auto &th : threads) th.join();
        nm_air_shader_free(&ref_sh);
        if (failures.load() != 0) {
            std::fprintf(stderr, "FAIL: concurrent 8-thread compile/cache had %d failures\n", failures.load());
            return 1;
        }
        std::printf("[PASS] nm_air_shader_clone + 8-thread concurrent nm_air_compile & atomic cache I/O verified\n");
    }

    // 11. Verify both cache layouts (sharded `.nmir3` and flat Apple Seatbelt `functions<u64>.data`)
    //     via explicit `nm_air_cache_{store,load}_ex` AND path auto-detection (`com.apple.metal` & `com.apple.metalfe`).
    {
        NmAirCompileRequest lreq{};
        lreq.metallib_bytes = bnd.data();
        lreq.metallib_size = bnd.size();
        lreq.function_name = "tri_vs";
        lreq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        NmAirCacheKey lkey{};
        NmAirCompiledShader lsh{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &lreq, &lkey) != NM_AIR_OK ||
            nm_air_compile(comp, &lreq, &lsh) != NM_AIR_OK) {
            std::fprintf(stderr, "FAIL: layout test compile/key failed\n");
            return 1;
        }
        uint64_t prefix = 0;
        for (int i = 0; i < 8; ++i) {
            prefix |= static_cast<uint64_t>(lkey.bytes[i]) << (i * 8);
        }
        char flat_name[64];
        std::snprintf(flat_name, sizeof(flat_name), "functions%llu.data",
                      static_cast<unsigned long long>(prefix));

        // 11a. Explicit flat Metal sandbox naming on an arbitrary non-com.apple.metal dir
        const std::string flat_dir = cache_dir + "/explicit_sandbox_flat";
        if (nm_air_cache_store_ex(flat_dir.c_str(), &lkey, 1, &lsh) != NM_AIR_CACHE_STORED) {
            std::fprintf(stderr, "FAIL: explicit flat sandbox store_ex failed\n");
            nm_air_shader_free(&lsh);
            return 1;
        }
        const std::string flat_file = flat_dir + "/" + flat_name;
        struct stat fst{};
        if (::stat(flat_file.c_str(), &fst) != 0 || !S_ISREG(fst.st_mode)) {
            std::fprintf(stderr, "FAIL: expected flat file %s not found\n", flat_file.c_str());
            nm_air_shader_free(&lsh);
            return 1;
        }
        // Verify sharded lookup misses (layouts are strictly disjoint) and flat lookup hits identically
        NmAirCompiledShader loaded_flat{};
        if (nm_air_cache_load_ex(flat_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &lkey, 0, &loaded_flat) != NM_AIR_CACHE_MISS) {
            std::fprintf(stderr, "FAIL: sharded load_ex should MISS in flat dir\n");
            nm_air_shader_free(&loaded_flat);
            nm_air_shader_free(&lsh);
            return 1;
        }
        if (nm_air_cache_load_ex(flat_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &lkey, 1, &loaded_flat) != NM_AIR_CACHE_HIT ||
            !compare_shaders_exact(lsh, loaded_flat, "explicit_flat_roundtrip")) {
            std::fprintf(stderr, "FAIL: explicit flat load_ex round-trip failed\n");
            nm_air_shader_free(&loaded_flat);
            nm_air_shader_free(&lsh);
            return 1;
        }
        nm_air_shader_free(&loaded_flat);
        if (count_tmp_files_recursive(flat_dir) != 0) {
            std::fprintf(stderr, "FAIL: orphaned .tmp in flat sandbox dir\n");
            nm_air_shader_free(&lsh);
            return 1;
        }
        // Integrity check: corrupt 1 byte in flat file -> must reject as CORRUPT
        std::vector<uint8_t> raw_flat;
        if (!read_file(flat_file, raw_flat) || raw_flat.size() < 160) {
            std::fprintf(stderr, "FAIL: read flat file failed\n");
            nm_air_shader_free(&lsh);
            return 1;
        }
        raw_flat.back() ^= 0x01u;
        {
            std::ofstream ofs(flat_file, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char *>(raw_flat.data()), static_cast<std::streamsize>(raw_flat.size()));
        }
        if (nm_air_cache_load_ex(flat_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &lkey, 1, &loaded_flat) != NM_AIR_CACHE_ERR_CORRUPT) {
            std::fprintf(stderr, "FAIL: corrupted flat file was not rejected as CORRUPT\n");
            nm_air_shader_free(&loaded_flat);
            nm_air_shader_free(&lsh);
            return 1;
        }
        // Re-store atomically self-heals
        if (nm_air_cache_store_ex(flat_dir.c_str(), &lkey, 1, &lsh) != NM_AIR_CACHE_STORED ||
            nm_air_cache_load_ex(flat_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &lkey, 1, &loaded_flat) != NM_AIR_CACHE_HIT) {
            std::fprintf(stderr, "FAIL: flat file re-store/reload failed\n");
            nm_air_shader_free(&loaded_flat);
            nm_air_shader_free(&lsh);
            return 1;
        }
        nm_air_shader_free(&loaded_flat);

        // 11b. Auto-detect BOTH `/com.apple.metal/air-v3` and `/com.apple.metalfe/air-v3` via standard API
        for (const char *sub : {"/com.apple.metal/air-v3", "/com.apple.metalfe/air-v3"}) {
            const std::string mdir = cache_dir + sub;
            if (nm_air_cache_store(mdir.c_str(), &lkey, &lsh) != NM_AIR_CACHE_STORED) {
                std::fprintf(stderr, "FAIL: auto-detect store failed for %s\n", sub);
                nm_air_shader_free(&lsh);
                return 1;
            }
            const std::string mfile = mdir + "/" + flat_name;
            struct stat mst{};
            if (::stat(mfile.c_str(), &mst) != 0 || !S_ISREG(mst.st_mode)) {
                std::fprintf(stderr, "FAIL: expected flat file %s for %s\n", mfile.c_str(), sub);
                nm_air_shader_free(&lsh);
                return 1;
            }
            NmAirCompiledShader mloaded{};
            if (nm_air_cache_load(mdir.c_str(), NM_AIR_CHIP_ADRENO_740, &lkey, &mloaded) != NM_AIR_CACHE_HIT ||
                !compare_shaders_exact(lsh, mloaded, sub)) {
                std::fprintf(stderr, "FAIL: auto-detect load failed for %s\n", sub);
                nm_air_shader_free(&mloaded);
                nm_air_shader_free(&lsh);
                return 1;
            }
            nm_air_shader_free(&mloaded);
            if (count_tmp_files_recursive(mdir) != 0) {
                std::fprintf(stderr, "FAIL: orphaned .tmp in %s\n", sub);
                nm_air_shader_free(&lsh);
                return 1;
            }
        }
        nm_air_shader_free(&lsh);
        std::printf("[PASS] Dual cache layout (sharded .nmir3 + flat Seatbelt functions<u64>.data for explicit, com.apple.metal, com.apple.metalfe) verified\n");
    }

    // 12. In-memory NMAC blob encode/decode (MTLBinaryArchive stage codec) + tamper/cross-chip rejection
    {
        NmAirCompileRequest breq{};
        breq.metallib_bytes = bnd.data();
        breq.metallib_size = bnd.size();
        breq.function_name = "solid_fs";
        breq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
        NmAirCacheKey bkey{};
        if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &breq, &bkey) != NM_AIR_OK) {
            std::fprintf(stderr, "FAIL: blob compute_key failed\n");
            return 1;
        }
        NmAirCompiledShader orig{};
        if (nm_air_compile(comp, &breq, &orig) != NM_AIR_OK) {
            std::fprintf(stderr, "FAIL: blob compile failed\n");
            return 1;
        }
        uint8_t *blob = nullptr;
        size_t blob_sz = 0;
        if (nm_air_cache_encode_blob(&bkey, &orig, &blob, &blob_sz) != NM_AIR_CACHE_STORED ||
            !blob || blob_sz < 128u) {
            std::fprintf(stderr, "FAIL: nm_air_cache_encode_blob failed\n");
            nm_air_shader_free(&orig);
            return 1;
        }
        NmAirCompiledShader dec{};
        if (nm_air_cache_decode_blob(blob, blob_sz, NM_AIR_CHIP_ADRENO_740, &bkey, &dec) != NM_AIR_CACHE_HIT ||
            !compare_shaders_exact(orig, dec, "encode_decode_blob")) {
            std::fprintf(stderr, "FAIL: nm_air_cache_decode_blob roundtrip failed\n");
            nm_air_cache_free_blob(blob);
            nm_air_shader_free(&dec);
            nm_air_shader_free(&orig);
            return 1;
        }
        nm_air_shader_free(&dec);
        // Cross-chip mismatch MUST fail
        if (nm_air_cache_decode_blob(blob, blob_sz, NM_AIR_CHIP_ADRENO_750, &bkey, &dec) != NM_AIR_CACHE_ERR_MISMATCH) {
            std::fprintf(stderr, "FAIL: decode_blob did not reject cross-chip mismatch\n");
            nm_air_cache_free_blob(blob);
            nm_air_shader_free(&dec);
            nm_air_shader_free(&orig);
            return 1;
        }
        // Truncation MUST fail
        if (nm_air_cache_decode_blob(blob, blob_sz - 1u, NM_AIR_CHIP_ADRENO_740, &bkey, &dec) != NM_AIR_CACHE_ERR_CORRUPT) {
            std::fprintf(stderr, "FAIL: decode_blob did not reject truncated blob\n");
            nm_air_cache_free_blob(blob);
            nm_air_shader_free(&dec);
            nm_air_shader_free(&orig);
            return 1;
        }
        // Bit flip MUST fail
        blob[blob_sz - 1u] ^= 0xFFu;
        if (nm_air_cache_decode_blob(blob, blob_sz, NM_AIR_CHIP_ADRENO_740, &bkey, &dec) != NM_AIR_CACHE_ERR_CORRUPT) {
            std::fprintf(stderr, "FAIL: decode_blob did not reject bit-flipped blob\n");
            nm_air_cache_free_blob(blob);
            nm_air_shader_free(&dec);
            nm_air_shader_free(&orig);
            return 1;
        }
        nm_air_cache_free_blob(blob);

        // Wrapped or out-of-bounds NM_AIR_BIND_TEX_MIP_TABLE ranges MUST be rejected as CORRUPT.
        struct MipRangeCase { uint32_t slot; uint32_t count; bool expect_ok; };
        const MipRangeCase mip_cases[] = {
            {1u,   0xFFFFFFFFu, false}, // 32-bit wrap: 1 + UINT32_MAX == 0
            {248u, 1u,          false}, // desc_slot at upper bound
            {240u, 9u,          false}, // extends past 248
            {240u, 0u,          false}, // zero slot count
            {232u, 16u,         true},  // valid [232..247]
        };
        for (const auto &mc : mip_cases) {
            std::vector<NmAirBinding> binds;
            if (orig.reflection.bindings && orig.reflection.binding_count > 0u) {
                binds.assign(orig.reflection.bindings, orig.reflection.bindings + orig.reflection.binding_count);
            }
            NmAirBinding mb{};
            mb.kind = NM_AIR_BIND_TEX_MIP_TABLE;
            mb.metal_index = 0u;
            mb.desc_slot = mc.slot;
            mb.buffer_size = mc.count;
            binds.push_back(mb);
            NmAirCompiledShader mod = orig;
            mod.reflection.bindings = binds.data();
            mod.reflection.binding_count = static_cast<uint32_t>(binds.size());
            uint8_t *mblob = nullptr;
            size_t mblob_sz = 0;
            if (nm_air_cache_encode_blob(&bkey, &mod, &mblob, &mblob_sz) != NM_AIR_CACHE_STORED || !mblob) {
                std::fprintf(stderr, "FAIL: encode_blob failed for mip range case (%u, %u)\n", mc.slot, mc.count);
                nm_air_shader_free(&orig);
                return 1;
            }
            NmAirCompiledShader mdec{};
            const NmAirCacheStatus mst = nm_air_cache_decode_blob(mblob, mblob_sz, NM_AIR_CHIP_ADRENO_740, &bkey, &mdec);
            nm_air_cache_free_blob(mblob);
            nm_air_shader_free(&mdec);
            const NmAirCacheStatus expected = mc.expect_ok ? NM_AIR_CACHE_HIT : NM_AIR_CACHE_ERR_CORRUPT;
            if (mst != expected) {
                std::fprintf(stderr, "FAIL: mip range (%u, %u) returned %d expected %d\n",
                             mc.slot, mc.count, static_cast<int>(mst), static_cast<int>(expected));
                nm_air_shader_free(&orig);
                return 1;
            }
        }

        // O_NOFOLLOW: nm_air_cache_load MUST reject symlinked cache entries.
        {
            const std::string sym_dir = cache_dir + "/symlink_test";
            if (nm_air_cache_store(sym_dir.c_str(), &bkey, &orig) != NM_AIR_CACHE_STORED) {
                std::fprintf(stderr, "FAIL: store before symlink test failed\n");
                nm_air_shader_free(&orig);
                return 1;
            }
            const std::string entry_path = sym_dir + "/" + std::string(bkey.hex, 2) + "/" +
                                           std::string(bkey.hex + 2, 2) + "/" + std::string(bkey.hex, 64) + ".nmir3";
            const std::string real_path = entry_path + ".real";
            if (std::rename(entry_path.c_str(), real_path.c_str()) != 0 ||
                ::symlink(real_path.c_str(), entry_path.c_str()) != 0) {
                std::fprintf(stderr, "FAIL: could not create symlink cache test entry\n");
                nm_air_shader_free(&orig);
                return 1;
            }
            NmAirCompiledShader sdec{};
            const NmAirCacheStatus sst = nm_air_cache_load(sym_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &bkey, &sdec);
            nm_air_shader_free(&sdec);
            if (sst == NM_AIR_CACHE_HIT) {
                std::fprintf(stderr, "FAIL: nm_air_cache_load followed symlink!\n");
                nm_air_shader_free(&orig);
                return 1;
            }
        }

        nm_air_shader_free(&orig);
        std::printf("[PASS] nm_air_cache_encode_blob / nm_air_cache_decode_blob roundtrip, mip-table bounds, O_NOFOLLOW & tamper checks\n");
    }

    nm_air_compiler_destroy(comp);
    std::printf("ALL ATOMIC PIPELINE CACHE TESTS PASSED!\n");
    return 0;
}
