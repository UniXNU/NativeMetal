// SPDX-License-Identifier: MIT
// Offline single-metallib worker for Phase 4 corpus precompilation into the atomic binary cache.
// Never emits fake/stub binaries for Contract 7 rejections; outputs machine-readable JSON accounting.
#include "air_to_nir/air_cache_cabi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

bool read_file(const char *path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0);
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

std::string json_esc(const std::string &s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        if (ch == '\\') o += "\\\\";
        else if (ch == '"') o += "\\\"";
        else if (ch == '\n') o += "\\n";
        else if (ch == '\r') o += "\\r";
        else if (ch < 0x20 || ch >= 0x80) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", ch);
            o += b;
        } else {
            o += static_cast<char>(ch);
        }
    }
    return o;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <input.metallib> [--cache-dir <dir>] [--fs-desc-set-1] [--chip a740|a750|0x...]\n", argv[0]);
        return 2;
    }
    const char *metallib_path = argv[1];
    const char *cache_dir = nullptr;
    bool fs_desc_set_1 = false;
    uint32_t chip_id = NM_AIR_CHIP_ADRENO_740;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cache-dir") == 0 && i + 1 < argc) {
            cache_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--fs-desc-set-1") == 0) {
            fs_desc_set_1 = true;
        } else if (std::strcmp(argv[i], "--chip") == 0 && i + 1 < argc) {
            const char *c = argv[++i];
            if (std::strcmp(c, "a740") == 0 || std::strcmp(c, "A740") == 0 || std::strcmp(c, "740") == 0) {
                chip_id = NM_AIR_CHIP_ADRENO_740;
            } else if (std::strcmp(c, "a750") == 0 || std::strcmp(c, "A750") == 0 || std::strcmp(c, "750") == 0) {
                chip_id = NM_AIR_CHIP_ADRENO_750;
            } else {
                char *endp = nullptr;
                const unsigned long parsed = std::strtoul(c, &endp, 0);
                if (!endp || *endp != '\0' || parsed == 0 || parsed > UINT32_MAX) {
                    std::fprintf(stderr, "ERROR: invalid --chip '%s'\n", c);
                    return 2;
                }
                chip_id = static_cast<uint32_t>(parsed);
            }
        }
    }

    std::vector<uint8_t> blob;
    if (!read_file(metallib_path, blob)) {
        std::fprintf(stderr, "ERROR: cannot read %s\n", metallib_path);
        return 3;
    }

    NmAirCompiler *comp = nullptr;
    if (nm_air_compiler_create(chip_id, &comp) != NM_AIR_OK || !comp) {
        std::fprintf(stderr, "ERROR: nm_air_compiler_create(0x%08x) failed\n", chip_id);
        return 4;
    }

    NmAirFunctionDesc *fns = nullptr;
    uint32_t fcnt = 0;
    NmAirStatus lst = nm_air_metallib_list_functions(blob.data(), blob.size(), 0, &fns, &fcnt);
    if (lst != NM_AIR_OK) {
        std::printf("{\"list_status\":%d}\n", static_cast<int>(lst));
        nm_air_compiler_destroy(comp);
        return 0;
    }

    NmAirFuncConstValue default_fcs[64]{};
    for (uint32_t k = 0; k < 64; ++k) {
        default_fcs[k].index = k;
        default_fcs[k].type = NM_AIR_FC_UINT32;
        default_fcs[k].size = 16;
    }

    uint32_t total_entries = 0, skipped_visible = 0, skipped_nobc = 0;
    uint32_t pass = 0, pass_fc0 = 0, pass_synthetic_fc = 0, fail = 0;
    uint32_t cache_hits = 0, cache_stores = 0;
    uint64_t total_ir3_bytes = 0;
    uint32_t fp16_count = 0, subgroup_count = 0, inline_smp_count = 0;
    std::map<int, uint32_t> status_hist;
    std::map<std::string, uint32_t> err_hist;

    for (uint32_t i = 0; i < fcnt; ++i) {
        if (fns[i].bitcode_size == 0) { ++skipped_nobc; continue; }
        if (fns[i].stage != NM_AIR_STAGE_VERTEX &&
            fns[i].stage != NM_AIR_STAGE_FRAGMENT &&
            fns[i].stage != NM_AIR_STAGE_COMPUTE) {
            ++skipped_visible;
            continue;
        }
        ++total_entries;

        // Always compile first with func_constant_count=0 so cached entries match real
        // NativeAdrenoMetalV2 runtime keys (`newFunctionWithName:` without FCs)!
        NmAirCompileRequest req{};
        req.metallib_bytes = blob.data();
        req.metallib_size = blob.size();
        req.function_name = fns[i].name;
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        if (fs_desc_set_1 && fns[i].stage == NM_AIR_STAGE_FRAGMENT) {
            req.flags |= NM_AIR_FLAG_FS_DESC_SET_1;
        }
        req.func_constants = nullptr;
        req.func_constant_count = 0u;

        NmAirCompiledShader sh{};
        int hit = 0;
        NmAirStatus st = cache_dir ? nm_air_compile_cached(comp, cache_dir, &req, &sh, &hit)
                                   : nm_air_compile(comp, &req, &sh);
        bool used_synthetic_fc = false;
        if (st == NM_AIR_ERR_MISSING_REQUIRED_FC) {
            // Coverage probe with synthetic zero FCs ONLY when required FCs are absent;
            // never store synthetic probe keys into the runtime binary cache.
            nm_air_shader_free(&sh);
            std::memset(&sh, 0, sizeof(sh));
            hit = 0;
            req.func_constants = default_fcs;
            req.func_constant_count = 64u;
            st = nm_air_compile(comp, &req, &sh);
            used_synthetic_fc = true;
        }
        status_hist[static_cast<int>(st)]++;
        if (st == NM_AIR_OK) {
            ++pass;
            if (used_synthetic_fc) {
                ++pass_synthetic_fc;
            } else {
                ++pass_fc0;
                if (hit) ++cache_hits;
                else if (cache_dir) ++cache_stores;
            }
            total_ir3_bytes += sh.ir3_byte_count;
            if (sh.reflection.flags & NM_AIR_REFL_USES_FP16) ++fp16_count;
            if (sh.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS) ++subgroup_count;
            if (sh.reflection.inline_sampler_count > 0) ++inline_smp_count;
        } else {
            ++fail;
            std::string e = sh.error_detail_utf8 ? sh.error_detail_utf8 : "<empty>";
            if (e.size() > 96) e.resize(96);
            err_hist[std::to_string(static_cast<int>(st)) + "|" + e]++;
        }
        nm_air_shader_free(&sh);
    }

    std::printf("{\"fcnt\":%u,\"entries\":%u,\"skipped_vis\":%u,\"skipped_nobc\":%u,"
                "\"pass\":%u,\"pass_fc0\":%u,\"pass_synthetic_fc\":%u,\"fail\":%u,"
                "\"cache_hits\":%u,\"cache_stores\":%u,"
                "\"ir3_bytes\":%llu,\"fp16\":%u,\"sg\":%u,\"ismp\":%u,\"statuses\":{",
                fcnt, total_entries, skipped_visible, skipped_nobc,
                pass, pass_fc0, pass_synthetic_fc, fail, cache_hits, cache_stores,
                static_cast<unsigned long long>(total_ir3_bytes),
                fp16_count, subgroup_count, inline_smp_count);
    bool first = true;
    for (const auto &[k, v] : status_hist) {
        if (!first) std::printf(",");
        first = false;
        std::printf("\"%d\":%u", k, v);
    }
    std::printf("},\"errs\":{");
    first = true;
    for (const auto &[k, v] : err_hist) {
        if (!first) std::printf(",");
        first = false;
        std::printf("\"%s\":%u", json_esc(k).c_str(), v);
    }
    std::printf("}}\n");

    nm_air_metallib_free_functions(fns);
    nm_air_compiler_destroy(comp);
    return 0;
}
