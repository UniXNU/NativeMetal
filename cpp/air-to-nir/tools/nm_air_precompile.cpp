// SPDX-License-Identifier: BSD-2-Clause-Patent
// Offline single-metallib worker for Phase 4 corpus precompilation into the atomic binary cache.
// Never emits fake/stub binaries for Contract 7 rejections; outputs machine-readable JSON accounting.
#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/mtlb_parser.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kPrecompileSemanticFlagsMask =
    NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1 |
    NM_AIR_FLAG_RASTER_SAMPLES_2 | NM_AIR_FLAG_RASTER_SAMPLES_4 |
    NM_AIR_FLAG_SINGLE_SAMPLE | NM_AIR_FLAG_TIER2_ARGBUF;

bool precompile_single_sample_enabled(uint32_t chip_id) {
    const char *env = std::getenv("NATIVE_METAL_SINGLE_SAMPLE");
    if (env != nullptr && env[0] != '\0') {
        return std::strcmp(env, "0") != 0;
    }
    return chip_id != NM_AIR_CHIP_ADRENO_750;
}

bool precompile_tier2_argbuf_enabled() {
    const char *env = std::getenv("NATIVE_METAL_TIER2_ARGBUF");
    if (env != nullptr && env[0] != '\0') {
        return std::strcmp(env, "0") != 0;
    }
    return true;
}

uint32_t precompile_default_flags(uint32_t chip_id, uint32_t stage, bool fs_desc_set_1) {
    uint32_t flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
    if (fs_desc_set_1 && stage == NM_AIR_STAGE_FRAGMENT) {
        flags |= NM_AIR_FLAG_FS_DESC_SET_1;
    }
    if (precompile_single_sample_enabled(chip_id)) {
        flags |= NM_AIR_FLAG_SINGLE_SAMPLE;
    }
    if (precompile_tier2_argbuf_enabled()) {
        flags |= NM_AIR_FLAG_TIER2_ARGBUF;
    }
    return flags;
}

bool read_file(const char *path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0);
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

bool read_text_file(const std::string &path, std::string &out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    if (sz == 0) return true;
    ifs.seekg(0);
    return static_cast<bool>(ifs.read(out.data(), sz));
}

struct FcManifestEntry {
    std::string metallib_sha256; // 64 lowercase hex chars or "*"
    std::string fn;
    uint32_t flags = 0u;
    bool has_flags = false;
    uint32_t local_size[3] = {0u, 0u, 0u};
    std::vector<NmAirFuncConstValue> fcs;
};

struct JsonCursor {
    const std::string &s;
    size_t pos = 0u;

    void skip_ws() {
        while (pos < s.size()) {
            const char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }
    bool peek(char c) {
        skip_ws();
        return pos < s.size() && s[pos] == c;
    }
    bool consume(char c) {
        skip_ws();
        if (pos < s.size() && s[pos] == c) { ++pos; return true; }
        return false;
    }
    bool parse_string(std::string &out) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            const char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                const char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u' && pos + 4u <= s.size()) {
                    unsigned code = 0u;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s[pos++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                        else return false;
                    }
                    out.push_back(static_cast<char>(code & 0x7Fu));
                } else {
                    return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_u32(uint32_t &out) {
        skip_ws();
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
        uint64_t v = 0u;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            v = v * 10u + static_cast<uint64_t>(s[pos++] - '0');
            if (v > 0xFFFFFFFFull) return false;
        }
        out = static_cast<uint32_t>(v);
        return true;
    }
    bool skip_value(int depth = 0) {
        if (depth > 32) return false;
        skip_ws();
        if (pos >= s.size()) return false;
        const char c = s[pos];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        while (pos < s.size()) {
            const char x = s[pos];
            if (x == ',' || x == '}' || x == ']' || x == ' ' || x == '\t' || x == '\r' || x == '\n') break;
            ++pos;
        }
        return true;
    }
};

bool decode_hex_bytes(const std::string &hex, uint8_t out[16], uint32_t &out_len) {
    if ((hex.size() & 1u) != 0u || hex.size() > 32u) return false;
    std::memset(out, 0, 16u);
    out_len = static_cast<uint32_t>(hex.size() / 2u);
    auto nib = [](char c, uint8_t &v) -> bool {
        if (c >= '0' && c <= '9') { v = static_cast<uint8_t>(c - '0'); return true; }
        if (c >= 'a' && c <= 'f') { v = static_cast<uint8_t>(c - 'a' + 10); return true; }
        if (c >= 'A' && c <= 'F') { v = static_cast<uint8_t>(c - 'A' + 10); return true; }
        return false;
    };
    for (uint32_t i = 0u; i < out_len; ++i) {
        uint8_t hi = 0u, lo = 0u;
        if (!nib(hex[i * 2u], hi) || !nib(hex[i * 2u + 1u], lo)) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

bool parse_fc_manifest_object(JsonCursor &jc, FcManifestEntry &out) {
    out = FcManifestEntry{};
    if (!jc.consume('{')) return false;
    if (jc.consume('}')) return false;
    while (true) {
        std::string key;
        if (!jc.parse_string(key) || !jc.consume(':')) return false;
        if (key == "metallib_sha256") {
            if (!jc.parse_string(out.metallib_sha256)) return false;
            std::transform(out.metallib_sha256.begin(), out.metallib_sha256.end(),
                           out.metallib_sha256.begin(),
                           [](unsigned char c) { return static_cast<char>(c >= 'A' && c <= 'F' ? c + 32 : c); });
        } else if (key == "fn" || key == "function_name") {
            if (!jc.parse_string(out.fn)) return false;
        } else if (key == "flags") {
            if (!jc.parse_u32(out.flags)) return false;
            out.has_flags = true;
        } else if (key == "local_size") {
            if (!jc.consume('[')) return false;
            for (int i = 0; i < 3; ++i) {
                if (i > 0 && !jc.consume(',')) return false;
                if (!jc.parse_u32(out.local_size[i])) return false;
            }
            if (!jc.consume(']')) return false;
        } else if (key == "fcs") {
            if (!jc.consume('[')) return false;
            if (!jc.consume(']')) {
                while (true) {
                    if (!jc.consume('[')) return false;
                    uint32_t idx = 0u, type = 0u;
                    std::string hex;
                    if (!jc.parse_u32(idx) || !jc.consume(',') ||
                        !jc.parse_u32(type) || !jc.consume(',') ||
                        !jc.parse_string(hex) || !jc.consume(']')) {
                        return false;
                    }
                    NmAirFuncConstValue fc{};
                    fc.index = idx;
                    fc.type = type;
                    if (!decode_hex_bytes(hex, fc.data, fc.size)) return false;
                    out.fcs.push_back(fc);
                    if (jc.consume(']')) break;
                    if (!jc.consume(',')) return false;
                }
            }
        } else {
            if (!jc.skip_value()) return false;
        }
        if (jc.consume('}')) break;
        if (!jc.consume(',')) return false;
    }
    return !out.fn.empty() &&
           (out.metallib_sha256 == "*" || out.metallib_sha256.size() == 64u);
}

bool load_fc_manifest_file(const std::string &path, std::vector<FcManifestEntry> &out) {
    std::string text;
    if (!read_text_file(path, text)) return false;
    JsonCursor jc{text, 0u};
    jc.skip_ws();
    if (jc.pos >= text.size()) return true;

    auto parse_array = [&]() -> bool {
        if (!jc.consume('[')) return false;
        if (jc.consume(']')) return true;
        while (true) {
            FcManifestEntry e;
            if (!parse_fc_manifest_object(jc, e)) return false;
            out.push_back(std::move(e));
            if (jc.consume(']')) return true;
            if (!jc.consume(',')) return false;
        }
    };

    if (jc.peek('[')) {
        return parse_array();
    }
    // Peek whether this is a wrapper object {"entries":[...]} or JSONL sequence of {...} objects.
    if (jc.peek('{')) {
        const size_t saved = jc.pos;
        jc.consume('{');
        std::string first_key;
        if (jc.parse_string(first_key) && first_key == "entries" && jc.consume(':')) {
            if (!parse_array()) return false;
            while (jc.consume(',')) {
                std::string k;
                if (!jc.parse_string(k) || !jc.consume(':') || !jc.skip_value()) return false;
            }
            return jc.consume('}');
        }
        // JSONL stream: one entry object per line/record
        jc.pos = saved;
        while (true) {
            jc.skip_ws();
            if (jc.pos >= text.size()) break;
            FcManifestEntry e;
            if (!parse_fc_manifest_object(jc, e)) return false;
            out.push_back(std::move(e));
        }
        return true;
    }
    return false;
}

std::string sha256_hex_bytes(const uint8_t *data, size_t len) {
    uint8_t digest[32]{};
    nm::air::sha256_bytes(data, len, digest);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (int i = 0; i < 32; ++i) {
        out[static_cast<size_t>(i * 2)] = kHex[(digest[i] >> 4) & 0xFu];
        out[static_cast<size_t>(i * 2 + 1)] = kHex[digest[i] & 0xFu];
    }
    return out;
}

std::string canonical_manifest_key(const FcManifestEntry &e, uint32_t eff_flags) {
    std::string k = e.fn;
    k.push_back('|');
    k += std::to_string(eff_flags);
    k.push_back('|');
    k += std::to_string(e.local_size[0]);
    k.push_back(',');
    k += std::to_string(e.local_size[1]);
    k.push_back(',');
    k += std::to_string(e.local_size[2]);
    std::map<uint32_t, NmAirFuncConstValue> sorted;
    for (const auto &fc : e.fcs) sorted[fc.index] = fc;
    static constexpr char kHex[] = "0123456789abcdef";
    for (const auto &[idx, fc] : sorted) {
        k.push_back(';');
        k += std::to_string(idx);
        k.push_back(':');
        k += std::to_string(fc.type);
        k.push_back(':');
        const uint32_t valid = (fc.size > 0u && fc.size <= 16u) ? fc.size : 16u;
        uint8_t canon[16]{};
        std::memcpy(canon, fc.data, valid);
        for (int b = 0; b < 16; ++b) {
            k.push_back(kHex[(canon[b] >> 4) & 0xFu]);
            k.push_back(kHex[canon[b] & 0xFu]);
        }
    }
    return k;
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
        std::fprintf(stderr,
                     "Usage: %s <input.metallib> [--cache-dir <dir>] [--fs-desc-set-1] [--chip a740|a750|0x...]"
                     " [--fc-manifest <json>]... [--shard <k>/<n>]\n",
                     argv[0]);
        return 2;
    }
    const char *metallib_path = argv[1];
    const char *cache_dir = nullptr;
    bool fs_desc_set_1 = false;
    uint32_t chip_id = NM_AIR_CHIP_ADRENO_740;
    uint32_t shard = 0u, shards = 1u;
    std::vector<std::string> manifest_paths;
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
        } else if (std::strcmp(argv[i], "--fc-manifest") == 0 && i + 1 < argc) {
            manifest_paths.emplace_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--shard") == 0 && i + 1 < argc) {
            // Compile every n-th entry point and specialization, so that several processes share one library.
            if (std::sscanf(argv[++i], "%u/%u", &shard, &shards) != 2 || shards == 0u || shard >= shards) {
                std::fprintf(stderr, "ERROR: invalid --shard '%s'\n", argv[i]);
                return 2;
            }
        }
    }
    if (manifest_paths.empty()) {
        if (const char *env_m = std::getenv("NM_AIR_FC_MANIFEST"); env_m && env_m[0] != '\0') {
            manifest_paths.emplace_back(env_m);
        }
    }

    std::vector<FcManifestEntry> manifest_entries;
    for (const auto &mp : manifest_paths) {
        if (!load_fc_manifest_file(mp, manifest_entries)) {
            std::fprintf(stderr, "ERROR: failed to parse --fc-manifest %s\n", mp.c_str());
            return 5;
        }
    }

    std::vector<uint8_t> blob;
    if (!read_file(metallib_path, blob)) {
        std::fprintf(stderr, "ERROR: cannot read %s\n", metallib_path);
        return 3;
    }

    std::string slice_sha;
    {
        nm::air::MtlbArchive arc;
        std::string perr;
        if (nm::air::parse_mtlb(blob.data(), blob.size(), false, arc, perr) &&
            arc.slice_size > 0 && arc.slice_offset <= blob.size() &&
            arc.slice_size <= blob.size() - arc.slice_offset) {
            slice_sha = sha256_hex_bytes(blob.data() + arc.slice_offset, arc.slice_size);
        } else {
            slice_sha = sha256_hex_bytes(blob.data(), blob.size());
        }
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
    uint32_t pass = 0, pass_fc0 = 0, pass_synthetic_fc = 0, missing_fc = 0, fail = 0;
    uint32_t cache_hits = 0, cache_stores = 0;
    uint64_t total_ir3_bytes = 0;
    uint32_t fp16_count = 0, subgroup_count = 0, inline_smp_count = 0;
    std::map<int, uint32_t> status_hist;
    std::map<std::string, uint32_t> err_hist;

    // Tiled passes draw every vertex shader a second time as its position-only variant (NM_AIR_FLAG_BINNING_PASS), which has its own entry.
    uint32_t binning_pass = 0;
    const auto compile_binning = [&](NmAirCompileRequest req) {
        req.flags |= NM_AIR_FLAG_BINNING_PASS;
        NmAirCompiledShader sh{};
        int hit = 0;
        if (nm_air_compile_cached(comp, cache_dir, &req, &sh, &hit) == NM_AIR_OK) ++binning_pass;
        nm_air_shader_free(&sh);
    };

    std::unordered_map<std::string, uint32_t> fn_stage_by_name;
    for (uint32_t i = 0; i < fcnt; ++i) {
        if (!fns[i].name || !fns[i].name[0]) { ++skipped_nobc; continue; }
        if (fns[i].bitcode_size == 0) { ++skipped_nobc; continue; }
        if (fns[i].stage != NM_AIR_STAGE_VERTEX &&
            fns[i].stage != NM_AIR_STAGE_FRAGMENT &&
            fns[i].stage != NM_AIR_STAGE_COMPUTE) {
            ++skipped_visible;
            continue;
        }
        fn_stage_by_name[fns[i].name] = fns[i].stage;
        if (i % shards != shard) continue;
        ++total_entries;

        // Always compile first with func_constant_count=0 so cached entries match real
        // NativeAdrenoMetalV2 runtime keys (`newFunctionWithName:` without FCs)!
        NmAirCompileRequest req{};
        req.metallib_bytes = blob.data();
        req.metallib_size = blob.size();
        req.function_name = fns[i].name;
        req.flags = precompile_default_flags(chip_id, fns[i].stage, fs_desc_set_1);
        req.func_constants = nullptr;
        req.func_constant_count = 0u;

        NmAirCompiledShader sh{};
        int hit = 0;
        NmAirStatus st = cache_dir ? nm_air_compile_cached(comp, cache_dir, &req, &sh, &hit)
                                   : nm_air_compile(comp, &req, &sh);
        bool used_synthetic_fc = false;
        if (st == NM_AIR_ERR_MISSING_REQUIRED_FC && cache_dir) {
            // Compiled below with the constants of the manifest, or on the device.
            ++missing_fc;
            nm_air_shader_free(&sh);
            continue;
        }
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
            if (cache_dir && fns[i].stage == NM_AIR_STAGE_VERTEX) compile_binning(req);
        } else {
            ++fail;
            std::string e = sh.error_detail_utf8 ? sh.error_detail_utf8 : "<empty>";
            if (e.size() > 96) e.resize(96);
            err_hist[std::to_string(static_cast<int>(st)) + "|" + e]++;
        }
        nm_air_shader_free(&sh);
    }

    // Compile and cache specialized FC tuples from --fc-manifest matching this MTLB slice.
    uint32_t fc_manifest_matched = 0u, fc_manifest_pass = 0u, fc_manifest_fail = 0u;
    std::set<std::string> seen_manifest_keys;
    for (const auto &me : manifest_entries) {
        if (me.metallib_sha256 != "*" && me.metallib_sha256 != slice_sha) continue;
        auto sit = fn_stage_by_name.find(me.fn);
        if (sit == fn_stage_by_name.end()) continue;

        uint32_t req_flags = me.has_flags
            ? (me.flags & kPrecompileSemanticFlagsMask)
            : precompile_default_flags(chip_id, sit->second, fs_desc_set_1);
        if (precompile_single_sample_enabled(chip_id)) {
            req_flags |= NM_AIR_FLAG_SINGLE_SAMPLE;
            req_flags &= ~(NM_AIR_FLAG_RASTER_SAMPLES_2 | NM_AIR_FLAG_RASTER_SAMPLES_4);
        }

        const std::string dedup = canonical_manifest_key(me, req_flags);
        if (!seen_manifest_keys.insert(dedup).second) continue;
        if (seen_manifest_keys.size() % shards != shard) continue;
        ++fc_manifest_matched;

        NmAirCompileRequest req{};
        req.metallib_bytes = blob.data();
        req.metallib_size = blob.size();
        req.function_name = me.fn.c_str();
        req.flags = req_flags;
        req.local_size_override[0] = me.local_size[0];
        req.local_size_override[1] = me.local_size[1];
        req.local_size_override[2] = me.local_size[2];
        req.func_constants = me.fcs.empty() ? nullptr : me.fcs.data();
        req.func_constant_count = static_cast<uint32_t>(me.fcs.size());

        NmAirCompiledShader sh{};
        int hit = 0;
        const NmAirStatus st = cache_dir ? nm_air_compile_cached(comp, cache_dir, &req, &sh, &hit)
                                         : nm_air_compile(comp, &req, &sh);
        status_hist[static_cast<int>(st)]++;
        if (st == NM_AIR_OK) {
            ++fc_manifest_pass;
            if (cache_dir && sit->second == NM_AIR_STAGE_VERTEX) compile_binning(req);
            ++pass;
            if (hit) ++cache_hits;
            else if (cache_dir) ++cache_stores;
            total_ir3_bytes += sh.ir3_byte_count;
            if (sh.reflection.flags & NM_AIR_REFL_USES_FP16) ++fp16_count;
            if (sh.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS) ++subgroup_count;
            if (sh.reflection.inline_sampler_count > 0) ++inline_smp_count;
        } else {
            ++fc_manifest_fail;
            ++fail;
            std::string e = sh.error_detail_utf8 ? sh.error_detail_utf8 : "<empty>";
            if (e.size() > 96) e.resize(96);
            err_hist[std::to_string(static_cast<int>(st)) + "|" + e]++;
        }
        nm_air_shader_free(&sh);
    }

    std::printf("{\"fcnt\":%u,\"entries\":%u,\"skipped_vis\":%u,\"skipped_nobc\":%u,"
                "\"pass\":%u,\"pass_fc0\":%u,\"pass_synthetic_fc\":%u,\"missing_fc\":%u,\"fail\":%u,"
                "\"fc_manifest_matched\":%u,\"fc_manifest_pass\":%u,\"fc_manifest_fail\":%u,"
                "\"cache_hits\":%u,\"cache_stores\":%u,\"binning\":%u,"
                "\"ir3_bytes\":%llu,\"fp16\":%u,\"sg\":%u,\"ismp\":%u,\"statuses\":{",
                fcnt, total_entries, skipped_visible, skipped_nobc,
                pass, pass_fc0, pass_synthetic_fc, missing_fc, fail,
                fc_manifest_matched, fc_manifest_pass, fc_manifest_fail,
                cache_hits, cache_stores, binning_pass,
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
