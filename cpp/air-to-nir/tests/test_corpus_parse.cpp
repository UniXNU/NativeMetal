// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir/mtlb_parser.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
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

const char *stage_str(nm::air::AirStage s) {
    switch (s) {
        case nm::air::AirStage::Vertex:   return "vertex";
        case nm::air::AirStage::Fragment: return "fragment";
        case nm::air::AirStage::Compute:  return "compute";
        case nm::air::AirStage::Visible:  return "visible";
        default:                          return "unknown";
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <metallib_path> [max_funcs_to_parse]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    const size_t max_funcs = (argc >= 3) ? static_cast<size_t>(std::strtoull(argv[2], nullptr, 10)) : 32;

    std::vector<uint8_t> data;
    if (!read_file(path, data)) {
        std::fprintf(stderr, "Failed to read %s\n", path.c_str());
        return 1;
    }

    nm::air::MtlbArchive arc;
    std::string err;
    if (!nm::air::parse_mtlb(data.data(), data.size(), true, arc, err)) {
        std::fprintf(stderr, "parse_mtlb FAILED on %s: %s\n", path.c_str(), err.c_str());
        return 1;
    }

    std::printf("MTLB OK: %s | ver=%u.%u os=%u.%u slice=%zu..+%zu funcs=%zu\n",
                path.c_str(), arc.version_major, arc.version_minor, arc.os_major, arc.os_minor,
                arc.slice_offset, arc.slice_size, arc.functions.size());

    size_t parsed = 0;
    size_t failed = 0;
    for (const auto &fn : arc.functions) {
        if (!fn.has_bitcode) continue;
        if (parsed >= max_funcs) break;
        nm::air::AirModule mod;
        if (!nm::air::parse_air_bitcode(fn.bitcode_ptr, fn.bitcode_size, mod, err)) {
            std::fprintf(stderr, "  BITCODE FAIL [%s]: %s\n", fn.name.c_str(), err.c_str());
            ++failed;
            continue;
        }
        if (!nm::air::parse_air_metadata(mod, err)) {
            std::fprintf(stderr, "  META FAIL [%s]: %s\n", fn.name.c_str(), err.c_str());
            ++failed;
            continue;
        }
        ++parsed;
        if (parsed <= 10) {
            const nm::air::AirEntryPointMeta *ep = mod.entries.empty() ? nullptr : &mod.entries[0];
            std::printf("  [%zu] %s: triple=%s air=%u.%u lang=%u.%u stage=%s types=%zu fns=%zu entries=%zu fcs=%zu\n",
                        parsed, fn.name.c_str(), mod.target_triple.c_str(),
                        mod.air_version[0], mod.air_version[1], mod.lang_version[0], mod.lang_version[1],
                        ep ? stage_str(ep->stage) : "none",
                        mod.types.size(), mod.functions.size(), mod.entries.size(), mod.func_constants.size());
            if (ep) {
                std::printf("       entry=%s inputs=%zu outputs=%zu fc_global_map=%zu\n",
                            ep->func_name.c_str(), ep->inputs.size(), ep->outputs.size(),
                            mod.global_to_fc_index.size());
            }
        }
    }
    std::printf("Summary: parsed=%zu failed=%zu\n", parsed, failed);
    return failed == 0 ? 0 : 1;
}
