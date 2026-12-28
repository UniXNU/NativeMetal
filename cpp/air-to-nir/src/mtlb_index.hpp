// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/mtlb_parser.hpp"

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

struct NmAirMtlbIndex {
    const uint8_t *bytes = nullptr;
    size_t size = 0;
    nm::air::MtlbArchive arc;
    // Views into arc.functions[i].name; the first entry of a repeated name wins, as in find_function().
    std::unordered_map<std::string_view, uint32_t> by_name;
    std::unordered_map<std::string_view, uint32_t> by_symbol; // name without the visible-reference suffix
    // SHA-256 over every (symbol, content hash) pair, sorted, so entry order does not matter.
    uint8_t digest[32]{};

    const nm::air::MtlbFunctionEntry *find(const std::string &name) const {
        const auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &arc.functions[it->second];
    }
    bool describes(const uint8_t *p, size_t n) const { return p == bytes && n == size; }
};

namespace nm::air {
// Content hash of one MTLB function entry: the HASH tag when the archive carries one, else SHA-256 of
// the bitcode.
void mtlb_entry_hash(const MtlbFunctionEntry &fe, uint8_t out_hash[32]);

// Returns `given` when it describes [bytes, bytes + size); otherwise parses into `owned`. NULL on a bad MTLB.
const NmAirMtlbIndex *resolve_mtlb_index(const NmAirMtlbIndex *given, const uint8_t *bytes, size_t size,
                                         std::unique_ptr<NmAirMtlbIndex> &owned);
} // namespace nm::air
