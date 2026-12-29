// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace nm::pm4 {

// Reject partial numbers and out-of-range values before enabling a sweep.
inline int a740_sweep_value(const char *name, unsigned min, unsigned max) {
    const char *s = std::getenv(name);
    if (!s || !*s) return -1;
    const char *end = s + std::strlen(s);
    const bool hex = s[0] == '0' && (s[1] == 'x' || s[1] == 'X');
    unsigned value = 0;
    const auto result = std::from_chars(s + (hex ? 2 : 0), end, value, hex ? 16 : 10);
    if (result.ec != std::errc{} || result.ptr != end || value < min || value > max) return -1;
    return static_cast<int>(value);
}

inline uint32_t a740_vsc_promote_min_draws() {
    static const uint32_t md = []() -> uint32_t {
        const int sweep = a740_sweep_value("NATIVE_METAL_A740_GMEM_MIN_DRAWS", 1, 256);
        if (sweep > 0) return static_cast<uint32_t>(sweep);
        const char *env = std::getenv("NATIVE_METAL_A740_VSC_PROMOTE_MIN_DRAWS");
        if (!env || !*env) return 12u;
        const unsigned long v = std::strtoul(env, nullptr, 10);
        if (v < 1ul) return 1u;
        if (v > 256ul) return 256u;
        return static_cast<uint32_t>(v);
    }();
    return md;
}

} // namespace nm::pm4
