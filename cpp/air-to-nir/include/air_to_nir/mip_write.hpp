// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <cstdint>
#include <cstring>

namespace nm::air {

// The first table keeps its existing ABI. Compact bindings and promoted loads
// occupy slots below 232. Tier 1 reserves 256..1279 for argument-buffer fields;
// Tier 2 uses separate sets, so its additional tables can follow slot 247.
struct MipWriteLayout {
    static constexpr uint32_t textures = 128;
    static constexpr uint32_t levels = 16;
    static constexpr uint32_t first = 232;
    static constexpr uint32_t afterTier1 = 1280;

    static constexpr uint32_t slot(uint32_t ordinal, bool tier2) {
        if (!ordinal) return first;
        return (tier2 ? first + levels : afterTier1) + (ordinal - 1) * levels;
    }

    uint16_t base[textures];
    uint16_t count;
    uint16_t end;

    // Reflection entries are emitted in first-use order. Require a sequence
    // of whole, non-overlapping tables even on a disk-cache hit.
    bool append(uint32_t texture, uint32_t start, uint32_t length, bool compute, bool tier2) {
        if (texture >= textures || base[texture] || count >= textures || (count && !compute) ||
            length != levels || start != slot(count, tier2) || (count > 1 && start != end)) return false;
        base[texture] = static_cast<uint16_t>(start);
        end = static_cast<uint16_t>(start + levels);
        ++count;
        return true;
    }

    bool matches(const MipWriteLayout &other) const {
        return count == other.count && (!count || std::memcmp(base, other.base, sizeof(base)) == 0);
    }
};

static_assert(MipWriteLayout::slot(MipWriteLayout::textures - 1, false) + MipWriteLayout::levels <= UINT16_MAX);

} // namespace nm::air
