// SPDX-License-Identifier: BSD-2-Clause-Patent
// Shared little-endian binary reader/writer helpers for AIR cache (NMAC) and
// Metal Binary Archive (NMBA0001 / NMSB0001) serialization.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nm::le {

inline void put_u8(std::vector<uint8_t> &b, uint8_t v) { b.push_back(v); }

inline void put_u16(std::vector<uint8_t> &b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void put_u32(std::vector<uint8_t> &b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void put_i32(std::vector<uint8_t> &b, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32(b, u);
}

inline void put_u64(std::vector<uint8_t> &b, uint64_t v) {
    put_u32(b, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    put_u32(b, static_cast<uint32_t>(v >> 32));
}

inline void put_f32(std::vector<uint8_t> &b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32(b, u);
}

inline void put_bytes(std::vector<uint8_t> &b, const void *p, size_t n) {
    if (n == 0) return;
    const auto *s = static_cast<const uint8_t *>(p);
    b.insert(b.end(), s, s + n);
}

inline void put_lstr(std::vector<uint8_t> &b, const std::string &s) {
    put_u32(b, static_cast<uint32_t>(s.size()));
    put_bytes(b, s.data(), s.size());
}

inline void put_fixed_str(std::vector<uint8_t> &b, const char *s, size_t cap) {
    uint8_t tmp[256]{};
    const size_t n = std::min(cap, sizeof(tmp));
    const size_t len = (s && n > 0) ? strnlen(s, n - 1) : 0u;
    if (len > 0) std::memcpy(tmp, s, len);
    put_bytes(b, tmp, n);
}

struct Reader {
    const uint8_t *data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool need(size_t n) const { return n <= size && pos <= size - n; }

    bool get_u8(uint8_t &v) {
        if (!need(1)) return false;
        v = data[pos++];
        return true;
    }

    bool get_u16(uint16_t &v) {
        if (!need(2)) return false;
        v = static_cast<uint16_t>(data[pos]) |
            static_cast<uint16_t>(static_cast<uint16_t>(data[pos + 1]) << 8);
        pos += 2;
        return true;
    }

    bool get_u32(uint32_t &v) {
        if (!need(4)) return false;
        v = static_cast<uint32_t>(data[pos]) |
            (static_cast<uint32_t>(data[pos + 1]) << 8) |
            (static_cast<uint32_t>(data[pos + 2]) << 16) |
            (static_cast<uint32_t>(data[pos + 3]) << 24);
        pos += 4;
        return true;
    }

    bool get_i32(int32_t &v) {
        uint32_t u = 0;
        if (!get_u32(u)) return false;
        std::memcpy(&v, &u, 4);
        return true;
    }

    bool get_u64(uint64_t &v) {
        uint32_t lo = 0, hi = 0;
        if (!get_u32(lo) || !get_u32(hi)) return false;
        v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        return true;
    }

    bool get_f32(float &v) {
        uint32_t u = 0;
        if (!get_u32(u)) return false;
        std::memcpy(&v, &u, 4);
        return true;
    }

    bool get_bytes(void *dst, size_t n) {
        if (!need(n)) return false;
        if (n > 0) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }

    bool get_lstr(std::string &s, size_t max_len) {
        uint32_t n = 0;
        if (!get_u32(n) || n > max_len || !need(n)) return false;
        s.assign(reinterpret_cast<const char *>(data + pos), n);
        pos += n;
        return true;
    }

    bool get_fixed_str(char *dst, size_t cap) {
        if (!get_bytes(dst, cap)) return false;
        if (cap > 0) dst[cap - 1] = '\0';
        return true;
    }
};

} // namespace nm::le
