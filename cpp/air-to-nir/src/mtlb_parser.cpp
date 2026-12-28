// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir/mtlb_parser.hpp"
#include "mtlb_index.hpp"

#include <algorithm>
#include <cstring>
#include <tuple>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#endif

namespace nm::air {

namespace {

constexpr uint32_t kMtlbMagic = 0x424c544du;     // "MTLB" little-endian
constexpr uint32_t kFatMagicBe = 0xcafebabeu;    // Mach-O FAT32 magic big-endian
constexpr uint32_t kBcWrapperMagic = 0x0b17c0deu;
constexpr uint32_t kBcRawMagic = 0xdec04342u;    // 'B','C',0xc0,0xde little-endian
constexpr size_t kMaxMtlbBytes = 512u * 1024u * 1024u;
constexpr uint32_t kMaxFunctions = 131072u;

uint16_t le16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t le32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint32_t be32(const uint8_t *p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

uint64_t le64(const uint8_t *p) {
    return static_cast<uint64_t>(le32(p)) | (static_cast<uint64_t>(le32(p + 4)) << 32);
}

bool inside(size_t at, size_t n, size_t limit) {
    return at <= limit && n <= limit - at;
}

uint32_t tag4(char a, char b, char c, char d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

} // namespace

bool sha256_bytes_two_part(const uint8_t *p1, size_t l1,
                           const uint8_t *p2, size_t l2,
                           uint8_t out[32]) {
    if ((!p1 && l1 > 0) || (!p2 && l2 > 0) || !out) {
        return false;
    }
#ifdef __APPLE__
    CC_SHA256_CTX ctx{};
    auto feed = [&](const uint8_t *data, size_t len) -> bool {
        while (len > 0) {
            const CC_LONG chunk = len > UINT32_MAX ? UINT32_MAX : static_cast<CC_LONG>(len);
            if (!CC_SHA256_Update(&ctx, data, chunk)) return false;
            data += chunk;
            len -= chunk;
        }
        return true;
    };
    if (CC_SHA256_Init(&ctx) && feed(p1, l1) && feed(p2, l2) && CC_SHA256_Final(out, &ctx)) {
        return true;
    }
#endif
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    auto rotr = [](uint32_t x, unsigned n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto compress = [&](const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4 + 0]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + s1 + ch + k[i] + w[i];
            uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = s0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    uint8_t buf[64]{};
    size_t buf_len = 0;
    uint64_t total_len = 0;
    auto update = [&](const uint8_t *data, size_t len) {
        total_len += static_cast<uint64_t>(len);
        size_t offset = 0;
        if (buf_len > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len);
            if (take > 0) {
                std::memcpy(buf + buf_len, data, take);
                buf_len += take;
                offset += take;
            }
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (len - offset >= 64) {
            compress(data + offset);
            offset += 64;
        }
        const size_t rem = len - offset;
        if (rem > 0) {
            std::memcpy(buf, data + offset, rem);
            buf_len = rem;
        }
    };

    if (l1 > 0) update(p1, l1);
    if (l2 > 0) update(p2, l2);

    uint8_t tail[128]{};
    if (buf_len > 0) std::memcpy(tail, buf, buf_len);
    tail[buf_len] = 0x80u;
    const size_t total_tail = (buf_len < 56) ? 64 : 128;
    const uint64_t bit_len = total_len * 8u;
    for (int i = 0; i < 8; ++i) {
        tail[total_tail - 8 + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
    }
    compress(tail);
    if (total_tail == 128) compress(tail + 64);

    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return true;
}

void sha256_bytes(const uint8_t *data, size_t len, uint8_t out[32]) {
    (void)sha256_bytes_two_part(data, len, nullptr, 0, out);
}

const MtlbFunctionEntry *MtlbArchive::find_function(const std::string &name) const {
    for (const auto &fn : functions) {
        if (fn.name == name) return &fn;
    }
    return nullptr;
}

bool unwrap_bitcode(const uint8_t *data, size_t size,
                    const uint8_t *&bc_ptr, size_t &bc_size,
                    std::string &err) {
    if (!data || size < 4) {
        err = "bitcode buffer too small";
        return false;
    }
    const uint32_t magic = le32(data);
    if (magic == kBcRawMagic) {
        bc_ptr = data;
        bc_size = size;
        return true;
    }
    if (magic == kBcWrapperMagic) {
        if (size < 20) {
            err = "truncated LLVM bitcode wrapper";
            return false;
        }
        const uint32_t off = le32(data + 8);
        const uint32_t len = le32(data + 12);
        if (off < 20 || len < 4 || !inside(off, len, size)) {
            err = "invalid LLVM bitcode wrapper bounds";
            return false;
        }
        if (le32(data + off) != kBcRawMagic) {
            err = "LLVM bitcode wrapper payload missing BC\\xc0\\xde magic";
            return false;
        }
        bc_ptr = data + off;
        bc_size = len;
        return true;
    }
    err = "unrecognized bitcode magic";
    return false;
}

bool parse_mtlb(const uint8_t *data, size_t size, bool verify_sha256,
                MtlbArchive &out, std::string &err) {
    out = MtlbArchive{};
    if (!data || size < 8 || size > kMaxMtlbBytes) {
        err = "invalid metallib buffer size";
        return false;
    }

    size_t slice_off = 0;
    size_t slice_size = size;

    if (be32(data) == kFatMagicBe) {
        const uint32_t nfat = be32(data + 4);
        if (nfat == 0 || nfat > 64 || !inside(8, static_cast<size_t>(nfat) * 20u, size)) {
            err = "invalid FAT32 metallib header";
            return false;
        }
        bool found = false;
        std::tuple<uint16_t, uint16_t, uint16_t, uint16_t> best_ver{0, 0, 0, 0};
        for (uint32_t i = 0; i < nfat; ++i) {
            const uint8_t *arch = data + 8 + static_cast<size_t>(i) * 20u;
            const uint32_t off = be32(arch + 8);
            const uint32_t sz = be32(arch + 12);
            if (sz < 88 || !inside(off, sz, size)) continue;
            if (le32(data + off) != kMtlbMagic) continue;
            const uint16_t vmaj = le16(data + off + 6);
            const uint16_t vmin = le16(data + off + 8);
            const uint16_t omaj = le16(data + off + 12);
            const uint16_t omin = le16(data + off + 14);
            const auto ver = std::make_tuple(vmaj, vmin, omaj, omin);
            if (!found || ver > best_ver) {
                found = true;
                best_ver = ver;
                slice_off = off;
                slice_size = sz;
            }
        }
        if (!found) {
            err = "FAT32 binary contains no AIR MTLB slice (precompiled GPU archive only)";
            return false;
        }
    }

    if (slice_size < 88 || le32(data + slice_off) != kMtlbMagic) {
        err = "missing MTLB magic header";
        return false;
    }

    const uint8_t *s = data + slice_off;
    out.platform = le16(s + 4);
    out.version_major = le16(s + 6);
    out.version_minor = le16(s + 8);
    out.file_type = s[10];
    out.os_id = s[11];
    out.os_major = le16(s + 12);
    out.os_minor = le16(s + 14);
    out.slice_offset = slice_off;
    out.slice_size = slice_size;

    const uint64_t declared_size = le64(s + 16);
    if (declared_size < 88 || declared_size > slice_size) {
        err = "MTLB declared file size out of bounds";
        return false;
    }

    uint64_t sec_off[4], sec_len[4];
    for (int i = 0; i < 4; ++i) {
        sec_off[i] = le64(s + 24 + i * 16);
        sec_len[i] = le64(s + 32 + i * 16);
        if (sec_off[i] > slice_size || sec_len[i] > slice_size - sec_off[i]) {
            err = "MTLB section bounds overflow";
            return false;
        }
    }

    const size_t fn_sec_off = static_cast<size_t>(sec_off[0]);
    const size_t fn_sec_len = static_cast<size_t>(sec_len[0]);
    const size_t bc_sec_off = static_cast<size_t>(sec_off[3]);
    const size_t bc_sec_len = static_cast<size_t>(sec_len[3]);

    if (!inside(fn_sec_off, 4, slice_size)) {
        err = "MTLB function count out of bounds";
        return false;
    }
    const uint32_t fn_count = le32(s + fn_sec_off);
    if (fn_count > kMaxFunctions) {
        err = "MTLB function count exceeds safety limit";
        return false;
    }

    size_t cur = fn_sec_off + 4;
    if (!inside(cur, fn_sec_len, slice_size)) {
        err = "MTLB function list section exceeds slice bounds";
        return false;
    }
    const size_t list_end = cur + fn_sec_len;

    struct PendingFn {
        MtlbFunctionEntry fn;
        bool has_hash = false;
        bool has_offt = false;
        bool has_mdsz = false;
        uint64_t mod_rel_off = 0;
        uint64_t mod_size = 0;
    };
    std::vector<PendingFn> pending;
    pending.reserve(fn_count);

    for (uint32_t i = 0; i < fn_count; ++i) {
        if (!inside(cur, 4, list_end)) {
            err = "truncated MTLB function record header";
            return false;
        }
        const uint32_t rec_size = le32(s + cur);
        if (rec_size < 8 || !inside(cur, rec_size, list_end)) {
            err = "invalid MTLB function record size";
            return false;
        }
        const size_t rec_end = cur + rec_size;
        size_t p = cur + 4;

        PendingFn entry;
        MtlbFunctionEntry &fn = entry.fn;
        bool has_name = false, has_type = false;
        bool terminated = false;

        while (p < rec_end) {
            if (!inside(p, 4, rec_end)) {
                err = "truncated MTLB tag";
                return false;
            }
            const uint32_t tag = le32(s + p);
            p += 4;
            if (tag == tag4('E', 'N', 'D', 'T')) {
                terminated = true;
                break;
            }
            if (!inside(p, 2, rec_end)) {
                err = "truncated MTLB tag length";
                return false;
            }
            const uint16_t tlen = le16(s + p);
            p += 2;
            if (!inside(p, tlen, rec_end)) {
                err = "MTLB tag payload out of bounds";
                return false;
            }
            const uint8_t *val = s + p;
            p += tlen;

            if (tag == tag4('N', 'A', 'M', 'E')) {
                size_t slen = tlen;
                while (slen > 0 && val[slen - 1] == 0) --slen;
                fn.name.assign(reinterpret_cast<const char *>(val), slen);
                has_name = !fn.name.empty();
            } else if (tag == tag4('T', 'Y', 'P', 'E')) {
                if (tlen != 1) { err = "invalid TYPE tag length"; return false; }
                fn.type = val[0];
                has_type = true;
            } else if (tag == tag4('H', 'A', 'S', 'H')) {
                if (tlen != 32) { err = "invalid HASH tag length"; return false; }
                std::memcpy(fn.sha256, val, 32);
                entry.has_hash = true;
            } else if (tag == tag4('O', 'F', 'F', 'T')) {
                if (tlen != 24) { err = "invalid OFFT tag length"; return false; }
                entry.mod_rel_off = le64(val + 16);
                entry.has_offt = true;
            } else if (tag == tag4('M', 'D', 'S', 'Z')) {
                if (tlen != 8) { err = "invalid MDSZ tag length"; return false; }
                entry.mod_size = le64(val);
                entry.has_mdsz = true;
            } else if (tag == tag4('V', 'E', 'R', 'S')) {
                if (tlen == 8) {
                    fn.air_major = le16(val + 0);
                    fn.air_minor = le16(val + 2);
                    fn.lang_major = le16(val + 4);
                    fn.lang_minor = le16(val + 6);
                }
            }
        }

        if (!terminated || !has_name || !has_type) {
            err = "malformed MTLB function record (missing ENDT/NAME/TYPE)";
            return false;
        }

        pending.push_back(std::move(entry));
        cur = rec_end;
    }

    // Legacy MTLB archives (<= v2.2, e.g. SDL3 embedded Metal shaders) omit the MDSZ tag;
    // each module spans from its OFFT bitcode offset up to the next distinct module offset
    // (or the end of the bitcode section), including 16-byte inter-module alignment padding
    // covered by the function's HASH digest.
    std::vector<uint64_t> unique_bc_offs;
    bool any_missing_mdsz = false;
    for (const auto &entry : pending) {
        if (entry.has_offt && !entry.has_mdsz) {
            any_missing_mdsz = true;
            break;
        }
    }
    if (any_missing_mdsz) {
        unique_bc_offs.reserve(pending.size());
        for (const auto &entry : pending) {
            if (entry.has_offt && (!entry.has_mdsz || entry.mod_size > 0) && entry.mod_rel_off < bc_sec_len) {
                unique_bc_offs.push_back(entry.mod_rel_off);
            }
        }
        std::sort(unique_bc_offs.begin(), unique_bc_offs.end());
        unique_bc_offs.erase(std::unique(unique_bc_offs.begin(), unique_bc_offs.end()), unique_bc_offs.end());
    }

    out.functions.reserve(fn_count);
    const uint8_t *last_verified_ptr = nullptr;
    size_t last_verified_len = 0;
    uint8_t last_verified_sha[32] = {};

    for (auto &entry : pending) {
        MtlbFunctionEntry &fn = entry.fn;
        uint64_t mod_size = entry.mod_size;
        bool has_module = false;

        if (entry.has_offt && entry.has_mdsz) {
            has_module = (mod_size > 0);
        } else if (entry.has_offt && !entry.has_mdsz) {
            if (entry.mod_rel_off > bc_sec_len) {
                err = "MTLB function bitcode offset/size out of bounds";
                return false;
            }
            if (entry.mod_rel_off < bc_sec_len) {
                auto next_it = std::upper_bound(unique_bc_offs.begin(), unique_bc_offs.end(), entry.mod_rel_off);
                const uint64_t next_off = (next_it != unique_bc_offs.end())
                                              ? *next_it
                                              : static_cast<uint64_t>(bc_sec_len);
                mod_size = next_off - entry.mod_rel_off;
                has_module = (mod_size > 0);
            }
        }

        if (has_module) {
            if (entry.mod_rel_off > bc_sec_len || mod_size > bc_sec_len - entry.mod_rel_off) {
                err = "MTLB function bitcode offset/size out of bounds";
                return false;
            }
            const uint8_t *wrapper = s + bc_sec_off + static_cast<size_t>(entry.mod_rel_off);
            const size_t wlen = static_cast<size_t>(mod_size);

            if (verify_sha256 && entry.has_hash) {
                if (wrapper == last_verified_ptr && wlen == last_verified_len) {
                    if (std::memcmp(last_verified_sha, fn.sha256, 32) != 0) {
                        err = "MTLB module SHA-256 mismatch on shared wrapper";
                        return false;
                    }
                } else {
                    uint8_t digest[32];
                    sha256_bytes(wrapper, wlen, digest);
                    if (std::memcmp(digest, fn.sha256, 32) != 0) {
                        err = "MTLB module SHA-256 verification failed for " + fn.name;
                        return false;
                    }
                    last_verified_ptr = wrapper;
                    last_verified_len = wlen;
                    std::memcpy(last_verified_sha, digest, 32);
                }
            }

            const uint8_t *bc_ptr = nullptr;
            size_t bc_len = 0;
            if (!unwrap_bitcode(wrapper, wlen, bc_ptr, bc_len, err)) {
                return false;
            }
            fn.has_bitcode = true;
            fn.wrapper_ptr = wrapper;
            fn.wrapper_size = wlen;
            fn.bitcode_ptr = bc_ptr;
            fn.bitcode_size = bc_len;
        }

        out.functions.push_back(std::move(fn));
    }

    return true;
}

void mtlb_entry_hash(const MtlbFunctionEntry &fe, uint8_t out_hash[32]) {
    bool has_hdr_hash = false;
    for (size_t i = 0; i < 32u; ++i) {
        if (fe.sha256[i] != 0u) {
            has_hdr_hash = true;
            break;
        }
    }
    if (has_hdr_hash) {
        std::memcpy(out_hash, fe.sha256, 32u);
    } else if (fe.bitcode_ptr && fe.bitcode_size > 0) {
        sha256_bytes(fe.bitcode_ptr, fe.bitcode_size, out_hash);
    } else {
        std::memset(out_hash, 0, 32u);
    }
}

const NmAirMtlbIndex *resolve_mtlb_index(const NmAirMtlbIndex *given, const uint8_t *bytes, size_t size,
                                         std::unique_ptr<NmAirMtlbIndex> &owned) {
    if (given && given->describes(bytes, size)) return given;
    auto idx = std::make_unique<NmAirMtlbIndex>();
    std::string err;
    if (!parse_mtlb(bytes, size, false, idx->arc, err)) return nullptr;
    idx->bytes = bytes;
    idx->size = size;
    const auto &fns = idx->arc.functions;
    static constexpr std::string_view kVis = ".MTL_VISIBLE_FN_REF";
    std::vector<std::pair<std::string_view, std::array<uint8_t, 32>>> entries;
    entries.reserve(fns.size());
    idx->by_name.reserve(fns.size());
    idx->by_symbol.reserve(fns.size());
    for (uint32_t i = 0; i < fns.size(); ++i) {
        const std::string_view name = fns[i].name;
        std::string_view sym = name;
        if (sym.size() > kVis.size() && sym.substr(sym.size() - kVis.size()) == kVis) sym.remove_suffix(kVis.size());
        idx->by_name.emplace(name, i);
        idx->by_symbol.emplace(sym, i);
        if (fns.size() > 1u && fns[i].has_bitcode && fns[i].bitcode_ptr && fns[i].bitcode_size > 0) {
            entries.emplace_back(sym, std::array<uint8_t, 32>{});
            mtlb_entry_hash(fns[i], entries.back().second.data());
        }
    }
    std::sort(entries.begin(), entries.end());
    std::vector<uint8_t> buf;
    buf.reserve(entries.size() * 80u);
    for (const auto &[sym, sh] : entries) {
        const uint32_t n = static_cast<uint32_t>(sym.size());
        for (int shift = 0; shift < 32; shift += 8) buf.push_back(static_cast<uint8_t>(n >> shift));
        buf.insert(buf.end(), sym.begin(), sym.end());
        buf.insert(buf.end(), sh.begin(), sh.end());
    }
    sha256_bytes(buf.data(), buf.size(), idx->digest);
    owned = std::move(idx);
    return owned.get();
}

} // namespace nm::air
