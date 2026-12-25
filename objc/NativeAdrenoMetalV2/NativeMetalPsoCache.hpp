// SPDX-License-Identifier: BSD-2-Clause-Patent
// Turnip/Vulkan VkPipelineCache-style persistent render PSO disk cache for NativeAdrenoMetalV2.
// Persists deterministic, VA-independent VS+FS VPC linkage and pre-baked A740/A750 CP_SET_DRAW_STATE
// PM4 templates (with self-verifying CRB register-address VA relocation patching) using atomic
// temp-file + fsync + POSIX rename. Supports both sharded `<h01>/<h23>/<sha256>.nmpso` and strict
// Apple Seatbelt flat `functions<u64>.data` layouts.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#include <TargetConditionals.h>
#endif

namespace nm::pso_cache {

constexpr uint32_t kMagic = 0x50534D4Eu; // "NMSP" LE
constexpr uint32_t kFormatVersion = 1u;
constexpr uint32_t kMaxSdsWords = 512u;
constexpr size_t kMaxFileBytes = 256u * 1024u;
constexpr uint16_t kRelocUnused = 0xFFFFu;

// Adreno A6xx/A7xx PM4 constants for self-verifying VA relocation extraction & patching.
constexpr uint32_t kOpcodeContextRegBunch = 92u; // CP_CONTEXT_REG_BUNCH
constexpr uint32_t kRegSpVsBase = 0x0000a81cu;
constexpr uint32_t kRegSpVsPvtMemBase = 0x0000a81fu;
constexpr uint32_t kRegSpPsBase = 0x0000a983u;
constexpr uint32_t kRegSpPsPvtMemBase = 0x0000a986u;

enum class Status : int32_t {
    Hit = 0,
    Miss = 1,
    Stored = 2,
    ErrInvalid = -1,
    ErrIo = -2,
    ErrCorrupt = -3,
    ErrMismatch = -4,
};

enum class BinMode : uint8_t {
    None = 0,
    LegacyAppend = 1,
    A750FullVsEmptyVpc = 2,
    A750StrippedBinVs = 3,
};

enum class RelocKind : uint8_t {
    None = 0,
    Pm4CrbV1 = 1,
    HostMockV1 = 2,
};

struct Key {
    uint8_t bytes[32]{};
    char hex[65]{};
};

struct SdsRelocs {
    RelocKind kind = RelocKind::None;
    uint16_t vs_va_lo = kRelocUnused;
    uint16_t vs_va_hi = kRelocUnused;
    uint16_t vs_pvt_lo = kRelocUnused;
    uint16_t vs_pvt_hi = kRelocUnused;
    uint16_t fs_va_lo = kRelocUnused;
    uint16_t fs_va_hi = kRelocUnused;
    uint16_t fs_pvt_lo = kRelocUnused;
    uint16_t fs_pvt_hi = kRelocUnused;
};

struct LinkageRecord {
    uint8_t linked_from_air = 0u;
    uint8_t ext2_has_psize = 0u;
    uint32_t vpc_stride = 4u;
    uint32_t pos_loc = 255u;
    uint32_t psize_loc = 255u;
    uint32_t num_nonpos_var = 0u;
    uint32_t vs_out_count = 1u;
    uint32_t tpl_vs_out_reg[4]{};
    uint32_t tpl_vs_vpc_dst[4]{};

    uint32_t link_flags = 0u;
    uint32_t sp_out_reg_count = 0u;
    uint32_t sp_vpc_dst_count = 0u;
    uint32_t layer_loc = 255u;
    uint32_t viewport_loc = 255u;
    uint32_t primid_loc = 255u;
    uint32_t viewid_loc = 255u;
    uint32_t fs_fragcoord_compmask = 0u;
    uint32_t fs_face_regid = 0xFCu;
    uint32_t fs_sample_id_regid = 0xFCu;
    uint32_t fs_sample_mask_in_regid = 0xFCu;
    uint32_t fs_coord_xy_regid = 0xFCu;
    uint32_t fs_coord_zw_regid = 0xFCu;
    uint32_t fs_stencilref_regid = 0xFCu;
    uint32_t fs_ij_regid[7]{0xFCu, 0xFCu, 0xFCu, 0xFCu, 0xFCu, 0xFCu, 0xFCu};
    uint32_t vs_out_reg[16]{};
    uint32_t vs_vpc_dst[8]{};
    uint32_t vpc_interp_mode[8]{};
    uint32_t vpc_ps_repl_mode[8]{};
    uint32_t varmask[4]{};
    uint32_t ext2_clip_mask = 0u;
    uint32_t ext2_clip_dist_03_loc = 255u;
    uint32_t ext2_clip_dist_47_loc = 255u;
};

struct Record {
    uint32_t chip_id = 0u;
    LinkageRecord linkage{};

    SdsRelocs sds_relocs{};
    uint32_t sds_word_count = 0u;
    uint32_t sds_words[kMaxSdsWords]{};

    BinMode bin_mode = BinMode::None;
    SdsRelocs bin_sds_relocs{};
    uint32_t bin_sds_word_count = 0u;
    uint32_t bin_sds_words[kMaxSdsWords]{};
    uint8_t bin_vs_ir3_sha256[32]{};
    uint32_t bin_vs_dp_offset = 0u;
    uint32_t bin_vs_dp_dwords = 0u;
    uint32_t bin_vfd_attr_count = 0u;
    uint16_t bin_vfd_dst_regid[16]{};
};

namespace detail {

inline std::atomic<uint64_t> &tmp_seq() {
    static std::atomic<uint64_t> seq{1u};
    return seq;
}

inline void sha256_two_part(const uint8_t *p1, size_t n1,
                            const uint8_t *p2, size_t n2,
                            uint8_t out[32]) {
#ifdef __APPLE__
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    if (p1 && n1 > 0u) CC_SHA256_Update(&ctx, p1, static_cast<CC_LONG>(n1));
    if (p2 && n2 > 0u) CC_SHA256_Update(&ctx, p2, static_cast<CC_LONG>(n2));
    CC_SHA256_Final(out, &ctx);
#else
    // Portable FIPS 180-4 SHA-256 for non-Apple host unit tests.
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto rotr = [](uint32_t x, uint32_t r) { return (x >> r) | (x << (32u - r)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    uint8_t buf[64]{};
    size_t fill = 0u;
    uint64_t total_bits = 0u;
    auto feed = [&](const uint8_t *p, size_t n) {
        if (!p || n == 0u) return;
        total_bits += static_cast<uint64_t>(n) * 8u;
        size_t off = 0u;
        while (off < n) {
            const size_t take = std::min(n - off, 64u - fill);
            std::memcpy(buf + fill, p + off, take);
            fill += take;
            off += take;
            if (fill == 64u) {
                compress(buf);
                fill = 0u;
            }
        }
    };
    feed(p1, n1);
    feed(p2, n2);
    buf[fill++] = 0x80u;
    if (fill > 56u) {
        std::memset(buf + fill, 0, 64u - fill);
        compress(buf);
        fill = 0u;
    }
    std::memset(buf + fill, 0, 56u - fill);
    for (int i = 0; i < 8; ++i) {
        buf[56 + i] = static_cast<uint8_t>((total_bits >> ((7 - i) * 8)) & 0xFFu);
    }
    compress(buf);
    for (int i = 0; i < 8; ++i) {
        out[i * 4]     = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
#endif
}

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
inline void put_bytes(std::vector<uint8_t> &b, const void *p, size_t n) {
    if (n == 0u) return;
    const auto *s = static_cast<const uint8_t *>(p);
    b.insert(b.end(), s, s + n);
}

struct Reader {
    const uint8_t *data = nullptr;
    size_t size = 0u;
    size_t pos = 0u;
    bool need(size_t n) const { return n <= size && pos <= size - n; }
    bool get_u8(uint8_t &v) {
        if (!need(1u)) return false;
        v = data[pos++];
        return true;
    }
    bool get_u16(uint16_t &v) {
        if (!need(2u)) return false;
        v = static_cast<uint16_t>(data[pos]) | (static_cast<uint16_t>(data[pos + 1]) << 8);
        pos += 2u;
        return true;
    }
    bool get_u32(uint32_t &v) {
        if (!need(4u)) return false;
        v = static_cast<uint32_t>(data[pos]) |
            (static_cast<uint32_t>(data[pos + 1]) << 8) |
            (static_cast<uint32_t>(data[pos + 2]) << 16) |
            (static_cast<uint32_t>(data[pos + 3]) << 24);
        pos += 4u;
        return true;
    }
    bool get_bytes(void *dst, size_t n) {
        if (!need(n)) return false;
        if (n > 0u) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }
};

inline bool mkdir_p(const std::string &path, bool allow_chmod) {
    if (path.empty()) return false;
    struct stat fast_st{};
    if (::stat(path.c_str(), &fast_st) == 0) {
        return S_ISDIR(fast_st.st_mode);
    }
    std::string cur;
    size_t start = 0u;
    if (path[0] == '/') {
        cur = "/";
        start = 1u;
    }
    while (start <= path.size()) {
        size_t slash = path.find('/', start);
        if (slash == std::string::npos) slash = path.size();
        if (slash > start) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(path, start, slash - start);
            struct stat st{};
            if (::stat(cur.c_str(), &st) == 0) {
                if (!S_ISDIR(st.st_mode)) return false;
            } else if (::mkdir(cur.c_str(), 0755) == 0) {
                if (allow_chmod) {
                    struct stat dst{};
                    if (::stat(cur.c_str(), &dst) == 0 && (dst.st_mode & 0555) != 0555) {
                        (void)::chmod(cur.c_str(), 0755);
                    }
                }
            } else if (errno != EEXIST) {
                if (::stat(cur.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
            }
        }
        start = slash + 1u;
    }
    return true;
}

inline bool write_all(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0u;
    while (off < len) {
        const ssize_t n = ::write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

inline bool fsync_fd(int fd) {
#if defined(F_FULLFSYNC) && (!defined(__APPLE__) || (defined(TARGET_OS_OSX) && TARGET_OS_OSX))
    if (::fcntl(fd, F_FULLFSYNC) == 0) return true;
#endif
    return ::fsync(fd) == 0;
}

inline uint64_t key_prefix_u64(const Key &key) {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(key.bytes[i]) << (i * 8);
    }
    return v;
}

inline bool valid_key(const Key &key) {
    for (int i = 0; i < 64; ++i) {
        const char c = key.hex[i];
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return key.hex[64] == '\0';
}

inline void put_relocs(std::vector<uint8_t> &b, const SdsRelocs &r) {
    put_u16(b, r.vs_va_lo);
    put_u16(b, r.vs_va_hi);
    put_u16(b, r.vs_pvt_lo);
    put_u16(b, r.vs_pvt_hi);
    put_u16(b, r.fs_va_lo);
    put_u16(b, r.fs_va_hi);
    put_u16(b, r.fs_pvt_lo);
    put_u16(b, r.fs_pvt_hi);
}

inline bool get_relocs(Reader &rd, RelocKind kind, SdsRelocs &r) {
    r.kind = kind;
    return rd.get_u16(r.vs_va_lo) && rd.get_u16(r.vs_va_hi) &&
           rd.get_u16(r.vs_pvt_lo) && rd.get_u16(r.vs_pvt_hi) &&
           rd.get_u16(r.fs_va_lo) && rd.get_u16(r.fs_va_hi) &&
           rd.get_u16(r.fs_pvt_lo) && rd.get_u16(r.fs_pvt_hi);
}

} // namespace detail

inline void format_key_hex(Key &key) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (size_t i = 0; i < 32u; ++i) {
        key.hex[i * 2u] = kHex[(key.bytes[i] >> 4u) & 0xFu];
        key.hex[i * 2u + 1u] = kHex[key.bytes[i] & 0xFu];
    }
    key.hex[64] = '\0';
}

inline bool is_metal_sandbox_dir(const char *cache_dir) {
    return cache_dir &&
           (std::strstr(cache_dir, "/com.apple.metal/") != nullptr ||
            std::strstr(cache_dir, "/com.apple.metalfe/") != nullptr);
}

inline std::string cache_subdir_path(const char *cache_dir, const Key &key, bool metal_sandbox) {
    std::string dir(cache_dir);
    while (dir.size() > 1u && dir.back() == '/') dir.pop_back();
    if (metal_sandbox) return dir;
    dir.push_back('/');
    dir.append(key.hex, 2u);
    dir.push_back('/');
    dir.append(key.hex + 2u, 2u);
    return dir;
}

inline std::string cache_entry_path(const char *cache_dir, const Key &key, bool metal_sandbox) {
    std::string p = cache_subdir_path(cache_dir, key, metal_sandbox);
    if (metal_sandbox) {
        // Matches Apple / Chromium Seatbelt allow-metal-shader-cache regex:
        //   ^<dir>/com\.apple\.metal(fe)?/[^/]+/functions[0-9]*\.data(\.tmp)?$
        char fname[64];
        std::snprintf(fname, sizeof(fname), "/functions%llu.data",
                      static_cast<unsigned long long>(detail::key_prefix_u64(key)));
        p.append(fname);
        return p;
    }
    p.push_back('/');
    p.append(key.hex, 64u);
    p.append(".nmpso");
    return p;
}

// Walk a freshly compiled CP_SET_DRAW_STATE PM4 stream, verify every embedded shader / PVT_MEM VA
// register matches the live BO VAs, record their exact dword offsets, and zero those VA slots so
// the persisted template is 100% deterministic and process-independent.
inline bool extract_sds_template(const uint32_t *live_words,
                                 uint32_t count,
                                 bool expect_fs,
                                 uint64_t vs_va,
                                 uint64_t vs_pvt_va,
                                 uint64_t fs_va,
                                 uint64_t fs_pvt_va,
                                 uint32_t *out_template,
                                 SdsRelocs &out_relocs) {
    out_relocs = SdsRelocs{};
    if (!live_words || !out_template || count == 0u || count > kMaxSdsWords) {
        return false;
    }
    std::memcpy(out_template, live_words, static_cast<size_t>(count) * sizeof(uint32_t));

    // Deterministic Rust host-mock 4-word SDS format (used in `cargo test` / `--features host-mock`).
    if (count == 4u && live_words[0] == 0x70100001u && live_words[3] == 0x0000A740u) {
        if (live_words[1] != static_cast<uint32_t>(vs_va)) return false;
        const uint32_t exp_fs = expect_fs ? static_cast<uint32_t>(fs_va) : 0u;
        if (live_words[2] != exp_fs) return false;
        out_relocs.kind = RelocKind::HostMockV1;
        out_relocs.vs_va_lo = 1u;
        out_relocs.fs_va_lo = expect_fs ? 2u : kRelocUnused;
        out_template[1] = 0u;
        out_template[2] = 0u;
        return true;
    }

    // Real A740/A750 PM4 stream: strictly validate every PKT4 / PKT7 packet boundary and extract
    // exact CP_CONTEXT_REG_BUNCH register-value relocation offsets.
    uint32_t pos = 0u;
    while (pos < count) {
        const uint32_t hdr = live_words[pos];
        const uint32_t pkt_type = (hdr >> 28u) & 0xFu;
        if (pkt_type == 4u) {
            const uint32_t cnt = hdr & 0x7Fu;
            if (cnt == 0u || pos + 1u + cnt > count) return false;
            pos += 1u + cnt;
        } else if (pkt_type == 7u) {
            const uint32_t opcode = (hdr >> 16u) & 0x7Fu;
            const uint32_t cnt = hdr & 0x7FFFu;
            if (pos + 1u + cnt > count) return false;
            if (opcode == kOpcodeContextRegBunch) {
                if ((cnt & 1u) != 0u) return false;
                for (uint32_t j = 0u; j < cnt; j += 2u) {
                    const uint32_t reg = live_words[pos + 1u + j];
                    const uint32_t val_idx = pos + 1u + j + 1u;
                    const uint32_t val = live_words[val_idx];
                    auto bind_slot = [&](uint16_t &slot, uint32_t expected_val) -> bool {
                        if (slot != kRelocUnused || val != expected_val) return false;
                        slot = static_cast<uint16_t>(val_idx);
                        out_template[val_idx] = 0u;
                        return true;
                    };
                    if (reg == kRegSpVsBase) {
                        if (!bind_slot(out_relocs.vs_va_lo, static_cast<uint32_t>(vs_va & 0xFFFFFFFFu))) return false;
                    } else if (reg == kRegSpVsBase + 1u) {
                        if (!bind_slot(out_relocs.vs_va_hi, static_cast<uint32_t>(vs_va >> 32u))) return false;
                    } else if (reg == kRegSpVsPvtMemBase) {
                        if (!bind_slot(out_relocs.vs_pvt_lo, static_cast<uint32_t>(vs_pvt_va & 0xFFFFFFFFu))) return false;
                    } else if (reg == kRegSpVsPvtMemBase + 1u) {
                        if (!bind_slot(out_relocs.vs_pvt_hi, static_cast<uint32_t>(vs_pvt_va >> 32u))) return false;
                    } else if (reg == kRegSpPsBase) {
                        if (!expect_fs || !bind_slot(out_relocs.fs_va_lo, static_cast<uint32_t>(fs_va & 0xFFFFFFFFu))) return false;
                    } else if (reg == kRegSpPsBase + 1u) {
                        if (!expect_fs || !bind_slot(out_relocs.fs_va_hi, static_cast<uint32_t>(fs_va >> 32u))) return false;
                    } else if (reg == kRegSpPsPvtMemBase) {
                        if (!expect_fs || !bind_slot(out_relocs.fs_pvt_lo, static_cast<uint32_t>(fs_pvt_va & 0xFFFFFFFFu))) return false;
                    } else if (reg == kRegSpPsPvtMemBase + 1u) {
                        if (!expect_fs || !bind_slot(out_relocs.fs_pvt_hi, static_cast<uint32_t>(fs_pvt_va >> 32u))) return false;
                    }
                }
            }
            pos += 1u + cnt;
        } else {
            return false;
        }
    }

    if (out_relocs.vs_va_lo == kRelocUnused || out_relocs.vs_va_hi == kRelocUnused ||
        out_relocs.vs_pvt_lo == kRelocUnused || out_relocs.vs_pvt_hi == kRelocUnused) {
        return false;
    }
    if (expect_fs) {
        if (out_relocs.fs_va_lo == kRelocUnused || out_relocs.fs_va_hi == kRelocUnused ||
            out_relocs.fs_pvt_lo == kRelocUnused || out_relocs.fs_pvt_hi == kRelocUnused) {
            return false;
        }
    } else {
        if (out_relocs.fs_va_lo != kRelocUnused || out_relocs.fs_va_hi != kRelocUnused ||
            out_relocs.fs_pvt_lo != kRelocUnused || out_relocs.fs_pvt_hi != kRelocUnused) {
            return false;
        }
    }
    out_relocs.kind = RelocKind::Pm4CrbV1;
    return true;
}

// Re-materialize a live CP_SET_DRAW_STATE PM4 stream from a persisted VA-zeroed template by
// self-verifying every relocation slot's register address and patching in live BO GPU VAs.
inline bool patch_sds_template(const uint32_t *tmpl_words,
                               uint32_t count,
                               const SdsRelocs &relocs,
                               bool expect_fs,
                               uint64_t vs_va,
                               uint64_t vs_pvt_va,
                               uint64_t fs_va,
                               uint64_t fs_pvt_va,
                               uint32_t *out_live_words) {
    if (!tmpl_words || !out_live_words || count == 0u || count > kMaxSdsWords) {
        return false;
    }
    if (vs_va == 0ULL || (expect_fs && fs_va == 0ULL)) {
        return false;
    }
    std::memcpy(out_live_words, tmpl_words, static_cast<size_t>(count) * sizeof(uint32_t));

    if (relocs.kind == RelocKind::HostMockV1) {
        if (count != 4u || out_live_words[0] != 0x70100001u || out_live_words[3] != 0x0000A740u ||
            relocs.vs_va_lo != 1u || out_live_words[1] != 0u || out_live_words[2] != 0u) {
            return false;
        }
        if (expect_fs && relocs.fs_va_lo != 2u) return false;
        if (!expect_fs && relocs.fs_va_lo != kRelocUnused) return false;
        out_live_words[1] = static_cast<uint32_t>(vs_va);
        out_live_words[2] = expect_fs ? static_cast<uint32_t>(fs_va) : 0u;
        return true;
    }

    if (relocs.kind != RelocKind::Pm4CrbV1) {
        return false;
    }

    auto patch_pair = [&](uint16_t lo_idx, uint16_t hi_idx, uint32_t reg_base, uint64_t va) -> bool {
        if (lo_idx == 0u || hi_idx == 0u || lo_idx >= count || hi_idx >= count) return false;
        if (out_live_words[lo_idx - 1u] != reg_base || out_live_words[hi_idx - 1u] != reg_base + 1u) {
            return false;
        }
        if (out_live_words[lo_idx] != 0u || out_live_words[hi_idx] != 0u) return false;
        out_live_words[lo_idx] = static_cast<uint32_t>(va & 0xFFFFFFFFu);
        out_live_words[hi_idx] = static_cast<uint32_t>(va >> 32u);
        return true;
    };

    if (!patch_pair(relocs.vs_va_lo, relocs.vs_va_hi, kRegSpVsBase, vs_va)) return false;
    if (!patch_pair(relocs.vs_pvt_lo, relocs.vs_pvt_hi, kRegSpVsPvtMemBase, vs_pvt_va)) return false;
    if (expect_fs) {
        if (!patch_pair(relocs.fs_va_lo, relocs.fs_va_hi, kRegSpPsBase, fs_va)) return false;
        if (!patch_pair(relocs.fs_pvt_lo, relocs.fs_pvt_hi, kRegSpPsPvtMemBase, fs_pvt_va)) return false;
    } else {
        if (relocs.fs_va_lo != kRelocUnused || relocs.fs_va_hi != kRelocUnused ||
            relocs.fs_pvt_lo != kRelocUnused || relocs.fs_pvt_hi != kRelocUnused) {
            return false;
        }
    }
    return true;
}

inline Status store(const char *cache_dir,
                    bool metal_sandbox_naming,
                    const Key &key,
                    const char *compiler_rev,
                    const Record &rec) {
    if (!cache_dir || !cache_dir[0] || !compiler_rev || !compiler_rev[0] || !detail::valid_key(key)) {
        return Status::ErrInvalid;
    }
    if (rec.sds_word_count > kMaxSdsWords || rec.bin_sds_word_count > kMaxSdsWords ||
        rec.bin_vfd_attr_count > 16u) {
        return Status::ErrInvalid;
    }
    const size_t rev_len = std::strlen(compiler_rev);
    if (rev_len == 0u || rev_len > 1024u) {
        return Status::ErrInvalid;
    }

    std::vector<uint8_t> payload;
    payload.reserve(2048u);
    detail::put_bytes(payload, compiler_rev, rev_len);

    // Linkage fields
    const LinkageRecord &lk = rec.linkage;
    detail::put_u32(payload, lk.vpc_stride);
    detail::put_u32(payload, lk.pos_loc);
    detail::put_u32(payload, lk.psize_loc);
    detail::put_u32(payload, lk.num_nonpos_var);
    detail::put_u32(payload, lk.vs_out_count);
    for (int i = 0; i < 4; ++i) detail::put_u32(payload, lk.tpl_vs_out_reg[i]);
    for (int i = 0; i < 4; ++i) detail::put_u32(payload, lk.tpl_vs_vpc_dst[i]);
    detail::put_u32(payload, lk.link_flags);
    detail::put_u32(payload, lk.sp_out_reg_count);
    detail::put_u32(payload, lk.sp_vpc_dst_count);
    detail::put_u32(payload, lk.layer_loc);
    detail::put_u32(payload, lk.viewport_loc);
    detail::put_u32(payload, lk.primid_loc);
    detail::put_u32(payload, lk.viewid_loc);
    detail::put_u32(payload, lk.fs_fragcoord_compmask);
    detail::put_u32(payload, lk.fs_face_regid);
    detail::put_u32(payload, lk.fs_sample_id_regid);
    detail::put_u32(payload, lk.fs_sample_mask_in_regid);
    detail::put_u32(payload, lk.fs_coord_xy_regid);
    detail::put_u32(payload, lk.fs_coord_zw_regid);
    detail::put_u32(payload, lk.fs_stencilref_regid);
    for (int i = 0; i < 7; ++i) detail::put_u32(payload, lk.fs_ij_regid[i]);
    for (int i = 0; i < 16; ++i) detail::put_u32(payload, lk.vs_out_reg[i]);
    for (int i = 0; i < 8; ++i) detail::put_u32(payload, lk.vs_vpc_dst[i]);
    for (int i = 0; i < 8; ++i) detail::put_u32(payload, lk.vpc_interp_mode[i]);
    for (int i = 0; i < 8; ++i) detail::put_u32(payload, lk.vpc_ps_repl_mode[i]);
    for (int i = 0; i < 4; ++i) detail::put_u32(payload, lk.varmask[i]);
    detail::put_u32(payload, lk.ext2_clip_mask);
    detail::put_u32(payload, lk.ext2_clip_dist_03_loc);
    detail::put_u32(payload, lk.ext2_clip_dist_47_loc);

    // Primary SDS relocations + VA-zeroed words
    detail::put_relocs(payload, rec.sds_relocs);
    for (uint32_t i = 0u; i < rec.sds_word_count; ++i) {
        detail::put_u32(payload, rec.sds_words[i]);
    }

    // Binning SDS relocations + metadata + VA-zeroed words
    detail::put_relocs(payload, rec.bin_sds_relocs);
    detail::put_bytes(payload, rec.bin_vs_ir3_sha256, 32u);
    detail::put_u32(payload, rec.bin_vs_dp_offset);
    detail::put_u32(payload, rec.bin_vs_dp_dwords);
    detail::put_u32(payload, rec.bin_vfd_attr_count);
    for (int i = 0; i < 16; ++i) detail::put_u16(payload, rec.bin_vfd_dst_regid[i]);
    for (uint32_t i = 0u; i < rec.bin_sds_word_count; ++i) {
        detail::put_u32(payload, rec.bin_sds_words[i]);
    }

    if (payload.size() > kMaxFileBytes - 128u) {
        return Status::ErrInvalid;
    }

    const uint32_t flags =
        (lk.linked_from_air ? (1u << 0u) : 0u) |
        ((static_cast<uint32_t>(rec.bin_mode) & 0x7u) << 1u) |
        ((static_cast<uint32_t>(rec.sds_relocs.kind) & 0x3u) << 4u) |
        ((static_cast<uint32_t>(rec.bin_sds_relocs.kind) & 0x3u) << 6u) |
        (lk.ext2_has_psize ? (1u << 8u) : 0u);

    std::vector<uint8_t> file_buf;
    file_buf.reserve(128u + payload.size());
    detail::put_u32(file_buf, kMagic);
    detail::put_u32(file_buf, kFormatVersion);
    detail::put_u32(file_buf, rec.chip_id);
    detail::put_u32(file_buf, static_cast<uint32_t>(payload.size()));
    detail::put_u32(file_buf, static_cast<uint32_t>(rev_len));
    detail::put_u32(file_buf, rec.sds_word_count);
    detail::put_u32(file_buf, rec.bin_sds_word_count);
    detail::put_u32(file_buf, flags);
    for (int i = 0; i < 8; ++i) detail::put_u32(file_buf, 0u); // reserved[8]
    detail::put_bytes(file_buf, key.bytes, 32u);
    if (file_buf.size() != 96u) return Status::ErrInvalid;

    uint8_t file_sha[32]{};
    detail::sha256_two_part(file_buf.data(), 96u, payload.data(), payload.size(), file_sha);
    detail::put_bytes(file_buf, file_sha, 32u);
    if (file_buf.size() != 128u) return Status::ErrInvalid;
    detail::put_bytes(file_buf, payload.data(), payload.size());

    const std::string sub = cache_subdir_path(cache_dir, key, metal_sandbox_naming);
    if (!detail::mkdir_p(sub, !metal_sandbox_naming)) return Status::ErrIo;

    const std::string final_path = cache_entry_path(cache_dir, key, metal_sandbox_naming);
    std::string tmp_path;
    if (metal_sandbox_naming) {
        tmp_path = final_path + ".tmp";
    } else {
        char suffix[64];
        std::snprintf(suffix, sizeof(suffix), ".%ld.%llu.tmp",
                      static_cast<long>(::getpid()),
                      static_cast<unsigned long long>(detail::tmp_seq().fetch_add(1u, std::memory_order_relaxed)));
        tmp_path = sub + "/." + std::string(key.hex, 16u) + suffix;
    }

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0 && metal_sandbox_naming && errno == EEXIST) {
        struct stat st_tmp{};
        if (::stat(tmp_path.c_str(), &st_tmp) == 0 && (::time(nullptr) - st_tmp.st_mtime) > 30) {
            (void)::unlink(tmp_path.c_str());
            fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        } else {
            return Status::Hit;
        }
    }
    if (fd < 0) return Status::ErrIo;
    if (!metal_sandbox_naming) {
        struct stat fstb{};
        if (::fstat(fd, &fstb) == 0 && (fstb.st_mode & 0444) != 0444) {
            (void)::fchmod(fd, 0644);
        }
    }

    const bool wrote = detail::write_all(fd, file_buf.data(), file_buf.size());
    const bool synced = wrote && detail::fsync_fd(fd);
    const bool closed = (::close(fd) == 0);
    if (!synced || !closed) {
        (void)::unlink(tmp_path.c_str());
        return Status::ErrIo;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        return Status::ErrIo;
    }

    const int dfd = ::open(sub.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        (void)::close(dfd);
    }
    return Status::Stored;
}

inline Status load(const char *cache_dir,
                   bool metal_sandbox_naming,
                   uint32_t chip_id,
                   const Key &key,
                   const char *compiler_rev,
                   Record &out_rec) {
    out_rec = Record{};
    if (!cache_dir || !cache_dir[0] || !compiler_rev || !compiler_rev[0] || !detail::valid_key(key)) {
        return Status::ErrInvalid;
    }

    const std::string final_path = cache_entry_path(cache_dir, key, metal_sandbox_naming);
    const int fd = ::open(final_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return (errno == ENOENT) ? Status::Miss : Status::ErrIo;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)::close(fd);
        return Status::ErrIo;
    }
    if (st.st_size < 128 || static_cast<size_t>(st.st_size) > kMaxFileBytes) {
        (void)::close(fd);
        return Status::ErrCorrupt;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(st.st_size));
    size_t got = 0u;
    while (got < raw.size()) {
        const ssize_t n = ::read(fd, raw.data() + got, raw.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)::close(fd);
            return Status::ErrIo;
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
    (void)::close(fd);
    if (got != raw.size()) return Status::ErrCorrupt;

    detail::Reader rd{raw.data(), raw.size(), 0u};
    uint32_t magic = 0u, fmt_ver = 0u, file_chip = 0u, payload_bytes = 0u;
    uint32_t rev_len = 0u, sds_cnt = 0u, bin_sds_cnt = 0u, flags = 0u;
    uint32_t reserved[8]{};
    uint8_t file_key[32]{}, file_sha[32]{};
    bool ok = rd.get_u32(magic) && rd.get_u32(fmt_ver) && rd.get_u32(file_chip) &&
              rd.get_u32(payload_bytes) && rd.get_u32(rev_len) &&
              rd.get_u32(sds_cnt) && rd.get_u32(bin_sds_cnt) && rd.get_u32(flags);
    for (int i = 0; i < 8 && ok; ++i) ok = rd.get_u32(reserved[i]);
    ok = ok && rd.get_bytes(file_key, 32u) && rd.get_bytes(file_sha, 32u);
    if (!ok || magic != kMagic || rd.pos != 128u) return Status::ErrCorrupt;
    if (fmt_ver != kFormatVersion || file_chip != chip_id) return Status::ErrMismatch;
    if (std::memcmp(file_key, key.bytes, 32u) != 0) return Status::ErrMismatch;
    for (int i = 0; i < 8; ++i) {
        if (reserved[i] != 0u) return Status::ErrCorrupt;
    }
    if (payload_bytes != raw.size() - 128u || rev_len == 0u || rev_len > 1024u ||
        sds_cnt > kMaxSdsWords || bin_sds_cnt > kMaxSdsWords) {
        return Status::ErrCorrupt;
    }
    if ((flags & ~0x1FFu) != 0u) return Status::ErrCorrupt;

    uint8_t calc_sha[32]{};
    detail::sha256_two_part(raw.data(), 96u, raw.data() + 128u, payload_bytes, calc_sha);
    if (std::memcmp(calc_sha, file_sha, 32u) != 0) return Status::ErrCorrupt;

    std::string file_rev(rev_len, '\0');
    if (!rd.get_bytes(file_rev.data(), rev_len)) return Status::ErrCorrupt;
    if (file_rev != compiler_rev) return Status::ErrMismatch;

    const uint32_t bin_mode_raw = (flags >> 1u) & 0x7u;
    const uint32_t sds_rk_raw = (flags >> 4u) & 0x3u;
    const uint32_t bin_rk_raw = (flags >> 6u) & 0x3u;
    if (bin_mode_raw > static_cast<uint32_t>(BinMode::A750StrippedBinVs) ||
        sds_rk_raw > static_cast<uint32_t>(RelocKind::HostMockV1) ||
        bin_rk_raw > static_cast<uint32_t>(RelocKind::HostMockV1)) {
        return Status::ErrCorrupt;
    }

    Record rec{};
    rec.chip_id = file_chip;
    rec.linkage.linked_from_air = (flags & (1u << 0u)) ? 1u : 0u;
    rec.linkage.ext2_has_psize = (flags & (1u << 8u)) ? 1u : 0u;
    rec.bin_mode = static_cast<BinMode>(bin_mode_raw);
    rec.sds_word_count = sds_cnt;
    rec.bin_sds_word_count = bin_sds_cnt;

    LinkageRecord &lk = rec.linkage;
    ok = rd.get_u32(lk.vpc_stride) && rd.get_u32(lk.pos_loc) && rd.get_u32(lk.psize_loc) &&
         rd.get_u32(lk.num_nonpos_var) && rd.get_u32(lk.vs_out_count);
    for (int i = 0; i < 4 && ok; ++i) ok = rd.get_u32(lk.tpl_vs_out_reg[i]);
    for (int i = 0; i < 4 && ok; ++i) ok = rd.get_u32(lk.tpl_vs_vpc_dst[i]);
    ok = ok && rd.get_u32(lk.link_flags) && rd.get_u32(lk.sp_out_reg_count) &&
         rd.get_u32(lk.sp_vpc_dst_count) && rd.get_u32(lk.layer_loc) &&
         rd.get_u32(lk.viewport_loc) && rd.get_u32(lk.primid_loc) &&
         rd.get_u32(lk.viewid_loc) && rd.get_u32(lk.fs_fragcoord_compmask) &&
         rd.get_u32(lk.fs_face_regid) && rd.get_u32(lk.fs_sample_id_regid) &&
         rd.get_u32(lk.fs_sample_mask_in_regid) && rd.get_u32(lk.fs_coord_xy_regid) &&
         rd.get_u32(lk.fs_coord_zw_regid) && rd.get_u32(lk.fs_stencilref_regid);
    for (int i = 0; i < 7 && ok; ++i) ok = rd.get_u32(lk.fs_ij_regid[i]);
    for (int i = 0; i < 16 && ok; ++i) ok = rd.get_u32(lk.vs_out_reg[i]);
    for (int i = 0; i < 8 && ok; ++i) ok = rd.get_u32(lk.vs_vpc_dst[i]);
    for (int i = 0; i < 8 && ok; ++i) ok = rd.get_u32(lk.vpc_interp_mode[i]);
    for (int i = 0; i < 8 && ok; ++i) ok = rd.get_u32(lk.vpc_ps_repl_mode[i]);
    for (int i = 0; i < 4 && ok; ++i) ok = rd.get_u32(lk.varmask[i]);
    ok = ok && rd.get_u32(lk.ext2_clip_mask) && rd.get_u32(lk.ext2_clip_dist_03_loc) &&
         rd.get_u32(lk.ext2_clip_dist_47_loc);

    ok = ok && detail::get_relocs(rd, static_cast<RelocKind>(sds_rk_raw), rec.sds_relocs);
    for (uint32_t i = 0u; i < sds_cnt && ok; ++i) ok = rd.get_u32(rec.sds_words[i]);

    ok = ok && detail::get_relocs(rd, static_cast<RelocKind>(bin_rk_raw), rec.bin_sds_relocs);
    ok = ok && rd.get_bytes(rec.bin_vs_ir3_sha256, 32u) &&
         rd.get_u32(rec.bin_vs_dp_offset) && rd.get_u32(rec.bin_vs_dp_dwords) &&
         rd.get_u32(rec.bin_vfd_attr_count);
    for (int i = 0; i < 16 && ok; ++i) ok = rd.get_u16(rec.bin_vfd_dst_regid[i]);
    for (uint32_t i = 0u; i < bin_sds_cnt && ok; ++i) ok = rd.get_u32(rec.bin_sds_words[i]);

    if (!ok || rd.pos != raw.size() || rec.bin_vfd_attr_count > 16u) {
        return Status::ErrCorrupt;
    }

    out_rec = rec;
    return Status::Hit;
}

} // namespace nm::pso_cache
