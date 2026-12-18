// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nm::air {

struct MtlbFunctionEntry {
    std::string name;
    uint8_t type = 0; // 0=vertex, 1=fragment, 2=kernel, 3=unqual, 4=visible, 5=extern, 6=inter, 7=mesh, 8=obj
    uint16_t air_major = 0;
    uint16_t air_minor = 0;
    uint16_t lang_major = 0;
    uint16_t lang_minor = 0;
    uint8_t sha256[32] = {};
    bool has_bitcode = false;
    const uint8_t *wrapper_ptr = nullptr;
    size_t wrapper_size = 0;
    const uint8_t *bitcode_ptr = nullptr;
    size_t bitcode_size = 0;
};

struct MtlbArchive {
    uint16_t platform = 0;
    uint16_t version_major = 0;
    uint16_t version_minor = 0;
    uint8_t file_type = 0;
    uint8_t os_id = 0;
    uint16_t os_major = 0;
    uint16_t os_minor = 0;
    size_t slice_offset = 0;
    size_t slice_size = 0;
    std::vector<MtlbFunctionEntry> functions;

    const MtlbFunctionEntry *find_function(const std::string &name) const;
};

// Self-contained FIPS 180-4 SHA-256 (CommonCrypto hardware-accelerated on Apple; software fallback elsewhere).
void sha256_bytes(const uint8_t *data, size_t len, uint8_t out[32]);

// Two-part streaming SHA-256 (p1[0..l1) || p2[0..l2)) without temporary concatenation copies.
bool sha256_bytes_two_part(const uint8_t *p1, size_t l1,
                           const uint8_t *p2, size_t l2,
                           uint8_t out[32]);

// Parses a direct MTLB or universal FAT32 (0xcafebabe) Metal library container.
// For FAT32 containers, selects the highest-version AIR MTLB slice (ignoring AGX Mach-O slices).
// Input buffer must stay alive for the lifetime of pointers in `out`.
bool parse_mtlb(const uint8_t *data, size_t size, bool verify_sha256,
                MtlbArchive &out, std::string &err);

// Unwraps either a 20-byte LLVM bitcode wrapper (0x0b17c0de) or raw LLVM bitstream (BC 0xc0 0xde).
bool unwrap_bitcode(const uint8_t *data, size_t size,
                    const uint8_t *&bc_ptr, size_t &bc_size,
                    std::string &err);

} // namespace nm::air
