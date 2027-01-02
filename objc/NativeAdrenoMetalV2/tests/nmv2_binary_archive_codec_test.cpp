// SPDX-License-Identifier: BSD-2-Clause-Patent
// Standalone pure-C++20 ASan/UBSan unit tests for NMV2BinaryArchiveCodec (NMBA0001 / NMSB0001).
#include "NMV2BinaryArchiveCodec.h"
#include "air_to_nir/le_codec.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kChipA740 = 0x43050a01u;
constexpr uint32_t kChipA750 = 0x43050c01u;
constexpr uint32_t kChipA830 = 0x44050001u;
constexpr uint32_t kAbiV1 = 0x00030003u;

NMV2BinaryArchiveEntry make_entry(uint8_t keyByte, uint32_t chipId, uint32_t abi,
                                  const std::string &rev, uint32_t kind, uint32_t role,
                                  const std::vector<uint8_t> &blob) {
    NMV2BinaryArchiveEntry ent{};
    ent.pipeline_key.fill(keyByte);
    ent.chip_id = chipId;
    ent.compiler_abi_version = abi;
    ent.entry_kind = kind;
    ent.compiler_rev = rev;
    NMV2BinaryArchiveStageRecord rec{};
    rec.role = role;
    rec.codec = kNMV2ArchiveCodecAirCacheNmac;
    rec.stage_key.fill(static_cast<uint8_t>(keyByte ^ 0x5Au));
    rec.blob = blob;
    ent.stages.push_back(std::move(rec));
    return ent;
}

void resign_nmba_file(std::vector<uint8_t> &file) {
    assert(file.size() >= kNmbaHeaderBytes);
    uint8_t sha[32]{};
    nmba_sha256_two_part(file.data(), 32u, file.data() + kNmbaHeaderBytes, file.size() - kNmbaHeaderBytes, sha);
    std::memcpy(file.data() + 32u, sha, 32u);
}

} // namespace

int main() {
    // 1. Empty archive roundtrip & target validation.
    {
        NMV2BinaryArchiveStore src{};
        src.device_chip_id = kChipA740;
        src.compiler_abi_version = kAbiV1;
        src.compiler_rev = "air-rev-test";
        std::vector<uint8_t> bytes;
        assert(nmba_serialize_archive_bytes(src, src.all_entries, bytes));
        assert(bytes.size() >= kNmbaHeaderBytes);

        NMV2BinaryArchiveStore dst{};
        std::string err;
        assert(nmba_deserialize_archive_bytes(bytes.data(), bytes.size(), kChipA740, kAbiV1, "air-rev-test", dst, &err));
        assert(dst.all_entries.empty() && dst.compat_index.empty());

        // Reject empty archive on wrong chip/ABI/rev.
        assert(!nmba_deserialize_archive_bytes(bytes.data(), bytes.size(), kChipA750, kAbiV1, "air-rev-test", dst, &err));
        assert(!nmba_deserialize_archive_bytes(bytes.data(), bytes.size(), kChipA740, kAbiV1 + 1u, "air-rev-test", dst, &err));
        assert(!nmba_deserialize_archive_bytes(bytes.data(), bytes.size(), kChipA740, kAbiV1, "air-rev-other", dst, &err));

        // Audit F-02: Reject validly-signed empty archive with trailing payload bytes.
        std::vector<uint8_t> emptyJunk = bytes;
        const uint8_t junk[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        emptyJunk.insert(emptyJunk.end(), junk, junk + sizeof(junk));
        resign_nmba_file(emptyJunk);
        assert(!nmba_deserialize_archive_bytes(emptyJunk.data(), emptyJunk.size(), kChipA740, kAbiV1, "air-rev-test", dst, &err));
    }

    // 2. Multi-chip archive roundtrip, isolation, corruption, truncation, and Audit F-02 anti-aliasing.
    {
        NMV2BinaryArchiveStore src{};
        src.device_chip_id = kChipA740;
        src.compiler_abi_version = kAbiV1;
        src.compiler_rev = "air-rev-test";
        src.all_entries.push_back(make_entry(0x11u, kChipA740, kAbiV1, "air-rev-test",
                                             kNMV2ArchiveEntryCompute, kNMV2ArchiveStageCompute,
                                             {0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02}));
        src.all_entries.push_back(make_entry(0x22u, kChipA750, kAbiV1, "air-rev-test",
                                             kNMV2ArchiveEntryCompute, kNMV2ArchiveStageCompute,
                                             {0xCA, 0xFE, 0xBA, 0xBE, 0x03, 0x04}));

        std::vector<uint8_t> bytes;
        assert(nmba_serialize_archive_bytes(src, src.all_entries, bytes));

        // Load on A740: sees both in all_entries (preserving foreign entries) and ONLY A740 in compat_index.
        NMV2BinaryArchiveStore on740{};
        std::string err;
        assert(nmba_deserialize_archive_bytes(bytes.data(), bytes.size(), kChipA740, kAbiV1, "air-rev-test", on740, &err));
        assert(on740.all_entries.size() == 2u);
        assert(on740.compat_index.size() == 1u);
        std::array<uint8_t, 32> key740{};
        key740.fill(0x11u);
        assert(on740.compat_index.count(key740) == 1u);
        const auto &e740 = on740.all_entries[on740.compat_index[key740]];
        assert(nmba_find_stage(e740, kNMV2ArchiveStageCompute) != nullptr);
        assert(nmba_find_stage(e740, kNMV2ArchiveStageVertex) == nullptr);

        // Load on A750: sees ONLY A750 in compat_index.
        NMV2BinaryArchiveStore on750{};
        assert(nmba_deserialize_archive_bytes(bytes.data(), bytes.size(), kChipA750, kAbiV1, "air-rev-test", on750, &err));
        assert(on750.all_entries.size() == 2u && on750.compat_index.size() == 1u);

        // Load on A830: 0 compatible entries -> strictly rejected.
        NMV2BinaryArchiveStore on830{};
        assert(!nmba_deserialize_archive_bytes(bytes.data(), bytes.size(), kChipA830, kAbiV1, "air-rev-test", on830, &err));

        // Truncation, bit-flip, and Apple MTLB magic rejection.
        assert(!nmba_deserialize_archive_bytes(bytes.data(), bytes.size() - 1u, kChipA740, kAbiV1, "air-rev-test", on740, &err));
        std::vector<uint8_t> flipped = bytes;
        flipped.back() ^= 0x01u;
        assert(!nmba_deserialize_archive_bytes(flipped.data(), flipped.size(), kChipA740, kAbiV1, "air-rev-test", on740, &err));
        const uint8_t mtlb[72] = {'M', 'T', 'L', 'B', 1, 0, 0, 0};
        assert(!nmba_deserialize_archive_bytes(mtlb, sizeof(mtlb), kChipA740, kAbiV1, "air-rev-test", on740, &err));

        // Stage-combination validation matrix: accept all legal layouts, reject all illegal layouts.
        {
            struct RawStageSpec {
                uint32_t role;
                uint32_t codec;
                std::vector<uint8_t> blob;
            };
            auto build_raw_payload = [](const std::string &rev,
                                        const std::vector<RawStageSpec> &stages) -> std::vector<uint8_t> {
                std::vector<uint8_t> out;
                nm::le::put_lstr(out, rev);
                nm::le::put_u32(out, static_cast<uint32_t>(stages.size()));
                for (size_t i = 0; i < stages.size(); ++i) {
                    nm::le::put_u32(out, stages[i].role);
                    nm::le::put_u32(out, stages[i].codec);
                    std::array<uint8_t, 32> sk{};
                    sk.fill(static_cast<uint8_t>(0x10u + i));
                    nm::le::put_bytes(out, sk.data(), sk.size());
                    nm::le::put_u32(out, static_cast<uint32_t>(stages[i].blob.size()));
                    if (!stages[i].blob.empty()) {
                        nm::le::put_bytes(out, stages[i].blob.data(), stages[i].blob.size());
                    }
                }
                return out;
            };
            auto check_payload = [&](uint32_t entryKind,
                                     const std::vector<RawStageSpec> &stages,
                                     bool expectOk) {
                const auto raw = build_raw_payload("air-rev-test", stages);
                std::string outRev;
                std::vector<NMV2BinaryArchiveStageRecord> outStages;
                const bool ok = nmba_deserialize_entry_payload(
                    raw.data(), raw.size(), entryKind, outRev, outStages);
                assert(ok == expectOk);
                if (expectOk) {
                    assert(outRev == "air-rev-test" && outStages.size() == stages.size());
                }
            };
            const RawStageSpec stC{kNMV2ArchiveStageCompute, kNMV2ArchiveCodecAirCacheNmac, {1, 2, 3, 4}};
            const RawStageSpec stV{kNMV2ArchiveStageVertex, kNMV2ArchiveCodecAirCacheNmac, {5, 6, 7, 8}};
            const RawStageSpec stF{kNMV2ArchiveStageFragment, kNMV2ArchiveCodecAirCacheNmac, {9, 10, 11, 12}};
            const RawStageSpec stB{kNMV2ArchiveStageBinningVs, kNMV2ArchiveCodecAirCacheNmac, {13, 14, 15, 16}};

            // Legal combinations: Compute(C) and Render(V, V+F, V+Bin, V+F+Bin).
            check_payload(kNMV2ArchiveEntryCompute, {stC}, true);
            check_payload(kNMV2ArchiveEntryRender, {stV}, true);
            check_payload(kNMV2ArchiveEntryRender, {stV, stF}, true);
            check_payload(kNMV2ArchiveEntryRender, {stV, stB}, true);
            check_payload(kNMV2ArchiveEntryRender, {stV, stF, stB}, true);

            // Illegal: 0 stages.
            check_payload(kNMV2ArchiveEntryCompute, {}, false);
            check_payload(kNMV2ArchiveEntryRender, {}, false);
            // Illegal Compute combinations: wrong role, duplicate role, >1 stage.
            check_payload(kNMV2ArchiveEntryCompute, {stV}, false);
            check_payload(kNMV2ArchiveEntryCompute, {stF}, false);
            check_payload(kNMV2ArchiveEntryCompute, {stB}, false);
            check_payload(kNMV2ArchiveEntryCompute, {stC, stC}, false);
            check_payload(kNMV2ArchiveEntryCompute, {stC, stV}, false);
            // Illegal Render combinations: missing Vertex, Compute mixed in, duplicates, >3 stages.
            check_payload(kNMV2ArchiveEntryRender, {stF}, false);
            check_payload(kNMV2ArchiveEntryRender, {stB}, false);
            check_payload(kNMV2ArchiveEntryRender, {stF, stB}, false);
            check_payload(kNMV2ArchiveEntryRender, {stC}, false);
            check_payload(kNMV2ArchiveEntryRender, {stV, stC}, false);
            check_payload(kNMV2ArchiveEntryRender, {stV, stF, stC}, false);
            check_payload(kNMV2ArchiveEntryRender, {stV, stV}, false);
            check_payload(kNMV2ArchiveEntryRender, {stV, stF, stF}, false);
            check_payload(kNMV2ArchiveEntryRender, {stV, stB, stB}, false);
            check_payload(kNMV2ArchiveEntryRender, {stV, stF, stB, stC}, false);
            // Illegal unknown role / unknown codec / unknown entryKind / empty blob / trailing byte.
            check_payload(kNMV2ArchiveEntryCompute, {{0u, kNMV2ArchiveCodecAirCacheNmac, {1, 2}}}, false);
            check_payload(kNMV2ArchiveEntryRender, {{99u, kNMV2ArchiveCodecAirCacheNmac, {1, 2}}}, false);
            check_payload(kNMV2ArchiveEntryCompute, {{kNMV2ArchiveStageCompute, 0u, {1, 2}}}, false);
            check_payload(kNMV2ArchiveEntryRender, {{kNMV2ArchiveStageVertex, 99u, {1, 2}}}, false);
            check_payload(0u, {stC}, false);
            check_payload(99u, {stV}, false);
            check_payload(kNMV2ArchiveEntryCompute, {{kNMV2ArchiveStageCompute, kNMV2ArchiveCodecAirCacheNmac, {}}}, false);
            {
                auto rawTrail = build_raw_payload("air-rev-test", {stC});
                rawTrail.push_back(0xAAu);
                std::string outRev;
                std::vector<NMV2BinaryArchiveStageRecord> outStages;
                assert(!nmba_deserialize_entry_payload(
                    rawTrail.data(), rawTrail.size(), kNMV2ArchiveEntryCompute, outRev, outStages));
            }
        }

        // Audit F-02: Validly SHA-256 signed overlapping/aliased (pOff, pLen) index entries MUST be rejected!
        NMV2BinaryArchiveStore oneSrc{};
        oneSrc.device_chip_id = kChipA740;
        oneSrc.compiler_abi_version = kAbiV1;
        oneSrc.compiler_rev = "air-rev-test";
        oneSrc.all_entries.push_back(make_entry(0x33u, kChipA740, kAbiV1, "air-rev-test",
                                                kNMV2ArchiveEntryCompute, kNMV2ArchiveStageCompute,
                                                {1, 2, 3, 4, 5, 6, 7, 8}));
        std::vector<uint8_t> oneBytes;
        assert(nmba_serialize_archive_bytes(oneSrc, oneSrc.all_entries, oneBytes));
        uint32_t metaBytes = 0u;
        std::memcpy(&metaBytes, oneBytes.data() + 28u, 4u);
        const size_t idxOff = kNmbaHeaderBytes + metaBytes;
        const size_t payOff = idxOff + kNmbaIndexEntryBytes;
        const size_t payLen = oneBytes.size() - payOff;

        std::vector<uint8_t> aliased;
        aliased.insert(aliased.end(), oneBytes.begin(), oneBytes.begin() + static_cast<ptrdiff_t>(idxOff));
        aliased.insert(aliased.end(), oneBytes.begin() + static_cast<ptrdiff_t>(idxOff),
                       oneBytes.begin() + static_cast<ptrdiff_t>(payOff));
        std::vector<uint8_t> dupIdx(oneBytes.begin() + static_cast<ptrdiff_t>(idxOff),
                                    oneBytes.begin() + static_cast<ptrdiff_t>(payOff));
        dupIdx[0] ^= 0xFFu; // distinct pipeline key, SAME pOff=0, pLen=payLen
        aliased.insert(aliased.end(), dupIdx.begin(), dupIdx.end());
        aliased.insert(aliased.end(), oneBytes.begin() + static_cast<ptrdiff_t>(payOff), oneBytes.end());
        const uint32_t two = 2u;
        std::memcpy(aliased.data() + 24u, &two, 4u);
        resign_nmba_file(aliased);
        assert(!nmba_deserialize_archive_bytes(aliased.data(), aliased.size(), kChipA740, kAbiV1, "air-rev-test", on740, &err));
        assert(payLen > 0u);
    }

    // 3. Audit F-05: NMSB0001 synthetic stage codec roundtrip + chip_id & fnType rejection.
    {
        NmbaSyntheticStageData s{};
        s.function_type = 3u; // kernel
        std::memset(s.bitcode_hash, 0xAA, 32u);
        std::memset(s.fc_hash, 0xBB, 32u);
        s.ir3_bytecode = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03};
        s.imm_words = {1, 2, 3, 4};
        s.consts_ubo_idx = -1;
        s.constlen_vec4s = 8u;
        s.instrlen_blocks = 2u;

        std::vector<uint8_t> blob;
        assert(nmba_encode_synthetic_blob(s, kChipA740, blob));

        NmbaSyntheticStageData out{};
        assert(nmba_decode_synthetic_blob(blob, kChipA740, 3u, out));
        assert(out.ir3_bytecode == s.ir3_bytecode && out.imm_words == s.imm_words &&
               out.consts_ubo_idx == -1 && out.constlen_vec4s == 8u && out.instrlen_blocks == 2u);
        // Wrong chip_id rejected.
        assert(!nmba_decode_synthetic_blob(blob, kChipA750, 3u, out));
        // Audit F-05: Wrong fnType rejected even with valid SHA-256.
        assert(!nmba_decode_synthetic_blob(blob, kChipA740, 2u, out));
    }

    // 4. Audit F-06: Atomic file write with 240-byte long filename + bounded read + no .tmp residue.
    {
        const fs::path tmpDir = fs::temp_directory_path() / ("nmba-codec-test-" + std::to_string(::getpid()));
        fs::create_directories(tmpDir);
        NMV2BinaryArchiveStore src{};
        src.device_chip_id = kChipA830;
        src.compiler_abi_version = kAbiV1;
        src.compiler_rev = "air-rev-test";
        src.all_entries.push_back(make_entry(0x77u, kChipA830, kAbiV1, "air-rev-test",
                                             kNMV2ArchiveEntryRender, kNMV2ArchiveStageVertex,
                                             {0x10, 0x20, 0x30, 0x40}));
        std::vector<uint8_t> fileBytes;
        assert(nmba_serialize_archive_bytes(src, src.all_entries, fileBytes));

        const std::string longName = std::string(235, 'x') + ".nmba";
        const fs::path target = tmpDir / longName;
        std::string err;
        bool isInternal = false;
        assert(nmba_write_archive_file_atomic(target.string(), fileBytes.data(), fileBytes.size(), &err, &isInternal));

        std::vector<uint8_t> readBack;
        assert(nmba_read_archive_file_bounded(target.string(), readBack, &err));
        assert(readBack == fileBytes);

        // Directory is not a regular file -> rejected cleanly.
        assert(!nmba_read_archive_file_bounded(tmpDir.string(), readBack, &err));

        // Symlinked archive file -> rejected cleanly by O_NOFOLLOW.
        const fs::path symTarget = tmpDir / "symlink.nmba";
        fs::create_symlink(target, symTarget);
        assert(!nmba_read_archive_file_bounded(symTarget.string(), readBack, &err));
        fs::remove(symTarget);

        // Verify zero leftover .tmp files.
        for (const auto &entry : fs::directory_iterator(tmpDir)) {
            const std::string name = entry.path().filename().string();
            assert(name.size() < 4 || name.substr(name.size() - 4) != ".tmp");
        }
        fs::remove_all(tmpDir);
    }

    std::printf("PASS: nmv2_binary_archive_codec_test (NMBA0001/NMSB0001 roundtrip, multi-chip, F-02 anti-aliasing, F-05 fnType, F-06 long-name atomic I/O, ASan/UBSan clean)\n");
    return 0;
}
