// SPDX-License-Identifier: BSD-2-Clause-Patent
// Pure C++20 codec and atomic file I/O for the cross-chip NMBA0001 Metal Binary Archive
// container and NMSB0001 synthetic stage payloads.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

inline constexpr uint8_t kNmbaMagic[8] = {'N', 'M', 'B', 'A', '0', '0', '0', '1'};
inline constexpr uint32_t kNmbaFormatVersion = 1u;
inline constexpr uint32_t kNmbaHeaderBytes = 64u;
inline constexpr uint32_t kNmbaIndexEntryBytes = 96u;
inline constexpr uint32_t kNmbaMaxEntries = 65536u;
inline constexpr uint32_t kNmbaMaxMetaBytes = 1024u;
inline constexpr size_t kNmbaMaxFileBytes = 256u * 1024u * 1024u;

#if !defined(NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC)
#if defined(NM_V2_HOST_TEST) || defined(NM_V2_NO_AIR_COMPILER) || \
    (!__has_include("air_to_nir/air_to_nir_cabi.h") && \
     !__has_include("../../cpp/air-to-nir/include/air_to_nir/air_to_nir_cabi.h")) || \
    (!__has_include("air_to_nir/air_cache_cabi.h") && \
     !__has_include("../../cpp/air-to-nir/include/air_to_nir/air_cache_cabi.h"))
#define NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC 1
#else
#define NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC 0
#endif
#endif

#if NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC
inline constexpr uint8_t kNmsbMagic[8] = {'N', 'M', 'S', 'B', '0', '0', '0', '1'};
#endif

enum NMV2BinaryArchiveEntryKind : uint32_t {
    kNMV2ArchiveEntryCompute = 1u,
    kNMV2ArchiveEntryRender  = 2u,
};

enum NMV2BinaryArchiveStageRole : uint32_t {
    kNMV2ArchiveStageCompute   = 1u,
    kNMV2ArchiveStageVertex    = 2u,
    kNMV2ArchiveStageFragment  = 3u,
    kNMV2ArchiveStageBinningVs = 4u,
};

enum NMV2BinaryArchiveStageCodec : uint32_t {
    kNMV2ArchiveCodecAirCacheNmac = 1u,
    kNMV2ArchiveCodecSynthetic    = 2u,
};

struct NMV2BinaryArchiveStageRecord {
    uint32_t role = 0u;
    uint32_t codec = 0u;
    std::array<uint8_t, 32> stage_key{};
    std::vector<uint8_t> blob;
};

struct NMV2BinaryArchiveEntry {
    std::array<uint8_t, 32> pipeline_key{};
    uint32_t chip_id = 0u;
    uint32_t compiler_abi_version = 0u;
    uint32_t entry_kind = 0u;
    std::string compiler_rev;
    std::vector<NMV2BinaryArchiveStageRecord> stages;
};

struct NMV2BinaryArchiveStore {
    std::mutex mu;
    uint32_t device_chip_id = 0u;
    uint32_t compiler_abi_version = 0u;
    std::string compiler_rev;
    std::vector<NMV2BinaryArchiveEntry> all_entries;
    std::map<std::array<uint8_t, 32>, size_t> compat_index;
};

#if NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC
struct NmbaSyntheticStageData {
    uint32_t function_type = 0u;
    uint8_t bitcode_hash[32]{};
    uint8_t fc_hash[32]{};
    std::vector<uint8_t> ir3_bytecode;
    std::vector<uint8_t> imm_words;
    int32_t consts_ubo_idx = -1;
    uint32_t constlen_vec4s = 0u;
    uint32_t instrlen_blocks = 0u;
};
#endif

void nmba_sha256_bytes(const void *data, size_t len, uint8_t out[32]);
void nmba_sha256_two_part(const void *a, size_t aLen, const void *b, size_t bLen, uint8_t out[32]);

bool nmba_serialize_entry_payload(const NMV2BinaryArchiveEntry &ent, std::vector<uint8_t> &out);
bool nmba_deserialize_entry_payload(const uint8_t *data,
                                    size_t len,
                                    uint32_t entryKind,
                                    std::string &outRev,
                                    std::vector<NMV2BinaryArchiveStageRecord> &outStages);

bool nmba_serialize_archive_bytes(const NMV2BinaryArchiveStore &storeSnapshot,
                                  const std::vector<NMV2BinaryArchiveEntry> &entries,
                                  std::vector<uint8_t> &outFile);

bool nmba_deserialize_archive_bytes(const uint8_t *raw,
                                    size_t rawSize,
                                    uint32_t deviceChipId,
                                    uint32_t expectedAbi,
                                    const std::string &expectedRev,
                                    NMV2BinaryArchiveStore &outStore,
                                    std::string *outErrMsg);

#if NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC
bool nmba_encode_synthetic_blob(const NmbaSyntheticStageData &stage,
                                uint32_t chipId,
                                std::vector<uint8_t> &outBlob);

bool nmba_decode_synthetic_blob(const std::vector<uint8_t> &blob,
                                uint32_t expectedChipId,
                                uint32_t expectedFunctionType,
                                NmbaSyntheticStageData &outStage);
#endif

const NMV2BinaryArchiveStageRecord *nmba_find_stage(const NMV2BinaryArchiveEntry &ent, uint32_t role);

// Atomic write using fixed short temp filename in the destination directory + Seatbelt-safe fsync + rename.
// Sets *outIsInternalErr=true for write/fsync/close I/O errors vs false for path/open/rename errors.
bool nmba_write_archive_file_atomic(const std::string &finalPath,
                                    const uint8_t *bytes,
                                    size_t len,
                                    std::string *outErrMsg,
                                    bool *outIsInternalErr);

// Opens and reads a regular file bounded to [kNmbaHeaderBytes, kNmbaMaxFileBytes].
bool nmba_read_archive_file_bounded(const std::string &path,
                                    std::vector<uint8_t> &outBytes,
                                    std::string *outErrMsg);
