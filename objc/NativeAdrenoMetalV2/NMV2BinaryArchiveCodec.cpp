// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "NMV2BinaryArchiveCodec.h"

#if __has_include("air_to_nir/le_codec.hpp")
#include "air_to_nir/le_codec.hpp"
#else
#include "../../cpp/air-to-nir/include/air_to_nir/le_codec.hpp"
#endif

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#include <TargetConditionals.h>
#else
#if __has_include("air_to_nir/mtlb_parser.hpp")
#include "air_to_nir/mtlb_parser.hpp"
#else
#include "../../cpp/air-to-nir/include/air_to_nir/mtlb_parser.hpp"
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

std::atomic<uint64_t> g_nmba_tmp_seq{1};

bool nmba_write_all_fd(int fd, const uint8_t *buf, size_t len) {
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

bool nmba_fsync_seatbelt_safe(int fd) {
#if defined(F_FULLFSYNC) && (!defined(__APPLE__) || (defined(TARGET_OS_OSX) && TARGET_OS_OSX))
    if (::fcntl(fd, F_FULLFSYNC) == 0) return true;
#endif
    if (::fsync(fd) == 0) return true;
    const int err = errno;
    return (err == EPERM || err == EACCES || err == ENOTSUP || err == EINVAL || err == EROFS);
}

} // namespace

void nmba_sha256_bytes(const void *data, size_t len, uint8_t out[32]) {
#if defined(__APPLE__)
    nmba_sha256_two_part(data, len, nullptr, 0u, out);
#else
    nm::air::sha256_bytes(static_cast<const uint8_t *>(data), len, out);
#endif
}

void nmba_sha256_two_part(const void *a, size_t aLen, const void *b, size_t bLen, uint8_t out[32]) {
#if defined(__APPLE__)
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    auto feed = [&](const uint8_t *p, size_t rem) {
        while (rem > 0u) {
            const size_t chunk = (rem > 0x40000000u) ? 0x40000000u : rem;
            CC_SHA256_Update(&ctx, p, static_cast<CC_LONG>(chunk));
            p += chunk;
            rem -= chunk;
        }
    };
    feed(static_cast<const uint8_t *>(a), aLen);
    feed(static_cast<const uint8_t *>(b), bLen);
    CC_SHA256_Final(out, &ctx);
#else
    (void)nm::air::sha256_bytes_two_part(
        static_cast<const uint8_t *>(a), aLen,
        static_cast<const uint8_t *>(b), bLen, out);
#endif
}

bool nmba_serialize_entry_payload(const NMV2BinaryArchiveEntry &ent, std::vector<uint8_t> &out) {
    out.clear();
    if (ent.compiler_rev.size() > 256u || ent.stages.empty() || ent.stages.size() > 4u) return false;
    nm::le::put_lstr(out, ent.compiler_rev);
    nm::le::put_u32(out, static_cast<uint32_t>(ent.stages.size()));
    for (const auto &st : ent.stages) {
        if (st.blob.empty() || st.blob.size() > (64u * 1024u * 1024u)) return false;
        nm::le::put_u32(out, st.role);
        nm::le::put_u32(out, st.codec);
        nm::le::put_bytes(out, st.stage_key.data(), 32u);
        nm::le::put_u32(out, static_cast<uint32_t>(st.blob.size()));
        nm::le::put_bytes(out, st.blob.data(), st.blob.size());
    }
    return true;
}

bool nmba_deserialize_entry_payload(const uint8_t *data,
                                    size_t len,
                                    uint32_t entryKind,
                                    std::string &outRev,
                                    std::vector<NMV2BinaryArchiveStageRecord> &outStages) {
    nm::le::Reader rd{data, len, 0u};
    if (!rd.get_lstr(outRev, 256u)) return false;
    uint32_t stageCount = 0u;
    if (!rd.get_u32(stageCount)) return false;
    if (entryKind == kNMV2ArchiveEntryCompute) {
        if (stageCount != 1u) return false;
    } else if (entryKind == kNMV2ArchiveEntryRender) {
        if (stageCount < 1u || stageCount > 3u) return false;
    } else {
        return false;
    }
    outStages.clear();
    outStages.reserve(stageCount);
    uint32_t seenRoleMask = 0u;
    for (uint32_t i = 0u; i < stageCount; ++i) {
        NMV2BinaryArchiveStageRecord rec{};
        uint32_t blobLen = 0u;
        if (!rd.get_u32(rec.role) || !rd.get_u32(rec.codec) ||
            !rd.get_bytes(rec.stage_key.data(), 32u) || !rd.get_u32(blobLen)) {
            return false;
        }
        if (rec.role < kNMV2ArchiveStageCompute || rec.role > kNMV2ArchiveStageBinningVs) return false;
        if (rec.codec != kNMV2ArchiveCodecAirCacheNmac && rec.codec != kNMV2ArchiveCodecSynthetic) return false;
        const uint32_t rbit = (1u << rec.role);
        if ((seenRoleMask & rbit) != 0u) return false;
        seenRoleMask |= rbit;
        if (blobLen == 0u || blobLen > (64u * 1024u * 1024u) || !rd.need(blobLen)) return false;
        rec.blob.resize(blobLen);
        if (!rd.get_bytes(rec.blob.data(), blobLen)) return false;
        outStages.push_back(std::move(rec));
    }
    if (rd.pos != len) return false;
    if (entryKind == kNMV2ArchiveEntryCompute) {
        return seenRoleMask == (1u << kNMV2ArchiveStageCompute);
    }
    constexpr uint32_t kRenderAllowedMask =
        (1u << kNMV2ArchiveStageVertex) |
        (1u << kNMV2ArchiveStageFragment) |
        (1u << kNMV2ArchiveStageBinningVs);
    return ((seenRoleMask & (1u << kNMV2ArchiveStageVertex)) != 0u) &&
           ((seenRoleMask & ~kRenderAllowedMask) == 0u);
}

bool nmba_serialize_archive_bytes(const NMV2BinaryArchiveStore &storeSnapshot,
                                  const std::vector<NMV2BinaryArchiveEntry> &entries,
                                  std::vector<uint8_t> &outFile) {
    outFile.clear();
    if (entries.size() > kNmbaMaxEntries) return false;
    if (storeSnapshot.compiler_rev.size() > 256u) return false;

    // Sort deterministically by (chip_id, compiler_abi_version, entry_kind, pipeline_key).
    std::vector<const NMV2BinaryArchiveEntry *> sorted;
    sorted.reserve(entries.size());
    for (const auto &e : entries) sorted.push_back(&e);
    std::sort(sorted.begin(), sorted.end(), [](const NMV2BinaryArchiveEntry *a, const NMV2BinaryArchiveEntry *b) {
        if (a->chip_id != b->chip_id) return a->chip_id < b->chip_id;
        if (a->compiler_abi_version != b->compiler_abi_version) return a->compiler_abi_version < b->compiler_abi_version;
        if (a->entry_kind != b->entry_kind) return a->entry_kind < b->entry_kind;
        return a->pipeline_key < b->pipeline_key;
    });

    uint32_t primaryChip = storeSnapshot.device_chip_id;
    uint32_t primaryAbi = storeSnapshot.compiler_abi_version;
    if (!sorted.empty()) {
        primaryChip = sorted[0]->chip_id;
        primaryAbi = sorted[0]->compiler_abi_version;
        for (const auto *e : sorted) {
            if (e->chip_id != primaryChip) primaryChip = 0u;
            if (e->compiler_abi_version != primaryAbi) primaryAbi = 0u;
        }
    }

    std::vector<uint8_t> metaBuf;
    nm::le::put_lstr(metaBuf, storeSnapshot.compiler_rev);
    if (metaBuf.size() > kNmbaMaxMetaBytes) return false;

    std::vector<uint8_t> indexBuf;
    indexBuf.reserve(sorted.size() * kNmbaIndexEntryBytes);
    std::vector<uint8_t> payloadSection;
    std::vector<uint8_t> entPayload;

    for (const auto *e : sorted) {
        if (!nmba_serialize_entry_payload(*e, entPayload)) return false;
        const uint64_t off = static_cast<uint64_t>(payloadSection.size());
        const uint64_t len = static_cast<uint64_t>(entPayload.size());
        if (off + len > kNmbaMaxFileBytes) return false;
        uint8_t psha[32]{};
        nmba_sha256_bytes(entPayload.data(), entPayload.size(), psha);

        nm::le::put_bytes(indexBuf, e->pipeline_key.data(), 32u);
        nm::le::put_u32(indexBuf, e->chip_id);
        nm::le::put_u32(indexBuf, e->compiler_abi_version);
        nm::le::put_u32(indexBuf, e->entry_kind);
        nm::le::put_u32(indexBuf, 0u); // reserved0
        nm::le::put_u64(indexBuf, off);
        nm::le::put_u64(indexBuf, len);
        nm::le::put_bytes(indexBuf, psha, 32u);

        nm::le::put_bytes(payloadSection, entPayload.data(), entPayload.size());
    }

    const size_t bodySize = metaBuf.size() + indexBuf.size() + payloadSection.size();
    if (bodySize > kNmbaMaxFileBytes - kNmbaHeaderBytes) return false;

    outFile.reserve(kNmbaHeaderBytes + bodySize);
    nm::le::put_bytes(outFile, kNmbaMagic, 8u);
    nm::le::put_u32(outFile, kNmbaFormatVersion);
    nm::le::put_u32(outFile, kNmbaHeaderBytes);
    nm::le::put_u32(outFile, primaryChip);
    nm::le::put_u32(outFile, primaryAbi);
    nm::le::put_u32(outFile, static_cast<uint32_t>(sorted.size()));
    nm::le::put_u32(outFile, static_cast<uint32_t>(metaBuf.size()));
    const size_t shaOffset = outFile.size(); // 32
    uint8_t zeroSha[32]{};
    nm::le::put_bytes(outFile, zeroSha, 32u);
    if (outFile.size() != kNmbaHeaderBytes) return false;

    nm::le::put_bytes(outFile, metaBuf.data(), metaBuf.size());
    nm::le::put_bytes(outFile, indexBuf.data(), indexBuf.size());
    nm::le::put_bytes(outFile, payloadSection.data(), payloadSection.size());

    uint8_t fileSha[32]{};
    nmba_sha256_two_part(outFile.data(), shaOffset,
                         outFile.data() + kNmbaHeaderBytes, outFile.size() - kNmbaHeaderBytes,
                         fileSha);
    std::memcpy(outFile.data() + shaOffset, fileSha, 32u);
    return true;
}

bool nmba_deserialize_archive_bytes(const uint8_t *raw,
                                    size_t rawSize,
                                    uint32_t deviceChipId,
                                    uint32_t expectedAbi,
                                    const std::string &expectedRev,
                                    NMV2BinaryArchiveStore &outStore,
                                    std::string *outErrMsg) {
    auto fail = [&](const std::string &msg) -> bool {
        if (outErrMsg) *outErrMsg = msg;
        return false;
    };
    if (!raw || rawSize < kNmbaHeaderBytes || rawSize > kNmbaMaxFileBytes) {
        return fail("binary archive file is truncated or exceeds size limit");
    }
    if (std::memcmp(raw, kNmbaMagic, 8u) != 0) {
        return fail("binary archive has invalid magic (not a NativeMetal NMBA archive)");
    }
    nm::le::Reader rd{raw, rawSize, 8u};
    uint32_t fmtVer = 0u, hdrSize = 0u, primaryChip = 0u, primaryAbi = 0u, entryCount = 0u, metaBytes = 0u;
    uint8_t fileSha[32]{};
    if (!(rd.get_u32(fmtVer) && rd.get_u32(hdrSize) && rd.get_u32(primaryChip) &&
          rd.get_u32(primaryAbi) && rd.get_u32(entryCount) && rd.get_u32(metaBytes) &&
          rd.get_bytes(fileSha, 32u))) {
        return fail("binary archive header is truncated");
    }
    if (fmtVer != kNmbaFormatVersion || hdrSize != kNmbaHeaderBytes || rd.pos != kNmbaHeaderBytes) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "unsupported binary archive format version %u", fmtVer);
        return fail(buf);
    }
    if (entryCount > kNmbaMaxEntries || metaBytes > kNmbaMaxMetaBytes ||
        static_cast<size_t>(metaBytes) > rawSize - kNmbaHeaderBytes) {
        return fail("binary archive header counts or metadata size invalid");
    }

    uint8_t calcFileSha[32]{};
    nmba_sha256_two_part(raw, 32u, raw + kNmbaHeaderBytes, rawSize - kNmbaHeaderBytes, calcFileSha);
    if (std::memcmp(calcFileSha, fileSha, 32u) != 0) {
        return fail("binary archive SHA-256 integrity verification failed");
    }

    nm::le::Reader metaRd{raw + kNmbaHeaderBytes, metaBytes, 0u};
    std::string headerRev;
    if (!metaRd.get_lstr(headerRev, 256u) || metaRd.pos != metaBytes) {
        return fail("binary archive metadata section is malformed");
    }

    const uint64_t indexStart = static_cast<uint64_t>(kNmbaHeaderBytes) + static_cast<uint64_t>(metaBytes);
    const uint64_t indexBytes = static_cast<uint64_t>(entryCount) * static_cast<uint64_t>(kNmbaIndexEntryBytes);
    if (indexBytes > static_cast<uint64_t>(rawSize) - indexStart) {
        return fail("binary archive index table exceeds file bounds");
    }
    const size_t payloadStart = static_cast<size_t>(indexStart + indexBytes);
    const size_t payloadTotal = rawSize - payloadStart;

    outStore.device_chip_id = deviceChipId;
    outStore.compiler_abi_version = expectedAbi;
    outStore.compiler_rev = expectedRev;
    outStore.all_entries.clear();
    outStore.compat_index.clear();

    if (entryCount == 0u) {
        if (payloadTotal != 0u) {
            return fail("empty binary archive has non-zero payload section");
        }
        if ((primaryChip != 0u && primaryChip != deviceChipId) ||
            (primaryAbi != 0u && primaryAbi != expectedAbi) ||
            (!headerRev.empty() && headerRev != expectedRev)) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "empty binary archive target mismatch (file chip=0x%08x abi=0x%x rev=%s vs device chip=0x%08x abi=0x%x rev=%s)",
                          primaryChip, primaryAbi, headerRev.c_str(),
                          deviceChipId, expectedAbi, expectedRev.c_str());
            return fail(buf);
        }
        return true;
    }

    nm::le::Reader idxRd{raw + static_cast<size_t>(indexStart), static_cast<size_t>(indexBytes), 0u};
    outStore.all_entries.reserve(entryCount);
    uint64_t expectedOff = 0u;
    for (uint32_t i = 0u; i < entryCount; ++i) {
        NMV2BinaryArchiveEntry ent{};
        uint32_t rsv0 = 0u;
        uint64_t pOff = 0u, pLen = 0u;
        uint8_t pSha[32]{};
        if (!(idxRd.get_bytes(ent.pipeline_key.data(), 32u) &&
              idxRd.get_u32(ent.chip_id) &&
              idxRd.get_u32(ent.compiler_abi_version) &&
              idxRd.get_u32(ent.entry_kind) &&
              idxRd.get_u32(rsv0) &&
              idxRd.get_u64(pOff) &&
              idxRd.get_u64(pLen) &&
              idxRd.get_bytes(pSha, 32u))) {
            return fail("binary archive index entry is truncated");
        }
        if (rsv0 != 0u || (ent.entry_kind != kNMV2ArchiveEntryCompute && ent.entry_kind != kNMV2ArchiveEntryRender)) {
            return fail("binary archive index entry has invalid kind or reserved bits");
        }
        if (pLen == 0u || pOff != expectedOff || pLen > payloadTotal - pOff) {
            return fail("binary archive entry payload offset/length is overlapping, non-contiguous, or out of bounds");
        }
        expectedOff += pLen;
        const uint8_t *pPtr = raw + payloadStart + static_cast<size_t>(pOff);
        uint8_t calcPSha[32]{};
        nmba_sha256_bytes(pPtr, static_cast<size_t>(pLen), calcPSha);
        if (std::memcmp(calcPSha, pSha, 32u) != 0) {
            return fail("binary archive entry payload SHA-256 mismatch");
        }
        if (!nmba_deserialize_entry_payload(pPtr, static_cast<size_t>(pLen), ent.entry_kind, ent.compiler_rev, ent.stages)) {
            return fail("binary archive entry payload is corrupt");
        }

        const size_t newIdx = outStore.all_entries.size();
        const bool isCompat =
            (ent.chip_id == deviceChipId &&
             ent.compiler_abi_version == expectedAbi &&
             ent.compiler_rev == expectedRev);
        outStore.all_entries.push_back(std::move(ent));
        if (isCompat) {
            const auto &stored = outStore.all_entries[newIdx];
            if (outStore.compat_index.find(stored.pipeline_key) != outStore.compat_index.end()) {
                return fail("binary archive contains duplicate compatible pipeline key");
            }
            outStore.compat_index.emplace(stored.pipeline_key, newIdx);
        }
    }
    if (expectedOff != payloadTotal) {
        return fail("binary archive payload section has trailing unreferenced bytes");
    }

    if (outStore.compat_index.empty()) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "binary archive contains no compatible entries for chip_id=0x%08x compiler_abi=0x%x rev=%s",
                      deviceChipId, expectedAbi, expectedRev.c_str());
        return fail(buf);
    }
    return true;
}

#if NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC
bool nmba_encode_synthetic_blob(const NmbaSyntheticStageData &s,
                                uint32_t chipId,
                                std::vector<uint8_t> &outBlob) {
    outBlob.clear();
    if (s.ir3_bytecode.empty()) return false;
    nm::le::put_bytes(outBlob, kNmsbMagic, 8u);
    nm::le::put_u32(outBlob, chipId);
    nm::le::put_u32(outBlob, s.function_type);
    nm::le::put_bytes(outBlob, s.bitcode_hash, 32u);
    nm::le::put_bytes(outBlob, s.fc_hash, 32u);
    nm::le::put_u32(outBlob, static_cast<uint32_t>(s.ir3_bytecode.size()));
    nm::le::put_bytes(outBlob, s.ir3_bytecode.data(), s.ir3_bytecode.size());
    nm::le::put_u32(outBlob, static_cast<uint32_t>(s.imm_words.size()));
    if (!s.imm_words.empty()) nm::le::put_bytes(outBlob, s.imm_words.data(), s.imm_words.size());
    nm::le::put_i32(outBlob, s.consts_ubo_idx);
    nm::le::put_u32(outBlob, s.constlen_vec4s);
    nm::le::put_u32(outBlob, s.instrlen_blocks);
    uint8_t sha[32]{};
    nmba_sha256_bytes(outBlob.data(), outBlob.size(), sha);
    nm::le::put_bytes(outBlob, sha, 32u);
    return true;
}

bool nmba_decode_synthetic_blob(const std::vector<uint8_t> &blob,
                                uint32_t expectedChipId,
                                uint32_t expectedFunctionType,
                                NmbaSyntheticStageData &out) {
    out = {};
    if (blob.size() < 40u || std::memcmp(blob.data(), kNmsbMagic, 8u) != 0) return false;
    const size_t bodyLen = blob.size() - 32u;
    uint8_t calcSha[32]{};
    nmba_sha256_bytes(blob.data(), bodyLen, calcSha);
    if (std::memcmp(calcSha, blob.data() + bodyLen, 32u) != 0) return false;

    nm::le::Reader rd{blob.data(), bodyLen, 8u};
    uint32_t chipId = 0u, fnType = 0u, ir3Len = 0u, immLen = 0u;
    if (!rd.get_u32(chipId) || chipId != expectedChipId) return false;
    if (!rd.get_u32(fnType) || fnType != expectedFunctionType) return false;
    out.function_type = fnType;
    if (!rd.get_bytes(out.bitcode_hash, 32u) || !rd.get_bytes(out.fc_hash, 32u)) return false;
    if (!rd.get_u32(ir3Len) || ir3Len == 0u || ir3Len > (64u * 1024u * 1024u) || !rd.need(ir3Len)) return false;
    out.ir3_bytecode.resize(ir3Len);
    if (!rd.get_bytes(out.ir3_bytecode.data(), ir3Len)) return false;
    if (!rd.get_u32(immLen) || immLen > (16u * 1024u * 1024u) || !rd.need(immLen)) return false;
    out.imm_words.resize(immLen);
    if (immLen > 0u && !rd.get_bytes(out.imm_words.data(), immLen)) return false;

    const bool ok = rd.get_i32(out.consts_ubo_idx) &&
                    rd.get_u32(out.constlen_vec4s) &&
                    rd.get_u32(out.instrlen_blocks);
    return ok && (rd.pos == bodyLen);
}
#endif

const NMV2BinaryArchiveStageRecord *nmba_find_stage(const NMV2BinaryArchiveEntry &ent, uint32_t role) {
    for (const auto &st : ent.stages) {
        if (st.role == role) return &st;
    }
    return nullptr;
}

bool nmba_write_archive_file_atomic(const std::string &finalPath,
                                    const uint8_t *bytes,
                                    size_t len,
                                    std::string *outErrMsg,
                                    bool *outIsInternalErr) {
    if (outIsInternalErr) *outIsInternalErr = false;
    const size_t slash = finalPath.find_last_of('/');
    const std::string parentDir = (slash == std::string::npos) ? std::string(".")
                                : (slash == 0u ? std::string("/") : finalPath.substr(0u, slash));
    const std::string baseName = (slash == std::string::npos) ? finalPath : finalPath.substr(slash + 1u);
    if (baseName.empty()) {
        if (outErrMsg) *outErrMsg = "serializeToURL: URL has empty filename";
        return false;
    }

    char tmpName[64];
    std::snprintf(tmpName, sizeof(tmpName), ".nmba.%ld.%llu.tmp",
                  static_cast<long>(::getpid()),
                  static_cast<unsigned long long>(g_nmba_tmp_seq.fetch_add(1u, std::memory_order_relaxed)));
    const std::string tmpPath = (parentDir == "/")
        ? ("/" + std::string(tmpName))
        : (parentDir + "/" + tmpName);

    const int fd = ::open(tmpPath.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) {
        const int savedErr = errno;
        if (outErrMsg) {
            *outErrMsg = std::string("failed to create temporary archive file: ") + std::strerror(savedErr);
        }
        return false;
    }

    int savedErr = 0;
    const bool wrote = nmba_write_all_fd(fd, bytes, len);
    if (!wrote) savedErr = errno;
    const bool synced = wrote && nmba_fsync_seatbelt_safe(fd);
    if (wrote && !synced) savedErr = errno;
    const bool closed = (::close(fd) == 0);
    if (synced && !closed) savedErr = errno;
    if (!synced || !closed) {
        (void)::unlink(tmpPath.c_str());
        if (outIsInternalErr) *outIsInternalErr = true;
        if (outErrMsg) {
            *outErrMsg = std::string("failed writing binary archive: ") + std::strerror(savedErr);
        }
        return false;
    }

    if (::rename(tmpPath.c_str(), finalPath.c_str()) != 0) {
        const int renameErr = errno;
        (void)::unlink(tmpPath.c_str());
        if (outErrMsg) {
            *outErrMsg = std::string("failed atomic rename of binary archive: ") + std::strerror(renameErr);
        }
        return false;
    }

    const int dfd = ::open(parentDir.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)nmba_fsync_seatbelt_safe(dfd);
        (void)::close(dfd);
    }
    return true;
}

bool nmba_read_archive_file_bounded(const std::string &path,
                                    std::vector<uint8_t> &outBytes,
                                    std::string *outErrMsg) {
    outBytes.clear();
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        const int savedErr = errno;
        if (outErrMsg) {
            *outErrMsg = "failed to open binary archive '" + path + "': " + std::strerror(savedErr);
        }
        return false;
    }
    struct stat fst{};
    if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode)) {
        (void)::close(fd);
        if (outErrMsg) *outErrMsg = "binary archive path is not a regular file";
        return false;
    }
    if (fst.st_size < static_cast<off_t>(kNmbaHeaderBytes) ||
        static_cast<uint64_t>(fst.st_size) > kNmbaMaxFileBytes) {
        (void)::close(fd);
        if (outErrMsg) *outErrMsg = "binary archive file is truncated or exceeds maximum size";
        return false;
    }
    outBytes.resize(static_cast<size_t>(fst.st_size));
    size_t got = 0u;
    while (got < outBytes.size()) {
        const ssize_t n = ::read(fd, outBytes.data() + got, outBytes.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            const int savedErr = errno;
            (void)::close(fd);
            outBytes.clear();
            if (outErrMsg) {
                *outErrMsg = std::string("failed reading binary archive: ") + std::strerror(savedErr);
            }
            return false;
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
    (void)::close(fd);
    if (got != outBytes.size()) {
        outBytes.clear();
        if (outErrMsg) *outErrMsg = "short read while loading binary archive";
        return false;
    }
    return true;
}
