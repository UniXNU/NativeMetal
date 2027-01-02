/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Atomic on-disk binary pipeline cache for Zero-m2v Apple AIR -> A740 IR3 compiler.
 * Safe for C11, C++20, ObjC++, and Rust FFI. POSIX atomic write-temp + fsync + rename. */
#ifndef NATIVE_METAL_AIR_CACHE_CABI_H
#define NATIVE_METAL_AIR_CACHE_CABI_H

#include "air_to_nir/air_to_nir_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_AIR_CACHE_FORMAT_VERSION UINT32_C(14) /* v14: persist vertex input numeric class (v13: widen NmAirFuncConstInfo::name to 256 bytes) */
#define NM_AIR_CACHE_KEY_BYTES      UINT32_C(32)
#define NM_AIR_CACHE_KEY_HEX_LEN    UINT32_C(65) /* 64 lowercase hex chars + NUL */

typedef enum NmAirCacheStatus {
    NM_AIR_CACHE_HIT          = 0,
    NM_AIR_CACHE_MISS         = 1,
    NM_AIR_CACHE_STORED       = 2,
    NM_AIR_CACHE_ERR_INVALID  = -1,
    NM_AIR_CACHE_ERR_IO       = -2,
    NM_AIR_CACHE_ERR_CORRUPT  = -3,
    NM_AIR_CACHE_ERR_MISMATCH = -4,
    NM_AIR_CACHE_ERR_OOM      = -5,
} NmAirCacheStatus;

typedef struct NmAirCacheKey {
    uint8_t bytes[NM_AIR_CACHE_KEY_BYTES];
    char    hex[NM_AIR_CACHE_KEY_HEX_LEN];
} NmAirCacheKey;

/* Compute deterministic 256-bit cache key for a compile request (chip_id, compiler revision,
 * C ABI version, semantic compile flags, local_size_override, function name, target AIR payload
 * hash, sorted function constants, sorted linked functions, and sorted visible function tables). */
NmAirStatus nm_air_cache_compute_key(uint32_t chip_id,
                                     const NmAirCompileRequest *req,
                                     NmAirCacheKey *out_key);

/* Load and SHA-256-validate a cached IR3 shader + full A740 hardware reflection.
 * Auto-detects flat Apple Seatbelt Metal sandbox naming (`functions<u64>.data`) when
 * cache_dir contains `/com.apple.metal/` or `/com.apple.metalfe/`; otherwise uses sharded
 * `<cache_dir>/<h01>/<h23>/<hex>.nmir3`.
 * On NM_AIR_CACHE_HIT, caller owns out_shader and frees it with nm_air_shader_free(). */
NmAirCacheStatus nm_air_cache_load(const char *cache_dir,
                                   uint32_t chip_id,
                                   const NmAirCacheKey *key,
                                   NmAirCompiledShader *out_shader);

/* Load with explicit layout control: metal_sandbox_naming != 0 reads flat
 * `<cache_dir>/functions<u64>.data` (matching Seatbelt `functions[0-9]*\.data(\.tmp)?$`);
 * metal_sandbox_naming == 0 reads sharded `<cache_dir>/<h01>/<h23>/<hex>.nmir3`. */
NmAirCacheStatus nm_air_cache_load_ex(const char *cache_dir,
                                      uint32_t chip_id,
                                      const NmAirCacheKey *key,
                                      int metal_sandbox_naming,
                                      NmAirCompiledShader *out_shader);

/* Load and SHA-256-validate a cached IR3 shader from a single read-only packed NMAIRPK1 file
 * (process-wide PROT_READ mmap + O(log N) binary search). */
NmAirCacheStatus nm_air_cache_load_pack(const char *pack_path,
                                        uint32_t chip_id,
                                        const NmAirCacheKey *key,
                                        NmAirCompiledShader *out_shader);

/* Load from NMAIRPK1 pack with explicit mmap control: allow_mmap != 0 permits shared PROT_READ
 * mmap (for immutable read-only bundle resources); allow_mmap == 0 always reads into a bounded
 * private buffer so writable/user-controlled override files cannot raise SIGBUS on truncation. */
NmAirCacheStatus nm_air_cache_load_pack_ex(const char *pack_path,
                                           uint32_t chip_id,
                                           const NmAirCacheKey *key,
                                           int allow_mmap,
                                           NmAirCompiledShader *out_shader);

/* Atomically persist a compiled IR3 shader + reflection to `<cache_dir>/<h01>/<h23>/<hex>.nmir3`
 * (or flat `<cache_dir>/functions<u64>.data` when cache_dir contains `/com.apple.metal/` or
 * `/com.apple.metalfe/`) via atomic temp file + fsync + POSIX rename. */
NmAirCacheStatus nm_air_cache_store(const char *cache_dir,
                                    const NmAirCacheKey *key,
                                    const NmAirCompiledShader *shader);

/* Atomically persist with explicit layout control: metal_sandbox_naming != 0 writes flat
 * `<cache_dir>/functions<u64>.data` via `.data.tmp` + fsync + rename (zero subdirs / chmod);
 * metal_sandbox_naming == 0 writes sharded `<cache_dir>/<h01>/<h23>/<hex>.nmir3`. */
NmAirCacheStatus nm_air_cache_store_ex(const char *cache_dir,
                                       const NmAirCacheKey *key,
                                       int metal_sandbox_naming,
                                       const NmAirCompiledShader *shader);

/* Serialize a compiled IR3 shader + full hardware reflection into a self-authenticating in-memory
 * NMAC blob (128-byte header + SHA-256 + chip_id + compiler ABI/revision + IR3 + reflection).
 * On NM_AIR_CACHE_STORED, caller owns *out_bytes and frees it with nm_air_cache_free_blob(). */
NmAirCacheStatus nm_air_cache_encode_blob(const NmAirCacheKey *key,
                                          const NmAirCompiledShader *shader,
                                          uint8_t **out_bytes,
                                          size_t *out_size);
void             nm_air_cache_free_blob(uint8_t *bytes);

/* Decode and SHA-256-validate an in-memory NMAC blob (e.g. embedded in a Metal MTLBinaryArchive).
 * Strictly verifies magic, format version, CABI version, chip_id, key, compiler revision, and SHA-256.
 * On NM_AIR_CACHE_HIT, caller owns out_shader and frees it with nm_air_shader_free(). */
NmAirCacheStatus nm_air_cache_decode_blob(const uint8_t *raw_data,
                                          size_t raw_size,
                                          uint32_t chip_id,
                                          const NmAirCacheKey *key,
                                          NmAirCompiledShader *out_shader);

/* Convenience helper: check cache_dir first (unless NM_AIR_FLAG_CAPTURE_DISASM or
 * NM_AIR_FLAG_CAPTURE_NIR is set), compile via nm_air_compile() on miss, and atomically store
 * on NM_AIR_OK. Never caches Contract 7 errors. */
NmAirStatus nm_air_compile_cached(NmAirCompiler *compiler,
                                  const char *cache_dir,
                                  const NmAirCompileRequest *req,
                                  NmAirCompiledShader *out_shader,
                                  int *out_cache_hit);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_AIR_CACHE_CABI_H */
