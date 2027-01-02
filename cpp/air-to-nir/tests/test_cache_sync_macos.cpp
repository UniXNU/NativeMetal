// SPDX-License-Identifier: BSD-2-Clause-Patent
// Standalone macOS regression. From cpp/air-to-nir run
// clang++ -std=c++20 -Iinclude -Wl,-dead_strip tests/test_cache_sync_macos.cpp src/mtlb_parser.cpp -o /tmp/cache-sync
#include <cassert>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <unistd.h>

static int syncError;
static int testFsync(int) { errno = syncError; return syncError ? -1 : 0; }
static int testFcntl(int, int, ...) { errno = EPERM; return -1; }

// Keep the store, digest, close and atomic rename real. Only inject sync failures.
#define fsync testFsync
#define fcntl testFcntl
#include "../src/air_cache.cpp"
#undef fcntl
#undef fsync
const char *nm_air_compiler_revision() { return "cache-sync-test"; }

int main() {
    namespace fs = std::filesystem;
    char tmp[] = "/tmp/nm-sync-XXXXXX";
    assert(mkdtemp(tmp));
    NmAirCacheKey key{};
    memset(key.hex, '0', 64);
    NmAirCompiledShader shader{};
    uint8_t code[16]{};
    shader.ir3_bytes = code;
    shader.ir3_byte_count = shader.reflection.binary_bytes = sizeof(code);
    shader.reflection.chip_id = NM_AIR_CHIP_ADRENO_740;
    const auto file = cache_entry_path(tmp, key);
    for (int error : {EIO, ENOSPC, EACCES, EPERM, 0}) {
        syncError = error;
        const auto status = nm_air_cache_store(tmp, &key, &shader);
        const bool publish = error == 0 || error == EPERM;
        assert(status == (publish ? NM_AIR_CACHE_STORED : NM_AIR_CACHE_ERR_IO));
        assert(fs::exists(file) == publish);
        if (publish) fs::remove(file);
        assert(fs::is_empty(fs::path(file).parent_path()));
    }
    fs::remove_all(tmp);
}
