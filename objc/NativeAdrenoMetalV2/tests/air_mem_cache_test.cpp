// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "NativeMetalAirMemCache.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

static NmAirCacheKey key(unsigned id) {
    NmAirCacheKey k{};
    std::memcpy(k.bytes, &id, sizeof(id));
    return k;
}

int main() {
    NMV2AirMemCache cache;
    std::vector<uint8_t> bytes(2u * 1024u * 1024u + 1u, 7);
    NmAirIoSlot input{};
    input.float_input = 1;
    NmAirCompiledShader src{};
    src.ir3_bytes = bytes.data();
    src.ir3_byte_count = 32;
    src.reflection.inputs = &input;
    src.reflection.input_count = 1;
    for (unsigned i = 0; i < 512; ++i) cache.store(key(i), &src);
    auto held = cache.lookup(key(0));
    assert(held && held->ir3_bytes != bytes.data() && held->reflection.inputs != &input);
    bytes[0] = 9;
    input.float_input = 0;
    cache.store(key(0), &src);
    cache.store(key(512), &src);
    assert(cache.entries == 512 && !cache.lookup(key(32)));
    assert(cache.lookup(key(0))->ir3_bytes[0] == 9);
    assert(held->ir3_bytes[0] == 7 && held->reflection.inputs[0].float_input == 1);

    src.ir3_byte_count = bytes.size();
    cache.store(key(1000), &src);
    assert(!cache.lookup(key(1000)));
    --src.ir3_byte_count;
    for (unsigned i = 0; i < 12; ++i) cache.store(key(1000 + i), &src);
    assert(cache.totalBytes <= cache.kMaxTotalBytes && cache.entries <= cache.kMaxEntries);

    src.ir3_byte_count = 32;
    std::atomic<bool> start{false};
    std::vector<std::thread> workers;
    for (unsigned t = 0; t < 8; ++t) {
        workers.emplace_back([&, t] {
            while (!start.load()) std::this_thread::yield();
            for (unsigned i = 0; i < 8192; ++i) {
                auto k = key(2048 + (i + t * 13) % 769);
                if (t < 3) cache.store(k, &src);
                if (auto hit = cache.lookup(k)) {
                    assert(hit->ir3_bytes[0] == 9 && hit->reflection.inputs[0].float_input == 0);
                }
            }
        });
    }
    start = true;
    for (auto &worker : workers) worker.join();
    size_t total = 0, count = 0;
    for (const auto &shard : cache.shards) {
        assert(shard.map.size() == shard.lru.size());
        count += shard.map.size();
        for (const auto &entry : shard.lru) total += entry.bytes;
    }
    assert(count == cache.entries && count <= cache.kMaxEntries);
    assert(total == cache.totalBytes && total <= cache.kMaxTotalBytes);
    assert(held->ir3_bytes[0] == 7 && held->reflection.inputs[0].float_input == 1);
    std::puts("PASS: AIR cache lifetime, replacement, concurrent eviction and global caps");
}
