// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include "air_to_nir/air_cache_cabi.h"

#include <array>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

// Reuse compiled shaders even in processes without a writable disk cache.
struct NMV2AirMemCache {
    static constexpr size_t kMaxEntries = 512u;
    static constexpr size_t kMaxTotalBytes = 16u * 1024u * 1024u;
    using Key = std::array<uint8_t, 32>;
    struct KeyHash {
        size_t operator()(const Key &k) const noexcept {
            size_t h = 0;
            std::memcpy(&h, k.data(), sizeof(h));
            return h ^ (h >> 5);
        }
    };
    struct Payload {
        NmAirCompiledShader shader{};
        ~Payload() { nm_air_shader_free(&shader); }
    };
    struct Entry {
        Key key;
        std::shared_ptr<const Payload> payload;
        size_t bytes;
    };
    struct alignas(128) Shard {
        std::mutex mu;
        std::list<Entry> lru;
        std::unordered_map<Key, std::list<Entry>::iterator, KeyHash> map;
        size_t bytes = 0;
    };
    std::array<Shard, 32> shards;
    // Only stores change occupancy. Readers take one shard lock and never
    // acquire storeMu, including when releasing the last evicted payload.
    std::mutex storeMu;
    size_t entries = 0;
    size_t totalBytes = 0;

    Shard &shardFor(const Key &key) {
        return shards[key[0] & (shards.size() - 1)];
    }

    // A hit pins both the binary and all reflection arrays across eviction.
    std::shared_ptr<const NmAirCompiledShader> lookup(const NmAirCacheKey &ck) {
        Key k;
        std::memcpy(k.data(), ck.bytes, sizeof(k));
        auto &shard = shardFor(k);
        std::lock_guard lock(shard.mu);
        auto it = shard.map.find(k);
        if (it == shard.map.end()) return {};
        shard.lru.splice(shard.lru.begin(), shard.lru, it->second);
        const auto &hit = it->second->payload;
        return {hit, &hit->shader};
    }

    void store(const NmAirCacheKey &ck, const NmAirCompiledShader *src) {
        if (!src || !src->ir3_bytes || src->ir3_byte_count == 0u ||
            src->ir3_byte_count > (2u * 1024u * 1024u)) {
            return;
        }
        // Charge the full cloned payload, including variable-sized reflection tables.
        if (src->nir_utf8 || src->disasm_utf8 || src->error_detail_utf8) return;
        const auto &r = src->reflection;
        const size_t bytes = sizeof(Entry) + sizeof(Payload) + src->ir3_byte_count +
            r.binding_count * sizeof(*r.bindings) + r.input_count * sizeof(*r.inputs) +
            r.output_count * sizeof(*r.outputs) + r.func_constant_count * sizeof(*r.func_constants) +
            r.ubo_range_count * sizeof(*r.ubo_ranges) + r.inline_sampler_count * sizeof(*r.inline_samplers) +
            r.imm_word_count * sizeof(*r.imm_words);
        if (bytes > kMaxTotalBytes) return;
        auto copy = std::make_shared<Payload>();
        if (nm_air_shader_clone(src, &copy->shader) != NM_AIR_OK) return;
        Key k;
        std::memcpy(k.data(), ck.bytes, sizeof(k));
        std::lock_guard storeLock(storeMu);
        auto &shard = shardFor(k);
        {
            std::lock_guard lock(shard.mu);
            auto it = shard.map.find(k);
            if (it != shard.map.end()) {
                auto &entry = *it->second;
                totalBytes -= entry.bytes;
                shard.bytes -= entry.bytes;
                entry.payload = std::move(copy);
                entry.bytes = bytes;
                shard.lru.splice(shard.lru.begin(), shard.lru, it->second);
            } else {
                shard.lru.push_front({k, std::move(copy), bytes});
                shard.map.emplace(k, shard.lru.begin());
                ++entries;
            }
            shard.bytes += bytes;
            totalBytes += bytes;
        }
        // Retain global caps even with skewed hashes. Evict the least recently
        // used entry in the shard contributing most to the exceeded limit.
        while (entries > kMaxEntries || totalBytes > kMaxTotalBytes) {
            auto weight = [&](const Shard &s) {
                return entries > kMaxEntries ? s.map.size() : s.bytes;
            };
            Shard *victim = &shard;
            for (auto &candidate : shards) {
                if (weight(candidate) > weight(*victim)) victim = &candidate;
            }
            std::lock_guard lock(victim->mu);
            const auto &back = victim->lru.back();
            totalBytes -= back.bytes;
            victim->bytes -= back.bytes;
            --entries;
            victim->map.erase(back.key);
            victim->lru.pop_back();
        }
    }
};
