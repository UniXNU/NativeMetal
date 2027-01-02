// SPDX-License-Identifier: BSD-2-Clause-Patent
// Minimal Metal 4 frontend for NativeAdrenoMetalV2.
// Included at the end of NativeAdrenoMetalV2.mm so all build systems and host
// tests compile it without modifying build scripts.

#if defined(__MAC_26_0) || defined(__IPHONE_26_0)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"

#include <time.h>
#include <unordered_map>

// ---------------------------------------------------------------------------
// Feature toggle & resource-ID reverse lookup tables
// ---------------------------------------------------------------------------

// Decide once, before any resource IDs are registered. An explicit disable wins.
static inline BOOL nm_v2_metal4_enabled(void) {
    static const BOOL enabled = []() -> BOOL {
        if (@available(macOS 26.0, iOS 26.0, *)) {
            const char *disable = getenv("NM_V2_DISABLE_METAL4");
            if (disable && *disable && *disable != '0') return NO;
            const char *enable = getenv("NM_V2_ENABLE_METAL4");
            return enable && strcmp(enable, "1") == 0;
        }
        return NO;
    }();
    return enabled;
}

static os_unfair_lock gNmV2Mtl4RidLock = OS_UNFAIR_LOCK_INIT;
static std::atomic<uint64_t> gNmV2Mtl4TexEpoch{1ULL};
static std::atomic<uint64_t> gNmV2Mtl4SmpEpoch{1ULL};
static std::unordered_map<uint64_t, __unsafe_unretained NMV2Texture *> gNmV2Mtl4TexByRid;
static std::unordered_map<const void *, uint64_t> gNmV2Mtl4RidByTex;
static std::unordered_map<uint64_t, __unsafe_unretained NMV2SamplerState *> gNmV2Mtl4SmpByRid;
static std::unordered_map<const void *, uint64_t> gNmV2Mtl4RidBySmp;

static inline void nm_v2_mtl4_register_tex_rid(uint64_t rid, NMV2Texture *tex) {
    if (rid == 0ULL || !tex) return;
    os_unfair_lock_lock(&gNmV2Mtl4RidLock);
    // A repeated getter must still detect a resource ID recycled by a different owner.
    auto current = gNmV2Mtl4TexByRid.find(rid);
    if (current != gNmV2Mtl4TexByRid.end() && current->second == tex) {
        os_unfair_lock_unlock(&gNmV2Mtl4RidLock);
        return;
    }
    auto oldIt = gNmV2Mtl4RidByTex.find((__bridge const void *)tex);
    if (oldIt != gNmV2Mtl4RidByTex.end() && oldIt->second != rid) {
        auto rev = gNmV2Mtl4TexByRid.find(oldIt->second);
        if (rev != gNmV2Mtl4TexByRid.end() && rev->second == tex) {
            gNmV2Mtl4TexByRid.erase(rev);
        }
    }
    gNmV2Mtl4TexByRid[rid] = tex;
    gNmV2Mtl4RidByTex[(__bridge const void *)tex] = rid;
    gNmV2Mtl4TexEpoch.fetch_add(1ULL, std::memory_order_release);
    os_unfair_lock_unlock(&gNmV2Mtl4RidLock);
}

static inline void nm_v2_mtl4_unregister_tex_owner(NMV2Texture *tex) {
    if (!tex) return;
    os_unfair_lock_lock(&gNmV2Mtl4RidLock);
    auto it = gNmV2Mtl4RidByTex.find((__bridge const void *)tex);
    if (it != gNmV2Mtl4RidByTex.end()) {
        auto rev = gNmV2Mtl4TexByRid.find(it->second);
        if (rev != gNmV2Mtl4TexByRid.end() && rev->second == tex) {
            gNmV2Mtl4TexByRid.erase(rev);
        }
        gNmV2Mtl4RidByTex.erase(it);
        gNmV2Mtl4TexEpoch.fetch_add(1ULL, std::memory_order_release);
    }
    os_unfair_lock_unlock(&gNmV2Mtl4RidLock);
}

static inline NMV2Texture *nm_v2_mtl4_lookup_tex_rid(uint64_t rid) {
    if (rid == 0ULL) return nil;
    NMV2Texture *result = nil;
    os_unfair_lock_lock(&gNmV2Mtl4RidLock);
    auto it = gNmV2Mtl4TexByRid.find(rid);
    if (it != gNmV2Mtl4TexByRid.end()) {
        result = it->second;
    }
    os_unfair_lock_unlock(&gNmV2Mtl4RidLock);
    return result;
}

static inline void nm_v2_mtl4_register_smp_rid(uint64_t rid, NMV2SamplerState *smp) {
    if (rid == 0ULL || !smp) return;
    os_unfair_lock_lock(&gNmV2Mtl4RidLock);
    // A repeated getter must still detect a resource ID recycled by a different owner.
    auto current = gNmV2Mtl4SmpByRid.find(rid);
    if (current != gNmV2Mtl4SmpByRid.end() && current->second == smp) {
        os_unfair_lock_unlock(&gNmV2Mtl4RidLock);
        return;
    }
    auto oldIt = gNmV2Mtl4RidBySmp.find((__bridge const void *)smp);
    if (oldIt != gNmV2Mtl4RidBySmp.end() && oldIt->second != rid) {
        auto rev = gNmV2Mtl4SmpByRid.find(oldIt->second);
        if (rev != gNmV2Mtl4SmpByRid.end() && rev->second == smp) {
            gNmV2Mtl4SmpByRid.erase(rev);
        }
    }
    gNmV2Mtl4SmpByRid[rid] = smp;
    gNmV2Mtl4RidBySmp[(__bridge const void *)smp] = rid;
    gNmV2Mtl4SmpEpoch.fetch_add(1ULL, std::memory_order_release);
    os_unfair_lock_unlock(&gNmV2Mtl4RidLock);
}

static inline void nm_v2_mtl4_unregister_smp_owner(NMV2SamplerState *smp) {
    if (!smp) return;
    os_unfair_lock_lock(&gNmV2Mtl4RidLock);
    auto it = gNmV2Mtl4RidBySmp.find((__bridge const void *)smp);
    if (it != gNmV2Mtl4RidBySmp.end()) {
        auto rev = gNmV2Mtl4SmpByRid.find(it->second);
        if (rev != gNmV2Mtl4SmpByRid.end() && rev->second == smp) {
            gNmV2Mtl4SmpByRid.erase(rev);
        }
        gNmV2Mtl4RidBySmp.erase(it);
        gNmV2Mtl4SmpEpoch.fetch_add(1ULL, std::memory_order_release);
    }
    os_unfair_lock_unlock(&gNmV2Mtl4RidLock);
}

static inline NMV2SamplerState *nm_v2_mtl4_lookup_smp_rid(uint64_t rid) {
    if (rid == 0ULL) return nil;
    NMV2SamplerState *result = nil;
    os_unfair_lock_lock(&gNmV2Mtl4RidLock);
    auto it = gNmV2Mtl4SmpByRid.find(rid);
    if (it != gNmV2Mtl4SmpByRid.end()) {
        result = it->second;
    }
    os_unfair_lock_unlock(&gNmV2Mtl4RidLock);
    return result;
}

static inline NMV2Buffer *nm_v2_mtl4_lookup_buf_va_ex(NMV2DeviceState *st,
                                                      uint64_t gpuVa,
                                                      NSUInteger *outOffset,
                                                      uint64_t *outBaseVa,
                                                      uint64_t *outEndVa) {
    if (outOffset) *outOffset = 0u;
    if (outBaseVa) *outBaseVa = 0ULL;
    if (outEndVa) *outEndVa = 0ULL;
    if (!st || gpuVa == 0ULL) return nil;
    NMV2Buffer *found = nil;
    NSUInteger foundOff = 0u;
    uint64_t baseVa = 0ULL, endVa = 0ULL;
    os_unfair_lock_lock(&st->_bufVaMapLock);
    auto it = st->_bufVaMap.upper_bound(gpuVa);
    while (it != st->_bufVaMap.begin()) {
        --it;
        if (gpuVa >= it->first && gpuVa < it->second.endVa && it->second.owner != nil) {
            found = it->second.owner;
            foundOff = (NSUInteger)(gpuVa - it->first);
            baseVa = it->first;
            endVa = it->second.endVa;
            break;
        }
        if (gpuVa - it->first > (1ULL << 32)) break;
    }
    os_unfair_lock_unlock(&st->_bufVaMapLock);
    if (outOffset) *outOffset = foundOff;
    if (outBaseVa) *outBaseVa = baseVa;
    if (outEndVa) *outEndVa = endVa;
    return found;
}

static inline NMV2Buffer *nm_v2_mtl4_lookup_buf_va(NMV2DeviceState *st,
                                                   uint64_t gpuVa,
                                                   NSUInteger *outOffset) {
    return nm_v2_mtl4_lookup_buf_va_ex(st, gpuVa, outOffset, nullptr, nullptr);
}

static inline uint64_t nm_v2_mtl4_now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline MTLRenderStages nm_v2_mtl4_to_render_stages(MTLStages stages) {
    MTLRenderStages out = 0;
    if (stages & MTLStageVertex) out |= MTLRenderStageVertex;
    if (stages & MTLStageFragment) out |= MTLRenderStageFragment;
    if (stages & MTLStageTile) out |= MTLRenderStageTile;
    if (stages & MTLStageObject) out |= MTLRenderStageObject;
    if (stages & MTLStageMesh) out |= MTLRenderStageMesh;
    if (out == 0) out = (MTLRenderStageVertex | MTLRenderStageFragment);
    return out;
}

// ---------------------------------------------------------------------------
// NMV2MTL4CommandAllocator
// ---------------------------------------------------------------------------

@interface NMV2MTL4CommandAllocator : NMV2Object <MTL4CommandAllocator> {
@public
    __strong id<MTLDevice> _device;
    NSString *_label;
    std::atomic<uint64_t> _allocatedSize;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CommandAllocatorDescriptor *)descriptor;
@end

@implementation NMV2MTL4CommandAllocator
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CommandAllocatorDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = [descriptor.label copy];
    _allocatedSize.store(64ULL * 1024ULL, std::memory_order_relaxed);
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (uint64_t)allocatedSize { return _allocatedSize.load(std::memory_order_relaxed); }
- (void)reset {
    _allocatedSize.store(0ULL, std::memory_order_relaxed);
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4ArgumentTable (zero-allocation inline arrays + write-time lookup)
// ---------------------------------------------------------------------------

static constexpr NSUInteger kNmV2Mtl4MaxBufs = 32u;
static constexpr NSUInteger kNmV2Mtl4MaxTexs = 128u;
static constexpr NSUInteger kNmV2Mtl4MaxSmps = 16u;

// A weak load promotes atomically with respect to dealloc. The numeric
// identity is only for unregister (weak references may already be zero).
struct NMWeakRIDRegistry {
    struct Key {
        uintptr_t device;
        uint64_t rid;
        bool operator==(const Key &k) const { return device == k.device && rid == k.rid; }
    };
    struct Hash {
        size_t operator()(Key k) const { return (k.device >> 4) ^ k.rid; }
    };
    struct Entry { __weak id object; uintptr_t identity; };
    NMV2Lock lock{};
    std::unordered_map<Key, Entry, Hash> entries;
    std::unordered_map<uintptr_t, Key> owners;
    std::atomic<uint64_t> epoch{1};

    void bind(uint64_t rid, id object) {
        if (!rid || !object) return;
        id dev = [object device];
        if (!dev) return;
        Key key{(uintptr_t)(__bridge void *)dev, rid};
        uintptr_t owner = (uintptr_t)(__bridge void *)object;
        NMV2_LOCK_RAW(lock) {
            auto old = owners.find(owner);
            if (old != owners.end()) {
                if (old->second == key) return;
                entries.erase(old->second);
            }
            auto &entry = entries[key];
            owners.erase(entry.identity);
            entry.identity = owner;
            entry.object = object;
            owners[owner] = key;
            epoch.fetch_add(1, std::memory_order_release);
        }
    }
    void remove(__unsafe_unretained id object) {
        uintptr_t owner = (uintptr_t)(__bridge void *)object;
        NMV2_LOCK_RAW(lock) {
            auto it = owners.find(owner);
            if (it == owners.end()) return;
            entries.erase(it->second);
            owners.erase(it);
            epoch.fetch_add(1, std::memory_order_release);
        }
    }
    id lookup(uint64_t rid, id dev) {
        if (!rid || !dev) return nil;
        id result = nil;
        NMV2_LOCK_RAW(lock) {
            auto it = entries.find({(uintptr_t)(__bridge void *)dev, rid});
            if (it != entries.end()) result = it->second.object;
        }
        return [result device] == dev ? result : nil;
    }
};
static auto &nmTensors = *new NMWeakRIDRegistry;

#include "NativeAdrenoMetalV2_MTL4_Tensor.inc"

struct NMV2MTL4BufBinding {
    __strong NMV2Tensor *tensor = nil;
    uint64_t resolvedEpoch = 0ULL;
    uint64_t gpuAddress = 0ULL;
    NSUInteger offset = 0u;
    NSUInteger attributeStride = 0u;
    __strong NMV2Buffer *cachedBuf = nil;
};

struct NMV2MTL4TexBinding {
    uint64_t resolvedEpoch = 0ULL;
    uint64_t rid = 0ULL;
    __strong NMV2Texture *cachedTex = nil;
};

struct NMV2MTL4SmpBinding {
    uint64_t resolvedEpoch = 0ULL;
    uint64_t rid = 0ULL;
    __strong NMV2SamplerState *cachedSmp = nil;
};

@interface NMV2MTL4ArgumentTable : NMV2Object <MTL4ArgumentTable> {
@public
    __strong id<MTLDevice> _device;
    __unsafe_unretained NMV2DeviceState *_devState;
    NSString *_label;
    NSUInteger _bufCount, _texCount, _smpCount;
    uint32_t _bufMask;
    uint64_t _texMask[2];
    uint32_t _smpMask;
    uint64_t _gen;
    uint64_t _bufGen;
    uint64_t _texGen;
    uint64_t _smpGen;
    uint64_t _lastBufEpoch;
    uint64_t _lastBufBaseVa;
    uint64_t _lastBufEndVa;
    __strong NMV2Buffer *_lastBuf;
    NMV2MTL4BufBinding _buffers[kNmV2Mtl4MaxBufs];
    NMV2MTL4TexBinding _textures[kNmV2Mtl4MaxTexs];
    NMV2MTL4SmpBinding _samplers[kNmV2Mtl4MaxSmps];
    BOOL _supportAttributeStrides;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4ArgumentTableDescriptor *)descriptor;
@end

@implementation NMV2MTL4ArgumentTable
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4ArgumentTableDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _devState = nm_v2_state(device);
    _label = [descriptor.label copy];
    _supportAttributeStrides = descriptor ? descriptor.supportAttributeStrides : NO;
    _bufCount = descriptor.maxBufferBindCount;
    _texCount = descriptor.maxTextureBindCount;
    _smpCount = descriptor.maxSamplerStateBindCount;
    // MTL4ArgumentTableDescriptor limits buffer bindings to 31.
    if (!descriptor || _bufCount > 31u ||
        _texCount > kNmV2Mtl4MaxTexs || _smpCount > kNmV2Mtl4MaxSmps) return nil;
    _bufMask = 0u;
    _texMask[0] = 0ULL;
    _texMask[1] = 0ULL;
    _smpMask = 0u;
    _gen = 1ULL;
    _bufGen = 1ULL;
    _texGen = 1ULL;
    _smpGen = 1ULL;
    _lastBufEpoch = 0ULL;
    _lastBufBaseVa = 0ULL;
    _lastBufEndVa = 0ULL;
    _lastBuf = nil;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }

- (void)setAddress:(MTLGPUAddress)gpuAddress
   attributeStride:(NSUInteger)stride
           atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _bufCount) return;
    NMV2MTL4BufBinding &slot = _buffers[bindingIndex];
    slot.tensor = nil;
    const uint64_t curEpoch = gNmV2Mtl4BufEpoch.load(std::memory_order_acquire);
    if (slot.gpuAddress == gpuAddress && slot.attributeStride == stride &&
        (gpuAddress == 0ULL || (slot.cachedBuf && slot.resolvedEpoch == curEpoch))) return;
    slot.resolvedEpoch = curEpoch;
    slot.gpuAddress = gpuAddress;
    slot.attributeStride = stride;
    if (gpuAddress == 0ULL) {
        slot.offset = 0u;
        if (slot.cachedBuf) slot.cachedBuf = nil;
        _bufMask &= ~(1u << bindingIndex);
    } else {
        if (_lastBuf && _lastBufEpoch == curEpoch &&
            gpuAddress >= _lastBufBaseVa && gpuAddress < _lastBufEndVa) {
            if (slot.cachedBuf != _lastBuf) slot.cachedBuf = _lastBuf;
            slot.offset = (NSUInteger)(gpuAddress - _lastBufBaseVa);
        } else {
            NSUInteger off = 0u;
            uint64_t bva = 0ULL, eva = 0ULL;
            NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va_ex(_devState, gpuAddress, &off, &bva, &eva);
            if (slot.cachedBuf != buf) slot.cachedBuf = buf;
            slot.offset = off;
            if (buf) {
                if (_lastBuf != buf) _lastBuf = buf;
                _lastBufBaseVa = bva;
                _lastBufEndVa = eva;
                _lastBufEpoch = curEpoch;
            }
        }
        _bufMask |= (1u << bindingIndex);
    }
    ++_bufGen;
    ++_gen;
}

- (void)setAddress:(MTLGPUAddress)gpuAddress atIndex:(NSUInteger)bindingIndex {
    [self setAddress:gpuAddress attributeStride:0u atIndex:bindingIndex];
}

- (void)setResource:(MTLResourceID)resourceID atBufferIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _bufCount) return;
    [self setAddress:resourceID._impl attributeStride:0u atIndex:bindingIndex];
    _buffers[bindingIndex].tensor = nmTensors.lookup(resourceID._impl, _device);
}

- (void)setTexture:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _texCount) return;
    NMV2MTL4TexBinding &slot = _textures[bindingIndex];
    const uint64_t rid = resourceID._impl;
    const uint64_t curEpoch = gNmV2Mtl4TexEpoch.load(std::memory_order_acquire);
    if (slot.rid == rid && (rid == 0ULL || (slot.cachedTex && slot.resolvedEpoch == curEpoch))) return;
    slot.resolvedEpoch = curEpoch;
    slot.rid = rid;
    const NSUInteger word = bindingIndex >> 6;
    const uint64_t bit = 1ULL << (bindingIndex & 63u);
    if (rid == 0ULL) {
        if (slot.cachedTex) slot.cachedTex = nil;
        _texMask[word] &= ~bit;
    } else {
        NMV2Texture *tex = nm_v2_mtl4_lookup_tex_rid(rid);
        if (slot.cachedTex != tex) slot.cachedTex = tex;
        _texMask[word] |= bit;
    }
    ++_texGen;
    ++_gen;
}

- (void)setSamplerState:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _smpCount) return;
    NMV2MTL4SmpBinding &slot = _samplers[bindingIndex];
    const uint64_t rid = resourceID._impl;
    const uint64_t curEpoch = gNmV2Mtl4SmpEpoch.load(std::memory_order_acquire);
    if (slot.rid == rid && (rid == 0ULL || (slot.cachedSmp && slot.resolvedEpoch == curEpoch))) return;
    slot.resolvedEpoch = curEpoch;
    slot.rid = rid;
    if (rid == 0ULL) {
        if (slot.cachedSmp) slot.cachedSmp = nil;
        _smpMask &= ~(1u << bindingIndex);
    } else {
        NMV2SamplerState *smp = nm_v2_mtl4_lookup_smp_rid(rid);
        if (slot.cachedSmp != smp) slot.cachedSmp = smp;
        _smpMask |= (1u << bindingIndex);
    }
    ++_smpGen;
    ++_gen;
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4CounterHeap
// ---------------------------------------------------------------------------

@interface NMV2MTL4CounterHeap : NMV2Object <MTL4CounterHeap> {
@public
    __strong id<MTLDevice> _device;
    NSString *_label;
    MTL4CounterHeapType _type;
    NSUInteger _count;
    os_unfair_lock _lock;
    std::vector<uint64_t> _timestamps;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CounterHeapDescriptor *)descriptor;
- (void)writeTimestampAtIndex:(NSUInteger)index;
@end

@implementation NMV2MTL4CounterHeap
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CounterHeapDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _type = descriptor ? descriptor.type : MTL4CounterHeapTypeTimestamp;
    _count = descriptor ? descriptor.count : 0u;
    _lock = OS_UNFAIR_LOCK_INIT;
    _timestamps.assign(_count, 0ULL);
    return self;
}
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (NSUInteger)count { return _count; }
- (MTL4CounterHeapType)type { return _type; }

- (void)writeTimestampAtIndex:(NSUInteger)index {
    const uint64_t ts = nm_v2_mtl4_now_ns();
    os_unfair_lock_lock(&_lock);
    if (index < _timestamps.size()) {
        _timestamps[index] = ts;
    }
    os_unfair_lock_unlock(&_lock);
}

- (nullable NSData *)resolveCounterRange:(NSRange)range {
    if (range.location > _count || range.length > _count - range.location) return nil;
    NSMutableData *data = [NSMutableData dataWithLength:range.length * sizeof(MTL4TimestampHeapEntry)];
    MTL4TimestampHeapEntry *entries = (MTL4TimestampHeapEntry *)data.mutableBytes;
    os_unfair_lock_lock(&_lock);
    for (NSUInteger i = 0u; i < range.length; ++i) {
        entries[i].timestamp = _timestamps[range.location + i];
    }
    os_unfair_lock_unlock(&_lock);
    return data;
}

- (void)invalidateCounterRange:(NSRange)range {
    if (range.location > _count || range.length > _count - range.location) return;
    os_unfair_lock_lock(&_lock);
    for (NSUInteger i = 0u; i < range.length; ++i) {
        _timestamps[range.location + i] = 0ULL;
    }
    os_unfair_lock_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4CommitFeedback
// ---------------------------------------------------------------------------

@interface NMV2MTL4CommitFeedback : NSObject <MTL4CommitFeedback> {
@public
    NSError *_error;
    CFTimeInterval _gpuStartTime;
    CFTimeInterval _gpuEndTime;
}
@end

@implementation NMV2MTL4CommitFeedback
- (NSError *)error { return _error; }
- (CFTimeInterval)GPUStartTime { return _gpuStartTime; }
- (CFTimeInterval)GPUEndTime { return _gpuEndTime; }
@end

// ---------------------------------------------------------------------------
// Forward declarations for CommandBuffer & Encoders
// ---------------------------------------------------------------------------

@class NMV2MTL4CommandBuffer;

// ---------------------------------------------------------------------------
// NMV2MTL4RenderCommandEncoder
// ---------------------------------------------------------------------------

struct NMV2MTL4StageCache {
    // Keep the last flushed identity alive across intervening setArgumentTable
    // calls. An allocator can otherwise recycle the address with the same gen.
    __strong NMV2MTL4ArgumentTable *table = nil;
    uint64_t gen = 0ULL;
    uint64_t bufGen = 0ULL;
    uint64_t texGen = 0ULL;
    uint64_t smpGen = 0ULL;
    uint32_t bufMask = 0u;
    uint64_t texMask[2] = {};
    uint32_t smpMask = 0u;
    uint64_t bufAddr[kNmV2Mtl4MaxBufs] = {};
    NSUInteger bufStride[kNmV2Mtl4MaxBufs] = {};
    uint64_t texRid[kNmV2Mtl4MaxTexs] = {};
    uint64_t smpRid[kNmV2Mtl4MaxSmps] = {};

    void reset() {
        table = nil;
        gen = 0ULL;
        bufGen = 0ULL;
        texGen = 0ULL;
        smpGen = 0ULL;
        bufMask = 0u;
        texMask[0] = 0ULL;
        texMask[1] = 0ULL;
        smpMask = 0u;
    }
};

@interface NMV2MTL4RenderCommandEncoder : NMV2Object <MTL4RenderCommandEncoder> {
@public
    __strong id<MTLDevice> _device;
    __unsafe_unretained NMV2DeviceState *_devState;
    __weak NMV2MTL4CommandBuffer *_cmdBuf;
    __strong id<MTLRenderCommandEncoder> _enc;
    __unsafe_unretained NMV2RenderCommandEncoder *_rawEnc;
    NSString *_label;
    __strong NMV2MTL4ArgumentTable *_vt;
    __strong NMV2MTL4ArgumentTable *_ft;
    __strong NMV2MTL4ArgumentTable *_tt;
    NMV2MTL4StageCache _vCache;
    NMV2MTL4StageCache _fCache;
    uint64_t _lastIdxEpoch;
    uint64_t _lastIdxBaseVa;
    uint64_t _lastIdxEndVa;
    __strong NMV2Buffer *_lastIdxBuf;
    BOOL _drewSinceBarrier;
    BOOL _ended;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                 commandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                    underlying:(id<MTLRenderCommandEncoder>)enc;
- (void)_resetForCommandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                    underlying:(id<MTLRenderCommandEncoder>)enc;
@end

static inline void nm_v2_mtl4_bind_render_table(id<MTLRenderCommandEncoder> enc,
                                                NMV2RenderCommandEncoder *re,
                                                NMV2MTL4ArgumentTable *table,
                                                NMV2MTL4StageCache *cache,
                                                BOOL isFrag) {
    if (!enc) return;
    const BOOL sameTable = (cache->table == table);
    if (!table) {
        if (sameTable && cache->bufMask == 0u &&
            cache->texMask[0] == 0ULL && cache->texMask[1] == 0ULL && cache->smpMask == 0u) {
            return;
        }
    } else if (sameTable && cache->gen == table->_gen) {
        return;
    }
    const BOOL doBufs = !sameTable || !table || cache->bufGen != table->_bufGen;
    const BOOL doTexs = !sameTable || !table || cache->texGen != table->_texGen;
    const BOOL doSmps = !sameTable || !table || cache->smpGen != table->_smpGen;
    if (!sameTable) cache->table = table;
    cache->gen = table ? table->_gen : 0ULL;
    cache->bufGen = table ? table->_bufGen : 0ULL;
    cache->texGen = table ? table->_texGen : 0ULL;
    cache->smpGen = table ? table->_smpGen : 0ULL;

    NMV2RenderSlotTable *slots = (re && !re->_ended) ? re->_slots : nullptr;
    NMV2CommandBuffer *ucb = re ? re->_cmdBuf : nil;

    if (doBufs) {
        auto unbindBuf = [&](unsigned i) {
            cache->bufAddr[i] = 0ULL;
            cache->bufStride[i] = 0u;
            cache->bufMask &= ~(1u << i);
            if (slots && i < kNMV2MaxComputeBufferSlots) {
                const uint32_t bit = 1u << i;
                if (isFrag) {
                    if (slots->fragmentTransientBuffers[i]) slots->fragmentTransientBuffers[i] = nil;
                    slots->fragmentBuffers[i] = nil;
                    slots->fragmentOffsets[i] = 0ULL;
                    slots->fragmentSizes[i] = 0ULL;
                    re->_fsBufMask &= ~bit;
                    re->_fsDirtyBufMask |= bit;
                    re->_fsDirectUboDirtyBufMask |= bit;
                } else {
                    if (slots->vertexTransientBuffers[i]) slots->vertexTransientBuffers[i] = nil;
                    slots->vertexBuffers[i] = nil;
                    slots->vertexOffsets[i] = 0ULL;
                    slots->vertexSizes[i] = 0ULL;
                    slots->vertexAttributeStrides[i] = 0u;
                    re->_vsBufMask &= ~bit;
                    re->_vsDirtyVbSlotMask |= bit;
                    re->_vsDirtyBufMask |= bit;
                    re->_vsDirectUboDirtyBufMask |= bit;
                }
            } else if (isFrag) {
                [enc setFragmentBuffer:nil offset:0u atIndex:i];
            } else {
                [enc setVertexBuffer:nil offset:0u atIndex:i];
            }
        };

        const uint32_t targetBufMask = table ? table->_bufMask : 0u;
        uint32_t clearBufs = cache->bufMask & ~targetBufMask;
        while (clearBufs) {
            const unsigned i = (unsigned)__builtin_ctz(clearBufs);
            clearBufs &= clearBufs - 1u;
            unbindBuf(i);
        }

        uint32_t bm = targetBufMask;
        while (bm) {
            const unsigned i = (unsigned)__builtin_ctz(bm);
            bm &= bm - 1u;
            const NMV2MTL4BufBinding &b = table->_buffers[i];
            NMV2Buffer *buf = b.cachedBuf;
            if (!buf) {
                if (cache->bufMask & (1u << i)) unbindBuf(i);
                continue;
            }
            if ((cache->bufMask & (1u << i)) &&
                cache->bufAddr[i] == b.gpuAddress && cache->bufStride[i] == b.attributeStride) {
                continue;
            }
            const NSUInteger prevStride = cache->bufStride[i];
            cache->bufAddr[i] = b.gpuAddress;
            cache->bufStride[i] = b.attributeStride;
            cache->bufMask |= (1u << i);
            if (slots && i < kNMV2MaxComputeBufferSlots && b.offset <= buf->_length) {
                const uint32_t bit = 1u << i;
                const uint64_t newSize = (uint64_t)(buf->_length - b.offset);
                if (isFrag) {
                    if (slots->fragmentBuffers[i] == buf && !slots->fragmentTransientBuffers[i]) {
                        slots->fragmentOffsets[i] = (uint64_t)b.offset;
                        slots->fragmentSizes[i] = newSize;
                        re->_fsBufMask |= bit;
                        re->_fsDirtyBufMask |= bit;
                        re->_fsDirectUboDirtyBufMask |= bit;
                    } else {
                        if (slots->fragmentTransientBuffers[i]) slots->fragmentTransientBuffers[i] = nil;
                        slots->fragmentBuffers[i] = buf;
                        slots->fragmentOffsets[i] = (uint64_t)b.offset;
                        slots->fragmentSizes[i] = newSize;
                        re->_fsBufMask |= bit;
                        re->_fsDirtyBufMask |= bit;
                        re->_fsDirectUboDirtyBufMask |= bit;
                        nm_v2_cb_retain_fast(ucb, buf);
                    }
                } else {
                    if (slots->vertexBuffers[i] == buf && !slots->vertexTransientBuffers[i]) {
                        slots->vertexOffsets[i] = (uint64_t)b.offset;
                        slots->vertexSizes[i] = newSize;
                        slots->vertexAttributeStrides[i] = (uint32_t)b.attributeStride;
                        re->_vsBufMask |= bit;
                        re->_vsDirtyVbSlotMask |= bit;
                        re->_vsDirtyBufMask |= bit;
                        re->_vsDirectUboDirtyBufMask |= bit;
                    } else {
                        if (slots->vertexTransientBuffers[i]) slots->vertexTransientBuffers[i] = nil;
                        slots->vertexBuffers[i] = buf;
                        slots->vertexOffsets[i] = (uint64_t)b.offset;
                        slots->vertexSizes[i] = newSize;
                        slots->vertexAttributeStrides[i] = (uint32_t)b.attributeStride;
                        re->_vsBufMask |= bit;
                        re->_vsDirtyVbSlotMask |= bit;
                        re->_vsDirtyBufMask |= bit;
                        re->_vsDirectUboDirtyBufMask |= bit;
                        nm_v2_cb_retain_fast(ucb, buf);
                    }
                }
            } else if (isFrag) {
                [enc setFragmentBuffer:buf offset:b.offset atIndex:i];
            } else if (b.attributeStride > 0u || prevStride > 0u) {
                [enc setVertexBuffer:buf
                              offset:b.offset
                     attributeStride:(b.attributeStride > 0u ? b.attributeStride : MTLAttributeStrideStatic)
                             atIndex:i];
            } else {
                [enc setVertexBuffer:buf offset:b.offset atIndex:i];
            }
        }
    }

    if (doTexs) {
        auto unbindTex = [&](unsigned i) {
            const unsigned w = i >> 6;
            const uint64_t bit = 1ULL << (i & 63u);
            cache->texRid[i] = 0ULL;
            cache->texMask[w] &= ~bit;
            if (slots && i < kNMV2MaxTextureSlots) {
                if (isFrag) {
                    slots->fragmentTextures[i] = nil;
                    if (i < 64u) re->_fsTexMaskLo &= ~bit;
                    else re->_fsTexMaskHi &= ~bit;
                    re->_fsBindlessDirty = YES;
                } else {
                    slots->vertexTextures[i] = nil;
                    if (i < 64u) re->_vsTexMaskLo &= ~bit;
                    else re->_vsTexMaskHi &= ~bit;
                    re->_vsBindlessDirty = YES;
                }
            } else if (isFrag) {
                [enc setFragmentTexture:nil atIndex:i];
            } else {
                [enc setVertexTexture:nil atIndex:i];
            }
        };

        for (unsigned w = 0u; w < 2u; ++w) {
            const uint64_t targetTexMask = table ? table->_texMask[w] : 0ULL;
            uint64_t clearTexs = cache->texMask[w] & ~targetTexMask;
            while (clearTexs) {
                const unsigned bit = (unsigned)__builtin_ctzll(clearTexs);
                clearTexs &= clearTexs - 1ULL;
                unbindTex((w << 6) | bit);
            }
            uint64_t tm = targetTexMask;
            while (tm) {
                const unsigned bit = (unsigned)__builtin_ctzll(tm);
                tm &= tm - 1ULL;
                const unsigned i = (w << 6) | bit;
                const uint64_t maskBit = 1ULL << bit;
                const NMV2MTL4TexBinding &t = table->_textures[i];
                NMV2Texture *tex = t.cachedTex;
                if (!tex) {
                    if (cache->texMask[w] & maskBit) unbindTex(i);
                    continue;
                }
                if ((cache->texMask[w] & maskBit) && cache->texRid[i] == t.rid) continue;
                cache->texRid[i] = t.rid;
                cache->texMask[w] |= maskBit;
                if (slots && i < kNMV2MaxTextureSlots) {
                    if (__builtin_expect(tex->_hasIosurfaceBacking, 0) && ucb) {
                        [ucb _recordLinearAnchorUse:tex];
                    }
                    if (__builtin_expect(tex->_ycbcrSourceTex != nil, 0)) {
                        nm_v2_refresh_ycbcr_rgb_texture(tex, ucb);
                    }
                    if (isFrag) {
                        slots->fragmentTextures[i] = tex;
                        if (i < 64u) re->_fsTexMaskLo |= maskBit;
                        else re->_fsTexMaskHi |= maskBit;
                        re->_fsBindlessDirty = YES;
                    } else {
                        slots->vertexTextures[i] = tex;
                        if (i < 64u) re->_vsTexMaskLo |= maskBit;
                        else re->_vsTexMaskHi |= maskBit;
                        re->_vsBindlessDirty = YES;
                    }
                    nm_v2_cb_retain_fast(ucb, tex);
                } else if (isFrag) {
                    [enc setFragmentTexture:tex atIndex:i];
                } else {
                    [enc setVertexTexture:tex atIndex:i];
                }
            }
        }
    }

    if (doSmps) {
        auto unbindSmp = [&](unsigned i) {
            cache->smpRid[i] = 0ULL;
            cache->smpMask &= ~(1u << i);
            if (slots && i < kNMV2MaxSamplerSlots) {
                const uint16_t sbit = (uint16_t)(1u << i);
                if (isFrag) {
                    slots->fragmentSamplers[i] = nil;
                    re->_fsSampMask &= (uint16_t)~sbit;
                    re->_fsBindlessDirty = YES;
                } else {
                    slots->vertexSamplers[i] = nil;
                    re->_vsSampMask &= (uint16_t)~sbit;
                    re->_vsBindlessDirty = YES;
                }
            } else if (isFrag) {
                [enc setFragmentSamplerState:nil atIndex:i];
            } else {
                [enc setVertexSamplerState:nil atIndex:i];
            }
        };

        const uint32_t targetSmpMask = table ? table->_smpMask : 0u;
        uint32_t clearSmps = cache->smpMask & ~targetSmpMask;
        while (clearSmps) {
            const unsigned i = (unsigned)__builtin_ctz(clearSmps);
            clearSmps &= clearSmps - 1u;
            unbindSmp(i);
        }

        uint32_t sm = targetSmpMask;
        while (sm) {
            const unsigned i = (unsigned)__builtin_ctz(sm);
            sm &= sm - 1u;
            const NMV2MTL4SmpBinding &s = table->_samplers[i];
            NMV2SamplerState *smp = s.cachedSmp;
            if (!smp) {
                if (cache->smpMask & (1u << i)) unbindSmp(i);
                continue;
            }
            if ((cache->smpMask & (1u << i)) && cache->smpRid[i] == s.rid) continue;
            cache->smpRid[i] = s.rid;
            cache->smpMask |= (1u << i);
            if (slots && i < kNMV2MaxSamplerSlots) {
                const uint16_t sbit = (uint16_t)(1u << i);
                if (isFrag) {
                    slots->fragmentSamplers[i] = smp;
                    re->_fsSampMask |= sbit;
                    re->_fsBindlessDirty = YES;
                } else {
                    slots->vertexSamplers[i] = smp;
                    re->_vsSampMask |= sbit;
                    re->_vsBindlessDirty = YES;
                }
                nm_v2_cb_retain_fast(ucb, smp);
            } else if (isFrag) {
                [enc setFragmentSamplerState:smp atIndex:i];
            } else {
                [enc setVertexSamplerState:smp atIndex:i];
            }
        }
    }
}

static inline void nm_v2_mtl4_flush_render_tables(NMV2MTL4RenderCommandEncoder *self) {
    if (self->_vt || self->_vCache.table) {
        nm_v2_mtl4_bind_render_table(self->_enc, self->_rawEnc, self->_vt, &self->_vCache, NO);
    }
    if (self->_ft || self->_fCache.table) {
        nm_v2_mtl4_bind_render_table(self->_enc, self->_rawEnc, self->_ft, &self->_fCache, YES);
    }
    self->_drewSinceBarrier = YES;
}

@implementation NMV2MTL4RenderCommandEncoder
- (instancetype)initWithDevice:(id<MTLDevice>)device
                 commandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                    underlying:(id<MTLRenderCommandEncoder>)enc {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _devState = nm_v2_state(device);
    [self _resetForCommandBuffer:cmdBuf underlying:enc];
    return self;
}

- (void)_resetForCommandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                    underlying:(id<MTLRenderCommandEncoder>)enc {
    _cmdBuf = cmdBuf;
    _enc = enc;
    _rawEnc = [enc isKindOfClass:[NMV2RenderCommandEncoder class]]
        ? (NMV2RenderCommandEncoder *)enc : nil;
    _label = nil;
    _vt = nil;
    _ft = nil;
    _tt = nil;
    _vCache.reset();
    _fCache.reset();
    _lastIdxEpoch = 0ULL;
    _lastIdxBaseVa = 0ULL;
    _lastIdxEndVa = 0ULL;
    _lastIdxBuf = nil;
    _drewSinceBarrier = NO;
    _ended = NO;
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    _label = [label copy];
    if (_label && _enc) _enc.label = _label;
}
- (nullable id<MTL4CommandBuffer>)commandBuffer { return (id<MTL4CommandBuffer>)_cmdBuf; }
- (NSUInteger)tileWidth { return _enc.tileWidth; }
- (NSUInteger)tileHeight { return _enc.tileHeight; }

- (NMV2Buffer *)_resolveDrawBuf:(uint64_t)gpuVa outOffset:(NSUInteger *)outOff {
    const uint64_t curEpoch = gNmV2Mtl4BufEpoch.load(std::memory_order_acquire);
    if (_lastIdxBuf && _lastIdxEpoch == curEpoch &&
        gpuVa >= _lastIdxBaseVa && gpuVa < _lastIdxEndVa) {
        *outOff = (NSUInteger)(gpuVa - _lastIdxBaseVa);
        return _lastIdxBuf;
    }
    uint64_t bva = 0ULL, eva = 0ULL;
    NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va_ex(_devState, gpuVa, outOff, &bva, &eva);
    if (buf) {
        _lastIdxBuf = buf;
        _lastIdxBaseVa = bva;
        _lastIdxEndVa = eva;
        _lastIdxEpoch = curEpoch;
    }
    return buf;
}

- (void)_flushArgumentTables {
    nm_v2_mtl4_flush_render_tables(self);
}

- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable atStages:(MTLRenderStages)stages {
    NMV2MTL4ArgumentTable *t = [argumentTable isKindOfClass:[NMV2MTL4ArgumentTable class]]
        ? (NMV2MTL4ArgumentTable *)argumentTable : nil;
    if (stages & MTLRenderStageVertex) _vt = t;
    if (stages & MTLRenderStageFragment) _ft = t;
    if (stages & MTLRenderStageTile) _tt = t;
}

static inline void nm_v2_mtl4_report_cb_error(id cbObj, int32_t code, NSString *message) {
    if ([cbObj isKindOfClass:[NMV2CommandBuffer class]]) {
        NMV2CommandBuffer *cb = (NMV2CommandBuffer *)cbObj;
        BOOL loggedByMakeError = NO;
        NMV2_LOCK(cb) {
            if (!cb->_error) {
                cb->_error = nm_make_error(code, message);
                loggedByMakeError = YES;
            }
        }
        if (loggedByMakeError) return;
    }
    nm_v2_oslog_err("[NM-V2 MTL4] unsupported: %s", message.UTF8String ?: "(null)");
}

- (void)setColorAttachmentMap:(nullable MTLLogicalToPhysicalColorAttachmentMap *)mapping {
    if (!mapping) return;
    for (NSUInteger i = 0; i < 8; ++i) {
        if ([mapping getPhysicalIndexForLogicalIndex:i] != i) {
            nm_v2_mtl4_report_cb_error(
                _rawEnc ? _rawEnc->_cmdBuf : nil,
                NM_V2_ERR_UNSUPPORTED,
                @"MTL4 non-identity setColorAttachmentMap: is not implemented");
            return;
        }
    }
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    [_enc setRenderPipelineState:pipelineState];
}
- (void)setViewport:(MTLViewport)viewport { [_enc setViewport:viewport]; }
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    [_enc setViewports:viewports count:count];
}
- (void)setVertexAmplificationCount:(NSUInteger)count
                       viewMappings:(nullable const MTLVertexAmplificationViewMapping *)viewMappings {
    [_enc setVertexAmplificationCount:count viewMappings:viewMappings];
}
- (void)setCullMode:(MTLCullMode)cullMode { [_enc setCullMode:cullMode]; }
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode { [_enc setDepthClipMode:depthClipMode]; }
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    [_enc setDepthBias:depthBias slopeScale:slopeScale clamp:clamp];
}
- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound {
    (void)minBound; (void)maxBound;
    nm_v2_mtl4_report_cb_error(_rawEnc ? _rawEnc->_cmdBuf : nil, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 setDepthTestMinBound: is not implemented");
}
- (void)setScissorRect:(MTLScissorRect)rect { [_enc setScissorRect:rect]; }
- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    [_enc setScissorRects:scissorRects count:count];
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode { [_enc setTriangleFillMode:fillMode]; }
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    [_enc setBlendColorRed:red green:green blue:blue alpha:alpha];
}
- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState {
    [_enc setDepthStencilState:depthStencilState];
}
- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    [_enc setStencilReferenceValue:referenceValue];
}
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue
                   backReferenceValue:(uint32_t)backReferenceValue {
    [_enc setStencilFrontReferenceValue:frontReferenceValue backReferenceValue:backReferenceValue];
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    [_enc setVisibilityResultMode:mode offset:offset];
}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    [_enc setColorStoreAction:storeAction atIndex:colorAttachmentIndex];
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction { [_enc setDepthStoreAction:storeAction]; }
- (void)setStencilStoreAction:(MTLStoreAction)storeAction { [_enc setStencilStoreAction:storeAction]; }
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    [_enc setFrontFacingWinding:frontFacingWinding];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [_enc setThreadgroupMemoryLength:length offset:offset atIndex:index];
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    (void)length; (void)index;
    nm_v2_mtl4_report_cb_error(_rawEnc ? _rawEnc->_cmdBuf : nil, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 setObjectThreadgroupMemoryLength: is not implemented");
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount {
    if (vertexCount == 0u) return;
    nm_v2_mtl4_flush_render_tables(self);
    [_enc drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount {
    if (vertexCount == 0u || instanceCount == 0u) return;
    nm_v2_mtl4_flush_render_tables(self);
    [_enc drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:instanceCount];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    if (vertexCount == 0u || instanceCount == 0u) return;
    nm_v2_mtl4_flush_render_tables(self);
    [_enc drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:instanceCount
            baseInstance:baseInstance];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(MTLGPUAddress)indirectBuffer {
    nm_v2_mtl4_flush_render_tables(self);
    NSUInteger off = 0u;
    NMV2Buffer *buf = [self _resolveDrawBuf:indirectBuffer outOffset:&off];
    if (buf) {
        [_enc drawPrimitives:primitiveType indirectBuffer:buf indirectBufferOffset:off];
    }
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength {
    (void)indexBufferLength;
    if (indexCount == 0u) return;
    nm_v2_mtl4_flush_render_tables(self);
    NSUInteger off = 0u;
    NMV2Buffer *buf = [self _resolveDrawBuf:indexBuffer outOffset:&off];
    if (buf) {
        [_enc drawIndexedPrimitives:primitiveType
                         indexCount:indexCount
                          indexType:indexType
                        indexBuffer:buf
                  indexBufferOffset:off];
    }
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
                instanceCount:(NSUInteger)instanceCount {
    (void)indexBufferLength;
    if (indexCount == 0u || instanceCount == 0u) return;
    nm_v2_mtl4_flush_render_tables(self);
    NSUInteger off = 0u;
    NMV2Buffer *buf = [self _resolveDrawBuf:indexBuffer outOffset:&off];
    if (buf) {
        [_enc drawIndexedPrimitives:primitiveType
                         indexCount:indexCount
                          indexType:indexType
                        indexBuffer:buf
                  indexBufferOffset:off
                      instanceCount:instanceCount];
    }
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    (void)indexBufferLength;
    if (indexCount == 0u || instanceCount == 0u) return;
    nm_v2_mtl4_flush_render_tables(self);
    NSUInteger off = 0u;
    NMV2Buffer *buf = [self _resolveDrawBuf:indexBuffer outOffset:&off];
    if (buf) {
        [_enc drawIndexedPrimitives:primitiveType
                         indexCount:indexCount
                          indexType:indexType
                        indexBuffer:buf
                  indexBufferOffset:off
                      instanceCount:instanceCount
                         baseVertex:baseVertex
                       baseInstance:baseInstance];
    }
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
               indirectBuffer:(MTLGPUAddress)indirectBuffer {
    (void)indexBufferLength;
    nm_v2_mtl4_flush_render_tables(self);
    NSUInteger idxOff = 0u, indOff = 0u;
    NMV2Buffer *idxBuf = [self _resolveDrawBuf:indexBuffer outOffset:&idxOff];
    NMV2Buffer *indBuf = [self _resolveDrawBuf:indirectBuffer outOffset:&indOff];
    if (idxBuf && indBuf) {
        [_enc drawIndexedPrimitives:primitiveType
                          indexType:indexType
                        indexBuffer:idxBuf
                  indexBufferOffset:idxOff
                     indirectBuffer:indBuf
               indirectBufferOffset:indOff];
    }
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                      withRange:(NSRange)executionRange {
    [self _flushArgumentTables];
    [_enc executeCommandsInBuffer:indirectCommandBuffer withRange:executionRange];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                 indirectBuffer:(MTLGPUAddress)indirectRangeBuffer {
    [self _flushArgumentTables];
    NSUInteger off = 0u;
    NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va(nm_v2_state(_device), indirectRangeBuffer, &off);
    if (buf) {
        [_enc executeCommandsInBuffer:indirectCommandBuffer
                       indirectBuffer:buf
                 indirectBufferOffset:off];
    }
}

- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)threadgroupsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup;
    nm_v2_mtl4_report_cb_error(_rawEnc ? _rawEnc->_cmdBuf : nil, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 drawMeshThreadgroups: is not implemented");
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid
threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)threadsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup;
    nm_v2_mtl4_report_cb_error(_rawEnc ? _rawEnc->_cmdBuf : nil, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 drawMeshThreads: is not implemented");
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer
                   threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                     threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)indirectBuffer; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup;
    nm_v2_mtl4_report_cb_error(_rawEnc ? _rawEnc->_cmdBuf : nil, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 drawMeshThreadgroupsWithIndirectBuffer: is not implemented");
}
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile {
    (void)threadsPerTile;
    nm_v2_mtl4_report_cb_error(_rawEnc ? _rawEnc->_cmdBuf : nil, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 dispatchThreadsPerTile: is not implemented");
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    static constexpr MTLBarrierScope kRenderTargetsScope = (MTLBarrierScope)(1UL << 2);
    const BOOL crossDomain = ((afterQueueStages & (MTLStageDispatch | MTLStageBlit)) != 0) ||
                             (afterQueueStages == 0);
    // None still orders execution. Use the conservative A740 barrier until
    // a narrower execution-only path is proven for this pair of stages.
    (void)visibilityOptions;
    const MTLBarrierScope scope = (crossDomain || (afterQueueStages & MTLStageFragment) != 0)
        ? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures | kRenderTargetsScope)
        : (MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
    [_enc memoryBarrierWithScope:scope
                     afterStages:nm_v2_mtl4_to_render_stages(afterQueueStages)
                    beforeStages:nm_v2_mtl4_to_render_stages(beforeStages)];
    _drewSinceBarrier = NO;
}

- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    static constexpr MTLBarrierScope kRenderTargetsScope = (MTLBarrierScope)(1UL << 2);
    if (!_drewSinceBarrier) return;
    const BOOL crossDomain = ((beforeQueueStages & (MTLStageDispatch | MTLStageBlit)) != 0) ||
                             (beforeQueueStages == 0);
    // None still orders execution. Use the conservative A740 barrier until
    // a narrower execution-only path is proven for this pair of stages.
    (void)visibilityOptions;
    const MTLBarrierScope scope = (crossDomain || (afterStages & MTLStageFragment) != 0)
        ? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures | kRenderTargetsScope)
        : (MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
    [_enc memoryBarrierWithScope:scope
                     afterStages:nm_v2_mtl4_to_render_stages(afterStages)
                    beforeStages:nm_v2_mtl4_to_render_stages(beforeQueueStages)];
    _drewSinceBarrier = NO;
}

- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    static constexpr MTLBarrierScope kRenderTargetsScope = (MTLBarrierScope)(1UL << 2);
    (void)visibilityOptions;
    if (!_drewSinceBarrier) return;
    const MTLBarrierScope scope = ((afterEncoderStages & MTLStageFragment) != 0)
        ? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures | kRenderTargetsScope)
        : (MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
    [_enc memoryBarrierWithScope:scope
                     afterStages:nm_v2_mtl4_to_render_stages(afterEncoderStages)
                    beforeStages:nm_v2_mtl4_to_render_stages(beforeEncoderStages)];
    _drewSinceBarrier = NO;
}

- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)stages {
    [_enc updateFence:fence afterStages:nm_v2_mtl4_to_render_stages(stages)];
}

- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)stages {
    [_enc waitForFence:fence beforeStages:nm_v2_mtl4_to_render_stages(stages)];
}

- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                           afterStage:(MTLRenderStages)stage
                             intoHeap:(id<MTL4CounterHeap>)counterHeap
                              atIndex:(NSUInteger)index {
    (void)granularity; (void)stage;
    if ([counterHeap isKindOfClass:[NMV2MTL4CounterHeap class]]) {
        [(NMV2MTL4CounterHeap *)counterHeap writeTimestampAtIndex:index];
    }
}

- (void)insertDebugSignpost:(NSString *)string { [_enc insertDebugSignpost:string]; }
- (void)pushDebugGroup:(NSString *)string { [_enc pushDebugGroup:string]; }
- (void)popDebugGroup { [_enc popDebugGroup]; }

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    _rawEnc = nil;
    [_enc endEncoding];
    _enc = nil;
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4ComputeCommandEncoder (unified Compute + Blit)
// ---------------------------------------------------------------------------

@interface NMV2MTL4ComputeCommandEncoder : NMV2Object <MTL4ComputeCommandEncoder> {
@public
    __strong id<MTLDevice> _device;
    __weak NMV2MTL4CommandBuffer *_cmdBuf;
    __strong id<MTLCommandBuffer> _underlyingCB;
    __strong id<MTLComputeCommandEncoder> _computeEnc;
    __unsafe_unretained NMV2ComputeCommandEncoder *_rawComputeEnc;
    __strong id<MTLBlitCommandEncoder> _blitEnc;
    __strong id<MTLComputePipelineState> _pso;
    __strong NMV2MTL4ArgumentTable *_argTable;
    NSString *_label;
    std::vector<NSUInteger> _tgMem;
    NMV2MTL4StageCache _cCache;
    BOOL _ended;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                 commandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB;
- (void)_resetForCommandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB;
@end

@implementation NMV2MTL4ComputeCommandEncoder
- (instancetype)initWithDevice:(id<MTLDevice>)device
                 commandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB {
    self = [super init];
    if (!self) return nil;
    _device = device;
    [self _resetForCommandBuffer:cmdBuf underlyingCB:underlyingCB];
    return self;
}

- (void)_resetForCommandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB {
    _cmdBuf = cmdBuf;
    _underlyingCB = underlyingCB;
    _computeEnc = nil;
    _rawComputeEnc = nil;
    _blitEnc = nil;
    _pso = nil;
    _argTable = nil;
    _label = nil;
    _tgMem.clear();
    _cCache.reset();
    _ended = NO;
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    _label = [label copy];
    if (_label) {
        if (_computeEnc) _computeEnc.label = _label;
        if (_blitEnc) _blitEnc.label = _label;
    }
}
- (nullable id<MTL4CommandBuffer>)commandBuffer { return (id<MTL4CommandBuffer>)_cmdBuf; }
- (MTLStages)stages { return MTLStageDispatch | MTLStageBlit; }

- (id<MTLComputeCommandEncoder>)_ensureCompute {
    if (_ended) return nil;
    if (_blitEnc) {
        [_blitEnc endEncoding];
        _blitEnc = nil;
    }
    if (!_computeEnc) {
        _computeEnc = [_underlyingCB computeCommandEncoder];
        _rawComputeEnc = [_computeEnc isKindOfClass:[NMV2ComputeCommandEncoder class]]
            ? (NMV2ComputeCommandEncoder *)_computeEnc : nil;
        _cCache.reset(); // A blit split creates a fresh encoder with no bindings.
        if (_label) _computeEnc.label = _label;
        if (_pso) [_computeEnc setComputePipelineState:_pso];
        for (NSUInteger i = 0u; i < _tgMem.size(); ++i) {
            if (_tgMem[i] > 0u) [_computeEnc setThreadgroupMemoryLength:_tgMem[i] atIndex:i];
        }
    }
    return _computeEnc;
}

- (id<MTLBlitCommandEncoder>)_ensureBlit {
    if (_ended) return nil;
    if (_computeEnc) {
        [_computeEnc endEncoding];
        _computeEnc = nil;
        _rawComputeEnc = nil;
    }
    if (!_blitEnc) {
        _blitEnc = [_underlyingCB blitCommandEncoder];
        if (_label) _blitEnc.label = _label;
    }
    return _blitEnc;
}

static inline void nm_v2_mtl4_flush_compute_args(id<MTLComputeCommandEncoder> ce,
                                                 NMV2ComputeCommandEncoder *rawCe,
                                                 NMV2MTL4ArgumentTable *table,
                                                 NMV2MTL4StageCache *cache) {
    if (!ce) return;
    const BOOL sameTable = (cache->table == table);
    if (!table) {
        if (sameTable && cache->bufMask == 0u &&
            cache->texMask[0] == 0ULL && cache->texMask[1] == 0ULL && cache->smpMask == 0u) {
            return;
        }
    } else if (sameTable && cache->gen == table->_gen) {
        return;
    }
    const BOOL doBufs = !sameTable || !table || cache->bufGen != table->_bufGen;
    const BOOL doTexs = !sameTable || !table || cache->texGen != table->_texGen;
    const BOOL doSmps = !sameTable || !table || cache->smpGen != table->_smpGen;
    if (!sameTable) cache->table = table;
    cache->gen = table ? table->_gen : 0ULL;
    cache->bufGen = table ? table->_bufGen : 0ULL;
    cache->texGen = table ? table->_texGen : 0ULL;
    cache->smpGen = table ? table->_smpGen : 0ULL;

    NMV2CommandBuffer *ucb = rawCe ? rawCe->_cmdBuf : nil;

    if (doBufs) {
        const uint32_t targetBufMask = table ? table->_bufMask : 0u;
        uint32_t clearBufs = cache->bufMask & ~targetBufMask;
        while (clearBufs) {
            const unsigned i = (unsigned)__builtin_ctz(clearBufs);
            clearBufs &= clearBufs - 1u;
            cache->bufAddr[i] = 0ULL;
            cache->bufMask &= ~(1u << i);
            if (rawCe && i < kNMV2MaxComputeBufferSlots) {
                if (rawCe->_boundInlineBytes[i]) rawCe->_boundInlineBytes[i] = nil;
                rawCe->_boundTransientBuffers[i] = nil;
                rawCe->_boundBuffers[i] = nil;
                rawCe->_boundOffsets[i] = 0ULL;
                rawCe->_boundSizes[i] = 0ULL;
                rawCe->_csBufMask &= ~(1u << i);
                rawCe->_csDirtyBufMask |= (1u << i);
            } else {
                [ce setBuffer:nil offset:0u atIndex:i];
            }
        }
        uint32_t bm = targetBufMask;
        while (bm) {
            const unsigned i = (unsigned)__builtin_ctz(bm);
            bm &= bm - 1u;
            const NMV2MTL4BufBinding &b = table->_buffers[i];
            NMV2Buffer *buf = b.cachedBuf;
            if (!buf) {
                if (cache->bufMask & (1u << i)) {
                    cache->bufAddr[i] = 0ULL;
                    cache->bufMask &= ~(1u << i);
                    if (rawCe && i < kNMV2MaxComputeBufferSlots) {
                        if (rawCe->_boundInlineBytes[i]) rawCe->_boundInlineBytes[i] = nil;
                        rawCe->_boundTransientBuffers[i] = nil;
                        rawCe->_boundBuffers[i] = nil;
                        rawCe->_boundOffsets[i] = 0ULL;
                        rawCe->_boundSizes[i] = 0ULL;
                        rawCe->_csBufMask &= ~(1u << i);
                        rawCe->_csDirtyBufMask |= (1u << i);
                    } else {
                        [ce setBuffer:nil offset:0u atIndex:i];
                    }
                }
                continue;
            }
            if ((cache->bufMask & (1u << i)) && cache->bufAddr[i] == b.gpuAddress) continue;
            cache->bufAddr[i] = b.gpuAddress;
            cache->bufMask |= (1u << i);
            if (rawCe && i < kNMV2MaxComputeBufferSlots && b.offset <= buf->_length) {
                const uint32_t bit = 1u << i;
                const uint64_t newSize = (uint64_t)(buf->_length - b.offset);
                if (rawCe->_boundBuffers[i] == buf &&
                    !rawCe->_boundTransientBuffers[i] &&
                    !rawCe->_boundInlineBytes[i]) {
                    rawCe->_boundOffsets[i] = (uint64_t)b.offset;
                    rawCe->_boundSizes[i] = newSize;
                    rawCe->_csBufMask |= bit;
                    rawCe->_csDirtyBufMask |= bit;
                } else {
                    if (rawCe->_boundInlineBytes[i]) rawCe->_boundInlineBytes[i] = nil;
                    rawCe->_boundTransientBuffers[i] = nil;
                    rawCe->_boundBuffers[i] = buf;
                    rawCe->_boundOffsets[i] = (uint64_t)b.offset;
                    rawCe->_boundSizes[i] = newSize;
                    rawCe->_csBufMask |= bit;
                    rawCe->_csDirtyBufMask |= bit;
                    if (ucb) nm_v2_cb_retain_fast(ucb, buf);
                }
            } else {
                [ce setBuffer:buf offset:b.offset atIndex:i];
            }
        }
    }

    if (doTexs) {
        for (unsigned w = 0u; w < 2u; ++w) {
            const uint64_t targetTexMask = table ? table->_texMask[w] : 0ULL;
            uint64_t clearTexs = cache->texMask[w] & ~targetTexMask;
            while (clearTexs) {
                const unsigned bit = (unsigned)__builtin_ctzll(clearTexs);
                clearTexs &= clearTexs - 1ULL;
                const unsigned i = (w << 6) | bit;
                const uint64_t maskBit = 1ULL << bit;
                cache->texRid[i] = 0ULL;
                cache->texMask[w] &= ~maskBit;
                if (rawCe && i < kNMV2MaxTextureSlots) {
                    rawCe->_boundTextures[i] = nil;
                    if (w == 0u) rawCe->_csTexMaskLo &= ~maskBit;
                    else rawCe->_csTexMaskHi &= ~maskBit;
                    rawCe->_csBindlessDirty = YES;
                } else {
                    [ce setTexture:nil atIndex:i];
                }
            }
            uint64_t tm = targetTexMask;
            while (tm) {
                const unsigned bit = (unsigned)__builtin_ctzll(tm);
                tm &= tm - 1ULL;
                const unsigned i = (w << 6) | bit;
                const uint64_t maskBit = 1ULL << bit;
                const NMV2MTL4TexBinding &t = table->_textures[i];
                NMV2Texture *tex = t.cachedTex;
                if (!tex) {
                    if (cache->texMask[w] & maskBit) {
                        cache->texRid[i] = 0ULL;
                        cache->texMask[w] &= ~maskBit;
                        if (rawCe && i < kNMV2MaxTextureSlots) {
                            rawCe->_boundTextures[i] = nil;
                            if (w == 0u) rawCe->_csTexMaskLo &= ~maskBit;
                            else rawCe->_csTexMaskHi &= ~maskBit;
                            rawCe->_csBindlessDirty = YES;
                        } else {
                            [ce setTexture:nil atIndex:i];
                        }
                    }
                    continue;
                }
                if ((cache->texMask[w] & maskBit) && cache->texRid[i] == t.rid) continue;
                cache->texRid[i] = t.rid;
                cache->texMask[w] |= maskBit;
                if (rawCe && i < kNMV2MaxTextureSlots &&
                    __builtin_expect(tex->_ycbcrSourceTex == nil &&
                                     !tex->_hasIosurfaceBacking &&
                                     !(tex->_wsUbwcCandidate && !tex->_gpuReadOnly) &&
                                     nm_v2_texture_gpu_rot_root(tex) == nil, 1)) {
                    if (rawCe->_boundTextures[i] != tex) {
                        rawCe->_boundTextures[i] = tex;
                        if (w == 0u) rawCe->_csTexMaskLo |= maskBit;
                        else rawCe->_csTexMaskHi |= maskBit;
                        rawCe->_csBindlessDirty = YES;
                        if (ucb) nm_v2_cb_retain_fast(ucb, tex);
                    }
                } else {
                    [ce setTexture:tex atIndex:i];
                }
            }
        }
    }

    if (doSmps) {
        const uint32_t targetSmpMask = table ? table->_smpMask : 0u;
        uint32_t clearSmps = cache->smpMask & ~targetSmpMask;
        while (clearSmps) {
            const unsigned i = (unsigned)__builtin_ctz(clearSmps);
            clearSmps &= clearSmps - 1u;
            cache->smpRid[i] = 0ULL;
            cache->smpMask &= ~(1u << i);
            if (rawCe && i < kNMV2MaxSamplerSlots) {
                rawCe->_boundSamplers[i] = nil;
                rawCe->_csSampMask &= (uint16_t)~(1u << i);
                rawCe->_csBindlessDirty = YES;
            } else {
                [ce setSamplerState:nil atIndex:i];
            }
        }
        uint32_t sm = targetSmpMask;
        while (sm) {
            const unsigned i = (unsigned)__builtin_ctz(sm);
            sm &= sm - 1u;
            const NMV2MTL4SmpBinding &s = table->_samplers[i];
            NMV2SamplerState *smp = s.cachedSmp;
            if (!smp) {
                if (cache->smpMask & (1u << i)) {
                    cache->smpRid[i] = 0ULL;
                    cache->smpMask &= ~(1u << i);
                    if (rawCe && i < kNMV2MaxSamplerSlots) {
                        rawCe->_boundSamplers[i] = nil;
                        rawCe->_csSampMask &= (uint16_t)~(1u << i);
                        rawCe->_csBindlessDirty = YES;
                    } else {
                        [ce setSamplerState:nil atIndex:i];
                    }
                }
                continue;
            }
            if ((cache->smpMask & (1u << i)) && cache->smpRid[i] == s.rid) continue;
            cache->smpRid[i] = s.rid;
            cache->smpMask |= (1u << i);
            if (rawCe && i < kNMV2MaxSamplerSlots) {
                if (rawCe->_boundSamplers[i] != smp) {
                    rawCe->_boundSamplers[i] = smp;
                    rawCe->_csSampMask |= (uint16_t)(1u << i);
                    rawCe->_csBindlessDirty = YES;
                    if (ucb) nm_v2_cb_retain_fast(ucb, smp);
                }
            } else {
                [ce setSamplerState:smp atIndex:i];
            }
        }
    }
}

- (void)_flushComputeArgs:(id<MTLComputeCommandEncoder>)ce {
    nm_v2_mtl4_flush_compute_args(ce, _rawComputeEnc, _argTable, &_cCache);
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    _pso = state;
    if (_computeEnc) [_computeEnc setComputePipelineState:state];
}

- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable {
    if (argumentTable == _argTable) return;
    _argTable = [argumentTable isKindOfClass:[NMV2MTL4ArgumentTable class]]
        ? (NMV2MTL4ArgumentTable *)argumentTable : nil;
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= _tgMem.size()) _tgMem.resize(index + 1u, 0u);
    _tgMem[index] = length;
    if (_computeEnc) [_computeEnc setThreadgroupMemoryLength:length atIndex:index];
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    id<MTLComputeCommandEncoder> ce = [self _ensureCompute];
    [ce setImageblockWidth:width height:height];
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    id<MTLComputeCommandEncoder> ce = _computeEnc ?: [self _ensureCompute];
    nm_v2_mtl4_flush_compute_args(ce, _rawComputeEnc, _argTable, &_cCache);
    [ce dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    id<MTLComputeCommandEncoder> ce = _computeEnc ?: [self _ensureCompute];
    nm_v2_mtl4_flush_compute_args(ce, _rawComputeEnc, _argTable, &_cCache);
    [ce dispatchThreadgroups:threadgroupsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    id<MTLComputeCommandEncoder> ce = _computeEnc ?: [self _ensureCompute];
    nm_v2_mtl4_flush_compute_args(ce, _rawComputeEnc, _argTable, &_cCache);
    NSUInteger off = 0u;
    NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va(nm_v2_state(_device), indirectBuffer, &off);
    if (buf) {
        [ce dispatchThreadgroupsWithIndirectBuffer:buf
                              indirectBufferOffset:off
                             threadsPerThreadgroup:threadsPerThreadgroup];
    }
}

- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer {
    (void)indirectBuffer;
    nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 dispatchThreadsWithIndirectBuffer: is not implemented");
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                      withRange:(NSRange)executionRange {
    id<MTLComputeCommandEncoder> ce = [self _ensureCompute];
    [self _flushComputeArgs:ce];
    [ce executeCommandsInBuffer:indirectCommandBuffer withRange:executionRange];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer
                 indirectBuffer:(MTLGPUAddress)indirectRangeBuffer {
    id<MTLComputeCommandEncoder> ce = [self _ensureCompute];
    [self _flushComputeArgs:ce];
    NSUInteger off = 0u;
    NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va(nm_v2_state(_device), indirectRangeBuffer, &off);
    if (buf) {
        [ce executeCommandsInBuffer:indirectCommandbuffer indirectBuffer:buf indirectBufferOffset:off];
    }
}

// --- Blit / Copy operations unified onto MTL4ComputeCommandEncoder ---

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
              toTexture:(id<MTLTexture>)destinationTexture {
    [[self _ensureBlit] copyFromTexture:sourceTexture toTexture:destinationTexture];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount {
    [[self _ensureBlit] copyFromTexture:sourceTexture
                            sourceSlice:sourceSlice
                            sourceLevel:sourceLevel
                              toTexture:destinationTexture
                       destinationSlice:destinationSlice
                       destinationLevel:destinationLevel
                             sliceCount:sliceCount
                             levelCount:levelCount];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    [[self _ensureBlit] copyFromTexture:sourceTexture
                            sourceSlice:sourceSlice
                            sourceLevel:sourceLevel
                           sourceOrigin:sourceOrigin
                             sourceSize:sourceSize
                              toTexture:destinationTexture
                       destinationSlice:destinationSlice
                       destinationLevel:destinationLevel
                      destinationOrigin:destinationOrigin];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    [[self _ensureBlit] copyFromTexture:sourceTexture
                            sourceSlice:sourceSlice
                            sourceLevel:sourceLevel
                           sourceOrigin:sourceOrigin
                             sourceSize:sourceSize
                               toBuffer:destinationBuffer
                      destinationOffset:destinationOffset
                 destinationBytesPerRow:destinationBytesPerRow
               destinationBytesPerImage:destinationBytesPerImage];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                options:(MTLBlitOption)options {
    [[self _ensureBlit] copyFromTexture:sourceTexture
                            sourceSlice:sourceSlice
                            sourceLevel:sourceLevel
                           sourceOrigin:sourceOrigin
                             sourceSize:sourceSize
                               toBuffer:destinationBuffer
                      destinationOffset:destinationOffset
                 destinationBytesPerRow:destinationBytesPerRow
               destinationBytesPerImage:destinationBytesPerImage
                                options:options];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    [[self _ensureBlit] copyFromBuffer:sourceBuffer
                          sourceOffset:sourceOffset
                              toBuffer:destinationBuffer
                     destinationOffset:destinationOffset
                                  size:size];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin {
    [[self _ensureBlit] copyFromBuffer:sourceBuffer
                          sourceOffset:sourceOffset
                     sourceBytesPerRow:sourceBytesPerRow
                   sourceBytesPerImage:sourceBytesPerImage
                            sourceSize:sourceSize
                             toTexture:destinationTexture
                      destinationSlice:destinationSlice
                      destinationLevel:destinationLevel
                     destinationOrigin:destinationOrigin];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
               options:(MTLBlitOption)options {
    [[self _ensureBlit] copyFromBuffer:sourceBuffer
                          sourceOffset:sourceOffset
                     sourceBytesPerRow:sourceBytesPerRow
                   sourceBytesPerImage:sourceBytesPerImage
                            sourceSize:sourceSize
                             toTexture:destinationTexture
                      destinationSlice:destinationSlice
                      destinationLevel:destinationLevel
                     destinationOrigin:destinationOrigin
                               options:options];
}

- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents *)sourceOrigin
      sourceDimensions:(MTLTensorExtents *)sourceDimensions
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents *)destinationOrigin
 destinationDimensions:(MTLTensorExtents *)destinationDimensions {
    id<MTLBlitCommandEncoder> be = [self _ensureBlit];
    nm_v2_mtl4_encode_copy_tensor(be, sourceTensor, sourceOrigin, sourceDimensions,
                                  destinationTensor, destinationOrigin, destinationDimensions);
}

- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents *)sourceOrigin
      sourceDimensions:(MTLTensorExtents *)sourceDimensions
           sourcePlane:(MTLTensorPlaneType)sourcePlane
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents *)destinationOrigin
 destinationDimensions:(MTLTensorExtents *)destinationDimensions
      destinationPlane:(MTLTensorPlaneType)destinationPlane {
    if (sourcePlane != MTLTensorPlaneTypeData || destinationPlane != MTLTensorPlaneTypeData) return;
    [self copyFromTensor:sourceTensor sourceOrigin:sourceOrigin sourceDimensions:sourceDimensions
                toTensor:destinationTensor destinationOrigin:destinationOrigin destinationDimensions:destinationDimensions];
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    [[self _ensureBlit] generateMipmapsForTexture:texture];
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    [[self _ensureBlit] fillBuffer:buffer range:range value:value];
}

- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture {
    [[self _ensureBlit] optimizeContentsForGPUAccess:texture];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [[self _ensureBlit] optimizeContentsForGPUAccess:texture slice:slice level:level];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture {
    [[self _ensureBlit] optimizeContentsForCPUAccess:texture];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [[self _ensureBlit] optimizeContentsForCPUAccess:texture slice:slice level:level];
}

- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    [[self _ensureBlit] resetCommandsInBuffer:buffer withRange:range];
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)sourceRange
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)destinationIndex {
    [[self _ensureBlit] copyIndirectCommandBuffer:source
                                      sourceRange:sourceRange
                                      destination:destination
                                 destinationIndex:destinationIndex];
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                            withRange:(NSRange)range {
    [[self _ensureBlit] optimizeIndirectCommandBuffer:indirectCommandBuffer withRange:range];
}

// Acceleration structures are outside the frontend subset.
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    (void)accelerationStructure; (void)descriptor; (void)scratchBuffer;
    nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 buildAccelerationStructure: is not implemented");
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    (void)sourceAccelerationStructure; (void)descriptor;
    (void)destinationAccelerationStructure; (void)scratchBuffer;
    nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 refitAccelerationStructure: is not implemented");
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer
                           options:(MTLAccelerationStructureRefitOptions)options {
    (void)sourceAccelerationStructure; (void)descriptor;
    (void)destinationAccelerationStructure; (void)scratchBuffer; (void)options;
    nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 refitAccelerationStructure: is not implemented");
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    (void)sourceAccelerationStructure; (void)destinationAccelerationStructure;
    nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 copyAccelerationStructure: is not implemented");
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(MTL4BufferRange)buffer {
    (void)accelerationStructure; (void)buffer;
    nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 writeCompactedAccelerationStructureSize: is not implemented");
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    (void)sourceAccelerationStructure; (void)destinationAccelerationStructure;
    nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_UNSUPPORTED,
                               @"MTL4 copyAndCompactAccelerationStructure: is not implemented");
}

// --- Barriers, fences, timestamps ---
- (void)_emitBarrierAfterStages:(MTLStages)afterStages
                   beforeStages:(MTLStages)beforeStages
                     visibility:(MTL4VisibilityOptions)visibilityOptions {
    (void)visibilityOptions;
    if (_ended) return;
    // Any barrier involving non-dispatch stages (Render/Blit) or unspecified stages needs a full
    // CCU+UCHE+WFI barrier (flushMode=1). Pure Dispatch->Dispatch stays on compute-only UCHE (4).
    const MTLStages kNonDispatch = MTLStageVertex | MTLStageFragment | MTLStageTile |
                                   MTLStageObject | MTLStageMesh | MTLStageBlit;
    const BOOL crossDomain = ((afterStages & kNonDispatch) != 0) ||
                             ((beforeStages & kNonDispatch) != 0) ||
                             (afterStages == 0) || (beforeStages == 0);
    const uint32_t flushMode = crossDomain ? 1u : 4u;
    if ([_underlyingCB isKindOfClass:[NMV2CommandBuffer class]]) {
        NMV2CommandBuffer *cb = (NMV2CommandBuffer *)_underlyingCB;
        if (cb->_batch) {
            const int32_t rc = nm_v2_batch_barrier(cb->_batch, flushMode, 1u);
            if (rc != NM_V2_OK) {
                NMV2_LOCK(cb) {
                    if (!cb->_error) cb->_error = nm_make_error(rc, @"MTL4 compute barrier failed");
                }
                return;
            }
            cb->_hasGpuCommands = YES;
        }
        return;
    }
    [[self _ensureCompute] memoryBarrierWithScope:(MTLBarrierScopeBuffers | MTLBarrierScopeTextures)];
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self _emitBarrierAfterStages:afterQueueStages
                     beforeStages:beforeStages
                       visibility:visibilityOptions];
}
- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self _emitBarrierAfterStages:afterStages
                     beforeStages:beforeQueueStages
                       visibility:visibilityOptions];
}
- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self _emitBarrierAfterStages:afterEncoderStages
                     beforeStages:beforeEncoderStages
                       visibility:visibilityOptions];
}

static inline uint32_t nm_v2_mtl4_to_nm_stage_mask(MTLStages stages, uint32_t defaultMask) {
    uint32_t mask = 0u;
    if (stages & MTLStageDispatch) mask |= NM_V2_STAGE_COMPUTE;
    if (stages & MTLStageBlit) mask |= NM_V2_STAGE_BLIT;
    if (stages & (MTLStageVertex | MTLStageObject | MTLStageMesh)) mask |= NM_V2_STAGE_VERTEX;
    if (stages & (MTLStageFragment | MTLStageTile)) mask |= NM_V2_STAGE_FRAGMENT;
    return mask ? mask : defaultMask;
}

static inline BOOL nm_v2_mtl4_emit_fence_sync(id<MTLCommandBuffer> underlyingCB,
                                              id<MTLFence> fence,
                                              BOOL isUpdate,
                                              MTLStages stages,
                                              uint32_t defaultMask, int32_t *outRc = nullptr) {
    if (![underlyingCB isKindOfClass:[NMV2CommandBuffer class]] ||
        ![fence isKindOfClass:[NMV2Fence class]]) {
        return NO;
    }
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)underlyingCB;
    if (!cb->_batch) return NO;
    NMV2Fence *f = (NMV2Fence *)fence;
    const uint32_t stageMask = nm_v2_mtl4_to_nm_stage_mask(stages, defaultMask);
    nm_v2_note_sync_diag(g_nm_diag_fence_syncs);
    [cb->_retainedObjects addObject:fence];
    int32_t rc;
    if (isUpdate) {
        const BOOL pureCompute = (stageMask == NM_V2_STAGE_COMPUTE);
        const uint32_t hints = pureCompute ? (1u | 2u | 128u) : 0u;
        rc = nm_v2_batch_fence_sync_scoped(cb->_batch, 1u, stageMask,
                                      pureCompute ? NM_V2_STAGE_COMPUTE : 0u, hints);
    } else {
        const uint32_t src = f->_lastSignalStages.load(std::memory_order_acquire);
        const uint32_t spStages = NM_V2_STAGE_COMPUTE | NM_V2_STAGE_VERTEX | NM_V2_STAGE_FRAGMENT;
        const uint32_t hints = (stageMask == NM_V2_STAGE_COMPUTE && src != 0u &&
                                (src & ~spStages) == 0u) ? (1u | 2u | 128u) : 0u;
        rc = nm_v2_batch_fence_sync_scoped(cb->_batch, 0u, src, stageMask, hints);
    }
    if (outRc) *outRc = rc;
    if (rc != NM_V2_OK) {
        NMV2_LOCK(cb) {
            if (!cb->_error) cb->_error = nm_make_error(rc, @"Metal 4 fence encoding failed");
        }
        return YES; // handled here, don't append a second fence via fallback
    }
    if (isUpdate) f->_lastSignalStages.store(stageMask, std::memory_order_release);
    cb->_hasGpuCommands = YES;
    return YES;
}

- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)stages {
    if (_ended || !fence) return;
    if (nm_v2_mtl4_emit_fence_sync(_underlyingCB, fence, YES, stages,
                                   NM_V2_STAGE_COMPUTE | NM_V2_STAGE_BLIT)) {
        return;
    }
    if (_computeEnc) [_computeEnc updateFence:fence];
    else if (_blitEnc) [_blitEnc updateFence:fence];
    else if ((stages & MTLStageBlit) && !(stages & MTLStageDispatch)) [[self _ensureBlit] updateFence:fence];
    else [[self _ensureCompute] updateFence:fence];
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)stages {
    if (_ended || !fence) return;
    if (nm_v2_mtl4_emit_fence_sync(_underlyingCB, fence, NO, stages,
                                   NM_V2_STAGE_COMPUTE | NM_V2_STAGE_BLIT)) {
        return;
    }
    if (_computeEnc) [_computeEnc waitForFence:fence];
    else if (_blitEnc) [_blitEnc waitForFence:fence];
    else if ((stages & MTLStageBlit) && !(stages & MTLStageDispatch)) [[self _ensureBlit] waitForFence:fence];
    else [[self _ensureCompute] waitForFence:fence];
}

- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                             intoHeap:(id<MTL4CounterHeap>)counterHeap
                              atIndex:(NSUInteger)index {
    (void)granularity;
    if ([counterHeap isKindOfClass:[NMV2MTL4CounterHeap class]]) {
        [(NMV2MTL4CounterHeap *)counterHeap writeTimestampAtIndex:index];
    }
}

- (void)insertDebugSignpost:(NSString *)string {
    if (_computeEnc) [_computeEnc insertDebugSignpost:string];
    else if (_blitEnc) [_blitEnc insertDebugSignpost:string];
}
- (void)pushDebugGroup:(NSString *)string {
    if (_computeEnc) [_computeEnc pushDebugGroup:string];
    else if (_blitEnc) [_blitEnc pushDebugGroup:string];
}
- (void)popDebugGroup {
    if (_computeEnc) [_computeEnc popDebugGroup];
    else if (_blitEnc) [_blitEnc popDebugGroup];
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    _rawComputeEnc = nil;
    if (_computeEnc) { [_computeEnc endEncoding]; _computeEnc = nil; }
    if (_blitEnc) { [_blitEnc endEncoding]; _blitEnc = nil; }
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4CommandBuffer
// ---------------------------------------------------------------------------

static void nm_v2_mtl4_fill_rpd(MTLRenderPassDescriptor *rpd,
                                MTL4RenderPassDescriptor *d4,
                                uint8_t *ioUsedColorMask,
                                BOOL *ioUsedDepth,
                                BOOL *ioUsedStencil,
                                BOOL *ioUsedSamplePositions) {
    // Clear previously-used slots so we can reuse a single MTLRenderPassDescriptor across passes.
    uint8_t prevColors = *ioUsedColorMask;
    uint8_t newColors = 0u;
    if (d4) {
        for (NSUInteger i = 0u; i < 8u; ++i) {
            MTLRenderPassColorAttachmentDescriptor *src = d4.colorAttachments[i];
            if (!src || (!src.texture && !src.resolveTexture)) {
                if (prevColors & (1u << i)) {
                    MTLRenderPassColorAttachmentDescriptor *dst = rpd.colorAttachments[i];
                    dst.texture = nil;
                    dst.resolveTexture = nil;
                }
                continue;
            }
            newColors |= (uint8_t)(1u << i);
            MTLRenderPassColorAttachmentDescriptor *dst = rpd.colorAttachments[i];
            dst.texture = src.texture;
            dst.level = src.level;
            dst.slice = src.slice;
            dst.depthPlane = src.depthPlane;
            dst.resolveTexture = src.resolveTexture;
            dst.resolveLevel = src.resolveLevel;
            dst.resolveSlice = src.resolveSlice;
            dst.resolveDepthPlane = src.resolveDepthPlane;
            dst.loadAction = src.loadAction;
            dst.storeAction = src.storeAction;
            dst.storeActionOptions = src.storeActionOptions;
            dst.clearColor = src.clearColor;
        }
    } else if (prevColors) {
        for (NSUInteger i = 0u; i < 8u; ++i) {
            if (prevColors & (1u << i)) {
                MTLRenderPassColorAttachmentDescriptor *dst = rpd.colorAttachments[i];
                dst.texture = nil;
                dst.resolveTexture = nil;
            }
        }
    }
    *ioUsedColorMask = newColors;

    if (d4 && d4.depthAttachment && (d4.depthAttachment.texture || d4.depthAttachment.resolveTexture)) {
        MTLRenderPassDepthAttachmentDescriptor *src = d4.depthAttachment;
        MTLRenderPassDepthAttachmentDescriptor *dst = rpd.depthAttachment;
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.loadAction = src.loadAction;
        dst.storeAction = src.storeAction;
        dst.storeActionOptions = src.storeActionOptions;
        dst.clearDepth = src.clearDepth;
        dst.depthResolveFilter = src.depthResolveFilter;
        *ioUsedDepth = YES;
    } else if (*ioUsedDepth) {
        rpd.depthAttachment.texture = nil;
        rpd.depthAttachment.resolveTexture = nil;
        *ioUsedDepth = NO;
    }

    if (d4 && d4.stencilAttachment && (d4.stencilAttachment.texture || d4.stencilAttachment.resolveTexture)) {
        MTLRenderPassStencilAttachmentDescriptor *src = d4.stencilAttachment;
        MTLRenderPassStencilAttachmentDescriptor *dst = rpd.stencilAttachment;
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.loadAction = src.loadAction;
        dst.storeAction = src.storeAction;
        dst.storeActionOptions = src.storeActionOptions;
        dst.clearStencil = src.clearStencil;
        dst.stencilResolveFilter = src.stencilResolveFilter;
        *ioUsedStencil = YES;
    } else if (*ioUsedStencil) {
        rpd.stencilAttachment.texture = nil;
        rpd.stencilAttachment.resolveTexture = nil;
        *ioUsedStencil = NO;
    }

    if (d4) {
        rpd.visibilityResultBuffer = d4.visibilityResultBuffer;
        rpd.renderTargetArrayLength = d4.renderTargetArrayLength;
        rpd.renderTargetWidth = d4.renderTargetWidth;
        rpd.renderTargetHeight = d4.renderTargetHeight;
        rpd.defaultRasterSampleCount = d4.defaultRasterSampleCount;
        rpd.imageblockSampleLength = d4.imageblockSampleLength;
        rpd.threadgroupMemoryLength = d4.threadgroupMemoryLength;
        rpd.tileWidth = d4.tileWidth;
        rpd.tileHeight = d4.tileHeight;
        rpd.rasterizationRateMap = d4.rasterizationRateMap;
        const NSUInteger spCount = [d4 getSamplePositions:nullptr count:0u];
        if (spCount > 0u) {
            MTLSamplePosition spBuf[16];
            const NSUInteger n = std::min<NSUInteger>(spCount, 16u);
            [d4 getSamplePositions:spBuf count:n];
            [rpd setSamplePositions:spBuf count:n];
            *ioUsedSamplePositions = YES;
        }
    } else {
        rpd.visibilityResultBuffer = nil;
        rpd.renderTargetArrayLength = 0u;
        rpd.renderTargetWidth = 0u;
        rpd.renderTargetHeight = 0u;
        rpd.defaultRasterSampleCount = 0u;
        rpd.imageblockSampleLength = 0u;
        rpd.threadgroupMemoryLength = 0u;
        rpd.tileWidth = 0u;
        rpd.tileHeight = 0u;
        rpd.rasterizationRateMap = nil;
    }
}

@interface NMV2MTL4CommandBuffer : NMV2Object <MTL4CommandBuffer> {
@public
    __strong id<MTLDevice> _device;
    __strong id<MTLCommandQueue> _backingQueue;
    __strong id<MTLCommandBuffer> _underlyingCB;
    __strong NMV2MTL4CommandAllocator *_allocator;
    __strong NSMutableArray<id<MTLResidencySet>> *_residencySets;
    __strong MTLRenderPassDescriptor *_reusedRpd;
    __strong NMV2MTL4RenderCommandEncoder *_reusedRenderEnc;
    __strong NMV2MTL4ComputeCommandEncoder *_reusedComputeEnc;
    uint8_t _reusedColorMask;
    BOOL _reusedDepth;
    BOOL _reusedStencil;
    BOOL _reusedSamplePositions;
    NSString *_label;
    BOOL _ended;
    BOOL _committed;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device backingQueue:(id<MTLCommandQueue>)backingQueue;
@end

#include "NativeAdrenoMetalV2_MTL4_ML.inc"
// ML runs as an ordered CPU/DSP segment. Its completion is guaranteed by
// the segment executor. Flush the adjacent GPU batch, including non-SP caches.
// Use the transfer domain for ML fences to avoid compute-only shortcuts.
static void nm_v2_ml_sync(NMV2MTL4CommandBuffer *cb4, id<MTLFence> fence, BOOL update) {
    if (!cb4 || cb4->_ended || !cb4->_underlyingCB) return;
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)cb4->_underlyingCB;
    auto &htp = nm_v2_mtl4_htp_runtime();
    if (fence) {
        int32_t fenceRc = NM_V2_OK;
        if (nm_v2_mtl4_emit_fence_sync(cb, fence, update, MTLStageMachineLearning,
                                       NM_V2_STAGE_BLIT, &fenceRc)) {
            if (fenceRc != NM_V2_OK) {
                htp.mlSyncErrors.fetch_add(1ULL, std::memory_order_relaxed);
            } else if (update) {
                htp.mlFenceUpdates.fetch_add(1ULL, std::memory_order_relaxed);
            } else {
                htp.mlFenceWaits.fetch_add(1ULL, std::memory_order_relaxed);
            }
            return;
        }
    }
    const int32_t rc = (!fence && cb->_batch) ? nm_v2_batch_barrier(cb->_batch, 1u, 1u)
                                             : NM_V2_ERR_INVALID_ARG;
    if (rc == NM_V2_OK) {
        cb->_hasGpuCommands = YES;
        htp.mlBarrierSyncs.fetch_add(1ULL, std::memory_order_relaxed);
    } else {
        htp.mlSyncErrors.fetch_add(1ULL, std::memory_order_relaxed);
        NMV2_LOCK(cb) {
            if (!cb->_error) cb->_error = nm_make_error(rc, @"Metal 4 ML synchronization failed");
        }
    }
}

static void nm_v2_mtl4_cb_append_ml_dispatch(NMV2MTL4CommandBuffer *cb4, NMV2MTL4MLDispatch &&d, id<MTLHeap> heap) {
    if (!cb4 || cb4->_ended || !cb4->_underlyingCB) return;
    auto cb = cb4->_underlyingCB;
    if (d.pso.device != cb4->_device || !nm_v2_mtl4_valid_bindings(d)) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Invalid ML pipeline or table");
        return;
    }
    for (auto *t : d.tensors) {
        if (t.device != cb4->_device) {
            nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Missing or foreign ML tensor");
            return;
        }
    }
    if (heap) {
        if (![heap isKindOfClass:[NMV2Heap class]] || heap.device != cb4->_device ||
            heap.type != MTLHeapTypeAutomatic || !heap.size) {
            nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Invalid or foreign ML intermediates heap");
            return;
        }
        d.scratch = (NMV2Buffer *)[heap newBufferWithLength:d.pso.intermediatesHeapSize options:heap.resourceOptions];
        if (!d.scratch || !d.scratch->_res.cpu_ptr) {
            nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Insufficient or unavailable ML intermediates heap");
            return;
        }
    }
    // Seal prior GPU work and retain the bindings in the command segment.
    // Subsequent GPU batches and queue feedback must follow ML completion.
    NMV2CommandBuffer *parent = (NMV2CommandBuffer *)cb4->_underlyingCB;
    const NMV2MTL4MLDispatch snapshot = std::move(d);
    if (![parent _appendDeferredCpuBlit:^BOOL(NMV2DeviceState *, uint64_t, NSError **err) {
        if (nm_v2_mtl4_execute_ml_dispatch(snapshot)) return YES;
        if (err) *err = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid or unsupported ML tensor binding");
        return NO;
    }]) nm_v2_mtl4_report_cb_error(parent, NM_V2_ERR_BACKEND, @"Failed to record ML command segment");
}


@implementation NMV2MTL4CommandBuffer
- (instancetype)initWithDevice:(id<MTLDevice>)device backingQueue:(id<MTLCommandQueue>)backingQueue {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _backingQueue = backingQueue;
    _residencySets = [[NSMutableArray alloc] init];
    _reusedRpd = [MTLRenderPassDescriptor renderPassDescriptor];
    _reusedColorMask = 0u;
    _reusedDepth = NO;
    _reusedStencil = NO;
    _reusedSamplePositions = NO;
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    _label = [label copy];
    if (_label && _underlyingCB) _underlyingCB.label = _label;
}

- (void)_beginWithAllocator:(id<MTL4CommandAllocator>)allocator
                    options:(MTL4CommandBufferOptions * _Nullable)options {
    (void)options;
    _allocator = [allocator isKindOfClass:[NMV2MTL4CommandAllocator class]]
        ? (NMV2MTL4CommandAllocator *)allocator : nil;
    _ended = NO;
    _committed = NO;
    [_residencySets removeAllObjects];
    _underlyingCB = [_backingQueue commandBuffer];
    if (_label) _underlyingCB.label = _label;
}

- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator {
    [self _beginWithAllocator:allocator options:nil];
}

- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator
                                options:(MTL4CommandBufferOptions *)options {
    [self _beginWithAllocator:allocator options:options];
}

- (void)endCommandBuffer {
    _ended = YES;
}

- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor {
    return [self renderCommandEncoderWithDescriptor:descriptor options:0];
}

- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor
                                                                    options:(MTL4RenderEncoderOptions)options {
    (void)options;
    if (!_underlyingCB || _ended) return nil;
    // MTLRenderPassDescriptor's setSamplePositions:nil count:0 does not clear the stored count
    // in Metal.framework; recreate _reusedRpd when transitioning from custom positions back to none.
    const NSUInteger spCount = descriptor ? [descriptor getSamplePositions:nullptr count:0u] : 0u;
    if (_reusedSamplePositions && spCount == 0u) {
        _reusedRpd = [MTLRenderPassDescriptor renderPassDescriptor];
        _reusedColorMask = 0u;
        _reusedDepth = NO;
        _reusedStencil = NO;
        _reusedSamplePositions = NO;
    }
    nm_v2_mtl4_fill_rpd(_reusedRpd, descriptor, &_reusedColorMask, &_reusedDepth, &_reusedStencil, &_reusedSamplePositions);
    id<MTLRenderCommandEncoder> enc = [_underlyingCB renderCommandEncoderWithDescriptor:_reusedRpd];
    if (!enc) return nil;
    if (_reusedRenderEnc && _reusedRenderEnc->_ended &&
        CFGetRetainCount((__bridge CFTypeRef)_reusedRenderEnc) == 1) {
        [_reusedRenderEnc _resetForCommandBuffer:self underlying:enc];
        return _reusedRenderEnc;
    }
    NMV2MTL4RenderCommandEncoder *re4 = [[NMV2MTL4RenderCommandEncoder alloc] initWithDevice:_device
                                                                               commandBuffer:self
                                                                                  underlying:enc];
    _reusedRenderEnc = re4;
    return re4;
}

- (nullable id<MTL4ComputeCommandEncoder>)computeCommandEncoder {
    if (!_underlyingCB || _ended) return nil;
    if (_reusedComputeEnc && _reusedComputeEnc->_ended &&
        CFGetRetainCount((__bridge CFTypeRef)_reusedComputeEnc) == 1) {
        [_reusedComputeEnc _resetForCommandBuffer:self underlyingCB:_underlyingCB];
        return _reusedComputeEnc;
    }
    NMV2MTL4ComputeCommandEncoder *ce4 = [[NMV2MTL4ComputeCommandEncoder alloc] initWithDevice:_device
                                                                                 commandBuffer:self
                                                                                  underlyingCB:_underlyingCB];
    _reusedComputeEnc = ce4;
    return ce4;
}

- (nullable id<MTL4MachineLearningCommandEncoder>)machineLearningCommandEncoder {
    if (!_underlyingCB || _ended) return nil;
    return [[NMV2MTL4MachineLearningCommandEncoder alloc] initWithDevice:_device commandBuffer:self];
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet {
    if (residencySet) {
        [_residencySets addObject:residencySet];
        if ([_underlyingCB respondsToSelector:@selector(useResidencySet:)]) {
            [_underlyingCB useResidencySet:residencySet];
        }
    }
}

- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets count:(NSUInteger)count {
    if (!residencySets || count == 0u) return;
    for (NSUInteger i = 0u; i < count; ++i) {
        [self useResidencySet:residencySets[i]];
    }
}

- (void)pushDebugGroup:(NSString *)string {
    [_underlyingCB pushDebugGroup:string];
}
- (void)popDebugGroup {
    [_underlyingCB popDebugGroup];
}

- (void)writeTimestampIntoHeap:(id<MTL4CounterHeap>)counterHeap atIndex:(NSUInteger)index {
    if ([counterHeap isKindOfClass:[NMV2MTL4CounterHeap class]]) {
        [(NMV2MTL4CounterHeap *)counterHeap writeTimestampAtIndex:index];
    }
}

- (void)resolveCounterHeap:(id<MTL4CounterHeap>)counterHeap
                 withRange:(NSRange)range
                intoBuffer:(MTL4BufferRange)bufferRange
                 waitFence:(nullable id<MTLFence>)fenceToWait
               updateFence:(nullable id<MTLFence>)fenceToUpdate {
    if (fenceToWait) {
        nm_v2_mtl4_emit_fence_sync(_underlyingCB, fenceToWait, NO, MTLStageBlit, NM_V2_STAGE_BLIT);
    }
    if ([counterHeap isKindOfClass:[NMV2MTL4CounterHeap class]]) {
        NSData *data = [(NMV2MTL4CounterHeap *)counterHeap resolveCounterRange:range];
        if (data && data.length > 0u) {
            NSUInteger off = 0u;
            NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va(nm_v2_state(_device), bufferRange.bufferAddress, &off);
            void *ptr = buf ? [buf contents] : nullptr;
            if (buf && ptr) {
                const size_t maxBytes = (bufferRange.length > 0u) ? (size_t)bufferRange.length : data.length;
                const size_t avail = (buf.length > off) ? (size_t)(buf.length - off) : 0u;
                const size_t n = std::min({data.length, maxBytes, avail});
                if (n > 0u) {
                    memcpy((uint8_t *)ptr + off, data.bytes, n);
                }
            }
        }
    }
    if (fenceToUpdate) {
        nm_v2_mtl4_emit_fence_sync(_underlyingCB, fenceToUpdate, YES, MTLStageBlit, NM_V2_STAGE_BLIT);
    }
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4CommandQueue
// ---------------------------------------------------------------------------

struct NMV2MTL4PendingWait {
    __strong id<MTLEvent> event;
    uint64_t value = 0ULL;
};

@interface NMV2MTL4CommandQueue : NMV2Object <MTL4CommandQueue> {
@public
    __strong id<MTLDevice> _device;
    __strong id<MTLCommandQueue> _underlyingQueue;
    dispatch_queue_t _feedbackQueue;
    BOOL _hasCustomFeedbackQueue;
    NSString *_label;
    os_unfair_lock _lock;
    __strong NSMutableArray<id<MTLResidencySet>> *_residencySets;
    __strong NSHashTable<id<MTLDrawable>> *_acquiredDrawables;
    std::atomic<bool> _hasPendingWaits;
    std::vector<NMV2MTL4PendingWait> _pendingWaits;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
               underlyingQueue:(id<MTLCommandQueue>)underlyingQueue;
@end

@implementation NMV2MTL4CommandQueue
- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
               underlyingQueue:(id<MTLCommandQueue>)underlyingQueue {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _underlyingQueue = underlyingQueue;
    _label = [descriptor.label copy];
    _feedbackQueue = descriptor.feedbackQueue;
    _hasCustomFeedbackQueue = (_feedbackQueue != nil);
    if (!_feedbackQueue) _feedbackQueue = dispatch_queue_create("org.unixnu.nativemetal.mtl4.feedback", DISPATCH_QUEUE_SERIAL);
    _lock = OS_UNFAIR_LOCK_INIT;
    _residencySets = [[NSMutableArray alloc] init];
    _hasPendingWaits.store(false, std::memory_order_relaxed);
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }

- (void)_drainPendingWaitsIntoCB:(id<MTLCommandBuffer>)cb {
    if (__builtin_expect(!_hasPendingWaits.load(std::memory_order_acquire), 1)) return;
    std::vector<NMV2MTL4PendingWait> waits;
    os_unfair_lock_lock(&_lock);
    if (!_pendingWaits.empty()) {
        waits.swap(_pendingWaits);
        _hasPendingWaits.store(false, std::memory_order_release);
    }
    os_unfair_lock_unlock(&_lock);
    for (const auto &w : waits) {
        if (!w.event) continue;
        // encodeWaitForEvent appends to the recorded stream. Queue waits
        // belong to the pre-submit dependency list, before even segment 0.
        NMV2CommandBuffer *target = (NMV2CommandBuffer *)cb;
        if (![target isKindOfClass:[NMV2CommandBuffer class]] ||
            ![w.event isKindOfClass:[NMV2Event class]]) {
            [cb encodeWaitForEvent:w.event value:w.value];
            continue;
        }
        NMV2PendingEventOp *op = [NMV2PendingEventOp new];
        op->_event = (NMV2Event *)w.event;
        op->_value = w.value;
        NMV2_LOCK(target) {
            if (!target->_pendingEventWaits) target->_pendingEventWaits = [NSMutableArray new];
            [target->_pendingEventWaits addObject:op];
            [target->_retainedObjects addObject:w.event];
            target->_hasEventWaits = YES;
        }
    }
}

- (void)_commitBuffers:(const id<MTL4CommandBuffer> _Nonnull[_Nonnull])commandBuffers
                 count:(NSUInteger)count
               options:(MTL4CommitOptions * _Nullable)options {
    static const SEL sGetDispSel = sel_registerName("commitFeedbackDispatch");
    static const SEL sExecSel = sel_registerName("executeBlocksWithCommitFeedback:");
    id fbDispatch = nil;
    if (options && [options respondsToSelector:sGetDispSel]) {
        fbDispatch = ((id (*)(id, SEL))objc_msgSend)(options, sGetDispSel);
    }

    // Collect valid underlying CBs first so we can attach the completion handler to the last one
    // BEFORE calling -commit on it.
    std::vector<__strong id<MTLCommandBuffer>> ucbs;
    // Avoid a vector allocation for the normal single-command submission.
    id<MTLCommandBuffer> single = nil;
    if (commandBuffers && count > 1) ucbs.reserve(count);
    for (NSUInteger i = 0u; commandBuffers && i < count; ++i) {
        id<MTL4CommandBuffer> cb4 = commandBuffers[i];
        if (![cb4 isKindOfClass:[NMV2MTL4CommandBuffer class]]) continue;
        NMV2MTL4CommandBuffer *ncb = (NMV2MTL4CommandBuffer *)cb4;
        if (!ncb->_underlyingCB || ncb->_committed) continue;
        if (!ncb->_ended || ncb->_device != _device) continue;
        NMV2CommandBuffer *recorded = (NMV2CommandBuffer *)ncb->_underlyingCB;
        // No queue has enqueued this recording yet. Transfer it before
        // attaching waits, taking the residency snapshot or committing.
        NMV2CommandQueue *destination = (NMV2CommandQueue *)_underlyingQueue;
        if (recorded->_queue != destination) {
            // Admission belongs to the queue that retires this recording.
            // Reserve before releasing so a full queue leaves it retryable.
            NSUInteger active = destination->_activeCommandBufferCount.load(std::memory_order_relaxed);
            const NSUInteger limit = destination->_maxCommandBufferCount;
            while ((!limit || active < limit) &&
                   !destination->_activeCommandBufferCount.compare_exchange_weak(
                       active, active + 1, std::memory_order_relaxed)) {}
            if (limit && active >= limit) continue;
            [recorded->_queue _releaseCommandBufferSlot:NO];
            recorded->_queue = destination;
        }
        ncb->_committed = YES;
        if (count == 1) single = ncb->_underlyingCB;
        else ucbs.push_back(ncb->_underlyingCB);
    }

    const NSUInteger accepted = single ? 1 : ucbs.size();
    NSError *submissionError = nil;
    if (accepted != count) {
        NSString *message = [NSString stringWithFormat:
            @"Metal 4 commit accepted %lu of %lu buffers (check recording end, device and reuse)",
            (unsigned long)accepted, (unsigned long)count];
        nm_v2_oslog_err("%s", message.UTF8String);
        submissionError = [NSError errorWithDomain:MTL4CommandQueueErrorDomain
            code:MTL4CommandQueueErrorInternal userInfo:@{NSLocalizedDescriptionKey:message}];
    }

    // Coalesce any preceding waitForEvent: calls directly onto the first CB (or a tiny CB if empty),
    // eliminating an extra empty kernel submission on every frame.
    id<MTLCommandBuffer> first = single ?: (ucbs.empty() ? nil : ucbs.front());
    if (first) {
        if (__builtin_expect(_hasPendingWaits.load(std::memory_order_acquire), 0)) {
            [self _drainPendingWaitsIntoCB:first];
        }
    } else if (_hasPendingWaits.load(std::memory_order_acquire) || fbDispatch) {
        // Empty commits with feedback must retire in queue order too.
        first = single = [_underlyingQueue commandBuffer];
        [self _drainPendingWaitsIntoCB:first];
    }

    if (fbDispatch && [fbDispatch respondsToSelector:sExecSel]) {
        const CFTimeInterval startT = (CFTimeInterval)nm_v2_mtl4_now_ns() * 1e-9;
        if (first) {
            id<MTLCommandBuffer> last = single ?: ucbs.back();
            // Completion is ordered on this queue. Keep earlier buffers only
            // for batch feedback. Never capture last in its own handler.
            NSMutableArray<id<MTLCommandBuffer>> *prior = nil;
            if (ucbs.size() > 1) {
                prior = [NSMutableArray arrayWithCapacity:ucbs.size() - 1];
                for (size_t i = 0; i + 1 < ucbs.size(); ++i) [prior addObject:ucbs[i]];
            }
            dispatch_queue_t fbq = _hasCustomFeedbackQueue ? _feedbackQueue : nil;
            [last addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                NMV2MTL4CommitFeedback *fb = [[NMV2MTL4CommitFeedback alloc] init];
                fb->_error = submissionError;
                for (id<MTLCommandBuffer> earlier in prior) {
                    if (fb->_error) break;
                    fb->_error = earlier.error;
                }
                if (!fb->_error) fb->_error = cb.error;
                fb->_gpuStartTime = startT;
                fb->_gpuEndTime = (CFTimeInterval)nm_v2_mtl4_now_ns() * 1e-9;
                if (fbq) {
                    dispatch_async(fbq, ^{
                        ((void (*)(id, SEL, id))objc_msgSend)(fbDispatch, sExecSel, fb);
                    });
                } else {
                    ((void (*)(id, SEL, id))objc_msgSend)(fbDispatch, sExecSel, fb);
                }
            }];
        } else {
            dispatch_queue_t fbq = _feedbackQueue;
            NMV2MTL4CommitFeedback *fb = [[NMV2MTL4CommitFeedback alloc] init];
            fb->_error = submissionError ?: [NSError errorWithDomain:MTL4CommandQueueErrorDomain
                code:MTL4CommandQueueErrorOutOfMemory userInfo:nil];
            fb->_gpuStartTime = startT;
            fb->_gpuEndTime = (CFTimeInterval)nm_v2_mtl4_now_ns() * 1e-9;
            dispatch_async(fbq, ^{
                ((void (*)(id, SEL, id))objc_msgSend)(fbDispatch, sExecSel, fb);
            });
        }
    }

    if (single) [single commit];
    for (id<MTLCommandBuffer> ucb : ucbs) {
        [ucb commit];
    }
}

- (void)commit:(const id<MTL4CommandBuffer> _Nonnull[_Nonnull])commandBuffers count:(NSUInteger)count {
    [self _commitBuffers:commandBuffers count:count options:nil];
}

- (void)commit:(const id<MTL4CommandBuffer> _Nonnull[_Nonnull])commandBuffers
         count:(NSUInteger)count
       options:(MTL4CommitOptions *)options {
    [self _commitBuffers:commandBuffers count:count options:options];
}

- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (!event) return;
    id<MTLCommandBuffer> cb = [_underlyingQueue commandBuffer];
    [self _drainPendingWaitsIntoCB:cb];
    [cb encodeSignalEvent:event value:value];
    [cb commit];
}

- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (!event) return;
    os_unfair_lock_lock(&_lock);
    _pendingWaits.push_back(NMV2MTL4PendingWait{event, value});
    _hasPendingWaits.store(true, std::memory_order_release);
    os_unfair_lock_unlock(&_lock);
}

- (void)waitForDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    // A CAMetalLayer drawable has already been acquired by nextDrawable.
    // Keep each viewport separate. Abandoned draws must not pin a layer.
    os_unfair_lock_lock(&_lock);
    if (!_acquiredDrawables) {
        _acquiredDrawables = [NSHashTable hashTableWithOptions:
            NSPointerFunctionsWeakMemory | NSPointerFunctionsObjectPointerPersonality];
    }
    [_acquiredDrawables addObject:drawable];
    os_unfair_lock_unlock(&_lock);
}

- (void)signalDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    os_unfair_lock_lock(&_lock);
    BOOL acquired = [_acquiredDrawables containsObject:drawable];
    [_acquiredDrawables removeObject:drawable];
    os_unfair_lock_unlock(&_lock);
    if (!acquired) return;

    // Preserve rotation, IOSurface publication and the scanout transition.
    // Metal 4 leaves the actual (possibly timed) present to the caller.
    // Without a drawable fence import, retire this handoff before returning.
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)[_underlyingQueue commandBuffer];
    [self _drainPendingWaitsIntoCB:cb];
    [cb _enqueuePresentDrawable:drawable mode:kNMV2PrepareDrawableOnly param:0.0];
    [cb commit];
    [cb waitUntilCompleted];
    if (!cb || cb.error) {
        nm_v2_oslog_err("MTL4 signalDrawable handoff failed: %s",
                        cb ? cb.error.description.UTF8String : "no command buffer");
    }
}

- (void)addResidencySet:(id<MTLResidencySet>)residencySet {
    if (!residencySet) return;
    os_unfair_lock_lock(&_lock);
    if (![_residencySets containsObject:residencySet]) {
        [_residencySets addObject:residencySet];
    }
    os_unfair_lock_unlock(&_lock);
    if ([_underlyingQueue respondsToSelector:@selector(addResidencySet:)]) {
        [_underlyingQueue addResidencySet:residencySet];
    }
}

- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets count:(NSUInteger)count {
    if (!residencySets || count == 0u) return;
    for (NSUInteger i = 0u; i < count; ++i) [self addResidencySet:residencySets[i]];
}

- (void)removeResidencySet:(id<MTLResidencySet>)residencySet {
    if (!residencySet) return;
    os_unfair_lock_lock(&_lock);
    [_residencySets removeObject:residencySet];
    os_unfair_lock_unlock(&_lock);
    if ([_underlyingQueue respondsToSelector:@selector(removeResidencySet:)]) {
        [_underlyingQueue removeResidencySet:residencySet];
    }
}

- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets count:(NSUInteger)count {
    if (!residencySets || count == 0u) return;
    for (NSUInteger i = 0u; i < count; ++i) [self removeResidencySet:residencySets[i]];
}

- (void)updateTextureMappings:(id<MTLTexture>)texture
                         heap:(nullable id<MTLHeap>)heap
                   operations:(const MTL4UpdateSparseTextureMappingOperation *)operations
                        count:(NSUInteger)count {
    (void)texture; (void)heap; (void)operations; (void)count;
    if (count) NM_V2_NOTE_UNSUPPORTED("sparse mappings");
}

- (void)copyTextureMappingsFromTexture:(id<MTLTexture>)sourceTexture
                             toTexture:(id<MTLTexture>)destinationTexture
                            operations:(const MTL4CopySparseTextureMappingOperation *)operations
                                 count:(NSUInteger)count {
    (void)sourceTexture; (void)destinationTexture; (void)operations; (void)count;
    if (count) NM_V2_NOTE_UNSUPPORTED("sparse mappings");
}

- (void)updateBufferMappings:(id<MTLBuffer>)buffer
                        heap:(nullable id<MTLHeap>)heap
                  operations:(const MTL4UpdateSparseBufferMappingOperation *)operations
                       count:(NSUInteger)count {
    (void)buffer; (void)heap; (void)operations; (void)count;
    if (count) NM_V2_NOTE_UNSUPPORTED("sparse mappings");
}

- (void)copyBufferMappingsFromBuffer:(id<MTLBuffer>)sourceBuffer
                            toBuffer:(id<MTLBuffer>)destinationBuffer
                          operations:(const MTL4CopySparseBufferMappingOperation *)operations
                               count:(NSUInteger)count {
    (void)sourceBuffer; (void)destinationBuffer; (void)operations; (void)count;
    if (count) NM_V2_NOTE_UNSUPPORTED("sparse mappings");
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4Archive & NMV2MTL4PipelineDataSetSerializer
// ---------------------------------------------------------------------------

// The driver has no persistent MTL4 archive codec yet. A successful
// flush must produce an archive, and a successful open must validate one.
static NSError *nm_v2_archive_unavailable(NSString *operation) {
    return [NSError errorWithDomain:NSCocoaErrorDomain code:NSFeatureUnsupportedError
        userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:
            @"NativeMetal: Metal 4 %@ is not implemented", operation]}];
}

@interface NMV2MTL4PipelineDataSetSerializer : NMV2Object <MTL4PipelineDataSetSerializer> {
@public
    __strong id<MTLDevice> _device;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device;
@end

@implementation NMV2MTL4PipelineDataSetSerializer
- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    return self;
}
- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL *)url error:(NSError **)error {
    (void)url;
    if (error) *error = nm_v2_archive_unavailable(@"archive serialization");
    return NO;
}
- (nullable NSData *)serializeAsPipelinesScriptWithError:(NSError **)error {
    if (error) *error = nm_v2_archive_unavailable(@"pipeline script serialization");
    return nil;
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4Compiler
// ---------------------------------------------------------------------------

static id<MTLFunction> nm_v2_mtl4_resolve_function(MTL4FunctionDescriptor *fd, NSError **error) {
    if (!fd) return nil;
    if ([fd isKindOfClass:[MTL4SpecializedFunctionDescriptor class]]) {
        MTL4SpecializedFunctionDescriptor *sfd = (MTL4SpecializedFunctionDescriptor *)fd;
        MTL4FunctionDescriptor *inner = sfd.functionDescriptor;
        if ([inner isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
            MTL4LibraryFunctionDescriptor *lfd = (MTL4LibraryFunctionDescriptor *)inner;
            if (!lfd.library || !lfd.name) return nil;
            if (sfd.constantValues) {
                return [lfd.library newFunctionWithName:lfd.name
                                         constantValues:sfd.constantValues
                                                  error:error];
            }
            return [lfd.library newFunctionWithName:lfd.name];
        }
        return nm_v2_mtl4_resolve_function(inner, error);
    }
    if ([fd isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
        MTL4LibraryFunctionDescriptor *lfd = (MTL4LibraryFunctionDescriptor *)fd;
        if (!lfd.library || !lfd.name) return nil;
        return [lfd.library newFunctionWithName:lfd.name];
    }
    return nil;
}

@interface NMV2MTL4CompilerTask : NMV2Object <MTL4CompilerTask> {
@public
    __strong id<MTL4Compiler> _compiler;
    std::atomic<MTL4CompilerTaskStatus> _status;
    dispatch_group_t _group;
}
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler
                           queue:(dispatch_queue_t)queue
                            work:(void (^)(void))work;
@end

@implementation NMV2MTL4CompilerTask
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler
                           queue:(dispatch_queue_t)queue
                            work:(void (^)(void))work {
    self = [super init];
    if (!self) return nil;
    _compiler = compiler;
    _status.store(MTL4CompilerTaskStatusScheduled, std::memory_order_release);
    _group = dispatch_group_create();
    dispatch_group_enter(_group);
    dispatch_async(queue, ^{
        self->_status.store(MTL4CompilerTaskStatusCompiling, std::memory_order_release);
        if (work) work();
        self->_status.store(MTL4CompilerTaskStatusFinished, std::memory_order_release);
        dispatch_group_leave(self->_group);
    });
    return self;
}
- (id<MTL4Compiler>)compiler { return _compiler; }
- (MTL4CompilerTaskStatus)status { return _status.load(std::memory_order_acquire); }
- (void)waitUntilCompleted {
    dispatch_group_wait(_group, DISPATCH_TIME_FOREVER);
}
@end

@interface NMV2MTL4Compiler : NMV2Object <MTL4Compiler> {
@public
    __strong id<MTLDevice> _device;
    NSString *_label;
    __strong id<MTL4PipelineDataSetSerializer> _serializer;
    dispatch_queue_t _compileQueue;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(nullable MTL4CompilerDescriptor *)descriptor;
@end

@implementation NMV2MTL4Compiler
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(nullable MTL4CompilerDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = [descriptor.label copy];
    _serializer = descriptor.pipelineDataSetSerializer;
    _compileQueue = dispatch_queue_create("org.unixnu.nativemetal.mtl4.compiler", DISPATCH_QUEUE_CONCURRENT);
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (id<MTL4PipelineDataSetSerializer>)pipelineDataSetSerializer { return _serializer; }

- (nullable id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                                              error:(NSError **)error {
    if (!descriptor || !descriptor.source) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileFailure userInfo:nil];
        return nil;
    }
    id<MTLLibrary> lib = [_device newLibraryWithSource:descriptor.source options:descriptor.options error:error];
    if (lib && descriptor.name) lib.label = descriptor.name;
    return lib;
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError **)error {
    return [_device newDynamicLibrary:library error:error];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url error:(NSError **)error {
    return [_device newDynamicLibraryWithURL:url error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                        error:(NSError **)error {
    (void)compilerTaskOptions;
    if (!descriptor) return nil;
    id<MTLFunction> fn = nm_v2_mtl4_resolve_function(descriptor.computeFunctionDescriptor, error);
    if (!fn) return nil;
    MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
    if (descriptor.label) cpd.label = descriptor.label;
    cpd.computeFunction = fn;
    cpd.threadGroupSizeIsMultipleOfThreadExecutionWidth = descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth;
    if (descriptor.maxTotalThreadsPerThreadgroup > 0u) {
        cpd.maxTotalThreadsPerThreadgroup = descriptor.maxTotalThreadsPerThreadgroup;
    }
    const MTLSize reqTg = descriptor.requiredThreadsPerThreadgroup;
    if (reqTg.width > 0u && reqTg.height > 0u && reqTg.depth > 0u) {
        cpd.requiredThreadsPerThreadgroup = reqTg;
    }
    cpd.supportIndirectCommandBuffers = (descriptor.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);
    return [_device newComputePipelineStateWithDescriptor:cpd options:0 reflection:nil error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                        error:(NSError **)error {
    (void)dynamicLinkingDescriptor;
    return [self newComputePipelineStateWithDescriptor:descriptor
                                   compilerTaskOptions:compilerTaskOptions
                                                 error:error];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                      error:(NSError **)error {
    (void)compilerTaskOptions;
    if (![descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorUnsupported userInfo:nil];
        return nil;
    }
    MTL4RenderPipelineDescriptor *d4 = (MTL4RenderPipelineDescriptor *)descriptor;
    id<MTLFunction> vs = nm_v2_mtl4_resolve_function(d4.vertexFunctionDescriptor, error);
    if (!vs) return nil;
    id<MTLFunction> fs = d4.fragmentFunctionDescriptor
        ? nm_v2_mtl4_resolve_function(d4.fragmentFunctionDescriptor, error) : nil;

    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    if (d4.label) rpd.label = d4.label;
    rpd.vertexFunction = vs;
    rpd.fragmentFunction = fs;
    if (d4.vertexDescriptor) rpd.vertexDescriptor = d4.vertexDescriptor;
    rpd.rasterSampleCount = d4.rasterSampleCount > 0u ? d4.rasterSampleCount : 1u;
    rpd.alphaToCoverageEnabled = (d4.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled);
    rpd.alphaToOneEnabled = (d4.alphaToOneState == MTL4AlphaToOneStateEnabled);
    rpd.rasterizationEnabled = d4.isRasterizationEnabled;
    if (d4.maxVertexAmplificationCount > 0u) {
        rpd.maxVertexAmplificationCount = d4.maxVertexAmplificationCount;
    }
    rpd.inputPrimitiveTopology = d4.inputPrimitiveTopology;
    rpd.supportIndirectCommandBuffers = (d4.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);

    for (NSUInteger i = 0u; i < 8u; ++i) {
        MTL4RenderPipelineColorAttachmentDescriptor *src = d4.colorAttachments[i];
        if (!src || src.pixelFormat == MTLPixelFormatInvalid) continue;
        MTLRenderPipelineColorAttachmentDescriptor *dst = rpd.colorAttachments[i];
        MTLPixelFormat pf = src.pixelFormat;
        // Metal 4 base pipelines use MTLPixelFormatUnspecialized (263) before format specialization.
        if ((NSUInteger)pf == 263u) pf = MTLPixelFormatBGRA8Unorm;
        dst.pixelFormat = pf;
        dst.blendingEnabled = (src.blendingState == MTL4BlendStateEnabled);
        dst.sourceRGBBlendFactor = src.sourceRGBBlendFactor;
        dst.destinationRGBBlendFactor = src.destinationRGBBlendFactor;
        dst.rgbBlendOperation = src.rgbBlendOperation;
        dst.sourceAlphaBlendFactor = src.sourceAlphaBlendFactor;
        dst.destinationAlphaBlendFactor = src.destinationAlphaBlendFactor;
        dst.alphaBlendOperation = src.alphaBlendOperation;
        dst.writeMask = src.writeMask;
    }
    return [_device newRenderPipelineStateWithDescriptor:rpd error:error];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                   dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                      error:(NSError **)error {
    (void)dynamicLinkingDescriptor;
    return [self newRenderPipelineStateWithDescriptor:descriptor
                                  compilerTaskOptions:compilerTaskOptions
                                                error:error];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                                   pipeline:(id<MTLRenderPipelineState>)pipeline
                                                                                      error:(NSError **)error {
    (void)pipeline;
    return [self newRenderPipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:error];
}

- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                               compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                             error:(NSError **)error {
    (void)descriptor; (void)compilerTaskOptions;
    if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorUnsupported userInfo:nil];
    return nil;
}

- (nullable id<MTL4MachineLearningPipelineState>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                                                         error:(NSError **)error {
    return [[NMV2MTL4MachineLearningPipelineState alloc] initWithDevice:_device
                                                             descriptor:descriptor
                                                                  error:error];
}

- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                               completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    MTL4LibraryDescriptor *descCopy = [descriptor copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithDescriptor:descCopy error:&err];
        if (completionHandler) completionHandler(lib, err);
    }];
}

- (id<MTL4CompilerTask>)newDynamicLibrary:(id<MTLLibrary>)library
                        completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLDynamicLibrary> dlib = [self newDynamicLibrary:library error:&err];
        if (completionHandler) completionHandler(dlib, err);
    }];
}

- (id<MTL4CompilerTask>)newDynamicLibraryWithURL:(NSURL *)url
                               completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NSURL *urlCopy = [url copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLDynamicLibrary> dlib = [self newDynamicLibraryWithURL:urlCopy error:&err];
        if (completionHandler) completionHandler(dlib, err);
    }];
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    MTL4ComputePipelineDescriptor *descCopy = [descriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy
                                                                  compilerTaskOptions:optsCopy
                                                                                error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    MTL4ComputePipelineDescriptor *descCopy = [descriptor copy];
    MTL4PipelineStageDynamicLinkingDescriptor *linkCopy = [dynamicLinkingDescriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy
                                                             dynamicLinkingDescriptor:linkCopy
                                                                  compilerTaskOptions:optsCopy
                                                                                error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTL4PipelineDescriptor *descCopy = [descriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy
                                                                compilerTaskOptions:optsCopy
                                                                              error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                    dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTL4PipelineDescriptor *descCopy = [descriptor copy];
    MTL4RenderPipelineDynamicLinkingDescriptor *linkCopy = [dynamicLinkingDescriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy
                                                           dynamicLinkingDescriptor:linkCopy
                                                                compilerTaskOptions:optsCopy
                                                                              error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                    pipeline:(id<MTLRenderPipelineState>)pipeline
                                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTL4PipelineDescriptor *descCopy = [descriptor copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateBySpecializationWithDescriptor:descCopy
                                                                                           pipeline:pipeline
                                                                                              error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                    compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                      completionHandler:(MTL4NewBinaryFunctionCompletionHandler)completionHandler {
    MTL4BinaryFunctionDescriptor *descCopy = [descriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTL4BinaryFunction> fn = [self newBinaryFunctionWithDescriptor:descCopy
                                                      compilerTaskOptions:optsCopy
                                                                    error:&err];
        if (completionHandler) completionHandler(fn, err);
    }];
}

- (id<MTL4CompilerTask>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                    completionHandler:(MTL4NewMachineLearningPipelineStateCompletionHandler)completionHandler {
    MTL4MachineLearningPipelineDescriptor *descCopy = [descriptor copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTL4MachineLearningPipelineState> pso = [self newMachineLearningPipelineStateWithDescriptor:descCopy
                                                                                                 error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}
@end

// ---------------------------------------------------------------------------
// NMV2Device Metal 4 factory category
// ---------------------------------------------------------------------------

@implementation NMV2DeviceMethods (NMV2Metal4)

- (id<MTLCommandQueue>)_nmv2SharedMtl4BackingQueue {
    static os_unfair_lock sQueueLock = OS_UNFAIR_LOCK_INIT;
    static std::unordered_map<const void *, __strong id<MTLCommandQueue>> sQueues;
    id<MTLCommandQueue> q = nil;
    os_unfair_lock_lock(&sQueueLock);
    auto it = sQueues.find((__bridge const void *)self);
    if (it != sQueues.end()) {
        q = it->second;
    } else {
        q = [(id<MTLDevice>)self newCommandQueue];
        if (q) sQueues[(__bridge const void *)self] = q;
    }
    os_unfair_lock_unlock(&sQueueLock);
    return q;
}

- (nullable id<MTLLibrary>)_nmv2NewMLLibraryWithURL:(NSURL *)url error:(NSError **)error {
    return nm_v2_mtl4_new_ml_library_from_package((id<MTLDevice>)self, url, error);
}

- (nullable id<MTL4CommandQueue>)newMTL4CommandQueue {
    return [self newMTL4CommandQueueWithDescriptor:nil error:nil];
}

- (nullable id<MTL4CommandQueue>)newMTL4CommandQueueWithDescriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
                                                             error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        NM_V2_NOTE_UNSUPPORTED("");
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    // Recording is device-scoped. Submission must be queue-scoped: a blocked
    // consumer must not prevent another queue from signaling its dependency.
    id<MTLCommandQueue> uq = [(id<MTLDevice>)self newCommandQueue];
    if (!uq) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    return [[NMV2MTL4CommandQueue alloc] initWithDevice:(id<MTLDevice>)self
                                            descriptor:descriptor
                                       underlyingQueue:uq];
}

- (nullable id<MTL4CommandAllocator>)newCommandAllocator {
    return [self newCommandAllocatorWithDescriptor:nil error:nil];
}

- (nullable id<MTL4CommandAllocator>)newCommandAllocatorWithDescriptor:(nullable MTL4CommandAllocatorDescriptor *)descriptor
                                                                 error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        NM_V2_NOTE_UNSUPPORTED("");
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    return [[NMV2MTL4CommandAllocator alloc] initWithDevice:(id<MTLDevice>)self descriptor:descriptor];
}

- (nullable id<MTL4CommandBuffer>)newCommandBuffer {
    if (!nm_v2_metal4_enabled()) return nil;
    id<MTLCommandQueue> bq = [self _nmv2SharedMtl4BackingQueue];
    if (!bq) return nil;
    return [[NMV2MTL4CommandBuffer alloc] initWithDevice:(id<MTLDevice>)self backingQueue:bq];
}

- (nullable id<MTL4ArgumentTable>)newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor *)descriptor
                                                           error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    auto table = [[NMV2MTL4ArgumentTable alloc] initWithDevice:(id<MTLDevice>)self descriptor:descriptor];
    if (!table && error) {
        *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain
                                     code:MTL4CommandQueueErrorInternal
                                 userInfo:@{NSLocalizedDescriptionKey: @"Invalid Metal 4 argument table capacity"}];
    }
    return table;
}

- (nullable id<MTL4Compiler>)newCompilerWithDescriptor:(MTL4CompilerDescriptor *)descriptor
                                                 error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    return [[NMV2MTL4Compiler alloc] initWithDevice:(id<MTLDevice>)self descriptor:descriptor];
}

- (nullable id<MTL4CounterHeap>)newCounterHeapWithDescriptor:(MTL4CounterHeapDescriptor *)descriptor
                                                       error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    return [[NMV2MTL4CounterHeap alloc] initWithDevice:(id<MTLDevice>)self descriptor:descriptor];
}

- (NSUInteger)sizeOfCounterHeapEntry:(MTL4CounterHeapType)type {
    if (type == MTL4CounterHeapTypeTimestamp) {
        return sizeof(MTL4TimestampHeapEntry);
    }
    return 0u;
}

- (nullable id<MTL4Archive>)newArchiveWithURL:(NSURL *)url error:(NSError **)error {
    (void)url;
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    if (error) *error = nm_v2_archive_unavailable(@"archive loading");
    return nil;
}

- (nullable id<MTL4PipelineDataSetSerializer>)newPipelineDataSetSerializerWithDescriptor:(MTL4PipelineDataSetSerializerDescriptor *)descriptor {
    (void)descriptor;
    if (!nm_v2_metal4_enabled()) return nil;
    return [[NMV2MTL4PipelineDataSetSerializer alloc] initWithDevice:(id<MTLDevice>)self];
}

@end

#if defined(NM_V2_HOST_TEST)
extern "C" void nm_v2_test_mtl4_flush_render_args(id encObj) {
    if ([encObj isKindOfClass:[NMV2MTL4RenderCommandEncoder class]]) {
        [(NMV2MTL4RenderCommandEncoder *)encObj _flushArgumentTables];
    }
}

extern "C" BOOL nm_v2_test_mtl4_render_slot_state(id encObj,
                                                  uint32_t *outVsBufMask,
                                                  uint32_t *outFsBufMask,
                                                  uint64_t *outVsTexMaskLo,
                                                  uint16_t *outVsSampMask,
                                                  uint32_t strideSlot,
                                                  uint32_t *outStride) {
    if (![encObj isKindOfClass:[NMV2MTL4RenderCommandEncoder class]]) return NO;
    NMV2MTL4RenderCommandEncoder *re4 = (NMV2MTL4RenderCommandEncoder *)encObj;
    NMV2RenderCommandEncoder *re = re4->_rawEnc;
    if (!re || !re->_slots) return NO;
    if (outVsBufMask) *outVsBufMask = re->_vsBufMask;
    if (outFsBufMask) *outFsBufMask = re->_fsBufMask;
    if (outVsTexMaskLo) *outVsTexMaskLo = re->_vsTexMaskLo;
    if (outVsSampMask) *outVsSampMask = re->_vsSampMask;
    if (outStride && strideSlot < kNMV2MaxComputeBufferSlots) {
        *outStride = re->_slots->vertexAttributeStrides[strideSlot];
    }
    return YES;
}

extern "C" BOOL nm_v2_test_mtl4_flush_compute_args(id encObj,
                                                   uint32_t *outBufMask,
                                                   uint64_t *outTexMaskLo,
                                                   uint32_t *outSmpMask) {
    if (![encObj isKindOfClass:[NMV2MTL4ComputeCommandEncoder class]]) return NO;
    NMV2MTL4ComputeCommandEncoder *ce4 = (NMV2MTL4ComputeCommandEncoder *)encObj;
    id<MTLComputeCommandEncoder> ce = [ce4 _ensureCompute];
    if (!ce) return NO;
    [ce4 _flushComputeArgs:ce];
    if (outBufMask) *outBufMask = ce4->_cCache.bufMask;
    if (outTexMaskLo) *outTexMaskLo = ce4->_cCache.texMask[0];
    if (outSmpMask) *outSmpMask = ce4->_cCache.smpMask;
    return YES;
}

extern "C" uint32_t nm_v2_test_mtl4_fence_last_signal_stages(id fenceObj) {
    if (![fenceObj isKindOfClass:[NMV2Fence class]]) return 0u;
    return ((NMV2Fence *)fenceObj)->_lastSignalStages.load(std::memory_order_acquire);
}

extern "C" int64_t nm_v2_test_mtl4_cb_error_code(id cb4Obj) {
    if (![cb4Obj isKindOfClass:[NMV2MTL4CommandBuffer class]]) return 0;
    id<MTLCommandBuffer> ucb = ((NMV2MTL4CommandBuffer *)cb4Obj)->_underlyingCB;
    if (![ucb isKindOfClass:[NMV2CommandBuffer class]]) return 0;
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)ucb;
    NSError *err = nil;
    NMV2_LOCK(cb) { err = cb->_error; }
    return err ? (int64_t)err.code : 0;
}

extern "C" uint32_t nm_v2_test_mtl4_op_count(id cb4) {
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)((NMV2MTL4CommandBuffer *)cb4)->_underlyingCB;
    return nm_v2_batch_op_count(cb->_batch);
}

extern "C" BOOL nm_v2_test_mtl4_cb_has_gpu_commands(id cb4Obj) {
    if (![cb4Obj isKindOfClass:[NMV2MTL4CommandBuffer class]]) return NO;
    id<MTLCommandBuffer> ucb = ((NMV2MTL4CommandBuffer *)cb4Obj)->_underlyingCB;
    if (![ucb isKindOfClass:[NMV2CommandBuffer class]]) return NO;
    return ((NMV2CommandBuffer *)ucb)->_hasGpuCommands;
}

extern "C" NSUInteger nm_v2_test_mtl4_cb_reused_rpd_sample_positions(id cb4Obj,
                                                                     MTLSamplePosition *outPos,
                                                                     NSUInteger cap) {
    if (![cb4Obj isKindOfClass:[NMV2MTL4CommandBuffer class]]) return 0u;
    MTLRenderPassDescriptor *rpd = ((NMV2MTL4CommandBuffer *)cb4Obj)->_reusedRpd;
    if (!rpd) return 0u;
    return [rpd getSamplePositions:outPos count:cap];
}
#endif

#pragma clang diagnostic pop

#endif // defined(__MAC_26_0) || defined(__IPHONE_26_0)
