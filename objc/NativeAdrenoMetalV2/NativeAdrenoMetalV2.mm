// SPDX-License-Identifier: MIT
// NativeAdrenoMetalV2 — Ultra-thin arm64e Objective-C++ Metal plugin for Adreno 740 (0x43050a01).
// Phase 2 Compute + Blit + IOSurface + macOS 27.3 Private SPIs backed by Rust `native-metal-v2-ffi`
// and C++ `pm4-a740` + `compiler-shim`. Strictly ZERO Vulkan / Turnip / legacy translation linkage.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#include <CommonCrypto/CommonDigest.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "NativeMetalV2FFI.h"
#include "native_metal/resource_contract.h"

// Private IOGPU base class resolved from IOGPU.framework at link time.
@interface IOGPUMetalDevice : NSObject
@end

static NSString *const kNMV2ErrorDomain = @"org.blu-sharky.NativeAdrenoMetalV2";

static NSError *nm_make_error(NSInteger code, NSString *msg) {
    return [NSError errorWithDomain:kNMV2ErrorDomain
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"NativeAdrenoMetalV2 error"}];
}

// Check sibling `NativeAdrenoMetal.publish` marker beside the bundle (Link Contract §1.2).
static BOOL nm_check_publish_marker(void) {
    Dl_info info{};
    if (!dladdr((const void *)&nm_check_publish_marker, &info) || !info.dli_fname) {
        return YES;
    }
    NSString *exePath = [NSString stringWithUTF8String:info.dli_fname];
    // .../GPUBundles/NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal
    NSString *bundleDir = [[[exePath stringByDeletingLastPathComponent]
        stringByDeletingLastPathComponent] stringByDeletingLastPathComponent];
    NSString *gpuBundlesDir = [bundleDir stringByDeletingLastPathComponent];
    NSString *marker = [gpuBundlesDir stringByAppendingPathComponent:@"NativeAdrenoMetal.publish"];
    if (access(marker.fileSystemRepresentation, F_OK) == 0) {
        return YES;
    }
    // Also honor explicit env override for standalone CLI harness testing on macOS.
    const char *env = getenv("NATIVE_ADRENO_METAL_FORCE_PUBLISH");
    return (env && env[0] == '1') ? YES : NO;
}

@class NativeAdrenoMetalDevice;

// ============================================================================
// Resource Objects: Buffer, Texture (Linear + IOSurface), Heap
// ============================================================================
@interface NMV2Buffer : NSObject <MTLBuffer> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NmV2ResourceInfo _res;
    NSUInteger _length;
    MTLResourceOptions _options;
    BOOL _aliasable;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2Texture : NSObject <MTLTexture> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NmV2ResourceInfo _res;
    MTLTextureDescriptor *_desc;
    IOSurfaceRef _iosurface;
    NSUInteger _iosurfacePlane;
    NSUInteger _bytesPerRow;
    NSUInteger _bytesPerImage;
    NSUInteger _bufferOffset;
    BOOL _aliasable;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2Heap : NSObject <MTLHeap> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NmV2ResourceInfo _res;
    MTLHeapDescriptor *_desc;
}
@property(copy, nullable) NSString *label;
@end

// ============================================================================
// Shader / Pipeline / State / Sync Objects
// ============================================================================
@interface NMV2Function : NSObject <MTLFunction> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NSString *_name;
    MTLFunctionType _functionType;
    uint8_t _bitCodeHash[32];
}
@property(copy, nullable) NSString *label;
- (const void *)bitCodeHash;
@end

@interface NMV2Library : NSObject <MTLLibrary> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NSMutableDictionary<NSString *, NMV2Function *> *_functions;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2ComputePipelineState : NSObject <MTLComputePipelineState> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NMV2Function *_function;
    NmV2ResourceInfo _shaderRes;
    uint32_t _constlenVec4s;
    uint32_t _fullRegs;
    uint32_t _halfRegs;
    uint32_t _branchstack;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2RenderPipelineState : NSObject <MTLRenderPipelineState> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2SamplerState : NSObject <MTLSamplerState> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2DepthStencilState : NSObject <MTLDepthStencilState> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2Event : NSObject <MTLEvent> {
@public
    __weak NativeAdrenoMetalDevice *_device;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2SharedEvent : NSObject <MTLSharedEvent> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    uint64_t _signaledValue;
}
@property(copy, nullable) NSString *label;
@property uint64_t signaledValue;
@end

@interface NMV2Fence : NSObject <MTLFence> {
@public
    __weak NativeAdrenoMetalDevice *_device;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2BinaryArchive : NSObject <MTLBinaryArchive> {
@public
    __weak NativeAdrenoMetalDevice *_device;
}
@property(copy, nullable) NSString *label;
@end

// ============================================================================
// Queue, CommandBuffer, Blit & Compute Encoders
// ============================================================================
@interface NMV2CommandQueue : NSObject <MTLCommandQueue> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NSUInteger _gpuPriority;
    NSUInteger _bgPriority;
    pid_t _responsiblePid;
}
@property(copy, nullable) NSString *label;
- (BOOL)setGPUPriority:(NSUInteger)priority;
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(unsigned short)offset;
- (NSUInteger)getGPUPriority;
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority;
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(unsigned short)offset;
- (NSUInteger)getBackgroundGPUPriority;
- (void)setResponsibleProcess:(pid_t)pid;
@end

@interface NMV2CommandBuffer : NSObject <MTLCommandBuffer> {
@public
    __weak NativeAdrenoMetalDevice *_device;
    NMV2CommandQueue *_queue;
    NmV2CommandBatch *_batch;
    uint64_t _fenceValue;
    MTLCommandBufferStatus _status;
    NSError *_error;
    NSMutableDictionary *_userDictionary;
    NSMutableArray<MTLCommandBufferHandler> *_scheduledHandlers;
    NSMutableArray<MTLCommandBufferHandler> *_completedHandlers;
    NSMutableArray *_retainedObjects;
}
@property(copy, nullable) NSString *label;
- (NSMutableDictionary *)userDictionary;
@end

@interface NMV2BlitCommandEncoder : NSObject <MTLBlitCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2ComputeCommandEncoder : NSObject <MTLComputeCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
    NMV2ComputePipelineState *_pipeline;
    NSMutableArray<NMV2Buffer *> *_boundBuffers;
    uint8_t _pushConsts[256];
    uint32_t _pushConstBytes;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2RenderCommandEncoder : NSObject <MTLRenderCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
}
@property(copy, nullable) NSString *label;
@end

// ============================================================================
// Principal Class: NativeAdrenoMetalDevice : IOGPUMetalDevice
// ============================================================================
@interface NativeAdrenoMetalDevice : IOGPUMetalDevice <MTLDevice> {
@public
    io_service_t _acceleratorPort;
    id _acceleratorService;
    __weak id _deviceWrapper;
    NmV2Device *_dev;
    NmV2DeviceInfo _devInfo;
    uint64_t _registryID;
}
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
- (io_service_t)acceleratorPort;
- (void)_setAcceleratorService:(id)service;
- (void)_setDeviceWrapper:(id)wrapper;
- (id)_deviceWrapper;
- (NSUInteger)gpuCoreCount;
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)desc;
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
                                   bytesPerImage:(NSUInteger)bytesPerImage;
@end

// ============================================================================
// Implementations
// ============================================================================
// Metal 3/4 protocols declare 300+ optional/advanced SPIs (MTL4Compiler, MTLTensor, etc.);
// unimplemented selectors are intentionally omitted in Phase 2 and surfaced cleanly via ObjC runtime.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wprotocol"
#pragma clang diagnostic ignored "-Wobjc-protocol-property-synthesis"

@implementation NMV2Buffer
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)length { return _length; }
- (void *)contents { return _res.cpu_ptr; }
- (uint64_t)gpuAddress { return _res.gpu_va; }
- (NSUInteger)allocatedSize { return (NSUInteger)_res.size_bytes; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return state; }
- (void)makeAliasable { _aliasable = YES; }
- (BOOL)isAliasable { return _aliasable; }
- (void)didModifyRange:(NSRange)range {
    (void)range;
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev && _res.token_id != 0) {
        nm_v2_resource_mark_cpu_written(d->_dev, _res.token_id, _res.token_generation,
                                        _res.token_kind, _res.token_flags);
    }
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                    offset:(NSUInteger)offset
                               bytesPerRow:(NSUInteger)bytesPerRow {
    NativeAdrenoMetalDevice *d = _device;
    if (!d) return nil;
    return [d newLinearTextureWithDescriptor:desc offset:offset bytesPerRow:bytesPerRow bytesPerImage:0];
}
- (void)dealloc {
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev && _res.token_id != 0) {
        nm_v2_resource_destroy(d->_dev, _res.token_id, _res.token_generation,
                               _res.token_kind, _res.token_flags);
    }
}
@end

@implementation NMV2Texture
- (id<MTLDevice>)device { return _device; }
- (MTLTextureType)textureType { return _desc.textureType; }
- (MTLPixelFormat)pixelFormat { return _desc.pixelFormat; }
- (NSUInteger)width { return _desc.width; }
- (NSUInteger)height { return _desc.height; }
- (NSUInteger)depth { return _desc.depth; }
- (NSUInteger)mipmapLevelCount { return _desc.mipmapLevelCount; }
- (NSUInteger)sampleCount { return _desc.sampleCount; }
- (NSUInteger)arrayLength { return _desc.arrayLength; }
- (MTLTextureUsage)usage { return _desc.usage; }
- (BOOL)isFramebufferOnly { return NO; }
- (IOSurfaceRef)iosurface { return _iosurface; }
- (NSUInteger)iosurfacePlane { return _iosurfacePlane; }
- (NSUInteger)bufferOffset { return _bufferOffset; }
- (NSUInteger)bufferBytesPerRow { return _bytesPerRow; }
- (NSUInteger)allocatedSize { return (NSUInteger)_res.size_bytes; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModeShared; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return state; }
- (void)makeAliasable { _aliasable = YES; }
- (BOOL)isAliasable { return _aliasable; }
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow {
    (void)level;
    if (!_res.cpu_ptr || !pixelBytes || region.size.height == 0 || bytesPerRow == 0) return;
    uint8_t *dst = (uint8_t *)_res.cpu_ptr;
    const uint8_t *src = (const uint8_t *)pixelBytes;
    const NSUInteger copyRow = (bytesPerRow < _bytesPerRow) ? bytesPerRow : _bytesPerRow;
    for (NSUInteger y = 0; y < region.size.height; ++y) {
        const NSUInteger dstOff = (region.origin.y + y) * _bytesPerRow;
        if (dstOff + copyRow <= _res.size_bytes) {
            memcpy(dst + dstOff, src + y * bytesPerRow, copyRow);
        }
    }
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev && _res.token_id != 0) {
        nm_v2_resource_mark_cpu_written(d->_dev, _res.token_id, _res.token_generation,
                                        _res.token_kind, _res.token_flags);
    }
}
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level {
    (void)level;
    if (!_res.cpu_ptr || !pixelBytes || region.size.height == 0 || bytesPerRow == 0) return;
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev && _res.token_id != 0) {
        nm_v2_resource_prepare_cpu_read(d->_dev, _res.token_id, _res.token_generation,
                                        _res.token_kind, _res.token_flags);
    }
    const uint8_t *src = (const uint8_t *)_res.cpu_ptr;
    uint8_t *dst = (uint8_t *)pixelBytes;
    const NSUInteger copyRow = (bytesPerRow < _bytesPerRow) ? bytesPerRow : _bytesPerRow;
    for (NSUInteger y = 0; y < region.size.height; ++y) {
        const NSUInteger srcOff = (region.origin.y + y) * _bytesPerRow;
        if (srcOff + copyRow <= _res.size_bytes) {
            memcpy(dst + y * bytesPerRow, src + srcOff, copyRow);
        }
    }
}
- (void)dealloc {
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev && _res.token_id != 0) {
        nm_v2_resource_destroy(d->_dev, _res.token_id, _res.token_generation,
                               _res.token_kind, _res.token_flags);
    }
    if (_iosurface) {
        CFRelease(_iosurface);
        _iosurface = nullptr;
    }
}
@end

@implementation NMV2Heap
- (id<MTLDevice>)device { return _device; }
- (MTLStorageMode)storageMode { return _desc.storageMode; }
- (MTLCPUCacheMode)cpuCacheMode { return _desc.cpuCacheMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _desc.hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _desc.resourceOptions; }
- (NSUInteger)size { return (NSUInteger)_res.size_bytes; }
- (NSUInteger)usedSize { return 0; }
- (NSUInteger)currentAllocatedSize { return (NSUInteger)_res.size_bytes; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment {
    (void)alignment;
    return (NSUInteger)_res.size_bytes;
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return state; }
- (void)dealloc {
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev && _res.token_id != 0) {
        nm_v2_resource_destroy(d->_dev, _res.token_id, _res.token_generation,
                               _res.token_kind, _res.token_flags);
    }
}
@end

@implementation NMV2Function
- (id<MTLDevice>)device { return _device; }
- (NSString *)name { return _name; }
- (MTLFunctionType)functionType { return _functionType; }
- (const void *)bitCodeHash { return _bitCodeHash; }
@end

@implementation NMV2Library
- (id<MTLDevice>)device { return _device; }
- (NSArray<NSString *> *)functionNames { return _functions.allKeys ?: @[]; }
- (id<MTLFunction>)newFunctionWithName:(NSString *)functionName {
    if (!functionName) return nil;
    NMV2Function *fn = _functions[functionName];
    if (!fn) {
        fn = [[NMV2Function alloc] init];
        fn->_device = _device;
        fn->_name = [functionName copy];
        fn->_functionType = MTLFunctionTypeKernel;
        const char *utf8 = functionName.UTF8String ?: "";
        CC_SHA256(utf8, (CC_LONG)strlen(utf8), fn->_bitCodeHash);
        _functions[functionName] = fn;
    }
    return fn;
}
@end

@implementation NMV2ComputePipelineState
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)threadExecutionWidth { return 64; }
- (NSUInteger)staticThreadgroupMemoryLength { return 0; }
- (void)dealloc {
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev && _shaderRes.token_id != 0) {
        nm_v2_resource_destroy(d->_dev, _shaderRes.token_id, _shaderRes.token_generation,
                               _shaderRes.token_kind, _shaderRes.token_flags);
    }
}
@end

@implementation NMV2RenderPipelineState
- (id<MTLDevice>)device { return _device; }
@end

@implementation NMV2SamplerState
- (id<MTLDevice>)device { return _device; }
@end

@implementation NMV2DepthStencilState
- (id<MTLDevice>)device { return _device; }
@end

@implementation NMV2Event
- (id<MTLDevice>)device { return _device; }
@end

@implementation NMV2SharedEvent
- (id<MTLDevice>)device { return _device; }
@end

@implementation NMV2Fence
- (id<MTLDevice>)device { return _device; }
@end

@implementation NMV2BinaryArchive
- (id<MTLDevice>)device { return _device; }
@end

@implementation NMV2CommandQueue
- (id<MTLDevice>)device { return _device; }
- (BOOL)setGPUPriority:(NSUInteger)priority {
    return [self setGPUPriority:priority offset:0];
}
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(unsigned short)offset {
    (void)offset;
    if (priority == 3 || priority > 5) return NO;
    _gpuPriority = priority;
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev) {
        nm_v2_device_set_priority(d->_dev, (uint32_t)_gpuPriority, (uint32_t)_bgPriority);
    }
    return YES;
}
- (NSUInteger)getGPUPriority { return _gpuPriority; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority {
    return [self setBackgroundGPUPriority:priority offset:0];
}
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(unsigned short)offset {
    (void)offset;
    if (priority > 5) return NO;
    _bgPriority = priority;
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev) {
        nm_v2_device_set_priority(d->_dev, (uint32_t)_gpuPriority, (uint32_t)_bgPriority);
    }
    return YES;
}
- (NSUInteger)getBackgroundGPUPriority { return _bgPriority; }
- (void)setResponsibleProcess:(pid_t)pid { _responsiblePid = pid; }
- (id<MTLCommandBuffer>)commandBuffer {
    NativeAdrenoMetalDevice *d = _device;
    if (!d || !d->_dev) return nil;
    NMV2CommandBuffer *cb = [[NMV2CommandBuffer alloc] init];
    cb->_device = d;
    cb->_queue = self;
    cb->_status = MTLCommandBufferStatusNotEnqueued;
    cb->_userDictionary = [[NSMutableDictionary alloc] init];
    cb->_scheduledHandlers = [[NSMutableArray alloc] init];
    cb->_completedHandlers = [[NSMutableArray alloc] init];
    cb->_retainedObjects = [[NSMutableArray alloc] init];
    if (nm_v2_batch_create(d->_dev, &cb->_batch) != NM_V2_OK) {
        return nil;
    }
    return cb;
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    return [self commandBuffer];
}
@end

@implementation NMV2CommandBuffer
- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandQueue>)commandQueue { return _queue; }
- (MTLCommandBufferStatus)status { return _status; }
- (NSError *)error { return _error; }
- (BOOL)retainedReferences { return YES; }
- (NSMutableDictionary *)userDictionary {
    if (!_userDictionary) {
        _userDictionary = [[NSMutableDictionary alloc] init];
    }
    return _userDictionary;
}
- (void)enqueue {
    if (_status == MTLCommandBufferStatusNotEnqueued) {
        _status = MTLCommandBufferStatusEnqueued;
    }
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (block) [_scheduledHandlers addObject:[block copy]];
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (block) [_completedHandlers addObject:[block copy]];
}
- (void)commit {
    if (_status >= MTLCommandBufferStatusCommitted) return;
    _status = MTLCommandBufferStatusCommitted;
    NativeAdrenoMetalDevice *d = _device;
    if (!d || !d->_dev || !_batch) {
        _status = MTLCommandBufferStatusError;
        _error = nm_make_error(NM_V2_ERR_BACKEND, @"device or batch unavailable");
    } else {
        uint64_t fence = 0;
        const int32_t rc = nm_v2_batch_commit(d->_dev, _batch, &fence);
        if (rc != NM_V2_OK) {
            _status = MTLCommandBufferStatusError;
            _error = nm_make_error(rc, @"nm_v2_batch_commit failed");
        } else {
            _fenceValue = fence;
            _status = MTLCommandBufferStatusScheduled;
        }
    }
    for (MTLCommandBufferHandler h in _scheduledHandlers) {
        h(self);
    }
    [_scheduledHandlers removeAllObjects];
}
- (void)waitUntilScheduled {
    if (_status < MTLCommandBufferStatusCommitted) [self commit];
}
- (void)waitUntilCompleted {
    if (_status < MTLCommandBufferStatusCommitted) [self commit];
    if (_status == MTLCommandBufferStatusCompleted || _status == MTLCommandBufferStatusError) {
        return;
    }
    NativeAdrenoMetalDevice *d = _device;
    if (d && d->_dev && _fenceValue != 0) {
        const int32_t rc = nm_v2_wait_fence(d->_dev, _fenceValue, 5000000000ULL);
        if (rc != NM_V2_OK) {
            _status = MTLCommandBufferStatusError;
            _error = nm_make_error(rc, @"nm_v2_wait_fence failed");
        } else {
            _status = MTLCommandBufferStatusCompleted;
        }
    } else {
        _status = MTLCommandBufferStatusCompleted;
    }
    for (MTLCommandBufferHandler h in _completedHandlers) {
        h(self);
    }
    [_completedHandlers removeAllObjects];
    [_retainedObjects removeAllObjects];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    NMV2BlitCommandEncoder *enc = [[NMV2BlitCommandEncoder alloc] init];
    enc->_cmdBuf = self;
    return enc;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    NMV2ComputeCommandEncoder *enc = [[NMV2ComputeCommandEncoder alloc] init];
    enc->_cmdBuf = self;
    enc->_boundBuffers = [[NSMutableArray alloc] init];
    return enc;
}
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)desc {
    (void)desc;
    // Phase 3 deliverable: explicitly fail rather than fabricating pass (Contract 7).
    _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                           @"NativeAdrenoMetalV2 Phase 2: renderCommandEncoder scheduled for Phase 3");
    return nil;
}
- (void)dealloc {
    if (_batch) {
        nm_v2_batch_destroy(_batch);
        _batch = nullptr;
    }
}
@end

@implementation NMV2BlitCommandEncoder
- (id<MTLDevice>)device { return _cmdBuf ? _cmdBuf->_device : nil; }
- (void)endEncoding {}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    if (![buffer isKindOfClass:[NMV2Buffer class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    NMV2Buffer *b = (NMV2Buffer *)buffer;
    [_cmdBuf->_retainedObjects addObject:b];
    const uint32_t dw = (uint32_t)value * 0x01010101u;
    const uint64_t alignedLen = (range.length + 3u) & ~3ULL;
    nm_v2_batch_blit_fill_buffer(_cmdBuf->_batch, b->_res.token_id, b->_res.token_generation,
                                 b->_res.token_kind, b->_res.token_flags,
                                 (uint64_t)range.location, alignedLen, dw);
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    if (![sourceBuffer isKindOfClass:[NMV2Buffer class]] ||
        ![destinationBuffer isKindOfClass:[NMV2Buffer class]] ||
        !_cmdBuf || !_cmdBuf->_batch) {
        return;
    }
    NMV2Buffer *s = (NMV2Buffer *)sourceBuffer;
    NMV2Buffer *d = (NMV2Buffer *)destinationBuffer;
    [_cmdBuf->_retainedObjects addObject:s];
    [_cmdBuf->_retainedObjects addObject:d];
    nm_v2_batch_blit_copy_buffer(_cmdBuf->_batch, s->_res.token_id, s->_res.token_generation,
                                 s->_res.token_kind, s->_res.token_flags, (uint64_t)sourceOffset,
                                 d->_res.token_id, d->_res.token_generation, d->_res.token_kind,
                                 d->_res.token_flags, (uint64_t)destinationOffset, (uint64_t)size);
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
    (void)sourceSlice; (void)sourceLevel; (void)sourceOrigin;
    (void)destinationSlice; (void)destinationLevel; (void)destinationOrigin;
    if (![sourceTexture isKindOfClass:[NMV2Texture class]] ||
        ![destinationTexture isKindOfClass:[NMV2Texture class]] ||
        !_cmdBuf || !_cmdBuf->_batch) {
        return;
    }
    NMV2Texture *s = (NMV2Texture *)sourceTexture;
    NMV2Texture *d = (NMV2Texture *)destinationTexture;
    [_cmdBuf->_retainedObjects addObject:s];
    [_cmdBuf->_retainedObjects addObject:d];
    nm_v2_batch_blit_copy_texture(_cmdBuf->_batch, s->_res.token_id, s->_res.token_generation,
                                  s->_res.token_kind, s->_res.token_flags,
                                  d->_res.token_id, d->_res.token_generation,
                                  d->_res.token_kind, d->_res.token_flags,
                                  (uint32_t)sourceSize.width, (uint32_t)sourceSize.height);
}
@end

@implementation NMV2ComputeCommandEncoder
- (id<MTLDevice>)device { return _cmdBuf ? _cmdBuf->_device : nil; }
- (void)endEncoding {}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (![state isKindOfClass:[NMV2ComputePipelineState class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    _pipeline = (NMV2ComputePipelineState *)state;
    [_cmdBuf->_retainedObjects addObject:_pipeline];
    if (_pipeline->_shaderRes.token_id != 0) {
        nm_v2_batch_bind_compute_pipeline(_cmdBuf->_batch,
                                          _pipeline->_shaderRes.token_id,
                                          _pipeline->_shaderRes.token_generation,
                                          _pipeline->_shaderRes.token_kind,
                                          _pipeline->_shaderRes.token_flags,
                                          0, _pipeline->_constlenVec4s, _pipeline->_fullRegs,
                                          _pipeline->_halfRegs, _pipeline->_branchstack);
    }
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)offset; (void)index;
    if ([buffer isKindOfClass:[NMV2Buffer class]]) {
        [_boundBuffers addObject:(NMV2Buffer *)buffer];
        [_cmdBuf->_retainedObjects addObject:buffer];
    }
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    (void)index;
    if (!bytes || length == 0) return;
    const uint32_t n = (length > sizeof(_pushConsts)) ? (uint32_t)sizeof(_pushConsts) : (uint32_t)length;
    memcpy(_pushConsts, bytes, n);
    _pushConstBytes = n;
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_cmdBuf || !_cmdBuf->_batch || !_pipeline) return;
    const uint32_t cnt = (uint32_t)_boundBuffers.count;
    uint64_t ids[32];
    uint32_t gens[32];
    uint16_t kinds[32];
    const uint32_t clamped = cnt > 32 ? 32 : cnt;
    for (uint32_t i = 0; i < clamped; ++i) {
        NMV2Buffer *b = _boundBuffers[i];
        ids[i] = b->_res.token_id;
        gens[i] = b->_res.token_generation;
        kinds[i] = b->_res.token_kind;
    }
    nm_v2_batch_dispatch_compute(_cmdBuf->_batch,
                                 (uint32_t)threadgroupsPerGrid.width,
                                 (uint32_t)threadgroupsPerGrid.height,
                                 (uint32_t)threadgroupsPerGrid.depth,
                                 (uint32_t)threadsPerThreadgroup.width,
                                 (uint32_t)threadsPerThreadgroup.height,
                                 (uint32_t)threadsPerThreadgroup.depth,
                                 ids, gens, kinds, clamped,
                                 _pushConsts, _pushConstBytes);
}
@end

@implementation NMV2RenderCommandEncoder
- (id<MTLDevice>)device { return _cmdBuf ? _cmdBuf->_device : nil; }
- (void)endEncoding {}
@end

@implementation NativeAdrenoMetalDevice

- (instancetype)initWithAcceleratorPort:(io_service_t)port {
    if (!nm_check_publish_marker()) {
        return nil;
    }
    self = [super init];
    if (!self) return nil;
    _acceleratorPort = port;
    if (IORegistryEntryGetRegistryEntryID(port, &_registryID) != KERN_SUCCESS) {
        _registryID = 0x43050a01ULL;
    }
    if (nm_v2_device_create((uint32_t)port, &_dev) != NM_V2_OK || !_dev) {
        return nil;
    }
    nm_v2_device_get_info(_dev, &_devInfo);
    return self;
}

- (void)dealloc {
    if (_dev) {
        nm_v2_device_destroy(_dev);
        _dev = nullptr;
    }
}

- (io_service_t)acceleratorPort { return _acceleratorPort; }
- (void)_setAcceleratorService:(id)service { _acceleratorService = service; }
- (void)_setDeviceWrapper:(id)wrapper { _deviceWrapper = wrapper; }
- (id)_deviceWrapper { id w = _deviceWrapper; return w ? w : self; }

- (NSString *)name { return @"Qualcomm Adreno 740 (NativeMetal V2)"; }
- (uint64_t)registryID { return _registryID; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }
- (BOOL)hasUnifiedMemory { return YES; }
- (NSUInteger)gpuCoreCount { return _devInfo.gpu_core_count ? _devInfo.gpu_core_count : 8; }
- (uint64_t)recommendedMaxWorkingSetSize {
    return (NSProcessInfo.processInfo.physicalMemory / 3) * 2;
}
- (NSUInteger)maxBufferLength {
    return _devInfo.max_bo_bytes ? (NSUInteger)_devInfo.max_bo_bytes : (512u * 1024u * 1024u);
}
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 64); }
- (NSUInteger)maxThreadgroupMemoryLength { return 32768; }
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
    switch (gpuFamily) {
        case MTLGPUFamilyCommon1:
        case MTLGPUFamilyCommon2:
        case MTLGPUFamilyCommon3:
        case MTLGPUFamilyMac2:
        case MTLGPUFamilyMetal3:
            return YES;
        default:
            // Honest capability reporting: do NOT claim unsupported Apple imageblock tile families.
            return NO;
    }
}

- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)desc {
    if (!desc) return 256;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    return (NSUInteger)nm_v2_required_linear_bytes_per_row(fmt, (uint32_t)desc.width);
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (!_dev || length == 0) return nil;
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc(_dev, NM_RES_BUFFER, (uint64_t)length, 4096, NM_FMT_NONE,
                             (uint32_t)length, 1, (uint32_t)length, 0, &info) != NM_V2_OK) {
        return nil;
    }
    NMV2Buffer *buf = [[NMV2Buffer alloc] init];
    buf->_device = self;
    buf->_res = info;
    buf->_length = length;
    buf->_options = options;
    return buf;
}

- (id<MTLBuffer>)newBufferWithBytes:(const void *)pointer
                             length:(NSUInteger)length
                            options:(MTLResourceOptions)options {
    NMV2Buffer *buf = (NMV2Buffer *)[self newBufferWithLength:length options:options];
    if (!buf) return nil;
    if (pointer && buf->_res.cpu_ptr) {
        memcpy(buf->_res.cpu_ptr, pointer, length);
        nm_v2_resource_mark_cpu_written(_dev, buf->_res.token_id, buf->_res.token_generation,
                                        buf->_res.token_kind, buf->_res.token_flags);
    }
    return buf;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc {
    const NSUInteger bpr = [self requiredLinearTextureBytesPerRowForDescriptor:desc];
    return [self newLinearTextureWithDescriptor:desc offset:0 bytesPerRow:bpr bytesPerImage:bpr * desc.height];
}

- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
                                   bytesPerImage:(NSUInteger)bytesPerImage {
    if (!_dev || !desc || desc.width == 0 || desc.height == 0) return nil;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    const NSUInteger bpr = bytesPerRow ? bytesPerRow : [self requiredLinearTextureBytesPerRowForDescriptor:desc];
    const uint64_t totalBytes = (bytesPerImage >= bpr * desc.height)
        ? (uint64_t)bytesPerImage
        : (uint64_t)bpr * (uint64_t)desc.height;
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc(_dev, NM_RES_TEXTURE_2D, totalBytes, 4096, fmt,
                             (uint32_t)desc.width, (uint32_t)desc.height, (uint32_t)bpr,
                             0, &info) != NM_V2_OK) {
        return nil;
    }
    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = self;
    tex->_res = info;
    tex->_desc = [desc copy];
    tex->_bytesPerRow = bpr;
    tex->_bytesPerImage = (NSUInteger)totalBytes;
    tex->_bufferOffset = offset;
    return tex;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                 iosurface:(IOSurfaceRef)iosurface
                                     plane:(NSUInteger)plane {
    if (!_dev || !desc || !iosurface) return nil;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    void *base = (IOSurfaceGetPlaneCount(iosurface) > 0)
        ? IOSurfaceGetBaseAddressOfPlane(iosurface, plane)
        : IOSurfaceGetBaseAddress(iosurface);
    const size_t bpr = (IOSurfaceGetPlaneCount(iosurface) > 0)
        ? IOSurfaceGetBytesPerRowOfPlane(iosurface, plane)
        : IOSurfaceGetBytesPerRow(iosurface);
    const size_t allocSize = IOSurfaceGetAllocSize(iosurface);
    if (!base || allocSize == 0) return nil;

    // Zero-copy host page pin via NativeAdrenoMethodBoImport (explicit cache maintenance contract).
    const uint64_t pageAlignedAddr = ((uint64_t)(uintptr_t)base) & ~4095ULL;
    const uint64_t alignedSize = ((uint64_t)allocSize + 4095ULL) & ~4095ULL;
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc(_dev, NM_RES_EXTERNAL_IOSURFACE, alignedSize, 4096, fmt,
                             (uint32_t)desc.width, (uint32_t)desc.height, (uint32_t)bpr,
                             pageAlignedAddr, &info) != NM_V2_OK) {
        return nil;
    }
    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = self;
    tex->_res = info;
    tex->_desc = [desc copy];
    CFRetain(iosurface);
    tex->_iosurface = iosurface;
    tex->_iosurfacePlane = plane;
    tex->_bytesPerRow = bpr;
    tex->_bytesPerImage = allocSize;
    return tex;
}

- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor {
    if (!_dev || !descriptor || descriptor.size == 0) return nil;
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc(_dev, NM_RES_HEAP, (uint64_t)descriptor.size, 4096, NM_FMT_NONE,
                             (uint32_t)descriptor.size, 1, (uint32_t)descriptor.size,
                             0, &info) != NM_V2_OK) {
        return nil;
    }
    NMV2Heap *heap = [[NMV2Heap alloc] init];
    heap->_device = self;
    heap->_res = info;
    heap->_desc = [descriptor copy];
    return heap;
}

- (id<MTLCommandQueue>)newCommandQueue {
    NMV2CommandQueue *q = [[NMV2CommandQueue alloc] init];
    q->_device = self;
    q->_gpuPriority = 1;
    q->_bgPriority = 2;
    return q;
}

- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCount {
    (void)maxCount;
    return [self newCommandQueue];
}

- (id<MTLLibrary>)newDefaultLibrary {
    NMV2Library *lib = [[NMV2Library alloc] init];
    lib->_device = self;
    lib->_functions = [[NSMutableDictionary alloc] init];
    return lib;
}

- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                               options:(MTLCompileOptions *)options
                                 error:(NSError **)error {
    (void)source; (void)options;
    if (error) {
        *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                               @"Online MSL->AIR->NIR->IR3 compilation wired in @air-compiler integration");
    }
    return nil;
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                             error:(NSError **)error {
    if (![computeFunction isKindOfClass:[NMV2Function class]]) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"invalid compute function");
        return nil;
    }
    NMV2ComputePipelineState *pso = [[NMV2ComputePipelineState alloc] init];
    pso->_device = self;
    pso->_function = (NMV2Function *)computeFunction;
    return pso;
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                             error:(NSError **)error {
    (void)descriptor;
    if (error) {
        *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                               @"NativeAdrenoMetalV2 Phase 2: render pipelines scheduled for Phase 3");
    }
    return nil;
}

- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor {
    (void)descriptor;
    NMV2SamplerState *s = [[NMV2SamplerState alloc] init];
    s->_device = self;
    return s;
}

- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor {
    (void)descriptor;
    NMV2DepthStencilState *ds = [[NMV2DepthStencilState alloc] init];
    ds->_device = self;
    return ds;
}

- (id<MTLEvent>)newEvent {
    NMV2Event *ev = [[NMV2Event alloc] init];
    ev->_device = self;
    return ev;
}

- (id<MTLSharedEvent>)newSharedEvent {
    NMV2SharedEvent *ev = [[NMV2SharedEvent alloc] init];
    ev->_device = self;
    return ev;
}

- (id<MTLFence>)newFence {
    NMV2Fence *f = [[NMV2Fence alloc] init];
    f->_device = self;
    return f;
}

- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                                 error:(NSError **)error {
    (void)descriptor; (void)error;
    NMV2BinaryArchive *ba = [[NMV2BinaryArchive alloc] init];
    ba->_device = self;
    return ba;
}

@end

#pragma clang diagnostic pop
