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
#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"

static inline uint32_t nm_v2_f32_bits(double v) {
    const float f = (float)v;
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
}

static inline uint32_t nm_v2_map_load_action(MTLLoadAction action) {
    switch (action) {
        case MTLLoadActionLoad:  return NM_LOAD_ACTION_LOAD;
        case MTLLoadActionClear: return NM_LOAD_ACTION_CLEAR;
        default:                 return NM_LOAD_ACTION_DONT_CARE;
    }
}

static inline uint32_t nm_v2_map_store_action(MTLStoreAction action) {
    return (action == MTLStoreActionDontCare) ? NM_STORE_ACTION_DONT_CARE : NM_STORE_ACTION_STORE;
}

static inline BOOL nm_v2_map_prim_type(MTLPrimitiveType pt, uint32_t *out) {
    switch (pt) {
        case MTLPrimitiveTypePoint:         *out = NM_PRIM_POINT_LIST; return YES;
        case MTLPrimitiveTypeLine:          *out = NM_PRIM_LINE_LIST; return YES;
        case MTLPrimitiveTypeLineStrip:     *out = NM_PRIM_LINE_STRIP; return YES;
        case MTLPrimitiveTypeTriangle:      *out = NM_PRIM_TRIANGLE_LIST; return YES;
        case MTLPrimitiveTypeTriangleStrip: *out = NM_PRIM_TRIANGLE_STRIP; return YES;
        default:                            return NO;
    }
}

static inline uint32_t nm_v2_map_cull_mode(MTLCullMode mode) {
    switch (mode) {
        case MTLCullModeFront: return NM_CULL_FRONT;
        case MTLCullModeBack:  return NM_CULL_BACK;
        default:               return NM_CULL_NONE;
    }
}

static inline uint32_t nm_v2_map_compare_func(MTLCompareFunction fn) {
    switch (fn) {
        case MTLCompareFunctionNever:        return NM_COMPARE_NEVER;
        case MTLCompareFunctionLess:         return NM_COMPARE_LESS;
        case MTLCompareFunctionEqual:        return NM_COMPARE_EQUAL;
        case MTLCompareFunctionLessEqual:    return NM_COMPARE_LESS_EQUAL;
        case MTLCompareFunctionGreater:      return NM_COMPARE_GREATER;
        case MTLCompareFunctionNotEqual:     return NM_COMPARE_NOT_EQUAL;
        case MTLCompareFunctionGreaterEqual: return NM_COMPARE_GREATER_EQUAL;
        default:                             return NM_COMPARE_ALWAYS;
    }
}

static inline uint32_t nm_v2_map_blend_factor(MTLBlendFactor f) {
    switch (f) {
        case MTLBlendFactorZero:                     return NM_BLEND_ZERO;
        case MTLBlendFactorOne:                      return NM_BLEND_ONE;
        case MTLBlendFactorSourceColor:              return NM_BLEND_SRC_COLOR;
        case MTLBlendFactorOneMinusSourceColor:      return NM_BLEND_ONE_MINUS_SRC_COLOR;
        case MTLBlendFactorSourceAlpha:              return NM_BLEND_SRC_ALPHA;
        case MTLBlendFactorOneMinusSourceAlpha:      return NM_BLEND_ONE_MINUS_SRC_ALPHA;
        case MTLBlendFactorDestinationColor:         return NM_BLEND_DST_COLOR;
        case MTLBlendFactorOneMinusDestinationColor: return NM_BLEND_ONE_MINUS_DST_COLOR;
        case MTLBlendFactorDestinationAlpha:         return NM_BLEND_DST_ALPHA;
        case MTLBlendFactorOneMinusDestinationAlpha: return NM_BLEND_ONE_MINUS_DST_ALPHA;
        default:                                     return NM_BLEND_ONE;
    }
}

static inline uint32_t nm_v2_map_blend_op(MTLBlendOperation op) {
    switch (op) {
        case MTLBlendOperationSubtract:        return NM_BLEND_OP_SUBTRACT;
        case MTLBlendOperationReverseSubtract: return NM_BLEND_OP_REVERSE_SUBTRACT;
        case MTLBlendOperationMin:             return NM_BLEND_OP_MIN;
        case MTLBlendOperationMax:             return NM_BLEND_OP_MAX;
        default:                               return NM_BLEND_OP_ADD;
    }
}

static inline uint32_t nm_v2_map_vertex_format(MTLVertexFormat fmt) {
    switch (fmt) {
        case MTLVertexFormatFloat:            return NM_VTX_FMT_FLOAT;
        case MTLVertexFormatFloat2:           return NM_VTX_FMT_FLOAT2;
        case MTLVertexFormatFloat3:           return NM_VTX_FMT_FLOAT3;
        case MTLVertexFormatFloat4:           return NM_VTX_FMT_FLOAT4;
        case MTLVertexFormatUChar4Normalized: return NM_VTX_FMT_UCHAR4_NORM;
        case MTLVertexFormatHalf2:            return NM_VTX_FMT_HALF2;
        case MTLVertexFormatHalf4:            return NM_VTX_FMT_HALF4;
        case MTLVertexFormatUInt:             return NM_VTX_FMT_UINT;
        case MTLVertexFormatUInt4:            return NM_VTX_FMT_UINT4;
        default:                              return NM_VTX_FMT_NONE;
    }
}

static inline uint32_t nm_v2_map_color_write_mask(MTLColorWriteMask mask) {
    uint32_t out = 0;
    if (mask & MTLColorWriteMaskRed)   out |= 1u << 0;
    if (mask & MTLColorWriteMaskGreen) out |= 1u << 1;
    if (mask & MTLColorWriteMaskBlue)  out |= 1u << 2;
    if (mask & MTLColorWriteMaskAlpha) out |= 1u << 3;
    return out;
}

// Private IOGPU discovery base class resolved from IOGPU.framework at link time.
// macOS +[IOGPUMetalDevice registerAcceleratorService:] requires MetalPluginClassName to
// subclass IOGPUMetalDevice, while the returned device itself is a dynamically subclassed
// _MTLDevice so -[IOGPUMetalDevice dealloc] never tears down uninitialized _deviceRef (#179.4).
@interface IOGPUMetalDevice : NSObject
@end

static NSString *const kNMV2ErrorDomain = @"org.blu-sharky.NativeAdrenoMetalV2";
static char kNMV2DeviceStateKey = 0;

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

// ============================================================================
// Device Backing State (retained via associated object on dynamic _MTLDevice)
// ============================================================================
@interface NMV2DeviceState : NSObject {
@public
    io_service_t _acceleratorPort;
    id _acceleratorService;
    __weak id _deviceWrapper;
    NmV2Device *_dev;
    NmV2DeviceInfo _devInfo;
    uint64_t _registryID;
    dispatch_queue_t _completionQueue;
}
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

@implementation NMV2DeviceState
- (instancetype)initWithAcceleratorPort:(io_service_t)port {
    self = [super init];
    if (!self) return nil;
    if (!port) return nil;
    // Retain our own IOKit port reference because callers (Metal discovery /
    // OfflineMetalPluginProbe) release `port` right after initWithAcceleratorPort: (#179.4).
    IOObjectRetain(port);
    _acceleratorPort = port;
    if (IORegistryEntryGetRegistryEntryID(port, &_registryID) != KERN_SUCCESS) {
        _registryID = 0x43050a01ULL;
    }
    if (nm_v2_device_create((uint32_t)port, &_dev) != NM_V2_OK || !_dev) {
        IOObjectRelease(_acceleratorPort);
        _acceleratorPort = 0;
        return nil;
    }
    nm_v2_device_get_info(_dev, &_devInfo);
    _completionQueue = dispatch_queue_create("org.blu-sharky.NativeAdrenoMetalV2.completion",
                                             DISPATCH_QUEUE_SERIAL);
    return self;
}

- (void)dealloc {
    if (_dev) {
        nm_v2_device_destroy(_dev);
        _dev = nullptr;
    }
    if (_acceleratorPort) {
        IOObjectRelease(_acceleratorPort);
        _acceleratorPort = 0;
    }
}
@end

static inline NMV2DeviceState *nm_v2_state(id device) {
    if (!device) return nil;
    return (NMV2DeviceState *)objc_getAssociatedObject(device, &kNMV2DeviceStateKey);
}

// ============================================================================
// Resource Objects: Buffer, Texture (Linear / Aliased Buffer / IOSurface), Heap
// ============================================================================
@interface NMV2Buffer : NSObject <MTLBuffer> {
@public
    __weak id<MTLDevice> _device;
    NmV2ResourceInfo _res;
    NSUInteger _length;
    MTLResourceOptions _options;
    BOOL _aliasable;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2Texture : NSObject <MTLTexture> {
@public
    __weak id<MTLDevice> _device;
    NmV2ResourceInfo _res;
    NmV2ResourceInfo _rootRes; // Non-zero only when _res is a sub-view of an owned root IOSurface BO
    MTLTextureDescriptor *_desc;
    NMV2Buffer *_parentBuffer; // Non-nil when aliasing a parent NMV2Buffer (#179.4)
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
    __weak id<MTLDevice> _device;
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
    __weak id<MTLDevice> _device;
    NSString *_name;
    MTLFunctionType _functionType;
    NSData *_ir3Bytecode; // Must be non-empty compiled A740 IR3 before PSO creation (Contract 7)
    uint32_t _constlenVec4s;
    uint32_t _instrlenBlocks;
    uint32_t _fullRegs;
    uint32_t _halfRegs;
    uint32_t _branchstack;
    uint32_t _shaderFlags;
    // Graphics VS/FS linkage metadata (populated by compiler-shim / air-to-nir reflection).
    uint32_t _vpcStride;
    uint32_t _posLoc;
    uint32_t _psizeLoc;
    uint32_t _numNonposVar;
    uint32_t _vsOutCount;
    uint32_t _vfdVertexRegid;
    uint32_t _vfdInstanceRegid;
    uint32_t _psIjPerspPixelRegid;
    uint32_t _psOutputRegid;
    uint32_t _psSysvalRegs;
    uint32_t _vsOutReg[4];
    uint32_t _vsVpcDst[4];
    uint8_t _bitCodeHash[32];
}
@property(copy, nullable) NSString *label;
- (const void *)bitCodeHash;
@end

@interface NMV2Library : NSObject <MTLLibrary> {
@public
    __weak id<MTLDevice> _device;
    NSMutableDictionary<NSString *, NMV2Function *> *_functions;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2ComputePipelineState : NSObject <MTLComputePipelineState> {
@public
    __weak id<MTLDevice> _device;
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

static constexpr uint32_t kNMV2MaxVertexBindings = 8;
static constexpr uint32_t kNMV2MaxVertexAttrs = 8;

@interface NMV2RenderPipelineState : NSObject <MTLRenderPipelineState> {
@public
    __weak id<MTLDevice> _device;
    NMV2Function *_vertexFunction;
    NMV2Function *_fragmentFunction;
    NmV2ResourceInfo _vsRes;
    NmV2ResourceInfo _fsRes;
    NmV2RenderPipelineDesc _descTemplate;
    uint32_t _vertexBindingSlotMap[kNMV2MaxVertexBindings];
    uint32_t _vertexBindingStrides[kNMV2MaxVertexBindings];
    uint32_t _vertexBindingPerInstance[kNMV2MaxVertexBindings];
    uint32_t _vertexBindingCount;
    NmV2VertexAttrDesc _vertexAttrs[kNMV2MaxVertexAttrs];
    uint32_t _vertexAttrCount;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2SamplerState : NSObject <MTLSamplerState> {
@public
    __weak id<MTLDevice> _device;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2DepthStencilState : NSObject <MTLDepthStencilState> {
@public
    __weak id<MTLDevice> _device;
    uint32_t _depthTestEnable;
    uint32_t _depthWriteEnable;
    uint32_t _depthCompareFunc;
    uint32_t _stencilEnable;
    uint8_t _stencilReadMask;
    uint8_t _stencilWriteMask;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2Event : NSObject <MTLEvent> {
@public
    __weak id<MTLDevice> _device;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2SharedEvent : NSObject <MTLSharedEvent> {
@public
    __weak id<MTLDevice> _device;
    uint64_t _signaledValue;
}
@property(copy, nullable) NSString *label;
@property uint64_t signaledValue;
@end

@interface NMV2Fence : NSObject <MTLFence> {
@public
    __weak id<MTLDevice> _device;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2BinaryArchive : NSObject <MTLBinaryArchive> {
@public
    __weak id<MTLDevice> _device;
}
@property(copy, nullable) NSString *label;
@end

// ============================================================================
// Queue, CommandBuffer, Blit & Compute Encoders
// ============================================================================
@interface NMV2CommandQueue : NSObject <MTLCommandQueue> {
@public
    __weak id<MTLDevice> _device;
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
- (BOOL)_setGPUPriority:(NSUInteger)priority backgroundPriority:(NSUInteger)bgPriority;
- (void)setResponsibleProcess:(pid_t)pid;
@end

@interface NMV2CommandBuffer : NSObject <MTLCommandBuffer> {
@public
    __weak id<MTLDevice> _device;
    NMV2CommandQueue *_queue;
    NmV2CommandBatch *_batch;
    uint64_t _fenceValue;
    MTLCommandBufferStatus _status;
    NSError *_error;
    NSMutableDictionary *_userDictionary;
    NSMutableArray<MTLCommandBufferHandler> *_scheduledHandlers;
    NSMutableArray<MTLCommandBufferHandler> *_completedHandlers;
    NSMutableArray *_retainedObjects;
    dispatch_semaphore_t _doneSem;
    BOOL _finished;
    BOOL _hasGpuCommands;
}
@property(copy, nullable) NSString *label;
- (NSMutableDictionary *)userDictionary;
- (BOOL)_flushPendingGpuCommandsForCpuSync;
- (void)_completeWithWaitCode:(int32_t)wrc;
@end

@interface NMV2BlitCommandEncoder : NSObject <MTLBlitCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
}
@property(copy, nullable) NSString *label;
@end

static constexpr uint32_t kNMV2MaxComputeBufferSlots = 32;

@interface NMV2ComputeCommandEncoder : NSObject <MTLComputeCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
    NMV2ComputePipelineState *_pipeline;
    NMV2Buffer *_boundBuffers[kNMV2MaxComputeBufferSlots];
    uint64_t _boundOffsets[kNMV2MaxComputeBufferSlots];
    NSData *_boundInlineBytes[kNMV2MaxComputeBufferSlots];
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2RenderCommandEncoder : NSObject <MTLRenderCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
    NMV2RenderPipelineState *_pipeline;
    NMV2DepthStencilState *_depthStencil;
    MTLViewport _viewport;
    MTLScissorRect _scissor;
    uint32_t _renderWidth;
    uint32_t _renderHeight;
    uint32_t _cullMode;
    uint32_t _frontFacingCw;
    uint8_t _stencilRef;
    BOOL _pipelineStateDirty;
    BOOL _depthStencilDirty;
    BOOL _vertexBuffersDirty;
    BOOL _ended;
    NMV2Buffer *_vertexBuffers[kNMV2MaxComputeBufferSlots];
    uint64_t _vertexOffsets[kNMV2MaxComputeBufferSlots];
}
@property(copy, nullable) NSString *label;
@end

// Method template class copied onto our dynamic `_MTLDevice` subclass `"NMV2MetalDevice"`.
@interface NMV2DeviceMethods : NSObject
@end

// Principal discovery shell (`MetalPluginClassName` in Info.plist).
@interface NativeAdrenoMetalDevice : IOGPUMetalDevice
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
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
- (void)setResponsibleProcess:(pid_t)pid { (void)pid; }
- (void)didModifyRange:(NSRange)range {
    (void)range;
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev && _res.token_id != 0) {
        nm_v2_resource_mark_cpu_written(st->_dev, _res.token_id, _res.token_generation,
                                        _res.token_kind, _res.token_flags);
    }
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                    offset:(NSUInteger)offset
                               bytesPerRow:(NSUInteger)bytesPerRow {
    // True zero-copy aliased texture view over `self` (NOT a separate BO allocation, #179.4).
    NMV2DeviceState *st = nm_v2_state(_device);
    if (!st || !st->_dev || !desc || desc.width == 0 || desc.height == 0 || _res.token_id == 0) {
        return nil;
    }
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    const NSUInteger bpr = bytesPerRow
        ? bytesPerRow
        : (NSUInteger)nm_v2_required_linear_bytes_per_row(fmt, (uint32_t)desc.width);
    if (bpr == 0 || desc.height > (NSUInteger)(UINT64_MAX / bpr)) {
        return nil;
    }
    const uint64_t viewBytes = (uint64_t)bpr * (uint64_t)desc.height;
    if (offset > _length || viewBytes > (uint64_t)(_length - offset)) {
        return nil;
    }
    NmV2ResourceInfo viewInfo{};
    if (nm_v2_resource_create_view(st->_dev, _res.token_id, _res.token_generation,
                                   _res.token_kind, _res.token_flags,
                                   NM_RES_TEXTURE_2D, (uint64_t)offset, viewBytes,
                                   fmt, (uint32_t)desc.width, (uint32_t)desc.height,
                                   (uint32_t)bpr, &viewInfo) != NM_V2_OK) {
        return nil;
    }
    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = _device;
    tex->_parentBuffer = self;
    tex->_res = viewInfo;
    tex->_desc = [desc copy];
    tex->_bytesPerRow = bpr;
    tex->_bytesPerImage = (NSUInteger)viewBytes;
    tex->_bufferOffset = offset;
    return tex;
}
- (void)dealloc {
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev && _res.token_id != 0) {
        nm_v2_resource_destroy(st->_dev, _res.token_id, _res.token_generation,
                               _res.token_kind, _res.token_flags);
    }
}
@end

@implementation NMV2Texture
- (id<MTLDevice>)device { return _device; }
- (id<MTLBuffer>)buffer { return _parentBuffer; }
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
- (void)setResponsibleProcess:(pid_t)pid { (void)pid; }
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow {
    (void)level;
    if (!_res.cpu_ptr || !pixelBytes || region.size.width == 0 || region.size.height == 0) {
        return;
    }
    if (region.origin.x > _desc.width || region.size.width > _desc.width - region.origin.x ||
        region.origin.y > _desc.height || region.size.height > _desc.height - region.origin.y) {
        return;
    }
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)_desc.pixelFormat);
    const uint32_t bpp = nm_v2_bytes_per_pixel(fmt);
    if (bpp == 0) return;
    const NSUInteger xByteOff = region.origin.x * bpp;
    const NSUInteger copyRow = region.size.width * bpp;
    const NSUInteger srcStride = bytesPerRow ? bytesPerRow : copyRow;
    if (copyRow > srcStride || xByteOff > _bytesPerRow || copyRow > _bytesPerRow - xByteOff) {
        return;
    }
    if (_iosurface) {
        IOSurfaceLock(_iosurface, 0, nullptr);
    }
    uint8_t *dst = (uint8_t *)_res.cpu_ptr;
    const uint8_t *src = (const uint8_t *)pixelBytes;
    for (NSUInteger y = 0; y < region.size.height; ++y) {
        const NSUInteger dstOff = (region.origin.y + y) * _bytesPerRow + xByteOff;
        if (dstOff <= _res.size_bytes && copyRow <= _res.size_bytes - dstOff) {
            memcpy(dst + dstOff, src + y * srcStride, copyRow);
        }
    }
    if (_iosurface) {
        IOSurfaceUnlock(_iosurface, 0, nullptr);
    }
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev && _res.token_id != 0) {
        nm_v2_resource_mark_cpu_written(st->_dev, _res.token_id, _res.token_generation,
                                        _res.token_kind, _res.token_flags);
    }
}
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level {
    (void)level;
    if (!_res.cpu_ptr || !pixelBytes || region.size.width == 0 || region.size.height == 0) {
        return;
    }
    if (region.origin.x > _desc.width || region.size.width > _desc.width - region.origin.x ||
        region.origin.y > _desc.height || region.size.height > _desc.height - region.origin.y) {
        return;
    }
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)_desc.pixelFormat);
    const uint32_t bpp = nm_v2_bytes_per_pixel(fmt);
    if (bpp == 0) return;
    const NSUInteger xByteOff = region.origin.x * bpp;
    const NSUInteger copyRow = region.size.width * bpp;
    const NSUInteger dstStride = bytesPerRow ? bytesPerRow : copyRow;
    if (copyRow > dstStride || xByteOff > _bytesPerRow || copyRow > _bytesPerRow - xByteOff) {
        return;
    }
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev && _res.token_id != 0) {
        nm_v2_resource_prepare_cpu_read(st->_dev, _res.token_id, _res.token_generation,
                                        _res.token_kind, _res.token_flags);
    }
    if (_iosurface) {
        IOSurfaceLock(_iosurface, kIOSurfaceLockReadOnly, nullptr);
    }
    const uint8_t *src = (const uint8_t *)_res.cpu_ptr;
    uint8_t *dst = (uint8_t *)pixelBytes;
    for (NSUInteger y = 0; y < region.size.height; ++y) {
        const NSUInteger srcOff = (region.origin.y + y) * _bytesPerRow + xByteOff;
        if (srcOff <= _res.size_bytes && copyRow <= _res.size_bytes - srcOff) {
            memcpy(dst + y * dstStride, src + srcOff, copyRow);
        }
    }
    if (_iosurface) {
        IOSurfaceUnlock(_iosurface, kIOSurfaceLockReadOnly, nullptr);
    }
}
- (void)dealloc {
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev) {
        if (_res.token_id != 0) {
            nm_v2_resource_destroy(st->_dev, _res.token_id, _res.token_generation,
                                   _res.token_kind, _res.token_flags);
        }
        if (_rootRes.token_id != 0 && _rootRes.token_id != _res.token_id) {
            nm_v2_resource_destroy(st->_dev, _rootRes.token_id, _rootRes.token_generation,
                                   _rootRes.token_kind, _rootRes.token_flags);
        }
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
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev && _res.token_id != 0) {
        nm_v2_resource_destroy(st->_dev, _res.token_id, _res.token_generation,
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
    // Contract 7 strict honesty: NEVER fabricate dummy functions lacking IR3 bytecode (#179.4).
    if (!functionName) return nil;
    return _functions[functionName];
}
@end

@implementation NMV2ComputePipelineState
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)threadExecutionWidth { return 64; }
- (NSUInteger)staticThreadgroupMemoryLength { return 0; }
- (void)dealloc {
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev && _shaderRes.token_id != 0) {
        nm_v2_resource_destroy(st->_dev, _shaderRes.token_id, _shaderRes.token_generation,
                               _shaderRes.token_kind, _shaderRes.token_flags);
    }
}
@end

@implementation NMV2RenderPipelineState
- (id<MTLDevice>)device { return _device; }
- (void)dealloc {
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev) {
        if (_vsRes.token_id != 0) {
            nm_v2_resource_destroy(st->_dev, _vsRes.token_id, _vsRes.token_generation,
                                   _vsRes.token_kind, _vsRes.token_flags);
        }
        if (_fsRes.token_id != 0) {
            nm_v2_resource_destroy(st->_dev, _fsRes.token_id, _fsRes.token_generation,
                                   _fsRes.token_kind, _fsRes.token_flags);
        }
    }
}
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
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev) {
        nm_v2_device_set_priority(st->_dev, (uint32_t)_gpuPriority, (uint32_t)_bgPriority);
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
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev) {
        nm_v2_device_set_priority(st->_dev, (uint32_t)_gpuPriority, (uint32_t)_bgPriority);
    }
    return YES;
}
- (NSUInteger)getBackgroundGPUPriority { return _bgPriority; }
- (BOOL)_setGPUPriority:(NSUInteger)priority backgroundPriority:(NSUInteger)bgPriority {
    if (priority == 3 || priority > 5 || bgPriority > 5) return NO;
    _gpuPriority = priority;
    _bgPriority = bgPriority;
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev) {
        nm_v2_device_set_priority(st->_dev, (uint32_t)_gpuPriority, (uint32_t)_bgPriority);
    }
    return YES;
}
- (void)setResponsibleProcess:(pid_t)pid { _responsiblePid = pid; }
- (id<MTLCommandBuffer>)commandBuffer {
    NMV2DeviceState *st = nm_v2_state(_device);
    if (!st || !st->_dev) return nil;
    NMV2CommandBuffer *cb = [[NMV2CommandBuffer alloc] init];
    cb->_device = _device;
    cb->_queue = self;
    cb->_status = MTLCommandBufferStatusNotEnqueued;
    cb->_userDictionary = [[NSMutableDictionary alloc] init];
    cb->_scheduledHandlers = [[NSMutableArray alloc] init];
    cb->_completedHandlers = [[NSMutableArray alloc] init];
    cb->_retainedObjects = [[NSMutableArray alloc] init];
    cb->_doneSem = dispatch_semaphore_create(0);
    if (nm_v2_batch_create(st->_dev, &cb->_batch) != NM_V2_OK) {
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
- (MTLCommandBufferStatus)status {
    @synchronized(self) { return _status; }
}
- (NSError *)error {
    @synchronized(self) { return _error; }
}
- (BOOL)retainedReferences { return YES; }
- (NSMutableDictionary *)userDictionary {
    @synchronized(self) {
        if (!_userDictionary) {
            _userDictionary = [[NSMutableDictionary alloc] init];
        }
        return _userDictionary;
    }
}
- (void)enqueue {
    @synchronized(self) {
        if (_status == MTLCommandBufferStatusNotEnqueued) {
            _status = MTLCommandBufferStatusEnqueued;
        }
    }
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (!block) return;
    MTLCommandBufferHandler copied = [block copy];
    BOOL alreadyScheduled = NO;
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusScheduled) {
            alreadyScheduled = YES;
        } else {
            [_scheduledHandlers addObject:copied];
        }
    }
    if (alreadyScheduled) {
        copied(self);
    }
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (!block) return;
    MTLCommandBufferHandler copied = [block copy];
    BOOL alreadyFinished = NO;
    @synchronized(self) {
        if (_finished) {
            alreadyFinished = YES;
        } else {
            [_completedHandlers addObject:copied];
        }
    }
    if (alreadyFinished) {
        copied(self);
    }
}
- (void)_completeWithWaitCode:(int32_t)wrc {
    NSArray<MTLCommandBufferHandler> *handlers = nil;
    @synchronized(self) {
        if (_finished) return;
        _finished = YES;
        if (wrc != NM_V2_OK) {
            _status = MTLCommandBufferStatusError;
            if (!_error) {
                _error = nm_make_error(wrc, @"nm_v2_wait_fence failed");
            }
        } else if (_status != MTLCommandBufferStatusError) {
            _status = MTLCommandBufferStatusCompleted;
        }
        handlers = [_completedHandlers copy];
        [_completedHandlers removeAllObjects];
        [_retainedObjects removeAllObjects];
        dispatch_semaphore_signal(_doneSem);
    }
    for (MTLCommandBufferHandler h in handlers) {
        h(self);
    }
}
- (BOOL)_flushPendingGpuCommandsForCpuSync {
    // Synchronously drains any earlier GPU commands on this CB before an unaligned CPU byte fill
    // so hazard order between prior GPU commands and subsequent commands is preserved (#179.4).
    if (!_hasGpuCommands) return YES;
    NMV2DeviceState *st = nm_v2_state(_device);
    if (!st || !st->_dev || !_batch) return NO;
    uint64_t midFence = 0;
    const int32_t crc = nm_v2_batch_commit(st->_dev, _batch, &midFence);
    if (crc != NM_V2_OK) {
        @synchronized(self) {
            _error = nm_make_error(crc, @"intermediate GPU flush failed");
        }
        return NO;
    }
    _hasGpuCommands = NO;
    if (midFence != 0) {
        const int32_t wrc = nm_v2_wait_fence(st->_dev, midFence, 5000000000ULL);
        if (wrc != NM_V2_OK) {
            @synchronized(self) {
                _error = nm_make_error(wrc, @"intermediate GPU wait failed");
            }
            return NO;
        }
    }
    return YES;
}
- (void)commit {
    NSArray<MTLCommandBufferHandler> *schedHandlers = nil;
    NMV2DeviceState *st = nm_v2_state(_device);
    uint64_t submittedFence = 0;
    int32_t commitRc = NM_V2_OK;
    BOOL hasExistingError = NO;

    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted) return;
        _status = MTLCommandBufferStatusCommitted;
        hasExistingError = (_error != nil);
    }

    if (hasExistingError) {
        commitRc = NM_V2_ERR_UNSUPPORTED;
        @synchronized(self) {
            _status = MTLCommandBufferStatusError;
            schedHandlers = [_scheduledHandlers copy];
            [_scheduledHandlers removeAllObjects];
        }
    } else if (!st || !st->_dev || !_batch) {
        commitRc = NM_V2_ERR_BACKEND;
        @synchronized(self) {
            _status = MTLCommandBufferStatusError;
            _error = nm_make_error(NM_V2_ERR_BACKEND, @"device or batch unavailable");
            schedHandlers = [_scheduledHandlers copy];
            [_scheduledHandlers removeAllObjects];
        }
    } else {
        commitRc = nm_v2_batch_commit(st->_dev, _batch, &submittedFence);
        @synchronized(self) {
            if (commitRc != NM_V2_OK) {
                _status = MTLCommandBufferStatusError;
                _error = nm_make_error(commitRc, @"nm_v2_batch_commit failed");
            } else {
                _fenceValue = submittedFence;
                _status = MTLCommandBufferStatusScheduled;
            }
            schedHandlers = [_scheduledHandlers copy];
            [_scheduledHandlers removeAllObjects];
        }
    }

    for (MTLCommandBufferHandler h in schedHandlers) {
        h(self);
    }

    // Drive fence retirement & completedHandlers asynchronously on the device's serial
    // completion queue so WindowServer/CA/MPS callers using commit+addCompletedHandler
    // NEVER leak in-flight batches or stall on max_inflight_batches=64 (#179.4).
    if (commitRc == NM_V2_OK && submittedFence != 0 && st && st->_completionQueue) {
        dispatch_async(st->_completionQueue, ^{
            const int32_t wrc = nm_v2_wait_fence(st->_dev, submittedFence, 5000000000ULL);
            [self _completeWithWaitCode:wrc];
        });
    } else {
        [self _completeWithWaitCode:commitRc];
    }
}
- (void)waitUntilScheduled {
    if ([self status] < MTLCommandBufferStatusCommitted) [self commit];
}
- (void)waitUntilCompleted {
    if ([self status] < MTLCommandBufferStatusCommitted) [self commit];
    dispatch_semaphore_wait(_doneSem, DISPATCH_TIME_FOREVER);
    dispatch_semaphore_signal(_doneSem);
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    NMV2BlitCommandEncoder *enc = [[NMV2BlitCommandEncoder alloc] init];
    enc->_cmdBuf = self;
    return enc;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    NMV2ComputeCommandEncoder *enc = [[NMV2ComputeCommandEncoder alloc] init];
    enc->_cmdBuf = self;
    return enc;
}
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)desc {
    if (!desc || !_batch) {
        @synchronized(self) {
            _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"renderCommandEncoderWithDescriptor: invalid descriptor or batch");
        }
        return nil;
    }

    NmV2RenderPassDesc rp{};
    rp.render_mode = NM_RENDER_MODE_SYSMEM;
    rp.sample_count = 1;
    NSMutableArray *passTextures = [[NSMutableArray alloc] init];

    uint32_t derivedWidth = (uint32_t)desc.renderTargetWidth;
    uint32_t derivedHeight = (uint32_t)desc.renderTargetHeight;
    BOOL sawColorGap = NO;

    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = desc.colorAttachments[i];
        id<MTLTexture> texObj = att ? att.texture : nil;
        if (!texObj) {
            sawColorGap = YES;
            continue;
        }
        if (sawColorGap) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"Layer 1 Sysmem 3D requires contiguous colorAttachments[0..N-1]");
            }
            return nil;
        }
        if (![texObj isKindOfClass:[NMV2Texture class]]) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"color attachment is not a NativeAdrenoMetalV2 texture");
            }
            return nil;
        }
        NMV2Texture *tex = (NMV2Texture *)texObj;
        if (tex->_res.token_id == 0) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"color attachment texture lacks backing BO");
            }
            return nil;
        }
        if (derivedWidth == 0) derivedWidth = (uint32_t)tex->_desc.width;
        if (derivedHeight == 0) derivedHeight = (uint32_t)tex->_desc.height;

        NmV2RenderAttachmentDesc &dst = rp.colors[rp.color_count];
        dst.token_id = tex->_res.token_id;
        dst.token_generation = tex->_res.token_generation;
        dst.token_kind = tex->_res.token_kind;
        dst.token_flags = tex->_res.token_flags;
        dst.load_action = nm_v2_map_load_action(att.loadAction);
        dst.store_action = nm_v2_map_store_action(att.storeAction);
        const MTLClearColor cc = att.clearColor;
        dst.clear_value[0] = nm_v2_f32_bits(cc.red);
        dst.clear_value[1] = nm_v2_f32_bits(cc.green);
        dst.clear_value[2] = nm_v2_f32_bits(cc.blue);
        dst.clear_value[3] = nm_v2_f32_bits(cc.alpha);
        rp.color_count += 1;
        [passTextures addObject:tex];
    }

    MTLRenderPassDepthAttachmentDescriptor *depthAtt = desc.depthAttachment;
    if (depthAtt && depthAtt.texture) {
        if (![depthAtt.texture isKindOfClass:[NMV2Texture class]]) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"depth attachment is not a NativeAdrenoMetalV2 texture");
            }
            return nil;
        }
        NMV2Texture *dtex = (NMV2Texture *)depthAtt.texture;
        if (dtex->_res.token_id == 0) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"depth attachment texture lacks backing BO");
            }
            return nil;
        }
        if (derivedWidth == 0) derivedWidth = (uint32_t)dtex->_desc.width;
        if (derivedHeight == 0) derivedHeight = (uint32_t)dtex->_desc.height;
        rp.has_depth_stencil = 1;
        rp.depth_stencil.token_id = dtex->_res.token_id;
        rp.depth_stencil.token_generation = dtex->_res.token_generation;
        rp.depth_stencil.token_kind = dtex->_res.token_kind;
        rp.depth_stencil.token_flags = dtex->_res.token_flags;
        rp.depth_stencil.load_action = nm_v2_map_load_action(depthAtt.loadAction);
        rp.depth_stencil.store_action = nm_v2_map_store_action(depthAtt.storeAction);
        rp.depth_stencil.clear_value[0] = nm_v2_f32_bits(depthAtt.clearDepth);
        [passTextures addObject:dtex];
    }

    if (desc.stencilAttachment) {
        rp.stencil_clear_value = (uint32_t)(desc.stencilAttachment.clearStencil & 0xFFu);
    }

    if ((rp.color_count == 0 && rp.has_depth_stencil == 0) || derivedWidth == 0 || derivedHeight == 0) {
        @synchronized(self) {
            _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                   @"render pass requires at least one color or depth attachment with non-zero size");
        }
        return nil;
    }
    rp.render_width = derivedWidth;
    rp.render_height = derivedHeight;

    const int32_t rc = nm_v2_batch_begin_render_pass(_batch, &rp);
    if (rc != NM_V2_OK) {
        @synchronized(self) {
            _error = nm_make_error(rc, @"nm_v2_batch_begin_render_pass failed");
        }
        return nil;
    }

    [_retainedObjects addObjectsFromArray:passTextures];
    _hasGpuCommands = YES;

    NMV2RenderCommandEncoder *enc = [[NMV2RenderCommandEncoder alloc] init];
    enc->_cmdBuf = self;
    enc->_renderWidth = derivedWidth;
    enc->_renderHeight = derivedHeight;
    enc->_viewport = MTLViewport{0.0, 0.0, (double)derivedWidth, (double)derivedHeight, 0.0, 1.0};
    enc->_scissor = MTLScissorRect{0, 0, derivedWidth, derivedHeight};
    enc->_cullMode = NM_CULL_NONE;
    enc->_frontFacingCw = 0;
    enc->_stencilRef = 0;
    enc->_pipelineStateDirty = NO;
    enc->_depthStencilDirty = NO;
    enc->_vertexBuffersDirty = NO;
    enc->_ended = NO;

    // Emit Metal spec default viewport & scissor matching attachment dimensions.
    nm_v2_batch_set_viewport_scissor(_batch, 0.0f, 0.0f, (float)derivedWidth, (float)derivedHeight,
                                     0.0f, 1.0f, 0u, 0u, derivedWidth, derivedHeight, 0u);
    return enc;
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
    if (range.length == 0 || range.location > b->_length ||
        range.length > b->_length - range.location) {
        return;
    }
    [_cmdBuf->_retainedObjects addObject:b];

    // Exact 4-byte aligned range: pure GPU CP_MEM_WRITE with ZERO over-rounding (#179.4).
    if (((range.location & 3u) == 0) && ((range.length & 3u) == 0)) {
        const uint32_t dw = (uint32_t)value * 0x01010101u;
        nm_v2_batch_blit_fill_buffer(_cmdBuf->_batch, b->_res.token_id, b->_res.token_generation,
                                     b->_res.token_kind, b->_res.token_flags,
                                     (uint64_t)range.location, (uint64_t)range.length, dw);
        _cmdBuf->_hasGpuCommands = YES;
        return;
    }

    // Unaligned byte location or length: NEVER round length UP (would corrupt up to 3 trailing bytes).
    // Drain prior GPU commands on this CB if any, then perform exact byte-granular fill (#179.4).
    NMV2DeviceState *st = nm_v2_state(_cmdBuf->_device);
    if (!b->_res.cpu_ptr || !st || !st->_dev) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"unaligned fillBuffer on non-CPU-mapped buffer");
        }
        return;
    }
    if (![_cmdBuf _flushPendingGpuCommandsForCpuSync]) return;
    nm_v2_resource_prepare_cpu_read(st->_dev, b->_res.token_id, b->_res.token_generation,
                                    b->_res.token_kind, b->_res.token_flags);
    memset((uint8_t *)b->_res.cpu_ptr + range.location, value, range.length);
    nm_v2_resource_mark_cpu_written(st->_dev, b->_res.token_id, b->_res.token_generation,
                                    b->_res.token_kind, b->_res.token_flags);
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    if (![sourceBuffer isKindOfClass:[NMV2Buffer class]] ||
        ![destinationBuffer isKindOfClass:[NMV2Buffer class]] ||
        !_cmdBuf || !_cmdBuf->_batch || size == 0) {
        return;
    }
    NMV2Buffer *s = (NMV2Buffer *)sourceBuffer;
    NMV2Buffer *d = (NMV2Buffer *)destinationBuffer;
    if (sourceOffset > s->_length || size > s->_length - sourceOffset ||
        destinationOffset > d->_length || size > d->_length - destinationOffset) {
        return;
    }
    [_cmdBuf->_retainedObjects addObject:s];
    [_cmdBuf->_retainedObjects addObject:d];
    nm_v2_batch_blit_copy_buffer(_cmdBuf->_batch, s->_res.token_id, s->_res.token_generation,
                                 s->_res.token_kind, s->_res.token_flags, (uint64_t)sourceOffset,
                                 d->_res.token_id, d->_res.token_generation, d->_res.token_kind,
                                 d->_res.token_flags, (uint64_t)destinationOffset, (uint64_t)size);
    _cmdBuf->_hasGpuCommands = YES;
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
        !_cmdBuf || !_cmdBuf->_batch || sourceSize.width == 0 || sourceSize.height == 0) {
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
    _cmdBuf->_hasGpuCommands = YES;
}
@end

@implementation NMV2ComputeCommandEncoder
- (id<MTLDevice>)device { return _cmdBuf ? _cmdBuf->_device : nil; }
- (void)endEncoding {}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (![state isKindOfClass:[NMV2ComputePipelineState class]] || !_cmdBuf || !_cmdBuf->_batch) {
        return;
    }
    NMV2ComputePipelineState *pso = (NMV2ComputePipelineState *)state;
    if (pso->_shaderRes.token_id == 0) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"compute pipeline state lacks compiled IR3 shader BO");
        }
        return;
    }
    _pipeline = pso;
    [_cmdBuf->_retainedObjects addObject:_pipeline];
    nm_v2_batch_bind_compute_pipeline(_cmdBuf->_batch,
                                      _pipeline->_shaderRes.token_id,
                                      _pipeline->_shaderRes.token_generation,
                                      _pipeline->_shaderRes.token_kind,
                                      _pipeline->_shaderRes.token_flags,
                                      0, _pipeline->_constlenVec4s, _pipeline->_fullRegs,
                                      _pipeline->_halfRegs, _pipeline->_branchstack);
    _cmdBuf->_hasGpuCommands = YES;
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= kNMV2MaxComputeBufferSlots) return;
    _boundInlineBytes[index] = nil;
    if (!buffer) {
        _boundBuffers[index] = nil;
        _boundOffsets[index] = 0;
        return;
    }
    if (![buffer isKindOfClass:[NMV2Buffer class]]) return;
    NMV2Buffer *b = (NMV2Buffer *)buffer;
    if (offset > b->_length) return;
    _boundBuffers[index] = b;
    _boundOffsets[index] = (uint64_t)offset;
    if (_cmdBuf) {
        [_cmdBuf->_retainedObjects addObject:b];
    }
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= kNMV2MaxComputeBufferSlots) return;
    NMV2Buffer *b = _boundBuffers[index];
    if (b && offset <= b->_length) {
        _boundOffsets[index] = (uint64_t)offset;
    }
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= kNMV2MaxComputeBufferSlots) return;
    _boundBuffers[index] = nil;
    _boundOffsets[index] = 0;
    if (!bytes || length == 0) {
        _boundInlineBytes[index] = nil;
        return;
    }
    _boundInlineBytes[index] = [NSData dataWithBytes:bytes length:length];
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_cmdBuf || !_cmdBuf->_batch) return;
    if (!_pipeline || _pipeline->_shaderRes.token_id == 0) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"dispatchThreadgroups without valid compiled compute PSO");
        }
        return;
    }
    uint64_t ids[kNMV2MaxComputeBufferSlots];
    uint32_t gens[kNMV2MaxComputeBufferSlots];
    uint16_t kinds[kNMV2MaxComputeBufferSlots];
    uint64_t offsets[kNMV2MaxComputeBufferSlots];
    uint32_t slots[kNMV2MaxComputeBufferSlots];
    uint32_t boundCount = 0;

    uint8_t pushConsts[256];
    uint32_t pushConstBytes = 0;

    for (uint32_t slot = 0; slot < kNMV2MaxComputeBufferSlots; ++slot) {
        NMV2Buffer *b = _boundBuffers[slot];
        if (b && b->_res.token_id != 0) {
            ids[boundCount] = b->_res.token_id;
            gens[boundCount] = b->_res.token_generation;
            kinds[boundCount] = b->_res.token_kind;
            offsets[boundCount] = _boundOffsets[slot];
            slots[boundCount] = slot;
            boundCount += 1;
        } else if (_boundInlineBytes[slot].length > 0 && pushConstBytes < sizeof(pushConsts)) {
            const NSUInteger avail = sizeof(pushConsts) - pushConstBytes;
            const NSUInteger copyLen =
                (_boundInlineBytes[slot].length < avail) ? _boundInlineBytes[slot].length : avail;
            memcpy(pushConsts + pushConstBytes, _boundInlineBytes[slot].bytes, copyLen);
            pushConstBytes += (uint32_t)copyLen;
        }
    }

    nm_v2_batch_dispatch_compute(_cmdBuf->_batch,
                                 (uint32_t)threadgroupsPerGrid.width,
                                 (uint32_t)threadgroupsPerGrid.height,
                                 (uint32_t)threadgroupsPerGrid.depth,
                                 (uint32_t)threadsPerThreadgroup.width,
                                 (uint32_t)threadsPerThreadgroup.height,
                                 (uint32_t)threadsPerThreadgroup.depth,
                                 ids, gens, kinds, offsets, slots, boundCount,
                                 pushConsts, pushConstBytes);
    _cmdBuf->_hasGpuCommands = YES;
}
@end

@implementation NMV2RenderCommandEncoder
- (id<MTLDevice>)device { return _cmdBuf ? _cmdBuf->_device : nil; }

- (void)_recordError:(int32_t)code message:(NSString *)msg {
    if (_cmdBuf) {
        @synchronized(_cmdBuf) {
            if (!_cmdBuf->_error) {
                _cmdBuf->_error = nm_make_error(code, msg);
            }
        }
    }
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    if (![pipelineState isKindOfClass:[NMV2RenderPipelineState class]]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"invalid render pipeline state"];
        return;
    }
    NMV2RenderPipelineState *pso = (NMV2RenderPipelineState *)pipelineState;
    if (pso->_vsRes.token_id == 0 || pso->_fsRes.token_id == 0) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"render pipeline lacks compiled VS/FS IR3 shader BOs"];
        return;
    }
    _pipeline = pso;
    [_cmdBuf->_retainedObjects addObject:pso];
    _pipelineStateDirty = YES;
    if (pso->_vertexAttrCount > 0) {
        _vertexBuffersDirty = YES;
    }
}

- (void)setViewport:(MTLViewport)viewport {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    _viewport = viewport;
    const int32_t rc = nm_v2_batch_set_viewport_scissor(
        _cmdBuf->_batch,
        (float)_viewport.originX, (float)_viewport.originY,
        (float)_viewport.width, (float)_viewport.height,
        (float)_viewport.znear, (float)_viewport.zfar,
        (uint32_t)_scissor.x, (uint32_t)_scissor.y,
        (uint32_t)_scissor.width, (uint32_t)_scissor.height,
        0u);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"setViewport failed"];
    }
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)setScissorRect:(MTLScissorRect)rect {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    _scissor = rect;
    const int32_t rc = nm_v2_batch_set_viewport_scissor(
        _cmdBuf->_batch,
        (float)_viewport.originX, (float)_viewport.originY,
        (float)_viewport.width, (float)_viewport.height,
        (float)_viewport.znear, (float)_viewport.zfar,
        (uint32_t)_scissor.x, (uint32_t)_scissor.y,
        (uint32_t)_scissor.width, (uint32_t)_scissor.height,
        0u);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"setScissorRect failed"];
    }
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)setCullMode:(MTLCullMode)cullMode {
    if (_ended) return;
    const uint32_t mapped = nm_v2_map_cull_mode(cullMode);
    if (_cullMode != mapped) {
        _cullMode = mapped;
        if (_pipeline) _pipelineStateDirty = YES;
    }
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    if (_ended) return;
    const uint32_t cw = (frontFacingWinding == MTLWindingClockwise) ? 1u : 0u;
    if (_frontFacingCw != cw) {
        _frontFacingCw = cw;
        if (_pipeline) _pipelineStateDirty = YES;
    }
}

- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {
    if (_ended) return;
    if (!depthStencilState) {
        _depthStencil = nil;
        _depthStencilDirty = YES;
        return;
    }
    if (![depthStencilState isKindOfClass:[NMV2DepthStencilState class]]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"invalid depth-stencil state"];
        return;
    }
    _depthStencil = (NMV2DepthStencilState *)depthStencilState;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:_depthStencil];
    _depthStencilDirty = YES;
}

- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    if (_ended) return;
    _stencilRef = (uint8_t)(referenceValue & 0xFFu);
    _depthStencilDirty = YES;
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    const int32_t rc = nm_v2_batch_set_blend_color(_cmdBuf->_batch, red, green, blue, alpha);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"setBlendColor failed"];
    }
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxComputeBufferSlots) return;
    if (!buffer) {
        _vertexBuffers[index] = nil;
        _vertexOffsets[index] = 0;
        _vertexBuffersDirty = YES;
        return;
    }
    if (![buffer isKindOfClass:[NMV2Buffer class]]) return;
    NMV2Buffer *b = (NMV2Buffer *)buffer;
    if (offset > b->_length) return;
    _vertexBuffers[index] = b;
    _vertexOffsets[index] = (uint64_t)offset;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:b];
    _vertexBuffersDirty = YES;
}

- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxComputeBufferSlots) return;
    NMV2Buffer *b = _vertexBuffers[index];
    if (b && offset <= b->_length) {
        _vertexOffsets[index] = (uint64_t)offset;
        _vertexBuffersDirty = YES;
    }
}

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    (void)index;
    if (_ended || !_cmdBuf || !_cmdBuf->_batch || !bytes || length == 0) return;
    if (length > 4096) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"setVertexBytes exceeds 4096-byte Metal limit"];
        return;
    }
    // Stage 0 = SB6_VS_SHADER in pm4-a740 emit_graphics_constants.
    const int32_t rc = nm_v2_batch_set_graphics_constants(
        _cmdBuf->_batch, 0u, 0u, (const uint8_t *)bytes, (uint32_t)length);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"setVertexBytes failed"];
    }
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    (void)index;
    if (_ended || !_cmdBuf || !_cmdBuf->_batch || !bytes || length == 0) return;
    if (length > 4096) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"setFragmentBytes exceeds 4096-byte Metal limit"];
        return;
    }
    // Stage 4 = SB6_FS_SHADER in pm4-a740 emit_graphics_constants.
    const int32_t rc = nm_v2_batch_set_graphics_constants(
        _cmdBuf->_batch, 4u, 0u, (const uint8_t *)bytes, (uint32_t)length);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"setFragmentBytes failed"];
    }
    _cmdBuf->_hasGpuCommands = YES;
}

- (BOOL)_flushDrawState {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return NO;
    if (!_pipeline || _pipeline->_vsRes.token_id == 0 || _pipeline->_fsRes.token_id == 0) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED
                   message:@"draw issued without valid compiled render pipeline state"];
        return NO;
    }

    if (_pipelineStateDirty) {
        NmV2RenderPipelineDesc d = _pipeline->_descTemplate;
        d.cull_mode = _cullMode;
        d.front_facing_cw = _frontFacingCw;
        const int32_t rc = nm_v2_batch_bind_render_pipeline(_cmdBuf->_batch, &d);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"nm_v2_batch_bind_render_pipeline failed"];
            return NO;
        }
        _pipelineStateDirty = NO;
    }

    if (_depthStencilDirty) {
        const uint32_t dt = _depthStencil ? _depthStencil->_depthTestEnable : 0u;
        const uint32_t dw = _depthStencil ? _depthStencil->_depthWriteEnable : 0u;
        const uint32_t df = _depthStencil ? _depthStencil->_depthCompareFunc : NM_COMPARE_ALWAYS;
        const uint32_t se = _depthStencil ? _depthStencil->_stencilEnable : 0u;
        const uint8_t srm = _depthStencil ? _depthStencil->_stencilReadMask : 0xFFu;
        const uint8_t swm = _depthStencil ? _depthStencil->_stencilWriteMask : 0xFFu;
        const int32_t rc = nm_v2_batch_set_depth_stencil(
            _cmdBuf->_batch, dt, dw, df, se, srm, swm, _stencilRef);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"nm_v2_batch_set_depth_stencil failed"];
            return NO;
        }
        _depthStencilDirty = NO;
    }

    if (_vertexBuffersDirty && _pipeline->_vertexAttrCount > 0 && _pipeline->_vertexBindingCount > 0) {
        NmV2VertexBindingDesc bindings[kNMV2MaxVertexBindings]{};
        for (uint32_t i = 0; i < _pipeline->_vertexBindingCount; ++i) {
            const uint32_t slot = _pipeline->_vertexBindingSlotMap[i];
            NMV2Buffer *buf = (slot < kNMV2MaxComputeBufferSlots) ? _vertexBuffers[slot] : nil;
            if (!buf || buf->_res.token_id == 0) {
                [self _recordError:NM_V2_ERR_INVALID_ARG
                           message:@"required vertex buffer slot is unbound before draw"];
                return NO;
            }
            bindings[i].token_id = buf->_res.token_id;
            bindings[i].token_generation = buf->_res.token_generation;
            bindings[i].token_kind = buf->_res.token_kind;
            bindings[i].token_flags = buf->_res.token_flags;
            bindings[i].offset = _vertexOffsets[slot];
            bindings[i].stride = _pipeline->_vertexBindingStrides[i];
            bindings[i].per_instance = _pipeline->_vertexBindingPerInstance[i];
        }
        const int32_t rc = nm_v2_batch_set_vertex_buffers(
            _cmdBuf->_batch, bindings, _pipeline->_vertexBindingCount,
            _pipeline->_vertexAttrs, _pipeline->_vertexAttrCount);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"nm_v2_batch_set_vertex_buffers failed"];
            return NO;
        }
        _vertexBuffersDirty = NO;
    }
    return YES;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    if (vertexCount == 0 || instanceCount == 0) return;
    if (![self _flushDrawState]) return;
    uint32_t pt = NM_PRIM_TRIANGLE_LIST;
    if (!nm_v2_map_prim_type(primitiveType, &pt)) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"unsupported MTLPrimitiveType"];
        return;
    }
    const int32_t rc = nm_v2_batch_draw_primitives(
        _cmdBuf->_batch, pt,
        (uint32_t)vertexStart, (uint32_t)vertexCount,
        (uint32_t)instanceCount, (uint32_t)baseInstance);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"nm_v2_batch_draw_primitives failed"];
    }
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount {
    [self drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:instanceCount
            baseInstance:0];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount {
    [self drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:1
            baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    if (indexCount == 0 || instanceCount == 0) return;
    if (![self _flushDrawState]) return;
    if (![indexBuffer isKindOfClass:[NMV2Buffer class]]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"indexBuffer is not a NativeAdrenoMetalV2 buffer"];
        return;
    }
    NMV2Buffer *ib = (NMV2Buffer *)indexBuffer;
    const uint32_t it = (indexType == MTLIndexTypeUInt32) ? NM_INDEX_TYPE_UINT32 : NM_INDEX_TYPE_UINT16;
    const uint64_t elemBytes = (it == NM_INDEX_TYPE_UINT32) ? 4ULL : 2ULL;
    const uint64_t reqBytes = (uint64_t)indexCount * elemBytes;
    if (ib->_res.token_id == 0 || indexBufferOffset > ib->_length ||
        reqBytes > (uint64_t)(ib->_length - indexBufferOffset)) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"indexBuffer range out of bounds"];
        return;
    }
    uint32_t pt = NM_PRIM_TRIANGLE_LIST;
    if (!nm_v2_map_prim_type(primitiveType, &pt)) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"unsupported MTLPrimitiveType"];
        return;
    }
    [_cmdBuf->_retainedObjects addObject:ib];
    const int32_t rc = nm_v2_batch_draw_indexed_primitives(
        _cmdBuf->_batch, pt,
        ib->_res.token_id, ib->_res.token_generation, ib->_res.token_kind, ib->_res.token_flags,
        (uint64_t)indexBufferOffset, it,
        (uint32_t)indexCount, (uint32_t)instanceCount,
        (int32_t)baseVertex, (uint32_t)baseInstance);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"nm_v2_batch_draw_indexed_primitives failed"];
    }
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount {
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferOffset:indexBufferOffset
                  instanceCount:instanceCount
                     baseVertex:0
                   baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset {
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferOffset:indexBufferOffset
                  instanceCount:1
                     baseVertex:0
                   baseInstance:0];
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_cmdBuf && _cmdBuf->_batch) {
        const int32_t rc = nm_v2_batch_end_render_pass(_cmdBuf->_batch);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"nm_v2_batch_end_render_pass failed"];
        }
    }
}

- (void)dealloc {
    if (!_ended) {
        [self endEncoding];
    }
}
@end

// ============================================================================
// Dynamic _MTLDevice Subclass Methods (WindowServer / CoreAnimation / MPS SPIs)
// ============================================================================
static uint64_t nm_v2_iogpu_zero_stub(id, SEL) { return 0; }

static BOOL nm_v2_resolve_iogpu_instance_method(id cls, SEL, SEL selector) {
    Class ref = objc_getClass("IOGPUMetalDevice");
    Method m = ref ? class_getInstanceMethod(ref, selector) : nullptr;
    if (!m) return NO;
    return class_addMethod((Class)cls, selector, (IMP)nm_v2_iogpu_zero_stub, method_getTypeEncoding(m));
}

@implementation NMV2DeviceMethods

- (io_service_t)acceleratorPort {
    NMV2DeviceState *st = nm_v2_state(self);
    return st ? st->_acceleratorPort : 0;
}
- (void)_setAcceleratorService:(id)service {
    NMV2DeviceState *st = nm_v2_state(self);
    if (st) st->_acceleratorService = service;
}
- (void)_setDeviceWrapper:(id)wrapper {
    NMV2DeviceState *st = nm_v2_state(self);
    if (st) st->_deviceWrapper = wrapper;
}
- (id)_deviceWrapper {
    NMV2DeviceState *st = nm_v2_state(self);
    id w = st ? st->_deviceWrapper : nil;
    return w ? w : self;
}

- (NSString *)name { return @"Qualcomm Adreno 740 (NativeMetal V2)"; }
- (uint64_t)registryID {
    NMV2DeviceState *st = nm_v2_state(self);
    return st ? st->_registryID : 0x43050a01ULL;
}
- (BOOL)isBuiltIn { return YES; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }
- (BOOL)hasUnifiedMemory { return YES; }
- (BOOL)supportPriorityBand { return NO; }
- (BOOL)supportsBackgroundAppRole { return NO; }
- (BOOL)isSlotted { return NO; }
- (BOOL)supportsResourceDetachBacking { return NO; }
- (BOOL)supportsVertexAmplification { return NO; }
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count { return count == 1; }
- (uint64_t)maxTransferRate { return 0; }
- (uint64_t)location { return 0; }
- (uint64_t)locationNumber { return 0; }
- (uint64_t)peerGroupID { return 0; }
- (uint32_t)peerIndex { return 0; }
- (uint32_t)peerCount { return 1; }
- (uint64_t)dedicatedMemorySize { return 0; }
- (uint32_t)hwResourcePoolCount { return 0; }
- (uint64_t)cmdBufArgsSize { return 48; }
- (uint64_t)featureProfile { return 0; }
- (void)kickCleanupQueue {}
- (void)updateGPUSelectionProperties {}
- (void)updateResourcePoolPurgeability {}
- (void)periodicUpdateResourcePoolPurgeability {}
- (void)cancelPeriodicUpdateResourcePoolPurgeability {}

- (NSUInteger)gpuCoreCount {
    NMV2DeviceState *st = nm_v2_state(self);
    return (st && st->_devInfo.gpu_core_count) ? st->_devInfo.gpu_core_count : 8;
}
- (uint64_t)recommendedMaxWorkingSetSize {
    return (NSProcessInfo.processInfo.physicalMemory / 3) * 2;
}
- (uint64_t)sharedMemorySize {
    return (NSProcessInfo.processInfo.physicalMemory / 3) * 2;
}
- (NSUInteger)currentAllocatedSize {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev) return 0;
    NmV2MemoryStats ms{};
    if (nm_v2_device_memory_stats(st->_dev, &ms) != NM_V2_OK) return 0;
    return (NSUInteger)ms.allocated_bytes;
}
- (NSUInteger)maxBufferLength {
    NMV2DeviceState *st = nm_v2_state(self);
    return (st && st->_devInfo.max_bo_bytes)
        ? (NSUInteger)st->_devInfo.max_bo_bytes
        : (512u * 1024u * 1024u);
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

- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format {
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)format);
    return (NSUInteger)nm_v2_required_linear_bytes_per_row(fmt, 1);
}
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format {
    return [self minimumLinearTextureAlignmentForPixelFormat:format];
}
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)desc {
    if (!desc) return 256;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    return (NSUInteger)nm_v2_required_linear_bytes_per_row(fmt, (uint32_t)desc.width);
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || length == 0) return nil;
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_BUFFER, (uint64_t)length, 4096, NM_FMT_NONE,
                             (uint32_t)length, 1, (uint32_t)length, 0, &info) != NM_V2_OK) {
        return nil;
    }
    NMV2Buffer *buf = [[NMV2Buffer alloc] init];
    buf->_device = (id<MTLDevice>)self;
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
    NMV2DeviceState *st = nm_v2_state(self);
    if (pointer && buf->_res.cpu_ptr && st && st->_dev) {
        memcpy(buf->_res.cpu_ptr, pointer, length);
        nm_v2_resource_mark_cpu_written(st->_dev, buf->_res.token_id, buf->_res.token_generation,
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
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !desc || desc.width == 0 || desc.height == 0) return nil;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    const NSUInteger bpr = bytesPerRow ? bytesPerRow : [self requiredLinearTextureBytesPerRowForDescriptor:desc];
    const uint64_t totalBytes = (bytesPerImage >= bpr * desc.height)
        ? (uint64_t)bytesPerImage
        : (uint64_t)bpr * (uint64_t)desc.height;
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_TEXTURE_2D, totalBytes, 4096, fmt,
                             (uint32_t)desc.width, (uint32_t)desc.height, (uint32_t)bpr,
                             0, &info) != NM_V2_OK) {
        return nil;
    }
    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = (id<MTLDevice>)self;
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
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !desc || !iosurface || desc.width == 0 || desc.height == 0) return nil;

    const size_t planeCount = IOSurfaceGetPlaneCount(iosurface);
    if (planeCount == 0 && plane != 0) return nil;
    if (planeCount > 0 && plane >= planeCount) return nil;

    // Bracket IOSurface address queries with IOSurfaceLock/Unlock and preserve exact sub-page
    // plane offsets by pinning the page-aligned surface root and creating a sub-view (#179.4).
    if (IOSurfaceLock(iosurface, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
        return nil;
    }
    void *surfBase = IOSurfaceGetBaseAddress(iosurface);
    void *planeBase = (planeCount > 0) ? IOSurfaceGetBaseAddressOfPlane(iosurface, plane) : surfBase;
    const size_t bpr = (planeCount > 0)
        ? IOSurfaceGetBytesPerRowOfPlane(iosurface, plane)
        : IOSurfaceGetBytesPerRow(iosurface);
    const size_t planeHeight = (planeCount > 0)
        ? IOSurfaceGetHeightOfPlane(iosurface, plane)
        : IOSurfaceGetHeight(iosurface);
    const size_t allocSize = IOSurfaceGetAllocSize(iosurface);
    IOSurfaceUnlock(iosurface, kIOSurfaceLockReadOnly, nullptr);

    if (!surfBase || !planeBase || allocSize == 0 || bpr == 0 || planeHeight == 0) return nil;
    const uintptr_t surfAddr = (uintptr_t)surfBase;
    const uintptr_t planeAddr = (uintptr_t)planeBase;
    if (planeAddr < surfAddr) return nil;
    const uint64_t planeRelToSurf = (uint64_t)(planeAddr - surfAddr);
    if (planeRelToSurf >= (uint64_t)allocSize) return nil;

    const uint64_t pageAlignedBase = ((uint64_t)surfAddr) & ~4095ULL;
    const uint64_t headSlack = (uint64_t)surfAddr - pageAlignedBase;
    const uint64_t totalPinBytes = (headSlack + (uint64_t)allocSize + 4095ULL) & ~4095ULL;
    const uint64_t planeOffsetFromPage = (uint64_t)planeAddr - pageAlignedBase;
    const uint64_t remainingAlloc = (uint64_t)allocSize - planeRelToSurf;
    const uint64_t rawPlaneBytes = (uint64_t)bpr * (uint64_t)planeHeight;
    const uint64_t planeBytes = (rawPlaneBytes <= remainingAlloc) ? rawPlaneBytes : remainingAlloc;
    if (planeBytes == 0) return nil;

    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    NmV2ResourceInfo rootInfo{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_EXTERNAL_IOSURFACE, totalPinBytes, 4096, fmt,
                             (uint32_t)desc.width, (uint32_t)desc.height, (uint32_t)bpr,
                             pageAlignedBase, &rootInfo) != NM_V2_OK) {
        return nil;
    }

    NmV2ResourceInfo activeInfo = rootInfo;
    if (planeOffsetFromPage > 0 || planeBytes < totalPinBytes) {
        if (nm_v2_resource_create_view(st->_dev, rootInfo.token_id, rootInfo.token_generation,
                                       rootInfo.token_kind, rootInfo.token_flags,
                                       NM_RES_EXTERNAL_IOSURFACE, planeOffsetFromPage, planeBytes,
                                       fmt, (uint32_t)desc.width, (uint32_t)desc.height,
                                       (uint32_t)bpr, &activeInfo) != NM_V2_OK) {
            nm_v2_resource_destroy(st->_dev, rootInfo.token_id, rootInfo.token_generation,
                                   rootInfo.token_kind, rootInfo.token_flags);
            return nil;
        }
    }

    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = (id<MTLDevice>)self;
    tex->_res = activeInfo;
    tex->_rootRes = rootInfo;
    tex->_desc = [desc copy];
    CFRetain(iosurface);
    tex->_iosurface = iosurface;
    tex->_iosurfacePlane = plane;
    tex->_bytesPerRow = bpr;
    tex->_bytesPerImage = (NSUInteger)planeBytes;
    tex->_bufferOffset = (NSUInteger)planeOffsetFromPage;
    return tex;
}

- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !descriptor || descriptor.size == 0) return nil;
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_HEAP, (uint64_t)descriptor.size, 4096, NM_FMT_NONE,
                             (uint32_t)descriptor.size, 1, (uint32_t)descriptor.size,
                             0, &info) != NM_V2_OK) {
        return nil;
    }
    NMV2Heap *heap = [[NMV2Heap alloc] init];
    heap->_device = (id<MTLDevice>)self;
    heap->_res = info;
    heap->_desc = [descriptor copy];
    return heap;
}

- (id<MTLCommandQueue>)newCommandQueue {
    NMV2CommandQueue *q = [[NMV2CommandQueue alloc] init];
    q->_device = (id<MTLDevice>)self;
    q->_gpuPriority = 1;
    q->_bgPriority = 2;
    return q;
}

- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCount {
    (void)maxCount;
    return [self newCommandQueue];
}

- (id<MTLLibrary>)newDefaultLibrary {
    // Contract 7 strict honesty: return nil rather than a fake library that fabricates functions.
    return nil;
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
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev) {
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"device unavailable");
        return nil;
    }
    if (![computeFunction isKindOfClass:[NMV2Function class]]) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"invalid compute function");
        return nil;
    }
    NMV2Function *fn = (NMV2Function *)computeFunction;
    // Contract 7 strict honesty: NEVER succeed with token_id == 0 / missing IR3 bytecode (#179.4).
    if (!fn->_ir3Bytecode || fn->_ir3Bytecode.length == 0) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                   @"compute function has no compiled A740 IR3 bytecode");
        }
        return nil;
    }
    const uint64_t codeBytes = (uint64_t)fn->_ir3Bytecode.length;
    NmV2ResourceInfo shaderInfo{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_SHADER_BINARY, codeBytes, 4096, NM_FMT_NONE,
                             (uint32_t)codeBytes, 1, (uint32_t)codeBytes, 0,
                             &shaderInfo) != NM_V2_OK ||
        shaderInfo.token_id == 0 || !shaderInfo.cpu_ptr) {
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate shader binary BO");
        return nil;
    }
    memcpy(shaderInfo.cpu_ptr, fn->_ir3Bytecode.bytes, (size_t)codeBytes);
    nm_v2_resource_mark_cpu_written(st->_dev, shaderInfo.token_id, shaderInfo.token_generation,
                                    shaderInfo.token_kind, shaderInfo.token_flags);

    NMV2ComputePipelineState *pso = [[NMV2ComputePipelineState alloc] init];
    pso->_device = (id<MTLDevice>)self;
    pso->_function = fn;
    pso->_shaderRes = shaderInfo;
    pso->_constlenVec4s = fn->_constlenVec4s;
    pso->_fullRegs = fn->_fullRegs;
    pso->_halfRegs = fn->_halfRegs;
    pso->_branchstack = fn->_branchstack;
    return pso;
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                             error:(NSError **)error {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev) {
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"device unavailable");
        return nil;
    }
    if (!descriptor) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"render pipeline descriptor is nil");
        return nil;
    }
    if (![descriptor.vertexFunction isKindOfClass:[NMV2Function class]] ||
        ![descriptor.fragmentFunction isKindOfClass:[NMV2Function class]]) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                   @"render pipeline requires valid NativeAdrenoMetalV2 vertex and fragment functions");
        }
        return nil;
    }

    NMV2Function *vsFn = (NMV2Function *)descriptor.vertexFunction;
    NMV2Function *fsFn = (NMV2Function *)descriptor.fragmentFunction;
    // Contract 7 strict honesty: NEVER succeed without compiled A740 IR3 bytecode for BOTH stages.
    if (!vsFn->_ir3Bytecode || vsFn->_ir3Bytecode.length == 0 ||
        !fsFn->_ir3Bytecode || fsFn->_ir3Bytecode.length == 0) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                   @"render pipeline vertex or fragment function lacks compiled A740 IR3 bytecode");
        }
        return nil;
    }

    // Parse optional MTLVertexDescriptor before allocating shader BOs so errors fail cleanly.
    uint32_t bindingSlotMap[kNMV2MaxVertexBindings]{};
    uint32_t bindingStrides[kNMV2MaxVertexBindings]{};
    uint32_t bindingPerInstance[kNMV2MaxVertexBindings]{};
    uint32_t bindingCount = 0;
    NmV2VertexAttrDesc parsedAttrs[kNMV2MaxVertexAttrs]{};
    uint32_t attrCount = 0;

    MTLVertexDescriptor *vdesc = descriptor.vertexDescriptor;
    if (vdesc) {
        int32_t slotToBinding[kNMV2MaxComputeBufferSlots];
        for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) slotToBinding[i] = -1;

        for (NSUInteger a = 0; a < 31; ++a) {
            MTLVertexAttributeDescriptor *ad = vdesc.attributes[a];
            if (!ad || ad.format == MTLVertexFormatInvalid) continue;
            if (attrCount >= kNMV2MaxVertexAttrs) {
                if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Layer 1 supports at most 8 vertex attributes");
                return nil;
            }
            const uint32_t vfmt = nm_v2_map_vertex_format(ad.format);
            if (vfmt == NM_VTX_FMT_NONE) {
                if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"unsupported MTLVertexFormat in Layer 1");
                return nil;
            }
            const NSUInteger bufIdx = ad.bufferIndex;
            if (bufIdx >= kNMV2MaxComputeBufferSlots) {
                if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"vertex attribute bufferIndex out of range");
                return nil;
            }
            int32_t packedBinding = slotToBinding[bufIdx];
            if (packedBinding < 0) {
                if (bindingCount >= kNMV2MaxVertexBindings) {
                    if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Layer 1 supports at most 8 vertex buffer bindings");
                    return nil;
                }
                MTLVertexBufferLayoutDescriptor *ld = vdesc.layouts[bufIdx];
                packedBinding = (int32_t)bindingCount;
                slotToBinding[bufIdx] = packedBinding;
                bindingSlotMap[bindingCount] = (uint32_t)bufIdx;
                bindingStrides[bindingCount] = ld ? (uint32_t)ld.stride : 0u;
                bindingPerInstance[bindingCount] =
                    (ld && ld.stepFunction == MTLVertexStepFunctionPerInstance) ? 1u : 0u;
                bindingCount += 1;
            }
            parsedAttrs[attrCount].buffer_index = (uint32_t)packedBinding;
            parsedAttrs[attrCount].offset = (uint32_t)ad.offset;
            parsedAttrs[attrCount].vertex_format = vfmt;
            parsedAttrs[attrCount].dst_regid = (uint32_t)(a * 4u);
            attrCount += 1;
        }
    }

    const uint64_t vsBytes = (uint64_t)vsFn->_ir3Bytecode.length;
    NmV2ResourceInfo vsInfo{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_SHADER_BINARY, vsBytes, 4096, NM_FMT_NONE,
                             (uint32_t)vsBytes, 1, (uint32_t)vsBytes, 0,
                             &vsInfo) != NM_V2_OK ||
        vsInfo.token_id == 0 || !vsInfo.cpu_ptr) {
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate vertex shader BO");
        return nil;
    }
    memcpy(vsInfo.cpu_ptr, vsFn->_ir3Bytecode.bytes, (size_t)vsBytes);
    nm_v2_resource_mark_cpu_written(st->_dev, vsInfo.token_id, vsInfo.token_generation,
                                    vsInfo.token_kind, vsInfo.token_flags);

    const uint64_t fsBytes = (uint64_t)fsFn->_ir3Bytecode.length;
    NmV2ResourceInfo fsInfo{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_SHADER_BINARY, fsBytes, 4096, NM_FMT_NONE,
                             (uint32_t)fsBytes, 1, (uint32_t)fsBytes, 0,
                             &fsInfo) != NM_V2_OK ||
        fsInfo.token_id == 0 || !fsInfo.cpu_ptr) {
        nm_v2_resource_destroy(st->_dev, vsInfo.token_id, vsInfo.token_generation,
                               vsInfo.token_kind, vsInfo.token_flags);
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate fragment shader BO");
        return nil;
    }
    memcpy(fsInfo.cpu_ptr, fsFn->_ir3Bytecode.bytes, (size_t)fsBytes);
    nm_v2_resource_mark_cpu_written(st->_dev, fsInfo.token_id, fsInfo.token_generation,
                                    fsInfo.token_kind, fsInfo.token_flags);

    NmV2RenderPipelineDesc tpl{};
    tpl.vs_token_id = vsInfo.token_id;
    tpl.vs_token_generation = vsInfo.token_generation;
    tpl.vs_token_kind = vsInfo.token_kind;
    tpl.vs_token_flags = vsInfo.token_flags;
    tpl.vs_constlen_vec4s = vsFn->_constlenVec4s;
    tpl.vs_instrlen = vsFn->_instrlenBlocks ? vsFn->_instrlenBlocks : (uint32_t)((vsBytes + 127u) / 128u);
    tpl.vs_full_regs = vsFn->_fullRegs;
    tpl.vs_half_regs = vsFn->_halfRegs;
    tpl.vs_branchstack = vsFn->_branchstack;
    tpl.vs_flags = vsFn->_shaderFlags;

    tpl.fs_token_id = fsInfo.token_id;
    tpl.fs_token_generation = fsInfo.token_generation;
    tpl.fs_token_kind = fsInfo.token_kind;
    tpl.fs_token_flags = fsInfo.token_flags;
    tpl.fs_constlen_vec4s = fsFn->_constlenVec4s;
    tpl.fs_instrlen = fsFn->_instrlenBlocks ? fsFn->_instrlenBlocks : (uint32_t)((fsBytes + 127u) / 128u);
    tpl.fs_full_regs = fsFn->_fullRegs;
    tpl.fs_half_regs = fsFn->_halfRegs;
    tpl.fs_branchstack = fsFn->_branchstack;
    tpl.fs_flags = fsFn->_shaderFlags;

    tpl.vpc_stride = vsFn->_vpcStride ? vsFn->_vpcStride : 4u;
    tpl.pos_loc = vsFn->_posLoc;
    tpl.psize_loc = vsFn->_psizeLoc ? vsFn->_psizeLoc : 255u;
    tpl.num_nonpos_var = vsFn->_numNonposVar;
    tpl.vs_out_count = vsFn->_vsOutCount ? vsFn->_vsOutCount : 1u;
    tpl.vfd_vertex_regid = vsFn->_vfdVertexRegid ? vsFn->_vfdVertexRegid : 0xFCu;
    tpl.vfd_instance_regid = vsFn->_vfdInstanceRegid ? vsFn->_vfdInstanceRegid : 0xFCu;
    tpl.ps_ij_persp_pixel_regid = fsFn->_psIjPerspPixelRegid ? fsFn->_psIjPerspPixelRegid : 0xFCu;
    for (int i = 0; i < 4; ++i) {
        tpl.vs_out_reg[i] = vsFn->_vsOutReg[i];
        tpl.vs_vpc_dst[i] = vsFn->_vsVpcDst[i];
    }
    tpl.ps_output_regid = fsFn->_psOutputRegid;
    tpl.ps_sysval_regs = fsFn->_psSysvalRegs;
    tpl.cull_mode = NM_CULL_NONE;
    tpl.front_facing_cw = 0;
    tpl.sample_count = descriptor.rasterSampleCount ? (uint32_t)descriptor.rasterSampleCount : 1u;
    tpl.color_write_mask = 0xFu;
    tpl.mrt0_format = NM_FMT_BGRA8_UNORM;

    MTLRenderPipelineColorAttachmentDescriptor *ca0 = descriptor.colorAttachments[0];
    if (ca0) {
        if (ca0.pixelFormat != MTLPixelFormatInvalid) {
            const uint16_t mapped = nm_v2_map_mtl_pixel_format((uint64_t)ca0.pixelFormat);
            if (mapped != NM_FMT_NONE) tpl.mrt0_format = mapped;
        }
        tpl.color_write_mask = nm_v2_map_color_write_mask(ca0.writeMask);
        tpl.blend_enable = ca0.isBlendingEnabled ? 1u : 0u;
        tpl.src_rgb_factor = nm_v2_map_blend_factor(ca0.sourceRGBBlendFactor);
        tpl.dst_rgb_factor = nm_v2_map_blend_factor(ca0.destinationRGBBlendFactor);
        tpl.rgb_blend_op = nm_v2_map_blend_op(ca0.rgbBlendOperation);
        tpl.src_alpha_factor = nm_v2_map_blend_factor(ca0.sourceAlphaBlendFactor);
        tpl.dst_alpha_factor = nm_v2_map_blend_factor(ca0.destinationAlphaBlendFactor);
        tpl.alpha_blend_op = nm_v2_map_blend_op(ca0.alphaBlendOperation);
    }

    NMV2RenderPipelineState *pso = [[NMV2RenderPipelineState alloc] init];
    pso->_device = (id<MTLDevice>)self;
    pso->_vertexFunction = vsFn;
    pso->_fragmentFunction = fsFn;
    pso->_vsRes = vsInfo;
    pso->_fsRes = fsInfo;
    pso->_descTemplate = tpl;
    pso->_vertexBindingCount = bindingCount;
    for (uint32_t i = 0; i < bindingCount; ++i) {
        pso->_vertexBindingSlotMap[i] = bindingSlotMap[i];
        pso->_vertexBindingStrides[i] = bindingStrides[i];
        pso->_vertexBindingPerInstance[i] = bindingPerInstance[i];
    }
    pso->_vertexAttrCount = attrCount;
    for (uint32_t i = 0; i < attrCount; ++i) {
        pso->_vertexAttrs[i] = parsedAttrs[i];
    }
    pso->_label = [descriptor.label copy];
    return pso;
}

- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor {
    (void)descriptor;
    NMV2SamplerState *s = [[NMV2SamplerState alloc] init];
    s->_device = (id<MTLDevice>)self;
    return s;
}

- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor {
    NMV2DepthStencilState *ds = [[NMV2DepthStencilState alloc] init];
    ds->_device = (id<MTLDevice>)self;
    if (descriptor) {
        ds->_depthCompareFunc = nm_v2_map_compare_func(descriptor.depthCompareFunction);
        ds->_depthWriteEnable = descriptor.isDepthWriteEnabled ? 1u : 0u;
        ds->_depthTestEnable =
            (descriptor.depthCompareFunction != MTLCompareFunctionAlways || descriptor.isDepthWriteEnabled)
                ? 1u
                : 0u;
        ds->_stencilEnable = (descriptor.frontFaceStencil != nil || descriptor.backFaceStencil != nil) ? 1u : 0u;
        ds->_stencilReadMask = (uint8_t)(descriptor.frontFaceStencil ? (descriptor.frontFaceStencil.readMask & 0xFFu) : 0xFFu);
        ds->_stencilWriteMask = (uint8_t)(descriptor.frontFaceStencil ? (descriptor.frontFaceStencil.writeMask & 0xFFu) : 0xFFu);
        ds->_label = [descriptor.label copy];
    } else {
        ds->_depthCompareFunc = NM_COMPARE_ALWAYS;
        ds->_stencilReadMask = 0xFFu;
        ds->_stencilWriteMask = 0xFFu;
    }
    return ds;
}

- (id<MTLEvent>)newEvent {
    NMV2Event *ev = [[NMV2Event alloc] init];
    ev->_device = (id<MTLDevice>)self;
    return ev;
}

- (id<MTLSharedEvent>)newSharedEvent {
    NMV2SharedEvent *ev = [[NMV2SharedEvent alloc] init];
    ev->_device = (id<MTLDevice>)self;
    return ev;
}

- (id<MTLFence>)newFence {
    NMV2Fence *f = [[NMV2Fence alloc] init];
    f->_device = (id<MTLDevice>)self;
    return f;
}

- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                                 error:(NSError **)error {
    (void)descriptor; (void)error;
    NMV2BinaryArchive *ba = [[NMV2BinaryArchive alloc] init];
    ba->_device = (id<MTLDevice>)self;
    return ba;
}

@end

static Class nm_v2_metal_device_class(void) {
    static Class deviceCls = Nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        Class base = objc_getClass("_MTLDevice");
        if (!base) base = [NSObject class];
        Class cls = objc_allocateClassPair(base, "NMV2MetalDevice", 0);
        if (!cls) {
            cls = objc_getClass("NMV2MetalDevice");
            deviceCls = cls;
            return;
        }
        unsigned count = 0;
        Method *methods = class_copyMethodList([NMV2DeviceMethods class], &count);
        for (unsigned i = 0; i < count; ++i) {
            class_addMethod(cls, method_getName(methods[i]), method_getImplementation(methods[i]),
                            method_getTypeEncoding(methods[i]));
        }
        free(methods);
        class_addProtocol(cls, @protocol(MTLDevice));
        if (Protocol *spi = objc_getProtocol("MTLDeviceSPI")) {
            class_addProtocol(cls, spi);
        }
        class_addMethod(object_getClass(cls), @selector(resolveInstanceMethod:),
                        (IMP)nm_v2_resolve_iogpu_instance_method, "B24@0:8:16");
        objc_registerClassPair(cls);
        deviceCls = cls;
    });
    return deviceCls;
}

@implementation NativeAdrenoMetalDevice

- (instancetype)initWithAcceleratorPort:(io_service_t)port {
    // Keep this IOGPUMetalDevice discovery shell alive forever because -[IOGPUMetalDevice dealloc]
    // crashes tearing down uninitialized _deviceRef state when IOGPUMetalDevice's own private
    // initializer was not run. The registered Metal device returned to callers is our separate
    // dynamically-subclassed _MTLDevice instance (`NMV2MetalDevice`, #179.4).
    static NSMutableArray *keptShells = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ keptShells = [[NSMutableArray alloc] init]; });
    @synchronized(keptShells) {
        [keptShells addObject:self];
    }

    if (!port || !nm_check_publish_marker()) {
        return nil;
    }
    NMV2DeviceState *state = [[NMV2DeviceState alloc] initWithAcceleratorPort:port];
    if (!state) {
        return nil;
    }
    Class cls = nm_v2_metal_device_class();
    if (!cls) {
        return nil;
    }
    id deviceObj = [[cls alloc] init];
    if (!deviceObj) {
        return nil;
    }
    objc_setAssociatedObject(deviceObj, &kNMV2DeviceStateKey, state,
                             OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return (NativeAdrenoMetalDevice *)deviceObj;
}

@end

#pragma clang diagnostic pop
