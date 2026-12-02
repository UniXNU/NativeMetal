// SPDX-License-Identifier: MIT
// Host ObjC++ runtime tests for NativeAdrenoMetalV2.
//
// Built and run by `tools/run_objc_tests.py`: NativeAdrenoMetalV2.mm is compiled with
// `-DNM_V2_HOST_TEST=1 -DNM_V2_NO_AIR_COMPILER=1` and linked against `native-metal-v2-ffi` built with
// `--features host-mock` (Rust `MockXnuTransport`, NOP-IB submits) plus the pm4-a740 sources, so the
// whole ObjC++ runtime -- device, resources, encoders, command buffers, events -- runs on a host Mac
// without the Adreno kernel extension. Nothing executes on a GPU: tests check API behaviour, object
// state and command-buffer status, not rendered pixels.
// `tools/run_objc_tests.py --mesa-src ... --mesa-build ...` links cpp/air-to-nir instead of defining
// NM_V2_NO_AIR_COMPILER; tests under `#if !defined(NM_V2_NO_AIR_COMPILER)` run only then.
//
// Add a test: write `static void test_<name>(id<MTLDevice> dev)`, abort (assert / std::abort) on failure,
// print one `PASS:` line on success, and add it to main() with NMV2_RUN_TEST.
// `NMV2_OBJC_TEST_FILTER=<substring>` runs only the tests whose function name contains <substring>.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <OSLog/OSLog.h>
#include <os/log.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include "NativeMetalV2FFI.h"
#include "pm4_a740/descriptors_a740.h"
#include "../../../cpp/air-to-nir/include/air_to_nir/air_to_nir_cabi.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef NDEBUG
#error "nmv2_objc_runtime_test relies on assert(); build without -DNDEBUG"
#endif

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" NSArray<NSString *> *nm_v2_host_test_collect_linked_function_names(MTLLinkedFunctions *lf,
                                                                             uint32_t *outMissing,
                                                                             uint64_t *outHashXor);
extern "C" NSArray<NSString *> *nm_v2_host_test_collect_linked_function_names_ex(MTLLinkedFunctions *lf,
                                                                                NSArray *preloadedLibraries,
                                                                                uint32_t *outMissing,
                                                                                uint64_t *outHashXor);
extern "C" NSArray<NSString *> *nm_v2_host_test_compute_linked_function_names(id<MTLFunction> fn,
                                                                             MTLComputePipelineDescriptor *desc,
                                                                             uint32_t *outMissing);
extern "C" void nm_v2_host_test_adopt_compile_options(id<MTLLibrary> lib, MTLCompileOptions *options);
extern "C" BOOL nm_v2_host_test_library_spec_cache_roundtrip(id<MTLLibrary> lib, NSString *fnName,
                                                            const uint8_t fcHash[32], uint64_t *outHits,
                                                            uint64_t *outMisses);
extern "C" id<MTLFunction> nm_v2_host_test_clone_compiled_function(id<MTLFunction> fn);
extern "C" BOOL nm_v2_host_test_install_inspected_reflection(id<MTLFunction> fn,
                                                             const NmAirInspectedReflection *refl);

static bool nmv2_test_selected(const char *name) {
    const char *filter = getenv("NMV2_OBJC_TEST_FILTER");
    return filter == nullptr || filter[0] == '\0' || strstr(name, filter) != nullptr;
}
#define NMV2_RUN_TEST(fn, ...)                        \
    do {                                              \
        if (nmv2_test_selected(#fn)) fn(__VA_ARGS__); \
    } while (0)

// Build an NMV2Function carrying a one-instruction IR3 program (OPC_END), bypassing the AIR compiler
// (host builds use NM_V2_NO_AIR_COMPILER), so pipeline-state creation can be exercised.
static id<MTLFunction> make_synthetic_ir3_function(id<MTLDevice> dev, NSString *name, MTLFunctionType fnType) {
    Class fnCls = objc_getClass("NMV2Function");
    assert(fnCls != Nil);
    id fn = [[fnCls alloc] init];
    assert(fn != nil);
    auto setIvarId = [&](const char *ivarName, id val) {
        Ivar iv = class_getInstanceVariable(fnCls, ivarName);
        assert(iv != nullptr);
        object_setIvar(fn, iv, val);
    };
    auto setIvarU32 = [&](const char *ivarName, uint32_t val) {
        Ivar iv = class_getInstanceVariable(fnCls, ivarName);
        assert(iv != nullptr);
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(iv), &val, sizeof(val));
    };
    auto setIvarU64 = [&](const char *ivarName, uint64_t val) {
        Ivar iv = class_getInstanceVariable(fnCls, ivarName);
        assert(iv != nullptr);
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(iv), &val, sizeof(val));
    };

    setIvarId("_device", dev);
    setIvarId("_name", [name copy]);
    setIvarU64("_functionType", (uint64_t)fnType);
    uint32_t stub[32] = {};
    stub[1] = 0x03000000u; // A740 IR3 OPC_END
    setIvarId("_ir3Bytecode", [NSData dataWithBytes:stub length:sizeof(stub)]);
    setIvarU32("_instrlenBlocks", 1u);
    setIvarU32("_constlenVec4s", 4u);
    Ivar hashIv = class_getInstanceVariable(fnCls, "_bitCodeHash");
    assert(hashIv != nullptr);
    uint8_t *hashBytes = (uint8_t *)(__bridge void *)fn + ivar_getOffset(hashIv);
    const char *utf8 = name.UTF8String ?: "fn";
    for (size_t i = 0; i < 32; ++i) {
        hashBytes[i] = (uint8_t)(utf8[i % strlen(utf8)] ^ (i * 13u + (uint32_t)fnType));
    }
    return (id<MTLFunction>)fn;
}

// Count (and print) every selector of `proto` that `cls` / `instanceOrNil` does not answer. Clients such as
// SecurityAgent (AvatarKit / VFX) call protocol methods without respondsToSelector: checks, so an unanswered
// required selector is an NSInvalidArgumentException in that process.
static unsigned count_missing_protocol_selectors(Class cls, id instanceOrNil, Protocol *proto, BOOL checkOptional,
                                                 const char *label) {
    assert(cls != Nil);
    assert(proto != nullptr);
    unsigned missing = 0;
    for (int req = 1; req >= (checkOptional ? 0 : 1); --req) {
        unsigned count = 0;
        struct objc_method_description *descs =
            protocol_copyMethodDescriptionList(proto, req ? YES : NO, YES, &count);
        for (unsigned i = 0; i < count; ++i) {
            SEL sel = descs[i].name;
            const char *sname = sel_getName(sel);
            if (strcmp(sname, "targetDeviceInfo") == 0) continue;
            const BOOL ok = instanceOrNil ? [instanceOrNil respondsToSelector:sel]
                                          : [cls instancesRespondToSelector:sel];
            if (!ok) {
                fprintf(stderr, "MISSING: -[%s %s] (%s %s types=%s)\n", class_getName(cls), sname, label,
                        req ? "required" : "optional", descs[i].types ? descs[i].types : "?");
                ++missing;
            }
        }
        free(descs);
    }
    return missing;
}

static void test_protocol_selector_coverage(id<MTLDevice> dev) {
    unsigned missing = 0;
    Class devCls = object_getClass(dev);
    missing += count_missing_protocol_selectors(devCls, dev, @protocol(MTLDevice), YES, "MTLDevice");
    if (Protocol *devSpi = objc_getProtocol("MTLDeviceSPI")) {
        missing += count_missing_protocol_selectors(devCls, dev, devSpi, NO, "MTLDeviceSPI");
    }

    struct ClassProtoPair {
        const char *clsName;
        Protocol *proto;
        const char *protoLabel;
    };
    const ClassProtoPair pairs[] = {
        {"NMV2Buffer", @protocol(MTLResource), "MTLResource"},
        {"NMV2Buffer", @protocol(MTLBuffer), "MTLBuffer"},
        {"NMV2Texture", @protocol(MTLResource), "MTLResource"},
        {"NMV2Texture", @protocol(MTLTexture), "MTLTexture"},
        {"NMV2Heap", @protocol(MTLHeap), "MTLHeap"},
        {"NMV2CommandQueue", @protocol(MTLCommandQueue), "MTLCommandQueue"},
        {"NMV2CommandBuffer", @protocol(MTLCommandBuffer), "MTLCommandBuffer"},
        {"NMV2RenderCommandEncoder", @protocol(MTLCommandEncoder), "MTLCommandEncoder"},
        {"NMV2RenderCommandEncoder", @protocol(MTLRenderCommandEncoder), "MTLRenderCommandEncoder"},
        {"NMV2ComputeCommandEncoder", @protocol(MTLCommandEncoder), "MTLCommandEncoder"},
        {"NMV2ComputeCommandEncoder", @protocol(MTLComputeCommandEncoder), "MTLComputeCommandEncoder"},
        {"NMV2BlitCommandEncoder", @protocol(MTLCommandEncoder), "MTLCommandEncoder"},
        {"NMV2BlitCommandEncoder", @protocol(MTLBlitCommandEncoder), "MTLBlitCommandEncoder"},
        {"NMV2Library", @protocol(MTLLibrary), "MTLLibrary"},
        {"NMV2Function", @protocol(MTLFunction), "MTLFunction"},
        {"NMV2RenderPipelineState", @protocol(MTLRenderPipelineState), "MTLRenderPipelineState"},
        {"NMV2ComputePipelineState", @protocol(MTLComputePipelineState), "MTLComputePipelineState"},
        {"NMV2DepthStencilState", @protocol(MTLDepthStencilState), "MTLDepthStencilState"},
        {"NMV2SamplerState", @protocol(MTLSamplerState), "MTLSamplerState"},
        {"NMV2Event", @protocol(MTLEvent), "MTLEvent"},
        {"NMV2SharedEvent", @protocol(MTLSharedEvent), "MTLSharedEvent"},
        {"NMV2Fence", @protocol(MTLFence), "MTLFence"},
        {"NMV2BinaryArchive", @protocol(MTLBinaryArchive), "MTLBinaryArchive"},
        {"NMV2VisibleFunctionTable", @protocol(MTLVisibleFunctionTable), "MTLVisibleFunctionTable"},
        {"NMV2FunctionHandle", @protocol(MTLFunctionHandle), "MTLFunctionHandle"},
        {"NMV2ResidencySet", @protocol(MTLResidencySet), "MTLResidencySet"},
    };
    for (const auto &p : pairs) {
        Class c = objc_getClass(p.clsName);
        if (c == Nil) {
            fprintf(stderr, "MISSING: class %s (%s)\n", p.clsName, p.protoLabel);
            ++missing;
            continue;
        }
        missing += count_missing_protocol_selectors(c, nil, p.proto, NO, p.protoLabel);
    }
    if (missing != 0) {
        fprintf(stderr, "FAIL: %u Metal protocol selectors unanswered\n", missing);
        std::abort();
    }
    printf("PASS: MTLDevice (all) + MTLDeviceSPI (required) + %zu NMV2* class/protocol pairs answer every selector\n",
           sizeof(pairs) / sizeof(pairs[0]));
}

// Capability getters that `_MTLDevice` / `_MTLDeviceFeatureQueries` answer from a generic feature profile
// must report what this driver actually does, and the macOS 27 queries clients call unconditionally must
// return usable values.
static void test_device_capability_answers(id<MTLDevice> dev) {
    unsigned failures = 0;
#define NMV2_CAP_CHECK(cond)                                         \
    do {                                                             \
        if (!(cond)) {                                               \
            fprintf(stderr, "FAIL: capability check `%s`\n", #cond); \
            ++failures;                                              \
        }                                                            \
    } while (0)
    auto getBool = [&](const char *name) -> BOOL {
        SEL sel = sel_registerName(name);
        if (![dev respondsToSelector:sel]) {
            fprintf(stderr, "FAIL: device does not answer -%s\n", name);
            ++failures;
            return NO;
        }
        return ((BOOL (*)(id, SEL))objc_msgSend)(dev, sel);
    };

    // Adreno 740 has no packed D24S8; Metal clients must fall back to Depth32Float_Stencil8.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NMV2_CAP_CHECK(![dev isDepth24Stencil8PixelFormatSupported]);
#pragma clang diagnostic pop
    NMV2_CAP_CHECK(!getBool("depth24Stencil8PixelFormatSupported"));
    // QuartzCore takes the bufferless client-storage path when this says YES; it is not implemented.
    NMV2_CAP_CHECK(!getBool("supportsBufferlessClientStorageTexture"));
    const char *const unsupported[] = {
        "supportsTessellation", "supportsIndirectTessellation", "supportsGFXIndirectCommandBuffers",
        "supportsCMPIndirectCommandBuffers", "supportsRaytracing", "supportsMeshShaders", "supportsSparseTextures",
        "supportsSparseHeaps", "supportsPlacementSparse", "supportsRasterOrderGroups",
        "areProgrammableSamplePositionsSupported",
    };
    for (const char *name : unsupported) {
        if (getBool(name)) {
            fprintf(stderr, "FAIL: -%s reports YES\n", name);
            ++failures;
        }
    }

    NMV2_CAP_CHECK([dev queryTimestampFrequency] == 1000000000ULL);
    NMV2_CAP_CHECK([dev maxArgumentBufferSamplerCount] >= 16);
    const MTLSize sparseSz = [dev sparseTileSizeWithTextureType:MTLTextureType2D
                                                    pixelFormat:MTLPixelFormatBGRA8Unorm
                                                    sampleCount:1];
    NMV2_CAP_CHECK(sparseSz.width == 0 && sparseSz.height == 0 && sparseSz.depth == 0);
#undef NMV2_CAP_CHECK
    if (failures != 0) {
        fprintf(stderr, "FAIL: %u device capability answers wrong\n", failures);
        std::abort();
    }
    printf("PASS: device capability getters report Adreno 740 behaviour\n");
}

static void test_residency_set_roundtrip(id<MTLDevice> dev) {
    MTLResidencySetDescriptor *rsDesc = [[MTLResidencySetDescriptor alloc] init];
    rsDesc.label = @"nmv2-test-residency";
    NSError *rsErr = nil;
    id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsDesc error:&rsErr];
    assert(rs != nil && rsErr == nil);
    assert([rs.label isEqualToString:@"nmv2-test-residency"]);
    assert(rs.device == dev);
    id<MTLBuffer> tmpBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(tmpBuf != nil);
    [rs addAllocation:tmpBuf];
    [rs addAllocation:tmpBuf];
    assert(rs.allocationCount == 1);
    assert([rs containsAllocation:tmpBuf]);
    assert(rs.allocatedSize == 0); // only committed allocations count
    [rs commit];
    assert(rs.allocatedSize >= 4096);
    [rs requestResidency];
    [rs endResidency];
    [rs removeAllAllocations];
    [rs commit];
    assert(rs.allocationCount == 0 && rs.allocatedSize == 0);

    // Command queues and command buffers accept residency sets (no-ops: every BO is resident).
    id<MTLCommandQueue> q = [dev newCommandQueue];
    [q addResidencySet:rs];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    [cb useResidencySet:rs];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    [q removeResidencySet:rs];

    // Concurrent add/commit/remove from several threads must not corrupt the set.
    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t conc = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int t = 0; t < 8; ++t) {
        dispatch_group_async(grp, conc, ^{
            @autoreleasepool {
                for (int i = 0; i < 16; ++i) {
                    id<MTLBuffer> b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                    assert(b != nil);
                    [rs addAllocation:b];
                    [rs commit];
                    [rs removeAllocation:b];
                }
            }
        });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    [rs commit];
    assert(rs.allocationCount == 0 && rs.allocatedSize == 0);
    printf("PASS: MTLResidencySet add/commit/remove (single and 8 threads)\n");
}

@protocol NMV2SyntheticDefenseProto <NSObject>
@required
- (BOOL)syntheticScalarBoolFlag;
- (NSUInteger)syntheticScalarUintMetric;
- (void)syntheticVoidSetter:(NSUInteger)val;
- (id)newSyntheticForbiddenFactoryObject;
- (id)copySyntheticForbiddenObject;
- (MTLSize)syntheticForbiddenStructReturn;
@end

// A future macOS can add protocol selectors the reference IOGPU/_MTL class does not implement either. The
// resolver then falls back to the conformed protocol's encoding, but only for scalar/void methods: object
// factories (`new*` / `copy*`) and struct returns must stay unresolved.
static void test_protocol_fallback_scalar_only() {
    Class baseObj = objc_getClass("NMV2Object");
    assert(baseObj != Nil);
    Class subCls = objc_allocateClassPair(baseObj, "NMV2TestProtocolFallbackObject", 0);
    assert(subCls != Nil);
    class_addProtocol(subCls, @protocol(NMV2SyntheticDefenseProto));
    objc_registerClassPair(subCls);

    id<NMV2SyntheticDefenseProto> obj = [[subCls alloc] init];
    assert(obj != nil);
    assert([obj respondsToSelector:@selector(syntheticScalarBoolFlag)]);
    assert([obj syntheticScalarBoolFlag] == NO);
    assert([obj syntheticScalarUintMetric] == 0u);
    [obj syntheticVoidSetter:42u];

    assert(![obj respondsToSelector:@selector(newSyntheticForbiddenFactoryObject)]);
    assert(![obj respondsToSelector:@selector(copySyntheticForbiddenObject)]);
    assert(![obj respondsToSelector:@selector(syntheticForbiddenStructReturn)]);
    printf("PASS: protocol-encoding fallback resolves scalar/void selectors only\n");
}

static id<MTLTexture> make_private_rgba8_64(id<MTLDevice> dev) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; // UBWC on A740
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    assert(t != nil);
    return t;
}

static void test_device_buffer_and_empty_command_buffer(id<MTLDevice> dev) {
    assert([dev conformsToProtocol:@protocol(MTLDevice)]);
    assert(dev.name.length > 0);
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(buf != nil && buf.length == 4096 && buf.contents != nullptr && buf.gpuAddress != 0);
    memset(buf.contents, 0x3C, buf.length);
    assert(((const uint8_t *)buf.contents)[4095] == 0x3C);

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    assert(cb != nil);
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    printf("PASS: host device, shared buffer and empty command buffer\n");
}

// `_MTLDevice`'s own getters read the embedded limits struct that nm_v2_fill_base_limits() fills
// (IconRendering / iconservicesagent call them directly); they must agree with NMV2DeviceMethods.
static void test_base_limits_table(id<MTLDevice> dev) {
    Class baseCls = objc_getClass("_MTLDevice");
    assert(baseCls != Nil);
    assert([dev respondsToSelector:sel_registerName("limits")]);

    auto callBaseUint = [&](const char *selName) -> uint64_t {
        SEL s = sel_registerName(selName);
        Method m = class_getInstanceMethod(baseCls, s);
        assert(m != nullptr);
        const char *enc = method_getTypeEncoding(m);
        assert(enc != nullptr);
        IMP imp = method_getImplementation(m);
        if (enc[0] == 'I' || enc[0] == 'i') {
            return (uint64_t)((uint32_t (*)(id, SEL))imp)(dev, s);
        }
        return ((uint64_t (*)(id, SEL))imp)(dev, s);
    };
    const char *const sels[] = {
        "maxTextureWidth2D", "maxTextureHeight2D", "maxTextureWidth1D", "maxTextureDimensionCube",
        "maxTextureWidth3D", "maxTextureHeight3D", "maxTextureDepth3D", "maxTextureLayers",
    };
    for (const char *name : sels) {
        const uint64_t own = ((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName(name));
        const uint64_t base = callBaseUint(name);
        if (own == 0 || base != own) {
            fprintf(stderr, "FAIL: %s: _MTLDevice=%llu NMV2=%llu\n", name, (unsigned long long)base,
                    (unsigned long long)own);
            std::abort();
        }
    }
    assert(callBaseUint("maxTextureWidth2D") == 16384u);

    // Metal.framework may re-run -initLimits; the table must survive it.
    SEL initLimitsSel = sel_registerName("initLimits");
    assert([dev respondsToSelector:initLimitsSel]);
    ((void (*)(id, SEL))objc_msgSend)(dev, initLimitsSel);
    assert(callBaseUint("maxTextureWidth2D") == 16384u);
    printf("PASS: _MTLDevice base limits table matches device getters\n");
}

static void test_framebuffer_read_capability_reported(id<MTLDevice> dev) {
    BOOL (*getBool)(id, SEL) = (BOOL (*)(id, SEL))objc_msgSend;
    assert(getBool(dev, sel_registerName("isFramebufferReadSupported")));
    assert(getBool(dev, sel_registerName("supportsProgrammableBlending")));
    printf("PASS: framebuffer read / programmable blending advertised\n");
}

// Metal 3 dynamic vertex stride (MTLBufferLayoutStrideDynamic + attributeStride:) is implemented, so the
// device reports it.
static void test_dynamic_attribute_stride_advertised(id<MTLDevice> dev) {
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsDynamicAttributeStride")));
    printf("PASS: dynamic attribute stride advertised\n");
}

// Apple's driver accepts any pointer / length for -newBufferWithBytesNoCopy: (unaligned malloc blocks,
// lengths that are not page multiples). The page-rounded import must expose exactly the caller's bytes and
// return the caller's pointer/length to the deallocator.
static void test_bytes_no_copy_unaligned_and_odd_length(id<MTLDevice> dev) {
    void *pages = nullptr;
    assert(posix_memalign(&pages, 16384, 65536) == 0 && pages != nullptr);
    struct Case { const char *name; uint8_t *ptr; NSUInteger len; uint64_t pageOff; };
    const Case cases[] = {
        {"unaligned + odd length", (uint8_t *)pages + 64, 1000, 64},
        {"aligned + non-page-multiple length", (uint8_t *)pages + 16384, 20000, 0},
        {"aligned + page-multiple length", (uint8_t *)pages + 49152, 16384, 0},
    };
    for (const Case &c : cases) {
        __block int calls = 0;
        __block void *gotPtr = nullptr;
        __block NSUInteger gotLen = 0;
        memset(c.ptr, 0x5A, c.len);
        @autoreleasepool {
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:c.ptr
                                                     length:c.len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:^(void *p, NSUInteger l) {
                                                    calls += 1; gotPtr = p; gotLen = l;
                                                }];
            if (!b) fprintf(stderr, "bytesNoCopy %s -> nil\n", c.name);
            assert(b != nil);
            assert(b.contents == c.ptr);
            assert(b.length == c.len);
            assert((b.gpuAddress & 4095ULL) == c.pageOff);
            assert(((const uint8_t *)b.contents)[c.len - 1] == 0x5A);
        }
        assert(calls == 1 && gotPtr == c.ptr && gotLen == c.len);
    }
    free(pages);
    printf("PASS: bytesNoCopy accepts unaligned pointers and non-page-multiple lengths\n");
}

// Sub-rect copies between private (UBWC) textures -- glyph/image atlas updates -- must not fail the command
// buffer.
static void test_tiled_subrect_texture_copy(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLTexture> a = make_private_rgba8_64(dev);
    id<MTLTexture> b = make_private_rgba8_64(dev);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(32, 32, 1) toTexture:b destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(16, 16, 0)];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) fprintf(stderr, "sub-rect copy: %s\n", cb.error.localizedDescription.UTF8String);
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    printf("PASS: sub-rect copyFromTexture between UBWC textures\n");
}

// A command buffer that fails must still signal the events it encoded; otherwise waiters (a later
// encodeWaitForEvent:, another client's waitUntilSignaledValue:) block until they time out.
static void test_failed_command_buffer_signals_events(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLTexture> a = make_private_rgba8_64(dev);
    id<MTLTexture> b = make_private_rgba8_64(dev);
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    // The region runs past the source, so the command buffer fails at encode time.
    [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(48, 48, 0)
             sourceSize:MTLSizeMake(32, 32, 1) toTexture:b destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
    [bl endEncoding];
    [cb encodeSignalEvent:ev value:7];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusError);
    if (ev.signaledValue != 7) fprintf(stderr, "failed CB left event at %llu\n", (unsigned long long)ev.signaledValue);
    assert(ev.signaledValue == 7);
    printf("PASS: failed command buffer still signals its events\n");
}

// Metal accepts a render pipeline with colour attachments and no fragment function (nothing is written to
// colour); RenderBox's stencil-then-cover path rendering uses one for its stencil-only triangle fans.
static void test_fragmentless_pipeline_with_color_attachment(id<MTLDevice> dev) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = make_synthetic_ir3_function(dev, @"test_stencil_fan_vs", MTLFunctionTypeVertex);
    d.fragmentFunction = nil;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.colorAttachments[0].blendingEnabled = YES;
    d.stencilAttachmentPixelFormat = MTLPixelFormatStencil8;
    NSError *err = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) fprintf(stderr, "fragment-less pipeline: %s\n", err.localizedDescription.UTF8String);
    assert(p != nil && err == nil);
    Ivar iv = class_getInstanceVariable(object_getClass((id)p), "_mrtExt");
    assert(iv != nullptr);
    const NmV2RenderPipelineMrtExt *mrt =
        (const NmV2RenderPipelineMrtExt *)((const uint8_t *)(__bridge const void *)p + ivar_getOffset(iv));
    assert(mrt->mrt_count == 1u);
    assert(mrt->mrts[0].color_write_mask == 0u && mrt->mrts[0].blend_enable == 0u);
    printf("PASS: fragment-less pipeline with colour attachment created, colour writes off\n");
}

// Client-storage linear textures WindowServer creates on macOS 27 (offset, size, bytesPerRow,
// bytesPerImage as observed on hardware). bytesPerImage is the tight footprint
// `(height - 1) * bytesPerRow + width * bpp`, smaller than `bytesPerRow * height`, and the last case
// ends exactly at a page end. Each must work through newBufferWithBytesNoCopy: + newLinearTexture...,
// through a tight newBufferWithLength:, and through newTiledTextureWithBytesNoCopy:.
static void test_windowserver_linear_textures_all_geometries(id<MTLDevice> dev) {
    struct GeomCase {
        NSUInteger offset;
        NSUInteger width;
        NSUInteger height;
        NSUInteger bpr;
        NSUInteger bpi;
        MTLPixelFormat fmt;
        uint32_t bpp;
    };
    const GeomCase cases[] = {
        {0x0000, 256, 1,   2048, 2048,   MTLPixelFormatRGBA16Float, 8},
        {0x0000, 168, 206, 384,  79056,  MTLPixelFormatRG8Unorm,    2},
        {0x0100, 468, 36,  1920, 69072,  MTLPixelFormatBGRA8Unorm,  4},
        {0x0100, 1,   1,   64,   4,      MTLPixelFormatBGRA8Unorm,  4},
        {0x0fc0, 1,   1,   128,  4,      MTLPixelFormatBGRA8Unorm,  4},
    };

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    assert(queue != nil);
    SEL linSel = sel_registerName("newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:");
    SEL tiledNoCopySel = sel_registerName("newTiledTextureWithBytesNoCopy:length:descriptor:offset:bytesPerRow:");
    SEL packSel = sel_registerName("_packA740Descriptor:");

    for (const auto &c : cases) {
        const NSUInteger pageLen = (c.offset + c.bpi + 4095u) & ~((NSUInteger)4095u);
        void *rawPages = nullptr;
        assert(posix_memalign(&rawPages, 4096, pageLen) == 0 && rawPages != nullptr);
        memset(rawPages, 0xA5, pageLen);
        uint8_t *clientStart = (uint8_t *)rawPages + c.offset;
        const NSUInteger rowBytes = c.width * c.bpp;
        for (NSUInteger y = 0; y < c.height; ++y) {
            for (NSUInteger x = 0; x < rowBytes; ++x) {
                clientStart[y * c.bpr + x] = (uint8_t)((y * 31u + x * 17u + 0x3Cu) & 0xFFu);
            }
        }

        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:c.fmt
                                                                                        width:c.width
                                                                                       height:c.height
                                                                                    mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;

        // Path A: Exact QuartzCore client-storage path (`newBufferWithBytesNoCopy:` + `newLinearTextureWithDescriptor:`)
        __block BOOL deallocCalled = NO;
        @autoreleasepool {
            id<MTLBuffer> noCopyBuf = [dev newBufferWithBytesNoCopy:rawPages
                                                             length:pageLen
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:^(void *ptr, NSUInteger len) {
                                                            assert(ptr == rawPages && len == pageLen);
                                                            deallocCalled = YES;
                                                        }];
            assert(noCopyBuf != nil);
            desc.storageMode = noCopyBuf.storageMode;
            desc.cpuCacheMode = noCopyBuf.cpuCacheMode;

            id<MTLTexture> texA = (id<MTLTexture>)CFBridgingRelease(
                ((CFTypeRef (*)(id, SEL, MTLTextureDescriptor *, NSUInteger, NSUInteger, NSUInteger))objc_msgSend)(
                    noCopyBuf, linSel, desc, c.offset, c.bpr, c.bpi));
            assert(texA != nil);
            assert(texA.buffer == noCopyBuf);
            assert(texA.bufferOffset == c.offset);
            assert(texA.bufferBytesPerRow == c.bpr);

            uint32_t packed[16] = {};
            const BOOL packOk = ((BOOL (*)(id, SEL, uint32_t *))objc_msgSend)(texA, packSel, packed);
            assert(packOk);

            // Verify CPU `getBytes:` reads exact client-storage bytes from imported host pages!
            std::vector<uint8_t> readback(rowBytes * c.height, 0);
            [texA getBytes:readback.data()
               bytesPerRow:rowBytes
                fromRegion:MTLRegionMake2D(0, 0, c.width, c.height)
               mipmapLevel:0];
            for (NSUInteger y = 0; y < c.height; ++y) {
                assert(memcmp(&readback[y * rowBytes], clientStart + y * c.bpr, rowBytes) == 0);
            }

            // Verify GPU/deferred `MTLBlitCommandEncoder` `copyFromTexture:toBuffer:` + commit/wait!
            id<MTLBuffer> dstBuf = [dev newBufferWithLength:(c.height * ((rowBytes + 63u) & ~((NSUInteger)63u)))
                                                    options:MTLResourceStorageModeShared];
            assert(dstBuf != nil);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:texA
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(c.width, c.height, 1)
                         toBuffer:dstBuf
                destinationOffset:0
           destinationBytesPerRow:((rowBytes + 63u) & ~((NSUInteger)63u))
          destinationBytesPerImage:0];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        assert(deallocCalled);

        // Path B: Tight `MTLBuffer` of exact `offset + bpi` length (`< offset + bpr * height`!)
        @autoreleasepool {
            id<MTLBuffer> tightBuf = [dev newBufferWithLength:(c.offset + c.bpi)
                                                      options:MTLResourceStorageModeShared];
            assert(tightBuf != nil);
            memcpy((uint8_t *)tightBuf.contents + c.offset, clientStart, c.bpi);
            id<MTLTexture> texB = (id<MTLTexture>)CFBridgingRelease(
                ((CFTypeRef (*)(id, SEL, MTLTextureDescriptor *, NSUInteger, NSUInteger, NSUInteger))objc_msgSend)(
                    tightBuf, linSel, desc, c.offset, c.bpr, c.bpi));
            assert(texB != nil);
            uint32_t packed[16] = {};
            assert(((BOOL (*)(id, SEL, uint32_t *))objc_msgSend)(texB, packSel, packed));

            // Verify `replaceRegion:` + `getBytes:` on tight buffer never writes/reads past `offset + bpi`!
            std::vector<uint8_t> upload(rowBytes * c.height, 0x5Au);
            [texB replaceRegion:MTLRegionMake2D(0, 0, c.width, c.height)
                    mipmapLevel:0
                      withBytes:upload.data()
                    bytesPerRow:rowBytes];
            std::vector<uint8_t> readback(rowBytes * c.height, 0);
            [texB getBytes:readback.data()
               bytesPerRow:rowBytes
                fromRegion:MTLRegionMake2D(0, 0, c.width, c.height)
               mipmapLevel:0];
            assert(readback == upload);
        }

        // Path C: Direct `[device newTiledTextureWithBytesNoCopy:length:descriptor:offset:bytesPerRow:]`
        @autoreleasepool {
            MTLTextureDescriptor *managedDesc = [desc copy];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            managedDesc.storageMode = MTLStorageModeManaged;
#pragma clang diagnostic pop
            id<MTLTexture> texC = (id<MTLTexture>)CFBridgingRelease(
                ((CFTypeRef (*)(id, SEL, void *, NSUInteger, MTLTextureDescriptor *, NSUInteger, NSUInteger))objc_msgSend)(
                    dev, tiledNoCopySel, rawPages, pageLen, managedDesc, c.offset, c.bpr));
            assert(texC != nil);
            assert(texC.storageMode == MTLStorageModeShared);
            uint32_t packed[16] = {};
            assert(((BOOL (*)(id, SEL, uint32_t *))objc_msgSend)(texC, packSel, packed));
        }

        free(rawPages);
    }
    printf("PASS: all 5 client-storage / tight-last-row linear texture geometries green\n");
}

// Shared texture handles (QuartzCore, CoreImage, IconRendering, SkyLight, VideoToolbox use them). _MTLDevice's
// -newSharedTextureWithDescriptor: asks the driver for the IOSurface creation properties
// (-copyIOSurfaceSharedTextureProperties:), which raised NSInvalidArgumentException before; it then wraps the
// surface in Metal's own MTLSharedTextureHandle (the class other processes decode) and imports it through
// -newSharedTextureWithHandle: -> -newTextureWithDescriptor:iosurface:plane:. The handle resolves its device by
// registry ID among the devices Metal enumerates, which the host test device is not, so the test borrows the
// registry ID of the host's own GPU device; on the tablet the ID is this driver's accelerator.
extern "C" void nm_v2_host_test_set_registry_id(id<MTLDevice> device, uint64_t registryID);

static void test_shared_texture_handle_roundtrip(id<MTLDevice> dev) {
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsSharedTextureHandles")));
    id<MTLDevice> hostGpu = MTLCreateSystemDefaultDevice();
    if (!hostGpu) {
        printf("SKIP: shared texture handles (no host Metal device to resolve the handle's registry ID)\n");
        return;
    }
    const uint64_t savedRegistryID = dev.registryID;
    nm_v2_host_test_set_registry_id(dev, hostGpu.registryID);

    MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                   width:96
                                                                                  height:40
                                                                               mipmapped:NO];
    sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    sd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = nil;
    @try {
        tex = [dev newSharedTextureWithDescriptor:sd];
    } @catch (NSException *e) {
        fprintf(stderr, "newSharedTextureWithDescriptor: raised %s\n", e.reason.UTF8String);
        std::abort();
    }
    assert(tex != nil && [(id)tex isKindOfClass:objc_getClass("NMV2Texture")]);
    assert(tex.isShareable && tex.width == 96 && tex.height == 40 && tex.pixelFormat == MTLPixelFormatBGRA8Unorm);
    assert(tex.iosurface != nullptr && IOSurfaceGetBytesPerRow(tex.iosurface) >= 96u * 4u);
    tex.label = @"shared-tex";

    MTLSharedTextureHandle *handle = [tex newSharedTextureHandle];
    assert(handle != nil && [handle class] == [MTLSharedTextureHandle class]);
    assert([handle.label isEqualToString:@"shared-tex"]);

    id<MTLTexture> imported = [dev newSharedTextureWithHandle:handle];
    assert(imported != nil && [(id)imported isKindOfClass:objc_getClass("NMV2Texture")]);
    assert(imported.width == 96 && imported.height == 40 && imported.pixelFormat == MTLPixelFormatBGRA8Unorm);
    assert(imported.textureType == MTLTextureType2D && imported.iosurface == tex.iosurface);

    // Descriptors the driver cannot place in a linear IOSurface give nil, not an exception.
    MTLTextureDescriptor *mips = [sd copy];
    mips.mipmapLevelCount = 3;
    assert([dev newSharedTextureWithDescriptor:mips] == nil);

    // Textures without an IOSurface have no handle.
    id<MTLTexture> plain = [dev newTextureWithDescriptor:sd];
    assert(plain != nil && !plain.isShareable && [plain newSharedTextureHandle] == nil);

    nm_v2_host_test_set_registry_id(dev, savedRegistryID);
    printf("PASS: shared texture create / handle / import through Metal's MTLSharedTextureHandle\n");
}

// Driver diagnostics go to the unified log under subsystem org.unixnu.nativemetal, where they are readable
// from sandboxed clients too (`log show --predicate 'subsystem == "org.unixnu.nativemetal"'`). Each distinct
// NSError the driver creates and each unimplemented entry point a client reaches is logged once per process.
static NSArray<NSString *> *nmv2_driver_log_messages(NSDate *since) {
    NSError *err = nil;
    OSLogStore *store = [OSLogStore storeWithScope:OSLogStoreCurrentProcessIdentifier error:&err];
    if (!store) {
        fprintf(stderr, "FAIL: OSLogStore unavailable: %s\n", err.localizedDescription.UTF8String ?: "?");
        std::abort();
    }
    OSLogPosition *pos = [store positionWithDate:since];
    NSPredicate *pred = [NSPredicate predicateWithFormat:@"subsystem == %@", @"org.unixnu.nativemetal"];
    OSLogEnumerator *en = [store entriesEnumeratorWithOptions:0 position:pos predicate:pred error:&err];
    assert(en != nil);
    NSMutableArray<NSString *> *out = [NSMutableArray array];
    for (OSLogEntry *e in en) [out addObject:e.composedMessage ?: @""];
    return out;
}

static NSUInteger nmv2_count_containing(NSArray<NSString *> *msgs, NSString *needle) {
    NSUInteger n = 0;
    for (NSString *m in msgs) {
        if ([m containsString:needle]) ++n;
    }
    return n;
}

static void test_unified_log_errors_and_unsupported_notes_once(id<MTLDevice> dev) {
    NSDate *start = [NSDate dateWithTimeIntervalSinceNow:-1.0];
    // Reading the unified log needs access to logd, which some sandboxes deny: check with a canary first.
    os_log(os_log_create("org.unixnu.nativemetal", "test"), "nmv2-objc-test-canary");
    if (nmv2_count_containing(nmv2_driver_log_messages(start), @"nmv2-objc-test-canary") == 0) {
        printf("SKIP: unified log not readable from this process\n");
        return;
    }
    // A nil descriptor is refused with an NSError (called through objc_msgSend: the parameter is _Nonnull).
    SEL rsSel = @selector(newResidencySetWithDescriptor:error:);
    for (int i = 0; i < 3; ++i) {
        NSError *err = nil;
        id rs = ((id (*)(id, SEL, id, NSError **))objc_msgSend)(dev, rsSel, nil, &err);
        assert(rs == nil && err != nil);
    }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:16
                                                                                 height:16
                                                                              mipmapped:NO];
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    assert(tex != nil);
    for (int i = 0; i < 3; ++i) assert([tex newSharedTextureHandle] == nil);

    NSArray<NSString *> *msgs = nmv2_driver_log_messages(start);
    const NSUInteger errLines = nmv2_count_containing(msgs, @"MTLResidencySetDescriptor is nil");
    const NSUInteger noteLines = nmv2_count_containing(msgs, @"newSharedTextureHandle");
    if (errLines != 1 || noteLines != 1) {
        fprintf(stderr, "FAIL: org.unixnu.nativemetal: %lu error lines, %lu unsupported notes (want 1 and 1) of %lu\n",
                (unsigned long)errLines, (unsigned long)noteLines, (unsigned long)msgs.count);
        for (NSString *m in msgs) fprintf(stderr, "  log: %s\n", m.UTF8String);
        std::abort();
    }
    printf("PASS: driver errors and unsupported entry points logged once to org.unixnu.nativemetal\n");
}

// MTLLinkedFunctions.groups must be collected like functions / binaryFunctions / privateFunctions, in an
// order that does not depend on NSDictionary iteration, and a function listed twice must count once, so
// linked-function hashes (pipeline cache keys) are stable.
static void test_linked_functions_groups_collection_and_dedup(id<MTLDevice> dev) {
    // Visible functions carrying (never compiled) metallib bytes, as -[MTLLibrary newFunctionWithName:]
    // creates them; host builds have no AIR compiler to load a real metallib.
    auto makeVisibleFunction = [&](NSString *name, uint8_t seed) -> id<MTLFunction> {
        Class fnCls = objc_getClass("NMV2Function");
        id fn = [[fnCls alloc] init];
        assert(fn != nil);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_device"), dev);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_name"), [name copy]);
        const uint8_t fakeMetallib[8] = {'M', 'T', 'L', 'B', seed, 0, 0, 0};
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_metallibData"),
                       [NSData dataWithBytes:fakeMetallib length:sizeof(fakeMetallib)]);
        const uint64_t type = (uint64_t)MTLFunctionTypeVisible;
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_functionType")),
               &type, sizeof(type));
        uint8_t *hash = (uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_bitCodeHash"));
        for (int i = 0; i < 32; ++i) hash[i] = (uint8_t)(seed * 37u + (uint32_t)i);
        return (id<MTLFunction>)fn;
    };
    id<MTLFunction> fColor = makeVisibleFunction(@"ColorConvert_f32", 1);
    id<MTLFunction> fToneA = makeVisibleFunction(@"ToneMap_A", 2);
    id<MTLFunction> fToneB = makeVisibleFunction(@"ToneMap_B", 3);

    // 1. Groups-only MTLLinkedFunctions (Photos' renderer links its functions this way) must collect
    //    every entry, in sorted group-key order ("grp_a" before "grp_z").
    MTLLinkedFunctions *lf1 = [MTLLinkedFunctions linkedFunctions];
    lf1.groups = @{
        @"grp_z": @[fToneB],
        @"grp_a": @[fColor, fToneA],
    };
    uint32_t missing1 = 99u;
    uint64_t hash1 = 0ULL;
    NSArray<NSString *> *names1 = nm_v2_host_test_collect_linked_function_names(lf1, &missing1, &hash1);
    assert(missing1 == 0u);
    assert(names1.count == 3u);
    assert([names1[0] isEqualToString:@"ColorConvert_f32"]);
    assert([names1[1] isEqualToString:@"ToneMap_A"]);
    assert([names1[2] isEqualToString:@"ToneMap_B"]);

    // 2. Different dictionary insertion order produces identical order and hash.
    MTLLinkedFunctions *lf2 = [MTLLinkedFunctions linkedFunctions];
    lf2.groups = @{
        @"grp_a": @[fColor, fToneA],
        @"grp_z": @[fToneB],
    };
    uint32_t missing2 = 99u;
    uint64_t hash2 = 0ULL;
    NSArray<NSString *> *names2 = nm_v2_host_test_collect_linked_function_names(lf2, &missing2, &hash2);
    assert(missing2 == 0u);
    assert([names2 isEqualToArray:names1]);
    assert(hash2 == hash1 && hash1 != 0ULL);

    // 3. Deduplication across functions + privateFunctions + groups.
    MTLLinkedFunctions *lf3 = [MTLLinkedFunctions linkedFunctions];
    lf3.functions = @[fColor];
    lf3.privateFunctions = @[fToneA];
    lf3.groups = @{ @"all": @[fColor, fToneA, fToneB] };
    uint32_t missing3 = 99u;
    uint64_t hash3 = 0ULL;
    NSArray<NSString *> *names3 = nm_v2_host_test_collect_linked_function_names(lf3, &missing3, &hash3);
    assert(missing3 == 0u);
    assert(names3.count == 3u);
    assert([names3 isEqualToArray:names1]);
    assert(hash3 == hash1);
    printf("PASS: MTLLinkedFunctions.groups deterministic collection and deduplication green\n");
}

// Visible functions carrying (never compiled) metallib bytes, grouped in an NMV2Library the way
// newLibraryWithData: builds one; host builds have no AIR compiler to load a real metallib.
static id<MTLLibrary> make_synthetic_visible_library(id<MTLDevice> dev, NSArray<NSString *> *names, uint8_t seed) {
    Class libCls = objc_getClass("NMV2Library");
    Class fnCls = objc_getClass("NMV2Function");
    id lib = [[libCls alloc] init];
    const uint8_t fakeMetallib[8] = {'M', 'T', 'L', 'B', seed, 0, 0, 0};
    NSData *metallib = [NSData dataWithBytes:fakeMetallib length:sizeof(fakeMetallib)];
    NSMutableDictionary *fns = [NSMutableDictionary dictionary];
    uint8_t n = 0;
    for (NSString *name in names) {
        id fn = [[fnCls alloc] init];
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_device"), dev);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_name"), [name copy]);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_metallibData"), metallib);
        const uint64_t type = (uint64_t)MTLFunctionTypeVisible;
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_functionType")),
               &type, sizeof(type));
        uint8_t *hash = (uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_bitCodeHash"));
        for (int i = 0; i < 32; ++i) hash[i] = (uint8_t)(seed * 59u + n * 7u + (uint32_t)i);
        fns[name] = fn;
        ++n;
    }
    object_setIvar(lib, class_getInstanceVariable(libCls, "_device"), dev);
    object_setIvar(lib, class_getInstanceVariable(libCls, "_metallibData"), metallib);
    object_setIvar(lib, class_getInstanceVariable(libCls, "_functions"), fns);
    return (id<MTLLibrary>)lib;
}

// Callees can come from MTLDynamicLibrary objects instead of MTLLinkedFunctions: compute
// preloadedLibraries (insertLibraries is the same property), render vertex/fragmentPreloadedLibraries, and
// the MTLCompileOptions.libraries a source library was compiled against. Their functions must be linked
// (sorted by name, deduplicated) like MTLLinkedFunctions entries.
static void test_preloaded_and_compile_option_libraries_link(id<MTLDevice> dev) {
    id<MTLLibrary> visLib = make_synthetic_visible_library(dev, @[@"ToneMap_B", @"ColorConvert_f32", @"ToneMap_A"], 1);
    NSError *dlErr = nil;
    id<MTLDynamicLibrary> dynLib = [dev newDynamicLibrary:visLib error:&dlErr];
    if (!dynLib) fprintf(stderr, "newDynamicLibrary: %s\n", dlErr.localizedDescription.UTF8String ?: "nil");
    assert(dynLib != nil && dlErr == nil);
    assert(dynLib.device == dev);
    assert(dynLib.installName.length > 0);

    // 1. preloadedLibraries alone: every library function, in name order.
    uint32_t missing = 99u;
    uint64_t hashPl = 0ULL;
    NSArray<NSString *> *names = nm_v2_host_test_collect_linked_function_names_ex(nil, @[dynLib], &missing, &hashPl);
    NSArray<NSString *> *sorted = @[@"ColorConvert_f32", @"ToneMap_A", @"ToneMap_B"];
    assert(missing == 0u && hashPl != 0ULL);
    assert([names isEqualToArray:sorted]);
    // A plain MTLLibrary in the list is accepted too. A function also named in MTLLinkedFunctions counts
    // once, whether it is the same object or another object for the same bitcode function.
    MTLLinkedFunctions *lf = [MTLLinkedFunctions linkedFunctions];
    id<MTLLibrary> visLibCopy = make_synthetic_visible_library(dev, @[@"ToneMap_B", @"ColorConvert_f32", @"ToneMap_A"], 1);
    lf.functions = @[[visLib newFunctionWithName:@"ToneMap_A"], [visLibCopy newFunctionWithName:@"ToneMap_B"]];
    uint64_t hashMixed = 0ULL;
    names = nm_v2_host_test_collect_linked_function_names_ex(lf, @[visLib], &missing, &hashMixed);
    assert(missing == 0u && names.count == 3u && [names[0] isEqualToString:@"ToneMap_A"]);
    assert([names[1] isEqualToString:@"ToneMap_B"] && [names[2] isEqualToString:@"ColorConvert_f32"]);

    // 2. Compute descriptors: every preloaded library is linked.
    id<MTLLibrary> otherLib = make_synthetic_visible_library(dev, @[@"Blend_Over"], 2);
    id<MTLDynamicLibrary> otherDyn = [dev newDynamicLibrary:otherLib error:nil];
    assert(otherDyn != nil);
    id<MTLLibrary> kernLib = make_synthetic_visible_library(dev, @[@"main_kernel"], 3);
    id<MTLFunction> kernel = [kernLib newFunctionWithName:@"main_kernel"];
    assert(kernel != nil);
    MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
    cd.computeFunction = kernel;
    cd.preloadedLibraries = @[dynLib, otherDyn];
    names = nm_v2_host_test_compute_linked_function_names(kernel, cd, &missing);
    assert(missing == 0u && names.count == 4u);
    assert([names.lastObject isEqualToString:@"Blend_Over"]);

    // 3. MTLCompileOptions.libraries of a source library are linked for its functions, and the library
    //    reports the type and install name it was compiled with.
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.libraryType = MTLLibraryTypeDynamic;
    opts.installName = @"@executable_path/libEffects.metallib";
    opts.libraries = @[otherDyn];
    id<MTLLibrary> srcLib = make_synthetic_visible_library(dev, @[@"effect_kernel"], 4);
    nm_v2_host_test_adopt_compile_options(srcLib, opts);
    assert(srcLib.type == MTLLibraryTypeDynamic);
    assert([srcLib.installName isEqualToString:@"@executable_path/libEffects.metallib"]);
    id<MTLFunction> effect = [srcLib newFunctionWithName:@"effect_kernel"];
    MTLComputePipelineDescriptor *cd2 = [[MTLComputePipelineDescriptor alloc] init];
    cd2.computeFunction = effect;
    names = nm_v2_host_test_compute_linked_function_names(effect, cd2, &missing);
    assert(missing == 0u && [names isEqualToArray:@[@"Blend_Over"]]);
    printf("PASS: preloaded and compile-option libraries are linked like MTLLinkedFunctions\n");
}

// A library hands out compiled specializations from an in-memory cache keyed by (function name, constant
// values): each call gets its own clone, so a caller's label / specializedName never reaches the cached
// compile or other callers, and the clone carries every compiled field of the original.
static void test_library_specialized_function_cache(id<MTLDevice> dev) {
    id<MTLLibrary> lib = make_synthetic_visible_library(dev, @[@"blur_kernel"], 5);
    uint8_t fcHash[32]{};
    fcHash[0] = 0xABu;
    fcHash[31] = 0xCDu;
    uint64_t hits = 0ULL, misses = 0ULL;
    assert(nm_v2_host_test_library_spec_cache_roundtrip(lib, @"blur_kernel", fcHash, &hits, &misses));
    assert(misses == 1ULL && hits == 2ULL);

    // Fill every ivar of a function with a distinct value and check the clone reproduces each one (an
    // ivar added later but not copied fails here). The lock and the label are per object.
    Class fnCls = objc_getClass("NMV2Function");
    id src = [[fnCls alloc] init];
    unsigned count = 0;
    Ivar *ivars = class_copyIvarList(fnCls, &count);
    std::vector<id> keepAlive;
    for (unsigned i = 0; i < count; ++i) {
        const char *name = ivar_getName(ivars[i]);
        const char *enc = ivar_getTypeEncoding(ivars[i]);
        if (!strcmp(name, "_lock") || !strcmp(name, "_label")) continue;
        if (enc[0] == '@') {
            id v = !strcmp(name, "_device") ? (id)dev : [NSString stringWithFormat:@"value-of-%s", name];
            keepAlive.push_back(v);
            object_setIvar(src, ivars[i], v);
        } else {
            NSUInteger size = 0;
            NSGetSizeAndAlignment(enc, &size, nullptr);
            uint8_t *p = (uint8_t *)(__bridge void *)src + ivar_getOffset(ivars[i]);
            if (enc[0] == 'B') {
                p[0] = 1u; // a BOOL holds 0 or 1 only
            } else {
                for (NSUInteger b = 0; b < size; ++b) p[b] = (uint8_t)(0x40u + i * 3u + b);
            }
        }
    }
    id clone = nm_v2_host_test_clone_compiled_function((id<MTLFunction>)src);
    assert(clone != nil && clone != src);
    unsigned mismatches = 0;
    for (unsigned i = 0; i < count; ++i) {
        const char *name = ivar_getName(ivars[i]);
        const char *enc = ivar_getTypeEncoding(ivars[i]);
        if (!strcmp(name, "_lock") || !strcmp(name, "_label")) continue;
        BOOL same = NO;
        if (enc[0] == '@') {
            id a = object_getIvar(src, ivars[i]);
            id b = object_getIvar(clone, ivars[i]);
            same = (a == b) || [a isEqual:b];
        } else {
            NSUInteger size = 0;
            NSGetSizeAndAlignment(enc, &size, nullptr);
            same = memcmp((const uint8_t *)(__bridge void *)src + ivar_getOffset(ivars[i]),
                          (const uint8_t *)(__bridge void *)clone + ivar_getOffset(ivars[i]), size) == 0;
        }
        if (!same) {
            fprintf(stderr, "FAIL: clone does not copy NMV2Function ivar %s (%s)\n", name, enc);
            ++mismatches;
        }
    }
    free(ivars);
    assert(mismatches == 0u);
    printf("PASS: library specialization cache hands out independent, complete clones\n");
}
static void set_ivar_bytes(id obj, const char *ivarName, const void *val, size_t len) {
    Ivar iv = class_getInstanceVariable(object_getClass(obj), ivarName);
    if (!iv) fprintf(stderr, "missing ivar %s on %s\n", ivarName, class_getName(object_getClass(obj)));
    assert(iv != nullptr);
    memcpy((uint8_t *)(__bridge void *)obj + ivar_getOffset(iv), val, len);
}

// Bytes of the command buffer's descriptor arena handed out so far; each graphics FAST_BINDLESS
// slice the encoder packs advances it by the (page-rounded) slice size.
static uint64_t desc_arena_offset(id<MTLCommandBuffer> cb) {
    Ivar iv = class_getInstanceVariable(object_getClass((id)cb), "_descArenaOffset");
    assert(iv != nullptr);
    uint64_t v = 0;
    memcpy(&v, (const uint8_t *)(__bridge const void *)cb + ivar_getOffset(iv), sizeof(v));
    return v;
}

// A synthetic IR3 function whose binding reflection says the shader reads bindless slots up to `maxSlot`.
static id<MTLFunction> make_reflected_function(id<MTLDevice> dev, NSString *name, MTLFunctionType type,
                                               BOOL hasRefl, uint32_t maxSlot, BOOL descSet1) {
    id<MTLFunction> fn = make_synthetic_ir3_function(dev, name, type);
    const BOOL refl = hasRefl;
    set_ivar_bytes(fn, "_hasBindingReflection", &refl, sizeof(refl));
    set_ivar_bytes(fn, "_maxReflectedBindlessSlot", &maxSlot, sizeof(maxSlot));
    const BOOL ds1 = descSet1;
    set_ivar_bytes(fn, "_usesDescSet1", &ds1, sizeof(ds1));
    return fn;
}

static id<MTLRenderPipelineState> make_reflected_pipeline(id<MTLDevice> dev, id<MTLFunction> vs, id<MTLFunction> fs) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    NSError *err = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) fprintf(stderr, "reflected pipeline %s: %s\n", fs.name.UTF8String, err.localizedDescription.UTF8String);
    assert(p != nil);
    return p;
}

// Adreno 740 has no bounds register for SP_*_BINDLESS_BASE: a shader that reads a descriptor slot
// nothing is bound to (an optional sampler, a texture the app leaves nil) reads whatever lies at that
// offset. The graphics slice must cover every slot the shader's reflection names, so such a read hits
// the zeroed slice (a null descriptor), not the next draw's slice packed right after it.
static void test_bindless_slice_covers_reflected_slots(id<MTLDevice> dev) {
    const uint64_t kSlot160Bytes = ((uint64_t)(NM_A740_SLOT_SAMPLER_BASE + 1u) * NM_A740_BINDLESS_DESC_BYTES + 4095u) &
                                   ~4095ULL; // 12 KiB
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLTexture> rt = make_private_rgba8_64(dev);
    id<MTLBuffer> vb = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLFunction> vs = make_reflected_function(dev, @"test_refl_vs", MTLFunctionTypeVertex, YES, 0u, NO);

    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;

    // 1. One shared slice (FS on descriptor set 0): only buffer(0) is bound, the FS samples with
    //    sampler(0) (slot 160). Bound masks alone give a 4 KiB slice (slots 0..63).
    {
        id<MTLFunction> fs = make_reflected_function(dev, @"test_refl_fs_samp0", MTLFunctionTypeFragment, YES,
                                                     NM_A740_SLOT_SAMPLER_BASE, NO);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        const uint64_t before = desc_arena_offset(cb);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t slice = desc_arena_offset(cb) - before;
        if (slice < kSlot160Bytes) fprintf(stderr, "set-0 slice %llu B < %llu B\n", (unsigned long long)slice,
                                           (unsigned long long)kSlot160Bytes);
        assert(slice >= kSlot160Bytes);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }

    // 2. Without binding reflection nothing says which slots the shader reads: keep the full table.
    {
        id<MTLFunction> fs = make_reflected_function(dev, @"test_unreflected_fs", MTLFunctionTypeFragment, NO, 0u, NO);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        const uint64_t before = desc_arena_offset(cb);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t slice = desc_arena_offset(cb) - before;
        if (slice != NM_A740_BINDLESS_TABLE_BYTES) fprintf(stderr, "unreflected slice %llu B\n", (unsigned long long)slice);
        assert(slice == NM_A740_BINDLESS_TABLE_BYTES);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }

    // 3. Split VS/FS slices (FS on descriptor set 1). Switching to a pipeline whose FS reads a higher slot,
    //    with the same bindings, must pack a new FS slice; switching back to the lower one may keep it.
    {
        id<MTLFunction> fsLow = make_reflected_function(dev, @"test_refl_fs_tex1", MTLFunctionTypeFragment, YES,
                                                        NM_A740_SLOT_TEXTURE_BASE + 1u, YES);
        id<MTLFunction> fsHigh = make_reflected_function(dev, @"test_refl_fs_samp0_ds1", MTLFunctionTypeFragment, YES,
                                                         NM_A740_SLOT_SAMPLER_BASE, YES);
        id<MTLRenderPipelineState> pLow = make_reflected_pipeline(dev, vs, fsLow);
        id<MTLRenderPipelineState> pHigh = make_reflected_pipeline(dev, vs, fsHigh);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pLow];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        uint64_t before = desc_arena_offset(cb);
        [enc setRenderPipelineState:pHigh];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t highSlice = desc_arena_offset(cb) - before;
        if (highSlice < kSlot160Bytes) fprintf(stderr, "set-1 slice after switch %llu B\n", (unsigned long long)highSlice);
        assert(highSlice >= kSlot160Bytes);
        before = desc_arena_offset(cb);
        [enc setRenderPipelineState:pLow];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        assert(desc_arena_offset(cb) == before);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }
    printf("PASS: bindless slices cover reflected slots, full table without reflection\n");
}

// Hand-built reflection table in the nm_air_metallib_inspect_reflection layout (the same fragment function
// the air-to-nir inspection test reads from AIR metadata):
//   constant GainMapParams &params [[buffer(0)]]   // { ToneCurve { float gain; float2 headroom; } curve;
//                                                  //   float4x4 colorMatrix; float weights[4]; }  (96 B)
//   texture2d<half> gainTex [[texture(0)]], sampler linearSampler [[sampler(0)]],
//   constant float4 *unusedBuf [[buffer(1)]] (unused), device uint *rwOut [[buffer(2)]] (read_write)
struct ReflectionTable {
    NmAirReflTypeNode types[5];
    NmAirReflStructMember members[5];
    NmAirReflArgument args[5];
    NmAirInspectedReflection refl;
};

static void fill_reflection_table(ReflectionTable &t) {
    memset(&t, 0, sizeof(t));
    const uint32_t kNone = UINT32_MAX;
    for (NmAirReflTypeNode &n : t.types) n.element_type_idx = kNone;
    t.types[0].data_type = MTLDataTypeFloat;
    t.types[1].data_type = MTLDataTypeArray;
    t.types[1].element_type_idx = 0;
    t.types[1].array_length = 4;
    t.types[1].array_stride = 4;
    t.types[2].data_type = MTLDataTypeStruct; // ToneCurve
    t.types[2].member_start = 0;
    t.types[2].member_count = 2;
    t.types[3].data_type = MTLDataTypeStruct; // GainMapParams
    t.types[3].member_start = 2;
    t.types[3].member_count = 3;
    t.types[3].data_size = 96;
    t.types[4].data_type = MTLDataTypePointer;
    t.types[4].element_type_idx = 3;
    t.types[4].alignment = 16;
    t.types[4].data_size = 96;
    auto member = [&](uint32_t i, const char *name, uint32_t off, MTLDataType dt, uint32_t typeIdx) {
        snprintf(t.members[i].name, sizeof(t.members[i].name), "%s", name);
        t.members[i].offset = off;
        t.members[i].data_type = (uint32_t)dt;
        t.members[i].type_idx = typeIdx;
        t.members[i].argument_index = kNone;
    };
    member(0, "gain", 0, MTLDataTypeFloat, kNone);
    member(1, "headroom", 8, MTLDataTypeFloat2, kNone);
    member(2, "curve", 0, MTLDataTypeStruct, 2);
    member(3, "colorMatrix", 16, MTLDataTypeFloat4x4, kNone);
    member(4, "weights", 80, MTLDataTypeArray, 1);
    auto arg = [&](uint32_t i, const char *name, MTLBindingType type, uint32_t index) -> NmAirReflArgument & {
        NmAirReflArgument &a = t.args[i];
        snprintf(a.name, sizeof(a.name), "%s", name);
        a.type = (uint32_t)type;
        a.index = index;
        a.active = 1;
        a.buffer_type_idx = kNone;
        a.pointer_type_idx = kNone;
        return a;
    };
    NmAirReflArgument &params = arg(0, "params", MTLBindingTypeBuffer, 0);
    params.buffer_alignment = 16;
    params.buffer_data_size = 96;
    params.buffer_data_type = MTLDataTypeStruct;
    params.buffer_type_idx = 3;
    params.pointer_type_idx = 4;
    NmAirReflArgument &tex = arg(1, "gainTex", MTLBindingTypeTexture, 0);
    tex.texture_type = MTLTextureType2D;
    tex.texture_data_type = MTLDataTypeHalf;
    arg(2, "linearSampler", MTLBindingTypeSampler, 0);
    NmAirReflArgument &unused = arg(3, "unusedBuf", MTLBindingTypeBuffer, 1);
    unused.active = 0;
    unused.buffer_alignment = 16;
    unused.buffer_data_size = 16;
    unused.buffer_data_type = MTLDataTypeFloat4;
    NmAirReflArgument &rw = arg(4, "rwOut", MTLBindingTypeBuffer, 2);
    rw.access = MTLBindingAccessReadWrite;
    rw.buffer_alignment = 4;
    rw.buffer_data_size = 4;
    rw.buffer_data_type = MTLDataTypeUInt;
    t.refl.stage = NM_AIR_STAGE_FRAGMENT;
    t.refl.arguments = t.args;
    t.refl.argument_count = 5;
    t.refl.types = t.types;
    t.refl.type_count = 5;
    t.refl.members = t.members;
    t.refl.member_count = 5;
}

static void check_gainmap_bindings(NSArray<id<MTLBinding>> *bindings, const char *where) {
    if (bindings.count != 5u) {
        fprintf(stderr, "FAIL: %s: %lu bindings, expected 5\n", where, (unsigned long)bindings.count);
        std::abort();
    }
    id<MTLBufferBinding> params = (id<MTLBufferBinding>)bindings[0];
    assert([params.name isEqualToString:@"params"] && params.type == MTLBindingTypeBuffer && params.index == 0);
    assert(params.used && params.access == MTLBindingAccessReadOnly);
    assert(params.bufferAlignment == 16 && params.bufferDataSize == 96 && params.bufferDataType == MTLDataTypeStruct);
    MTLStructType *gm = params.bufferStructType;
    assert(gm != nil && gm.members.count == 3);
    assert(params.bufferPointerType.elementStructType == gm && params.bufferPointerType.dataSize == 96);
    MTLStructMember *curve = [gm memberByName:@"curve"];
    assert(curve != nil && curve.offset == 0 && curve.dataType == MTLDataTypeStruct);
    assert(curve.structType.members.count == 2);
    assert([curve.structType memberByName:@"headroom"].offset == 8);
    assert([curve.structType memberByName:@"headroom"].dataType == MTLDataTypeFloat2);
    assert([gm memberByName:@"colorMatrix"].dataType == MTLDataTypeFloat4x4);
    MTLArrayType *weights = [gm memberByName:@"weights"].arrayType;
    assert(weights != nil && weights.arrayLength == 4 && weights.stride == 4 && weights.elementType == MTLDataTypeFloat);
    id<MTLTextureBinding> tex = (id<MTLTextureBinding>)bindings[1];
    assert([tex.name isEqualToString:@"gainTex"] && tex.type == MTLBindingTypeTexture);
    assert(tex.textureType == MTLTextureType2D && tex.textureDataType == MTLDataTypeHalf && !tex.depthTexture);
    assert(bindings[2].type == MTLBindingTypeSampler && [bindings[2].name isEqualToString:@"linearSampler"]);
    assert([bindings[3].name isEqualToString:@"unusedBuf"] && bindings[3].index == 1 && !bindings[3].used);
    id<MTLBufferBinding> rw = (id<MTLBufferBinding>)bindings[4];
    assert(rw.index == 2 && rw.access == MTLBindingAccessReadWrite && rw.bufferDataType == MTLDataTypeUInt);
}

// Pipeline creation with a reflection: out-parameter (cache miss and pipeline-cache hit), the async
// variant, -[MTL*PipelineState reflection] and -[MTLFunction reflectionWithOptions:] report the function's
// AIR argument reflection instead of nil.
static void test_pipeline_reflection_reported(id<MTLDevice> dev) {
    static ReflectionTable table;
    fill_reflection_table(table);
    const MTLPipelineOption opts = MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;

    id<MTLFunction> vs = make_synthetic_ir3_function(dev, @"refl_test_vs", MTLFunctionTypeVertex);
    id<MTLFunction> fs = make_synthetic_ir3_function(dev, @"refl_test_fs", MTLFunctionTypeFragment);
    assert(nm_v2_host_test_install_inspected_reflection(fs, &table.refl));
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError *err = nil;
    MTLRenderPipelineReflection *r1 = nil;
    id<MTLRenderPipelineState> p1 = [dev newRenderPipelineStateWithDescriptor:d options:opts reflection:&r1 error:&err];
    if (!p1) fprintf(stderr, "render pipeline: %s\n", err.localizedDescription.UTF8String);
    assert(p1 != nil);
    if (!r1) {
        fprintf(stderr, "FAIL: render pipeline reflection: out-parameter is nil\n");
        std::abort();
    }
    assert([r1 isKindOfClass:[MTLRenderPipelineReflection class]]);
    assert(r1.vertexBindings.count == 0);
    check_gainmap_bindings(r1.fragmentBindings, "render reflection (miss)");
    MTLRenderPipelineReflection *r2 = nil;
    id<MTLRenderPipelineState> p2 = [dev newRenderPipelineStateWithDescriptor:d options:opts reflection:&r2 error:&err];
    assert(p2 == p1); // served from the pipeline cache
    assert(r2 != nil);
    check_gainmap_bindings(r2.fragmentBindings, "render reflection (cache hit)");
    check_gainmap_bindings(p1.reflection.fragmentBindings, "render pipeline .reflection");

    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block MTLRenderPipelineReflection *asyncRefl = nil;
    [dev newRenderPipelineStateWithDescriptor:d
                                      options:opts
                            completionHandler:^(id<MTLRenderPipelineState> pso, MTLRenderPipelineReflection *r, NSError *e) {
                                (void)e;
                                if (pso) asyncRefl = r;
                                dispatch_semaphore_signal(done);
                            }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    assert(asyncRefl != nil);
    check_gainmap_bindings(asyncRefl.fragmentBindings, "render reflection (async)");

    id<MTLFunction> cs = make_synthetic_ir3_function(dev, @"refl_test_cs", MTLFunctionTypeKernel);
    assert(nm_v2_host_test_install_inspected_reflection(cs, &table.refl));
    MTLComputePipelineReflection *c1 = nil;
    id<MTLComputePipelineState> cp1 = [dev newComputePipelineStateWithFunction:cs options:opts reflection:&c1 error:&err];
    if (!cp1) fprintf(stderr, "compute pipeline: %s\n", err.localizedDescription.UTF8String);
    assert(cp1 != nil && c1 != nil && [c1 isKindOfClass:[MTLComputePipelineReflection class]]);
    check_gainmap_bindings(c1.bindings, "compute reflection (function)");
    MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
    cd.computeFunction = cs;
    MTLComputePipelineReflection *c2 = nil;
    id<MTLComputePipelineState> cp2 = [dev newComputePipelineStateWithDescriptor:cd options:opts reflection:&c2 error:&err];
    assert(cp2 != nil && c2 != nil);
    check_gainmap_bindings(c2.bindings, "compute reflection (descriptor)");
    check_gainmap_bindings(cp1.reflection.bindings, "compute pipeline .reflection");

    id fnRefl = ((id (*)(id, SEL, MTLPipelineOption))objc_msgSend)(fs, sel_registerName("reflectionWithOptions:"), opts);
    assert([fnRefl isKindOfClass:[MTLFunctionReflection class]]);
    check_gainmap_bindings(((MTLFunctionReflection *)fnRefl).bindings, "function reflectionWithOptions:");
    printf("PASS: pipeline and function reflection report AIR argument bindings (miss, cache hit, async)\n");
}
// SkyLight and IconRendering build CoreImage filter kernels with
// -newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:. _MTLDevice's own
// implementation links through its private library builder and hands the resulting Apple MTLFunction to
// -newComputePipelineStateWithFunction:error:, which accepts only this driver's functions. The device must
// link through its own -newLibraryWithImageFilterFunctionsSPI:... and build `ciKernelMain` from that library.
// The library SPI is replaced here by one returning a library with a synthetic `ciKernelMain`, because the
// host build has no AIR compiler and cannot load the CoreImage metallibs.
static id gImageFilterStubLibrary = nil;
static int gImageFilterStubCalls = 0;
static NSArray *gImageFilterStubFunctions = nil;
static const void *gImageFilterStubInfo = nullptr;
static id image_filter_library_stub(id, SEL, NSArray *functions, const void *info, NSError **error)
    __attribute__((ns_returns_retained));
static id image_filter_library_stub(id, SEL, NSArray *functions, const void *info, NSError **error) {
    gImageFilterStubCalls += 1;
    gImageFilterStubFunctions = functions;
    gImageFilterStubInfo = info;
    if (error) *error = nil;
    return gImageFilterStubLibrary;
}

static void test_imagefilter_compute_pipeline_links_through_driver_library(id<MTLDevice> dev) {
    Class libCls = objc_getClass("NMV2Library");
    assert(libCls != Nil);
    id lib = [[libCls alloc] init];
    Ivar devIv = class_getInstanceVariable(libCls, "_device");
    Ivar fnsIv = class_getInstanceVariable(libCls, "_functions");
    assert(devIv != nullptr && fnsIv != nullptr);
    object_setIvar(lib, devIv, dev);
    NSMutableDictionary *fns = [NSMutableDictionary dictionary];
    fns[@"ciKernelMain"] = make_synthetic_ir3_function(dev, @"ciKernelMain", MTLFunctionTypeKernel);
    object_setIvar(lib, fnsIv, fns);

    SEL libSel = sel_registerName("newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:");
    SEL psoSel = sel_registerName("newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:");
    Method libMethod = class_getInstanceMethod(object_getClass(dev), libSel);
    assert(libMethod != nullptr && [dev respondsToSelector:psoSel]);
    IMP savedImp = method_setImplementation(libMethod, (IMP)image_filter_library_stub);

    id<MTLFunction> input = make_synthetic_ir3_function(dev, @"filter_input", MTLFunctionTypeVisible);
    NSArray *inputs = @[input];
    const uint64_t info[3] = {0, 0, 0};
    gImageFilterStubLibrary = lib;
    gImageFilterStubCalls = 0;
    NSError *err = nil;
    id pso = CFBridgingRelease(((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
        dev, psoSel, inputs, info, &err));
    const int linkCalls = gImageFilterStubCalls;
    const BOOL sameInputs = (gImageFilterStubFunctions == inputs) && (gImageFilterStubInfo == info);

    // A linked library without ciKernelMain is an error, not some other function.
    [fns removeAllObjects];
    fns[@"not_the_kernel"] = make_synthetic_ir3_function(dev, @"not_the_kernel", MTLFunctionTypeKernel);
    NSError *missingErr = nil;
    id missingPso = CFBridgingRelease(((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
        dev, psoSel, inputs, info, &missingErr));

    method_setImplementation(libMethod, savedImp);
    gImageFilterStubLibrary = nil;
    gImageFilterStubFunctions = nil;

    if (!pso) {
        fprintf(stderr, "image filter pipeline: nil (library SPI calls=%d) err=%s\n", linkCalls,
                err.localizedDescription.UTF8String ?: "-");
    }
    assert(linkCalls >= 1 && sameInputs);
    assert(pso != nil && err == nil);
    assert([pso conformsToProtocol:@protocol(MTLComputePipelineState)]);
    assert(missingPso == nil && missingErr != nil);
    printf("PASS: image-filter compute pipeline links through the driver's image-filter library\n");
}

// The image filter info array CoreImage passes (MTLImageFilterFunctionInfoSPI: early-out flag, argument count,
// arguments of {type, operand, operand}).
struct TestImageFilterArgument {
    uint64_t type;
    uint64_t operands[2];
};
struct TestImageFilterFunctionInfo {
    bool earlyOut;
    uint64_t argumentCount;
    const TestImageFilterArgument *arguments;
};

// _MTLDevice's image-filter linking reads Apple _MTLFunction internals and raised NSInvalidArgumentException
// (-[NMV2Function bitCodeOffset]) for this driver's functions, taking the client process down. Functions the
// driver cannot link must come back as nil + NSError.
static void test_imagefilter_library_spi_fails_cleanly(id<MTLDevice> dev) {
    id<MTLFunction> a = make_synthetic_ir3_function(dev, @"filter_a", MTLFunctionTypeVisible);
    id<MTLFunction> b = make_synthetic_ir3_function(dev, @"filter_b", MTLFunctionTypeVisible);
    const TestImageFilterArgument argsA[] = {{3, {0, 0}}};
    const TestImageFilterArgument argsB[] = {{5, {0, 0}}, {3, {1, 0}}};
    const TestImageFilterFunctionInfo infos[2] = {{false, 1, argsA}, {false, 2, argsB}};
    const char *const sels[] = {
        "newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:",
        "newLibraryWithCIFilters:imageFilterFunctionInfo:error:",
        "newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:",
    };
    for (const char *selName : sels) {
        NSError *err = nil;
        id out = CFBridgingRelease(((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
            dev, sel_registerName(selName), @[a, b], infos, &err));
        if (out || !err) fprintf(stderr, "%s: out=%p err=%p\n", selName, (__bridge void *)out, (__bridge void *)err);
        assert(out == nil && err != nil);
    }
    printf("PASS: image-filter linking of functions without AIR bitcode fails with an NSError\n");
}

#if !defined(NM_V2_NO_AIR_COMPILER)
// Request 5 end to end (needs the air-to-nir build and the host's MTLCompiler service): two stitchable functions
// compiled from source are linked into ciKernelMain, as CoreImage's legacy filter graphs are.
static void test_imagefilter_request5_links_ci_kernel_main(id<MTLDevice> dev) {
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                    @"[[stitchable]] float4 nm_ci_invert(float4 c) { return float4(1.0f - c.rgb, c.a); }\n"
                    @"[[stitchable]] float4 nm_ci_gain(float4 c, float g) { return float4(c.rgb * g, c.a); }\n";
    NSError *err = nil;
    id<MTLLibrary> srcLib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!srcLib) {
        printf("SKIP: image-filter request 5 (no MSL compiler: %s)\n", err.localizedDescription.UTF8String ?: "-");
        return;
    }
    id<MTLFunction> invert = [srcLib newFunctionWithName:@"nm_ci_invert"];
    id<MTLFunction> gain = [srcLib newFunctionWithName:@"nm_ci_gain"];
    assert(invert != nil && gain != nil);
    // invert(constant 0) feeds gain(previous output, constant 1).
    const TestImageFilterArgument argsInvert[] = {{3, {0, 0}}};
    const TestImageFilterArgument argsGain[] = {{5, {0, 0}}, {3, {1, 0}}};
    const TestImageFilterFunctionInfo infos[2] = {{false, 1, argsInvert}, {false, 2, argsGain}};
    NSError *linkErr = nil;
    id<MTLLibrary> linked = (id<MTLLibrary>)CFBridgingRelease(
        ((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
            dev, sel_registerName("newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:"),
            @[invert, gain], infos, &linkErr));
    if (!linked) fprintf(stderr, "request 5 link: %s\n", linkErr.localizedDescription.UTF8String ?: "-");
    assert(linked != nil && linkErr == nil);
    assert([(id)linked isKindOfClass:objc_getClass("NMV2Library")]);
    id<MTLFunction> kernel = [linked newFunctionWithName:@"ciKernelMain"];
    assert(kernel != nil && kernel.functionType == MTLFunctionTypeKernel);
    printf("PASS: image-filter request 5 links ciKernelMain from this driver's functions\n");
}
#endif


int main() {
    // Keep PASS lines that precede a failing assert(): stdout is a pipe under run_objc_tests.py.
    setvbuf(stdout, nullptr, _IOLBF, 0);
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        assert(dev != nil);
        NMV2_RUN_TEST(test_device_buffer_and_empty_command_buffer, dev);
        NMV2_RUN_TEST(test_base_limits_table, dev);
        NMV2_RUN_TEST(test_framebuffer_read_capability_reported, dev);
        NMV2_RUN_TEST(test_dynamic_attribute_stride_advertised, dev);
        NMV2_RUN_TEST(test_bytes_no_copy_unaligned_and_odd_length, dev);
        NMV2_RUN_TEST(test_tiled_subrect_texture_copy, dev);
        NMV2_RUN_TEST(test_failed_command_buffer_signals_events, dev);
        NMV2_RUN_TEST(test_fragmentless_pipeline_with_color_attachment, dev);
        NMV2_RUN_TEST(test_windowserver_linear_textures_all_geometries, dev);
        NMV2_RUN_TEST(test_protocol_selector_coverage, dev);
        NMV2_RUN_TEST(test_device_capability_answers, dev);
        NMV2_RUN_TEST(test_residency_set_roundtrip, dev);
        NMV2_RUN_TEST(test_protocol_fallback_scalar_only);
        NMV2_RUN_TEST(test_unified_log_errors_and_unsupported_notes_once, dev);
        NMV2_RUN_TEST(test_linked_functions_groups_collection_and_dedup, dev);
        NMV2_RUN_TEST(test_preloaded_and_compile_option_libraries_link, dev);
        NMV2_RUN_TEST(test_library_specialized_function_cache, dev);
        NMV2_RUN_TEST(test_shared_texture_handle_roundtrip, dev);
        NMV2_RUN_TEST(test_bindless_slice_covers_reflected_slots, dev);
        NMV2_RUN_TEST(test_pipeline_reflection_reported, dev);
        NMV2_RUN_TEST(test_imagefilter_compute_pipeline_links_through_driver_library, dev);
        NMV2_RUN_TEST(test_imagefilter_library_spi_fails_cleanly, dev);
#if !defined(NM_V2_NO_AIR_COMPILER)
        NMV2_RUN_TEST(test_imagefilter_request5_links_ci_kernel_main, dev);
#endif
    }
    printf("ALL NMV2 OBJC++ HOST RUNTIME TESTS PASSED\n");
    return 0;
}
