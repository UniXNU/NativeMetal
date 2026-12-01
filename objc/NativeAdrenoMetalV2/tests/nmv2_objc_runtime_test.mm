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
#import <objc/message.h>
#import <objc/runtime.h>

#include "NativeMetalV2FFI.h"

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
        NMV2_RUN_TEST(test_imagefilter_compute_pipeline_links_through_driver_library, dev);
        NMV2_RUN_TEST(test_imagefilter_library_spi_fails_cleanly, dev);
#if !defined(NM_V2_NO_AIR_COMPILER)
        NMV2_RUN_TEST(test_imagefilter_request5_links_ci_kernel_main, dev);
#endif
    }
    printf("ALL NMV2 OBJC++ HOST RUNTIME TESTS PASSED\n");
    return 0;
}
