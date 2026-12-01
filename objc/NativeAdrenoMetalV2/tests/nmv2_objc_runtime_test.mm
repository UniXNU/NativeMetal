// SPDX-License-Identifier: MIT
// Host ObjC++ runtime tests for NativeAdrenoMetalV2.
//
// Built and run by `tools/run_objc_tests.py`: NativeAdrenoMetalV2.mm is compiled with
// `-DNM_V2_HOST_TEST=1 -DNM_V2_NO_AIR_COMPILER=1` and linked against `native-metal-v2-ffi` built with
// `--features host-mock` (Rust `MockXnuTransport`, NOP-IB submits) plus the pm4-a740 sources, so the
// whole ObjC++ runtime -- device, resources, encoders, command buffers, events -- runs on a host Mac
// without the Adreno kernel extension. Nothing executes on a GPU: tests check API behaviour, object
// state and command-buffer status, not rendered pixels.
//
// Add a test: write `static void test_<name>(id<MTLDevice> dev)`, abort (assert / std::abort) on failure,
// print one `PASS:` line on success, and add it to main() with NMV2_RUN_TEST.
// `NMV2_OBJC_TEST_FILTER=<substring>` runs only the tests whose function name contains <substring>.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <os/lock.h>
#include <pthread.h>

#include "NativeMetalV2FFI.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <atomic>
#include <string>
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

// Host micro-benchmarks: `NMV2_OBJC_BENCH=1` makes the tests that have one print timings. They never
// assert on time, only on the results of the calls they time.
static bool nmv2_bench_enabled(void) {
    const char *b = getenv("NMV2_OBJC_BENCH");
    return b != nullptr && b[0] == '1';
}
static uint64_t nmv2_now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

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


// A device whose submit, completion and handler work runs on real-time executor threads, as in WindowServer.
static id<MTLDevice> realtime_executor_device(void) {
    static id<MTLDevice> sDev = nil;
    if (!sDev) {
        const char *prev = getenv("NM_V2_REALTIME_EXECUTORS");
        std::string saved = prev ? prev : "";
        setenv("NM_V2_REALTIME_EXECUTORS", "1", 1);
        sDev = nm_v2_create_host_test_device();
        if (prev) setenv("NM_V2_REALTIME_EXECUTORS", saved.c_str(), 1); else unsetenv("NM_V2_REALTIME_EXECUTORS");
        assert(sDev != nil);
    }
    return sDev;
}

static id<MTLCommandBuffer> commit_one_fill(id<MTLCommandQueue> q, id<MTLBuffer> buf) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:buf range:NSMakeRange(0, 256) value:7];
    [bl endEncoding];
    [cb commit];
    return cb;
}

// With real-time executors the queue's submit drain, the device's completion work and the queue's handler
// delivery run on dedicated threads instead of dispatch queues; ordering and waits must not change.
static void test_realtime_executors_keep_queue_semantics(id<MTLDevice>) {
    id<MTLDevice> dev = realtime_executor_device();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    assert(q != nil && buf != nil);

    // Scheduled handlers run before completed handlers, both in commit order.
    __block os_unfair_lock orderLock = OS_UNFAIR_LOCK_INIT;
    __block std::vector<int> scheduledOrder, completedOrder;
    id<MTLCommandBuffer> last = nil;
    for (int i = 0; i < 64; ++i) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl fillBuffer:buf range:NSMakeRange(0, 256) value:(uint8_t)i];
        [bl endEncoding];
        [cb addScheduledHandler:^(id<MTLCommandBuffer>) {
            os_unfair_lock_lock(&orderLock);
            scheduledOrder.push_back(i);
            os_unfair_lock_unlock(&orderLock);
        }];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            assert(done.status == MTLCommandBufferStatusCompleted);
            char name[64] = {};
            pthread_getname_np(pthread_self(), name, sizeof(name));
            assert(strstr(name, "rt-callback") != nullptr);
            os_unfair_lock_lock(&orderLock);
            assert(scheduledOrder.size() > completedOrder.size());
            completedOrder.push_back(i);
            os_unfair_lock_unlock(&orderLock);
        }];
        [cb commit];
        last = cb;
    }
    [last waitUntilCompleted];
    os_unfair_lock_lock(&orderLock);
    assert(scheduledOrder.size() == 64 && completedOrder.size() == 64);
    for (int i = 0; i < 64; ++i) assert(scheduledOrder[(size_t)i] == i && completedOrder[(size_t)i] == i);
    os_unfair_lock_unlock(&orderLock);

    // A command buffer that waits on an event is submitted by the queue's submit executor, not inline;
    // the one committed behind it stays behind it.
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLCommandBuffer> waiting = [q commandBuffer];
    [waiting encodeWaitForEvent:ev value:1];
    id<MTLBlitCommandEncoder> wbl = [waiting blitCommandEncoder];
    [wbl fillBuffer:buf range:NSMakeRange(0, 256) value:1];
    [wbl endEncoding];
    [waiting commit];
    id<MTLCommandBuffer> behind = commit_one_fill(q, buf);
    __block BOOL scheduledFromOtherThread = NO;
    dispatch_semaphore_t otherDone = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
        [behind waitUntilScheduled];
        scheduledFromOtherThread = YES;
        dispatch_semaphore_signal(otherDone);
    });
    usleep(20000);
    assert(waiting.status == MTLCommandBufferStatusCommitted && behind.status == MTLCommandBufferStatusCommitted);
    assert(!scheduledFromOtherThread);
    ev.signaledValue = 1;
    [behind waitUntilCompleted];
    dispatch_semaphore_wait(otherDone, DISPATCH_TIME_FOREVER);
    assert(waiting.status == MTLCommandBufferStatusCompleted && behind.status == MTLCommandBufferStatusCompleted);

    // Queues come and go; their executor threads exit with them.
    for (int i = 0; i < 32; ++i) {
        @autoreleasepool {
            id<MTLCommandQueue> tmp = [dev newCommandQueue];
            [commit_one_fill(tmp, buf) waitUntilCompleted];
        }
    }
    printf("PASS: real-time executors keep submit, handler and completion ordering and waits\n");
}

// Run on a thread with a Mach time-constraint policy (like WindowServer's compositor), with twice as many
// QOS_CLASS_USER_INTERACTIVE threads as CPUs spinning: time from commit to waitUntilCompleted returning, and
// from commit to the completed handler running, on the default (dispatch) device and the real-time one.
static void bench_realtime_waiter_under_cpu_contention(id<MTLDevice> dispatchDev) {
    if (!nmv2_bench_enabled()) return;
    struct Stats { double p50, p99, max; };
    auto stats = [](std::vector<double> v) -> Stats {
        std::sort(v.begin(), v.end());
        return {v[v.size() / 2], v[(v.size() * 99) / 100], v.back()};
    };
    struct Ctx {
        id<MTLDevice> dev;
        std::vector<double> waitUs, handlerUs;
    };
    auto runMeasured = [](Ctx *ctx) {
        pthread_t th;
        pthread_create(&th, nullptr, [](void *arg) -> void * {
            Ctx *c = (Ctx *)arg;
            mach_timebase_info_data_t tb;
            mach_timebase_info(&tb);
            auto absFromNs = [&](uint64_t ns) { return (uint32_t)(ns * tb.denom / tb.numer); };
            thread_time_constraint_policy_data_t tc{};
            tc.period = absFromNs(16666667);
            tc.computation = absFromNs(2000000);
            tc.constraint = absFromNs(16666667);
            tc.preemptible = TRUE;
            const kern_return_t kr = thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
                                                       (thread_policy_t)&tc, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
            assert(kr == KERN_SUCCESS);
            id<MTLCommandQueue> q = [c->dev newCommandQueue];
            id<MTLBuffer> buf = [c->dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
            for (int i = 0; i < 330; ++i) {
                @autoreleasepool {
                    __block std::atomic<uint64_t> handlerAt{0};
                    std::atomic<uint64_t> *handlerAtPtr = &handlerAt;
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl fillBuffer:buf range:NSMakeRange(0, 256) value:7];
                    [bl endEncoding];
                    [cb addCompletedHandler:^(id<MTLCommandBuffer>) { handlerAtPtr->store(nmv2_now_ns()); }];
                    const uint64_t t0 = nmv2_now_ns();
                    [cb commit];
                    [cb waitUntilCompleted];
                    const uint64_t t1 = nmv2_now_ns();
                    assert(cb.status == MTLCommandBufferStatusCompleted);
                    if (i >= 30) {
                        c->waitUs.push_back((double)(t1 - t0) / 1000.0);
                        c->handlerUs.push_back((double)(handlerAt.load() - t0) / 1000.0);
                    }
                }
                usleep(2000);
            }
            return nullptr;
        }, ctx);
        pthread_join(th, nullptr);
    };

    static std::atomic<bool> spin{false};
    const int nSpinners = 2 * (int)[[NSProcessInfo processInfo] activeProcessorCount];
    std::vector<pthread_t> spinners((size_t)nSpinners);
    auto startSpinners = [&]() {
        spin.store(true);
        for (auto &t : spinners) {
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
            pthread_create(&t, &attr, [](void *) -> void * {
                volatile uint64_t x = 0;
                while (spin.load(std::memory_order_relaxed)) x = x + 1;
                return nullptr;
            }, nullptr);
            pthread_attr_destroy(&attr);
        }
    };
    auto stopSpinners = [&]() {
        spin.store(false);
        for (auto &t : spinners) pthread_join(t, nullptr);
    };

    const char *names[2] = {"dispatch queues", "real-time executors"};
    id<MTLDevice> devs[2] = {dispatchDev, realtime_executor_device()};
    for (int round = 0; round < 2; ++round) {
        for (int d = 0; d < 2; ++d) {
            Ctx ctx{devs[d], {}, {}};
            startSpinners();
            runMeasured(&ctx);
            stopSpinners();
            const Stats w = stats(ctx.waitUs), h = stats(ctx.handlerUs);
            printf("BENCH: %-19s %d UI-QoS spinners: commit->waitUntilCompleted p50 %.0f us p99 %.0f us max %.0f us; "
                   "commit->completed handler p50 %.0f us p99 %.0f us max %.0f us\n",
                   names[d], nSpinners, w.p50, w.p99, w.max, h.p50, h.p99, h.max);
        }
    }
}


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
        NMV2_RUN_TEST(test_realtime_executors_keep_queue_semantics, dev);
        NMV2_RUN_TEST(bench_realtime_waiter_under_cpu_contention, dev);
    }
    printf("ALL NMV2 OBJC++ HOST RUNTIME TESTS PASSED\n");
    return 0;
}
