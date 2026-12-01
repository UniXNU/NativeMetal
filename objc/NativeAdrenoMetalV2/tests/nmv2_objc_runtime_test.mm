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

#include "NativeMetalV2FFI.h"
#include "pm4_a740/descriptors_a740.h"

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
        NMV2_RUN_TEST(test_bindless_slice_covers_reflected_slots, dev);
    }
    printf("ALL NMV2 OBJC++ HOST RUNTIME TESTS PASSED\n");
    return 0;
}
