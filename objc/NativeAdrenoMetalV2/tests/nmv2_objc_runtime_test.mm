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
        NMV2_RUN_TEST(test_pipeline_reflection_reported, dev);
    }
    printf("ALL NMV2 OBJC++ HOST RUNTIME TESTS PASSED\n");
    return 0;
}
