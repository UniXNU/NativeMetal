// SPDX-License-Identifier: MIT
// nm-a740-vsc-smoke: <1s standalone Metal conformance & stress harness for Adreno 740 HW-VSC + LRZ.
//
// Exercises T1..T7 progressively and prints deterministic 64-bit FNV-1a hashes of the readback
// pixels so HW-VSC=OFF vs HW-VSC=ON (+ VSC_PROMOTE / GMEM_LRZ / PREAMBLE_CONSTS) can be compared
// bit-for-bit on hardware before running multi-minute 3D titles.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/mach_time.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

const char *kVscSmokeMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VsIn {
    float2 pos;
    float z;
    uint tag;
};

struct VsParams {
    float4 scaleBias;
    float4 colorTint;
};

struct VsOut {
    float4 pos [[position]];
    float2 uv;
    float4 col;
};

vertex VsOut vsc_vs(uint vid [[vertex_id]],
                    const device VsIn *verts [[buffer(0)]],
                    constant VsParams &vp [[buffer(1)]]) {
    VsIn v = verts[vid];
    VsOut o;
    o.pos = float4(v.pos * vp.scaleBias.xy + vp.scaleBias.zw, v.z, 1.0);
    o.uv = v.pos * 0.5 + 0.5;
    float t = float(v.tag & 15u) * (1.0 / 15.0);
    o.col = float4(vp.colorTint.r * (0.4 + 0.6 * t),
                   vp.colorTint.g * (1.0 - 0.5 * t),
                   vp.colorTint.b * (0.3 + 0.7 * (1.0 - t)),
                   vp.colorTint.a);
    return o;
}

struct FsParams {
    float4 mul;
    float4 add;
    uint mode;
    uint pad0;
    uint pad1;
    uint pad2;
};

fragment float4 vsc_fs_solid(VsOut in [[stage_in]],
                             constant FsParams &fp [[buffer(0)]]) {
    float4 c = clamp(in.col * fp.mul + fp.add, 0.0, 1.0);
    return float4(c.rgb, 1.0);
}

fragment float4 vsc_fs_tex(VsOut in [[stage_in]],
                           texture2d<float> tex [[texture(0)]],
                           constant FsParams &fp [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    float4 t = tex.sample(s, clamp(in.uv, 0.0, 1.0));
    float4 c = clamp(mix(in.col, t, 0.5) * fp.mul + fp.add, 0.0, 1.0);
    return float4(c.rgb, fp.mul.a);
}

fragment float4 vsc_fs_kill(VsOut in [[stage_in]],
                            constant FsParams &fp [[buffer(0)]]) {
    int ix = int(floor(in.pos.x)) & 7;
    int iy = int(floor(in.pos.y)) & 7;
    if (((ix ^ iy) & 3) == 0) {
        discard_fragment();
    }
    return float4(clamp(in.col.rgb * fp.mul.rgb + fp.add.rgb, 0.0, 1.0), 1.0);
}

struct MrtOut {
    float4 c0 [[color(0)]];
    float4 c1 [[color(1)]];
    float4 c2 [[color(2)]];
};

fragment MrtOut vsc_fs_mrt3(VsOut in [[stage_in]],
                            texture2d<float> tex [[texture(0)]],
                            constant FsParams &fp [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    float4 t = tex.sample(s, clamp(in.uv, 0.0, 1.0));
    MrtOut o;
    o.c0 = float4(clamp(in.col.rgb * fp.mul.rgb + t.rgb * 0.25, 0.0, 1.0), 1.0);
    o.c1 = float4(in.uv, in.pos.z, 1.0);
    o.c2 = float4(clamp(fp.add.rgb + 0.5 * t.bgr, 0.0, 1.0), 1.0);
    return o;
}

fragment float4 vsc_fs_depth_only(VsOut in [[stage_in]]) {
    return float4(in.pos.z, 0.0, 0.0, 1.0);
}

struct VfdIn {
    float2 pos [[attribute(0)]];
    float z [[attribute(1)]];
    uint tag [[attribute(2)]];
};

vertex VsOut vsc_vs_vfd(VfdIn v [[stage_in]],
                        uint iid [[instance_id]],
                        constant VsParams &vp [[buffer(1)]]) {
    VsOut o;
    float2 off = float2(float(iid & 7u) * 0.22 - 0.77, float((iid >> 3u) & 3u) * 0.42 - 0.63);
    o.pos = float4(v.pos * vp.scaleBias.xy + vp.scaleBias.zw + off, v.z, 1.0);
    o.uv = v.pos * 0.5 + 0.5;
    float t = float((v.tag + iid) & 15u) * (1.0 / 15.0);
    o.col = float4(vp.colorTint.r * (0.4 + 0.6 * t),
                   vp.colorTint.g * (1.0 - 0.5 * t),
                   vp.colorTint.b * (0.3 + 0.7 * (1.0 - t)),
                   vp.colorTint.a);
    return o;
}

struct BigUbo {
    float4 entries[2048];
};

vertex VsOut vsc_vs_bindless_ubo(uint vid [[vertex_id]],
                                 const device VsIn *verts [[buffer(0)]],
                                 constant VsParams &vp [[buffer(1)]],
                                 constant BigUbo &ubo [[buffer(2)]],
                                 texture2d<float> vtex [[texture(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    VsIn v = verts[vid];
    uint idx = (v.tag * 17u + vid) & 2047u;
    float4 u = ubo.entries[idx];
    float4 t = vtex.sample(s, clamp(v.pos * 0.5 + 0.5, 0.0, 1.0), level(0));
    VsOut o;
    o.pos = float4(v.pos * vp.scaleBias.xy + vp.scaleBias.zw + u.xy * 0.02, v.z, 1.0);
    o.uv = v.pos * 0.5 + 0.5;
    o.col = clamp(vp.colorTint * 0.5 + t * 0.25 + u * 0.25, 0.0, 1.0);
    return o;
}

kernel void vsc_cs_touch(device float4 *buf [[buffer(0)]],
                         uint gid [[thread_position_in_grid]]) {
    float4 v = buf[gid & 2047u];
    buf[gid & 2047u] = float4(v.y * 0.99 + 0.01, v.z * 0.99 + 0.01, v.x * 0.99 + 0.01, 1.0);
}
)MSL";

struct VsIn {
    float pos[2];
    float z;
    uint32_t tag;
};

struct VsParams {
    float scaleBias[4];
    float colorTint[4];
};

struct FsParams {
    float mul[4];
    float add[4];
    uint32_t mode;
    uint32_t pad[3];
};

double gTickMs = 0.0;
void initClock() {
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    gTickMs = static_cast<double>(tb.numer) / static_cast<double>(tb.denom) / 1e6;
}

uint64_t fnv1a64(const void *data, size_t bytes) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

id<MTLTexture> makeColorTex(id<MTLDevice> dev, NSUInteger w, NSUInteger h,
                            MTLPixelFormat fmt, MTLStorageMode mode) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = mode;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    return [dev newTextureWithDescriptor:td];
}

id<MTLTexture> makeDepthTex(id<MTLDevice> dev, NSUInteger w, NSUInteger h) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget;
    return [dev newTextureWithDescriptor:td];
}

id<MTLTexture> makePatternTex(id<MTLDevice> dev, uint32_t seed) {
    const NSUInteger sz = 64;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:sz
                                                                                 height:sz
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    std::vector<uint8_t> px(sz * sz * 4);
    for (NSUInteger y = 0; y < sz; ++y) {
        for (NSUInteger x = 0; x < sz; ++x) {
            const size_t i = (y * sz + x) * 4;
            px[i + 0] = static_cast<uint8_t>((x * 4u + seed * 37u) & 0xFFu);
            px[i + 1] = static_cast<uint8_t>((y * 4u + seed * 73u) & 0xFFu);
            px[i + 2] = static_cast<uint8_t>(((x ^ y) * 4u + seed * 19u) & 0xFFu);
            px[i + 3] = 255u;
        }
    }
    [tex replaceRegion:MTLRegionMake2D(0, 0, sz, sz) mipmapLevel:0 withBytes:px.data() bytesPerRow:sz * 4];
    return tex;
}

uint64_t readbackHashBGRA8(id<MTLCommandQueue> q, id<MTLTexture> privTex) {
    const NSUInteger w = privTex.width;
    const NSUInteger h = privTex.height;
    const NSUInteger bpr = w * 4;
    id<MTLBuffer> dst = [privTex.device newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:privTex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1)
                 toBuffer:dst
        destinationOffset:0
   destinationBytesPerRow:bpr
 destinationBytesPerImage:bpr * h];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return fnv1a64(dst.contents, bpr * h);
}

void pushTri(std::vector<VsIn> &v, float x0, float y0, float x1, float y1, float x2, float y2,
             float z, uint32_t tag) {
    v.push_back({{x0, y0}, z, tag});
    v.push_back({{x1, y1}, z, tag + 1u});
    v.push_back({{x2, y2}, z, tag + 2u});
}

struct SmokeCtx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLDepthStencilState> dsLessWrite;
    id<MTLDepthStencilState> dsLessReadOnly;
    id<MTLDepthStencilState> dsAlways;
    id<MTLTexture> color0;
    id<MTLTexture> color1;
    id<MTLTexture> color2;
    id<MTLTexture> depth;
    std::vector<id<MTLTexture>> patTex;
    std::vector<id<MTLRenderPipelineState>> multiPsos; // 16 distinct PSOs
    id<MTLRenderPipelineState> psoSolid;
    id<MTLRenderPipelineState> psoTex;
    id<MTLRenderPipelineState> psoKill;
    id<MTLRenderPipelineState> psoDepthOnly;
    id<MTLRenderPipelineState> psoMrt3;
    id<MTLRenderPipelineState> psoVfd;
    id<MTLRenderPipelineState> psoVsBindlessUbo;
    id<MTLComputePipelineState> psoCs;
    id<MTLCommandQueue> queue2;
    id<MTLBuffer> quadVb;
    id<MTLBuffer> denseVb;
    id<MTLBuffer> u32StripIb;
    id<MTLBuffer> bigUbo;
    id<MTLBuffer> oqBuf;
    id<MTLFence> fence;
    NSUInteger width;
    NSUInteger height;
};

id<MTLRenderPipelineState> buildPso(id<MTLDevice> dev, id<MTLLibrary> lib,
                                    NSString *vsName, NSString *fsName,
                                    MTLPixelFormat c0Fmt, bool blend,
                                    MTLColorWriteMask mask,
                                    MTLPixelFormat dsFmt,
                                    bool mrt3 = false) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = [lib newFunctionWithName:vsName];
    d.fragmentFunction = fsName ? [lib newFunctionWithName:fsName] : nil;
    if (c0Fmt != MTLPixelFormatInvalid) {
        d.colorAttachments[0].pixelFormat = c0Fmt;
        d.colorAttachments[0].writeMask = mask;
        d.colorAttachments[0].blendingEnabled = blend;
        if (blend) {
            d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
            d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorZero;
        }
    }
    if (mrt3) {
        d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
        d.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA8Unorm;
    }
    d.depthAttachmentPixelFormat = dsFmt;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!pso) {
        std::fprintf(stderr, "PSO build failed (%s/%s): %s\n",
                     vsName.UTF8String, fsName ? fsName.UTF8String : "null",
                     err ? err.localizedDescription.UTF8String : "unknown");
        std::exit(2);
    }
    return pso;
}

SmokeCtx createCtx(NSUInteger w, NSUInteger h) {
    SmokeCtx c{};
    c.width = w;
    c.height = h;
    c.dev = MTLCreateSystemDefaultDevice();
    if (!c.dev) {
        std::fprintf(stderr, "No Metal device\n");
        std::exit(1);
    }
    c.queue = [c.dev newCommandQueue];
    NSError *err = nil;
    c.lib = [c.dev newLibraryWithSource:[NSString stringWithUTF8String:kVscSmokeMSL] options:nil error:&err];
    if (!c.lib) {
        std::fprintf(stderr, "MSL compile failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
        std::exit(1);
    }
    MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionLessEqual;
    dsd.depthWriteEnabled = YES;
    c.dsLessWrite = [c.dev newDepthStencilStateWithDescriptor:dsd];
    dsd.depthWriteEnabled = NO;
    c.dsLessReadOnly = [c.dev newDepthStencilStateWithDescriptor:dsd];
    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    c.dsAlways = [c.dev newDepthStencilStateWithDescriptor:dsd];

    c.color0 = makeColorTex(c.dev, c.width, c.height, MTLPixelFormatBGRA8Unorm, MTLStorageModePrivate);
    c.color1 = makeColorTex(c.dev, c.width, c.height, MTLPixelFormatRGBA16Float, MTLStorageModePrivate);
    c.color2 = makeColorTex(c.dev, c.width, c.height, MTLPixelFormatRGBA8Unorm, MTLStorageModePrivate);
    c.depth = makeDepthTex(c.dev, c.width, c.height);
    for (uint32_t i = 0; i < 4; ++i) {
        c.patTex.push_back(makePatternTex(c.dev, i + 1u));
    }

    c.psoSolid = buildPso(c.dev, c.lib, @"vsc_vs", @"vsc_fs_solid",
                          MTLPixelFormatBGRA8Unorm, false, MTLColorWriteMaskAll, MTLPixelFormatDepth32Float);
    c.psoTex = buildPso(c.dev, c.lib, @"vsc_vs", @"vsc_fs_tex",
                        MTLPixelFormatBGRA8Unorm, true, MTLColorWriteMaskAll, MTLPixelFormatDepth32Float);
    c.psoKill = buildPso(c.dev, c.lib, @"vsc_vs", @"vsc_fs_kill",
                         MTLPixelFormatBGRA8Unorm, false, MTLColorWriteMaskAll, MTLPixelFormatDepth32Float);
    c.psoDepthOnly = buildPso(c.dev, c.lib, @"vsc_vs", nil,
                              MTLPixelFormatInvalid, false, MTLColorWriteMaskNone, MTLPixelFormatDepth32Float);
    c.psoMrt3 = buildPso(c.dev, c.lib, @"vsc_vs", @"vsc_fs_mrt3",
                         MTLPixelFormatBGRA8Unorm, false, MTLColorWriteMaskAll, MTLPixelFormatDepth32Float, true);

    // VFD PSO with MTLVertexDescriptor (fetch_cnt=1, decode_cnt=3)
    {
        MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
        vd.attributes[0].format = MTLVertexFormatFloat2;
        vd.attributes[0].offset = 0;
        vd.attributes[0].bufferIndex = 0;
        vd.attributes[1].format = MTLVertexFormatFloat;
        vd.attributes[1].offset = 8;
        vd.attributes[1].bufferIndex = 0;
        vd.attributes[2].format = MTLVertexFormatUInt;
        vd.attributes[2].offset = 12;
        vd.attributes[2].bufferIndex = 0;
        vd.layouts[0].stride = sizeof(VsIn);
        vd.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
        MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [c.lib newFunctionWithName:@"vsc_vs_vfd"];
        d.fragmentFunction = [c.lib newFunctionWithName:@"vsc_fs_tex"];
        d.vertexDescriptor = vd;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        NSError *verr = nil;
        c.psoVfd = [c.dev newRenderPipelineStateWithDescriptor:d error:&verr];
        if (!c.psoVfd) { std::fprintf(stderr, "psoVfd failed\n"); std::exit(2); }
    }
    c.psoVsBindlessUbo = buildPso(c.dev, c.lib, @"vsc_vs_bindless_ubo", @"vsc_fs_tex",
                                  MTLPixelFormatBGRA8Unorm, false, MTLColorWriteMaskAll, MTLPixelFormatDepth32Float);
    {
        NSError *cerr = nil;
        c.psoCs = [c.dev newComputePipelineStateWithFunction:[c.lib newFunctionWithName:@"vsc_cs_touch"] error:&cerr];
        if (!c.psoCs) { std::fprintf(stderr, "psoCs failed\n"); std::exit(2); }
        c.queue2 = [c.dev newCommandQueue];
    }

    const MTLColorWriteMask masks[4] = {
        MTLColorWriteMaskAll,
        MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskAlpha,
        MTLColorWriteMaskGreen | MTLColorWriteMaskBlue | MTLColorWriteMaskAlpha,
        MTLColorWriteMaskRed | MTLColorWriteMaskBlue | MTLColorWriteMaskAlpha,
    };
    for (uint32_t i = 0; i < 16; ++i) {
        NSString *fs = (i % 3 == 0) ? @"vsc_fs_solid" : ((i % 3 == 1) ? @"vsc_fs_tex" : @"vsc_fs_kill");
        c.multiPsos.push_back(buildPso(c.dev, c.lib, @"vsc_vs", fs,
                                       MTLPixelFormatBGRA8Unorm, (i & 1u) != 0u,
                                       masks[i & 3u], MTLPixelFormatDepth32Float));
    }

    // Small 1-triangle mesh in [-0.25, 0.25]^2
    std::vector<VsIn> qv;
    pushTri(qv, -0.22f, -0.22f, 0.24f, -0.18f, 0.02f, 0.25f, 0.5f, 1u);
    c.quadVb = [c.dev newBufferWithBytes:qv.data() length:qv.size() * sizeof(VsIn) options:MTLResourceStorageModeShared];

    // Dense 64-triangle strip cluster for T4
    std::vector<VsIn> dv;
    dv.reserve(64 * 3);
    for (uint32_t i = 0; i < 64; ++i) {
        const float cx = -0.85f + static_cast<float>(i % 8u) * 0.24f;
        const float cy = -0.85f + static_cast<float>(i / 8u) * 0.24f;
        const float z = 0.15f + static_cast<float>(i) * 0.01f;
        pushTri(dv, cx, cy, cx + 0.18f, cy + 0.03f, cx + 0.06f, cy + 0.19f, z, i);
    }
    c.denseVb = [c.dev newBufferWithBytes:dv.data() length:dv.size() * sizeof(VsIn) options:MTLResourceStorageModeShared];
    // UINT32 triangle strip with 0xFFFFFFFF primitive restarts
    std::vector<uint32_t> u32Idx;
    for (uint32_t i = 0; i < 16; ++i) {
        u32Idx.push_back(i * 3u);
        u32Idx.push_back(i * 3u + 1u);
        u32Idx.push_back(i * 3u + 2u);
        u32Idx.push_back(0xFFFFFFFFu);
    }
    c.u32StripIb = [c.dev newBufferWithBytes:u32Idx.data() length:u32Idx.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    std::vector<float> uboData(2048 * 4);
    for (size_t i = 0; i < 2048; ++i) {
        uboData[i * 4 + 0] = std::sin(static_cast<float>(i) * 0.13f);
        uboData[i * 4 + 1] = std::cos(static_cast<float>(i) * 0.17f);
        uboData[i * 4 + 2] = 0.5f;
        uboData[i * 4 + 3] = 1.0f;
    }
    c.bigUbo = [c.dev newBufferWithBytes:uboData.data() length:uboData.size() * sizeof(float) options:MTLResourceStorageModeShared];
    c.oqBuf = [c.dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    c.fence = [c.dev newFence];
    return c;
}

MTLRenderPassDescriptor *makeColorDepthPass(SmokeCtx &c, MTLLoadAction dLoad = MTLLoadActionClear,
                                            bool mrt3 = false) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = c.color0;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.05, 0.08, 0.12, 1.0);
    if (mrt3) {
        rp.colorAttachments[1].texture = c.color1;
        rp.colorAttachments[1].loadAction = MTLLoadActionClear;
        rp.colorAttachments[1].storeAction = MTLStoreActionStore;
        rp.colorAttachments[2].texture = c.color2;
        rp.colorAttachments[2].loadAction = MTLLoadActionClear;
        rp.colorAttachments[2].storeAction = MTLStoreActionStore;
    }
    rp.depthAttachment.texture = c.depth;
    rp.depthAttachment.loadAction = dLoad;
    rp.depthAttachment.storeAction = MTLStoreActionStore;
    rp.depthAttachment.clearDepth = 1.0;
    return rp;
}

// T1: Basic 4+ tile scatter + empty regions
uint64_t runT1(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
    [enc setRenderPipelineState:c.psoSolid];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:c.quadVb offset:0 atIndex:0];
    for (uint32_t i = 0; i < 16; ++i) {
        const float ox = -0.75f + static_cast<float>(i % 4u) * 0.50f;
        const float oy = -0.75f + static_cast<float>(i / 4u) * 0.50f;
        VsParams vp{{0.65f, 0.65f, ox, oy}, {0.9f, 0.7f, 0.8f, 1.0f}};
        FsParams fp{{0.8f, 0.9f, 1.0f, 1.0f}, {0.04f * (i & 3u), 0.02f * (i >> 2u), 0.05f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T2: 16 distinct PSOs switching across 64 draws in 1 pass (binning_sds + tile SDS reload)
uint64_t runT2(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:c.quadVb offset:0 atIndex:0];
    for (uint32_t i = 0; i < 64; ++i) {
        [enc setRenderPipelineState:c.multiPsos[i & 15u]];
        [enc setFragmentTexture:c.patTex[i & 3u] atIndex:0];
        const float ox = -0.85f + static_cast<float>(i % 8u) * 0.24f;
        const float oy = -0.85f + static_cast<float>(i / 8u) * 0.24f;
        VsParams vp{{0.55f, 0.55f, ox, oy}, {0.6f + 0.02f * (i & 15u), 0.8f, 0.5f, 0.75f}};
        FsParams fp{{0.9f, 0.85f, 0.95f, 0.65f}, {0.02f * (i & 7u), 0.03f, 0.01f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T3: 100%-culled draws (off-screen or single-corner tile only) interleaved with multi-PSO + UBO + bindless texture swaps
uint64_t runT3(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:c.quadVb offset:0 atIndex:0];
    for (uint32_t i = 0; i < 64; ++i) {
        [enc setRenderPipelineState:c.multiPsos[(i * 3u) & 15u]];
        [enc setFragmentTexture:c.patTex[(i + 1u) & 3u] atIndex:0];
        float ox, oy;
        if ((i & 3u) == 0u) {
            // Completely off-screen -> culled in ALL tiles!
            ox = 3.5f; oy = 3.5f;
        } else if ((i & 3u) == 1u) {
            // Strictly inside top-left corner tile (0,0) -> culled in all tiles k >= 1!
            ox = -0.92f; oy = 0.92f;
        } else if ((i & 3u) == 2u) {
            // Strictly inside bottom-right corner tile -> culled in Tile #0!
            ox = 0.92f; oy = -0.92f;
        } else {
            ox = -0.5f + 0.1f * static_cast<float>(i & 7u);
            oy = -0.4f + 0.1f * static_cast<float>((i >> 3u) & 7u);
        }
        VsParams vp{{0.25f, 0.25f, ox, oy}, {0.9f, 0.4f + 0.03f * (i & 15u), 0.7f, 0.8f}};
        FsParams fp{{1.0f, 0.9f, 0.8f, 0.5f}, {0.01f * i, 0.02f, 0.03f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T4: High-geometry plaza stress (768 draws x 64 triangles = 49,152 tris) -> VSC stream & overflow test
uint64_t runT4(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
    for (uint32_t i = 0; i < 768; ++i) {
        if ((i & 31u) == 0u) {
            [enc setRenderPipelineState:c.multiPsos[(i >> 5u) & 15u]];
            [enc setFragmentTexture:c.patTex[(i >> 5u) & 3u] atIndex:0];
        }
        const float jitter = static_cast<float>(i & 15u) * 0.004f - 0.03f;
        VsParams vp{{0.95f, 0.95f, jitter, -jitter}, {0.7f, 0.6f, 0.9f, 0.85f}};
        FsParams fp{{0.85f, 0.9f, 0.8f, 0.75f}, {0.01f * (i & 7u), 0.01f, 0.02f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T5: Single-pass GMEM+VSC+LRZ (opaque EARLY_Z + discard LATE_Z + depth write toggle)
uint64_t runT5(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
    [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
    // Front opaque occluders (EARLY_Z)
    [enc setRenderPipelineState:c.psoSolid];
    [enc setDepthStencilState:c.dsLessWrite];
    for (uint32_t i = 0; i < 12; ++i) {
        VsParams vp{{0.9f, 0.9f, -0.05f + 0.01f * i, 0.04f - 0.008f * i}, {0.2f + 0.06f * i, 0.7f, 0.4f, 1.0f}};
        FsParams fp{{1.0f, 1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
    }
    // Alpha-cutout discard draws (LATE_Z mid-pass switch)
    [enc setRenderPipelineState:c.psoKill];
    [enc setDepthStencilState:c.dsLessReadOnly];
    for (uint32_t i = 0; i < 12; ++i) {
        VsParams vp{{1.0f, 1.0f, 0.03f - 0.005f * i, -0.03f + 0.005f * i}, {0.9f, 0.3f, 0.8f, 1.0f}};
        FsParams fp{{0.9f, 0.8f, 1.0f, 1.0f}, {0.05f, 0.02f, 0.01f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T6: Cross-pass LRZ (Depth Prepass -> 1024x768 MRT=3 G-Buffer with 24 draws)
uint64_t runT6(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    // Pass 1: Depth Prepass
    {
        MTLRenderPassDescriptor *dp = [MTLRenderPassDescriptor renderPassDescriptor];
        dp.depthAttachment.texture = c.depth;
        dp.depthAttachment.loadAction = MTLLoadActionClear;
        dp.depthAttachment.storeAction = MTLStoreActionStore;
        dp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:dp];
        [enc setRenderPipelineState:c.psoDepthOnly];
        [enc setDepthStencilState:c.dsLessWrite];
        [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
        for (uint32_t i = 0; i < 16; ++i) {
            VsParams vp{{0.9f, 0.9f, -0.04f + 0.006f * i, 0.04f - 0.006f * i}, {1, 1, 1, 1}};
            [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
        }
        [enc endEncoding];
    }
    // Pass 2: MRT=3 G-Buffer reusing Depth (LoadActionLoad)
    {
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c, MTLLoadActionLoad, true)];
        [enc setRenderPipelineState:c.psoMrt3];
        [enc setDepthStencilState:c.dsLessReadOnly];
        [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
        for (uint32_t i = 0; i < 24; ++i) {
            [enc setFragmentTexture:c.patTex[i & 3u] atIndex:0];
            VsParams vp{{0.9f, 0.9f, -0.04f + 0.006f * (i % 16u), 0.04f - 0.006f * (i % 16u)},
                        {0.5f + 0.02f * i, 0.8f - 0.02f * i, 0.6f, 1.0f}};
            FsParams fp{{0.95f, 0.9f, 0.85f, 1.0f}, {0.02f * (i & 3u), 0.03f, 0.04f, 0.0f}, i, {0, 0, 0}};
            [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
            [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
        }
        [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T7: Pipelined multi-submit soak (N iterations without per-iter CPU sync, catching vsc_bo races)
uint64_t runT7(SmokeCtx &c, uint32_t iters) {
    id<MTLCommandBuffer> lastCb = nil;
    for (uint32_t it = 0; it < iters; ++it) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [c.queue commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
            [enc setDepthStencilState:c.dsLessWrite];
            [enc setVertexBuffer:c.quadVb offset:0 atIndex:0];
            const uint32_t draws = 24u;
            for (uint32_t i = 0; i < draws; ++i) {
                [enc setRenderPipelineState:c.multiPsos[(i + it) & 15u]];
                [enc setFragmentTexture:c.patTex[(i + it) & 3u] atIndex:0];
                const float ox = ((i & 3u) == 0u) ? 3.5f : (-0.75f + 0.12f * static_cast<float>(i & 7u));
                const float oy = -0.6f + 0.12f * static_cast<float>((i >> 3u) & 7u);
                VsParams vp{{0.4f, 0.4f, ox, oy}, {0.8f, 0.6f, 0.9f, 0.7f}};
                FsParams fp{{0.9f, 0.9f, 0.9f, 0.6f}, {0.02f * (i & 3u), 0.01f, 0.02f, 0.0f}, i, {0, 0, 0}};
                [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
                [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            [enc endEncoding];
            [cb commit];
            lastCb = cb;
            // Keep max 4 command buffers in flight simultaneously
            if ((it & 3u) == 3u) {
                [cb waitUntilCompleted];
            }
        }
    }
    if (lastCb) [lastCb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T8: VFD vertex attributes + UINT32 indexed + instance_count=32 + triangle strip + prim restart
uint64_t runT8(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
    [enc setRenderPipelineState:c.psoVfd];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
    for (uint32_t i = 0; i < 24; ++i) {
        [enc setFragmentTexture:c.patTex[i & 3u] atIndex:0];
        VsParams vp{{0.35f, 0.35f, -0.05f + 0.005f * i, 0.05f - 0.005f * i}, {0.9f, 0.7f, 0.6f, 1.0f}};
        FsParams fp{{0.9f, 0.9f, 0.9f, 1.0f}, {0.01f * i, 0.02f, 0.01f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
                        indexCount:16 * 4
                         indexType:MTLIndexTypeUInt32
                       indexBuffer:c.u32StripIb
                 indexBufferOffset:0
                     instanceCount:32];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T9: Sub-rect scissor clip + transient depth (DontCare store)
uint64_t runT9(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    MTLRenderPassDescriptor *rp = makeColorDepthPass(c);
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
    MTLScissorRect sc{c.width / 8, c.height / 8, (c.width * 3) / 4, (c.height * 3) / 4};
    [enc setScissorRect:sc];
    for (uint32_t i = 0; i < 32; ++i) {
        [enc setRenderPipelineState:c.multiPsos[i & 15u]];
        [enc setFragmentTexture:c.patTex[i & 3u] atIndex:0];
        VsParams vp{{0.9f, 0.9f, -0.04f + 0.003f * i, 0.04f - 0.003f * i}, {0.8f, 0.9f, 0.7f, 0.8f}};
        FsParams fp{{0.9f, 0.85f, 0.95f, 0.7f}, {0.02f, 0.01f, 0.03f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T10: VS Bindless texture (slot 0) + 32 KiB VS UBO (CP_LOAD_STATE6_GEOM ST6_UBO)
uint64_t runT10(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
    [enc setRenderPipelineState:c.psoVsBindlessUbo];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
    [enc setVertexBuffer:c.bigUbo offset:0 atIndex:2];
    for (uint32_t i = 0; i < 32; ++i) {
        [enc setVertexTexture:c.patTex[i & 3u] atIndex:0];
        [enc setFragmentTexture:c.patTex[(i + 1u) & 3u] atIndex:0];
        VsParams vp{{0.85f, 0.85f, -0.05f + 0.004f * i, 0.05f - 0.004f * i}, {0.7f, 0.8f, 0.9f, 1.0f}};
        FsParams fp{{0.9f, 0.9f, 0.9f, 1.0f}, {0.01f * i, 0.02f, 0.01f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T11: Fused render passes + MTLFence inside pass
uint64_t runT11(SmokeCtx &c) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    {
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
        [enc setRenderPipelineState:c.psoSolid];
        [enc setDepthStencilState:c.dsLessWrite];
        [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
        for (uint32_t i = 0; i < 16; ++i) {
            VsParams vp{{0.8f, 0.8f, -0.04f + 0.005f * i, 0.04f - 0.005f * i}, {0.9f, 0.5f, 0.4f, 1.0f}};
            FsParams fp{{0.9f, 0.9f, 0.9f, 1.0f}, {0.02f, 0.01f, 0.03f, 0.0f}, i, {0, 0, 0}};
            [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
            [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
        }
        [enc updateFence:c.fence afterStages:MTLRenderStageFragment];
        [enc endEncoding];
    }
    {
        MTLRenderPassDescriptor *rp2 = makeColorDepthPass(c, MTLLoadActionLoad);
        rp2.colorAttachments[0].loadAction = MTLLoadActionLoad;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp2];
        [enc waitForFence:c.fence beforeStages:MTLRenderStageVertex];
        [enc setRenderPipelineState:c.psoTex];
        [enc setDepthStencilState:c.dsLessReadOnly];
        [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
        for (uint32_t i = 0; i < 16; ++i) {
            [enc setFragmentTexture:c.patTex[i & 3u] atIndex:0];
            VsParams vp{{0.7f, 0.7f, 0.03f - 0.004f * i, -0.03f + 0.004f * i}, {0.4f, 0.8f, 0.9f, 0.7f}};
            FsParams fp{{0.9f, 0.9f, 0.9f, 0.6f}, {0.01f, 0.02f, 0.01f, 0.0f}, i, {0, 0, 0}};
            [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
            [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
        }
        [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T12: >32 tiles (4096x2048 MRT3 -> >40 tiles, forces pipe_w/pipe_h > 1 and VSC slot > 0!)
uint64_t runT12(SmokeCtx &c) {
    id<MTLTexture> c0 = makeColorTex(c.dev, 4096, 2048, MTLPixelFormatBGRA8Unorm, MTLStorageModePrivate);
    id<MTLTexture> c1 = makeColorTex(c.dev, 4096, 2048, MTLPixelFormatRGBA16Float, MTLStorageModePrivate);
    id<MTLTexture> c2 = makeColorTex(c.dev, 4096, 2048, MTLPixelFormatRGBA8Unorm, MTLStorageModePrivate);
    id<MTLTexture> dp = makeDepthTex(c.dev, 4096, 2048);
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = c0; rp.colorAttachments[0].loadAction = MTLLoadActionClear; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[1].texture = c1; rp.colorAttachments[1].loadAction = MTLLoadActionClear; rp.colorAttachments[1].storeAction = MTLStoreActionStore;
    rp.colorAttachments[2].texture = c2; rp.colorAttachments[2].loadAction = MTLLoadActionClear; rp.colorAttachments[2].storeAction = MTLStoreActionStore;
    rp.depthAttachment.texture = dp; rp.depthAttachment.loadAction = MTLLoadActionClear; rp.depthAttachment.storeAction = MTLStoreActionStore; rp.depthAttachment.clearDepth = 1.0;
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:c.psoMrt3];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
    for (uint32_t i = 0; i < 24; ++i) {
        [enc setFragmentTexture:c.patTex[i & 3u] atIndex:0];
        VsParams vp{{0.95f, 0.95f, -0.04f + 0.004f * i, 0.04f - 0.004f * i}, {0.8f, 0.7f, 0.9f, 1.0f}};
        FsParams fp{{0.9f, 0.9f, 0.9f, 1.0f}, {0.01f * i, 0.02f, 0.03f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c0);
}

// T13: Occlusion Query inside HW-VSC
uint64_t runT13(SmokeCtx &c) {
    std::memset(c.oqBuf.contents, 0, 256);
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    MTLRenderPassDescriptor *rp = makeColorDepthPass(c);
    rp.visibilityResultBuffer = c.oqBuf;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:c.psoSolid];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
    for (uint32_t i = 0; i < 16; ++i) {
        [enc setVisibilityResultMode:(i & 1u) ? MTLVisibilityResultModeBoolean : MTLVisibilityResultModeDisabled
                              offset:(i & 7u) * 8u];
        VsParams vp{{0.85f, 0.85f, -0.04f + 0.005f * i, 0.04f - 0.005f * i}, {0.7f, 0.9f, 0.6f, 1.0f}};
        FsParams fp{{0.9f, 0.9f, 0.9f, 1.0f}, {0.01f * i, 0.02f, 0.01f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    uint64_t h = readbackHashBGRA8(c.queue, c.color0);
    const uint64_t *oq = static_cast<const uint64_t *>(c.oqBuf.contents);
    for (uint32_t i = 0; i < 8; ++i) h ^= (oq[i] ? (1ULL << i) : 0ULL);
    return h;
}

// T14: Deliberate VSC stream overflow (400 draws x 2048 tris = 819,200 tris across all 10 tiles!)
uint64_t runT14(SmokeCtx &c) {
    std::vector<VsIn> huge;
    huge.reserve(2048 * 3);
    for (uint32_t i = 0; i < 2048; ++i) {
        float x = -0.95f + static_cast<float>(i % 64u) * 0.03f;
        float y = -0.95f + static_cast<float>(i / 64u) * 0.06f;
        pushTri(huge, x, y, x + 0.025f, y, x + 0.012f, y + 0.05f, 0.2f + 0.0003f * i, i);
    }
    id<MTLBuffer> hugeVb = [c.dev newBufferWithBytes:huge.data() length:huge.size() * sizeof(VsIn) options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
    [enc setRenderPipelineState:c.psoSolid];
    [enc setDepthStencilState:c.dsLessWrite];
    [enc setVertexBuffer:hugeVb offset:0 atIndex:0];
    for (uint32_t i = 0; i < 400; ++i) {
        VsParams vp{{1.0f, 1.0f, (i & 7u) * 0.001f, ((i >> 3u) & 7u) * 0.001f}, {0.7f, 0.8f, 0.9f, 1.0f}};
        FsParams fp{{0.9f, 0.9f, 0.9f, 1.0f}, {0.01f, 0.01f, 0.01f, 0.0f}, i, {0, 0, 0}};
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:2048 * 3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

// T15: Interleaved Compute <-> HW-VSC <-> Compute <-> MRT3 HW-VSC <-> Blit in ONE CB x 60 frames + 2nd queue!
uint64_t runT15(SmokeCtx &c) {
    id<MTLCommandBuffer> lastCb = nil;
    for (uint32_t it = 0; it < 60; ++it) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [((it & 1u) ? c.queue2 : c.queue) commandBuffer];
            // 1. Compute pass before HW-VSC
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:c.psoCs];
                [ce setBuffer:c.bigUbo offset:0 atIndex:0];
                [ce dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [ce endEncoding];
            }
            // 2. HW-VSC pass #1 (10 tiles, VFD + U32 strip + instancing)
            {
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c)];
                [enc setRenderPipelineState:c.psoVfd];
                [enc setDepthStencilState:c.dsLessWrite];
                [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
                for (uint32_t i = 0; i < 16; ++i) {
                    [enc setFragmentTexture:c.patTex[(i + it) & 3u] atIndex:0];
                    VsParams vp{{0.35f, 0.35f, -0.05f + 0.005f * i, 0.05f - 0.005f * i}, {0.9f, 0.7f, 0.6f, 1.0f}};
                    FsParams fp{{0.9f, 0.9f, 0.9f, 1.0f}, {0.01f * i, 0.02f, 0.01f, 0.0f}, i, {0, 0, 0}};
                    [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
                    [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
                    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
                                    indexCount:16 * 4
                                     indexType:MTLIndexTypeUInt32
                                   indexBuffer:c.u32StripIb
                             indexBufferOffset:0
                                 instanceCount:16];
                }
                [enc endEncoding];
            }
            // 3. Compute pass between two HW-VSC passes
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:c.psoCs];
                [ce setBuffer:c.bigUbo offset:0 atIndex:0];
                [ce dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [ce endEncoding];
            }
            // 4. HW-VSC pass #2 (22 tiles MRT3!)
            {
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makeColorDepthPass(c, MTLLoadActionLoad, true)];
                [enc setRenderPipelineState:c.psoMrt3];
                [enc setDepthStencilState:c.dsLessReadOnly];
                [enc setVertexBuffer:c.denseVb offset:0 atIndex:0];
                for (uint32_t i = 0; i < 16; ++i) {
                    [enc setFragmentTexture:c.patTex[i & 3u] atIndex:0];
                    VsParams vp{{0.9f, 0.9f, -0.04f + 0.005f * i, 0.04f - 0.005f * i}, {0.7f, 0.8f, 0.6f, 1.0f}};
                    FsParams fp{{0.9f, 0.9f, 0.9f, 1.0f}, {0.01f * i, 0.02f, 0.01f, 0.0f}, i, {0, 0, 0}};
                    [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
                    [enc setFragmentBytes:&fp length:sizeof(fp) atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:64 * 3];
                }
                [enc endEncoding];
            }
            // 5. Compute pass after HW-VSC
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:c.psoCs];
                [ce setBuffer:c.bigUbo offset:0 atIndex:0];
                [ce dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [ce endEncoding];
            }
            [cb commit];
            lastCb = cb;
            if ((it & 3u) == 3u) [cb waitUntilCompleted];
        }
    }
    if (lastCb) [lastCb waitUntilCompleted];
    return readbackHashBGRA8(c.queue, c.color0);
}

} // namespace

int main(int argc, const char **argv) {
    @autoreleasepool {
        initClock();
        std::string which = "all";
        uint32_t soakIters = 120u;
        NSUInteger width = 2048u;
        NSUInteger height = 1536u;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--test") == 0 && i + 1 < argc) {
                which = argv[++i];
            } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
                soakIters = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
                if (soakIters < 1u) soakIters = 1u;
            } else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
                width = static_cast<NSUInteger>(std::strtoul(argv[++i], nullptr, 10));
            } else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
                height = static_cast<NSUInteger>(std::strtoul(argv[++i], nullptr, 10));
            }
        }
        SmokeCtx ctx = createCtx(width, height);
        std::printf("DEVICE=%s SIZE=%lux%lu\n", ctx.dev.name.UTF8String,
                    static_cast<unsigned long>(ctx.width), static_cast<unsigned long>(ctx.height));
        auto runOne = [&](const char *name, uint64_t (*fn)(SmokeCtx &)) {
            if (which != "all" && which != name) return;
            const uint64_t t0 = mach_absolute_time();
            const uint64_t h = fn(ctx);
            const double ms = static_cast<double>(mach_absolute_time() - t0) * gTickMs;
            std::printf("%s hash=0x%016llx ms=%.2f\n", name, static_cast<unsigned long long>(h), ms);
            std::fflush(stdout);
        };
        runOne("T1", runT1);
        runOne("T2", runT2);
        runOne("T3", runT3);
        runOne("T4", runT4);
        runOne("T5", runT5);
        runOne("T6", runT6);
        if (which == "all" || which == "T7") {
            const uint64_t t0 = mach_absolute_time();
            const uint64_t h = runT7(ctx, soakIters);
            const double ms = static_cast<double>(mach_absolute_time() - t0) * gTickMs;
            std::printf("T7 hash=0x%016llx iters=%u ms=%.2f\n",
                        static_cast<unsigned long long>(h), soakIters, ms);
            std::fflush(stdout);
        }
        runOne("T8", runT8);
        runOne("T9", runT9);
        runOne("T10", runT10);
        runOne("T11", runT11);
        runOne("T12", runT12);
        runOne("T13", runT13);
        if (which == "T14") {
            runOne("T14", runT14);
        }
        if (which == "T15") {
            runOne("T15", runT15);
        }
        std::printf("ALL_DONE\n");
    }
    return 0;
}
