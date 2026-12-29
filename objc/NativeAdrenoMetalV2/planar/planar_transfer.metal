#include <metal_stdlib>
using namespace metal;

// Two-plane colour attachments (MTLPixelFormat RGB8/RGB10_4xx_2P). R carries Cr, G carries Y, B carries Cb.
struct PlanarTransfer {
    uint2 size;      // pixels to transfer
    uint2 subsample; // luma pixels per chroma sample
    uint2 chromaMax; // last chroma sample
    float scale;     // 255 or 1023
    uint shift;      // left shift of a sample in its storage unit
};

// Chroma of one pixel: linear interpolation between chroma samples centred on their blocks.
static float2 chroma_at(texture2d<uint, access::read> chroma, constant PlanarTransfer &p, uint2 at) {
    const float2 pos = (float2(at) + 0.5f) / float2(p.subsample) - 0.5f;
    const float2 base = floor(pos);
    const float2 f = pos - base;
    const uint2 lo = uint2(clamp(int2(base), int2(0), int2(p.chromaMax)));
    const uint2 hi = uint2(clamp(int2(base) + 1, int2(0), int2(p.chromaMax)));
    const float2 a = float2(chroma.read(lo).rg >> p.shift);
    const float2 b = float2(chroma.read(uint2(hi.x, lo.y)).rg >> p.shift);
    const float2 c = float2(chroma.read(uint2(lo.x, hi.y)).rg >> p.shift);
    const float2 d = float2(chroma.read(hi).rg >> p.shift);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Each pixel is quantized on its own; a chroma sample is the rounded mean of its block.
static uint2 store_block(texture2d<float, access::read> rgb, texture2d<uint, access::write> luma,
                         constant PlanarTransfer &p, uint2 origin) {
    uint2 sum = 0;
    for (uint y = 0; y < p.subsample.y; ++y) {
        for (uint x = 0; x < p.subsample.x; ++x) {
            const uint2 at = min(origin + uint2(x, y), p.size - 1);
            const uint3 q = uint3(floor(saturate(rgb.read(at).rgb) * p.scale + 0.5f));
            luma.write(uint4(q.g << p.shift), at);
            sum += q.br;
        }
    }
    const uint count = p.subsample.x * p.subsample.y;
    return ((sum + count / 2) / count) << p.shift;
}

kernel void nm_planar_store(texture2d<float, access::read> rgb [[texture(0)]],
                            texture2d<uint, access::write> luma [[texture(1)]],
                            texture2d<uint, access::write> chroma [[texture(2)]],
                            constant PlanarTransfer &p [[buffer(0)]],
                            uint2 block [[thread_position_in_grid]]) {
    const uint2 origin = block * p.subsample;
    if (any(origin >= p.size)) return;
    chroma.write(uint4(store_block(rgb, luma, p, origin), 0, 0), block);
}

// Store after a load: `before` holds the chroma plane the pass started from. A block whose pixels still have
// their loaded chroma keeps its sample, so repeated passes do not filter the untouched part of the image.
kernel void nm_planar_store_loaded(texture2d<float, access::read> rgb [[texture(0)]],
                                   texture2d<uint, access::write> luma [[texture(1)]],
                                   texture2d<uint, access::write> chroma [[texture(2)]],
                                   texture2d<uint, access::read> before [[texture(3)]],
                                   constant PlanarTransfer &p [[buffer(0)]],
                                   uint2 block [[thread_position_in_grid]]) {
    const uint2 origin = block * p.subsample;
    if (any(origin >= p.size)) return;
    bool changed = false;
    for (uint y = 0; y < p.subsample.y; ++y) {
        for (uint x = 0; x < p.subsample.x; ++x) {
            const uint2 at = min(origin + uint2(x, y), p.size - 1);
            changed = changed || any(fabs(saturate(rgb.read(at).br) * p.scale - chroma_at(before, p, at)) > 0.75f);
        }
    }
    const uint2 stored = store_block(rgb, luma, p, origin);
    chroma.write(uint4(changed ? stored : before.read(block).rg, 0, 0), block);
}

kernel void nm_planar_load(texture2d<float, access::write> rgb [[texture(0)]],
                           texture2d<uint, access::read> luma [[texture(1)]],
                           texture2d<uint, access::read> chroma [[texture(2)]],
                           texture2d<uint, access::write> before [[texture(3)]],
                           constant PlanarTransfer &p [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    if (all(at <= p.chromaMax)) before.write(chroma.read(at), at);
    if (any(at >= p.size)) return;
    const float2 c = chroma_at(chroma, p, at);
    rgb.write(float4(float3(c.g, float(luma.read(at).r >> p.shift), c.r) / p.scale, 1.0f), at);
}
