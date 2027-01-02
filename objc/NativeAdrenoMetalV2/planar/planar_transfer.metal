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

// Packed 10-bit surfaces (CoreVideo 'p4xx'/'pfxx'): a 32-bit word holds three samples from bit 0 up, bits 30 and 31
// are unused. The chroma plane is one row of Cb, Cr, Cb, Cr, ... packed the same way. Both planes are bound as R32Uint.
static uint packed_sample(texture2d<uint, access::read> plane, uint index, uint row) {
    return (plane.read(uint2(index / 3, row)).r >> (10 * (index % 3))) & 0x3ff;
}

static float2 packed_chroma(texture2d<uint, access::read> plane, uint2 at) {
    return float2(packed_sample(plane, at.x * 2, at.y), packed_sample(plane, at.x * 2 + 1, at.y));
}

static float2 packed_chroma_at(texture2d<uint, access::read> plane, constant PlanarTransfer &p, uint2 at) {
    const float2 pos = (float2(at) + 0.5f) / float2(p.subsample) - 0.5f;
    const float2 base = floor(pos);
    const float2 f = pos - base;
    const uint2 lo = uint2(clamp(int2(base), int2(0), int2(p.chromaMax)));
    const uint2 hi = uint2(clamp(int2(base) + 1, int2(0), int2(p.chromaMax)));
    return mix(mix(packed_chroma(plane, lo), packed_chroma(plane, uint2(hi.x, lo.y)), f.x),
               mix(packed_chroma(plane, uint2(lo.x, hi.y)), packed_chroma(plane, hi), f.x), f.y);
}

// 4:2:0 to the 16-bit layout the texture unit samples: luma rows, then rows of interleaved chroma. The low bits repeat
// the high ones, so that value / 65535 equals sample / 1023.
kernel void nm_packed_unpack(texture2d<uint, access::read> luma [[texture(0)]],
                             texture2d<uint, access::read> chroma [[texture(1)]],
                             texture2d<uint, access::write> planes [[texture(2)]],
                             constant PlanarTransfer &p [[buffer(0)]],
                             uint2 at [[thread_position_in_grid]]) {
    if (at.y >= p.size.y) return;
    const uint word = at.x * 3 < p.size.x ? luma.read(at).r : 0;
    const bool hasChroma = at.y <= p.chromaMax.y;
    const uint chromaWord = hasChroma && at.x * 3 < p.size.x ? chroma.read(at).r : 0;
    for (uint i = 0; i < 3; ++i) {
        const uint x = at.x * 3 + i;
        if (x >= p.size.x) return;
        const uint y = (word >> (10 * i)) & 0x3ff;
        planes.write(uint4(y << 6 | y >> 4), uint2(x, at.y));
        if (hasChroma) {
            const uint c = (chromaWord >> (10 * i)) & 0x3ff;
            planes.write(uint4(c << 6 | c >> 4), uint2(x, p.size.y + at.y));
        }
    }
}

// One plane of a packed surface on its own (R10Unorm_PACKED, RG10Unorm_PACKED). `texels` has 16 bits for each sample.
struct PackedPlane {
    uint2 size;
    uint samples; // for each pixel
    uint pad;
};

// One thread for three pixels of a row.
kernel void nm_plane_unpack(texture2d<uint, access::read> plane [[texture(0)]],
                            texture2d<float, access::write> texels [[texture(1)]],
                            constant PackedPlane &p [[buffer(0)]],
                            uint2 at [[thread_position_in_grid]]) {
    if (at.x * 3 >= p.size.x || at.y >= p.size.y) return;
    const uint first = plane.read(uint2(at.x * p.samples, at.y)).r;
    const uint second = p.samples == 2 ? plane.read(uint2(at.x * 2 + 1, at.y)).r : 0;
    const uint s[6] = {first & 0x3ff, (first >> 10) & 0x3ff, (first >> 20) & 0x3ff,
                       second & 0x3ff, (second >> 10) & 0x3ff, (second >> 20) & 0x3ff};
    for (uint i = 0; i < 3; ++i) {
        const uint x = at.x * 3 + i;
        if (x >= p.size.x) return;
        const float4 v = p.samples == 2 ? float4(float(s[i * 2]), float(s[i * 2 + 1]), 0.0f, 0.0f) : float4(float(s[i]));
        texels.write(v / 1023.0f, uint2(x, at.y));
    }
}

// One thread for a word. Samples past the end of the row keep their value.
kernel void nm_plane_pack(texture2d<uint, access::read_write> plane [[texture(0)]],
                          texture2d<float, access::read> texels [[texture(1)]],
                          constant PackedPlane &p [[buffer(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    const uint count = p.size.x * p.samples;
    if (at.x * 3 >= count || at.y >= p.size.y) return;
    uint word = at.x * 3 + 3 > count ? plane.read(at).r : 0;
    for (uint i = 0; i < 3; ++i) {
        const uint sample = at.x * 3 + i;
        if (sample >= count) break;
        const uint x = p.samples == 2 ? sample / 2 : sample;
        const float2 v = texels.read(uint2(x, at.y)).rg;
        const uint q = uint(floor(saturate(p.samples == 2 && (sample & 1) != 0 ? v.g : v.r) * 1023.0f + 0.5f));
        word = (word & ~(0x3ffu << (10 * i))) | q << (10 * i);
    }
    plane.write(uint4(word), at);
}

struct PlanarExpand {
    float4 matrix[3];    // each row takes (Y, Cb, Cr, 1)
    float2 chromaOffset; // of the chroma samples from the centres of their blocks, in chroma samples, negated
    uint samples;        // nm_v2_planar::Samples
    uint decode;         // nm_v2_planar::Decode
};

static float2 expand_chroma(texture2d<uint, access::read> plane, constant PlanarTransfer &p, uint samples, int2 at) {
    const uint2 c = uint2(clamp(at, int2(0), int2(p.chromaMax)));
    return samples == 2 ? packed_chroma(plane, c) : float2(plane.read(c).rg >> p.shift);
}

// Any two-plane layout at full resolution, one texel for each pixel.
kernel void nm_planar_expand(texture2d<uint, access::read> luma [[texture(0)]],
                             texture2d<uint, access::read> chroma [[texture(1)]],
                             texture2d<float, access::write> rgb [[texture(2)]],
                             constant PlanarTransfer &p [[buffer(0)]],
                             constant PlanarExpand &e [[buffer(1)]],
                             uint2 at [[thread_position_in_grid]]) {
    if (any(at >= p.size)) return;
    const float y = e.samples == 2 ? float(packed_sample(luma, at.x, at.y)) : float(luma.read(at).r >> p.shift);
    const float2 pos = (float2(at) + 0.5f) / float2(p.subsample) - 0.5f + e.chromaOffset;
    const float2 base = floor(pos);
    const float2 f = pos - base;
    const int2 lo = int2(base);
    const float2 c = mix(mix(expand_chroma(chroma, p, e.samples, lo), expand_chroma(chroma, p, e.samples, lo + int2(1, 0)), f.x),
                         mix(expand_chroma(chroma, p, e.samples, lo + int2(0, 1)), expand_chroma(chroma, p, e.samples, lo + 1), f.x),
                         f.y);
    const float4 v = float4(float3(y, c) / p.scale, 1.0f);
    float3 color = float3(dot(e.matrix[0], v), dot(e.matrix[1], v), dot(e.matrix[2], v));
    color = e.decode == 2 ? clamp(color, -0.75f, 1.25f) : saturate(color);
    if (e.decode != 0) {
        const float3 a = fabs(color);
        color = sign(color) * select(pow((a + 0.055f) / 1.055f, 2.4f), a / 12.92f, a <= 0.04045f);
    }
    rgb.write(float4(color, 1.0f), at);
}

// One thread stores six pixels of each row in its block: two luma words, and two or four chroma words.
// `before` is only read when `keep` is set, see nm_planar_store_loaded.
static void packed_store(texture2d<float, access::read> rgb, texture2d<uint, access::read_write> luma,
                         texture2d<uint, access::read_write> chroma, texture2d<uint, access::read> before,
                         bool keep, constant PlanarTransfer &p, uint2 block) {
    const uint2 origin = block * uint2(6, p.subsample.y);
    if (any(origin >= p.size)) return;
    const uint pairs = 6 / p.subsample.x;
    uint2 sum[6] = {0, 0, 0, 0, 0, 0};
    bool changed[6] = {!keep, !keep, !keep, !keep, !keep, !keep};
    for (uint y = 0; y < p.subsample.y; ++y) {
        const uint row = min(origin.y + y, p.size.y - 1);
        for (uint w = 0; w < 2; ++w) {
            const uint first = origin.x + w * 3;
            if (first >= p.size.x) break;
            uint word = first + 3 > p.size.x ? luma.read(uint2(first / 3, row)).r : 0;
            for (uint i = 0; i < 3; ++i) {
                const uint2 at = uint2(first + i, row);
                if (at.x >= p.size.x) break;
                const float3 c = saturate(rgb.read(at).rgb) * p.scale;
                const uint3 q = uint3(floor(c + 0.5f));
                word = (word & ~(0x3ffu << (10 * i))) | q.g << (10 * i);
                const uint pair = (w * 3 + i) / p.subsample.x;
                sum[pair] += q.br;
                if (keep && !changed[pair]) changed[pair] = any(fabs(c.br - chroma_at(before, p, at)) > 0.75f);
            }
            luma.write(uint4(word), uint2(first / 3, row));
        }
    }
    const uint count = p.subsample.x * p.subsample.y;
    const uint firstPair = origin.x / p.subsample.x;
    for (uint w = 0; w < pairs * 2 / 3; ++w) {
        const uint2 at = uint2(firstPair * 2 / 3 + w, block.y);
        const uint lastPair = firstPair + (w * 3 + 2) / 2;
        if (firstPair + w * 3 / 2 > p.chromaMax.x) break;
        uint word = lastPair > p.chromaMax.x ? chroma.read(at).r : 0;
        for (uint i = 0; i < 3; ++i) {
            const uint pair = (w * 3 + i) / 2;
            if (firstPair + pair > p.chromaMax.x) break;
            const uint2 value = changed[pair] ? (sum[pair] + count / 2) / count
                                              : before.read(uint2(firstPair + pair, block.y)).rg;
            word = (word & ~(0x3ffu << (10 * i))) | value[(w * 3 + i) & 1] << (10 * i);
        }
        chroma.write(uint4(word), at);
    }
}

kernel void nm_packed_store(texture2d<float, access::read> rgb [[texture(0)]],
                            texture2d<uint, access::read_write> luma [[texture(1)]],
                            texture2d<uint, access::read_write> chroma [[texture(2)]],
                            constant PlanarTransfer &p [[buffer(0)]],
                            uint2 block [[thread_position_in_grid]]) {
    packed_store(rgb, luma, chroma, texture2d<uint, access::read>(), false, p, block);
}

kernel void nm_packed_store_loaded(texture2d<float, access::read> rgb [[texture(0)]],
                                   texture2d<uint, access::read_write> luma [[texture(1)]],
                                   texture2d<uint, access::read_write> chroma [[texture(2)]],
                                   texture2d<uint, access::read> before [[texture(3)]],
                                   constant PlanarTransfer &p [[buffer(0)]],
                                   uint2 block [[thread_position_in_grid]]) {
    packed_store(rgb, luma, chroma, before, true, p, block);
}

kernel void nm_packed_load(texture2d<float, access::write> rgb [[texture(0)]],
                           texture2d<uint, access::read> luma [[texture(1)]],
                           texture2d<uint, access::read> chroma [[texture(2)]],
                           texture2d<uint, access::write> before [[texture(3)]],
                           constant PlanarTransfer &p [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    if (all(at <= p.chromaMax)) before.write(uint4(uint2(packed_chroma(chroma, at)), 0, 0), at);
    if (any(at >= p.size)) return;
    const float2 c = packed_chroma_at(chroma, p, at);
    rgb.write(float4(float3(c.g, float(packed_sample(luma, at.x, at.y)), c.r) / p.scale, 1.0f), at);
}

// An attachment written from the texture that the pass rendered or resolved to: one triangle over the whole target, with the rows
// from the bottom up for yInvert.
struct FlipVertex {
    float4 position [[position]];
};

vertex FlipVertex nm_flip_vertex(uint id [[vertex_id]]) {
    return {float4(id == 1 ? 3.0f : -1.0f, id == 2 ? 3.0f : -1.0f, 0.0f, 1.0f)};
}

fragment float4 nm_flip_fragment(FlipVertex in [[stage_in]], texture2d<float, access::read> source [[texture(0)]]) {
    const uint2 at = uint2(in.position.xy);
    return source.read(uint2(at.x, source.get_height() - 1 - at.y));
}

fragment float4 nm_copy_fragment(FlipVertex in [[stage_in]], texture2d<float, access::read> source [[texture(0)]]) {
    return source.read(uint2(in.position.xy));
}
