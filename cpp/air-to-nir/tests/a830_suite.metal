// SPDX-License-Identifier: MIT
// Source for test_air_a830.cpp. Compile with the Apple Metal compiler for macOS.
#include <metal_stdlib>
using namespace metal;

kernel void a830_compute_fp16_fma(device const half4 *x [[buffer(0)]],
                                  device const half4 *y [[buffer(1)]],
                                  device half4 *out [[buffer(2)]],
                                  uint i [[thread_position_in_grid]]) {
    out[i] = fma(x[i], y[i], half4(0.25h));
}

// Dispatch with 64 threads per group, matching the test's local size override.
kernel void a830_compute_shared_subgroup(device const float *in [[buffer(0)]],
                                         device float *out [[buffer(1)]],
                                         uint i [[thread_position_in_grid]],
                                         uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float partial[64];
    partial[lane] = simd_sum(in[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = partial[63u - lane];
}

struct Lit {
    float4 position [[position]];
    float2 uv;
    uint material_id [[flat]];
};

vertex Lit a830_vertex_lit(device const float4 *positions [[buffer(0)]],
                            uint i [[vertex_id]]) {
    float4 pos = positions[i];
    return {pos, pos.xy * 0.5f + 0.5f, i & 3u};
}

fragment half4 a830_fragment_lit(Lit in [[stage_in]], texture2d<half> tex [[texture(0)]]) {
    constexpr sampler linear_sampler(coord::normalized, address::clamp_to_edge, filter::linear);
    half4 color = tex.sample(linear_sampler, in.uv);
    return color * (half(in.material_id) * 0.125h + 0.5h);
}

// Nonlinear values and a dynamic index keep this table live in optimized AIR.
constant float4 palette[16] = {
    {0.14f, 0.31f, 0.57f, 1}, {0.23f, 0.43f, 0.61f, 1},
    {0.38f, 0.51f, 0.67f, 1}, {0.62f, 0.75f, 0.81f, 1},
    {0.73f, 0.29f, 0.12f, 1}, {0.84f, 0.46f, 0.18f, 1},
    {0.89f, 0.59f, 0.24f, 1}, {0.98f, 0.83f, 0.47f, 1},
    {0.16f, 0.41f, 0.39f, 1}, {0.27f, 0.62f, 0.47f, 1},
    {0.44f, 0.78f, 0.51f, 1}, {0.66f, 0.86f, 0.68f, 1},
    {0.37f, 0.21f, 0.59f, 1}, {0.51f, 0.36f, 0.77f, 1},
    {0.78f, 0.56f, 0.84f, 1}, {0.91f, 0.72f, 0.95f, 1}
};

fragment float4 a830_fragment_const_lut(float4 position [[position]]) {
    return palette[uint(position.x) & 15u];
}

// Larger than the immediate constant budget. Each component is exactly representable.
#define ROW(i) float4((i)*4+1, (i)*4+2, (i)*4+3, (i)*4+4)
#define FOUR(i) ROW(i), ROW((i)+1), ROW((i)+2), ROW((i)+3)
#define BLOCK(i) FOUR(i), FOUR((i)+4), FOUR((i)+8), FOUR((i)+12)
constant float4 large_palette[256] = {
    BLOCK(0), BLOCK(16), BLOCK(32), BLOCK(48),
    BLOCK(64), BLOCK(80), BLOCK(96), BLOCK(112),
    BLOCK(128), BLOCK(144), BLOCK(160), BLOCK(176),
    BLOCK(192), BLOCK(208), BLOCK(224), BLOCK(240)
};
#undef BLOCK
#undef FOUR
#undef ROW

fragment float4 a830_fragment_large_lut(float4 position [[position]]) {
    return large_palette[uint(position.x) & 255u];
}

vertex float4 a830_vs_slot(uint i [[vertex_id]], texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(i,0));
}
fragment float4 a830_fs_slot(float4 p [[position]], texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(p.xy));
}
fragment float4 a830_fs_dynamic(float4 p [[position]], array<texture2d<float, access::read>,4> ts [[texture(0)]]) {
    return ts[uint(p.x)&3u].read(uint2(p.xy));
}
fragment float4 a830_fs_static(float4 p [[position]], array<texture2d<float, access::read>,4> ts [[texture(0)]]) {
    return ts[2].read(uint2(p.xy));
}
