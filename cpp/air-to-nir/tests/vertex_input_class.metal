// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
struct F { float2 value [[attribute(3)]]; };
struct H { half2 value [[attribute(3)]]; };
struct U { uint2 value [[attribute(3)]]; };
struct I { int2 value [[attribute(3)]]; };
vertex float4 float_input_vs(F in [[stage_in]]) { return float4(in.value, 0, 1); }
vertex float4 half_input_vs(H in [[stage_in]]) { return float4(float2(in.value), 0, 1); }
vertex float4 uint_input_vs(U in [[stage_in]]) { return float4(float2(in.value), 0, 1); }
vertex float4 int_input_vs(I in [[stage_in]]) { return float4(float2(in.value), 0, 1); }
