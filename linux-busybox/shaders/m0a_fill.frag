#version 460
// Deterministic alpha-blended layer fill fragment shader for Milestone 0A.
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;
layout(push_constant) uniform PC {
    uint layer_idx;
    uint total_layers;
} pc;
void main() {
    float f = float(pc.layer_idx + 1u) / float(max(pc.total_layers, 1u));
    float r = fract(v_uv.x * 3.0 + f * 0.37);
    float g = fract(v_uv.y * 5.0 + f * 0.61);
    float b = fract((v_uv.x + v_uv.y) * 2.0 + f * 0.19);
    o_color = vec4(r, g, b, 0.25);
}
