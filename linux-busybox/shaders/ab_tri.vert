#version 460
// nm-harness --rpc-bench A/B: NativeMetal's smoke_vs_tri. A fullscreen triangle from the vertex
// index whose two coordinates come in as constants, (3.0, -1.0), the way the Metal shader reads
// them from c1.x: vid 0 -> (-1, -1), vid 1 -> (3, -1), vid 2 -> (-1, 3).
layout(push_constant) uniform PC {
    vec4 imm;
} pc;
void main() {
    float hi = pc.imm.x;
    float lo = pc.imm.y;
    gl_Position = vec4(gl_VertexIndex == 1 ? hi : lo, gl_VertexIndex == 2 ? hi : lo, 0.0, 1.0);
}
