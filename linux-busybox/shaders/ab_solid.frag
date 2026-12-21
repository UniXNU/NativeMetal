#version 460
// nm-harness --rpc-bench A/B: NativeMetal's smoke_fs_red / _green / _yellow, one pipeline each
// (specialization constant 0 = 0, 1, 2).
layout(constant_id = 0) const int COLOR = 0;
layout(location = 0) out vec4 o_color;
void main() {
    o_color = COLOR == 0 ? vec4(1.0, 0.0, 0.0, 1.0)
            : COLOR == 1 ? vec4(0.0, 1.0, 0.0, 1.0)
                         : vec4(1.0, 1.0, 0.0, 1.0);
}
