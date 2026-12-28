// DFlash2 attention: 16 query heads of 128 values share two key/value heads.
// Keys and values are BF16 in a ring of RING positions.
#include "layer_refs.glsl"
const uint RING = 4096u, WINDOW = 2048u;
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Params {
    uvec4 turn_hi[16];  // RoPE frequencies in turns per token, 64-bit fractions
    uvec4 turn_lo[16];
    vec4 q_gain[32];
    vec4 k_gain[32];
};
layout(push_constant) uniform Push {
    Params params;
    Vec4s q;       // [token, 16, 32]
    Vec4s kv;      // [token, K0/K1/V0/V1, 32]
    Vec4s rotated; // [token, 16, 32]
    UVec2s ring;   // [position, head, K/V, 32]
    Vec4s result;  // [token, 16, 32]
    uint position;
    uint from;     // first position that the ring still holds
    uint first_head;
    float eps;
} pc;
uint ring_row(uint pos, uint head) { return ((pos & (RING - 1u)) * 2u + head) * 64u; }
