// Two E2M1 values, from the nibbles at bits 0 and 16. Rebasing the exponent
// maps 0 and 0.5 to 0.5 and 0.75, which min() puts right without subnormals.
f16vec2 decode_e2m1x2(uint w) {
    f16vec2 v = unpackFloat2x16(((w & 0x00070007u) << 9) + 0x38003800u);
    v = min(v, v * float16_t(2.0) - float16_t(1.0));
    return unpackFloat2x16(packFloat2x16(v) | ((w & 0x00080008u) << 12));
}

f16vec4 decode_e2m1x4(uint w) {
    return f16vec4(decode_e2m1x2((w & 0xffu) | ((w & 0xf0u) << 12)), decode_e2m1x2(((w >> 8) & 0xffu) | ((w & 0xf000u) << 4)));
}

// Spelled out so that every use rounds alike, wherever the compiler puts it.
float dot8(f16vec4 wa, f16vec4 wb, f16vec4 xa, f16vec4 xb) {
    precise f16vec2 s = wa.xy * xa.xy;
    s = fma(wa.zw, xa.zw, s);
    s = fma(wb.xy, xb.xy, s);
    s = fma(wb.zw, xb.zw, s);
    precise float16_t total = s.x + s.y;
    return float(total);
}

float decode_ue4m3(uint b) {
    uint e = (b >> 3) & 15u;
    uint m = b & 7u;
    if (e == 0u) return float(m) * (1.0 / 512.0);
    if (e == 15u && m == 7u) return 0.0;
    return uintBitsToFloat(((e + 120u) << 23) | (m << 20));
}

// A hidden value of an expert is the product of two sums, so it can be large:
// 17,350 seen in layer 32. Times weights of up to 6, the FP16 sums of dot8 would
// pass 65,504. They get it 64 times smaller, and down_proj makes up for it.
const float HIDDEN_DOWN = 1.0 / 64.0, HIDDEN_UP = 64.0;
float store_hidden(float v) { return clamp(v, -65504.0, 65504.0) * HIDDEN_DOWN; }

// Written by moe_plan. A pair is token * 8 + rank.
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Plan {
    uvec4 up_groups, down_groups;  // indirect dispatch sizes
    uvec2 experts[256];            // address of each distinct expert
    uint first[256], count[256];   // its range in pairs
    uint pairs[];
};
