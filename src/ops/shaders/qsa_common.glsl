// Qwen4-35B-A3B. Each token has 16 interleaved query/gate heads and
// two KV heads. All offsets into floating-point arrays are in vec4 units.
#ifndef LOCAL_SIZE
#define LOCAL_SIZE 32
#endif
layout(local_size_x = LOCAL_SIZE) in;
struct KvRow {
    uint data[64];      // 256 signed bytes
    uint scales[2];     // one binary16 scale per 64 values
};
#ifdef VK_LAYER
#include "layer_refs.glsl"
// Past BUDGET tokens, attention covers the best blocks of four tokens for each
// query plus the last incomplete block, BUDGET tokens at most.
const uint BUDGET = 2048u, BLOCKS = BUDGET / 4u;
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Params {
    uvec4 turn_hi[8];   // RoPE frequencies in turns per token, 64-bit fractions
    uvec4 turn_lo[8];
    vec4 q_gain[64];
    vec4 k_gain[64];
    vec4 index_q_gain[32];
    vec4 index_k_gain[32];
    U32s rope;          // [token, 3]: place of each token of the window on the three RoPE axes
};
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Cache { KvRow v[]; };
layout(push_constant) uniform Push {
    Params params;
    Vec4s query_gate, key, value, result, prepared;
    Cache kv;           // [token, K0/K1/V0/V1] for one layer
    Vec4s index_qk;     // [token, 640]: four index queries, then one index key
    Vec4s index_q;      // [token, 4, 128], normalized and rotated
    Vec4s index_k;      // [block, 128], normalized mean of four keys, rotated
    Vec4s index_tail;   // [3, 128], keys of the incomplete block, then the place of its first token
    F32s scores;        // [token, stride]
    U32s selected;      // [token, BLOCKS], ascending block numbers
    uint position;
    float eps;
    uint batch;
    uint stride;
    uint keep_tail;     // leave index_tail as it is
    uint first;         // token of the window that is token 0 here
} pc;
#define layer_start 0u
#define position pc.position
#define eps pc.eps
#define q_gain pc.params.q_gain
#define k_gain pc.params.k_gain
#define query_gate pc.query_gate.v
#define key pc.key.v
#define value pc.value.v
#define result pc.result.v
#define prepared pc.prepared.v
#define kv pc.kv.v
// Text has the same place on every axis, and an image patch its own row and column.
uvec3 rope_place(uint t) {
    uint i = (pc.first + t) * 3u;
    return uvec3(pc.params.rope.v[i], pc.params.rope.v[i + 1u], pc.params.rope.v[i + 2u]);
}
// The axes take turns along the frequencies. Fixed-point turns wrap exactly, so
// the angle stays accurate at any position.
vec4 rope_angle(uvec3 place, uint i) {
    uint shift = i % 3u;
    uvec4 pos = shift == 0u ? place.xyzx : shift == 1u ? place.yzxy : place.zxyz, carry, low;
    umulExtended(pos, pc.params.turn_lo[i], carry, low);
    return vec4(ivec4(pos * pc.params.turn_hi[i] + carry)) * (6.283185307179586 / 4294967296.0);
}
#else
layout(std430, binding = 0) readonly buffer Input {
    uint layer_start;
    uint position;
    float eps;
    uint reserved;
    vec4 freq[8];
    vec4 q_gain[64];
    vec4 k_gain[64];
    vec4 query_gate[16 * 2048];
    vec4 key[16 * 128];
    vec4 value[16 * 128];
};
layout(std430, binding = 1) buffer Output {
    vec4 result[16 * 1024];
    vec4 prepared[16 * 1024];
};
layout(std430, binding = 2) buffer Cache {
    KvRow kv[];         // [layer, token, K0/K1/V0/V1]
};
uint rope_place(uint t) { return position + t; }
vec4 rope_angle(uint pos, uint i) { return float(pos) * freq[i]; }
#endif
