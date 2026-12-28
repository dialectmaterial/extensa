// Qwen4 Gated DeltaNet. Each workgroup is a single 32-lane subgroup.
layout(local_size_x = 32) in;
#ifdef VK_LAYER
// One layer per address, so the layer index is zero.
#include "layer_refs.glsl"
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Params {
    vec4 conv[8192];
    float dt_bias[32];
    float a_negexp[32];
    vec4 gamma[32];
};
layout(push_constant) uniform Push {
    Params params;
    Vec4s qkv, z;
    F32s alpha, beta, y;
    Vec4s history;
    UVec2s recurrent;
    Vec4s prepared;
    Vec2s factors;
    uint batch, flags;
    float eps;
} pc;
#define layer 0u
#define batch pc.batch
#define flags pc.flags
#define eps pc.eps
#define conv pc.params.conv
#define dt_bias pc.params.dt_bias
#define a_negexp pc.params.a_negexp
#define gamma pc.params.gamma
#define qkv pc.qkv.v
#define gate_z pc.z.v
#define alpha pc.alpha.v
#define beta_in pc.beta.v
#define gdn_y pc.y.v
#define history pc.history.v
#define recurrent pc.recurrent.v
#define prepared pc.prepared.v
#define factors pc.factors.v
#else
layout(std430, binding = 0) readonly buffer Input {
    uint layer;
    uint batch;
    // Bit 0 starts from zero, bit 1 commits state and convolution history, bit 2
    // rounds the state after each token. Bit 3 commits the first tokens of an
    // earlier dispatch, whose other results stay as they are.
    uint flags;
    float eps;
    vec4 conv[8192];
    float dt_bias[32];
    float a_negexp[32];
    vec4 gamma[32];
    vec4 qkv[16 * 2048];
    vec4 gate_z[16 * 1024];
    float alpha[16 * 32];
    float beta_in[16 * 32];
};
layout(std430, binding = 1) buffer Output { float gdn_y[]; };
layout(std430, binding = 2) buffer State {
    vec4 history[30 * 3 * 2048];
    uvec2 recurrent[30 * 4096 * 32]; // binary16 [layer, value head, dv, dk]
    vec4 prepared[16 * 2048];        // normalized Q/K, convolved V
    vec2 factors[16 * 32];           // decay, beta
};
#endif
