// Fallbacks for GPUs that lack 32-lane subgroups or 16-bit float arithmetic.
//
// VK_SG64    the device only offers 64-lane subgroups (AMD before RDNA). Every
//            kernel is written for 32 lanes, so each half of a 64-lane subgroup
//            stands for one 32-lane group: reductions are done per half and
//            shuffles stay inside a half.
// VK_NO_FP16 the device has no shaderFloat16. The 16-bit types widen to 32 bits,
//            which is slower but at least as accurate.
#ifndef EXTENSA_COMPAT_GLSL
#define EXTENSA_COMPAT_GLSL
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

#ifdef VK_NO_FP16
#define float16_t float
#define f16vec2 vec2
#define f16vec4 vec4
#define unpackFloat2x16 unpackHalf2x16
#define packFloat2x16 packHalf2x16
#define uint16BitsToFloat16(bits) unpackHalf2x16(uint(bits)).x
#endif

#ifdef VK_SG64
#define SG_HIGH ((gl_SubgroupInvocationID & 32u) != 0u)
#define SG_LANE (gl_SubgroupInvocationID & 31u)
#define SG_GROUP (gl_SubgroupID * 2u + (gl_SubgroupInvocationID >> 5))
#define SG_REDUCE(T, NAME, OP, ID)                                  \
    T NAME(T v) {                                                   \
        bool high = SG_HIGH;                                        \
        T low_part = OP(high ? ID : v), high_part = OP(high ? v : ID); \
        return high ? high_part : low_part;                         \
    }
SG_REDUCE(float, sgAdd, subgroupAdd, 0.0)
SG_REDUCE(vec2, sgAdd, subgroupAdd, vec2(0.0))
SG_REDUCE(vec4, sgAdd, subgroupAdd, vec4(0.0))
SG_REDUCE(uint, sgAdd, subgroupAdd, 0u)
SG_REDUCE(uvec4, sgAdd, subgroupAdd, uvec4(0u))
SG_REDUCE(float, sgMax, subgroupMax, -3.402823466e+38)
SG_REDUCE(vec4, sgMax, subgroupMax, vec4(-3.402823466e+38))
SG_REDUCE(uint, sgMax, subgroupMax, 0u)
SG_REDUCE(float, sgMin, subgroupMin, 3.402823466e+38)
SG_REDUCE(uint, sgMin, subgroupMin, 0xffffffffu)
#undef SG_REDUCE
uint sgExclusiveAdd(uint v) {
    bool high = SG_HIGH;
    uint before = subgroupExclusiveAdd(v), low_total = subgroupAdd(high ? 0u : v);
    return high ? before - low_total : before;
}
bool sgAny(bool v) { return sgAdd(uint(v)) != 0u; }
float sgShuffle(float v, uint lane) { return subgroupShuffle(v, (lane & 31u) | (gl_SubgroupInvocationID & 32u)); }
vec4 sgShuffle(vec4 v, uint lane) { return subgroupShuffle(v, (lane & 31u) | (gl_SubgroupInvocationID & 32u)); }
uint sgShuffle(uint v, uint lane) { return subgroupShuffle(v, (lane & 31u) | (gl_SubgroupInvocationID & 32u)); }
#else
#define SG_LANE gl_SubgroupInvocationID
#define SG_GROUP gl_SubgroupID
#define sgAdd subgroupAdd
#define sgMax subgroupMax
#define sgMin subgroupMin
#define sgExclusiveAdd subgroupExclusiveAdd
#define sgAny subgroupAny
#define sgShuffle subgroupShuffle
#endif
#endif
