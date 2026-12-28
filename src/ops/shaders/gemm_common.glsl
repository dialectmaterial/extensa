// Matrix-matrix kernels compute ROWS x TOKENS outputs per subgroup. Lanes share
// the columns, so weights are read once for all tokens and activations once for
// all rows. sum[row * TOKENS + token] is the part of one lane.
// Built for windows of up to 2, 4 and more tokens.
#ifndef TOKENS
#define TOKENS 8u
#endif
const uint ROWS = TOKENS == 2u ? 16u : 8u;
const uint SUMS = ROWS * TOKENS;
float sum[SUMS];

// Add up the lanes. Each step halves the number of sums that a lane holds, so
// lane l ends with SUMS / 32 totals, from index first_total() on.
#define REDUCE_STEP(MASK, HALF)                                                        \
    {                                                                                  \
        bool upper = (gl_SubgroupInvocationID & MASK) != 0u;                           \
        [[unroll]] for (uint i = 0u; i < HALF; ++i) {                                  \
            float keep = upper ? sum[i + HALF] : sum[i], send = upper ? sum[i] : sum[i + HALF]; \
            sum[i] = keep + subgroupShuffleXor(send, MASK);                            \
        }                                                                              \
    }
void reduce_sums() {
    REDUCE_STEP(1u, SUMS / 2u)
    REDUCE_STEP(2u, SUMS / 4u)
    REDUCE_STEP(4u, SUMS / 8u)
    REDUCE_STEP(8u, SUMS / 16u)
    REDUCE_STEP(16u, SUMS / 32u)
}
uint first_total() { return (bitfieldReverse(gl_SubgroupInvocationID) >> 27) * (SUMS / 32u); }
