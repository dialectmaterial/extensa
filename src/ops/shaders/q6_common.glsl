// Q6Block1024 in fp8_pack.cu. All offsets are in uint32 words.
const uint BLOCK_WORDS = 200u;
const uint HIGH_OFFSET = 128u;
const uint SCALE_OFFSET = 192u;

float decode_scale(uint code) {
    uint e = code >> 3;
    uint m = code & 7u;
    return e == 0u ? float(m) / 512.0 : uintBitsToFloat(((e + 120u) << 23) | (m << 20));
}

// Columns 2j and 2j+1 of a chunk of 16. `low` holds four pairs of 4-bit parts
// and `high` the eight pairs of 2-bit parts. The products are exact.
vec2 q6_pair(uint low, uint high, uint j, float scale) {
    uint lo = (low >> (4u * (j & 3u))) & 0x000f000fu;
    uint hi = (high >> (2u * j)) & 0x00030003u;
    uint pair = lo | (hi << 4);
    return fma(vec2(pair & 255u, (pair >> 16) & 255u), vec2(scale), vec2(-32.0 * scale));
}
