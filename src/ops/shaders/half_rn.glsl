// Explicit round-to-nearest-even avoids truncating half conversions on AMD.
uint half_rn(float s) {
    uint sign_bit = (floatBitsToUint(s) >> 16) & 0x8000u;
    float mag = abs(s);
    if (mag < exp2(-14.0)) return sign_bit | uint(roundEven(mag * 16777216.0));
    uint bits = floatBitsToUint(mag);
    uint rounded = bits + 0xfffu + ((bits >> 13) & 1u);
    return sign_bit | min((rounded - (112u << 23)) >> 13, 0x7c00u);
}
