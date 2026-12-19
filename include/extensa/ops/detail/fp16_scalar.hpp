#pragma once

#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace extensa::ops::detail {

EXTENSA_FORCEINLINE uint16_t f32_to_f16_scalar_rn(float v) {
    v = std::clamp(v, -65504.0f, 65504.0f);

    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp =
        static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);

        const uint32_t sig = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t bias =
            (1u << (shift - 1u)) - 1u + ((sig >> shift) & 1u);

        return static_cast<uint16_t>(sign | ((sig + bias) >> shift));
    }

    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }

    const uint32_t rounded =
        (mant + 0xFFFu + ((mant >> 13) & 1u)) >> 13;

    // Addition propagates mantissa overflow into the exponent.
    return static_cast<uint16_t>(
        sign | ((static_cast<uint32_t>(exp) << 10) + rounded));
}

}  // namespace extensa::ops::detail
