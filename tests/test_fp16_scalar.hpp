#pragma once

#include "extensa/ops/detail/fp16_scalar.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace extensa::tests {

inline bool test_fp16_scalar_rounding() {
    size_t passed = 0;

    auto check = [&](float x, uint16_t expected) {
        const uint16_t actual =
            ops::detail::f32_to_f16_scalar_rn(x);

        if (actual != expected) {
            std::fprintf(stderr,
                "[FAIL] fp16_scalar_rounding: input=%.9g "
                "actual=0x%04X expected=0x%04X\n",
                x,
                static_cast<unsigned>(actual),
                static_cast<unsigned>(expected));
            return false;
        }

        ++passed;
        return true;
    };

    // Original regression, signed zero and saturation.
    if (!check(1.99957883f, 0x4000u) ||
        !check(0.0f, 0x0000u) ||
        !check(-0.0f, 0x8000u) ||
        !check(65504.0f, 0x7BFFu) ||
        !check(-65504.0f, 0xFBFFu) ||
        !check(100000.0f, 0x7BFFu) ||
        !check(-100000.0f, 0xFBFFu)) {
        return false;
    }

    // Decode positive finite FP16 values mathematically.
    auto decode = [](uint32_t h) {
        const uint32_t exp = (h >> 10) & 31u;
        const uint32_t mant = h & 1023u;

        if (exp == 0u)
            return std::ldexp(static_cast<float>(mant), -24);

        return std::ldexp(
            static_cast<float>(1024u + mant),
            static_cast<int>(exp) - 25);
    };

    // Check every adjacent finite FP16 rounding boundary.
    // Test immediately below, exactly at, and above each
    // midpoint, for both positive and negative values.
    for (uint32_t h = 0; h < 0x7BFFu; ++h) {
        const float a = decode(h);
        const float b = decode(h + 1u);
        const float mid = (a + b) * 0.5f;

        const uint16_t lo = static_cast<uint16_t>(h);
        const uint16_t hi = static_cast<uint16_t>(h + 1u);
        const uint16_t tie = (h & 1u) ? hi : lo;

        const float below = std::nextafter(mid, a);
        const float above = std::nextafter(mid, b);

        if (!check(below, lo) ||
            !check(mid, tie) ||
            !check(above, hi) ||
            !check(-below, static_cast<uint16_t>(lo | 0x8000u)) ||
            !check(-mid, static_cast<uint16_t>(tie | 0x8000u)) ||
            !check(-above, static_cast<uint16_t>(hi | 0x8000u))) {
            return false;
        }
    }

    std::printf(
        "[PASS] fp16_scalar_rounding (%zu cases)\n",
        passed);

    return true;
}

}  // namespace extensa::tests
