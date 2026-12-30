// Numbers as numpy computes them: the masks' one definition of NaN, π, a degree, and of the numpy operations whose
// C++ counterparts differ at NaN, at a tie or at a negative operand (`np.sign`, `np.minimum`, `np.maximum`, `%`).
// The masks were moved here from numpy; a comparison must fall on the side numpy's numbers put it, so every mask
// reads these and none writes its own.
//
// C++ NOTES FOR THE READER
// - `inline` lets a function be defined in a header that several source files include: the linker keeps one copy.
// - `constexpr` makes a constant known at compile time: `PI / 180.0` is computed once, by the compiler, with the
//   same rounding as Python's `math.pi / 180`.
// - `std::numeric_limits<double>::quiet_NaN()` is numpy's `np.nan`; every comparison with it is false, in C++ as in
//   numpy, and the rules rely on that (a level NaN is "no level", a NaN field turns its test off).
// - `std::min(a, b)` and `std::max(a, b)` are not numpy's at NaN: `std::min(1.0, NaN)` is 1, `np.minimum(1, nan)` is
//   NaN. Use `minimum` and `maximum` below.
#pragma once

#include <cmath>
#include <limits>

namespace masks {

// numpy's `np.nan`.
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

// π as Python's `math.pi`.
constexpr double PI = 3.14159265358979323846;

// One degree in radians: `x * DEG` is `np.radians(x)` (numpy multiplies by π / 180).
constexpr double DEG = PI / 180.0;

// numpy's `a % b` for floats: fmod, then b added once where the remainder's sign is not b's (a zero remainder takes
// b's sign).
inline double remainder_like_numpy(double a, double b) {
    double mod = std::fmod(a, b);
    if (mod != 0.0) {
        if ((b < 0.0) != (mod < 0.0)) mod += b;
    } else {
        mod = std::copysign(0.0, b);
    }
    return mod;
}

// `words.wrap180`: (x + 180) % 360 − 180, in [−180, 180).
inline double wrap180(double x) { return remainder_like_numpy(x + 180.0, 360.0) - 180.0; }

// `np.sign`: −1, 0 or 1, NaN for NaN.
inline double sign(double x) {
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return x == 0.0 ? 0.0 : x;
}

// `np.minimum` and `np.maximum`: a NaN in either gives NaN; at a tie, the first.
inline double minimum(double a, double b) { return (a <= b || std::isnan(a)) ? a : b; }
inline double maximum(double a, double b) { return (a >= b || std::isnan(a)) ? a : b; }

}  // namespace masks
