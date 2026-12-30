// torch's rules for NaN, written for plain doubles. The laws use these, never std::min / std::max / std::clamp.
//
// WHY THIS FILE EXISTS
// The executor was first written with torch tensors, and torch has its own rules where a value is NaN ("not a number",
// what 0/0 or sqrt(-1) gives): torch.minimum(NaN, 1) is NaN, while std::min(NaN, 1.0) returns NaN or 1.0 depending on
// the ORDER of the arguments (it is written as `b < a ? b : a`, and every comparison with NaN is false). A flight whose
// dynamics break must carry its NaN to the end of the cycle, where the judge sees a non-finite state and ends it as a
// dynamics failure; a std::min that silently swallowed the NaN would fly on with a made-up number.
//
// C++ NOTES FOR THE READER
// - `inline` on a function defined in a header lets every .cpp file that includes the header have its own copy
//   without a "defined twice" link error. It also invites the compiler to paste the body into the caller, which for
//   two-line helpers like these removes the cost of a call.
// - `x != x` is true only for NaN: IEEE 754 says NaN compares unequal to everything, itself included. It is the
//   oldest portable NaN test; `std::isnan(x)` says the same and is used where it reads better.
// - `constexpr` asks the compiler to evaluate an expression at compile time where it can.
#pragma once

#include <cmath>
#include <limits>

namespace autopilot {

inline constexpr double INF = std::numeric_limits<double>::infinity();
inline constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
inline constexpr double PI = 3.141592653589793;  // Python's math.pi, the same double

// torch.minimum / torch.maximum: a NaN on either side gives NaN.
inline double tmin(double a, double b) { return (a != a || a < b) ? a : ((b != b || b < a) ? b : a); }
inline double tmax(double a, double b) { return (a != a || a > b) ? a : ((b != b || b > a) ? b : a); }

// torch.clamp: NaN stays NaN. The default bounds are open, so `tclamp(x, 0.0)` is "at least 0".
inline double tclamp(double x, double low = -INF, double high = INF) {
    return x != x ? x : (x < low ? low : (x > high ? high : x));
}

// The sign as the single-flight Python executor took it: sign(0) is 0, and sign(NaN) is 0 too (both comparisons are
// false). torch.sign(NaN) is NaN; the one place this differs (`Flight::cycle`, the stopping bank) compares two signs,
// where a NaN error has already made the cycle non-finite.
inline double tsign(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }

// Python's float `%`, which torch.remainder follows: the remainder takes the sign of the DIVISOR, so -10 % 360 is 350.
// std::fmod gives -10 (the sign of the dividend), hence the correction. This is CPython's own float_rem, line by line.
inline double tremainder(double x, double m) {
    double mod = std::fmod(x, m);
    if (mod != 0.0) {
        if ((m < 0.0) != (mod < 0.0)) mod += m;  // NaN: both comparisons false, mod stays NaN
    } else {
        mod = std::copysign(0.0, m);
    }
    return mod;
}

// A signed angle in [-180, 180) (`frame.wrap180`).
inline double wrap180(double angle_deg) { return tremainder(angle_deg + 180.0, 360.0) - 180.0; }

// Python's math.radians and math.degrees: one multiplication by the same constant CPython uses.
inline double radians(double deg) { return deg * (PI / 180.0); }
inline double degrees(double rad) { return rad * (180.0 / PI); }

// All values of an array finite (no NaN, no infinity).
template <typename Array>
bool all_finite(const Array& values) {
    for (double v : values)
        if (!std::isfinite(v)) return false;
    return true;
}

}  // namespace autopilot
