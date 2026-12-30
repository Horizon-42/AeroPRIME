// The geometry of a final (header: `masks/primitives/course.hpp`).
//
// C++ NOTES FOR THE READER
// - `const double* f` points at the first of one final's numbers; `f[FAF_M]` reads the number at that place, an
//   `enum` value converting to its integer.
// - `std::optional<T>` holds a T or nothing; `std::nullopt` is the nothing, `if (m)` asks whether it holds one.
// - Floating point: the build uses `-ffp-contract=off`, so `a * b + c` is a multiply then an add, each rounded, as in
//   numpy.

#include "masks/primitives/course.hpp"

#include <algorithm>
#include <cmath>

#include "masks/primitives/numeric.hpp"

namespace masks {

const char* const FINAL_FIELD_NAMES[FINAL_FIELD_COUNT] = {
    "threshold_e", "threshold_n", "along_e",   "along_n",   "faf_m",         "course_width_m", "garp_m",
    "threshold_m", "ocs_origin_m", "ocs_angle", "earth_r_m", "earth_r_ltp_m", "decision_m",
    "da_point_m",  "entry_m",       "missed_m",
};

CourseFrame course_frame(const double* f, double e_m, double n_m) {
    const double de = e_m - f[THRESHOLD_E], dn = n_m - f[THRESHOLD_N];
    return CourseFrame{-(de * f[ALONG_E] + dn * f[ALONG_N]), de * f[ALONG_N] - dn * f[ALONG_E]};
}

double cone_half_width_m(const double* f, double before_m) {
    return f[COURSE_WIDTH_M] * (before_m + f[GARP_M]) / f[GARP_M];
}

Direction relative_direction(const double* f, double relative_deg) {
    const double a = relative_deg * DEG;
    const double c = std::cos(a), s = std::sin(a);
    return Direction{c, s, f[ALONG_E] * c + f[ALONG_N] * s, f[ALONG_N] * c - f[ALONG_E] * s};
}

OnFinal on_final(const double* f, double e_m, double n_m) {
    // Inside the FAF and the LPV cone.
    const CourseFrame p = course_frame(f, e_m, n_m);
    const bool inside = p.before_m >= 0.0 && p.before_m <= f[FAF_M] &&
                        std::abs(p.right_m) <= cone_half_width_m(f, p.before_m);
    return OnFinal{inside, p.before_m};
}

double ocs_m(const double* f, double before_threshold_m) {
    // The W OCS is a flat plane that begins at the threshold's elevation and rises at its angle from its origin
    // (8260.58D 3-4-4 b, d(2)). Formula 3-4-6 gives its elevation over the curved earth abeam a point d before the
    // threshold: (r + LTPelev) cos(angle) / cos((d - origin) / r + angle) - r; the order writes the first angle in
    // degrees, here it is in radians. Between the threshold and the origin it is the threshold's elevation.
    const double run = std::max(before_threshold_m - f[OCS_ORIGIN_M], 0.0);
    const double above_threshold =
        f[EARTH_R_LTP_M] * std::cos(f[OCS_ANGLE]) / std::cos(run / f[EARTH_R_M] + f[OCS_ANGLE]) - f[EARTH_R_LTP_M];
    return f[THRESHOLD_M] + above_threshold;
}

double floor_m(const double* f, double e_m, double n_m) {
    const OnFinal on = on_final(f, e_m, n_m);
    return on.inside ? ocs_m(f, on.before_threshold_m) : NaN;
}

bool stays_inside(const double* f, double relative_deg, double e_m, double n_m, double run_m) {
    const Direction t = relative_direction(f, relative_deg);  // the word's track as a unit vector
    return on_final(f, e_m + run_m * t.e, n_m + run_m * t.n).inside;
}

std::optional<Meeting> meets_course(const double* f, double relative_deg, double e_m, double n_m) {
    if (std::abs(relative_deg) > 90.0) return std::nullopt;
    // The aircraft in the course's axes; the track moves it by (−along, +across) in (before, right) per metre flown.
    const CourseFrame p = course_frame(f, e_m, n_m);
    const Direction t = relative_direction(f, relative_deg);
    if (p.right_m == 0.0 || t.across == 0.0 || (p.right_m > 0.0) == (t.across > 0.0))
        return std::nullopt;  // never closer
    const double run = -p.right_m / t.across;
    const double meet = p.before_m - run * t.along;
    if (meet <= 0.0) return std::nullopt;  // past the threshold: not the final approach course
    return Meeting{meet, run};
}

bool steep_interception(const std::optional<Meeting>& m, double relative_deg, double run_m, double max_deg) {
    return m && m->run_m <= run_m && std::abs(relative_deg) > max_deg;
}

}  // namespace masks
