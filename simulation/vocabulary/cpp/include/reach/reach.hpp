// The vertical reach of one step: the one model of how a path angle turns and what height it reaches, the stop point,
// and the angle law with the angles an angle class may say (design
// notes/two_tier4_offset_stage_b_handover.zh.md §2.2–§2.4). Header only: the masks' module (`_masks_cpp`: the reach
// interval [L, U] the grammar and the speaker read; `vocabulary.reach`, which the closed-loop corrector reads) and the
// executor's module (`_executor_cpp`: the altitude law, `laws.cpp`) include this one file.
//
// THE MODEL. From the path angle flown now, the path angle turns to the angle wanted at the largest rate the normal
// acceleration allows, a / V (V the ground speed; a = 0: at once), then holds it; the height falls by the ground run
// times the tangent of the path angle (descending positive). The executor's other lags (its one-cycle ramp, the load
// factor's lag) are left out: the readouts measure them at each due row.
//
// C++ NOTES FOR THE READER
// - `inline` lets a function be defined in a header that several files include (one definition for the linker).
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace reach {

inline constexpr double DEG = 0.017453292519943295;  // pi / 180
// The bisection of `solve_angle_deg` halves its bracket this often: below 1e-15 deg for a 25-deg bracket.
inline constexpr int HALVINGS = 60;

// The height after `seconds` of flying the path angle `angle_deg` from the path angle `path_angle_deg` (both
// descending positive, degrees) at the ground speed `ground_speed_mps`, from `height_m` (THE MODEL).
inline double reached_height_m(double height_m, double ground_speed_mps, double path_angle_deg, double angle_deg,
                               double seconds, double normal_accel_max_mps2) {
    const double speed = ground_speed_mps;
    const double start = path_angle_deg * DEG, end = angle_deg * DEG;
    const double rate = normal_accel_max_mps2 > 0.0 ? normal_accel_max_mps2 / speed
                                                    : std::numeric_limits<double>::infinity();
    const double turning = std::min(std::fabs(end - start) / rate, seconds);
    const double turned = turning > 0.0 ? start + std::copysign(rate * turning, end - start) : end;
    double dropped = 0.0;
    if (turning > 0.0) {
        // the integral of tan over the turn: (ln cos(start) - ln cos(turned)) / slope
        const double slope = (turned - start) / turning;
        dropped = (std::log(std::cos(start)) - std::log(std::cos(turned))) / slope;
    }
    return height_m - speed * (dropped + (seconds - turning) * std::tan(turned));
}

// The angles one step may end at (descending positive, degrees): turned from `path_angle_deg` by at most what the
// normal acceleration turns in `seconds`, and within [lowest, steepest] (a climb negative); the ends win where the two
// do not meet (a path angle flown beyond an end).
struct Angles {
    double lowest, steepest;
};
inline Angles step_angles_deg(double ground_speed_mps, double path_angle_deg, double seconds,
                              double normal_accel_max_mps2, double lowest_deg, double steepest_deg) {
    const double turn = normal_accel_max_mps2 > 0.0 ? normal_accel_max_mps2 / ground_speed_mps * seconds / DEG
                                                    : std::numeric_limits<double>::infinity();
    const double low = std::min(std::max(path_angle_deg - turn, lowest_deg), steepest_deg);
    const double high = std::max(std::min(path_angle_deg + turn, steepest_deg), lowest_deg);
    return Angles{low, high};
}

// The heights one step can reach, [lower, upper] above the same datum as `height_m`: the steepest and the lowest of
// `step_angles_deg` flown for `seconds` (the model is monotone in the angle).
struct Interval {
    double lower, upper;
};
inline Interval reach_m(double height_m, double ground_speed_mps, double path_angle_deg, double seconds,
                        double normal_accel_max_mps2, double lowest_deg, double steepest_deg) {
    const Angles a = step_angles_deg(ground_speed_mps, path_angle_deg, seconds, normal_accel_max_mps2, lowest_deg,
                                     steepest_deg);
    return Interval{
        reached_height_m(height_m, ground_speed_mps, path_angle_deg, a.steepest, seconds, normal_accel_max_mps2),
        reached_height_m(height_m, ground_speed_mps, path_angle_deg, a.lowest, seconds, normal_accel_max_mps2)};
}

// The angle of `step_angles_deg` whose step reaches `target_m` in `seconds` (bisection: the reached height falls as the
// angle steepens); the nearer end where the target lies beyond the reach.
inline double solve_angle_deg(double height_m, double ground_speed_mps, double path_angle_deg, double target_m,
                              double seconds, double normal_accel_max_mps2, double lowest_deg, double steepest_deg) {
    const Angles a = step_angles_deg(ground_speed_mps, path_angle_deg, seconds, normal_accel_max_mps2, lowest_deg,
                                     steepest_deg);
    double low = a.lowest, high = a.steepest;  // reached(low) >= reached(high)
    for (int k = 0; k < HALVINGS; ++k) {
        const double middle = 0.5 * (low + high);
        if (reached_height_m(height_m, ground_speed_mps, path_angle_deg, middle, seconds, normal_accel_max_mps2) >
            target_m)
            low = middle;   // still above the target: steeper
        else
            high = middle;
    }
    return 0.5 * (low + high);
}

// THE STOP POINT (notes/two_tier4_offset_stage_b_handover.zh.md §2.4): the height where an aircraft at `height_m` on
// `path_angle_deg` ends if it levels off now, its path angle turned to 0 at a / V (THE MODEL). a = 0: where it is.
inline double stop_height_m(double height_m, double ground_speed_mps, double path_angle_deg,
                            double normal_accel_max_mps2) {
    if (!(normal_accel_max_mps2 > 0.0)) return height_m;
    const double seconds = std::fabs(path_angle_deg) * DEG * ground_speed_mps / normal_accel_max_mps2;
    return reached_height_m(height_m, ground_speed_mps, path_angle_deg, 0.0, seconds, normal_accel_max_mps2);
}

// THE ANGLE LAW (handover §2.2, the user 2026-12-07: an angle word's change spread over the step after it is heard).
// From the path angle flown when the word is heard, `path_angle_deg`, the path angle goes linearly to the angle said,
// `angle_deg`, over `seconds` (the step), then holds it. Within the step's angles (`step_angles_deg`) the ramp turns
// no faster than a / V. The height after the ramp: `ramp_height_m`; the lowest and the highest height on the ramp
// and after it, levelled off at its end (THE STOP POINT): `ramp_extremes_m`.

// The height after the ramp of `seconds` from `path_angle_deg` to `angle_deg` (descending positive, degrees) at the
// ground speed `ground_speed_mps`, from `height_m`: the integral of tan over a linear ramp, (ln cos a − ln cos b) / slope.
inline double ramp_height_m(double height_m, double ground_speed_mps, double path_angle_deg, double angle_deg,
                            double seconds) {
    const double start = path_angle_deg * DEG, end = angle_deg * DEG;
    // below this the two ends are one angle (the slope's division would lose every digit)
    constexpr double SAME_RAD = 1e-12;
    if (std::fabs(end - start) < SAME_RAD) return height_m - ground_speed_mps * seconds * std::tan(0.5 * (start + end));
    const double slope = (end - start) / seconds;
    return height_m - ground_speed_mps * (std::log(std::cos(start)) - std::log(std::cos(end))) / slope;
}

// The lowest and the highest height the ramp (`ramp_height_m`) and the level-off at its end (`stop_height_m`) lead to,
// the start left out (the aircraft is there already): the end, the stop point after it, and where the ramp crosses
// level (a ramp from a climb into a descent peaks there, one the other way bottoms out there). Both fall as
// `angle_deg` steepens (every height of the ramp lower).
inline Interval ramp_extremes_m(double height_m, double ground_speed_mps, double path_angle_deg, double angle_deg,
                                double seconds, double normal_accel_max_mps2) {
    const double end = ramp_height_m(height_m, ground_speed_mps, path_angle_deg, angle_deg, seconds);
    const double stop = stop_height_m(end, ground_speed_mps, angle_deg, normal_accel_max_mps2);
    Interval out{std::min(end, stop), std::max(end, stop)};
    if (path_angle_deg * angle_deg < 0.0) {
        const double crossing_s = seconds * path_angle_deg / (path_angle_deg - angle_deg);
        const double level = ramp_height_m(height_m, ground_speed_mps, path_angle_deg, 0.0, crossing_s);
        out.lower = std::min(out.lower, level);
        out.upper = std::max(out.upper, level);
    }
    return out;
}

// The angles an ANGLE class may say (handover §2.4): those of `step_angles_deg` whose ramp and stop point after it
// (`ramp_extremes_m`) stay within [floor_m, ceiling_m] (a NaN end: no bound). (The ramp's end needs no check against
// the reach `reach_m`: a ramp turns no faster than the reach's model, so it ends within it.) Each condition holds on
// one side of an angle (the heights fall as the angle steepens), so each end is found by bisection. Returns
// {lowest, steepest}; none: {+inf, -inf}.
inline Angles angle_interval_deg(double height_m, double ground_speed_mps, double path_angle_deg, double seconds,
                                 double normal_accel_max_mps2, double lowest_deg, double steepest_deg, double floor_m,
                                 double ceiling_m) {
    const Angles a = step_angles_deg(ground_speed_mps, path_angle_deg, seconds, normal_accel_max_mps2, lowest_deg,
                                     steepest_deg);
    auto extremes = [&](double angle_deg) {
        return ramp_extremes_m(height_m, ground_speed_mps, path_angle_deg, angle_deg, seconds, normal_accel_max_mps2);
    };
    // high enough: the lowest point at or above the floor (holds up to an angle)
    auto high_enough = [&](double angle_deg) { return std::isnan(floor_m) || extremes(angle_deg).lower >= floor_m; };
    // low enough: the highest point at or below the ceiling (holds from an angle)
    auto low_enough = [&](double angle_deg) { return std::isnan(ceiling_m) || extremes(angle_deg).upper <= ceiling_m; };
    constexpr Angles NONE{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
    if (!high_enough(a.lowest) || !low_enough(a.steepest)) return NONE;
    Angles out = a;
    if (!high_enough(out.steepest)) {
        double low = out.lowest, high = out.steepest;   // high_enough(low), not high_enough(high)
        for (int k = 0; k < HALVINGS; ++k) {
            const double middle = 0.5 * (low + high);
            (high_enough(middle) ? low : high) = middle;
        }
        out.steepest = low;
        // the steepest angle high enough must also be low enough: otherwise no angle is both (a floor and a ceiling
        // closer than the ramp's spread)
        if (!low_enough(out.steepest)) return NONE;
    }
    if (!low_enough(out.lowest)) {
        double low = out.lowest, high = out.steepest;   // not low_enough(low), low_enough(high)
        for (int k = 0; k < HALVINGS; ++k) {
            const double middle = 0.5 * (low + high);
            (low_enough(middle) ? high : low) = middle;
        }
        out.lowest = high;
    }
    return out.lowest <= out.steepest ? out : NONE;
}

}  // namespace reach
