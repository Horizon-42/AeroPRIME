// The motion primitives (header: `masks/primitives/motion.hpp`), written in numpy's order (left to right).

#include "masks/primitives/motion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "masks/primitives/numeric.hpp"

namespace masks {

// `ramp_distance_m`: speed * during + 0.5 * sign(target − speed) * accel * during ** 2 + target * max(t − ramp, 0)
double ramp_distance(double t, double speed, double target, double accel) {
    const double ramp = std::abs(target - speed) / accel;
    const double during = minimum(t, ramp);
    return speed * during + 0.5 * sign(target - speed) * accel * (during * during) + target * maximum(t - ramp, 0.0);
}

// `ramp_speed_mps`: t < ramp ? speed + sign(target − speed) * accel * t : target
double ramp_speed(double t, double speed, double target, double accel) {
    const double ramp = std::abs(target - speed) / accel;
    return t < ramp ? speed + sign(target - speed) * accel * t : target;
}

// `ramp_time_s`
double ramp_time(double distance, double speed, double target, double accel) {
    if (!(speed > 0.0 && target > 0.0))
        throw std::invalid_argument("a speed of " + std::to_string(speed) + " m/s toward " + std::to_string(target) +
                                    " m/s along the course does not reach the threshold");
    const double ramp = std::abs(target - speed) / accel;
    const double ramp_m = 0.5 * (speed + target) * ramp;
    if (distance > ramp_m) return ramp + (distance - ramp_m) / target;
    const double s = std::copysign(1.0, target - speed);
    return (std::sqrt(speed * speed + 2.0 * s * accel * distance) - speed) / (s * accel);
}

// `least_gaps_m` for one target: the four ends sorted, the times where the speeds are equal inside a piece, the gap at
// each of the seven times, its least value.
double least_gap(double gap0, double crossing, double leader_speed, double leader_target, double own_speed,
                 double own_target, double accel) {
    const double leader_ramp = std::abs(leader_target - leader_speed) / accel;
    const double own_ramp = std::abs(own_target - own_speed) / accel;
    double times[7] = {0.0, std::min(leader_ramp, crossing), std::min(own_ramp, crossing), crossing, 0.0, 0.0, 0.0};
    std::sort(times, times + 4);
    const auto difference = [&](double t) {   // the leader's speed less the commanded one's
        return ramp_speed(t, leader_speed, leader_target, accel) - ramp_speed(t, own_speed, own_target, accel);
    };
    for (int i = 0; i < 3; ++i) {
        const double low = times[i], high = times[i + 1];
        const double d_low = difference(low), d_high = difference(high);
        // where(crossing, low + d_low * (high − low) / (d_low − d_high), 0)
        if (d_low * d_high < 0.0 && high > low) times[4 + i] = low + d_low * (high - low) / (d_low - d_high);
    }
    double least = std::numeric_limits<double>::infinity();
    for (const double t : times) {
        const double gap = gap0 + ramp_distance(t, leader_speed, leader_target, accel) -
                           ramp_distance(t, own_speed, own_target, accel);
        // numpy's min: a NaN wins
        if (std::isnan(gap) || gap < least) least = gap;
        if (std::isnan(least)) break;
    }
    return least;
}

}  // namespace masks
