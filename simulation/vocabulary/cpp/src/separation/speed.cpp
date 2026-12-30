// The speed-word mask (header: `masks/separation/speed.hpp`).
//
// The rules are written in `vocabulary/masks/speed.py` (its module docstring); each sum is taken left to right.

#include "masks/separation/speed.hpp"

#include "masks/primitives/motion.hpp"
#include "masks/primitives/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace masks {

// `speed_check` (rule crossing) and `least_gap_check` (rule least-gap)
SpeedAnswer speed_word_mask(int rule, const SpeedAircraft& own, const SpeedAircraft* leader, double required_m,
                            const std::vector<double>& word_mps, double unspecified_mps, double accel,
                            double speed_control_m) {
    if (rule != SPEED_CROSSING && rule != SPEED_LEAST_GAP) throw std::invalid_argument("not a speed-mask rule");
    const std::size_t width = word_mps.size();
    SpeedAnswer answer;
    answer.permitted.assign(width, 1);
    answer.gaps.assign(width, NaN);
    if (!own.established) return answer;
    // crossing: "before_m <= ATC_NO_SPEED_ASSIGNMENT_DISTANCE_M"
    if (rule == SPEED_CROSSING && own.threshold_m - own.along_m <= speed_control_m) return answer;
    if (leader == nullptr || !leader->established) return answer;
    // not moving toward its threshold: its crossing is not predicted
    if (!(leader->speed > 0.0)) {
        answer.state = SPEED_LEADER_STILL;
        return answer;
    }
    answer.state = SPEED_APPLIED;
    const double to_threshold = leader->threshold_m - leader->along_m;
    std::vector<double> targets(width, NaN);
    if (rule == SPEED_CROSSING) {
        // predicted: a word other than "unchanged" with a speed value
        for (std::size_t i = 1; i < width; ++i) targets[i] = word_mps[i];
        const double crossing = ramp_time(to_threshold, leader->speed, leader->speed, accel);
        for (std::size_t i = 0; i < width; ++i)
            if (!std::isnan(targets[i]))
                answer.gaps[i] =
                    leader->threshold_m - (own.along_m + ramp_distance(crossing, own.speed, targets[i], accel));
    } else {
        answer.held_leader = !std::isfinite(leader->target);
        const double leader_target = answer.held_leader ? leader->speed : leader->target;
        const double crossing = ramp_time(to_threshold, leader->speed, leader_target, accel);
        // "unchanged": the aircraft's own target; "unspecified": `unspecified_mps`; a value: itself
        targets[0] = own.target;
        for (std::size_t i = 1; i < width; ++i) targets[i] = std::isnan(word_mps[i]) ? unspecified_mps : word_mps[i];
        for (std::size_t i = 0; i < width; ++i)
            if (std::isfinite(targets[i]))
                answer.gaps[i] = least_gap(leader->along_m - own.along_m, crossing, leader->speed, leader_target,
                                           own.speed, targets[i], accel);
    }
    // short = predicted & ~(gaps >= required); fallback = all(short[predicted])
    const auto predicted = [&](std::size_t i) {
        return rule == SPEED_CROSSING ? !std::isnan(targets[i]) : std::isfinite(targets[i]);
    };
    bool fallback = true;
    std::vector<std::uint8_t> short_of(width, 0);
    for (std::size_t i = 0; i < width; ++i) {
        if (!predicted(i)) continue;
        short_of[i] = !(answer.gaps[i] >= required_m);
        fallback = fallback && short_of[i];
    }
    answer.fallback = fallback;
    if (!fallback)
        for (std::size_t i = 0; i < width; ++i) answer.permitted[i] = !short_of[i];
    return answer;
}

}  // namespace masks
