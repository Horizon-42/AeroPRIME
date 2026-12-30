// The speed-word mask of the rules `crossing` and `least-gap` (`simulation/vocabulary/masks/speed.py`, module docstring;
// training.md §5, D92, D307).
//
// One commanded aircraft and the aircraft next ahead of it on the approach clock (its leader; the caller finds it and
// reads the separation rules: `traffic_scene.separation.next_ahead`, `Separation.distance_nm`). Both are predicted
// along their courses from their present speeds toward a target at a constant rate, the target held once reached
// (`ramp_distance`). A speed word whose predicted gap falls short of the distance required is masked; when every
// predicted word falls short, nothing is masked.
//
// C++ NOTES FOR THE READER
// - A function that is given a `std::vector<double>&` reads the caller's vector without a copy.
#pragma once

#include <cstdint>
#include <vector>

namespace masks {

// The rules (`masks.speed.SPEED_MASKS`, the two that act on the speed column).
constexpr int SPEED_CROSSING = 0;    // `masks.speed.CROSSING`
constexpr int SPEED_LEAST_GAP = 1;   // `masks.speed.LEAST_GAP`

// What the mask did (`SpeedAnswer::state`).
constexpr std::uint8_t SPEED_NOT_APPLIED = 0;   // nothing masked, no leader to report
constexpr std::uint8_t SPEED_LEADER_STILL = 1;  // a leader that does not move toward its threshold: nothing masked
constexpr std::uint8_t SPEED_APPLIED = 2;       // the gaps were predicted (`fallback`: every word fell short)

// One aircraft as the mask reads it. Speeds are ground speeds along the course of the runway in force; `target` NaN
// where the aircraft holds its present speed; `threshold_m` its threshold on the approach clock (read only where the
// aircraft is established, or is a leader).
struct SpeedAircraft {
    bool established = false;
    double along_m = 0.0;      // its position on the approach clock
    double speed = 0.0;        // m/s
    double target = 0.0;       // m/s, NaN: none (rule `least-gap` only)
    double threshold_m = 0.0;  // its threshold on the approach clock
};

struct SpeedAnswer {
    std::vector<std::uint8_t> permitted;  // one per speed word, in `column_word` order
    std::vector<double> gaps;             // the predicted (least) gap of each word; NaN where not predicted
    std::uint8_t state = SPEED_NOT_APPLIED;
    bool fallback = false;                // every predicted word fell short: nothing masked
    bool held_leader = false;             // `least-gap`: the leader had no target and held its present speed
};

// The mask on `own` under `rule`, with its leader `leader` (null: none) and the distance `required_m` the rules
// require between them. `word_mps` holds each speed word's target in `column_word` order: place 0 is "unchanged", a
// NaN elsewhere is "unspecified" (`unspecified_mps` is its target for this aircraft under `least-gap`, NaN: none).
// `speed_control_m` is the distance from the threshold inside which ATC assigns no speed (rule `crossing`).
SpeedAnswer speed_word_mask(int rule, const SpeedAircraft& own, const SpeedAircraft* leader, double required_m,
                            const std::vector<double>& word_mps, double unspecified_mps, double accel,
                            double speed_control_m);

}  // namespace masks
