// The procedure masks' arithmetic (prior design §4; D14, D52, D64; `simulation/vocabulary/masks/procedure.py`). The rules are written in
// the docstring of `simulation/vocabulary/masks/procedure.py`; this file computes them for every aircraft of a batch at once.
//
// WHO HOLDS WHAT. Python (`vocabulary.masks.procedure.ProcedureMasks`) holds the data and the state: each aircraft's finals as
// numbers (`Finals`, built from the CIFP procedures once) with the legs before each final's FAF (`Legs`), and, as of
// its newest row, where it has joined each final, dipped under its entry height and which legs it may be on
// (`ProcedureState`), and the rules a loop turns on (`ProcedureRules`). This file holds no state: `take_on` returns the
// state after a row, `permitted` the words a row may say. `Final.ocs_m` and `entry_low_m` in Python stay the
// definitions the tests compare these numbers with; rules 4–6 (the region's straight run, the legs) are defined here
// alone (2026-11-16; their numpy twins are not in this repository).
//
// BUILT FROM. The geometry of a final (where an aircraft is on it, where a track meets its course, the interception
// angle: `masks/primitives/course.hpp`) and of the legs before it (`masks/procedure/legs.hpp`); each rule below is a
// few of those questions put together.
//
// C++ NOTES FOR THE READER
// - Floating point: the build uses `-ffp-contract=off`, so `a * b + c` is a multiply then an add, each rounded, as in
//   numpy; a fused multiply-add rounds once and could move a comparison at its last bit.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "masks/base/views.hpp"
#include "masks/base/vocabulary.hpp"
#include "masks/primitives/course.hpp"
#include "masks/procedure/legs.hpp"

namespace masks {

// Each aircraft's finals, [B, K, FINAL_FIELD_COUNT]: aircraft b's candidate k. A candidate the aircraft's airport does
// not have is NaN in every field, so it is never inside and never below its entry height.
struct Finals {
    const double* data = nullptr;
    std::size_t aircraft = 0;
    std::size_t width = 0;  // K, the batch's most candidates

    const double* at(std::size_t b, std::size_t k) const { return data + (b * width + k) * FINAL_FIELD_COUNT; }
};

// Where each aircraft stands on each final as of its newest row (`ProcedureMasks.joined`, `dipped`, `cleared`,
// `entry_low`, `on_legs`, `reapproach`): joined [B, K], dipped under the entry height before joining [B, K], the newest
// row taken on under G [B] (its joined, dipped and legs cleared, not kept), the entry height less the band of the level
// nearest it [B, K], the legs it may be on before joining [B, K] (a set; `legs_after`), whether it has been in a
// go-around and has not joined a final since [B] (rule 8 reads it), and whether, in its go-around, it has passed each
// final's threshold [B, K] (rule 7 reads it).
struct ProcedureState {
    Matrix<const bool> joined;
    Matrix<const bool> dipped;
    const bool* cleared = nullptr;
    Matrix<const double> entry_low;
    Matrix<const std::uint64_t> on_legs;
    const bool* reapproach = nullptr;
    Matrix<const bool> passed;
};

// Rules 7, 8, 10, 11 and 13, the go-around (`vocabulary.masks.procedure.GoAroundRules`; the regulations and our reading of them are in
// `heading_rules`, `procedure.cpp`). The numbers are defined once in Python (`traffic_scene.final`) and come in here.
struct GoAroundRules {
    // T of rule 8's angle test: the time a heading word is flown straight before another can act (Δ + the heading
    // lead), s.
    double horizon_s;
    // The approach gate: `gate_beyond_faf_m` beyond the FAF, but no closer to the threshold than `gate_min_m`, m.
    double gate_beyond_faf_m;
    double gate_min_m;
    // How far outside the approach gate the final approach course is intercepted at the least, m.
    double outside_gate_m;
    // The largest interception angle there, deg.
    double max_intercept_deg;
    // Rule 7 on: straight along the course to the MAP after a go-around (off under ``final-intercept-da``).
    bool straight_to_map;
    // Rule 10 on: "go-around" only before the DA point (`runway_allowed`, compose.cpp).
    bool before_da;
    // Rule 11 on: from a go-around until the aircraft joins a final again, outside the region, the floor is the entry
    // height (the final's `ENTRY_M`), not the DA (`altitude_rules`).
    bool entry_floor;
    // Rule 13 on: in G only the levels at or above the published missed approach altitude (the final's `MISSED_M`),
    // and no "unchanged" under it (`altitude_rules`).
    bool missed_altitude;
    // Rule 14 on: in G, under the missed approach altitude (`under_level`), the only heading word is "unchanged" — the
    // go-around climbs straight until it reaches M (`go_around_rules`).
    bool straight_climb;
};

// Rule 9, the interception angle of every approach before its join (`vocabulary.masks.procedure.InterceptRules`; the
// regulation and our reading: `heading_rules`, `procedure.cpp`).
struct InterceptRules {
    double horizon_s;          // T: a heading word that reaches the course within it is tested, s
    double max_intercept_deg;  // the largest interception angle, deg
};

// The rules a speaking loop turns on, beyond rules 1–3, which are always on (`vocabulary.masks.procedure.ProcedureRules`):
// built once when the loop is built, read by `permitted`. A rule that is off blocks no word; nothing else knows of it.
struct ProcedureRules {
    // Rule 4, the LPV cone: T, the time a heading word is flown straight before another can act (Δ + the heading
    // lead), s. Nothing: rule 4 off.
    std::optional<double> lateral_horizon_s;
    // Rules 5 and 6, the legs before the FAF (heading words that stay on the legs, the legs' floor). On only with T
    // (Python refuses it without).
    bool branches = false;
    // Rules 7 and 8, the go-around and the approach after it. Nothing: off.
    std::optional<GoAroundRules> go_around;
    // Rule 9, the interception angle before the join. Nothing: off.
    std::optional<InterceptRules> intercept;
    // Rule 12, the level-off at the floor outside the region: T, the time before a word said at the next row acts
    // (Δ + the angle lead), s. Nothing: off.
    std::optional<double> level_off_horizon_s;
};

// `ProcedureMasks._take_on`: the aircraft `clear` cleared; the aircraft `take` taken on to the row at (e, n),
// `height_m` above E — on each final joined once inside its region, dipped once under its entry height before joining
// it, its legs `legs_after` until it joins (none after); the others unchanged. The aircraft `clear` (in G) have
// passed a final's threshold once at or past it; the aircraft `take` (out of G) have passed none. The answers are the
// new joined, dipped, legs and passed, [B, K].
struct Taken {
    BoolMatrix joined;
    BoolMatrix dipped;
    std::vector<std::uint64_t> on_legs;  // [B, K], row-major
    BoolMatrix passed;
};
Taken take_on(const Finals& finals, const Legs& legs, const ProcedureState& state, const bool* clear, const bool* take,
              const double* e_m, const double* n_m, const double* height_m);

// `ProcedureMasks.permitted`: [B, column_width(column)] the words of `column` (HEADING, ALTITUDE or ANGLE) each
// aircraft may say at its newest row, under the runway `runway` and G `go_around` in force after this row's runway
// word, at (e, n), `height_m` above E, at the ground speed `ground_speed_mps`, with the altitude and angle words
// `altitude_in_force`, `angle_in_force` in force before the row (`UNCHANGED`: none), under the rules `rules`.
// "Unchanged" is permitted but in the altitude column of an aircraft whose level-off is due (rule 12) or that is in a
// go-around under its missed approach altitude (rule 13). Each aircraft's
// standing on its runway's final is computed once; the column then goes to the rules that rule it (HEADING: rules 4,
// 5, 7–9; ALTITUDE: rules 1–3, 6, 11–13; ANGLE: rules 3, 12), each of which only removes words. Throws
// std::out_of_range for a runway beyond an aircraft's candidates and std::invalid_argument for another column.
BoolMatrix permitted(const Vocabulary& vocabulary, int column, const Finals& finals, const Legs& legs,
                     const ProcedureState& state, const std::int64_t* candidates, const std::int64_t* runway,
                     const bool* go_around, const double* e_m, const double* n_m, const double* height_m,
                     const double* ground_speed_mps, const std::int64_t* altitude_in_force,
                     const std::int64_t* angle_in_force, const ProcedureRules& rules);

}  // namespace masks
