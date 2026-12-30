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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "masks/base/views.hpp"
#include "masks/base/vocabulary.hpp"
#include "masks/primitives/course.hpp"
#include "masks/procedure/legs.hpp"
#include "terrain/grid.hpp"
#include "terrain/lookahead.hpp"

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
// nearest it [B, K], the legs it may be on before joining [B, K] (a set; `legs_after`) and whether it has been in a
// go-around and has not joined a final since [B] (rules 8 and 11 read it).
struct ProcedureState {
    Matrix<const bool> joined;
    Matrix<const bool> dipped;
    const bool* cleared = nullptr;
    Matrix<const double> entry_low;
    Matrix<const std::uint64_t> on_legs;
    const bool* reapproach = nullptr;
};

// One procedure rule, by its number in the design (`vocabulary.masks.contracts.Rule`, MIRROR: the names and numbers
// are checked by `tests/test_mask_contracts.py`). A loop's mask contract names the rules it applies; each rule only
// removes words, so a word is permitted where every rule that is on permits it.
enum class Rule : int {
    OCS_FLOOR = 1,                     // inside the final's region, no level under the W OCS
    DA_FLOOR = 2,                      // outside the region, no level under the DA
    NO_CLIMB_BEFORE_JOIN = 3,          // before the join, after a dip under the entry height, no target above the height
    LPV_CONE = 4,                      // inside the region, a heading word's straight run stays in it
    LEGS = 5,                          // before the FAF, a heading word's straight run stays on the legs (with 6)
    LEGS_FLOOR = 6,                    // on the legs, no level under their floor (with 5)
    REAPPROACH = 8,                    // after a go-around, the final intercepted outside the gate at 30° at most
    INTERCEPT_ANGLE = 9,               // before the join, the final intercepted at 30° at most
    NO_GO_AROUND_PAST_DA = 10,         // no "go-around" inside the region past the DA point
    ENTRY_FLOOR_AFTER_GO_AROUND = 11,  // after a go-around until a join, the entry height in place of the DA
    MISSED_ALTITUDE = 13,              // in G, no level under the missed approach altitude M
    STRAIGHT_CLIMB = 14,               // in G under M, the heading "unchanged"
    TERRAIN = 15,                      // outside the region, the terrain floor ahead (`masks/terrain.py`)
    TERRAIN_TABLE = 16,                // rule 15's floor ahead read from the look-ahead table (with 15)
};
// The largest rule number (a set of rules is a bit set of this width). Rules 7, 12 and 17 are deleted: their numbers
// are not given again.
constexpr int MOST_RULE = 16;

// The rules a speaking loop applies and the numbers they read (`vocabulary.masks.procedure.ProcedureRules`, built from
// the loop's mask contract): built once when the loop is built, read by `permitted` and `runway_allowed`. A rule that
// is off blocks no word; nothing else knows of it. The default: every rule off.
struct ProcedureRules {
    std::uint32_t on = 0;              // bit r set: rule r on
    // T of rules 4, 5, 8 and 9: the time a heading word is flown straight before another can act (Δ + the heading
    // lead), s.
    double heading_horizon_s = 0.0;
    // The row interval Δ: an altitude target is due one Δ after it is said; rule 1 reads the OCS where it is due, s.
    double due_s = 0.0;
    // Rules 8 and 9: the largest interception angle, deg (one number: rule 8 permits only words rule 9 permits, so the
    // two together are rule 8 where it rules).
    double max_intercept_deg = 0.0;
    // Rule 8: the approach gate `gate_beyond_faf_m` beyond the FAF, but no closer to the threshold than `gate_min_m`;
    // the final approach course intercepted at least `outside_gate_m` outside it, m. The numbers are defined once in
    // Python (`traffic_scene.final`) and come in here.
    double gate_beyond_faf_m = 0.0;
    double gate_min_m = 0.0;
    double outside_gate_m = 0.0;

    bool has(Rule rule) const { return (on >> static_cast<int>(rule)) & 1u; }
};

// `ProcedureMasks._take_on`: the aircraft `clear` cleared; the aircraft `take` taken on to the row at (e, n),
// `height_m` above E — on each final joined once inside its region, dipped once under its entry height before joining
// it, its legs `legs_after` until it joins (none after); the others unchanged. The answers are the new joined, dipped
// and legs, [B, K].
struct Taken {
    BoolMatrix joined;
    BoolMatrix dipped;
    std::vector<std::uint64_t> on_legs;  // [B, K], row-major
};
Taken take_on(const Finals& finals, const Legs& legs, const ProcedureState& state, const bool* clear, const bool* take,
              const double* e_m, const double* n_m, const double* height_m);

// An air-referenced vocabulary's motion of each aircraft (design `docs/wind_air_referenced_words.md` W6): its true
// airspeed and the wind at it (east, north: the vector the air moves to), m/s. A heading word is then a heading flown at
// the airspeed, its straight run over the ground the air velocity + the wind (`ground_run` in procedure.cpp). Every
// pointer null: a ground-referenced vocabulary, whose heading word is the track flown at the ground speed.
struct AirMotion {
    const double* airspeed_mps = nullptr;
    const double* wind_e_mps = nullptr;
    const double* wind_n_mps = nullptr;
    bool air() const { return airspeed_mps != nullptr; }
};

// Rule 15's terrain: the floors of the batch's airports, m above each one's E (`terrain::Stack` of the `floor_msl`
// layer; −inf: none), each aircraft's present track [B] (compass degrees true: "unchanged"'s run), the step a run is
// sampled at and the run's time T (`vocabulary.masks.terrain`). Not given (`grids.given()` false): rule 15 off;
// `permitted` refuses rule 15 without it.
struct Terrain {
    terrain::Stack grids;
    const double* track_deg = nullptr;
    double sample_m = 0.0, horizon_s = 0.0;
    // Rule 16: each airport's look-ahead table, by the place of `grids` (`grids.airport`); null: rule 16 off.
    const terrain::TableView* tables = nullptr;

    bool given() const { return grids.given(); }
    // The floor (above E) of aircraft b's grid cell under (e, n); −inf outside the grid.
    double at(std::size_t b, double e_m, double n_m) const { return grids.of(b).at(e_m, n_m); }
    // The highest floor along the straight run from (e, n) in the direction (dir_e, dir_n) (a unit vector) over
    // `length_m`, sampled every `sample_m`, both ends included.
    double run(std::size_t b, double e_m, double n_m, double dir_e, double dir_n, double length_m) const {
        const terrain::GridView grid = grids.of(b);
        double out = grid.at(e_m, n_m);
        const int steps = static_cast<int>(std::ceil(length_m / sample_m));
        for (int s = 1; s <= steps; ++s) {
            const double d = std::min(s * sample_m, length_m);
            out = std::max(out, grid.at(e_m + d * dir_e, n_m + d * dir_n));
        }
        return out;
    }
    // The highest floor ahead along that run: under rule 16 the look-ahead table's (`tables`: at or above the run's)
    // for a run from a cell of the grid no longer than the table's last tier; else the run's.
    double ahead(std::size_t b, double e_m, double n_m, double dir_e, double dir_n, double length_m) const {
        std::size_t i = 0, j = 0;
        double out = 0.0;
        if (tables && grids.of(b).cell(e_m, n_m, i, j) &&
            tables[static_cast<std::size_t>(grids.airport[b])].at(i, j, dir_e, dir_n, length_m, out))
            return out;
        return run(b, e_m, n_m, dir_e, dir_n, length_m);
    }
};

// Rule 15's terrain ahead of one aircraft on one runway's final (`procedure.cpp` `terrain_ahead`): each heading word's
// look-ahead floor and the reach. It reads only the aircraft's row and the runway's final.
struct TerrainAhead {
    std::vector<double> floors;  // [1 + heading classes]: "unchanged", then each heading word
    double reach_m;              // max(the height, the level in force): what a heading may turn towards
    std::vector<double> toward;  // [1 + heading classes]: the cosine of each word's run to the present track
};

// The terrain ahead of a batch's row, each aircraft and runway computed once, on the first read: the calls of
// `permitted` on the same row's inputs (its three columns, each runway word of `runway_allowed`) share one memo.
// A memo is valid for one row's inputs only.
struct TerrainMemo {
    std::size_t width;                                // K, the batch's most candidates (`Finals.width`)
    std::vector<std::optional<TerrainAhead>> ahead;   // [B * K]
    explicit TerrainMemo(const Finals& finals) : width(finals.width), ahead(finals.aircraft * finals.width) {}
};

// The heights an altitude target may be said at, metres above E (`altitude_bounds` in procedure.cpp): the floor of
// rules 1, 2, 6, 11, 13 and 15, the ceiling of rule 3. NaN: no bound on that side.
struct Bounds {
    double floor_m = NaN;
    double ceiling_m = NaN;
};

// `held` within the heights one step can reach, [`lower_m`, `upper_m`] (grammar rule 3's reach; NaN: no bound): a floor
// above the highest reachable height is that height — an aircraft under a floor climbs back as steeply as it can, and
// no step must reach the floor (the user, 2026-12-06) —; a ceiling under the lowest reachable height is that height;
// and a floor above the ceiling wins (a floor is never passed below). The bounds the masks then read never miss the
// reach.
Bounds within_reach(Bounds held, double lower_m, double upper_m);

// `ProcedureMasks.bounds`: [B] each aircraft's `Bounds` at its newest row, under the runway `runway` and G `go_around`
// in force after this row's runway word, at (e, n), `height_m` above E, at the ground speed `ground_speed_mps` (and
// `air`'s airspeed and wind under an air-referenced vocabulary), with the altitude class `altitude_in_force` in force
// before the row (`UNCHANGED`: none), under the rules `rules`, over `terrain` (rule 15). `heading_said` [B]: the row's
// heading words once drawn (`UNCHANGED`: "unchanged"); rule 15's floor is then that word's, before (null) the highest
// of every permitted one. Throws std::out_of_range for a runway beyond an aircraft's candidates. `memo`: rule 15's
// terrain ahead shared with the other calls on the same row (null: this call's own). `skip` [B]: the aircraft not
// computed, no bound (null: none skipped; `runway_allowed`).
std::vector<Bounds> bounds(const Vocabulary& vocabulary, const Finals& finals, const Legs& legs,
                           const ProcedureState& state, const std::int64_t* candidates, const std::int64_t* runway,
                           const bool* go_around, const double* e_m, const double* n_m, const double* height_m,
                           const double* ground_speed_mps, const AirMotion& air, const std::int64_t* altitude_in_force,
                           const ProcedureRules& rules, const Terrain& terrain,
                           const std::int64_t* heading_said = nullptr, TerrainMemo* memo = nullptr,
                           const bool* skip = nullptr);

// [B, column_width(ALTITUDE)] the altitude column of each aircraft from its bounds `held` ([B], `bounds`): a class
// where its band meets them (`Vocabulary::meets`), "unchanged" where the class in force `altitude_in_force` [B] does
// (none before the first row: left permitted, grammar rule 1 asks a word). A skipped aircraft (no bound): every word.
BoolMatrix altitude_permitted(const Vocabulary& vocabulary, const std::vector<Bounds>& held,
                              const std::int64_t* altitude_in_force);

// `ProcedureMasks.permitted`: [B, column_width(column)] the words of `column` (HEADING or ALTITUDE) each aircraft may
// say at its newest row; the inputs as `bounds`. HEADING: rules 4, 5, 8, 9, 14, 15, each of which only removes words;
// "unchanged" always permitted. ALTITUDE: a class where its band meets the aircraft's `bounds`, "unchanged" where the
// class in force does. Throws std::invalid_argument for another column.
BoolMatrix permitted(const Vocabulary& vocabulary, int column, const Finals& finals, const Legs& legs,
                     const ProcedureState& state, const std::int64_t* candidates, const std::int64_t* runway,
                     const bool* go_around, const double* e_m, const double* n_m, const double* height_m,
                     const double* ground_speed_mps, const AirMotion& air, const std::int64_t* altitude_in_force,
                     const ProcedureRules& rules, const Terrain& terrain, const std::int64_t* heading_said = nullptr,
                     TerrainMemo* memo = nullptr, const bool* skip = nullptr);

}  // namespace masks
