// The masks of a row put together (prior design §4; `prior.speaker.Speaker.say`). Each mask category rules its own
// question — the grammar (`masks/grammar`), the procedure masks (`masks/procedure`), the separation masks
// (`masks/separation`) — and a caller (the speaking loop) adds its constraints (`caller_masks` below). This file is
// the one place they meet; a word is permitted where every one of them permits it.
//
// THE ORDER OF A ROW. The runway word is drawn first. The masks of the later columns depend on it (the procedure of R,
// and G), so:
//   1. `runway_allowed`: a runway word is permitted where some permitted heading word can follow it — for each runway
//      word, the later columns' masks under it (`later_masks`) and the grammar at the heading column after it
//      (`column_allowed`);
//   2. once the runway word is drawn, `later_masks` under it, once;
//   3. each later column in turn: `column_allowed` (the grammar's completions among the later columns' masks, and the
//      column's own mask).
// The separation masks are asked by the speaking loop between these steps (`separation_column`); they read the masks
// given here and only remove words.
//
// C++ NOTES FOR THE READER
// - The functions take their many inputs as small structs (`RowInputs`, `InForceBatch`, `Finals`, `ProcedureState`,
//   `ColumnMasks`) rather than twenty loose pointers: each struct is one thing the Python side holds, and its fields
//   say what each array is.
// - `std::array<T, N>` is a fixed-size array that knows its size; here one entry per column.
// - `std::optional<BoolMatrix>` holds a mask or nothing; nothing reads as "every word permitted", as in `ColumnMasks`.
#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "masks/grammar/grammar.hpp"
#include "masks/procedure/procedure.hpp"
#include "reach/reach.hpp"

namespace masks {

// What every mask of a row reads: the words in force, the aircraft's place (airport frame, height above E, ground
// speed), the heights it can reach in one step (`reach_lower_m`, `reach_upper_m` [B], `reach.hpp`) and the reach's
// model for the angle classes' interval (`path_angle_deg` [B], `model`), its airport's
// candidates, its finals, legs and procedure state, the procedure rules on and rule 15's terrain.
// The reach's model of one step (`reach.hpp`): the step (s), the largest normal acceleration (m/s²) and the flyable
// angles (lowest, steepest; deg, descending positive).
struct ReachModel {
    double seconds = NaN;
    double normal_accel_max_mps2 = NaN;
    double lowest_deg = NaN;
    double steepest_deg = NaN;
};

struct RowInputs {
    const Vocabulary* vocabulary = nullptr;
    InForceBatch in_force;
    const double* height_m = nullptr;
    const double* reach_lower_m = nullptr;
    const double* reach_upper_m = nullptr;
    const double* path_angle_deg = nullptr;
    ReachModel model;
    const std::int64_t* candidates = nullptr;
    Finals finals;
    Legs legs;
    ProcedureState state;
    const double* e_m = nullptr;
    const double* n_m = nullptr;
    const double* ground_speed_mps = nullptr;
    AirMotion air;  // an air-referenced vocabulary's airspeed and wind (all null: ground-referenced)
    ProcedureRules rules;
    Terrain terrain;  // rule 15's grids and each aircraft's track (all null: none, rule 15 off)
};

// The masks of the columns after the runway word, under the runway and G the word leaves each aircraft
// (`runway_after`).
struct LaterMasks {
    // The procedure masks of the columns they rule (HEADING, ALTITUDE; the others empty). The speaker records what they
    // blocked.
    std::array<BoolMatrix, COLUMN_COUNT> procedure;
    // [B] the values an altitude word may say (grammar rule 3): a level class's levels, the procedure's bounds
    // (`Bounds`, m above E; the level captured over as many steps as it takes, the executor's THE CAPTURE); an angle
    // class's path angles, those whose ramp ends within the reach and the bounds and whose ramp and stop point stay
    // within the bounds (`reach::angle_interval_deg`, degrees descending positive); NaN: no bound on that side (a
    // silent row: none).
    std::vector<double> lower_m, upper_m, angle_lowest_deg, angle_steepest_deg;

    // The four arrays as the grammar reads them, valid while this value lives.
    ReachBatch heights() const {
        return ReachBatch{lower_m.data(), upper_m.data(), angle_lowest_deg.data(), angle_steepest_deg.data()};
    }
    // Each column from the heading on: the procedure's mask and the caller's together. Nothing: every word (the speed
    // column without a caller's mask).
    std::array<std::optional<BoolMatrix>, COLUMN_COUNT> together;

    // Views of `together` from column `from` on (the columns before it: nothing), valid while this value lives.
    ColumnMasks from(int from) const;
};

// The masks of the later columns under each aircraft's runway word `runway_words` [B] (`UNCHANGED`: the runway and G
// in force), with the caller's masks `caller`.
// `heading_said` [B]: the row's heading words once drawn (rule 15 reads them in the altitude column, `bounds`); null:
// before the heading is drawn. `memo`: rule 15's terrain ahead shared with other calls on the same
// row (`TerrainMemo`; null: this call's own). `skip` [B]: the aircraft whose procedure masks are not computed, every
// word permitted by them (`permitted`; null: none skipped).
LaterMasks later_masks(const RowInputs& row, const std::int64_t* runway_words, const ColumnMasks& caller,
                       const std::int64_t* heading_said = nullptr, TerrainMemo* memo = nullptr,
                       const bool* skip = nullptr);

// [B, column_width(column, most candidates)]: the words of `column` (after the runway) every mask permits after the
// row's earlier words `said` ([B, column]): the grammar's (`column_mask` within the heights `reach`,
// `LaterMasks::heights`, its completions among the later columns' masks of `masks`) and the column's own in `masks`
// (`LaterMasks::from`, possibly narrowed by the separation masks).
BoolMatrix column_allowed(const RowInputs& row, Matrix<const std::int64_t> said, int column, const ReachBatch& reach,
                          const ColumnMasks& masks);

// [B, column_width(RUNWAY, most candidates)]: the runway words every mask permits — some heading word every mask
// permits can follow the word (`later_masks` and `column_allowed` under it), the procedure's rule 10 ("go-around" only
// before the DA point, when on) — and the caller's mask of the runway column.
BoolMatrix runway_allowed(const RowInputs& row, const ColumnMasks& caller);

// The caller's constraints of a row, by column (`window_loop.caller_masks`): `speed` [B, speed words] the speed masks'
// answer; a row `pinned` to a candidate ([B], −1: none; a taken-over aircraft) may say only that
// candidate, "go-around" or "unchanged" in the runway column; a `silent` row ([B]) only "unchanged" in every column.
// Only the speed column when no row is pinned or silent; otherwise the runway column too, and every column when some
// row is silent.
std::array<std::optional<BoolMatrix>, COLUMN_COUNT> caller_masks(const Vocabulary& vocabulary,
                                                                 Matrix<const bool> speed,
                                                                 const bool* silent, const std::int64_t* pinned,
                                                                 std::size_t batch, std::int64_t most_candidates);

}  // namespace masks
