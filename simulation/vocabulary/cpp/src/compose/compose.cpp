// The masks of a row put together (header: `masks/compose/compose.hpp`).
//
// C++ NOTES FOR THE READER
// - `out = *held;` copies the whole `BoolMatrix`, its vector included: C++ assigns values, not references (unlike
//   Python, where `out = held` would name the same object).
// - `std::array<std::optional<BoolMatrix>, N>` default-constructs to N empty optionals; `.emplace(...)` builds a value
//   in place, `.reset()` empties one.

#include "masks/compose/compose.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace masks {

namespace {

std::int64_t most_of(const RowInputs& row) {
    const std::size_t batch = row.in_force.size;
    return batch ? *std::max_element(row.candidates, row.candidates + batch) : 0;
}

// A [B, width] mask: `held` and the caller's `caller` together (no caller mask: `held` alone).
BoolMatrix both(const BoolMatrix& held, const std::optional<Matrix<const bool>>& caller) {
    BoolMatrix out = held;
    if (caller)
        for (std::size_t i = 0; i < out.rows; ++i)
            for (std::size_t j = 0; j < out.cols; ++j) out(i, j) = out(i, j) && (*caller)(i, j);
    return out;
}

// Whether the caller lets row i say only "unchanged" in a column (a silent row, `caller_masks`).
bool silent(Matrix<const bool> caller, std::size_t i) {
    for (std::size_t j = 1; j < caller.cols; ++j)
        if (caller(i, j)) return false;
    return true;
}

// A silent row says "unchanged": the procedure's bounds (which may block the altitude class in force) do not rule a
// silent aircraft, which says nothing; nor does the reach (its heights: no bound).
void silent_kept(BoolMatrix& together, Matrix<const bool> caller, LaterMasks& out) {
    for (std::size_t i = 0; i < together.rows; ++i) {
        if (!silent(caller, i)) continue;
        together(i, 0) = caller(i, 0);
        out.lower_m[i] = out.upper_m[i] = out.angle_lowest_deg[i] = out.angle_steepest_deg[i] = NaN;
    }
}

// A mask the core owns, copied from a view.
BoolMatrix copy_of(Matrix<const bool> m) {
    BoolMatrix out(m.rows, m.cols, false);
    for (std::size_t i = 0; i < m.rows; ++i)
        for (std::size_t j = 0; j < m.cols; ++j) out(i, j) = m(i, j);
    return out;
}

}  // namespace

ColumnMasks LaterMasks::from(int from) const {
    ColumnMasks out;
    for (int c = from; c < COLUMN_COUNT; ++c)
        if (together[c]) out[c] = view(*together[c]);
    return out;
}

LaterMasks later_masks(const RowInputs& row, const std::int64_t* runway_words, const ColumnMasks& caller,
                       const std::int64_t* heading_said, TerrainMemo* memo, const bool* skip) {
    const std::size_t batch = row.in_force.size;
    // The runway and G each aircraft's word leaves it. G is kept in bytes, as `BoolMatrix` keeps its values (header of
    // views.hpp: not `vector<bool>`).
    std::vector<std::int64_t> runway(batch);
    std::vector<std::uint8_t> go_around(batch);
    for (std::size_t b = 0; b < batch; ++b) {
        const RunwayAfter after = runway_after(runway_words[b], row.in_force.at(b), row.candidates[b]);
        runway[b] = after.runway;
        go_around[b] = after.go_around;
    }
    const bool* go = reinterpret_cast<const bool*>(go_around.data());
    std::optional<TerrainMemo> own;                 // the three columns share one terrain ahead (rule 15 on)
    if (!memo && row.rules.has(Rule::TERRAIN)) memo = &own.emplace(row.finals);
    LaterMasks out;
    // the columns the procedure masks rule (mirror of `ProcedureMasks.columns`): the heading column, and the altitude
    // column from the procedure's bounds, which grammar rule 3's heights read too (with the reach)
    out.procedure[HEADING] = permitted(*row.vocabulary, HEADING, row.finals, row.legs, row.state, row.candidates,
                                       runway.data(), go, row.e_m, row.n_m, row.height_m, row.ground_speed_mps, row.air,
                                       row.in_force.altitude, row.rules, row.terrain, nullptr, memo, skip);
    std::vector<Bounds> held = bounds(*row.vocabulary, row.finals, row.legs, row.state, row.candidates, runway.data(),
                                      go, row.e_m, row.n_m, row.height_m, row.ground_speed_mps, row.air,
                                      row.in_force.altitude, row.rules, row.terrain, heading_said, memo, skip);
    for (std::size_t b = 0; b < batch; ++b)          // the procedure's bounds within the step's reach
        held[b] = within_reach(held[b], row.reach_lower_m[b], row.reach_upper_m[b]);
    out.procedure[ALTITUDE] = altitude_permitted(*row.vocabulary, held, row.in_force.altitude);
    for (const int column : {HEADING, ALTITUDE}) out.together[column] = both(out.procedure[column], caller[column]);
    out.lower_m.resize(batch);
    out.upper_m.resize(batch);
    out.angle_lowest_deg.resize(batch);
    out.angle_steepest_deg.resize(batch);
    const ReachModel& m = row.model;
    for (std::size_t b = 0; b < batch; ++b) {
        // a level class: its level within the bounds, reached or not in one step (the executor captures it over as
        // many steps as it needs, `laws.hpp` THE CAPTURE; the user 2026-12-06); an angle class: the angles whose ramp
        // and stop point stay within the bounds (`reach::angle_interval_deg`; the user 2026-12-07)
        out.lower_m[b] = held[b].floor_m;
        out.upper_m[b] = held[b].ceiling_m;
        const reach::Angles kept = reach::angle_interval_deg(
            row.height_m[b], row.ground_speed_mps[b], row.path_angle_deg[b], m.seconds, m.normal_accel_max_mps2,
            m.lowest_deg, m.steepest_deg, held[b].floor_m, held[b].ceiling_m);
        out.angle_lowest_deg[b] = kept.lowest;
        out.angle_steepest_deg[b] = kept.steepest;
    }
    if (caller[ALTITUDE]) silent_kept(*out.together[ALTITUDE], *caller[ALTITUDE], out);
    if (caller[SPEED]) out.together[SPEED] = copy_of(*caller[SPEED]);
    return out;
}

BoolMatrix column_allowed(const RowInputs& row, Matrix<const std::int64_t> said, int column, const ReachBatch& reach,
                          const ColumnMasks& masks) {
    ColumnMasks later;
    for (int c = column + 1; c < COLUMN_COUNT; ++c) later[c] = masks[c];
    BoolMatrix out = column_mask(*row.vocabulary, row.in_force, said, column, reach, row.candidates, later);
    if (masks[column]) {
        const Matrix<const bool>& own = *masks[column];
        for (std::size_t i = 0; i < out.rows; ++i)
            for (std::size_t j = 0; j < out.cols; ++j) out(i, j) = out(i, j) && own(i, j);
    }
    return out;
}

// Rule 10 (`vocabulary.masks.procedure` module docstring; D317, the user 2026-11-17: "复飞只能在DA点之前说"): whether
// aircraft b is inside the region of its runway in force at or past its DA point, where "go-around" is not permitted.
// P/CG DECISION ALTITUDE: "a specified altitude … in the precision approach at which a decision must be made to either
// continue the approach or to execute a missed approach"; the point on the final where the glidepath reaches it is the
// last at which the go-around is decided.
static bool past_da_point(const RowInputs& row, std::size_t b) {
    if (!row.rules.has(Rule::NO_GO_AROUND_PAST_DA)) return false;
    const std::int64_t runway = row.in_force.runway[b];
    if (runway < 0) return false;
    const double* final = row.finals.at(b, static_cast<std::size_t>(runway));
    const OnFinal on = on_final(final, row.e_m[b], row.n_m[b]);
    return on.inside && on.before_threshold_m <= final[DA_POINT_M];
}

BoolMatrix runway_allowed(const RowInputs& row, const ColumnMasks& caller) {
    const std::size_t batch = row.in_force.size;
    const std::int64_t width = column_width(*row.vocabulary, RUNWAY, most_of(row));
    BoolMatrix out(batch, static_cast<std::size_t>(width), false);
    std::vector<std::uint8_t> past(batch);
    for (std::size_t b = 0; b < batch; ++b) past[b] = past_da_point(row, b) ? 1 : 0;
    std::vector<std::int64_t> said(batch);   // the row's said word, the same runway word for every aircraft
    std::optional<TerrainMemo> ahead;        // rule 15's terrain ahead: each runway once, whichever words lead to it
    if (row.rules.has(Rule::TERRAIN)) ahead.emplace(row.finals);
    TerrainMemo* memo = ahead ? &*ahead : nullptr;
    // The aircraft whose procedure masks are computed under the word. An aircraft whose heading column the grammar and
    // the caller's masks alone leave empty under the word (its runway word refused: a runway beyond its candidates,
    // the runway in force said again, ...) is skipped: the procedure masks only remove words and the grammar's
    // completions only shrink with its masks, so its heading column stays empty and the word is refused, as when they
    // are computed.
    const std::vector<std::uint8_t> everyone(batch, 1);
    std::vector<std::uint8_t> skip(batch);
    const Matrix<const std::int64_t> said_rows{said.data(), batch, 1};
    for (std::int64_t w = 0; w < width; ++w) {
        std::fill(said.begin(), said.end(), column_word(RUNWAY, w));
        const LaterMasks alone = later_masks(row, said.data(), caller, nullptr, memo,
                                             reinterpret_cast<const bool*>(everyone.data()));
        const BoolMatrix open = column_allowed(row, said_rows, HEADING, alone.heights(), alone.from(HEADING));
        for (std::size_t b = 0; b < batch; ++b) {
            bool some = false;
            for (std::size_t j = 0; j < open.cols && !some; ++j) some = open(b, j);
            skip[b] = some ? 0 : 1;
        }
        const LaterMasks later = later_masks(row, said.data(), caller, nullptr, memo,
                                             reinterpret_cast<const bool*>(skip.data()));
        const BoolMatrix heading = column_allowed(row, said_rows, HEADING, later.heights(), later.from(HEADING));
        const std::size_t place = static_cast<std::size_t>(w);
        for (std::size_t b = 0; b < batch; ++b) {
            bool some = false;
            for (std::size_t j = 0; j < heading.cols && !some; ++j) some = heading(b, j);
            out(b, place) = some && (!caller[RUNWAY] || (*caller[RUNWAY])(b, place)) &&
                            !(place == RUNWAY_GO_AROUND_PLACE && past[b]);
        }
    }
    return out;
}

std::array<std::optional<BoolMatrix>, COLUMN_COUNT> caller_masks(const Vocabulary& v, Matrix<const bool> speed,
                                                                 const bool* silent, const std::int64_t* pinned,
                                                                 std::size_t batch, std::int64_t most_candidates) {
    std::array<std::optional<BoolMatrix>, COLUMN_COUNT> out;
    bool any_silent = false, any_pinned = false;
    for (std::size_t b = 0; b < batch; ++b) {
        any_silent = any_silent || silent[b];
        any_pinned = any_pinned || pinned[b] >= 0;
    }
    out[SPEED] = copy_of(speed);
    if (!any_silent && !any_pinned) return out;
    for (int c = 0; c < COLUMN_COUNT; ++c) {
        if (c != SPEED && c != RUNWAY && !any_silent) continue;
        const std::size_t width = static_cast<std::size_t>(column_width(v, c, most_candidates));
        BoolMatrix mask = c == SPEED ? *out[SPEED] : BoolMatrix(batch, width, true);
        for (std::size_t b = 0; b < batch; ++b) {
            for (std::size_t j = 0; j < width; ++j) {
                const std::int64_t word = column_word(c, static_cast<std::int64_t>(j));
                // a silent row: only "unchanged"; a pinned row's runway: its candidate, "go-around" or "unchanged"
                if (silent[b]) mask(b, j) = word == UNCHANGED;
                else if (c == RUNWAY && pinned[b] >= 0)
                    mask(b, j) = word == UNCHANGED || word == RUNWAY_GO_AROUND || word == pinned[b];
            }
        }
        out[c] = std::move(mask);
    }
    return out;
}

}  // namespace masks
