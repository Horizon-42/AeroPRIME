// The grammar's rules and the column mask (header: `masks/grammar/grammar.hpp`, which says what each computes).
//
// C++ NOTES FOR THE READER
// - A lambda, `[&out](int rule, bool condition) { ... }`, is a function written in place, as Python's `lambda` but with
//   statements. The brackets say what it may use from around it: `&out` uses the variable `out` itself (by reference),
//   so the lambda can write it; `[&]` lets it use every variable around it that way.
// - `namespace { ... }` (no name) keeps its contents to this file: no other file can call them, like a leading `_` in
//   Python, but enforced by the compiler.
// - `static_cast<std::size_t>(j)` converts a signed index to the unsigned size type explicitly; the build warns on
//   a silent mix of the two.
// - `continue` goes to the next turn of the innermost loop, `break` leaves it, as in Python.

#include "masks/grammar/grammar.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace masks {

const char* const BROKEN_NAMES[BROKEN_COUNT] = {
    "first_incomplete",        "first_not_candidate",         "go_around_in_go_around",
    "go_around_not_above",     "not_candidate",               "runway_in_force",
    "no_level_off_in_go_around", "no_level_off_no_descent",   "altitude_angle_disagree",
};

After check_row(const Vocabulary& v, const InForce& in_force, const Step& step, double height_m,
                std::int64_t candidates) {
    // The step's words by name. `const auto [a, b] = ...` would also work; plain names read better here.
    const std::int64_t runway = step[RUNWAY], altitude = step[ALTITUDE], angle = step[ANGLE];
    const bool first = in_force.first;
    const bool later = !first;

    // The facts the rules read, each computed once, as the Python docstring names them.
    const bool missing = runway == UNCHANGED || step[HEADING] == UNCHANGED || altitude == UNCHANGED ||
                         angle == UNCHANGED || step[SPEED] == UNCHANGED;
    const bool outside = runway < 0 || runway >= candidates;
    const bool go_around = runway == RUNWAY_GO_AROUND;
    const bool candidate = runway != UNCHANGED && !go_around;
    const double level_to = v.level(altitude);  // the level said with "go-around" (rule 6); NaN: no level
    // "Not above": no level, or a level more than its band below the aircraft (a level at the aircraft's height,
    // within its band, levels off).
    // With a NaN height every comparison is false, so `not_above` is false unless the level is NaN: as in numpy.
    const bool not_above = std::isnan(level_to) || level_to < height_m - v.band(altitude);

    // The rules in the order of `Broken`: the first one broken is the answer. A lambda keeps that order visible:
    // `broken(rule, condition)` records `rule` only while nothing earlier was broken.
    After out;
    auto broken = [&out](int rule, bool condition) {
        if (out.code == PASSES && condition) out.code = rule;
    };
    broken(FIRST_INCOMPLETE, first && missing);
    broken(FIRST_NOT_CANDIDATE, first && outside);
    broken(GO_AROUND_IN_GO_AROUND, later && go_around && in_force.go_around);
    broken(GO_AROUND_NOT_ABOVE, later && go_around && in_force.altitude == v.no_level_off && not_above);
    broken(NOT_CANDIDATE, later && candidate && outside);
    broken(RUNWAY_IN_FORCE, later && candidate && runway == in_force.runway && !in_force.go_around);

    // The words in force after the step: a column that says nothing keeps the word in force.
    out.runway = (later && !candidate) ? in_force.runway : runway;
    out.go_around = later && (go_around || (!candidate && in_force.go_around));
    out.altitude = (later && altitude == UNCHANGED) ? in_force.altitude : altitude;
    out.angle = (later && angle == UNCHANGED) ? in_force.angle : angle;

    broken(NO_LEVEL_OFF_IN_GO_AROUND, altitude == v.no_level_off && out.go_around);
    const bool said = altitude != UNCHANGED || angle != UNCHANGED;
    const bool descent = out.angle >= ANGLE_LEVEL + 1 && out.angle <= v.n_descent;
    const double target = v.level(out.altitude), band = v.band(out.altitude);
    // Rule 3: a level more than its band below the aircraft needs a descent, more than its band above it the climb.
    // A NaN target or height makes both comparisons false: the rule then agrees, as numpy's `where` does.
    const bool agree = target < height_m - band   ? descent
                       : target > height_m + band ? out.angle == v.angle_climb
                                                  : true;
    broken(NO_LEVEL_OFF_NO_DESCENT, said && out.altitude == v.no_level_off && !descent);
    broken(ALTITUDE_ANGLE_DISAGREE, said && out.altitude != v.no_level_off && !agree);
    return out;
}

namespace {

// One later column's words as the completions read them: each word's value and whether the caller permits it.
struct Choice {
    std::int64_t value;
    bool permitted;
};

}  // namespace

BoolMatrix column_mask(const Vocabulary& v, const InForceBatch& in_force, Matrix<const std::int64_t> said, int column,
                       const double* height_m, const std::int64_t* candidates, const ColumnMasks& permitted) {
    const std::size_t batch = in_force.size;
    // The widths are those of the batch's most candidates: an aircraft of a smaller airport gets its extra candidates
    // refused by rule 2 (`outside`), so one array holds the whole batch.
    const std::int64_t most = batch ? *std::max_element(candidates, candidates + batch) : 0;
    const std::int64_t width = column_width(v, column, most);

    // A heading or speed column asked is evaluated at "unchanged" (place 0) and at one said word (class 0), which
    // stands for every said word of the column (header: the property the mask rests on).
    const bool said_or_unchanged = column == HEADING || column == SPEED;
    const std::int64_t evaluated = said_or_unchanged ? 2 : width;

    BoolMatrix out(batch, static_cast<std::size_t>(width), false);
    std::vector<Choice> altitudes, angles;  // reused for every aircraft: one allocation, not one per aircraft
    for (std::size_t b = 0; b < batch; ++b) {
        const InForce before = in_force.at(b);

        // Each later heading or speed column: some permitted word that rule 1 lets the aircraft say there (a said word
        // at the first step; "unchanged" or a said word after it). One false makes every word of this aircraft false.
        bool each_possible = true;
        for (int c = column + 1; c < COLUMN_COUNT; ++c) {
            if (c != HEADING && c != SPEED) continue;
            if (!permitted[c]) continue;  // every word permitted: a said word is possible
            const Matrix<const bool>& given = *permitted[c];
            bool some_said = false;
            for (std::size_t j = 1; j < given.cols; ++j) some_said = some_said || given(b, j);
            each_possible = each_possible && (before.first ? some_said : (given(b, 0) || some_said));
        }
        if (!each_possible) continue;  // the row of `out` stays false

        // The words each later altitude and angle column may take in a completion; a column that is not later holds
        // one word: the row's own (`said`), or the one asked (filled in below).
        auto choices = [&](int c, std::vector<Choice>& list) {
            list.clear();
            if (c < column) {
                list.push_back({said(b, static_cast<std::size_t>(c)), true});
            } else if (c > column) {
                const std::int64_t n = column_width(v, c, most);
                for (std::int64_t j = 0; j < n; ++j) {
                    const bool ok = !permitted[c] || (*permitted[c])(b, static_cast<std::size_t>(j));
                    list.push_back({column_word(c, j), ok});
                }
            }
        };
        choices(ALTITUDE, altitudes);
        choices(ANGLE, angles);

        Step step{};
        for (int c = 0; c < column; ++c) step[c] = said(b, static_cast<std::size_t>(c));
        // A later heading or speed column holds a said word (class 0): rule 1 was read above for it.
        if (column < HEADING) step[HEADING] = 0;
        if (column < SPEED) step[SPEED] = 0;

        for (std::int64_t a = 0; a < evaluated; ++a) {
            step[column] = said_or_unchanged ? (a == 0 ? UNCHANGED : 0) : column_word(column, a);
            // The asked column's own word is the one asked: its list is that one word. A list is read through a
            // pointer to its first element and a length, so the one word needs no vector of its own.
            const Choice asked{step[column], true};
            const Choice* alt_list = column == ALTITUDE ? &asked : altitudes.data();
            const std::size_t alt_n = column == ALTITUDE ? 1 : altitudes.size();
            const Choice* ang_list = column == ANGLE ? &asked : angles.data();
            const std::size_t ang_n = column == ANGLE ? 1 : angles.size();
            bool passes = false;
            // Some completion that the caller permits and the rules pass. `break` leaves the inner loop at the first
            // one; the outer loop then stops on `passes`.
            for (std::size_t i = 0; i < alt_n && !passes; ++i) {
                if (!alt_list[i].permitted) continue;
                step[ALTITUDE] = alt_list[i].value;
                for (std::size_t k = 0; k < ang_n; ++k) {
                    const Choice& g = ang_list[k];
                    if (!g.permitted) continue;
                    step[ANGLE] = g.value;
                    if (check_row(v, before, step, height_m[b], candidates[b]).code == PASSES) {
                        passes = true;
                        break;
                    }
                }
            }
            if (said_or_unchanged) {
                if (a == 0) {
                    out(b, 0) = passes;
                } else {
                    for (std::int64_t j = 1; j < width; ++j) out(b, static_cast<std::size_t>(j)) = passes;
                }
            } else {
                out(b, static_cast<std::size_t>(a)) = passes;
            }
        }
    }
    return out;
}

RunwayAfter runway_after(std::int64_t word, const InForce& before, std::int64_t candidates) {
    const std::int64_t runway = word >= 0 ? word : (before.first ? 0 : before.runway);
    const bool go_around = word == RUNWAY_GO_AROUND || (word == UNCHANGED && !before.first && before.go_around);
    return RunwayAfter{std::min(runway, candidates - 1), go_around};
}


BoolMatrix go_around_bound(const Vocabulary& v, const std::int64_t* go_arounds, std::size_t batch, std::int64_t most,
                           std::int64_t most_candidates) {
    BoolMatrix out(batch, static_cast<std::size_t>(column_width(v, RUNWAY, most_candidates)), true);
    for (std::size_t b = 0; b < batch; ++b) out(b, RUNWAY_GO_AROUND_PLACE) = go_arounds[b] < most;
    return out;
}

}  // namespace masks
