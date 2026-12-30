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
#include <stdexcept>
#include <vector>

namespace masks {

const char* const BROKEN_NAMES[BROKEN_COUNT] = {
    "first_incomplete", "first_not_candidate", "go_around_in_go_around", "not_candidate",
    "runway_in_force",  "word_in_force",       "out_of_reach",
};

namespace {

// The runway in force after a later step's runway word `runway_word`: a candidate said is the runway; "unchanged" or
// "go-around" keeps the runway in force before it (`before`).
std::int64_t runway_after_later(std::int64_t runway_word, const InForce& before) {
    return runway_word != UNCHANGED && runway_word != RUNWAY_GO_AROUND ? runway_word : before.runway;
}

// Whether a value lies within [lower, upper] (round-off allowed); a NaN end bounds nothing.
bool within(double value, double lower, double upper, double roundoff) {
    return !(value < lower - roundoff) && !(value > upper + roundoff);
}

}  // namespace

After check_row(const Vocabulary& v, const InForce& in_force, const Step& step, double said_value,
                const Reach& reach, std::int64_t candidates) {
    if (reach.lower > reach.upper)
        throw std::invalid_argument("an empty reach: no level can be said (its lower end above its upper)");
    // The step's words by name.
    const std::int64_t runway = step[RUNWAY], altitude = step[ALTITUDE];
    const bool first = in_force.first;
    const bool later = !first;

    // The facts the rules read, each computed once, as the Python docstring names them.
    const bool missing = runway == UNCHANGED || step[HEADING] == UNCHANGED || altitude == UNCHANGED ||
                         step[SPEED] == UNCHANGED;
    const bool outside = runway < 0 || runway >= candidates;
    const bool go_around = runway == RUNWAY_GO_AROUND;
    const bool candidate = runway != UNCHANGED && !go_around;

    // The rules in the order of `Broken`: the first one broken is the answer. A lambda keeps that order visible:
    // `broken(rule, condition)` records `rule` only while nothing earlier was broken.
    After out;
    auto broken = [&out](int rule, bool condition) {
        if (out.code == PASSES && condition) out.code = rule;
    };
    broken(FIRST_INCOMPLETE, first && missing);
    broken(FIRST_NOT_CANDIDATE, first && outside);
    broken(GO_AROUND_IN_GO_AROUND, later && go_around && in_force.go_around);
    broken(NOT_CANDIDATE, later && candidate && outside);
    broken(RUNWAY_IN_FORCE, later && candidate && runway == in_force.runway && !in_force.go_around);
    // The words in force after the step: a column that says nothing keeps the word in force.
    out.runway = later ? runway_after_later(runway, in_force) : runway;
    // Rule 7. A heading word is a track relative to its runway's course: it is the word in force only under the
    // runway it was said under (the runway in force after this step's runway word).
    auto again = [](std::int64_t word, std::int64_t held) { return word != UNCHANGED && word == held; };
    broken(WORD_IN_FORCE,
           later && ((again(step[HEADING], in_force.heading) && out.runway == in_force.heading_runway) ||
                     again(altitude, in_force.altitude) || again(step[SPEED], in_force.speed)));
    out.go_around = later && (go_around || (!candidate && in_force.go_around));
    out.altitude = (later && altitude == UNCHANGED) ? in_force.altitude : altitude;
    // Rule 3: the altitude class in force after the step meets its kind's interval (a level class: [lower, upper] m;
    // an angle class: [angle_lowest, angle_steepest] deg) — an "unchanged" class too (the user, 2026-12-06) —, and a
    // value said lies within it. Before the first step's own word there is no class (rule 1).
    if (out.altitude != UNCHANGED) {
        const bool level = v.is_level(out.altitude);
        const double lower = level ? reach.lower : reach.angle_lowest;
        const double upper = level ? reach.upper : reach.angle_steepest;
        broken(OUT_OF_REACH,
               !(v.meets(out.altitude, lower, upper) &&
                 (std::isnan(said_value) ||
                  within(said_value, lower, upper, level ? REACH_ROUNDOFF_M : REACH_ROUNDOFF_DEG))));
    }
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
                       const ReachBatch& reaches, const std::int64_t* candidates, const ColumnMasks& permitted) {
    const std::size_t batch = in_force.size;
    // The widths are those of the batch's most candidates: an aircraft of a smaller airport gets its extra candidates
    // refused by rule 2 (`outside`), so one array holds the whole batch.
    const std::int64_t most = batch ? *std::max_element(candidates, candidates + batch) : 0;
    const std::int64_t width = column_width(v, column, most);

    // A heading or speed column asked is evaluated at "unchanged" (place 0) and at one said word not refused by rule 7,
    // which stands for every such word of the column (header: the property the mask rests on).
    const bool said_or_unchanged = column == HEADING || column == SPEED;
    const std::int64_t evaluated = said_or_unchanged ? 2 : width;

    BoolMatrix out(batch, static_cast<std::size_t>(width), false);
    std::vector<Choice> altitudes;  // reused for every aircraft: one allocation, not one per aircraft
    for (std::size_t b = 0; b < batch; ++b) {
        const InForce before = in_force.at(b);
        const Reach reach = reaches.at(b);
        // The word that rule 7 refuses in a heading or speed column after the row's runway word `runway_word` (none
        // at the first step; a heading word only under the runway it was said under), and the said word that stands
        // for every other said word of the column: class 0, or 1 when 0 is refused.
        auto held = [&](int c, std::int64_t runway_word) -> std::int64_t {
            if (before.first) return UNCHANGED;
            if (c == SPEED) return before.speed;
            return runway_after_later(runway_word, before) == before.heading_runway ? before.heading : UNCHANGED;
        };
        auto stand_in = [&](int c, std::int64_t runway_word) -> std::int64_t { return held(c, runway_word) == 0 ? 1 : 0; };

        // Each later heading or speed column: some permitted word that rules 1 and 7 let the aircraft say there (a said
        // word at the first step; "unchanged" or a said word not refused after it). False makes the row's word false.
        auto each_possible = [&](std::int64_t runway_word) {
            bool possible = true;
            for (int c = column + 1; c < COLUMN_COUNT; ++c) {
                if (c != HEADING && c != SPEED) continue;
                if (!permitted[c]) continue;  // every word permitted: a said word not refused is possible
                const Matrix<const bool>& given = *permitted[c];
                const std::int64_t refused = held(c, runway_word);
                bool some_said = false;
                for (std::size_t j = 1; j < given.cols; ++j)
                    some_said = some_said || (given(b, j) && column_word(c, static_cast<std::int64_t>(j)) != refused);
                possible = possible && (before.first ? some_said : (given(b, 0) || some_said));
            }
            return possible;
        };
        // The runway column asked reads them for each runway word (below); a later column, for the row's own.
        if (column != RUNWAY && !each_possible(said(b, static_cast<std::size_t>(RUNWAY)))) continue;  // the row of `out` stays false

        // The words the altitude column may take in a completion: a later column's every permitted word; an earlier
        // one the row's own (`said`); the column asked the word asked (filled in below).
        altitudes.clear();
        if (column > ALTITUDE) {
            altitudes.push_back({said(b, static_cast<std::size_t>(ALTITUDE)), true});
        } else if (column < ALTITUDE) {
            const std::int64_t n = column_width(v, ALTITUDE, most);
            for (std::int64_t j = 0; j < n; ++j)
                altitudes.push_back({column_word(ALTITUDE, j),
                                     !permitted[ALTITUDE] || (*permitted[ALTITUDE])(b, static_cast<std::size_t>(j))});
        }

        Step step{};
        for (int c = 0; c < column; ++c) step[c] = said(b, static_cast<std::size_t>(c));
        for (std::int64_t a = 0; a < evaluated; ++a) {
            const std::int64_t runway_word = column == RUNWAY ? column_word(RUNWAY, a) : said(b, static_cast<std::size_t>(RUNWAY));
            if (column == RUNWAY && !each_possible(runway_word)) continue;  // out(b, a) stays false
            // A later heading or speed column holds a said word not refused: rules 1 and 7 were read for it.
            if (column < HEADING) step[HEADING] = stand_in(HEADING, runway_word);
            if (column < SPEED) step[SPEED] = stand_in(SPEED, runway_word);
            step[column] = said_or_unchanged ? (a == 0 ? UNCHANGED : stand_in(column, runway_word))
                                             : column_word(column, a);
            // The asked altitude column's own word is the one asked: its list is that one word.
            const Choice asked{step[ALTITUDE], true};
            const Choice* list = column == ALTITUDE ? &asked : altitudes.data();
            const std::size_t n = column == ALTITUDE ? 1 : altitudes.size();
            bool passes = false;
            for (std::size_t i = 0; i < n && !passes; ++i) {
                if (!list[i].permitted) continue;
                step[ALTITUDE] = list[i].value;
                passes = check_row(v, before, step, NaN, reach, candidates[b]).code == PASSES;
            }
            if (said_or_unchanged) {
                if (a == 0) {
                    out(b, 0) = passes;
                } else {
                    const std::int64_t refused = held(column, runway_word);
                    for (std::int64_t j = 1; j < width; ++j)
                        out(b, static_cast<std::size_t>(j)) = passes && column_word(column, j) != refused;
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
