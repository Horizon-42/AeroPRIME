// The words of a step, as the masks read them (vocabulary §3.2; `simulation/vocabulary/words.py`).
//
// A step is one row of five words, one per column, in the order RUNWAY, HEADING, ALTITUDE, ANGLE, SPEED. A word is an
// integer: `UNCHANGED` (-1) where the column says nothing; in the runway column `RUNWAY_GO_AROUND` (-2) or a
// candidate's index (0, 1, ...); in the other columns the class 0, 1, ... of the column's words.
//
// The constants below are the Python ones (`simulation/vocabulary/words.py`). C++ cannot import them, so they are written here
// a second time, and the Python face (`simulation/vocabulary/grammar.py`) compares them with its own when it imports this
// module: a difference stops the import by name.
//
// `Vocabulary` holds what the rules read of a spec's words (`Words`): each altitude word's level and band, and the
// counts of each column's classes. The Python face builds it once per `Words` (`grammar.vocabulary`).
//
// C++ NOTES FOR THE READER
// - `constexpr` makes a constant known at compile time: the compiler puts the value where it is used.
// - `enum Column : int` gives names to the integers 0..4; `: int` fixes the underlying type, so a column converts to
//   an index without a cast.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "masks/primitives/numeric.hpp"

namespace masks {

enum Column : int { RUNWAY = 0, HEADING = 1, ALTITUDE = 2, ANGLE = 3, SPEED = 4 };
constexpr int COLUMN_COUNT = 5;

constexpr std::int64_t UNCHANGED = -1;          // a column that says nothing
constexpr std::int64_t RUNWAY_GO_AROUND = -2;   // the runway column's "go-around"
constexpr std::int64_t ANGLE_LEVEL = 0;         // the angle column's level class (descents are 1..n_descent)

struct Vocabulary {
    // Indexed by the altitude word's class 0..no_level_off: the level above the airport elevation E (NaN for "no
    // level-off", which has no level) and the half width of its band ("no level-off" takes the lowest level's band).
    std::vector<double> levels;
    std::vector<double> bands;
    std::int64_t no_level_off = 0;   // the altitude class "no level-off" (the last one)
    std::int64_t n_descent = 0;      // the descent classes are 1..n_descent
    std::int64_t angle_climb = 0;    // the climb class (n_descent + 1)
    // The classes of each column, "unchanged" not counted; the runway column's entry is unused (its words are the
    // airport's candidates and "go-around", `column_width`).
    std::int64_t class_counts[COLUMN_COUNT] = {0, 0, 0, 0, 0};
    // Indexed by the heading word's class 0..class_counts[HEADING]-1: its track relative to the course of the runway in
    // force, degrees clockwise, in (-180, +180] (`Words.heading_relative_deg`).
    std::vector<double> heading_relative_deg;
    // Indexed by the angle word's class 0..angle_climb: the nominal angle it is flown at, degrees, a descent positive
    // (`Words.angle_deg`: 0 for "level", the climb's negative); rule 12 reads a descent's.
    std::vector<double> angle_deg;

    // The level (or band) of an altitude word; NaN for "unchanged" (no word, so no level).
    double level(std::int64_t altitude) const { return altitude >= 0 ? levels[static_cast<std::size_t>(altitude)] : NaN; }
    double band(std::int64_t altitude) const { return altitude >= 0 ? bands[static_cast<std::size_t>(altitude)] : NaN; }
};

// Whether an aircraft at `height_m` (above E) is under the height `level_m` (above E) by more than the band of
// the level nearest `level_m` — the one reading of "under the missed approach altitude M" that the procedure masks'
// rule 14 and the separation mask share. A NaN `level_m` (no M published) is never under.
inline bool under_level(const Vocabulary& v, double level_m, double height_m) {
    if (std::isnan(level_m)) return false;
    std::size_t nearest = 0;
    for (std::size_t j = 1; j < static_cast<std::size_t>(v.no_level_off); ++j)
        if (std::fabs(v.levels[j] - level_m) < std::fabs(v.levels[nearest] - level_m)) nearest = j;
    return height_m < level_m - v.bands[nearest];
}

// The words of `column` in the order every mask answers in (`grammar.column_words`): "unchanged" first; in the runway
// column then "go-around" and the candidates 0..candidates-1; in the others the classes 0..count-1.
inline std::int64_t column_width(const Vocabulary& vocabulary, int column, std::int64_t candidates) {
    return column == RUNWAY ? 2 + candidates : 1 + vocabulary.class_counts[column];
}

// The place of "go-around" in the runway column's order (`column_word` below: index 1).
constexpr std::int64_t RUNWAY_GO_AROUND_PLACE = 1;

// The word at place `index` of `column_width`'s order.
inline std::int64_t column_word(int column, std::int64_t index) {
    if (index == 0) return UNCHANGED;
    if (column == RUNWAY) return index == 1 ? RUNWAY_GO_AROUND : index - 2;
    return index - 1;
}

}  // namespace masks
