// The grammar: which words may be said at a step (vocabulary §3.2 table, §3.7 rules; D62). The one definition of
// the rules: `simulation/vocabulary/grammar.py` checks a row with `check_row` (`apply`: the labeller, the closed-loop reading,
// the words heard) and gives a speaker's mask with `column_mask`. The rules themselves are written in the docstring of
// `simulation/vocabulary/grammar.py`; this file says how they are computed.
//
// THE MASK. A speaker says a row column by column. For each word of the column asked, the mask says whether some words
// of the later columns, each among the words the caller permits there, make the row pass the rules. The heading and
// speed words enter the rules only through rule 1 (at the first step every column says a word) and rule 7 (after it,
// any word but the one in force passes), so a heading or speed column is evaluated at "unchanged" and at one said word
// not in force that stands for every such word (the word in force is then refused), and a later heading or speed column
// is one condition per aircraft (some permitted word of it: a said one at the first step, after it "unchanged" or a
// said one not in force). The rules are then evaluated on every completion of the later altitude column: at most
// (altitude words) evaluations of `check_row` for each aircraft and word asked.
//
// C++ NOTES FOR THE READER
// - `struct` is a class whose members are public: here plain records of values, as a Python dataclass.
// - `std::array<std::int64_t, COLUMN_COUNT>` is an array of fixed length known at compile time; it lives inside the
//   struct (no heap allocation), unlike `std::vector`.
// - `std::optional<T>` holds a T or nothing, as `T | None` in Python: `if (m)` asks whether it holds one, `*m` reads it.
// - A function that takes `const Vocabulary&` receives a reference: the caller's object itself, not a copy, and `const`
//   promises not to change it.
#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "masks/base/views.hpp"
#include "masks/base/vocabulary.hpp"

namespace masks {

// The rules a step can break, in the order they are read (the first broken one is the answer). `check_row` returns
// 0 for a step that passes, else 1 + the place of the rule here. The Python face holds the message of each by its name
// (`BROKEN_NAMES`, `grammar.BROKEN`).
enum Broken : int {
    PASSES = 0,
    FIRST_INCOMPLETE = 1,         // rule 1: the first step says a word in every column
    FIRST_NOT_CANDIDATE = 2,      // rule 1: the first step's runway word is a candidate
    GO_AROUND_IN_GO_AROUND = 3,   // rule 2: "go-around" only with G false
    NOT_CANDIDATE = 4,            // rule 2: a runway word is a candidate
    RUNWAY_IN_FORCE = 5,          // rule 2: the runway in force is not said again (G false)
    WORD_IN_FORCE = 6,            // rule 7: a word in force is not said again (a heading word: under its runway)
    OUT_OF_REACH = 7,             // rule 3: the altitude band (and the value said) within its kind's interval
};
constexpr int BROKEN_COUNT = 7;
// The names of the broken rules 1..BROKEN_COUNT (index 0 is rule 1), as the Python face keys its messages.
extern const char* const BROKEN_NAMES[BROKEN_COUNT];

// A level said further than this outside [L, U], or an angle further than `REACH_ROUNDOFF_DEG` outside its interval,
// breaks rule 3 (round-off of a value computed by the same model in another order: `vocabulary.reach`).
constexpr double REACH_ROUNDOFF_M = 1e-6;
constexpr double REACH_ROUNDOFF_DEG = 1e-9;

// The words in force before a step (`grammar.InForce`, the columns the rules read): the runway in force R, the
// go-around state G, the heading, altitude and speed words, and the runway in force when the heading word was said
// (`heading_runway`: a heading word is a track relative to its runway's course). `first`: no step said yet; the other
// fields are then not read.
struct InForce {
    bool first = true;
    std::int64_t runway = UNCHANGED;
    bool go_around = false;
    std::int64_t heading = UNCHANGED;
    std::int64_t altitude = UNCHANGED;
    std::int64_t speed = UNCHANGED;
    std::int64_t heading_runway = UNCHANGED;
};

using Step = std::array<std::int64_t, COLUMN_COUNT>;

// The values an altitude word may say at a step (notes/two_tier4_offset_stage_b_handover.zh.md §2.4): a level class's
// levels [lower, upper], metres above E (the procedure masks' floors and ceilings where a speaker applies them, within
// the reach); an angle class's path angles [angle_lowest, angle_steepest], degrees descending positive (those whose
// ramp and stop point stay within the bounds, `reach::angle_interval_deg`; empty: +inf, -inf). A NaN end bounds
// nothing on its side.
struct Reach {
    double lower = NaN;
    double upper = NaN;
    double angle_lowest = NaN;
    double angle_steepest = NaN;
};

// The reach of a batch of aircraft, one array per field, each [B].
struct ReachBatch {
    const double* lower = nullptr;
    const double* upper = nullptr;
    const double* angle_lowest = nullptr;
    const double* angle_steepest = nullptr;

    Reach at(std::size_t b) const { return Reach{lower[b], upper[b], angle_lowest[b], angle_steepest[b]}; }
};

// What `check_row` answers: the rule broken (`Broken`; PASSES when none) and the words in force after the step.
struct After {
    int code = PASSES;
    std::int64_t runway = UNCHANGED;
    bool go_around = false;
    std::int64_t altitude = UNCHANGED;
};

// The rules on `step` said after `in_force` within the reach `reach`, at an airport of `candidates` runways. The words
// of the step are assumed to be values of their columns (the Python face refuses others by name first).
// `said_value`: the value the step's altitude word says (its class at its position, or a position alone in the class
// in force: a level in metres above E, or a path angle in degrees); NaN where it says none, or where a caller asks of
// the class alone (the mask).
After check_row(const Vocabulary& vocabulary, const InForce& in_force, const Step& step, double said_value,
                const Reach& reach, std::int64_t candidates);

// The words in force of a batch of aircraft, one array per field, each [B].
struct InForceBatch {
    const bool* first = nullptr;
    const std::int64_t* runway = nullptr;
    const bool* go_around = nullptr;
    const std::int64_t* heading = nullptr;
    const std::int64_t* altitude = nullptr;
    const std::int64_t* speed = nullptr;
    const std::int64_t* heading_runway = nullptr;
    std::size_t size = 0;

    InForce at(std::size_t b) const {
        return InForce{first[b], runway[b], go_around[b], heading[b], altitude[b], speed[b], heading_runway[b]};
    }
};

// For each column, the words a caller permits there, [B, column_width] (nothing: every word).
using ColumnMasks = std::array<std::optional<Matrix<const bool>>, COLUMN_COUNT>;

// D62 for a batch: [B, column_width(column, most candidates)] whether each word of `column` can be said after the
// words in force and the row's earlier words `said` ([B, column]) within each aircraft's reach (`reach`) — whether some words of the later columns, each among `permitted` (only the later columns are read), make the
// row pass `check_row` on the classes alone. A candidate beyond an aircraft's own airport is never permitted to it
// (rule 2 refuses it).
BoolMatrix column_mask(const Vocabulary& vocabulary, const InForceBatch& in_force, Matrix<const std::int64_t> said,
                       int column, const ReachBatch& reach, const std::int64_t* candidates,
                       const ColumnMasks& permitted);

// `prior.speaker.runway_after` for one aircraft: the runway and G in force after its runway word `word`, given its
// words in force before the row (the runway in force for "unchanged" and "go-around"; at the first step, where those
// are never said, candidate 0 stands for the procedure masks of a row that says no candidate — the grammar refuses
// such a row). A candidate beyond the aircraft's airport is read on its last candidate, a stand-in that decides
// nothing (the grammar never permits it).
struct RunwayAfter {
    std::int64_t runway;
    bool go_around;
};
RunwayAfter runway_after(std::int64_t word, const InForce& before, std::int64_t candidates);

// At most `most` go-arounds a flight (free generation; `prior.speaker.MOST_GO_AROUNDS`): [B, column_width(RUNWAY,
// most_candidates)] every runway word permitted, "go-around" only to an aircraft that has said fewer than `most`
// (`go_arounds` [B]).
BoolMatrix go_around_bound(const Vocabulary& vocabulary, const std::int64_t* go_arounds, std::size_t batch,
                           std::int64_t most, std::int64_t most_candidates);

}  // namespace masks
