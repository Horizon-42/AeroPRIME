"""Which values may be said at an instruction step — the vocabulary's grammar. It has one definition (the C++
`check_row`): `apply` checks a row with it (the labeller, the closed-loop reading), and `column_mask` builds from it the
feasibility mask of the policy's constrained decoding. The same rules are checked in labelling and are a mask in
decoding.

THE CODE IS C++ (`simulation/vocabulary/cpp/`, the module `_masks_cpp`): the rules, the column mask and the order of each
column's words are computed there. This module is their Python face: it holds the
words' tables (`vocabulary`), refuses by name the values that are no words of the vocabulary, turns a broken rule into
`Ungrammatical` with its message (`BROKEN`), and passes the arrays.

A step is one row of four words (`UNCHANGED` where a column says nothing). The words in force (`InForce`) carry the
runway in force R and the go-around state G beside the last word of each other column. The rules:

1. The first step says a value in every column; the runway column says a candidate.
2. The runway column: a candidate k after the first step with G false only when k ≠ R (the word in force is not
   said again); with G true any candidate, R included — it ends G; "go-around" only with G false (and never at the
   first step). There is no runway lock.
3. The altitude class in force after the step — the one said, or the one in force when the step says none — has its
   band meet the values its kind may say (notes/two_tier4_offset_stage_b_handover.zh.md §2.4; `Reach`): a level
   class the levels [L, U], the procedure masks' floor and ceiling within the step's reach (the executor captures the
   level over as many steps as it takes); an angle class the path angles of one step whose ramp and stop point after
   it stay within that floor and ceiling (`reach::angle_interval_deg`). A value the step says (its class at a new
   position, or a position alone) lies in its kind's interval (within `cpp.REACH_ROUNDOFF_M` / `REACH_ROUNDOFF_DEG`).
   A row that holds the angle in force says no value: its class's band meets the interval, and the speaker gives a
   new position where the angle in force has left it (`masks.speaker`; the user, 2026-12-07). An end not given bounds
   nothing: a labelled sentence of observed words is checked with no bound, a closed-loop row (`apply`) within the
   reach. L > U is refused by name (no level can be said); the masks never give one (`within_reach`, C++: a floor out
   of reach is the highest reachable height).
7. After the first step, a heading, altitude or speed word is not the word in force in its column: "unchanged" is the
   one way to keep it (the user, 2026-12-01). The executor starts a word's clock again at a word said again, so a
   second way to keep a word would fly otherwise; no labelled sentence says one. A heading word is a track relative to
   its runway's course (D46, D48): it is the word in force only under the runway it was said under
   (`InForce.heading_runway`), so after a change of runway its class may be said again (a new track).

Rules 4–6 (the angle column's) are deleted with the column (the user, 2026-12-06); rule 7 keeps its number. Rule 8
(a continue class in force always says a new position) is deleted with the continue classes (the user, 2026-12-07:
an angle is held as it is flown).

A rule broken raises `Ungrammatical` with a fixed reason (counted by the labeller as a refusal).

THE MASK. The policy draws a row column by column (one primitive after the other). `column_mask` gives, for every word
of the column asked ("unchanged" and, in the runway column, "go-around" included), whether some words of the later
columns, each among the words the caller permits there (all, when not given), make the row pass `apply` after the
earlier columns' words: a check with the later columns "unchanged" would refuse good words (the runway in force said
again before a new class in reach), and the permitted words of the later columns make sure that a row never reaches a
column with no permitted word. The mask reads the classes alone (a class whose band meets [L, U]); the speaker keeps
the position it draws within [L, U]. It is `apply` itself: the C++ mask evaluates the same
`check_row`, for a batch of aircraft, on every completion of the later columns that can change the answer.

**The property the mask rests on**: a heading or a speed word enters the rules only through rule 1 — at the first step
every column says a word — and rule 7 — after it, any word but the one in force passes. So a heading or speed column
asked is evaluated at "unchanged" and at one said word not in force that stands for every such word, the word in force
then refused; and a later heading or speed column is no column of the completions: it adds one condition for each
aircraft — some permitted word of it: a said one at the first step, after it "unchanged" or a said one not in force —
and a said word not in force stands in for it in the rules. The rules are then evaluated on the completions of the
later altitude column only. The tests compare the mask with every completion through `apply` (the mask's definition):
a change of the rules that reads a heading or speed word anywhere else breaks the property, those tests fail, and the
mask changes with the rules.

Design: vocabulary.md §3.2, §3.7, §6 (D12, D14, D27, D58, D62, D80, D87); multi_control.md §3.3 (D186).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from vocabulary.words import (ALTITUDE, ANGLE_CLASSES, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED,
                              Words)

try:
    from vocabulary import _masks_cpp as cpp
except ImportError as missing:
    raise ImportError("the masks' C++ module is not built in this checkout; from the repository root, in the aeroviz env: "
                      "cmake -S simulation/vocabulary/cpp -B simulation/vocabulary/cpp/build && "
                      "cmake --build simulation/vocabulary/cpp/build -j") from missing

# The C++ module writes the words' constants a second time (it cannot import them): stop here if they differ.
if (cpp.UNCHANGED, cpp.RUNWAY_GO_AROUND, cpp.COLUMNS, cpp.ANGLE_CLASSES) != (
        UNCHANGED, RUNWAY_GO_AROUND, (RUNWAY, HEADING, ALTITUDE, SPEED), ANGLE_CLASSES):
    raise ImportError("simulation/vocabulary/cpp/include/masks/base/vocabulary.hpp's constants differ from "
                      "simulation/vocabulary/words.py's")

class Reach(NamedTuple):
    """The values an altitude word may say (rule 3): a level class's levels [``lower``, ``upper``] (m above E), an
    angle class's path angles [``angle_lowest``, ``angle_steepest``] (degrees, descending positive; empty: +inf,
    -inf). NaN: no bound on that side. Floats for one aircraft, ``[B]`` arrays for a batch."""

    lower: Any
    upper: Any
    angle_lowest: Any
    angle_steepest: Any


#: No bound on the values an altitude word may say (rule 3): a labelled sentence of observed words.
NO_REACH = Reach(math.nan, math.nan, math.nan, math.nan)


class Ungrammatical(ValueError):
    """A step the grammar refuses; ``reason`` is a fixed category, ``detail`` says what was found."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class InForce:
    """The words in force after a step: the runway in force R (a candidate's index), the go-around state G, the
    last word said in each of the other columns, and the runway in force when the heading word was said
    (``heading_runway``, rule 7)."""

    runway: int
    go_around: bool
    heading: int
    altitude: int
    speed: int
    heading_runway: int


#: The message of each rule a step can break, by the C++ name of the rule (`cpp.BROKEN_NAMES`, in the order the rules
#: are read): the reason (the labeller counts refusals by it) and what was found.
BROKEN = {
    "first_incomplete": ("first step incomplete", "no word for {missing}"),
    "first_not_candidate": ("runway word not permitted", "the first step says {runway}, not a candidate"),
    "go_around_in_go_around": ("runway word not permitted", "go-around while a go-around is in force"),
    "not_candidate": ("runway word not permitted", "{runway} is not a candidate of {candidates}"),
    "runway_in_force": ("runway word not permitted", "runway {runway} is already in force"),
    "word_in_force": ("word in force said again", "{again} already in force (rule 7)"),
    "out_of_reach": ("altitude out of reach",
                     "altitude class {altitude} (value said {said:.2f} {unit}) outside [{lower:.2f}, {upper:.2f}] {unit} "
                     "(rule 3)"),
}
if tuple(BROKEN) != cpp.BROKEN_NAMES:
    raise ImportError(f"the grammar's messages {tuple(BROKEN)} are not the C++ rules {cpp.BROKEN_NAMES}")


@functools.lru_cache(maxsize=None)
def vocabulary(words: Words) -> Any:
    """What the C++ rules read of ``words`` (`cpp.Vocabulary`), built once per `Words`: each altitude class's band
    (lower edge, width) and a level class's level above E and the half width of its tolerance (NaN for an angle class)
    — the angle classes, then the level classes (`Words`, THE TWO KINDS) —, each column's classes, and each heading
    class's track relative to the course (`Words.heading_relative_deg`, the procedure masks' rule 4)."""
    counts = words.class_counts()
    none = [math.nan] * ANGLE_CLASSES
    return cpp.Vocabulary(levels=[*none, *map(float, words.altitude_levels)],
                          bands=[*none, *map(float, words.altitude_tolerances)],
                          lowers=[*map(float, words.lower[ALTITUDE])], widths=[*map(float, words.width[ALTITUDE])],
                          class_counts=[0, *(counts[COLUMNS[c]] for c in (HEADING, ALTITUDE, SPEED))],
                          heading_relative_deg=[words.heading_relative_deg(k) for k in range(words.n_heading)])


def in_force_arrays(in_force: Sequence[InForce | None]) -> tuple[np.ndarray, ...]:
    """The words in force of a batch as the C++ masks read them: ``(first, runway, go_around, heading, altitude,
    speed, heading_runway)``, each ``[B]`` (None: the first step, the other fields then not read)."""
    first = np.array([f is None for f in in_force], dtype=bool)
    before = [f or _NOTHING for f in in_force]
    return (first, np.array([f.runway for f in before], dtype=np.int64),
            np.array([f.go_around for f in before], dtype=bool),
            *(np.array([getattr(f, name) for f in before], dtype=np.int64)
              for name in ("heading", "altitude", "speed", "heading_runway")))


#: The words in force before the first step (none: every column "unchanged").
_NOTHING = InForce(UNCHANGED, False, UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)


def _require_altitudes(values: Any, words: Words) -> None:
    """An altitude word outside the grid ("unchanged" to the last class) is refused by name, in `apply` and in
    `column_mask` alike: it is no word of the vocabulary."""
    values = np.asarray(values)
    outside = values[(values < UNCHANGED) | (values >= words.n_altitude_classes)]
    if len(outside):
        raise ValueError(f"altitude class {int(outside[0])} outside 0..{words.n_altitude_classes - 1}")


def _require_words(step: Sequence[int], words: Words) -> None:
    """A heading, altitude or speed word outside its column's words ("unchanged" to the column's last class) is
    refused by name in `apply`: it is no word of the vocabulary. The runway column's values are the
    rules' own (rules 1, 2)."""
    counts = words.class_counts()
    for column in (HEADING, ALTITUDE, SPEED):
        if not UNCHANGED <= step[column] < counts[COLUMNS[column]]:
            raise ValueError(f"{COLUMNS[column]} class {step[column]} outside 0..{counts[COLUMNS[column]] - 1}")


def require_values(step: Sequence[int], words: Words, n_candidates: int) -> None:
    """Every word of ``step`` is a value of its column: the runway column "unchanged", "go-around" or one
    of the airport's ``n_candidates`` candidates, the others their words (`_require_words`); refused by name
    (`ValueError`). The rules are not read: a done or halted flight's row is checked here and not by them."""
    _require_words(step, words)
    if not (step[RUNWAY] in (UNCHANGED, RUNWAY_GO_AROUND) or 0 <= step[RUNWAY] < n_candidates):
        raise ValueError(f"runway value {step[RUNWAY]} is neither unchanged, go-around nor one of {n_candidates} candidates")


def said_value(step_altitude: int, position: float, in_force: InForce | None, words: Words) -> float:
    """The value a step's altitude word says (rule 3): its class at ``position``, or ``position`` alone in the class in
    force — a level (m above E) or a path angle (deg); NaN where it says none. A class said without its position, or a
    position alone with no class in force, is refused by name."""
    if step_altitude == UNCHANGED and math.isnan(position):
        return math.nan
    if math.isnan(position):
        raise ValueError("an altitude word says its position (rule 3 reads the target)")
    index = step_altitude if step_altitude != UNCHANGED else (UNCHANGED if in_force is None else in_force.altitude)
    if index == UNCHANGED:
        raise ValueError("an altitude position alone with no altitude class in force")
    return words.band_value(ALTITUDE, index, position)


def apply(in_force: InForce | None, step: Sequence[int], words: Words, n_candidates: int,
          altitude_position: float = math.nan, reach_m: Reach = NO_REACH) -> InForce:
    """The words in force after ``step`` (four words) is said after ``in_force`` (None: ``step`` is the first step), at
    an airport of ``n_candidates`` candidate runways; ``altitude_position``: the altitude column's position said in the
    step (NaN: none; rule 3 reads the value, `said_value`); ``reach_m``: the values an altitude word may say (rule 3,
    `Reach`; NaN: no bound on that side, `NO_REACH`). Refused by `Ungrammatical` (module docstring)."""
    step = [int(v) for v in step]
    if len(step) != len(COLUMNS):
        raise ValueError(f"a step has {len(COLUMNS)} words, got {len(step)}")
    _require_words(step, words)
    before = _NOTHING if in_force is None else in_force
    said = said_value(step[ALTITUDE], float(altitude_position), in_force, words)
    heights = tuple(float(v) for v in reach_m)
    code, runway, go_around, altitude = cpp.check_row(
        vocabulary(words), in_force is None, before.runway, before.go_around, before.heading, before.altitude,
        before.speed, before.heading_runway, step, said, heights, n_candidates)
    if code:
        reason, detail = BROKEN[cpp.BROKEN_NAMES[code - 1]]
        level = altitude != UNCHANGED and words.is_level_class(int(altitude))
        lower, upper = heights[:2] if level else heights[2:]
        raise Ungrammatical(reason, detail.format(
            missing=[COLUMNS[c] for c, value in enumerate(step) if value == UNCHANGED], runway=step[RUNWAY],
            candidates=n_candidates, altitude=altitude, said=said, unit="m above the airport" if level else "deg",
            lower=lower, upper=upper,
            # the words rule 7 refused, for the message: a mirror of `check_row`'s WORD_IN_FORCE (grammar.cpp)
            again=", ".join(f"{COLUMNS[c]} class {step[c]}" for c in (HEADING, ALTITUDE, SPEED)
                            if step[c] != UNCHANGED and step[c] == getattr(before, COLUMNS[c])
                            and (c != HEADING or runway == before.heading_runway))))
    heading = before.heading if step[HEADING] == UNCHANGED else step[HEADING]
    speed = before.speed if step[SPEED] == UNCHANGED else step[SPEED]
    heading_runway = before.heading_runway if step[HEADING] == UNCHANGED else int(runway)
    return InForce(runway=int(runway), go_around=bool(go_around), heading=heading, altitude=int(altitude),
                   speed=speed, heading_runway=heading_runway)


def column_words(column: int, words: Words, n_candidates: int) -> np.ndarray:
    """The words of ``column`` in the order of `column_mask`'s answer: "unchanged" first; in the runway column then
    "go-around" and the candidates; in the others the column's classes (the altitude's angle
    classes, then its level classes, as `Words` numbers them)."""
    return cpp.column_words(vocabulary(words), column, n_candidates)


def column_mask(in_force: Sequence[InForce | None], said: np.ndarray, column: int,
                reach_m: Reach, n_candidates: Sequence[int], words: Words,
                permitted: Mapping[int, np.ndarray] | None = None) -> np.ndarray:
    """The feasibility mask of one column, for a batch of aircraft: ``[B, words]`` (`column_words` of the batch's most
    candidates; a candidate an aircraft's airport does not have is never permitted): whether each word of ``column`` can
    be said after the words in force ``in_force`` (None: the first step) and the earlier columns' words ``said``
    (``[B, column]``), within the heights ``reach_m`` (`Reach` of ``[B]`` arrays above E; NaN no bound: rule 3) — whether
    some words of the later columns, each among ``permitted[c]`` (``[B, words of column c]``, `column_words` order;
    every word where not given), make the row pass `apply` on the classes alone (module docstring). The later heading
    and speed columns are each one condition of an aircraft, the later altitude column the completions the rules are
    evaluated on (module docstring: the property; computed in C++, `cpp.column_mask`)."""
    batch = len(in_force)
    said = np.asarray(said, dtype=np.int64).reshape(batch, column)
    if column > ALTITUDE:
        _require_altitudes(said[:, ALTITUDE], words)
    later = list(range(column + 1, len(COLUMNS)))
    permitted = dict(permitted or {})
    if set(permitted) - set(later):
        raise ValueError(f"permitted words are for the later columns {later}, got {sorted(permitted)}")
    heights = tuple(np.asarray(v, dtype=np.float64) for v in reach_m)
    return cpp.column_mask(vocabulary(words), in_force_arrays(in_force), said, column, heights,
                           np.asarray(list(n_candidates), dtype=np.int64),
                           [permitted.get(c) for c in range(len(COLUMNS))])
