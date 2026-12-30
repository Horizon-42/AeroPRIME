"""Which values may be said at an instruction step — the vocabulary's grammar. It has one definition (the C++
`check_row`): `apply` checks a row with it (the labeller, the closed-loop reading), and `column_mask` builds from it the
feasibility mask of the policy's constrained decoding. The same rules are checked in labelling and are a mask in
decoding.

THE CODE IS C++ (`simulation/vocabulary/cpp/`, the module `_masks_cpp`): the rules, the column mask and the order of each
column's words are computed there. This module is their Python face: it holds the
words' tables (`vocabulary`), refuses by name the values that are no words of the vocabulary, turns a broken rule into
`Ungrammatical` with its message (`BROKEN`), and passes the arrays.

A step is one row of five words (`UNCHANGED` where a column says nothing). The words in force (`InForce`) carry the
runway in force R and the go-around state G beside the last word of each other column. The rules:

1. The first step says a value in every column; the runway column says a candidate.
2. The runway column: a candidate k after the first step with G false only when k ≠ R (the word in force is not
   said again); with G true any candidate, R included — it ends G; "go-around" only with G false (and never at the
   first step). There is no runway lock.
3. When an altitude or angle word is said, the level T in force and the angle in force agree at the aircraft's height:
   a T more than its band below the aircraft needs a descent class, more than its band above it the climb class. Both
   are heights above the airport elevation E.
4. "No level-off" needs a descent class in force or in the same row.
5. "No level-off" is not said while G is true: a runway word ends G first — in the same row (the runway column
   comes first) or earlier.
6. A step that says "go-around" while "no level-off" is in force also says a level at or above the aircraft: not
   more than its band below it (read as rule 3 reads it). Within its band the row may level off; more than its band
   above it, rule 3 makes the row climb. With rule 5, "no level-off" is never in force while G is true. Whether a
   go-around must climb is the procedure masks' (rules 13, 14: under the missed approach altitude it climbs).

A rule broken raises `Ungrammatical` with a fixed reason (counted by the labeller as a refusal).

THE MASK. The policy draws a row column by column (one primitive after the other). `column_mask` gives, for every word
of the column asked ("unchanged" and, in the runway column, "go-around" included), whether some words of the later
columns, each among the words the caller permits there (all, when not given), make the row pass `apply` after the
earlier columns' words: a check with the later columns "unchanged" would refuse good words (a level below the aircraft,
which a descent class in the angle column makes grammatical), and the permitted words of the later columns make sure
that a row never reaches a column with no permitted word. It is `apply` itself: the C++ mask evaluates the same
`check_row`, for a batch of aircraft, on every completion of the later columns that can change the answer.

**The property the mask rests on**: a heading or a speed word enters the rules only through rule 1 — at the first step
every column says a word; after it, any word passes. So a heading or speed column asked is evaluated at "unchanged" and
at one said word that stands for every said word; and a later heading or speed column is no column of the completions:
it adds one condition for each aircraft — some permitted word of it, a said one at the first step — and a said word
stands in for it in the rules. The rules are then evaluated on the completions of the later runway, altitude and angle
columns only. The tests compare the mask with every completion through `apply` (the mask's definition): a change of
rules 1–6 that reads a heading or speed word anywhere else breaks the property, those tests fail, and the mask changes
with the rules.

Design: vocabulary.md §3.2, §3.7, §6 (D12, D14, D27, D58, D62, D80, D87); multi_control.md §3.3 (D186).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from vocabulary.words import (
    ALTITUDE,
    ANGLE,
    ANGLE_LEVEL,
    COLUMNS,
    HEADING,
    RUNWAY,
    RUNWAY_GO_AROUND,
    SPEED,
    UNCHANGED,
    Words,
)

try:
    from vocabulary import _masks_cpp as cpp
except ImportError as missing:
    raise ImportError("the masks' C++ module is not built in this checkout; from the repository root, in the aeroviz env: "
                      "cmake -S simulation/vocabulary/cpp -B simulation/vocabulary/cpp/build && "
                      "cmake --build simulation/vocabulary/cpp/build -j") from missing

# The C++ module writes the words' constants a second time (it cannot import them): stop here if they differ.
if (cpp.UNCHANGED, cpp.RUNWAY_GO_AROUND, cpp.ANGLE_LEVEL, cpp.COLUMNS) != (
        UNCHANGED, RUNWAY_GO_AROUND, ANGLE_LEVEL, (RUNWAY, HEADING, ALTITUDE, ANGLE, SPEED)):
    raise ImportError("simulation/vocabulary/cpp/include/masks/vocabulary.hpp's constants differ from simulation/vocabulary/words.py's")


class Ungrammatical(ValueError):
    """A step the grammar refuses; ``reason`` is a fixed category, ``detail`` says what was found."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class InForce:
    """The words in force after a step: the runway in force R (a candidate's index), the go-around state G, and the
    last word said in each of the other columns."""

    runway: int
    go_around: bool
    heading: int
    altitude: int
    angle: int
    speed: int


#: The message of each rule a step can break, by the C++ name of the rule (`cpp.BROKEN_NAMES`, in the order the rules
#: are read): the reason (the labeller counts refusals by it) and what was found.
BROKEN = {
    "first_incomplete": ("first step incomplete", "no word for {missing}"),
    "first_not_candidate": ("runway word not permitted", "the first step says {runway}, not a candidate"),
    "go_around_in_go_around": ("runway word not permitted", "go-around while a go-around is in force"),
    "go_around_not_above": ("go-around without a level above",
                            "\"no level-off\" in force at {height:.0f} m above the airport (rule 6)"),
    "not_candidate": ("runway word not permitted", "{runway} is not a candidate of {candidates}"),
    "runway_in_force": ("runway word not permitted", "runway {runway} is already in force"),
    "no_level_off_in_go_around": ("no level-off during a go-around", "a runway word ends the go-around first (rule 5)"),
    "no_level_off_no_descent": ("no level-off without a descent", "angle class {angle} in force (rule 4)"),
    "altitude_angle_disagree": ("altitude and angle incompatible",
                                "target {target:.0f} m at {height:.0f} m above the airport with angle class "
                                "{angle}{level}"),
}
if tuple(BROKEN) != cpp.BROKEN_NAMES:
    raise ImportError(f"the grammar's messages {tuple(BROKEN)} are not the C++ rules {cpp.BROKEN_NAMES}")


@functools.lru_cache(maxsize=None)
def vocabulary(words: Words) -> Any:
    """What the C++ rules read of ``words`` (`cpp.Vocabulary`), built once per `Words`: each altitude word's level above
    E and the half width of its band, by the word's value ("no level-off": no level, NaN; its band the lowest level's,
    `Words.altitude_tolerance_m`), each column's classes, and each heading word's track relative to the course
    (`Words.heading_relative_deg`, the procedure masks' rule 4) and each angle word's nominal angle (`Words.angle_deg`,
    the procedure masks' rule 12)."""
    counts = words.class_counts()
    return cpp.Vocabulary(levels=[*map(float, words.altitude_levels), math.nan],
                          bands=[*map(float, words.altitude_tolerances), float(words.altitude_tolerances[0])],
                          no_level_off=words.altitude_no_level_off, n_descent=words.n_descent,
                          angle_climb=words.angle_climb,
                          class_counts=[0, *(counts[COLUMNS[c]] for c in (HEADING, ALTITUDE, ANGLE, SPEED))],
                          heading_relative_deg=[words.heading_relative_deg(k) for k in range(words.n_heading)],
                          angle_deg=[words.angle_deg(k) for k in range(words.angle_climb + 1)])


def in_force_arrays(in_force: Sequence[InForce | None]) -> tuple[np.ndarray, ...]:
    """The words in force of a batch as the C++ masks read them: ``(first, runway, go_around, altitude, angle)``, each
    ``[B]`` (None: the first step, the other fields then not read)."""
    first = np.array([f is None for f in in_force], dtype=bool)
    before = [f or _NOTHING for f in in_force]
    return (first, np.array([f.runway for f in before], dtype=np.int64),
            np.array([f.go_around for f in before], dtype=bool), np.array([f.altitude for f in before], dtype=np.int64),
            np.array([f.angle for f in before], dtype=np.int64))


#: The words in force before the first step (none: every column "unchanged").
_NOTHING = InForce(UNCHANGED, False, UNCHANGED, UNCHANGED, UNCHANGED, UNCHANGED)


def _require_altitudes(values: Any, words: Words) -> None:
    """An altitude word outside the grid ("unchanged" to "no level-off") is refused by name, in `apply` and in
    `column_mask` alike: it is no word of the vocabulary."""
    values = np.asarray(values)
    outside = values[(values < UNCHANGED) | (values > words.altitude_no_level_off)]
    if len(outside):
        raise ValueError(f"altitude class {int(outside[0])} outside 0..{words.altitude_no_level_off}")


def _require_words(step: Sequence[int], words: Words) -> None:
    """A heading, altitude, angle or speed word outside its column's words ("unchanged" to the column's last class) is
    refused by name in `apply`: it is no word of the vocabulary. The runway column's values are the
    rules' own (rules 1, 2)."""
    counts = words.class_counts()
    for column in (HEADING, ALTITUDE, ANGLE, SPEED):
        if not UNCHANGED <= step[column] < counts[COLUMNS[column]]:
            raise ValueError(f"{COLUMNS[column]} class {step[column]} outside 0..{counts[COLUMNS[column]] - 1}")


def require_values(step: Sequence[int], words: Words, n_candidates: int) -> None:
    """Every word of ``step`` is a value of its column: the runway column "unchanged", "go-around" or one
    of the airport's ``n_candidates`` candidates, the others their words (`_require_words`); refused by name
    (`ValueError`). The rules are not read: a done or halted flight's row is checked here and not by them."""
    _require_words(step, words)
    if not (step[RUNWAY] in (UNCHANGED, RUNWAY_GO_AROUND) or 0 <= step[RUNWAY] < n_candidates):
        raise ValueError(f"runway value {step[RUNWAY]} is neither unchanged, go-around nor one of {n_candidates} candidates")


def apply(in_force: InForce | None, step: Sequence[int], height_m: float, words: Words,
          n_candidates: int) -> InForce:
    """The words in force after ``step`` (five words) is said after ``in_force`` (None: ``step`` is the first step) to
    an aircraft ``height_m`` above the airport elevation E, at an airport of ``n_candidates`` candidate runways;
    refused by `Ungrammatical` (module docstring)."""
    step = [int(v) for v in step]
    if len(step) != len(COLUMNS):
        raise ValueError(f"a step has {len(COLUMNS)} words, got {len(step)}")
    _require_words(step, words)
    before = _NOTHING if in_force is None else in_force
    code, runway, go_around, altitude, angle = cpp.check_row(
        vocabulary(words), in_force is None, before.runway, before.go_around, before.altitude, before.angle, step,
        float(height_m), n_candidates)
    if code:
        reason, detail = BROKEN[cpp.BROKEN_NAMES[code - 1]]
        target = vocabulary(words).levels[altitude] if altitude >= 0 else math.nan
        raise Ungrammatical(reason, detail.format(
            missing=[COLUMNS[c] for c, value in enumerate(step) if value == UNCHANGED], runway=step[RUNWAY],
            candidates=n_candidates, height=height_m, angle=angle, target=target,
            level=" (level)" if angle == ANGLE_LEVEL else ""))
    heading = before.heading if step[HEADING] == UNCHANGED else step[HEADING]
    speed = before.speed if step[SPEED] == UNCHANGED else step[SPEED]
    return InForce(runway=int(runway), go_around=bool(go_around), heading=heading, altitude=int(altitude),
                   angle=int(angle), speed=speed)


def column_words(column: int, words: Words, n_candidates: int) -> np.ndarray:
    """The words of ``column`` in the order of `column_mask`'s answer: "unchanged" first; in the runway column then
    "go-around" and the candidates; in the others the column's classes ("no level-off" and "unspecified" last, as
    `Words` numbers them)."""
    return cpp.column_words(vocabulary(words), column, n_candidates)


def column_mask(in_force: Sequence[InForce | None], said: np.ndarray, column: int, height_m: np.ndarray,
                n_candidates: Sequence[int], words: Words, permitted: Mapping[int, np.ndarray] | None = None
                ) -> np.ndarray:
    """The feasibility mask of one column, for a batch of aircraft: ``[B, words]`` (`column_words` of the batch's most
    candidates; a candidate an aircraft's airport does not have is never permitted): whether each word of ``column`` can
    be said after the words in force ``in_force`` (None: the first step) and the earlier columns' words ``said``
    (``[B, column]``), to an aircraft ``height_m`` above E — whether some words of the later columns, each among
    ``permitted[c]`` (``[B, words of column c]``, `column_words` order; every word where not given), make the row pass
    `apply` (module docstring). The later heading and speed columns are each one condition of an aircraft, the later
    altitude and angle columns the completions the rules are evaluated on (module docstring: the property; computed in
    C++, `cpp.column_mask`)."""
    batch = len(in_force)
    said = np.asarray(said, dtype=np.int64).reshape(batch, column)
    if column > ALTITUDE:
        _require_altitudes(said[:, ALTITUDE], words)
    later = list(range(column + 1, len(COLUMNS)))
    permitted = dict(permitted or {})
    if set(permitted) - set(later):
        raise ValueError(f"permitted words are for the later columns {later}, got {sorted(permitted)}")
    return cpp.column_mask(vocabulary(words), in_force_arrays(in_force), said, column,
                           np.asarray(height_m, dtype=np.float64), np.asarray(list(n_candidates), dtype=np.int64),
                           [permitted.get(c) for c in range(len(COLUMNS))])
