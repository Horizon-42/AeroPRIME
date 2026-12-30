"""The four primitives (columns) of an instruction step (a row of a sentence), and each primitive's class index ↔
physical target.

Every column has a value "unchanged" (`UNCHANGED`, stored as -1): no new instruction of that
kind at this step. The runway column is a POINTER into the airport's candidate list
(`vocabulary.airport`), so its classes are per airport and it has no decoder here; its one
other value is "go-around" (`RUNWAY_GO_AROUND`, stored as -2: "abandon this approach"), which
does not change the runway in force. The heading column's classes are RELATIVE to the course of the
runway in force: class k is the track ``course + k · step``, so a heading word is turned into
a track only with a course (`Words.heading_track_deg`). The altitude column's levels are heights
above the airport elevation E (the published field elevation, `AirportGeometry.elevation_m`):
a level is turned into a geometric MSL height only with E (`Words.altitude_msl_m`).

THE BANDS. A class of the heading, altitude or speed column covers a BAND of its column's values, and a word says its
class and a position p in the band (`vocabulary.positions`): the value is lower + p · width. The bands tile each column:
a speed class's is its speed ± half a step, a heading class's its relative heading ± half a step; an altitude level's
reaches half the gap to each neighbouring level (the outer levels: half their one gap on both sides) — the heights
`altitude_index` gives it; an angle class's is its range of path angles (THE ANGLE CLASSES). Every class has a band.

THE TWO KINDS OF ALTITUDE WORD (the user, 2026-12-06: the level classes; 2026-12-07: the continue classes became angle
classes). The altitude column says a path angle to fly or a level to capture. Its first `ANGLE_CLASSES` classes are the
ANGLE classes (THE ANGLE CLASSES); class `ANGLE_CLASSES` + k is the LEVEL class of level k (`n_altitude_levels` of
them). Under an angle class the aircraft flies the angle said, the change spread over the step after it is heard, until
a new altitude word; under a level class it captures its level, levelling off gradually, with no due time, and flies
level there until a new altitude word (`executor.vertical`). Either may be held (a row that says no altitude position);
the masks force a new position where the value in force leaves the row's interval (`vocabulary.grammar`).

THE ANGLE CLASSES (the user, 2026-12-07: the three signed classes of 2026-12-04). Path angles in degrees, descending
positive, over the ground: `CLIMB` [−climb_angle_max_deg, −level_angle_deg], `LEVEL_FLIGHT` [−level_angle_deg,
+level_angle_deg], `DESCENT` [level_angle_deg, descent_angle_max_deg] (`VocabularySpec`); the value lower + p · width
is the signed angle.

Design: vocabulary.md §3 (D8, D10, D22, D46, D48, D52, D58); notes/two_tier4_offset_stage_b_handover.zh.md §2.1.
"""

from __future__ import annotations


from typing import Sequence

import numpy as np
from geokit import math_enu_to_compass_deg, wrap180_deg

from vocabulary.spec import VocabularySpec

#: Thesis: the primitives rwy, hdg, alt, spd, the ordered set Q; a column is a primitive, a word one of its
#: values (design symbols.md).
COLUMNS = ("runway", "heading", "altitude", "speed")
RUNWAY, HEADING, ALTITUDE, SPEED = range(len(COLUMNS))
UNCHANGED = -1
#: The runway column's "go-around": every other value of the column is a candidate's index.
RUNWAY_GO_AROUND = -2
#: Every column, in `COLUMNS` order: the columns a speaker heats by default (the prior's `Speaker.heated`).
EVERY_COLUMN = tuple(range(len(COLUMNS)))


def require_heated(heated: Sequence[int]) -> None:
    """Refuse by name heated columns that are not columns, repeated, out of `COLUMNS` order or none."""
    if not heated or list(heated) != sorted(set(heated)) or not set(heated) <= set(EVERY_COLUMN):
        raise ValueError(f"heated columns {tuple(heated)}: some of {EVERY_COLUMN} ({', '.join(COLUMNS)}), each once, "
                         f"in order")


#: The columns whose classes have bands (every column but the runway's).
NUMBERED = (HEADING, ALTITUDE, SPEED)
#: The altitude column's angle classes (module docstring, THE ANGLE CLASSES), in the order of their angles; the level
#: classes follow them.
CLIMB, LEVEL_FLIGHT, DESCENT = range(3)
ANGLE_CLASSES = 3


class Words:
    """A spec's encoders and decoders. Encoding a value outside a column's range RAISES: the
    labeller turns that into a rejection with its reason, never a clamp."""

    def __init__(self, spec: VocabularySpec) -> None:
        self.spec = spec
        self.n_heading = int(round(360.0 / spec.heading_step_deg))
        levels = grid_levels(spec.altitude_segment_steps_m, spec.altitude_segment_tops_m)
        gaps = np.diff(levels)
        #: Every level's height (m above the airport elevation E) and its band's half width: half the larger gap to its
        #: neighbours — the largest rounding error a height said as it can carry — plus the fit residual. Inside a
        #: segment that is half the segment's step + 10 m (40 / 70 / 235 m); a segment's TOP level takes the heights up
        #: to half the next segment's step above it, so its band is that one's (1,260 m: 70 m; 2,700 m: 235 m).
        self.altitude_levels = levels
        #: Thesis: ε, the tolerance of an altitude bin (design symbols.md).
        self.altitude_tolerances = np.maximum(np.concatenate((gaps[:1], gaps)), np.concatenate((gaps, gaps[-1:]))) / 2 \
            + spec.altitude_fit_tolerance_m
        self.n_altitude_levels = len(levels)
        #: The altitude classes: the angle classes, then a level class per level (module docstring, THE TWO KINDS).
        self.n_altitude_classes = ANGLE_CLASSES + len(levels)
        #: The speed classes: the grid's speeds.
        self.n_speed_levels = int(round((spec.speed_max_mps - spec.speed_min_mps) / spec.speed_step_mps)) + 1
        self._bands()

    def _bands(self) -> None:
        """Each numbered column's band per class (module docstring, THE BANDS): ``lower[column]`` and
        ``width[column]``, arrays by class."""
        spec = self.spec
        heading = np.array([self.heading_relative_deg(i) for i in range(self.n_heading)])
        speed = spec.speed_min_mps + spec.speed_step_mps * np.arange(self.n_speed_levels)
        levels = self.altitude_levels
        gaps = np.diff(levels)
        below, above = np.concatenate((gaps[:1], gaps)) / 2, np.concatenate((gaps, gaps[-1:])) / 2
        level, climb, descent = spec.level_angle_deg, spec.climb_angle_max_deg, spec.descent_angle_max_deg
        angle_lower = np.array([-climb, -level, level])
        angle_width = np.array([climb - level, 2.0 * level, descent - level])
        self.lower = {HEADING: heading - spec.heading_step_deg / 2, SPEED: speed - spec.speed_step_mps / 2,
                      ALTITUDE: np.concatenate((angle_lower, levels - below))}
        self.width = {HEADING: np.full(self.n_heading, spec.heading_step_deg),
                      SPEED: np.full(self.n_speed_levels, spec.speed_step_mps),
                      ALTITUDE: np.concatenate((angle_width, below + above))}

    def band_value(self, column: int, index: int, position: float) -> float:
        """The value a class says at ``position`` in its band (a heading relative to the course in (−180°, 180°])."""
        value = float(self.lower[column][index] + position * self.width[column][index])
        return value - 360.0 if column == HEADING and value > 180.0 else value

    def band_position(self, column: int, index: int, value: float) -> float:
        """The position of ``value`` in the class's band, within [0, 1] (a value beyond the band at the nearer edge;
        a heading compared the short way round)."""
        lower, width = float(self.lower[column][index]), float(self.width[column][index])
        offset = value - lower
        if column == HEADING:
            offset = float(wrap180(value - (lower + width / 2))) + width / 2
        return min(max(offset / width, 0.0), 1.0)

    def word_of_value(self, column: int, value: float) -> tuple[int, float]:
        """The class whose band holds ``value`` (heading: relative to the course, `heading_index`; speed:
        `speed_index`) and its position there (`band_position`). The altitude column has two kinds of value:
        `angle_word`, `level_word`."""
        if column == HEADING:
            index = self.heading_index(value)
        elif column == SPEED:
            index = self.speed_index(value)
        else:
            raise ValueError(f"the {COLUMNS[column]} column has no single kind of value (altitude: angle_word, "
                             f"level_word)")
        return index, self.band_position(column, index, value)

    def angle_word(self, angle_deg: float) -> tuple[int, float]:
        """The angle class whose band holds the path angle ``angle_deg`` (descending positive; a boundary angle in the
        class nearer level) and its position there; beyond the steepest descent or climb raises."""
        spec = self.spec
        if not -spec.climb_angle_max_deg <= angle_deg <= spec.descent_angle_max_deg:
            raise ValueError(f"path angle {angle_deg:.2f}° outside −{spec.climb_angle_max_deg:g}–"
                             f"{spec.descent_angle_max_deg:g}°")
        index = CLIMB if angle_deg < -spec.level_angle_deg else DESCENT if angle_deg > spec.level_angle_deg \
            else LEVEL_FLIGHT
        return index, self.band_position(ALTITUDE, index, angle_deg)

    def level_word(self, height_m: float) -> tuple[int, float]:
        """The level class of the level nearest ``height_m`` above E (`altitude_index`) and the position of the height
        in its band."""
        index = self.level_class(self.altitude_index(height_m))
        return index, self.band_position(ALTITUDE, index, height_m)

    def class_counts(self) -> dict[str, int]:
        """Classes per column, "unchanged" excluded; the runway column is per airport (its candidates and
        "go-around")."""
        return {"heading": self.n_heading, "altitude": self.n_altitude_classes, "speed": self.n_speed_levels}

    # ---- heading: relative to the course of the runway in force, degrees, clockwise
    def heading_index(self, relative_deg: float) -> int:
        """The class of a relative heading (track minus the course)."""
        return int(round((relative_deg % 360.0) / self.spec.heading_step_deg)) % self.n_heading

    def heading_relative_deg(self, index: int) -> float:
        """A class's relative heading in (−180°, +180°]: class 0 is the course, class n/2 the opposite direction."""
        self._require(index, self.n_heading, "heading")
        relative = index * self.spec.heading_step_deg
        return relative - 360.0 if relative > 180.0 else relative

    def heading_class(self, track_deg: float, course_deg: float) -> int:
        """The class of a compass track flown with a runway of course ``course_deg`` in force."""
        return self.heading_index(track_deg - course_deg)

    def heading_track_deg(self, index: int, course_deg: float) -> float:
        """The compass track in [0, 360) a class says with a runway of course ``course_deg`` in force."""
        return (course_deg + self.heading_relative_deg(index)) % 360.0

    # ---- altitude: heights above the airport elevation E, the levels of the spec's segments
    def altitude_index(self, height_m: float) -> int:
        """The level nearest ``height_m`` above E (the lower one at a tie; its class: `level_class`); outside the grid
        by more than half its outer segment's step raises."""
        steps, top = self.spec.altitude_segment_steps_m, self.spec.altitude_segment_tops_m[-1]
        if not -steps[0] / 2 <= height_m < top + steps[-1] / 2:
            raise ValueError(f"altitude target {height_m:.0f} m above the airport outside "
                             f"{-steps[0] / 2:g}–{top + steps[-1] / 2:g} m")
        return int(np.argmin(np.abs(self.altitude_levels - height_m)))

    def is_level_class(self, index: int) -> bool:
        """Whether altitude class ``index`` is a level class, not an angle class (module docstring, THE TWO KINDS)."""
        self._require(index, self.n_altitude_classes, "altitude")
        return index >= ANGLE_CLASSES

    def level_class(self, level: int) -> int:
        """The altitude class that says level ``level``."""
        self._require(level, self.n_altitude_levels, "altitude level")
        return ANGLE_CLASSES + level

    def altitude_level_of(self, index: int) -> int:
        """The level of the level class ``index``; an angle class raises."""
        if not self.is_level_class(index):
            raise ValueError(f"altitude class {index} is an angle class: it says no level")
        return index - ANGLE_CLASSES

    def altitude_level_m(self, index: int) -> float:
        """The level T above E of the level class ``index``."""
        return float(self.altitude_levels[self.altitude_level_of(index)])

    def altitude_msl_m(self, index: int, elevation_m: float) -> float:
        """The geometric MSL height T + E a level says at an airport of elevation ``elevation_m``."""
        return self.altitude_level_m(index) + elevation_m

    @property
    def highest_height_m(self) -> float:
        """The highest height above E an altitude word holds: the top level and its tolerance (`altitude_tolerances`,
        the band's top and the fit residual above it)."""
        return float(self.altitude_levels[-1] + self.altitude_tolerances[-1])

    def altitude_tolerance_m(self, index: int) -> float:
        """The half width of the level class ``index``'s tolerance (`altitude_tolerances`)."""
        return float(self.altitude_tolerances[self.altitude_level_of(index)])

    # ---- speed: ground speed m/s
    def speed_index(self, speed_mps: float) -> int:
        index = int(round((speed_mps - self.spec.speed_min_mps) / self.spec.speed_step_mps))
        if not 0 <= index < self.n_speed_levels:
            raise ValueError(f"speed target {speed_mps:.1f} m/s outside "
                             f"{self.spec.speed_min_mps:g}–{self.spec.speed_max_mps:g} m/s")
        return index

    def speed_mps(self, index: int) -> float:
        """The target of a speed class."""
        self._require(index, self.n_speed_levels, "speed")
        return self.spec.speed_min_mps + index * self.spec.speed_step_mps

    @staticmethod
    def _require(index: int, count: int, column: str) -> None:
        if not 0 <= index < count:
            raise ValueError(f"{column} class {index} outside 0..{count - 1}")


def grid_levels(steps_m, tops_m) -> np.ndarray:
    """The levels of an altitude grid of uniform segments (`VocabularySpec.altitude_segment_steps_m` / ``_tops_m``):
    0 m, then each segment's levels from the previous top (0 m for the first) in its own steps, up to its top."""
    levels = [0.0]
    for step, bottom, top in zip(steps_m, (0.0, *tops_m[:-1]), tops_m):
        levels += [bottom + step * k for k in range(1, int(round((top - bottom) / step)) + 1)]
    return np.array(levels)


def wrap180(angle_deg):
    """Signed angle in [-180, 180); element-wise on arrays (`geokit.wrap180_deg` on ``angle_deg`` as an array)."""
    return wrap180_deg(np.asarray(angle_deg))


#: The largest |due error| a closed-loop sentence keeps (`executor.corrector.due_errors_m`), m: a level the executor has
#: captured (within this and the level-off rate, the user 2026-12-07) is held within this
#: (notes/two_tier4_offset_stage_b_handover.zh.md §2.3; the user, 2026-12-06). The refusal keeps its name "missed at its
#: due row" (a counted category). The stage A smoke (2026-12-06, 2,000 train flights at 2 / 4 / 8 s, two of them
#: go-arounds, the labels' draw and the random executor, with the go-around's climb under M) measured at most 2.9 / 3.7
#: / 7.8 m, with the targets clamped into the masks (smoke 1206d) 2.9 / 3.7 / 8.0 m; none of the 2,298 train and 2,304
#: select closed-loop sentences refused. A level run's held target moves to the line where the line leaves it by more
#: than this (`labeller.vertical`, THE LEVEL RUNS; the user, 2026-12-06).
DUE_ERROR_MAX_M = 10.0

#: Two tracks a heading word says are one track within this (degrees): the courses of two candidates and a class's
#: relative heading add up the same only to the last digits of a float.
SAME_TRACK_DEG = 1e-9


def same_track(a_deg: float, b_deg: float) -> bool:
    """Whether two compass tracks are one (`SAME_TRACK_DEG`): the one test of "a heading word says nothing new" (the
    2 s sentence, the Δ grid and the closed loop)."""
    return abs(float(wrap180(a_deg - b_deg))) <= SAME_TRACK_DEG


def compass_from_math_rad(psi_rad):
    """Math-ENU heading (0 = East, counter-clockwise) → compass degrees (0 = North, clockwise):
    `geokit.math_enu_to_compass_deg` on ``psi_rad`` as an array."""
    return math_enu_to_compass_deg(np.asarray(psi_rad))


def math_rad_from_compass(track_deg):
    """Compass degrees → math-ENU radians (the executor's `psi`): psi = 90° − θ."""
    return np.radians(90.0 - np.asarray(track_deg))
