"""A recorded flight as a scene replays it (a surrounding aircraft replayed from its record; the full text: `scene`'s
module docstring, "A recorded flight"): its record (`Recorded`, `recorded`) with the rows of its go-arounds and of its
runway words, the move of a commanded aircraft's start (`StartMove`) and the aircraft of a traffic window at one step
(`AircraftAt`).

Design: post_training.md §3 (D92, D93); prior.md (D23); vocabulary.md §6 (D97); multi_control.md (D189).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, NamedTuple, Sequence

import numpy as np

from traffic_scene.runway_schedule import wake_category
from traffic_scene.grid import OBSERVATION_S, first_interval_row, parse_utc
from vocabulary.airport import AirportGeometry
from vocabulary.signals import FlightSignals


def utc_s(value: str) -> float:
    return parse_utc(value).timestamp()


class Aircraft(NamedTuple):
    """One aircraft's fields of `AircraftAt` at a step (`AircraftAt.of`), by name, not by place."""

    key: str
    at: tuple[float, float, float]
    before: tuple[float, float, float]
    known: bool
    runway_index: int
    category: str | None
    last_step: bool
    go_around: bool


@dataclass(frozen=True)
class Recorded:
    """One flight of a scene (module docstring): positions only; ``start_s`` is the UTC epoch of row 0, ``first_step_s``
    of its first predicted step, ``landing_s`` its recorded landing and ``runway_index`` its landed runway (both for the
    drawing and the census, never an input); ``runway_said`` the runway of the last runway word said at or before each
    row (`runway_said_rows`), which gives its R."""

    key: str
    airport: str
    runway_index: int
    category: str | None            # its CWT category; None: the record has no type
    typecode: str | None            # its ICAO type (the signals'); None: the record has no type
    start_s: float
    step_s: float
    first_step_s: float
    landing_s: float
    e_m: np.ndarray
    n_m: np.ndarray
    height_m: np.ndarray
    go_around: np.ndarray           # [rows] bool: G at each row (module docstring)
    runway_said: np.ndarray         # [rows] int: the runway said at or before each row (module docstring)

    @property
    def end_s(self) -> float:
        """The UTC epoch of its last row (the last before the observed threshold crossing)."""
        return self.start_s + (len(self.e_m) - 1) * self.step_s

    def row_at(self, time_s: float) -> int:
        """The row at ``time_s``, refused unless that time is one of its rows."""
        row = (time_s - self.start_s) / self.step_s
        if abs(row - round(row)) > 1e-6 or not 0 <= round(row) < len(self.e_m):
            raise ValueError(f"{self.key} has no row at {time_s:.1f}")
        return int(round(row))

    def runway_in_force(self, row: int) -> int:
        """Its R at row ``row`` (a candidate's index; -1: none in force): the runway said at the row before, only after
        its own first predicted step (module docstring). The one rule of a record's R: a scene's step (`at_step`) and
        every method that replays the record as traffic read it."""
        return int(self.runway_said[row - 1]) if self.start_s + row * self.step_s > self.first_step_s else -1

    def at_step(self, time_s: float, interval_s: float) -> Aircraft:
        """Its `Aircraft` at ``time_s`` (a step of a scene at Δ = ``interval_s``): its R (`runway_in_force`), its
        G."""
        row = self.row_at(time_s)
        before = (self.e_m[row - 1], self.n_m[row - 1], self.height_m[row - 1]) if row else (0.0, 0.0, 0.0)
        return Aircraft(key=self.key, at=(self.e_m[row], self.n_m[row], self.height_m[row]), before=before,
                        known=row > 0, runway_index=self.runway_in_force(row),
                        category=self.category, last_step=time_s + interval_s > self.end_s,
                        go_around=bool(self.go_around[row]))

    def shifted(self, shift_s: float, interval_s: float, key: str | None = None) -> Recorded:
        """The same record ``shift_s`` later (a whole number of Δ = ``interval_s``, so that its rows stay on the grid)."""
        if abs(shift_s / interval_s - round(shift_s / interval_s)) > 1e-9:
            raise ValueError(f"a shift of {shift_s:g} s is not a whole number of {interval_s:g} s rows")
        return replace(self, key=key or self.key, start_s=self.start_s + shift_s,
                       first_step_s=self.first_step_s + shift_s, landing_s=self.landing_s + shift_s)


def go_around_rows(rows: int, go_around: Sequence[int], runway_again: Sequence[int]) -> np.ndarray:
    """``[rows]`` bool: G at each row from a labelled sentence's go-around rows and the rows where the runway is said
    again (module docstring): true after each go-around row, up to and including its runway's row."""
    if len(go_around) != len(runway_again) or any(not 0 <= g < a < rows for g, a in zip(go_around, runway_again)):
        raise ValueError(f"each go-around is ended by its runway word, at a later row of the {rows} rows")
    out = np.zeros(rows, dtype=bool)
    for g, a in zip(go_around, runway_again):
        out[g + 1:a + 1] = True
    return out


def runway_said_rows(rows: int, said: Sequence[tuple[int, int]]) -> np.ndarray:
    """``[rows]`` int: the runway of the last runway word said at or before each row, from a labelled sentence's runway
    words ``said`` (each ``(row, runway)``, a go-around word not among them; module docstring). The first is said at
    row 0, and the rows rise."""
    if not said or said[0][0] != 0 or any(b[0] <= a[0] for a, b in zip(said, said[1:])) or said[-1][0] >= rows:
        raise ValueError(f"the runway words are said at row 0 and at later rows of the {rows} rows, in order")
    out = np.empty(rows, dtype=np.int16)
    for (row, runway), (end, _) in zip(said, [*said[1:], (rows, -1)]):
        out[row:end] = runway
    return out


def recorded(signals: FlightSignals, geometry: AirportGeometry, interval_s: float, step_s: float, go_around: np.ndarray,
             runway_said: np.ndarray | None, category_of: Callable[[str], str] = wake_category) -> Recorded:
    """A flight's stored signals as a scene replays it (module docstring): ``go_around`` its G at each row
    (`go_around_rows`; every row false for a flight without a sentence), ``runway_said`` the runway said at or before
    each row (`runway_said_rows`; None for a flight without a sentence: its landed runway at every row), its type's CWT
    category by ``category_of``."""
    landed = geometry.candidate_index(signals.runway)
    said = np.full(len(signals.time_s), landed, dtype=np.int16) if runway_said is None else runway_said
    if np.shape(go_around) != np.shape(signals.time_s) or np.shape(said) != np.shape(signals.time_s):
        raise ValueError(f"{signals.dataset_id}: G and the runway said are given for each of its rows")
    if signals.airport != geometry.code:
        raise ValueError(f"{signals.dataset_id} lands at {signals.airport}, not {geometry.code}")
    times = np.asarray(signals.time_s, dtype=np.float64)
    if times[0] != 0.0 or not np.allclose(np.diff(times), step_s, rtol=0.0, atol=1e-9):
        raise ValueError(f"{signals.dataset_id}: its rows are not {step_s:g} s apart from row 0")
    start = utc_s(signals.entry_time_utc)
    first = first_interval_row(signals.entry_time_utc, interval_s, step_s)
    return Recorded(key=signals.dataset_id, airport=signals.airport,
                    runway_index=landed,
                    category=None if signals.typecode is None else category_of(signals.typecode),
                    typecode=signals.typecode,
                    start_s=start, step_s=step_s, first_step_s=start + first * step_s + OBSERVATION_S,
                    landing_s=utc_s(signals.landing_time_utc),
                    e_m=np.asarray(signals.e_m, dtype=np.float64), n_m=np.asarray(signals.n_m, dtype=np.float64),
                    height_m=np.asarray(signals.altitude_m, dtype=np.float64),
                    go_around=np.asarray(go_around, dtype=bool), runway_said=np.asarray(said, dtype=np.int16))


@dataclass(frozen=True)
class StartMove:
    """Window B's move of the commanded aircraft's start, as a window and its record keep it: `traffic_windows.motion
    .Move` without a shift (`Move.of`): a turn about the airport reference (compass degrees, clockwise), a change of
    height (m) and a scale of the speed (the displacements before the first predicted step stretched about it)."""

    turn_deg: float = 0.0
    height_m: float = 0.0
    speed_scale: float = 1.0


NO_START_MOVE = StartMove()


@dataclass(frozen=True)
class AircraftAt:
    """Aircraft of a window at one step: their states at the step and at the 2 s row before (``[N, 3]``: e, n, MSL
    height; the row before 0 where it does not exist), whether that row exists (their motion is known,
    `traffic_windows.motion.motion`), their runway R (candidate index; −1 where not in force), their CWT categories,
    whether the step is their last in the air (the last step before their threshold crossing) and their go-around flag
    G (the commanded aircraft's from its instructions in force, a recorded aircraft's from its labelled
    instructions)."""

    keys: tuple[str, ...]
    at: np.ndarray
    before: np.ndarray
    known: np.ndarray
    runway_index: np.ndarray
    category: tuple[str | None, ...]
    last_step: np.ndarray
    go_around: np.ndarray

    def __post_init__(self) -> None:
        count = len(self.keys)
        if (self.at.shape != (count, 3) or self.before.shape != (count, 3)
                or not all(len(v) == count for v in (self.known, self.runway_index, self.category, self.last_step,
                                                     self.go_around))):
            raise ValueError("every field of an AircraftAt holds one value for each aircraft")
        if not all(np.asarray(v).dtype == bool for v in (self.known, self.last_step, self.go_around)):
            raise ValueError("known, last_step and go_around of an AircraftAt are bool arrays")

    def __len__(self) -> int:
        return len(self.keys)

    def take(self, index: Sequence[int]) -> AircraftAt:
        """The aircraft ``index`` (places, in that order)."""
        i = np.asarray(index, dtype=np.int64)
        return AircraftAt(keys=tuple(self.keys[k] for k in i), at=self.at[i], before=self.before[i],
                          known=self.known[i], runway_index=self.runway_index[i],
                          category=tuple(self.category[k] for k in i), last_step=self.last_step[i],
                          go_around=self.go_around[i])

    @classmethod
    def of(cls, items: Sequence[Aircraft]) -> AircraftAt:
        """From one `Aircraft` for each aircraft."""
        return cls(keys=tuple(i.key for i in items), at=np.array([i.at for i in items], dtype=np.float64).reshape(-1, 3),
                   before=np.array([i.before for i in items], dtype=np.float64).reshape(-1, 3),
                   known=np.array([i.known for i in items], dtype=bool),
                   runway_index=np.array([i.runway_index for i in items], dtype=np.int64),
                   category=tuple(i.category for i in items), last_step=np.array([i.last_step for i in items], dtype=bool),
                   go_around=np.array([i.go_around for i in items], dtype=bool))
