"""A recorded flight as a scene replays it (a surrounding aircraft replayed from its record; the full text: `scene`'s
module docstring, "A recorded flight"): its record (`Recorded`, `recorded`) with the rows of its go-arounds and of its
runway words, the move of a commanded aircraft's start (`StartMove`) and the aircraft of a traffic window at one step
(`AircraftAt`).

Design: post_training.md §3 (D92, D93); prior.md (D23); vocabulary.md §6 (D97); multi_control.md (D189).
"""

from __future__ import annotations

import math

from dataclasses import dataclass, replace
from typing import Callable, NamedTuple, Sequence

import numpy as np

from trajectory_data_process.identity import ARRIVAL, DEPARTURE, OTHER
from labeller.recorded_traffic import RecordedTrack
from traffic_scene.runway_schedule import wake_category
from traffic_scene.separation import DEPARTURE_ROLL_S, departure_turn
from traffic_scene.grid import OBSERVATION_S, first_interval_row, parse_utc
from vocabulary.airport import AirportGeometry
from vocabulary.signals import FlightSignals

#: The kinds of an aircraft of a window (`Recorded.kind`), in the order of the traffic features' one-hot.
KINDS = (ARRIVAL, DEPARTURE, OTHER)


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
    #: A departure's runway (ident) and the time since its lift-off (`Recorded.liftoff_s`), s; None and NaN for any
    #: other aircraft.
    departure_runway: str | None = None
    since_liftoff_s: float = math.nan
    #: Its kind (`Recorded.kind`): a commanded aircraft is an arrival.
    kind: str = ARRIVAL
    #: A departure's first turn (`Recorded.departure_turn_deg`); NaN for any other aircraft.
    departure_turn_deg: tuple[float, float] = (math.nan, math.nan)


@dataclass(frozen=True)
class Recorded:
    """One flight of a scene (module docstring): positions only; ``start_s`` is the UTC epoch of row 0, ``first_step_s``
    of its first predicted step, ``landing_s`` its recorded landing and ``runway_index`` its landed runway (both for the
    drawing and the census, never an input); ``runway_said`` the runway of the last runway word said at or before each
    row (`runway_said_rows`), which gives its R. ``kind`` (`trajectory_data_process.identity`): an arrival of the instruction
    artefact, or a departure or ``other`` track of the recorded-traffic artefact (`traffic_track`: no runway, R none
    and G false at every row, no landing, never over the threshold)."""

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
    kind: str = ARRIVAL
    #: A departure's runway (the ident S1 assigned, `traffic_track`); None for any other kind.
    departure_runway: str | None = None
    #: A departure's estimated lift-off (UTC epoch, `labeller.recorded_traffic`: at or before its record's row 0; after
    #: the row 0 of a departure with its ground rows constructed, `traffic_track`); NaN for any other kind.
    liftoff_s: float = math.nan
    #: A departure's first turn (`traffic_scene.separation.departure_turn`, of its rows: `traffic_track`): the judge's
    #: `Traffic.departure_turn_deg`; NaN for any other kind, and for a departure with no track in that time.
    departure_turn_deg: tuple[float, float] = (math.nan, math.nan)

    def __post_init__(self) -> None:
        if math.isfinite(self.liftoff_s) != (self.departure_runway is not None) or self.liftoff_s > self.end_s:
            raise ValueError(f"{self.key}: a departure, and only a departure, lifts off, at or before its last row")
        if self.departure_runway is None and not all(math.isnan(t) for t in self.departure_turn_deg):
            raise ValueError(f"{self.key}: only a departure has a first turn")

    @property
    def arrival(self) -> bool:
        return self.kind == ARRIVAL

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
        G; the last step before its threshold crossing only for an arrival (a departure or ``other`` track leaves the
        scene after its last row and never crosses a threshold)."""
        row = self.row_at(time_s)
        before = (self.e_m[row - 1], self.n_m[row - 1], self.height_m[row - 1]) if row else (0.0, 0.0, 0.0)
        departs = self.departure_runway is not None
        return Aircraft(key=self.key, at=(self.e_m[row], self.n_m[row], self.height_m[row]), before=before,
                        known=row > 0, runway_index=self.runway_in_force(row),
                        category=self.category, last_step=self.arrival and time_s + interval_s > self.end_s,
                        go_around=bool(self.go_around[row]), departure_runway=self.departure_runway,
                        since_liftoff_s=time_s - self.liftoff_s if departs else math.nan, kind=self.kind,
                        departure_turn_deg=self.departure_turn_deg)

    def position_at(self, time_s: float) -> tuple[float, float] | None:
        """Its position (east, north) at ``time_s``, between its rows linearly (`rows_position_at`); None before its
        row 0 (not in the scene then)."""
        return rows_position_at(self.e_m, self.n_m, self.start_s, self.step_s, time_s, self.key)

    def shifted(self, shift_s: float, interval_s: float, key: str | None = None) -> Recorded:
        """The same record ``shift_s`` later (a whole number of Δ = ``interval_s``, so that its rows stay on the grid)."""
        if abs(shift_s / interval_s - round(shift_s / interval_s)) > 1e-9:
            raise ValueError(f"a shift of {shift_s:g} s is not a whole number of {interval_s:g} s rows")
        return replace(self, key=key or self.key, start_s=self.start_s + shift_s,
                       first_step_s=self.first_step_s + shift_s, landing_s=self.landing_s + shift_s,
                       liftoff_s=self.liftoff_s + shift_s)


def rows_position_at(e_m: np.ndarray, n_m: np.ndarray, row0_s: float, step_s: float, time_s: float, key: str
                     ) -> tuple[float, float] | None:
    """The position (east, north) at ``time_s`` of a track on rows ``step_s`` apart from ``row0_s`` (UTC), linear
    between the two rows around it; None before row 0; refused after the last row (a caller asks only for a time at
    which the aircraft was in the air, never after the step judged)."""
    row = (time_s - row0_s) / step_s
    if row < -1e-9:
        return None
    if row > len(e_m) - 1 + 1e-9:
        raise ValueError(f"{key} has no row at {time_s:.1f}: its last row is at {row0_s + (len(e_m) - 1) * step_s:.1f}")
    low = min(int(math.floor(max(row, 0.0))), len(e_m) - 1)
    high, part = min(low + 1, len(e_m) - 1), max(row, 0.0) - low
    return (float(e_m[low] + part * (e_m[high] - e_m[low])), float(n_m[low] + part * (n_m[high] - n_m[low])))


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


def traffic_track(track: RecordedTrack, step_s: float, geometry: AirportGeometry, holding_s: float | None
                  ) -> Recorded:
    """A departure or ``other`` track of the recorded-traffic artefact (`labeller.recorded_traffic`) as a scene
    replays it: its rows from row 0 (`RecordedTrack.row0_utc`), its key the scene key ``<airport>:<key>``; no runway (R
    none at every row: −1), G false, no landing (NaN), no type (category None); a departure's runway and lift-off
    (`RecordedTrack.liftoff_utc`). Its first predicted step is its row 0: no word is ever said for it. With
    ``holding_s`` (the scene's contract's `JudgeContract.departure_holding_s`) a departure's rows begin ``holding_s``
    before its roll start, constructed before its record (`ground_rows`; ``geometry`` its airport's); None: its
    record's rows alone; so too a departure whose record begins before its runway's threshold (`ground_rows`: None,
    0.1 % of them, counted by the scene's builder)."""
    if track.kind not in (DEPARTURE, OTHER):
        raise ValueError(f"{track.key}: a recorded-traffic track is a {DEPARTURE} or {OTHER}, not {track.kind!r}")
    start = utc_s(track.row0_utc)
    e_m, n_m = np.asarray(track.e_m, dtype=np.float64), np.asarray(track.n_m, dtype=np.float64)
    height_m = np.asarray(track.altitude_m, dtype=np.float64)
    liftoff = utc_s(track.liftoff_utc) if track.kind == DEPARTURE else math.nan
    before = (ground_rows(e_m, n_m, height_m, start, liftoff, step_s, geometry, track.runway, holding_s, track.key)
              if track.kind == DEPARTURE and holding_s is not None else None)
    if before is not None:
        start -= len(before[0]) * step_s
        e_m, n_m, height_m = (np.concatenate((b, r)) for b, r in zip(before, (e_m, n_m, height_m)))
    rows = len(e_m)
    turn = departure_turn(e_m, n_m, start, step_s, liftoff) if track.kind == DEPARTURE else (math.nan, math.nan)
    return Recorded(key=f"{track.airport}:{track.key}", airport=track.airport, runway_index=-1, category=None,
                    typecode=None, start_s=start, step_s=step_s, first_step_s=start, landing_s=float("nan"),
                    e_m=e_m, n_m=n_m, height_m=height_m, go_around=np.zeros(rows, dtype=bool),
                    runway_said=np.full(rows, -1, dtype=np.int16), kind=track.kind,
                    departure_runway=track.runway if track.kind == DEPARTURE else None, liftoff_s=liftoff,
                    departure_turn_deg=turn)


#: Where a departure holds before its roll start: beside its runway's threshold, this far right of the centreline
#: (250 ft, the runway-to-holding-position separation of FAA AC 150/5300-13B for approach categories C and D: Claude's
#: reading, not checked against the table; nothing judges a holding departure, J17, so only the traffic features read it).
HOLDING_OFFSET_M = 250.0 * 0.3048


def ground_rows(e_m: np.ndarray, n_m: np.ndarray, height_m: np.ndarray, row0_s: float, liftoff_s: float,
                step_s: float, geometry: AirportGeometry, runway: str, holding_s: float, key: str
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The rows of a departure before its record's row 0 (at ``row0_s``; the user 2026-11-24, recorded-traffic design
    S12), on the same grid, from ``holding_s`` before its roll start (`DEPARTURE_ROLL_S` before its lift-off at
    ``liftoff_s``) on: at its holding point (`HOLDING_OFFSET_M` right of its runway's threshold, at the threshold's
    elevation: a candidate's, else the airport's) until the roll start; then along the centreline from the threshold,
    uniformly accelerated, to its lift-off point at the lift-off; then straight to its row 0 (the seconds it was
    airborne before its record began). The lift-off point is on the centreline its speed at row 0 times that time before
    row 0's place along the course; where that is not past the threshold (the lift-off estimate and the record disagree:
    0.4 % of the departures, mostly KRDU's slow first rows and KMSY's long climb-backs), row 0's place along the course
    itself. None where row 0 is not past the threshold (0.1 %): the departure keeps its record's rows alone.
    ``runway``: the departure runway's ident, one of the airport's runway ends (refused by name otherwise)."""
    ends = {end.ident: end for end in geometry.runway_ends}
    if runway not in ends:
        raise ValueError(f"{key}: departure runway {runway!r} is none of {geometry.code}'s runway ends {sorted(ends)}")
    if len(e_m) < 2:
        raise ValueError(f"{key}: a departure's ground rows read its speed at row 0: it has {len(e_m)} row")
    end = ends[runway]
    course = math.radians(end.course_deg)
    ahead, right = np.array([math.sin(course), math.cos(course)]), np.array([math.cos(course), -math.sin(course)])
    threshold = np.array([end.threshold_e_m, end.threshold_n_m])
    idents = [c.ident for c in geometry.candidates]
    elevation = geometry.candidates[idents.index(runway)].elevation_m if runway in idents else geometry.elevation_m
    first = np.array([e_m[0], n_m[0]])
    speed = float(np.hypot(e_m[1] - e_m[0], n_m[1] - n_m[0])) / step_s
    airborne_s = row0_s - liftoff_s
    along_m = float((first - threshold) @ ahead)
    if not along_m > 0.0:
        return None
    roll_m = along_m - speed * airborne_s
    if not roll_m > 0.0:
        roll_m = along_m
    lifted = threshold + roll_m * ahead
    roll_start_s = liftoff_s - DEPARTURE_ROLL_S
    count = int(math.ceil((row0_s - roll_start_s + holding_s) / step_s - 1e-9))
    times = row0_s - step_s * np.arange(count, 0, -1)
    rolled = roll_m * np.clip((times - roll_start_s) / DEPARTURE_ROLL_S, 0.0, 1.0) ** 2
    place = np.where((times < roll_start_s)[:, None], threshold + HOLDING_OFFSET_M * right,
                     threshold + rolled[:, None] * ahead)
    height = np.full(count, float(elevation))
    flying = times > liftoff_s
    if flying.any():
        share = (times[flying] - liftoff_s) / airborne_s
        place[flying] = lifted + share[:, None] * (first - lifted)
        height[flying] = elevation + share * (height_m[0] - elevation)
    return place[:, 0], place[:, 1], height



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
    whether the step is their last in the air (the last step before their threshold crossing), their go-around flag
    G (the commanded aircraft's from its instructions in force, a recorded aircraft's from its labelled
    instructions) and their kinds (`Recorded.kind`: a departure, and only a departure, has a departure runway)."""

    keys: tuple[str, ...]
    at: np.ndarray
    before: np.ndarray
    known: np.ndarray
    runway_index: np.ndarray
    category: tuple[str | None, ...]
    last_step: np.ndarray
    go_around: np.ndarray
    departure_runway: tuple[str | None, ...]   # `Aircraft.departure_runway`
    since_liftoff_s: np.ndarray                # `Aircraft.since_liftoff_s`
    kind: tuple[str, ...]                      # `Aircraft.kind`
    departure_turn_deg: np.ndarray             # [N, 2] `Aircraft.departure_turn_deg`

    def __post_init__(self) -> None:
        count = len(self.keys)
        if (self.at.shape != (count, 3) or self.before.shape != (count, 3)
                or not all(len(v) == count for v in (self.known, self.runway_index, self.category, self.last_step,
                                                     self.go_around, self.departure_runway, self.since_liftoff_s,
                                                     self.kind))):
            raise ValueError("every field of an AircraftAt holds one value for each aircraft")
        if np.asarray(self.departure_turn_deg).shape != (count, 2):
            raise ValueError("an AircraftAt holds two tracks of a first turn for each aircraft")
        if not all(np.asarray(v).dtype == bool for v in (self.known, self.last_step, self.go_around)):
            raise ValueError("known, last_step and go_around of an AircraftAt are bool arrays")
        if any(kind not in KINDS or (kind == DEPARTURE) != (runway is not None)
               for kind, runway in zip(self.kind, self.departure_runway)):
            raise ValueError(f"each kind of an AircraftAt is one of {KINDS}, a departure's with its departure runway "
                             "and only a departure's")

    def __len__(self) -> int:
        return len(self.keys)

    def take(self, index: Sequence[int]) -> AircraftAt:
        """The aircraft ``index`` (places, in that order)."""
        i = np.asarray(index, dtype=np.int64)
        return AircraftAt(keys=tuple(self.keys[k] for k in i), at=self.at[i], before=self.before[i],
                          known=self.known[i], runway_index=self.runway_index[i],
                          category=tuple(self.category[k] for k in i), last_step=self.last_step[i],
                          go_around=self.go_around[i], departure_runway=tuple(self.departure_runway[k] for k in i),
                          since_liftoff_s=self.since_liftoff_s[i], kind=tuple(self.kind[k] for k in i),
                          departure_turn_deg=self.departure_turn_deg[i])

    @classmethod
    def of(cls, items: Sequence[Aircraft]) -> AircraftAt:
        """From one `Aircraft` for each aircraft."""
        return cls(keys=tuple(i.key for i in items), at=np.array([i.at for i in items], dtype=np.float64).reshape(-1, 3),
                   before=np.array([i.before for i in items], dtype=np.float64).reshape(-1, 3),
                   known=np.array([i.known for i in items], dtype=bool),
                   runway_index=np.array([i.runway_index for i in items], dtype=np.int64),
                   category=tuple(i.category for i in items), last_step=np.array([i.last_step for i in items], dtype=bool),
                   go_around=np.array([i.go_around for i in items], dtype=bool),
                   departure_runway=tuple(i.departure_runway for i in items),
                   since_liftoff_s=np.array([i.since_liftoff_s for i in items], dtype=np.float64),
                   kind=tuple(i.kind for i in items),
                   departure_turn_deg=np.array([i.departure_turn_deg for i in items], dtype=np.float64).reshape(-1, 2))
