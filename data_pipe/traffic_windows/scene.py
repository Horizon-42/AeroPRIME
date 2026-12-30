"""Traffic windows of recorded traffic and their scenes.

**A recorded flight** (`Recorded`) is a flight's stored signals as a scene replays it: its positions in the airport
frame and its MSL heights on the 2 s UTC rows (data samples), from the entry of the arrival slice (row 0) to the last
row before the observed threshold crossing. Nothing else of the signals is kept: their track, ground speed and vertical
rate are fits that use later rows, so a recorded aircraft's motion is its 2 s displacement
(`traffic_windows.motion.motion`).
Its runway R comes from the runway words of its labelled instructions, row by row (the runway of the record is the
runway of the LAST approach, a future value before a go-around that changes the runway): the runway said at row 0,
then the runway said again at the end of each go-around. Each one is in force from the row after the row it is said
at, and only at the steps after its own first predicted step (the commanded aircraft's runway word, said at its first
predicted step, is in force from its next row: the same rule). A flight without labelled instructions (the labeller
refused it) has no reading of its runways: its landed runway is its R at every row. This is a stated limit: on
instruction_language v24, 400 of 44,703 train flights and 86 of 6,913 select flights, 7 of them refused as a
touch-and-go. Its G (the go-around flag) comes from the labeller's reading of its record where it has labelled
instructions: true at the rows after each labelled go-around row up to the row where the runway is said again, as a
word said at a row is in force from the next; a flight without labelled instructions has G false. The labelled rows
are a withheld field: only the separation judge and the feasibility masks read G, never a model input. A flight's
first predicted step is `OBSERVATION_S` after its first row on the Δ grid (the instruction sequence's first row,
`traffic_scene.grid.first_interval_row`).

**A scene** (`Scene`) is every flight of one airport and one split, by their signals; a test day is never read (the
artefact refuses one), nor a flight of another split. By the setting ``recorded_traffic`` (`traffic_levels`) it also
holds the departures (``departures``) or the departures and every other track in the ring (``all``) of the split's days,
from the recorded-traffic artefact (`labeller.recorded_traffic`; `recorded.traffic_track`): recorded aircraft only,
never commanded, never the anchor, never drawn by kinds A and D, never over the threshold. A stated limit: at the
default level ``arrivals`` an aircraft outside the arrival slice (before its entry, a departure, an overflight) is not
in the data; at every level the part of an arrival before its arrival slice is not, and near the cut between two operating days a scene can lack
the aircraft of the next day when that day is of another split (`window_census.near_day_cut`).

**A held scene** (`Held`, `held_for`; the user 2026-11-27: an export of one window reads that window's flights alone)
holds, of one airport, the flights and recorded tracks in the air at some time of a span around a window's commanded
flight, and the flights a window's record names (an inserted flight's source, a moved leader); it refuses by name to say
who is in the air outside the span, so a window flown in it is flown as in the whole scene, or refused. A compressed
window, which moves flights from any time of the split, is not built on it.

**A window** (`Window`) is one commanded flight — a flight that may be commanded (rule 1 of the window rules,
`traffic_windows.commandable`) — and its scene (`commandable_windows`): at each step from the commanded
aircraft's row 0, every other flight of the airport and the split in the air then (the window has no length of its
own; it ends where the loop ends it). Augmented windows: A, one recorded flight of the same airport and split from
another time inserted with its record shifted in time; D, the aircraft next ahead on the approach clock at the first
predicted step with its record shifted in time. A shift is a whole number of Δ, so every row stays on the UTC grid. B,
the commanded aircraft's start moved: its observed rows up to the first predicted step turned about the airport
reference, raised and their speed scaled, by the start of a closed loop; the window holds the move as three numbers
(`StartMove`), and the loop's caller gives them to the start (`traffic_windows.motion.Move`).
Compressed: every other arrival
of the scene moved toward the commanded aircraft (`CompressedScene`): its offset from the commanded aircraft's first
predicted step, a whole number of Δ, × c, rounded to a whole Δ; its whole record moves. A departure or ``other``
aircraft keeps its recorded time (the user, 2026-11-20; design §3 item 2).

What is drawn from the record — the commanded aircraft's landed runway and landing time, the order on the approach
clock at the first predicted step — chooses windows and fills the census. It is never an input of the prior.

**A window of several commanded aircraft** (the multi-aircraft post-training). The commanded flight above is the
window's anchor aircraft; a window may hold more commanded aircraft (`Window.joined`, `Joined`): each with its record
as the window replays it (moved by its shift, a whole number of Δ, on its airport's scene, as its kind's scene replays
it), its place in the split's signals, and its row 0 on the window's steps (its join step): at or after the anchor's,
or before it for a taken-over aircraft (below). The other aircraft of a step are then every flight in the air but the
commanded ones. The windows with one commanded aircraft hold none: their steps, their other aircraft and everything
read of them do not change.

**A taken-over aircraft.** A commanded aircraft whose row 0 is before the anchor's is airborne at the anchor's first
predicted step t0 and is taken over there: its given rows K are the Δ rows from its own first predicted step to t0
(`Window.given_rows`, read from the records: one source); they are its labelled instructions before t0, not drawn and
not trained. Every other commanded aircraft's K is 0. The window's steps then begin at the earliest row 0 of its
commanded aircraft (`Window.step0_s`), which is the anchor's (`Window.row0_s`) in every window without one.

Design: post_training.md §2, §3, §8, §9 (D29, D76, D92, D93, D231); prior.md (D23); vocabulary.md §6 (D97);
multi_control.md §3, §6 (D146, D149, D232).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Collection, Mapping, Sequence

import numpy as np

from trajectory_data_process.identity import DEPARTURE, OTHER
from labeller.recorded_traffic import ROW_STEP_S, load_recorded_traffic
from traffic_scene.judge_rules import JudgeContract
from traffic_scene.separation import DEPARTURE_ROLL_S, DEPARTURE_TURN_S
from traffic_scene.runway_schedule import wake_category
from traffic_scene.grid import OBSERVATION_S, interval_rows
from data_roots import this_checkout
from vocabulary.airport import AirportGeometry
from labeller.artefact import load_sentences, load_signals, signal_spans, signals_flights
from vocabulary.signals import FlightSignals
from vocabulary.spec import VocabularySpec
from vocabulary.words import RUNWAY, RUNWAY_GO_AROUND
from traffic_windows.kind_names import COMPRESSED, MOVED_START, REAL, WINDOW_KINDS
from traffic_windows.recorded import (
    NO_START_MOVE, AircraftAt, Recorded, StartMove, go_around_rows, recorded, runway_said_rows, traffic_track,
)
from traffic_windows.traffic_levels import ALL, ARRIVALS, ARRIVALS_ONLY, DEPARTURES, RecordedTraffic

#: The kinds of the recorded-traffic artefact each level adds to the arrivals (`traffic_levels`).
ADDED_KINDS = {ARRIVALS: (), DEPARTURES: (DEPARTURE,), ALL: (DEPARTURE, OTHER)}



class Scene:
    """Every flight of one airport and one split (module docstring), and who is in the air at a time; ``judge`` the
    judge contract of its pairs (`traffic_levels.RecordedTraffic.contract`: the departures it holds come with it)."""

    def __init__(self, geometry: AirportGeometry, split: str, flights: Sequence[Recorded], interval_s: float,
                 judge: JudgeContract, span_s: tuple[float, float] | None = None) -> None:
        if any(f.airport != geometry.code for f in flights):
            raise ValueError(f"a scene of {geometry.code} holds a flight of another airport")
        if len({f.key for f in flights}) != len(flights):
            raise ValueError("a flight is twice in one scene")
        self.geometry, self.split, self.interval_s, self.judge = geometry, split, interval_s, judge
        #: a held scene's span (`Held`; None: the whole scene): who is in the air is said only within it
        self.span_s = span_s
        self.flights = tuple(flights)
        self.index = {f.key: k for k, f in enumerate(self.flights)}
        self.start_s = np.array([f.start_s for f in self.flights])
        self.end_s = np.array([f.end_s for f in self.flights])
        self.landing_s = np.array([f.landing_s for f in self.flights])
        self.first_step_s = np.array([f.first_step_s for f in self.flights])
        self.runway_index = np.array([f.runway_index for f in self.flights], dtype=int)
        self.arrival = np.array([f.arrival for f in self.flights], dtype=bool)

    def with_flights(self, flights: Sequence[Recorded]) -> Scene:
        return Scene(self.geometry, self.split, flights, self.interval_s, self.judge, self.span_s)

    def _asked(self, start_s: float, end_s: float) -> None:
        """A held scene refuses by name a question outside its span (`Held`)."""
        if self.span_s is not None and not self.span_s[0] <= start_s <= end_s <= self.span_s[1]:
            raise ValueError(f"a scene of {self.geometry.code} held from {self.span_s[0]:.0f} to {self.span_s[1]:.0f} s "
                             f"is asked who is in the air from {start_s:.0f} to {end_s:.0f} s")

    def flight(self, key: str) -> Recorded:
        """The flight ``key`` of the scene."""
        return self.flights[self.index[key]]

    def in_air(self, time_s: float) -> list[Recorded]:
        """The flights in the air at ``time_s`` (from their first row to their last), in the scene's order."""
        self._asked(time_s, time_s)
        return [self.flights[k] for k in np.flatnonzero((self.start_s <= time_s) & (time_s <= self.end_s))]

    def others_at(self, time_s: float, without: str) -> AircraftAt:
        """The flights in the air at ``time_s`` but ``without`` (the commanded flight's key)."""
        return AircraftAt.of([f.at_step(time_s, self.interval_s) for f in self.in_air(time_s) if f.key != without])

    def between(self, start_s: float, end_s: float) -> list[Recorded]:
        """The flights in the air at some time from ``start_s`` to ``end_s``, in the scene's order."""
        self._asked(start_s, end_s)
        return [self.flights[k] for k in np.flatnonzero((self.start_s <= end_s) & (self.end_s >= start_s))]


class MovedScene:
    """A scene of an augmented window: its airport's scene (``base``, shared, never copied) with flights replaced by
    moved records (by key) and flights added (an inserted one). The moved and added flights come after the base's in
    the order of the aircraft."""

    def __init__(self, base: Scene, *, replaced: Mapping[str, Recorded] = MappingProxyType({}),
                 added: Sequence[Recorded] = ()) -> None:
        if (any(key not in base.index for key in replaced) or any(f.key in base.index for f in added)
                or len({f.key for f in added}) != len(added)):
            raise ValueError("a moved flight is one of the scene's, an added one is not")
        self.base, self.replaced, self.added = base, dict(replaced), tuple(added)
        self.geometry, self.split, self.interval_s, self.judge = base.geometry, base.split, base.interval_s, base.judge

    @property
    def moved_flights(self) -> tuple[Recorded, ...]:
        return (*self.replaced.values(), *self.added)

    def flight(self, key: str) -> Recorded:
        """The flight ``key`` as this scene replays it."""
        if key in self.replaced:
            return self.replaced[key]
        added = {f.key: f for f in self.added}
        return added[key] if key in added else self.base.flights[self.base.index[key]]

    def in_air(self, time_s: float) -> list[Recorded]:
        return ([f for f in self.base.in_air(time_s) if f.key not in self.replaced]
                + [f for f in self.moved_flights if f.start_s <= time_s <= f.end_s])

    def others_at(self, time_s: float, without: str) -> AircraftAt:
        return AircraftAt.of([f.at_step(time_s, self.interval_s) for f in self.in_air(time_s) if f.key != without])

    def between(self, start_s: float, end_s: float) -> list[Recorded]:
        return ([f for f in self.base.between(start_s, end_s) if f.key not in self.replaced]
                + [f for f in self.moved_flights if f.start_s <= end_s and f.end_s >= start_s])


class CompressedScene:
    """A scene of a compressed window: its airport's scene (``base``, shared, never copied) with every flight
    moved toward the time ``anchor_s`` (the commanded aircraft's first predicted step): its offset from it, a whole
    number of Δ, × ``c``, rounded to a whole Δ; its whole record moves (`Recorded.shifted`). PLACEHOLDER, the one place
    of the rule (design `recorded_traffic_kinds.md` §3 item 2, the user's call): a departure or ``other`` aircraft is
    not moved (its shift 0), whatever its offset. The commanded flight's
    offset is 0, so it does not move. The aircraft keep the base's order. A round holds thousands of them, each over
    its airport's whole scene: each keeps only its shifts, in whole Δ, and the moved records that it has given."""

    def __init__(self, base: Scene, anchor_s: float, c: float) -> None:
        if not 0.0 < c < 1.0:
            raise ValueError(f"a compressed scene's c is in (0, 1), got {c:g}")
        if base.span_s is not None:
            raise ValueError(f"a compressed scene moves flights from any time: not built on a held scene of "
                             f"{base.geometry.code}")
        self.base, self.anchor_s, self.c = base, anchor_s, c
        self.geometry, self.split, self.interval_s, self.judge = base.geometry, base.split, base.interval_s, base.judge
        steps = (base.first_step_s - anchor_s) / self.interval_s
        offset = np.rint(steps)
        if not np.allclose(steps[base.arrival], offset[base.arrival], rtol=0.0, atol=1e-9):
            raise ValueError(f"a compressed scene's flights start a whole number of {self.interval_s:g} s from its anchor")
        # [flight] its shift, in whole Δ; 0 for a departure or other aircraft (kept at its recorded time, above)
        self.shift = np.where(base.arrival, np.rint(offset * c) - offset, 0.0).astype(np.int32)
        self._moved: dict[int, Recorded] = {}

    def shift_s(self, k: int) -> float:
        """The shift of the base's flight ``k``, s."""
        return float(self.shift[k]) * self.interval_s

    def _flight(self, k: int) -> Recorded:
        if k not in self._moved:
            self._moved[k] = self.base.flights[k].shifted(self.shift_s(k), self.interval_s)
        return self._moved[k]

    def _span(self) -> tuple[np.ndarray, np.ndarray]:
        """``[flight]`` each moved flight's first and last row's times, s."""
        shift_s = self.shift * self.interval_s
        return self.base.start_s + shift_s, self.base.end_s + shift_s

    def flight(self, key: str) -> Recorded:
        """The flight ``key`` as this scene replays it."""
        return self._flight(self.base.index[key])

    def in_air(self, time_s: float) -> list[Recorded]:
        start_s, end_s = self._span()
        return [self._flight(int(k)) for k in np.flatnonzero((start_s <= time_s) & (time_s <= end_s))]

    def others_at(self, time_s: float, without: str) -> AircraftAt:
        return AircraftAt.of([f.at_step(time_s, self.interval_s) for f in self.in_air(time_s) if f.key != without])

    def between(self, start_s: float, end_s: float) -> list[Recorded]:
        first_s, last_s = self._span()
        return [self._flight(int(k)) for k in np.flatnonzero((first_s <= end_s) & (last_s >= start_s))]


@dataclass(frozen=True)
class Joined:
    """A commanded aircraft of a window other than its anchor (module docstring): its record as the window replays it
    (moved by ``shift_s`` in a compressed window; its labelled G cleared, as the anchor's), its place in the split's
    signals and its shift (s, a whole number of Δ)."""

    record: Recorded
    signal_index: int
    shift_s: float = 0.0


@dataclass(frozen=True)
class Window:
    """One window (module docstring): its kind, the commanded flight (its record, from which the start of a closed loop
    rebuilds it, without its labelled G: its G is its words' in the loop), its scene of the other aircraft and, for an
    augmented window, the flights moved (key, shift s; a compressed window moves every other flight by its scene's c
    instead, `compression`)."""

    kind: str
    commanded: Recorded
    signal_index: int               # the commanded flight's place in the split's signals (its sentence's index)
    scene: Scene | MovedScene | CompressedScene
    moved: tuple[tuple[str, float], ...] = field(default=())
    #: window B's move of the commanded aircraft's start (`StartMove`; every other window moves nothing)
    start_move: StartMove = field(default_factory=lambda: NO_START_MOVE)
    #: the commanded aircraft other than the anchor (module docstring; the windows with one commanded aircraft: none)
    joined: tuple[Joined, ...] = field(default=())
    #: the span T_w of a window of several commanded aircraft (its commanded aircraft are the flights whose row 0
    #: is in [the anchor's row 0, + T_w)), s; the windows with one commanded aircraft: 0
    span_s: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in WINDOW_KINDS:
            raise ValueError(f"a window is one of {WINDOW_KINDS}, not {self.kind!r}")
        if self.span_s < 0.0:
            raise ValueError(f"a window's span is not negative, got {self.span_s:g} s")
        if (self.kind == MOVED_START) != (self.start_move != NO_START_MOVE):
            raise ValueError("window B, and only it, moves its commanded aircraft's start")
        if (self.kind == COMPRESSED) != isinstance(self.scene, CompressedScene) or (
                self.kind == COMPRESSED and self.scene.anchor_s != self.commanded.first_step_s):
            raise ValueError("a compressed window, and only it, has a compressed scene, about its commanded aircraft's "
                             "first predicted step")
        if self.commanded.go_around.any() or any(j.record.go_around.any() for j in self.joined):
            raise ValueError(f"{self.commanded.key}: the commanded aircraft's G comes from its words in force, never from "
                             "its labelled sentence (a withheld field)")
        if len({r.key for r in self.commanded_all}) != len(self.joined) + 1:
            raise ValueError(f"{self.commanded.key}: a window commands each flight once")
        interval = self.scene.interval_s
        plain = isinstance(self.scene, Scene)
        if any(item.record.airport != self.commanded.airport or (plain and item.shift_s > 0.0)
               or (not plain and self.scene.flight(item.record.key).first_step_s != item.record.first_step_s)
               for item in self.joined):
            raise ValueError(f"{self.commanded.key}: a commanded aircraft of the window lands at its airport, moved "
                             f"toward the anchor (earlier) or not at all on its scene (D146), or as its kind's scene "
                             f"replays it (D232)")
        for item in self.joined:              # before the anchor's row 0: taken over (module docstring)
            steps = (item.record.first_step_s - self.first_step_s) / interval
            if abs(steps - round(steps)) > 1e-9 or abs(item.shift_s / interval - round(item.shift_s / interval)) > 1e-9:
                raise ValueError(f"{item.record.key}: a commanded aircraft joins at a whole step from the anchor's row "
                                 f"0, shifted by a whole number of {interval:g} s rows")

    @property
    def row0_s(self) -> float:
        """The UTC epoch of the commanded aircraft's row 0 on the Δ grid."""
        return self.commanded.first_step_s - OBSERVATION_S

    @property
    def first_step_s(self) -> float:
        return self.commanded.first_step_s

    @property
    def step0_s(self) -> float:
        """The UTC epoch of the window's step 0: the earliest row 0 of its commanded aircraft (module docstring: the
        anchor's, `row0_s`, unless an aircraft is taken over)."""
        return min(r.first_step_s for r in self.commanded_all) - OBSERVATION_S

    @property
    def compression(self) -> float:
        """A compressed window's c; 1 for every other window."""
        return self.scene.c if isinstance(self.scene, CompressedScene) else 1.0

    def step_s(self, step: int) -> float:
        """The UTC epoch of the window's step ``step`` (step 0 at `step0_s`): a multiple of Δ."""
        return self.step0_s + step * self.scene.interval_s

    @property
    def commanded_all(self) -> tuple[Recorded, ...]:
        """The records of the commanded aircraft, the anchor first (module docstring)."""
        return (self.commanded, *(item.record for item in self.joined))

    @property
    def signal_indices(self) -> tuple[int, ...]:
        """The commanded aircraft's places in the split's signals, the anchor first."""
        return (self.signal_index, *(item.signal_index for item in self.joined))

    def join_steps(self) -> np.ndarray:
        """``[commanded]`` each commanded aircraft's row 0 on the window's steps (from `step0_s`: the anchor's 0 unless
        an aircraft is taken over)."""
        interval, first = self.scene.interval_s, min(r.first_step_s for r in self.commanded_all)
        return np.array([int(round((r.first_step_s - first) / interval)) for r in self.commanded_all], dtype=np.int64)

    def given_rows(self) -> np.ndarray:
        """``[commanded]`` each commanded aircraft's given rows K (module docstring): the Δ rows from its first
        predicted step to the anchor's, 0 for one whose row 0 is at or after the anchor's."""
        interval = self.scene.interval_s
        return np.array([max(0, int(round((self.first_step_s - r.first_step_s) / interval))) for r in self.commanded_all],
                        dtype=np.int64)

    def others_at(self, step: int) -> AircraftAt:
        """The recorded aircraft in the air at step ``step``: every flight of the scene but the commanded ones."""
        if not self.joined:
            return self.scene.others_at(self.step_s(step), self.commanded.key)
        time_s, commanded = self.step_s(step), {r.key for r in self.commanded_all}
        return AircraftAt.of([f.at_step(time_s, self.scene.interval_s) for f in self.scene.in_air(time_s)
                              if f.key not in commanded])


def airport_scenes(directory: Path, split: str, spec: VocabularySpec, interval_s: float,
                   geometries: Mapping[str, AirportGeometry], category_of: Callable[[str], str] = wake_category,
                   traffic: RecordedTraffic = ARRIVALS_ONLY) -> tuple[dict[str, Scene], list[FlightSignals]]:
    """Each airport's scene of ``split`` (its signals, with the artefact's checks, which refuse a test day; each
    flight's G from its labelled instructions, module docstring; the recorded traffic of ``traffic``'s level), and the
    split's signals in order."""
    signals = load_signals(directory, split)
    return scenes_of(dict(enumerate(signals)), directory, split, spec, interval_s, geometries, category_of,
                     traffic), signals


#: A held scene's span (`held_for`): from this long before its commanded flight's first row to this long after its
#: last. Wider than any loop asks (the scene refuses a question outside it, `Scene._asked`): a loop asks from the
#: window's first step to the end of its commanded flight's time limit.
HELD_BEFORE_S = 600.0
HELD_AFTER_S = 3600.0


@dataclass(frozen=True)
class Held:
    """A held scene (module docstring): its split, its airport, its span (UTC s, first and last) and the places in the
    split's signals of the flights it holds (`held_for`)."""

    split: str
    airport: str
    span_s: tuple[float, float]
    places: frozenset[int]


def held_for(directory: Path, split: str, flight: str, also: Collection[str] = ()) -> Held:
    """The held scene of a window of the flight ``flight`` (its key) of ``split``: its airport's flights in the air at
    some time from `HELD_BEFORE_S` before its first row to `HELD_AFTER_S` after its last, and the flights ``also`` (keys:
    a window's inserted flight's source, its moved leader), from the records and the rows' times alone
    (`labeller.artefact.signal_spans`)."""
    place = {item["dataset_id"]: k for k, item in enumerate(signals_flights(directory, split))}
    missing = sorted({flight, *also} - set(place))
    if missing:
        raise ValueError(f"{missing[:3]} are not {split} flights")
    airports, spans = signal_spans(directory, split)
    airport, (first_s, last_s) = airports[place[flight]], spans[place[flight]]
    span_s = (float(first_s) - HELD_BEFORE_S, float(last_s) + HELD_AFTER_S)
    if any(airports[place[key]] != airport for key in also):
        raise ValueError(f"a flight of {sorted(also)} lands elsewhere than {flight}'s {airport}")
    near = [k for k, code in enumerate(airports)
            if code == airport and spans[k, 0] <= span_s[1] and spans[k, 1] >= span_s[0]]
    return Held(split, airport, span_s, frozenset(near) | {place[key] for key in also})


def scenes_of(signals: Mapping[int, FlightSignals], directory: Path, split: str, spec: VocabularySpec,
              interval_s: float, geometries: Mapping[str, AirportGeometry],
              category_of: Callable[[str], str] = wake_category, traffic: RecordedTraffic = ARRIVALS_ONLY,
              held: Held | None = None) -> dict[str, Scene]:
    """`airport_scenes` of the split's signals ``signals`` (by their place in the split's signals) as the artefact's
    reader gives them (`load_signals`), read once by a caller that holds them already (the split's start, opened once).
    Above the level ``arrivals`` each scene adds, after its arrivals, the departures (and the ``other`` tracks) of
    ``split`` from ``traffic``'s artefact, which must belong to ``directory``
    (`labeller.recorded_traffic.load_recorded_traffic`). ``held``: None (the default), a scene of every airport of
    ``geometries``, ``signals`` every flight of the split, each of one of them; else the held scene of ``held``'s
    airport (module docstring; ``signals`` its flights, `Held.places`), the tracks of its span alone read."""
    if held is not None and (held.split != split or held.airport not in geometries or set(signals) != held.places):
        raise ValueError(f"a held scene of {held.split} at {held.airport} holds the flights of its places, of the "
                         f"split {split!r} at an airport of the geometries {sorted(geometries)}")
    codes = list(geometries) if held is None else [held.airport]
    interval_rows(interval_s, spec.step_s)
    labelled = load_sentences(directory, split, spec, ("signal_index", "go_around_offsets", "go_around_row",
                                                       "runway_again_row", "instruction_flight", "instruction_column",
                                                       "instruction_value", "instruction_row"))
    offsets = labelled["go_around_offsets"]
    go_around = {i: np.zeros(s.n_rows, dtype=bool) for i, s in signals.items()}  # no sentence, or no go-around: G false
    runway_said: dict[int, np.ndarray | None] = dict.fromkeys(signals)        # no sentence: the landed runway
    words = (labelled["instruction_column"] == RUNWAY) & (labelled["instruction_value"] != RUNWAY_GO_AROUND)
    flight, value, row = (labelled[f"instruction_{name}"][words] for name in ("flight", "value", "row"))
    order = np.lexsort((row, flight))
    flight, value, row = flight[order], value[order], row[order]
    starts = np.searchsorted(flight, np.arange(len(labelled["signal_index"]) + 1))
    for k, index in enumerate(labelled["signal_index"].tolist()):
        if index not in signals:
            continue
        rows = slice(int(offsets[k]), int(offsets[k + 1]))
        go_around[index] = go_around_rows(signals[index].n_rows, labelled["go_around_row"][rows].tolist(),
                                          labelled["runway_again_row"][rows].tolist())
        mine = slice(int(starts[k]), int(starts[k + 1]))
        runway_said[index] = runway_said_rows(signals[index].n_rows, list(zip(row[mine].tolist(), value[mine].tolist())))
    flights: dict[str, list[Recorded]] = {code: [] for code in codes}
    for index in sorted(signals):
        s = signals[index]
        flights[s.airport].append(recorded(s, geometries[s.airport], interval_s, spec.step_s, go_around[index],
                                           runway_said[index], category_of))
    if ADDED_KINDS[traffic.level]:
        if spec.step_s != ROW_STEP_S:
            raise ValueError(f"the recorded traffic is on {ROW_STEP_S:g} s rows, the spec's rows {spec.step_s:g} s")
        holding_s, departures, ungrounded, unturned = traffic.contract.departure_holding_s, 0, 0, 0
        # a departure's rows begin up to its holding time and roll (and a row) before its lift-off (`ground_rows`)
        lead_s = 0.0 if holding_s is None else holding_s + DEPARTURE_ROLL_S + spec.step_s
        span = {} if held is None else {"airports": (held.airport,),
                                        "span_s": (held.span_s[0], held.span_s[1] + lead_s)}
        for track in load_recorded_traffic(this_checkout(traffic.artefact), directory, split, geometries, **span):
            if track.kind in ADDED_KINDS[traffic.level]:
                flight = traffic_track(track, spec.step_s, geometries[track.airport], holding_s)
                flights[track.airport].append(flight)
                if flight.departure_runway is not None:
                    departures += 1
                    ungrounded += int(flight.liftoff_s <= flight.start_s)
                    unturned += int(math.isnan(flight.departure_turn_deg[0]))
        if departures:                  # stated: a first turn not known never diverges (`judge_rules`, ifr-departures-v4)
            print(f"{split}: {unturned} of {departures} departures have no track in their first "
                  f"{DEPARTURE_TURN_S:g} s after lift-off (no first turn)", flush=True)
        if holding_s is not None:       # stated, not silent: these enter at their record's row 0 (`ground_rows`)
            print(f"{split}: {ungrounded} of {departures} departures begin before their runway's threshold and enter "
                  f"at their record's row 0, not {holding_s:g} s before their roll start", flush=True)
    return {code: Scene(geometries[code], split, items, interval_s, traffic.contract,
                        None if held is None else held.span_s)
            for code, items in flights.items()}


def commandable_windows(scenes: Mapping[str, Scene], signals: Mapping[int, FlightSignals],
                        not_commandable: Mapping[str, str]) -> list[Window]:
    """Every flight of the split's ``signals`` (by their place in the split's signals: every flight, or a held scene's,
    `Held`) that may be commanded (not in ``not_commandable``, by key: `traffic_windows.commandable.not_commandable`)
    as the commanded flight of a real window on its airport's scene (``scenes``), in signal order (rule 2 of the window
    rules: the anchors); each window keeps its place in the split's signals."""
    windows = []
    for index in sorted(signals):
        flight = signals[index]
        if flight.dataset_id in not_commandable:
            continue
        scene = scenes[flight.airport]
        own = scene.flight(flight.dataset_id)
        windows.append(Window(REAL, replace(own, go_around=np.zeros_like(own.go_around)), index, scene))
    return windows


