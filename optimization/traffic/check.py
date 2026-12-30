"""A window — one commanded scenario in its airport's recorded traffic — and the judge of a flown track.

The judge runs on the REPLAY (what ``evaluation`` grades), at every check step and at every threshold
crossing in the window (the wake rule applies when a leader is over its threshold). It sees the
commanded aircraft and the recorded aircraft within :data:`NEAR_M` of it: every minimum the rules apply
is shorter than half that (the largest, 8 NM wake = 14.8 km), and an aircraft between two others on one
final is near both, so the cut changes no loss that involves the commanded aircraft (design §5.2).

**The judge at an instant is the window layer's** (`traffic_windows.judge.traffic` and `step_losses`; architecture
review 1.1, 2026-11-20), the judge every method's windows are published by (`evaluation.windows.judge`): the aircraft
on the airport's chart (`AirportGeometry.frame`), each one's motion from its position one row (`Traffic.row_s`) before
(`traffic_windows.motion.motion`), established on the finals of the airport's candidates
(`labeller.procedure.airport_finals`), on the window layer's approach clock (`traffic_windows.runways.airport_separation`).
A recorded aircraft's runway in force R and go-around flag G are its sample's at or before the instant
(`RecordedFlight.sample_at`: the window layer's, `traffic.layer_window.flight_of_record`); the commanded aircraft flies
its scenario's runway and never goes around, and before its first flown instant its motion is read off its record. An
aircraft over its threshold now — a recorded arrival at its last sample, the commanded aircraft at its replay's end —
is marked so (`AircraftAt.last_step`): the wake minimum behind it applies, and the commanded aircraft over its
threshold answers only for the threshold rules on it (J14, J15), as the window layer's judges read a landed aircraft
(`traffic_windows.answering.answers`). It is judged where it is: its
replay ends a few centimetres past the threshold, so it is no longer on its final and a follower's pair with it is
radar or vertical there (the layer judges a recorded arrival at its last row before the crossing, still on its final).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from optimization.approach_constraints import TargetFrame
from flight_scenarios import FlightScenario
from labeller.procedure import airport_finals
from traffic_scene.grid import row0_utc_s
from traffic_windows.judge import step_losses, traffic as judged_scene
from traffic_windows.recorded import Aircraft, AircraftAt
from traffic_windows.runways import airport_separation
from trajectory_data_process.harvest.utc import parse_iso_utc_s
from vocabulary.airport import AirportGeometry, departure_place
from vocabulary.masks.procedure import Final
from vocabulary.masks.separation import runway_lines

from . import rules
from .scene import RecordedFlight, Traffic

#: The judge sees the recorded aircraft within this horizontal distance of the commanded one.
NEAR_M = 30_000.0


@dataclass(frozen=True)
class Window:
    """One commanded scenario and the recorded aircraft that can share its airspace. Times are seconds from the
    commanded start (``t0_utc_s``). ``frame`` and ``rules`` are the solver's (its rows' frame, the slots' times);
    ``geometry``, ``finals``, ``separation``, ``row_s`` and the contract ``judge`` the judge's (module docstring); ``own``
    the commanded aircraft's record."""

    flight_key: str
    t0_utc_s: float
    frame: TargetFrame
    rules: rules.Separation
    runway: str
    category: str | None
    recorded: tuple[RecordedFlight, ...]
    categories: tuple[str | None, ...]
    uncategorised_types: tuple[str, ...]       # types the CWT tables do not list (judged on radar alone)
    geometry: AirportGeometry
    finals: tuple[Final, ...]
    separation: rules.Separation
    row_s: float
    own: RecordedFlight
    judge: rules.JudgeContract


#: `airport_finals` by procedure root and airport geometry: read once a process.
_FINALS: dict[tuple[str, str], tuple[Final, ...]] = {}


def _airport_finals(geometry: AirportGeometry, procedure_root: str | Path) -> tuple[Final, ...]:
    key = (str(procedure_root), json.dumps(geometry.to_dict(), sort_keys=True))
    if key not in _FINALS:
        _FINALS[key] = airport_finals(geometry, root=Path(procedure_root))
    return _FINALS[key]


def make_window(scenario: FlightScenario, traffic: Traffic, *, procedure_root: str | Path,
                horizon_s: float) -> Window:
    """``scenario``'s window: every recorded aircraft in the air within ``horizon_s`` of its start.
    The distance minima become times at the commanded aircraft's target speed (MD9)."""
    source = scenario.source
    key = source["flight_key"]
    own = traffic.flight(key)
    t0 = parse_iso_utc_s(source["entry_time_utc"])
    recorded = tuple(traffic.airborne(t0, t0 + horizon_s, exclude=key))
    types = [own.typecode] + [f.typecode for f in recorded]
    categories = [rules.category(t) for t in types]
    return Window(
        flight_key=key, t0_utc_s=t0, frame=TargetFrame(scenario.target.latitude, scenario.target.longitude),
        rules=rules.separation(traffic.runway_targets, scenario.target.V),
        runway=source["runway"], category=categories[0],
        recorded=recorded, categories=tuple(categories[1:]),
        uncategorised_types=tuple(sorted({t for t, c in zip(types, categories) if t is not None and c is None})),
        geometry=traffic.geometry, finals=_airport_finals(traffic.geometry, procedure_root),
        separation=airport_separation(traffic.geometry), row_s=traffic.row_s, own=own,
        judge=rules.judge_contract(traffic.judge),
    )


@dataclass(frozen=True)
class FlownTrack:
    """The commanded aircraft's replay: times from the window start, MSL positions."""

    t_s: np.ndarray
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    alt_m: np.ndarray

    @classmethod
    def from_samples(cls, samples) -> "FlownTrack":
        """From ``scenario_replay.StateSample`` rows."""
        return cls(*(np.array([getattr(s, name) for s in samples]) for name in ("t", "lat", "lon", "alt")))

    def at(self, t_s: float) -> tuple[float, float, float]:
        """``(lat, lon, alt)`` interpolated."""
        return (float(np.interp(t_s, self.t_s, self.lat_deg)), float(np.interp(t_s, self.t_s, self.lon_deg)),
                float(np.interp(t_s, self.t_s, self.alt_m)))


@dataclass(frozen=True)
class Conflict:
    """A loss of separation between the commanded aircraft and recorded aircraft ``other``."""

    t_s: float
    other: int                  # index into ``Window.recorded``
    kind: str                   # the judge's kind (rules.IN_TRAIL, ...)
    required_m: float
    distance_m: float
    vertical_m: float
    above: bool                 # the commanded aircraft is above the other one
    responsible: bool           # the commanded aircraft answers for it (two-tier D93)
    measure: str                # the requirement's measure (`rules.Loss.measure`: its row family, `rows.row_spec`)
    heights: bool               # vertical separation counts


@dataclass(frozen=True)
class Check:
    times_s: np.ndarray         # every instant judged
    conflicts: tuple[Conflict, ...]
    background: int             # losses between two recorded aircraft near the commanded one


def check_times(window: Window, end_s: float, step_s: float) -> np.ndarray:
    """The UTC multiples of ``step_s`` in ``[0, end]`` (MD6: one grid for every aircraft, as the
    two-tier scene step), the window's start and end, and every threshold crossing inside it (the wake
    rule's instants)."""
    first = row0_utc_s(window.t0_utc_s, step_s) - window.t0_utc_s
    landings = [f.end_utc_s - window.t0_utc_s for f in window.recorded if f.arrival]
    return np.unique(np.concatenate([np.arange(first, end_s, step_s), [0.0, end_s],
                                     [t for t in landings if 0.0 <= t <= end_s]]))


def _on_chart(window: Window, lat: float, lon: float, alt: float) -> tuple[float, float, float]:
    e, n = window.geometry.frame.horizontal_from_latlon(lat, lon)
    return float(e), float(n), float(alt)


def _recorded_at(window: Window, flight: RecordedFlight, t_utc_s: float) -> tuple[float, float, float]:
    return _on_chart(window, *(float(v[0]) for v in flight.at(np.array([t_utc_s]))))


def _runway_index(window: Window, runway: str | None) -> int:
    return -1 if runway is None else window.geometry.candidate_index(runway)


def position_at(window: Window, flown: FlownTrack):
    """Where the window's aircraft were (`traffic_windows.judge.PositionAt`, the release): the commanded aircraft on
    its replay from its first time, before it on its record; a recorded aircraft on its record; None outside a record."""
    def at(key: str, utc_s: float):
        t = utc_s - window.t0_utc_s
        if key == window.flight_key and t >= float(flown.t_s[0]):
            return _on_chart(window, *flown.at(t))[:2]
        flight = window.own if key == window.flight_key else next(f for f in window.recorded if f.flight_key == key)
        if not flight.start_utc_s <= utc_s <= flight.end_utc_s:
            return None
        return _recorded_at(window, flight, utc_s)[:2]

    return at


def check(window: Window, flown: FlownTrack, *, step_s: float) -> Check:
    """Judge ``flown`` against the recorded traffic at every check instant (module docstring)."""
    end_s = float(flown.t_s[-1])
    history = position_at(window, flown)
    times = check_times(window, end_s, step_s)
    conflicts, background = [], 0
    own_runway = _runway_index(window, window.runway)
    for t in times:
        now = window.t0_utc_s + t
        at = _on_chart(window, *flown.at(t))
        if t - window.row_s >= float(flown.t_s[0]):
            before, known = _on_chart(window, *flown.at(t - window.row_s)), True
        elif window.own.start_utc_s <= now - window.row_s <= window.own.end_utc_s:
            before, known = _recorded_at(window, window.own, now - window.row_s), True
        else:
            before, known = (0.0, 0.0, 0.0), False
        present = [Aircraft(key=window.flight_key, at=at, before=before, known=known, runway_index=own_runway,
                            category=window.category, last_step=t == end_s, go_around=False)]
        index = [-1]                                            # -1: the commanded aircraft
        for k, flight in enumerate(window.recorded):
            if not flight.start_utc_s <= now <= flight.end_utc_s:
                continue
            here = _recorded_at(window, flight, now)
            if np.hypot(here[0] - at[0], here[1] - at[1]) > NEAR_M:
                continue
            seen = now - window.row_s >= flight.start_utc_s
            sample = flight.sample_at(now)
            # a departure: its runway and the time since its estimated lift-off, which S9's rules read
            departs = flight.departure_runway is not None
            present.append(Aircraft(
                key=flight.flight_key, at=here,
                before=_recorded_at(window, flight, now - window.row_s) if seen else (0.0, 0.0, 0.0), known=seen,
                runway_index=_runway_index(window, flight.runway_in_force[sample]), category=window.categories[k],
                last_step=flight.arrival and now == flight.end_utc_s,       # a landing, not a track's end
                go_around=bool(flight.go_around[sample]), departure_runway=flight.departure_runway,
                since_liftoff_s=now - flight.liftoff_utc_s if departs else float("nan"), kind=flight.kind))
            index.append(k)
        aircraft = AircraftAt.of(present)
        scene = judged_scene(aircraft, window.geometry, window.separation, window.finals, window.row_s, time_s=now,
                             position_at=history)
        for loss in step_losses(scene, aircraft.last_step, window.separation, window.judge):
            if 0 not in (loss.i, loss.j):
                background += 1
                continue
            j = loss.j if loss.i == 0 else loss.i
            # over its threshold the commanded aircraft answers only for the threshold rules on it (as the window
            # layer's judges read a landed aircraft: `traffic_windows.answering.answers`)
            conflicts.append(Conflict(float(t), index[j], loss.kind, loss.required_m, loss.distance_m,
                                      loss.vertical_m, at[2] >= present[j].at[2],
                                      0 in loss.responsible and (t != end_s or rules.answers_over_threshold(loss, 0)),
                                      loss.measure, loss.heights))
    return Check(times, tuple(conflicts), background)


def landing_clear_s(window: Window, conflict: Conflict, *, margin: float) -> float:
    """A threshold rule's loss on the commanded aircraft over its threshold against a recorded departure (J14 on M5,
    J15 on M6): the earliest landing time (s from the window start) from which the rule of the loss's kind is kept
    against that departure with its minimum × (1 + ``margin``), at every sample of the departure's record from the
    sample at or before the loss on — the sample after the last one where it is lost (the record's last sample +
    `Window.row_s` where it is lost there: then the departure has left the scene). The interval that holds the loss
    counts as lost (the judge found it lost inside), so the bound is always past the loss. The departure's place from
    its record (the window layer's `vocabulary.airport.departure_place`), the rules the window's contract's own, asked
    on `traffic_scene.separation.against_departure` (the separation mask asks the same). Between two samples the rule
    is read at the later one: the bound can be late by one sample interval (the approximation of this row)."""
    flight = window.recorded[conflict.other]
    off, geometry = flight.departure_runway, window.geometry
    first = max(int(np.searchsorted(flight.t_utc_s, window.t0_utc_s + conflict.t_s, side="right")) - 1, 0)
    times = flight.t_utc_s[first:]
    count = len(times)
    past, distance, length = np.full(count, np.nan), np.full(count, np.nan), np.full(count, np.nan)
    if off in {c.ident for c in geometry.candidates}:
        candidate = geometry.candidates[geometry.candidate_index(off)]
        lat, lon, _ = flight.at(times)
        for k in range(count):
            e, n = geometry.frame.horizontal_from_latlon(float(lat[k]), float(lon[k]))
            past[k], distance[k] = departure_place(candidate, float(e), float(n))
        length[:] = candidate.length_m
    own = geometry.candidates[geometry.candidate_index(window.runway)]
    case = rules.against_departure(window.separation, own.ident, own.course_deg, True, off,
                                   times - flight.liftoff_utc_s, past, distance, length, math.nan, math.inf,
                                   runway_lines(geometry))
    lost = [other - 1 for other, rule in window.judge.at_threshold(window.separation, case, 0)
            if rule.kind == conflict.kind and rule.measured_m < rule.required_m * (1.0 + margin)]
    last = max(lost, default=0)                     # sample 0 opens the interval that holds the loss
    return float((times[last + 1] if last + 1 < count else times[last] + window.row_s) - window.t0_utc_s)
