"""A flown track of any method judged as the two-tier model's flights are: the one judge of a track below the methods
(architecture review 2.6, 2026-11-20; moved from `ts_transformer/campaign/baseline_judge.py` and `optimizer_tracks.py`).
The position-only baselines (single flights and windows), the optimizer's replays and the windows' evaluation
(`apps/evaluation/windows`) read it.

**A track of positions** (`track_states`; the user, 2026-11-06: "baseline 的 evaluation 不要自己再写一套") becomes
executor states on the same 2 s rows:

- the chart channels (`flight_series.channels.CHANNELS`): east, north and height above the frame's origin, and their
  central differences (one-sided at the last row), the observed rows before the start included, so row 0 (the start,
  observed) reads its observed row before and its first predicted row after;
- the states from them by the one inverse, `flight_series.channels.states_from_channels`: latitude, longitude, height
  MSL, and the PHYSICAL velocity (the airport frame is an equirectangular chart: a chart derivative is not a speed; its
  transport factors are undone there, about 0.3 % on a north–south final), V total, ψ math-ENU, γ. A track is flown
  without wind, so V is a ground speed (the user, 2026-11-06);
- load factor: a coordinated level turn at the track's turn rate, n = √(1 + (V cos γ · ψ̇ / g)²), ψ̇ the central
  difference of ψ unwrapped (the one control the evaluation reads: its speed gate's √n);
- mass: the flight scenario's (`FlightScenario.initial.m`), held.

**A replay of samples** (`track_rows`, the optimizer's): the executor's states on the rows, interpolated between the
samples; ``NO_DYNAMICS``, ``NO_SOLUTION`` and ``REPLAY_ENDED`` name the outcomes of a flight a method does not fly and of
a replay that ends early.

**The landing outcome** (`judge_track`): the judge (`landing_judge.outcome_of_track`) reads the states with the
executor's events and tests: R the flight's landed runway on every row (a baseline says no runway; R is used for the
judging only), G false, an approach crossing judged by the evaluation package, its speed read as a ground speed plus
the METAR headwind at the crossing's UTC (`landing_judge.CrossingWind`, the user, 2026-11-06).

**Separation** (`separation_loss`, the user, 2026-11-06) of one flight is judged as stage C judges a commanded aircraft:
at each Δ step after the start, before the row the outcome is read at, the flight and the recorded traffic of its
airport and split (`traffic_windows.scene.Scene`: every other flight's observed rows, its R and G from its labelled
sentence) go to the one judge (`traffic_windows.judge.traffic`, `commanded_loss`: JO 7110.65BB's IFR rules, C36). The
flight has R the landed runway (in force from the step after the start, as a runway word said at the first predicted
step), G false. A landed flight is judged once more at its crossing row, over its threshold: it answers there only
for the threshold rules on it (J14, J15; `traffic_scene.separation.answers_over_threshold`, the user 2026-11-23), as
stage C's landed aircraft. The event is the first loss for which it answers. The recorded traffic does not react to the
flight, as in stage C.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from aerodynamic_model.common import GRAVITY_MPS2
from executor.frame import ALT, GAMMA, LAT, LON, MASS, PSI, SPEED
from flight_series.channels import states_from_channels
from geokit import wgs84_curvature_radii
from landing_judge import CrossingWind, outcome_of_track
from traffic_scene.runway_schedule import Separation
from traffic_scene.separation import answers_over_threshold
from traffic_windows.judge import commanded_loss, joined, scene_position_at, step_losses, traffic
from traffic_windows.recorded import Aircraft, AircraftAt, rows_position_at
from traffic_windows.scene import Scene
from vocabulary.airport import AirportGeometry
from vocabulary.masks.procedure import Final
from vocabulary.spec import VocabularySpec

#: The outcomes of a flight a method does not fly, and of a replay that ends before the threshold and the limit.
NO_DYNAMICS, NO_SOLUTION, REPLAY_ENDED = "no_dynamics", "no_solution", "replay_ended"


def track_states(before: np.ndarray, flown: np.ndarray, geometry: AirportGeometry, mass_kg: float,
                 row_s: float) -> tuple[np.ndarray, np.ndarray]:
    """``[T, 7]`` executor states and ``[T]`` load factors of the rows ``flown`` ``[T, 3]`` (row 0 the start), with the
    observed rows ``before`` ``[K, 3]`` ahead of it (module docstring). Positions are east, north and height MSL."""
    full = np.concatenate((np.asarray(before, dtype=np.float64), np.asarray(flown, dtype=np.float64)))
    if len(flown) < 2 or not np.isfinite(full).all():
        raise ValueError("a rolled track needs its start and a predicted row, every position finite")
    channels = np.column_stack((full[:, 0], full[:, 1], full[:, 2] - geometry.frame.alt0,
                                np.gradient(full, row_s, axis=0)))
    every = np.empty((len(full), 7))
    for row, (_, state) in enumerate(states_from_channels(np.arange(len(full)) * row_s, channels, geometry.frame,
                                                          mass_kg=mass_kg)):
        every[row, [LAT, LON, ALT, SPEED, PSI, GAMMA, MASS]] = (state.latitude, state.longitude, state.altitude,
                                                                 state.V, state.psi, state.gamma, state.m)
    turn_rate = np.gradient(np.unwrap(every[:, PSI]), row_s)
    horizontal = every[:, SPEED] * np.cos(every[:, GAMMA])
    k = len(before)
    return every[k:], np.sqrt(1.0 + (horizontal[k:] * turn_rate[k:] / GRAVITY_MPS2) ** 2)


@dataclass(frozen=True)
class Judged:
    """One flown track judged: its outcome, the state row it is read at, its crossing (with the evaluation's verdict
    on an approach crossing), and its states and load factors to that row."""

    outcome: str
    end_row: int
    crossing: dict[str, Any] | None
    states: np.ndarray
    load_factor: np.ndarray


def judge_track(before: np.ndarray, flown: np.ndarray, geometry: AirportGeometry, runway_index: int, mass_kg: float,
                typecode: str, spec: VocabularySpec, wind: CrossingWind) -> Judged:
    """`track_states` of a flown track judged by `landing_judge.outcome_of_track` (module docstring)."""
    states, load_factor = track_states(before, flown, geometry, mass_kg, spec.step_s)
    outcome, end_row, crossing = outcome_of_track(states, load_factor, spec.step_s, runway_index, geometry, spec,
                                                  typecode, wind)
    return Judged(outcome, end_row, crossing, states[: end_row + 1], load_factor[: end_row + 1])


def separation_loss(track: np.ndarray, end_row: int, key: str, runway_index: int, start_utc_s: float, scene: Scene,
                    separation: Separation, finals: Sequence[Final], every: int, row_s: float, *, landed: bool
                    ) -> dict[str, Any] | None:
    """The first loss of separation that the flight ``key`` answers for (module docstring), None without one.

    ``track`` is ``[T, 3]`` (row 0 the start, east, north, height MSL), judged at the rows ``every``, ``2 · every``, …
    before ``end_row`` (stage C judges no aircraft at the step it ends in), and, ``landed`` (its outcome), at the
    first of those steps at or after ``end_row`` (its crossing), over its threshold at its crossing's state (as the
    window loop judges a landed aircraft at the step flown to); ``start_utc_s`` is the UTC of row 0; ``scene`` holds
    the flight ``key`` itself (its CWT category is read there, and it is not one of the others)."""
    category = scene.flight(key).category
    flown = {key: lambda time: rows_position_at(track[:, 0], track[:, 1], start_utc_s, row_s, time, key)}
    position_at = scene_position_at(scene, (), flown)              # before row 0: its record, the scene's
    over_step = -(-end_row // every) * every                        # the step at or after the crossing
    for row in [*range(every, end_row, every), *([over_step] if landed else [])]:
        time_s, over = start_utc_s + row * row_s, landed and row == over_step
        at = min(row, end_row)                                       # over it: at its crossing's state
        own = AircraftAt.of([Aircraft(key=key, at=tuple(track[at]), before=tuple(track[at - 1]), known=True,
                                      runway_index=runway_index, category=category, last_step=over, go_around=False)])
        aircraft = joined(own, scene.others_at(time_s, key))
        scene_now = traffic(aircraft, scene.geometry, separation, finals, row_s, time_s=time_s, position_at=position_at)
        if over:
            loss = next((loss for loss in step_losses(scene_now, aircraft.last_step, separation, scene.judge)
                         if answers_over_threshold(loss, 0)), None)
        else:
            loss = commanded_loss(scene_now, aircraft.last_step, separation, scene.judge)
        if loss is not None:
            return {"row": row, "time_s": row * row_s, "kind": loss.kind, "relation": loss.relation,
                    "other": aircraft.keys[loss.j if loss.i == 0 else loss.i], "required_m": loss.required_m,
                    "distance_m": loss.distance_m, "vertical_m": loss.vertical_m}
    return None


def track_rows(samples: np.ndarray, load_factor: np.ndarray, row_s: float, limit_rows: int
               ) -> tuple[np.ndarray, np.ndarray]:
    """``[K, 7]`` executor states and ``[K]`` load factors on the rows ``row_s`` apart from a replay's ``samples``
    ``[T, 8]`` (t from 0, latitude, longitude, height, V, ψ math-ENU, γ, mass) and their load factors ``[T]`` (module
    docstring): each row interpolated between samples (ψ unwrapped); the rows end at the first row at or after the last
    sample, carried on from it in a straight line at its velocity; at most ``limit_rows`` rows after the start."""
    t = samples[:, 0]
    if t[0] != 0.0 or len(t) < 2 or np.any(np.diff(t) <= 0.0):
        raise ValueError("a replay starts at t = 0 and its samples follow in time")
    last = min(int(math.ceil(t[-1] / row_s - 1e-9)), limit_rows)
    times = np.arange(last + 1) * row_s
    inside = np.minimum(times, t[-1])
    columns = samples[:, 1:].copy()
    columns[:, 4] = np.unwrap(columns[:, 4])
    rows = np.column_stack([np.interp(inside, t, columns[:, c]) for c in range(7)])
    beyond = times - inside                                   # > 0 only on a row after the last sample
    if beyond[-1] > 0.0:
        lat, _lon, alt, speed, psi, gamma, _m = rows[-1]
        meridian, normal = wgs84_curvature_radii(lat)
        horizontal = speed * math.cos(gamma) * beyond[-1]
        rows[-1, 0] += math.degrees(horizontal * math.sin(psi) / meridian)
        rows[-1, 1] += math.degrees(horizontal * math.cos(psi) / (normal * math.cos(math.radians(lat))))
        rows[-1, 2] = alt + speed * math.sin(gamma) * beyond[-1]
    states = np.empty((len(rows), 7))
    states[:, [LAT, LON, ALT, SPEED, PSI, GAMMA, MASS]] = rows
    return states, np.interp(inside, t, load_factor)
