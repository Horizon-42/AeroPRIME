"""The tokens of Traffic Attention (the traffic module): for each other aircraft of a traffic window at one step, what
it is to the commanded aircraft (the edge features) and its own motion, from its recorded state and the separation
judge's answer on the pair at that step.

**When.** At each step of the window, one instant for every aircraft: the commanded aircraft's row and each other
aircraft's row at that time. Nothing is carried from step to step, and no value of a later row is read (the release of
a departure, 5-8-4, reads where the commanded aircraft WAS at the departure's roll start).

**Motion** is each aircraft's displacement in the 2 s before the row (`traffic_windows.motion.motion`: the prior's own motion
inputs). An aircraft's row 0 has no row before it: its motion is unknown, the pair's ``motion_unknown`` is 1 and every
feature that reads a motion is 0; a commanded aircraft whose motion is unknown or zero has no frame (``front``, ``left``
and the direction 0).

**Runways.** An aircraft's runway R is used only where it is in force: a recorded aircraft's after its own first
predicted step, the commanded aircraft's from the row after its first predicted step (`recorded.AircraftAt`). A
departure's runway is its departure runway, at every row.

**The separation features** are the judge's answer on the pair at the step: the requirement of the first rule of the
window's judge contract that applies to it (`traffic_scene.separation.judged_pair`, the judge's own function; no rule is
written here). The rules judged only when an aircraft is over its threshold (J13–J15) are not read.

**The features** (`TOKEN_FEATURES`, in order; horizontal distances as asinh(d / `SCALE_M`), heights over
`HEIGHT_SCALE_M`, speeds over `SPEED_SCALE_MPS`, vertical rates over `VERTICAL_RATE_SCALE_MPS`; every scale a constant
in SI units, never a statistic of the training data, as in the prior):

- ``front``, ``left``, ``height`` — the other aircraft in the commanded aircraft's frame: along its direction of motion,
  to its left; its height less the commanded aircraft's;
- ``arrival``, ``departure``, ``other`` — the other aircraft's kind (`recorded.KINDS`), one-hot: a commanded aircraft is
  an arrival; ``other`` is the recorded-traffic artefact's other tracks (overflights and the tracks no roster assigned);
- ``since_liftoff`` — a departure's time since its estimated lift-off (the judge's own, `AircraftAt.since_liftoff_s`)
  over `LIFTOFF_SCALE_S`, at most 1: negative before its lift-off (time to it, in a scene of a contract that holds
  departures before their lift-off: `ifr-departures-v3`); 0 for any other aircraft (its kind tells them apart);
- ``same``, ``single``, ``dependent``, ``independent``, ``unrelated`` — the relation of the two runways
  (`Separation.relation`), one-hot: an arrival's runway in force, a departure's departure runway (the relation the
  departure rules read, `judge_rules.dep_arrival`) against the commanded aircraft's runway in force; all 0 where the
  commanded aircraft has none in force, the other aircraft is an arrival without one, or is an ``other`` track;
- ``lateral``, ``lateral_required`` — the horizontal distance the judge compares (`Judged.distance_m`: the pair's
  distance, or the rule's measure, e.g. the arrival's distance before its threshold at the departure's roll start) and
  its minimum (`Judged.required_m`); where no rule sets a minimum (the contract leaves the pair alone, or the measure is
  infinite: the arrival was not in the air at the roll start, so the rule cannot bind) the pair's distance and 0;
- ``vertical``, ``vertical_required`` — the height difference (its size) and the vertical minimum
  (`separation.VERTICAL_MIN_M`) where vertical separation counts in the rule, 0 where it does not;
- ``motion_unknown`` — 1 where either motion is unknown;
- ``ground_speed``, ``vertical_rate``, ``direction_sin``, ``direction_cos`` [thesis: relative track, sine and
  cosine] — the other aircraft's own motion: its ground speed and vertical rate, and its direction of motion less the
  commanded aircraft's (0 without a frame or a motion).

Design: prior.md §1 (the traffic features); post_training.md §3, §8 (D31, D98); multi_control.md (D189).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from geokit import NM_M

from traffic_scene.judge_rules import DEPARTURE_HOLDING_S, JudgeContract
from traffic_scene.runway_schedule import (
    DEPENDENT, FAA_RADAR_NM, INDEPENDENT, SAME, SINGLE, UNRELATED, Separation,
)
from traffic_scene.separation import VERTICAL_MIN_M, Judged, Traffic, judged_pair
from vocabulary.airport import AirportGeometry
from traffic_windows.recorded import KINDS, AircraftAt
from traffic_windows.judge import scene_aircraft
from traffic_windows.motion import motion

#: The name of this set of features: a changed feature gets a new name (no compatibility). v2 (2026-11-23): the kind,
#: a departure's runway relation, the judge's lateral and vertical separation and their minima, in place of v1's
#: approach clock, required distance, closing rate and closest approach. v3 (2026-11-24): + a departure's time since
#: its lift-off (negative before it).
EDGES_SCHEMA = "post-edges-v3"
RELATIONS = (SAME, SINGLE, DEPENDENT, INDEPENDENT, UNRELATED)
SEPARATION_FEATURES = ("lateral", "lateral_required", "vertical", "vertical_required")
EDGE_FEATURES = ("front", "left", "height", *KINDS, "since_liftoff", *RELATIONS, *SEPARATION_FEATURES, "motion_unknown")
MOTION_FEATURES = ("ground_speed", "vertical_rate", "direction_sin", "direction_cos")
#: Thesis: o_ij, the traffic features (design symbols.md).
TOKEN_FEATURES = EDGE_FEATURES + MOTION_FEATURES
#: The horizontal scale: the terminal radar minimum (7110.65BB 5-5-4 a/b, `runway_schedule.FAA_RADAR_NM`), around which
#: the judgements between aircraft are made.
SCALE_M = FAA_RADAR_NM * NM_M
HEIGHT_SCALE_M = 1_000.0
SPEED_SCALE_MPS = 100.0
VERTICAL_RATE_SCALE_MPS = 10.0
#: The time scale of ``since_liftoff``: how long before its roll start a departure holds in a scene of
#: `ifr-departures-v3` (`judge_rules.DEPARTURE_HOLDING_S`), so that a holding departure reads from about −1 to 0.
LIFTOFF_SCALE_S = DEPARTURE_HOLDING_S


def _scaled(distance_m) -> np.ndarray:
    return np.arcsinh(np.asarray(distance_m, dtype=np.float64) / SCALE_M)


class Pairs:
    """The relation of two runways (`Separation.relation`), each pair of idents computed once, and the separation rules
    of the airport (``separation``)."""

    def __init__(self, separation: Separation) -> None:
        self.separation = separation
        self._relations: dict[tuple[str, str], str] = {}

    def relation(self, a: str, b: str) -> str:
        if (a, b) not in self._relations:
            self._relations[(a, b)] = self.separation.relation(a, b)
        return self._relations[(a, b)]


def tokens(own: AircraftAt, others: AircraftAt, geometry: AirportGeometry, separation: Separation, scene: Traffic,
           contract: JudgeContract, step_s: float) -> np.ndarray:
    """``[len(others), len(TOKEN_FEATURES)]`` float32: the token of each other aircraft at one step (module docstring).
    ``own`` is the commanded aircraft (one); ``scene`` the judge's scene of the two together, ``own`` first
    (`traffic_windows.judge.traffic` of `traffic_windows.judge.joined`), judged under ``contract``."""
    if len(own) != 1:
        raise ValueError(f"the tokens are read from one commanded aircraft, not {len(own)}")
    (out,) = each_tokens(scene_aircraft(own, others), 1, geometry, Pairs(separation), scene, contract, step_s)
    return out


def each_tokens(aircraft: AircraftAt, owns: int, geometry: AirportGeometry, pairs: Pairs, scene: Traffic,
                contract: JudgeContract, step_s: float) -> list[np.ndarray]:
    """The tokens of the other aircraft of ``aircraft`` (its first ``owns`` aircraft, then the others: `scene_aircraft`)
    as each of its first ``owns`` aircraft reads them alone, at one step: for each own aircraft, `tokens` of it and the
    others, bit for bit (a pair rule reads only its pair, `judged_pair`). The own aircraft do not read each other.
    ``scene``: the judge's scene of ``aircraft``. The motions are calculated one time for all the aircraft."""
    views = np.tile(np.arange(owns, len(aircraft), dtype=np.int64), (owns, 1))
    return window_tokens(aircraft, owns, geometry, pairs, motion(aircraft.at, aircraft.before, aircraft.known, step_s),
                         scene, contract, views=views)


def window_tokens(aircraft: AircraftAt, commanded: int, geometry: AirportGeometry, pairs: Pairs, moving: Any,
                  scene: Traffic, contract: JudgeContract, views: np.ndarray | None = None,
                  judged: Mapping[tuple[int, int], Judged] | None = None) -> list[np.ndarray]:
    """The tokens of every pair of a window at one step: of each of the first ``commanded`` aircraft of ``aircraft``
    (a window's set: its commanded aircraft, then its recorded ones), the token of every other aircraft in its view's
    order (the recorded ones, then the other commanded ones), ``[len(aircraft) - 1, len(TOKEN_FEATURES)]`` float32 each;
    from the set's motions (``moving``, `traffic_windows.motion.motion`'s), computed once for the window, the pairs'
    runway relations from ``pairs`` and the judge's answer on each pair in the set's scene ``scene`` (the judge's
    `Traffic` of ``aircraft``, in its order) under ``contract``. Each feature is computed over every pair at once,
    elementwise, but the two products of a pair's offset with the commanded aircraft's frame, one matrix product for
    each commanded aircraft (a stacked product could round another way), and the runway and separation features, pair
    by pair: each token's numbers are those of the aircraft alone. ``views``: ``[commanded, m]``, the other aircraft
    that each commanded aircraft reads, in order (`each_tokens`). None: the view above. ``judged``: every pair of
    ``scene`` judged under ``contract`` (`separation.judged_pairs`, by ``(i, j)``; a pair the contract leaves alone is
    not in it), when the caller holds them; None: each pair is judged here (`judged_pair`), with the same answer."""
    count = len(aircraft)
    if len(scene.e_m) != count:
        raise ValueError(f"a scene of {len(scene.e_m)} aircraft for a set of {count}")
    index = {name: k for k, name in enumerate(TOKEN_FEATURES)}
    # each commanded aircraft's other aircraft, in its view's order
    others = (np.array([[*range(commanded, count), *(c for c in range(commanded) if c != i)]
                        for i in range(commanded)], dtype=np.int64).reshape(commanded, count - 1)
              if views is None else views)
    out = np.zeros((commanded, others.shape[1], len(TOKEN_FEATURES)), dtype=np.float64)
    if not others.shape[1]:
        return list(out.astype(np.float32))
    velocity = np.stack((moving.east_mps, moving.north_mps), axis=1)
    ground = moving.ground_speed_mps
    framed = moving.known[:commanded] & (ground[:commanded] > 0.0)
    forward = np.zeros((commanded, 2))
    forward[framed] = velocity[:commanded][framed] / ground[:commanded][framed, None]
    left = np.stack((-forward[:, 1], forward[:, 0]), axis=1)
    offset = aircraft.at[others, :2] - aircraft.at[:commanded, None, :2]
    dh = aircraft.at[others, 2] - aircraft.at[:commanded, None, 2]
    out[..., index["front"]] = _scaled(np.stack([offset[i] @ forward[i] for i in range(commanded)]))
    out[..., index["left"]] = _scaled(np.stack([offset[i] @ left[i] for i in range(commanded)]))
    out[..., index["height"]] = dh / HEIGHT_SCALE_M
    since = aircraft.since_liftoff_s[others]
    out[..., index["since_liftoff"]] = np.where(np.isfinite(since), np.minimum(since / LIFTOFF_SCALE_S, 1.0), 0.0)
    known = moving.known[:commanded, None] & moving.known[others]
    out[..., index["motion_unknown"]] = ~known
    out[..., index["ground_speed"]] = ground[others] / SPEED_SCALE_MPS
    out[..., index["vertical_rate"]] = moving.vertical_rate_mps[others] / VERTICAL_RATE_SCALE_MPS
    angle = np.radians(moving.track_deg[others] - moving.track_deg[:commanded, None])
    directed = moving.known[others] & framed[:, None]
    out[..., index["direction_sin"]] = np.where(directed, np.sin(angle), 0.0)
    out[..., index["direction_cos"]] = np.where(directed, np.cos(angle), 0.0)
    for i in range(commanded):
        _pairs(out[i], index, aircraft, i, others[i], geometry, pairs, scene, contract, judged)
    return list(out.astype(np.float32))


def _pairs(out: np.ndarray, index: dict[str, int], aircraft: AircraftAt, i: int, others: np.ndarray,
           geometry: AirportGeometry, pairs: Pairs, scene: Traffic, contract: JudgeContract,
           judged_set: Mapping[tuple[int, int], Judged] | None) -> None:
    """The features of aircraft ``i`` and each of its ``others`` (places in ``aircraft``) that read the kinds, the
    runways and the judge (module docstring), into ``out``."""
    r_i = int(aircraft.runway_index[i])
    ident_i = geometry.candidates[r_i].ident if r_i >= 0 else None
    for k, j in enumerate(others.tolist()):
        out[k, index[aircraft.kind[j]]] = 1.0
        if ident_i is not None:
            r_j = int(aircraft.runway_index[j])
            ident_j = (aircraft.departure_runway[j] if aircraft.departure_runway[j] is not None
                       else geometry.candidates[r_j].ident if r_j >= 0 else None)
            if ident_j is not None:
                out[k, index[pairs.relation(ident_i, ident_j)]] = 1.0
        key = (min(i, j), max(i, j))
        judged = (judged_pair(scene, pairs.separation, contract, *key) if judged_set is None
                  else judged_set[key] if key in judged_set else None)
        vertical = abs(float(scene.height_m[j] - scene.height_m[i]))
        out[k, index["vertical"]] = vertical / HEIGHT_SCALE_M
        if judged is None or not np.isfinite(judged.distance_m):
            out[k, index["lateral"]] = _scaled(np.hypot(scene.e_m[j] - scene.e_m[i], scene.n_m[j] - scene.n_m[i]))
            continue
        out[k, index["lateral"]] = _scaled(judged.distance_m)
        out[k, index["lateral_required"]] = _scaled(judged.required_m)
        out[k, index["vertical_required"]] = VERTICAL_MIN_M / HEIGHT_SCALE_M if judged.heights else 0.0
