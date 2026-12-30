"""Judged losses as smooth NLP rows on the commanded aircraft's nodes (design §5.3).

The judge decides the requirement of each loss, and its MEASURE (and whether the heights count) decides the row family
(design docs/simulation/traffic_scene/judge_rules.md §7: no branch on the kind, and no branch chosen; the user,
2026-11-02, replacing MD13's branch retry):

  * ``either`` — M1, the pair's distance, with the heights counting (the radar rule, diagonal, 5-8-3 a): horizontal
    OR vertical separation. Exact and smooth with one variable ``λ ∈ [0, 1]`` per row (``AuxVariables``):
    ``λ·(gap²/S'² − 1) + (1 − λ)·(Δh²/V'² − 1) ≥ 0``, ``S' = S·(1 + κ)``, ``V' = V·(1 + κ)``.
    It holds exactly when ``gap ≥ S'`` or ``|Δh| ≥ V'``: with both short, the left side is a weighted mean of two
    negative numbers. No approximation; the NLP chooses at each node which separation it keeps;
  * ``horizontal`` — M1 without the heights (in trail on one final): ``(n − n_j(t))² + (e − e_j(t))² ≥ S'²``;
  * ``landing_after`` — the commanded aircraft's landing time ``≥`` a bound (s from the window start). M4, the wake at
    the threshold (TBL 5-5-2) behind a recorded leader: the leader's landing on the approach clock plus the wake
    distance at the commanded aircraft's target speed. M5 and M6, the threshold rules on the commanded aircraft against
    a recorded departure (J14, J15): the departure's place is data, so only the landing time can keep them — the
    earliest from which the departure's record keeps the rule (`check.landing_clear_s`, read at the departure's
    samples: the approximation of this row; design §7, Claude's reading, 2026-11-23). Linear in the phase durations;
  * ``release`` — M2, 5-8-4's release read from the flown position (J5, J7; `ifr-departures-v2`): the commanded
    aircraft's distance before its threshold at the departure's roll start ``≥ S'``, ``before(n, e) ≥ S'``, at the ONE
    node nearest the roll start (the node grid's approximation); with the threshold at the frame's origin
    (`TargetFrame`: the commanded aircraft's target). A roll start before the solve's start is decided by the record:
    no row (`row_spec` gives None; the loop counts the loss as one the solve cannot change);
  * ``release_estimated`` — M2e, J16's estimate (`ifr-departures-v1`): ``before(n, e) + V·(t − t_roll) ≥ S'`` on the
    nodes near the loss;
  * ``crossing`` — M3, 3-10-4 a: a recorded departure whose flight path crosses the commanded aircraft's before its
    threshold (the judge's `traffic_scene.separation.path_crossing`): until the departure has passed the crossing the
    commanded aircraft stays before it, ``before(n, e) ≥ S'`` with ``S`` the crossing's distance before the threshold.
    Linear; on the nodes near the loss, as every family (the departure passes the crossing at a recorded time).

Rows go on the nodes within the row window of a loss time. ``n_j(t)``, ``e_j(t)``, ``h_j(t)`` are the recorded track
at the node's SYMBOLIC time, piecewise linear (``casadi.pw_lin``) over a slice reaching two row windows beyond the
losses. Before the record's first sample (its entry into the arrival slice) and after its last (its landing) the
aircraft is not in the air: there it holds its end position, and a presence weight ``a(t)`` ramps from 0 to 1 over
:data:`ABSENT_RAMP_S` and relaxes the row fully (``gap² + S'²·a ≥ S'²``; the either row ``+ a ≥ 0``, each of its
terms being at least −1), so a re-solve can wait for a landing without the aircraft sweeping across anything. The
slice and this ramp are the approximations of this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np
from geokit import FT_M

from . import rules
from .check import Conflict, Window, landing_clear_s

#: The vertical minimum (7110.65BB 4-5-1 a: 1,000 ft), metres — the rules' own value.
VERTICAL_M = rules.FAA_VERTICAL_FT * FT_M

HORIZONTAL, EITHER, LANDING_AFTER, RELEASE, RELEASE_ESTIMATED, CROSSING = (
    "horizontal", "either", "landing_after", "release", "release_estimated", "crossing")
#: Seconds over which an aircraft that is not in the air (before its entry, after its landing) stops counting.
ABSENT_RAMP_S = 10.0


@dataclass(frozen=True)
class RowSpec:
    """One loss as a row family. ``bound``: metres (horizontal, and the horizontal minimum of either) or seconds
    (landing_after). ``vertical``: the vertical minimum of an either row, metres (0 for the others). ``guess``: the
    initial λ of an either row (``either_guess``)."""

    family: str
    t_s: float
    other: int
    bound: float
    vertical: float = 0.0
    guess: float = 0.0


#: The initial λ of an either row on its judged side (1 − this on the vertical side). Not 0.5 · a mix: started in
#: the middle, IPOPT needed 4688 iterations and stopped at a worse optimum (objective 1.14 against 0.449) on a KSJC
#: cluster that this start solves in 244 (the user's decision, 2026-11-02, design MD17).
EITHER_NEAR = 0.99


def either_guess(distance_m: float, required_m: float, vertical_m: float) -> float:
    """The initial λ of an either row: near the side the judged loss is closer to keeping — horizontal
    (:data:`EITHER_NEAR`) when ``(d/S)² ≥ (Δh/V)²``, else vertical (``1 − EITHER_NEAR``). λ stays free in the solve."""
    horizontal = (distance_m / required_m) ** 2 >= (vertical_m / VERTICAL_M) ** 2
    return EITHER_NEAR if horizontal else 1.0 - EITHER_NEAR


def roll_start_s(window: Window, other: int) -> float:
    """Recorded departure ``other``'s roll start, s from the window start (`rules.DEPARTURE_ROLL_S` before its
    lift-off)."""
    return window.recorded[other].liftoff_utc_s - rules.DEPARTURE_ROLL_S - window.t0_utc_s


def row_spec(conflict: Conflict, window: Window, *, margin: float) -> RowSpec | None:
    """The row for a loss the commanded aircraft answers for: its measure (and whether the heights count) gives the
    family (module docstring); None for a release (M2) whose roll start is before the solve's start (the window's):
    the record decided it, no row can change it."""
    bound = conflict.required_m * (1.0 + margin)
    measure = conflict.measure
    if measure == rules.PAIR_DISTANCE and conflict.heights:
        return RowSpec(EITHER, conflict.t_s, conflict.other, bound, VERTICAL_M * (1.0 + margin),
                       either_guess(conflict.distance_m, conflict.required_m, conflict.vertical_m))
    if measure == rules.PAIR_DISTANCE:
        return RowSpec(HORIZONTAL, conflict.t_s, conflict.other, bound)
    if measure == rules.CLOCK_GAP:
        leader = window.recorded[conflict.other]
        a_own = window.rules.threshold_clock_m(window.runway)
        a_leader = window.rules.threshold_clock_m(leader.runway)
        landed_s = leader.end_utc_s - window.t0_utc_s
        return RowSpec(LANDING_AFTER, conflict.t_s, conflict.other,
                       landed_s + (a_own - a_leader + bound) / window.rules.speed_mps)
    if measure in (rules.FROM_THRESHOLD, rules.PAST_THRESHOLD):
        return RowSpec(LANDING_AFTER, conflict.t_s, conflict.other, landing_clear_s(window, conflict, margin=margin))
    if measure == rules.RELEASE:
        roll = roll_start_s(window, conflict.other)
        return None if roll < 0.0 else RowSpec(RELEASE, roll, conflict.other, bound)
    if measure == rules.RELEASE_ESTIMATED:
        return RowSpec(RELEASE_ESTIMATED, conflict.t_s, conflict.other, bound)
    if measure == rules.BEFORE_THRESHOLD:
        return RowSpec(CROSSING, conflict.t_s, conflict.other, bound)
    raise ValueError(f"no row for a loss on the measure {measure!r}")


def either_row(gap2, dh, horizontal_m: float, vertical_m: float, lam):
    """``λ·(gap²/S² − 1) + (1 − λ)·(Δh²/V² − 1)``: at least 0 exactly when ``gap ≥ S`` or ``|Δh| ≥ V`` (some λ in
    [0, 1] makes it so). Shared by the rows against data and the pair rows of M3 (``traffic.joint``)."""
    return lam * (gap2 / horizontal_m ** 2 - 1.0) + (1.0 - lam) * (dh ** 2 / vertical_m ** 2 - 1.0)


def _slice(window: Window, other: int, start_s: float, end_s: float):
    """The recorded track over ``[start, end]`` (seconds from the window start) in the window frame, one
    sample beyond each end, held over the absent ramp where the slice reaches the record's entry or
    landing: ``(t, n, e, h, absent)``, ``absent`` 1 on a ramp knot, else 0."""
    flight = window.recorded[other]
    t = flight.t_utc_s - window.t0_utc_s
    keep = np.flatnonzero((t >= start_s) & (t <= end_s))
    keep = np.arange(max(keep[0] - 1, 0), min(keep[-1] + 2, len(t)))
    n, e = window.frame.to_ne(flight.lat_deg[keep], flight.lon_deg[keep]).T
    t, h, absent = t[keep], flight.alt_m[keep], np.zeros(len(keep))
    if keep[0] == 0:
        t, n, e, h, absent = (np.r_[t[0] - ABSENT_RAMP_S, t], np.r_[n[0], n], np.r_[e[0], e], np.r_[h[0], h],
                              np.r_[1.0, absent])
    if keep[-1] == len(flight.t_utc_s) - 1:
        t, n, e, h, absent = (np.r_[t, t[-1] + ABSENT_RAMP_S], np.r_[n, n[-1]], np.r_[e, e[-1]], np.r_[h, h[-1]],
                              np.r_[absent, 1.0])
    return tuple(ca.DM(v) for v in (t, n, e, h, absent))


def _absent(tk, t, absent):
    """The presence weight at ``tk``: 0 in the air, 1 a ramp past an end, held beyond (no extrapolation)."""
    return ca.fmin(ca.fmax(ca.pw_lin(tk, t, absent), 0.0), 1.0)


def extra_rows(specs: list[RowSpec], window: Window, node_times_s, *, row_window_s: float):
    """The ``extra_rows`` callback of ``CollocationOptimizer`` for ``specs``. ``node_times_s`` are the
    node times of the solve the specs were judged on: a spec gets rows on the nodes within
    ``row_window_s`` of its loss time, a release (its ``t_s`` the roll start) on the one node nearest it. One node gets
    ONE row per family and aircraft: the largest bounds (an either row keeps the λ guess of its first spec)."""
    node_times_s = np.asarray(node_times_s)
    landing = [s.bound for s in specs if s.family == LANDING_AFTER]
    bounds: dict[tuple[str, int, int], tuple[float, float, float]] = {}
    span: dict[int, tuple[float, float]] = {}
    for spec in specs:
        if spec.family == LANDING_AFTER:
            continue
        nodes = ([int(np.argmin(np.abs(node_times_s - spec.t_s)))] if spec.family == RELEASE
                 else np.flatnonzero(np.abs(node_times_s - spec.t_s) <= row_window_s))
        for k in nodes:
            key = (spec.family, spec.other, int(k))
            horizontal, vertical, guess = bounds.get(key, (spec.bound, spec.vertical, spec.guess))
            bounds[key] = (max(horizontal, spec.bound), max(vertical, spec.vertical), guess)
        if spec.family in (RELEASE, RELEASE_ESTIMATED, CROSSING):
            continue                    # reads the commanded aircraft alone: no slice of the recorded track
        lo, hi = span.get(spec.other, (spec.t_s, spec.t_s))
        span[spec.other] = (min(lo, spec.t_s), max(hi, spec.t_s))
    slices = {other: _slice(window, other, lo - 2.0 * row_window_s, hi + 2.0 * row_window_s)
              for other, (lo, hi) in span.items()}

    course = np.radians(window.geometry.candidates[window.geometry.candidate_index(window.runway)].course_deg)

    def rows(nodes, times, aux):
        out = [(times[-1], max(landing), ca.inf)] if landing else []
        for (family, other, k), (horizontal, vertical, guess) in bounds.items():
            node, tk = nodes[k], times[k]
            before = -(node[0] * np.cos(course) + node[1] * np.sin(course))
            if family == RELEASE_ESTIMATED:
                out.append((before + node[3] * (tk - roll_start_s(window, other)), horizontal, ca.inf))
                continue
            if family in (RELEASE, CROSSING):
                out.append((before, horizontal, ca.inf))
                continue
            t, n, e, h, absent = slices[other]
            away = _absent(tk, t, absent)
            gap2 = (node[0] - ca.pw_lin(tk, t, n)) ** 2 + (node[1] - ca.pw_lin(tk, t, e)) ** 2
            if family == HORIZONTAL:
                out.append((gap2 + horizontal ** 2 * away, horizontal ** 2, ca.inf))
            else:
                lam = aux.new(0.0, 1.0, guess)
                out.append((either_row(gap2, node[2] - ca.pw_lin(tk, t, h), horizontal, vertical, lam) + away,
                            0.0, ca.inf))
        return out

    return rows
