"""Judged losses as smooth NLP rows on the commanded aircraft's nodes (design §5.3).

The judge decides the kind of each loss, and the kind decides the row family (no branch is chosen; the user,
2026-11-02, replacing MD13's branch retry):

  * ``either`` — "radar or vertical" and diagonal: horizontal OR vertical separation. Exact and smooth with one
    variable ``λ ∈ [0, 1]`` per row (``AuxVariables``):
    ``λ·(gap²/S'² − 1) + (1 − λ)·(Δh²/V'² − 1) ≥ 0``, ``S' = S·(1 + κ)``, ``V' = V·(1 + κ)``.
    It holds exactly when ``gap ≥ S'`` or ``|Δh| ≥ V'``: with both short, the left side is a weighted mean of two
    negative numbers. No approximation; the NLP chooses at each node which separation it keeps;
  * ``horizontal`` — in trail on one final: ``(n − n_j(t))² + (e − e_j(t))² ≥ S'²`` (only horizontal counts);
  * ``landing_after`` — the wake at the threshold (TBL 5-5-2), the commanded aircraft behind a recorded
    leader: its landing time ``≥`` the leader's on the approach clock plus the wake distance at its own
    target speed. Linear in the phase durations.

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
from .check import Conflict, Window

#: The vertical minimum (7110.65BB 4-5-1 a: 1,000 ft), metres — the rules' own value.
VERTICAL_M = rules.FAA_VERTICAL_FT * FT_M

HORIZONTAL, EITHER, LANDING_AFTER = "horizontal", "either", "landing_after"
#: Seconds over which an aircraft that is not in the air (before its entry, after its landing) stops counting.
ABSENT_RAMP_S = 10.0
#: The loss kinds that allow either separation (the rules: horizontal OR vertical).
_EITHER = (rules.RADAR_OR_VERTICAL, rules.DIAGONAL)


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


def row_spec(conflict: Conflict, window: Window, *, margin: float) -> RowSpec:
    """The row for a loss the commanded aircraft answers for; its kind gives the family."""
    if conflict.kind == rules.AT_THRESHOLD:
        leader = window.recorded[conflict.other]
        a_own = window.rules.threshold_clock_m(window.runway)
        a_leader = window.rules.threshold_clock_m(leader.runway)
        landed_s = leader.end_utc_s - window.t0_utc_s
        return RowSpec(LANDING_AFTER, conflict.t_s, conflict.other,
                       landed_s + (a_own - a_leader + conflict.required_m * (1.0 + margin)) / window.rules.speed_mps)
    if conflict.kind == rules.IN_TRAIL:
        return RowSpec(HORIZONTAL, conflict.t_s, conflict.other, conflict.required_m * (1.0 + margin))
    if conflict.kind in _EITHER:
        return RowSpec(EITHER, conflict.t_s, conflict.other, conflict.required_m * (1.0 + margin),
                       VERTICAL_M * (1.0 + margin),
                       either_guess(conflict.distance_m, conflict.required_m, conflict.vertical_m))
    raise ValueError(f"no row for a {conflict.kind!r} loss")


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
    ``row_window_s`` of its loss time. One node gets ONE row per family and aircraft: the largest bounds (an either
    row keeps the λ guess of its first spec)."""
    node_times_s = np.asarray(node_times_s)
    landing = [s.bound for s in specs if s.family == LANDING_AFTER]
    bounds: dict[tuple[str, int, int], tuple[float, float, float]] = {}
    span: dict[int, tuple[float, float]] = {}
    for spec in specs:
        if spec.family == LANDING_AFTER:
            continue
        for k in np.flatnonzero(np.abs(node_times_s - spec.t_s) <= row_window_s):
            key = (spec.family, spec.other, int(k))
            horizontal, vertical, guess = bounds.get(key, (spec.bound, spec.vertical, spec.guess))
            bounds[key] = (max(horizontal, spec.bound), max(vertical, spec.vertical), guess)
        lo, hi = span.get(spec.other, (spec.t_s, spec.t_s))
        span[spec.other] = (min(lo, spec.t_s), max(hi, spec.t_s))
    slices = {other: _slice(window, other, lo - 2.0 * row_window_s, hi + 2.0 * row_window_s)
              for other, (lo, hi) in span.items()}

    def rows(nodes, times, aux):
        out = [(times[-1], max(landing), ca.inf)] if landing else []
        for (family, other, k), (horizontal, vertical, guess) in bounds.items():
            t, n, e, h, absent = slices[other]
            node, tk = nodes[k], times[k]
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
