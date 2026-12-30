"""The optimizer's flown replay as the executor's states on the data's rows, and the outcomes of a flight the optimizer
does not fly or a replay that ends early: shared by the single-aircraft readout (`experiments/optimizer_evaluate`) and
the windows' evaluation (`apps/evaluation/windows`).

Moved out of the runner 2026-11-16 (the script audit): no module imports a runner (L33).
"""

from __future__ import annotations

import math

import numpy as np

from executor.frame import ALT, GAMMA, LAT, LON, MASS, PSI, SPEED
from geokit import wgs84_curvature_radii

#: The outcomes of a flight the optimizer does not fly, and of a replay that ends before the threshold and the limit.
NO_DYNAMICS, NO_SOLUTION, REPLAY_ENDED = "no_dynamics", "no_solution", "replay_ended"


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
