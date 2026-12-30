"""dynamics_comparison.py — reusable core for the 4-way point-mass dynamics study.

Flies ONE trajectory (one start state + one *constant* control) forward for a
given horizon and integrates it four different ways, so the differences are
MODEL/frame differences, not discretisation noise (all share the same RK4 step):

  A  fixed local-tangent ENU, anchored at ``anchor_geo``   (make_dynamics_model)
       - one ENU tangent plane for the whole flight; the flat point-mass RHS is
         integrated entirely in ENU and converted back only to record samples.
  B  per-step re-anchored ENU             (make_geo_step_from_enu_integrator)
       - rebuilds the tangent frame every step.  Most faithful discrete
         integrator, so it is the REFERENCE.
  C  geodetic RHS, APPROX transport       (make_geodetic_step_integrator("approx"))
       - one continuous RHS in (lat, lon, h); curvature + frame-rotation folded
         in, but the psi cross term DROPPED.  Matches B to ~mm: validates the RHS.
  D  geodetic RHS, NO transport           (make_geodetic_step_integrator("none"))
       - drops the transport terms; isolates how much they matter.

With the actuators' lag (``compare_lag_dynamics``) a fifth system:
  F  geodetic RHS, FULL (exact) transport — the optimizer's plant itself
       - adds the exact psi cross term that C ("approx") drops, so a run
         compares the APPROX (C) vs FULL (F) transport against truth B.

``compare_dynamics`` is the documented 30 km study's engine (``studies/dynamics_comparison_30km.py``): the four ways
on the bare point mass, its control flown at once.

``compare_lag_dynamics`` is the Fly view's (``aeroviz_backend`` /dynamics-comparison/run, 2026-11-04): the same five
ways (A, B, C, D, F), each point mass behind the SAME three first-order actuators of the plant the optimizer and the
two-tier executor fly (``aerodynamic_model.casadi_lag_dynamics``), on an ``openap`` airframe. System F is that plant
itself (``lag_step``), so the comparison measures how far the plant the page's optimizer flies is from the discrete
truth B, and what the other formulations would change.
"""

from __future__ import annotations

import math
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import casadi as ca
import numpy as np

from geokit import equirectangular_distance_m

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import import_roots  # noqa: E402

import_roots.install()

from aerodynamic_model.casadi_lag_dynamics import (  # noqa: E402
    BANK,
    COMMAND_DIM,
    LAG_STATE_DIM,
    LOAD,
    MASS,
    PARAMETER_DIM,
    THRUST,
    Actuators,
    lag_rhs_of,
    lag_step,
    parameters,
)
from aerodynamic_model.casadi_simulator import (  # noqa: E402
    make_dynamics_model,
    make_geodetic_dynamics_model,
    rk4_step_expr,
    geodetic_state_to_enu_expr,
    enu_state_to_geodetic_expr,
    make_geo_step_from_enu_integrator,
    make_geodetic_step_integrator,
)

SYSTEM_KEYS = ("A", "B", "C", "D")
#: The systems whose error is measured against the reference B.
COMPARED_KEYS = ("A", "C", "D")
REFERENCE_KEY = "B"
#: System F of the lag comparison: the geodetic RHS with the EXACT (FULL) transport (the optimizer's plant) -- adds
#: the psi cross term that system C ("approx") drops.
FULL_TRANSPORT_KEY = "F"


def horizontal_error_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Small-angle ground distance between two geodetic points (metres)."""
    return equirectangular_distance_m(lat1, lon1, lat2, lon2)


def heading_error_deg(psi1_rad: float, psi2_rad: float) -> float:
    """Shortest-arc heading difference (degrees), inputs in radians."""
    d = math.degrees(psi1_rad - psi2_rad) % 360.0
    return min(d, 360.0 - d)


# The CasADi integrators are graph-builds (not cheap to recompile every call),
# and they are stateless (all aircraft/aero data is passed at call time), so
# build each once and reuse across calls.  The backend serves on a threading
# HTTP server, so guard the lazy init with a lock (double-checked) — otherwise
# two concurrent first requests both rebuild the graphs.
_INTEGRATORS: dict | None = None
_INTEGRATORS_LOCK = threading.Lock()


def _integrators() -> dict:
    global _INTEGRATORS
    if _INTEGRATORS is None:
        with _INTEGRATORS_LOCK:
            if _INTEGRATORS is None:
                _INTEGRATORS = {
                    "flat_rhs": make_dynamics_model()["rhs_func"],
                    "reanchored": make_geo_step_from_enu_integrator()["step_func"],
                    "geodetic_transport": make_geodetic_step_integrator(transport="approx")["step_func"],
                    "geodetic_no_transport": make_geodetic_step_integrator(transport="none")["step_func"],
                }
    return _INTEGRATORS


@dataclass
class DynamicsComparison:
    """Full (un-decimated) per-step rollout of the four systems.

    ``paths[key]`` is a list of geodetic states ``[lat, lon, alt, V, psi, gamma, m]``
    (lat/lon in degrees, psi/gamma in radians); index ``i`` is shared across keys
    and aligned with ``times_s[i]`` and ``dist_m[i]`` (cumulative ground distance
    along the reference B).
    """

    times_s: list[float]
    dist_m: list[float]
    paths: dict[str, list[list[float]]]

    @property
    def n_samples(self) -> int:
        return len(self.times_s)


def compare_dynamics(
    *,
    start: dict,
    control: tuple[float, float, float],
    aero_params,
    duration_s: float,
    dt_s: float,
    anchor_geo: tuple[float, float, float],
    max_range_m: float | None = None,
    stop_below_ground: bool = True,
) -> DynamicsComparison:
    """Integrate the four systems from ``start`` under a constant ``control``.

    Parameters
    ----------
    start
        ``{lat, lon, alt, V, psi, gamma, mass}`` — lat/lon in degrees,
        psi/gamma in radians.
    control
        ``(thrust_N, bank_rad, load_factor)`` — held constant for the whole run.
    aero_params
        ``[S, Cl_max, Cd0, k, stall_threshold, k_stall]`` (see ``aero_params_for_aircraft``).
    duration_s, dt_s
        Horizon and the shared RK4 step.
    anchor_geo
        ``(lat, lon, alt)`` tangent anchor for system A (the 30 km study passes the target).
    max_range_m
        Optional early stop once the reference has flown this ground distance.
    stop_below_ground
        Stop if the reference descends below 0 m (a free-flight safety net).
    """
    integ = _integrators()
    flat_rhs = integ["flat_rhs"]
    reanchored = integ["reanchored"]
    geo_step_funcs = {
        "B": reanchored,
        "C": integ["geodetic_transport"],
        "D": integ["geodetic_no_transport"],
    }

    u = ca.DM([control[0], control[1], control[2]])
    aero = ca.DM(list(aero_params))
    dt = float(dt_s)
    n_steps = max(1, int(round(duration_s / dt)))

    x0 = [
        float(start["lat"]),
        float(start["lon"]),
        float(start["alt"]),
        float(start["V"]),
        float(start["psi"]),
        float(start["gamma"]),
        float(start["mass"]),
    ]

    ref_geo = ca.DM([anchor_geo[0], anchor_geo[1], anchor_geo[2]])

    def geo_to_enu(xg):  # 7-vec geodetic (deg) -> 7-vec ENU in the fixed frame
        return ca.vertcat(*geodetic_state_to_enu_expr(ca.DM(xg), ref_geo), xg[6])

    def enu_to_geo(xe):  # 7-vec ENU -> 7-vec geodetic (deg)
        arr = np.array(ca.vertcat(*enu_state_to_geodetic_expr(xe, ref_geo), xe[6])).ravel()
        return [float(v) for v in arr]

    def geo_step(which, x):  # one geodetic step for B / C / D
        f = geo_step_funcs[which]
        arr = np.array(f(x_geo=ca.DM(x), u=u, aero_params=aero, dt=dt)["x_geo_next"]).ravel()
        return [float(v) for v in arr]

    # ``geo_keys`` are the geodetic-stepper systems advanced via ``geo_step`` each step; A lives in its own fixed ENU
    # frame.
    keys = SYSTEM_KEYS
    geo_keys = "BCD"
    paths: dict[str, list[list[float]]] = {k: [list(x0)] for k in keys}
    state = {k: list(x0) for k in geo_keys}
    enu_A = geo_to_enu(x0)  # system A lives in the fixed ENU frame
    dist = [0.0]
    times = [0.0]

    for step in range(n_steps):
        # Compute the next state of every system FIRST, then decide whether to
        # record it.  This lets us reject a step that leaves the envelope —
        # non-finite (a divergent near-singular rollout) or below ground for ANY
        # system — without recording a sub-surface / NaN sample, so the last
        # recorded sample is always on the surface and JSON-clean.
        enu_A_next = rk4_step_expr(flat_rhs, enu_A, u, aero, dt)  # integrate in ENU
        next_states = {"A": enu_to_geo(enu_A_next)}  # convert only to record
        for k in geo_keys:
            next_states[k] = geo_step(k, state[k])

        if not all(math.isfinite(v) for s in next_states.values() for v in s):
            break  # divergent rollout produced NaN/inf — truncate (viz aid)
        if stop_below_ground and any(s[2] < 0.0 for s in next_states.values()):
            break  # next step dips below ground — stop on the last surface sample

        enu_A = enu_A_next
        paths["A"].append(next_states["A"])
        for k in geo_keys:
            state[k] = next_states[k]
            paths[k].append(next_states[k])
        b, bprev = paths["B"][-1], paths["B"][-2]
        dist.append(dist[-1] + horizontal_error_m(b[0], b[1], bprev[0], bprev[1]))
        times.append((step + 1) * dt)
        if max_range_m is not None and dist[-1] >= max_range_m:
            break

    return DynamicsComparison(times_s=times, dist_m=dist, paths=paths)


def even_sample_indices(n: int, max_samples: int) -> list[int]:
    """Indices into ``0..n-1`` decimated to AT MOST ``max_samples`` points,
    evenly spaced and always including the first (0) and last (n-1)."""
    if n <= 0:
        return []
    if max_samples <= 1 or n <= max_samples:
        return [0] if max_samples <= 1 else list(range(n))
    # Endpoint-inclusive even spacing.  Rounding can collide near the ends, so
    # dedupe via a set; the count is <= max_samples by construction.
    last = n - 1
    return sorted({round(i * last / (max_samples - 1)) for i in range(max_samples)})


#: The error fields of `error_series`, in the order a chart lists them.
ERROR_FIELDS = ("horiz", "alt", "head", "speed", "fpa")


def error_series(
    comparison: DynamicsComparison | LagComparison,
    indices: list[int],
    keys: tuple[str, ...] = COMPARED_KEYS,
) -> dict[str, dict[str, list[float]]]:
    """Per-sample error of ``keys`` vs the reference B at the given indices.

    Returns ``{key: {"horiz", "alt", "head", "speed", "fpa"}}`` for the requested
    keys (default ``COMPARED_KEYS`` = A/C/D; the interactive Compare mode also
    passes ``N``).  B is the zero reference and is never included.  ``head`` and
    ``horiz`` are magnitudes; ``alt``, ``speed`` and ``fpa`` (flight-path-angle,
    state index 5) are signed.
    """
    B = comparison.paths[REFERENCE_KEY]
    out = {k: {field: [] for field in ERROR_FIELDS} for k in keys}
    for i in indices:
        ref = B[i]
        for k in keys:
            p = comparison.paths[k][i]
            out[k]["horiz"].append(horizontal_error_m(p[0], p[1], ref[0], ref[1]))
            out[k]["alt"].append(p[2] - ref[2])
            out[k]["head"].append(heading_error_deg(p[4], ref[4]))
            out[k]["speed"].append(p[3] - ref[3])
            out[k]["fpa"].append(math.degrees(p[5] - ref[5]))
    return out


# ── The five ways on the lag plant (the Fly view's comparison) ─────────────────

#: The lag comparison's systems, in drawing order; B is the reference, F the optimizer's plant.
LAG_SYSTEM_KEYS = ("A", "B", "C", "D", FULL_TRANSPORT_KEY)
#: The systems whose error is measured against the reference B.
LAG_COMPARED_KEYS = ("A", "C", "D", FULL_TRANSPORT_KEY)


@dataclass
class LagComparison:
    """Full per-step rollout of the five lag systems. ``paths[key][i]`` is a geodetic state
    ``[lat, lon, alt, V, psi, gamma, m]`` (degrees for lat/lon, radians for ψ, γ); ``actuators[i]`` is
    ``(thrust fraction, bank rad, load factor)`` at step ``i`` — the same for every system: a first-order lag under a
    constant command does not depend on the point mass. ``dist_m`` is along the reference B."""

    times_s: list[float]
    dist_m: list[float]
    paths: dict[str, list[list[float]]]
    actuators: list[tuple[float, float, float]]

    @property
    def n_samples(self) -> int:
        return len(self.times_s)


_LAG_STEPS: dict | None = None
_LAG_STEPS_LOCK = threading.Lock()


def _lag_steps() -> dict:
    """The casadi steppers of the lag systems, built once (double-checked, as `_integrators`): ``A`` the flat ENU RK4
    step ``(x[10], u, p, dt)``, ``B`` the re-anchored geodetic step, ``C``/``D`` geodetic RK4 steps in radians, ``F``
    the plant's own `lag_step`."""
    global _LAG_STEPS
    if _LAG_STEPS is None:
        with _LAG_STEPS_LOCK:
            if _LAG_STEPS is None:
                x = ca.SX.sym("x", LAG_STATE_DIM)
                u = ca.SX.sym("u", COMMAND_DIM)
                p = ca.SX.sym("p", PARAMETER_DIM)
                dt = ca.SX.sym("dt")
                flat = lag_rhs_of(make_dynamics_model()["rhs_func"])
                steps = {"A": ca.Function("lag_flat_step", [x, u, p, dt], [rk4_step_expr(flat, x, u, p, dt)])}
                # B: the tangent plane at the current point, one RK4 step there, back to geodetic (lat, lon in radians)
                local = ca.vertcat(0.0, 0.0, x[2:])
                moved = rk4_step_expr(flat, local, u, p, dt)
                origin = ca.vertcat(x[0] * 180.0 / ca.pi, x[1] * 180.0 / ca.pi, 0.0)
                geo = enu_state_to_geodetic_expr(ca.vertcat(moved[:6], moved[MASS]), origin)
                steps["B"] = ca.Function("lag_reanchored_step", [x, u, p, dt], [ca.vertcat(
                    geo[0] * ca.pi / 180.0, geo[1] * ca.pi / 180.0, *geo[2:], moved[THRUST:])])
                for key, transport in (("C", "approx"), ("D", "none")):
                    rhs = lag_rhs_of(make_geodetic_dynamics_model(transport=transport)["rhs_func"])
                    steps[key] = ca.Function(f"lag_geodetic_{transport}_step", [x, u, p, dt],
                                             [rk4_step_expr(rhs, x, u, p, dt)])
                steps[FULL_TRANSPORT_KEY] = lag_step()
                _LAG_STEPS = steps
    return _LAG_STEPS


def compare_lag_dynamics(
    *,
    start: dict,
    command: Actuators,
    actuators: Actuators,
    airframe,
    duration_s: float,
    dt_s: float,
) -> LagComparison:
    """Fly the five lag systems from ``start`` under the constant ``command``, the actuators starting at ``actuators``.

    ``start`` is ``{lat, lon, alt, V, psi, gamma, mass}`` (degrees, radians); ``airframe`` an
    ``aircraft.openap_performance.Airframe``. System A flies in the tangent plane at the start's ground point. The run
    stops early, on its last sample above ground, when any system's next step goes below ground or leaves the real
    numbers (``LagComparison`` holds the steps flown)."""
    steps = _lag_steps()
    u = ca.DM([command.thrust_fraction, command.bank_rad, command.load_factor])
    p = ca.DM(parameters(airframe))
    dt = float(dt_s)
    n_steps = max(1, int(round(duration_s / dt)))
    a0 = [actuators.thrust_fraction, actuators.bank_rad, actuators.load_factor]
    lat, lon = float(start["lat"]), float(start["lon"])
    point = [float(start[k]) for k in ("alt", "V", "psi", "gamma")]
    mass = float(start["mass"])
    anchor = ca.DM([lat, lon, 0.0])
    east_north = [float(v) for v in geodetic_state_to_enu_expr(ca.DM([lat, lon, *point, mass]), anchor)[:2]]
    x = {key: ca.DM([math.radians(lat), math.radians(lon), *point, *a0, mass]) for key in LAG_SYSTEM_KEYS if key != "A"}
    x["A"] = ca.DM([*east_north, *point, *a0, mass])

    def geodetic(key: str, value: ca.DM) -> list[float]:
        v = np.asarray(value, dtype=float).reshape(-1)
        if key == "A":
            g = np.asarray(ca.vertcat(*enu_state_to_geodetic_expr(ca.DM([*v[:6], v[MASS]]), anchor)),
                           dtype=float).reshape(-1)
            return [*(float(c) for c in g[:6]), float(v[MASS])]
        return [math.degrees(v[0]), math.degrees(v[1]), *(float(c) for c in v[2:6]), float(v[MASS])]

    paths = {key: [geodetic(key, x[key])] for key in LAG_SYSTEM_KEYS}
    flown = [tuple(a0)]
    times, dist = [0.0], [0.0]
    for step in range(n_steps):
        following = {key: steps[key](x[key], u, p, dt) for key in LAG_SYSTEM_KEYS}
        states = {key: geodetic(key, value) for key, value in following.items()}
        if not all(math.isfinite(c) for s in states.values() for c in s) or any(s[2] < 0.0 for s in states.values()):
            break
        x = following
        for key in LAG_SYSTEM_KEYS:
            paths[key].append(states[key])
        a = np.asarray(following[FULL_TRANSPORT_KEY], dtype=float).reshape(-1)
        flown.append((float(a[THRUST]), float(a[BANK]), float(a[LOAD])))
        b, before = paths[REFERENCE_KEY][-1], paths[REFERENCE_KEY][-2]
        dist.append(dist[-1] + horizontal_error_m(b[0], b[1], before[0], before[1]))
        times.append((step + 1) * dt)
    return LagComparison(times_s=times, dist_m=dist, paths=paths, actuators=flown)
