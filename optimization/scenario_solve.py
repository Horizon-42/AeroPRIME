"""Solve one flight scenario: the optimizer's kernel, unconstrained or procedure-constrained.

For one :class:`FlightScenario` (from the ``flight_scenarios`` package) this solves the trajectory from the scenario's
initial state to its target with :class:`collocation.CollocationOptimizer` and makes it a record (:func:`record_of`: the
plan, the replay of its commands through the plant, ``scenario_replay``, and its evaluation record):

  * :func:`optimize_scenario` — one free phase to the target (the ``runway`` / ``fitted_adsb`` modes);
  * :func:`optimize_scenario_shortest_iaf` / :func:`optimize_scenario_min_time_iaf` — the constrained mode: from the
    observed start through one IAF of the runway's RNAV(GPS) procedure (``procedure``); :func:`solve_iaf` and its parts
    are what the multi-aircraft package (``traffic/``) builds on.

The batch over many scenarios is ``traffic_optimization.py`` (the per-airport batch ``scenario_optimization`` is
archived).
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import import_roots  # noqa: E402

import_roots.install()
_OPT_DIR = Path(__file__).resolve().parent
if str(_OPT_DIR) not in sys.path:
    sys.path.insert(0, str(_OPT_DIR))

from flight_scenarios import FlightScenario  # noqa: E402
from flight_scenarios.procedure_final import (  # noqa: E402
    DEFAULT_PROCEDURE_ROOT as _PROCEDURE_ROOT,
    rnav_gps_procedure_path,
)
from aircraft.aero_params import stall_speed_ms  # noqa: E402
from aircraft.openap_performance import openap_airframe  # noqa: E402
from aerodynamic_model.common import GeodeticState  # noqa: E402
from collocation import CollocationOptimizer, CollocationSolution  # noqa: E402
from collocation.components import DEFAULT_MAX_ITERATIONS as _DEFAULT_MAX_ITERATIONS  # noqa: E402
# Single source for the control-mesh defaults (mirrored by the CLI + the pipeline) and for
# the target-anchored frame tolerance the constrained path validates its procedure against.
from collocation.optimizer import (  # noqa: E402
    FRAME_ANCHOR_TOLERANCE_M,
    DEFAULT_N_SEGMENTS,
    DEFAULT_N_SEG_PER_PHASE,
    no_extra_rows,
)
from geokit import haversine_m  # noqa: E402
from procedure.iaf import iaf_paths, path_length_m  # noqa: E402
from procedure.segments import build_constraint_segments  # noqa: E402
from evaluation.record_writer import evaluation_record  # noqa: E402
from optimization_run_config import DEFAULT_MAX_DURATION_S, DEFAULT_ROLLOUT_DT_S, FITTING_SCHEMES  # noqa: E402
from scenario_replay import (  # noqa: E402
    ScenarioOptimization,
    StateSample,
    node_states_to_samples,
    require_usable_rollout,
    rollout_controls,
    rollout_guard_altitude_m,
)

# DEFAULT_N_SEGMENTS / the constrained DEFAULT_N_SEG_PER_PHASE are imported above from the
# optimizer (its own construction defaults).

# Fitting (transcription) selection for BOTH solve paths (unconstrained + constrained-IAF);
# each composes with the normalized full-transport dynamics. "hs" (Hermite-Simpson,
# 4th order) is the default — see the comment in optimize_scenario for why trapezoidal
# (2nd order) collapsed the batch success rate; it stays selectable for comparison runs.
# "rk4" is the 4th-order EXPLICIT shooting defect (same one-step map family as the replay
# integrator — playback-consistent by construction) at trapezoidal-like per-node cost.
DEFAULT_FITTING = "hs"

# IPOPT iteration cap for the batch: `components.DEFAULT_MAX_ITERATIONS` (3000), the optimizer's
# own default (the backend's HTTP request default is its own 1000). 3000 is the right budget when
# a human is waiting on ONE hard solve, and the wrong one for a 70k-solve batch, where every unsolvable scenario pays the
# cap in full before being skipped. Measured on 120 random KRDU arrivals (serial, HS,
# n_segments=8): the 8 that ended `Maximum_Iterations_Exceeded` cost 448 s (~56 s each)
# while the 8 solved ones cost 45 s (~4.3 s each) — 6.7% of the flights, ~48% of the CPU.
# The batch therefore exposes `--max-iterations`; it does NOT change the default, because
# lowering it converts slow successes into failures and that is a research decision, not a
# performance one. Pass it explicitly to buy the time back.
DEFAULT_MAX_ITERATIONS = _DEFAULT_MAX_ITERATIONS


def _scheme_for_fitting(fitting: str) -> str:
    try:
        return FITTING_SCHEMES[fitting]
    except KeyError:
        raise ValueError(
            f"unknown fitting {fitting!r}; choose from {sorted(FITTING_SCHEMES)}"
        ) from None

# Velocity floor = STALL_MARGIN x stall speed (at the scenario's mass), so the optimizer admits
# realistic touchdown-speed targets instead of forcing V >= Vref. It used to be capped at V_ref;
# since V_ref is the published approach speed (2026-09-24) the cap cannot bind: 1.10 x V_s1g is at
# most 0.93 x the published lower edge on every buildable airframe (pinned by
# tests/test_scenario_optimization.py), so it was removed.
_STALL_MARGIN = 1.10

def _stall_speed_ms(mass_kg: float, aircraft: Any) -> float:
    """The 1-g stall speed of the plant's airframe (``openap_airframe``: the stall model of ``aircraft.aero_params``
    at the type's OpenAP C_L,max)."""
    aero = openap_airframe(aircraft).aero
    return stall_speed_ms(mass_kg, wing_area_m2=aero.S, cl_max=aero.Cl_max)


# ── The core: optimize one scenario into two state sequences ──────────────────

def optimize_scenario(
    scenario: FlightScenario,
    *,
    n_segments: int = DEFAULT_N_SEGMENTS,
    max_duration: float = DEFAULT_MAX_DURATION_S,
    rollout_dt_s: float = DEFAULT_ROLLOUT_DT_S,
    fitting: str = DEFAULT_FITTING,
    state_substeps: int | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    verbose: bool = False,
) -> ScenarioOptimization:
    """Optimize ``scenario`` and return its optimizer + simulator state sequences.

    ``fitting`` picks the transcription (a :data:`FITTING_SCHEMES` key).
    ``state_substeps`` fixes the per-control-segment state density M (``None`` =
    auto: ~3 s state step, capped at 16 — ``components.select_state_substeps``).
    """
    initial = scenario.initial
    target = scenario.target
    aircraft, _aero = scenario.dynamics("the optimizer")
    if target is None:
        raise ValueError(
            "scenario has no target state; build scenarios with flight_scenarios (its "
            "build_scenario populates target) before optimizing."
        )

    # Run the optimizer (initial -> target). Floor the velocity at a stall margin (not Vref)
    # so observed touchdown-speed targets are admissible.
    min_speed_ms = _STALL_MARGIN * _stall_speed_ms(initial.m, aircraft)
    # Default fitting is Hermite-Simpson (4th order), matching the constrained path and
    # the frontend default. Trapezoidal (2nd order) produced node-feasible plans whose
    # TRUE-dynamics replays drifted km-scale on aggressive min-time floor-riding solves —
    # the evaluation gates judge the replay, so the batch success rate collapsed (KRDU
    # runway: 14% success with a 0.00 m plan-vs-target error but 5-15 km rollout-vs-target
    # error; the same flight re-solved with HS lands 3.4 m out).
    optimizer = CollocationOptimizer(
        aircraft,
        scheme=_scheme_for_fitting(fitting),
        n_segments=n_segments,
        max_duration=max_duration,
        min_speed_ms=min_speed_ms,
        state_substeps=state_substeps,
        max_iterations=max_iterations,
        verbose=verbose,
    )
    solution = optimizer.optimize_free_time(initial, target, max_duration)
    return record_of(
        scenario.source, initial, target, aircraft, final_time=solution.final_time_s, controls=solution.controls,
        dense_states=solution.dense_states_geo, dense_times=solution.dense_times_s,
        segment_durations=None, rollout_dt_s=rollout_dt_s,
    )


def record_of(
    source: dict[str, Any], initial: GeodeticState, target: GeodeticState, aircraft: Any, *,
    final_time: float, controls: Any, dense_states: Any, dense_times: Any, segment_durations: Any,
    rollout_dt_s: float,
) -> ScenarioOptimization:
    """One solve as a record: the plan, the replay of its commands, and the evaluation record of the replay.

    ``controls`` rows are the commands ``[thrust_fraction, bank_rad, load_factor]``, one per control segment
    (``segment_durations`` each, ``None`` = equal segments). ``dense_states`` are the optimizer's DENSE collocation nodes
    ``[lat, lon, alt, V, psi, gamma]`` at their own ``dense_times`` (a multiphase solve's are not evenly spread); the plan
    is them after the initial state at t = 0 (the segment endpoints alone draw a coarse, kinked line). The replay stops at
    ``rollout_guard_altitude_m(target.altitude)``, and one that ends short of the threshold plane flies on to it
    (``rollout_controls`` ``hold_to``). ``target`` is the scenario's own threshold state: the state the optimizer flew
    to and the one ``evaluation`` grades against.
    """
    initial_row = [initial.latitude, initial.longitude, initial.altitude, initial.V, initial.psi, initial.gamma]
    optimizer_states = node_states_to_samples(
        [initial_row] + [list(row) for row in dense_states], [0.0] + [float(t) for t in dense_times], initial.m,
    )
    rollout = require_usable_rollout(rollout_controls(
        initial, controls, final_time, aircraft, dt=rollout_dt_s, segment_durations=segment_durations,
        min_altitude_m=rollout_guard_altitude_m(target.altitude), hold_to=target,
    ))
    return ScenarioOptimization(
        source, final_time, optimizer_states,
        [StateSample.from_state(s.t, s.state) for s in rollout],
        evaluation=evaluation_record(initial, target, rollout, source, subject="optimized"),
    )


# ── Constrained IAF optimization ──────────────────────────────────────────────
#
# For one scenario, a CONSTRAINED trajectory from its observed start through one IAF of its
# runway's RNAV(GPS) procedure to the runway: the shortest IAF path (``"shortest"``, the batch
# default) or the fastest of all IAFs (``"minTime"``). Each scenario yields exactly one trajectory.
# The legs come from ``procedure.segments.build_constraint_segments``; the solve is the
# **multiphase** optimiser (one phase per leg); the record is ``scenario_replay``'s.

DEFAULT_PROCEDURE_ROOT = _PROCEDURE_ROOT  # flight_scenarios.procedure_final owns the path


@dataclass(frozen=True)
class SolveTime:
    """One timed ``solve_iaf`` call (the NLP built and solved) — what the timing experiment counts (multi-aircraft
    design §8.5): its kind (``baseline``, ``eta``, ``slot``, ``resolve``, ``retry``), its IAF, whether it solved, and
    its wall and process CPU time (one solver thread per process)."""

    kind: str
    iaf: str
    ok: bool
    wall_s: float
    cpu_s: float

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "iaf": self.iaf, "ok": self.ok, "wallS": round(self.wall_s, 3),
                "cpuS": round(self.cpu_s, 3)}


class IafSearchFailed(ValueError):
    """Every IAF path of :func:`shortest_iaf_solve` failed; ``attempts`` are their timed solves."""

    def __init__(self, message: str, attempts: tuple[SolveTime, ...]) -> None:
        super().__init__(message)
        self.attempts = attempts


def iaf_name(pc: Any) -> str:
    """The IAF a procedure path starts from (a ``SolveTime``'s ``iaf``)."""
    return pc.waypoints[0].ident


@contextmanager
def timing(kind: str, iaf: str, sink: list[SolveTime]) -> Iterator[None]:
    """Time the ``solve_iaf`` call in the block in wall and process CPU time and append its :class:`SolveTime` to
    ``sink``, solved or not; an exception propagates unchanged (nothing here holds it: a failed solve's NLP is freed
    as before)."""
    wall, cpu = time.perf_counter(), time.process_time()
    ok = False
    try:
        yield
        ok = True
    finally:
        sink.append(SolveTime(kind, iaf, ok, time.perf_counter() - wall, time.process_time() - cpu))


@dataclass
class IafSolve:
    """One feasible IAF candidate's solve, kept while searching for the fastest."""
    final_time: float
    pc: Any                 # the IAF→runway ProcedureConstraint (carries the chosen IAF)
    initial: GeodeticState  # the IAF initial state
    controls: Any           # node controls (for the rollout)
    dense_states: Any       # the optimizer's dense planned states
    dense_times: Any        # the dense states' OWN times (non-uniform across phases)
    segment_durations: Any  # per-control-segment durations (multiphase non-uniform)
    decision_vector: Any    # the raw NLP solution: the warm start of a re-solve of the same IAF
    attempts: tuple[SolveTime, ...] = ()   # the timed solves that found it (shortest_iaf_solve: the failed IAFs first)


def _resolve_procedure_path(procedure_root: str | Path, airport: str, runway: str) -> Path:
    """Path to the runway's RNAV(GPS) procedure detail document, via the airport's index.json.

    Resolution lives in ``flight_scenarios.procedure_final`` so the learned model's FAF
    read and this batch read the same document the same way."""
    return rnav_gps_procedure_path(airport, runway, root=procedure_root)


def _require_procedure_threshold_agrees(target: GeodeticState, paths: list) -> float:
    """Check the procedure ends where the scenario target is; return the gap in metres.

    The constrained solve is anchored on ``target`` (``TargetFrame`` origin = LTP), so the
    procedure's LAST waypoint — the CIFP landing threshold every IAF path of one procedure
    shares — must describe the SAME point. It is a second rendering of the same CIFP datum
    the arrival manifest's ``runway_target`` carries, and the two round differently:
    measured over the 25 runways in service here the gap is 0.05–0.22 m (KRDU 32 = 2.98 m,
    KSMF 35R = 39.45 m, neither in the arrival set).

    This USED to snap ``target`` horizontally onto the waypoint, which is why constrained
    records were rejected by ``judge.arrival._require_target_agrees_with_runway_data``
    (1 cm) once that check gained its position half on 2026-08-17: the snap moved an
    already-authoritative target off the threshold the evaluator grades against. The target
    is now left alone — the optimizer, the evaluator and the arrival manifest all use
    ``harvest.airports.Runway`` — and the procedure is checked against it instead. The
    tolerance is the optimizer's own ``FRAME_ANCHOR_TOLERANCE_M``, i.e. exactly the
    displaced-threshold mis-anchor (KSJC 12L was 390 m against the NASR config) the snap was
    introduced to catch, so nothing that used to be caught stops being caught.
    """
    runway_wp = paths[0].waypoints[-1]
    gap_m = haversine_m(
        target.latitude, target.longitude, runway_wp.lat_deg, runway_wp.lon_deg
    )
    if gap_m > FRAME_ANCHOR_TOLERANCE_M:
        raise ValueError(
            f"procedure threshold '{runway_wp.ident}' is {gap_m:.1f} m from the scenario "
            f"target (limit {FRAME_ANCHOR_TOLERANCE_M:.0f} m); the scenario and the "
            "procedure were built against different runway data"
        )
    return gap_m


def iaf_setup(scenario: FlightScenario, procedure_root: str | Path):
    """Shared prologue for the IAF optimizers: resolve the runway's RNAV(GPS) procedure and return
    ``(target, iaf_paths, aircraft, min_speed_ms)``. ``target`` is the scenario's own
    authoritative threshold state, unmodified — the procedure is validated against it (see
    :func:`_require_procedure_threshold_agrees`). Raises if the procedure / paths are missing."""
    target = scenario.target
    if target is None:
        raise ValueError("scenario has no target state; build it with flight_scenarios first.")
    runway = scenario.source["runway"]
    apt = scenario.source["arr_airport"]
    document = json.loads(
        _resolve_procedure_path(procedure_root, apt, runway).read_text(encoding="utf-8")
    )
    paths = iaf_paths(document)
    if not paths:
        raise ValueError(f"no IAF->runway paths in the procedure for {apt} {runway}")
    _require_procedure_threshold_agrees(target, paths)
    aircraft, _aero = scenario.dynamics("the optimizer")
    min_speed_ms = _STALL_MARGIN * _stall_speed_ms(scenario.initial.m, aircraft)
    return target, paths, aircraft, min_speed_ms


def solve_iaf(
    pc, scenario: FlightScenario, target: GeodeticState, aircraft: Any, min_speed_ms: float,
    *, max_duration: float, verbose: bool,
    fitting: str = DEFAULT_FITTING,
    state_substeps: int | None = None,
    n_seg_per_phase: int = DEFAULT_N_SEG_PER_PHASE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    extra_rows=no_extra_rows,
    initial_guess=None,
    fixed_duration_s: float | None = None,
) -> IafSolve:
    """Full CONSTRAINED solve from the scenario's OBSERVED start to the runway via one IAF path.

    Uses ``procedure.segments.build_constraint_segments`` (constraint geometry) and the **multiphase**
    optimiser. The start is the observed ``scenario.initial`` (so the result is comparable to the
    ADS-B track), NOT a synthetic IAF state: the optimiser flies a free transition from there to the
    procedure's first fix (pre-FAF legs are unpinned, altitude-only), then each procedure leg with
    its corridor / glidepath / floor. Raises on infeasibility. ``n_seg_per_phase`` sets the control
    segments PER leg (the multiphase mesh: n_seg_per_phase × legs). ``extra_rows`` and
    ``initial_guess`` go to the optimizer (the traffic loop's re-solves). ``fixed_duration_s`` makes
    it a fixed-time solve (``optimize_trajectory``): a flight to a controlled time of arrival (M2).
    """
    optimizer = iaf_optimizer(pc, target, aircraft, min_speed_ms, verbose=verbose, fitting=fitting,
                              state_substeps=state_substeps, n_seg_per_phase=n_seg_per_phase,
                              max_iterations=max_iterations)
    if fixed_duration_s is None:
        solution = optimizer.optimize_free_time(
            scenario.initial, target, max_duration, initial_guess=initial_guess, extra_rows=extra_rows)
    else:
        solution = optimizer.optimize_trajectory(
            scenario.initial, target, fixed_duration_s, initial_guess=initial_guess, extra_rows=extra_rows)
    return iaf_solve_of(solution, pc, scenario.initial)


def iaf_optimizer(
    pc, target: GeodeticState, aircraft: Any, min_speed_ms: float, *, verbose: bool,
    fitting: str = DEFAULT_FITTING,
    state_substeps: int | None = None,
    n_seg_per_phase: int = DEFAULT_N_SEG_PER_PHASE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> CollocationOptimizer:
    """The multiphase optimizer of one IAF path (``solve_iaf``'s; ``traffic.joint`` builds one per aircraft)."""
    segments = build_constraint_segments(
        pc, target.latitude, target.longitude, target.altitude,
    )
    return CollocationOptimizer(
        aircraft, segments=segments,
        scheme=_scheme_for_fitting(fitting),
        n_seg_per_phase=n_seg_per_phase,
        min_speed_ms=min_speed_ms,
        state_substeps=state_substeps,
        max_iterations=max_iterations,
        verbose=verbose,
    )


def iaf_solve_of(solution: CollocationSolution, pc, start_state: GeodeticState) -> IafSolve:
    """The :class:`IafSolve` of one IAF path's solution (a solve, or ``take_solution`` of a joint solve)."""
    return IafSolve(
        solution.final_time_s, pc, start_state, solution.controls,
        solution.dense_states_geo, list(solution.dense_times_s),
        list(solution.segment_durations_s), solution.decision_vector,
    )


def iaf_result(
    best: IafSolve, scenario: FlightScenario, aircraft: Any,
    *, target: GeodeticState, candidates: int, rollout_dt_s: float, selection: str,
) -> ScenarioOptimization:
    """The chosen IAF solve as a record (:func:`record_of`), its source naming the IAF. ``target`` is the scenario's own
    threshold state; the procedure ends at it (:func:`_require_procedure_threshold_agrees`)."""
    source = {
        **scenario.source,
        "chosenIaf": best.pc.waypoints[0].ident,
        "iafBranchId": best.pc.branch_id,
        "iafCandidates": candidates,
        "iafSelection": selection,
    }
    return record_of(
        source, best.initial, target, aircraft, final_time=best.final_time, controls=best.controls,
        dense_states=best.dense_states, dense_times=best.dense_times, segment_durations=best.segment_durations,
        rollout_dt_s=rollout_dt_s,
    )


def optimize_scenario_min_time_iaf(
    scenario: FlightScenario,
    *,
    procedure_root: str | Path = DEFAULT_PROCEDURE_ROOT,
    max_duration: float = DEFAULT_MAX_DURATION_S,
    rollout_dt_s: float = DEFAULT_ROLLOUT_DT_S,
    fitting: str = DEFAULT_FITTING,
    state_substeps: int | None = None,
    n_seg_per_phase: int = DEFAULT_N_SEG_PER_PHASE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    verbose: bool = False,
) -> ScenarioOptimization:
    """Constrained, fastest-IAF optimization for one scenario (one trajectory out).

    The EXACT (slow) IAF selection: solve a CONSTRAINED trajectory from EVERY IAF of the
    scenario's runway RNAV(GPS) procedure and return the single FASTEST (min ``final_time``).
    Infeasible IAFs are skipped; the scenario fails only if every IAF fails. For a cheap
    alternative that solves once, see :func:`optimize_scenario_shortest_iaf`.
    """
    target, paths, aircraft, min_speed_ms = iaf_setup(scenario, procedure_root)

    best: IafSolve | None = None
    attempts: list[tuple[str, str]] = []
    for pc in paths:
        try:
            candidate = solve_iaf(
                pc, scenario, target, aircraft, min_speed_ms,
                max_duration=max_duration, verbose=verbose,
                fitting=fitting, state_substeps=state_substeps,
                n_seg_per_phase=n_seg_per_phase, max_iterations=max_iterations,
            )
        except Exception as exc:  # noqa: BLE001 — try the next IAF; fail only if all IAFs fail
            attempts.append((pc.waypoints[0].ident, type(exc).__name__))
            continue
        if best is None or candidate.final_time < best.final_time:
            best = candidate

    if best is None:
        raise ValueError(
            f"all {len(paths)} IAF(s) infeasible for "
            f"{scenario.source.get('id')}: {attempts[:4]}"
        )
    return iaf_result(
        best, scenario, aircraft,
        target=target, candidates=len(paths), rollout_dt_s=rollout_dt_s, selection="minTime",
    )


def shortest_iaf_solve(
    scenario: FlightScenario, target: GeodeticState, paths: list, aircraft: Any, min_speed_ms: float,
    *, kind: str, **solve_options: Any,
) -> IafSolve:
    """The solve of the shortest feasible IAF path (shortest horizontal polyline first; an infeasible one falls
    through to the next), with every attempt timed as ``kind`` (``IafSolve.attempts``). Raises
    :class:`IafSearchFailed` (with the attempts) when every IAF fails."""
    attempts: list[SolveTime] = []
    failures: list[tuple[str, str]] = []
    for pc in sorted(paths, key=path_length_m):    # shortest path first
        try:
            with timing(kind, iaf_name(pc), attempts):
                solved = solve_iaf(pc, scenario, target, aircraft, min_speed_ms, **solve_options)
        except Exception as exc:  # noqa: BLE001 — fall through to the next-shortest IAF
            failures.append((iaf_name(pc), type(exc).__name__))
            continue
        return replace(solved, attempts=tuple(attempts))
    raise IafSearchFailed(
        f"all {len(paths)} IAF(s) infeasible (shortest-first) for {scenario.source.get('id')}: {failures[:4]}",
        tuple(attempts))


def optimize_scenario_shortest_iaf(
    scenario: FlightScenario,
    *,
    procedure_root: str | Path = DEFAULT_PROCEDURE_ROOT,
    max_duration: float = DEFAULT_MAX_DURATION_S,
    rollout_dt_s: float = DEFAULT_ROLLOUT_DT_S,
    fitting: str = DEFAULT_FITTING,
    state_substeps: int | None = None,
    n_seg_per_phase: int = DEFAULT_N_SEG_PER_PHASE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    verbose: bool = False,
) -> ScenarioOptimization:
    """Cheap, naive IAF selection: pick the IAF whose horizontal polyline path to the runway is
    SHORTEST, then run the full constrained optimization once for it.

    Avoids :func:`optimize_scenario_min_time_iaf`'s solve-every-IAF cost: the IAF is chosen by a
    pure-geometry path length (no NLP), so the common case is a single solve. It is greedy /
    robust — if the shortest IAF turns out infeasible it falls through to the next-shortest, so
    the scenario fails only if every IAF fails. The exact full-search remains available above.
    """
    target, paths, aircraft, min_speed_ms = iaf_setup(scenario, procedure_root)
    best = shortest_iaf_solve(
        scenario, target, paths, aircraft, min_speed_ms, kind="baseline",
        max_duration=max_duration, verbose=verbose,
        fitting=fitting, state_substeps=state_substeps,
        n_seg_per_phase=n_seg_per_phase, max_iterations=max_iterations,
    )
    return iaf_result(
        best, scenario, aircraft,
        target=target, candidates=len(paths), rollout_dt_s=rollout_dt_s,
        selection="shortestPath",
    )


# Selection strategies for the per-scenario IAF optimization (picked by name in the batch/CLI).
