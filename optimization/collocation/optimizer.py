"""The unified direct-collocation optimiser.

ONE optimiser, ``CollocationOptimizer``, models the trajectory as a sequence of PHASES — each with
its own control segments, dense state nodes, free duration, and (optionally) path constraints.
Constraints are OPTIONAL:

  * ``segments=None``  -> one free phase ``initial -> target`` (no path constraints). The
                         unconstrained optimiser used by the ADS-B / runway-target modes.
  * ``segments=[...]`` -> one phase per procedure leg, each with its corridor / glidepath /
                         step-down floor; the PRE-FAF fix (the start of the leg into the FAF)
                         must be passed within its leg's k·RNP disc; the FAC join must intersect
                         the final course at least 1/5 of the final leg BEFORE the FAF (≤30°
                         intercept); the target pinned at the end (its speed within the
                         threshold speed gate's window). All other fixes (the entry
                         included) are laterally free. When the start is away from the first
                         leg's start fix, an UNCONSTRAINED start -> first-fix transition phase
                         is prepended, so leg constraints only apply on the procedure itself.
                         The procedure-constrained optimiser.

THE DYNAMICS is the two-tier executor's plant (the user's decision of 2026-11-03): the point mass with three first-order
actuators — thrust as a fraction of the static installed maximum, bank, load factor — on the airframe ``openap``
(``aerodynamic_model.casadi_lag_dynamics``, ``aircraft.openap_performance.openap_airframe``). A control segment holds one
COMMAND; the actuators are states and follow it. The actuators start as the executor's do (bank 0, load factor 1, the
thrust at the first command). The executor's limits are rows: the thrust command under OpenAP's ceiling at the node's
speed and height, the bank command at most ``τ_φ · p`` from the actual bank where its segment starts (the roll rate
``p``), the actual bank within the terminal cap at the last node.

Both build the NLP fresh per solve (initial/target are concrete, not symbolic parameters) — the
procedure geometry differs per scenario, so there is nothing to amortise across solves. Free time
minimises ``Σ Tₚ``; fixed time adds ``Σ Tₚ = duration`` and drops the time term. The dense-state
transcription (control over N segments, state on N·M sub-intervals, M auto-selected per phase
from the phase's duration guess) makes the raw solution playback-consistent without a post-solve
polish. Mass is frozen at the initial mass (not a decision state; the RHS's fuel-burn rate is
discarded) — a deliberate approximation, small over an approach.

Reuses the whole foundation: :mod:`.schemes` (dynamics × fitting + metric-position normalization),
:mod:`.components` (bounds, altitude floor, control costs, terminal bank, solver factory,
state ↔ decision conversions), and :mod:`approach_constraints` (the ONE source of the
corridor / glidepath / floor / course math — nothing is re-derived here).
"""

from __future__ import annotations

import math
import time
from collections import namedtuple
from dataclasses import dataclass

import casadi as ca
import numpy as np

from aircraft.aircraft_sets import Aircraft
from aircraft.openap_performance import Operations, max_thrust_share, openap_airframe
from aerodynamic_model.actuators import BANK_TIME_CONSTANT_S, ROLL_RATE_DEG_S
from aerodynamic_model.casadi_lag_dynamics import START_BANK_RAD, START_LOAD_FACTOR, parameters
from judge.speed_gate import speed_gate_bounds
from optimization.optimization_run_config import TERMINAL_SPEED_WINDOW_MARGIN_FRACTION

import optimization.approach_constraints as ac
from optimization.approach_constraints import geometry as _acgeo
from optimization.approach_constraints import lateral as _aclat
from optimization.approach_constraints import mathx as _acmathx

from . import schemes as _schemes
from . import components as _components

STATE_DIM = _schemes.STATE_DIM
CONTROL_DIM = _schemes.CONTROL_DIM
_PSI = _schemes._PSI
_ALT = _schemes._ALT
_V = _schemes._V
_BANK = _schemes._BANK
_GEO_DIM = 6   # the point mass's part of a decision state: (n, e, alt, V, psi, gamma)
_INF = 1e9
#: The largest distance of a bank command from the actual bank, ``τ_φ · p`` (``aerodynamic_model.actuators``): the
#: executor commands ``φ̂ + τ_φ ρ`` with ``|ρ| ≤ p``.
_MAX_BANK_LEAD_RAD = BANK_TIME_CONSTANT_S * math.radians(ROLL_RATE_DEG_S)
#: ``max_thrust_share`` on casadi expressions (one formula for the executor and the optimizer).
_CASADI_OPERATIONS = Operations(at_least=ca.fmax, exp=ca.exp, sqrt=ca.sqrt)

# Default control-mesh sizes, named so callers and CLIs import them instead of duplicating magic numbers.
DEFAULT_N_SEGMENTS = 8         # unconstrained: control segments over the whole trajectory
DEFAULT_N_SEG_PER_PHASE = 3    # constrained: control segments PER procedure leg

# Constrained solves: the segments' (n, e) coordinates MUST be in the frame the optimizer solves
# in — metric offsets anchored at the TARGET = the LTP. Validated at construction (a silent
# mis-anchor would shift every corridor); the tolerance absorbs threshold-vs-target data noise.
FRAME_ANCHOR_TOLERANCE_M = 150.0
# Fallback "at the first fix" distance when the first leg carries no RNP half-width (an
# LPV-first procedure): a start farther than this gets a dedicated transition phase. For box
# legs the threshold is the fix-passage disc radius instead (see _first_fix_join_tolerance_m).
_TRANSITION_JOIN_TOLERANCE_M = 2000.0

# The FAC-join spec for the one phase that leads INTO a protected final approach: which phase
# ends at the join, the FAS geometry, the FAF's along-course distance back from the LTP, the
# UPSTREAM window [min_offset, max_offset] before the FAF inside which the intersection must
# happen, and the final course UNWRAPPED onto the pinned terminal ψ's 2π branch
# (course_branch_rad — the reference of every ψ-alignment row and of the join heading guess;
# computed ONCE in _final_join).
_FinalJoin = namedtuple(
    "_FinalJoin",
    ("phase", "lpv", "d_faf_m", "max_offset_m", "min_offset_m", "course_branch_rad"),
)
# The intersection with the final approach course must happen at least this fraction of the
# final leg's length BEFORE the FAF (established on the course with margin).
_JOIN_MIN_UPSTREAM_FRACTION = 0.2
# ψ CORRIDOR slack for constrained solves: the heading variable bounds are the route's heading
# hull (init, chained leg courses, unwrapped target) ± this manoeuvre margin. Winding a full
# extra 2π (±360°) leaves the corridor — the looping local optima cease to EXIST as feasible
# points, instead of merely being suboptimal (nsp=2 solves happily converged onto them).
_PSI_CORRIDOR_SLACK_RAD = math.radians(90.0)
# Two-tier heading alignment on the final (README §4b): between the join and the FAF the
# heading may deviate from the course by the intercept angle (roll-out margin); from the FAF
# to the threshold it must stay TIGHT — "established on the localizer".
_FAC_ALIGN_TIGHT_DEG = 10.0


# ── procedure constraint rows ────────────────────────────────────────────────
# One function per constraint family, deliberately independent so each can be unit-tested,
# extended or disabled at its single dispatcher call-site in _build. Uniform contract: each
# returns a list of ``(expr, lb, ub)`` — ``expr`` a CasADi scalar/column, ``lb``/``ub`` scalar
# bounds applied to every row of ``expr``. The geometry primitives come from
# ``approach_constraints`` (the one source); only NLP-side knowledge (decision symbols, the
# terminal ψ branch) lives here.

def _append_rows(g, lbg, ubg, rows):
    """Append ``(expr, lb, ub)`` rows to the NLP's constraint list and its bounds."""
    for expr, lb, ub in rows:
        g.append(expr)
        k = int(expr.shape[0])
        lbg += [lb] * k
        ubg += [ub] * k


class AuxVariables:
    """Variables a caller's rows add to the NLP (``extra_rows``' third argument): ``new`` makes one, with its bounds and
    its initial guess. They come after the trajectory variables in ``x``; a solution's ``decision_vector`` (``_extract``)
    leaves them out, so a warm start has the trajectory's length whatever rows the next solve has.
    First use: the λ of an "either" separation row (``traffic.rows``)."""

    def __init__(self):
        self.symbols: list = []
        self.lb: list[float] = []
        self.ub: list[float] = []
        self.guess: list[float] = []

    def new(self, lb: float, ub: float, guess: float):
        symbol = ca.SX.sym(f"aux{len(self.symbols)}")
        self.symbols.append(symbol)
        self.lb.append(float(lb))
        self.ub.append(float(ub))
        self.guess.append(float(guess))
        return symbol


def no_extra_rows(nodes, times, aux):
    """The default ``extra_rows``: the caller adds nothing."""
    return []


def warm_x0(initial_guess, x0, layout) -> list:
    """The initial point of a solve warm-started from ``initial_guess`` (a solution's ``decision_vector``: the trajectory
    variables only): it, then the build's own guesses of this solve's aux variables (``AuxVariables``)."""
    n_aux = layout["n_aux"]
    return list(initial_guess) + list(x0[len(x0) - n_aux:])


def terminal_speed_window(aircraft: Aircraft, mass_kg: float) -> tuple[float, float]:
    """The speeds the last node may fly (m/s): the threshold speed gate's window (``judge.speed_gate.speed_gate_bounds``)
    at ``mass_kg`` and 1 g, narrowed on both sides by ``optimization_run_config.TERMINAL_SPEED_WINDOW_MARGIN_FRACTION`` of
    its width. One stated approximation: the gate lifts its lower edge by ``sqrt(n)`` at a crossing load factor ``n > 1``;
    the window takes ``n = 1``."""
    bounds = speed_gate_bounds(aircraft.approach.speeds, load_factor=1.0, crossing_mass_kg=mass_kg)
    margin = TERMINAL_SPEED_WINDOW_MARGIN_FRACTION * (bounds.upper_ms - bounds.lower_ms)
    return bounds.lower_ms + margin, bounds.upper_ms - margin


#: The point-mass entries the terminal pin holds equal to the target: every one but the speed.
_PINNED_ENTRIES = [d for d in range(_GEO_DIM) if d != _V]


def _terminal_pin_rows(last_node, tgt_z, speed_window):
    """The trajectory's last node on the target ``tgt_z``: position, height, ψ and γ equal to it, the speed within
    ``speed_window`` (``terminal_speed_window``; ``tgt_z``'s speed is not read); the actuators are free."""
    return [(last_node[_PINNED_ENTRIES] - ca.DM(tgt_z)[_PINNED_ENTRIES], 0.0, 0.0),
            (last_node[_V], speed_window[0], speed_window[1])]


def _command_rows(command, segment_start, segment_nodes, bypass_ratio):
    """The executor's limits on one control segment's command: the thrust fraction under OpenAP's ceiling at the speed
    and height of every node of the segment, its start included (``aircraft.openap_performance.max_thrust_share``; the
    executor holds it every cycle), and the bank command within ``τ_φ · p`` of the actual bank at the segment's start
    (the roll rate: the actual bank only moves toward the command, so the start is where the two are farthest apart)."""
    rows = [(command[0] - max_thrust_share(bypass_ratio, node[_V], node[_ALT], _CASADI_OPERATIONS), -_INF, 0.0)
            for node in (segment_start, *segment_nodes)]
    rows.append((command[1] - segment_start[_BANK], -_MAX_BANK_LEAD_RAD, _MAX_BANK_LEAD_RAD))
    return rows


def _fac_join_rows(join_node, join, max_intercept_rad):
    """The flexible FAC join at the pre-final phase's end node (README §4b ⑫).

    ON the course (cross-track equality — linear), inside the upstream window
    ``[d_FAF + min_offset, d_FAF + max_offset]`` (never between the FAF and the runway), and
    heading within the intercept angle of the course on the PINNED ψ branch (a linear box —
    a 2π-periodic form here once let the join ψ settle a full turn from the terminal pin,
    leaving the final phase owing an impossible ±2π turn inside the corridor).
    """
    jn, je = join_node[0], join_node[1]
    lo, hi = _aclat.fac_join_window_violation(
        jn, je, join.lpv, join.d_faf_m, join.max_offset_m, join.min_offset_m
    )
    return [
        (_aclat.fac_cross_track(jn, je, join.lpv), 0.0, 0.0),
        (lo, -_INF, 0.0),
        (hi, -_INF, 0.0),
        (join_node[_PSI] - join.course_branch_rad, -max_intercept_rad, max_intercept_rad),
    ]


def _prefaf_fix_rows(node, fix_ne, tolerance_m):
    """Pre-FAF fix passage (README §4b ⑪): the phase ending at the start of the leg into the
    FAF must deliver the aircraft inside that leg's k·RNP disc — the ONLY fix-passage
    requirement (the entry fix and other interior fixes are laterally free)."""
    return [(_aclat.fix_passage_violation(node[0], node[1], fix_ne, tolerance_m), -_INF, 0.0)]


def _leg_path_rows(seg, nodes):
    """The leg's own path constraints on ALL of its phase's nodes: the LPV corridor + gated
    glidepath window for final legs, the altitude floor + descent cap for box legs (assembled
    by ``approach_constraints.segment_violations_from_components`` — one source)."""
    n_vec = ca.vertcat(*[nd[0] for nd in nodes])
    e_vec = ca.vertcat(*[nd[1] for nd in nodes])
    h_vec = ca.vertcat(*[nd[2] for nd in nodes])
    gamma_vec = ca.vertcat(*[nd[5] for nd in nodes])
    viol = ac.segment_violations_from_components(
        seg, n_vec, e_vec, h_vec, gamma_vec, include_lateral=(seg.lpv is not None)
    )
    return [(expr, -_INF, 0.0) for expr in viol.values()]


def _fac_alignment_rows(nodes, join, tight_rad, loose_rad):
    """Two-tier heading alignment on a final phase's nodes (README §4b).

    Every node's ψ must stay within ``limit(d)`` of the course on the pinned branch, where
    ``limit`` switches at the FAF: ``loose`` (the intercept angle — roll-out margin) upstream,
    ``tight`` (established) from the FAF to the threshold. The corridor alone only bounds node
    POSITIONS — between nodes a large heading error fits inside the cone, so alignment needs
    its own rows. ψ-part linear; the tier switch uses the same ``mathx.if_else`` machinery as
    the vertical gate (assumes the target heading ≈ the final course, which the CIFP target
    anchor guarantees). Terminal-pinned nodes satisfy these trivially.
    """
    n_vec = ca.vertcat(*[nd[0] for nd in nodes])
    e_vec = ca.vertcat(*[nd[1] for nd in nodes])
    psi_vec = ca.vertcat(*[nd[_PSI] for nd in nodes])
    d = _aclat.fac_distance_to_ltp(n_vec, e_vec, join.lpv)
    limit = _acmathx.if_else(d <= join.d_faf_m, tight_rad, loose_rad)
    dev = psi_vec - join.course_branch_rad
    return [(dev - limit, -_INF, 0.0), (-dev - limit, -_INF, 0.0)]


#: One NLP as ``_build`` makes it, not solved (``CollocationOptimizer.free_time_problem``): the casadi problem dict
#: ``{f, x, g}``, the variable and row bounds, the initial guess and the decision layout. A ``namedtuple`` is a tuple
#: whose items also have names, so ``NlpProblem(*self._build(...))`` fills it in ``_build``'s return order.
NlpProblem = namedtuple("NlpProblem", "nlp lbw ubw lbg ubg x0 layout")


@dataclass(frozen=True, eq=False)
class CollocationSolution:
    """One solve's answer (:meth:`CollocationOptimizer.optimize_free_time`, ``optimize_trajectory``,
    ``take_solution``).

    ``controls`` (Nc, 3): the commands ``(thrust fraction, bank, load factor)`` of the control segments, each held for
    its ``segment_durations_s``; ``states`` (Nc, 6): the point-mass states ``[lat, lon, alt, V, psi, gamma]`` (degrees)
    at the segments' ends. ``dense_states_geo`` (N·M, 6): every collocation node in the same form, at its own
    ``dense_times_s`` from the start (t = 0 excluded) — NOT uniform: each phase has its own duration and its own
    substep count, so an exporter that spreads the nodes evenly over [0, T] time-warps every multiphase plan.
    ``decision_vector``: the raw trajectory variables, the warm start of a solve of the same decision layout (the same
    mode and ``max_duration``; pass it as ``initial_guess``). ``timings``: the solve's wall-time parts in seconds
    (``buildS``, ``solverSetupS``, ``freeTimeSolveS``, ``solveTotalS``; a fixed-time solve only ``solveTotalS``; a
    taken solution none)."""

    final_time_s: float
    controls: np.ndarray
    states: np.ndarray
    segment_durations_s: list[float]
    dense_states_geo: np.ndarray
    dense_times_s: list[float]
    decision_vector: np.ndarray
    timings: dict[str, float]


def dense_node_times(phase_durations_s: list, phase_nseg: list[int], phase_msub: list[int]) -> list:
    """The time of every dense collocation node, phase by phase (t=0 excluded).

    Within phase ``p`` the ``n_seg·m_sub`` nodes are evenly spaced over that phase's
    OWN duration — node step ``(T_p / n_seg) / m_sub`` — so across phases the spacing
    is non-uniform (durations are free decision variables and ``m_sub`` is auto-selected
    per phase). Pure list arithmetic, exported so the batch's plan serializer stamps the
    solver's real timeline instead of assuming an even spread. The durations may be numbers
    or casadi symbols: the same arithmetic gives the nodes' symbolic times (``extra_rows``).
    """
    times = []
    start = 0.0
    for duration, n_seg, m_sub in zip(phase_durations_s, phase_nseg, phase_msub):
        count = n_seg * m_sub
        step = duration / count
        times += [start + step * (i + 1) for i in range(count)]
        start += duration
    return times


def _first_leg_entry_floor_m(seg) -> float:
    """The published minimum crossing altitude at the first leg's START fix.

    This is the altitude the start→first-fix transition phase must deliver the
    aircraft at-or-above, so it caps how low the (otherwise leg-row-free)
    transition may fly. Non-final legs: the HIGHEST step of the leg's step-down
    staircase (steps descend along track, so the first one binds at entry), else
    the leg's base floor. An LPV-first leg: the published FAF crossing minimum
    (``prefaf_floor_m``) when coded, else no extra floor beyond the global one.
    """
    if seg.lpv is not None:
        return float(seg.lpv.prefaf_floor_m) if seg.lpv.prefaf_floor_m is not None else 0.0
    if seg.step_downs:
        return max(float(sd.min_alt_m) for sd in seg.step_downs)
    return float(seg.base_floor_m)


class CollocationOptimizer:
    """Direct-collocation optimiser; procedure constraints are optional (``segments``)."""

    def __init__(
        self,
        aircraft: Aircraft,
        *,
        scheme: str | None = None,
        segments: list | None = None,
        n_segments: int = DEFAULT_N_SEGMENTS,
        n_seg_per_phase: int = DEFAULT_N_SEG_PER_PHASE,
        state_substeps: int | None = None,
        max_duration: float = 600.0,
        min_speed_ms: float | None = None,
        max_intercept_deg: float = ac.STANDARD_INTERCEPT_MAX_DEG,
        max_join_offset_m: float | None = None,
        max_iterations: int = _components.DEFAULT_MAX_ITERATIONS,
        verbose: bool = False,
    ):
        if scheme is None:
            scheme = _schemes._DEFAULT_SCHEME
        if scheme not in _schemes._DEFECT_SCHEMES:
            raise ValueError(f"unknown scheme {scheme!r}; choose from {sorted(_schemes._DEFECT_SCHEMES)}")
        if min_speed_ms is not None and min_speed_ms <= 0:
            raise ValueError("min_speed_ms must be positive when given")
        if max_join_offset_m is not None and max_join_offset_m < 0:
            raise ValueError("max_join_offset_m must be >= 0 when given (0 = exact FAF join)")
        if n_segments < 2 or n_seg_per_phase < 1 or (state_substeps is not None and state_substeps < 1):
            raise ValueError("n_segments must be >= 2, n_seg_per_phase and state_substeps >= 1")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if segments is not None and not segments:
            raise ValueError("segments must be None (unconstrained) or a non-empty list of legs")
        if segments:
            # Frame-coincidence contract: the terminal node is pinned at the (n, e) origin, so the
            # procedure must END there and every LPV spec must anchor its LTP there.
            end_gap = float(np.hypot(*np.asarray(segments[-1].end_ne, float)))
            if end_gap > FRAME_ANCHOR_TOLERANCE_M:
                raise ValueError(
                    f"the final segment must end at the LTP/target — the (n, e) origin — but ends "
                    f"{end_gap:.0f} m away; the segments are not in the target-anchored frame"
                )
            for s in segments:
                if s.lpv is not None and float(np.hypot(*np.asarray(s.lpv.ltp_ne, float))) > FRAME_ANCHOR_TOLERANCE_M:
                    raise ValueError(
                        f"LPV segment [{s.start_ident}->{s.end_ident}] has ltp_ne away from the "
                        "(n, e) origin; the LTP must be the frame anchor (the optimizer target)"
                    )

        self.aircraft = aircraft
        self.scheme = scheme
        self.segments = segments
        # The single MODE flag every branch keys on: procedure-constrained (one phase per leg) vs
        # free (one phase, initial→target). Derived once so the mode is defined in exactly one place.
        self.constrained = segments is not None
        self.n_seg_per_phase = n_seg_per_phase
        # Constrained: the per-leg count, EXCLUDING the optional start->first-fix transition phase
        # (whether one exists depends on the initial state, known only at solve time).
        self.n_segments = len(segments) * n_seg_per_phase if self.constrained else n_segments
        # State substeps M: None -> auto-selected PER PHASE from that phase's duration guess
        # (~3 s state step, components.select_state_substeps); an explicit value applies to all.
        self.state_substeps = state_substeps
        # IPOPT iteration ceiling — the termination guarantee (a crawling over-meshed NLP
        # must FAIL loudly with Maximum_Iterations_Exceeded, never grind unboundedly).
        self.max_iterations = max_iterations
        self.max_duration = max_duration
        self.min_speed_ms = min_speed_ms
        self.max_intercept_deg = max_intercept_deg
        # Flexible FAC join (README §4b): how far UPSTREAM of the FAF the join point may slide
        # along the final approach course. None -> AUTO: half the length of the leg leading into
        # the FAF ("up to abeam the middle of the previous leg"); 0 -> the exact-FAF pin.
        self.max_join_offset_m = max_join_offset_m
        self.verbose = verbose
        self.airframe = openap_airframe(aircraft)

    # ------------------------------------------------------------------ public
    def optimize_free_time(self, initial_state, target_state, max_duration, initial_guess=None,
                           extra_rows=no_extra_rows):
        """Minimum-time solve: its :class:`CollocationSolution`. ``extra_rows(nodes, times, aux)`` adds the caller's
        constraint rows (see ``_build``); ``initial_guess`` is an earlier solution's ``decision_vector``."""
        started = time.perf_counter()
        nlp, lbw, ubw, lbg, ubg, x0, layout = self._build(
            initial_state, target_state, max_duration, extra_rows=extra_rows)
        build_s = time.perf_counter() - started
        if initial_guess is not None:
            x0 = warm_x0(initial_guess, x0, layout)
        setup_started = time.perf_counter()
        solver = _components.make_nlp_solver(nlp, self.verbose, self.max_iterations)
        ft_started = time.perf_counter()
        sol = solver(x0=x0, lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)
        if not solver.stats()["success"]:
            status = solver.stats().get("return_status", "unknown")
            raise ValueError(f"collocation free-time optimization failed: {status}")
        ft_s = time.perf_counter() - ft_started
        return self._extract(np.array(sol["x"]).reshape(-1), layout, {
            "buildS": build_s, "solverSetupS": ft_started - setup_started,     # the NLP graph; nlpsol's setup
            "freeTimeSolveS": ft_s, "solveTotalS": time.perf_counter() - started,
        })

    def free_time_problem(self, initial_state, target_state, max_duration, extra_rows=no_extra_rows) -> NlpProblem:
        """The minimum-time NLP of :meth:`optimize_free_time`, built but not solved: a joint solve of several
        aircraft stacks the problems of their optimizers and adds rows between them (``traffic.joint``). Give
        the joint solution's part back to :meth:`take_solution`."""
        return NlpProblem(*self._build(initial_state, target_state, max_duration, extra_rows=extra_rows))

    def take_solution(self, x, problem: NlpProblem) -> CollocationSolution:
        """The :class:`CollocationSolution` of a decision vector of ``problem`` (built by :meth:`free_time_problem`),
        as :meth:`optimize_free_time` returns it; no timings (no solve of its own)."""
        return self._extract(np.asarray(x, dtype=float).reshape(-1), problem.layout, {})

    def optimize_trajectory(self, initial_state, target_state, duration=None, initial_guess=None,
                            extra_rows=no_extra_rows):
        """Fixed-time solve at ``duration`` (``Σ Tₚ = duration``): its :class:`CollocationSolution`; ``extra_rows`` as
        :meth:`optimize_free_time`. Defaults to the construction ``max_duration``."""
        fixed = self.max_duration if duration is None else duration
        started = time.perf_counter()
        nlp, lbw, ubw, lbg, ubg, x0, layout = self._build(
            initial_state, target_state, fixed, fixed_duration=fixed, extra_rows=extra_rows)
        if initial_guess is not None:
            x0 = warm_x0(initial_guess, x0, layout)
        solver = _components.make_nlp_solver(nlp, self.verbose, self.max_iterations)
        sol = solver(x0=x0, lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)
        if not solver.stats()["success"]:
            raise ValueError(f"collocation optimization failed: {solver.stats().get('return_status', 'unknown')}")
        return self._extract(np.array(sol["x"]).reshape(-1), layout, {"solveTotalS": time.perf_counter() - started})

    # ------------------------------------------------------------------ build
    def _build(self, initial_state, target_state, max_duration, fixed_duration=None, extra_rows=no_extra_rows):
        """The NLP. ``extra_rows(nodes, times, aux)`` -> ``[(expr, lb, ub)]`` adds the caller's rows (the
        procedure families' contract) after every other row: ``nodes`` are all dense state nodes in
        solve order, in the decision coordinates (metric ``(n, e, h, V, psi, gamma)`` from the target,
        then the three actuators); ``times`` their symbolic times from the start
        (``dense_node_times`` of the duration symbols; the last one is the total time). A one-sided
        row takes ``ca.inf`` as its open bound (``_INF`` is a finite 1e9 that IPOPT enforces). ``aux``
        (``AuxVariables``) makes variables the rows need."""
        _schemes.make_dynamics()
        ip = _components._geodetic_state_to_decision(initial_state)
        tp = _components._unwrap_target_heading(ip, _components._geodetic_state_to_decision(target_state))
        target_dm = ca.DM(tp)
        c, b = _schemes.normalization_cb(target_dm)
        defect = _schemes.make_defect(self.scheme, target_dm)
        c_np = np.array(c).reshape(-1)
        b_np = np.array(b).reshape(-1)
        to_z = lambda phys: (np.asarray(phys, float) - b_np[:_GEO_DIM]) / c_np[:_GEO_DIM]   # a point-mass state
        init_z = to_z(ip[:_GEO_DIM])
        route_psi_hull = None
        if self.constrained:
            # A procedure route ACCUMULATES heading through the chained leg courses, so the
            # terminal ψ pin must sit on the branch the route actually reaches — the plain
            # initial-heading unwrap can be a full 2π off (H05LZ: two same-direction 90° corners
            # end the chain at ψ_target + 2π; pinning the ψ_target branch then demands an
            # impossible extra turn inside the final corridor → Infeasible_Problem_Detected).
            # The hull (min/max over the chain) feeds the ψ CORRIDOR variable bounds below.
            entry = self._entered_leg(init_z)
            tp[4], hull_lo, hull_hi = self._route_psi_profile(init_z[:2], ip[4], tp[4], entry)
            route_psi_hull = (hull_lo, hull_hi)
        else:
            entry = None
        tgt_z = to_z(tp[:_GEO_DIM])
        speed_window = terminal_speed_window(self.aircraft, initial_state.m)
        # The guess of every phase's end speed: the target's, inside the terminal window (a fitted ADS-B target flies the
        # observed speed, which may lie outside it).
        v_guess = min(max(tp[_V], speed_window[0]), speed_window[1])
        mass = ca.DM(initial_state.m)
        aero = ca.DM(parameters(self.airframe))
        min_speed = (self.min_speed_ms if self.min_speed_ms is not None
                     else self.aircraft.approach.minimum_speed_ms(initial_state.m))
        # Altitude floor: a margin below the destination threshold (the lowest point), anchored to the target.
        state_lb, state_ub = _components.make_state_bounds(_components.altitude_floor_m(target_state.altitude), min_speed)
        if route_psi_hull is not None:
            # ψ CORRIDOR (constrained solves): tighten the heading variable bounds from the
            # generic ±3π to the route's heading hull ± the manoeuvre slack. A ±2π winding
            # excursion (the looping local optima) then falls outside the VARIABLE bounds and
            # cannot even be visited by the solver.
            state_lb, state_ub = list(state_lb), list(state_ub)
            state_lb[_PSI] = route_psi_hull[0] - _PSI_CORRIDOR_SLACK_RAD
            state_ub[_PSI] = route_psi_hull[1] + _PSI_CORRIDOR_SLACK_RAD
        control_lb, control_ub = _components.make_control_bounds()
        thrust_guess = self.aircraft.approach.thrust_guess_n / self.airframe.max_thrust_n

        phase_plan = self._phase_plan(init_z[:2], tgt_z, entry)   # [(end_fix, seg_or_None, n_seg)]
        # TRANSITION altitude floor (constrained solves with a start→first-fix phase): that
        # phase carries no leg rows, so without this the only thing under it is the global
        # target-anchored floor — and min-time solves DIVE to it for speed before climbing
        # back to the procedure (observed: 66% of a real batch dipped below field elevation
        # there). The aircraft must deliver itself at-or-above the first leg's published
        # entry altitude anyway, so cap the transition at min(start altitude, that entry
        # floor) − the margin. min() is required here (unlike the global floor): a start
        # BELOW the first fix's altitude is legitimate geometry (climb to join), not bad data.
        transition_state_lb = state_lb
        if self.constrained and phase_plan[0][1] is None:
            entry_floor = _first_leg_entry_floor_m(self.segments[0])
            floor = min(float(init_z[_ALT]), entry_floor) - _components.ALTITUDE_FLOOR_MARGIN_M
            transition_state_lb = list(state_lb)
            transition_state_lb[_ALT] = max(float(state_lb[_ALT]), floor)
        join = self._final_join(phase_plan, tp[4])
        # The final's heading alignment: on the join's course; a start entered on the final has no join to make
        # but keeps the alignment rows, on the course its procedure's join would have had (O15).
        align = join if entry is None or join is not None else self._procedure_join(tp[4])
        n_phases = len(phase_plan)
        fixes = [pf for pf, _s, _n in phase_plan]
        total_dist = self._cumulative_dist(init_z[:2], fixes)
        # Per-phase duration guesses. ``leg_guesses`` (fixed_duration-independent) drive the
        # state-substep selection so the fixed- and free-time NLPs share ONE decision layout (the
        # fixed solve seeds the free one); the x0 guess is rescaled to a fixed total when given.
        leg_guesses = self._leg_duration_guesses(init_z[:2], fixes, max_duration)
        if fixed_duration is not None:
            scale = fixed_duration / sum(leg_guesses)
            dur_guesses = [lg * scale for lg in leg_guesses]
        else:
            dur_guesses = leg_guesses

        w, lbw, ubw, x0 = [], [], [], []
        g, lbg, ubg = [], [], []
        durations, phase_nodes, all_controls = [], [], []
        phase_nseg, phase_msub = [], []
        # The first command; the thrust actuator starts at it (the executor's start, ``casadi_lag_dynamics``).
        first_command = ca.SX.sym("u_0_0", CONTROL_DIM)
        start_z = ca.vertcat(ca.DM(init_z), first_command[0], START_BANK_RAD, START_LOAD_FACTOR)
        start_np, cum = init_z.copy(), 0.0
        for p, (end_fix, seg, n_seg) in enumerate(phase_plan):
            last = p == n_phases - 1
            Tp = ca.SX.sym(f"T_{p}")
            durations.append(Tp)
            # State substeps per phase, from the phase's duration guess (~3 s state step), so a
            # long leg keeps its playback-consistent state density instead of a one-size M.
            m_sub = self.state_substeps or _components.select_state_substeps(leg_guesses[p], n_seg)
            phase_msub.append(m_sub)
            leg = float(np.hypot(end_fix[0] - start_np[0], end_fix[1] - start_np[1]))
            state_h = (Tp / n_seg) / m_sub
            end_alt = tgt_z[2] if last else (
                init_z[2] + (tgt_z[2] - init_z[2]) * ((cum + leg) / total_dist if total_dist > 0 else 1.0)
            )
            end_guess = np.array([end_fix[0], end_fix[1], end_alt, v_guess, tp[4], tp[5]])
            if join is not None and p == join.phase:
                # Guess the join node at the MIDDLE of its on-course window: the leg's end fix
                # (the FAF) lies OUTSIDE the window now (min_offset > 0), and an out-of-window
                # guess strands IPOPT on doglegged joins. Heading guess = the final course on
                # the pinned branch (the leg course would sit outside the intercept box).
                d_mid = join.d_faf_m + 0.5 * (join.min_offset_m + join.max_offset_m)
                ltp_ne = np.asarray(join.lpv.ltp_ne, float)
                back = ltp_ne - np.asarray(join.lpv.garp_ne, float)   # LTP->FAF direction
                end_guess[0:2] = ltp_ne + d_mid * back / float(np.hypot(*back))
                end_guess[4] = join.course_branch_rad
            elif self.constrained and not last and leg > 0.0:
                # The procedure route doglegs through forced points (possibly 90° corners), so
                # guess each phase's heading along ITS leg course (one source:
                # geometry.course_bearing) — the target-heading-everywhere guess is wildly
                # defect-inconsistent on a doglegged route and strands IPOPT in Max_Iterations.
                # Unwrap the course to within π of the previous phase's heading guess (courses
                # come back in (−π, π]; the decision heading lives on [−3π, 3π]) so the guess
                # never interpolates through a spurious full turn. The last phase keeps the
                # unwrapped target heading (≈ the final course anyway).
                course = float(_acgeo.course_bearing(start_np[:2], end_guess[:2]))
                end_guess[4] = _components.unwrap_angle(course, start_np[4])

            nodes, controls, x_prev = [], [], start_z
            command_rows = []
            for k in range(n_seg):
                uk = first_command if p == 0 and k == 0 else ca.SX.sym(f"u_{p}_{k}", CONTROL_DIM)
                controls.append(uk)
                segment_start = x_prev
                for _j in range(m_sub):
                    xn = ca.SX.sym(f"x_{p}_{k}_{_j}", STATE_DIM)
                    nodes.append(xn)
                    g.append(defect(ca.vertcat(x_prev, mass), ca.vertcat(xn, mass), uk, aero, state_h)[:STATE_DIM])
                    lbg += [0.0] * STATE_DIM
                    ubg += [0.0] * STATE_DIM
                    x_prev = xn
                command_rows += _command_rows(uk, segment_start, nodes[-m_sub:], self.airframe.bypass_ratio)

            # Constraint dispatcher — one call per constraint family (each family is its own
            # function above; see the "procedure constraint rows" section). Boundary rows:
            # the target pin, its speed in the gate's window (last phase) | the flexible FAC join (the phase into the final) |
            # the pre-FAF fix passage disc (the phase ending at the start of the leg into the
            # FAF) | nothing (all other pre-final phases — horizontal free; the entry fix
            # carries no disc). Path rows: each leg's own constraints on ALL its nodes, plus
            # the two-tier heading alignment on final legs.
            rows = []
            if last:
                rows += _terminal_pin_rows(nodes[-1], tgt_z, speed_window)
            elif join is not None and p == join.phase:
                rows += _fac_join_rows(nodes[-1], join, math.radians(self.max_intercept_deg))
            elif join is not None and p == join.phase - 1:
                join_seg = phase_plan[join.phase][1]
                rows += _prefaf_fix_rows(
                    nodes[-1], end_fix, join_seg.k_margin * join_seg.halfwidth_m
                )
            if seg is not None:
                rows += _leg_path_rows(seg, nodes)
            if align is not None and seg is not None and seg.lpv is not None:
                rows += _fac_alignment_rows(
                    nodes, align,
                    math.radians(_FAC_ALIGN_TIGHT_DEG), math.radians(self.max_intercept_deg),
                )
            rows += command_rows
            _append_rows(g, lbg, ubg, rows)

            w += controls
            lbw += control_lb * n_seg
            ubw += control_ub * n_seg
            w += nodes
            lbw += (transition_state_lb if (p == 0 and seg is None) else state_lb) * len(nodes)
            ubw += state_ub * len(nodes)
            for _ in range(n_seg):
                x0 += [thrust_guess, START_BANK_RAD, START_LOAD_FACTOR]
            for i in range(len(nodes)):
                ratio = (i + 1) / len(nodes)
                x0 += [float(start_np[d] + (end_guess[d] - start_np[d]) * ratio) for d in range(_GEO_DIM)]
                x0 += [thrust_guess, START_BANK_RAD, START_LOAD_FACTOR]

            phase_nodes.append(nodes)
            all_controls += controls
            phase_nseg.append(n_seg)
            start_z, start_np, cum = nodes[-1], end_guess, cum + leg

        # Per-phase durations (decision vars), their bounds and guess. The lower bound is clamped
        # below the upper so a very short horizon (max_duration < min_duration) still gives a
        # consistent [lb, ub] box instead of an inverted, infeasible one.
        upper = fixed_duration if fixed_duration is not None else max_duration
        w += durations
        lbw += [min(_components._DEFAULT_MIN_DURATION_S, upper * 0.5)] * n_phases
        ubw += [upper] * n_phases
        x0 += dur_guesses

        # Fixed time: constrain the total; else the objective minimises it.
        if fixed_duration is not None:
            g.append(ca.sum1(ca.vertcat(*durations)) - fixed_duration)
            lbg.append(0.0)
            ubg.append(0.0)

        # The terminal bank: the ACTUAL bank (an actuator state) at the last node.
        max_terminal_bank = math.radians(_components.MAX_TERMINAL_BANK_DEG)
        _append_rows(g, lbg, ubg, [(phase_nodes[-1][-1][_BANK], -max_terminal_bank, max_terminal_bank)])

        all_nodes = [node for phase in phase_nodes for node in phase]
        aux = AuxVariables()
        _append_rows(g, lbg, ubg, extra_rows(all_nodes, dense_node_times(durations, phase_nseg, phase_msub), aux))
        w += aux.symbols                    # after the durations: ``_extract`` and warm starts leave them out
        lbw += aux.lb
        ubw += aux.ub
        x0 += aux.guess

        # Objective. FREE time: minimise Σ Tp, with control effort a light 1e-3 tie-breaker (the
        # time term dominates). FIXED time: no time term, so control effort is the PRIMARY objective
        # at weight 1.0 (as the old fixed-time NLP did) — the 1e-3 free-time discount would leave the
        # controls under-determined, governed only by segment-to-segment smoothness.
        effort = _components._scaled_control_cost(all_controls)
        smoothness = _components._control_smoothness_cost(all_controls)
        if fixed_duration is not None:
            cost = effort + smoothness
        else:
            cost = ca.sum1(ca.vertcat(*durations)) / max_duration \
                + _components._DEFAULT_TIME_REGULARIZATION * effort + smoothness
            if n_phases > 1:
                # The SPLIT of the total time between consecutive phases with unpinned
                # boundaries (e.g. two legs covering one straight stretch — only the pre-FAF
                # fix and the join are pinned now) is a FLAT direction of the objective; IPOPT
                # dithers along it and can crawl to Max_Iterations. A tiny quadratic on the
                # normalized per-phase durations breaks the tie without moving the optimum
                # (it only selects a point on the otherwise-indifferent split).
                dur_vec = ca.vertcat(*durations) / max_duration
                cost = cost + 1e-4 * ca.dot(dur_vec, dur_vec)
        nlp = {"f": cost, "x": ca.vertcat(*w), "g": ca.vertcat(*g)}
        layout = {"phase_nseg": phase_nseg, "phase_msub": phase_msub, "c": c_np, "b": b_np,
                  "n_aux": len(aux.symbols)}
        return nlp, lbw, ubw, lbg, ubg, x0, layout

    # ------------------------------------------------------------------ helpers
    def _route_psi_profile(self, init_ne, init_psi, target_psi, entry=None):
        """The route's heading STORY: ``(target_psi_unwrapped, lo, hi)``.

        Walks the chained leg courses (start → first fix → … → threshold; each course from
        ``geometry.course_bearing``, unwrapped to within π of the previous heading) to find the
        branch the route accumulates to. Returns the target ψ shifted onto that branch, plus
        the min/max over every reference heading on the chain (init, each leg course, the
        unwrapped target) — the hull the ψ CORRIDOR variable bounds are built from. Degenerate
        (< 1 m) hops are skipped. A start already established on leg ``entry``
        (:meth:`_entered_leg`) walks from there: start → that leg's end fix → …, never back to a fix behind it."""
        if entry is None:
            pts = [np.asarray(self.segments[0].start_ne, float)] + [
                np.asarray(s.end_ne, float) for s in self.segments
            ]
        else:
            pts = [np.asarray(s.end_ne, float) for s in self.segments[entry:]]
        psi, prev = float(init_psi), np.asarray(init_ne, float)
        refs = [psi]
        for pt in pts:
            if float(np.hypot(*(pt - prev))) > 1.0:
                psi = _components.unwrap_angle(float(_acgeo.course_bearing(prev, pt)), psi)
                refs.append(psi)
            prev = pt
        target_unwrapped = _components.unwrap_angle(target_psi, psi)
        refs.append(target_unwrapped)
        return target_unwrapped, min(refs), max(refs)

    def _first_fix_join_tolerance_m(self):
        """Distance below which the start counts as already AT the procedure's first fix — the
        first leg's ``k_margin · halfwidth_m`` (k·RNP) when the leg has one, else the generic
        fallback. Gates whether a start→first-fix transition phase is prepended (phase structure
        only — the entry fix itself carries no passage disc)."""
        first = self.segments[0]
        if first.halfwidth_m is not None:
            return first.k_margin * first.halfwidth_m
        return _TRANSITION_JOIN_TOLERANCE_M

    def _entered_leg(self, init_z):
        """The index of the leg the start is already ESTABLISHED on, or ``None`` (the user, 2026-11-15).

        Only a start that would otherwise get a start → first-fix transition (farther than
        ``_first_fix_join_tolerance_m`` from the first fix) is considered: without this, an aircraft observed on
        the procedure past its IF (a straight-in on KMSY RW11's FIGUR → KUSTE leg, or inside the FAF) had to turn
        back into the pre-FAF fix's disc or to the FAC join upstream of the FAF — a U-turn plan, or IPOPT's
        ``Maximum_Iterations_Exceeded`` when none fits (optimizer_reference O15). Established on leg ``j`` means,
        at the start, all of: past the leg's start fix along its course (for the FIRST final leg: past the
        upstream edge of the FAC join window, ``d_FAF + max_offset``), inside that leg's own lateral and vertical
        rows (the box corridor ``k·RNP`` and step-down floor, or the LPV cone, gated glidepath window and pre-FAF
        floor — the descent cap is left out: the start's γ is not a node of the plan), within
        ``max_intercept_deg`` of the leg's course, and not past its end fix. The LAST such leg wins. The plan
        then starts on that leg: no transition, no passage or join behind the start."""
        if self._first_fix_gap_m(init_z[:2]) <= self._first_fix_join_tolerance_m():
            return None
        n, e, h, psi = (np.array([float(init_z[i])]) for i in (0, 1, _ALT, _PSI))
        join = self._procedure_join(0.0)
        first_final = next((j for j, s in enumerate(self.segments) if s.lpv is not None), None)
        limit = math.radians(self.max_intercept_deg)
        for j in reversed(range(len(self.segments))):
            seg = self.segments[j]
            _un, _ue, length = _acgeo.leg_unit(seg.start_ne, seg.end_ne)
            along = float(_acgeo.along_track(n, e, seg.start_ne, seg.end_ne)[0])
            upstream = join.max_offset_m if j == first_final else 0.0
            if not -upstream < along <= length:
                continue
            course = float(_acgeo.course_bearing(seg.start_ne, seg.end_ne))
            if abs(_components.unwrap_angle(float(psi[0]), course) - course) > limit:
                continue
            rows = ac.segment_violations_from_components(seg, n, e, h, np.zeros(1), include_lateral=True)
            if all(float(np.max(v)) <= 0.0 for name, v in rows.items() if not name.endswith(".descent")):
                return j
        return None

    def _procedure_join(self, target_psi):
        """The FAC join of the plan with a start → first-fix transition (every leg flown): the window
        :meth:`_entered_leg` measures against and the course an entered final keeps its alignment rows on."""
        first_fix = np.asarray(self.segments[0].start_ne, float)
        legs = [(np.asarray(s.end_ne, float), s, self.n_seg_per_phase) for s in self.segments]
        return self._final_join([(first_fix, None, self.n_seg_per_phase)] + legs, target_psi)

    def _first_fix_gap_m(self, init_ne) -> float:
        """The start's distance from the procedure's first fix."""
        return float(np.hypot(*(np.asarray(init_ne, float) - np.asarray(self.segments[0].start_ne, float))))

    def _phase_plan(self, init_ne, tgt_z, entry=None):
        """``[(end_fix, seg_or_None, n_seg)]``: one phase per constrained leg — prefixed by an
        UNCONSTRAINED start -> first-fix transition phase when the start is farther than
        ``_first_fix_join_tolerance_m`` from the first leg's start fix — or a single free phase
        to the target when unconstrained. The transition end fix is guess geometry only (the
        entry fix carries no passage disc; only the PRE-FAF fix does — README §4b ⑪). A start
        established on leg ``entry`` (:meth:`_entered_leg`) flies the legs from that one on, no transition."""
        if not self.constrained:
            return [(np.asarray(tgt_z[:2], float), None, self.n_segments)]
        plan = [(np.asarray(s.end_ne, float), s, self.n_seg_per_phase) for s in self.segments]
        if entry is not None:
            return plan[entry:]
        first_fix = np.asarray(self.segments[0].start_ne, float)
        gap = float(np.hypot(*(np.asarray(init_ne, float) - first_fix)))
        if gap > self._first_fix_join_tolerance_m():
            plan.insert(0, (first_fix, None, self.n_seg_per_phase))
        return plan

    def _final_join(self, phase_plan, target_psi):
        """The flexible FAC join for the phase leading INTO the protected final approach, or
        ``None`` (README §4b).

        The final approach is the first LPV phase; its segment's start IS the FAF, so the join
        boundary is the end of the phase one earlier (which may be the start -> first-fix
        transition phase). The join node is held ON the final approach course, UPSTREAM of the
        FAF: at least ``min_offset`` = 1/5 of the final leg's length before it (established on
        the course with margin — never between the FAF and the runway), and at most
        ``max_offset_m`` before it (``max_join_offset_m`` when given, else half the length of
        the leg leading into the FAF; clamped so the window is never empty). The inbound course
        comes from ``approach_constraints.geometry.course_bearing`` — the single source of
        course math, in the model's heading convention (0 = East, CCW toward North) — and is
        unwrapped ONCE onto the pinned terminal ψ's 2π branch (``target_psi``); every
        ψ-alignment row and the join heading guess reference that branch."""
        final_idx = next(
            (i for i, (_f, seg, _n) in enumerate(phase_plan)
             if seg is not None and seg.lpv is not None),
            None,
        )
        if final_idx is None or final_idx == 0:
            return None
        final_seg = phase_plan[final_idx][1]
        faf_ne = np.asarray(final_seg.start_ne, float)
        course_rad = float(_acgeo.course_bearing(faf_ne, np.asarray(final_seg.lpv.ltp_ne, float)))
        d_faf_m = float(_aclat.fac_distance_to_ltp(faf_ne[0], faf_ne[1], final_seg.lpv))
        min_offset_m = _JOIN_MIN_UPSTREAM_FRACTION * d_faf_m
        if self.max_join_offset_m is not None:
            max_offset_m = self.max_join_offset_m
        else:
            prev_seg = phase_plan[final_idx - 1][1]
            max_offset_m = (
                0.5 * float(np.hypot(*(np.asarray(prev_seg.end_ne, float)
                                       - np.asarray(prev_seg.start_ne, float))))
                if prev_seg is not None
                else min_offset_m
            )
        max_offset_m = max(max_offset_m, min_offset_m)
        return _FinalJoin(
            final_idx - 1, final_seg.lpv, d_faf_m, max_offset_m, min_offset_m,
            _components.unwrap_angle(course_rad, target_psi),
        )

    def _extract(self, x, layout, timings: dict[str, float]) -> CollocationSolution:
        x = x[:len(x) - layout["n_aux"]]                     # the trajectory variables (AuxVariables come last)
        phase_nseg, phase_msub = layout["phase_nseg"], layout["phase_msub"]
        c_np, b_np = layout["c"], layout["b"]
        n_phases = len(phase_nseg)
        durations = x[-n_phases:]
        controls, states, dense, seg_durations = [], [], [], []
        base = 0
        for p, (n_seg, m_sub) in enumerate(zip(phase_nseg, phase_msub)):
            cpp, spp = n_seg * CONTROL_DIM, n_seg * m_sub * STATE_DIM
            ctrl = x[base: base + cpp].reshape((n_seg, CONTROL_DIM))
            nodes = x[base + cpp: base + cpp + spp].reshape((n_seg * m_sub, STATE_DIM))
            for row in (nodes * c_np + b_np):                 # every collocation node (dense plan)
                dense.append(self._row_to_geo(row))
            for row in (nodes[m_sub - 1:: m_sub] * c_np + b_np):   # one endpoint per control segment
                states.append(self._row_to_geo(row))
            for row in ctrl:
                controls.append(list(row))
            seg_durations += [float(durations[p]) / n_seg] * n_seg
            base += cpp + spp
        return CollocationSolution(
            final_time_s=float(np.sum(durations)), controls=np.array(controls), states=np.array(states),
            segment_durations_s=seg_durations, dense_states_geo=np.array(dense),
            dense_times_s=dense_node_times([float(d) for d in durations], phase_nseg, phase_msub),
            decision_vector=x, timings=timings,
        )

    @staticmethod
    def _row_to_geo(phys_row):
        return [math.degrees(phys_row[0]), math.degrees(phys_row[1]),
                phys_row[2], phys_row[3], phys_row[4], phys_row[5]]

    @staticmethod
    def _cumulative_dist(start_ne, fixes):
        pts = [np.asarray(start_ne, float)] + [np.asarray(f, float) for f in fixes]
        return float(sum(np.hypot(*(pts[i] - pts[i - 1])) for i in range(1, len(pts))))

    def _leg_duration_guesses(self, start_ne, fixes, max_duration):
        """Per-phase duration guess: metric legs (constrained, transition phase included) at
        distance / 90 m·s⁻¹ (min 5 s); the unconstrained single phase seeds at the horizon (a
        fixed-time seed / free-time shrink refines it). Also the basis of the per-phase
        state-substep selection, so it deliberately does NOT depend on ``fixed_duration``: the
        fixed- and free-time NLPs must share one decision layout."""
        if not self.constrained:
            return [max_duration] * len(fixes)     # a single free phase
        guesses, prev = [], np.asarray(start_ne, float)
        for f in fixes:
            f = np.asarray(f, float)
            guesses.append(max(float(np.hypot(*(f - prev))) / 90.0, 5.0))
            prev = f
        return guesses
