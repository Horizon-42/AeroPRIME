"""M3: the commanded aircraft of a window solved TOGETHER where they conflict (design §5.7).

M3 starts where the sequential pass (``traffic.block``: slot order, each aircraft against the ones before it) ends.
It judges every flown aircraft against all the others, and repairs what is left in rounds (lazy rows, as M1):

1. **Judge.** Each flown aircraft's replay against the replays of the other flown aircraft and the records of the
   rest (``check.check``). A loss counts when the judged aircraft answers for it (two-tier D93).
2. **Rows.** A loss with a recorded aircraft, or with a flown aircraft before that one is commanded, gets M1's rows
   (``rows.row_spec``: the other aircraft's track is data). A loss between two flown aircraft gets a **pair row**:
   both positions are decision variables (below).
3. **Clusters.** Two aircraft joined by a pair row are one cluster (connected components). Each cluster with a
   counted loss is one NLP: the stacked problems of its aircraft (``CollocationOptimizer.free_time_problem``), their
   summed objectives (the sum of their flight times) and the rows. Free time: the landing times move too. Every
   other aircraft keeps its last solution and is data for the clusters.
4. **Again.** Replay, judge, add the new rows, until no counted loss is left or ``max_rounds`` re-solves are spent.
   Rows accumulate; a loss that comes back at the same instant asks for twice its margin (as M1). The window keeps
   the round with the fewest counted loss instants (MD14). The kind of a loss gives its row family, as in M1
   (``rows``): a pair row that allows horizontal OR vertical separation is the exact either row with its own λ.

**The pair row and its frozen bracket** (the approximation of this module). The node times of two aircraft differ and
are both decision variables (free phase durations). A row at node ``k`` of aircraft ``a`` needs the position of
aircraft ``b`` at ``a``'s node time ``t``. In the last solution, ``t`` lies between two knots ``m``, ``m+1`` of ``b``
(its start state, then its dense nodes). The row uses the straight line through those two knots, at the symbolic ``t``:
``p_b(t) = p_m + (t − t_m)/(t_{m+1} − t_m)·(p_{m+1} − p_m)`` — smooth in both aircraft's variables, as long as the
bracket ``m`` is fixed. Each round chooses the brackets again from the new solution, and the judge on the replay
decides whether the row was enough. A node outside ``b``'s knots in the last solution gets no pair row: before its
start ``b`` is its record (data, M1's rows), after its landing it is gone (the judge drops a landed aircraft).

**Frames.** Each aircraft's NLP works in its own target frame (``approach_constraints.TargetFrame``). The position of ``b`` goes into
``a``'s frame by an affine map (the frames are equirectangular: ``lat = n·c_n + b_n``, ``lon = e·c_e + b_e``).

The wake rule at the threshold between two flown aircraft is linear in their landing times (``LANDING_AFTER``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

import casadi as ca
import numpy as np

import optimization.scenario_solve as ss
from optimization.scenario_replay import ScenarioOptimization
from optimization.collocation import components as _components
from flight_scenarios import FlightScenario
from trajectory_data_process.harvest.utc import parse_iso_utc_s

from . import rules
from .block import replay_as_traffic
from .check import Conflict, FlownTrack, Window, check, make_window
from .loop import LoopSettings
from optimization.collocation.optimizer import AuxVariables, warm_x0

from .rows import HORIZONTAL, LANDING_AFTER, RowSpec, either_row, extra_rows, row_spec
from .scene import RecordedFlight, Traffic

JOINT_SCHEMA = "optimization-traffic-joint-v3"      # v3: the window layer's judge (architecture review 1.1, 2026-11-20)
SEPARATED_BY_SEQUENCE, SEPARATED, UNRESOLVED, SOLVE_FAILED, DECIDED_BEFORE_SOLVE = (
    "separated_by_sequence", "separated", "unresolved", "solve_failed", "decided_before_solve")


@dataclass
class Member:
    """One flown aircraft of the window: its scenario, its record, its IAF setup and its last solution."""

    scenario: FlightScenario
    own: RecordedFlight
    target: Any
    aircraft: Any
    min_speed_ms: float
    candidates: int                 # the IAF paths of its procedure (stated in its record)
    solve: ss.IafSolve              # the last solution: warm start and brackets of the next round
    result: ScenarioOptimization  # its record (the replay is ``result.simulator_states``)

    @property
    def key(self) -> str:
        return self.own.flight_key

    @property
    def start_utc_s(self) -> float:
        return parse_iso_utc_s(self.scenario.source["entry_time_utc"])


@dataclass(frozen=True)
class PairSpec:
    """A loss between two flown aircraft as a row family (``rows.RowSpec``'s): on the nodes of ``a`` (the one that
    answers for it) near ``t_utc_s``, against ``b``. ``bound``: metres (horizontal, either) or seconds
    (landing_after); ``vertical`` and ``guess``: an either row's vertical minimum and initial λ."""

    family: str
    t_utc_s: float
    a: str
    b: str
    bound: float
    vertical: float = 0.0
    guess: float = 0.0


@dataclass
class _Rowed:
    """The rows a window has gathered so far (they accumulate over its rounds)."""

    recorded: dict[tuple[str, str, float, str], Conflict] = field(default_factory=dict)
    pairs: dict[tuple[str, str, float, str], Conflict] = field(default_factory=dict)
    doublings: dict[tuple[str, str, float, str], int] = field(default_factory=dict)


def members_of(flown, traffic: Traffic, *, procedure_root) -> tuple[list[Member], tuple[RecordedFlight, ...]]:
    """The flown aircraft of a block (``block.Flown`` with a result) as members, and the records of every other
    aircraft of the traffic (a failed aircraft flies its record, as in the sequential pass)."""
    members = []
    for f in (f for f in flown if f.result is not None):
        target, paths, aircraft, min_speed_ms = ss.iaf_setup(f.scenario, procedure_root)
        members.append(Member(f.scenario, traffic.flight(f.scenario.source["flight_key"]), target, aircraft,
                              min_speed_ms, len(paths), f.solve, f.result))
    keys = {m.key for m in members}
    return members, tuple(r for r in traffic.flights if r.flight_key not in keys)


def windows_of(members: list[Member], records: tuple[RecordedFlight, ...], traffic: Traffic, *, procedure_root,
               horizon_s: float) -> dict[str, Window]:
    """Each member's window: its own record, the records of the aircraft not flown (always first, in one order, so
    their indices stay the same in every round) and the other members' replays (each with its record before its
    start, ``block.replay_as_traffic``)."""
    replays = {m.key: replay_as_traffic(m.own, m.start_utc_s, m.result.simulator_states) for m in members}
    return {m.key: make_window(m.scenario, traffic.with_flights(
                                   (m.own, *records, *(r for k, r in replays.items() if k != m.key))),
                               procedure_root=procedure_root, horizon_s=horizon_s)
            for m in members}


def free_from(found, window: Window) -> dict[str, float]:
    """MD10 for one aircraft (``loop.free_from``, by flight key): an aircraft in loss with it at its first check
    instant gets rows only from its first instant without one (UTC); its start state cannot move, so a row there
    would make the NLP infeasible."""
    first = float(found.times_s[0])
    times: dict[str, set[float]] = {}
    for c in found.conflicts:
        times.setdefault(window.recorded[c.other].flight_key, set()).add(float(c.t_s))
    return {other: window.t0_utc_s + next((float(t) for t in found.times_s if float(t) not in ts), float("inf"))
            for other, ts in times.items() if first in ts}


def _counted(found, window: Window, member: Member, members: dict[str, Member], free: dict[str, float]
             ) -> list[tuple[Conflict, str | None]]:
    """The losses ``member`` answers for and MD10 does not exclude (``free``: `free_from` of its first round), each
    with the flown aircraft it is with (None: a recorded one, or a flown one that is not yet commanded at that
    instant — its track there is its record, data)."""
    out = []
    for c in found.conflicts:
        other = window.recorded[c.other].flight_key
        t_utc = window.t0_utc_s + c.t_s
        if not c.responsible or t_utc < free.get(other, -float("inf")):
            continue
        partner = members.get(other)
        flown_then = partner is not None and t_utc >= partner.start_utc_s
        out.append((c, other if flown_then else None))
    return out


def _rowable(found: dict[str, list[tuple[Conflict, str | None]]], windows: dict[str, Window], *, margin: float
             ) -> dict[str, bool]:
    """Per aircraft, whether a row can change one of its counted losses (``found``: `_counted`'s): a pair with a flown
    aircraft always, a loss against data unless it is a release the record decided before the solve (`rows.row_spec`
    None, as M1's loop reads it)."""
    return {k: any(partner is not None or row_spec(c, windows[k], margin=margin) is not None for c, partner in v)
            for k, v in found.items()}


def _bracket_knots(member: Member) -> tuple[np.ndarray, int]:
    """The UTC times of ``member``'s knots in its last solution (its start, then its dense nodes) and the count."""
    t = member.start_utc_s + np.r_[0.0, member.solve.dense_times]
    return t, len(t)


def _to_frame(z_n, z_e, c_from, b_from, c_to, b_to):
    """A position ``(n, e)`` of one target frame in another (both equirectangular: ``phys = z·c + b``)."""
    return ((z_n * c_from[0] + b_from[0] - b_to[0]) / c_to[0], (z_e * c_from[1] + b_from[1] - b_to[1]) / c_to[1])


def _pair_rows(specs: list[PairSpec], built: dict[str, dict[str, Any]], members: dict[str, Member], aux: AuxVariables,
               *, row_window_s: float) -> list[tuple[Any, float, float]]:
    """The pair rows of ``specs`` on the symbols of the cluster's problems (``built[key]``: ``nodes``, ``times``,
    ``layout``, ``start``); ``aux`` makes the λ of the either rows. One node of ``a`` gets one row per family and
    partner: the largest bounds (an either row keeps the λ guess of its first spec)."""
    bounds: dict[tuple, tuple[float, float, float]] = {}
    out = []
    for spec in specs:
        a, b = members[spec.a], members[spec.b]
        if spec.family == LANDING_AFTER:
            land = lambda key: members[key].start_utc_s + built[key]["times"][-1]    # noqa: E731 — a one-line helper
            out.append((land(spec.a) - land(spec.b), spec.bound, ca.inf))
            continue
        t_a = a.start_utc_s + np.asarray(a.solve.dense_times)
        knot_t, _n = _bracket_knots(b)
        near = np.abs(t_a - spec.t_utc_s) <= row_window_s
        flying = (t_a >= knot_t[0]) & (t_a <= knot_t[-1])         # b in the air at that node (last solution)
        for k in np.flatnonzero(near & flying):
            key = (spec.family, spec.b, int(k), spec.a)
            horizontal, vertical, guess = bounds.get(key, (spec.bound, spec.vertical, spec.guess))
            bounds[key] = (max(horizontal, spec.bound), max(vertical, spec.vertical), guess)
    for (family, b_key, k, a_key), (horizontal, vertical, guess) in bounds.items():
        a, b, A, B = members[a_key], members[b_key], built[a_key], built[b_key]
        t_abs = a.start_utc_s + A["times"][k]                         # symbolic: a's node time, UTC
        knot_t, n_knots = _bracket_knots(b)
        last_t = a.start_utc_s + a.solve.dense_times[k]               # where that node was in the last solution
        m = min(int(np.searchsorted(knot_t, last_t, side="right")) - 1, n_knots - 2)   # last_t inside the knots
        # b's knots as symbols: the start state is a constant, the dense nodes are decision variables
        knot_times = [b.start_utc_s + (0.0 if j == 0 else B["times"][j - 1]) for j in (m, m + 1)]
        knot_pos = [B["start"] if j == 0 else B["nodes"][j - 1] for j in (m, m + 1)]
        w = (t_abs - knot_times[0]) / (knot_times[1] - knot_times[0])
        # (n, e, h) of b at t in b's frame, one component at a time (the start knot has 3 values, a node 9)
        p_b = [knot_pos[0][i] + w * (knot_pos[1][i] - knot_pos[0][i]) for i in range(3)]
        node = A["nodes"][k]
        n_b, e_b = _to_frame(p_b[0], p_b[1], B["layout"]["c"], B["layout"]["b"], A["layout"]["c"], A["layout"]["b"])
        gap2 = (node[0] - n_b) ** 2 + (node[1] - e_b) ** 2
        if family == HORIZONTAL:
            out.append((gap2, horizontal ** 2, ca.inf))
        else:
            out.append((either_row(gap2, node[2] - p_b[2], horizontal, vertical, aux.new(0.0, 1.0, guess)),
                        0.0, ca.inf))
    return out


def _pair_spec(c: Conflict, a: Member, b: Member, window: Window, *, margin: float) -> PairSpec:
    """A loss between two flown aircraft as a pair row (``rows.row_spec``'s families, both aircraft variable)."""
    t_utc = window.t0_utc_s + c.t_s
    if c.measure == rules.CLOCK_GAP:
        clock = window.rules.threshold_clock_m
        gap = (clock(a.scenario.source["runway"]) - clock(b.scenario.source["runway"])
               + c.required_m * (1.0 + margin)) / window.rules.speed_mps
        return PairSpec(LANDING_AFTER, t_utc, a.key, b.key, gap)
    spec = row_spec(c, window, margin=margin)                         # the family and bounds of the kind
    return PairSpec(spec.family, t_utc, a.key, b.key, spec.bound, spec.vertical, spec.guess)


def _clusters(keys: list[str], pairs: set[tuple[str, str]]) -> list[list[str]]:
    """Connected components of ``keys`` under ``pairs`` (union-find), each in ``keys``' order."""
    parent = {k: k for k in keys}

    def root(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]                             # path halving: the tree stays shallow
            k = parent[k]
        return k
    for a, b in pairs:
        parent[root(a)] = root(b)
    groups: dict[str, list[str]] = {}
    for k in keys:
        groups.setdefault(root(k), []).append(k)
    return list(groups.values())


@dataclass
class ClusterProblem:
    """The joint NLP of a cluster (``build_cluster``), not solved: casadi's ``{f, x, g}``, the bounds, the warm start,
    and per aircraft its problem and optimizer (to take its part of a solution back)."""

    nlp: dict[str, Any]
    lbx: list
    ubx: list
    lbg: list
    ubg: list
    x0: np.ndarray
    problems: list
    optimizers: list
    pair_rows: int                  # the number of pair rows (the last rows of ``g``)


def build_cluster(cluster: list[Member], recorded_rows: dict[str, Any], pair_specs: list[PairSpec],
                  members: dict[str, Member], *, row_window_s: float, max_duration: float,
                  solve_options: dict[str, Any]) -> ClusterProblem:
    """One NLP for ``cluster``: each aircraft's free-time problem on its IAF (with its rows against data,
    ``recorded_rows[key]``: an ``extra_rows`` callback), the pair rows between them, the sum of the objectives; the
    warm start is the last solutions."""
    built: dict[str, dict[str, Any]] = {}
    problems, optimizers = [], []
    for m in cluster:
        optimizer = ss.iaf_optimizer(m.solve.pc, m.target, m.aircraft, m.min_speed_ms, **solve_options)
        seen: dict[str, Any] = {}

        def capture(nodes, times, aux, own_rows=recorded_rows.get(m.key), seen=seen):
            """``extra_rows``: keep the symbols for the pair rows, and add this aircraft's own rows against data.
            (The defaults bind this loop's values; a closure would see the last loop's.)"""
            seen["nodes"], seen["times"] = nodes, times
            return own_rows(nodes, times, aux) if own_rows is not None else []
        problem = optimizer.free_time_problem(m.scenario.initial, m.target, max_duration, extra_rows=capture)
        trajectory = len(problem.x0) - problem.layout["n_aux"]
        if trajectory != len(m.solve.decision_vector):
            raise ValueError(f"{m.key}: its last solution has {len(m.solve.decision_vector)} variables, its joint "
                             f"problem {trajectory}: not the same layout")
        start = np.array([np.radians(m.scenario.initial.latitude), np.radians(m.scenario.initial.longitude),
                          m.scenario.initial.altitude])
        c, b = problem.layout["c"], problem.layout["b"]
        built[m.key] = {**seen, "layout": problem.layout,
                        "start": ca.DM([(start[0] - b[0]) / c[0], (start[1] - b[1]) / c[1], start[2]])}
        problems.append(problem)
        optimizers.append(optimizer)
    pair_aux = AuxVariables()
    rows = _pair_rows(pair_specs, built, members, pair_aux, row_window_s=row_window_s)
    # the joint problem: the aircraft's variables one after the other (each with its own aux variables), the λ of
    # the pair rows; the aircraft's rows, then the pair rows
    g = [p.nlp["g"] for p in problems] + [r[0] for r in rows]
    return ClusterProblem(
        nlp={"f": sum(p.nlp["f"] for p in problems),
             "x": ca.vertcat(*[p.nlp["x"] for p in problems], *pair_aux.symbols), "g": ca.vertcat(*g)},
        lbx=[v for p in problems for v in p.lbw] + pair_aux.lb, ubx=[v for p in problems for v in p.ubw] + pair_aux.ub,
        lbg=[v for p in problems for v in p.lbg] + [r[1] for r in rows],
        ubg=[v for p in problems for v in p.ubg] + [float(r[2]) for r in rows],
        x0=np.array([v for m, p in zip(cluster, problems) for v in warm_x0(m.solve.decision_vector, p.x0, p.layout)]
                    + pair_aux.guess),
        problems=problems, optimizers=optimizers, pair_rows=len(rows))


def solve_cluster(cluster: list[Member], recorded_rows: dict[str, Any], pair_specs: list[PairSpec],
                  members: dict[str, Member], *, row_window_s: float, max_duration: float,
                  solve_options: dict[str, Any]) -> list[ss.IafSolve]:
    """``build_cluster``, solved. Returns each aircraft's new solve, in ``cluster``'s order."""
    joint = build_cluster(cluster, recorded_rows, pair_specs, members, row_window_s=row_window_s,
                          max_duration=max_duration, solve_options=solve_options)
    solver = _components.make_nlp_solver(joint.nlp, solve_options["verbose"],
                                         solve_options["max_iterations"])
    sol = solver(x0=joint.x0, lbx=joint.lbx, ubx=joint.ubx, lbg=joint.lbg, ubg=joint.ubg)
    if not solver.stats()["success"]:
        raise ValueError(f"joint solve of {len(cluster)} aircraft failed: {solver.stats().get('return_status')}")
    x, out, at = np.array(sol["x"]).reshape(-1), [], 0
    for m, problem, optimizer in zip(cluster, joint.problems, joint.optimizers):
        size = len(problem.x0)
        out.append(ss.iaf_solve_of(optimizer.take_solution(x[at:at + size], problem), m.solve.pc, m.scenario.initial))
        at += size
    return out


def repair_jointly(members: list[Member], records: tuple[RecordedFlight, ...], traffic: Traffic, *, procedure_root,
                   settings: LoopSettings, max_duration: float, rollout_dt_s: float, solve_options: dict[str, Any]
                   ) -> dict[str, Any]:
    """M3 on a window's flown aircraft (module docstring). ``members`` change in place: each keeps the solve of the
    round with the fewest counted loss instants (MD14). Returns the window's joint summary."""
    started_wall, started_cpu = time.perf_counter(), time.process_time()
    by_key = {m.key: m for m in members}
    rowed, rounds = _Rowed(), []
    best: tuple[int, int, dict[str, tuple]] | None = None             # (counted instants, round, the members' state)
    outcome = None
    while True:
        windows = windows_of(members, records, traffic, procedure_root=procedure_root, horizon_s=max_duration)
        judged = {m.key: check(windows[m.key], FlownTrack.from_samples(m.result.simulator_states),
                               step_s=settings.step_s) for m in members}
        if not rounds:                                                # MD10 is decided on the first round
            free = {k: free_from(judged[k], windows[k]) for k in judged}
        found = {k: _counted(judged[k], windows[k], by_key[k], by_key, free[k]) for k in judged}
        counted = {k: len({c.t_s for c, _ in v}) for k, v in found.items()}
        total = sum(counted.values())
        rounds.append({"counted_loss_instants": counted,
                       "flight_time_s": {m.key: m.result.final_time_s for m in members}})
        if best is None or total < best[0]:
            best = (total, len(rounds) - 1, {m.key: (m.solve, m.result) for m in members})
        if total == 0:
            outcome = SEPARATED_BY_SEQUENCE if len(rounds) == 1 else SEPARATED
            break
        rowable = _rowable(found, windows, margin=settings.margin)
        if not any(rowable.values()):
            outcome = DECIDED_BEFORE_SOLVE
            break
        if len(rounds) > settings.max_rounds:
            outcome = UNRESOLVED
            break
        _gather(found, windows, rowed)
        active = sorted({k for key in [*rowed.recorded, *rowed.pairs] for k in (key[0], key[1]) if k in by_key})
        pairs = {(key[0], key[1]) for key in rowed.pairs}
        clusters = [c for c in _clusters(active, pairs) if any(rowable[k] for k in c)]
        rounds[-1]["clusters"] = clusters
        errors = []
        for cluster in clusters:
            took = time.perf_counter()
            try:
                solves = solve_cluster([by_key[k] for k in cluster],
                                       _recorded_rows(cluster, windows, rowed, by_key, settings),
                                       _pair_specs(cluster, windows, rowed, by_key, settings), by_key,
                                       row_window_s=settings.row_window_s, max_duration=max_duration,
                                       solve_options=solve_options)
                # every record first (the rollout can refuse one): the members change only when all are made
                results = [ss.iaf_result(solve, by_key[k].scenario, by_key[k].aircraft, target=by_key[k].target,
                                         candidates=by_key[k].candidates, rollout_dt_s=rollout_dt_s,
                                         selection="shortestPath")      # the IAF of the sequential pass, kept
                           for k, solve in zip(cluster, solves)]
            except ValueError as exc:
                errors.append({"cluster": cluster, "error": str(exc).partition("\n")[0][:200],
                               "wall_s": round(time.perf_counter() - took, 3)})
                continue
            for k, solve, result in zip(cluster, solves, results):
                by_key[k].solve, by_key[k].result = solve, result
            rounds[-1].setdefault("solves", []).append({"cluster": cluster,
                                                        "wall_s": round(time.perf_counter() - took, 3)})
        if errors:
            rounds[-1]["errors"] = errors
        if len(errors) == len(clusters):
            outcome = SOLVE_FAILED
            break
    _total, kept_round, kept = best
    for m in members:
        m.solve, m.result = kept[m.key]
    return {"schema": JOINT_SCHEMA, "outcome": outcome, "kept_round": kept_round, "rounds": rounds,
            "starts_in_loss": {k: {o: (t if t != float("inf") else None) for o, t in v.items()}
                               for k, v in free.items() if v},
            "windowWallS": round(time.perf_counter() - started_wall, 3),
            "windowCpuS": round(time.process_time() - started_cpu, 3)}


def _gather(found: dict[str, list[tuple[Conflict, str | None]]], windows: dict[str, Window], rowed: _Rowed) -> None:
    """Add this round's counted losses to the rows of the window (keyed by aircraft, other, instant and kind; a loss
    seen again doubles its margin)."""
    for key, losses in found.items():
        window = windows[key]
        for c, partner in losses:
            other = window.recorded[c.other].flight_key
            at = (key, other, round(window.t0_utc_s + c.t_s, 3), c.kind)
            if at in rowed.recorded or at in rowed.pairs:
                rowed.doublings[at] = rowed.doublings.get(at, 0) + 1
            else:
                rowed.doublings[at] = 0
                if partner is None:
                    rowed.recorded[at] = c
                else:
                    rowed.pairs[at] = c


def _recorded_rows(cluster: list[str], windows: dict[str, Window], rowed: _Rowed, members: dict[str, Member],
                   settings: LoopSettings) -> dict[str, Any]:
    """Each cluster aircraft's rows against data (M1's ``rows.extra_rows``), from the losses gathered so far; the
    nodes that get them are chosen on its last solution's node times (from its start, the window's t0)."""
    out = {}
    for key in cluster:
        window = windows[key]
        specs: list[RowSpec] = []
        index = {f.flight_key: i for i, f in enumerate(window.recorded)}
        for at, c in rowed.recorded.items():
            if at[0] != key or at[1] not in index:                    # an aircraft no longer near this window
                continue
            # this round's window lists the other aircraft at its own place: the loss is re-pointed there
            c = replace(c, other=index[at[1]])
            spec = row_spec(c, window, margin=settings.margin * 2 ** rowed.doublings[at])
            if spec is not None:                                      # None: a release decided before the solve
                specs.append(spec)
        if specs:
            out[key] = extra_rows(specs, window, members[key].solve.dense_times, row_window_s=settings.row_window_s)
    return out


def _pair_specs(cluster: list[str], windows: dict[str, Window], rowed: _Rowed, members: dict[str, Member],
                settings: LoopSettings) -> list[PairSpec]:
    """The pair rows of the cluster, from the losses between its aircraft gathered so far."""
    inside = set(cluster)
    out = []
    for at, c in rowed.pairs.items():
        a, b = at[0], at[1]
        if a not in inside or b not in inside:
            continue
        out.append(_pair_spec(c, members[a], members[b], windows[a],
                              margin=settings.margin * 2 ** rowed.doublings[at]))
    return out
