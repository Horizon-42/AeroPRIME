"""M2: a block of arrivals — a landing schedule, then each aircraft flown to its slot, in slot order (design §5.6).

1. ETA: each aircraft's free-time solve without traffic (the shortest feasible IAF): its threshold time.
2. Schedule: first come first served by ETA, each on its recorded runway, placed at the earliest time the
   FAA minima allow (``runway_schedule.earliest_time``) against the slots already placed AND the recorded
   landings of every arrival outside the scheduled set (they are frozen: they fly their records). The
   minima are timed at ONE speed for the block — the slowest target speed of its aircraft
   (``faa_separation`` takes one; the slowest gives the longest time minima). A slot is a controlled time of
   arrival (CTA); "slot order" is this placement order.
3. Slot order: each aircraft flies to its CTA — a fixed-time solve, warm-started from its ETA solve on the same
   IAF — through the M1 loop. Its traffic: the replays of the aircraft before it and the records of every
   arrival outside the scheduled set; an aircraft whose slot solve fails flies its record for the ones after
   it. An aircraft never sees the ones after it. A CTA beyond ``max_duration`` is refused.
4. The block is judged once more, each flown aircraft against all the others: the losses it answers for,
   the losses with it that it does not answer for, and the background near it.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import scenario_solve as ss
from flight_scenarios import FlightScenario
from trajectory_data_process.harvest.utc import parse_iso_utc_s

from . import rules
from .check import Check, FlownTrack, Window, check, make_window
from .loop import BaselineFailed, LoopSettings, failed_sidecar, fly_in_traffic
from .scene import RecordedFlight, Traffic

def no_progress(done: int, total: int, flight_key: str) -> None:
    """The default ``on_progress`` of :func:`fly_block`: nobody is watching."""


def no_phase(phase: str) -> None:
    """The default ``on_phase`` of :func:`fly_block`: nobody is watching."""


#: The schema of an M2 sidecar: the M1 sidecar (``loop.TRAFFIC_RECORD_SCHEMA``) plus ``slot`` and
#: ``block_final``.
BLOCK_RECORD_SCHEMA = "optimization-traffic-block-v6"      # v6: established on the course outside the FAF (D279, 2026-11-07)


@dataclass(frozen=True)
class Flown:
    """One aircraft of a block after its slot solve; when it failed, ``result`` and ``solve`` are None and
    ``sidecar`` is its failed sidecar (``loop.failed_sidecar``: the reason and the solves it timed). ``solve`` is the
    kept solve of a flown aircraft (``ss.IafSolve``: the warm start of a joint re-solve, ``traffic.joint``)."""

    scenario: FlightScenario
    result: Any
    sidecar: dict[str, Any] | None
    error: str | None
    solve: Any


#: What a block is doing, in plain words (the Solve view's progress shows them as they are): the ETA solves, the
#: schedule, then ``phase_flying`` per slot.
PHASE_ETA = "earliest arrival of each aircraft"
PHASE_SCHEDULE = "schedule"


def phase_flying(k: int, n: int) -> str:
    """The aircraft being optimized: the ``k``-th of ``n`` slots, in slot order."""
    return f"optimizing {k} of {n}"


def replay_as_traffic(own: RecordedFlight, t0_utc_s: float, samples) -> RecordedFlight:
    """An optimized aircraft's replay as traffic for the aircraft after it (its record's identity and type). Before
    its start ``t0_utc_s`` it flies its record: an aircraft commanded from later than its entry (a two-tier window's
    joining or taken-over aircraft, ``traffic.layer_window``) is in the air before it is commanded. From its start its
    runway (the scenario's, its landed one) is in force and it does not go around, as the judge flies it."""
    before = own.t_utc_s < t0_utc_s
    kept = int(before.sum())                    # its record's samples before its start come first
    # ``np.r_[a, b]`` joins arrays end to end (numpy's index-trick form of ``np.concatenate``)
    return RecordedFlight(own.flight_key, own.runway, own.typecode,
                          np.r_[own.t_utc_s[before], t0_utc_s + np.array([s.t for s in samples])],
                          np.r_[own.lat_deg[before], [s.lat for s in samples]],
                          np.r_[own.lon_deg[before], [s.lon for s in samples]],
                          np.r_[own.alt_m[before], [s.alt for s in samples]],
                          own.runway_in_force[:kept] + (own.runway,) * len(samples),
                          np.r_[own.go_around[before], np.zeros(len(samples), dtype=bool)])


def _t0(scenario: FlightScenario) -> float:
    return parse_iso_utc_s(scenario.source["entry_time_utc"])


def place(arrivals: list, frozen: list, rule_set) -> list:
    """One runway per arrival, with ``frozen`` slots placed first: each arrival, first come first served
    (``runway_schedule.fcfs_by_eta``), at the earliest time every minimum allows against everything placed before
    it (``runway_schedule.earliest_time``)."""
    timeline = sorted(frozen, key=lambda s: (rule_set.approach_s(s), s.key))
    slots = []
    for arrival in rules.fcfs_by_eta(arrivals, 1.0):
        (runway, eta), = arrival.etas.items()
        slot = rules.Slot(arrival.key, runway, rules.earliest_time(timeline, runway, arrival.category, eta, rule_set),
                          eta, arrival.category)
        slots.append(slot)
        bisect.insort(timeline, slot, key=lambda s: (rule_set.approach_s(s), s.key))
    return slots


def block_checks(flown: list[tuple[FlightScenario, Any]], traffic: Traffic, *, procedure_root: str | Path,
                 step_s: float, max_duration: float) -> dict[str, tuple[Window, Check]]:
    """Each flown aircraft (``(scenario, record)``) checked against the replays of the others and the records of every
    aircraft not flown: its window and its check, by flight key."""
    replays = {s.source["flight_key"]: replay_as_traffic(traffic.flight(s.source["flight_key"]), _t0(s),
                                                         r.simulator_states) for s, r in flown}
    records = [f for f in traffic.flights if f.flight_key not in replays]
    checks = {}
    for scenario, result in flown:
        key = scenario.source["flight_key"]
        others = [r for k, r in replays.items() if k != key]
        window = make_window(scenario, Traffic(traffic.airport, (traffic.flight(key), *records, *others),
                                               traffic.runway_targets),
                             procedure_root=procedure_root, horizon_s=max_duration)
        checks[key] = window, check(window, FlownTrack.from_samples(result.simulator_states), step_s=step_s)
    return checks


def judge_block(flown: list[tuple[FlightScenario, Any]], traffic: Traffic, *, procedure_root: str | Path,
                step_s: float, max_duration: float) -> dict[str, dict[str, int]]:
    """:func:`block_checks` counted: the distinct loss instants each aircraft answers for, those it does not, and the
    background near it. M2's last check (``fly_block``), and again on M3's records (``traffic.joint``)."""
    final = {}
    for key, (_window, found) in block_checks(flown, traffic, procedure_root=procedure_root, step_s=step_s,
                                              max_duration=max_duration).items():
        # distinct loss instants, as every other loss count (the census, the loop's rounds)
        final[key] = {"answered": len({c.t_s for c in found.conflicts if c.responsible}),
                      "not_answered": len({c.t_s for c in found.conflicts if not c.responsible}),
                      "background": found.background}
    return final


def fly_block(
    scenarios: list[FlightScenario],
    traffic: Traffic,
    *,
    procedure_root: str | Path,
    settings: LoopSettings,
    max_duration: float,
    rollout_dt_s: float,
    solve_options: dict[str, Any],
    on_progress: Callable[[int, int, str], None] = no_progress,
    on_phase: Callable[[str], None] = no_phase,
) -> tuple[list[Flown], dict[str, Any]]:
    """The block flown (one entry per scenario, in slot order, then the ETA failures) and its summary.

    ``on_progress(done, total, flight_key)`` is called once per aircraft when its record is settled, with the
    aircraft's ``flight_key``: right after its ETA solve for one whose ETA solve fails, else right after its
    slot solve (in slot order). ``total`` is the number of scenarios, so the last call has ``done == total``.

    ``on_phase(phase)`` says what the block is doing (``PHASE_*``): the ETA solves, the schedule, then
    "optimizing k of n" before the k-th of the ``n`` slots is flown."""
    done, total = 0, len(scenarios)

    def settled(flight_key: str) -> None:
        nonlocal done
        done += 1
        on_progress(done, total, flight_key)

    on_phase(PHASE_ETA)
    etas, eta_solves, eta_errors, eta_timed = {}, {}, {}, {}       # eta_timed: each aircraft's timed ETA solves
    for s in scenarios:
        key = s.source["flight_key"]
        try:
            target, paths, aircraft, vmin = ss.iaf_setup(s, procedure_root)
        except ValueError as exc:
            eta_errors[key], eta_timed[key] = str(exc).partition("\n")[0], []
            settled(key)
            continue
        try:
            best = ss.shortest_iaf_solve(s, target, paths, aircraft, vmin, kind="eta", max_duration=max_duration,
                                         **solve_options)
        except ss.IafSearchFailed as exc:
            eta_errors[key], eta_timed[key] = str(exc).partition("\n")[0], [a.to_json() for a in exc.attempts]
            settled(key)
            continue
        except ValueError as exc:              # before any solve (the paths' ordering)
            eta_errors[key], eta_timed[key] = str(exc).partition("\n")[0], []
            settled(key)
            continue
        etas[key], eta_solves[key] = _t0(s) + best.final_time, best
        eta_timed[key] = [a.to_json() for a in best.attempts]
    by_key = {s.source["flight_key"]: s for s in scenarios}
    records = [f for f in traffic.flights if f.flight_key not in etas]
    flown: list[Flown] = []
    slots = []
    on_phase(PHASE_SCHEDULE)
    speed = min((by_key[k].target.V for k in etas), default=None)
    if speed is not None:
        rule_set = rules.separation(traffic.runway_targets, speed)
        arrivals = [rules.Arrival(k, {by_key[k].source["runway"]: eta}, {by_key[k].source["runway"]: 0.0},
                                  rules.category(traffic.flight(k).typecode)) for k, eta in etas.items()]
        frozen = [rules.Slot(f.flight_key, f.runway, f.end_utc_s, f.end_utc_s, rules.category(f.typecode))
                  for f in records]
        slots = place(arrivals, frozen, rule_set)

    replays: list[RecordedFlight] = []
    for k, slot in enumerate(slots, start=1):
        on_phase(phase_flying(k, len(slots)))
        s, own = by_key[slot.key], traffic.flight(slot.key)
        duration = slot.time_s - _t0(s)
        try:
            if duration > max_duration:
                raise BaselineFailed(f"CTA {duration:.0f} s after the start, beyond max_duration {max_duration:.0f} s",
                                     solves=[])
            result, sidecar, solve = fly_in_traffic(
                s, Traffic(traffic.airport, (own, *records, *replays), traffic.runway_targets),
                procedure_root=procedure_root, settings=settings, max_duration=max_duration,
                rollout_dt_s=rollout_dt_s, solve_options=solve_options,
                fixed_duration_s=duration, warm=eta_solves[slot.key])
        except BaselineFailed as exc:
            records.append(own)                          # it flies its record for the aircraft after it
            reason = f"BaselineFailed: slot solve (delay {slot.delay_s:.1f} s): {exc}"
            flown.append(Flown(s, None, failed_sidecar(slot.key, reason, eta_timed[slot.key] + exc.solves), reason,
                               None))
            settled(slot.key)
            continue
        sidecar["schema"] = BLOCK_RECORD_SCHEMA
        sidecar["solves"] = eta_timed[slot.key] + sidecar["solves"]    # its ETA solves first
        sidecar["slot"] = {"eta_utc_s": slot.eta_s, "cta_utc_s": slot.time_s, "delay_s": slot.delay_s}
        replays.append(replay_as_traffic(own, _t0(s), result.simulator_states))
        flown.append(Flown(s, result, sidecar, None, solve))
        settled(slot.key)
    flown += [Flown(by_key[k], None, failed_sidecar(k, f"BaselineFailed: ETA solve: {e}", eta_timed[k]),
                    f"BaselineFailed: ETA solve: {e}", None) for k, e in eta_errors.items()]

    # the block once more: each flown aircraft against all the others (replays and records)
    final = judge_block([(f.scenario, f.result) for f in flown if f.result is not None], traffic,
                        procedure_root=procedure_root, step_s=settings.step_s, max_duration=max_duration)
    for f in (f for f in flown if f.result is not None):
        f.sidecar["block_final"] = final[f.scenario.source["flight_key"]]
    summary = {
        "aircraft": len(scenarios),
        "scheduled": len(slots),
        "eta_failed": len(eta_errors),
        "slot_failed": sum(1 for f in flown if f.error and f.error.startswith("BaselineFailed: slot")),
        "schedule_speed_mps": speed,
        "slots": [{"flight_key": sl.key, "runway": sl.runway, "eta_utc_s": sl.eta_s, "cta_utc_s": sl.time_s,
                   "delay_s": sl.delay_s} for sl in slots],
        "outcomes": {f.scenario.source["flight_key"]: (f.error if f.result is None else f.sidecar["outcome"]) for f in flown},
        "final_losses": final,
    }
    return flown, summary
