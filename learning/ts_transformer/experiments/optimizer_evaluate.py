"""Fly the trajectory optimizer to the runway threshold from the flights of a two-tier free-generation readout and judge
it as the two-tier model is judged (the user, 2026-11-08: the paper's "Optimization" row).

The flights, their starts and their time limits are the readout's (``--like``: a `prior_free_generation` directory), as
`baseline_evaluate` takes them: every flight it read, from its first predicted step. The start state is the closed-loop
sentence's state at that step (the observed position; track, ground speed and vertical rate by the executor spec's start
rule), the state every model starts from; the mass and the airframe are the flight scenario's, the target the threshold of the
flight's landed runway (the optimizer is told the runway, as the baselines are).

One solve a flight (`scenario_solve.optimize_scenario_shortest_iaf`, the recipe ``--recipe``: the constrained solve
through the procedure of the landed runway, the shortest feasible IAF path; the Solve view's single-aircraft optimizer
alone), its open-loop replay on the executor's plant (`casadi_lag_dynamics`, ``rollout_dt_s`` steps, flown on to the
threshold plane). A flight without a flight model or without a solution is not flown: its outcome is ``no_dynamics`` or
``no_solution`` (not landed; counted in every share). The replay becomes the executor's states on the 2 s rows from the
start (`track_rows`: each row interpolated between the replay's samples, the heading unwrapped; the rows end at the
first row at or after the replay's last sample, which is carried on in a straight line at its velocity, under 2 s), the
load factor its actuator's, cut at the flight's time limit, and judged as a baseline's track is
(`judge.outcome_of_track`: the executor's events, R the landed runway, G false) with no wind (a replay that ends
before the limit with no event of the judge — short of the threshold plane, or across it outside the landing screen:
``replay_ended``, not landed; the judge alone would read its end as a timeout): the optimizer flies its plant in still air, as the two-tier executor does, so its speed is an airspeed (the user, 2026-11-07, for the two-tier
model). Its separation from the recorded traffic is judged as a baseline's (`track_judge.separation_loss`); a
flight not flown has none, so the summary's ``flown`` block gives the separation share over the flown flights too. Each
row carries its solve's wall and CPU seconds, and a flight not flown the message why (``reason``: the solver's, or the missing flight model's).

Solves run in ``--processes`` processes; run it with ``OMP_NUM_THREADS=1`` (one solver thread a process) under
``nice -n 19`` beside a campaign.

A val readout is read only when the prior's written claim of its val read names it (D85); a test readout is read once,
claimed in the test artefact's ledger (`labeller.test_reads`) with the recipe as the model, never a smoke.

Writes into ``--out`` (new) what `baseline_evaluate` writes, in its format (`track_end_readout` reads both):
``config.json``, ``rows.jsonl``, ``summary.json``, ``records/`` and ``records/evaluation_report.json`` (the evaluation
package on the records, no wind; the summary's ``evaluation_agreement`` lists the flights whose verdicts differ).

    OMP_NUM_THREADS=1 nice -n 19 python learning/run_ts.py optimizer_evaluate --recipe <recipe.json> --like <free generation dir> \
        --out <new dir> --processes 4
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from aerodynamic_model.common import GeodeticState
from geokit import compass_bearing_to_math_enu_rad
from ts_transformer.autopilot import replay
from labeller.flights import rebuild_series
from executor.frame import ALT, LAT, LON
from landing_judge import LANDED, TIMEOUT, outcome_of_track
from ts_transformer.autopilot.start import Start
from ts_transformer.campaign.baseline_records import OPTIMIZER_READOUT_SCHEMA as READOUT_SCHEMA, build_record, tally
from track_judge import NO_DYNAMICS, NO_SOLUTION, REPLAY_ENDED, Judged, separation_loss, track_rows
from ts_transformer.campaign.executor_records import write_batch
from ts_transformer.campaign.free_generation import read_sentences
from labeller.test_reads import claim_test_read, spend_test_read
from ts_transformer.campaign.wind_regrade import row0_utc_s
from aerodynamic_model.coordinate_frames import CoordinateFrame
from labeller.artefact import closed_loop_sentences
from labeller.faults import faulty_flights
from io_utils import utc_now, write_json_atomic
from traffic_windows.runways import airport_separation
from traffic_windows.scene import scenes_of
from ts_transformer.prior import training_files as files
from ts_transformer.published_records import HORIZON_TO_THRESHOLD, PREDICTION_OPTIMIZER
from ts_transformer.prior.checkpoint import CLAIM_SPENT_BY, holds_written_claim, written_claim
from labeller.procedure import airport_finals
from ts_transformer.prior.selection import side
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative, this_checkout
from traffic_scene.grid import interval_rows
import import_roots
from data_roots import repo_path

#: The record's ``source.predictionOutput`` and ``horizonMode``.
PREDICTION_OUTPUT = PREDICTION_OPTIMIZER
HORIZON_MODE = HORIZON_TO_THRESHOLD
#: The recipe's fields: every keyword the solve takes, and the replay's step.
RECIPE_FIELDS = ("fitting", "n_seg_per_phase", "state_substeps", "max_iterations", "max_duration_s", "rollout_dt_s")
#: Where the optimizer's modules import from (not on this package's path: `scenario_solve`).
OPTIMIZER_PATHS = (REPO_ROOT / "optimization",)


def _optimizer_import(name: str, paths: tuple[Path, ...] = OPTIMIZER_PATHS) -> Any:
    """The optimizer's module ``name`` (``paths`` put on the path first)."""
    for path in paths:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return __import__(name)


def read_recipe(path: Path) -> dict[str, Any]:
    """The recipe ``path``: exactly `RECIPE_FIELDS`, each of its kind (a fitting the optimizer knows; whole numbers; a
    positive duration and step), refused otherwise — before any read, so a wrong recipe never reads as no solution."""
    recipe = json.loads(path.read_text(encoding="utf-8"))
    if sorted(recipe) != sorted(RECIPE_FIELDS):
        raise SystemExit(f"{path}: a recipe holds exactly {list(RECIPE_FIELDS)}, got {sorted(recipe)}")
    schemes = _optimizer_import("optimization_run_config").FITTING_SCHEMES

    def whole(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    def positive(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
    wrong = [name for name, ok in (
        ("fitting", recipe["fitting"] in schemes), ("n_seg_per_phase", whole(recipe["n_seg_per_phase"])),
        ("state_substeps", recipe["state_substeps"] is None or whole(recipe["state_substeps"])),
        ("max_iterations", whole(recipe["max_iterations"])), ("max_duration_s", positive(recipe["max_duration_s"])),
        ("rollout_dt_s", positive(recipe["rollout_dt_s"]))) if not ok]
    if wrong:
        raise SystemExit(f"{path}: {wrong} not of their kind (fitting one of {sorted(schemes)}, whole numbers > 0, "
                         f"state_substeps null or whole, durations > 0): {recipe}")
    return recipe


def start_state(row: np.ndarray, frame: CoordinateFrame, mass_kg: float) -> GeodeticState:
    """The geodetic state of a stored state row ``row`` (`autopilot.start.state_rows`: east, north, height MSL, compass
    track, ground speed, vertical rate) of ``frame``, of mass ``mass_kg``."""
    lat, lon = frame.latlon_from_horizontal(float(row[0]), float(row[1]))
    ground, vertical = float(row[4]), float(row[5])
    return GeodeticState(latitude=float(lat), longitude=float(lon), altitude=float(row[2]),
                         V=math.hypot(ground, vertical), psi=compass_bearing_to_math_enu_rad(math.radians(row[3])),
                         gamma=math.atan2(vertical, ground), m=mass_kg)


def _solve(job: tuple[int, Any, dict[str, Any]]) -> dict[str, Any]:
    """One flight's solve in a worker process: its ``index``, ``failure`` (an outcome, or "" when flown), ``reason``
    (the message of a failure: the solver's, or the missing flight model's; else None), ``wall_s`` and ``cpu_s``, and the replay's ``samples`` [T, 8] and
    ``load`` factors [T] (None when not flown)."""
    index, scenario, recipe = job
    ss = _optimizer_import("scenario_solve")
    from flight_scenarios.scenario import NoAircraftDynamics

    wall, cpu = time.perf_counter(), time.process_time()
    out = {"index": index, "failure": "", "reason": None, "samples": None, "load": None}
    try:
        scenario.dynamics("the optimizer")
        result = ss.optimize_scenario_shortest_iaf(
            scenario, procedure_root=ss.DEFAULT_PROCEDURE_ROOT, max_duration=recipe["max_duration_s"],
            rollout_dt_s=recipe["rollout_dt_s"], fitting=recipe["fitting"], state_substeps=recipe["state_substeps"],
            n_seg_per_phase=recipe["n_seg_per_phase"], max_iterations=recipe["max_iterations"], verbose=False)
    except NoAircraftDynamics as exc:
        out.update(failure=NO_DYNAMICS, reason=str(exc))
    except ValueError as exc:                  # every IAF failed (`IafSearchFailed` lists each one's error), or no path
        out.update(failure=NO_SOLUTION, reason=str(exc))
    else:
        out["samples"] = np.array([[s.t, s.lat, s.lon, s.alt, s.V, s.psi, s.gamma, s.m]
                                   for s in result.simulator_states])
        out["load"] = np.array([c["load_factor"] for c in result.evaluation["controls"]])
    return {**out, "wall_s": time.perf_counter() - wall, "cpu_s": time.process_time() - cpu}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--recipe", type=Path, required=True, help="the solve's settings (RECIPE_FIELDS)")
    parser.add_argument("--like", type=Path, required=True, help="a prior_free_generation directory")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--processes", type=int, required=True, help="solver processes, one thread each")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    recipe_path, like, out = (repo_path(p) for p in (args.recipe, args.like, args.out))
    if out.exists():
        raise SystemExit(f"{out} exists; an optimizer readout is written once, into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        raise SystemExit("the tree has uncommitted changes; an optimizer readout is run from a commit")
    if not (like / CLAIM_SPENT_BY).exists():
        raise SystemExit(f"{like} holds no {CLAIM_SPENT_BY}: only a written readout gives the flights")
    readout, stored = read_sentences(like)
    readout = {**readout, **{key: str(this_checkout(readout[key])) for key in ("instructions", "executor", "prior")}}
    if readout["smoke"] and not args.smoke:
        raise SystemExit(f"{like} is a smoke readout: only a --smoke run is made from it")
    split = readout["split"]
    if split in ("val", "test") and args.smoke:
        raise SystemExit(f"{like} is a {split} readout: a smoke reads no {split} day")
    prior_dir = Path(readout["prior"])
    if split == "val" and not holds_written_claim(prior_dir, files.CLAIM_READER, like):
        raise SystemExit(f"{like}: a readout of the val days that {prior_dir}'s written claim of its val read does not "
                         f"name ({written_claim(prior_dir, files.CLAIM_READER)}) (D85)")
    run(recipe_path, Path(readout["instructions"]), Path(readout["executor"]), split, float(readout["row_interval_s"]),
        readout["selection"], sorted({item.index for item in stored}), out, processes=args.processes, git=git, smoke=args.smoke,
        like=repo_relative(like))
    return 0


def run(recipe_path: Path, instructions: Path, executor: Path, split: str, interval: float, selection: str,
        order: list[int], out: Path, *, processes: int, git: dict, smoke: bool, like: str) -> dict:
    """Fly the optimizer by the recipe ``recipe_path`` from the start of each of the flights ``order`` (their places
    in ``split``'s signals) of the artefact ``instructions`` at the row interval ``interval``,
    the time limits by the executor spec ``executor``; judge, record and write into ``out`` (module docstring)."""
    recipe = read_recipe(recipe_path)
    test_claim = None
    if split == "test":
        test_claim = claim_test_read(instructions, recipe_path, "optimizer_evaluate", out,
                                     {"like": like, "recipe": recipe})
    start = Start(instructions, split, interval, executor)
    params, spec, signals, geometries = start.params, start.words.spec, start.signals, start.geometries
    sentences = closed_loop_sentences(instructions, split, interval, spec)
    series = dict(zip(order, rebuild_series(instructions, [signals[i] for i in order])))
    every = interval_rows(interval, spec.step_s)

    jobs, anchors, limits = [], {}, {}
    for i in order:
        anchor = start.start_row_of(sentences[i], 0)
        rows = sentences[i].rows
        prefix = int(np.flatnonzero(rows.on_interval)[rows.start])
        if rows.first_row + prefix != anchor:
            raise ValueError(f"flight {i}: the readout's start row {rows.first_row + prefix} is not the start {anchor}")
        scenario = series[i].scenario
        initial = start_state(rows.states[prefix], geometries[signals[i].airport].frame, scenario.initial.m)
        jobs.append((i, dataclasses.replace(scenario, initial=initial), recipe))
        anchors[i] = anchor
        limits[i] = int(replay.time_limit_s(int(start.lengths[i]), anchor, params, spec.step_s) // spec.step_s)
    print(f"optimizer: {len(jobs)} {split} flights in {processes} processes", flush=True)
    solved = {}
    with get_context("spawn").Pool(processes) as pool:
        for done, answer in enumerate(pool.imap_unordered(_solve, jobs), 1):
            solved[answer["index"]] = answer
            if done % 10 == 0 or done == len(jobs):
                flown = [a for a in solved.values() if not a["failure"]]
                print(f"optimizer: {done}/{len(jobs)} solved ({len(flown)} with a solution; mean CPU "
                      f"{np.mean([a['cpu_s'] for a in solved.values()]):.1f} s a flight)", flush=True)

    faulty = faulty_flights(instructions, split)
    scenes = scenes_of(signals, instructions, split, spec, interval, geometries)
    separations = {code: airport_separation(g) for code, g in geometries.items()}
    finals = {code: airport_finals(g) for code, g in geometries.items()}
    rows_out, records, metrics, sides = [], [], [], {}
    for i in order:
        flight, sentence = signals[i], sentences[i]
        geometry, runway = geometries[flight.airport], sentence.withheld.runway_index
        answer = solved[i]
        sides[i] = side(selection, sentence.withheld.outcome, i in faulty)
        row = {"index": i, "dataset_id": flight.dataset_id, "flight_key": series[i].scenario.source["flight_key"],
               "airport": flight.airport, "stratum": sentence.withheld.stratum, "side": sides[i],
               "limit_rows": limits[i], "recorded": False, "separation": None, "ade_m": None, "fde_m": None,
               "reason": answer["reason"], "solve_wall_s": answer["wall_s"], "solve_cpu_s": answer["cpu_s"]}
        if answer["failure"]:
            rows_out.append({**row, "outcome": answer["failure"], "end_row": 0, "crossing": None})
            continue
        states, load_factor = track_rows(answer["samples"], answer["load"], spec.step_s, limits[i])
        outcome, end_row, crossing = outcome_of_track(states, load_factor, spec.step_s, runway, geometry, spec,
                                                      replay.flown_typecode(series[i]), None)
        if outcome == TIMEOUT and end_row < limits[i]:
            outcome = REPLAY_ENDED
        judged = Judged(outcome, end_row, crossing, states[: end_row + 1], load_factor[: end_row + 1])
        east, north = geometry.frame.horizontal_from_latlon(states[:, LAT], states[:, LON])
        track = np.column_stack([east, north, states[:, ALT]])
        lost = separation_loss(track, end_row, flight.dataset_id, runway, row0_utc_s(flight, sentence, every),
                               scenes[flight.airport], separations[flight.airport], finals[flight.airport], every,
                               spec.step_s, landed=outcome == LANDED)
        record, metric = build_record(series[i], judged, anchor=anchors[i], index=i, predictor="optimizer",
                                      split=split, row_s=spec.step_s, prediction_output=PREDICTION_OUTPUT,
                                      horizon_mode=HORIZON_MODE)
        records.append(record)
        metrics.append(metric)
        rows_out.append({**row, "outcome": outcome, "end_row": end_row, "crossing": crossing, "recorded": True,
                         "separation": lost, "ade_m": metric["ade_m"], "fde_m": metric["fde_m"]})

    out.mkdir(parents=True)
    write_batch(records, output_dir=out / "records",
                config_dict={"model": "optimizer", "horizon_mode": HORIZON_MODE, "prediction_output": PREDICTION_OUTPUT,
                             "recipe": recipe},
                flight_metrics=metrics, checkpoint=str(recipe_path), split=split, extra_summary={})
    report = out / "records" / "evaluation_report.json"
    subprocess.run([sys.executable, "-m", "evaluation", "--input", str(out / "records"), "--output", str(report)],
                   cwd=REPO_ROOT, env=import_roots.child_env(), check=True)
    graded = {r["flight_key"]: r["verdict"] for r in json.loads(report.read_text(encoding="utf-8"))["trajectories"]}
    differ = sorted(r["flight_key"] for r in rows_out
                    if r["recorded"] and (r["outcome"] == "landed") != (graded[r["flight_key"]] == "pass"))
    summary = {**tally(rows_out, sides), "evaluation_agreement": {
        "rule": "a recorded flight's judge outcome landed ⇔ its record's evaluation verdict pass (both without wind)",
        "recorded": sum(r["recorded"] for r in rows_out), "differ": differ}}
    flown = [r for r in rows_out if r["recorded"]]
    summary["flown"] = {
        "rule": "the flights the optimizer flew (not no_dynamics, not no_solution): a flight not flown has no separation "
                "to lose, so the tally's separation share over every flight counts it as kept",
        "flights": len(flown), "separation_lost": sum(r["separation"] is not None for r in flown),
        "separation_lost_share": (sum(r["separation"] is not None for r in flown) / len(flown)) if flown else None,
        "solve_cpu_s_mean": float(np.mean([r["solve_cpu_s"] for r in flown])) if flown else None}
    summary["solve_cpu_s_mean_every_flight"] = float(np.mean([r["solve_cpu_s"] for r in rows_out]))
    write_json_atomic(out / "config.json", {
        "schema": READOUT_SCHEMA, "written_utc": utc_now(), "recipe": repo_relative(recipe_path), "recipe_values": recipe,
        "model": "optimizer", "like": like, "instructions": repo_relative(instructions),
        "executor": repo_relative(executor), "split": split, "row_interval_s": interval, "selection": selection,
        "flights": len(order), "processes": processes, "git": git, "smoke": smoke,
        "rule": "one constrained solve a flight (the landed runway's procedure, the shortest feasible IAF path) from "
                "the closed-loop sentence's state at the first predicted step, its replay on the executor's plant on the 2 s rows (interpolated; the "
                "last sample carried on in a straight line to the next row), cut at the time limit; judged by the "
                "executor's events, R the landed runway, G false, no wind; no flight model or no solution: not flown "
                "(no_dynamics, no_solution); a replay ending before the limit with no event: replay_ended; separation from the recorded traffic at each Δ step as stage C judges "
                "a commanded aircraft"})
    with open(out / "rows.jsonl", "w", encoding="utf-8") as handle:
        for r in rows_out:
            handle.write(json.dumps(r) + "\n")
    write_json_atomic(out / "summary.json", summary)
    if test_claim is not None:
        spend_test_read(test_claim)
    print(json.dumps({"out": str(out), "flights": len(rows_out), "evaluation_differs": len(differ), **{
        side_name: cells["all"]["all"]["landed_share"] for side_name, cells in summary.items()
        if side_name not in ("evaluation_agreement", "flown", "solve_cpu_s_mean_every_flight")}}))
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
