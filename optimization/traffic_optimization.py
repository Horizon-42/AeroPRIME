"""Multi-aircraft batches in the shared traffic windows (multi-aircraft design §5.4, §5.6, §9).

    ./py -m optimization.traffic_optimization windows \
        --windows <stage D campaign>/round_0/round.json --instructions <the campaign's instruction artefact> \
        --split train --interval-s 4 --per-group 2 --seed 11 --airports KSJC --output-dir <scratch> --jobs 2
    ./py -m optimization.traffic_optimization fixed --joint \
        --fixed-windows <a fixed set of the train, select or val days>/real.json --output-dir <new> --jobs 3
    OMP_NUM_THREADS=1 nice -n 19 ./py -m optimization.traffic_optimization read \
        --windows <a fixed set of the val days> --list real \
        --recipe docs/paper_materials/results/optimizer/recipe_traffic_windows_it1000.json --out <new> --jobs 3

Every window is the shared window layer's (`traffic_windows`; architecture plan step 4.5b): rebuilt from its record on
the instruction artefact it was drawn on, and flown as `traffic.layer_window` makes it (each commanded aircraft from its
own start, the recorded traffic the window's scene; the split is read once, in this process).

* **WINDOWS** — a stage D round's records (``--instructions``: the campaign's artefact), a seeded sample of its real
  windows (`sample_windows`), each rebuilt as the round drew it (`fixed_sets.rebuilt_as_drawn`), each flown as a block
  in slot order and judged on its Δ grid.
* **FIXED** — every window of a fixed window set (``traffic_windows.record.read_fixed_windows``: its artefact, split, Δ
  and kinds its own), rebuilt (`fixed_sets.rebuilt`) and flown as WINDOWS flies them, each into its own directory
  (`fixed_window_dir`) marked done when written (`FIXED_DONE_FILE`, last); the run's settings in `FIXED_RUN_FILE` at
  its start. A run stopped at any time is resumed by the same command: the windows done are kept, a window cut off is
  flown again whole, and other settings are refused. ``summary.json`` and its readout (`FIXED_READOUT_FILE`) are
  written when every window is done. A set of the test days is refused: the READ mode reads it, with ``--test``.
* **READ** — a fixed set's list read by a recipe (`traffic.test_read`, `_run_read`), the windows flown as FIXED flies
  them into ``<out>/run``. A list of the test days only with ``--test`` (C32), once a recipe: the read claimed in the
  test artefact's ledger (`labeller.test_reads`) before the first window, the claim spent once the readout is written
  (architecture plan step 4.5d; it was the learning runner ``optimizer_windows``, archived).

Each scenario is built as the constrained batch builds it (runway-threshold target, shortest IAF). Every solved one
gets the usual ``*_states.json`` + ``*_eval.json`` (the record of its last successful solve, so ``evaluation`` grades
it unchanged) and a ``*_traffic.json`` sidecar (``traffic.TRAFFIC_RECORD_SCHEMA``); each worker gets only the
aircraft that can share its window.

M1 (a seeded sample of an airport's arrivals, each flown alone in the recorded traffic) and M2 (every arrival landing
inside a block, scheduled and flown in slot order) are archived (the thesis repository,
architecture plan step 4.5a); their readouts were deleted 2026-11-20 (architecture review §5).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import import_roots  # noqa: E402

import_roots.install()

from flight_scenarios import FlightScenario  # noqa: E402
from optimization.collocation.optimizer import DEFAULT_N_SEGMENTS, DEFAULT_N_SEG_PER_PHASE  # noqa: E402
from optimization.optimization_run_config import DEFAULT_MAX_DURATION_S, DEFAULT_ROLLOUT_DT_S, build_optimization_config  # noqa: E402
from optimization.scenario_batch import (  # noqa: E402
    _clear_stale_records,
    limit_solver_threads,
    resolve_jobs,
    write_failed_record,
    write_solved_record,
)
from optimization.scenario_solve import DEFAULT_FITTING, DEFAULT_MAX_ITERATIONS, DEFAULT_PROCEDURE_ROOT  # noqa: E402
from optimization.traffic import WINDOWS_JOINT_MODE, WINDOWS_SEQ_MODE  # noqa: E402
from optimization.traffic import BLOCK_RECORD_SCHEMA  # noqa: E402
from optimization.traffic.block import fly_block, judge_block, no_phase, no_progress  # noqa: E402
from optimization.traffic.joint import members_of, repair_jointly  # noqa: E402
from optimization.traffic.layer_window import optimizer_window, runway_targets  # noqa: E402
from optimization.traffic.loop import LoopSettings, failed_sidecar  # noqa: E402
from optimization.traffic.readout import fixed_readout  # noqa: E402
from optimization.traffic.scene import Traffic  # noqa: E402
from traffic_windows.fixed_sets import SplitWindows, rebuilt, rebuilt_as_drawn, split_windows  # noqa: E402
from traffic_windows.kind_names import REAL  # noqa: E402
from traffic_windows.record import WindowRecord, read_fixed_windows, read_round_windows  # noqa: E402
from traffic_windows.traffic_levels import (ARRIVALS, ARRIVALS_ONLY, JUDGE_HELP, JUDGES_ABOVE_ARRIVALS, LEVELS,  # noqa: E402
                                            RecordedTraffic, set_traffic)
from traffic_windows.traffic_levels import FIELD as RECORDED_TRAFFIC  # noqa: E402
from optimization.traffic.test_read import LISTS, TEST_READ_SCHEMA, checked_set, read_recipe, reader  # noqa: E402
from labeller.test_reads import claim_test_read, spend_test_read  # noqa: E402
from data_roots import git_state, repo_path, repo_relative, this_checkout  # noqa: E402
from io_utils import utc_now, write_json_atomic  # noqa: E402

from optimization.traffic import TRAFFIC_SUFFIX  # noqa: E402
#: A window's commanded aircraft that stayed records for want of a flight model: none since the windows come from the
#: window layer (rule 1 admits only a flight with one; a build that fails is refused by name, `traffic.layer_window`).
#: Written so that the readout (`traffic.readout.block_counts`) reads every run's blocks alike.
NO_DYNAMICS_SKIPPED = {"skipped_no_dynamics": 0, "no_dynamics": []}


def worker_params(*, procedure_root: str | Path, settings: LoopSettings, max_duration: float, rollout_dt_s: float,
                  max_iterations: int, joint: bool = False) -> dict[str, Any]:
    """What a worker needs to fly one window. ``joint``:
    after the sequential pass, M3 (``traffic.joint``; the windows mode's ``--joint``)."""
    return {"procedure_root": procedure_root, "settings": asdict(settings), "max_duration": max_duration,
            "rollout_dt_s": rollout_dt_s, "solve_options": {"verbose": False, "max_iterations": max_iterations},
            "joint": joint}


def run_optimization_config(*, max_duration_s: float, rollout_dt_s: float, max_iterations: int) -> dict[str, Any]:
    """The solver recipe stamped into every record and ``summary.json`` of a traffic run."""
    return build_optimization_config(
        constrained_iaf=True, fitting=DEFAULT_FITTING, n_segments=DEFAULT_N_SEGMENTS,
        n_seg_per_phase=DEFAULT_N_SEG_PER_PHASE, state_substeps=None, max_duration_s=max_duration_s,
        rollout_dt_s=rollout_dt_s, max_iterations=max_iterations, iaf_selection="shortest")


def _fly_one_block(payload: tuple[str, list[FlightScenario], Traffic, dict[str, Any]],
                   on_progress: Callable[[int, int, str], None] = no_progress,
                   on_phase: Callable[[str], None] = no_phase):
    """Process-pool worker: one block (``traffic.block.fly_block``); results as picklable dicts. A block
    that raises is returned as its error, with a failed record for each of its aircraft, so one block never
    ends the run and never leaves the roster. ``on_progress`` and ``on_phase`` are ``fly_block``'s (the interactive
    job passes them; a pool cannot carry a callable, the batch does not)."""
    label, scenarios, traffic, params = payload
    try:
        flown, summary = fly_block(scenarios, traffic, procedure_root=params["procedure_root"],
                                   settings=LoopSettings(**params["settings"]), max_duration=params["max_duration"],
                                   rollout_dt_s=params["rollout_dt_s"], solve_options=params["solve_options"],
                                   on_progress=on_progress, on_phase=on_phase)
    except Exception as exc:  # noqa: BLE001 — batch tool: one failed block is recorded, the others go on
        error = f"{type(exc).__name__}: {str(exc).partition(chr(10))[0][:200]}"
        failed = f"block failed: {error}"
        return label, [(s, {"sidecar": failed_sidecar(s.source["flight_key"], failed, None)}, None, failed)
                       for s in scenarios], {   # the shape of fly_block's summary
            "aircraft": len(scenarios), "scheduled": 0, "eta_failed": 0, "slot_failed": 0,
            "schedule_speed_mps": None, "slots": [], "outcomes": {s.source["flight_key"]: failed for s in scenarios},
            "final_losses": {}, "error": error}
    if params["joint"]:
        # M3 after the sequential pass: the flown aircraft re-solved together where they conflict (traffic.joint)
        members, others = members_of(flown, traffic, procedure_root=params["procedure_root"])
        try:
            summary["joint"] = repair_jointly(
                members, others, traffic, procedure_root=params["procedure_root"],
                settings=LoopSettings(**params["settings"]), max_duration=params["max_duration"],
                rollout_dt_s=params["rollout_dt_s"], solve_options=params["solve_options"])
            kept = {m.key: m for m in members}
            joint = [replace(f, result=kept[f.scenario.source["flight_key"]].result) if f.result is not None else f
                     for f in flown]
            # the block judged again on the records written; the sequential pass's numbers keep their own names
            final = judge_block([(f.scenario, f.result) for f in joint if f.result is not None], traffic,
                                procedure_root=params["procedure_root"], step_s=params["settings"]["step_s"],
                                max_duration=params["max_duration"])
            flown = joint                                     # only now: a judge that raises leaves the sequential ones
            summary["sequential_final_losses"], summary["final_losses"] = summary["final_losses"], final
            for f in (f for f in flown if f.result is not None):
                key = f.scenario.source["flight_key"]
                f.sidecar["block_final_sequential"], f.sidecar["block_final"] = f.sidecar["block_final"], final[key]
        except Exception as exc:  # noqa: BLE001 — batch tool: the sequential records stay, the error is stated
            summary["joint"] = {"error": f"{type(exc).__name__}: {str(exc).partition(chr(10))[0][:200]}"}
        for f in flown:
            if f.result is not None:
                f.sidecar["joint"] = {k: v for k, v in summary["joint"].items() if k != "rounds"}
    out = []
    for f in flown:
        if f.result is None:
            out.append((f.scenario, {"sidecar": f.sidecar}, None, f.error))
            continue
        record = f.result.to_dict()
        record["sidecar"] = f.sidecar
        out.append((f.scenario, record, f.result.shipped_evaluation(), None))
    return label, out, summary


def write_block(out: Path, flown: list, config: dict[str, Any]) -> list[dict[str, Any]]:
    """The records of one block (a failed aircraft: an eval record with no states) and their summary rows."""
    rows = []
    for index, (scenario, record, evaluation, error) in enumerate(flown):
        if error is not None:
            rows.append(write_failed_record(out, scenario, index, error, record, optimization_config=config,
                                            references_dir=None, sidecar_suffix=TRAFFIC_SUFFIX))
            continue
        rows.append(write_solved_record(out, scenario, index, record, evaluation, optimization_config=config,
                                        references_dir=None, sidecar_suffix=TRAFFIC_SUFFIX)[1])
    return rows


def write_blocks_summary(out: Path, config: dict[str, Any], rows: dict[str, list[dict[str, Any]]],
                         blocks: dict[str, dict[str, Any]], *, mode: str) -> list[dict[str, Any]]:
    """``summary.json`` of a run of blocks (M2, or the two-tier windows flown in slot order): the rows of every block
    (by label) and each block's schedule and final check."""
    results = [row for label in sorted(rows) for row in rows[label]]
    (out / "summary.json").write_text(json.dumps({
        "mode": mode, "optimization_config": config, "total": len(results),
        "solved": sum(r["status"] == "solved" for r in results),
        "failed": sum(r["status"] != "solved" for r in results), "results": results,
        "blocks": [blocks[label] for label in sorted(blocks)]}, indent=1), encoding="utf-8")
    return results


def windows_traffic_config(settings: LoopSettings, windows: Path, split: str, interval_s: float, selection: dict[str, Any],
                           *, joint: bool) -> dict[str, Any]:
    """``optimization_config["traffic"]`` of a run of two-tier windows: where the windows came from, their split and
    grid, which of them were flown, and whether M3 ran after the sequential pass (``joint``)."""
    return {"schema": BLOCK_RECORD_SCHEMA, **asdict(settings), "joint": joint, "selection": {
        "windows": str(windows), "split": split, "interval_s": interval_s, **selection}}


def sample_windows(records: list[WindowRecord], *, per_group: int, seed: int) -> list[WindowRecord]:
    """A seeded sample of the REAL windows: at most ``per_group`` of each airport and span, and no flight commanded
    in two of them (so their records can share one output directory; stage D's batches keep the same rule). The
    windows are taken in one seeded permutation, each kept when its group is short and its flights are all new."""
    order = [r for r in records if r.kind == REAL]
    random.Random(seed).shuffle(order)
    taken: list[WindowRecord] = []
    used: set[str] = set()
    count: dict[tuple[str, float], int] = {}
    for record in order:
        group = (record.airport, record.span_s)
        if count.get(group, 0) >= per_group or used & set(record.commanded):
            continue
        taken.append(record)
        used |= set(record.commanded)
        count[group] = count.get(group, 0) + 1
    return sorted(taken, key=lambda r: (r.airport, r.span_s, r.row0_s))


def layer_split(instructions: Path, split: str, interval_s: float, procedure_root: str | Path,
                traffic: RecordedTraffic = ARRIVALS_ONLY) -> tuple[SplitWindows, dict[str, dict[str, dict]]]:
    """The split ``split`` of the instruction artefact ``instructions`` as the window layer rebuilds its windows
    (`traffic_windows.fixed_sets.split_windows`), with the kinds of recorded aircraft ``traffic`` (a fixed set's level,
    `traffic_levels.set_traffic`; design `recorded_traffic_kinds.md` S7: a departure or other track is traffic, no
    landing slot), and each airport's runway targets (`traffic.layer_window`)."""
    split_of, _anchors, _spec, geometries = split_windows(instructions, split, interval_s, Path(procedure_root),
                                                          traffic)
    return split_of, {code: runway_targets(geometry) for code, geometry in geometries.items()}


def _run_windows(args, settings: LoopSettings, config: dict[str, Any]) -> None:
    """The two-tier windows of ``--windows`` (a stage D round's records), a seeded sample, each rebuilt by the window
    layer on ``--instructions`` as the round drew it (`fixed_sets.rebuilt_as_drawn`) and flown as a block in slot order
    (``traffic.block.fly_block`` on `traffic.layer_window`'s scene)."""
    out = Path(args.output_dir)
    records = [r for r in read_round_windows(args.windows) if not args.airports or r.airport in args.airports]
    if args.spans_s:
        records = [r for r in records if r.span_s in args.spans_s]
    sample = sample_windows(records, per_group=args.per_group, seed=args.seed)
    traffic = RecordedTraffic.of(config["traffic"]["selection"][RECORDED_TRAFFIC])
    split, targets = layer_split(args.instructions, args.split, args.interval_s, args.procedure_root, traffic)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").unlink(missing_ok=True)              # written last: never a stale one beside new records
    _clear_stale_records(out, sidecar_suffix=TRAFFIC_SUFFIX)
    rows, blocks, payloads, windows = {}, {}, [], {}
    limit_solver_threads()
    for record in sample:
        window = optimizer_window(rebuilt_as_drawn(split, record.to_json()), split.signals, targets[record.airport],
                                  step_s=split.step_s, horizon_s=args.max_duration)
        windows[window.label] = window
        payloads.append((window.label, list(window.scenarios), window.traffic, worker_params(
            procedure_root=args.procedure_root, settings=settings, max_duration=args.max_duration,
            rollout_dt_s=args.rollout_dt, max_iterations=args.max_iterations, joint=args.joint)))
    del split                                   # the split's scenes: not held while the workers fly
    with ProcessPoolExecutor(max_workers=resolve_jobs(args.jobs, len(payloads))) as pool:
        for future in as_completed([pool.submit(_fly_one_block, payload) for payload in payloads]):
            label, flown, summary = future.result()
            rows[label] = write_block(out, flown, config)
            blocks[label] = {"label": label, "window": windows[label].record.to_json(), **summary,
                             **NO_DYNAMICS_SKIPPED}
            print(f"{'✗' if 'error' in summary else '✓'} {label}: {summary['scheduled']}/{summary['aircraft']} "
                  f"scheduled", flush=True)
    results = write_blocks_summary(out, config, rows, blocks, mode=WINDOWS_JOINT_MODE if args.joint else WINDOWS_SEQ_MODE)
    print(f"✓ {len(blocks)} window(s), {len(results)} record(s) -> {out}")


#: A fixed run's settings (written at its start, compared on a resume) and the mark of a window done (written last).
FIXED_RUN_FILE, FIXED_DONE_FILE = "run.json", "window.json"
#: A fixed run's readout (`traffic.readout.fixed_readout`), written last.
FIXED_READOUT_FILE = "readout.json"


def fixed_window_dir(out: Path, place: int) -> Path:
    """Where a fixed run writes the window at ``place`` of its set: its records and its `FIXED_DONE_FILE`."""
    return out / "windows" / f"{place:04d}"


def fixed_traffic_config(settings: LoopSettings, windows_file: Path, header: dict[str, Any], *,
                         joint: bool) -> dict[str, Any]:
    """``optimization_config["traffic"]`` of a fixed run: the set's file and its sha256, what built it (its list, split,
    Δ, artefact and seed) and whether M3 ran after the sequential pass."""
    return {"schema": BLOCK_RECORD_SCHEMA, **asdict(settings), "joint": joint, "selection": {
        "fixed_windows": str(windows_file), "sha256": hashlib.sha256(windows_file.read_bytes()).hexdigest(),
        **{key: header[key] for key in ("list", "split", "row_interval_s", "instructions", "seed")}}}


def fixed_done(out: Path, places: list[int]) -> set[int]:
    """The places of the windows a fixed run in ``out`` has done."""
    return {place for place in places if (fixed_window_dir(out, place) / FIXED_DONE_FILE).exists()}


def _bounded(pool: ProcessPoolExecutor, jobs, limit: int, handle: Callable[[Any, Any], None]) -> None:
    """Submit ``jobs`` (``(tag, function, payload)``, built lazily) to ``pool``, at most ``limit`` waiting at a time,
    and ``handle(tag, future)`` each as it ends: the payloads of a long run are never all held at once."""
    pending: dict = {}
    for tag, function, payload in jobs:
        pending[pool.submit(function, payload)] = tag
        while len(pending) >= limit:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                handle(pending.pop(future), future)
    for future in as_completed(list(pending)):
        handle(pending.pop(future), future)


def _run_fixed(args, settings: LoopSettings, config: dict[str, Any], header: dict[str, Any],
               items: list[tuple[int, Any]]) -> None:
    """Every window of a fixed set (module docstring), resumed where a run in ``--output-dir`` stopped."""
    out = Path(args.output_dir)
    run_file = out / FIXED_RUN_FILE
    if run_file.exists():
        if json.loads(run_file.read_text(encoding="utf-8")) != config:
            raise SystemExit(f"{out} holds a run of other settings or another set ({run_file}); a resume is the same run")
    elif out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty and holds no {FIXED_RUN_FILE}: a fixed run starts in a new directory")
    else:
        out.mkdir(parents=True, exist_ok=True)
        run_file.write_text(json.dumps(config, indent=1), encoding="utf-8")
    done = fixed_done(out, [place for place, _ in items])
    print(f"{len(done)} of {len(items)} windows done; {len(items) - len(done)} to fly", flush=True)
    todo = [(place, r) for place, r in items if place not in done]
    limit_solver_threads()
    if todo:
        instructions = this_checkout(header["instructions"])          # recorded perhaps in another checkout
        if not instructions.is_dir():
            raise SystemExit(f"the set's instruction artefact {instructions} is not here: the windows are rebuilt on it")
        split, targets = layer_split(instructions, header["split"], float(header["row_interval_s"]),
                                     args.procedure_root, set_traffic(header))
        params = worker_params(procedure_root=args.procedure_root, settings=settings, max_duration=args.max_duration,
                               rollout_dt_s=args.rollout_dt, max_iterations=args.max_iterations, joint=args.joint)
        windows: dict[int, Any] = {}

        def jobs():
            for place, record in todo:
                shutil.rmtree(fixed_window_dir(out, place), ignore_errors=True)   # cut off by a stop: flown again
                window = optimizer_window(rebuilt(split, record.to_json()), split.signals, targets[record.airport],
                                          step_s=split.step_s, horizon_s=args.max_duration)
                windows[place] = window
                yield place, _fly_one_block, (window.label, list(window.scenarios), window.traffic, params)

        def handle(place: int, future) -> None:
            _label, flown, summary = future.result()
            window = windows.pop(place)
            directory = fixed_window_dir(out, place)
            directory.mkdir(parents=True)
            rows = write_block(directory, flown, config)
            mark = directory / f"{FIXED_DONE_FILE}.tmp"
            mark.write_text(json.dumps({
                "place": place, "label": window.label, "window": window.record.to_json(), **summary,
                **NO_DYNAMICS_SKIPPED, "results": rows}, indent=1), encoding="utf-8")
            mark.rename(directory / FIXED_DONE_FILE)              # the done mark is whole, or not there
            done.add(place)
            print(f"{'✗' if 'error' in summary else '✓'} {place:04d} {window.record.kind} {window.label}: "
                  f"{summary['scheduled']}/{summary['aircraft']} scheduled ({len(done)}/{len(items)})", flush=True)

        with ProcessPoolExecutor(max_workers=resolve_jobs(args.jobs, len(todo))) as pool:
            _bounded(pool, jobs(), 2 * resolve_jobs(args.jobs, len(todo)), handle)
    windows_done = [json.loads((fixed_window_dir(out, place) / FIXED_DONE_FILE).read_text(encoding="utf-8"))
                    for place, _ in items]
    (out / "summary.json").write_text(json.dumps({
        "mode": WINDOWS_JOINT_MODE if args.joint else WINDOWS_SEQ_MODE, "optimization_config": config,
        "fixed_windows": len(items), "windows": windows_done}, indent=1), encoding="utf-8")
    (out / FIXED_READOUT_FILE).write_text(json.dumps(fixed_readout(out), indent=1), encoding="utf-8")
    print(f"✓ {len(items)} window(s) -> {out}", flush=True)


def _run_read(args) -> None:
    """The read of a fixed set's list by a recipe (`traffic.test_read`): from a clean tree, its ``config.json`` first,
    a read of the test days (``--test``) claimed in the test artefact's ledger (`labeller.test_reads`), every window
    flown as the fixed mode flies it into ``<out>/run``, the claim spent once the readout is written. A stopped read is
    resumed by the same command (``--jobs`` may differ); another recipe or list in the same directory is refused."""
    directory, recipe_path, out = (repo_path(p) for p in (args.windows, args.recipe, args.out))
    recipe = read_recipe(recipe_path)
    windows, header = checked_set(directory, args.list, test=args.test)
    git = git_state()
    if git["dirty"]:
        raise SystemExit("the tree has uncommitted changes; a read is run from a commit")
    instructions = this_checkout(header["instructions"])
    config = {"schema": TEST_READ_SCHEMA, "windows": repo_relative(windows), "list": args.list,
              "recipe": repo_relative(recipe_path), "recipe_values": recipe, "instructions": repo_relative(instructions)}
    config_file = out / "config.json"
    if config_file.exists():
        stored = json.loads(config_file.read_text(encoding="utf-8"))
        if {k: v for k, v in stored.items() if k not in ("written_utc", "git", "jobs")} != config:
            raise SystemExit(f"{out} holds another read ({config_file}); a resume is the same command")
    elif out.exists():
        raise SystemExit(f"{out} exists and holds no config.json: a read starts in a new directory")
    claim = claim_test_read(instructions, recipe_path, reader(args.list), out,
                            {"windows": repo_relative(windows), "list": args.list, "recipe": recipe}) \
        if args.test else None
    if not config_file.exists():
        out.mkdir(parents=True)
        write_json_atomic(config_file, {**config, "jobs": args.jobs, "written_utc": utc_now(), "git": git})
    print(f"optimizer read: the {args.list} list ({windows}) into {out}, {args.jobs} processes", flush=True)
    settings = LoopSettings(step_s=float(header["row_interval_s"]), row_window_s=recipe["row_window_s"],
                            margin=recipe["margin"], max_rounds=recipe["max_rounds"])
    config_run = run_optimization_config(max_duration_s=recipe["max_duration_s"], rollout_dt_s=recipe["rollout_dt_s"],
                                         max_iterations=recipe["max_iterations"])
    # the set's file resolved, as the fixed mode records it: a resume from another checkout is the same run
    config_run["traffic"] = fixed_traffic_config(settings, windows.resolve(), header, joint=recipe["joint"])
    run_args = argparse.Namespace(output_dir=str(out / "run"), procedure_root=str(DEFAULT_PROCEDURE_ROOT),
                                  jobs=args.jobs, max_duration=recipe["max_duration_s"],
                                  rollout_dt=recipe["rollout_dt_s"], max_iterations=recipe["max_iterations"],
                                  joint=recipe["joint"])
    _run_fixed(run_args, settings, config_run, header, read_fixed_windows(windows)[1])
    if not (out / "run" / FIXED_READOUT_FILE).exists():
        raise SystemExit(f"the run ended without its readout {out / 'run' / FIXED_READOUT_FILE}: the read is not done")
    if claim is not None:
        spend_test_read(claim)
    print(json.dumps({"out": str(out), "readout": str(out / "run" / FIXED_READOUT_FILE)}), flush=True)


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output-dir", required=True)
    common.add_argument("--procedure-root", default=str(DEFAULT_PROCEDURE_ROOT))
    common.add_argument("--jobs", type=int, default=0, help="worker processes (0 = half the cores)")
    common.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    common.add_argument("--max-duration", type=float, default=DEFAULT_MAX_DURATION_S)
    common.add_argument("--rollout-dt", type=float, default=DEFAULT_ROLLOUT_DT_S)
    defaults = LoopSettings()
    common.add_argument("--step-s", type=float, default=None,
                        help="the judge's check step, s: the windows' Δ (given only to be checked against it)")
    common.add_argument("--row-window-s", type=float, default=defaults.row_window_s)
    common.add_argument("--margin", type=float, default=defaults.margin)
    common.add_argument("--max-rounds", type=int, default=defaults.max_rounds)
    parser = argparse.ArgumentParser(description="Multi-aircraft optimization in recorded traffic")
    modes = parser.add_subparsers(dest="mode", required=True)
    windows = modes.add_parser("windows", parents=[common],
                               help="the two-tier model's windows (a stage D round), each flown in slot order")
    windows.add_argument("--windows", required=True, type=Path, help="a stage D round record (round_<r>/round.json)")
    windows.add_argument("--instructions", required=True, type=Path,
                         help="the instruction artefact the round's campaign read (the window layer rebuilds on it)")
    windows.add_argument("--split", required=True, choices=("train", "select", "val"),
                         help="the split the windows were drawn from (the layer rebuilds them on it)")
    windows.add_argument("--interval-s", type=float, required=True, help="the windows' row interval Δ (stage D: 4)")
    windows.add_argument("--recorded-traffic", choices=LEVELS, default=ARRIVALS,
                         help="the kinds of recorded aircraft of the round's campaign (traffic_windows.traffic_levels; "
                              "default arrivals, every campaign's before it)")
    windows.add_argument("--recorded-traffic-artefact", type=Path,
                         help="above arrivals: the recorded-traffic artefact of --instructions (C41)")
    windows.add_argument("--judge-contract", choices=JUDGES_ABOVE_ARRIVALS, help=JUDGE_HELP)
    windows.add_argument("--per-group", type=int, required=True, help="windows of each airport and span (a sample)")
    windows.add_argument("--seed", type=int, required=True)
    windows.add_argument("--airports", nargs="*", default=[], help="only these airports (default: every one)")
    windows.add_argument("--spans-s", nargs="*", type=float, default=[], help="only these spans L (default: every one)")
    windows.add_argument("--joint", action="store_true",
                         help="after the sequential pass, re-solve conflicting flown aircraft together (M3)")
    fixed = modes.add_parser("fixed", parents=[common], help="every window of a fixed window set, resumable")
    fixed.add_argument("--fixed-windows", required=True, type=Path,
                       help="a fixed set's real.json or augmented.json (of the train, select or val days)")
    fixed.add_argument("--joint", action="store_true",
                       help="after the sequential pass, re-solve conflicting flown aircraft together (M3)")
    read = modes.add_parser("read", help="a fixed set's list read by a recipe; a list of the test days only with --test "
                                         "(once a recipe: claimed and spent in the test artefact's ledger)")
    read.add_argument("--windows", type=Path, required=True, help="a fixed window set's directory (fixed_windows)")
    read.add_argument("--list", choices=LISTS, required=True, help="which list of the set")
    read.add_argument("--test", action="store_true",
                      help="read a list of the test days (once a recipe); without it a test list is refused")
    read.add_argument("--recipe", type=Path, required=True, help="the optimizer's settings (traffic.test_read)")
    read.add_argument("--out", type=Path, required=True, help="a new directory, or this read's to resume")
    read.add_argument("--jobs", type=int, required=True, help="solver processes, one thread each")
    args = parser.parse_args()

    if args.mode == "read":
        _run_read(args)
        return
    if args.mode == "fixed":
        header, items = read_fixed_windows(args.fixed_windows)
        interval = float(header["row_interval_s"])
        if header["split"] == "test":
            parser.error(f"{args.fixed_windows} is a set of the test days: the read mode reads it with --test (once a "
                         f"recipe)")
        if args.step_s is not None and args.step_s != interval:
            parser.error(f"the windows are judged on their own grid: --step-s {args.step_s:g} is not Δ {interval:g}")
        settings = LoopSettings(step_s=interval, row_window_s=args.row_window_s, margin=args.margin,
                                max_rounds=args.max_rounds)
        config = run_optimization_config(max_duration_s=args.max_duration, rollout_dt_s=args.rollout_dt,
                                         max_iterations=args.max_iterations)
        config["traffic"] = fixed_traffic_config(settings, args.fixed_windows.resolve(), header, joint=args.joint)
        _run_fixed(args, settings, config, header, items)
        return
    if args.step_s is not None and args.step_s != args.interval_s:
        parser.error(f"the windows are judged on their own grid: --step-s {args.step_s:g} is not Δ {args.interval_s:g}")
    settings = LoopSettings(step_s=args.interval_s, row_window_s=args.row_window_s, margin=args.margin,
                            max_rounds=args.max_rounds)
    config = run_optimization_config(max_duration_s=args.max_duration, rollout_dt_s=args.rollout_dt,
                                     max_iterations=args.max_iterations)
    traffic = RecordedTraffic(args.recorded_traffic, None if args.recorded_traffic_artefact is None
                              else repo_relative(args.recorded_traffic_artefact.resolve()), args.judge_contract)
    config["traffic"] = windows_traffic_config(settings, args.windows, args.split, args.interval_s, {
        "instructions": str(args.instructions), "per_group": args.per_group, "seed": args.seed,
        "airports": args.airports, "spans_s": args.spans_s, RECORDED_TRAFFIC: traffic.record()},
        joint=args.joint)
    _run_windows(args, settings, config)


if __name__ == "__main__":
    main()
