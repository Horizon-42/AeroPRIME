"""The records of a scenario batch: one ``*_states.json`` + ``*_eval.json`` pair per scenario (a failed one gets an
eval record with empty lists), the summary row, the stale sweep and the solver's thread limits. The record filenames
(:func:`scenario_filename` and its siblings) are defined here, once. (The process-pool driver ``run_batch`` of the
archived M1 batch was deleted 2026-11-20, architecture review §5.)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from flight_scenarios import FlightScenario, flight_key
from judge.record_files import (
    EVAL_SUFFIX as _EVAL_SUFFIX,
    OBSERVED_TRACK_SUFFIX,
    REFERENCE_EVAL_SUFFIX as _REFERENCE_EVAL_SUFFIX,
    STATES_SUFFIX as _STATES_SUFFIX,
    sidecar_filename,
    summary_row,
)
from judge.record_writer import failed_evaluation_record


def resolve_jobs(jobs: int, n_tasks: int) -> int:
    """Resolve the requested worker count (``0`` ⇒ auto = half the CPU cores).

    Auto leaves cores free for other work; capped at the number of scenarios so we
    never spawn idle workers.
    """
    workers = jobs if jobs and jobs > 0 else max(1, (os.cpu_count() or 2) // 2)
    return max(1, min(workers, n_tasks)) if n_tasks else 1


#: The thread-pool variables of the numeric libraries a solve loads (BLAS, OpenMP, numexpr, Accelerate).
SOLVER_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def limit_solver_threads() -> None:
    """Pin each worker's BLAS/OpenMP pools to one thread to avoid oversubscription.

    With ``spawn`` (the macOS default) child processes inherit ``os.environ``, so
    setting these BEFORE the pool is created makes every worker import numpy / casadi
    single-threaded. Without it, N worker processes would each spin up a full BLAS
    thread pool and fight over the cores — *slowing* the batch down instead of
    speeding it up. ``setdefault`` respects any value the caller already exported.
    """
    for var in SOLVER_THREAD_ENV:
        os.environ.setdefault(var, "1")


# The record-filename suffixes are single-sourced in judge.record_files (imported above)
# — shared with ts_transformer/inference/export.py, which writes the same directory shape.


def _clear_stale_records(out: Path, keep: set[str] | None = None, sidecar_suffix: str | None = None) -> None:
    """Delete leftover per-trajectory records from a previous batch in ``out``.

    A fresh batch writes one ``*_states.json`` + ``*_eval.json`` per CURRENT scenario;
    records from an earlier run over a DIFFERENT scenario set survive by filename and
    pollute everything that scans the directory (``./py -m evaluation`` once counted
    27 orphans into a KRDU report). The ``references/`` subdirectory is untouched —
    the CLI writes the reference records immediately before the batch.

    ``keep`` (the resume path) spares the named files. Orphan removal is what makes the
    directory a faithful image of the roster, so it happens either way — resume narrows
    WHICH files survive, it never turns the sweep off.
    """
    keep = keep or set()
    suffixes = (_STATES_SUFFIX, _EVAL_SUFFIX) + ((sidecar_suffix,) if sidecar_suffix else ())
    stale = [path for suffix in suffixes for path in sorted(out.glob(f"*{suffix}")) if path.name not in keep]
    for path in stale:
        path.unlink()
    if stale:
        print(f"… cleared {len(stale)} record file(s) from a previous batch in {out}")


def write_failed_record(
    out: Path, scenario: FlightScenario, index: int, error: str, result_dict: dict[str, Any] | None, *,
    optimization_config: dict[str, Any], references_dir: str | None, sidecar_suffix: str | None,
) -> dict[str, Any]:
    """An unsolved scenario's eval record (empty lists — how the evaluation computes the solve rate), and when
    ``sidecar_suffix`` its sidecar ``result_dict["sidecar"]`` (a traffic batch's failed sidecar: why, and the solves
    it timed); returns its summary row."""
    eval_name = eval_filename(scenario_filename(scenario, index))
    failed_record = failed_evaluation_record(
        scenario.initial, scenario.target, scenario.source, error, subject="optimized",
    )
    failed_record["optimization_config"] = optimization_config
    if references_dir:
        failed_record["reference_file"] = f"{references_dir}/{reference_filename(scenario_filename(scenario, index))}"
    if sidecar_suffix:                         # the sidecar first: a record never stands without it (resume checks)
        (out / sidecar_filename(scenario_filename(scenario, index), sidecar_suffix)).write_text(
            json.dumps(result_dict["sidecar"], separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (out / eval_name).write_text(json.dumps(failed_record, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return _summary_record(scenario, status="failed", states_file=None, eval_file=eval_name,
                           final_time_s=None, reason=error)


def write_solved_record(
    out: Path, scenario: FlightScenario, index: int, result_dict: dict[str, Any], eval_dict: dict[str, Any], *,
    optimization_config: dict[str, Any], references_dir: str | None, sidecar_suffix: str | None,
) -> tuple[Path, dict[str, Any]]:
    """A solved scenario's ``*_states.json`` + ``*_eval.json`` (+ the sidecar ``result_dict["sidecar"]``
    when ``sidecar_suffix``); returns the states path and the summary row."""
    name = scenario_filename(scenario, index)
    eval_name = eval_filename(name)
    path = out / name
    if sidecar_suffix:
        result_dict = dict(result_dict)
        (out / sidecar_filename(name, sidecar_suffix)).write_text(
            json.dumps(result_dict.pop("sidecar"), separators=(",", ":"), allow_nan=False), encoding="utf-8")
    path.write_text(json.dumps(result_dict, separators=(",", ":")), encoding="utf-8")
    eval_dict = dict(eval_dict)
    eval_dict["states_ref"] = {"file": name, "key": "simulator_states"}
    eval_dict["states"] = []
    eval_dict["optimization_config"] = optimization_config
    if references_dir:
        eval_dict["reference_file"] = f"{references_dir}/{reference_filename(name)}"
    (out / eval_name).write_text(json.dumps(eval_dict, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    # The roster quotes the EVAL record's final_time_s — the replay's LAST sample. A
    # guard-truncated replay ends earlier than the planned NLP horizon, and resumed
    # rows are rebuilt from the eval record, so quoting the plan's horizon here made
    # a fresh row disagree with the same flight's resumed row.
    row = _summary_record(scenario, status="solved", states_file=name, eval_file=eval_name,
                          final_time_s=float(eval_dict["final_time_s"]), reason=None)
    chosen_iaf = result_dict["source"].get("chosenIaf")
    if chosen_iaf is not None:
        row["chosenIaf"] = chosen_iaf
    return path, row


def _summary_record(
    scenario: FlightScenario,
    *,
    status: str,
    states_file: str | None,
    eval_file: str | None,
    final_time_s: float | None,
    reason: str | None,
) -> dict[str, Any]:
    """One summary row: the flight's identity (so its reference can be found by id) + status.

    The row shape is single-sourced in ``record_files.summary_row`` (shared with
    ts_transformer's batch writer).
    """
    return summary_row(
        scenario.source,
        status=status,
        states_file=states_file,
        eval_file=eval_file,
        final_time_s=final_time_s,
        reason=reason,
    )


def eval_filename(states_name: str) -> str:
    """``<flight>_states.json`` → ``<flight>_eval.json`` (same identity key)."""
    return states_name.removesuffix(_STATES_SUFFIX) + _EVAL_SUFFIX


def reference_filename(states_name: str) -> str:
    """``<flight>_states.json`` → ``<flight>_reference_eval.json`` (same identity key)."""
    return states_name.removesuffix(_STATES_SUFFIX) + _REFERENCE_EVAL_SUFFIX


def observed_track_filename(states_name: str) -> str:
    """``<flight>_states.json`` → ``<flight>_track.json`` (same identity key)."""
    return states_name.removesuffix(_STATES_SUFFIX) + OBSERVED_TRACK_SUFFIX


def scenario_filename(scenario: FlightScenario, index: int) -> str:
    """A unique, stable filename for one scenario's states JSON.

    A callsign + runway is NOT unique: the same aircraft can land more than once, and a
    callsign can recur across days — so ``id_runway`` silently overwrote sibling scenarios.
    The identity ``id_runway_icao24_landingTime`` is single-sourced in
    ``trajectory_data_process.identity.flight_key`` — the SAME function keys ts_transformer's
    train/val/test split and record stems, so learned and optimized records for one flight
    always share a filename stem.
    """
    return f"{flight_key(scenario.source, index)}{_STATES_SUFFIX}"
