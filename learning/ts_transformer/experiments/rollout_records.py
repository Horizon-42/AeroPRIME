"""A rolled readout's records graded airport by airport, for the viewer's Evaluate view: a position-only baseline's
(`baseline_evaluate`) or the trajectory optimizer's (`optimizer_evaluate`) records, cut by airport and graded by
today's evaluation package.

Such a readout writes one record directory for all its airports (``records/``) and grades it with the evaluation package
of its day. Here nothing is flown, rolled or solved again: per airport (``records/<ICAO>``) its records are linked, never
copied (each eval file, states file and reference), the readout's summary is cut to them (`executor_records.summary_of`:
the counts and the accuracy block from their own rows), and today's evaluation package grades them
(`executor_records.evaluate_records`) as the readout graded them: a baseline's speed as a ground speed plus the METAR
headwind from the readout's own METAR root (`baseline_evaluate`), the optimizer's without wind (`optimizer_evaluate`). A test readout's flights are its own test read's; grading its stored records
again reads no model.

**Only the flights inside the selection.** The readout puts each flight inside the base model's selection or outside it
(``side``, `prior.selection.SIDES`: a faulty observed track, or an observed flight that did not land); its readings, and
the thesis's numbers, count the flights inside. The records are those flights' only; the flights left out are counted
by side, never recorded (the user, 2026-11-15).

``records.json`` (`RECORDS_SCHEMA`): the readout (directory, schema, model, split, the checkpoint or recipe, the readout
whose flights and starts it took) and per airport the readout's flights inside the selection (``rows.jsonl``: those it
did not record too), the recorded ones, the outcomes, today's verdicts, the pass rate (verdict ``pass`` over every
flight inside: one not recorded does not pass), ADE / FDE over the recorded, and the flights left out by side.

    python learning/run_ts.py rollout_records --readout <a baseline_evaluate or optimizer_evaluate directory> --out <a new directory>
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from io_utils import utc_now, write_json_atomic
from ts_transformer.campaign.baseline_records import OPTIMIZER_READOUT_SCHEMA
from ts_transformer.campaign.baseline_records import READOUT_SCHEMA as BASELINE_SCHEMA
from ts_transformer.campaign.executor_records import (
    EVAL_SUFFIX, REFERENCE_EVAL_SUFFIX, REFERENCES_DIR, evaluate_records, summary_of,
)
from ts_transformer.prior.selection import SIDES
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative
from data_roots import repo_path

#: v2 (2026-11-15): only the flights inside the selection (v1, 2026-11-14, held every flight of the readout).
RECORDS_SCHEMA = "ts-rollout-records-v2"
#: The side of a flight inside the selection.
INSIDE = SIDES[0]
#: The readouts it reads: a rolled baseline's and the optimizer's (the same format, `campaign.baseline_records`).
READOUT_SCHEMAS = (BASELINE_SCHEMA, OPTIMIZER_READOUT_SCHEMA)


def grading_options(config: dict[str, Any]) -> list[str]:
    """The evaluation's command-line options a readout (its ``config.json``) graded its records with: a baseline's with
    the wind of its METAR root, the optimizer's none (module docstring)."""
    if config["schema"] == BASELINE_SCHEMA:
        return ["--metar-root", str(REPO_ROOT / config["metar_root"]), "--computed-speed-is-ground-speed"]
    return []


def link_airport(records: Path, summary: dict[str, Any], airport: str, keys: set[str], directory: Path) -> dict[str, Any]:
    """The readout's records of ``airport`` whose flights are ``keys`` (``records``: its record directory, ``summary``
    its summary) linked into ``directory`` with their summary cut to them; returns that summary."""
    results = [row for row in summary["results"] if str(row["arr_airport"]).upper() == airport
               and row["eval_file"].removesuffix(EVAL_SUFFIX) in keys]
    (directory / REFERENCES_DIR).mkdir(parents=True)
    for row in results:
        stem = row["eval_file"].removesuffix(EVAL_SUFFIX)
        reference = f"{REFERENCES_DIR}/{stem}{REFERENCE_EVAL_SUFFIX}"
        for name in (row["eval_file"], row["states_file"], reference):
            (directory / name).symlink_to(records / name)
    cut = summary_of(summary, results)
    write_json_atomic(directory / "summary.json", cut, allow_nan=False)
    return cut


def _stats(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(array)), "mean": float(array.mean()), "p95": float(np.percentile(array, 95)),
            "count": int(len(array))}


def block(rows: Sequence[dict[str, Any]], results: Sequence[dict[str, Any]], report: dict[str, Any],
          left_out: dict[str, int]) -> dict[str, Any]:
    """One airport: the readout's ``rows`` inside the selection, their recorded ``results`` (summary rows), today's
    ``report`` of them and the flights ``left_out`` by side (module docstring)."""
    verdicts = Counter(trajectory["verdict"] for trajectory in report["trajectories"])
    return {"flights": len(rows), "recorded": len(results), "left_out": dict(sorted(left_out.items())),
            "outcomes": dict(sorted(Counter(row["outcome"] for row in rows).items())),
            "verdicts": dict(sorted(verdicts.items())), "pass_rate": verdicts["pass"] / len(rows),
            "ade_m": _stats([row["ade_m"] for row in results]), "fde_m": _stats([row["fde_m"] for row in results])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--readout", type=Path, required=True, help="a baseline_evaluate or optimizer_evaluate directory")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    args = parser.parse_args(argv)
    readout_dir, out = (repo_path(p) for p in (args.readout, args.out))
    # the links' target: the readout's real place, never through a worktree's outputs link (a run worktree is deleted)
    readout_dir = readout_dir.resolve()
    if out.exists():
        parser.error(f"{out} exists; records are written once, into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("the tree has uncommitted changes; records are written from a commit")
    config = json.loads((readout_dir / "config.json").read_text(encoding="utf-8"))
    if config["schema"] not in READOUT_SCHEMAS:
        parser.error(f"{readout_dir} is a {config['schema']} readout, not one of {READOUT_SCHEMAS}")
    if config["smoke"] and not args.smoke:
        parser.error(f"{readout_dir} is a smoke readout: only --smoke records are made from it")
    rows = [json.loads(line) for line in (readout_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    records = readout_dir / "records"
    summary = json.loads((records / "summary.json").read_text(encoding="utf-8"))
    recorded = sorted(row["flight_key"] for row in rows if row["recorded"])
    if recorded != sorted(r["eval_file"].removesuffix(EVAL_SUFFIX) for r in summary["results"]):
        parser.error(f"{readout_dir}: its rows' recorded flights are not its summary's records")
    options = grading_options(config)
    started = time.perf_counter()
    airports: dict[str, Any] = {}
    for airport in sorted({row["airport"] for row in rows}):
        directory = out / "records" / airport
        mine = [row for row in rows if row["airport"] == airport]
        inside = [row for row in mine if row["side"] == INSIDE]
        cut = link_airport(records, summary, airport, {row["flight_key"] for row in inside}, directory)
        report = evaluate_records(directory, options)
        airports[airport] = block(inside, cut["results"], report,
                                  Counter(row["side"] for row in mine if row["side"] != INSIDE))
        print(f"  {airport}: {airports[airport]['flights']} flights, {airports[airport]['recorded']} recorded, pass "
              f"{airports[airport]['pass_rate']:.3f}, {time.perf_counter() - started:.0f}s", flush=True)
    write_json_atomic(out / "records.json", {
        "schema": RECORDS_SCHEMA, "written_utc": utc_now(), "git": git, "smoke": args.smoke,
        "readout": {"directory": repo_relative(readout_dir), "schema": config["schema"], "model": config["model"],
                    "split": config["split"], "written_utc": config["written_utc"],
                    # a baseline names its checkpoint, the optimizer its recipe; both as the readout recorded them
                    "producer": config["checkpoint"] if config["schema"] == BASELINE_SCHEMA else config["recipe"],
                    "like": config["like"], "flights": len(rows)},
        "selection": "the flights inside the base model's selection only (the readout's side); the others counted",
        "graded": "today's evaluation package on the readout's stored records (nothing flown or solved again), "
                  + ("the speed a ground speed plus the METAR headwind" if options else "no wind"),
        "evaluation_options": [repo_relative(Path(option)) if option.startswith("/") else option for option in options],
        "airports": airports})
    print(f"records → {out} ({len(rows)} flights, {time.perf_counter() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
