"""A free-generation readout's sentences as evaluation records, for the viewer's Evaluate view: the prior's own
sentences, flown again by the executor, written as control-path prediction records and graded by the evaluation package.

The readout (`prior_free_generation`'s directory, `campaign.free_generation.read_sentences`) stores the words the prior
said, each sentence's states on the 2 s rows and its outcome, not the executor's cycles a record holds. The executor is
deterministic: each sample's sentences of an airport are started as the readout started them (`autopilot.start.Start`,
from their first predicted step) and told their own words one step at a time (`prior_training_sets.step_words`), and
each must fly its stored states again (within `STATE_BOUND_M`) to its stored outcome, timeout and go-arounds, or nothing
is written. Any split is read: a test readout is written once by its test read (`labeller.test_reads`); a val readout
only when the prior's written claim of its val read names it (D85).

What is written into ``--out`` (a new directory), per sample and airport (``records/sample_<k>/<ICAO>``): the records
(`campaign.executor_records`: the flown states from the first predicted step to the cycle its outcome is read at, the
observed flight from the same row as its reference, ADE / FDE against it), their ``summary.json`` and
``evaluation_report.json``. A sentence whose flight failed in its first cycle has no state to record: no record, counted.

**The runway it landed on.** The evaluation judges a record on its ``source.runway``, the observed flight's; the prior
chooses its own runway, so a sentence may cross another one (a parallel, mostly) and fail there however it flew. Each
recorded sentence that crossed another runway than the observed flight's (an approach crossing: landed or
landing_failed) is graded again on the runway it crossed (``landed_runway/sample_<k>/<ICAO>``: its evaluation record with
``source.runway`` that runway and its target that runway's threshold, `landing_judge.threshold_target`; its states read
from the original states file; no reference). The viewer draws a sentence passing there in its own colour
(``otherRunway``, the comparison builder's ``--landed-runway-report``).

**Only the flights inside the selection.** The readout starts from every drawn flight and gives the flights outside the
prior's selection apart (`prior.selection.side`: a faulty observed track, or an observed flight that did not land); its
readings, and the thesis's numbers, count the flights inside. Only their sentences are flown again and recorded; the
others are counted by side, never recorded (the user, 2026-11-15).

``records.json`` (`RECORDS_SCHEMA`): the readout and executor it came from, one row per sentence inside the selection
(its flight, sample, outcome, whether recorded, the observed and the crossed runway, the verdict on each, ADE / FDE),
and per sample and airport the sentences, the recorded ones, the pass rate on the observed runway and on the landed
runway (verdict ``pass`` over EVERY sentence inside: one not recorded does not pass), the sentences graded again, ADE /
FDE statistics and the sentences left out by side.

    python learning/run_ts.py generation_records --readout <a prior_free_generation directory> --out <a new directory>
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from landing_judge import TIMEOUT
from ts_transformer.autopilot.closed_loop import open_closed_loop
from labeller.faults import faulty_flights
from traffic_scene.grid import interval_rows
from traffic_windows.motion import NO_MOVE
from ts_transformer.autopilot.start import Start, start_row
from ts_transformer.campaign import training_flights
from ts_transformer.campaign.executor_records import (
    EVAL_SUFFIX, build_record, evaluate_records, executor_track, grade_on_landed_runway, observed_series_metrics,
    write_batch,
)
from ts_transformer.campaign.free_generation import Stored, read_sentences
from ts_transformer.campaign.prior_training_sets import STATE_BOUND_M, apart, step_words
from ts_transformer.published_records import PREDICTION_CONTROL
from ts_transformer.prior import training_files as files
from ts_transformer.prior.checkpoint import holds_written_claim, written_claim
from ts_transformer.prior.selection import SIDES, side
from io_utils import utc_now, write_json_atomic
from ts_transformer.repo_layout import git_state, repo_relative, this_checkout
from vocabulary.airport import AirportGeometry
from vocabulary.masks.contracts import readout_contract
from data_roots import repo_path

#: v3 (2026-11-15): only the sentences of the flights inside the selection, the others counted. v2 (2026-11-14): written
#: from a `ts-prior-free-generation-v6` readout, the landed-runway grading inside (v1 was the instruction-v3 runner
#: `prior_generation_records`, archived with its grading `prior_generation_grading`).
RECORDS_SCHEMA = "ts-generation-records-v3"
#: The side of a flight inside the selection.
INSIDE = SIDES[0]
#: The name the records carry as their predictor, and the horizon they were flown over (a sentence, to its outcome).
PREDICTOR = "prior"
HORIZON = "sentence"
#: What a record's reference is, in the readout.
REFERENCE = "the observed flight from the first predicted step (ADE / FDE against it, on the observed runway's flight)"


def kind_of(sample: int) -> str:
    """A sample's record directory name."""
    return f"sample_{sample}"


def crossed_runway(item: Stored, geometry: AirportGeometry) -> str | None:
    """The runway an approach crossing crossed (landed, landing_failed), or None for any other outcome."""
    if item.row["outcome"] not in training_flights.APPROACH_OUTCOMES:
        return None
    return geometry.candidates[item.row["crossing"]["runway_index"]].ident


def fly_and_record(start: Start, items: Sequence[Stored], sentences: dict[int, Any], *, most_go_arounds: int,
                   split: str, device: torch.device) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """One sample's sentences of one airport (``items``, each of its own flight) flown again from their first predicted
    step, each refused unless it gives its stored states, outcome, timeout and go-arounds (module docstring). Returns the
    records, their metrics (`observed_series_metrics`), and one row per sentence in the order of ``items``."""
    loop, order, _ = start.moved({s.index: sentences[s.index] for s in items}, {s.index: NO_MOVE for s in items},
                                 most_go_arounds=most_go_arounds, device=device)
    by_index = {s.index: s for s in items}
    every = interval_rows(start.interval_s, start.words.spec.step_s)
    first = start_row(start.interval_s)
    flown = step_words(loop, [by_index[i].words for i in order], [by_index[i].positions for i in order])
    ended = np.ceil((loop.executor.done_cycle.cpu().numpy() + 1) / loop.row_cycles).astype(int)
    executed, inputs = loop.executor.flown(), loop.executor.inputs
    records, metrics, rows = [], [], {}
    for b, index in enumerate(order):
        item, sentence = by_index[index], sentences[index]
        states = np.concatenate((sentence.rows.states[: first * every], np.array(flown[b][: ended[b] + 1])))
        distance = apart(states, item.states)
        if not distance <= STATE_BOUND_M:                  # a NaN state is refused too
            raise ValueError(f"{item.row['dataset_id']} sample {item.sample}: flown again {distance:.3g} from its "
                             f"readout's states")
        outcome = loop.outcome(b)
        if (outcome.outcome, outcome.outcome == TIMEOUT, int(loop.go_arounds[b])) != (
                item.row["outcome"], item.row["timed_out"], item.row["go_arounds"]):
            raise ValueError(f"{item.row['dataset_id']} sample {item.sample}: flown again to {outcome.outcome} "
                             f"(timeout {outcome.outcome == TIMEOUT}, {int(loop.go_arounds[b])} go-arounds), the "
                             f"readout's {item.row['outcome']} ({item.row['timed_out']}, {item.row['go_arounds']})")
        series = start.series[index]
        geometry = loop.geometries[b]
        # a dynamics failure in the first cycle leaves no state to record
        recorded = not (outcome.outcome == "dynamics_failure" and outcome.end_row <= 1)
        row = {"index": index, "dataset_id": item.row["dataset_id"], "flight_key": series.scenario.source["flight_key"],
               "airport": item.row["airport"], "stratum": item.row["stratum"], "sample": item.sample,
               "outcome": item.row["outcome"], "recorded": recorded,
               "observed_runway": series.scenario.source["runway"], "crossed_runway": crossed_runway(item, geometry),
               "ade_m": None, "fde_m": None}
        if recorded:
            track = executor_track(executed, b, outcome, inputs, series, anchor=start.start_row_of(sentence, 0))
            records.append(build_record(series, track, index=index, model_name=PREDICTOR, horizon_mode=HORIZON,
                                        split=split))
            metrics.append(observed_series_metrics(series, track))
            row.update(stem=records[-1].stem, ade_m=metrics[-1]["ade_m"], fde_m=metrics[-1]["fde_m"])
        rows[index] = row
    return records, metrics, [rows[s.index] for s in items]


def regraded(row: dict[str, Any]) -> bool:
    """Whether a sentence is graded again on the runway it crossed (module docstring)."""
    return row["recorded"] and row["crossed_runway"] is not None and row["crossed_runway"] != row["observed_runway"]


def refuse_unclaimed_val(split: str, prior_dir: Path, readout_dir: Path) -> None:
    """A val readout is read only when the prior's written claim of its val read names it (D85); any other split is
    read."""
    if split == "val" and not holds_written_claim(prior_dir, files.CLAIM_READER, readout_dir):
        raise SystemExit(f"{readout_dir}: a readout of the val days that {prior_dir}'s written claim of its val read "
                         f"does not name ({written_claim(prior_dir, files.CLAIM_READER)}) (D85)")


def _stats(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(array)), "mean": float(array.mean()), "p95": float(np.percentile(array, 95)),
            "count": int(len(array))}


def inside_selection(items: Sequence[Stored], sides: dict[int, str]) -> tuple[list[Stored], dict[str, int]]:
    """``items`` whose flights are inside the selection (``sides``: each flight's side), and the others counted by
    side."""
    return ([item for item in items if sides[item.index] == INSIDE],
            dict(sorted(Counter(sides[item.index] for item in items if sides[item.index] != INSIDE).items())))


def block(rows: Sequence[dict[str, Any]], left_out: dict[str, int]) -> dict[str, Any]:
    """One sample's sentences inside the selection at one airport, and those ``left_out`` by side (module docstring)."""
    count = len(rows)
    again = [r for r in rows if r["regraded"]]
    recorded = [r for r in rows if r["recorded"]]
    return {"sentences": count, "recorded": len(recorded), "left_out": left_out,
            "outcomes": dict(sorted(Counter(r["outcome"] for r in rows).items())),
            "pass_rate": sum(r["verdict"] == "pass" for r in rows) / count,
            "pass_rate_landed_runway": sum(r["verdict_landed_runway"] == "pass" for r in rows) / count,
            "crossed_another_runway": len(again),
            "graded_again": {"sentences": len(again),
                             "verdicts": dict(sorted(Counter(r["verdict_landed_runway"] for r in again).items()))},
            "ade_m": _stats([r["ade_m"] for r in recorded]), "fde_m": _stats([r["fde_m"] for r in recorded])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--readout", type=Path, required=True, help="a prior_free_generation directory")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--airports", nargs="+", default=None, help="default: every airport of the readout")
    parser.add_argument("--device", default="cpu", help="the executor's device when the sentences are flown again")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    args = parser.parse_args(argv)
    readout_dir, out = (repo_path(p) for p in (args.readout, args.out))
    if out.exists():
        parser.error(f"{out} exists; records are written once, into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("the tree has uncommitted changes; records are written from a commit")
    readout, stored = read_sentences(readout_dir)
    if readout["smoke"] and not args.smoke:
        parser.error(f"{readout_dir} is a smoke readout: only --smoke records are made from it")
    # the readout's paths as this checkout reads them (a readout run in another worktree)
    instructions, executor, prior_dir = (Path(this_checkout(readout[key])) for key in ("instructions", "executor", "prior"))
    split, interval = readout["split"], float(readout["row_interval_s"])
    refuse_unclaimed_val(split, prior_dir, readout_dir)
    readout_airports = sorted({s.row["airport"] for s in stored})
    airports = args.airports or readout_airports
    unknown = sorted(set(airports) - set(readout_airports))
    if unknown:
        parser.error(f"airports {unknown} are not in the readout ({readout_airports})")
    device = torch.device(args.device)
    started = time.perf_counter()
    params, opened, words = open_closed_loop(instructions, executor)
    start = Start(instructions, split, interval, executor)
    stored_loop = training_flights.stored_closed_loop(instructions, split, interval, words)
    faulty = faulty_flights(instructions, split)
    sides = {i: side(readout["selection"], stored_loop[i].withheld.outcome, i in faulty) for i in {s.index for s in stored}}
    out.mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    readouts: dict[str, dict[str, Any]] = {}
    for airport in airports:
        mine = [s for s in stored if s.row["airport"] == airport]
        sentences = {i: training_flights.owned_sentence(stored_loop[i]) for i in sorted({s.index for s in mine})}
        geometry = start.geometries[airport]
        for sample in sorted({s.sample for s in mine}):
            kind = kind_of(sample)
            records_dir = out / "records" / kind / airport
            inside, left_out = inside_selection([s for s in mine if s.sample == sample], sides)
            records, metrics, part = fly_and_record(start, inside, sentences,
                                                    most_go_arounds=readout["most_go_arounds"], split=split,
                                                    device=device)
            write_batch(records, output_dir=records_dir,
                        config_dict={"model": PREDICTOR, "horizon_mode": HORIZON,
                                     "prediction_output": PREDICTION_CONTROL, "executor_params": asdict(params)},
                        flight_metrics=metrics, checkpoint=readout["checkpoint_sha256"], split=split,
                        extra_summary={"executor_spec_sha256": opened["sha256"],
                                       "free_generation": {"readout": repo_relative(readout_dir), "sample": sample}})
            verdicts = {t["file"].removesuffix(EVAL_SUFFIX): t["verdict"]
                        for t in evaluate_records(records_dir)["trajectories"]}
            again = [r for r in part if regraded(r)]
            landed = (grade_on_landed_runway(again, records_dir, out / "landed_runway" / kind / airport, geometry,
                                             split) if again else {})
            for r in part:
                r["regraded"] = regraded(r)
                r["verdict"] = verdicts[r["stem"]] if r["recorded"] else "not recorded"
                r["verdict_landed_runway"] = landed[r["stem"]] if r["regraded"] else r["verdict"]
            rows += part
            readouts.setdefault(kind, {})[airport] = block(part, left_out)
            print(f"  {kind} {airport}: {len(part)} sentences, {len(records)} recorded, {len(again)} graded again on "
                  f"the landed runway, pass {readouts[kind][airport]['pass_rate']:.3f} / "
                  f"{readouts[kind][airport]['pass_rate_landed_runway']:.3f}, {time.perf_counter() - started:.0f}s",
                  flush=True)
        start.release()
    write_json_atomic(out / "records.json", {
        "schema": RECORDS_SCHEMA, "written_utc": utc_now(), "git": git, "smoke": args.smoke, "device": args.device,
        "readout": {"directory": repo_relative(readout_dir), "schema": readout["schema"], "split": split,
                    "prior": repo_relative(prior_dir), "checkpoint_sha256": readout["checkpoint_sha256"],
                    "row_interval_s": interval, "samples": readout["samples"], "per_airport": readout["per_airport"],
                    "seed": readout["seed"], "mask_contract": readout_contract(readout).name, "airports": airports,
                    "selection": readout["selection"]},
        "executor": {"directory": repo_relative(executor), "sha256": opened["sha256"]},
        "predictor": PREDICTOR, "horizon": HORIZON, "reference": REFERENCE,
        "verdict": "the evaluation package's terminal verdict on the observed flight's runway; graded again on the "
                   "runway crossed where that is another",
        "sentences": rows, "readouts": readouts})
    print(f"records → {out} ({len(rows)} sentences, {time.perf_counter() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
