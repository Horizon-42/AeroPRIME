"""The replay readout of the executor (Tier-2): the labelled instruction sequences flown and judged.

Who (`replay.draw`): every labelled flight of ``--split`` (or ``--per-airport`` of each airport, a seeded sample) whose
identified type publishes an approach speed. Flights on the dynamics of their own type and flights on those of a
stand-in are flown and reported apart; the rest are counted. Each instruction sequence (sentence) is put on the row
interval ``--row-interval-s`` (2 s, or 4 or 8 s) and flown from its first row on that grid. Each airport is flown in
chunks of ``--chunk`` flights, judged by the landing judge (`landing_judge`), and written as control-path prediction
records (`campaign.executor_records`: the dense flown states from the first row, the thrust-fraction schedule resolved
to newtons by the contract's own law) that the evaluation package grades. Their verdict is joined by ``flight_key`` to
the observed flight's own verdict, graded HERE by this evaluation code over the observed records of the drawn flights
(`observed_verdicts`: the harvest's record files linked read-only under ``--out/observed/<ICAO>``).

The readout (`readout_table`) is given per group, airport (and pooled), stratum (`labeller.readout`: straight-in /
vectored) and kind of sentence (with a go-around or not): each outcome, the instructions inside their envelopes per
primitive (column) with the widths of the envelopes, the decision-altitude checks, the evaluation's verdicts on the
approach crossings, and, of the flights whose observed track passes evaluation, the share whose replay passes too. NO
CRITERION IS READ: the user sets the criteria after the design is settled.

With ``--closed-loop`` it flies the artefact's CLOSED-LOOP sentences (the labelled instruction sequences with their
corrections) instead. They are written by `instruction_closed_loop`, and refused unless the code on disk reads their
reference as it was read (the conformance checks: at a campaign's start, in the tests, by `conformance`). Each is
flown from its first generated step, on its own rows, from the observed state there.
Every flight must fly its stored states again (within the bound of the executor conformance). Each row adds the largest
|e_y| and |e_h| against the observed path and the correction instructions for each column; each cell of the readout
adds the flights that left the observed path by more than `LEFT_THE_PATH_M` and the correction instructions for each
sentence. The labelled flights without a closed-loop sentence are counted.

With ``--another-executor`` too (a portability read, the user 2026-11-19: the labels of one executor flown by
another), the closed-loop sentences may have been flown by another executor spec than ``--executor``: they are not
refused for it, and no flight must fly its stored states again. Each row instead adds its largest horizontal distance
from the stored states on the 2 s rows both flew (``apart_from_stored_m``), the stored outcome, and its largest |e_y|
and |e_h| against the observed path (`ObservedPath`, on the 2 s rows before the path's end; the observed MSL heights
unsmoothed; the final's centreline and glidepath not used: a coarser reading than the closed loop's own, the same for
every executor flown); each cell adds the flights that left the observed path and the outcomes kept. Run with the
executor that flew the sentences too, for the same reading of it.

Open or closed loop, each row also counts the speed instructions of its sentence and the largest distance along the
observed path between the flown aircraft and the observed aircraft of the same time (`along_columns`); each cell gives their mean, percentiles and the flights farther than `FAR_ALONG_M`.

The VAL replay waits for the user's go-ahead and runs from a clean tree. Development runs use train.

    python learning/run_ts.py executor_replay --split train --per-airport 20 --row-interval-s 2 \\
        --instructions outputs/learning/POOLED/instruction_language/<artefact> \\
        --executor outputs/learning/POOLED/executor/<name> --out <new directory>

Design: vocabulary.md §4.8, §4.9, §5.9, §9.7, §9.8, §11 (D11, D25, D32, D43, D51, D73, D74); outline.md (D7).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ts_transformer.autopilot import closed_loop
from ts_transformer.autopilot import replay
from ts_transformer.autopilot.conformance import STATE_BOUND_M
from executor.corrector import ObservedPath, largest_m, uncorrected_m
from executor.executor import Flown
from landing_judge import flown_track
from landing_judge import Verdict
from executor.spec import params_sha256
from ts_transformer.campaign.executor_records import (
    build_record, evaluate_records, executor_track, observed_series_metrics, write_batch,
)
from flight_series.lateral_eligibility import default_evaluation_report_path
from labeller.artefact import READ_SPLITS, ClosedLoopSentence, closed_loop_path, closed_loop_sentences
from labeller.readout import KINDS, STRATA, stratum
from vocabulary.words import COLUMNS, SPEED, UNCHANGED, Words
from io_utils import utc_now, write_json_atomic
from ts_transformer.published_records import PREDICTION_CONTROL
from ts_transformer.repo_layout import arrival_manifest_path, git_state
from data_roots import repo_path

#: The name the records carry as their predictor, and the horizon they were flown over.
PREDICTOR = "executor"
HORIZON = "sentence"
#: The format of the readout (v11: the speed words and `largest_along_m` cover the whole sentence; no "unspecified").
#: It holds: the outcomes of the landing judge (`unstable_at_minimums`, the decision-altitude
#: check on a crossing), the row interval, and the sentences with a go-around apart, with no gate; the parameters of the first-principles executor. A record's controls
#: are the actuators flown at the start of each cycle (the commands that produced the states are the record's
#: ``commands``; the controls, held per cycle, do not re-roll the track under the point-mass model). A landing is the
#: evaluation's verdict on the approach crossing (`landing_judge.landing_verdict`; outcomes ``landed`` / ``landing_failed``),
#: with ``landing_evaluations`` beside the decision-altitude checks (a record, on every approach crossing).
REPLAY_SCHEMA = "ts-executor-replay-v11"
#: A closed-loop flight that goes farther than this from its observed path, laterally, LEFT the path. The value is a
#: reading of the smoke build of the closed loop, used for comparison; it is not a criterion.
LEFT_THE_PATH_M = 300.0
#: A flight farther than this along the path from the observed aircraft of the same time. The value is a reading of the speed instructions, used for comparison; it is not a criterion.
FAR_ALONG_M = 1000.0


def _share(passed: int, total: int) -> float | None:
    return passed / total if total else None


def readout_table(rows: list[dict[str, Any]], *, closed_loop_rows: bool, portability_rows: bool = False
                  ) -> dict[str, Any]:
    """Per group, airport (and "all"), stratum (and "all") and kind of sentence (and "all"): the outcomes, the words inside
    their envelopes per column, the decision-altitude checks, the evaluation's verdicts on the approach crossings and the evaluation pairing (module docstring); of
    closed-loop sentences (``closed_loop_rows``: the rows carry `closed_loop_columns`) also the flights that left the
    observed path (`LEFT_THE_PATH_M`) and the correction words for each sentence, per column."""
    table: dict[str, Any] = {}
    cells: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for airport in (row["airport"], "all"):
            for part in (row["stratum"], "all"):
                for kind in (row["kind"], "all"):
                    cells[(row["group"], airport, part, kind)].append(row)
    for (group, airport, part, kind), members in sorted(cells.items()):
        judged = [w for r in members if r["words"] is not None for w in r["words"]]
        paired = [r for r in members if r["observed_verdict"] == "pass"]
        decisions = [r["crossing"]["decision"] for r in members if r["crossing"] is not None and "decision" in r["crossing"]]
        table.setdefault(group, {}).setdefault(airport, {}).setdefault(part, {})[kind] = {
            "flights": len(members), "outcomes": dict(Counter(r["outcome"] for r in members).most_common()),
            "landed": _share(sum(r["outcome"] == "landed" for r in members), len(members)),
            "words_judged": len(judged), "words_inside": _share(sum(ok for _, ok in judged), len(judged)),
            "words_inside_by_column": {column: _share(sum(ok for c, ok in judged if c == column),
                                                      sum(c == column for c, _ in judged))
                                       for column in replay.JUDGED},
            "heading_words_not_judged": sum(r["heading_words_not_judged"] for r in members),
            "words_not_reached": sum(r["words_not_reached"] for r in members),
            "flights_with_unjudged_words": sum(r["words"] is None for r in members),
            "decision_checks": {"n": len(decisions), "no_da_point": sum(d is None for d in decisions),
                                "passed": sum(d is not None and d["passed"] for d in decisions)},
            "landing_evaluations": replay.landing_evaluations([r["crossing"] for r in members]),
            "observed_passes": len(paired),
            "replay_passes_where_observed_passes": _share(sum(r["replay_verdict"] == "pass" for r in paired), len(paired)),
        }
        along = [r["largest_along_m"] for r in members if r["largest_along_m"] is not None]
        table[group][airport][part][kind]["along_the_path"] = {
            "speed_words_per_sentence": sum(r["speed_words"] for r in members) / len(members),
            "flights": len(along), "largest_along_m": _percentiles(along),
            "farther_than_1_km": sum(1 for a in along if a > FAR_ALONG_M)}
        if portability_rows:
            apart = [r["apart_from_stored_m"] for r in members if r["apart_from_stored_m"] is not None]
            lateral = [r["largest_lateral_m"] for r in members if r["largest_lateral_m"] is not None]
            vertical = [r["largest_vertical_m"] for r in members if r["largest_vertical_m"] is not None]
            table[group][airport][part][kind]["portability"] = {
                "stored_landed": _share(sum(r["stored_outcome"] == "landed" for r in members), len(members)),
                "same_outcome": _share(sum(r["stored_outcome"] == r["outcome"] for r in members), len(members)),
                "apart_from_stored_m": _percentiles(apart) | ({"max": max(apart)} if apart else {}),
                "largest_lateral_m": _percentiles(lateral), "largest_vertical_m": _percentiles(vertical),
                "left_the_path": sum(1 for a in lateral if a > LEFT_THE_PATH_M)}
        elif closed_loop_rows:
            table[group][airport][part][kind]["closed_loop"] = {
                "left_the_path": sum(1 for r in members if r["largest_lateral_m"] > LEFT_THE_PATH_M),
                "correction_words_per_sentence": {column: sum(r["correction_words"][column] for r in members)
                                                  / len(members) for column in COLUMNS}}
    return table


def envelope_widths(words: Any) -> dict[str, Any]:
    """The widths of the envelopes that the instructions are judged in (a containment rate is given with them)."""
    spec = words.spec
    return {"heading_tolerance_deg": spec.heading_tolerance_deg,
            "level_band_m": {f"{level:g}": float(band) for level, band in zip(words.altitude_levels, words.altitude_tolerances)},
            "speed_tolerance_mps": spec.speed_tolerance_mps}


def observed_verdicts(airport: str, flight_keys: set[str], directory: Path) -> dict[str, Any]:
    """The observed records of ``flight_keys`` graded by this evaluation code: the harvest's own record files linked
    (read-only) into ``directory/records``, rostered by a ``summary.json`` cut from the harvest's, and evaluated
    there. Returns the evaluation report."""
    approach = default_evaluation_report_path(arrival_manifest_path(airport)).parent
    summary = json.loads((approach / "summary.json").read_text(encoding="utf-8"))
    if summary["subject"] != "observed":
        raise ValueError(f"{approach / 'summary.json'} is not an observed batch")
    rows = [row for row in summary["results"] if row["flight_key"] in flight_keys]
    missing = flight_keys - {row["flight_key"] for row in rows}
    if missing:
        raise ValueError(f"{airport}: {len(missing)} flight(s) have no observed record, e.g. {sorted(missing)[:3]}")
    (directory / "records").mkdir(parents=True)
    for row in rows:
        (directory / row["eval_file"]).symlink_to(approach / row["eval_file"])
    write_json_atomic(directory / "summary.json", {**summary, "total": len(rows), "results": rows})
    return evaluate_records(directory)


def require_same_grading(replayed: dict[str, Any], observed: dict[str, Any], airport: str) -> None:
    """Two reports are paired only with the same evaluation schema and methodology; otherwise they are not one
    grading."""
    for key in ("schema_version", "methodology"):
        if replayed[key] != observed[key]:
            raise ValueError(f"{airport}: the replay's evaluation {key} differs from the observed report's — grade "
                             "the observed records again with this evaluation code before pairing")


def fly_airport(batch: replay.Batch, members: list[int], params: Any, words: Any, *, chunk: int, device: torch.device,
                records: Path, split: str, checkpoint: str, extra_summary: dict[str, Any],
                per_flight: Callable[[replay.Batch, Flown, list[Verdict]], list[dict[str, Any]]],
                ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fly and judge one airport's flights, write their records (``checkpoint`` and ``extra_summary`` name what flew
    them), grade them; one row each, and the report. ``per_flight`` adds columns to the rows, read off each chunk's
    flown tracks (one dict per flight, in the chunk's order)."""
    rows, predictions, metrics = [], [], []
    for start in range(0, len(members), chunk):
        part = replay.subset(batch, members[start: start + chunk])
        flown, verdicts = replay.fly_batch(part, params, words, device=device)
        inputs = part.inputs(params.start_rule, device, params.airframe)
        aligned = replay.flight_alignment(part, flown, verdicts)
        more = per_flight(part, flown, verdicts)
        for j, verdict in enumerate(verdicts):
            counted = replay.word_results(verdict)
            series = part.series[j]
            # a dynamics failure in the first cycle leaves no state to record (a stand-in's airframe below its
            # observed speed): no record, and the row says so
            recorded = not (verdict.outcome == "dynamics_failure" and verdict.end_row <= 1)
            if recorded:
                track = executor_track(flown, j, verdict, inputs, series, anchor=part.sentences[j].first_row)
                predictions.append(build_record(series, track, index=start + j, model_name=PREDICTOR,
                                                horizon_mode=HORIZON, split=split))
                metrics.append(observed_series_metrics(series, track))
            reading = part.readings[j]
            rows.append({
                "dataset_id": reading.dataset_id, "flight_key": series.scenario.source["flight_key"],
                "airport": reading.airport, "group": part.groups[j], "stratum": stratum(reading),
                "kind": KINDS[part.sentences[j].go_arounds > 0], "first_row": part.sentences[j].first_row,
                "outcome": verdict.outcome, "flew_the_sentence": verdict.flew_the_sentence,
                "crossing": verdict.crossing, "words": None if counted is None else counted[0],
                "heading_words_not_judged": 0 if counted is None else counted[1],
                "words_not_reached": 0 if verdict.words is None else verdict.words["not_reached"],
                "limits": verdict.limits, "recorded": recorded, **aligned[j], **more[j]})
        del flown, verdicts
    write_batch(predictions, output_dir=records, config_dict={"model": PREDICTOR, "horizon_mode": HORIZON,
                                                              "prediction_output": PREDICTION_CONTROL,
                                                              "executor_params": asdict(params)},
                flight_metrics=metrics, checkpoint=checkpoint, split=split, extra_summary=extra_summary)
    graded = evaluate_records(records)
    by_key = {row["flight_key"]: row for row in graded["trajectories"]}
    for row in rows:
        row["replay_verdict"] = by_key[row["flight_key"]]["verdict"] if row["recorded"] else "no record: failed at once"
    return rows, graded


def _percentiles(values: list[float]) -> dict[str, float] | None:
    return {f"p{q}": float(np.percentile(values, q)) for q in (50, 90)} if values else None


def along_columns(words: Words) -> Callable[[replay.Batch, Flown, list[Verdict]], list[dict[str, Any]]]:
    """The speed columns of the rows, on the Δ rows of the flown sentence (a closed-loop sentence's from its first
    generated step): its speed words, and the largest distance
    along the observed path between the flown aircraft (its matched point, the closed loop's forward search,
    `ObservedPath`) and the observed aircraft of the same time while both fly — the failed state of a
    dynamics failure left out, as the records leave it (None: no such row)."""
    def columns(part: replay.Batch, flown: Flown, verdicts: list[Verdict]) -> list[dict[str, Any]]:
        out = []
        every = int(round(part.row_interval_s / words.spec.step_s))
        cycles = int(round(part.row_interval_s / flown.cycle_s))
        for j, verdict in enumerate(verdicts):
            grid, signals = part.sentences[j].grid, part.signals[j]
            said = int((grid[:, SPEED] != UNCHANGED).sum())
            span = len(part.readings[j].words) - part.sentences[j].first_row
            end = verdict.end_row - 1 if verdict.outcome == "dynamics_failure" else verdict.end_row
            rows = [k for k in range(len(grid)) if k * every < span and k * cycles <= end]
            largest = None
            if rows:
                track = flown_track(flown.states[j, : rows[-1] * cycles + 1].cpu().numpy(), part.geometries[j])
                path = ObservedPath(signals.e_m[:span], signals.n_m[:span], np.zeros(span), 0)
                largest = max(abs(path.match(float(track["e"][k * cycles]), float(track["n"][k * cycles]), 0.0).along_m
                                  - float(path.along_rows[k * every])) for k in rows)
            out.append({"speed_words": said, "largest_along_m": largest})
        return out

    return columns


def closed_loop_columns(stored: dict[int, ClosedLoopSentence], step_s: float
                        ) -> Callable[[replay.Batch, Flown, list[Verdict]], list[dict[str, Any]]]:
    """The rows' closed-loop columns: each flight's largest |e_y| and |e_h| and its correction words per column — after
    checking that it flew its stored states again (the position and height of each 2 s row within `STATE_BOUND_M`) to
    its stored outcome."""
    def columns(part: replay.Batch, flown: Flown, verdicts: list[Verdict]) -> list[dict[str, Any]]:
        out = []
        for j, index in enumerate(part.indices):
            sentence, withheld = stored[index].rows, stored[index].withheld
            flown_states = sentence.flown_states
            rows = np.arange(len(flown_states)) * int(round(step_s / flown.cycle_s))
            track = flown_track(flown.states[j, : rows[-1] + 1].cpu().numpy(), part.geometries[j])
            again = np.column_stack([track["e"][rows], track["n"][rows], track["height"][rows]])
            apart = float(np.abs(again - flown_states[:, :3]).max())
            if apart > STATE_BOUND_M:
                raise ValueError(f"{part.signals[j].dataset_id}: flown {apart:.3g} m from its closed-loop states")
            if verdicts[j].outcome != withheld.outcome:
                raise ValueError(f"{part.signals[j].dataset_id}: flown again to {verdicts[j].outcome}, stored "
                                 f"{withheld.outcome}")
            out.append({"largest_lateral_m": largest_m(withheld.lateral_m),
                        "largest_vertical_m": largest_m(withheld.vertical_m),
                        "uncorrected_lateral_m": uncorrected_m(withheld.lateral_m,
                                                               withheld.uncorrectable[:, 0]),
                        "uncorrected_vertical_m": uncorrected_m(withheld.vertical_m,
                                                                withheld.uncorrectable[:, 1]),
                        "correction_words": dict(zip(COLUMNS, sentence.correction.sum(axis=0).tolist()))})
        return out

    return columns


def portability_columns(stored: dict[int, ClosedLoopSentence], step_s: float
                        ) -> Callable[[replay.Batch, Flown, list[Verdict]], list[dict[str, Any]]]:
    """The rows' portability columns (module docstring, ``--another-executor``)."""
    def columns(part: replay.Batch, flown: Flown, verdicts: list[Verdict]) -> list[dict[str, Any]]:
        out = []
        every = int(round(step_s / flown.cycle_s))
        for j, index in enumerate(part.indices):
            stored_states = stored[index].rows.flown_states
            end = verdicts[j].end_row - 1 if verdicts[j].outcome == "dynamics_failure" else verdicts[j].end_row
            flown_rows = max(end, 0) // every + 1                   # the 2 s rows this flight flew
            count = min(len(stored_states), flown_rows)             # those the stored flight flew too
            track = flown_track(flown.states[j, : (flown_rows - 1) * every + 1].cpu().numpy(), part.geometries[j])
            rows = np.arange(flown_rows) * every
            apart = float(np.hypot(track["e"][rows[:count]] - stored_states[:count, 0],
                                   track["n"][rows[:count]] - stored_states[:count, 1]).max())
            signals = part.signals[j]
            span = len(part.readings[j].words) - part.sentences[j].first_row
            path = ObservedPath(signals.e_m[:span], signals.n_m[:span], signals.altitude_m[:span], 0)
            lateral, vertical = [], []
            for k in range(flown_rows):
                match = path.match(float(track["e"][rows[k]]), float(track["n"][rows[k]]),
                                   float(track["height"][rows[k]]))
                if match.past_end:
                    break
                lateral.append(abs(match.lateral_m))
                if not math.isnan(match.vertical_m):
                    vertical.append(abs(match.vertical_m))
            out.append({"apart_from_stored_m": apart, "stored_outcome": stored[index].withheld.outcome,
                        "largest_lateral_m": max(lateral) if lateral else None,
                        "largest_vertical_m": max(vertical) if vertical else None})
        return out

    return columns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True, help="the executor spec directory")
    parser.add_argument("--split", choices=READ_SPLITS, required=True,
                        help="train or select: the val days are read once, in the stage's validation readout (D85)")
    parser.add_argument("--per-airport", type=int, default=0, help="0: every labelled flight of the split")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--row-interval-s", type=float, default=2.0,
                        help="the sentences' row interval: 2, 4 or 8 s (vocabulary §4.8, D25)")
    parser.add_argument("--closed-loop", action="store_true",
                        help="fly the artefact's closed-loop sentences from the first predicted step (module docstring)")
    parser.add_argument("--another-executor", action="store_true",
                        help="with --closed-loop: a portability read, the sentences flown by another executor spec "
                             "(module docstring)")
    parser.add_argument("--chunk", type=int, default=500)
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    instructions = repo_path(args.instructions)
    executor = repo_path(args.executor)
    out = repo_path(args.out)
    if out.exists():
        parser.error(f"{out} exists; a readout is never overwritten")
    if args.another_executor and not args.closed_loop:
        parser.error("--another-executor reads closed-loop sentences: it needs --closed-loop")
    if args.split != "train" and git_state()["dirty"]:
        parser.error(f"the {args.split} replay (stage 4) runs from a clean tree")
    params, record, words = replay.open_spec(executor, instructions)
    spec = words.spec
    started = time.perf_counter()
    batch = replay.draw(instructions, args.split, spec, words, per_airport=args.per_airport, seed=args.seed,
                        groups=(replay.OWN, replay.STAND_IN), row_interval_s=args.row_interval_s)
    print(f"{batch.drawn['flights']} {args.split} flights ({batch.drawn['by_group']}; not flown "
          f"{batch.drawn['excluded']}), {time.perf_counter() - started:.0f}s", flush=True)
    along = along_columns(words)
    per_flight = along
    if args.closed_loop:
        path = closed_loop_path(instructions, args.split, args.row_interval_s)
        if not path.exists():
            parser.error(f"{path} does not exist: the closed-loop reading wrote no sentence there "
                         f"({path.parent / 'summary.json'} says why)")
        with np.load(path) as data:                           # the parameters only: the reader loads the file
            flown_by = str(data["executor_params_sha256"])
        if flown_by != params_sha256(params) and not args.another_executor:
            parser.error(f"the closed-loop sentences were flown by executor parameters {flown_by[:12]}, {executor} holds "
                         f"{params_sha256(params)[:12]}")
        stored = closed_loop_sentences(instructions, args.split, args.row_interval_s, spec)
        batch, missing = closed_loop.replay_batch(batch, stored, words)
        batch.drawn["without_a_closed_loop_sentence"] = missing
        print(f"{len(batch.sentences)} closed-loop sentences flown from the first predicted step, {missing} flights "
              f"without one", flush=True)
        closed = (portability_columns if args.another_executor else closed_loop_columns)(stored, words.spec.step_s)

        def per_flight(part: replay.Batch, flown: Flown, verdicts: list[Verdict]) -> list[dict[str, Any]]:
            return [{**a, **c} for a, c in zip(along(part, flown, verdicts), closed(part, flown, verdicts))]

    out.mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    by_airport: dict[str, list[int]] = defaultdict(list)
    for j, flight in enumerate(batch.signals):
        by_airport[flight.airport].append(j)
    observed_reports = {airport: observed_verdicts(airport, {batch.series[j].scenario.source["flight_key"] for j in members},
                                                   out / "observed" / airport)
                        for airport, members in sorted(by_airport.items())}
    for airport, members in sorted(by_airport.items()):
        observed = {row["flight_key"]: row["verdict"] for row in observed_reports[airport]["trajectories"]}
        flown_rows, graded = fly_airport(batch, members, params, words, chunk=args.chunk,
                                         device=torch.device(args.device), records=out / "records" / airport,
                                         split=args.split, checkpoint=str(executor),
                                         extra_summary={"executor_spec_sha256": record["sha256"],
                                                        "row_interval_s": args.row_interval_s,
                                                        "closed_loop": args.closed_loop,
                                                        "another_executor": args.another_executor},
                                         per_flight=per_flight)
        require_same_grading(graded, observed_reports[airport], airport)
        for row in flown_rows:
            row["observed_verdict"] = observed[row["flight_key"]]
        rows += flown_rows
        landed = sum(r["outcome"] == "landed" for r in flown_rows)
        print(f"  {airport}: {len(flown_rows)} flown, {landed} landed, {time.perf_counter() - started:.0f}s", flush=True)

    table = readout_table(rows, closed_loop_rows=args.closed_loop, portability_rows=args.another_executor)
    write_json_atomic(out / "replay.json", {
        "schema": REPLAY_SCHEMA, "written_utc": utc_now(), "split": args.split, "row_interval_s": args.row_interval_s,
        "closed_loop": args.closed_loop, "another_executor": args.another_executor,
        "executor_spec_sha256": record["sha256"], "vocabulary_spec_sha256": spec.sha256, "params": asdict(params),
        "envelope_widths": envelope_widths(words), "drawn": batch.drawn, "strata": list(STRATA), "kinds": list(KINDS),
        "readout": table, "flights": rows, "git": git_state(), "elapsed_s": time.perf_counter() - started})
    for group, airports in table.items():
        for airport, strata in airports.items():
            for part, kinds in strata.items():
                for kind, cell in kinds.items():
                    shares = "  ".join(f"{name} {cell[key] if cell[key] is None else round(cell[key], 3)}"
                                       for name, key in (("landed", "landed"), ("words", "words_inside"),
                                                         ("eval", "replay_passes_where_observed_passes")))
                    loop_text = ""
                    if args.another_executor:
                        moved = cell["portability"]
                        loop_text = (f"  stored landed {moved['stored_landed']:.3f}, same outcome "
                                     f"{moved['same_outcome']:.3f}, apart {moved['apart_from_stored_m']}, left the "
                                     f"path {moved['left_the_path']}")
                    elif args.closed_loop:
                        loop_text = (f"  left the path {cell['closed_loop']['left_the_path']}, heading corrections a "
                                     f"sentence {cell['closed_loop']['correction_words_per_sentence']['heading']:.1f}")
                    speeds = cell["along_the_path"]
                    along_text = (f"  speed words a sentence {speeds['speed_words_per_sentence']:.1f}, along the path "
                                  f"{speeds['largest_along_m']}, farther than 1 km {speeds['farther_than_1_km']}")
                    print(f"  {group:18s} {airport:5s} {part:12s} {kind:17s} n={cell['flights']:5d}  {shares}  "
                          f"{cell['outcomes']}{loop_text}{along_text}")
    print(f"→ {out / 'replay.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
