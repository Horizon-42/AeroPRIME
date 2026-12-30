"""Roll a trained baseline to the runway threshold from the flights of a two-tier free-generation readout and judge it as
the two-tier model is judged (the user, 2026-11-06).

The flights, their starts and their time limits are the readout's (``--like``: a `prior_free_generation` directory):
every flight it read, from its first predicted step (the closed-loop sentence's first row + 16 s), with the 9 observed
rows up to it as the first history, rolled 8 rows a step (`baselines/rollout.py`; MAIFormer reads the recorded traffic)
for its time limit (`autopilot.replay.time_limit_s`: its observed time left × the executor spec's timeout factor; a
track says no go-around, so no go-around time is added), to the last 2 s row within it. The rolled track is judged by
the executor's events with the evaluation package's landing verdict, the speed read as a ground speed plus the METAR
headwind at the crossing's UTC (`data_pipe/track_judge.py`). Its separation from the recorded traffic is judged
at each Δ step as stage C judges a commanded aircraft (`track_judge.separation_loss`; every model, so that MAIFormer's
reading of the traffic has the single-aircraft models beside it). The baseline is deterministic: one track a flight,
where the readout has its samples.

A val readout is read only when the prior's written claim of its val read names it (D85), as `prior_wind_regrade` reads
it; the baseline's own val reading is this run, written once into a new directory. The artefact must be the
checkpoint's own (the sha256 of its ``signals.json``), or a test artefact of it (`artefact.TEST_OPENING`; the user,
2026-11-07): a test readout (the base's) is read once a model, claimed in the test artefact's ledger
(`labeller.test_reads`), never a smoke.

Writes into ``--out`` (new): ``config.json``; ``rows.jsonl`` (a row a flight: outcome, end row, crossing, side,
airport, stratum, ADE / FDE, the first loss of separation); ``summary.json`` (`baseline_records.tally`: by the prior's
selection's sides, airport and stratum); ``records/`` (the record set, `executor_records.write_batch`) and its evaluation report
``records/evaluation_report.json`` (``./py -m evaluation --computed-speed-is-ground-speed``: the records' wind is read
at their source's landing time, the observed flight's; the landing share quoted is the judge's, at the crossing's UTC;
the summary's ``evaluation_agreement`` lists the flights whose two verdicts differ).

    python learning/run_ts.py baseline_evaluate --checkpoint <run>/checkpoint.pt \\
        --like outputs/learning/POOLED/prior/prior_holdout_b2_20261101/val/free_generation --out <new directory>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from data_roots import METAR_ROOT, repo_path
from judge.wind import load_wind_tables
from ts_transformer.autopilot import replay
from labeller.flights import rebuild_series
from landing_judge import LANDED, CrossingWind
from ts_transformer.autopilot.start import Start, start_row
from ts_transformer.baselines.rollout import Subject, Traffic, roll
from ts_transformer.baselines.tracks import load_tracks, runway_table, same_data
from ts_transformer.baselines.training import load_checkpoint, resolve_device
from ts_transformer.campaign.baseline_records import HORIZON_MODE, PREDICTION_OUTPUT, READOUT_SCHEMA, build_record, tally
from track_judge import judge_track, separation_loss
from ts_transformer.campaign.executor_records import write_batch
from ts_transformer.campaign.free_generation import read_sentences
from ts_transformer.campaign.wind_regrade import row0_utc_s
from labeller.test_reads import claim_test_read, spend_test_read
from labeller.artefact import closed_loop_sentences, labelled_flights, opened_from
from labeller.faults import faulty_flights
from io_utils import utc_now, write_json_atomic
from traffic_windows.runways import airport_separation
from traffic_windows.scene import scenes_of
from ts_transformer.prior import training_files as files
from ts_transformer.prior.checkpoint import CLAIM_SPENT_BY, holds_written_claim, written_claim
from labeller.procedure import airport_finals
from ts_transformer.prior.selection import side
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative, this_checkout
from traffic_scene.grid import interval_rows
import import_roots


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--like", type=Path, required=True, help="a prior_free_generation directory")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--metar-root", type=Path, default=METAR_ROOT, help="<ICAO>/*.csv ASOS wind archives")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    like, out = (repo_path(p) for p in (args.like, args.out))
    if out.exists():
        raise SystemExit(f"{out} exists; a rollout readout is written once, into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        raise SystemExit("the tree has uncommitted changes; a rollout readout is run from a commit")
    if not (like / CLAIM_SPENT_BY).exists():
        raise SystemExit(f"{like} holds no {CLAIM_SPENT_BY}: only a written readout gives the flights")
    readout, stored = read_sentences(like)
    readout = {**readout, **{key: str(this_checkout(readout[key])) for key in ("instructions", "executor", "prior")}}
    if readout["smoke"] and not args.smoke:
        raise SystemExit(f"{like} is a smoke readout: only a --smoke rollout is made from it")
    instructions, executor, prior_dir = (Path(readout[key]) for key in ("instructions", "executor", "prior"))
    split, interval = readout["split"], float(readout["row_interval_s"])
    if split == "val" and args.smoke:
        raise SystemExit(f"{like} is a val readout: a smoke reads no val day (a val read is the formal run's, once)")
    if split == "test" and args.smoke:
        raise SystemExit(f"{like} is a test readout: a smoke reads no test day")
    if split == "val" and not holds_written_claim(prior_dir, files.CLAIM_READER, like):
        raise SystemExit(f"{like}: a readout of the val days that {prior_dir}'s written claim of its val read does not "
                         f"name ({written_claim(prior_dir, files.CLAIM_READER)}) (D85)")
    run(args.checkpoint, instructions, executor, split, interval, readout["selection"], sorted({s.index for s in stored}),
        out, metar_root=args.metar_root, device=resolve_device(args.device), git=git, smoke=args.smoke,
        like=repo_relative(like))
    return 0


def run(checkpoint: Path, instructions: Path, executor: Path, split: str, interval: float, selection: str,
        order: list[int], out: Path, *, metar_root: Path, device, git: dict, smoke: bool, like: str) -> dict:
    """Roll the baseline of ``checkpoint`` from the flights ``order`` (their places in ``split``'s signals) of the
    artefact ``instructions`` at the row interval ``interval``, the time limits by the executor spec ``executor``;
    judge, record and write into ``out`` (module docstring); ``selection`` the prior's rule for the sides. Returns the
    summary."""
    config, model, payload = load_checkpoint(checkpoint, device)
    trained = payload["data_identity"]
    source = opened_from(instructions)                    # a test artefact: the checkpoint's artefact is its source
    if not same_data(source or instructions, trained):
        named = instructions if source is None else f"{instructions}'s source {source}"
        raise SystemExit(f"{named} is not the artefact {checkpoint} was trained on (signals or sentences)")
    tables = load_wind_tables(metar_root)
    test_claim = None
    if split == "test":
        test_claim = claim_test_read(instructions, checkpoint, "baseline_evaluate", out,
                                     {"like": like, "metar_root": repo_relative(metar_root)})

    # the readout's own start (`autopilot.start.Start`, no executor check: nothing is flown): its spec, signals, candidates,
    # labelled lengths and start rows, and its refusal of closed-loop sentences another executor flew
    start = Start(instructions, split, interval, executor)
    params, spec, signals, geometries = start.params, start.words.spec, start.signals, start.geometries
    if abs(spec.step_s - config.step_s) > 1e-9 or start_row(interval) * interval_rows(interval, spec.step_s) != \
            config.history_rows - 1:
        raise SystemExit(f"{config.model}: {config.history_rows} history rows of {config.step_s} s are not the two-tier "
                         f"start's observation on the {spec.step_s} s rows")
    sentences = closed_loop_sentences(instructions, split, interval, spec)
    tracks = load_tracks(instructions, split, config.step_s, labelled_flights(instructions, split),
                         runway_table(geometries))
    place = {dataset_id: k for k, dataset_id in enumerate(tracks.dataset_ids)}
    every = interval_rows(interval, spec.step_s)
    missing = sorted(set(signals[i].airport for i in order) - set(tables))
    if missing:
        raise SystemExit(f"no METAR table under {metar_root} for {missing}")

    subjects, starts = [], {}
    for i in order:
        anchor = start.start_row_of(sentences[i], 0)
        limit_rows = int(replay.time_limit_s(int(start.lengths[i]), anchor, params, spec.step_s) // spec.step_s)
        starts[i] = anchor
        subjects.append(Subject(place[signals[i].dataset_id], anchor, limit_rows))
    traffic = Traffic.of(tracks) if config.reads_scene else None
    print(f"{config.model}: rolling {len(subjects)} {split} flights on {device}", flush=True)
    flown = roll(model, config, tracks, subjects, traffic=traffic, device=device)

    series = dict(zip(order, rebuild_series(instructions, [signals[i] for i in order])))
    faulty = faulty_flights(instructions, split)
    scenes = scenes_of(signals, instructions, split, spec, interval, geometries)
    separations = {code: airport_separation(g) for code, g in geometries.items()}
    finals = {code: airport_finals(g) for code, g in geometries.items()}
    rows, records, metrics, sides = [], [], [], {}
    for i, subject, predicted in zip(order, subjects, flown):
        flight, sentence = signals[i], sentences[i]
        before = tracks.positions[tracks.offsets[subject.flight] + subject.start_row - config.history_rows + 1:
                                  tracks.offsets[subject.flight] + subject.start_row + 1]
        track, start_utc = np.concatenate((before[-1:], predicted)), row0_utc_s(flight, sentence, every)
        judged = judge_track(before[:-1], track, geometries[flight.airport], sentence.withheld.runway_index,
                             series[i].scenario.initial.m, replay.flown_typecode(series[i]), spec,
                             CrossingWind(tables[flight.airport], start_utc))
        lost = separation_loss(track, judged.end_row, flight.dataset_id, sentence.withheld.runway_index, start_utc,
                               scenes[flight.airport], separations[flight.airport], finals[flight.airport], every,
                               spec.step_s, landed=judged.outcome == LANDED)
        recorded = not (judged.outcome == "dynamics_failure" and judged.end_row <= 1)
        error = {"ade_m": None, "fde_m": None}
        if recorded:
            record, metric = build_record(series[i], judged, anchor=starts[i], index=i, predictor=config.model,
                                          split=split, row_s=spec.step_s)
            records.append(record)
            metrics.append(metric)
            error = {"ade_m": metric["ade_m"], "fde_m": metric["fde_m"]}
        sides[i] = side(selection, sentence.withheld.outcome, i in faulty)
        rows.append({"index": i, "dataset_id": flight.dataset_id, "flight_key": series[i].scenario.source["flight_key"],
                     "airport": flight.airport, "stratum": sentence.withheld.stratum, "side": sides[i],
                     "outcome": judged.outcome, "end_row": judged.end_row, "limit_rows": subject.rows,
                     "crossing": judged.crossing, "recorded": recorded, "separation": lost, **error})

    out.mkdir(parents=True)
    write_batch(records, output_dir=out / "records",
                config_dict={"model": config.model, "horizon_mode": HORIZON_MODE, "prediction_output": PREDICTION_OUTPUT,
                             "baseline": config.to_dict()},
                flight_metrics=metrics, checkpoint=str(checkpoint), split=split, extra_summary={})
    report = out / "records" / "evaluation_report.json"
    subprocess.run([sys.executable, "-m", "evaluation", "--input", str(out / "records"), "--output", str(report),
                    "--metar-root", str(metar_root), "--computed-speed-is-ground-speed"],
                   cwd=REPO_ROOT, env=import_roots.child_env(), check=True)
    graded = {row["flight_key"]: row["verdict"] for row in json.loads(report.read_text(encoding="utf-8"))["trajectories"]}
    differ = sorted(row["flight_key"] for row in rows
                    if row["recorded"] and (row["outcome"] == "landed") != (graded[row["flight_key"]] == "pass"))
    summary = {**tally(rows, sides), "evaluation_agreement": {
        "rule": "a recorded flight's judge outcome landed ⇔ its record's evaluation verdict pass; they may differ only "
                "by the wind report read (the judge's at the crossing's UTC, the record's at the observed landing time)",
        "recorded": sum(row["recorded"] for row in rows), "differ": differ}}
    write_json_atomic(out / "config.json", {
        "schema": READOUT_SCHEMA, "written_utc": utc_now(), "checkpoint": repo_relative(checkpoint),
        "model": config.model, "like": like, "instructions": repo_relative(instructions),
        "executor": repo_relative(executor), "split": split, "row_interval_s": interval,
        "selection": selection, "flights": len(order), "metar_root": repo_relative(metar_root),
        "git": git, "smoke": smoke, "device": str(device),
        "rule": "rolled 8 rows a step from the 9 observed rows to the first predicted step, to the time limit; "
                "judged by the executor's events, R the landed runway, G false; the speed a ground speed plus the "
                "METAR headwind at the crossing's UTC; separation from the recorded traffic at each Δ step, as stage C "
                "judges a commanded aircraft (R the landed runway, G false)"})
    with open(out / "rows.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    write_json_atomic(out / "summary.json", summary)
    if test_claim is not None:
        spend_test_read(test_claim)
    print(json.dumps({"out": str(out), "flights": len(rows), "evaluation_differs": len(differ), **{
        side_name: cells["all"]["all"]["landed_share"] for side_name, cells in summary.items()
        if side_name != "evaluation_agreement"}}))
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
