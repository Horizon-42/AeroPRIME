"""A published Training set's flights as evaluation records, for the viewer's Evaluate view: each flight the Learning
view draws, flown again by the live executor's own setup and graded by the evaluation package (the user, 2026-11-14:
"把 learning 里面导出的集合它们的航迹也要导出 名称要一一对应").

WHICH FLIGHTS. One set (``--stage``, ``--set-id``) at each airport of ``--airport``: stage A's closed-loop sentences
(``index_v5.json``: every flight at each Δ of its ``closedLoop``), stage B's prior sentences (``index_prior_v3.json``:
every sample), stage C's and D's commanded aircraft (``index_post_v5.json`` / ``index_multi_v3.json``: each commanded
aircraft of each window, in each round of the set's ``model.rounds``; the recorded traffic is not a record). Each is one
item of a VARIANT — what the view's experiment picker lists as a run's variant (`VARIANT`): A ``dt<Δ>``, B ``sample_<k>``,
C and D ``round_<r>_<window kind>`` — and of the split its flight is of. The comparison view groups a category's records
by flight (`flight_scenarios.flight_key`), so a flight a variant holds twice (one flight commanded in two windows) goes
for its second time into the variant ``<variant>_repeated``.

FLOWN AS THE LIVE EXECUTOR FLIES IT. Each item is set up as the Training view's live segments set it up (`backend`
``set_flown``, `prior.on_words`, `window.moved_start` / `window.taken_over`) and flown whole with the single-flight
executor (`training_flights.fly_single`): to its outcome, judged as the replay judges it (`replay.judge_batch`), or — a
window that ended at a loss of separation — to the export's last state there, unjudged. It must fly as the set shows it:
within the executor's bound of the export's flown track and to its outcome and end cycle (`fly.apart_from_exported`,
as the live segments check); otherwise nothing is written. No conformance check runs here (as in `check_live`).

RECORDED AND GRADED. Each item's track from its start (`executor_records.executor_track`; its first state the start's,
the series row of its first predicted step, or of its K-th Δ row when taken over) is a control-path record against the
observed flight (`build_record`) — none for a dynamics failure in the first cycle or an aircraft taken over at the end
of its observed track (no observed row after its start: nothing to compare with), each counted by its reason
(`unrecorded`), written per variant, split and
airport (``records/<variant>/<split>/<ICAO>``, `write_batch`) and graded by the evaluation package without wind
(`evaluate_records`), as the two-tier model's flights are. An approach crossing of another runway than the observed
flight's is graded again on the runway it crossed (``landed_runway/<variant>/<split>/<ICAO>``,
`executor_records.grade_on_landed_runway`, as `generation_records`, R97). Beside the records,
``lost_separation.json`` (`LOST_SEPARATION_FILE`): each record's first loss of separation its aircraft answered for, in
seconds on the record's clock, or null (the Evaluate view draws its track red from there; the user, 2026-11-15). With
``--recorded-losses`` (a stage C or D set the qualitative cases wrote, their ``recorded_losses.json``) also
``recorded_lost_separation.json`` (`RECORDED_LOST_SEPARATION_FILE`): each record's first loss of separation on its
aircraft's RECORD (the observed flight), on the same clock, or null (the Evaluate view draws the observed track red from
there; the user, 2026-11-16).

``records.json`` (`RECORDS_SCHEMA`): the set (stage, id, its name in each airport's index, the sample's source and model
blocks), one row per item, and per variant × split × airport the counts, verdicts, the pass rate on the observed runway
and on the landed runway (over every item: one not recorded does not pass) and ADE / FDE. Read-only but for ``--out``.

    ./py -m aeroviz_backend.autopilot_segment.set_records --stage B --set-id prior_b22_base_select_20261114 --out <new dir>
        [--airport KRDU …] [--recorded-losses <qualitative cases' recorded_losses.json>]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

import aeroviz_backend.paths  # noqa: F401 — `ts_transformer` lives under learning/

from data_roots import PUBLISHED_AIRPORTS_ROOT
from executor.inputs import FlightInputs
from executor.variation import VariationSetting, flown_params
from io_utils import utc_now, write_json_atomic
from landing_judge import Outcome
from labeller import training_files as stage_a_files
from labeller.flights import rebuild_series
from traffic_scene.grid import interval_rows
from ts_transformer.autopilot import replay
from ts_transformer.campaign import training_flights
from ts_transformer.campaign.executor_records import (
    EVAL_SUFFIX, build_record, evaluate_records, executor_track, grade_on_landed_runway, observed_series_metrics,
    write_batch,
)
from ts_transformer.post.reward import LOST_SEPARATION
from ts_transformer.prior import training_files as prior_files
from ts_transformer.repo_layout import git_state, repo_relative, this_checkout

from aeroviz_backend.autopilot_segment.backend import AutopilotSegmentBackend, stage_a_service
from aeroviz_backend.autopilot_segment.fly import FlownSegment, apart_from_exported
from aeroviz_backend.autopilot_segment.prior import on_words
from aeroviz_backend.autopilot_segment.request import require_split
from aeroviz_backend.autopilot_segment.window import STAGE_FILES as WINDOW_STAGE_FILES
from aeroviz_backend.autopilot_segment.window import START, is_moved, moved_start, set_variation, taken_over

#: v3 (2026-11-16): ``recorded_losses`` (the file given, or null) and, with it, each row's ``recorded_lost_separation_s``;
#: v2 (2026-11-15): each row's ``lost_separation_s`` (the Evaluate view's colours of a loss of separation, the user);
#: v1 (2026-11-14).
RECORDS_SCHEMA = "ts-learning-set-records-v3"
#: MIRROR of `ts_transformer.experiments.qualitative_cases.RECORDED_LOSSES_SCHEMA` (the backend does not import the
#: experiments).
RECORDED_LOSSES_SCHEMA = "ts-qualitative-recorded-losses-v1"
#: Each stage's index files (C and D: the live window segments').
STAGE_FILES = {"A": stage_a_files.FILES, "B": prior_files.FILES, **WINDOW_STAGE_FILES}
#: The name each stage's records carry as their predictor (the record's ``model``): stage A's sentences are the
#: labeller's, flown by the executor (`executor_replay.PREDICTOR`); B's the base prior's (`generation_records.PREDICTOR`);
#: C's and D's a campaign's post-trained prior.
PREDICTOR = {"A": "executor", "B": "prior", "C": "campaign-c", "D": "campaign-d"}
#: Every item flies a whole sentence (`executor_replay.HORIZON`), its records control-path records.
HORIZON = "sentence"
PREDICTION_OUTPUT = "control"
#: The suffix of a variant's second appearances of a flight (module docstring).
REPEATED = "_repeated"
AIRPORTS = ("KMSY", "KRDU", "KSJC", "KSMF", "KSTL")


@dataclass
class Item:
    """One flight of a set to fly: its variant and split, the flight, and how it is set up and checked."""

    variant: str
    label: str
    split: str
    dataset_id: str
    #: (batch, inputs, j, the checked comparison of a flown result, the cycle a window's loss of separation stopped it,
    #: the flight's observed signals from row 0 as the set holds them — never moved: the record's reference)
    setup: Callable[[], tuple[replay.Batch, Any, int, Callable[[FlownSegment], dict[str, Any]], int | None, Any]]
    detail: dict[str, Any]
    #: the executor variation the set's campaign flew the flight under (`window.set_variation`; None: the spec's values,
    #: every stage A and B item)
    variation: VariationSetting | None = None


def round_label(which: Any) -> str:
    return "the campaign's start model" if which == START else f"round {which}"


def stage_a_items(sample: dict[str, Any], service: AutopilotSegmentBackend, opened: tuple) -> list[Item]:
    """Every flight of a stage A set at each Δ of its closed loop, flown on its stored sentence."""
    instructions, params, words = opened
    items = []
    for flight in sample["flights"]:
        for interval in flight["closedLoop"]:
            def setup(flight=flight, interval=float(interval)):
                flown_set = service.set_flown(sample, flight["split"], interval, instructions, params, words)
                j = flown_set.position[flight["datasetId"]]
                batch, exported = flown_set.batch, flight["closedLoop"][f"{interval:g}"]["replay"]
                return (batch, flown_set.inputs, j,
                        lambda result: apart_from_exported(result, exported, batch, j, words.spec.step_s), None,
                        flown_set.batch.observed[j])
            items.append(Item(f"dt{float(interval):g}", f"closed loop at Δ {float(interval):g} s", flight["split"],
                              flight["datasetId"], setup, {"rowIntervalS": float(interval), LOST_SEPARATION_S: None}))
    return items


def stage_b_items(sample: dict[str, Any], service: AutopilotSegmentBackend, opened: tuple) -> list[Item]:
    """Every prior sentence of a stage B set, on its flight's closed-loop setup told the prior's words."""
    instructions, params, words = opened
    interval = float(sample["model"]["rowIntervalS"])
    items = []
    for flight in sample["flights"]:
        for said in flight["prior"]:
            def setup(flight=flight, said=said):
                flown_set = service.set_flown(sample, flight["split"], interval, instructions, params, words)
                j = flown_set.position[flight["datasetId"]]
                batch, _ = on_words(flown_set.batch, j, flown_set.sentences[j], np.array(said["words"], dtype=np.int16),
                                    words)
                return (batch, flown_set.inputs, j,
                        lambda result: apart_from_exported(result, said, batch, j, words.spec.step_s), None,
                        flown_set.batch.observed[j])
            items.append(Item(f"sample_{said['sample']}", f"sample {said['sample']}", flight["split"],
                              flight["datasetId"], setup, {"sample": said["sample"], LOST_SEPARATION_S: None}))
    return items


def window_items(sample: dict[str, Any], service: AutopilotSegmentBackend, opened: tuple) -> list[Item]:
    """Every commanded aircraft of every window of a stage C or D set in each round, set up as the live window segment
    sets it up (`window.WindowSegments.fly`): taken over after its given rows, or its start moved, then told the round's
    words; a window that ended at a loss of separation stopped at the export's last state."""
    instructions, params, words = opened
    interval = float(sample["model"]["rowIntervalS"])
    every = interval_rows(interval, words.spec.step_s)
    flights = {flight["datasetId"]: flight for flight in sample["flights"]}
    items = []
    for place, window in enumerate(sample["windows"]):
        for aircraft in window["commanded"]:
            flight = flights[aircraft["datasetId"]]
            for said in aircraft["rounds"]:
                given, rest = divmod(said["flownFromRow"] - flight["closedLoop"][f"{interval:g}"]["flownFromRow"], every)
                if given < 0 or rest:
                    raise ValueError(f"window {place}'s {aircraft['datasetId']} is flown from state row "
                                     f"{said['flownFromRow']}, not a Δ row at or after its first predicted step")

                def setup(flight=flight, aircraft=aircraft, said=said, given=given):
                    flown_set = service.set_flown(sample, flight["split"], interval, instructions, params, words)
                    j = flown_set.position[flight["datasetId"]]
                    batch, inputs, sentence = flown_set.batch, flown_set.inputs, flown_set.sentences[j]
                    grid = np.array(said["words"], dtype=np.int16)
                    if given:
                        if is_moved(aircraft["startMove"]):
                            raise ValueError(f"{flight['datasetId']} is taken over and its start moved (D232)")
                        batch, _ = taken_over(batch, j, sentence, grid, given, words)
                        inputs = batch.inputs(params.start_rule, training_flights.CPU, params.airframe)
                    else:
                        if is_moved(aircraft["startMove"]):
                            batch, inputs = moved_start(batch, j, aircraft["startMove"], params)
                        batch, _ = on_words(batch, j, sentence, grid, words)
                    stop = said["track"]["lastCycle"] if said["outcome"] == LOST_SEPARATION else None
                    return (batch, inputs, j,
                            lambda result: apart_from_exported(result, said, batch, j, words.spec.step_s), stop,
                            flown_set.batch.observed[j])
                kind = window["kind"]
                items.append(Item(f"round_{said['round']}_{kind}", f"{round_label(said['round'])} · {kind} windows",
                                  flight["split"], aircraft["datasetId"], setup,
                                  {"window": place, "windowKind": kind, "round": said["round"], "takenOverRows": given,
                                   "startMoved": is_moved(aircraft["startMove"]), "shiftS": aircraft["shiftS"],
                                   LOST_SEPARATION_S: answered_on_record_s(window, aircraft, said["round"],
                                                                           given * interval)},
                                  variation=set_variation(sample)))
    return items


ITEMS = {"A": stage_a_items, "B": stage_b_items, "C": window_items, "D": window_items}
#: An item's detail (and so its row's): the first loss of separation its aircraft answered for, in seconds on its record's
#: clock (`answered_on_record_s`; None: none — stage A and B items fly alone).
LOST_SEPARATION_S = "lost_separation_s"
#: Beside each variant × split × airport's records: every record's ``lost_separation_s`` by its stem (the comparison
#: builder's ``--lost-separation``).
LOST_SEPARATION_FILE = "lost_separation.json"
#: With ``--recorded-losses``, an item's detail: the first loss of separation on its aircraft's record, s on its record's
#: clock (`recorded_on_record_s`), and its file beside the records (the comparison builder's
#: ``--recorded-lost-separation``).
RECORDED_LOST_SEPARATION_S = "recorded_lost_separation_s"
RECORDED_LOST_SEPARATION_FILE = "recorded_lost_separation.json"


def recorded_on_record_s(sample: dict[str, Any], losses: list[dict[str, float | None]], item: Item,
                         interval_s: float) -> float | None:
    """``item``'s first loss of separation on its aircraft's record (``losses``: the set's windows at this airport, each
    commanded aircraft's time on the window's clock or None, `qualitative_cases`), in seconds on its record's clock — as
    `answered_on_record_s`: from its first predicted step, or its given Δ rows later when taken over."""
    place = item.detail["window"]
    time_s = losses[place][item.dataset_id]
    if time_s is None:
        return None
    aircraft = next(a for a in sample["windows"][place]["commanded"] if a["datasetId"] == item.dataset_id)
    return time_s - aircraft["firstStepS"] - item.detail["takenOverRows"] * interval_s


def recorded_losses_of(path: Path, set_id: str, airport: str, sample: dict[str, Any]) -> list[dict[str, float | None]]:
    """The set's windows at ``airport`` from the qualitative cases' ``recorded_losses.json``, refused by name unless it
    names every window of the sample in its order and each window's commanded aircraft."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != RECORDED_LOSSES_SCHEMA:
        raise ValueError(f"{path}: schema {data.get('schema')!r}, expected {RECORDED_LOSSES_SCHEMA!r}")
    windows = data["sets"].get(set_id, {}).get(airport)
    if windows is None:
        raise ValueError(f"{path}: no windows of set {set_id} at {airport}")
    held = [sorted(a["datasetId"] for a in entry["commanded"]) for entry in sample["windows"]]
    if [sorted(window) for window in windows] != held:
        raise ValueError(f"{path}: set {set_id} at {airport} is not the sample's windows and commanded aircraft")
    return windows


def answered_on_record_s(window: dict[str, Any], aircraft: dict[str, Any], round_: Any, given_s: float) -> float | None:
    """The first loss of ``window``'s round ``round_`` that ``aircraft`` answered for (is responsible for), in seconds on
    its record's clock, or None when it answered for none. A loss's ``timeS`` and the aircraft's ``firstStepS`` (its first
    predicted step) are on the window's clock; the record starts at that step, or ``given_s`` (its given Δ rows) later
    when taken over (`executor_records.executor_track`)."""
    ends = [entry for entry in window["rounds"] if entry["round"] == round_]
    if len(ends) != 1:
        raise ValueError(f"the window holds {len(ends)} ends of round {round_!r}")
    times = [loss["timeS"] for loss in ends[0]["losses"] if aircraft["datasetId"] in loss["answering"]]
    return min(times) - aircraft["firstStepS"] - given_s if times else None


def with_repeats(items: Sequence[Item]) -> list[Item]:
    """A flight's second item in one variant and split moved to the variant ``<variant>_repeated`` (module docstring);
    a third is refused by name (none in the published sets)."""
    seen: Counter = Counter()
    out = []
    for item in items:
        key = (item.variant, item.split, item.dataset_id)
        seen[key] += 1
        if seen[key] > 2:
            raise ValueError(f"{item.dataset_id} is in variant {item.variant} three times: one repeat variant holds one")
        if seen[key] == 2:
            item = Item(item.variant + REPEATED, item.label + " · repeated flights", item.split, item.dataset_id,
                        item.setup, item.detail)
        out.append(item)
    return out


def fly_item(item: Item, params: Any, words: Any
             ) -> tuple[replay.Batch, FlightInputs, int, Any, Outcome, dict[str, Any], Any]:
    """The item flown whole and checked against the set (module docstring): the batch, the flight's own inputs (index
    0, as `training_flights.fly_single` flies it), its place in the batch, what the executor flew, its outcome (a
    window's loss of separation: ``lost_separation`` at the export's last state) and how far it flew from what the set
    shows, and the flight's observed signals (`Item.setup`)."""
    batch, inputs, j, compare, stop, observed = item.setup()
    flown, stopped = training_flights.fly_single(batch, inputs, j, flown_params(params, item.variation, item.dataset_id),
                                                 words, stop_cycle=stop)
    if stopped:
        last = int(flown.done_cycle[0]) + 1
        if last != stop:
            raise ValueError(f"{item.dataset_id}: stopped at state {last}, the export's window ended at {stop}")
        verdict = None
        outcome = Outcome(outcome=LOST_SEPARATION, end_row=stop, crossing=None, limits={})
    else:
        verdict = replay.judge_batch(replay.subset(batch, [j]), flown, words)[0]
        outcome = Outcome(outcome=verdict.outcome, end_row=verdict.end_row, crossing=verdict.crossing,
                          limits=verdict.limits)
    # flown whole: no word's segment (the comparisons read the flight, its stop and its verdict)
    apart = compare(FlownSegment(segment=None, flown=flown, stopped=stopped, verdict=verdict, fly_s=0.0, judge_s=0.0))
    one = FlightInputs(**{f.name: getattr(inputs, f.name)[j: j + 1] for f in dataclasses.fields(FlightInputs)})
    return batch, one, j, flown, outcome, apart, observed


#: Why an item has no record (`unrecorded`): a dynamics failure in its first cycle leaves no state; an aircraft taken over
#: at the end of its observed track (D232: its K-th Δ row its last observed rows) has no observed row after its start to
#: be compared with.
NO_STATE = "dynamics failure in the first cycle"
NO_REFERENCE = "no observed row after its start"


def unrecorded(outcome: Outcome, anchor: int, observed_rows: int) -> str | None:
    """Why an item flown from the observed row ``anchor`` (of ``observed_rows``) has no record, or None."""
    if outcome.outcome == "dynamics_failure" and outcome.end_row <= 1:
        return NO_STATE
    if anchor + 1 >= observed_rows:
        return NO_REFERENCE
    return None


def _stats(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(array)), "mean": float(array.mean()), "p95": float(np.percentile(array, 95)),
            "count": int(len(array))}


def block(rows: Sequence[dict[str, Any]], verdicts: dict[str, str], landed: dict[str, str]) -> dict[str, Any]:
    """One variant × split × airport: ``rows`` its items, ``verdicts`` the evaluation's by record stem on the observed
    runway, ``landed`` the verdicts of those graded again on the runway they crossed."""
    recorded = [row for row in rows if row["recorded"]]
    on_observed = Counter(verdicts[row["stem"]] for row in recorded)
    on_landed = Counter(landed.get(row["stem"], verdicts[row["stem"]]) for row in recorded)
    return {"items": len(rows), "recorded": len(recorded),
            "unrecorded": dict(sorted(Counter(row["unrecorded"] for row in rows if not row["recorded"]).items())),
            "outcomes": dict(sorted(Counter(row["outcome"] for row in rows).items())),
            "verdicts": dict(sorted(on_observed.items())), "pass_rate": on_observed["pass"] / len(rows),
            "pass_rate_landed_runway": on_landed["pass"] / len(rows),
            "graded_again": {"items": len(landed), "verdicts": dict(sorted(Counter(landed.values()).items()))},
            "ade_m": _stats([row["ade_m"] for row in recorded]), "fde_m": _stats([row["fde_m"] for row in recorded])}


def airport_records(stage: str, airport: str, sample: dict[str, Any], service: AutopilotSegmentBackend, opened: tuple,
                    out: Path, started: float, recorded_losses: list[dict[str, float | None]] | None = None
                    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Every item of one airport's set flown, recorded per variant and split, graded: the variants' blocks and labels,
    and the rows. ``recorded_losses``: the set's windows' losses on the records (`recorded_losses_of`), put on each
    item."""
    instructions, params, words = opened
    items = with_repeats(ITEMS[stage](sample, service, opened))
    if recorded_losses is not None:
        interval_s = float(sample["model"]["rowIntervalS"])
        for item in items:
            item.detail[RECORDED_LOST_SEPARATION_S] = recorded_on_record_s(sample, recorded_losses, item, interval_s)
    series: dict[str, Any] = {}             # each flight's observed series, rebuilt once
    groups: dict[tuple[str, str], list[Item]] = {}
    for item in items:
        groups.setdefault((item.variant, item.split), []).append(item)
    rows: list[dict[str, Any]] = []
    blocks: dict[str, Any] = {}
    for (variant, split), members in sorted(groups.items()):
        records, metrics, variant_rows = [], [], []
        for index, item in enumerate(members):
            batch, one, j, flown, outcome, apart, observed = fly_item(item, params, words)
            if item.dataset_id not in series:
                series[item.dataset_id] = rebuild_series(instructions, [observed])[0]
            flight_series = series[item.dataset_id]
            geometry = batch.geometries[j]     # the airport's: every item of the call is of one airport
            row = {"airport": airport, "variant": variant, "split": split, "dataset_id": item.dataset_id,
                   "flight_key": flight_series.scenario.source["flight_key"], **item.detail,
                   "outcome": outcome.outcome, "apart": apart, "observed_runway": flight_series.scenario.source["runway"],
                   "crossed_runway": (geometry.candidates[outcome.crossing["runway_index"]].ident
                                      if outcome.outcome in training_flights.APPROACH_OUTCOMES else None),
                   "stem": None, "ade_m": None, "fde_m": None}
            row["unrecorded"] = unrecorded(outcome, batch.sentences[j].first_row, len(flight_series.times))
            row["recorded"] = row["unrecorded"] is None
            if row["recorded"]:
                track = executor_track(flown, 0, outcome, one, flight_series,
                                       anchor=batch.sentences[j].first_row)
                records.append(build_record(flight_series, track, index=index, model_name=PREDICTOR[stage],
                                            horizon_mode=HORIZON, split=split))
                metrics.append(observed_series_metrics(flight_series, track))
                row.update(stem=records[-1].stem, ade_m=metrics[-1]["ade_m"], fde_m=metrics[-1]["fde_m"])
            variant_rows.append(row)
        directory = out / "records" / variant / split / airport
        write_batch(records, output_dir=directory, flight_metrics=metrics, checkpoint=None, split=split,
                    config_dict={"model": PREDICTOR[stage], "horizon_mode": HORIZON,
                                 "prediction_output": PREDICTION_OUTPUT},
                    extra_summary={"learning_set": {"stage": stage, "set_id": sample["setId"], "variant": variant}})
        write_json_atomic(directory / LOST_SEPARATION_FILE,
                          {row["stem"]: row[LOST_SEPARATION_S] for row in variant_rows if row["recorded"]})
        if recorded_losses is not None:
            write_json_atomic(directory / RECORDED_LOST_SEPARATION_FILE,
                              {row["stem"]: row[RECORDED_LOST_SEPARATION_S] for row in variant_rows if row["recorded"]})
        verdicts = {t["file"].removesuffix(EVAL_SUFFIX): t["verdict"] for t in evaluate_records(directory)["trajectories"]}
        again = [row for row in variant_rows if row["recorded"] and row["crossed_runway"] not in (None,
                                                                                                  row["observed_runway"])]
        landed = (grade_on_landed_runway(again, directory, out / "landed_runway" / variant / split / airport,
                                         geometry, split) if again else {})
        blocks.setdefault(variant, {"label": members[0].label, "splits": {}})["splits"][split] = block(
            variant_rows, verdicts, landed)
        rows += variant_rows
        print(f"  {airport} {variant} {split}: {len(variant_rows)} items, pass "
              f"{blocks[variant]['splits'][split]['pass_rate']:.3f}, {time.perf_counter() - started:.0f} s", flush=True)
    return blocks, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--stage", required=True, choices=sorted(STAGE_FILES))
    parser.add_argument("--set-id", required=True)
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--airport", nargs="+", default=list(AIRPORTS))
    parser.add_argument("--root", type=Path, default=PUBLISHED_AIRPORTS_ROOT)
    parser.add_argument("--recorded-losses", type=Path, default=None,
                        help="a stage C or D set of the qualitative cases: their recorded_losses.json")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    args = parser.parse_args(argv)
    if args.recorded_losses is not None and args.stage not in ("C", "D"):
        parser.error("--recorded-losses belongs to a stage C or D set: its windows' records")
    if args.out.exists():
        parser.error(f"{args.out} exists; records are written once, into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("the tree has uncommitted changes; records are written from a commit")
    files = STAGE_FILES[args.stage]
    service = stage_a_service(args.root)
    started = time.perf_counter()
    airports, rows = {}, []
    for airport in args.airport:
        entry, sample = files.listed_set(args.root / airport / "training", airport, args.set_id)
        instructions = this_checkout(sample["source"]["instructions"])
        flying = service.prior.flying(sample) if args.stage == "B" else service
        for item_split in {flight["split"] for flight in sample["flights"]}:
            require_split(item_split, flying.splits)
        _, _, params, _, words = service.executor_for(sample)
        recorded = (None if args.recorded_losses is None
                    else recorded_losses_of(args.recorded_losses, args.set_id, airport, sample))
        blocks, airport_rows = airport_records(args.stage, airport, sample, flying, (instructions, params, words),
                                               args.out, started, recorded)
        airports[airport] = {"name": entry["name"], "sample": repo_relative(args.root / airport / "training"
                                                                            / entry["file"]),
                             # stage A's sets carry no model: their sentences are the labeller's
                             "source": sample["source"], "model": None if args.stage == "A" else sample["model"],
                             "variants": blocks}
        rows += airport_rows
    write_json_atomic(args.out / "records.json", {
        "schema": RECORDS_SCHEMA, "written_utc": utc_now(), "git": git, "smoke": args.smoke,
        "set": {"stage": args.stage, "id": args.set_id, "index_file": files.index_file},
        "recorded_losses": None if args.recorded_losses is None else repo_relative(args.recorded_losses),
        "predictor": PREDICTOR[args.stage], "horizon": HORIZON,
        "graded": "the evaluation package without wind, on the observed flight's runway; an approach crossing of "
                  "another runway graded again there",
        "airports": airports, "rows": rows})
    print(f"records → {args.out} ({len(rows)} items, {time.perf_counter() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
