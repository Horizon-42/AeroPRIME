"""The census of the recorded-traffic kinds on the select windows: the gate S6 before any training at a level above the
arrivals (design `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md` S6; the user, 2026-11-20).

ONE LEVEL A RUN (``--level``: arrivals, departures or all; above arrivals ``--artefact``, the recorded-traffic
artefact). The campaign's settings with that level fly the select windows of stage D's selection readout
(`Stage.selection`: the same window rule as the campaign, the windows drawn at that level), each with the separation
judge unchanged (`traffic_windows.judge`).

(a) ON THE RECORDS. Every aircraft of a window on its record (the commanded ones on theirs, `traffic_windows.answering.on_records`)
at every step the census judges (`multi.census.judged_steps`' steps: from the anchor's first predicted step to the
end of the commanded records, a commanded aircraft in the air), every pair of the judged set. By pair kind
(`PAIR_KINDS`: arr–arr … other–other): the steps with a loss of that kind, the losses (a pair at a step), the pairs
(distinct in a window) and the windows with one. A window's counts are its own: a loss in two windows is counted in
both.

(b) UNDER THE MODEL. The model of ``--round`` flies the windows as the selection readout flies them
(`multi_readout.read_batch`, each commanded aircraft with the numbers of draw 0). Its readout (`selection_summed`, the
sum over the airports) and, of every loss that holds a commanded aircraft (`multi.census.settled_losses` on the states
flown), its partner (``commanded``, or a recorded ``arrival``, ``departure`` or ``other``) and its class: ``excused``
(the pair ``recorded_only``: the same pair loses separation on the records at that step — it counts for nobody;
under the campaign's setting ``recorded_losses`` ``commanded`` the loop charges it, and it is counted ``charged``) or
``charged`` (every other pair). By partner and class: the losses and the commanded aircraft with one.

THE RUNWAY RULE (a count only; the judge is not changed): a loss between an arrival and a departure is one a runway
rule would allow when the departure's runway (the artefact's) and the arrival's runway in force at that step (R) are the
same strip, either end (`same_strip`): a departure ahead of an arrival, or both on the runway. A loss of two departures
off the same strip is counted the same way. An arrival with no runway in force, or an ``other`` aircraft, is never
allowed.

STAGE C (a ``ts-post-train-v1`` campaign; the user 2026-11-22: the census on stage C's current model). The windows
are stage C's selection readout's (`round_readout.selection_windows`, one commanded aircraft each) drawn at the level,
flown as that readout flies them (`round_readout.read_batch`: the readout's seed and draw 0, the readout's
temperature). (a) as above. (b) the window's own end: under stage C's rule the commanded aircraft answers for every
loss the separation rules make it responsible for (under the campaign's setting ``recorded_losses``
``commanded``: every loss with a recorded aircraft), and nothing is excused; a loss ends the window. Of every window
that ends in a loss, its partner's kind (``arrival``, ``departure`` or ``other``) and whether the same pair loses on
the records at that step too (``records_too``, else ``model_only``). The readout's record (`round_readout.counted_ends`)
by airport; at ``arrivals`` it is compared with the round's own selection readout (``round.json``) and the answer
recorded (``readout_is_rounds``): the same code and settings give the same readout.

The read is made from a clean tree, on CPU workers (as `waste_buffer_read`). Writes into ``--out`` (new):
``config.json``; ``census.json`` at the end.

    python learning/run_ts.py recorded_traffic_census --campaign outputs/learning/POOLED/multi/<campaign> --round 7 \\
        --level departures --artefact <the recorded-traffic artefact> --out <a new directory> --workers 8
    OMP_NUM_THREADS=1 python learning/run_ts.py recorded_traffic_census --campaign outputs/learning/POOLED/post/<campaign> \\
        --round 11 --level departures --artefact <the recorded-traffic artefact> --out <a new directory> --workers 12

Manual: runners.md (R105).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from data_roots import repo_path, repo_relative, this_checkout
from io_utils import utc_now, write_json_atomic
from ts_transformer.autopilot.closed_loop import require_conforming_closed_loop
from labeller.recorded_traffic import RECORD_NAME
from traffic_windows.multi import first_step_rows
from traffic_windows.recorded import AircraftAt, DEPARTURE, OTHER
from traffic_windows.scene import Window
from traffic_windows.traffic_levels import ARRIVALS, JUDGE_HELP, JUDGES_ABOVE_ARRIVALS, LEVELS, RecordedTraffic
from ts_transformer.campaign import multi_readout
from ts_transformer.campaign.multi_readout import selection_summed
from ts_transformer.campaign.multi_round import round_model, stage_d
from ts_transformer.campaign.multi_settings import multi_settings_of
from ts_transformer.campaign.round_loop import STAGE_C, done_rounds, inputs_here, round_model as stage_c_model, settings_of
from ts_transformer.campaign import round_readout
from ts_transformer.campaign.round_readout import counted_ends
from ts_transformer.campaign.round_settings import CAMPAIGN_SCHEMA, ON_SPEAK_DEVICE, CampaignPaths, Context, open_context
from ts_transformer.campaign.speaker_workers import Speakers, available_memory
from ts_transformer.campaign.multi_process import host_levels
from ts_transformer.campaign.window_loop import checked_edges
from ts_transformer.multi.census import judged_steps, loop_positions, settled_losses
from traffic_windows.answering import BY_RULES, Positions, answers, judged_step, on_records, over_of
from ts_transformer.repo_layout import git_state

#: The format of the read's files.
SCHEMA = "ts-recorded-traffic-census-v1"
#: The split read: the select days (never val, never test).
SPLIT = "select"
#: The kind of an aircraft that is not in the recorded-traffic artefact: a labelled arrival.
ARRIVAL = "arrival"
#: The short names of the kinds in a pair kind.
SHORT = {ARRIVAL: "arr", DEPARTURE: "dep", OTHER: "other"}
#: The pair kinds of (a), in order.
PAIR_KINDS = ("arr-arr", "arr-dep", "arr-other", "dep-dep", "dep-other", "other-other")
#: The partners of a commanded aircraft's loss in (b), and the classes.
PARTNERS = ("commanded", ARRIVAL, DEPARTURE, OTHER)
CLASSES = ("excused", "charged")
#: Stage C's (b): the partners of a window's loss (one commanded aircraft: never another) and whether the pair loses on
#: the records at that step too.
STAGE_C_PARTNERS = (ARRIVAL, DEPARTURE, OTHER)
STAGE_C_CLASSES = ("records_too", "model_only")


# ---- the kinds and the runway rule
def traffic_kinds(artefact: Path, split: str) -> dict[str, tuple[str, str | None]]:
    """The scene key (``<airport>:<key>``, `traffic_windows.recorded.traffic_track`) of every track of ``split`` in the
    recorded-traffic artefact → its kind and its runway (a departure's; None for ``other``)."""
    record = json.loads((artefact / RECORD_NAME).read_text(encoding="utf-8"))
    return {f"{t['airport']}:{t['key']}": (t["kind"], t["runway"]) for t in record["splits"][split]["tracks"]}


def pair_kind(a: str, b: str) -> str:
    """The pair kind of two aircraft kinds, in `PAIR_KINDS`' order."""
    order = (ARRIVAL, DEPARTURE, OTHER)
    first, second = sorted((a, b), key=order.index)
    return f"{SHORT[first]}-{SHORT[second]}"


_IDENT = re.compile(r"^(\d{1,2})([LCR]?)$")


def same_strip(a: str, b: str) -> bool:
    """Whether the runway ends ``a`` and ``b`` (idents such as ``17L``) are the same strip: the same end or its
    reciprocal (the number ± 18, L and R swapped)."""
    def strip(ident: str) -> frozenset[tuple[int, str]]:
        number, side = _IDENT.match(ident).groups()
        n = int(number)
        return frozenset({(n, side), ((n + 17) % 36 + 1, {"L": "R", "R": "L"}.get(side, side))})
    return strip(a) == strip(b)


class Kinds:
    """The kind and runway of a judged set's aircraft (`traffic_kinds`; an aircraft not in the artefact is an
    arrival) and the runway rule (module docstring)."""

    def __init__(self, tracks: Mapping[str, tuple[str, str | None]]) -> None:
        self.tracks = tracks

    def kind(self, key: str) -> str:
        return self.tracks[key][0] if key in self.tracks else ARRIVAL

    def allowed(self, aircraft: AircraftAt, i: int, j: int, idents: Sequence[str]) -> bool:
        """Whether the runway rule allows the loss of ``aircraft`` ``i`` and ``j`` (``idents``: the airport's runway
        candidates, the index R reads)."""
        kinds = sorted(((self.kind(aircraft.keys[k]), k) for k in (i, j)), key=lambda x: x[0] != DEPARTURE)
        (first, a), (second, b) = kinds
        if first != DEPARTURE:
            return False
        if second == DEPARTURE:
            return same_strip(self.tracks[aircraft.keys[a]][1], self.tracks[aircraft.keys[b]][1])
        if second != ARRIVAL or aircraft.runway_index[b] < 0:
            return False
        return same_strip(self.tracks[aircraft.keys[a]][1], idents[int(aircraft.runway_index[b])])


# ---- (a): on the records
def records_census(window: Window, kinds: Kinds, context: Any) -> dict[str, dict[str, int]]:
    """(a) of one window (module docstring): by pair kind, ``steps``, ``losses``, ``allowed`` (losses the runway rule
    allows), ``pairs`` and ``pairs_allowed`` (a pair allowed at every step of its loss)."""
    code = window.scene.geometry.code
    separation, finals, step_s = context.separations[code], context.finals[code], context.words.spec.step_s
    idents = [c.ident for c in window.scene.geometry.candidates]
    positions = on_records(window)
    first = int(first_step_rows(window)[0])
    last = int(round((positions.end_s - window.step0_s) / window.scene.interval_s))
    steps, losses, allowed = Counter(), Counter(), Counter()
    pairs: dict[tuple[str, str], tuple[str, bool]] = {}
    for step in range(first, last + 1):
        judged = judged_step(window, positions, step, separation, finals, step_s)
        if judged is None:
            continue
        aircraft, _, found = judged
        seen = set()
        for loss in found:
            keys = tuple(sorted((aircraft.keys[loss.i], aircraft.keys[loss.j])))
            kind = pair_kind(kinds.kind(keys[0]), kinds.kind(keys[1]))
            ok = kinds.allowed(aircraft, loss.i, loss.j, idents)
            seen.add(kind)
            losses[kind] += 1
            allowed[kind] += ok
            pairs[keys] = (kind, ok and pairs.get(keys, (kind, True))[1])
        steps.update(seen)
    pair_count = Counter(kind for kind, _ in pairs.values())
    pair_allowed = Counter(kind for kind, ok in pairs.values() if ok)
    return {kind: {"steps": steps[kind], "losses": losses[kind], "allowed": allowed[kind], "pairs": pair_count[kind],
                   "pairs_allowed": pair_allowed[kind]} for kind in PAIR_KINDS}


# ---- (b): under the model
def model_census(window: Window, positions: Positions, kinds: Kinds, context: Any) -> dict[str, dict[str, Any]]:
    """(b) of one window (module docstring), its commanded aircraft at ``positions`` (the states flown,
    `multi.census.loop_positions`; one that landed, judged over its threshold, is a recorded ``arrival`` partner but
    for the threshold rules on it, as `traffic_windows.answering.answers` reads it): by partner and class, ``losses``,
    ``allowed`` (the runway rule) and ``aircraft`` (the members, in the window's order, with one)."""
    code = window.scene.geometry.code
    separation, finals, step_s = context.separations[code], context.finals[code], context.words.spec.step_s
    idents = [c.ident for c in window.scene.geometry.candidates]
    members = {record.key: m for m, record in enumerate(window.commanded_all)}
    out = {f"{p}/{c}": {"losses": 0, "allowed": 0, "aircraft": set()} for p in PARTNERS for c in CLASSES}
    for judged in judged_steps(window, positions, separation, finals, step_s):
        over = over_of(judged.aircraft, judged.commanded)
        for item, pair in settled_losses(window, judged, positions.records, separation, finals, step_s):
            held = [answers(item.loss, k, judged.commanded, over) for k in range(len(judged.aircraft))]
            # under the setting recorded_losses "commanded" the loop charges a recorded_only loss too
            klass = "excused" if pair == "recorded_only" and context.recorded_losses == BY_RULES else "charged"
            for mine, other in ((item.loss.i, item.loss.j), (item.loss.j, item.loss.i)):
                if not held[mine]:
                    continue
                partner = "commanded" if held[other] else kinds.kind(judged.aircraft.keys[other])
                cell = out[f"{partner}/{klass}"]
                cell["losses"] += 1
                cell["allowed"] += kinds.allowed(judged.aircraft, item.loss.i, item.loss.j, idents)
                cell["aircraft"].add(members[judged.aircraft.keys[mine]])
    return {name: {**cell, "aircraft": sorted(cell["aircraft"])} for name, cell in out.items()}


#: The kinds of the read's windows, set in the parent before the workers are forked (they share it).
_KINDS: list[Kinds] = []


def read_batch(model: Any, context: Context, windows: Sequence[Window], places: Sequence[int], settings: Any,
               split: str, draw: int = 0) -> list[tuple[Any, ...]]:
    """A batch of the read (the windows at ``places``), flown as the selection readout flies it
    (`multi_readout.read_batch`): of each window, the readout's part (its ends, losses, steps judged and timing) and
    its (a) and (b) (module docstring)."""
    kinds = _KINDS[0]
    return multi_readout.read_batch(
        model, context, windows, places, settings, split, draw,
        extra=lambda window, ends, start: (
            records_census(window, kinds, context),
            model_census(window, loop_positions(window, ends, start, context.words), kinds, context)))


def stage_c_census(window: Window, end: Any, kinds: Kinds, context: Any) -> dict[str, dict[str, int]]:
    """Stage C's (b) of one window (module docstring): by partner and class, ``losses`` (1 for the window's loss, else
    0)."""
    out = {f"{p}/{c}": {"losses": 0} for p in STAGE_C_PARTNERS for c in STAGE_C_CLASSES}
    if end.loss is None:
        return out
    code = window.scene.geometry.code
    judged = judged_step(window, on_records(window), end.loss_step, context.separations[code], context.finals[code],
                         context.words.spec.step_s)
    pair = {window.commanded_all[0].key, end.other}
    too = judged is not None and any({judged[0].keys[loss.i], judged[0].keys[loss.j]} == pair for loss in judged[2])
    out[f"{kinds.kind(end.other)}/{'records_too' if too else 'model_only'}"]["losses"] = 1
    return out


def read_batch_c(model: Any, context: Context, windows: Sequence[Window], places: Sequence[int], settings: Any,
                 split: str, draw: int = 0) -> list[tuple[Any, ...]]:
    """A batch of the read of a stage C campaign (the windows at ``places``), flown as its selection readout flies
    it (`round_readout.read_batch`): of each window, its end (`WindowResult`), its (a) and its (b) (module
    docstring)."""
    kinds = _KINDS[0]
    ends = round_readout.read_batch(model, context, windows, places, settings, split, draw)
    return [(end, records_census(windows[p], kinds, context), stage_c_census(windows[p], end, kinds, context))
            for p, end in zip(places, ends, strict=True)]


def summed(cells: Sequence[Mapping[str, Mapping[str, Any]]]) -> dict[str, dict[str, int]]:
    """The sum of windows' (a) or (b) cells; a list of members becomes its length."""
    out: dict[str, Counter] = {}
    for cell in cells:
        for name, values in cell.items():
            row = out.setdefault(name, Counter())
            for key, value in values.items():
                row[key] += len(value) if isinstance(value, list) else value
            if "losses" in values:
                row["windows"] += values["losses"] > 0
    return {name: dict(row) for name, row in out.items()}


def readout_all(readout: Mapping[str, Any]) -> dict[str, Any]:
    """The selection readout (`selection_summed`) summed over the airports: windows, aircraft, outcomes, go-arounds,
    steps judged and the loss steps by pair (`traffic_windows.answering.PAIRS`)."""
    cells = [airport["all"]["all"] for airport in readout.values()]
    outcomes = sum((Counter(c["outcomes"]) for c in cells), Counter())
    return {"windows": sum(c["windows"] for c in cells), "aircraft": sum(c["aircraft"] for c in cells),
            "outcomes": dict(outcomes), "go_arounds": sum(c["go_arounds"] for c in cells),
            "steps_judged": sum(c["steps_judged"] for c in cells),
            "loss_steps": dict(sum((Counter(c["loss_steps"]) for c in cells), Counter())),
            "loss_windows": dict(sum((Counter(c["loss_windows"]) for c in cells), Counter()))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True, help="a stage C or stage D campaign's directory")
    parser.add_argument("--round", type=int, required=True, help="the round whose checkpoint flies (b)")
    parser.add_argument("--level", choices=LEVELS, required=True, help="the recorded traffic of the scenes")
    parser.add_argument("--artefact", type=Path, help="the recorded-traffic artefact (above arrivals only)")
    parser.add_argument("--judge-contract", choices=JUDGES_ABOVE_ARRIVALS, help=JUDGE_HELP)
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--workers", type=int, required=True, help="CPU workers (2 or more)")
    args = parser.parse_args(argv)
    campaign, out = (repo_path(p) for p in (args.campaign, args.out))
    if (args.artefact is None) != (args.level == ARRIVALS):
        parser.error(f"--artefact is given above {ARRIVALS!r} and only there")
    artefact = None if args.artefact is None else repo_path(args.artefact)
    traffic = RecordedTraffic(args.level, None if artefact is None else repo_relative(artefact), args.judge_contract)
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    stage_c = record["schema"] == CAMPAIGN_SCHEMA                # every other format: stage D's, refused by name there
    settings = replace(settings_of(record) if stage_c else multi_settings_of(record), recorded_traffic=traffic)
    if not 0 <= args.round < done_rounds(campaign):
        parser.error(f"{campaign} holds no checkpoint of round {args.round}")
    if args.workers < 2:
        parser.error("--workers is at least 2 (Speakers)")
    if out.exists():
        parser.error(f"{out} exists: the read writes into a new directory")
    git = git_state()
    if git["dirty"]:
        parser.error("the read needs a clean tree")
    inputs = inputs_here(record["inputs"])
    paths = CampaignPaths.of(inputs)
    _, opened, _ = require_conforming_closed_loop(paths.instructions, paths.executor)  # this machine's build, checked
    checked_edges(paths.edges_reference)
    cpu = torch.device("cpu")
    context = open_context(paths, cpu, masks=settings.masks, variation=settings.executor_variation,
                           recorded_traffic=traffic, recorded_losses=settings.recorded_losses,
                           formal=True, data=False, splits=(SPLIT,))
    _KINDS[:] = [Kinds({} if artefact is None else traffic_kinds(this_checkout(traffic.artefact), SPLIT))]
    # one stage: the workers are checked against it
    stage = replace(STAGE_C, read_batch=read_batch_c) if stage_c else replace(stage_d(), read_batch=read_batch)
    windows = stage.selection(context, settings, SPLIT)
    places = stage.batches(windows, settings)
    budget, deferred = (None, ()) if stage_c else host_levels(args.workers, available_memory(cpu)["host"])
    out.mkdir(parents=True)
    write_json_atomic(out / "config.json", {
        "schema": SCHEMA, "written_utc": utc_now(), "campaign": str(campaign), "round": args.round,
        "recorded_traffic": traffic.record(), "settings": inputs["settings"], "instructions": str(paths.instructions),
        "executor": str(paths.executor), "git": git, "checks": opened["checks"], "workers": args.workers,
        "host_budget": budget, "deferred": deferred, "windows": len(windows), "batches": len(places)})
    speakers = Speakers(context, settings, args.workers, cpu, stage=stage, host_budget=budget, deferred=deferred,
                        selection={SPLIT: windows})
    started = time.monotonic()
    try:
        model = (stage_c_model if stage_c else round_model)(context, settings, campaign, args.round).eval()
        read = speakers.read(model, windows, places, SPLIT, 0, ON_SPEAK_DEVICE)
    finally:
        speakers.close()
    parts = [part for batch in read for part in batch]
    if stage_c:
        write_json_atomic(out / "census.json", stage_c_result(args, campaign, windows, places, read, parts, started))
        return 0
    readout = selection_summed(windows, places, [[part[:4] for part in batch] for batch in read])
    result = {"schema": SCHEMA, "written_utc": utc_now(), "level": args.level, "windows": len(windows),
              "seconds": round(time.monotonic() - started, 1),
              "records": summed([part[4] for part in parts]), "model": summed([part[5] for part in parts]),
              "readout": readout_all(readout), "readout_by_airport": readout}
    write_json_atomic(out / "census.json", result)
    print(json.dumps({k: result[k] for k in ("level", "windows", "seconds", "records", "model", "readout")}),
          flush=True)
    return 0


def stage_c_result(args: argparse.Namespace, campaign: Path, windows: Sequence[Window], places: Sequence[Sequence[int]],
                   read: Sequence[Sequence[tuple[Any, ...]]], parts: Sequence[tuple[Any, ...]], started: float
                   ) -> dict[str, Any]:
    """The census of a stage C campaign (module docstring), printed in short."""
    readout = counted_ends(windows, places, [[part[0] for part in batch] for batch in read])
    held = json.loads((campaign / f"round_{args.round}" / "round.json").read_text(encoding="utf-8"))
    rounds = json.loads(json.dumps(readout)) == held["selection_readout"] if args.level == ARRIVALS else None
    outcomes = sum((Counter(c["outcomes"]) for c in readout.values()), Counter())
    result = {"schema": SCHEMA, "written_utc": utc_now(), "stage": "C", "level": args.level, "windows": len(windows),
              "seconds": round(time.monotonic() - started, 1), "readout_is_rounds": rounds,
              "records": summed([part[1] for part in parts]), "model": summed([part[2] for part in parts]),
              "readout": {"windows": len(windows), "outcomes": dict(outcomes)}, "readout_by_airport": readout}
    print(json.dumps({k: result[k] for k in ("level", "windows", "seconds", "readout_is_rounds", "records", "model",
                                             "readout")}), flush=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
