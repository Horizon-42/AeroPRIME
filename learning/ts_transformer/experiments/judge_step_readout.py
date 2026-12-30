"""The separation judge's step, measured (the user, 2026-11-24): what a stage C model's select readout would read if
the separation judge also judged the 2 s rows between its Δ steps.

The loop judges separation once a Δ step (`window_loop.WindowLoop.step`, Δ = 4 s), at the row flown to; the flown
states are on the 2 s rows (`WindowResult.states`), so every other row is never judged. A judge of every 2 s row that
leaves the loop's inputs alone (the separation mask and the traffic features read the Δ rows only) changes nothing
before a window's first loss: the window flies the same rows up to there. So one flight of the readout gives both
answers exactly: the loop's (its end), and the 2 s judge's (the same end, unless a row between two Δ steps loses
separation first, where the window ends `lost_separation` at that row).

THE FLIGHT. The model of ``--round`` (a number, or ``start``: the campaign's start) flies the select windows of the
campaign's selection readout (`round_readout.selection_windows`) once, as that readout flies them
(`round_readout.read_batch`: draw 0, the readout's seed), on CPU workers (`Speakers`).

THE ROWS BETWEEN. Of each window, every 2 s row of its flown states after its first predicted step that is not a Δ
row, up to its last row in the air: the loss row of a window the loop ended in the air, else the row before its
last state (the executor ended it at its last state). The commanded aircraft at that row's state (the state before it
2 s earlier), its R and G those of the words said before the row (`multi.census.words_in_force`: the words of the Δ
step it flies in); the recorded aircraft at that row on their records (`Recorded.at_step` at a 2 s step: a recorded
arrival's last step is its last row). An aircraft the executor ended `landed` at a last state between two Δ rows is
judged there over its threshold on its landed runway, the judgement a 2 s loop would make there (`WindowLoop._judged`:
the threshold rules on it only); at a last state on a Δ row the loop's own judgement over the threshold stands. The 2 s
answer ADDS these rows to the loop's Δ judgements: the Δ rows keep the loop's (a recorded arrival's last step read at
Δ), they are not judged again at 2 s. The one judge (`traffic_windows.judge.traffic`, `step_losses`) under the window's contract; a loss
counts when it holds the commanded aircraft (the campaign's setting ``recorded_losses`` ``commanded``, one commanded
aircraft: `answering.every_recorded_loss`; another setting is refused by name).

THE CHECK. The same code judges each Δ row of the window as the loop does (a recorded arrival's last step at Δ), up to
its last row in the air (as THE ROWS BETWEEN): its first loss must be the loop's (``loss_step``), and a window the
loop did not end in a loss in the air holds none (the executor's last state is left out: the loop judges a landed one
over its threshold and an aircraft ended otherwise not at all). The count of
windows where it is not is written (``check_mismatches``); a number round's readout is compared with ``round.json``'s
(``readout_is_rounds``).

Writes ``--out`` (new): ``config.json``, then ``judge_step.json``: by airport and summed, the windows, the outcomes of
the loop (``outcomes_4s``) and of the 2 s judge (``outcomes_2s``), the windows whose end changes (``changed``, by
the loss kind of the row between), the lost windows whose loss comes earlier (``lost_earlier``), and the check.

    OMP_NUM_THREADS=1 python learning/run_ts.py judge_step_readout \\
        --campaign outputs/learning/POOLED/post/<stage C campaign> --round start --out <a new directory> --workers 4

Manual: runners.md (R107).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from data_roots import repo_path
from io_utils import utc_now, write_json_atomic
from traffic_scene.grid import OBSERVATION_S
from traffic_windows.answering import COMMANDED, answers, over_of
from traffic_windows.judge import joined, scene_position_at, step_losses, traffic
from traffic_windows.multi import first_step_rows
from traffic_windows.recorded import Aircraft, AircraftAt, rows_position_at
from traffic_windows.scene import Window
from ts_transformer.autopilot.closed_loop import require_conforming_closed_loop
from ts_transformer.campaign import round_readout
from ts_transformer.campaign.round_loop import STAGE_C, done_rounds, inputs_here, round_model, settings_of
from ts_transformer.campaign.round_readout import counted_ends
from ts_transformer.campaign.round_settings import CAMPAIGN_SCHEMA, ON_SPEAK_DEVICE, CampaignPaths, open_context
from ts_transformer.campaign.speaker_workers import Speakers
from ts_transformer.campaign.window_loop import checked_edges
from ts_transformer.multi.census import words_in_force
from ts_transformer.post.reward import LANDED, LOST_SEPARATION
from ts_transformer.repo_layout import git_state

#: The format of the read's files.
SCHEMA = "ts-judge-step-readout-v1"
#: The split read: the select days.
SPLIT = "select"
#: ``--round``'s value for the campaign's start.
START = "start"


def row_loss(window: Window, end: Any, in_force: Sequence[tuple[int, bool]], row: int, judge_s: float,
             context: Any, landed_runway: int | None = None) -> str | None:
    """The kind of the first loss that holds the commanded aircraft at 2 s row ``row`` of its flown states (module
    docstring), None without one; ``judge_s``: the judge's step a recorded arrival's last step is read at;
    ``landed_runway``: the aircraft is at its last state, landed on that runway, judged over its threshold."""
    own, geometry = window.commanded, window.scene.geometry
    code, step_s = geometry.code, context.words.spec.step_s
    every = int(round(window.scene.interval_s / step_s))
    row0_s = own.first_step_s - OBSERVATION_S
    time_s = row0_s + row * step_s
    runway, go_around = in_force[min(-(-row // every), len(in_force) - 1)]     # the words of the Δ step it flies in
    states = end.states
    if landed_runway is not None:
        runway, go_around = landed_runway, False
    me = Aircraft(key=own.key, at=tuple(states[row, :3]), before=tuple(states[row - 1, :3]), known=True,
                  runway_index=runway, category=own.category, last_step=landed_runway is not None,
                  go_around=go_around)
    others = AircraftAt.of([f.at_step(time_s, judge_s) for f in window.scene.in_air(time_s) if f.key != own.key])
    aircraft = joined(AircraftAt.of([me]), others)
    if len(aircraft) < 2:
        return None
    flown = {own.key: lambda t: rows_position_at(states[:, 0], states[:, 1], row0_s, step_s, t, own.key)}
    scene = traffic(aircraft, geometry, context.separations[code], context.finals[code], step_s, time_s=time_s,
                    position_at=scene_position_at(window.scene, window.commanded_all, flown))
    over = over_of(aircraft, 1)
    found = step_losses(scene, aircraft.last_step, context.separations[code], window.scene.judge)
    return next((loss.kind for loss in found if 0 in (loss.i, loss.j) and answers(loss, 0, 1, over)), None)


def window_read(window: Window, end: Any, context: Any) -> dict[str, Any]:
    """One window's answers (module docstring): the loop's outcome, the 2 s judge's, the kind of the first loss
    between Δ rows (None without one) and whether the check holds."""
    if end.given:
        raise ValueError(f"{window.commanded.key}: a taken-over aircraft (given {end.given}); stage C's readout has none")
    step_s, interval = context.words.spec.step_s, window.scene.interval_s
    every = int(round(interval / step_s))
    start = int(first_step_rows(window)[0])
    in_force = words_in_force(end.words, end.positions, start, context.words, window.scene.geometry)
    rows = len(end.states)
    row0_s = window.commanded.first_step_s - OBSERVATION_S
    loss_row = (None if end.loss_step is None
                else int(round((window.step_s(end.loss_step) - row0_s) / step_s)))
    # an aircraft the executor ended `landed` is judged once more at the first Δ row at or after its last state, over
    # its threshold (`WindowLoop._judged`): that row is the loop's alone (in the air it is never judged there)
    over = -(-(rows - 1) // every) * every if end.crossing is not None else None
    in_air_loss = loss_row is not None and loss_row <= rows - 1 and loss_row != over
    last = loss_row if in_air_loss else rows - 2              # else the executor ended it at its last state
    between = next(((row, kind) for row in range(start * every + 1, last + 1) if row % every
                    for kind in [row_loss(window, end, in_force, row, step_s, context)] if kind is not None), None)
    if between is None and not in_air_loss and over is not None and (rows - 1) % every:
        kind = row_loss(window, end, in_force, rows - 1, step_s, context,
                        landed_runway=int(end.crossing["runway_index"]))
        between = None if kind is None else (rows - 1, kind)
    first_delta = next((row for row in range((start + 1) * every, last + 1, every)
                        if row != over and row_loss(window, end, in_force, row, interval, context) is not None), None)
    outcome_2s = LOST_SEPARATION if between is not None else end.outcome
    return {"outcome_4s": end.outcome, "outcome_2s": outcome_2s,
            "between_kind": None if between is None else between[1],
            "between_over_threshold": between is not None and over is not None and between[0] == rows - 1,
            "check": first_delta == (None if loss_row == over else loss_row)}


def read_batch(model: Any, context: Any, windows: Sequence[Window], places: Sequence[int], settings: Any, split: str,
               draw: int = 0) -> list[tuple[Any, dict[str, Any]]]:
    """A batch of the read (the windows at ``places``), flown as the selection readout flies it: each window's end
    and its answers (`window_read`)."""
    ends = round_readout.read_batch(model, context, windows, places, settings, split, draw)
    return [(end, window_read(windows[p], end, context)) for p, end in zip(places, ends, strict=True)]


def summed(reads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The answers of some windows, counted (module docstring)."""
    changed = Counter(r["between_kind"] for r in reads if r["outcome_4s"] != LOST_SEPARATION
                      and r["outcome_2s"] == LOST_SEPARATION)
    count = len(reads)
    landed_4s = sum(r["outcome_4s"] == LANDED for r in reads)
    landed_2s = sum(r["outcome_2s"] == LANDED for r in reads)
    return {"windows": count,
            "outcomes_4s": dict(Counter(r["outcome_4s"] for r in reads)),
            "outcomes_2s": dict(Counter(r["outcome_2s"] for r in reads)),
            "landed_4s_pct": round(100.0 * landed_4s / count, 2), "landed_2s_pct": round(100.0 * landed_2s / count, 2),
            "changed": sum(changed.values()), "changed_by_kind": dict(changed),
            "changed_from": dict(Counter(r["outcome_4s"] for r in reads if r["outcome_4s"] != LOST_SEPARATION
                                         and r["outcome_2s"] == LOST_SEPARATION)),
            "changed_over_threshold": sum(r["between_over_threshold"] and r["outcome_4s"] != LOST_SEPARATION
                                          for r in reads),
            "lost_earlier": sum(r["outcome_4s"] == LOST_SEPARATION and r["between_kind"] is not None for r in reads),
            "check_mismatches": sum(not r["check"] for r in reads)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True, help="a stage C campaign's directory")
    parser.add_argument("--round", required=True, help=f"the round whose checkpoint flies, or {START!r}")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--workers", type=int, required=True, help="CPU workers (2 or more)")
    args = parser.parse_args(argv)
    campaign, out = repo_path(args.campaign), repo_path(args.out)
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    if record["schema"] != CAMPAIGN_SCHEMA:
        parser.error(f"{campaign} is not a stage C campaign ({record['schema']!r})")
    settings = settings_of(record)
    if settings.recorded_losses != COMMANDED:
        parser.error(f"recorded_losses {settings.recorded_losses!r}: the read counts the rule {COMMANDED!r} only")
    round_ = None if args.round == START else int(args.round)
    if round_ is not None and not 0 <= round_ < done_rounds(campaign):
        parser.error(f"{campaign} holds no checkpoint of round {round_}")
    if args.workers < 2:
        parser.error("--workers is at least 2 (Speakers)")
    if out.exists():
        parser.error(f"{out} exists: the read writes into a new directory")
    git = git_state()
    if git["dirty"]:
        parser.error("the read needs a clean tree")
    inputs = inputs_here(record["inputs"])
    paths = CampaignPaths.of(inputs)
    _, opened, _ = require_conforming_closed_loop(paths.instructions, paths.executor)
    checked_edges(paths.edges_reference)
    cpu = torch.device("cpu")
    context = open_context(paths, cpu, masks=settings.masks, variation=settings.executor_variation,
                           recorded_traffic=settings.recorded_traffic, recorded_losses=settings.recorded_losses,
                           formal=True, data=False, splits=(SPLIT,))
    stage = replace(STAGE_C, read_batch=read_batch)
    windows = stage.selection(context, settings, SPLIT)
    places = stage.batches(windows, settings)
    out.mkdir(parents=True)
    write_json_atomic(out / "config.json", {
        "schema": SCHEMA, "written_utc": utc_now(), "campaign": str(campaign), "round": args.round,
        "settings": inputs["settings"], "git": git, "checks": opened["checks"], "workers": args.workers,
        "windows": len(windows), "batches": len(places)})
    speakers = Speakers(context, settings, args.workers, cpu, stage=stage, selection={SPLIT: windows})
    started = time.monotonic()
    try:
        model = round_model(context, settings, campaign, round_)
        read = speakers.read(model, windows, places, SPLIT, 0, ON_SPEAK_DEVICE)
    finally:
        speakers.close()
    readout = counted_ends(windows, places, [[part[0] for part in batch] for batch in read])
    rounds = None
    if round_ is not None:
        held = json.loads((campaign / f"round_{round_}" / "round.json").read_text(encoding="utf-8"))
        rounds = json.loads(json.dumps(readout)) == held["selection_readout"]
    by_airport: dict[str, list[dict[str, Any]]] = {}
    for batch, parts in zip(places, read, strict=True):
        for p, (_, answer) in zip(batch, parts, strict=True):
            by_airport.setdefault(windows[p].scene.geometry.code, []).append(answer)
    reads = [r for rs in by_airport.values() for r in rs]
    result = {"schema": SCHEMA, "written_utc": utc_now(), "round": args.round,
              "seconds": round(time.monotonic() - started, 1), "readout_is_rounds": rounds,
              "all": summed(reads), "by_airport": {code: summed(rs) for code, rs in sorted(by_airport.items())}}
    write_json_atomic(out / "judge_step.json", result)
    print(json.dumps({k: result[k] for k in ("round", "seconds", "readout_is_rounds", "all")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
