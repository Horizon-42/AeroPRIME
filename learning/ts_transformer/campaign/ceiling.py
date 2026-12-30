"""The ceiling readout of a post-training campaign of stage C or D (each stage's parts in `campaign_ceiling`): it reads
a campaign's models on the select windows N times each (N runs a window) and checks run 0 against the round's selection
readout. It shows how often a window lands in its best of the first n runs.

Design: post_training.md (D29, D104, D132, D157); vocabulary.md (D69, D73); outline.md (D85).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from ts_transformer.autopilot.closed_loop import open_closed_loop
from ts_transformer.campaign.round_loop import Stage, done_rounds, inputs_here
from ts_transformer.campaign.round_readout import selection_read
from ts_transformer.campaign.round_settings import CampaignPaths, open_context
from ts_transformer.campaign.speaker_workers import Speakers
from ts_transformer.campaign.window_loop import LOST_SEPARATION
from ts_transformer.campaign.window_result import WindowResult
from io_utils import utc_now, write_json_atomic
from ts_transformer.post.reward import LANDED
from ts_transformer.repo_layout import git_state
from data_roots import repo_path


#: The format of the readout's files (``config.json``, ``model_<model>.json``, ``summary.json``) of a campaign of
#: stage C.
CEILING_SCHEMA = "ts-post-ceiling-v1"
#: The format of stage D's readout files (its rows the commanded aircraft of each window).
MULTI_CEILING_SCHEMA = "ts-multi-ceiling-v1"
#: The model at the campaign's start (the base model with zero-output Traffic Attention modules, or a start round).
START = "start"
#: The split read: the select days (never val).
SPLIT = "select"


@dataclass(frozen=True)
class CeilingStage:
    """What the readout reads differently of a campaign of each stage: its format, its settings, its parts of a round,
    its model after a round or at its start (None), a window's read as its rows' ends, run 0's readout as the
    round's ``round.json`` holds it, the fields of that readout that the check of run 0 leaves out (``timing``: the
    landing times, which the ceiling does not read), and how it opens its speaking workers (`CeilingWorkers`)."""

    schema: str
    settings_of: Callable[[dict[str, Any]], Any]
    stage: Callable[[Any], Stage]
    model: Callable[[Any, Any, Path, int | None], Any]
    ends: Callable[[Any], Sequence[WindowResult]]
    summed: Callable[[Sequence[Any], Sequence[Sequence[int]], Sequence[Any]], dict[str, Any]]
    workers: CeilingWorkers
    timing: tuple[str, ...] = ()


def without(readout: Any, keys: Sequence[str]) -> Any:
    """A readout with the fields ``keys`` taken out at every depth."""
    if isinstance(readout, dict):
        return {k: without(v, keys) for k, v in readout.items() if k not in keys}
    return readout


@dataclass(frozen=True)
class CeilingWorkers:
    """How the readout of a stage's campaign opens its speaking workers (each stage's in `campaign_ceiling`; stage D's
    sized from the campaign's profiles, its readout read by the rule, D249): why its options are refused before
    anything opens, None where they are not (``refused``: the options, the settings, the campaign, its rounds done);
    whether the workers are forked, so that the context is opened on the CPU (``forked``); and the workers opened with the context (``open``: the
    context, the settings, the inputs, the stage, the options, the device → the context, the workers or None, the fit
    the readout records or None)."""

    refused: Callable[[argparse.Namespace, Any, Path, int], str | None]
    forked: Callable[[argparse.Namespace], bool]
    open: Callable[[Any, Any, dict[str, Any], Stage, argparse.Namespace, torch.device], tuple[Any, Any, Any]]


def speak_device_refused(device: str, campaign: Path, done: int) -> str | None:
    """Why ``device`` is refused for the readout of a campaign read on its speak device (stage C's,
    `Stage.readout_devices`), None where it is not: the device of the selection readout that each of its ``done``
    rounds recorded (``round.json`` ``speak_device``) must be one device and ``device``. A borderline window can end
    otherwise on another device (12-15: one window of 1000 in 3 of 20 rounds read on the GPU, the campaigns' on the
    CPU), and draw 0 is then not the round's readout."""
    if done == 0:
        return f"{campaign}: no round done, so no speak device is recorded"
    recorded = sorted({json.loads((campaign / f"round_{r}" / "round.json").read_text(encoding="utf-8"))["speak_device"]
                       for r in range(done)})
    if len(recorded) != 1:
        return f"{campaign}: its rounds read their selection on the speak devices {recorded}, not one"
    if torch.device(device) != torch.device(recorded[0]):
        return (f"--device {device}: {campaign} read its selection on its speak device {recorded[0]} (round.json); "
                f"the readout reads on it")
    return None


#: The workers of a readout on the speak device alone (stage C's): ``--speak-workers`` above 1 forks them; ``--device``
#: is the campaign's speak device (`speak_device_refused`).
SPEAK_DEVICE_WORKERS = CeilingWorkers(
    refused=lambda args, settings, campaign, done: speak_device_refused(args.device, campaign, done),
    forked=lambda args: args.speak_workers > 1,
    open=lambda context, settings, inputs, stage, args, device: (
        context, Speakers(context, settings, args.speak_workers, device, stage=stage) if args.speak_workers > 1
        else None, None))


def firsts(draws: int) -> list[int]:
    """The counts of first runs the curve is read at: 1, 2, 4, … and ``draws`` itself."""
    out, n = [], 1
    while n < draws:
        out.append(n)
        n *= 2
    return out + [draws]


def best_draws(windows: Sequence[int], landed: np.ndarray, n: int) -> np.ndarray:
    """Each row's window's best run among its first ``n`` (``windows``: each row's window; ``landed[row, draw]``): the
    run with the most rows of the window landed, the first of those."""
    rows = np.asarray(windows)
    out = np.empty(len(rows), dtype=np.int64)
    for w in np.unique(rows):
        mine = rows == w
        out[mine] = int(np.argmax(landed[mine, :n].sum(axis=0)))
    return out


def ceiling_of(codes: Sequence[str], windows: Sequence[int], outcomes: Sequence[Sequence[str]],
               rewards: Sequence[Sequence[float]]) -> dict[str, Any]:
    """A model's reading from its rows' runs (``outcomes[row][d]``, ``rewards[row][d]``; ``codes``: each row's airport,
    ``windows``: each row's window): in all and by airport."""
    landed = np.array([[o == LANDED for o in row] for row in outcomes], dtype=bool)
    lost = np.array([[o == LOST_SEPARATION for o in row] for row in outcomes], dtype=bool)
    reward = np.array(rewards, dtype=np.float64)
    codes = np.asarray(codes)
    counts = firsts(landed.shape[1])
    best = {n: best_draws(windows, landed, n) for n in counts}
    rows = np.arange(len(codes))

    def part(mine: np.ndarray) -> dict[str, Any]:
        return {"rows": int(mine.sum()), "windows": len(set(np.asarray(windows)[mine].tolist())),
                "landed_in_first": {str(n): float(landed[mine, :n].any(axis=1).mean()) for n in counts},
                "best_reward_of_first": {str(n): float(reward[mine, :n].max(axis=1).mean()) for n in counts},
                "best_draw_landed_of_first": {str(n): float(landed[rows, best[n]][mine].mean()) for n in counts},
                "best_draw_lost_of_first": {str(n): float(lost[rows, best[n]][mine].mean()) for n in counts},
                "outcomes": dict(Counter(o for r in np.flatnonzero(mine) for o in outcomes[r])),
                "never_landed": int((~landed[mine].any(axis=1)).sum()),
                "lost_every_draw": int(lost[mine].all(axis=1).sum())}

    return {"all": part(np.ones(len(codes), dtype=bool)),
            "airports": {code: part(codes == code) for code in sorted(set(codes.tolist()))}}


def in_window_order(places: Sequence[Sequence[int]], read: Sequence[Sequence[Any]], windows: int) -> list[Any]:
    """The batches' reads of their windows (``read``, in batch order) put in the order of the windows."""
    ends: list[Any] = [None] * windows
    for batch, got in zip(places, read, strict=True):
        for place, end in zip(batch, got, strict=True):
            ends[place] = end
    assert all(e is not None for e in ends), "a window not read"
    return ends


def readout(argv: list[str] | None, stages: dict[str, CeilingStage], description: str,
            add_arguments: Callable[[argparse.ArgumentParser], None]) -> int:
    """The readout of a campaign of one of ``stages`` (by its format); ``add_arguments`` adds the options of the
    stages' workers (`CeilingWorkers`)."""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--campaign", type=Path, required=True, help="a campaign's directory")
    parser.add_argument("--models", nargs="+", required=True, help=f"'{START}' or a round's number, each once")
    parser.add_argument("--draws", type=int, required=True, help="the draws of each window (draw 0: the readout's)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--device", default="cuda",
                        help="the readout's device; of a stage C campaign, its speak device (refused otherwise)")
    parser.add_argument("--speak-workers", type=int, default=1, help="the workers that read the batches on --device")
    parser.add_argument("--campaign-main", type=Path,
                        help="the main checkout under which the campaign recorded its inputs, where it is not this "
                             "machine's (a readout on another machine, the trees mounted; `data_roots.this_checkout`). "
                             "Default: this machine's main checkout")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="D287: the speakers' temperature of every draw (default 1: the model's own distribution; "
                             "another: draw 0 is not the round's readout and is not checked)")
    parser.add_argument("--executor", type=Path, default=None,
                        help="a portability read (the user 2026-11-19): the windows flown by this executor spec "
                             "(the campaign's own too: the read's arm under this checkout's code), its masks predicting "
                             "by its motion; draw 0 is not checked against the round's readout")
    add_arguments(parser)
    parser.add_argument("--smoke", action="store_true", help="SMOKE: a tree with changes too; no result")
    args = parser.parse_args(argv)
    campaign, out = (repo_path(p) for p in (args.campaign, args.out))
    record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    if record["schema"] not in stages:
        parser.error(f"{campaign} is a {record['schema']} campaign, not one of {sorted(stages)}")
    of = stages[record["schema"]]
    if record["inputs"]["smoke"] and not args.smoke:
        parser.error(f"{campaign} is a smoke campaign: only a --smoke readout reads it")
    done, settings = done_rounds(campaign), of.settings_of(record)
    stage = of.stage(settings)
    if len(set(args.models)) != len(args.models):
        parser.error(f"--models {args.models}: each model once")
    if any(m != START and not m.isdigit() for m in args.models):
        parser.error(f"--models {args.models}: each '{START}' or a round's number")
    rounds = [None if m == START else int(m) for m in args.models]
    if any(r is not None and not 0 <= r < done for r in rounds):
        parser.error(f"{campaign} holds the checkpoints of rounds 0–{done - 1}: --models {args.models}")
    if args.draws < 1 or args.speak_workers < 1:
        parser.error("--draws and --speak-workers are at least 1")
    if not args.temperature > 0.0:
        parser.error(f"--temperature {args.temperature:g}: above 0")
    refused = of.workers.refused(args, settings, campaign, done)
    if refused is not None:
        parser.error(refused)
    if out.exists():
        parser.error(f"{out} exists: the readout writes into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("a readout that is not a smoke needs a clean tree")
    inputs = inputs_here(record["inputs"], main=args.campaign_main)         # the paths as this checkout reads them
    paths = campaign_paths = CampaignPaths.of(inputs)
    if args.executor is not None:                      # a portability read, whichever spec it names
        paths = replace(paths, executor=repo_path(args.executor))
    another = args.executor is not None
    open_closed_loop(paths.instructions, paths.executor)
    device = torch.device(args.device)
    # with workers, the context is opened on the CPU and they are forked before this process uses the GPU
    context = open_context(paths, torch.device("cpu") if of.workers.forked(args) else device,
                           masks=settings.masks, variation=settings.executor_variation,
                           recorded_traffic=settings.recorded_traffic, recorded_losses=settings.recorded_losses,
                           formal=not args.smoke, data=False,
                           splits=(SPLIT,), another_executor=another)   # the select split only
    context = replace(context, readout_temperature=args.temperature)        # before the workers are forked with it
    # draw 0 is the round's readout only at its temperature and with its executor
    checked = args.temperature == 1.0 and not another
    context, speakers, fit = of.workers.open(context, settings, inputs, stage, args, device)
    never: dict[str, list[int]] = {}
    curves: dict[str, Any] = {}
    try:
        context = replace(context, device=device, base=context.base.to(device).eval())
        windows = stage.selection(context, settings, SPLIT)
        out.mkdir(parents=True)
        write_json_atomic(out / "config.json", {
            "schema": of.schema, "written_utc": utc_now(), "campaign": str(campaign), "models": args.models,
            "draws": args.draws, "settings": inputs["settings"], "instructions": str(paths.instructions),
            "executor": str(paths.executor), "campaign_executor": str(campaign_paths.executor), "another_executor": another,
            "git": git, "smoke": args.smoke,
            "device": str(device), "speak_workers": args.speak_workers, "profiled_fit": fit,
            "temperature": args.temperature,
            "windows": [stage.record(w) for w in windows]})
        rows: list[tuple[int, int]] | None = None     # each row's window and member, from run 0
        for name, round_ in zip(args.models, rounds):
            model = of.model(context, settings, campaign, round_)
            drawn: list[list[Sequence[WindowResult]]] = []
            for draw in range(args.draws):
                places, read = selection_read(model, context, windows, settings, speakers, stage=stage, split=SPLIT,
                                              draw=draw)
                if draw == 0 and round_ is not None and checked:
                    held = json.loads((campaign / f"round_{round_}" / "round.json").read_text(encoding="utf-8"))
                    if (without(json.loads(json.dumps(of.summed(windows, places, read))), of.timing)
                            != without(held["selection_readout"], of.timing)):
                        raise SystemExit(f"round {round_}: draw 0 is not the round's selection readout (round.json); "
                                         f"the readout is not the campaign's — stopped")
                drawn.append([of.ends(part) for part in in_window_order(places, read, len(windows))])
                print(json.dumps({"model": name, "draw": draw}), flush=True)
            if rows is None:
                rows = [(w, m) for w, ends in enumerate(drawn[0]) for m in range(len(ends))]
            outcomes = [[drawn[d][w][m].outcome for d in range(args.draws)] for w, m in rows]
            rewards = [[drawn[d][w][m].reward for d in range(args.draws)] for w, m in rows]
            reading = ceiling_of([windows[w].scene.geometry.code for w, _ in rows], [w for w, _ in rows], outcomes,
                                 rewards)
            write_json_atomic(out / f"model_{name}.json", {
                "schema": of.schema, "model": name, "round": round_, "draws": args.draws,
                "temperature": args.temperature, "draw0_checked": round_ is not None and checked, **reading,
                "rows": rows, "outcomes": outcomes, "rewards": rewards})
            never[name] = [r for r, row in enumerate(outcomes) if LANDED not in row]
            curves[name] = reading["all"]
            print(json.dumps({"model": name, "landed_in_first": reading["all"]["landed_in_first"],
                              "best_draw_landed_of_first": reading["all"]["best_draw_landed_of_first"]}), flush=True)
    finally:
        if speakers is not None:
            speakers.close()
    sets = {name: set(rows_) for name, rows_ in never.items()}
    write_json_atomic(out / "summary.json", {
        "schema": of.schema, "written_utc": utc_now(), "draws": args.draws, "temperature": args.temperature,
        "curves": curves,
        "never_landed": {name: len(s) for name, s in sets.items()},
        "never_landed_by_every_model": len(set.intersection(*sets.values())),
        "never_landed_pairs": {f"{a}&{b}": len(sets[a] & sets[b]) for i, a in enumerate(sets) for b in list(sets)[i + 1:]}})
    return 0
