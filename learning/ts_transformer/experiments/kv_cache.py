"""Measure what the speaker's cache changes: the words, the outcomes and the time of speaking with the cache of the
time attention, against speaking without it.

WHAT. One model, on fixed inputs of the select days (never val or test), spoken twice in the same loops with the same
random numbers: with the cache (every speaker's: the keys and values of the earlier rows kept, the layers run on the
new row only) and without it (`prior.memory.Uncached`: the model on every row again at each row). Stage B (``--prior``,
``--instructions``, ``--executor``): ``--per-airport`` select flights of each airport drawn with ``--seed``
(`free_generation.draw`), each with its numbers of sample 0 (`flight_numbers`), through the shared step of a closed loop
(`speaking_loop.SpeakingLoop`), ``--batch`` flights a loop. Stage D (``--campaign``, ``--round``: ``start`` or a round's
number): ``--per-airport`` windows of each airport drawn with ``--seed`` from the select windows of the campaign's
selection readout (`multi_readout.selection_windows`), each commanded aircraft with the readout's numbers
(`multi_readout.readout_numbers`, draw 0), in the readout's window loop (`round_settings.batch_loop` with
`multi_draw.loop_options`), windows in loops of at most ``--batch`` commanded aircraft (`round_draw.batches`).

COMPARED, for each row (a flight; in stage D a commanded aircraft of a window): whether the two runs said the same
words, the first instruction step where they differ, the outcome of each; the largest difference of the log-probability
of a word said (the probability it was drawn with, `word_probability`; a given row has none) on the steps before the
first tick at which any row of its window says another word (`readout`: the rows of a window read each other, so after
that tick a difference is the window's, not the cache's; a row's words and outcome count its window's divergence). In all: the rows with the same words and the same outcome, the share landed of each run.

TIMED: each tick of each loop (`observe`, `step`: the row's inputs, the model, the masks, the draw, the executor, the
loop's records; in stage D the traffic and the judge too), with the rows the speaker holds after it (the tick + 1, the
rows of an aircraft not yet joined included); each loop's whole time. The executor's and the loop's work are the same in
both runs where the words are, so the difference is the model's. The model on ``--device`` (``cpu``: torch on
``--threads`` threads; ``cuda``: each tick's clock read after the device has finished the tick's work), the executor on
the CPU as in every closed loop. Before
the loops are timed, a warm-up speaks `WARMUP_TICKS` ticks of the first loop in each run and is thrown away. The runs
of a loop follow each other, the first loop's cached run first and then in turn, so that a slow period of the host
falls on both. Run beside no other heavy job: the host's load is recorded, not judged.

READOUT (``--out``, a new directory): ``kv_cache.json`` (`KV_CACHE_SCHEMA`: the model, the settings, the comparison, the
time of each run: a tick's p50, p95 and largest, the mean tick by the rows held in bins of `BIN_TICKS`, each loop's and
the whole time; the device, the host's load, torch's version and threads, the commit), ``rows.jsonl`` (a row each: its flight, the
words' comparison, the outcomes), ``ticks.npz`` (each tick: run, loop, tick, rows held, seconds). No criterion is applied.

    python learning/run_ts.py kv_cache --prior outputs/learning/POOLED/prior/prior_holdout_b2_20261101/A/s1337 \\
        --instructions outputs/learning/POOLED/instruction_language/v24_20261101 \\
        --executor outputs/learning/POOLED/executor/v31_20261101 --per-airport 50 --out <a new directory>
    python learning/run_ts.py kv_cache --campaign outputs/learning/POOLED/multi/<campaign> --round <k> --per-airport 20 \\
        --out <a new directory>

Design: prior.md §7 (D304). Manual: docs/learning/ts_transformer/reference/runners.md (R94).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ts_transformer.campaign.host_clock import host_info
from io_utils import utc_now, write_json_atomic
from ts_transformer.post.reward import LANDED
from ts_transformer.repo_layout import git_state, repo_relative
from data_roots import repo_path

#: The format of ``kv_cache.json``.
KV_CACHE_SCHEMA = "ts-kv-cache-v1"
#: The split read: the select days only (never val or test).
SPLIT = "select"
#: The ticks of the first loop spoken in each run before any is timed, then thrown away.
WARMUP_TICKS = 20
#: The width of a bin of the rows held, for the mean tick by rows held.
BIN_TICKS = 32
#: The two runs: with the cache, without it (the speaker's ``cache``).
RUNS = {"cached": True, "uncached": False}


@dataclass
class Spoken:
    """One run of one loop: each row's key (its flight; in stage D its window's place and its member too), words
    ``[M, 4]``, their probabilities and outcome, in the loop's row order; and each tick's seconds and the rows the
    speaker held after it."""

    keys: list[dict[str, int]]
    words: list[np.ndarray]
    probability: list[np.ndarray]
    outcomes: list[str]
    tick_s: list[float]
    held: list[int]
    loop_s: float


class Stopped(Exception):
    """The warm-up has spoken its ticks."""


def clock(device: torch.device) -> Callable[[], float]:
    """The time in seconds once ``device`` has finished the work given to it (a CUDA call returns before its work is
    done)."""
    if device.type == "cuda":
        def now() -> float:
            torch.cuda.synchronize(device)
            return time.perf_counter()
        return now
    return time.perf_counter


def driven(loop: Any, speaking: Any, numbers: Sequence[np.random.Generator], limit: int | None,
           device: torch.device) -> tuple[list[float], list[int], float]:
    """Speak ``loop`` (a `SpeakingLoop`, or a `WindowLoop` whose ``speaking`` is its speaking loop) to its end, each
    row said with its own numbers (`NUMBERS_PER_ROW` for each step said, as the readouts draw them), each tick timed on
    the clock of the model's ``device``; stops (`Stopped`) after ``limit`` ticks when given. Each tick's seconds, the
    rows held after it, the whole time."""
    from ts_transformer.prior.speaker import NUMBERS_PER_ROW

    now = clock(device)
    tick_s, held = [], []
    begin = now()
    while speaking.observing or speaking.alive.any():
        if limit is not None and len(tick_s) == limit:
            raise Stopped()
        start = now()
        if speaking.observing:
            loop.observe()
        else:
            said = speaking.said_now()
            loop.step(np.stack([n.random(NUMBERS_PER_ROW) if s else np.zeros(NUMBERS_PER_ROW)
                                for n, s in zip(numbers, said)]))
        tick_s.append(now() - start)
        held.append(speaking.t)
    return tick_s, held, now() - begin


# ---- stage B
@dataclass(frozen=True)
class PriorRun:
    """Stage B's inputs: the prior opened on ``device``, the artefact, the executor spec, the select days' sentences
    and flights, each airport's finals and the flights drawn."""

    device: torch.device
    prior: Any
    instructions: Path
    executor: Path
    sentences: Mapping[int, Any]
    flights: Mapping[int, Mapping[str, Any]]
    finals: Mapping[str, Any]
    drawn: list[int]


def open_prior_run(prior_dir: Path, instructions: Path, executor: Path, per_airport: int, seed: int,
                   device: torch.device) -> PriorRun:
    from ts_transformer.campaign.free_generation import draw
    from labeller.artefact import closed_loop_sentences, load_spec, signals_flights
    from ts_transformer.prior.checkpoint import open_prior
    from labeller.procedure import airport_finals

    prior = open_prior(prior_dir, instructions)
    prior.checkpoint.model.to(device).eval()
    sentences = closed_loop_sentences(instructions, SPLIT, prior.interval_s, load_spec(instructions))
    flights = signals_flights(instructions, SPLIT)
    drawn = draw(sentences, flights, sorted(prior.geometries), per_airport, seed)
    return PriorRun(device, prior, instructions, executor, sentences, dict(enumerate(flights)),
                    {code: airport_finals(g) for code, g in prior.geometries.items()}, drawn)


def prior_loop(run: PriorRun, group: Sequence[int], seed: int, cache: bool, limit: int | None = None) -> Spoken:
    """The flights ``group`` spoken to their end in one closed loop, with or without the cache."""
    from ts_transformer.autopilot.start import start_moved
    from traffic_windows.motion import NO_MOVE
    from ts_transformer.campaign.speaking_loop import SpeakingLoop, flight_numbers
    from ts_transformer.prior.speaker import MOST_GO_AROUNDS
    from ts_transformer.prior.source import artefact_winds

    model = run.prior.checkpoint.model
    loop, order, observed = start_moved(run.instructions, SPLIT, run.prior.interval_s,
                                        {i: run.sentences[i] for i in group}, run.executor,
                                        {i: NO_MOVE for i in group}, most_go_arounds=MOST_GO_AROUNDS,
                                        device=run.device)
    speaking = SpeakingLoop(model, loop, order, run.sentences, observed, run.flights, run.prior.geometries, run.finals,
                            loop.words, interval_s=run.prior.interval_s, variant=model.config.variant,
                            device=run.device, cache=cache,
                            winds=artefact_winds(run.instructions, loop.words.spec, model.config.variant))
    tick_s, held, loop_s = driven(speaking, speaking, [flight_numbers(seed, 0, i) for i in order], limit, run.device)
    generated = speaking.generated()
    return Spoken([{"flight": int(g.index), "firstTick": speaking.start} for g in generated],
                  [g.words for g in generated], [g.word_probability for g in generated],
                  [g.outcome for g in generated], tick_s, held, loop_s)


# ---- stage D
@dataclass(frozen=True)
class RoundRun:
    """Stage D's inputs: the context of the select days, the model, the campaign's settings and the select windows of
    its selection readout."""

    context: Any
    model: Any
    settings: Any
    windows: list[Any]


def open_round_run(campaign: Path, record: Mapping[str, Any], round_: str, formal: bool, device: torch.device
                   ) -> RoundRun:
    from ts_transformer.campaign.multi_readout import selection_windows
    from ts_transformer.campaign.multi_round import round_model, stage_d
    from ts_transformer.campaign.multi_settings import multi_settings_of
    from ts_transformer.campaign.round_loop import inputs_here
    from ts_transformer.campaign.round_settings import CampaignPaths, open_context

    settings = multi_settings_of(dict(record))
    inputs = inputs_here(record["inputs"])
    context = open_context(CampaignPaths.of(inputs), device, masks=settings.masks, variation=settings.executor_variation,
                           recorded_traffic=settings.recorded_traffic, recorded_losses=settings.recorded_losses,
                           formal=formal, data=False,
                           splits=(SPLIT,))
    model = (stage_d().start(context, settings)[0] if round_ == "start"
             else round_model(context, settings, campaign, int(round_))).eval()
    return RoundRun(context, model, settings, selection_windows(context, settings, SPLIT))


def drawn_places(windows: Sequence[Any], per_airport: int, seed: int) -> list[int]:
    """At most ``per_airport`` of ``windows`` at each airport, drawn with ``seed``, by their places, in order."""
    rng = np.random.default_rng(seed)
    out: list[int] = []
    for airport in sorted({w.scene.geometry.code for w in windows}):
        pool = np.array([p for p, w in enumerate(windows) if w.scene.geometry.code == airport])
        out += sorted(rng.choice(pool, size=min(per_airport, len(pool)), replace=False).tolist())
    return out


def window_loop(run: RoundRun, group: Sequence[int], cache: bool, limit: int | None = None) -> Spoken:
    """The windows at the places ``group`` spoken to their end in the readout's window loop, with or without the
    cache; a row is a commanded aircraft (`WindowLoop.results`)."""
    from ts_transformer.campaign.multi_draw import loop_options
    from ts_transformer.campaign.multi_readout import readout_numbers
    from ts_transformer.campaign.round_settings import batch_loop

    flown = batch_loop(run.model, run.context, SPLIT, [run.windows[p] for p in group], **loop_options(run.context),
                       cache=cache)
    numbers = [readout_numbers(run.settings.readout_seed, group[int(flown.window_of[b])], int(flown.member_of[b]))
               for b in range(len(flown.order))]
    tick_s, held, loop_s = driven(flown, flown.speaking, numbers, limit, run.context.device)
    results = flown.results()
    keys = [{"place": int(group[int(flown.window_of[b])]), "member": int(flown.member_of[b]), "flight": int(r.index),
             "firstTick": int(flown.speaking.join_ticks[b]) + flown.speaking.start} for b, r in enumerate(results)]
    return Spoken(keys, [r.words for r in results], [r.word_probability for r in results], [r.outcome for r in results],
                  tick_s, held, loop_s)


# ---- the readout
def first_difference(cached: np.ndarray, uncached: np.ndarray) -> int | None:
    """The first step where one row's words of the two runs (``[M, 4]`` each) differ: None where they are the same; the
    shorter's length where one is the start of the other."""
    common = min(len(cached), len(uncached))
    differ = np.flatnonzero((cached[:common] != uncached[:common]).any(axis=1))
    if len(differ):
        return int(differ[0])
    return None if len(cached) == len(uncached) else common


def largest_difference(p_cached: np.ndarray, p_uncached: np.ndarray, steps: int) -> float | None:
    """The largest difference of a word's log-probability between the two runs on the first ``steps`` steps (None where
    none of them has one: given rows only)."""
    a, b = p_cached[:steps], p_uncached[:steps]
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.abs(np.log(a[finite]) - np.log(b[finite])).max()) if finite.any() else None


def time_summary(ticks: Sequence[float], held: Sequence[int], loops: Sequence[float]) -> dict[str, Any]:
    """A run's time (module docstring)."""
    ms = np.asarray(ticks) * 1e3
    held = np.asarray(held)
    bins = {}
    for low in range(0, int(held.max()) + 1, BIN_TICKS):
        inside = (held > low) & (held <= low + BIN_TICKS)
        if inside.any():
            bins[f"{low + 1}-{low + BIN_TICKS}"] = {"ticks": int(inside.sum()), "meanMs": float(ms[inside].mean())}
    return {"ticks": int(len(ms)), "tickMs": {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95)),
                                              "max": float(ms.max())},
            "meanTickMsByRowsHeld": bins, "loopS": [float(s) for s in loops], "totalS": float(sum(loops))}


def readout(spoken: Mapping[str, list[Spoken]]) -> tuple[dict[str, Any], list[dict]]:
    """The comparison and the time of the two runs (module docstring), and the rows' records.

    The rows of one window read each other (the traffic and the joint module), so a word drawn otherwise by one changes
    the others' inputs from the next tick. A row's log-probabilities are compared only on its steps before the first
    tick at which any row of its window says another word (``stepsCompared``); its words and outcome are its own, its
    window's divergence included. A stage B flight is a window alone."""
    rows = []
    for loop, (a, u) in enumerate(zip(spoken["cached"], spoken["uncached"])):
        if a.keys != u.keys:
            raise ValueError(f"loop {loop}: the two runs hold other rows")
        firsts = [first_difference(x, y) for x, y in zip(a.words, u.words)]
        window_tick: dict[Any, int | None] = {}
        for key, first in zip(a.keys, firsts):          # each window's first tick with another word
            window = key.get("place", key["flight"])
            tick = None if first is None else key["firstTick"] + first
            held = window_tick.get(window)
            window_tick[window] = tick if held is None else held if tick is None else min(held, tick)
        for b, (key, first) in enumerate(zip(a.keys, firsts)):
            steps = min(len(a.words[b]), len(u.words[b]))
            tick = window_tick[key.get("place", key["flight"])]
            if tick is not None:
                steps = min(steps, max(tick - key["firstTick"], 0))
            rows.append({"loop": loop, **key, "sameWords": first is None, "firstDifferentStep": first,
                         "steps": [len(a.words[b]), len(u.words[b])], "stepsCompared": steps,
                         "largestLogProbabilityDifference": largest_difference(a.probability[b], u.probability[b],
                                                                                steps),
                         "outcomes": [a.outcomes[b], u.outcomes[b]]})
    largest = [r["largestLogProbabilityDifference"] for r in rows if r["largestLogProbabilityDifference"] is not None]
    comparison = {
        "rows": len(rows), "sameWords": sum(r["sameWords"] for r in rows),
        "sameOutcome": sum(r["outcomes"][0] == r["outcomes"][1] for r in rows),
        "landed": {run: sum(r["outcomes"][i] == LANDED for r in rows) for i, run in enumerate(RUNS)},
        "landedShare": {run: sum(r["outcomes"][i] == LANDED for r in rows) / len(rows) for i, run in enumerate(RUNS)},
        "largestLogProbabilityDifference": {"max": max(largest) if largest else None,
                                            "p99": float(np.percentile(largest, 99)) if largest else None}}
    times = {run: time_summary([t for s in spoken[run] for t in s.tick_s], [h for s in spoken[run] for h in s.held],
                               [s.loop_s for s in spoken[run]]) for run in RUNS}
    times["uncachedOverCached"] = times["uncached"]["totalS"] / times["cached"]["totalS"]
    return {"comparison": comparison, "time": times}, rows


def ticks_arrays(spoken: Mapping[str, list[Spoken]]) -> dict[str, np.ndarray]:
    """Each tick of every loop of both runs (module docstring)."""
    parts = [(r, loop, t, h, s) for r, run in enumerate(RUNS) for loop, one in enumerate(spoken[run])
             for t, (h, s) in enumerate(zip(one.held, one.tick_s))]
    run, loop, tick, held, seconds = (np.array(column) for column in zip(*parts))
    return {"runs": np.array(list(RUNS)), "run": run.astype(np.int8), "loop": loop.astype(np.int32),
            "tick": tick.astype(np.int32), "held": held.astype(np.int32), "seconds": seconds.astype(np.float64)}


def speak_both(groups: Sequence[Any], speak: Callable[[Any, bool, int | None], Spoken]
               ) -> dict[str, list[Spoken]]:
    """Every loop ``groups`` spoken with and without the cache, after the warm-up of each (module docstring)."""
    for cache in RUNS.values():
        try:
            speak(groups[0], cache, WARMUP_TICKS)
        except Stopped:
            pass
    out: dict[str, list[Spoken]] = {run: [] for run in RUNS}
    for k, group in enumerate(groups):
        order = list(RUNS) if k % 2 == 0 else list(RUNS)[::-1]
        for run in order:
            out[run].append(speak(group, RUNS[run], None))
        print(json.dumps({"loop": k, "of": len(groups), **{run: round(out[run][-1].loop_s, 2) for run in RUNS}}),
              flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--prior", type=Path, help="stage B: a prior run's directory")
    model.add_argument("--campaign", type=Path, help="stage D: a campaign's directory (with --round)")
    parser.add_argument("--round", help="stage D: 'start' or a round's number")
    parser.add_argument("--instructions", type=Path, help="stage B: the artefact")
    parser.add_argument("--executor", type=Path, help="stage B: the directory of the artefact's executor spec")
    parser.add_argument("--per-airport", type=int, required=True,
                        help="flights (stage B) or select windows (stage D) of each airport, drawn")
    parser.add_argument("--seed", type=int, default=1337, help="the draw (stage B: and the flights' numbers)")
    parser.add_argument("--batch", type=int, default=1,
                        help="flights (stage B) or commanded aircraft (stage D) a loop at most")
    parser.add_argument("--device", default="cpu", help="the model's device: cpu or cuda[:k]")
    parser.add_argument("--threads", type=int, default=1, help="torch's threads on the CPU")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    args = parser.parse_args(argv)
    if (args.campaign is None) != (args.round is None):
        parser.error("--round goes with --campaign, and only with it")
    if args.round is not None and args.round != "start" and not args.round.isdigit():
        parser.error(f"--round {args.round}: 'start' or a round's number")
    if args.prior is not None and (args.instructions is None or args.executor is None):
        parser.error("--prior needs --instructions and --executor")
    if args.campaign is not None and (args.instructions is not None or args.executor is not None):
        parser.error("--campaign reads its artefact and executor spec from its campaign.json")
    if min(args.per_airport, args.batch, args.threads) < 1:
        parser.error("--per-airport, --batch and --threads are at least 1")
    out = repo_path(args.out)
    if out.exists():
        parser.error(f"{out} exists; a readout is never overwritten")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("a readout that is not a smoke needs a clean tree")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    from ts_transformer.autopilot.closed_loop import open_closed_loop

    with torch.no_grad():
        if args.prior is not None:
            prior_dir, instructions, executor = (repo_path(p)
                                                 for p in (args.prior, args.instructions, args.executor))
            open_closed_loop(instructions, executor)
            run = open_prior_run(prior_dir, instructions, executor, args.per_airport, args.seed, device)
            groups = [run.drawn[k: k + args.batch] for k in range(0, len(run.drawn), args.batch)]
            spoken = speak_both(groups, lambda group, cache, limit: prior_loop(run, group, args.seed, cache, limit))
            subject = {"stage": "B", "prior": repo_relative(prior_dir), "instructions": repo_relative(instructions),
                       "executor": repo_relative(executor), "flights": len(run.drawn)}
        else:
            from ts_transformer.campaign.round_draw import batches
            from ts_transformer.campaign.round_loop import inputs_here

            campaign = repo_path(args.campaign)
            record = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
            inputs = inputs_here(record["inputs"])
            open_closed_loop(Path(inputs["instructions"]), Path(inputs["executor"]))
            run = open_round_run(campaign, record, args.round, formal=not args.smoke, device=device)
            places = drawn_places(run.windows, args.per_airport, args.seed)
            groups = [[places[k] for k in group] for group in batches([run.windows[p] for p in places], args.batch)]
            spoken = speak_both(groups, lambda group, cache, limit: window_loop(run, group, cache, limit))
            subject = {"stage": "D", "campaign": repo_relative(campaign), "round": args.round,
                       "selectionWindows": len(run.windows), "windows": len(places)}
    summary, rows = readout(spoken)
    out.mkdir(parents=True)
    np.savez(out / "ticks.npz", **ticks_arrays(spoken))
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    write_json_atomic(out / "kv_cache.json", {
        "schema": KV_CACHE_SCHEMA, "writtenUtc": utc_now(),
        "model": {**subject, "split": SPLIT, "perAirport": args.per_airport, "seed": args.seed},
        "settings": {"batch": args.batch, "device": str(device), "threads": args.threads, "loops": len(groups),
                     "loopRows": [len(s.words) for s in spoken["cached"]], "warmupTicks": WARMUP_TICKS,
                     "binTicks": BIN_TICKS},
        **summary, "host": host_info(device), "git": git, "smoke": args.smoke})
    print(json.dumps({"out": str(out), **summary["comparison"],
                      "uncachedOverCached": summary["time"]["uncachedOverCached"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
