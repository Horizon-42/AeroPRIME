"""Stage D's selection readout: the readout's traffic windows, each commanded aircraft's random numbers the same every
round, and the sums by airport, kind and span.

Design: post_training.md §7 (D176, D214); multi_control.md §3.1, §7 (D146, D232).
"""

from __future__ import annotations

from collections import Counter
from itertools import product
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ts_transformer.campaign.multi_draw import loop_options, takeover_rule
from traffic_windows.kind_names import kind_of
from ts_transformer.campaign.multi_settings import MultiSettings
from traffic_windows.multi import span_key
from ts_transformer.campaign.round_loop import Stage
from ts_transformer.campaign import round_readout
from ts_transformer.campaign.round_readout import selection_read
from ts_transformer.campaign.round_settings import Context, batch_loop
from ts_transformer.campaign.speaker_workers import Speakers
from ts_transformer.campaign.window_loop import LANDED, LOST_SEPARATION
from ts_transformer.campaign.window_result import shortfall_readout, turns_readout
from ts_transformer.multi.census import WindowCount, loop_positions, window_losses
from traffic_windows.answering import PAIRS
from ts_transformer.multi.timing import (
    delays, landed, loop_spacings, order, quantiles, record_spacings, recorded_landings, starts_s,
)
from ts_transformer.campaign.flyable import flown_aligned
from traffic_windows.fixed_sets import listed_real_windows
from traffic_windows.multi import Anchors, left_out
from traffic_windows.scene import Window
from ts_transformer.post.window_lists import identity_of
from ts_transformer.prior.model import Prior


# ---- the selection readout
def readout_numbers(seed: int, place: int, member: int, draw: int = 0) -> np.random.Generator:
    """The numbers of commanded aircraft ``member`` of the readout's window ``place``: the same every round; draw 0 is
    the readout's, a later draw (a read of the windows again, as stage C's ceiling readout reads) its own."""
    return round_readout.readout_numbers(seed, place, draw, member=member)


def selection_windows(context: Context, settings: MultiSettings, split: str = "select") -> list[Window]:
    """The readout's windows of ``split`` (`traffic_windows.fixed_sets.listed_real_windows` with the readout's seed
    `MultiSettings.readout_seed`, spans and ``select_per_airport``; a window kept unless a commanded aircraft opens
    inside a loss it answers for, `traffic_windows.multi.left_out`). Of the aligned rule (`ALIGNED_WINDOWS`), each
    anchor's aligned real window (`traffic_windows.multi.aligned`: the aircraft airborne at t0 taken over)."""
    anchors, window_of = readout_window_of(context, settings, split)
    step_s = context.words.spec.step_s

    def kept(window: Window) -> bool:
        code = window.scene.geometry.code
        return not left_out(window, context.separations[code], context.finals[code], step_s)

    return listed_real_windows(anchors, window_of, kept, seed=settings.readout_seed, spans_s=settings.spans_s,
                               per_airport=settings.select_per_airport)


def readout_window_of(context: Context, settings: MultiSettings, split: str
                      ) -> tuple[Anchors, Callable[[Window, float], Window]]:
    """The anchors of ``split`` (the real windows the two-tier model flies) and how the readout builds an anchor's real
    window of a span (`selection_windows`): `traffic_windows.multi.aligned` (the aircraft airborne at t0 taken over),
    the commanded aircraft the model flies kept (`campaign.flyable.flown_aligned`)."""
    data = context.splits[split]
    anchors, joinable, refused = Anchors(data["windows"]), Anchors(data["commandable"]), takeover_rule(data)
    return anchors, lambda anchor, span: flown_aligned(anchor, span, joinable, data["sentences"], refused)[0]


def run_readout(window_loop: Any, places: Sequence[int], seed: int, draw: int = 0) -> list[Any]:
    """The ends of a readout batch flown by ``window_loop`` (the windows at ``places``), each commanded aircraft with
    its own numbers (`readout_numbers` of ``seed`` and ``draw``), in the loop's row order."""
    return window_loop.run([readout_numbers(seed, places[int(window_loop.window_of[b])], int(window_loop.member_of[b]),
                                            draw) for b in range(len(window_loop.order))])


#: ``extra(window, ends, start)`` → what a read adds to a window's line of `read_batch` (``start``: the Δ rows to a
#: first predicted step).
Extra = Callable[[Window, list[Any], int], tuple[Any, ...]]


def read_batch(model: Prior, context: Context, windows: Sequence[Window], places: Sequence[int],
               settings: MultiSettings, split: str, draw: int = 0, extra: Extra | None = None
               ) -> list[tuple[Any, ...]]:
    """A batch of the readout (the windows at ``places``): their first pass under stage D's loop, each aircraft with its
    own numbers (`run_readout` of the readout's seed and ``draw``); for each window, its aircraft's ends
    (`WindowResult`, in the window's order), its steps with a loss of each pair and its steps judged (the states flown
    judged again, module docstring), the time its aircraft took (`window_timing`), then ``extra``'s values when given
    (another read's own counts of the same flights)."""
    batch = [windows[p] for p in places]
    window_loop = batch_loop(model, context, split, batch, **loop_options(context),
                             shortfall_margin=settings.shortfall_margin)
    results = run_readout(window_loop, places, settings.readout_seed, draw)
    start, cycle_s = window_loop.speaking.start, window_loop.speaking.loop.params.cycle_s
    out = []
    for window, rows in zip(batch, window_loop.members, strict=True):
        ends = [results[b] for b in rows]
        losses, steps = window_losses_of(window, ends, start, context)
        out.append((ends, losses, steps, window_timing(window, ends, cycle_s),
                    *(() if extra is None else extra(window, ends, start))))
    return out


#: The fields of `window_timing`, in a readout's sums: the landing times. A readout made before `3b8a8551` holds them
#: counted from the wrong start for a taken-over aircraft; every other field of it is unchanged.
TIMING_KEYS = ("delays_s", "spacing_s", "record_spacing_s", "order")


def window_timing(window: Window, ends: Sequence[Any], cycle_s: float) -> dict[str, Any]:
    """The time a window's commanded aircraft took (`multi.timing`): each landing's delay against its
    record, the spacing at the threshold of successive landings in the loop and on the records, and the pairs landed in
    the recorded order (with the pairs). Each aircraft's crossing is counted from its start (`multi.timing.starts_s`)."""
    items = landed(window.commanded_all, starts_s(window), [e.crossing if e.outcome == LANDED else None for e in ends],
                   cycle_s)
    last_s = max([record.landing_s for record in window.commanded_all] + [item.loop_s for item in items])
    recorded = recorded_landings(window, last_s)
    return dict(zip(TIMING_KEYS, (delays(items), loop_spacings(items, recorded),
                                  record_spacings(window.commanded_all, recorded), list(order(items))), strict=True))


def window_losses_of(window: Window, ends: Sequence[Any], start: int, context: Any) -> tuple[dict[str, int], int]:
    """A window's steps with a loss of each pair (`traffic_windows.answering.PAIRS`) and its steps judged, its commanded
    aircraft at the states they flew (``ends``: their `WindowResult`s, in the window's order, ``start`` the Δ rows to a
    first predicted step), with the census's rule (`multi.census.window_losses`). As the loop judges it
    (`window_loop.WindowLoop._landed`, `_judged`): in a window of several commanded aircraft, one that landed is
    judged once more over its threshold, as a recorded one (it is responsible for nothing)."""
    code = window.scene.geometry.code
    count = WindowCount()
    window_losses(window, loop_positions(window, ends, start, context.words), context.separations[code],
                  context.finals[code], context.words.spec.step_s, count)
    return dict(count.loss_steps), count.steps


def window_line(place: int, window: Window, ends: Sequence[Any], losses: Mapping[str, int]) -> dict[str, Any]:
    """The readout's line of one window (what a window list reads of stage D): its place among
    the readout's windows, its airport, its identity (`post.window_lists.identity_of`), span and kind, and each
    commanded aircraft's key, outcome, reward and go-arounds in the window's order, with its steps of loss by pair."""
    return {"place": place, "airport": window.scene.geometry.code, "identity": identity_of("D", window),
            "span": span_key(window.span_s), "kind": kind_of(window),
            "aircraft": [record.key for record in window.commanded_all], "outcomes": [e.outcome for e in ends],
            "rewards": [e.reward for e in ends], "go_arounds": [e.go_arounds for e in ends], "loss_steps": dict(losses)}


def selection_readout(model: Prior, context: Context, windows: Sequence[Window], settings: MultiSettings,
                      speakers: Speakers | None, *, stage: Stage, split: str = "select",
                      lines: list[dict[str, Any]] | None = None, turns: dict[str, Any] | None = None,
                      ends: dict[int, list[Any]] | None = None, shortfall: dict[str, Any] | None = None
                      ) -> dict[str, Any]:
    """The readout of ``windows`` of ``split`` (module docstring; `campaign_validation`: the val days): its batches read
    here (``stage``'s `Stage.read_batch`) or by ``speakers`` (refused unless they run ``stage``), summed by airport,
    span (`span_key`) and kind, each with its ``all``; an airport's ``reward_mean`` is its ``all`` of both. ``lines``,
    when given, gets each window's line (`window_line`) in place order; ``turns``, when given, the turns of every
    commanded aircraft (`turns_readout`), apart from the readout; ``shortfall``, when given, their margin shortfalls
    likewise (`shortfall_readout`); ``ends``, when given, each window's ends (`WindowResult`, in the window's order) by
    its place."""
    places, read = selection_read(model, context, windows, settings, speakers, stage=stage, split=split)
    if ends is not None:
        ends.update((place, window_ends) for batch, parts in zip(places, read, strict=True)
                    for place, (window_ends, *_) in zip(batch, parts, strict=True))
    if turns is not None:
        turns.update(turns_readout((windows[place].scene.geometry.code, end)
                                   for batch, parts in zip(places, read, strict=True)
                                   for place, (ends, *_) in zip(batch, parts, strict=True) for end in ends))
    if shortfall is not None:
        shortfall.update(shortfall_readout((windows[place].scene.geometry.code, end)
                                           for batch, parts in zip(places, read, strict=True)
                                           for place, (window_ends, *_) in zip(batch, parts, strict=True)
                                           for end in window_ends))
    return selection_summed(windows, places, read, lines)


def selection_summed(windows: Sequence[Window], places: Sequence[Sequence[int]], read: Sequence[Any],
                     lines: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The readout (`selection_readout`) of the batches ``read`` at ``places`` of ``windows``; ``lines``, when given,
    gets each window's line (`window_line`) in place order."""
    counted: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    read_lines = []
    for batch, parts in zip(places, read, strict=True):
        for place, (ends, losses, steps, timing) in zip(batch, parts, strict=True):
            window = windows[place]
            if lines is not None:
                read_lines.append(window_line(place, window, ends, losses))
            for span, kind in product((span_key(window.span_s), "all"), (kind_of(window), "all")):
                c = counted.setdefault(window.scene.geometry.code, {}).setdefault(span, {}).setdefault(kind, _empty())
                c["windows"] += 1
                c["aircraft"] += len(ends)
                c["reward_sum"] += sum(e.reward for e in ends)
                c["outcomes"].update(e.outcome for e in ends)
                c["go_arounds"] += sum(e.go_arounds for e in ends)
                c["silent"] += sum(e.outcome == LOST_SEPARATION for e in ends)
                c["speed_mask_rows"] += sum(e.speed_mask_rows for e in ends)
                if ends[0].final_go_around_rows:        # forced, not permitted
                    rows = c.setdefault("final_go_around_rows", [0, 0])
                    for i in range(2):
                        rows[i] += sum(e.final_go_around_rows[i] for e in ends)
                c["faulty_steps"] += ends[0].faulty_steps
                c["losses_reading_fault"] += sum(e.loss_reads_fault for e in ends)
                c["steps_judged"] += steps
                for pair in PAIRS:
                    c["loss_windows"][pair] += losses[pair] > 0
                    c["loss_steps"][pair] += losses[pair]
                for key in ("delays_s", "spacing_s", "record_spacing_s"):
                    c[key] += timing[key]
                c["order"] = [c["order"][0] + timing["order"][0], c["order"][1] + timing["order"][1]]
    if lines is not None:
        lines += sorted(read_lines, key=lambda line: line["place"])
    out: dict[str, Any] = {}
    for code, spans in sorted(counted.items()):
        out[code] = {span: {kind: _summed(c) for kind, c in kinds.items()} for span, kinds in spans.items()}
        out[code]["reward_mean"] = out[code]["all"]["all"]["reward_mean"]    # what the campaign's log prints
    return out


def _summed(c: dict[str, Any]) -> dict[str, Any]:
    """A cell of the readout (`selection_readout`) with its means and quantiles."""
    return {**c, "outcomes": dict(c["outcomes"]), "reward_mean": c["reward_sum"] / c["aircraft"],
            "window_reward_mean": c["reward_sum"] / c["windows"], "delays_s": quantiles(c["delays_s"], (50, 90)),
            "spacing_s": quantiles(c["spacing_s"], (1, 5, 50)),
            "record_spacing_s": quantiles(c["record_spacing_s"], (1, 5, 50)),
            "order": {"same": c["order"][0], "pairs": c["order"][1]}}


def _empty() -> dict[str, Any]:
    return {"windows": 0, "aircraft": 0, "reward_sum": 0.0, "outcomes": Counter(), "go_arounds": 0, "silent": 0,
            "speed_mask_rows": 0, "faulty_steps": 0, "losses_reading_fault": 0, "steps_judged": 0,
            "loss_windows": dict.fromkeys(PAIRS, 0), "loss_steps": dict.fromkeys(PAIRS, 0), "delays_s": [],
            "spacing_s": [], "record_spacing_s": [], "order": [0, 0]}
