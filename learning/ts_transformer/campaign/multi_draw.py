"""The traffic windows of a round of stage D: drawn by kind and span, each commanded aircraft judged as `left_out`
judges it. The windows are aligned with stage C's kinds, with the aircraft airborne at t0 taken over
(`ALIGNED_WINDOWS`), to which a campaign may add windows compressed further than stage C's range (the span windows of
D146 are archived, `round_settings.SUPERSEDED`).

Design: multi_control.md §3, §3.1 (D145, D146, D212, D232, D259); post_training.md §9.
"""

from __future__ import annotations


from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from ts_transformer.campaign.flyable import flown_aligned
from ts_transformer.campaign.multi_settings import MultiSettings, kind_counts, span_counts
from traffic_windows.multi import span_key
from ts_transformer.campaign.round_draw import batches
from ts_transformer.campaign.round_settings import Context
from ts_transformer.campaign.round_speak import SPEAK, batch_kinds
from traffic_windows.answering import Answering
from ts_transformer.prior.speaker import MOST_GO_AROUNDS
from traffic_windows.kinds import judged_window, kind_window
from traffic_windows.multi import Anchors, left_out
from traffic_windows.scene import Window


def _span_batches(windows: Sequence[Window], settings: MultiSettings) -> list[list[int]]:
    """The windows' places in batches of `MultiSettings.batch_rows`: the windows of each span in `round_draw.batches` of
    that span's rows, span after span; a window of another span is refused by name."""
    others = {w.span_s for w in windows} - set(settings.spans_s)
    if others:
        raise ValueError(f"windows of spans {sorted(others)} s, not of this campaign's {settings.spans_s}")
    out = []
    for span, size in zip(settings.spans_s, settings.batch_rows):
        places = [p for p, w in enumerate(windows) if w.span_s == span]
        out += [[places[i] for i in batch] for batch in batches([windows[p] for p in places], size)]
    return out


def _ruled_kinds(windows: Sequence[Window], ruled: Sequence[Sequence[int]], settings: MultiSettings) -> list[str]:
    """The kind of each batch of `_span_batches` by the rule (`round_speak.batch_kinds`): "cpu" or `SPEAK`."""
    return batch_kinds(windows, ruled, settings.cpu_batches, settings.cpu_period, settings.gpu_squares, SPEAK)


def span_batches(windows: Sequence[Window], settings: MultiSettings) -> list[list[int]]:
    """The windows' places in batches (`Stage.batches`): `_span_batches`; with `MultiSettings.gpu_batch_rows`, of each
    span the batches the rule gives the CPU as they are, then the windows of the batches it gives the speak device, in
    their order, in `round_draw.batches` of that span's GPU rows (the user, 2026-11-17)."""
    ruled = _span_batches(windows, settings)
    if not settings.gpu_batch_rows:
        return ruled
    kinds = _ruled_kinds(windows, ruled, settings)
    out = []
    for span, size in zip(settings.spans_s, settings.gpu_batch_rows):
        mine = [(batch, kind) for batch, kind in zip(ruled, kinds) if windows[batch[0]].span_s == span]
        out += [batch for batch, kind in mine if kind == "cpu"]
        places = [p for batch, kind in mine if kind == SPEAK for p in batch]
        out += [[places[i] for i in batch] for batch in batches([windows[p] for p in places], size)]
    return out


def span_kinds(windows: Sequence[Window], places: Sequence[Sequence[int]], settings: MultiSettings, speak: str
               ) -> list[str]:
    """The kind of device of each batch at ``places`` (`Stage.kinds`; ``speak``: the speak device's kind): the rule's
    (`round_speak.batch_kinds`); with `MultiSettings.gpu_batch_rows`, "cpu" for a batch that the rule gives the CPU
    (`span_batches` keeps it as it is), ``speak`` for every other."""
    if not settings.gpu_batch_rows:
        return batch_kinds(windows, places, settings.cpu_batches, settings.cpu_period, settings.gpu_squares, speak)
    ruled = _span_batches(windows, settings)
    on_cpu = {tuple(batch) for batch, kind in zip(ruled, _ruled_kinds(windows, ruled, settings)) if kind == "cpu"}
    return ["cpu" if tuple(batch) in on_cpu else speak for batch in places]


def loop_options(context: Context) -> dict[str, Any]:
    """Stage D's options of the window loop: the rule of who is responsible for a loss of separation and the window
    input of each tick (for Joint Control Attention)."""
    return {"answering": Answering(context.separations, context.finals, context.words.spec.step_s), "joint": True}


# ---- the draw
def takeover_rule(data: Mapping[str, Any]):
    """The start's reason not to take a flight of a split over (`campaign.flyable.flown`'s ``not_taken_over``:
    `autopilot.start.Start.not_taken_over` on its closed-loop sentence), ``data`` the split's (`round_settings.split_data`:
    its opened start and its sentences)."""
    return lambda index, given: data["start"].not_taken_over(index, data["sentences"][index], given,
                                                             most_go_arounds=MOST_GO_AROUNDS)


def draw_windows(context: Context, settings: MultiSettings, rng: np.random.Generator
                 ) -> tuple[list[Window], dict[str, Any]]:
    """A round's windows (module docstring): the train's real windows in a permutation, each in turn an anchor of each
    kind still short, its span drawn with the round's numbers among that kind's spans still short, its kind's window
    built with the round's numbers (`traffic_windows.kinds.kind_window`), its commanded aircraft chosen on that window's
    scene (`traffic_windows.multi.aligned`) and those the model flies kept (`campaign.flyable.flown`); a window left out
    when a commanded aircraft opens inside a loss it is responsible for (`left_out`,
    `traffic_windows.kinds.judged_window`). Kind after kind in `traffic_windows.kind_names.WINDOW_KINDS` order, then the
    windows compressed further (`kind_counts`), span after span; what the draw counted by kind and span: the windows
    drawn, those left out, the anchors whose kind admits no window (A without a flight far enough, D without an aircraft
    ahead), a shortfall, and of the windows drawn their commanded and taken-over aircraft, the given rows and the
    aircraft in the air at t0 left recorded by reason."""
    train = context.splits["train"]
    joinable, refused = Anchors(train["commandable"]), takeover_rule(train)
    separations, step_s = context.separations, context.words.spec.step_s
    wanted = span_counts(settings)
    out = {kind: {span_key(span): [] for span in settings.spans_s} for kind, count in kind_counts(settings).items()
           if count > 0}
    counted = {kind: {key: Counter() for key in spans} for kind, spans in out.items()}
    for i in rng.permutation(len(train["windows"])):
        real = train["windows"][int(i)]
        code = real.scene.geometry.code
        for kind, by_span in out.items():
            short = [span for span in settings.spans_s if len(by_span[span_key(span)]) < wanted[kind][span_key(span)]]
            if not short:
                continue
            span = short[int(rng.integers(len(short)))]                  # the window's span: the round's numbers
            count = counted[kind][span_key(span)]
            shaped = kind_window(kind, real, rng, separations[code],
                                 a_without_opposite=settings.a_without_opposite)
            if shaped is None:
                count["no_window_of_kind"] += 1
                continue
            window, recorded = flown_aligned(shaped, span, joinable, train["sentences"], refused)
            if left_out(judged_window(window, train["signals"], step_s), separations[code], context.finals[code],
                        step_s):
                count["left_out"] += 1
                continue
            by_span[span_key(span)].append(window)
            given = window.given_rows()
            count.update({"commanded": len(given), "taken_over": int(np.count_nonzero(given)),
                          "given_rows": int(given.sum())})
            count.update({f"recorded_at_t0_{why}": n for why, n in recorded.items()})
        if all(len(drawn) == wanted[kind][key] for kind, by_span in out.items() for key, drawn in by_span.items()):
            break
    return [w for by_span in out.values() for drawn in by_span.values() for w in drawn], {
        "drawn": {kind: {key: len(drawn) for key, drawn in by_span.items()} for kind, by_span in out.items()},
        "counted": {kind: {key: dict(c) for key, c in by_span.items()} for kind, by_span in counted.items()},
        "shortfall": {kind: short for kind, by_span in out.items()
                      if (short := {key: wanted[kind][key] - len(drawn) for key, drawn in by_span.items()
                                    if len(drawn) < wanted[kind][key]})}}
