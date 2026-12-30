"""The draw of a round's traffic windows (steps 1 and 2 of a round in `campaign_train`): each kind's candidates and the
batches in which the prior draws their instructions.

Design: post_training.md §2 (D100, D113, D231); multi_control.md §3.1 (D146).
"""

from __future__ import annotations


from collections import Counter
from typing import Any, Container, Mapping, Sequence

import numpy as np

from ts_transformer.campaign.hard_list import hard_among
from ts_transformer.campaign.round_settings import KINDS, Context
from traffic_windows.judge import opens_inside_loss
from traffic_windows.kinds import judged_window, kind_window
from traffic_windows.scene import Window


# ---- the draw
def draw_round(context: Context, per_kind: Mapping[str, int], rng: np.random.Generator, *,
               among: Sequence[Window] | None = None, taken: Container[tuple[str, str]] = frozenset()
               ) -> tuple[list[Window], dict[str, Any]]:
    """The round's windows (step 1 of `campaign_train`'s round), kind after kind in `KINDS` order, and what the draw
    counted: the windows drawn of each kind, those left out for opening inside a loss of separation, and a
    shortfall. ``among``: the real windows they are drawn from (None: every train window). ``taken``: the kinds and
    flights not drawn (the windows the round holds already)."""
    train = context.splits["train"]
    among = train["windows"] if among is None else among
    separations, step_s = context.separations, context.words.spec.step_s
    out: dict[str, list[Window]] = {kind: [] for kind in KINDS if per_kind[kind] > 0}
    left_out: Counter = Counter()
    for i in rng.permutation(len(among)):
        real = among[int(i)]
        code = real.scene.geometry.code
        for kind, drawn in out.items():
            if len(drawn) == per_kind[kind] or (kind, real.commanded.key) in taken:
                continue
            window = kind_window(kind, real, rng, separations[code])
            if window is None:
                continue
            judged = judged_window(window, train["signals"], step_s)
            if opens_inside_loss(judged, separations[code], context.finals[code], step_s):
                left_out[kind] += 1
            else:
                drawn.append(window)
        if all(len(drawn) == per_kind[kind] for kind, drawn in out.items()):
            break
    return [w for drawn in out.values() for w in drawn], {
        "drawn": {kind: len(drawn) for kind, drawn in out.items()}, "left_out_inside_loss": dict(left_out),
        "shortfall": {kind: per_kind[kind] - len(drawn) for kind, drawn in out.items() if len(drawn) < per_kind[kind]}}


def draw_with_hard(context: Context, per_kind: Mapping[str, int], hard_per_kind: Mapping[str, int],
                   hard: set[tuple[str, float]], rng: np.random.Generator) -> tuple[list[Window], dict[str, Any]]:
    """The windows of a round with a hard list: those of a round without one (`draw_round` of ``per_kind``), then
    ``hard_per_kind`` drawn from the hard flights (``hard``, `hard_list.hard_windows_of`; airports as the list holds
    them), none of a kind and flight that the round holds already. The record is `draw_round`'s of the first part, with
    ``hard``: the same of the second, the place of its first window (``first_place``) and the list's length."""
    plain, record = draw_round(context, per_kind, rng)
    among = hard_among(context.splits["train"]["windows"], hard)
    more, counted = draw_round(context, hard_per_kind, rng, among=among,
                               taken={(w.kind, w.commanded.key) for w in plain})
    return plain + more, {**record, "hard": {**counted, "first_place": len(plain), "listed": len(among)}}


def batches(windows: Sequence[Window], size: int) -> list[list[int]]:
    """The windows' places in batches of at most ``size`` rows (a window's rows are its commanded aircraft: stage C's
    window has one, so ``size`` windows), each of one span T_w (`span_s`), that command each flight once (the first
    batch of the window's span with room for its rows and without any of its commanded flights, so that a batch's rows
    and ticks are alike), each in the order of its anchors' places in the signals (`sampled_round`'s rule). A window of
    more rows than ``size`` is a batch alone."""
    out: list[list[int]] = []
    rows: list[int] = []
    for place, window in enumerate(windows):
        mine = set(window.signal_indices)
        home = next((k for k, b in enumerate(out)
                     if windows[b[0]].span_s == window.span_s and rows[k] + len(mine) <= size
                     and all(not mine & set(windows[p].signal_indices) for p in b)), None)
        if home is None:
            out.append([place])
            rows.append(len(mine))
        else:
            out[home].append(place)
            rows[home] += len(mine)
    return [sorted(b, key=lambda p: windows[p].signal_index) for b in out]


def window_squares(windows: Sequence[Window], places: Sequence[int]) -> int:
    """The sum of the rows squared of the windows at ``places`` (a window's rows are its commanded aircraft): what a
    batch's searches hold grows with it (`round_speak.batch_kinds`)."""
    return sum(len(windows[p].signal_indices) ** 2 for p in places)
