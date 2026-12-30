"""The end of one commanded aircraft in the traffic-window loop (`WindowResult`), and the turns of a set of ends summed
by airport (`turns_readout`). The window loop gives these back; the rounds, readouts and exports read them.

Design: post_training.md §7 (D101, D114, D214); multi_control.md §2.3, §6.5 (D232, D260, D301).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

from traffic_scene.separation import Loss
from ts_transformer.post.turns import Turns


def turns_readout(ends: Iterable[tuple[str, WindowResult]]) -> dict[str, Any]:
    """The turns (`Turns`) of the commanded aircraft ``ends`` (each with its airport) summed by airport and over all:
    the aircraft, the sums, and the reversals per minute of the heading drawn and of the bank flown; None where nothing
    was drawn or flown."""
    summed: dict[str, dict[str, Any]] = {}
    for code, end in ends:
        for key in (code, "all"):
            c = summed.setdefault(key, {"aircraft": 0, "heading_reversals": 0, "spoken_s": 0.0, "bank_reversals": 0,
                                        "flown_s": 0.0})
            c["aircraft"] += 1
            for name in ("heading_reversals", "spoken_s", "bank_reversals", "flown_s"):
                c[name] += getattr(end.turns, name)

    def per_min(count: int, seconds: float) -> float | None:
        return 60.0 * count / seconds if seconds > 0 else None

    return {key: {**c, "heading_reversals_per_min": per_min(c["heading_reversals"], c["spoken_s"]),
                  "bank_reversals_per_min": per_min(c["bank_reversals"], c["flown_s"])}
            for key, c in sorted(summed.items())}


def shortfall_readout(ends: Iterable[tuple[str, WindowResult]]) -> dict[str, Any]:
    """The margin shortfalls (`WindowResult.shortfall`, D301) of the commanded aircraft ``ends`` (each with its
    airport) summed by airport and over all (``all``), and by outcome within each: the aircraft and the sum; an aircraft
    without one (the loop counts none: no ``shortfall_margin``) is left out, so a readout with none is empty."""
    summed: dict[str, dict[str, Any]] = {}
    for code, end in ends:
        if end.shortfall is None:
            continue
        for key in (code, "all"):
            c = summed.setdefault(key, {"aircraft": 0, "sum": 0.0, "by_outcome": {}})
            o = c["by_outcome"].setdefault(end.outcome, {"aircraft": 0, "sum": 0.0})
            for counted in (c, o):
                counted["aircraft"] += 1
                counted["sum"] += float(end.shortfall)
    return dict(sorted(summed.items()))


@dataclass(frozen=True)
class WindowResult:
    """One commanded aircraft's end (a window's, in stage C): the commanded flight (its place in the split's signals),
    the kind of window, the outcome (the landing judge's, or `LOST_SEPARATION`), the loss of separation and the other
    aircraft's key where it ended so (with the step of the loss), the reward, the go-arounds drawn, the instructions
    drawn (the words) and their probabilities, the states on the 2 s data rows from row 0, the rows where the speed mask
    acted (it acts only between 5 NM from the threshold and the FAF) and how its heading and bank turned back and forth
    (`Turns`)."""

    index: int
    kind: str
    outcome: str
    loss: Loss | None
    loss_step: int | None
    other: str | None
    reward: float
    go_arounds: int
    words: np.ndarray
    #: [M, 4] the positions said with ``words`` (`SpeakingLoop.positions`; NaN none): a word is its class and its
    #: position, and the altitude target the grammar reads is the position's (`vocabulary.grammar.said_altitude_m`)
    positions: np.ndarray
    #: [M, 4] the probability of each of ``words`` in the distribution it was drawn from
    #: (`SpeakingLoop.word_probability`; NaN in a given row)
    word_probability: np.ndarray
    #: [M, 6] the log-probabilities as drawn of each position column's "said", then of each one's position
    #: (`SpeakingLoop.position_log_p`; NaN in a given row)
    position_log_p: np.ndarray
    states: np.ndarray
    speed_mask_rows: int
    faulty_steps: int               # the steps at which a surrounding (recorded) aircraft reads a faulty track point
    loss_reads_fault: bool          # the loss's other aircraft reads one at the event or in the 2 Δ before it
    turns: Turns                    # how often the heading drawn and the bank flown turned back
    #: its given rows K (0: not taken over): the first K of ``words`` are its labelled instructions before t0, not drawn
    given: int
    #: the judge's crossing (its runway index, its cycle row, …) of an aircraft the executor ended `landed`, a silent
    #: one's too (the window's later judgement over its threshold, `_judged`, and stage D's readouts read it); else None
    crossing: Mapping[str, Any] | None = None
    #: its margin shortfall (`window_loop`'s module docstring, D301; shares of the minimum times s); None where the loop
    #: counts none (its ``shortfall_margin`` 0)
    shortfall: float | None = None
    #: its margin shortfall by its own row charged, from row 0 to its event (`window_loop`'s module docstring, D325);
    #: summed, ``shortfall``; None where the loop counts none
    shortfall_rows: np.ndarray | None = None
    #: its record time in its window, s: from its first predicted step to the end of its record (`WindowLoop.record_s`;
    #: the same in every run of the window), which the margin shortfall per record time divides by
    #: (`post.branches.SHORTFALL_SCALES`); None where the loop counts no shortfall
    record_s: float | None = None
    #: of ``speed_mask_rows``, the rows where the deleted speed mask ``least-gap`` acted with a leader held at its present
    #: speed (training design §5, D307); 0 since that mask was deleted (2026-11-20), kept as the records hold it
    speed_mask_held_rows: int = 0
    #: under the separation mask (the mask group ``separation``), the rows where it acted by its tier (of
    #: ``speed_mask_rows``) and the rows of its fallback (no tier: nothing masked) — `masks.separation.TIERS` order; empty
    #: without it
    separation_tier_rows: tuple[int, ...] = ()
    #: under the separation mask, ``(forced, not permitted)``: the rows where the go-around was forced, and those where
    #: it was due but "go-around" was not permitted (nothing masked); empty without it
    final_go_around_rows: tuple[int, ...] = ()
    #: under the forced go-around (`Rule.FORCED_GO_AROUND`), ``(forced, not permitted)``: the rows where the go-around
    #: was forced, and those where it was due but "go-around" was not permitted; empty without it
    forced_go_around_rows: tuple[int, ...] = ()
