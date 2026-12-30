"""The points' values of standard GRPO (``values``, `Values`): a value of the reward at points before each loss of
separation, from copies of the window flown on from there. A part of `grpo_round.sampled_round`, not a runner.

After a run, each window with a loss of separation has its points (`multi.credit.value_ticks`: a set of depths before
each loss, after the first predicted step). The run's windows with points are drawn again on the run's random numbers
(`_spoken_again`); at each point every such window is copied K times and each copy is flown to its window's end, each
commanded aircraft of the copy on random numbers of its own (`Values.numbers`). One set of copies gives the values of
every aircraft of the window: an aircraft's value at a point is the mean of its reward over the copies (the reward its
sentence takes: the window's W, or the conflict credit). A sentence holds the points between its first drawn row and
its event, with their values (``Sentence.points``, `post.branches.Segmented`; `with_values`). The windows drawn again
must draw the run's words and fly its states within `STATE_BOUND_M` up to their last point (`_differed`: a copy must
repeat its original); a window that differs keeps no point and is counted.

Design: multi_control.md §2.3 (D236, D239).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch

from ts_transformer.campaign.window_loop import WindowLoop
from ts_transformer.campaign.window_result import WindowResult
from ts_transformer.prior.speaker import NUMBERS_PER_ROW
from ts_transformer.multi import credit
from ts_transformer.post.branches import STATE_BOUND_M, Sentence

if TYPE_CHECKING:
    from ts_transformer.campaign.grpo_round import Rules


@dataclass(frozen=True)
class Values:
    """The points' values of standard GRPO (module docstring): the depths of the points before each loss, s; the copies
    at a point; and a copy's random numbers, ``numbers(place, member, d, tick, k)`` for its commanded aircraft
    ``member`` in copy ``k`` at the point ``tick`` of run ``d`` of the window at ``place``."""

    depths_s: tuple[float, ...]
    continuations: int
    numbers: Callable[[int, int, int, int, int], np.random.Generator]

    def __post_init__(self) -> None:
        if not self.depths_s or min(self.depths_s) <= 0.0 or self.continuations < 1:
            raise ValueError(f"depths above 0 s and a copy or more, not {self.depths_s} and {self.continuations}")

    def depth_ticks(self, interval_s: float) -> list[int]:
        """The depths in ticks of ``interval_s``, refused by name where one is not a whole number of them."""
        ticks = [round(depth / interval_s) for depth in self.depths_s]
        if any(abs(t * interval_s - depth) > 1e-9 for t, depth in zip(ticks, self.depths_s)):
            raise ValueError(f"depths {self.depths_s} s: whole rows of {interval_s:g} s")
        return ticks


def same_prefix(a: np.ndarray, b: np.ndarray, rows: int, bound_m: float) -> bool:
    """Whether the first ``rows`` state rows of ``a`` and ``b`` (`STATE_COLUMNS`) agree: their positions and heights
    within ``bound_m``."""
    if len(a) < rows or len(b) < rows:
        return False
    return bool(np.max(np.abs(a[:rows, :3] - b[:rows, :3]), initial=0.0) <= bound_m)


def _draws(loop: WindowLoop, numbers: Sequence[np.random.Generator]) -> np.ndarray:
    """The next row's random numbers of every row of ``loop``: `NUMBERS_PER_ROW` from each row's own source where it
    is drawn (the same numbers as when it is drawn alone). A row that left the loop takes none: nothing reads its
    source after."""
    said_now = loop.speaking.said_now() & loop.speaking.held
    return np.stack([n.random(NUMBERS_PER_ROW) if said else np.zeros(NUMBERS_PER_ROW)
                     for n, said in zip(numbers, said_now)])


def _latest(points: Mapping[int, Sequence[int]]) -> dict[int, int]:
    """Each window's latest point (by its place among the windows drawn again; -1: no point)."""
    return {k: max(ticks, default=-1) for k, ticks in points.items()}


def _spoken_again(second: WindowLoop, numbers: Sequence[np.random.Generator], points: Mapping[int, Sequence[int]]
                  ) -> Iterator[tuple[int, list[int]]]:
    """The second drawing of the points' values (module docstring): ``second`` drawn again on ``numbers`` (each row's
    random numbers of its run) from its first predicted step to its windows' points (``points``: each window's ticks, by
    its place in ``second``'s windows). At each tick at which windows have a point it gives the tick and those windows: the caller
    copies them there before the loop goes on. A window's rows end at its latest point (nothing more to copy); the pass
    ends at the latest point of all, or when no row is flown."""
    while second.speaking.observing:
        second.observe()
    last = _latest(points)
    final = max([second.speaking.start] + [t for t in last.values() if t >= 0])
    while True:
        t = second.speaking.t
        due = [k for k, ticks in points.items() if t in ticks]
        if due:
            yield t, due
        done = np.zeros(len(second.order), dtype=bool)
        for k, latest in last.items():
            if 0 <= latest <= t:
                done[second.members[k]] = True
        if (done & second.speaking.alive).any():
            second.speaking.end(done & second.speaking.alive)
        if t >= final or not second.speaking.alive.any():
            break
        second.step(_draws(second, numbers))


def of_run(window_loop: Callable[[Sequence[int]], WindowLoop], loop: WindowLoop, offset: int,
           mine: Sequence[Sequence[int]], ends: Sequence[WindowResult], places: Sequence[int], d: int, rules: Rules,
           values: Values, depths: Sequence[int], copy_rows: int | None
           ) -> tuple[list[list[tuple[int, int, int]]], dict[int, dict[int, list[tuple[list[float], float]]]], int]:
    """The points' values of run ``d`` of the batch's windows (``mine``: each window's rows in ``loop``, the loop that
    flew the run from its window ``offset`` on; ``ends`` its rows' ends; ``depths`` `Values.depth_ticks`): each
    window's commanded aircraft's join, first drawn row and event (own rows), each window's points with their copies
    (`_point_values`; only the windows with a loss), and the count of windows whose second drawing differed."""
    start = int(loop.speaking.start)
    spans = [[(int(loop.joins[b]), start + int(loop.speaking.given[b]), loop.end_step(b)) for b in members]
             for members in mine]
    losses = [[ends[b].loss_step for b in members if ends[b].loss_step is not None] for members in mine]
    points = {w: ticks for w, lost in enumerate(losses) if (ticks := credit.value_ticks(lost, depths, start))}
    if not points:
        return spans, {}, 0
    found, differed = _point_values(window_loop, loop, offset, points, places, d, rules, values, copy_rows)
    return spans, found, len(differed)


def _point_values(window_loop: Callable[[Sequence[int]], WindowLoop], first: WindowLoop, offset: int,
                  points: Mapping[int, Sequence[int]], places: Sequence[int], d: int, rules: Rules, values: Values,
                  copy_rows: int | None = None) -> tuple[dict[int, dict[int, list[tuple[list[float], float]]]], list[int]]:
    """The points' values (module docstring): the windows of ``points`` (their places in the batch: each one's points,
    ticks increasing) drawn again on the random numbers of run ``d`` (``first``: the loop that flew that run, the
    batch's windows from its window ``offset`` on, `sampled_round`'s ``draws_together``), each copied
    `Values.continuations` times at each of its points and each copy flown to its window's end, each commanded aircraft
    on its random numbers of the copy. The copies of every point are held until the second drawing ends and then flown
    on as one loop (`WindowLoop.together`: each copy draws and flies what it would in its own loop). With ``copy_rows``
    the copies are held in the host's memory and flown in loops of at most that many rows, the points in order (a
    point's copies are never split, so one point's copies may pass it). Each window's points, each its copies, each the
    rewards of the copy's commanded aircraft and its reward of the window (`Rules.reward`); and the windows whose second
    drawing differed (the check that a copy repeats its original, up to each one's last point), whose points are left
    out."""
    again = sorted(points)
    second = window_loop(again)
    numbers = [rules.draw(places[again[int(second.window_of[b])]], int(second.member_of[b]), d)
               for b in range(len(second.order))]
    k_copies = values.continuations
    ticks = {k: points[w] for k, w in enumerate(again)}
    #: each point's copies (each window of ``due`` copied K times), the windows copied and the point
    held: list[tuple[WindowLoop, list[int], int]] = []
    drawn: list[np.random.Generator] = []               # each copy's rows' random numbers, in the order of ``held``
    host = None if copy_rows is None else torch.device("cpu")
    for t, due in _spoken_again(second, numbers, ticks):
        held.append((second.copy([k for k in due for _ in range(k_copies)], host), due, t))
        drawn += [values.numbers(places[again[k]], m, d, t, j) for k in due for j in range(k_copies)
                  for m in range(len(second.members[k]))]
    differed = [w - offset for w in _differed(first, second, [offset + w for w in again], _latest(ticks),
                                              list(range(len(first.windows))))]
    del second
    if not held:                                        # a second drawing that ended before its first point
        return {}, differed
    found: dict[int, dict[int, list[tuple[list[float], float]]]] = {w: {} for w in again}
    row = 0                                             # the first row of a loop's copies in ``drawn``
    for part in _parts([len(copies.order) for copies, _, _ in held], copy_rows):
        joint = WindowLoop.together([(held[i][0], range(len(held[i][0].windows))) for i in part], first.device, None)
        copied = [held[i][1:] for i in part]
        for i in part:
            held[i] = None                              # the copies' caches freed: the joint loop holds its own
        ends = joint.finish(drawn[row:row + len(joint.order)])
        row += len(joint.order)
        n = 0                                           # the joint loop's first window of each point's copies
        for due, t in copied:
            for k in due:
                found[again[k]][t] = [([ends[b].reward for b in joint.members[n + j]],
                                       rules.reward([ends[b] for b in joint.members[n + j]])) for j in range(k_copies)]
                n += k_copies
        del joint, ends
    return {w: at for w, at in found.items() if w not in differed}, differed


def _parts(rows: Sequence[int], most: int | None) -> list[list[int]]:
    """The items of ``rows`` (each one's rows) in consecutive parts, each part's rows at most ``most`` (None: one part
    of all); an item of more rows than ``most`` is a part alone."""
    if most is None:
        return [list(range(len(rows)))]
    out: list[list[int]] = []
    total = 0
    for i, count in enumerate(rows):
        if not out or total + count > most:
            out.append([])
            total = 0
        out[-1].append(i)
        total += count
    return out


def with_values(said: Sequence[Sequence[tuple[int, Sentence]]],
                flown: Mapping[int, Mapping[int, Sequence[tuple[list[float], float]]]],
                spans: Mapping[int, Sequence[tuple[int, int, int]]], partners: Sequence[frozenset[int]] | None
                ) -> list[list[tuple[int, Sentence]]]:
    """A window's sentences (each commanded aircraft's, with their runs) with the points' values: each sentence of a
    run with points (``flown``: each point's copies, `_point_values`) holds the points between its first drawn row and
    its event (``spans``: each aircraft's join, first drawn row and event in each run, own rows), each with the mean of
    the aircraft's reward over the point's copies: its own plus its conflict partners' (``partners``) or, without
    them, the copy's reward of the window."""
    def reward(copy: tuple[list[float], float], m: int) -> float:
        own, window = copy
        if partners is None:
            return window
        return float(credit.conflict_rewards(np.array([own], dtype=np.float64).T, partners)[m, 0])

    out = []
    for m, spoken in enumerate(said):
        kept = []
        for d, sentence in spoken:
            at = flown[d] if d in flown else {}
            join, first, event = spans[d][m]
            ticks = [t for t in sorted(at) if first < t - join < event]
            kept.append((d, replace(sentence, points=tuple(t - join for t in ticks),
                                    values=tuple(float(np.mean([reward(c, m) for c in at[t]])) for t in ticks))))
        out.append(kept)
    return out


def _differed(first: WindowLoop, second: WindowLoop, again: Sequence[int], last: Mapping[int, int],
              places: Sequence[int]) -> list[int]:
    """The check that a copy repeats its original (module docstring): the places of the windows drawn again whose
    second drawing (``second``, the windows ``again``) did not draw the first's (``first``) words or fly its states
    within `STATE_BOUND_M` up to each one's last point (``last``, by its place in ``again``; below 0: none)."""
    differed = []
    for k, w in enumerate(again):
        if last[k] < 0:
            continue
        for b_second, b_first in zip(second.members[k], first.members[w]):
            join = int(second.speaking.join_ticks[b_second])
            said = last[k] - join - second.speaking.start
            if said < 0 or (said == 0 and join > 0):             # nothing drawn for it before the point
                continue
            ours, theirs = second.speaking.states(b_second), first.speaking.states(b_first)
            if said == 0 and len(ours) == (second.speaking.start + int(second.speaking.given[b_second])) * second.every:
                continue                    # ended at its first predicted step before a row flown: nothing to compare
            # an aircraft the executor ended before the point: its whole flight, the same length in both drawings
            rows = min((last[k] - join) * second.every + 1, len(theirs))
            ended = rows < (last[k] - join) * second.every + 1
            if not (np.array_equal(second.speaking.said(b_second)[:said], first.speaking.said(b_first)[:said])
                    and same_prefix(ours, theirs, rows, STATE_BOUND_M) and (not ended or len(ours) == len(theirs))):
                differed.append(places[w])
                break
    return differed
