"""The groups of standard GRPO: the random numbers of a round, the groups of runs and their advantage, and the samples
they give the loss.

**Random numbers**: a window's first instruction sequence (its first run) draws from the seed, the round and the window
(draw 0), each other run from a stream of its own (`landed_numbers`). Each is a numpy generator of its own: five
uniform numbers of the inverse-transform draw for each instruction step drawn, as free generation draws them.

**A group** (an *advantage group*) is the instruction sequences of one commanded aircraft over the runs of its
window, each drawn from the window's start. The advantage of each is its reward minus the mean of the group, on the
rows from the group's first predicted step (``Group.branch``) on; a group whose rewards are all the same gives no
sample.

Naming against the thesis (Chapter 4, Group Advantage): the thesis calls the M runs of a whole window a *group*, and
within it gives each commanded aircraft its own advantage from its own M rewards. A `Group` here is one such aircraft's
part of that thesis group, its *advantage group*: a window with n commanded aircraft is one thesis group and n
advantage groups. The advantages are the same under both names; only the word differs.

**A group's weight** (`GROUP_WEIGHTS`): `EQUAL`, every group's advantages as they are, or `SPREAD`: each group's
advantages divided by the standard deviation of its rewards (`Group.spread`), GRPO's normalised reward (DeepSeekMath
§4.1.2).

**A window of several commanded aircraft**: a group names the aircraft it is of (``Group.varied``, its place among the
window's commanded aircraft; with one commanded aircraft: 0), its rewards are the window's (the caller's rule), and
each instruction sequence counts its rows only up to the aircraft's event (``Sentence.until``: the row of its end or of
its loss of separation, from which it is silent); with one commanded aircraft a sequence ends at its event (no bound).

**A window sample** (for Joint Control Attention). An instruction sequence may hold the other commanded aircraft of its
window (``Sentence.window``: each one's sequence placed at its join tick on the window's ticks, `Placed`;
``Sentence.join``: its own). `samples` then gives each such sequence as a window sample: every sequence of the window
on the window's ticks (`prior.batch.collate`'s ``starts``), the window input of the traffic module's input (each
window's rows; its rows of sequences as keys), and only its own rows counted, as a sequence alone counts them. A
sequence without ``window`` is a sample alone.

**An instruction sequence with the points' values** (``Sentence.points``, ``Sentence.values``). In a standard GRPO
group, a sequence may hold points of its own rows, each with a value: the mean reward of K continuations of its window
from that point. Its advantage is then given row by row (`Segmented`): on its rows before its earliest point, that
point's value less the group's mean; between two points, the later point's value less the earlier one's; from its
latest point on, its own reward less that point's value. Their sum over the segments is its reward less the group's
mean, its advantage without the points. A sequence without points has that advantage on every row.

**The reversals of a tied group** (``Sentence.reversals``, `Group.reversal_advantages`). An instruction sequence of
standard GRPO may hold its reversals, the heading and angle words that turn back. A group whose rewards are all the
same and above 0 gives no sample by its outcome; with a weight β above 0 (`samples`' ``reversal_weight``) it gives each
sequence −β times its reversals less the group's mean, where they differ. A group whose rewards differ gives its sample
with no reversal term: the reversals never reorder a group's outcomes.

**The spacing waste of a tied group** (``Sentence.waste_s``, `Group.waste_advantages`). A sequence of standard GRPO may
hold its aircraft's spacing waste in its draw, s (the multi-aircraft control's `multi.spacing`; None where it did not
land). In a group whose rewards are all the same and above 0, whose aircraft landed in every sequence and whose wastes
differ, with a weight β_w above 0 (`samples`' ``waste_weight``) each sequence gets −β_w times its waste less the group's
mean, added to the reversal term (each term where it applies); as the reversals, it never reorders a group's outcomes.
Thesis: β is λ_smooth and β_w is λ_cap (the thesis's β is the KL weight); with `LEADER` the waste is −r_cap
(design symbols.md).

**The later loss of a failed group** (``Sentence.lost_s``, `Group.late_advantages`). A sequence of standard GRPO may
hold the time from its aircraft's first predicted step to its loss of separation in its draw, s (None where it did not
end so). In a group whose rewards are all 0 and whose aircraft lost separation in every sequence, at times that differ,
with a weight λ_late above 0 (`samples`' ``late_weight``) each sequence gets +λ_late times its time less the group's
mean: a later loss is better. Such a group gives no sample by its outcome, so this term too never reorders a group's
outcomes.

**The margin shortfall of a tied group** (``Sentence.shortfall``, `Group.shortfall_advantages`). A sequence of standard
GRPO may hold its aircraft's margin shortfall in its draw (`campaign.window_loop`'s module docstring: how far and how
long the aircraft was inside the band above the separation minimum against the aircraft it must give way to, and the
whole band from its loss on; None where not counted, and where the aircraft ended otherwise than by a landing or a
loss of separation). In a group whose rewards are all the same and whose shortfalls differ, where the aircraft landed
in every sequence or lost separation in every sequence — with the conflict credit a reward does not tell which, and a
draw that avoids the loss by another failure, or by its partner's failure, is not paid — with a weight λ_m above 0
(`samples`' ``shortfall_weight``) each sequence gets −λ_m times its shortfall less the group's mean, added to the other
terms; it never reorders a group's outcomes. In a group that the later-loss term reads too, both terms count the time
of the loss.

Design: post_training.md §2, §9 (D94, D221); multi_control.md §2, §4 (D142, D144, D149, D153, D195, D212, D221, D236,
D260, D277, D280, D301); vocabulary.md (D97).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from ts_transformer.post.loss import Samples
from ts_transformer.post.traffic_attention import traffic_of
from ts_transformer.prior.batch import collate
from ts_transformer.prior.speaker import Permitted

#: The default runs of a window, M (the size of a group): the default of `--continuations`; each campaign records
#: its own.
CONTINUATIONS = 8
#: The bound on a state flown again, m (a window drawn again to reach its points must fly the run's states). MIRROR of
#: `autopilot.conformance.STATE_BOUND_M`, which the post-training's runners do not import (the architecture test):
#: `tests/test_grpo_round.py` pins the two.
STATE_BOUND_M = 1e-6
#: The weights of a group (module docstring)
EQUAL = "equal"
SPREAD = "spread"
GROUP_WEIGHTS = (EQUAL, SPREAD)


def first_numbers(seed: int, round_: int, window: int) -> np.random.Generator:
    """The random numbers of window ``window``'s first instruction sequence in round ``round_``."""
    return np.random.default_rng([seed, round_, window])


def landed_numbers(seed: int, round_: int, window: int, draw: int) -> np.random.Generator:
    """The random numbers of run ``draw`` of window ``window`` in round ``round_`` (the runs of standard GRPO): run 0 is
    the window's first instruction sequence (`first_numbers`), run d a stream of its own (its fourth number 2**30)."""
    return first_numbers(seed, round_, window) if draw == 0 else np.random.default_rng([seed, round_, window, 1 << 30,
                                                                                        draw])


@dataclass(frozen=True)
class Placed:
    """A commanded aircraft's instruction sequence placed on its window's ticks (module docstring): its rows with the
    words said as targets, the speaker's records of them, its tokens at each row and its join tick."""

    rows: Any
    permitted: Permitted
    tokens: list[np.ndarray]
    join: int


@dataclass(frozen=True)
class Sentence:
    """One sentence of a group: its rows with the words said as targets (`prior.batch.SentenceRows`), the speaker's
    records of them, its tokens at each row and its reward."""

    rows: Any
    permitted: Permitted
    tokens: list[np.ndarray]
    reward: float
    #: the row of its event (its end, or the row from which it is silent), after which no row is counted; None: its rows
    #: end there (with one commanded aircraft)
    until: int | None = None
    #: the other commanded aircraft of its window, in their order among its commanded aircraft (module docstring);
    #: empty: a sample alone
    window: tuple[Placed, ...] = ()
    #: its own join tick on its window's ticks (read with ``window``)
    join: int = 0
    #: its points (Δ rows of its own, increasing) and each one's value (`Segmented`); empty: none
    points: tuple[int, ...] = ()
    values: tuple[float, ...] = ()
    #: its heading and angle words that turn back (`post.turns.Turns`); None: not counted
    reversals: int | None = None
    #: its aircraft's spacing waste in its draw, s (module docstring); None: it did not land, or not counted
    waste_s: float | None = None
    #: the time from its loop's first predicted step to its aircraft's loss of separation in its draw, s (module
    #: docstring; the same origin in every draw of its group); None: it did not end by a loss of separation, or not
    #: counted
    lost_s: float | None = None
    #: its aircraft's margin shortfall in its draw, shares of the minimum times s (module docstring); None: not counted,
    #: or its aircraft ended otherwise than by a landing or a loss of separation
    shortfall: float | None = None

    def __post_init__(self) -> None:
        if len(self.values) != len(self.points) or list(self.points) != sorted(set(self.points)):
            raise ValueError(f"points increasing, with a value each, not {self.points} and {self.values}")


@dataclass(frozen=True)
class Group:
    """An advantage group (module docstring; one commanded aircraft's part of the thesis's group): the window, its
    first predicted step (a Δ row), the first sentence (draw 0's, or
    the earliest draw's that said a row) and the others."""

    window: int
    branch: int
    first: Sentence
    continuations: tuple[Sentence, ...]
    #: the aircraft it is of: its place among the window's commanded aircraft (module docstring)
    varied: int = 0

    @property
    def sentences(self) -> tuple[Sentence, ...]:
        return (self.first, *self.continuations)

    def advantages(self) -> np.ndarray:
        """Each sentence's reward minus the mean of the group's."""
        rewards = np.array([s.reward for s in self.sentences], dtype=np.float64)
        return rewards - rewards.mean()

    @property
    def informative(self) -> bool:
        """Whether its rewards differ (a group whose rewards are all the same gives no sample). Thesis: a group of
        G_out (design symbols.md)."""
        rewards = [s.reward for s in self.sentences]
        return max(rewards) > min(rewards)

    def reversal_advantages(self, weight: float) -> np.ndarray | None:
        """The reversal term (module docstring): in a group whose rewards are all the same and above 0, each sentence's
        reversals less the group's mean, times −``weight``; None in a group whose rewards differ or are 0, and where the
        reversals are all the same. A sentence without its reversals is refused by name."""
        if self.informative or self.first.reward <= 0.0:
            return None
        counts = [s.reversals for s in self.sentences]
        if None in counts:
            raise ValueError("a sentence without its reversals (D260): standard GRPO's sentences hold them")
        counts = np.array(counts, dtype=np.float64)
        if counts.max() == counts.min():
            return None
        return -weight * (counts - counts.mean())

    def waste_advantages(self, weight: float) -> np.ndarray | None:
        """The waste term (module docstring): in a group whose rewards are all the same and above 0 and whose aircraft
        landed in every sentence, each sentence's waste less the group's mean, times −``weight``; None in a group whose
        rewards differ or are 0, where a sentence has no waste, and where the wastes are all the same."""
        if self.informative or self.first.reward <= 0.0:
            return None
        wastes = [s.waste_s for s in self.sentences]
        if None in wastes:
            return None
        wastes = np.array(wastes, dtype=np.float64)
        if wastes.max() == wastes.min():
            return None
        return -weight * (wastes - wastes.mean())

    def late_advantages(self, weight: float) -> np.ndarray | None:
        """The later-loss term (module docstring): in a group whose rewards are all 0 and whose aircraft lost separation
        in every sentence, each sentence's time to its loss less the group's mean, times ``weight``; None in a group
        whose rewards differ or are above 0, where a sentence did not end by a loss of separation, and where the times
        are all the same."""
        if self.informative or self.first.reward > 0.0:
            return None
        times = [s.lost_s for s in self.sentences]
        if None in times:
            return None
        times = np.array(times, dtype=np.float64)
        if times.max() == times.min():
            return None
        return weight * (times - times.mean())

    def shortfall_advantages(self, weight: float) -> np.ndarray | None:
        """The shortfall term (module docstring): in a group whose rewards are all the same, each sentence's margin
        shortfall less the group's mean, times −``weight``; None in a group whose rewards differ, where a sentence has
        no shortfall (not counted, or its aircraft neither landed nor lost separation), where some sentences ended by a
        loss of separation and others by a landing, and where the shortfalls are all the same."""
        shortfalls = [s.shortfall for s in self.sentences]
        lost = [s.lost_s is not None for s in self.sentences]
        if self.informative or None in shortfalls or any(lost) and not all(lost):
            return None
        shortfalls = np.array(shortfalls, dtype=np.float64)
        if shortfalls.max() == shortfalls.min():
            return None
        return -weight * (shortfalls - shortfalls.mean())

    def tied_advantages(self, reversal_weight: float, waste_weight: float, late_weight: float = 0.0,
                        shortfall_weight: float = 0.0) -> np.ndarray | None:
        """A tied group's advantage (module docstring): its reversal term with ``reversal_weight`` above 0 plus its waste
        term with ``waste_weight`` above 0, its later-loss term with ``late_weight`` above 0 and its shortfall term with
        ``shortfall_weight`` above 0, each where it applies (the first two only in a group above 0, the third only in a
        group at 0 lost in every sentence, the fourth where every sentence landed or every sentence lost separation);
        None where none applies."""
        terms = [t for t in (self.reversal_advantages(reversal_weight) if reversal_weight > 0.0 else None,
                             self.waste_advantages(waste_weight) if waste_weight > 0.0 else None,
                             self.late_advantages(late_weight) if late_weight > 0.0 else None,
                             self.shortfall_advantages(shortfall_weight) if shortfall_weight > 0.0 else None)
                 if t is not None]
        return np.sum(terms, axis=0) if terms else None

    @property
    def spread(self) -> float:
        """The standard deviation of its rewards (`SPREAD`: the population's, over its sentences; 0 for a group
        whose rewards are all the same). Thesis: σ_a (design symbols.md)."""
        return float(np.std([s.reward for s in self.sentences]))

@dataclass(frozen=True)
class Segmented:
    """An instruction sequence's advantage row by row by its points' values (module docstring): its
    group's mean reward, its points (Δ rows of its own, increasing), their values and its own reward."""

    mean: float
    points: tuple[int, ...]
    values: tuple[float, ...]
    reward: float

    def advantages(self, length: int) -> np.ndarray:
        """The advantage on each of its first ``length`` rows: before the earliest point, that point's value less the
        mean; from a point to the next, the next one's value less this one's; from the latest point on, the reward less
        its value."""
        out = np.zeros(length, dtype=np.float64)
        for start, end, before, after in zip((0, *self.points), (*self.points, max(length, self.points[-1])),
                                             (self.mean, *self.values), (*self.values, self.reward)):
            out[start:end] = after - before
        return out


def samples(groups: Sequence[Group], device: torch.device, scale: float | Sequence[float] = 1.0,
            reversal_weight: float = 0.0,
            waste_weight: float = 0.0, late_weight: float = 0.0, shortfall_weight: float = 0.0) -> Samples:
    """The loss's batch of the samples of ``groups`` (`post.loss.Samples`): every sentence of every informative group,
    its advantage on the rows from its group's first predicted step on up to its event (``Sentence.until``; and only
    there), the speaker's records joined and the tokens padded to the longest sentence (`traffic_attention.traffic_of`).
    A sentence with points has its advantage row by row (`Segmented`). Each advantage times ``scale`` (a group's
    weight: one for every group, or one for each group of ``groups``). With ``reversal_weight``, ``waste_weight``, ``late_weight`` or ``shortfall_weight`` above 0, a group whose
    rewards are all the same gives its sentences their `Group.tied_advantages`."""
    scales = [float(s) for s in scale] if isinstance(scale, Sequence) else [float(scale)] * len(groups)
    if len(scales) != len(groups):
        raise ValueError(f"{len(scales)} group weights for {len(groups)} groups")
    items, weights = [], []
    for unit, weight in zip(groups, scales):
        own = _items(unit, reversal_weight, waste_weight, late_weight, shortfall_weight)
        items += own
        weights += [weight] * len(own)
    if not items:
        raise ValueError("no informative group: no sample")
    return _samples_of(items, device, weights)


def _samples_of(items: Sequence[tuple[Sentence, float | Segmented, int]], device: torch.device,
                scales: Sequence[float]) -> Samples:
    """`samples` of its items (each its sentence, its advantage and its first counted row), each advantage times its
    group's weight (``scales``, one an item)."""
    if any(s.window for s, _, _ in items):
        return _window_samples(items, device, scales)
    rows = collate([s.rows for s, _, _ in items], device)
    length = rows.asked.shape[1]
    empty = np.zeros((0, items[0][0].tokens[0].shape[1]), dtype=np.float32)
    tokens = [s.tokens + [empty] * (length - len(s.tokens)) for s, _, _ in items]
    steps = torch.arange(length, device=device)[None, :]
    after = steps >= torch.tensor([b for _, _, b in items], device=device)[:, None]
    counted = rows.asked & after
    if any(s.until is not None for s, _, _ in items):
        until = torch.tensor([length if s.until is None else s.until for s, _, _ in items], device=device)[:, None]
        counted = counted & (steps < until)
    advantage = torch.as_tensor(np.stack([_row_advantages(a, 0, length, scale)
                                          for (_, a, _), scale in zip(items, scales)]),
                                device=device) * counted
    return Samples(rows, Permitted.join([s.permitted for s, _, _ in items]), traffic_of(tokens, device),
                   advantage, counted)


def _items(unit: Group, reversal_weight: float = 0.0, waste_weight: float = 0.0, late_weight: float = 0.0,
           shortfall_weight: float = 0.0) -> list[tuple[Sentence, float | Segmented, int]]:
    """The samples of one group (`samples`), each its sentence, its advantage (the group's number, or a sentence's
    `Segmented` advantage where it has points) and its first counted row; none of a group that is not informative,
    but its tied advantage with ``reversal_weight``, ``waste_weight``, ``late_weight`` or ``shortfall_weight`` above 0
    (`Group.tied_advantages`)."""
    if not unit.informative:
        tied = unit.tied_advantages(reversal_weight, waste_weight, late_weight, shortfall_weight)
        if tied is None:
            return []
        if any(s.points for s in unit.sentences):
            raise ValueError("a tied group's advantage (D260, D277, D280, D301) goes without the points' values")
        return [(sentence, float(a), unit.branch) for sentence, a in zip(unit.sentences, tied)]
    mean = float(np.mean([s.reward for s in unit.sentences]))
    return [(sentence, Segmented(mean, sentence.points, sentence.values, sentence.reward) if sentence.points
             else advantage, unit.branch) for sentence, advantage in zip(unit.sentences, unit.advantages())]


def _row_advantages(advantage: float | Segmented, join: int, length: int, scale: float) -> np.ndarray:
    """An item's advantage times ``scale`` on each of ``length`` steps (float32), its own rows from step ``join`` on: a
    group's number on every step, or a `Segmented` sentence's row by row (0 before ``join``)."""
    if isinstance(advantage, Segmented):
        out = np.zeros(length, dtype=np.float32)
        out[join:] = advantage.advantages(length - join) * scale
        return out
    return np.full(length, advantage * scale, dtype=np.float32)


def _window_samples(items: Sequence[tuple[Sentence, float | Segmented, int]], device: torch.device,
                    scales: Sequence[float]) -> Samples:
    """`samples` of sentences with their windows (module docstring): each item's sentence and the other sentences of its
    window, each from its join tick, its window's rows one window of the window input, its rows of sentences the keys;
    only each item's own rows counted, from its first counted row up to its event (``Sentence.until``), each in its
    own rows moved to the window's ticks by its join tick."""
    placed: list[Placed] = []
    windows: list[list[int]] = []
    owners: list[int] = []
    for sentence, _, _ in items:
        here = [Placed(sentence.rows, sentence.permitted, sentence.tokens, sentence.join), *sentence.window]
        owners.append(len(placed))
        windows.append(list(range(len(placed), len(placed) + len(here))))
        placed += here
    rows = collate([p.rows for p in placed], device, [p.join for p in placed])
    length = rows.asked.shape[1]
    empty = np.zeros((0, items[0][0].tokens[0].shape[1]), dtype=np.float32)
    tokens = [[empty] * p.join + p.tokens + [empty] * (length - p.join - len(p.tokens)) for p in placed]
    begin, until = np.full(len(placed), length), np.full(len(placed), length)
    advantage = np.zeros((len(placed), length), dtype=np.float32)
    for (sentence, a, branch), b, scale in zip(items, owners, scales):
        j = sentence.join
        begin[b] = j + branch
        until[b] = length if sentence.until is None else j + sentence.until
        advantage[b] = _row_advantages(a, j, length, scale)
    steps = torch.arange(length, device=device)[None, :]
    counted = (rows.asked & (steps >= torch.as_tensor(begin, device=device)[:, None])
               & (steps < torch.as_tensor(until, device=device)[:, None]))
    return Samples(rows, Permitted.join([p.permitted for p in placed]),
                   traffic_of(tokens, device, windows, rows.present),
                   torch.as_tensor(advantage, device=device) * counted, counted)
