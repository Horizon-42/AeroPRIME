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
standard GRPO may hold its reversals, the heading words that turn back. A group whose rewards are all the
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

**The time to a loss** (``Sentence.lost_s``): the time from its aircraft's first predicted step to its loss of separation
in its draw, s (None where it did not end so); the shortfall term reads it to tell a group lost in every sequence. Its
own term, the later loss of a failed group (D280, λ_late), was replaced by the margin shortfall (λ_late 0 from D303 on)
and deleted (the user, 2026-11-24).

**The margin shortfall of a tied group** (``Sentence.shortfall``, `Group.shortfall_advantages`). A sequence of standard
GRPO may hold its aircraft's margin shortfall in its draw (`campaign.window_loop`'s module docstring: how far and how
long the aircraft was inside the band above the separation minimum against the aircraft it must give way to, and the
whole band from its loss on; None where not counted, and where the aircraft ended otherwise than by a landing or a
loss of separation). In a group whose rewards are all the same and whose shortfalls differ, where the aircraft landed
in every sequence or lost separation in every sequence — with the conflict credit a reward does not tell which, and a
draw that avoids the loss by another failure, or by its partner's failure, is not paid — with a weight λ_m above 0
(`samples`' ``shortfall_weight``) each sequence gets −λ_m times its shortfall less the group's mean, added to the other
terms; it never reorders a group's outcomes. In a group lost in every sequence it counts the time of the loss.

**The margin shortfall row by row** (``Sentence.shortfall_rows``, `row_shortfall`; `samples`' ``shortfall_rows``; D325,
the user 2026-11-26). In place of the tied term above, every group (its rewards differing or not, every end) gives
each sequence an advantage of its shortfall on each row: on its row r, −λ_m (G_r − Ḡ_r), with G_r its shortfall charged
from row r on (the shortfall of a step is charged to the row whose words were flown into it, `campaign.window_loop`)
and Ḡ_r the mean of G_r over the group's sequences that still have row r. It is added to the outcome's advantage of
the row. So that it never reorders a group's outcomes, on each row a sequence's G_r is cut to at most the least G_r of
the group's sequences with a lower reward on that row plus their difference of reward over λ_m (rewards in increasing
order, each cut against the cut ones below it): there a higher reward's row keeps an advantage at least the lower
one's. The cuts are counted (`row_shortfall`'s record). Only with the group weight `EQUAL` (the campaign refuses
`SPREAD`), and not with the points' values.

**The rows of the success term** (`samples`' ``distil_share``; `post.loss`, "The success term"; the user 2026-12-17):
a group that landed in some of its runs but in no more than that share of them (a sentence landed where its reward is
above 0: a landing, after go-arounds too) marks the counted rows of each of its landed sentences (`Samples.distil`).
Its added runs count among its runs (`campaign.grpo_round`, D290). None: no row marked, the samples without marks.

**The easy windows** (`EasyWindows`, `samples_apart`' ``easy``; `post.loss`, "The pull of the easy windows"; the user
2026-12-30): a group that landed in at least ``landed`` of its first ``draws`` runs marks the counted rows of all its
sentences (`Samples.easy`). Such a group without any advantage gives its sentences too, at advantage 0: they are pulled
alone. None: no row marked, and a group without an advantage gives no sample.

**The record of the tied terms** (`tied_record`): of each term named (`TERM_VALUES`: a sentence's reversals, waste,
shortfall), by the kind of group (`group_kind`: rewards that differ, tied above 0, lost in every sequence, other tied),
the groups and sentences that hold the term, its sum (the term's level) and its deviation (the sum of each sentence's
value less its group's mean, as a weight's measure reads it, `Group.*_advantages`). Flat keys, so that a round sums its
batches' records key by key.

Design: post_training.md §2, §9 (D94, D221); multi_control.md §2, §4 (D142, D144, D149, D153, D195, D212, D221, D236,
D260, D277, D301); vocabulary.md (D97).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

from ts_transformer.post.loss import Samples
from ts_transformer.post.traffic_attention import traffic_of
from ts_transformer.prior.batch import collate
from ts_transformer.prior.speaker import Permitted
from ts_transformer.prior.train import DRAWN_TERMS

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
#: The unit of a sentence's margin shortfall in its group (`scaled_shortfall`; stage C's `Settings.shortfall_scale`,
#: stage D's `MultiSettings.shortfall_scale`): `SHORTFALL_SECONDS`, shares of the minimum times s, as the window loop
#: counts it, so that a long window's loss charge (the whole band to the end of its record) is many times a short one's;
#: `SHORTFALL_PER_RECORD`, that divided by the aircraft's record time in its window (`WindowResult.record_s`, the same
#: in every run of the group): a mean shortfall over the record, a share of the minimum, about 1 + k at most.
SHORTFALL_SECONDS = "seconds"
SHORTFALL_PER_RECORD = "per_record"
SHORTFALL_SCALES = (SHORTFALL_SECONDS, SHORTFALL_PER_RECORD)


class EasyWindows(NamedTuple):
    """Which groups are of an easy window (module docstring, "The easy windows"): landed (reward above 0) in at least
    ``landed`` of the runs before run ``draws`` (`Settings.continuations`: the added runs do not count)."""

    draws: int
    landed: int

    def holds(self, group: Group) -> bool:
        """Whether ``group`` is of an easy window."""
        return sum(s.run < self.draws and s.reward > 0.0 for s in group.sentences) >= self.landed


def scaled_shortfall(value: Any, record_s: float | None, scale: str) -> Any:
    """A sentence's margin shortfall ``value`` (its sum or its rows; None: not counted) in the unit ``scale``
    (`SHORTFALL_SCALES`): as counted, or divided by its aircraft's record time ``record_s``."""
    if scale not in SHORTFALL_SCALES:
        raise ValueError(f"shortfall scale {scale!r} is none of {SHORTFALL_SCALES}")
    if value is None or scale == SHORTFALL_SECONDS:
        return value
    return value / record_s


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
    #: empty: the only commanded aircraft of its window; None: not recorded (a loop without whole windows: a sample
    #: alone)
    window: tuple[Placed, ...] | None = None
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
    #: its aircraft's margin shortfall charged to each of its own rows from row 0 (module docstring, D325; summed, its
    #: ``shortfall`` where that is counted); None: not counted (no band)
    shortfall_rows: np.ndarray | None = None
    #: its run in its window (the draw of standard GRPO, `campaign.grpo_round.sampled_round`): the sentences of one
    #: window and run share it, which one sample of the window reads (`samples`' ``merge_windows``); None: not recorded
    run: int | None = None
    #: ``[M, 4]`` float32: the probability of each word drawn, from its first predicted step on, in the distribution it
    #: was drawn from (`campaign.window_result.WindowResult.word_probability`; NaN in a given row); read by `samples`'
    #: ``recorded_start`` only; None: not recorded
    drawn_probability: np.ndarray | None = None
    #: ``[M, 6]`` float32: the log-probabilities drawn of each position column's "said", then of each one's position,
    #: row by row as ``drawn_probability``
    #: (`campaign.window_result.WindowResult.position_log_p`); read by `samples`' ``recorded_start`` only; None: not
    #: recorded
    drawn_position_log_p: np.ndarray | None = None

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

    def tied_advantages(self, reversal_weight: float, waste_weight: float,
                        shortfall_weight: float = 0.0) -> np.ndarray | None:
        """A tied group's advantage (module docstring): its reversal term with ``reversal_weight`` above 0 plus its waste
        term with ``waste_weight`` above 0 and its shortfall term with ``shortfall_weight`` above 0, each where it applies
        (the first two only in a group above 0, the third where every sentence landed or every sentence lost
        separation); None where none applies."""
        terms = [t for t in (self.reversal_advantages(reversal_weight) if reversal_weight > 0.0 else None,
                             self.waste_advantages(waste_weight) if waste_weight > 0.0 else None,
                             self.shortfall_advantages(shortfall_weight) if shortfall_weight > 0.0 else None)
                 if t is not None]
        return np.sum(terms, axis=0) if terms else None

    @property
    def spread(self) -> float:
        """The standard deviation of its rewards (`SPREAD`: the population's, over its sentences; 0 for a group
        whose rewards are all the same). Thesis: σ_a (design symbols.md)."""
        return float(np.std([s.reward for s in self.sentences]))

#: The tied terms a record counts (`tied_record`): each name and a sentence's value of it (None: it has none).
TERM_VALUES = {"reversals": lambda s: s.reversals, "waste": lambda s: s.waste_s, "shortfall": lambda s: s.shortfall}
#: The kinds of group a record counts the terms in (`group_kind`).
GROUP_KINDS = ("differ", "tied_above_0", "lost_every_run", "tied_other")


def group_kind(group: Group) -> str:
    """The kind of ``group`` a record counts its terms in (`GROUP_KINDS`): its rewards differ; tied above 0; tied, lost
    separation in every sentence; tied otherwise (a reward of 0 with another end in some sentence)."""
    if group.informative:
        return "differ"
    if group.first.reward > 0.0:
        return "tied_above_0"
    return "lost_every_run" if all(s.lost_s is not None for s in group.sentences) else "tied_other"


def tied_record(groups: Sequence[Group], terms: Sequence[str]) -> dict[str, float]:
    """The record of the tied terms ``terms`` (names of `TERM_VALUES`) over ``groups`` (module docstring): for each term
    and kind of group, ``<term>/<kind>/groups`` and ``/sentences`` (a group counted where every sentence holds the
    term), ``/sum`` (the values' sum) and ``/deviation`` (each value less its group's mean, the absolute values
    summed); flat keys, every one present."""
    out = {f"{term}/{kind}/{field}": 0.0 for term in terms for kind in GROUP_KINDS
           for field in ("groups", "sentences", "sum", "deviation")}
    for group in groups:
        kind = group_kind(group)
        for term in terms:
            values = [TERM_VALUES[term](s) for s in group.sentences]
            if None in values:
                continue
            values = np.array(values, dtype=np.float64)
            out[f"{term}/{kind}/groups"] += 1
            out[f"{term}/{kind}/sentences"] += len(values)
            out[f"{term}/{kind}/sum"] += float(values.sum())
            out[f"{term}/{kind}/deviation"] += float(np.abs(values - values.mean()).sum())
    return out


@dataclass(frozen=True)
class RowShortfall:
    """A group's margin shortfall row by row (module docstring, D325; `row_shortfall`): each sentence's advantage of it
    on its own rows (from row 0; 0 before the group's first predicted step), and the record of the group: each
    sentence's rows counted (its rows from the first predicted step where another sentence still has the row), the
    deviation Σ|G_r − Ḡ_r| over them before any cut (what the weight's measure reads), and the rows cut and the sum cut
    off G (0 at weight 0)."""

    advantages: tuple[np.ndarray, ...]
    counted: tuple[int, ...]
    deviation: float
    cut_rows: int
    cut_sum: float

    @property
    def rows(self) -> int:
        """The group's rows counted."""
        return sum(self.counted)


def row_shortfall(group: Group, weight: float) -> RowShortfall:
    """``group``'s margin shortfall row by row at the weight λ_m ``weight`` (module docstring, D325). A sentence without
    its ``shortfall_rows`` is refused by name."""
    held = [s.shortfall_rows for s in group.sentences]
    if any(r is None for r in held):
        raise ValueError("a sentence without its shortfall_rows (D325): the loop counts them with a band only")
    n = max(len(r) for r in held)
    to_go = np.full((len(held), n), np.nan)                  # G_r of each sentence, NaN past its own rows
    for d, r in enumerate(held):
        to_go[d, :len(r)] = np.cumsum(r[::-1])[::-1]
    to_go[:, :group.branch] = np.nan                         # before the first predicted step: no row counted
    alive = ~np.isnan(to_go)
    counted = alive & (alive.sum(axis=0) >= 2)[None, :]      # a row alone in its group has no advantage
    per_row = np.maximum(counted.sum(axis=0), 1)

    def mean(values: np.ndarray) -> np.ndarray:
        """Each row's mean over the sentences counted there."""
        return np.where(counted, values, 0.0).sum(axis=0) / per_row

    deviation = float(np.abs(to_go - mean(to_go))[counted].sum())
    cut = to_go.copy()
    cut_rows, cut_sum = 0, 0.0
    rewards = np.array([s.reward for s in group.sentences], dtype=np.float64)
    if weight > 0.0:
        for d in np.argsort(rewards, kind="stable"):         # each cut against the cut ones of lower reward
            lower = np.flatnonzero(rewards < rewards[d])
            if not len(lower):
                continue
            bounds = cut[lower] + ((rewards[d] - rewards[lower]) / weight)[:, None]
            bound = np.min(np.where(np.isnan(bounds), np.inf, bounds), axis=0)
            over = counted[d] & (cut[d] > bound)
            cut_rows += int(over.sum())
            cut_sum += float((cut[d] - bound)[over].sum())
            cut[d] = np.where(over, bound, cut[d])
    advantage = np.where(counted, -weight * (cut - mean(cut)), 0.0)
    return RowShortfall(tuple(advantage[d, :len(r)] for d, r in enumerate(held)),
                        tuple(int(c) for c in counted.sum(axis=1)), deviation, cut_rows, cut_sum)


@dataclass(frozen=True)
class Rows:
    """A sentence's advantage row by row by its margin shortfall (module docstring, D325): its outcome's advantage on
    every row plus its shortfall's on each of its own rows from row 0."""

    outcome: float
    shortfall: np.ndarray

    def advantages(self, length: int) -> np.ndarray:
        """The advantage on each of its first ``length`` rows."""
        out = np.full(length, self.outcome, dtype=np.float64)
        k = min(length, len(self.shortfall))
        out[:k] += self.shortfall[:k]
        return out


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
            reversal_weight: float = 0.0, waste_weight: float = 0.0, shortfall_weight: float = 0.0,
            shortfall_rows: bool = False, merge_windows: bool = False, recorded_start: bool = False,
            distil_share: float | None = None) -> Samples:
    """The loss's batch of the samples of ``groups`` (`post.loss.Samples`): every sentence of every informative group,
    its advantage on the rows from its group's first predicted step on up to its event (``Sentence.until``; and only
    there), the speaker's records joined and the tokens padded to the longest sentence (`traffic_attention.traffic_of`).
    A sentence with points has its advantage row by row (`Segmented`). Each advantage times ``scale`` (a group's
    weight: one for every group, or one for each group of ``groups``). With ``reversal_weight``, ``waste_weight`` or
    ``shortfall_weight`` above 0, a group whose
    rewards are all the same gives its sentences their `Group.tied_advantages`. With ``shortfall_rows`` (D325) the
    margin shortfall is given row by row in every group (`row_shortfall`), not as a tied term. With ``merge_windows``
    (window samples only), the sentences of one window and run (`Group.window`, `Sentence.run`) make ONE window sample,
    each counting its own rows with its own advantage and weight, in place of one window sample a sentence: the model
    reads a window once for all of its aircraft, and the loss and the gradient are the same, to float rounding (each
    aircraft's rows are read as in its own window sample, and the others are counted in none of theirs). With
    ``recorded_start`` the samples carry the log-probability each counted word was drawn with
    (`Sentence.drawn_probability`; `Samples.drawn_log_p`), which the pass start reads in place of its own
    (`post.loss.PassStart.scores`). The sentences are drawn at one temperature (`Permitted.join`; groups with runs
    added at another, `samples_apart`). With ``distil_share`` the rows of the success term are marked (module docstring,
    "The rows of the success term")."""
    items, weights, places, marks, _ = _group_items(groups, scale, reversal_weight, waste_weight, shortfall_weight,
                                                    shortfall_rows, distil_share)
    if merge_windows:
        if any(s.window is None for s, _, _ in items):
            raise ValueError("merge_windows: window samples only (each sentence with its window)")
        return _window_samples(items, device, weights, places, recorded_start, marks)
    return _samples_of(items, device, weights, recorded_start, marks)


def samples_apart(groups: Sequence[Group], device: torch.device, scale: float | Sequence[float] = 1.0,
                  reversal_weight: float = 0.0, waste_weight: float = 0.0, shortfall_weight: float = 0.0,
                  shortfall_rows: bool = False, recorded_start: bool = False,
                  distil_share: float | None = None, easy: EasyWindows | None = None) -> list[Samples]:
    """`samples` of ``groups`` whose sentences were drawn at several temperatures (a failed window's added runs drawn
    at their own, `campaign.grpo_round`'s ``failed_extra_temperature``, on its heated columns): one batch for each
    temperature and heated columns (`speaker.Permitted.heated`), the lowest temperature first, each with its sentences in `samples`' order. Each advantage is its group's over all its sentences, so the
    loss of the batches, summed over their counted words and divided by the counted rows of all of them
    (`post.loss.update_step`), and its gradient are those of one batch of every sentence (to float rounding).
    ``distil_share``: as `samples`'. ``easy``: the rows of the easy windows are marked, and an easy window's group
    without an advantage gives its sentences at advantage 0 (module docstring, "The easy windows")."""
    items, weights, _, marks, held = _group_items(groups, scale, reversal_weight, waste_weight, shortfall_weight,
                                                  shortfall_rows, distil_share, easy)
    out = []
    for drawn in sorted({(s.permitted.temperature, s.permitted.heated) for s, _, _ in items}):
        mine = [k for k, (s, _, _) in enumerate(items) if (s.permitted.temperature, s.permitted.heated) == drawn]
        out.append(_samples_of([items[k] for k in mine], device, [weights[k] for k in mine], recorded_start,
                               None if marks is None else [marks[k] for k in mine],
                               None if held is None else [held[k] for k in mine]))
    return out


def _group_items(groups: Sequence[Group], scale: float | Sequence[float], reversal_weight: float,
                 waste_weight: float, shortfall_weight: float, shortfall_rows: bool, distil_share: float | None = None,
                 easy: EasyWindows | None = None
                 ) -> tuple[list[tuple[Sentence, float | Segmented | Rows, int]], list[float], list[tuple[Any, int]],
                            list[bool] | None, list[bool] | None]:
    """The items of `samples` (each sentence of every informative group with its advantage and first counted row),
    each with its group's weight (``scale``) and its group's window and varied aircraft, and with ``distil_share``
    whether its rows are the success term's (`distil_marks`; None without it), and with ``easy`` whether its group is of
    an easy window (None without it; such a group without items gives its sentences at advantage 0); refused by name
    when no group gives a sample."""
    scales = [float(s) for s in scale] if isinstance(scale, Sequence) else [float(scale)] * len(groups)
    if len(scales) != len(groups):
        raise ValueError(f"{len(scales)} group weights for {len(groups)} groups")
    items, weights, places, marks, held = [], [], [], [], []
    for unit, weight in zip(groups, scales):
        own = _items(unit, reversal_weight, waste_weight, shortfall_weight, shortfall_rows)
        if easy is not None:
            holds = easy.holds(unit)
            if holds and not own:
                own = [(sentence, 0.0, unit.branch) for sentence in unit.sentences]
            held += [holds] * len(own)
        items += own
        weights += [weight] * len(own)
        places += [(unit.window, unit.varied)] * len(own)
        if distil_share is not None and own:        # a group's items: every sentence of it, in its order (`_items`)
            marks += distil_marks(unit, distil_share)
    if not items:
        raise ValueError("no informative group: no sample")
    return (items, weights, places, marks if distil_share is not None else None,
            held if easy is not None else None)


def distil_marks(group: Group, share: float) -> list[bool]:
    """Of each sentence of ``group`` (`Group.sentences`), whether its rows are the success term's (module docstring,
    "The rows of the success term"): it landed (reward above 0), and its group landed in some of its runs, not in all,
    and in no more than ``share`` of them."""
    if not 0.0 < share <= 1.0:
        raise ValueError(f"the success term's share {share:g}: above 0, at most 1")
    landed = [s.reward > 0.0 for s in group.sentences]
    hard = 0 < sum(landed) < len(landed) and sum(landed) <= share * len(landed)
    return [hard and one for one in landed]


def taught_sentences(group: Group, draws: int) -> list[Sentence]:
    """The landed sentences (reward above 0) of ``group`` where its window was given added runs, i.e. holds a run past
    its first ``draws`` (`Settings.continuations`); none of another group. They are what the taught pass reads
    (`campaign.taught_pass`)."""
    if all(s.run < draws for s in group.sentences):
        return []
    return [s for s in group.sentences if s.reward > 0.0]


def taught_samples(sentences: Sequence[Sentence], first_row: int, device: torch.device) -> Samples:
    """The samples of ``sentences`` (one window's, `taught_sentences`) counted from row ``first_row`` (their group's
    ``branch``), with no advantage: `post.loss.taught_step` reads their words alone."""
    return _samples_of([(s, 0.0, first_row) for s in sentences], device, [1.0] * len(sentences))


def _drawn_log_p(items: Sequence[tuple[Sentence, float | Segmented | Rows, int]], rows: Sequence[int],
                 shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    """``[B, R, len(DRAWN_TERMS)]`` (``shape`` B, R) the log-probability of each word drawn
    (`Sentence.drawn_probability`, `Sentence.drawn_position_log_p`) of each item at its row ``rows`` (its own row of a
    window sample, its rows moved by its join tick), NaN elsewhere; refused by name for a sentence without them or with
    a count of rows other than its rows from its first predicted step."""
    out = np.full((*shape, len(DRAWN_TERMS)), np.nan, dtype=np.float32)
    for (sentence, _, _), row in zip(items, rows):
        drawn, parts = sentence.drawn_probability, sentence.drawn_position_log_p
        first = sentence.rows.first_step
        if drawn is None or parts is None or not len(drawn) == len(parts) == len(sentence.rows.time_s) - first:
            raise ValueError("recorded_start: each sentence with the probabilities of its words and positions drawn, a "
                             "row each from its first predicted step (Sentence.drawn_probability, "
                             "Sentence.drawn_position_log_p)")
        at = sentence.join + first
        out[row, at:at + len(drawn)] = np.concatenate((np.log(drawn), parts), axis=1)
    return torch.as_tensor(out, device=device)


def gives_samples(group: Group, reversal_weight: float = 0.0, waste_weight: float = 0.0,
                  shortfall_weight: float = 0.0, shortfall_rows: bool = False, easy: EasyWindows | None = None
                  ) -> bool:
    """Whether ``group`` gives samples to `samples_apart` with these weights (`_items`) or, with ``easy``, as an easy
    window's: the one test of which groups a batch writes (`campaign.round_speak.speak_batch`)."""
    return (bool(_items(group, reversal_weight, waste_weight, shortfall_weight, shortfall_rows))
            or easy is not None and easy.holds(group))


def _samples_of(items: Sequence[tuple[Sentence, float | Segmented | Rows, int]], device: torch.device,
                scales: Sequence[float], recorded_start: bool = False, marks: Sequence[bool] | None = None,
                easy: Sequence[bool] | None = None) -> Samples:
    """`samples` of its items (each its sentence, its advantage and its first counted row), each advantage times its
    group's weight (``scales``, one an item); with ``recorded_start``, the words' drawn log-probabilities
    (`_drawn_log_p`); with ``marks`` (one an item), the success term's rows: the counted rows of each item marked; with
    ``easy`` (one an item), the easy windows' rows likewise (samples alone only)."""
    if any(s.window for s, _, _ in items):
        if easy is not None:
            raise ValueError("the easy windows' rows: samples alone only, not window samples")
        return _window_samples(items, device, scales, None, recorded_start, marks)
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
                   advantage, counted, drawn_log_p=_drawn_log_p(items, range(len(items)), counted.shape, device)
                   if recorded_start else None,
                   distil=None if marks is None else counted & torch.as_tensor(list(marks), device=device)[:, None],
                   easy=None if easy is None else counted & torch.as_tensor(list(easy), device=device)[:, None])


def _items(unit: Group, reversal_weight: float = 0.0, waste_weight: float = 0.0,
           shortfall_weight: float = 0.0, shortfall_rows: bool = False
           ) -> list[tuple[Sentence, float | Segmented | Rows, int]]:
    """The samples of one group (`samples`), each its sentence, its advantage (the group's number, or a sentence's
    `Segmented` advantage where it has points) and its first counted row; none of a group that is not informative,
    but its tied advantage with ``reversal_weight``, ``waste_weight`` or ``shortfall_weight`` above 0
    (`Group.tied_advantages`). With ``shortfall_rows`` and ``shortfall_weight`` above 0 (D325), each sentence's
    advantage is `Rows`: its outcome's (or tied) number plus its margin shortfall row by row (`row_shortfall`); none of a
    group where every row's is 0 and the number too."""
    if shortfall_rows and shortfall_weight > 0.0:
        if any(s.points for s in unit.sentences):
            raise ValueError("the margin shortfall row by row (D325) goes without the points' values")
        numbers = (unit.advantages() if unit.informative
                   else unit.tied_advantages(reversal_weight, waste_weight, 0.0))
        numbers = np.zeros(len(unit.sentences)) if numbers is None else numbers
        rows = row_shortfall(unit, shortfall_weight).advantages
        if not (np.any(numbers) or any(np.any(r) for r in rows)):
            return []
        return [(sentence, Rows(float(a), r), unit.branch) for sentence, a, r in zip(unit.sentences, numbers, rows)]
    if not unit.informative:
        tied = unit.tied_advantages(reversal_weight, waste_weight, shortfall_weight)
        if tied is None:
            return []
        if any(s.points for s in unit.sentences):
            raise ValueError("a tied group's advantage (D260, D277, D301) goes without the points' values")
        return [(sentence, float(a), unit.branch) for sentence, a in zip(unit.sentences, tied)]
    mean = float(np.mean([s.reward for s in unit.sentences]))
    return [(sentence, Segmented(mean, sentence.points, sentence.values, sentence.reward) if sentence.points
             else advantage, unit.branch) for sentence, advantage in zip(unit.sentences, unit.advantages())]


def _row_advantages(advantage: float | Segmented | Rows, join: int, length: int, scale: float) -> np.ndarray:
    """An item's advantage times ``scale`` on each of ``length`` steps (float32), its own rows from step ``join`` on: a
    group's number on every step, or a `Segmented` or `Rows` sentence's row by row (0 before ``join``)."""
    if isinstance(advantage, (Segmented, Rows)):
        out = np.zeros(length, dtype=np.float32)
        out[join:] = advantage.advantages(length - join) * scale
        return out
    return np.full(length, advantage * scale, dtype=np.float32)


def _window_samples(items: Sequence[tuple[Sentence, float | Segmented | Rows, int]], device: torch.device,
                    scales: Sequence[float], places: Sequence[tuple[int, int]] | None = None,
                    recorded_start: bool = False, marks: Sequence[bool] | None = None) -> Samples:
    """`samples` of sentences with their windows (module docstring): each item's sentence and the other sentences of its
    window, each from its join tick, its window's rows one window of the window input, its rows of sentences the keys;
    only each item's own rows counted, from its first counted row up to its event (``Sentence.until``), each in its
    own rows moved to the window's ticks by its join tick. With ``places`` (each item's window and aircraft,
    `Group.window` and `Group.varied`; `samples`' ``merge_windows``) the items of one window and run share one window
    sample, its sentences in the order of the window's commanded aircraft, each item's own rows counted there; refused
    by name where a sentence holds no run, two items are one aircraft's, or an item's own sentence is not where its
    window places it. ``marks`` (one an item): the success term's rows, each marked item's counted rows."""
    placed: list[Placed] = []
    windows: list[list[int]] = []
    owners: list[int] = []
    if places is None:
        for sentence, _, _ in items:
            here = [Placed(sentence.rows, sentence.permitted, sentence.tokens, sentence.join), *sentence.window]
            owners.append(len(placed))
            windows.append(list(range(len(placed), len(placed) + len(here))))
            placed += here
    else:
        if any(s.run is None for s, _, _ in items):
            raise ValueError("merge_windows: a sentence without its run (Sentence.run)")
        at: dict[tuple[int, int], tuple[int, int]] = {}         # (window, run): its first row and its sentences
        taken: set[int] = set()
        owners = []
        for (sentence, _, _), (window, varied) in zip(items, places):
            key = (window, sentence.run)
            if key not in at:
                here = [*sentence.window[:varied], Placed(sentence.rows, sentence.permitted, sentence.tokens,
                                                          sentence.join), *sentence.window[varied:]]
                at[key] = (len(placed), len(here))
                windows.append(list(range(len(placed), len(placed) + len(here))))
                placed += here
            first, size = at[key]
            row = first + varied
            if row in taken:
                raise ValueError(f"merge_windows: two items of aircraft {varied} in window {window}, run {sentence.run}")
            if not (varied < size and placed[row].join == sentence.join
                    and len(placed[row].tokens) == len(sentence.tokens)):
                raise ValueError(f"merge_windows: aircraft {varied}'s sentence of window {window}, run {sentence.run} "
                                 f"is not where its window places it")
            placed[row] = Placed(sentence.rows, sentence.permitted, sentence.tokens, sentence.join)
            taken.add(row)
            owners.append(row)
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
    distil = None
    if marks is not None:
        marked = torch.zeros(len(placed), dtype=torch.bool, device=device)
        marked[torch.as_tensor(owners, dtype=torch.long, device=device)] = torch.as_tensor(list(marks), device=device)
        distil = counted & marked[:, None]
    return Samples(rows, Permitted.join([p.permitted for p in placed]),
                   traffic_of(tokens, device, windows, rows.present),
                   torch.as_tensor(advantage, device=device) * counted, counted,
                   drawn_log_p=_drawn_log_p(items, owners, counted.shape, device) if recorded_start else None,
                   distil=distil)
