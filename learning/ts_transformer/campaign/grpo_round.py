"""One round's training samples by standard GRPO: each traffic window drawn M times from its start (M runs, ``draws``),
and for each commanded aircraft one group of its runs with their rewards. A module shared by the runners of stages C
and D, not a runner. Branch training, the backward search, its points' values and the screen draws are archived.

The windows of one batch command different flights (a loop holds each flight once): the caller splits a round's windows
into such batches. The caller gives the rules (`Rules`): the window's reward and the random numbers of each commanded
aircraft in a run. `stage_c_rules` are stage C's: its one aircraft, its reward, and run 0 on the random numbers of the
window's first instruction sequence.

**Whole windows** (``whole_windows``, read by Joint Control Attention): each instruction sequence (sentence) of a group
holds the other commanded aircraft of its window, each one's sentence and join tick read from the same loop
(`post.branches.Placed`, ``Sentence.window``), for the loss's window samples. Without it (the default) only the
sentences of the group's aircraft are read.

**Standard GRPO** (`sampled_round`): every window of the batch is drawn ``draws`` times from its start, each commanded
aircraft of each run on random numbers of its own (`Rules.draw`; run 0 on those of its first sentence). Each commanded
aircraft of a window gives one group: its sentences of the runs, each with its run's reward of the window
(`Rules.reward`), counted from its first predicted step up to its event (`post.branches.Sentence.until`); its advantage
is the reward less the group's mean. Each sentence holds the count of its heading and flight-path-angle words that turn
back (`post.branches.Sentence.reversals`, from its end's `Turns`) and its aircraft's spacing waste in the run
(`post.branches.Sentence.waste_s`, `multi.spacing.window_wastes`; None where it did not land) and the time from its
first predicted step to its loss of separation (`post.branches.Sentence.lost_s`; None where it did not end so), and
its aircraft's margin shortfall in the run where the loop counts it and the aircraft landed or lost separation
(`post.branches.Sentence.shortfall`, the loop option ``shortfall_margin``, D301; None otherwise). A run in which the
aircraft draws no instruction step (it ended at its first predicted step) gives it no sentence. With
``conflict_credit`` each sentence takes, in place of the window's reward, its aircraft's own reward plus its conflict
partners' rewards in that run (`multi.credit.conflict_rewards`).

**Draws added to a failed window** (``failed_extra_draws``, D290): after the ``draws`` runs, every window with a
commanded aircraft whose own reward is 0 in every run (it failed in each) is drawn that many times more, runs
``draws`` … ``draws + failed_extra_draws − 1`` on their own random numbers (`Rules.draw`), every commanded aircraft of the
window again; each of its groups then holds all its runs, its advantage against their mean. Once only: a group still
failed after them is left as it is. With ``failed_extra_landed`` k above 0 (the user 2026-12-18, "只对难窗口多加跑"), a
window is given them when a commanded aircraft landed (own reward above 0) in at most k of the ``draws`` runs. The
outcomes of the added runs are counted apart from those of the ``draws`` runs.
The added runs are drawn at their own temperature (``failed_extra_temperature``; 1, the default: the model's own
distribution; the user 2026-12-12: a window failed in every run at 1 is rarely landed by more runs at 1, but is by runs
at 2): their records hold it, and the loss weighs their words by it (`post.loss`, "Words drawn at a temperature"), each
temperature's sentences a batch of their own (`post.branches.samples_apart`). They heat the columns
``failed_extra_heated`` only (`HEATED`; every column, the default; the user 2026-12-13: the heading and speed words
alone, the others drawn at 1, `prior.speaker.Speaker.heated`).

**The points' values** (``values``, `point_values.Values`): after each run, the values of the reward at points before
each loss of separation, from copies of the window flown on from there (`campaign.point_values`).

Design: multi_control.md §2.3 (D153, D181, D182, D188, D192, D212, D217, D220, D221, D234, D236, D250, D260, D277, D280,
D288, D290, D301, D302); post_training.md §2 (D37, D94).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Collection, Mapping, NamedTuple, Sequence

import numpy as np

from ts_transformer.autopilot.start import Loop
from ts_transformer.campaign import point_values
from ts_transformer.campaign.point_values import Values
from ts_transformer.campaign.window_loop import LANDED, LOST_SEPARATION, LoopInputs, WindowLoop
from ts_transformer.campaign.window_result import WindowResult
from ts_transformer.multi import credit
from ts_transformer.multi.spacing import RECORD, window_wastes
from ts_transformer.post.branches import SHORTFALL_SECONDS, Group, Placed, Sentence, landed_numbers, scaled_shortfall
from traffic_windows.scene import Window
from ts_transformer.prior.model import Prior
from vocabulary.words import EVERY_COLUMN, HEADING, SPEED, require_heated


@dataclass(frozen=True)
class Run:
    """One commanded aircraft's end in one run of a batch: its window's place in the round, the run, its place among the
    window's commanded aircraft, its key, its end (`WindowResult`) and its spacing waste in the run (s,
    `multi.spacing`; None where it did not land): what a round's rollouts file holds (`round_speak.save_rollouts`)."""

    place: int
    run: int
    member: int
    key: str
    result: WindowResult
    waste_s: float | None = None


@dataclass(frozen=True)
class BranchRound:
    """One batch of a round: run 0's ends (in the batch's order of rows), the groups (`Group.window`: the window's
    place in the round), the windows drawn again and those that differed. Under standard GRPO the last two say nothing
    (every window of the batch, and none): they are the record of branch training, kept in a round's records, so a
    round's ``spoken_again`` is its window count, not a measure."""

    first: list[WindowResult]
    groups: list[Group]
    spoken_again: list[int]
    differed: list[int]


@dataclass(frozen=True)
class SampledRound(BranchRound):
    """One batch of a round by standard GRPO (`sampled_round`): `BranchRound`'s parts and the outcomes of every
    commanded aircraft over all runs; with the conflict credit, the groups whose aircraft has a conflict partner."""

    draw_outcomes: dict[str, int] = field(default_factory=dict)
    partnered_groups: int = 0
    #: the points' values: the windows' runs whose points are kept, those points and their copies, the windows' runs
    #: whose second drawing differed (their points and copies left out of these counts) and the groups' sentences with
    #: points
    value_windows: int = 0
    value_points: int = 0
    value_copies: int = 0
    value_differed: int = 0
    valued_sentences: int = 0
    #: the draws added to failed or hard windows (D290, ``failed_extra_landed``): the windows drawn again and the commanded aircraft failed in every run
    #: before them, of which some landed in an added run, and the outcomes of every commanded aircraft over the added
    #: runs (not in ``draw_outcomes``, which counts the ``draws`` runs only)
    extra_windows: int = 0
    failed_aircraft: int = 0
    rescued_aircraft: int = 0
    extra_outcomes: dict[str, int] = field(default_factory=dict)
    #: the places in the round of the batch's windows with a commanded aircraft failed (own reward 0) in one or more of
    #: the ``draws`` runs: the windows a later round may fly again (D302)
    unlanded: list[int] = field(default_factory=list)
    #: every commanded aircraft's end in every run flown, the added runs too (the round's rollouts)
    runs: list[Run] = field(default_factory=list)

    def extra_record(self) -> dict[str, Any]:
        """The record of the draws added to failed windows (D290), as a batch's record holds it (stages C and D)."""
        return {"extra_windows": self.extra_windows, "failed_aircraft": self.failed_aircraft,
                "rescued_aircraft": self.rescued_aircraft, "extra_outcomes": self.extra_outcomes}


@dataclass(frozen=True)
class Rules:
    """A caller's rules of standard GRPO (module docstring), for a window at its place in the round:

    - ``reward(results)``: the window's reward from its aircraft's ends;
    - ``draw(place, member, d)``: the random numbers of a commanded aircraft's sentence in run ``d`` of its window;
      run 0's are those of its first sentence."""

    reward: Callable[[Sequence[WindowResult]], float]
    draw: Callable[[int, int, int], np.random.Generator]


def stage_c_rules(seed: int, round_: int) -> Rules:
    """Stage C's rules (module docstring): one aircraft, its reward; a run's random numbers from `landed_numbers` (run 0
    on those of the window's first sentence)."""
    return Rules(reward=lambda results: results[0].reward,
                 draw=lambda place, member, d: landed_numbers(seed, round_, place, d))


def sampled_round(model: Prior, start_loop: Callable[[Sequence[int]], tuple[Loop, list[int], dict[int, np.ndarray]]],
                  windows: Sequence[Window], places: Sequence[int], inputs: LoopInputs, *, split: str, draws: int,
                  rules: Rules, loop_options: Mapping[str, Any] | None = None, whole_windows: bool = False,
                  conflict_credit: bool = False, values: Values | None = None, draws_together: int = 1,
                  copy_rows: int | None = None, waste_margin: float = 0.0, waste_reference: str = RECORD,
                  waste_cap: float | None = None, temperature: float = 1.0,
                  failed_extra_draws: int = 0, failed_extra_temperature: float = 1.0,
                  failed_extra_heated: tuple[int, ...] = EVERY_COLUMN, failed_extra_landed: int = 0,
                  forced_runs: Collection[int] | None = None,
                  shortfall_scale: str = SHORTFALL_SECONDS) -> SampledRound:
    """One batch ``windows`` of the split ``split`` of a round by standard GRPO (module docstring), ``places`` their
    places in the round (the key of their random numbers), ``inputs`` what flying the
    split's windows reads (`window_loop.LoopInputs`); ``start_loop`` starts the closed loop of given flights
    (their places in the split's signals) with their windows' moves and join steps (`autopilot.start.Start.moved`,
    `traffic_windows.motion.Move.of`) and returns it with its order and the observed rows it gave back;
    ``loop_options`` the window loop's options (its rule of who is responsible, its token part); ``whole_windows``:
    each sentence with its window (module docstring). The batch is drawn ``draws`` times, each row on its random
    numbers of the run (`Rules.draw`).
    ``draws_together`` runs are flown in one loop (the default, one: the memory of one run, beside the started loop):
    the batch's loop is started and observed once (once more for the runs its forced go-around applies to, and for the
    windows given added runs), and each loop of runs is a copy of it, one copy of its windows for each run (a copy flown
    on with the same numbers draws what a loop of its own draws); one started loop is held at a time. After each loop
    the sentences of its runs are read (`WindowLoop.samples`; with ``whole_windows``, each with its window) and the loop
    is freed. ``copy_rows``: the copies of the points' values flown at most that
    many rows in one loop (None: all of a run's copies in one loop). The groups are in the order of the windows, then
    of their commanded aircraft (`Group.varied`; `Group.branch` the first predicted step, `Group.first`
    the earliest run with a sentence); an aircraft with fewer than two sentences gives no group. With
    ``conflict_credit`` each sentence's reward is its aircraft's own plus its conflict partners' in its run
    (`credit.conflict_partners`, read over all runs, and `credit.conflict_rewards`), in place of `Rules.reward`'s. With
    ``values`` the sentences hold the points' values (`campaign.point_values`). ``waste_margin``: the margin k of each
    sentence's spacing waste (`multi.spacing`, D282; 0: none), ``waste_reference`` what it is measured against
    (D298; `RECORD`: D277's), ``waste_cap`` the cap c of its gap's part (D298; None: none). ``temperature``: the
    speakers' temperature of every run (D288; 1: the model's own distribution); the records hold it, and the loss
    weighs the words by it
    (`post.loss`, "Words drawn at a temperature"). ``failed_extra_draws``: the runs added to each window with a
    commanded aircraft failed in every run (module docstring, D290; 0: none); not with ``values``.
    ``failed_extra_temperature``: the speakers' temperature of those runs (module docstring; 1: the model's own
    distribution); not with a ``temperature`` other than 1. ``failed_extra_heated``: the columns those runs draw at it
    (`prior.speaker.Speaker.heated`; every column, the default); some only at a temperature other than 1.
    ``failed_extra_landed``: a window is given the added runs when a commanded aircraft landed in at most that many of
    the ``draws`` runs (module docstring; 0, the default: failed in every run); below ``draws``, above 0 only with
    added runs.
    ``forced_runs``: the
    runs in which ``loop_options``' forced go-around applies (the mixed forced go-around, mask rule 105,
    `ForcedGoAround.forced_runs`: in the other runs no flight is forced and no weight given; one run a loop); None (the
    default): every run's loop has ``loop_options`` as given. ``shortfall_scale``: the unit of each sentence's margin
    shortfall, its sum and its rows (`post.branches.scaled_shortfall`; the runs' records keep it as the loop counts
    it)."""
    if draws < 2:
        raise ValueError(f"{draws} draws: a group of at least two")
    if failed_extra_draws < 0 or failed_extra_draws and values is not None:
        raise ValueError(f"{failed_extra_draws} draws added to a failed window: not negative, and none with values")
    if not failed_extra_temperature > 0.0 or failed_extra_temperature != 1.0 and (
            not failed_extra_draws or temperature != 1.0):
        raise ValueError(f"the added runs' temperature {failed_extra_temperature:g}: above 0, and other than 1 only "
                         f"with added runs and the other runs at 1")
    require_heated(failed_extra_heated)
    if not 0 <= failed_extra_landed < draws or failed_extra_landed and not failed_extra_draws:
        raise ValueError(f"the added runs for an aircraft landed in at most {failed_extra_landed} runs: 0 or more, "
                         f"below the {draws} draws, and above 0 only with added runs")
    if failed_extra_heated != EVERY_COLUMN and failed_extra_temperature == 1.0:
        raise ValueError(f"the added runs heat the columns {failed_extra_heated} at temperature 1: some columns only "
                         f"with a temperature other than 1")
    if draws_together < 1:
        raise ValueError(f"{draws_together} draws together: at least one")
    if copy_rows is not None and copy_rows < 1:
        raise ValueError(f"{copy_rows} copy rows: at least one, or None")
    if forced_runs is not None and (draws_together != 1 or values is not None):
        raise ValueError("forced runs of a group: one run a loop, and no points' values (their copies share a loop)")
    depths = [] if values is None else values.depth_ticks(inputs.interval_s)
    window_loop = _batch_loop(model, start_loop, windows, places, inputs, loop_options)
    everything = list(range(len(windows)))
    #: each window's commanded aircraft, each its sentences of the runs in which it drew a row, with their runs
    said: list[list[list[tuple[int, Sentence]]]] = [[[] for _ in w.signal_indices] for w in windows]
    #: every commanded aircraft's end in every run, in the order flown (`Run`)
    runs: list[Run] = []
    #: the conflict credit: each window's runs, each its commanded aircraft's own reward and the other aircraft of its
    #: loss
    own: list[list[list[float]]] = [[] for _ in windows]
    others: list[list[list[str | None]]] = [[] for _ in windows]
    keys: list[list[str]] = [[] for _ in windows]
    #: the points' values: each window's points of each run (tick: each copy's ends' rewards and the copy's reward of
    #: the window), and each window's commanded aircraft's join, first drawn row and event (own rows) in each run
    flown: list[dict[int, dict[int, list[tuple[list[float], float]]]]] = [{} for _ in windows]
    spans: list[dict[int, list[tuple[int, int, int]]]] = [{} for _ in windows]
    value_differed = 0
    first: list[WindowResult] = []
    outcomes: Counter = Counter()
    added: Counter = Counter()                  # the outcomes of the runs added to failed windows (D290), apart
    start = 0

    #: The batch's loop of the windows a run flies, started once, by (its windows, whether its forced go-around applies,
    #: its speakers' temperature and heated columns).
    #: Every run is flown on a copy of it (`WindowLoop.runs`): a copy flown on with the same numbers draws what a loop of
    #: its own draws (`WindowLoop.copy`), and the start and the observed rows, which read no random number, are not
    #: repeated. One such loop is held at a time (the runs of one key are flown one after another), beside the copy
    #: that flies.
    started: dict[tuple[tuple[int, ...], bool, Heat], WindowLoop] = {}

    def started_loop(chosen: Sequence[int], forced: bool, heat: Heat) -> WindowLoop:
        """The loop of the windows ``chosen`` (`started`), its speakers at ``heat``."""
        key = (tuple(chosen), forced, heat)
        if key not in started:
            started.clear()
            started[key] = window_loop(chosen, forced, heat)
        return started[key]

    def fly(chosen: Sequence[int], drawn: Sequence[int], heat: Heat) -> None:
        """The runs ``drawn`` of the windows ``chosen`` (their places in the batch), ``draws_together`` a loop, the
        speakers at ``heat``; each window's runs flown in increasing order (its runs so far are its first ones)."""
        nonlocal first, start, value_differed
        n = len(chosen)
        for group in [list(drawn)[i:i + draws_together] for i in range(0, len(drawn), draws_together)]:
            alone = started_loop(chosen, forced_runs is None or group[0] in forced_runs, heat)
            #: each row of the batch's own loop: its window and its place among the window's aircraft (run 0's ends
            #: are given in this order)
            row_of = list(zip(alone.window_of.tolist(), alone.member_of.tolist()))
            loop = alone.runs([j for _ in group for j in range(n)])            # the runs' windows, run after run
            ends = loop.run([rules.draw(places[chosen[int(loop.window_of[b]) % n]], int(loop.member_of[b]),
                                        group[int(loop.window_of[b]) // n]) for b in range(len(loop.order))])
            start = int(loop.speaking.start)
            cycle_s = loop.speaking.loop.params.cycle_s
            rows = {b for b in range(len(loop.order)) if loop.end_step(b) > start}    # a row drawn from its first step
            made = _read(loop, sorted(rows), split, whole_windows)
            for i, d in enumerate(group):
                mine = loop.members[i * n:(i + 1) * n]            # run d's windows' rows, in the order of ``chosen``
                for j, members in enumerate(mine):
                    w = chosen[j]
                    reward = rules.reward([ends[b] for b in members])
                    own[w].append([ends[b].reward for b in members])
                    others[w].append([ends[b].other for b in members])
                    keys[w] = [loop.records[b].key for b in members]
                    geometry = loop.geometries[members[0]]
                    wasted = window_wastes(windows[w], [ends[b].crossing if ends[b].outcome == LANDED else None
                                                        for b in members],
                                           loop.separations[geometry.code], geometry, cycle_s, margin=waste_margin,
                                           reference=waste_reference, cap=waste_cap)
                    runs.extend(Run(places[w], d, m, keys[w][m], ends[b], wasted[m]) for m, b in enumerate(members))
                    for m, b in enumerate(members):
                        if b in rows:
                            turns = ends[b].turns
                            said[w][m].append((d, Sentence(*made[b], reward, _until(loop, b, len(windows[w].joined)),
                                                           **_placed(loop, b, made, whole_windows),
                                                           reversals=turns.heading_reversals,
                                                           waste_s=wasted[m],
                                                           lost_s=(loop.end_step(b) - start) * inputs.interval_s
                                                           if ends[b].outcome == LOST_SEPARATION else None,
                                                           shortfall=scaled_shortfall(
                                                               ends[b].shortfall, ends[b].record_s, shortfall_scale)
                                                           if ends[b].outcome in (LANDED, LOST_SEPARATION) else None,
                                                           shortfall_rows=scaled_shortfall(
                                                               ends[b].shortfall_rows, ends[b].record_s,
                                                               shortfall_scale), run=d,
                                                           drawn_probability=ends[b].word_probability.astype(
                                                               np.float32),
                                                           drawn_position_log_p=ends[b].position_log_p.astype(
                                                               np.float32))))
                (outcomes if d < draws else added).update(ends[b].outcome for members in mine for b in members)
                if d == 0:
                    first = [ends[mine[j][m]] for j, m in row_of]
                if values is not None:                   # the points' values: ``chosen`` is the batch's windows
                    run_spans, found, differed = point_values.of_run(
                        lambda again: window_loop(again, True, heat), loop, i * n, mine, ends, places, d, rules,
                        values, depths, copy_rows)
                    for w, at in enumerate(run_spans):
                        spans[w][d] = at
                    value_differed += differed
                    for w, at in found.items():
                        flown[w][d] = at
            del loop, made                      # released before the next runs: one loop flown at a time

    def rewarded(w: int) -> tuple[list[list[tuple[int, Sentence]]], list[list[int]] | None]:
        """Window ``w``'s sentences of each commanded aircraft with their rewards of the campaign's credit over the
        window's runs flown, and the conflict partners read over those runs (None: the window's reward)."""
        partners = credit.conflict_partners(keys[w], others[w]) if conflict_credit else None
        if partners is None:
            return said[w], None
        rewards = credit.conflict_rewards(np.array(own[w], dtype=np.float64).T, partners)
        return [[(d, replace(s, reward=float(rewards[m, d]))) for d, s in spoken]
                for m, spoken in enumerate(said[w])], partners

    fly(everything, range(draws), Heat(temperature, EVERY_COLUMN))
    started.clear()                             # the batch's loop is not flown again
    #: each window's commanded aircraft failed in every run (own reward 0 in each)
    failed = {w: [m for m in range(len(keys[w])) if all(run[m] == 0.0 for run in own[w])] for w in everything}
    #: each window's commanded aircraft landed in at most ``failed_extra_landed`` runs (`failed` at 0)
    hard = {w: [m for m in range(len(keys[w])) if sum(run[m] > 0.0 for run in own[w]) <= failed_extra_landed]
            for w in everything}
    again = [w for w in everything if hard[w]] if failed_extra_draws else []
    if again:
        fly(again, range(draws, draws + failed_extra_draws), Heat(failed_extra_temperature, failed_extra_heated))
    rescued = sum(any(run[m] > 0.0 for run in own[w][draws:]) for w in again for m in failed[w])
    partnered = 0
    for w in everything:
        said[w], partners = rewarded(w)
        if partners is not None:
            partnered += sum(bool(partners[m]) for m, spoken in enumerate(said[w]) if len(spoken) >= 2)
        if flown[w]:
            said[w] = point_values.with_values(said[w], flown[w], spans[w], partners)
    # one advantage group per commanded aircraft of each window (`post.branches` module docstring); the thesis calls
    # the window's M runs one group and gives each aircraft its own advantage within it, which is the same advantage
    groups = [Group(places[w], start, spoken[0][1], tuple(s for _, s in spoken[1:]), varied=m)
              for w in everything for m, spoken in enumerate(said[w]) if len(spoken) >= 2]
    return SampledRound(first, groups, [places[w] for w in everything], [], dict(outcomes), partnered,
                        value_windows=sum(len(f) for f in flown),
                        value_points=sum(len(at) for f in flown for at in f.values()),
                        value_copies=sum(len(copies) for f in flown for at in f.values() for copies in at.values()),
                        value_differed=value_differed,
                        valued_sentences=sum(bool(s.points) for g in groups for s in g.sentences),
                        extra_windows=len(again), failed_aircraft=sum(len(failed[w]) for w in again),
                        rescued_aircraft=rescued, extra_outcomes=dict(added),
                        unlanded=[places[w] for w in everything
                                  if any(reward == 0.0 for run in own[w][:draws] for reward in run)],
                        runs=runs)


class Heat(NamedTuple):
    """The speakers' temperature of some runs and the columns it heats (`prior.speaker.Speaker.heated`)."""

    temperature: float
    columns: tuple[int, ...]


#: The columns the runs added to a failed window may heat, by the name a campaign's settings record
#: (``failed_extra_heated``): every column, or the heading and speed columns alone (the user 2026-12-13).
HEATED = {"all": EVERY_COLUMN, "heading-speed": (HEADING, SPEED)}


def _batch_loop(model: Prior, start_loop: Callable[[Sequence[int]], tuple[Loop, list[int], dict[int, np.ndarray]]],
                windows: Sequence[Window], places: Sequence[int], inputs: LoopInputs,
                loop_options: Mapping[str, Any] | None) -> Callable[[Sequence[int], bool, Heat], WindowLoop]:
    """A batch's loop (module docstring; refused unless its windows command different flights in the order of their
    signals and have each its own place): the window loop of some of its windows (their places in the batch), its
    speakers at ``heat`` (the loop's third argument); with ``forced`` False, without the options' forced
    go-around (`sampled_round`'s ``forced_runs``)."""
    options = dict(loop_options or {})
    unforced = {k: v for k, v in options.items() if k not in ("forced_go_around", "forced_weight")}
    commanded = [i for w in windows for i in w.signal_indices]
    if [w.signal_index for w in windows] != sorted({w.signal_index for w in windows}) or \
            len(set(commanded)) != len(commanded):
        raise ValueError("the windows of a batch command different flights, in the order of their places in the signals")
    if len(places) != len(windows) or len(set(places)) != len(places):
        raise ValueError("one place in the round for each window of the batch, each its own")

    def window_loop(batch: Sequence[int], forced: bool, heat: Heat) -> WindowLoop:
        return WindowLoop.started(model, start_loop, [windows[b] for b in batch], inputs, temperature=heat.temperature,
                                  heated=heat.columns, **(options if forced else unforced))

    return window_loop


def _read(loop: WindowLoop, rows: Sequence[int], split: str, whole: bool) -> dict[int, tuple[Any, Any, list[np.ndarray]]]:
    """The sentences of ``rows`` of ``loop`` for the loss (`WindowLoop.samples`), by row; with ``whole`` (module
    docstring), of every row of their windows too."""
    if whole:
        rows = sorted({c for b in rows for c in loop.members[int(loop.window_of[b])]})
    return dict(zip(rows, loop.samples(split, rows)))


def _placed(loop: WindowLoop, b: int, made: Mapping[int, tuple[Any, Any, list[np.ndarray]]], whole: bool
            ) -> dict[str, Any]:
    """Row ``b``'s window for its `Sentence` (module docstring): the other rows of its window, each placed at its join
    tick on the window's ticks (`WindowLoop.joins`; ``made`` their sentences, `_read`), and its own join tick; nothing
    without ``whole``."""
    if not whole:
        return {}
    others = [c for c in loop.members[int(loop.window_of[b])] if c != b]
    return {"window": tuple(Placed(*made[c], int(loop.joins[c])) for c in others), "join": int(loop.joins[b])}


def _until(loop: WindowLoop, b: int, joined: int) -> int | None:
    """Row ``b``'s event in its own rows (`WindowLoop.end_step`) as a sentence's bound; None for a stage C window (its
    rows end there)."""
    return loop.end_step(b) if joined else None
