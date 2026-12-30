"""The traffic-window loop of the post-training (`WindowLoop`): it flies the traffic windows of one batch through the
closed loop and judges their separation at each instruction step. A module shared by the runners of stages C and D,
not a runner.

Each window's commanded aircraft starts from the observed history (its observed rows) that the start gives back
(`autopilot.start.start_moved`: window B's history moved, every other window's history as stored). The speaking loop
takes these rows as they are. The aircraft then flies through the closed loop of one policy
(`speaking_loop.SpeakingLoop`: the start of the closed loop, the prior's function of one instruction step, the policy
that draws the instructions (the speaker), and the executor; at most 2 go-arounds a flight). The loop adds the traffic
scene, one instruction step (a Δ row) at a time:

- **the input of Traffic Attention (the traffic module)** at every step, observed and drawn: the tokens of the other
  aircraft of the window at that step (`post.edges.tokens`); a campaign's start checks that the edge features conform
  to their reference (`checked_edges`);
- **the separation mask** under a mask contract with it (`vocabulary.masks.separation`, `vocabulary.masks.contracts`):
  asked by the speaker at each column after the runway word (`_separation_columns`), from the state at the start of
  the step, with the aircraft's runway and go-around state and words in force before the step's instructions; each
  aircraft heads for a speed target (`_targets`): a commanded one for its speed word in force, in a go-around too (the
  executor flies it there, `executor.speed`; before its first word: the middle of its approach-speed window at its mass
  and present height, `Loop.approach_window`), a recorded arrival for the middle of its type's window at its maximum
  landing mass (`executor.speed.ApproachWindow`); a recorded arrival in a go-around, or an aircraft without a published
  approach speed, none (its present speed held); a recorded departure or ``other`` aircraft none
  (its present speed held: with R none it also holds its track and vertical speed and has no threshold exit, design
  `recorded_traffic_kinds.md` §2). A recorded partner is answered for when either
  aircraft is responsible under stage D's rule or under the setting ``recorded_losses`` ``commanded`` (``answering``
  not stage C's `responsible`); a pair with another
  commanded aircraft counts only where both are established, except for an aircraft in a go-around, which answers for
  every pair (`_row_check`). The rows where it acted are counted (`WindowResult.speed_mask_rows`), and by tier
  (`WindowResult.separation_tier_rows`). It is asked at the runway column too, with the later masks under the runway
  word "unchanged": an aircraft established on its final in a conflict inside the cutoff, or with no safe row found
  (no tier; in a conflict outside the cutoff no speed that saves it), may say only "go-around"; in a conflict outside
  the cutoff that a speed saves it holds heading and height and avoids the loss by speed
  (`masks.separation.runway_masks`, C++; the rows counted, `WindowResult.final_go_around_rows`). A go-around under the
  missed approach altitude is not masked. The other groups (the procedure, the general group with its speed floor,
  the go-around group) act in the speaking loop (`speaking_loop.SpeakingLoop`);
- **the separation judge** (`traffic_windows.judge.step_judged`, IFR) after each step that the executor flew: a loss of
  separation that the commanded aircraft is responsible for ends its window there;
- **the reward** (`post.reward`; the runway of a landing does not change it);
- **the faulty points of the surrounding aircraft** (the recorded aircraft, replayed from their records): the steps at
  which a recorded aircraft reads a faulty point (`post.fault_census.reads_fault`: its 2 s row or the row before it is
  a fault row), and whether the other aircraft of a loss reads one at the event's step or in the 2 Δ before it. The
  commanded aircraft flies on the executor, so it has none. No rule acts on them: they are only reported.

A window ends when its commanded aircraft is done (the landing judge's outcome) or loses separation. This module reads
no time limit: the executor ends a flight. A window without other aircraft draws and flies the same instructions as
free generation for the same flight with the same random numbers: the input of Traffic Attention is zero and the
separation mask permits every word.

**Windows of several commanded aircraft.** A window may hold commanded aircraft after its anchor aircraft
(`traffic_windows.scene.Window.joined`). The rows of the batch are then the commanded aircraft of each window, and each joins the
loop at its own tick (its join step; the start's join ticks). At each tick, the other aircraft of a commanded aircraft
that has joined are the window's recorded aircraft and then its other commanded aircraft that have joined (their states
in the loop, their runway and go-around state from their instructions in force), in that order. The separation mask
reads a commanded partner as it reads a recorded one. After each step flown, each window is judged once on all its
commanded aircraft still flown (first, in their order) and its recorded aircraft. For each loss, the commanded aircraft
that drew instructions in that step and that the caller's rule makes responsible (``answering``; stage C's rule: the
commanded aircraft that the separation rules make responsible) become silent: reward 0, flown on under a caller's mask
that permits only "unchanged" in every primitive, and never responsible again. An aircraft still in its observed rows
is responsible for nothing. A commanded aircraft that the executor ends `landed` is judged once more at the step flown
to, in every window (stage C's too), over its threshold at its last flown state: the wake minimum at the threshold
behind a commanded leader is judged as it is behind a recorded one, and the threshold rules on it (J14, J15: a
departure off its runway end not yet clear of it, a crossing at or past its threshold not yet passed) are the only
losses it answers for (the user 2026-11-23; `traffic_windows.answering.answers`): such a loss is its result's
(`_judged`). A window ends when each of its commanded aircraft is done or silent;
its silent aircraft are then halted. Each commanded aircraft gives its own result (`results`). In a stage C window (one
commanded aircraft, joining at tick 0) the aircraft that becomes silent ends its window.

**Taken-over aircraft** (`traffic_windows.scene.Window.given_rows`). A commanded aircraft that is airborne before the anchor's row
0 joins at its own row 0 (the window's steps begin there, `Window.step0_s`) and is taken over at the anchor's first
predicted step: the start gives it its K given rows (the start's ``given``: its labelled instructions before t0), and
the speaking loop draws nothing for it in them. At a given row it is read as at an observed row: its record's state,
its runway and go-around state from the given instructions in force, and its tokens of the other aircraft. It is
responsible for no loss (no instruction is drawn for it). The reward, go-arounds and turns of its result come from its
drawn rows only (the given rows are context: not drawn, not trained); its words and states include its given rows
(``given``).

**The window input** (``joint``, read by Joint Control Attention): the Traffic Attention input of each tick holds the
rows of each window that the speaker holds (`traffic_attention.Traffic.windows`) and, as keys, the window's rows that
have joined and are still flown, silent ones too (``Traffic.key``): the rows of each one's instruction sequence (its
sentence, `samples`). A row that is no longer flown is drawn with the batch until it leaves, but its rows are not part
of its sentence, so it is no key. Without ``joint`` (the default) the input has no window input.

**The margin shortfall** (``shortfall_margin`` k above 0; D301). The judge gives each judged pair a margin (the
separation held as a share of the minimum; lost exactly when below 1). At each judged step, a commanded aircraft that
drew instructions in the step is charged, for each pair that it answers for by the caller's rule (``answering``, the
rule of a loss, whether the other aircraft is recorded or commanded), the pair's shortfall under the band:
(1 + k) − margin, where the margin is below 1 + k. The step counts its largest such shortfall, times the instruction
step in s. An aircraft that is not responsible for a pair is charged nothing for it. At the step of its loss the
aircraft is charged the whole band, 1 + k, for that step and for the time from the step to the end of its record as
the window replays it. This end is the same in every run of the window, so of two runs equal up to the earlier loss
that one costs more, and a run that never enters the band costs nothing. A loss with no margin (the wake minimum at
the threshold) counts only at its step, through this charge. The sum (`WindowResult.shortfall`; shares of the minimum
times s) is a term of tied groups (`post.branches.Group.shortfall_advantages`); with k = 0 nothing is counted
(None). Each step's charge is also kept on the aircraft's own row whose words were flown into the step (the row before
the one flown to; `WindowResult.shortfall_rows`, from row 0 to its event), which the margin shortfall row by row reads
(D325, `post.branches.row_shortfall`).

**Where each mode lives.** One loop serves every mode; the parts that differ are: the rule of who is responsible
(``answering``: `responsible`, stage C's, or stage D's `traffic_windows.answering.Answering`); the window input of Joint Control
Attention (``joint``, `_window_input`); the masks of a pinned runway and of a silent aircraft (`caller_masks`); a
taken-over aircraft's given rows (`_own`, `results`); and the copies of windows and loops flown together (`copy`,
`together`, both by `_carry`).

Design: post_training.md §2, §8 (D29, D30, D31, D91, D93, D94, D98, D104, D110, D113, D114, D207); prior.md §7;
multi_control.md §6.5 (D144, D145, D146, D147, D148, D150, D152, D153, D181, D182, D188, D189, D190, D212, D232,
D301);
vocabulary.md (D80, D90, D97, D111); frontend.md (D177).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Collection, Mapping, Sequence

import numpy as np
import torch

from traffic_scene.judge_rules import IFR_ARRIVALS
from traffic_scene.separation import DEPARTURE_ROLL_S, DEPARTURE_RULES_S, Judged, Loss
from traffic_scene.grid import OBSERVATION_S
from ts_transformer.autopilot.start import Loop
from ts_transformer.campaign.speaking_loop import SpeakingLoop
from ts_transformer.campaign.window_result import WindowResult
from labeller.air import AirportWinds
from vocabulary.airport import AirportGeometry
from labeller.artefact import ClosedLoopSentence
from vocabulary.grammar import Reach as Heights, column_words, cpp, vocabulary
from vocabulary.words import EVERY_COLUMN, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED, Words
from ts_transformer.post.conformance import Checked, require_conforming_edges
from ts_transformer.post.edges import TOKEN_FEATURES, Pairs, each_tokens, window_tokens
from ts_transformer.post.fault_census import STEPS_BEFORE_EVENT, reads_fault
from traffic_windows.recorded import Aircraft, AircraftAt, Recorded, rows_position_at, utc_s
from ts_transformer.post.reward import LANDED, LOST_SEPARATION, reward
from traffic_windows.runways import airport_separation
from traffic_windows.kind_names import INSERTED_SUFFIX
from traffic_windows.scene import Window
from traffic_windows.answering import BY_RULES, answers, every_recorded_loss, over_of, recorded_losses_of
from vocabulary.masks.contracts import DEFAULT_CONTRACT, MaskContract, Rule
from vocabulary.masks import separation as separation_mask
from vocabulary.masks.separation import (GO_AROUND_FORCED, GO_AROUND_HELD, GO_AROUND_NOT_PERMITTED, HORIZON_S, TIERS,
                                       RowCheck,
                                       column_masks, runway_masks)
from executor.speed import ApproachWindow, tas_mps
from traffic_windows.judge import (PositionAt, SceneAt, concat_aircraft, scene_aircraft, scene_position_at,
                                   step_judged, traffic as separation_traffic, traffics)
from ts_transformer.post.traffic_attention import traffic_of
from ts_transformer.post.turns import Turns, bank_reversals, heading_reversals
from ts_transformer.prior.cache import COPIED
from ts_transformer.prior.inputs import own_flight_key
from traffic_windows.motion import motion
from ts_transformer.prior.model import Prior
from vocabulary.masks.procedure import Final
from ts_transformer.prior.speaker import MOST_GO_AROUNDS, NUMBERS_PER_ROW, ColumnMasks, Position, runway_after

#: The edge references checked in this process (`checked_edges`).
_CHECKED: dict[Path, Checked] = {}


@lru_cache(maxsize=None)
def _recorded_window(typecode: str | None) -> ApproachWindow:
    """A type's approach-speed window at its maximum landing mass (a recorded aircraft's, `_targets`), computed once a
    type in this process."""
    return ApproachWindow.of(typecode)


#: A caller's rule of who is responsible for a loss (module docstring): ``(window, step, loss, aircraft, commanded)`` →
#: the places in ``aircraft`` (the window's judged aircraft, its ``commanded`` commanded ones first) of the commanded
#: aircraft that are responsible.
Answering = Callable[[Window, int, Loss, AircraftAt, int], tuple[int, ...]]


#: The share of the rows the closed loop holds that are no longer flown at which `WindowLoop.finish` lets them leave
#: (`WindowLoop._leave_ended`): a row that ended is no longer said, flown or given tokens.
LEAVE_SHARE = 0.25


#: A loop's state of each row of the batch, in the order of its rows: what a copy or a join of loops carries row by row
#: (`WindowLoop._carry`).
_ROW_STATE = ("order", "member_of", "joins", "records", "geometries", "finals", "keys", "loss", "loss_step", "other",
              "speed_mask_rows", "speed_mask_held", "separation_tiers", "final_go_arounds", "silent",
              "pinned", "shortfall", "shortfall_rows", "_tokens", "motions")
#: A loop's values that are the same for every loop of a batch (one model, vocabulary and rules).
_SHARED = ("words", "answering", "joint", "step_s", "every", "speed_words", "shortfall_margin", "separation",
           "forced_rule", "separation_contexts", "recorded_motion")
#: The state of a row that a carried loop takes as its own copy (the others are never changed in place).
_FRESH: dict[str, Callable[[Any], Any]] = {"_tokens": list, "shortfall_rows": Counter}


def _same(value: Any) -> Any:
    return value


def responsible(window: Window, step: int, loss: Loss, aircraft: AircraftAt, commanded: int) -> tuple[int, ...]:
    """Stage C's rule of who is responsible for a loss: the commanded aircraft that the separation rules make
    responsible, one that landed only for a threshold rule's loss on it (`traffic_windows.answering.answers`)."""
    over = over_of(aircraft, commanded)
    return tuple(k for k in loss.responsible if answers(loss, k, commanded, over))


def checked_edges(reference: Path) -> Checked:
    """`require_conforming_edges` of ``reference``, run once in this process: at a campaign's start (`campaign_train`),
    not by every loop."""
    reference = Path(reference).resolve()
    if reference not in _CHECKED:
        _CHECKED[reference] = require_conforming_edges(reference)
    return _CHECKED[reference]


@dataclass
class _Tick:
    """A window's aircraft at one tick (kept from the judge after a row flown for the next row's mask and tokens): its
    commanded rows that have joined and are flown, their aircraft, the recorded aircraft, and the judged set (the
    commanded aircraft, then the recorded ones), its scene, motions and (under the separation mask) speed targets, each
    aircraft's own, computed once for the window."""

    t: int
    rows: list[int]
    recorded: AircraftAt
    aircraft: AircraftAt
    scene: Any
    moving: Any = None                  # `traffic_windows.motion.motion`'s
    targets: np.ndarray | None = None
    #: ``[N]`` each aircraft's speed change rate (`WindowLoop.motions`; a recorded one the executor spec's)
    accel_mps2: np.ndarray | None = None
    #: each row's tokens (in ``rows``' order), every pair of the window computed at once when first read
    tokens: list[np.ndarray] | None = None
    #: every aircraft of the window predicted for the separation mask (`masks.separation.predict_partners`), when
    #: first read (`WindowLoop._row_check`): each row's partners are taken from it
    predicted: Any = None
    #: every pair of ``scene`` the judge judged after the row flown (`separation.Judged` by ``(i, j)``), when it judged
    #: this scene (no aircraft landed in that row): the tokens read them (`edges.window_tokens`)
    judged: dict[tuple[int, int], Any] | None = None


@dataclass(frozen=True, kw_only=True)
class LoopInputs:
    """What flying the windows of one split reads, as one value: the split's labelled instruction sequences
    (``sentences``) and ``flights`` (their records in the split's signals) by their place in the signals, each airport's
    ``geometries`` and ``finals``, the vocabulary ``words``, the instruction step ``interval_s``, the prior's
    ``variant``, the reference of the edge features ``edges_reference``, each airport's fault rows by flight key
    ``faults``, the speaker's ``device``, the mask contract ``masks`` (`vocabulary.masks.contracts`;
    `round_settings.Context.loop_inputs`, which gives the campaign's; `DEFAULT_CONTRACT`, the default) and the artefact's
    wind fields ``winds``, given exactly when ``variant`` reads the wind (`SpeakingLoop`)."""

    sentences: Mapping[int, ClosedLoopSentence]
    flights: Mapping[int, Mapping[str, Any]]
    geometries: Mapping[str, AirportGeometry]
    finals: Mapping[str, Sequence[Final]]
    words: Words
    interval_s: float
    variant: str
    edges_reference: Path
    faults: Mapping[str, Mapping[str, frozenset[int]]]
    device: torch.device
    masks: MaskContract = DEFAULT_CONTRACT
    winds: AirportWinds | None = None
    #: the campaign's setting ``recorded_losses`` (`traffic_windows.answering.RECORDED_LOSSES`): ``commanded`` puts
    #: every loss with a recorded aircraft on the commanded one, over the caller's ``answering``
    recorded_losses: str = BY_RULES

    def __post_init__(self) -> None:
        recorded_losses_of(self.recorded_losses)


class WindowLoop:
    """The windows ``windows`` flown in one batch (module docstring): ``loop`` started for their commanded flights
    (`autopilot.start.start`; each flight once, with its window's join step as its join tick), ``order`` its order,
    ``inputs`` what flying the split's windows reads (`LoopInputs`), ``observed`` the start's observed rows by place in
    the signals; ``answering`` the rule of who is responsible for a loss (`responsible`: stage C's)."""

    def __init__(self, model: Prior, loop: Loop, order: Sequence[int], windows: Sequence[Window], inputs: LoopInputs,
                 *, observed: Mapping[int, np.ndarray], answering: Answering = responsible, attention: str = COPIED,
                 joint: bool = False, pinned_runways: Mapping[int, int] | None = None, temperature: float = 1.0,
                 heated: tuple[int, ...] = EVERY_COLUMN, shortfall_margin: float = 0.0, cache: bool = True, forced_go_around: Collection[int] = (),
                 forced_weight: float | None = None) -> None:
        """``attention``: how a window's copies read the front of the speaker's cache, which they hold once
        (`SpeakingLoop`). ``joint``: the window input of each tick (module docstring). ``pinned_runways``: the index of
        a candidate runway for some flights, by their place in the split's signals. The runway primitive of such a
        flight permits only that candidate, "go-around" and "unchanged" (the Solve view's pinned runway). None (the
        default): no flight is pinned. ``temperature``: the speaker's (`SpeakingLoop`; 1, the default: the model's own
        distribution), on the columns ``heated`` (`Speaker.heated`; every column by default). ``shortfall_margin``: the margin k of the margin shortfall (module docstring; 0, the default:
        not counted). ``cache``: whether the speaker keeps the cache of the time attention (`SpeakingLoop`; True, the
        default; False only for the experiment that measures it: such a loop is never copied or joined).
        ``forced_go_around``: the flights (places in the split's signals) a training round drew for the forced go-around
        (`vocabulary.masks.forced`; a flight not in the loop is ignored: a batch's loops fly parts of its windows); only
        under a contract with a forced go-around (rule 103 or 105). Empty (the default): none, as every readout.
        ``forced_weight``: under rule 105 with flights forced, the forced word's weight in the loss (the speaker's
        `Speaker.forced_weight`); None otherwise."""
        sentences, flights, geometries, finals = inputs.sentences, inputs.flights, inputs.geometries, inputs.finals
        words, device = inputs.words, inputs.device
        if loop.most_go_arounds != MOST_GO_AROUNDS:
            raise ValueError(f"the loop was started for {loop.most_go_arounds} go-arounds a flight, not {MOST_GO_AROUNDS} "
                             f"(D91)")
        self.order, self.windows, self.words, self.device = list(order), list(windows), words, device
        self.answering = answering if inputs.recorded_losses == BY_RULES else every_recorded_loss(answering)
        self.joint = joint
        if shortfall_margin < 0.0:
            raise ValueError(f"shortfall_margin {shortfall_margin:g}: not negative")
        self.shortfall_margin = float(shortfall_margin)
        #: the separation mask on (rule 102 or 104, `MaskContract.separation`)
        self.separation = inputs.masks.separation is not None
        #: the forced go-around's rule in the contract (its rows counted, `WindowResult.forced_go_around_rows`)
        self.forced_rule = inputs.masks.forced is not None
        #: each airport's context of the separation mask (empty when it is off)
        self.separation_contexts: dict[str, separation_mask.Context] = {}
        pinned = {} if pinned_runways is None else dict(pinned_runways)
        if not set(pinned) <= set(self.order):
            raise ValueError(f"a pinned runway for a flight not in the loop: {sorted(set(pinned) - set(self.order))[:5]}")
        #: each row's pinned candidate (-1: none)
        self.pinned = np.array([pinned.get(i, -1) for i in self.order], dtype=np.int64)
        place = {index: b for b, index in enumerate(self.order)}
        members = [[place.get(i, -1) for i in w.signal_indices] for w in self.windows]
        if sorted(b for rows in members for b in rows) != list(range(len(self.order))):
            raise ValueError("one window for each flight of the loop: each flight commanded by one window, once")
        #: each window's rows of the batch (its commanded aircraft, the anchor first), and each row's window and member
        self.members = members
        self.window_of = np.zeros(len(self.order), dtype=np.int64)
        self.member_of = np.zeros(len(self.order), dtype=np.int64)
        for w, rows in enumerate(members):
            self.window_of[rows], self.member_of[rows] = w, np.arange(len(rows))
        joins = [int(self.windows[w].join_steps()[m]) for w, m in zip(self.window_of, self.member_of)]
        if not np.array_equal(loop.join_ticks, joins):
            raise ValueError("the loop's join ticks are not the windows' join steps")
        if not np.array_equal(loop.given, [int(self.windows[w].given_rows()[m])
                                           for w, m in zip(self.window_of, self.member_of)]):
            raise ValueError("the loop's given rows are not the windows' (multi-aircraft control D232)")
        #: each row's join step in its window's ticks, and each window's tick 0 in the loop's clock (moved when loops
        #: are flown together, `together`: a window's ticks are its own, the loop's tick less its origin)
        self.joins = np.array(joins, dtype=np.int64)
        self.origins = np.zeros(len(self.windows), dtype=np.int64)
        #: each row's record as its window replays it, and its shift (a compressed window's)
        self.records: list[Recorded] = [self.windows[w].commanded_all[m] for w, m in zip(self.window_of, self.member_of)]
        shifts = [0.0 if m == 0 else self.windows[w].joined[m - 1].shift_s
                  for w, m in zip(self.window_of, self.member_of)]
        self.speaking = SpeakingLoop(model, loop, order, sentences, observed, flights, geometries, finals, words,
                                     interval_s=inputs.interval_s, variant=inputs.variant, device=device,
                                     temperature=temperature, heated=heated, attention=attention, cache=cache,
                                     masks=inputs.masks, winds=inputs.winds)
        forced = frozenset(forced_go_around)
        if forced and inputs.masks.forced is None:
            raise ValueError(f"forced go-arounds under the mask contract {inputs.masks.name}, which has no forced "
                             "go-around")
        if (forced_weight is not None) != (bool(forced) and inputs.masks.forced == Rule.FORCED_GO_AROUND_MIXED):
            raise ValueError(f"a forced word's weight ({forced_weight}) is given for flights forced under rule 105, "
                             f"and only there (contract {inputs.masks.name}, {len(forced)} flights forced)")
        self.speaking.speaker.procedure.force(np.array([i in forced for i in self.order], dtype=bool))
        self.speaking.speaker.forced_weight = forced_weight
        self.step_s = words.spec.step_s
        self.every = self.speaking.every
        self.geometries = [self.windows[w].scene.geometry for w in self.window_of]
        if any(c >= len(g.candidates) for c, g in zip(self.pinned, self.geometries)):
            raise ValueError("a pinned runway is not a candidate of its flight's airport")
        self.finals = [finals[g.code] for g in self.geometries]
        self.separations = {code: airport_separation(g) for code, g in geometries.items()}
        #: how the masks predict each commanded aircraft (`masks.motion`): the values of the executor that flies it,
        #: each flight's own (`Executor.flight_params`, the loop's order); a recorded aircraft: the executor spec's
        self.motions = [p.motion(words.spec) for p in loop.executor.flight_params]
        self.recorded_motion = loop.params.motion(words.spec)
        if self.separation:
            times = separation_mask.Context.times(inputs.interval_s, HORIZON_S)
            judge = IFR_ARRIVALS
            if inputs.masks.separation == Rule.SEPARATION_AS_JUDGED:     # the windows' judge (one for the campaign)
                judges = {w.scene.judge for w in self.windows}
                if len(judges) != 1:
                    raise ValueError(f"rule 104 reads one judge contract, the windows hold "
                                     f"{sorted(j.name for j in judges)}")
                judge = judges.pop()
            self.separation_contexts = {code: separation_mask.Context(
                words, g, finals[code], self.separations[code], times, judge=judge,
                as_judged=inputs.masks.separation == Rule.SEPARATION_AS_JUDGED)
                for code, g in geometries.items()}
        #: each airport's pairs of runways and wake categories, their token features computed once
        self.pairs = {code: Pairs(separation) for code, separation in self.separations.items()}
        self.keys = [own_flight_key(flights[i]) for i in self.order]
        for b, i in enumerate(self.order):
            row0 = utc_s(flights[i]["entry_time_utc"]) + sentences[i].rows.first_row * self.step_s + shifts[b]
            if self.records[b].key != flights[i]["dataset_id"] or abs(self.records[b].first_step_s - OBSERVATION_S
                                                                         - row0) > 1e-6:
                raise ValueError(f"window of {self.records[b].key}: not flight {flights[i]['dataset_id']}'s row 0")
        self.speed_words = len(column_words(SPEED, words, 1))
        self.loss: list[Loss | None] = [None] * len(self.order)
        self.loss_step: list[int | None] = [None] * len(self.order)
        self.other: list[str | None] = [None] * len(self.order)
        #: the rows that were responsible for a loss (silent)
        self.silent = np.zeros(len(self.order), dtype=bool)
        #: each row's margin shortfall so far, shares of the minimum times s (module docstring)
        self.shortfall = np.zeros(len(self.order), dtype=np.float64)
        #: each row's margin shortfall so far by its own row charged (the row whose words were flown into the judged
        #: step; module docstring, D325)
        self.shortfall_rows: list[Counter] = [Counter() for _ in self.order]
        #: the rows where the separation mask acted
        self.speed_mask_rows = np.zeros(len(self.order), dtype=np.int64)
        #: none since the speed masks were deleted (2026-11-20): `WindowResult.speed_mask_held_rows` stays 0
        self.speed_mask_held = np.zeros(len(self.order), dtype=np.int64)
        #: the rows where the separation mask acted, by its tiers 1–3, and the rows of its `FALLBACK` (`TIERS` order)
        self.separation_tiers = np.zeros((len(self.order), len(TIERS)), dtype=np.int64)
        #: the rows where the go-around was forced, and those where it was due but not permitted
        self.final_go_arounds = np.zeros((len(self.order), 2), dtype=np.int64)
        #: each window's recorded aircraft with a marked fault, by key: their fault rows (an inserted aircraft keeps its
        #: source's, under its own key)
        self.faults = [_window_faults(w, inputs.faults[w.scene.geometry.code]) for w in self.windows]
        #: each window's steps read so far, with the keys of the recorded aircraft reading a faulty point there
        self._reading: list[dict[int, frozenset[str]]] = [{} for _ in self.windows]
        #: the recorded aircraft of a window at a step, by (the window object's id, step): they depend on the window and
        #: the step alone, so a loop and its copies (each run's, each point's) compute them once; never changed after
        #: (every reader builds new arrays). The root loop's windows, alive while any loop sharing
        #: the dict lives (a batch's), keep the ids distinct.
        self._recorded: dict[tuple[int, int], AircraftAt] = {}
        #: each window's aircraft at the loop's next tick, kept from the judge after a row flown: the same states,
        #: aircraft and words in force that the next row's masks and tokens read
        self._next: dict[int, _Tick] = {}
        #: each row's tokens at every row of its own, observed and drawn (``[N, features]`` each): the loss reads the
        #: drawn words with the same input of Traffic Attention that drew them
        self._tokens: list[list[np.ndarray]] = [[] for _ in self.order]

    # ---- the aircraft of a row
    def _own(self, b: int) -> Aircraft:
        """Row ``b``'s commanded aircraft at the loop's tick: its state there and at the 2 s row before (observed before
        its start — its first predicted step, or t0 for a taken-over aircraft —, flown from it), its runway and
        go-around state in force before the row's words."""
        speaking = self.speaking
        own_row = int(speaking.t - speaking.join_ticks[b])
        if own_row < speaking.start + int(speaking.given[b]):
            r = own_row * self.every
            at, before, known = speaking.observed[b, r], speaking.observed[b, max(r - 1, 0)], r > 0
        else:
            at, before, known = speaking.current[b], speaking.before[b], True
        in_force = speaking.in_force(b)
        runway, go_around = (in_force.runway, in_force.go_around) if in_force is not None else (-1, False)
        record = self.records[b]
        return Aircraft(key=record.key, at=tuple(at[:3]), before=tuple(before[:3]), known=known, runway_index=runway,
                        category=record.category, last_step=False, go_around=go_around)

    def _recorded_at(self, w: int, t: int) -> AircraftAt:
        """Window ``w``'s recorded aircraft at its step ``t`` (`traffic_windows.scene.Window.others_at`), computed once for the
        loop and its copies (``_recorded``)."""
        key = (id(self.windows[w]), t)
        if key not in self._recorded:
            self._recorded[key] = self.windows[w].others_at(t)
        return self._recorded[key]

    def _new_ticks(self, steps: Mapping[int, int], flown: np.ndarray) -> dict[int, _Tick]:
        """Each window ``w`` of ``steps`` at its tick ``steps[w]`` (the loop's present tick in its window's ticks), by
        window: its commanded rows that have joined and are flown (``flown`` ``[B]``, the loop's), their aircraft, its
        recorded aircraft, and the judged set and scene. The scenes of all the windows are computed in one call
        (`traffic_windows.judge.traffics`: each is the scene of its window alone)."""
        out: dict[int, _Tick] = {}
        judged: list[tuple[int, int, list[int], AircraftAt, AircraftAt]] = []    # the windows with a row flown
        for w, t in steps.items():
            rows = [b for b in self.members[w] if flown[b]]
            recorded = self._recorded_at(w, t)
            if not rows:
                out[w] = _Tick(t, rows, recorded, recorded, None)
                continue
            judged.append((w, t, rows, recorded, scene_aircraft(AircraftAt.of([self._own(b) for b in rows]), recorded)))
        scenes = traffics([self._scene_at(w, t, aircraft, self.finals[rows[0]], self._position_at(w))
                           for w, t, rows, _, aircraft in judged], self.step_s)
        for (w, t, rows, recorded, aircraft), scene in zip(judged, scenes):
            moving = motion(aircraft.at, aircraft.before, aircraft.known, self.step_s)
            targets = self._targets(w, rows, aircraft) if self.separation else None
            out[w] = _Tick(t, rows, recorded, aircraft, scene, moving, targets, self._accel(rows, aircraft))
        return out

    def _scene_at(self, w: int, t: int, aircraft: AircraftAt, finals: Sequence[Final], position_at: PositionAt
                  ) -> SceneAt:
        """The scene of ``aircraft`` in window ``w`` at its tick ``t`` to judge (`traffic_windows.judge.SceneAt`)."""
        g = self.windows[w].scene.geometry
        return SceneAt(aircraft, g, self.separations[g.code], finals, self.windows[w].step_s(t), position_at)

    def _position_at(self, w: int, ended: Collection[int] = ()) -> PositionAt:
        """Where window ``w``'s aircraft were (`traffic_windows.judge.PositionAt`, the release): a commanded row at its
        states on the 2 s rows from its row 0 (`SpeakingLoop.states`: observed, then flown), before them its record; a
        recorded aircraft at its record (the window's scene). A row of ``ended`` (no longer flown, `_alone`) is not in
        the air after its last state: None there (the release then binds nothing, as for a landed arrival)."""
        def states_at(b: int, time_s: float):
            states = self.speaking.states(b)
            return rows_position_at(states[:, 0], states[:, 1], self.records[b].first_step_s - OBSERVATION_S,
                                    self.step_s, time_s, self.records[b].key)

        members = self.members[w]
        flown = {self.records[b].key: (lambda time_s, b=b: states_at(b, time_s)) for b in members}
        at = scene_position_at(self.windows[w].scene, [self.records[b] for b in members], flown)
        if not ended:
            return at
        last_s = {self.records[b].key: self.records[b].first_step_s - OBSERVATION_S
                  + (len(self.speaking.states(b)) - 1) * self.step_s for b in ended}
        return lambda key, time_s: None if key in last_s and time_s > last_s[key] else at(key, time_s)

    def _accel(self, rows: Sequence[int], aircraft: AircraftAt) -> np.ndarray:
        """``[N]`` the speed change rate of each aircraft of a window's set ``aircraft`` (its commanded ``rows``, then
        the recorded aircraft): a commanded one's own (`motions`), a recorded one's the executor spec's."""
        return np.array([self.motions[b].accel_mps2 for b in rows]
                        + [self.recorded_motion.accel_mps2] * (len(aircraft) - len(rows)), dtype=np.float64)

    def _targets(self, w: int, rows: Sequence[int], aircraft: AircraftAt) -> np.ndarray:
        """``[N]`` the speed target of each aircraft of window ``w``'s set ``aircraft`` (its commanded ``rows``
        first) (module docstring: the separation mask), NaN where its present speed is held; read from the present
        only."""
        out = np.full(len(aircraft.keys), np.nan)
        for k in range(len(aircraft.keys)):
            height = float(aircraft.at[k, 2])
            if k < len(rows):           # a go-around flies its speed word in force too
                b = rows[k]
                in_force = self.speaking.in_force(b)
                if in_force is not None:
                    out[k] = self.words.speed_mps(int(in_force.speed))
                    if self.words.spec.words_frame == "air":   # an indicated airspeed: its true airspeed (W6)
                        out[k] = tas_mps(out[k], height)
                else:                   # before its first word: the middle of its window
                    out[k] = self.speaking.approach_windows[b].middle_tas_mps(height)
            elif not aircraft.go_around[k]:
                record = self.windows[w].scene.flight(aircraft.keys[k])
                if record.arrival:      # a departure or other aircraft: none, its present speed held
                    out[k] = _recorded_window(record.typecode).middle_tas_mps(height)
        return out

    def _ticks(self, t: int) -> list[_Tick | None]:
        """Each window's aircraft at the loop's tick ``t``, from the judge's (kept after the row flown) where it holds
        them; None for a window without a row joined and flown."""
        flown = self.speaking.joined() & self.speaking.alive
        steps = {w: t - int(self.origins[w]) for w in range(len(self.windows))}
        kept = {w: tick for w, tick in self._next.items() if tick.t == steps[w]}
        fresh = self._new_ticks({w: step for w, step in steps.items() if w not in kept}, flown)
        ticks = [kept[w] if w in kept else fresh[w] for w in range(len(self.windows))]
        return [tick if tick.rows else None for tick in ticks]

    def _traffic(self, t: int, ticks: Sequence[_Tick | None], joined: np.ndarray) -> tuple[Any, list[np.ndarray]]:
        """The Traffic Attention input of the row at the loop's tick ``t`` and the tokens of each row the speaker holds,
        in its order (`_keep` records them for the loss once the row is kept): a row that has not joined has none; a
        row no longer flown (its rows are drawn with the batch until it leaves, but are not part of its sentence) reads
        its window's recorded aircraft, as stage C's ended window does. A row that left has no tokens."""
        alone = self._alone(t, ticks, joined)
        rows: list[np.ndarray] = []
        for b in self.speaking.inside:
            tick = ticks[self.window_of[b]]
            if not joined[b]:
                rows.append(np.zeros((0, len(TOKEN_FEATURES)), dtype=np.float32))
                continue
            g = self.geometries[b]
            if b in alone:
                row = alone[b]
            else:                       # the window's tokens, every pair of it at once
                if tick.tokens is None:
                    tick.tokens = window_tokens(tick.aircraft, len(tick.rows), g, self.pairs[g.code], tick.moving,
                                                tick.scene, self.windows[self.window_of[b]].scene.judge,
                                                judged=tick.judged)
                row = tick.tokens[tick.rows.index(b)]
            rows.append(row)
        if not self.joint:
            return traffic_of([[row] for row in rows], self.device), rows
        return traffic_of([[row] for row in rows], self.device,
                          *_window_input(self.members, self.speaking.inside, joined & self.speaking.alive)), rows

    def _alone(self, t: int, ticks: Sequence[_Tick | None], joined: np.ndarray) -> dict[int, np.ndarray]:
        """The joined rows that are not flown at the loop's tick ``t`` and have not left the loop, by row: the tokens of
        the recorded aircraft of its window as the row reads them.
        A row that is not flown reads only the recorded aircraft of its window, as stage C's ended window does. The rows
        of one window share these aircraft, so `each_tokens` calculates their tokens in one call, on the judge's scene of
        them all (a pair rule reads only its pair). Each row gets the same tokens as `tokens` gives, bit for bit."""
        windows: list[tuple[int, list[int], AircraftAt]] = []     # the windows with such rows, their rows and aircraft
        for w, members in enumerate(self.members):
            tick = ticks[w]
            lone = [b for b in members if joined[b] and self.speaking.held[b] and (tick is None or b not in tick.rows)]
            if lone:
                step = t - int(self.origins[w])
                windows.append((w, lone, scene_aircraft(AircraftAt.of([self._own(b) for b in lone]),
                                                        self._recorded_at(w, step))))
        scenes = traffics([self._scene_at(w, t - int(self.origins[w]), aircraft, self.finals[lone[0]],
                                          self._position_at(w, ended=lone)) for w, lone, aircraft in windows],
                          self.step_s)
        out = {}
        for (w, lone, aircraft), scene in zip(windows, scenes):
            g, window = self.windows[w].scene.geometry, self.windows[w]
            found = each_tokens(aircraft, len(lone), g, self.pairs[g.code], scene, window.scene.judge, self.step_s)
            out.update(zip(lone, found))
        return out

    def _keep(self, rows: Sequence[np.ndarray], joined: np.ndarray, applies: np.ndarray | None = None,
              tiers: np.ndarray | None = None, go_arounds: np.ndarray | None = None) -> None:
        """A row kept (``rows``: the tokens of the rows the speaker holds, `_traffic`; ``joined``: the rows that had
        joined at it): each joined row's tokens of it recorded; under the separation mask the rows where it acted
        (``applies``) counted, ``tiers`` ``[B, TIERS]`` the rows counted by tier and ``go_arounds`` ``[B, 2]`` the
        rows whose go-around was forced, and not permitted."""
        for b, row in zip(self.speaking.inside, rows):
            if joined[b]:
                self._tokens[b].append(row)
        if applies is not None:
            self.speed_mask_rows += applies
        if tiers is not None:
            self.separation_tiers += tiers
        if go_arounds is not None:
            self.final_go_arounds += go_arounds

    def _read(self, w: int, t: int, recorded: AircraftAt) -> None:
        """Window ``w``'s step ``t``: the recorded aircraft that read a faulty point there (once a step)."""
        if t in self._reading[w]:
            return
        time_s = self.windows[w].step_s(t)
        scene = self.windows[w].scene
        self._reading[w][t] = frozenset(key for key in recorded.keys if key in self.faults[w] and bool(reads_fault(
            scene.flight(key), np.array([time_s]), self.faults[w][key])[0]))

    def _separation_columns(self, ticks: Sequence[_Tick | None]
                            ) -> tuple[ColumnMasks | None, np.ndarray, np.ndarray, np.ndarray]:
        """The separation mask of the row (rule 102 or 104, `MaskContract.separation`; module docstring), as the speaker's masks by
        column (`speaker.ColumnMasks`), with ``[B]`` whether it acted on each row, ``[B, TIERS]`` the row's tier counted
        and ``[B, 2]`` its go-around forced or not permitted, all filled while the row is drawn (counted by `_keep` once
        it is kept); None and zeros when it is off. It acts on a row drawn, flown and not
        silent, after its first predicted step."""
        acted = np.zeros(len(self.order), dtype=np.int64)
        tiers = np.zeros((len(self.order), len(TIERS)), dtype=np.int64)
        go_arounds = np.zeros((len(self.order), 2), dtype=np.int64)
        if not self.separation:
            return None, acted, tiers, go_arounds
        speaker = self.speaking.speaker
        inside = list(self.speaking.inside)
        in_force = speaker.in_force
        active = self.speaking.alive & self.speaking.said_now() & ~self.silent
        speaking = [(k, b) for k, b in enumerate(inside) if active[b] and in_force[k] is not None]
        checks: dict[int, RowCheck] = {}
        #: the rows whose go-around was due but not permitted: not masked at all
        unmasked: set[int] = set()

        def masks(column: int, said: np.ndarray, permitted: np.ndarray, later: Mapping[int, np.ndarray],
                  at: Position, heights: Heights) -> np.ndarray:
            if column == RUNWAY:
                return runway(permitted, later, at, heights)
            rows = [k for k, _ in speaking if k not in unmasked]
            if column == HEADING:
                for k, b in speaking:
                    if k in unmasked:
                        continue
                    # the judge of the runway column is the row's when its runway word is "unchanged"
                    if not (k in checks and said[k, RUNWAY] == UNCHANGED):
                        checks[k] = self._row_check(k, b, said[k, RUNWAY], ticks, at.air, heights)
            out = column_masks([checks[k] for k in rows], rows, column, said, permitted, later, at.height_m)
            for k, b in speaking:
                if k in unmasked:
                    continue
                if column == HEADING and checks[k].tier is not None:
                    tiers[b, TIERS.index(checks[k].tier)] = 1
                acted[b] |= bool((permitted[k] & ~out[k]).any())
            return out

        def runway(permitted: np.ndarray, later: Mapping[int, np.ndarray], at: Position,
                   heights: Heights) -> np.ndarray:
            """The runway column (`masks.separation.runway_masks`; ``later`` the other masks and ``heights`` the heights
            under the runway word "unchanged"): only "go-around" for a row whose go-around is due; only "unchanged" and
            "go-around" for a row held; every word otherwise."""
            for k, b in speaking:
                checks[k] = self._row_check(k, b, UNCHANGED, ticks, at.air, heights)
            rows = [k for k, _ in speaking]
            out, states = runway_masks([checks[k] for k in rows], rows, permitted, later, at.height_m)
            for k, b in speaking:
                if states[k] == GO_AROUND_FORCED:
                    go_arounds[b, 0] = 1
                    acted[b] |= bool((permitted[k] & ~out[k]).any())
                elif states[k] == GO_AROUND_HELD:                   # the runway held, or a go-around
                    acted[b] |= bool((permitted[k] & ~out[k]).any())
                elif states[k] == GO_AROUND_NOT_PERMITTED:
                    unmasked.add(k)
                    go_arounds[b, 1] = 1
            return out

        return masks, acted, tiers, go_arounds

    def _row_check(self, k: int, b: int, runway_word: int, ticks: Sequence[_Tick | None],
                   air: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
                   heights: Heights) -> RowCheck:
        """Row ``b``'s separation mask (the speaker's aircraft ``k``) for its row, its runway word ``runway_word``
        drawn: itself and its other aircraft at the start of the step (the recorded aircraft, then the window's other
        commanded ones), predicted from there; the window's aircraft are predicted once
        a tick and each row takes its own from them. Under an air-referenced vocabulary the commanded aircraft flies
        its words in the wind: the wind is the procedure masks' (``air``, `Position.air`, the speaker's row ``k``;
        design `docs/wind_air_referenced_words.md` W6); None under a ground-referenced one; ``heights`` the speaker's
        heights of the row, each way's (`speaker.ColumnMasks`), the aircraft ``k``'s the altitude targets it may say."""
        speaker = self.speaking.speaker
        in_force = speaker.in_force[k]
        runway, go_around = runway_after(np.array([runway_word]), [in_force], speaker.n_candidates[k: k + 1])
        tick = ticks[self.window_of[b]]
        context = self.separation_contexts[self.geometries[b].code]
        aircraft, moving = tick.aircraft, tick.moving
        if tick.predicted is None:
            tick.predicted = separation_mask.predict_partners(
                context, aircraft.at, moving.track_deg, moving.ground_speed_mps, moving.vertical_rate_mps,
                tick.targets, tick.accel_mps2, aircraft.runway_index, aircraft.go_around, aircraft.category,
                np.zeros(len(aircraft), dtype=bool), np.zeros(len(aircraft), dtype=bool), aircraft.departure_runway,
                aircraft.since_liftoff_s)
        n, i = len(tick.rows), tick.rows.index(b)
        others = [*range(n, len(aircraft)), *(c for c in range(n) if c != i)]
        recorded = np.arange(len(others)) < len(aircraft) - n
        if go_around[0]:                    # in a go-around, every pair
            either, established_only = np.ones(len(others), bool), np.zeros(len(others), bool)
        else:                               # a commanded partner only where both are established
            either, established_only = recorded & (self.answering is not responsible), ~recorded
        partners = tick.predicted.take(others, either, established_only,
                                       self._own_at_roll(b, aircraft, others, tick.t))
        own = separation_mask.Own(at=aircraft.at[i].astype(np.float64), track_deg=float(moving.track_deg[i]),
                                  ground_speed_mps=float(moving.ground_speed_mps[i]), category=aircraft.category[i],
                                  runway=int(runway[0]), go_around=bool(go_around[0]), in_force=in_force,
                                  motion=self.motions[b],
                                  air=None if air is None else
                                  (float(air[1][k]), float(air[2][k]), tas_mps(1.0, float(aircraft.at[i, 2]))),
                                  heights=tuple(float(value[k]) for value in heights))
        return RowCheck(context, own, partners)

    def _own_at_roll(self, b: int, aircraft: AircraftAt, others: Sequence[int], t: int
                     ) -> list[tuple[float, float] | None]:
        """Where row ``b`` was at the roll start of each of ``others`` that is a departure within its minute (the
        release, `traffic_windows.judge.releases`; J8 of the mask, design judge_rules.md §6), from the window's
        `_position_at`; None for another aircraft, a departure whose roll start is still to come, and where it was not
        in the air then."""
        w = self.window_of[b]
        position_at, time_s, key = self._position_at(w), self.windows[w].step_s(t), self.records[b].key
        return [position_at(key, time_s - float(aircraft.since_liftoff_s[c]) - DEPARTURE_ROLL_S)
                if aircraft.departure_runway[c] is not None
                and -DEPARTURE_ROLL_S <= aircraft.since_liftoff_s[c] < DEPARTURE_RULES_S
                else None for c in others]

    def _masks(self) -> dict[int, np.ndarray]:
        """The caller's masks of the row (`caller_masks`): a silent row's while it is flown (a row ended with its
        window is drawn on without these masks: its rows are not part of its sentence) and a pinned row's runway."""
        speed = np.ones((len(self.order), self.speed_words), dtype=bool)
        return caller_masks(speed, self.silent & self.speaking.alive, self.pinned, self.words,
                            int(self.speaking.speaker.n_candidates.max()))

    @classmethod
    def started(cls, model: Prior,
                start_loop: Callable[[Sequence[int]], tuple[Loop, list[int], dict[int, np.ndarray]]],
                windows: Sequence[Window], inputs: LoopInputs, **options: Any) -> WindowLoop:
        """The loop of ``windows`` (each commanding its own flights): their commanded flights started by
        ``start_loop`` (`grpo_round.sampled_round`'s, the flights in the order of their places in the signals), then
        flown as this loop; ``options`` its keywords after ``observed``."""
        loop, order, observed = start_loop(sorted(i for w in windows for i in w.signal_indices))
        return cls(model, loop, order, windows, inputs, observed=observed, **options)

    # ---- the loop
    def observe(self) -> None:
        """Encode the next observed row, with its traffic (a loop whose join ticks are all 0)."""
        t = self.speaking.t
        ticks, joined = self._ticks(t), self.speaking.joined()
        for w, tick in enumerate(ticks):
            own = t - int(self.origins[w])
            self._read(w, own, tick.recorded if tick is not None else self._recorded_at(w, own))
        traffic, rows = self._traffic(t, ticks, joined)
        self.speaking.observe(traffic)
        self._keep(rows, joined)

    def step(self, numbers: np.ndarray) -> np.ndarray:
        """Draw and fly one instruction step of every window (``numbers`` ``[B, NUMBERS_PER_ROW]``,
        `SpeakingLoop.step`), then judge the separation at the row flown to (module docstring). A row the executor refuses is refused whole: the window's
        records stay as they were."""
        t = self.speaking.t
        ticks = self._ticks(t)
        for w, tick in enumerate(ticks):
            if tick is not None:
                self._read(w, t - int(self.origins[w]), tick.recorded)
        joined, said_now = self.speaking.joined(), self.speaking.said_now()
        columns, acted, tiers, go_arounds = self._separation_columns(ticks)
        traffic, rows = self._traffic(t, ticks, joined)
        # a row the executor refuses (it breaks the grammar) leaves the shared step as it was: the window's records of
        # it are kept only once the row is kept
        alive_before = self.speaking.alive.copy()
        said = self.speaking.step(numbers, self._masks(), traffic, column_masks=columns)
        if columns is None:
            self._keep(rows, joined)
        else:                   # a tier counts where the mask acted; its fallback always
            tiers[:, :-1] *= acted[:, None]
            self._keep(rows, joined, acted, tiers, go_arounds)
        landed = self._landed(alive_before & ~self.speaking.alive & ~self.speaking.ended)
        self._next = {}
        ending = np.zeros(len(self.order), dtype=bool)
        flown = self.speaking.joined() & self.speaking.alive
        landed_by = {w: [b for b in landed if self.window_of[b] == w] for w in range(len(self.windows))}
        # the windows judged after the row flown, at the row flown to (in each window's ticks)
        judging = {w: t + 1 - int(self.origins[w]) for w, rows_w in enumerate(self.members)
                   if self.speaking.alive[rows_w].any() or landed_by[w]}
        self._next = self._new_ticks(judging, flown)
        for w, after in judging.items():
            rows_w, landed_w, tick = self.members[w], landed_by[w], self._next[w]
            self._read(w, after, tick.recorded)
            if tick.rows or landed_w:
                judged, scene, commanded = self._judged(tick, landed_w)
                pairs, found = step_judged(scene, judged.last_step,
                                           self.separations[self.geometries[rows_w[0]].code],
                                           self.windows[w].scene.judge)
                if scene is tick.scene:                     # the next row's tokens read these pairs
                    tick.judged = {(pair.i, pair.j): pair for pair in pairs}
                window, band = self.windows[w], 1.0 + self.shortfall_margin
                near = [pair for pair in pairs if pair.margin < band] if self.shortfall_margin else []
                for k, b in enumerate(tick.rows):
                    if self.silent[b] or not said_now[b]:       # an observed one is responsible for nothing
                        continue
                    loss = next((loss for loss in found if k in self.answering(window, after, loss, judged, commanded)),
                                None)
                    if loss is not None:
                        partner = loss.j if loss.i == k else loss.i
                        self.loss[b], self.loss_step[b], self.other[b] = loss, after, judged.keys[partner]
                        self.silent[b] = True
                    if self.shortfall_margin:
                        charge = self.step_shortfall(b, k, window, after, near, judged, commanded)
                        self.shortfall[b] += charge
                        if charge:
                            self.shortfall_rows[b][after - 1 - int(self.joins[b])] += charge
                # a landed one answers for a threshold rule's loss on it (J14, J15; `answers`); its row has ended
                for k, b in enumerate(landed_w, start=len(tick.rows)):
                    if self.silent[b]:
                        continue
                    loss = next((loss for loss in found if k in self.answering(window, after, loss, judged, commanded)),
                                None)
                    if loss is not None:
                        self.loss[b], self.loss_step[b], self.other[b] = loss, after, judged.keys[loss.j]
                        self.silent[b] = True
            alive = self.speaking.alive[rows_w]
            if (self.silent[rows_w] | ~alive).all():          # every commanded aircraft done or silent: its end
                ending[rows_w] = alive
        if ending.any():
            self.speaking.end(ending)
        return said

    def step_shortfall(self, b: int, k: int, window: Window, step: int, near: Sequence[Judged], judged: AircraftAt,
                       commanded: int) -> float:
        """Row ``b``'s margin shortfall of the step ``step`` just judged (module docstring), ``k`` its place in the
        judged set and ``near`` the step's pairs inside the band. Without a loss: its largest shortfall of the pairs it
        answers for, for one instruction step. With its loss at this step: the whole band for this step and for the
        rest of its record's time."""
        band, interval = 1.0 + self.shortfall_margin, window.scene.interval_s
        if self.loss_step[b] == step:
            return band * (interval + max(0.0, self.records[b].end_s - window.step_s(step)))
        return interval * max((band - pair.margin for pair in near
                               if k in (pair.i, pair.j)
                               and k in self.answering(window, step, pair.loss(), judged, commanded)), default=0.0)

    def record_s(self, b: int, window: Window) -> float:
        """Row ``b``'s record time in its window, s: from its first drawn row (its first predicted step, after a
        taken-over aircraft's given rows, `_own`) to the end of its record as the window replays it (the end its loss
        charge reads, `step_shortfall`); the same in every run of the window. Refused by name where the record ends at
        or before that row."""
        first = self.speaking.start + int(self.speaking.given[b]) + int(self.joins[b])     # a window tick
        out = float(self.records[b].end_s - window.step_s(first))
        if not out > 0.0:
            raise ValueError(f"row {b}: its record ends {out:g} s after its first predicted step")
        return out

    def _shortfall_rows(self, b: int) -> np.ndarray:
        """Row ``b``'s margin shortfall by its own row charged, from row 0 to its event (`end_step`; D325)."""
        out = np.zeros(self.end_step(b), dtype=np.float64)
        for row, charge in self.shortfall_rows[b].items():
            if not 0 <= row < len(out):
                raise ValueError(f"row {b}: a shortfall charged to its row {row}, outside its rows 0–{len(out) - 1}")
            out[row] = charge
        return out

    def _landed(self, done: np.ndarray) -> list[int]:
        """The rows the executor ended in the row just flown (``done``) judged `landed` (silent ones too), for the
        judge (`_judged`)."""
        return [int(b) for b in np.flatnonzero(done) if self.speaking.outcome(b).outcome == LANDED]

    def _judged(self, tick: _Tick, landed: Sequence[int]) -> tuple[AircraftAt, Any, int]:
        """The judged set of a window at the row flown to, its scene and its count of commanded aircraft: the tick's
        (its commanded aircraft still flown, then its recorded ones), and with ``landed`` (its rows judged `landed` in
        the row just flown) each of those once more, over its threshold (``last_step``) at its last state flown on its
        landed runway, after the commanded ones still flown: the wake minimum at the threshold behind a commanded leader
        (the post-training's judge, as for a recorded leader at its last row), and the threshold rules on it (J14,
        J15), the only losses it answers for (`traffic_windows.answering.answers`). In a window whose every commanded
        aircraft is done (stage C's), the landed ones and the recorded ones."""
        if not landed:
            return tick.aircraft, tick.scene, len(tick.rows)
        over = []
        for b in landed:
            states = self.speaking.states(b)
            runway = int(self.speaking.outcome(b).crossing["runway_index"])
            over.append(AircraftAt.of([Aircraft(key=self.records[b].key, at=tuple(states[-1, :3]),
                                                before=tuple(states[-2, :3]), known=True, runway_index=runway,
                                                category=self.records[b].category, last_step=True, go_around=False)]))
        n, b = len(tick.rows), landed[0]
        g, w = self.geometries[b], self.window_of[b]
        flown = [tick.aircraft.take(range(n))] if n else []
        aircraft = concat_aircraft([*flown, *over, tick.recorded])
        # the whole set's scene (each aircraft's values are its own alone, D189 (1); the release crosses the parts). A
        # landed row is not in the air after its last state: a departure whose roll starts after it (ifr-departures-v3:
        # a roll start within the step) is not released against it (`_position_at`'s ``ended``; 3-10-3 a judges them)
        scene = separation_traffic(aircraft, g, self.separations[g.code], self.finals[b], self.step_s,
                                   time_s=self.windows[w].step_s(tick.t), position_at=self._position_at(w, ended=landed))
        return aircraft, scene, n + len(landed)

    def copy(self, windows: Sequence[int], device: torch.device | None = None) -> WindowLoop:
        """A loop of copies of the windows ``windows`` (places in ``windows``, repeats permitted): the closed loop's own
        copy of every row of each (`SpeakingLoop.copy`: the executor's loop, the speaker, the inputs and their records)
        and the window's own state — its scene, separation judge, silent rows, speed-mask counts and recorded tokens.
        Flown on with the same numbers, a copy draws what its original draws; the copied loop is unchanged. ``device``:
        the copy's device (this loop's when not given; a caller can hold copies in the host's memory until it flies
        them)."""
        index = list(windows)
        rows = [b for w in index for b in self.members[w]]
        out = object.__new__(WindowLoop)
        out.speaking = self.speaking.copy(rows, device)
        out.device = self.device if device is None else torch.device(device)
        out.separations, out.pairs = self.separations, self.pairs
        out._recorded = self._recorded                    # shared: the copies' windows are the same objects
        out._carry([(self, index, rows, 0)])
        return out

    @staticmethod
    def together(parts: Sequence[tuple[WindowLoop, Sequence[int]]], device: torch.device, room: int | None,
                 spent: WindowLoop | None = None) -> WindowLoop:
        """Windows of several loops, each at its own tick, flown on as one loop on ``device`` (so that several searches
        of one batch step together): ``parts`` each a loop and its windows (places in its ``windows``, repeats
        permitted), the loops of one batch (one model and rules). The closed loop's own join (`SpeakingLoop.together`:
        each part's clock moved later by the ticks it is behind) and each window's own state as `copy` keeps it; a
        window keeps its own ticks (its origin in the loop's clock moved with its part). Flown on with the same numbers,
        a window draws and flies what it would in its own loop. ``room``: the rows its
        speaker's cache has room for past the rows written (`SpeakingLoop.together`); ``spent``: a loop among the parts
        that nothing reads after (the one this loop replaces), its cache freed as it is copied."""
        index = [list(windows) for _, windows in parts]
        rows = [[b for w in i for b in loop.members[w]] for (loop, _), i in zip(parts, index)]
        out = object.__new__(WindowLoop)
        out.speaking = SpeakingLoop.together([(loop.speaking, r) for (loop, _), r in zip(parts, rows)], device, room,
                                             None if spent is None else spent.speaking)
        out.device = torch.device(device)
        loops = [loop for loop, _ in parts]
        out.separations = {code: s for loop in loops for code, s in loop.separations.items()}
        out.pairs = {code: pairs for loop in loops for code, pairs in loop.pairs.items()}
        out._recorded = {key: found for loop in loops for key, found in loop._recorded.items()}
        out._carry([(loop, i, r, out.speaking.t - loop.speaking.t) for loop, i, r in zip(loops, index, rows)])
        return out

    def _carry(self, parts: Sequence[tuple[WindowLoop, list[int], list[int], int]]) -> None:
        """This loop's state of its rows (`_ROW_STATE`), of its windows (their scenes, fault rows and readings, origins,
        rows and ticks kept from the judge) and `_SHARED`, carried from ``parts`` in order: each a loop, its windows,
        their rows, and the ticks its clock moved (`together`; 0 for a `copy`). The closed loop (``speaking``), the
        device and the airports' and recorded aircraft's tables are the caller's."""
        first = parts[0][0]
        for name in _SHARED:
            setattr(self, name, getattr(first, name))
        for name in _ROW_STATE:
            values = [(loop, getattr(loop, name), r) for loop, _, r, _ in parts]
            if isinstance(values[0][1], np.ndarray):
                setattr(self, name, np.concatenate([value[r] for _, value, r in values]))
            else:
                fresh = _FRESH.get(name, _same)
                setattr(self, name, [fresh(value[b]) for _, value, r in values for b in r])
        self.windows = [loop.windows[w] for loop, i, _, _ in parts for w in i]
        self.faults = [loop.faults[w] for loop, i, _, _ in parts for w in i]
        self._reading = [dict(loop._reading[w]) for loop, i, _, _ in parts for w in i]
        self.origins = np.concatenate([loop.origins[i] + shift for loop, i, _, shift in parts])
        self.members, self._next, k, n = [], {}, 0, 0
        for loop, i, _, _ in parts:
            for w in i:
                self.members.append(list(range(k, k + len(loop.members[w]))))
                if w in loop._next:
                    tick = loop._next[w]
                    self._next[n] = replace(tick, rows=[k + loop.members[w].index(b) for b in tick.rows])
                k, n = k + len(loop.members[w]), n + 1
        self.window_of = np.array([n for n, rows_w in enumerate(self.members) for _ in rows_w], dtype=np.int64)

    def fault_readings(self, w: int) -> Mapping[int, frozenset[str]]:
        """Window ``w``'s steps read so far, each with the keys of its recorded aircraft that read a faulty point there
        (its row or the row before it is a fault row; an empty set at a step where none does) — what its results count
        (`WindowResult.faulty_steps`: the steps with one; ``loss_reads_fault``: the loss's other aircraft among them at
        the event or in the 2 Δ before it). A read-only view."""
        return MappingProxyType(self._reading[w])

    def end_step(self, b: int) -> int:
        """The instruction step of its own at which row ``b`` ended (t_E): the step of its loss of separation, or the
        step after the last one drawn for it (its judged outcome or its time limit)."""
        if self.speaking.alive[b]:
            raise ValueError(f"window {b} is still flown")
        if self.loss_step[b] is not None:
            return self.loss_step[b] - int(self.joins[b])
        return self.speaking.start + len(self.speaking.said(b))

    def own_row(self, b: int, tick: int) -> int:
        """Row ``b``'s own instruction step (Δ row) at its window's tick ``tick``."""
        return tick - int(self.joins[b])

    def samples(self, split: str, rows: Sequence[int] | None = None) -> list[tuple[Any, Any, list[np.ndarray]]]:
        """Each row's instruction sequence for the loss: its rows with the drawn words as targets
        (`SpeakingLoop.sentences`), its own records of them (`SpeakingLoop.permitted`) and its tokens at each of those
        rows; of the rows ``rows`` only (in that order; every row when not given). The other rows are never built, so a
        caller that needs some aircraft only pays for those."""
        rows = list(range(len(self.order))) if rows is None else list(rows)
        return [(sentence, permitted, self._tokens[b][: len(sentence.time_s)])
                for b, sentence, permitted in zip(rows, self.speaking.sentences(split, rows),
                                                  self.speaking.permitted(rows))]

    def runs(self, windows: Sequence[int]) -> WindowLoop:
        """A loop of copies of the windows ``windows`` (`copy`) to fly runs on, at the first predicted step: this loop is
        observed up to it first (once: the observed rows read no random number, so every run's copy starts from the
        same rows)."""
        while self.speaking.observing:
            self.observe()
        return self.copy(windows)

    def run(self, numbers: Sequence[np.random.Generator]) -> list[WindowResult]:
        """Fly every window to its end, ``numbers`` each row's source of random numbers (five for each step drawn, as
        free generation draws them); the rows' ends."""
        if len(numbers) != len(self.order):
            raise ValueError(f"{len(numbers)} sources of random numbers for {len(self.order)} windows")
        while self.speaking.observing:
            self.observe()
        return self.finish(numbers)

    def finish(self, numbers: Sequence[np.random.Generator]) -> list[WindowResult]:
        """Draw and fly every window from its present row to its end, ``numbers`` each row's source (five for each step
        drawn). Once `LEAVE_SHARE` of the rows the closed loop holds are no longer flown, they leave it
        (`_leave_ended`)."""
        while self.speaking.alive.any():
            held = self.speaking.held
            if (held & ~self.speaking.alive).sum() >= LEAVE_SHARE * held.sum():
                self._leave_ended()
            said_now = self.speaking.said_now()
            self.step(np.stack([n.random(NUMBERS_PER_ROW) if said else np.zeros(NUMBERS_PER_ROW)
                                for n, said in zip(numbers, said_now)]))
        return self.results()

    def _leave_ended(self) -> None:
        """The rows no longer flown leave the speaker and the executor: this loop becomes `together` of its own windows
        (`SpeakingLoop.together` keeps each such row's record, `Left`), its rows and windows in the same order. Flown on
        with the same numbers, every row draws and flies what it would have."""
        fresh = WindowLoop.together([(self, range(len(self.windows)))], self.device, None, spent=self)
        vars(self).clear()
        vars(self).update(vars(fresh))

    def results(self, rows: Sequence[int] | None = None) -> list[WindowResult]:
        """Each row's end (`WindowResult`), of the rows ``rows`` (in that order; every row when not given), each ended.
        A row's end is its own: it does not change with the other rows of the loop."""
        rows = list(range(len(self.order))) if rows is None else list(rows)
        if self.speaking.alive[rows].any():
            raise ValueError("windows are still flown")
        done = [b for b in rows if self.loss[b] is None]
        generated = dict(zip(done, self.speaking.generated(done))) if done else {}
        out = []
        for b in rows:
            index, w = self.order[b], int(self.window_of[b])
            window = self.windows[w]
            crossing = None
            if self.loss[b] is not None:
                outcome, go_arounds = LOST_SEPARATION, None
                if not self.speaking.ended[b]:                 # a silent aircraft the executor ended
                    judged = self.speaking.outcome(b)
                    crossing = judged.crossing if judged.outcome == LANDED else None
            else:
                g = generated[b]
                outcome, go_arounds = g.outcome, g.go_arounds
                crossing = g.crossing if outcome == LANDED else None
            said, states = self.speaking.said(b), self.speaking.states(b)
            k = int(self.speaking.given[b])         # its given rows: context, not its words (module docstring)
            go_arounds = int((said[k:, RUNWAY] == RUNWAY_GO_AROUND).sum()) if go_arounds is None or k else go_arounds
            flown, own = states[(self.speaking.start + k) * self.every:], said[k:]
            out.append(WindowResult(
                index=index, kind=window.kind, outcome=outcome, loss=self.loss[b], loss_step=self.loss_step[b],
                other=self.other[b], reward=reward(outcome, go_arounds, self.loss[b] is not None),
                go_arounds=go_arounds, words=said, positions=self.speaking.positions(b), word_probability=self.speaking.word_probability(b), position_log_p=self.speaking.position_log_p(b), states=states,
                speed_mask_rows=int(self.speed_mask_rows[b]),
                faulty_steps=sum(bool(keys) for keys in self._reading[w].values()),
                loss_reads_fault=self.loss_step[b] is not None and any(
                    self.other[b] in self._reading[w][step]
                    for step in range(self.loss_step[b] - STEPS_BEFORE_EVENT, self.loss_step[b] + 1)
                    if step in self._reading[w]),
                turns=Turns(heading_reversals(own, self.speaking.words.n_heading),
                            len(own) * self.every * self.step_s, bank_reversals(flown, self.step_s),
                            max(len(flown) - 1, 0) * self.step_s),
                given=k, crossing=crossing,
                shortfall=float(self.shortfall[b]) if self.shortfall_margin else None,
                shortfall_rows=self._shortfall_rows(b) if self.shortfall_margin else None,
                record_s=self.record_s(b, window) if self.shortfall_margin else None,
                speed_mask_held_rows=int(self.speed_mask_held[b]),
                separation_tier_rows=(tuple(int(n) for n in self.separation_tiers[b])
                                      if self.separation else ()),
                final_go_around_rows=(tuple(int(n) for n in self.final_go_arounds[b])
                                      if self.separation else ()),
                forced_go_around_rows=self.speaking.forced_go_around_rows(b) if self.forced_rule else ()))
        return out


def caller_masks(speed: np.ndarray, silent: np.ndarray, pinned: np.ndarray, words: Words, most: int
                 ) -> dict[int, np.ndarray]:
    """The feasibility masks that the window loop adds to the prior's, by primitive, for the rows of one step:
    ``speed`` ``[B, words]`` the speed-word mask; a pinned row's runway mask (``pinned`` ``[B]``: the row's candidate,
    -1 none) permits only its candidate, "go-around" and "unchanged"; a ``silent`` row ``[B]`` permits only
    "unchanged" in every primitive. ``most``: the most candidates of a row. Only the speed mask when no row is silent
    or pinned (`_masks_cpp.caller_masks`)."""
    return cpp.caller_masks(vocabulary(words), speed, silent, np.asarray(pinned, dtype=np.int64), most)


def _window_input(members: Sequence[Sequence[int]], inside: Sequence[int], key: np.ndarray
                  ) -> tuple[list[list[int]], np.ndarray]:
    """The window input of Joint Control Attention for the rows the speaker holds (``inside``, in its order): each
    window's rows among them (their places in ``inside``; a window without one is left out), and ``[R, 1]`` which of
    them are keys (``key`` ``[B]``: joined and still flown)."""
    inside = list(inside)
    place = {b: k for k, b in enumerate(inside)}
    windows = [held for held in ([place[b] for b in rows if b in place] for rows in members) if held]
    return windows, key[inside][:, None]


def _window_faults(window: Window, faults: Mapping[str, frozenset[int]]) -> dict[str, frozenset[int]]:
    """The fault rows of a window's marked recorded aircraft, by their key in its scene: its airport's ``faults`` (by
    the flights' keys), and an inserted aircraft's under its own key (its record is its source's)."""
    out = {key: rows for key, rows in faults.items() if key != window.commanded.key}
    for key, _ in window.moved:
        source = key.removesuffix(INSERTED_SUFFIX)
        if source != key and source in faults:
            out[key] = faults[source]
    return out
