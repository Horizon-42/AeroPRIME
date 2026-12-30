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
- **the speed-word mask** (a feasibility mask that the caller adds on the speed primitive, under the campaign's rule
  ``masks.speed``: `vocabulary.masks.speed`), computed once for a step from the state at the start of the step, with the
  aircraft's runway and go-around state and words in force before the step's instructions. Under `LEAST_GAP` each
  aircraft heads for a target (`_targets`): a commanded one for its speed word in force ("unspecified", or before its
  first word: the executor's target of it at its mass and present height, `Loop.unspecified_speed`), a
  recorded one for its type's "unspecified" at its maximum landing mass (`executor.speed.UnspecifiedSpeed`); in a go-around, or without a published
  approach speed, none (its present speed held). The rows where the mask acted with a leader so held are
  counted (`WindowResult.speed_mask_held_rows`);
- **the separation mask** in its place under the rule `IFR_SEPARATION` (`vocabulary.masks.separation`; with the
  procedure rules `MISSED_PROCEDURE_RULES` only): asked by the speaker at each column after the runway word
  (`_separation_columns`), from the state at the start of the step; the other aircraft head for the speed targets of
  `LEAST_GAP`; a recorded partner is answered for when either aircraft is responsible under stage D's rule
  (``answering`` not stage C's `responsible`); a pair with another commanded aircraft counts only where both are
  established, except for an aircraft in a go-around, which answers for every pair (`_row_check`). The rows where it
  acted are counted as the speed mask's are, and by tier (`WindowResult.separation_tier_rows`). It is asked at the
  runway column too, with the later masks under the runway word "unchanged": an aircraft established on its final in
  a conflict inside the cutoff, or with no safe row found (no tier; in a conflict outside the cutoff no speed that
  saves it), may say only "go-around"; in a conflict outside the cutoff that a speed saves it holds heading and height
  and avoids the loss by speed (`masks.separation.runway_masks`, C++; the rows counted,
  `WindowResult.final_go_around_rows`). A go-around under the missed approach altitude is not masked. With it the
  speed floor (`_speed_floor`): no speed word below the lower edge of the type's approach-speed window (`vocabulary.masks.speed` module docstring; not counted: it removes the
  vocabulary's lowest values on every row of a typed aircraft, so a count measures nothing — its effect is read from a
  readout flown with and without it);
- **the separation judge** (`traffic_windows.judge.step_judged`, IFR) after each step that the executor flew: a loss of
  separation that the commanded aircraft is responsible for ends its window there;
- **the reward** (`post.reward`; the runway of a landing does not change it);
- **the faulty points of the surrounding aircraft** (the recorded aircraft, replayed from their records): the steps at
  which a recorded aircraft reads a faulty point (`post.fault_census.reads_fault`: its 2 s row or the row before it is
  a fault row), and whether the other aircraft of a loss reads one at the event's step or in the 2 Δ before it. The
  commanded aircraft flies on the executor, so it has none. No rule acts on them: they are only reported.

A window ends when its commanded aircraft is done (the landing judge's outcome) or loses separation. This module reads
no time limit: the executor ends a flight. A window without other aircraft draws and flies the same instructions as
free generation for the same flight with the same random numbers: the input of Traffic Attention is zero and the speed
mask permits every word.

**Windows of several commanded aircraft.** A window may hold commanded aircraft after its anchor aircraft
(`traffic_windows.scene.Window.joined`). The rows of the batch are then the commanded aircraft of each window, and each joins the
loop at its own tick (its join step; the start's join ticks). At each tick, the other aircraft of a commanded aircraft
that has joined are the window's recorded aircraft and then its other commanded aircraft that have joined (their states
in the loop, their runway and go-around state from their instructions in force), in that order. The speed-word mask
reads a commanded leader as it reads a recorded one. After each step flown, each window is judged once on all its
commanded aircraft still flown (first, in their order) and its recorded aircraft. For each loss, the commanded aircraft
that drew instructions in that step and that the caller's rule makes responsible (``answering``; stage C's rule: the
commanded aircraft that the separation rules make responsible) become silent: reward 0, flown on under a caller's mask
that permits only "unchanged" in every primitive, and never responsible again. An aircraft still in its observed rows
is responsible for nothing. A commanded aircraft that the executor ends `landed` is judged once more at the step flown
to, over its threshold at its last flown state, so that the wake minimum at the threshold behind a commanded leader is
judged as it is behind a recorded one (`_judged`). A window ends when each of its commanded aircraft is done or silent;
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
times s) is a term of tied groups only (`post.branches.Group.shortfall_advantages`); with k = 0 nothing is counted
(None).

**Where each mode lives.** One loop serves every mode; the parts that differ are: the rule of who is responsible
(``answering``: `responsible`, stage C's, or stage D's `multi.separation.Answering`); the window input of Joint Control
Attention (``joint``, `_window_input`); the masks of a pinned runway and of a silent aircraft (`caller_masks`); a
taken-over aircraft's given rows (`_own`, `results`); and the copies of windows and loops flown together (`copy`,
`together`, both by `_carry`).

Design: post_training.md §2, §8 (D29, D30, D31, D91, D93, D94, D98, D104, D110, D113, D114, D207); prior.md §7;
multi_control.md §6.5 (D144, D145, D146, D147, D148, D150, D152, D153, D181, D182, D188, D189, D190, D212, D232,
D301);
vocabulary.md (D80, D90, D97, D111); frontend.md (D177).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np
import torch

from traffic_scene.separation import Judged, Loss, Traffic
from traffic_scene.grid import OBSERVATION_S
from ts_transformer.autopilot.start import Loop
from ts_transformer.campaign.speaking_loop import SpeakingLoop
from ts_transformer.campaign.window_result import WindowResult
from vocabulary.airport import AirportGeometry
from labeller.artefact import ClosedLoopSentence
from vocabulary.grammar import column_words, cpp, vocabulary
from vocabulary.words import (COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED,
                              Words)
from ts_transformer.post.conformance import Checked, require_conforming_edges
from ts_transformer.post.edges import TOKEN_FEATURES, Pairs, each_tokens, window_tokens
from ts_transformer.post.fault_census import STEPS_BEFORE_EVENT, reads_fault
from traffic_windows.recorded import Aircraft, AircraftAt, Recorded, utc_s
from ts_transformer.post.reward import LANDED, LOST_SEPARATION, reward
from traffic_windows.runways import airport_separation
from traffic_windows.kind_names import INSERTED_SUFFIX
from traffic_windows.scene import Window
from vocabulary.masks.speed import (CROSSING, LEAST_GAP, IFR_SEPARATION, require_speed_mask,
                                   along_course_speeds, least_gap_check, speed_check, speed_floor_check)
from vocabulary.masks import separation as separation_mask
from vocabulary.masks.separation import (GO_AROUND_FORCED, GO_AROUND_HELD, GO_AROUND_NOT_PERMITTED, HORIZON_S, TIERS,
                                       RowCheck,
                                       column_masks, runway_masks)
from executor.speed import UnspecifiedSpeed
from traffic_windows.judge import scene_aircraft, step_judged, traffic as separation_traffic
from ts_transformer.post.traffic_attention import traffic_of
from ts_transformer.post.turns import Turns, angle_reversals, bank_reversals, heading_reversals
from ts_transformer.prior.cache import COPIED
from ts_transformer.prior.inputs import own_flight_key
from traffic_windows.motion import motion
from ts_transformer.prior.model import Prior
from vocabulary.masks.procedure import Final
from ts_transformer.prior.speaker import MOST_GO_AROUNDS, ColumnMasks, Position, runway_after

#: The edge references checked in this process (`checked_edges`).
_CHECKED: dict[Path, Checked] = {}
#: Each type's indicated airspeed of "unspecified" at its maximum landing mass (a recorded aircraft's, `_targets`), by
#: its typecode, computed once in this process.
_RECORDED_SPEED: dict[str | None, UnspecifiedSpeed] = {}


def _recorded_speed(typecode: str | None) -> UnspecifiedSpeed:
    if typecode not in _RECORDED_SPEED:
        _RECORDED_SPEED[typecode] = UnspecifiedSpeed.of(typecode)
    return _RECORDED_SPEED[typecode]

#: A caller's rule of who is responsible for a loss (module docstring): ``(window, step, loss, aircraft, commanded)`` →
#: the places in ``aircraft`` (the window's judged aircraft, its ``commanded`` commanded ones first) of the commanded
#: aircraft that are responsible.
Answering = Callable[[Window, int, Loss, AircraftAt, int], tuple[int, ...]]


#: A loop's state of each row of the batch, in the order of its rows: what a copy or a join of loops carries row by row
#: (`WindowLoop._carry`).
_ROW_STATE = ("order", "member_of", "joins", "records", "geometries", "finals", "keys", "loss", "loss_step", "other",
              "speed_mask_rows", "speed_mask_held", "separation_tiers", "final_go_arounds", "unspecified", "silent",
              "pinned", "shortfall", "_tokens")
#: A loop's values that are the same for every loop of a batch (one model, vocabulary and rules).
_SHARED = ("words", "answering", "joint", "step_s", "every", "speed_words", "shortfall_margin", "speed_mask",
           "separation_contexts")
#: The state of a row that a carried loop takes as its own copy (the others are never changed in place).
_FRESH: dict[str, Callable[[Any], Any]] = {"_tokens": list}


def _same(value: Any) -> Any:
    return value


def responsible(window: Window, step: int, loss: Loss, aircraft: AircraftAt, commanded: int) -> tuple[int, ...]:
    """Stage C's rule of who is responsible for a loss: the commanded aircraft that the separation rules make
    responsible."""
    return tuple(k for k in loss.responsible if k < commanded)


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
    commanded aircraft, then the recorded ones), its scene, motions and speeds along the course and (under
    `LEAST_GAP`) speed targets, each aircraft's own, computed once for the window; ``of_row`` each row's view, kept once
    taken at this tick (`WindowLoop._of_row`)."""

    t: int
    rows: list[int]
    recorded: AircraftAt
    aircraft: AircraftAt
    scene: Any
    moving: Any = None                  # `traffic_windows.motion.motion`'s
    speeds: np.ndarray | None = None
    targets: np.ndarray | None = None
    #: each row's tokens (in ``rows``' order), every pair of the window computed at once when first read
    tokens: list[np.ndarray] | None = None
    of_row: dict[int, _View] = field(default_factory=dict)
    #: every aircraft of the window predicted for the separation mask (`masks.separation.predict_partners`), when
    #: first read (`WindowLoop._row_check`): each row's partners are taken from it
    predicted: Any = None


class _View(NamedTuple):
    """A commanded row's view of its window at a tick (`WindowLoop._of_row`, what its speed-word mask reads): the set
    (itself first, the recorded aircraft, then its window's other commanded ones), its scene, speeds along the course
    and speed targets (None under `CROSSING`), the window's reordered."""

    aircraft: AircraftAt
    scene: Any
    speeds: np.ndarray
    targets: np.ndarray | None


@dataclass(frozen=True, kw_only=True)
class LoopInputs:
    """What flying the windows of one split reads, as one value: the split's labelled instruction sequences
    (``sentences``) and ``flights`` (their records in the split's signals) by their place in the signals, each airport's
    ``geometries`` and ``finals``, the vocabulary ``words``, the instruction step ``interval_s``, the prior's
    ``variant``, the reference of the edge features ``edges_reference``, each airport's fault rows by flight key
    ``faults``, the speaker's ``device``, the procedure masks' rules ``procedure_rules``
    (`round_settings.Context.loop_inputs`, which gives the campaign's; `SpeakingLoop`; "final", the default) and the
    speed mask's rule ``masks.speed`` (`vocabulary.masks.speed.SPEED_MASKS`; the campaign's, by the same way; `CROSSING`,
    the default)."""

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
    procedure_rules: str = "final"
    speed_mask: str = CROSSING


class WindowLoop:
    """The windows ``windows`` flown in one batch (module docstring): ``loop`` started for their commanded flights
    (`autopilot.start.start`; each flight once, with its window's join step as its join tick), ``order`` its order,
    ``inputs`` what flying the split's windows reads (`LoopInputs`), ``observed`` the start's observed rows by place in
    the signals; ``answering`` the rule of who is responsible for a loss (`responsible`: stage C's)."""

    def __init__(self, model: Prior, loop: Loop, order: Sequence[int], windows: Sequence[Window], inputs: LoopInputs,
                 *, observed: Mapping[int, np.ndarray], answering: Answering = responsible, attention: str = COPIED,
                 joint: bool = False, pinned_runways: Mapping[int, int] | None = None, temperature: float = 1.0,
                 shortfall_margin: float = 0.0, cache: bool = True) -> None:
        """``attention``: how a window's copies read the front of the speaker's cache, which they hold once
        (`SpeakingLoop`). ``joint``: the window input of each tick (module docstring). ``pinned_runways``: the index of
        a candidate runway for some flights, by their place in the split's signals. The runway primitive of such a
        flight permits only that candidate, "go-around" and "unchanged" (the Solve view's pinned runway). None (the
        default): no flight is pinned. ``temperature``: the speaker's (`SpeakingLoop`; 1, the default: the model's own
        distribution). ``shortfall_margin``: the margin k of the margin shortfall (module docstring; 0, the default:
        not counted). ``cache``: whether the speaker keeps the cache of the time attention (`SpeakingLoop`; True, the
        default; False only for the experiment that measures it: such a loop is never copied or joined)."""
        sentences, flights, geometries, finals = inputs.sentences, inputs.flights, inputs.geometries, inputs.finals
        words, device = inputs.words, inputs.device
        if loop.most_go_arounds != MOST_GO_AROUNDS:
            raise ValueError(f"the loop was started for {loop.most_go_arounds} go-arounds a flight, not {MOST_GO_AROUNDS} "
                             f"(D91)")
        self.order, self.windows, self.words, self.device = list(order), list(windows), words, device
        self.answering = answering
        self.joint = joint
        if shortfall_margin < 0.0:
            raise ValueError(f"shortfall_margin {shortfall_margin:g}: not negative")
        self.shortfall_margin = float(shortfall_margin)
        require_speed_mask(inputs.speed_mask, inputs.procedure_rules)
        self.speed_mask = inputs.speed_mask
        #: each airport's context of the separation mask (`IFR_SEPARATION` only, else empty)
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
                                     temperature=temperature, attention=attention, cache=cache,
                                     procedure_rules=inputs.procedure_rules)
        self.step_s = words.spec.step_s
        self.every = self.speaking.every
        self.geometries = [self.windows[w].scene.geometry for w in self.window_of]
        if any(c >= len(g.candidates) for c, g in zip(self.pinned, self.geometries)):
            raise ValueError("a pinned runway is not a candidate of its flight's airport")
        self.finals = [finals[g.code] for g in self.geometries]
        self.separations = {code: airport_separation(g) for code, g in geometries.items()}
        if self.speed_mask == IFR_SEPARATION:
            times = separation_mask.Context.times(inputs.interval_s, HORIZON_S)
            self.separation_contexts = {code: separation_mask.Context(
                words, g, finals[code], self.separations[code], times)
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
        self.speed_mask_rows = np.zeros(len(self.order), dtype=np.int64)
        #: the rows where the mask acted (`LEAST_GAP`) with a leader that held its present speed (module docstring)
        self.speed_mask_held = np.zeros(len(self.order), dtype=np.int64)
        #: the rows where the separation mask acted, by its tiers 1–3, and the rows of its `FALLBACK` (`TIERS` order)
        self.separation_tiers = np.zeros((len(self.order), len(TIERS)), dtype=np.int64)
        #: the rows where the go-around was forced, and those where it was due but not permitted
        self.final_go_arounds = np.zeros((len(self.order), 2), dtype=np.int64)
        #: each row's speed under "unspecified" (`Loop.unspecified_speed`; `LEAST_GAP` and
        #: `IFR_SEPARATION` only, None under `CROSSING`)
        closed = self.speaking.loop
        self.unspecified: list[UnspecifiedSpeed | None] = [
            closed.unspecified_speed(b) if self.speed_mask in (LEAST_GAP, IFR_SEPARATION) else None
            for b in range(len(self.order))]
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

    def _tick(self, w: int, t: int, flown: np.ndarray) -> _Tick:
        """Window ``w``'s aircraft at its tick ``t`` (the loop's present tick in its window's ticks): its commanded rows
        that have joined and are flown (``flown`` ``[B]``, the loop's), their aircraft, its recorded aircraft, and the
        judged set and scene."""
        rows = [b for b in self.members[w] if flown[b]]
        recorded = self._recorded_at(w, t)
        if not rows:
            return _Tick(t, rows, recorded, recorded, None)
        aircraft = scene_aircraft(AircraftAt.of([self._own(b) for b in rows]), recorded)
        g = self.windows[w].scene.geometry
        scene = separation_traffic(aircraft, g, self.separations[g.code], self.finals[rows[0]], self.step_s)
        moving = motion(aircraft.at, aircraft.before, aircraft.known, self.step_s)
        targets = self._targets(w, rows, aircraft) if self.speed_mask in (LEAST_GAP, IFR_SEPARATION) else None
        return _Tick(t, rows, recorded, aircraft, scene, moving, along_course_speeds(moving.ground_speed_mps,
                                                                                         scene), targets)

    def _targets(self, w: int, rows: Sequence[int], aircraft: AircraftAt) -> np.ndarray:
        """``[N]`` the speed target of each aircraft of window ``w``'s set ``aircraft`` (its commanded ``rows``
        first) under `LEAST_GAP` (module docstring), NaN where its present speed is held; read from the present only."""
        out = np.full(len(aircraft.keys), np.nan)
        for k in range(len(aircraft.keys)):
            if aircraft.go_around[k]:
                continue
            height = float(aircraft.at[k, 2])
            if k < len(rows):
                b = rows[k]
                in_force = self.speaking.in_force(b)
                if in_force is not None and in_force.speed != self.words.speed_unspecified:
                    out[k] = self.words.speed_mps(int(in_force.speed))
                else:                   # "unspecified" in force, or before its first word: its type's own speed
                    out[k] = self.unspecified[b].tas_mps(height)
            else:
                out[k] = _recorded_speed(self.windows[w].scene.flight(aircraft.keys[k]).typecode).tas_mps(height)
        return out

    def _of_row(self, tick: _Tick, b: int) -> _View:
        """Row ``b``'s view of its window at ``tick`` (`_View`): the window's set, scene and speeds reordered
        (``b`` first, the recorded aircraft, the other commanded ones: the order its mask and tokens read), not computed
        again: each value is its aircraft's alone, and a window's aircraft are of one airport and its finals
        (`traffic_windows.scene.Window` refuses a commanded aircraft of another); taken once a tick."""
        n, recorded = len(tick.rows), len(tick.recorded)
        if n == 1:                                           # stage C: the window's judged set is the row's own
            return _View(tick.aircraft, tick.scene, tick.speeds, tick.targets)
        if b not in tick.of_row:
            k = tick.rows.index(b)
            order = [k, *range(n, n + recorded), *(c for c in range(n) if c != k)]
            tick.of_row[b] = _View(tick.aircraft.take(order), tick.scene.take(order), tick.speeds[order],
                                   None if tick.targets is None else tick.targets[order])
        return tick.of_row[b]

    def _ticks(self, t: int) -> list[_Tick | None]:
        """Each window's aircraft at the loop's tick ``t``, from the judge's (kept after the row flown) where it holds
        them; None for a window without a row joined and flown."""
        out: list[_Tick | None] = []
        flown = self.speaking.joined() & self.speaking.alive
        for w in range(len(self.windows)):
            kept, own = self._next.get(w), t - int(self.origins[w])
            tick = kept if kept is not None and kept.t == own else self._tick(w, own, flown)
            out.append(tick if tick.rows else None)
        return out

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
                                                tick.scene.along_m)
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
        of one window share these aircraft, so `each_tokens` calculates their tokens in one call. Each row gets the same
        tokens as `tokens` gives, bit for bit."""
        out = {}
        for w, members in enumerate(self.members):
            tick = ticks[w]
            lone = [b for b in members if joined[b] and self.speaking.held[b] and (tick is None or b not in tick.rows)]
            if not lone:
                continue
            recorded = self._recorded_at(w, t - int(self.origins[w]))
            g = self.windows[w].scene.geometry
            found = each_tokens(AircraftAt.of([self._own(b) for b in lone]), recorded, g, self.pairs[g.code],
                                self.step_s)
            out.update(zip(lone, found))
        return out

    def _keep(self, rows: Sequence[np.ndarray], joined: np.ndarray, applies: np.ndarray | None = None,
              held: np.ndarray | None = None, tiers: np.ndarray | None = None,
              go_arounds: np.ndarray | None = None) -> None:
        """A row kept (``rows``: the tokens of the rows the speaker holds, `_traffic`; ``joined``: the rows that had
        joined at it): each joined row's tokens of it recorded, and the rows whose speed-word mask acted there
        counted, and of them those with a leader held at its present speed (``held``); under `IFR_SEPARATION`
        ``tiers`` ``[B, TIERS]`` the rows counted by tier and ``go_arounds`` ``[B, 2]`` the
        rows whose go-around was forced, and not permitted."""
        for b, row in zip(self.speaking.inside, rows):
            if joined[b]:
                self._tokens[b].append(row)
        if applies is not None:
            self.speed_mask_rows += applies
            self.speed_mask_held += held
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

    def _speed_masks(self, ticks: Sequence[_Tick | None]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``[B, words]`` the speed-word mask of each row at the start of the row (every word for a row that is not
        drawn, no longer flown or silent) under the loop's rule, ``[B]`` whether it acted and ``[B]`` whether it acted
        with a leader held at its present speed (both counted by `_keep` once the row is kept)."""
        out = np.ones((len(self.order), self.speed_words), dtype=bool)
        applies = np.zeros(len(self.order), dtype=np.int64)
        held = np.zeros(len(self.order), dtype=np.int64)
        if self.speed_mask == IFR_SEPARATION:  # the separation mask in its place (`_separation_columns`)
            return out, applies, held
        for b in np.flatnonzero(self.speaking.alive & self.speaking.said_now() & ~self.silent):
            view = self._of_row(ticks[self.window_of[b]], b)
            separation, candidates = self.separations[self.geometries[b].code], len(self.geometries[b].candidates)
            if self.speed_mask == LEAST_GAP:
                own = self.unspecified[b].tas_mps(float(view.aircraft.at[0, 2]))
                check = least_gap_check(view.scene, view.speeds, view.targets, own, separation, self.words, candidates)
            else:
                check = speed_check(view.scene, view.speeds, separation, self.words, candidates)
            out[b] = check.permitted
            applies[b] = check.applies
            held[b] = check.applies and check.held_leader
        return out, applies, held

    def _speed_floor(self, ticks: Sequence[_Tick | None], masks: np.ndarray) -> None:
        """Under `IFR_SEPARATION`, the speed floor laid on ``masks`` (`_speed_masks`, in place) for
        each row drawn, flown and not silent: its floor (`UnspecifiedSpeed.floor_tas_mps`) at its height at the start of
        the row (`masks.speed.speed_floor_check`). Nothing under the other rules."""
        if self.speed_mask != IFR_SEPARATION:
            return
        for b in np.flatnonzero(self.speaking.alive & self.speaking.said_now() & ~self.silent):
            tick = ticks[self.window_of[b]]
            height = float(tick.aircraft.at[tick.rows.index(b), 2])
            masks[b] &= speed_floor_check(self.unspecified[b].floor_tas_mps(height), self.words, 1)

    def _separation_columns(self, ticks: Sequence[_Tick | None]
                            ) -> tuple[ColumnMasks | None, np.ndarray, np.ndarray, np.ndarray]:
        """The separation mask of the row (`IFR_SEPARATION`; module docstring), as the speaker's masks by
        column (`speaker.ColumnMasks`), with ``[B]`` whether it acted on each row, ``[B, TIERS]`` the row's tier counted
        and ``[B, 2]`` its go-around forced or not permitted, all filled while the row is drawn (counted by `_keep` once
        it is kept); None and zeros under another rule. It acts on a row drawn, flown and not
        silent, after its first predicted step."""
        acted = np.zeros(len(self.order), dtype=np.int64)
        tiers = np.zeros((len(self.order), len(TIERS)), dtype=np.int64)
        go_arounds = np.zeros((len(self.order), 2), dtype=np.int64)
        if self.speed_mask != IFR_SEPARATION:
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
                  at: Position) -> np.ndarray:
            if column == RUNWAY:
                return runway(permitted, later, at)
            rows = [k for k, _ in speaking if k not in unmasked]
            if column == HEADING:
                for k, b in speaking:
                    if k in unmasked:
                        continue
                    # the judge of the runway column is the row's when its runway word is "unchanged"
                    if not (k in checks and said[k, RUNWAY] == UNCHANGED):
                        checks[k] = self._row_check(k, b, said[k, RUNWAY], ticks)
            out = column_masks([checks[k] for k in rows], rows, column, said, permitted, later, at.height_m)
            for k, b in speaking:
                if k in unmasked:
                    continue
                if column == HEADING and checks[k].tier is not None:
                    tiers[b, TIERS.index(checks[k].tier)] = 1
                acted[b] |= bool((permitted[k] & ~out[k]).any())
            return out

        def runway(permitted: np.ndarray, later: Mapping[int, np.ndarray], at: Position) -> np.ndarray:
            """The runway column (`masks.separation.runway_masks`; ``later`` the other masks under the runway word
            "unchanged"): only "go-around" for a row whose go-around is due; only "unchanged" and "go-around" for a
            row held; every word otherwise."""
            for k, b in speaking:
                checks[k] = self._row_check(k, b, UNCHANGED, ticks)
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

    def _row_check(self, k: int, b: int, runway_word: int, ticks: Sequence[_Tick | None]) -> RowCheck:
        """Row ``b``'s separation mask (the speaker's aircraft ``k``) for its row, its runway word ``runway_word``
        drawn: itself and its other aircraft at the start of the step, in the order of its view (`_of_row`: the recorded
        aircraft, then the window's other commanded ones), predicted from there; the window's aircraft are predicted once
        a tick and each row takes its own from them."""
        speaker = self.speaking.speaker
        in_force = speaker.in_force[k]
        runway, go_around = runway_after(np.array([runway_word]), [in_force], speaker.n_candidates[k: k + 1])
        tick = ticks[self.window_of[b]]
        context = self.separation_contexts[self.geometries[b].code]
        aircraft, moving = tick.aircraft, tick.moving
        if tick.predicted is None:
            tick.predicted = separation_mask.predict_partners(
                context, aircraft.at, moving.track_deg, moving.ground_speed_mps, moving.vertical_rate_mps,
                tick.targets, aircraft.runway_index, aircraft.go_around, aircraft.category,
                np.zeros(len(aircraft), dtype=bool), np.zeros(len(aircraft), dtype=bool))
        n, i = len(tick.rows), tick.rows.index(b)
        others = [*range(n, len(aircraft)), *(c for c in range(n) if c != i)]
        recorded = np.arange(len(others)) < len(aircraft) - n
        if go_around[0]:                    # in a go-around, every pair
            either, established_only = np.ones(len(others), bool), np.zeros(len(others), bool)
        else:                               # a commanded partner only where both are established
            either, established_only = recorded & (self.answering is not responsible), ~recorded
        partners = tick.predicted.take(others, either, established_only)
        own = separation_mask.Own(at=aircraft.at[i].astype(np.float64), track_deg=float(moving.track_deg[i]),
                                  ground_speed_mps=float(moving.ground_speed_mps[i]), category=aircraft.category[i],
                                  runway=int(runway[0]), go_around=bool(go_around[0]), in_force=in_force,
                                  unspecified_mps=self.unspecified[b].tas_mps(float(aircraft.at[i, 2])))
        return RowCheck(context, own, partners)

    def _masks(self, speed: np.ndarray) -> dict[int, np.ndarray]:
        """The caller's masks of the row (`caller_masks`): a silent row's while it is flown (a row ended with its
        window is drawn on without these masks: its rows are not part of its sentence)."""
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
        """Draw and fly one instruction step of every window (``numbers`` ``[B, 5]``, `SpeakingLoop.step`), then judge
        the separation at the row flown to (module docstring). A row the executor refuses is refused whole: the window's
        records stay as they were."""
        t = self.speaking.t
        ticks = self._ticks(t)
        for w, tick in enumerate(ticks):
            if tick is not None:
                self._read(w, t - int(self.origins[w]), tick.recorded)
        joined, said_now = self.speaking.joined(), self.speaking.said_now()
        masks, applies, held = self._speed_masks(ticks)
        self._speed_floor(ticks, masks)
        columns, acted, tiers, go_arounds = self._separation_columns(ticks)
        traffic, rows = self._traffic(t, ticks, joined)
        # a row the executor refuses (it breaks the grammar) leaves the shared step as it was: the window's records of
        # it are kept only once the row is kept
        alive_before = self.speaking.alive.copy()
        said = self.speaking.step(numbers, self._masks(masks), traffic, column_masks=columns)
        if columns is None:
            self._keep(rows, joined, applies, held)
        else:                   # a tier counts where the mask acted; its fallback always
            tiers[:, :-1] *= acted[:, None]
            self._keep(rows, joined, acted, held, tiers, go_arounds)
        landed = self._landed(alive_before & ~self.speaking.alive & ~self.speaking.ended)
        self._next = {}
        ending = np.zeros(len(self.order), dtype=bool)
        flown = self.speaking.joined() & self.speaking.alive
        for w, rows_w in enumerate(self.members):
            if not self.speaking.alive[rows_w].any():
                continue
            after = t + 1 - int(self.origins[w])                # the row flown to, in the window's ticks
            tick = self._tick(w, after, flown)
            self._next[w] = tick
            self._read(w, after, tick.recorded)
            if tick.rows:
                judged, scene, commanded = self._judged(tick, [b for b in landed if self.window_of[b] == w])
                pairs, found = step_judged(scene, judged.last_step,
                                           self.separations[self.geometries[rows_w[0]].code])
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
                        self.shortfall[b] += self._shortfall(b, k, window, after, near, judged, commanded)
            alive = self.speaking.alive[rows_w]
            if (self.silent[rows_w] | ~alive).all():          # every commanded aircraft done or silent: its end
                ending[rows_w] = alive
        if ending.any():
            self.speaking.end(ending)
        return said

    def _shortfall(self, b: int, k: int, window: Window, step: int, near: Sequence[Judged], judged: AircraftAt,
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

    def _landed(self, done: np.ndarray) -> list[int]:
        """The rows the executor ended in the row just flown (``done``) judged `landed` in a window of other commanded
        aircraft (silent ones too), for the judge (`_judged`)."""
        out = []
        for b in np.flatnonzero(done):
            others = [c for c in self.members[self.window_of[b]] if c != b]
            if not others:
                continue
            outcome = self.speaking.outcome(b)
            if outcome.outcome != LANDED:
                continue
            out.append(int(b))
        return out

    def _judged(self, tick: _Tick, landed: Sequence[int]) -> tuple[AircraftAt, Any, int]:
        """The judged set of a window at the row flown to, its scene and its count of commanded aircraft: the tick's
        (its commanded aircraft still flown, then its recorded ones), and with ``landed`` (its rows judged `landed` in
        the row just flown) each of those once more, over its threshold (``last_step``) at its last state flown on its
        landed runway, after the commanded ones still flown: the wake minimum at the threshold behind a commanded leader
        (the post-training's judge, as for a recorded leader at its last row). It is never made responsible (no
        instruction is drawn for it)."""
        if not landed:
            return tick.aircraft, tick.scene, len(tick.rows)
        over = []
        for b in landed:
            states = self.speaking.states(b)
            runway = int(self.speaking.outcome(b).crossing["runway_index"])
            over.append(AircraftAt.of([Aircraft(key=self.records[b].key, at=tuple(states[-1, :3]),
                                                before=tuple(states[-2, :3]), known=True, runway_index=runway,
                                                category=self.records[b].category, last_step=True, go_around=False)]))
        b, n = tick.rows[0], len(tick.rows)
        g = self.geometries[b]
        landing = _concat(over)                   # computed alone and put in its place
        scene = separation_traffic(landing, g, self.separations[g.code], self.finals[b], self.step_s)
        rest = range(n, len(tick.aircraft))
        return (scene_aircraft(_concat([tick.aircraft.take(range(n)), landing]), tick.aircraft.take(rest)),
                Traffic.joined([tick.scene.take(range(n)), scene, tick.scene.take(rest)]), n + len(landed))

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
                    self._next[n] = replace(tick, rows=[k + loop.members[w].index(b) for b in tick.rows], of_row={})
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
        drawn)."""
        while self.speaking.alive.any():
            said_now = self.speaking.said_now()
            self.step(np.stack([n.random(len(COLUMNS)) if said else np.zeros(len(COLUMNS))
                                for n, said in zip(numbers, said_now)]))
        return self.results()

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
                go_arounds=go_arounds, words=said, word_probability=self.speaking.word_probability(b), states=states,
                speed_mask_rows=int(self.speed_mask_rows[b]),
                faulty_steps=sum(bool(keys) for keys in self._reading[w].values()),
                loss_reads_fault=self.loss_step[b] is not None and any(
                    self.other[b] in self._reading[w][step]
                    for step in range(self.loss_step[b] - STEPS_BEFORE_EVENT, self.loss_step[b] + 1)
                    if step in self._reading[w]),
                turns=Turns(heading_reversals(own, self.speaking.words.n_heading),
                            len(own) * self.every * self.step_s, bank_reversals(flown, self.step_s),
                            max(len(flown) - 1, 0) * self.step_s, angle_reversals(own, self.speaking.words)),
                given=k, crossing=crossing,
                shortfall=float(self.shortfall[b]) if self.shortfall_margin else None,
                speed_mask_held_rows=int(self.speed_mask_held[b]),
                separation_tier_rows=(tuple(int(n) for n in self.separation_tiers[b])
                                      if self.speed_mask == IFR_SEPARATION else ()),
                final_go_around_rows=(tuple(int(n) for n in self.final_go_arounds[b])
                                      if self.speed_mask == IFR_SEPARATION else ())))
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


def _concat(items: Sequence[AircraftAt]) -> AircraftAt:
    """Several sets of aircraft as one, in order."""
    out = items[0]
    for item in items[1:]:
        out = scene_aircraft(out, item)
    return out


def _window_faults(window: Window, faults: Mapping[str, frozenset[int]]) -> dict[str, frozenset[int]]:
    """The fault rows of a window's marked recorded aircraft, by their key in its scene: its airport's ``faults`` (by
    the flights' keys), and an inserted aircraft's under its own key (its record is its source's)."""
    out = {key: rows for key, rows in faults.items() if key != window.commanded.key}
    for key, _ in window.moved:
        source = key.removesuffix(INSERTED_SUFFIX)
        if source != key and source in faults:
            out[key] = faults[source]
    return out
