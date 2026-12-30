"""The start of a closed loop: the executor at the first predicted step (the first generated step i_0) of each flight,
then flown a row at a time on the instructions (words) a caller gives — the closed-loop reading's
(`ts_transformer.autopilot.closed_loop`) and a speaker's (the prior drawing instructions in free generation, the post-training) one way
in.

`start` takes closed-loop sentences of the artefact as the artefact's reader gives them (`labeller.artefact.
closed_loop_sentences`: a split and a row interval Δ), the directory of the executor spec and the most go-arounds a flight
may say. It opens the spec itself (`replay.open_spec`: the spec measured against the artefact's vocabulary; the
conformance checks run at a campaign's start, not here), so no caller handles executor parameters; the
words are the artefact's vocabulary's. For each sentence's flight: the flight rebuilt from the harvest and compared row by row with the stored signals
(`flights.rebuild_series`); its aircraft — its own dynamics or a stand-in's, whose type publishes an approach speed —
by the rule of the replay (`replay.group_of`); its state and physical context at the
first predicted step (`flights.flight_inputs`); its time limit (the observed time left from the first predicted
step to the end of its labelled sentence × the spec's timeout factor, `replay.time_limit_s`) and the time its go-arounds
may add (`GO_AROUND_EXTRA_S` each, up to the most given). The sentences are tied to what they were read under: each
sentence's observed rows (before its first predicted step) must be its flight's stored signals there, and the artefact's
closed-loop file of the split and Δ must have been flown by the spec's parameters. The artefact holds the signals, not
the dynamics, so the start is rebuilt, never stored.

`Start` is the start opened once: what every start of an artefact's split at a Δ by a spec reads, read when it is
opened; each flight rebuilt the first time it is started and kept. `start` and `start_moved` open one and call it once —
the readable one-call form; a process that starts many batches (a speaker's rounds) opens one `Start`.

`Loop` is the executor so started (the closed-loop reading builds its own from the same pieces, `Loop.__init__`): at
each Δ row the caller gives every flight's words of the row (`Loop.step`, ``[B, 4]``; the first row every column); the
executor flies Δ seconds in its 1 s cycles and gives the states of the 2 s rows flown (`labeller.artefact.
STATE_COLUMNS`) and the flights done — done where the judge ends a flight. Before anything changes, the row of each
flight still flying is checked: with the grammar (`vocabulary.grammar.apply`; rule 3 with no reach: the targets'
reach [L, U] binds where they are chosen, the corrector of the closed-loop reading and the speaker's mask, each at its
own share of the executor's ability; a word outside its column refused too); a row refused refuses the whole step by
name (`RowRefused`) and leaves the loop as it was: the caller masks such words. The most go-arounds given sets only the
time limit's reserve: the bound itself is a grammar mask of the speaker (`speaker.go_around_bound`), and the loop flies
the words it is given (a done or halted flight's words are not heard). A done flight's outcome is the judge's on what the
executor recorded, no observed words read (`Loop.outcome`, `judge.outcome_of`).

The start state is the observed row's, by the executor spec's start rule (`flights.start_state`): it reads no sample
after the first predicted step; the observed rows a sentence stores before it are `flights.observed_rows`, by that rule.

**Join ticks**. The flights of one loop may join it at their own ticks, a tick a Δ row of the loop's clock: flight b's
join tick j_b is its row 0, so its first predicted step is the loop's tick j_b + s (s the Δ rows of the observation,
`start_row`). The loop's first step (`Loop.steps` 0) is tick s, the first predicted step of a flight that joins at tick
0, so flight b starts at the loop's step j_b: the executor's multi-aircraft batch (`Executor`'s ``start_cycle`` j_b ×
the cycles of a Δ row; each flight's time and time limit from its own cycle 0) and the words said a step at a time to it
(`Spoken`'s ``start_step`` j_b). A flight that has not started is not heard: its words of a step are not read (neither
the grammar, nor the bound of go-arounds, nor the column values), and the executor holds it where it starts. With every
join tick 0 the loop is the loop without join ticks, bit for bit.

**Takeovers** (an aircraft airborne at a traffic window's start, taken over). A flight may be taken over K ≥ 1 Δ rows
after its first predicted step: rows 0 … K − 1 from it are its given rows (the record's observed states, its closed-loop
sentence's words), and the loop starts it at the loop's step j_b + K. `Start.moved` cuts its observed rows at that row
(the start rule reads the observed rows to it) and gives back its observed rows to it. Its time limit
(`Start.time_limit_s`) is on the measure of a flight not taken over — from its first predicted step — less the time of
its K given rows, and the executor counts it from the takeover: a late takeover keeps the time its record allows.
`takeover_of` reads what it holds at its start from its sentence's first K rows (`Takeover`): the executor hears the
words in force as its first row, the model's first row written over a column it says (`Spoken`'s seed); the grammar's
words in force are those the closed-loop reading had after those rows; the bound of go-arounds counts those said in
them. A flight with a go-around in force at its start is not taken over. With every K 0 the loop is the loop without
takeovers, bit for bit. `Start.not_taken_over` gives the reason that `moved` would refuse a takeover for, asked before
it (the multi-aircraft post-training's traffic windows: such a flight stays a surrounding aircraft replayed from its
record).

Design: vocabulary.md §5.8, §6, §7.2 (D58, D67, D71, D77, D79, D80, D81, D90, D97); multi_control.md §6.3, §6.5 (D150,
D188, D232); outline.md (D138).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Mapping, Sequence

import numpy as np
import torch

from traffic_scene.grid import OBSERVATION_S, interval_rows, parse_utc
from ts_transformer.autopilot import replay
from traffic_windows.motion import NO_MOVE, Move, moved_signals
from executor.executor import GO_AROUND_EXTRA_S, Executor
from executor.inputs import FlightInputs
from labeller.flights import compass_track, flight_inputs, observed_rows, rebuild_series
from executor.frame import MASS, AirportCharts, Kinematics
from landing_judge import FlownWind, Outcome, outcome_of
from executor.lateral import Runways
from executor.params import ExecutorParams
from executor.sentence import Seed, Spoken
from executor.spec import params_sha256
from executor.speed import ApproachWindow
from executor.variation import Variation, VariationSetting
from flight_series.series import FlightSeries
from vocabulary.airport import AirportGeometry
from labeller.artefact import (
    CLOSED_LOOP_SCHEMA,
    STATE_COLUMNS,
    ClosedLoopSentence,
    closed_loop_path,
    load_candidates,
    load_sentences,
    load_signals,
    load_signals_at,
    load_winds,
)
from executor.in_wind import FlightWinds
from wind.field import WindField
from vocabulary.grammar import InForce, Ungrammatical, apply, require_values
from vocabulary.positions import positions_in_force
from vocabulary.signals import FlightSignals
from vocabulary.words import ALTITUDE, COLUMNS, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED, Words


@dataclass(frozen=True)
class Takeover:
    """A flight taken over K Δ rows after its first predicted step: what it
    holds at its start from the first K rows of its closed-loop sentence (its given rows). ``words``: the last word of
    each column said in them, which the executor hears again at the start, and ``positions`` their positions in force
    (`vocabulary.positions`); ``grammar``: the words in force after them, as the closed-loop reading had them;
    ``go_arounds``: the go-arounds said in them."""

    given: int
    words: np.ndarray           # [4] int64
    positions: np.ndarray       # [4] float64, NaN in the runway column (no band)
    grammar: InForce
    go_arounds: int


def in_force_after(sentence: ClosedLoopSentence, given: int, words: Words, geometry: AirportGeometry) -> InForce:
    """The grammar's words in force after the first K = ``given`` (≥ 1) rows of ``sentence`` (rule 3 with no reach: the
    closed-loop reading checked each target's reach when it said it). Refused by name unless K is within the sentence's
    said rows but its last."""
    if not 1 <= given < len(sentence.rows.grid):
        raise ValueError(f"a takeover {given} Δ rows after the first predicted step is not within the sentence's "
                         f"{len(sentence.rows.grid)} said rows")
    in_force = None
    for row, position in zip(sentence.rows.grid[:given].astype(np.int64), sentence.rows.positions[:given, ALTITUDE]):
        in_force = apply(in_force, row, words, len(geometry.candidates), float(position))
    return in_force


def takeover_of(sentence: ClosedLoopSentence, given: int, words: Words, geometry: AirportGeometry) -> Takeover:
    """The `Takeover` of a flight started ``given`` (K ≥ 1) Δ rows after its first predicted step, from its closed-loop
    ``sentence``: the grammar applied to its first K rows (`in_force_after`). Refused by name: K not within the
    sentence's said rows but its
    last (the start is a said row), and a go-around in force at the start (such a flight is not taken over)."""
    in_force = in_force_after(sentence, given, words, geometry)
    if in_force.go_around:
        raise ValueError(f"a go-around is in force {given} Δ rows after the first predicted step: the flight is not "
                         f"taken over (multi-aircraft control D232)")
    said = sentence.rows.grid[:given].astype(np.int64)
    last = np.array([column[column != UNCHANGED][-1] for column in said.T], dtype=np.int64)
    placed = positions_in_force(said, sentence.rows.positions[:given])[-1]
    return Takeover(given, last, placed, in_force, int(np.count_nonzero(said[:, RUNWAY] == RUNWAY_GO_AROUND)))


#: Why a flight is not taken over K Δ rows after its first predicted step (`Start.not_taken_over`), in the order
#: `Start.moved` and its `Loop` refuse them: its labelled sentence ends at or before the start (no time is left to fly),
#: its closed-loop sentence's said rows end at or before the start (the start is a said row), a go-around is in force at
#: the start, or its given rows said more go-arounds than the most the loop starts with.
NO_TIME_LEFT, SAID_ROWS_END, GO_AROUND_IN_FORCE = "no_time_left", "said_rows_end", "go_around_in_force"
GO_AROUNDS_BEYOND_MOST = "go_arounds_beyond_most"
NOT_TAKEN_OVER = (NO_TIME_LEFT, SAID_ROWS_END, GO_AROUND_IN_FORCE, GO_AROUNDS_BEYOND_MOST)


class RowRefused(ValueError):
    """A flight's row that the grammar refuses (``reason`` the grammar's, or a word outside its column): the caller
    masks it."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def start_row(row_interval_s: float) -> int:
    """The first predicted step's Δ row: the prior's observation (16 s) after the sentence's first Δ row."""
    return int(round(OBSERVATION_S / row_interval_s))


def state_rows(state: Kinematics) -> np.ndarray:
    """Every flight's state as `STATE_COLUMNS` rows ``[B, 6]`` (``[B, K, 6]`` for ``[B, K]`` fields): position in the
    airport frame, MSL height, track, ground speed, vertical rate."""
    speed, gamma = state.speed_mps.cpu().numpy(), state.gamma_rad.cpu().numpy()
    return np.stack([state.e_m.cpu().numpy(), state.n_m.cpu().numpy(), state.height_m.cpu().numpy(),
                     compass_track(state.track_deg.cpu().numpy()), state.ground_speed_mps.cpu().numpy(),
                     speed * np.sin(gamma)], axis=-1).astype(np.float64)


class Loop:
    """Flights flown from their first predicted step a Δ row at a time (module docstring): ``inputs`` their state and
    physical context there, ``geometries`` their airports', ``typecodes`` their airframes flown (`replay.flown_typecode`: the judge's
    evaluation of a landing), ``time_limits_s`` their time
    limits before the go-arounds, ``most_go_arounds`` the go-arounds the time reserve covers (the bound itself is the
    speaker's grammar mask; a flight taken over after more is refused).
    A caller reads the states of the rows flown and which flights are done (`step`), and why a flight ended from the
    judge's outcome (`outcome`; the loop has no ``timed_out()``: the time limit is a function of the observed
    landing time). ``executor`` is public: a caller reads its end cycle (``done_cycle``), its flown record (``flown()``)
    and the aero parameters (``inputs.aero_params``)."""

    def __init__(self, inputs: FlightInputs, geometries: Sequence[AirportGeometry], typecodes: Sequence[str],
                 time_limits_s: Sequence[float], params: ExecutorParams, words: Words, *,
                 interval_s: float, most_go_arounds: int, device: torch.device, join_ticks: Sequence[int] | None = None,
                 takeovers: Sequence[Takeover | None] | None = None, variation: Variation | None = None,
                 winds: FlightWinds | None = None) -> None:
        """``join_ticks``: each flight's join tick (module docstring), every flight's 0 when not given.
        ``takeovers``: each flight's `Takeover` (None: a flight not taken over, K = 0; every flight when not given). A
        flight taken over K rows after its first predicted step starts K steps after its join tick, with the takeover's
        words in force (`Spoken`'s seed), grammar and go-arounds. ``variation``: each flight's executor draw
        (`executor.variation`; None: every flight the spec's values). ``winds``: each flight's wind and the UTC time of
        its own cycle 0, its start (`executor.in_wind`), exactly under an air-referenced spec."""
        if most_go_arounds < 0:
            raise ValueError("the most go-arounds of a flight is negative")
        f64 = torch.float64
        self.params, self.words, self.interval_s = params, words, interval_s
        self.geometries = list(geometries)
        self.typecodes = list(typecodes)
        if len(self.typecodes) != len(self.geometries):
            raise ValueError(f"{len(self.typecodes)} typecodes for {len(self.geometries)} flights")
        self.most_go_arounds = most_go_arounds
        self.step_cycles = int(round(interval_s / params.cycle_s))
        self.row_cycles = int(round(words.spec.step_s / params.cycle_s))      # the cycles of one 2 s row
        if self.step_cycles % self.row_cycles:
            raise ValueError(f"a row interval of {interval_s:g} s is no whole number of {words.spec.step_s:g} s rows")
        #: each flight's join tick: the loop's step at which it starts (module docstring)
        ticks = np.zeros(len(self.geometries), dtype=np.int64) if join_ticks is None else np.asarray(join_ticks)
        if ticks.shape != (len(self.geometries),) or ticks.dtype.kind not in "iu" or (ticks < 0).any():
            raise ValueError(f"a join tick is a whole number >= 0 for each of the {len(self.geometries)} flights, got "
                             f"{join_ticks!r}")
        self.join_ticks = ticks.astype(np.int64)
        taken = [None] * len(self.geometries) if takeovers is None else list(takeovers)
        if len(taken) != len(self.geometries):
            raise ValueError(f"{len(taken)} takeovers for {len(self.geometries)} flights")
        #: each flight's given rows K: the steps from its join tick to its start
        self.given = np.array([0 if t is None else t.given for t in taken], dtype=np.int64)
        go_arounds = np.array([0 if t is None else t.go_arounds for t in taken], dtype=np.int64)
        if (go_arounds > most_go_arounds).any():
            raise ValueError(f"flight(s) {np.flatnonzero(go_arounds > most_go_arounds).tolist()} were taken over after "
                             f"more go-arounds than the most {most_go_arounds}")
        seed = np.full((len(taken), len(COLUMNS)), UNCHANGED, dtype=np.int64)
        seed_positions = np.full((len(taken), len(COLUMNS)), np.nan)
        for f, t in enumerate(taken):
            if t is not None:
                seed[f], seed_positions[f] = t.words, t.positions
        starts = self.join_ticks + self.given
        self.executor = Executor(
            inputs, Runways.of(self.geometries, words.spec, dtype=f64, device=device),
            AirportCharts.of(self.geometries, dtype=f64, device=device),
            params, words, step_s=interval_s,
            time_limit_s=torch.tensor(list(time_limits_s), dtype=f64, device=device),
            start_cycle=torch.as_tensor(starts * self.step_cycles, device=device),
            reserve_s=GO_AROUND_EXTRA_S * most_go_arounds, variation=variation, winds=winds)
        #: each flight's wind (None under a ground-referenced spec): what the masks read the wind from (W6)
        self.winds = winds
        self.spoken = Spoken(len(self.geometries), words, step_s=interval_s, device=device, start_step=starts,
                             seed=Seed(seed, seed_positions))
        self.go_arounds = go_arounds
        #: each flight's words in force by the grammar (None before its first row; a takeover's)
        self.grammar: list[InForce | None] = [None if t is None else t.grammar for t in taken]
        self.steps = 0
        self._outcomes: dict[int, Outcome] = {}

    def started(self) -> np.ndarray:
        """``[B]`` bool: the flights whose start the loop has reached (their first predicted step, K rows after it when
        taken over): their words of the next step are heard (module docstring)."""
        return self.join_ticks + self.given <= self.steps

    def rows(self) -> np.ndarray:
        """Every flight's state now (at the start of the next row) as `STATE_COLUMNS` rows, ``[B, 6]``."""
        return state_rows(self.executor.now())

    def step(self, words_row: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every flight's words of the next Δ row (``[B, 4]``) and their positions (``[B, 4]``, NaN where none is said;
        `vocabulary.positions`) flown for Δ seconds: the states of the 2 s rows flown (``[B, Δ / 2 s, 6]``, the last at
        the end of the row) and which flights are done. A row the grammar refuses (`RowRefused`) refuses the step by
        name, before anything changes (module docstring)."""
        row = np.asarray(words_row, dtype=np.int64)
        executor = self.executor
        if row.shape != (len(self.geometries), len(COLUMNS)):
            raise ValueError(f"a step is [{len(self.geometries)}, {len(COLUMNS)}] words, got {list(row.shape)}")
        started = self.started()                        # a flight that has not started is not heard
        flying = ~(executor.done | executor.halted).cpu().numpy() & started   # nor a done or halted flight's words
        go_around = (row[:, RUNWAY] == RUNWAY_GO_AROUND) & flying
        for f in np.flatnonzero(started):               # every started flight's row, a done or halted one's too
            try:
                require_values(row[f], self.words, len(self.geometries[f].candidates))
            except ValueError as error:
                raise RowRefused(f"flight {f} at row {self.steps}: {error}", "word outside its column") from None
        grammar = list(self.grammar)
        positions = np.asarray(positions, dtype=np.float64)
        for f in np.flatnonzero(flying):
            geometry = self.geometries[f]
            try:                                        # rule 3 reads the altitude target said, no reach (module docstring)
                grammar[f] = apply(grammar[f], row[f], self.words, len(geometry.candidates),
                                   float(positions[f, ALTITUDE]))
            except Ungrammatical as error:
                raise RowRefused(f"flight {f} at row {self.steps}: {error}", error.reason) from None
        self.spoken.say(row, positions)                   # validates the row before it changes anything
        self.grammar = grammar
        self.go_arounds += go_around
        # each flight's own sentence time: its own step, from its start (a flight not started: 0, not read)
        heard = torch.as_tensor(np.maximum(self.steps - self.join_ticks - self.given, 0) * self.interval_s,
                                dtype=torch.float64, device=executor.state.device)
        # the row's cycles in one call (each flight's sentence time its own cycle × the cycle), its 2 s rows read off
        states = executor.fly_row(self.spoken.at(heard), self.step_cycles)
        flown = state_rows(executor.rows_of(states[:, self.row_cycles - 1::self.row_cycles]))
        self.steps += 1
        self._outcomes = {}
        return flown, executor.done.cpu().numpy()

    def halt(self, flights: np.ndarray) -> None:
        """Hold ``flights`` (``[B]`` bool) from the next cycle on (`Executor.halt`): a
        halted flight is held where it is (its state, bank and laws' state kept, its recorded command repeating the
        last), hears no words, and does not become done (one done already stays done)."""
        self.executor.halt(torch.as_tensor(flights, device=self.executor.state.device))

    def copy(self, flights: Sequence[int], device: torch.device | None = None) -> Loop:
        """A loop of copies of the flights ``flights`` (repeats permitted): everything the
        loop holds of them — the executor's state and its record for the judge (`Executor.take`), the words said
        (`Spoken.take`), the grammar's words in force, the go-arounds heard, and the time limits, which stay the loop's,
        and the join ticks. Flown on with the same words, a copy flies what its original flies and gets the
        same outcome; the loop copied is unchanged. ``device``: the copy's (this loop's when not given)."""
        index = np.asarray(flights)
        if index.ndim != 1 or not len(index) or index.dtype.kind not in "iu":     # no bool mask, as `halt` takes
            raise ValueError(f"a copy takes one or more of the loop's flights by index, got {flights!r}")
        out = copy.copy(self)
        out.executor = self.executor.take(torch.as_tensor(index, device=self.executor.state.device), device)
        out.spoken = self.spoken.take(index, device)
        out.geometries = [self.geometries[i] for i in index]
        out.typecodes = [self.typecodes[i] for i in index]
        out.go_arounds = self.go_arounds[index].copy()
        out.join_ticks = self.join_ticks[index].copy()
        out.given = self.given[index].copy()
        out.grammar = [self.grammar[i] for i in index]          # InForce is frozen: shared, never changed in place
        out.winds = None if self.winds is None else self.winds.take(index)
        out._outcomes = {}
        return out

    @staticmethod
    def together(parts: Sequence[tuple[Loop, Sequence[int], int]], device: torch.device) -> Loop:
        """Flights of several loops flown on as one loop, on ``device``: ``parts`` each a
        loop, its flights (repeats permitted) and the steps its clock moves later by, its join ticks with it (below 0:
        its first steps, before any of its flights joined, are left out), so that every part is at one step. Each
        flight keeps what `copy` keeps (`Executor.together`, `Spoken.together`) and its own clock: flown on with the
        same words, it flies what its original flies."""
        steps = {loop.steps + shift for loop, _, shift in parts}
        if len(steps) != 1:
            raise ValueError(f"the parts' clocks, moved, are at the steps {sorted(steps)}, not one")
        index = [np.asarray(flights, dtype=np.int64) for _, flights, _ in parts]
        out = copy.copy(parts[0][0])
        out.executor = Executor.together([(loop.executor, torch.as_tensor(i), shift * loop.step_cycles)
                                          for (loop, _, shift), i in zip(parts, index)], device)
        out.spoken = Spoken.together([(loop.spoken, i, shift) for (loop, _, shift), i in zip(parts, index)], device)
        out.geometries = [loop.geometries[f] for (loop, _, _), i in zip(parts, index) for f in i]
        out.typecodes = [loop.typecodes[f] for (loop, _, _), i in zip(parts, index) for f in i]
        out.go_arounds = np.concatenate([loop.go_arounds[i] for (loop, _, _), i in zip(parts, index)])
        out.join_ticks = np.concatenate([loop.join_ticks[i] + shift for (loop, _, shift), i in zip(parts, index)])
        out.given = np.concatenate([loop.given[i] for (loop, _, _), i in zip(parts, index)])
        out.grammar = [loop.grammar[f] for (loop, _, _), i in zip(parts, index) for f in i]
        out.winds = None if parts[0][0].winds is None else FlightWinds(
            [loop.winds.fields[f] for (loop, _, _), i in zip(parts, index) for f in i],
            np.concatenate([loop.winds.start_utc_s[i] for (loop, _, _), i in zip(parts, index)]))
        out.steps = steps.pop()
        out._outcomes = {}
        return out

    def approach_window(self, flight: int) -> ApproachWindow:
        """Flight ``flight``'s approach-speed window (`ApproachWindow`): its flown type's at the mass the executor
        flies it at — its start state's, which does not change in flight."""
        return ApproachWindow.of(self.typecodes[flight], float(self.executor.inputs.initial_state[flight, MASS]))

    def outcome(self, flight: int) -> Outcome:
        """Flight ``flight``'s outcome, read by the judge off what the executor recorded (`judge.outcome_of`); refused for a
        flight not done (a halted flight is never done)."""
        if not bool(self.executor.done[flight]):
            raise ValueError(f"flight {flight} is not done: it has no outcome yet")
        if flight not in self._outcomes:           # the flight's own record alone, never the batch's
            self._outcomes[flight] = outcome_of(self.executor.take([flight]).flown(), 0, self.geometries[flight],
                                                self.words.spec, self.typecodes[flight],
                                                flown_wind=FlownWind.of(self.winds, flight))
        return self._outcomes[flight]


def require_startable(instructions: Path, split: str, interval_s: float, sentences: Mapping[int, ClosedLoopSentence],
                      signals: Mapping[int, FlightSignals], geometries: Mapping[str, AirportGeometry],
                      params: ExecutorParams, words: Words) -> list[FlightSignals]:
    """The start's refusals (module docstring), for every caller that starts stored closed-loop sentences — `start`, and
    the Training export and the live executor (`campaign.training_flights`): every sentence starts at Δ's first
    predicted step, the artefact's closed-loop sentences of ``split`` at Δ were flown by the parameters ``params``, and
    each sentence's observed rows are its flight's stored signals there (``signals``: the split's, by their place in it;
    ``geometries``: the artefact's candidates), by the start rule. The flights of ``sentences`` (keyed by their
    place in the split's signals), in the order of their keys."""
    require_flown_by(instructions, split, interval_s, params)
    return startable_flights(split, interval_s, sentences, signals, geometries, params, words)


def require_flown_by(instructions: Path, split: str, interval_s: float, params: ExecutorParams) -> None:
    """The artefact's closed-loop sentences of ``split`` at Δ ``interval_s`` were flown by the executor parameters
    ``params`` (`require_startable`)."""
    path = closed_loop_path(instructions, split, interval_s)
    with np.load(path) as data:
        schema, flown_by = str(data["schema"]), str(data["executor_params_sha256"])
    if schema != CLOSED_LOOP_SCHEMA:
        raise ValueError(f"{path} is not a {CLOSED_LOOP_SCHEMA} file")
    if flown_by != params_sha256(params):
        raise ValueError(f"the {split} closed-loop sentences at {interval_s:g} s were flown by executor parameters "
                         f"{flown_by[:12]}, not {params_sha256(params)[:12]}")


def startable_flights(split: str, interval_s: float, sentences: Mapping[int, ClosedLoopSentence],
                      signals: Mapping[int, FlightSignals], geometries: Mapping[str, AirportGeometry],
                      params: ExecutorParams, words: Words) -> list[FlightSignals]:
    """`require_startable`'s refusals of the sentences themselves (the file's are `require_flown_by`): every sentence
    starts at Δ's first predicted step and its observed rows are its flight's stored signals there. The flights of
    ``sentences``, in the order of their keys; reads no file."""
    if not sentences:
        raise ValueError("no sentence to start")
    first = start_row(interval_s)
    every = interval_rows(interval_s, words.spec.step_s)
    order = sorted(sentences)
    if any(sentences[i].rows.start != first for i in order):
        raise ValueError(f"a sentence does not start at row {first} of {interval_s:g} s")
    flights = [signals[i] for i in order]
    for i, flight in zip(order, flights):
        rows = sentences[i].rows.first_row + np.arange(first * every)
        observed = observed_rows(flight, rows, params.start_rule, geometries[flight.airport])
        if not np.array_equal(sentences[i].rows.states[: first * every], observed):
            raise ValueError(f"the sentence of {split} flight {i} is not {flight.dataset_id}'s: its observed rows differ")
    return flights


class Start:
    """The start opened once: for the artefact ``instructions``, its split ``split``,
    the row interval Δ ``interval_s`` and the executor spec in the directory ``executor``, everything every start of
    those reads, read here once — the opened spec (`replay.open_spec`: no check of the code), the
    refusal of a closed-loop file not flown by it (`require_flown_by`), the candidates, the split's signals by their
    place in it, and the labelled sentences' lengths. `moved` starts flights with only their own work: each flight is
    rebuilt from the harvest the first time it is started (`flights.rebuild_series`, the arrival records read then) and
    its series kept until `release` (about 34 KB a flight pickled on the artefact v12, so the train split's 44,703
    flights at most about 1.5 GB; a caller bounds them by releasing them, e.g. a post-training round's), so a flight
    started again — the second pass of a window — reads no file. A
    flight's first start still reads its airport's arrival and tracks manifests (`rebuild_series`: about 1.7 s for 64
    flights of five airports on v12, against about 170 s for a speaking batch of 64 windows).
    Opened before a process forks, it serves the forked processes. `start_moved` and `start` open one and call it once:
    the readable form, and the reference `moved` is checked against bit for bit.

    ``another_executor`` (a portability read, the user 2026-11-19: the labels of one executor flown by another): the
    closed-loop sentences may have been flown by another executor spec than ``executor``, and `require_flown_by` is not
    asked. A start reads only their rows and words, never their flown states. ``places``: None (the default), every
    flight of the split; else the flights at these places alone (a reader of one window, `Start.signals`)."""

    def __init__(self, instructions: Path, split: str, interval_s: float, executor: Path, *,
                 another_executor: bool = False, places: Collection[int] | None = None) -> None:
        self.instructions, self.split, self.interval_s = instructions, split, interval_s
        self.params, _, self.words = replay.open_spec(executor, instructions)
        if not another_executor:
            require_flown_by(instructions, split, interval_s, self.params)
        self.geometries = load_candidates(instructions)
        #: the artefact's wind fields (none under a ground-referenced spec)
        self.winds = load_winds(instructions, self.words.spec)
        #: each airport's field made calm, when a start asks for no wind (`flight_winds`), made once an airport
        self._calm: dict[str, WindField] = {}
        #: the split's signals by their place in it: every flight, or those at ``places`` alone (a held scene's,
        #: `traffic_windows.scene.Held`; a flight elsewhere is not started)
        self.signals: dict[int, FlightSignals] = (dict(enumerate(load_signals(instructions, split))) if places is None
                                                  else load_signals_at(instructions, split, places))
        labelled = load_sentences(instructions, split, self.words.spec, ("signal_index", "offsets"))
        self.lengths = dict(zip(labelled["signal_index"].tolist(), np.diff(labelled["offsets"]).tolist()))
        self.series: dict[int, FlightSeries] = {}     # each flight's rebuilt series, by its place in the split

    def flight_winds(self, flights: Sequence[FlightSignals], anchors: Sequence[int], *, calm: bool = False
                     ) -> FlightWinds | None:
        """The wind of ``flights`` (their stored signals) started at their 2 s rows ``anchors``: each its airport's
        field and the UTC time of its start row, its own cycle 0 (`executor.in_wind`); None under a ground-referenced
        artefact. ``calm``: each field made calm (`WindField.calm`: the Solve view's wind switch off, the executor and
        the masks given no wind; False, the default: the field)."""
        fields = [self.winds.of(f.airport) for f in flights]
        if all(f is None for f in fields):
            return None
        if calm:
            fields = [self._calm_field(field) for field in fields]
        return FlightWinds(fields, np.array([parse_utc(f.entry_time_utc).timestamp() + float(f.time_s[a])
                                             for f, a in zip(flights, anchors)]))

    def _calm_field(self, field: WindField) -> WindField:
        """``field`` made calm, once an airport."""
        if field.airport not in self._calm:
            self._calm[field.airport] = field.calm()
        return self._calm[field.airport]

    def release(self) -> None:
        """Forget the series kept: a flight started after it is rebuilt again (the same series)."""
        self.series.clear()

    def start_row_of(self, sentence: ClosedLoopSentence, given: int) -> int:
        """The 2 s row of a flight's start: its first predicted step, ``given`` (K) Δ rows after it when taken over."""
        every = interval_rows(self.interval_s, self.words.spec.step_s)
        return sentence.rows.first_row + (start_row(self.interval_s) + given) * every

    def time_limit_s(self, index: int, sentence: ClosedLoopSentence, given: int) -> float:
        """The time limit before its go-arounds of the flight at ``index`` of the split's signals, with its closed-loop
        ``sentence``, taken over ``given`` (K) Δ rows after its first predicted step (K 0: not taken over), counted from
        where the executor starts it: the limit from its first predicted step (`replay.time_limit_s`) less the K given
        rows' time. Every flight has one measure, however late it is taken over; with a timeout factor ≥ 1 the limit
        is never less than the observed time left after the takeover × the factor."""
        first, start = self.start_row_of(sentence, 0), self.start_row_of(sentence, given)
        return replay.time_limit_s(int(self.lengths[index]), start, self.params, self.words.spec.step_s,
                                   given_rows=start - first)

    def not_taken_over(self, index: int, sentence: ClosedLoopSentence, given: int, *, most_go_arounds: int
                       ) -> str | None:
        """Why the flight at ``index`` of the split's signals, with its closed-loop ``sentence``, is not taken over
        ``given`` (K ≥ 1) Δ rows after its first predicted step (`NOT_TAKEN_OVER`, in that order), or None: the
        refusals of `moved` and of its `Loop` (``most_go_arounds``) for that flight, asked before them."""
        if self.start_row_of(sentence, given) >= self.lengths[index]:
            return NO_TIME_LEFT
        if given >= len(sentence.rows.grid):
            return SAID_ROWS_END
        geometry = self.geometries[self.signals[index].airport]
        if in_force_after(sentence, given, self.words, geometry).go_around:
            return GO_AROUND_IN_FORCE
        said = np.count_nonzero(sentence.rows.grid[:given, RUNWAY] == RUNWAY_GO_AROUND)
        return GO_AROUNDS_BEYOND_MOST if said > most_go_arounds else None

    def series_of(self, order: Sequence[int]) -> list[FlightSeries]:
        """The series of the flights at ``order`` (places in the split's signals), each rebuilt the first time it is
        asked for and kept until `release`."""
        new = [i for i in order if i not in self.series]
        if new:
            self.series.update(zip(new, rebuild_series(self.instructions, [self.signals[i] for i in new])))
        return [self.series[i] for i in order]

    def moved(self, sentences: Mapping[int, ClosedLoopSentence], moves: Mapping[int, Move], *, most_go_arounds: int,
              device: torch.device, join_ticks: Mapping[int, int] | None = None, given: Mapping[int, int] | None = None,
              variation: VariationSetting | None = None, calm_wind: bool = False
              ) -> tuple[Loop, list[int], dict[int, np.ndarray]]:
        """`start_moved` of ``sentences`` and ``moves`` (keyed by their place in the split's signals) on what this start
        holds: the loop, the order, and each flight's moved observed rows before its start (its first predicted step,
        K Δ rows after it when taken over). ``join_ticks``: each flight's join tick by the same keys (module docstring),
        every flight's 0 when not given. ``given``: each flight's given rows K by the same keys (module
        docstring; a K of 0: not taken over), every flight's 0 when not given; a flight taken over is not moved
        (refused by name: its given rows are its closed-loop sentence's). ``variation``: the campaign's executor
        variation (each flight drawn by its dataset id under the setting's seed and floor; None: the spec's values).
        ``calm_wind``: the flights flown with no wind (`flight_winds`; False, the default: in the artefact's field)."""
        if set(moves) != set(sentences):
            raise ValueError(f"a move for each flight: moves for {sorted(moves)[:5]}, "
                             f"sentences of {sorted(sentences)[:5]}")
        if join_ticks is not None and set(join_ticks) != set(sentences):
            raise ValueError(f"a join tick for each flight: join ticks for {sorted(join_ticks)[:5]}, "
                             f"sentences of {sorted(sentences)[:5]}")
        if given is not None and set(given) != set(sentences):
            raise ValueError(f"given rows for each flight: given rows for {sorted(given)[:5]}, "
                             f"sentences of {sorted(sentences)[:5]}")
        params, words, interval_s = self.params, self.words, self.interval_s
        if variation is not None:
            params = variation.params(params)
        first = start_row(interval_s)
        every = interval_rows(interval_s, words.spec.step_s)
        order = sorted(sentences)
        flights = startable_flights(self.split, interval_s, sentences, self.signals, self.geometries, params, words)
        series = self.series_of(order)
        groups = [replay.group_of(item) for item in series]
        unflown = [f.dataset_id for f, g in zip(flights, groups) if g not in (replay.OWN, replay.STAND_IN)]
        if unflown:
            raise ValueError(f"{len(unflown)} flight(s) have no aircraft to fly, e.g. {unflown[:3]}")
        k = {i: 0 if given is None else int(given[i]) for i in order}
        if any(k[i] and moves[i] != NO_MOVE for i in order):     # the given rows' heights are the stored sentence's
            raise ValueError("a flight taken over is not moved (multi-aircraft control D232: its given rows are its "
                             "closed-loop sentence's)")
        anchors = [self.start_row_of(sentences[i], k[i]) for i in order]
        late = [i for i, anchor in zip(order, anchors) if k[i] and anchor >= self.lengths[i]]
        if late:
            raise ValueError(f"flight(s) {late[:5]} taken over at or after the end of their labelled sentences: no time "
                             f"is left to fly")
        airports = [self.geometries[f.airport] for f in flights]
        takeovers = [takeover_of(sentences[i], k[i], words, airport) if k[i] else None
                     for i, airport in zip(order, airports)]
        moved = [moved_signals(flight, anchor, moves[i]) for i, flight, anchor in zip(order, flights, anchors)]
        observed = {i: observed_rows(flight, sentences[i].rows.first_row + np.arange((first + k[i]) * every),
                                     params.start_rule, airport)
                    for i, flight, airport in zip(order, moved, airports)}
        loop = Loop(flight_inputs(series, moved, anchors, airports, params.start_rule, device=device,
                                  airframe=params.airframe), airports,
                    [replay.flown_typecode(s) for s in series],
                    [self.time_limit_s(i, sentences[i], k[i]) for i in order],
                    params, words, interval_s=interval_s, most_go_arounds=most_go_arounds, device=device,
                    join_ticks=None if join_ticks is None else [join_ticks[i] for i in order],
                    takeovers=None if given is None else takeovers,
                    winds=self.flight_winds(flights, anchors, calm=calm_wind),
                    variation=None if variation is None else variation.of_keys([f.dataset_id for f in flights]))
        return loop, order, observed


def start(instructions: Path, split: str, interval_s: float, sentences: Mapping[int, ClosedLoopSentence],
          executor: Path, *, most_go_arounds: int, device: torch.device) -> tuple[Loop, list[int]]:
    """The loop of the flights of ``sentences`` (keyed by their place in the artefact's ``split`` signals, as the reader
    gives them), in the order of their keys, and that order (module docstring), flown by the executor spec in the
    directory ``executor``. Refused unless the spec opens for this artefact (`replay.open_spec`) and the sentences
    may be started (`require_startable`)."""
    loop, order, _ = start_moved(instructions, split, interval_s, sentences, executor, {i: NO_MOVE for i in sentences},
                                 most_go_arounds=most_go_arounds, device=device)
    return loop, order


def start_moved(instructions: Path, split: str, interval_s: float, sentences: Mapping[int, ClosedLoopSentence],
                executor: Path, moves: Mapping[int, Move], *, most_go_arounds: int, device: torch.device,
                variation: VariationSetting | None = None) -> tuple[Loop, list[int], dict[int, np.ndarray]]:
    """`start` with each flight's start moved: ``moves`` its `Move` by the same keys as ``sentences``. Each
    flight is checked against its stored signals before it is moved (`require_startable`); its observed rows to the
    first predicted step are moved (`moved_signals`), and the start rule gives its state from them; its time limit is its
    own. Returns the loop, the order, and each flight's moved observed rows before its first predicted step
    (`STATE_COLUMNS`, as a closed-loop sentence stores them: a speaker reads them). `NO_MOVE` is `start` bit for bit.
    ``variation``: a campaign's executor variation (`Start.moved`; None: the spec's values)."""
    return Start(instructions, split, interval_s, executor).moved(sentences, moves, most_go_arounds=most_go_arounds,
                                                                  device=device, variation=variation)
