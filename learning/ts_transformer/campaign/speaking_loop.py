"""One step of the closed loop: the prior draws one instruction step (Δ row) of each flight, the executor flies it.
Free generation (`prior_free_generation`) and the post-training's traffic-window loop share this module, so neither
holds a copy of it.

A `SpeakingLoop` holds a batch of flights started at their first predicted step (the first generated step i_0)
through the start of a closed loop (`autopilot.start`; the most go-arounds of a flight is the loop's). The rows before
the first predicted step are the flight's observed history as the start gives it back (`start.start_moved`'s: a moved
start's moved rows; with `NO_MOVE`, the rows of the labelled instruction sequence, the closed-loop sentence), each
encoded by `observe` one at a time, as the speaker reads them. Of the closed-loop sentence the loop reads only its
first row, its first predicted step and the given rows of an aircraft taken over (below): its rows alone, none of the
fields that read later rows. From the first predicted step on, `step` draws one instruction: the inputs from the states
the executor flew, through the prior's one function of a loop's row (`prior.loop.LoopRows`); the speaker under its
feasibility masks, the bound of go-arounds ("go-around" forbidden after a flight's last) and the caller's masks, with
the caller's random numbers and input of the added modules. The loop flies the row for Δ seconds. A flight ends when
the executor is done with it (its crossing, its time limit, or the dynamics), or when the caller ends it (`end`: a loss
of separation); an ended flight is halted and keeps, as its inputs, the finite state of the row it ended in: the
speaker still draws its rows (a batch is drawn together), which are not part of its instruction sequence. Its outcome is
the landing judge's (`Loop.outcome`). This module imports nothing else of `autopilot/` (`tests/test_architecture.py`).

**Join ticks.** The flights of the loop may join it at their own ticks (the start's `Loop.join_ticks`, read from the
loop: one definition): at tick t a flight is absent before its join tick j, observed from it to its first predicted
step (its own rows 0 … s − 1, the start's observed rows), then drawn while it is flown. `step` advances one tick for
every flight, each by its own clock (the speaker's row of several roles, `Speaker.say`; the executor's step once the
loop's clock reaches tick s, where a flight of join tick 0 starts); `observe` is the phase of a loop whose join ticks
are all 0. Each flight's records, words, states and sentence are of its own rows from its row 0 (`sentences`, `said`,
`states`, `generated`). With every join tick 0 the loop is the loop without join ticks, bit for bit.

**Given rows.** A flight that the start took over K rows after its first predicted step (an aircraft airborne at t0;
the start's `Loop.given`, read from the loop) has the role `GIVEN` between observed and drawn, for its own rows
s … s + K − 1: the speaker encodes its row with its record's state there (the start's observed rows reach its start)
and hears its labelled instructions of the row;
nothing is drawn or flown, and `step` gives `UNCHANGED` for it.
Its sentence holds its given rows: `said` and `generated` begin with the K given words (a given row's go-around and
word probabilities NaN, nothing permitted, blocked or on the final: no distribution was drawn), `states` with its
record's states there, `sentences` marks them given (no loss reads them), `permitted` holds its drawn rows only. A loop
with given rows steps every tick from tick 0, as a loop with join ticks does. With every K 0 the loop is the loop
without given rows, bit for bit.

**Rows that leave.** A join (`together`) keeps in the speaker and the executor only the flights still flown. A flight no
longer flown leaves them: nothing draws or flies it after. The loop keeps what is read of it later as a `Left` record:
its outcome, its states, its sentence's inputs and its permitted words. Each flight keeps its place in ``order``, so a
caller reads a flight that left as it reads one still held (`said`, `states`, `outcome`, `sentences`, `permitted`,
`generated`). A copy (`copy`) keeps each flight as it is: held or left.

Design: vocabulary.md §6 (D32, D51, D67, D69, D80, D82, D90, D97); prior.md §2, §4, §7 (D60, D68, D72, D96, D106);
post_training.md §2 (D93, D94); multi_control.md §6.3, §6.5 (D150, D182, D188, D190, D193, D232).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from traffic_scene.grid import interval_rows
from landing_judge import TIMEOUT, Outcome
from ts_transformer.autopilot.start import Loop
from vocabulary.airport import AirportGeometry
from labeller.artefact import STATE_COLUMNS, ClosedLoopSentence
from vocabulary.grammar import column_words
from vocabulary.words import COLUMNS, EVERY_COLUMN, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED, Words
from ts_transformer.prior.batch import POSITION_COLUMNS, RowTensors, SentenceRows
from ts_transformer.prior.cache import COPIED
from ts_transformer.prior.loop import LoopRows
from ts_transformer.prior.inputs import row0_utc_s
from ts_transformer.prior.model import Prior
from vocabulary.masks.procedure import Final
from vocabulary.masks.contracts import DEFAULT_CONTRACT, MaskContract, Rule
from vocabulary.masks.procedure import ProcedureMasks, ProcedureRules
from vocabulary.masks.speed import (ceiling_binds, speed_ceiling_checks, speed_floor_checks, target_bounds,
                                    with_silent_rows)
from labeller.air import AirportWinds
from ts_transformer.prior.speaker import (ABSENT, GIVEN, OBSERVED, SAID, ColumnMasks, Given, Permitted, Reach, Speaker,
                                         go_around_bound)

#: The predicted rows the speaker's cache has room for at first (it grows as the flights need, `cache.Past.grown`; the
#: loop's time limit is not the speaker's to read).
FIRST_ROWS = 128


def flight_numbers(seed: int, sample: int, index: int) -> np.random.Generator:
    """A flight's own source of random numbers in free generation (the uniform numbers of the inverse-transform draw):
    from the seed, the sample and its place in the split's signals — the same whatever flights share its batch."""
    return np.random.default_rng([seed, sample, index])


@dataclass
class Generated:
    """One flight's instruction sequence: the words drawn from its first predicted step to the row it ended in, its
    states on the 2 s rows from its row 0 (observed before the first predicted step, flown from it; the layout of the
    closed-loop artefact), and the landing judge's outcome. A taken-over flight's first ``given`` words and states are
    its given rows' (module docstring)."""

    index: int                         # the flight's place in the split's signals
    given: int                         # the given rows from the first predicted step (0: not taken over)
    words: np.ndarray                  # [M, 4]
    positions: np.ndarray              # [M, 4] the positions said (`Speaker.positions_row`), NaN none
    #: [rows, 6] `STATE_COLUMNS` on the 2 s rows from row 0, to the first row at or after the cycle the executor was
    #: done in
    states: np.ndarray
    outcome: str
    crossing: dict[str, Any] | None
    timed_out: bool
    go_arounds: int
    #: [M, 4]: the probability of each word said, in the distribution it was drawn from (the masks and the temperature
    #: applied: `Speaker.drawn_probability`); NaN in a given row (nothing was drawn)
    word_probability: np.ndarray
    #: [M, 6]: the log-probabilities as drawn of each position column's "said", then of each one's position
    #: (`Speaker.drawn_position_log_p`); NaN in a given row
    position_log_p: np.ndarray
    #: [M]: the altitude position's mixture mass outside [L, U] (`Speaker.truncated_mass`), NaN where no new altitude
    #: position was drawn
    truncated_mass: np.ndarray
    go_around_probability: np.ndarray  # [M]: of "go-around" in the distribution each runway word was drawn from
    go_around_permitted: np.ndarray    # [M] bool: the masks permitted "go-around" (G false, the bound not met)
    #: [M] bool: inside the region of the runway in force (the FAF and the LPV cone) under which the row's runway word
    #: was drawn
    on_final: np.ndarray
    #: by column the procedure masks rule (`ProcedureMasks.columns`): [M, words] bool, the classes they blocked at each
    #: row (`Speaker.procedure_blocked`)
    blocked: dict[int, np.ndarray]


@dataclass(frozen=True)
class Left:
    """What a loop keeps of a flight that has left its speaker and executor (module docstring). The flight is no
    longer flown, so these records do not change."""

    outcome: Outcome | None            # the judge's; None: the caller ended the flight (`SpeakingLoop.end`)
    states: np.ndarray                 # `SpeakingLoop.states`
    inputs: dict[str, np.ndarray]      # the inputs of its sentence's rows, by `SentenceRows` field (`_own_inputs`)
    permitted: Permitted               # `SpeakingLoop.permitted`


class SpeakingLoop:
    """The closed loop of the flights ``order`` of ``loop`` (module docstring). ``sentences``, ``observed`` (each
    flight's observed rows before its first predicted step as the start gave them back, `STATE_COLUMNS`) and
    ``flights`` (their records in the split's signals: airport, entry time, key) by their place in the signals;
    ``finals`` each airport's (the procedure masks); ``attention``: how its copies read the front of the speaker's cache
    they hold once (`Speaker`); ``cache``: whether the speaker keeps the cache of the time attention (`Speaker`; False
    only for the experiment that measures it: such a loop is never copied or joined); ``masks``: the mask contract it
    applies (`vocabulary.masks.contracts`): the procedure masks' rules, their T from the loop's Δ (`ProcedureRules.of`),
    the general group's speed floor here (`step`), with the bound of go-arounds always (`go_around_bound`, a
    grammar rule: the executor flies every word it is given); the separation group is the
    window loop's. ``winds``: the artefact's wind fields (`labeller.air.AirportWinds`), given exactly when ``variant`` reads the wind
    (`prior.inputs.reads_wind`): a flight's rows read the wind of its own recorded time (its signals' ``entry_time_utc``
    and its sentence's first row; design `docs/wind_air_referenced_words.md` W5). The executor is C++ and lives in
    the host's memory (`executor.executor`); the speaker stays on ``device``. ``temperature``, ``heated``: the speaker's
    (`Speaker`)."""

    def __init__(self, model: Prior, loop: Loop, order: Sequence[int], sentences: Mapping[int, ClosedLoopSentence],
                 observed: Mapping[int, np.ndarray], flights: Mapping[int, Mapping[str, Any]], geometries: Mapping[str, AirportGeometry],
                 finals: Mapping[str, Sequence[Final]], words: Words, *,
                 interval_s: float, variant: str, device: torch.device, temperature: float = 1.0,
                 heated: tuple[int, ...] = EVERY_COLUMN, attention: str = COPIED, cache: bool = True, masks: MaskContract = DEFAULT_CONTRACT,
                 winds: AirportWinds | None = None) -> None:
        self.loop, self.order, self.words = loop, list(order), words
        count = len(self.order)
        rows = [sentences[i].rows for i in self.order]                   # the rows alone are read
        self.every, self.start = interval_rows(interval_s, words.spec.step_s), rows[0].start
        if any(r.start != self.start for r in rows):
            raise ValueError("the flights of a loop start their first predicted step at one Δ row")
        self.flights = [flights[i] for i in self.order]
        self.geometries = [geometries[f["airport"]] for f in self.flights]
        self.finals = [finals[g.code] for g in self.geometries]
        #: each flight's join tick (module docstring): the start's
        self.join_ticks = loop.join_ticks.copy()
        #: each flight's given rows K (module docstring): the start's
        self.given = loop.given.copy()
        self.speaker = Speaker(model, words, self.finals,
                               capacity=int((self.join_ticks + self.given).max()) + self.start + FIRST_ROWS,
                               temperature=temperature, heated=heated, attention=attention, cache=cache,
                               rules=ProcedureRules.of(masks, interval_s),
                               reach=Reach(interval_s, loop.params.normal_accel_max_mps2,
                                           words.spec.flyable_angles_deg()))
        self.masks = masks
        #: each flight's approach-speed window (`Loop.approach_window`): its lower edge the speed floor, its upper edge
        #: the speed ceiling on the final (`step`)
        self.approach_windows = [loop.approach_window(b) for b in range(count)]
        # the inputs of a row: the prior's one function of a loop's row
        row0 = None if winds is None else np.array([
            row0_utc_s(f, sentences[i].rows.first_row, words.spec.step_s) for i, f in zip(self.order, self.flights)])
        self.rows_of = LoopRows(self.geometries, self.start, variant=variant, interval_s=interval_s,
                                step_s=words.spec.step_s, device=device, join_ticks=self.join_ticks, given=self.given,
                                winds=None if winds is None else [winds.of(g.code) for g in self.geometries],
                                row0_utc_s=row0)
        lengths = (self.start + self.given) * self.every
        wrong = [i for i, n in zip(self.order, lengths) if np.shape(observed[i]) != (n, len(STATE_COLUMNS))]
        if wrong:
            raise ValueError(f"flights {wrong[:5]}: observed rows of shape {np.shape(observed[wrong[0]])}, not the rows "
                             f"before its start (the start's, `start_moved`)")
        #: [B, (start + most K)·every, 6]: each flight's observed rows before its start, NaN past them
        self.observed = _padded([observed[i] for i in self.order], int(lengths.max()))
        #: each flight's given words (its closed-loop sentence's first K rows, module docstring); a flight not taken
        #: over reads nothing of its sentence's words
        self._given_words = [(sentences[i].rows.grid[: k].astype(np.int64), sentences[i].rows.positions[: k].copy())
                             if k else (np.zeros((0, len(COLUMNS)), dtype=np.int64), np.zeros((0, len(COLUMNS))))
                             for i, k in zip(self.order, self.given)]
        #: the tick the next `observe` or `step` reads (the Δ row of a flight of join tick 0)
        self.t = 0
        #: the flights still flown: not done by the executor, not ended by the caller
        self.alive = np.ones(count, dtype=bool)
        #: the flights the caller ended (`end`)
        self.ended = np.zeros(count, dtype=bool)
        #: the flights the speaker and the executor hold (module docstring), and the records of those that left
        self.held = np.ones(count, dtype=bool)
        self.left: dict[int, Left] = {}
        self._slot = np.arange(count)
        self.current: np.ndarray | None = None
        self.before: np.ndarray | None = None
        # each flight's records, of the rows of its sentence
        self._inputs: list[RowTensors] = []                     # every row's inputs (CPU), observed and said
        self._said: list[list[np.ndarray]] = [[] for _ in self.order]
        #: each row said or given: its positions (NaN none)
        self._positions: list[list[np.ndarray]] = [[] for _ in self.order]
        self._flown: list[list[np.ndarray]] = [[] for _ in self.order]
        self._probability: list[list[float]] = [[] for _ in self.order]
        self._word_probability: list[list[np.ndarray]] = [[] for _ in self.order]
        self._position_log_p: list[list[np.ndarray]] = [[] for _ in self.order]
        #: each row said or given: the altitude position's mixture mass outside [L, U] (`Speaker.truncated_mass`; NaN
        #: where no new altitude position was drawn)
        self._truncated: list[list[float]] = [[] for _ in self.order]
        self._permitted: list[list[bool]] = [[] for _ in self.order]
        #: each row said: ``(forced, due but not permitted)`` of the forced go-around (`Speaker.forced_row`)
        self._forced: list[list[tuple[bool, bool]]] = [[] for _ in self.order]
        self._on_final: list[list[bool]] = [[] for _ in self.order]
        self._blocked: list[list[dict[int, np.ndarray]]] = [[] for _ in self.order]

    @property
    def observing(self) -> bool:
        """Whether an observed row is still to be encoded (`observe`) before the first predicted step: the phase of a
        loop whose join ticks and given rows are all 0 (module docstring)."""
        return self.t < self.start and not self.staggered

    @property
    def staggered(self) -> bool:
        """Whether a flight joins after tick 0 or is taken over (module docstring): the loop steps every tick."""
        return bool(self.join_ticks.any() or self.given.any())

    def roles(self) -> np.ndarray:
        """``[B]`` each flight's role at the next tick (`speaker.ABSENT`, `OBSERVED`, `GIVEN` or `SAID`, by its own
        clock)."""
        own = self.t - self.join_ticks
        return np.where(own < 0, ABSENT, np.where(own < self.start, OBSERVED,
                                                  np.where(own < self.start + self.given, GIVEN, SAID)))

    def own_row(self) -> np.ndarray:
        """``[B]`` each flight's own Δ row at the next tick (negative: it has not joined)."""
        return self.t - self.join_ticks

    def joined(self) -> np.ndarray:
        """``[B]`` bool: the flights that have joined at the next tick (observed or said: not absent)."""
        return self.own_row() >= 0

    def said_now(self) -> np.ndarray:
        """``[B]`` bool: the flights said at the next tick (from their first predicted step on, after their given
        rows)."""
        return self.own_row() >= self.start + self.given

    def observe(self, extra: Any = None) -> RowTensors:
        """Encode the next observed row (its states, the 2 s row before it; row 0 has no motion inputs), with the
        caller's input of the added modules ``extra``; its inputs."""
        if not self.observing:
            raise ValueError(f"the {self.start} observed rows are encoded; the loop says its rows (`step`)")
        r = self.t * self.every
        tensors, at = self.rows_of(self.t, self.observed[:, r], self.observed[:, max(r - 1, 0)], r > 0,
                                   self.speaker.heard)
        self.speaker.observe(tensors, [at], extra)
        self._inputs.append(_on_cpu(tensors))
        self.t += 1
        if not self.observing:                  # the first predicted step reads the flown states from here on
            self.current, self.before = self.loop.rows(), self.observed[:, self.start * self.every - 1]
            for b in range(len(self.order)):
                self._flown[b].append(self.current[b])
        return tensors

    def _at(self, current: np.ndarray, previous: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each flight's state at the next tick, the 2 s row before and whether that row is its own (module docstring):
        a said flight's flown (``current``, ``previous``), an observed one's observed (row 0 has no motion inputs), an
        absent one's its observed row 0 (finite: its row is not present)."""
        own = self.own_row()
        r = np.clip(own, 0, self.start + self.given - 1) * self.every
        index = np.arange(len(self.order))
        at, before = self.observed[index, r].copy(), self.observed[index, np.maximum(r - 1, 0)].copy()
        known = (own >= 0) & (r > 0)
        said = own >= self.start + self.given
        if said.any():
            at[said], before[said], known[said] = current[said], previous[said], True
        return at, before, known

    def step(self, numbers: np.ndarray, caller: Mapping[int, np.ndarray] | None = None, extra: Any = None,
             column_masks: ColumnMasks | None = None) -> np.ndarray:
        """Draw one row of every flight and fly it (module docstring): ``numbers`` ``[B, NUMBERS_PER_ROW]`` the
        caller's uniform numbers (`Speaker.speak`), ``caller`` its masks by column (the runway column's joined with the bound of
        go-arounds), ``extra`` its input of the added modules, ``column_masks`` its masks by column
        (`speaker.ColumnMasks`, called with the speaker's rows: the flights held, in the order of `inside`; None, the
        default: none). ``[B, 4]`` the words drawn (an ended flight's too, which are not its sentence's; `UNCHANGED`
        for a flight absent or observed at the tick, or one that left). A row the grammar refuses (`start.RowRefused`) is refused
        whole: the loop is as it was. With join ticks, a tick advances every
        flight by its own clock (module docstring)."""
        if self.observing:
            raise ValueError(f"{self.start - self.t} observed rows are still to be encoded (`observe`)")
        if not self.alive.any():
            raise ValueError("every flight of the loop has ended")
        held = self.inside
        roles = self.roles()
        said_now = roles == SAID
        current, previous = self.current, self.before
        beginning = np.zeros(len(self.order), dtype=bool)
        if self.staggered:
            # the flights at their start, each from the state its executor holds it in: on copies, kept once the row is
            # (a row refused leaves the loop as it was)
            beginning = self.own_row() == self.start + self.given
            rows_now = self._each(self.loop.rows())
            last = self.observed[np.arange(len(self.order)), (self.start + self.given) * self.every - 1]
            if current is None:                              # the first tick of a loop with join ticks
                current, previous = rows_now, last.copy()
            else:
                current, previous = current.copy(), previous.copy()
            current[beginning] = rows_now[beginning]
            previous[beginning] = last[beginning]
            at_now, before_now, known = self._at(current, previous)
            known = known[held]
        else:
            at_now, before_now, known = current, previous, True
        # the speaker and the executor read and say the held flights only
        tensors, at = self.rows_of(self.t, at_now[held], before_now[held], known, self.speaker.heard)
        at = at._replace(air=self._air_motion(held, at_now))
        masks = {c: mask[held] for c, mask in (caller or {}).items()}
        # the caller's silent aircraft by position column, before the go-around bound and the speed masks join its own
        silent = {c: ~mask[:, 1:].any(axis=1) for c, mask in masks.items() if c != RUNWAY}
        bound = go_around_bound(self.speaker.go_arounds, self.words, int(self.speaker.n_candidates.max()),
                                self.loop.most_go_arounds)
        masks[RUNWAY] = bound & masks[RUNWAY] if RUNWAY in masks else bound
        floors, ceilings = np.full(len(held), np.nan), np.full(len(held), np.nan)
        # the caller's own speed mask, before the floor and the ceiling join it (rule 107 reads its silent rows)
        caller_speed = masks[SPEED] if SPEED in masks else None
        if Rule.SPEED_FLOOR in self.masks:
            floor, floors = self._speed_floor(held, said_now, at_now)
            masks[SPEED] = floor & masks[SPEED] if SPEED in masks else floor
        if Rule.SPEED_CEILING in self.masks:
            ceiling, ceilings = self._speed_ceiling(held, said_now, at_now, at)
            masks[SPEED] = with_silent_rows(ceiling, masks[SPEED]) if SPEED in masks else ceiling
        # rule 107: the speed target, a class's speed moved by its position, within the same floor and ceiling
        speed_bounds = target_bounds(floors, ceilings, caller_speed) if Rule.SPEED_TARGET in self.masks else None
        before = self.speaker.in_force            # the runway in force under which the row's runway word is drawn
        flown: list[tuple[np.ndarray, np.ndarray]] = []
        flying = self.t >= self.start                        # the executor's clock: its step 0 is tick s
        if flying and self.loop.steps != self.t - self.start:
            raise ValueError(f"the loop's executor is at its step {self.loop.steps}, not tick {self.t}'s")
        # the executor flies the row before the speaker keeps it: a row it refuses (the grammar's check) leaves the
        # speaker, the records and the loop's row as they were
        # the executor flies the classes at the positions the speaker drew (`Speaker`, Positions)
        accept = lambda said, positions: (flown.append(self.loop.step(said, positions))  # noqa: E731
                                          if flying else None)
        given_now = roles == GIVEN
        given = None
        if given_now.any():                                  # the given flights' words of the tick (module docstring)
            given = Given(np.full((len(self.order), len(COLUMNS)), UNCHANGED, dtype=np.int64),
                          np.full((len(self.order), len(COLUMNS)), np.nan))
            for b in np.flatnonzero(given_now):
                given_words, given_positions = self._given_words[b]
                k = self.own_row()[b] - self.start
                given.words[b], given.positions[b] = given_words[k], given_positions[k]
        spoken = (self.speaker.speak(tensors, at, numbers[held], masks, extra, accept=accept, column_masks=column_masks,
                                     speed_bounds=speed_bounds, silent=silent)
                  if said_now[held].all()
                  else self.speaker.say(tensors, at, roles[held], numbers[held], masks, extra, accept=accept,
                                        given=None if given is None else Given(given.words[held], given.positions[held]),
                                        column_masks=column_masks, speed_bounds=speed_bounds, silent=silent))
        words_row = np.full((len(self.order), len(COLUMNS)), UNCHANGED, dtype=spoken.dtype)
        words_row[held] = spoken
        self._inputs.append(_on_cpu(tensors))
        self.current, self.before = current, previous
        for b in np.flatnonzero(given_now & self.alive):     # a given row's records: no distribution was drawn
            self._said[b].append(given.words[b])
            self._positions[b].append(given.positions[b])
            self._probability[b].append(float("nan"))
            self._word_probability[b].append(np.full(len(COLUMNS), np.nan))
            self._position_log_p[b].append(np.full(2 * len(POSITION_COLUMNS), np.nan))
            self._truncated[b].append(float("nan"))
            self._permitted[b].append(False)
            self._forced[b].append((False, False))
            self._on_final[b].append(False)
            self._blocked[b].append({c: np.zeros(len(column_words(c, self.words, len(self.geometries[b].candidates))),
                                                  dtype=bool) for c in ProcedureMasks.columns})
        if not flying:
            self.t += 1
            self._write_starts()
            return words_row
        (rows, done), = flown
        rows, done = self._each(rows), self._each(done, fill=False)
        speaking = self.alive & said_now
        for b in np.flatnonzero(speaking):
            k = self._slot[b]                                # its place in the speaker and the executor
            final = self.finals[b][before[k].runway] if before[k] is not None else None
            self._said[b].append(words_row[b])
            self._positions[b].append(self.speaker.positions_row[k].copy())
            self._flown[b] += list(rows[b])
            self._probability[b].append(float(self.speaker.go_around_probability[-1][k]))
            self._word_probability[b].append(self.speaker.drawn_probability[-1][k].copy())
            self._position_log_p[b].append(self.speaker.drawn_position_log_p[-1][k].copy())
            self._truncated[b].append(float(self.speaker.truncated_mass[-1][k]))
            self._permitted[b].append(bool(self.speaker.go_around_permitted[-1][k]))
            self._forced[b].append((bool(self.speaker.forced_row[k, 0]), bool(self.speaker.forced_row[k, 1])))
            self._on_final[b].append(final is not None and bool(final.inside(np.array(at.e_m[k]), np.array(at.n_m[k]))))
            self._blocked[b].append({c: mask[k] for c, mask in self.speaker.procedure_blocked[-1].items()})
        self._halt(done)
        moved = (self.alive & said_now)[:, None]
        self.before = np.where(moved, rows[:, -2] if self.every > 1 else self.current, self.before)
        self.current = np.where(moved, rows[:, -1], self.current)
        self.t += 1
        self._write_starts()
        return words_row

    def _write_starts(self) -> None:
        """In a staggered loop, write the start state of each flight whose own row is now its start (its first said
        tick, after its observed and given rows): the state its executor holds it in. So its states (`states`) reach
        the loop's present tick before that tick is judged, as `observe` writes them in a loop without join ticks
        (the release reads a flight's position up to the judged time, `traffic_windows.judge.releases`)."""
        if not self.staggered:
            return
        starting = np.flatnonzero(self.own_row() == self.start + self.given)
        if starting.size:
            rows_now = self._each(self.loop.rows())
            for b in starting:
                self._flown[b].append(rows_now[b])

    def _air_motion(self, held: np.ndarray, at_now: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Under an air-referenced vocabulary, the motion the procedure masks read of each flight held (`Position.air`;
        design `docs/wind_air_referenced_words.md` W6): its horizontal true airspeed and the wind at it (east, north),
        the wind its executor flies in (`Loop.winds`) at the row's own recorded time and the flight's MSL height at the
        start of the row (``at_now``) — the time the prior's wind input reads too (W5); the airspeed the ground velocity
        less the wind. None under a ground-referenced vocabulary."""
        if self.words.spec.words_frame != "air":
            return None
        winds = self.loop.winds
        if winds is None:
            raise ValueError("an air-referenced vocabulary is flown by an air-referenced executor spec: no wind given")
        interval_s = self.every * self.words.spec.step_s
        # the own row's time: the start's (its own cycle 0) moved by the rows from the start; a flight not joined yet
        # reads its row 0's (its row is not present)
        rows = np.maximum(self.own_row()[held], 0) - (self.start + self.given[held])
        return winds.take(self._slot[held]).air_motion(
            rows * interval_s, at_now[held, STATE_COLUMNS.index("height_m")],
            at_now[held, STATE_COLUMNS.index("track_deg")], at_now[held, STATE_COLUMNS.index("ground_speed_mps")])

    def _speed_floor(self, held: np.ndarray, said_now: np.ndarray, at_now: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
        """``([held, speed words], [held])`` the speed floor, `Rule.SPEED_FLOOR`, and each flight's floor (NaN: not
        said) (`vocabulary.masks.speed` module docstring): of each flight held that says its row (``said_now``), the
        speed words at or above its floor; every word for the others. A ground-referenced vocabulary's speed word is a
        ground speed flown as the true airspeed, so the floor is the true airspeed at the flight's height at the start
        of the row (``at_now``); an air-referenced one's is an indicated airspeed, compared with the floor as published
        (`ApproachWindow.edges_mps`; design `docs/wind_air_referenced_words.md` W6)."""
        out = np.ones((len(held), len(column_words(SPEED, self.words, 1))), dtype=bool)
        air = self.words.spec.words_frame == "air"
        said = np.flatnonzero(said_now[held])                  # places in ``held`` of the flights that say the row
        floors = np.full(len(held), np.nan)
        floors[said] = [self.approach_windows[b].edges_mps(float(at_now[b, 2]), air)[0] for b in held[said]]
        out[said] = speed_floor_checks(floors[said], self.words, 1)
        return out, floors

    def _speed_ceiling(self, held: np.ndarray, said_now: np.ndarray, at_now: np.ndarray, at: Any
                       ) -> tuple[np.ndarray, np.ndarray]:
        """``([held, speed words], [held])`` the speed ceiling, `Rule.SPEED_CEILING`, and each flight's ceiling (NaN
        where it does not bind) (`vocabulary.masks.speed` module docstring): of each flight held that says its row
        (``said_now``) on the final — inside the region of its runway in force before the row, at its position ``at``
        (the speaker's, as `_on_final` reads it), out of a go-around — the speed words at or below its ceiling, in the
        words' own speed as `_speed_floor` reads the floor, and "unchanged" while its speed word in force is at or below
        it; every word for the others."""
        out = np.ones((len(held), len(column_words(SPEED, self.words, 1))), dtype=bool)
        air = self.words.spec.words_frame == "air"
        ceilings, in_force = np.full(len(held), np.nan), np.full(len(held), np.nan)
        for k, b in enumerate(held):
            before = self.speaker.in_force[k]
            if not said_now[b] or not ceiling_binds(before, self.finals[b], float(at.e_m[k]), float(at.n_m[k])):
                continue
            ceilings[k] = self.approach_windows[b].edges_mps(float(at_now[b, 2]), air)[1]
            in_force[k] = self.words.speed_mps(before.speed)
        on_final = np.flatnonzero(~np.isnan(ceilings))
        out[on_final] = speed_ceiling_checks(ceilings[on_final], in_force[on_final], self.words, 1)
        return out, ceilings

    @property
    def inside(self) -> np.ndarray:
        """The places in ``order`` of the flights the speaker and the executor hold, in their order there."""
        return np.flatnonzero(self.held)

    def _each(self, values: np.ndarray, fill: Any = np.nan) -> np.ndarray:
        """``values`` of the held flights (the speaker's or the executor's, in their order) at each flight's place in
        ``order``. A flight that left gets ``fill``."""
        out = np.full((len(self.order), *values.shape[1:]), fill, dtype=values.dtype)
        out[self.held] = values
        return out

    def end(self, flights: np.ndarray) -> None:
        """The caller ends the flights ``flights`` (``[B]`` bool) after the row drawn last (a loss of separation):
        halted as a done flight is. Its outcome is the caller's: the judge has none for a flight the
        executor is not done with (`said`, `states` give its sentence; `generated` refuses it)."""
        flights = np.asarray(flights, dtype=bool)
        self.ended |= flights & self.alive
        self._halt(flights)

    def _halt(self, flights: np.ndarray) -> None:
        # a halted flight keeps, as its inputs, the finite state of the row it ended in: the executor flies a done
        # flight on (a non-finite state is one of its ends) and the speaker still says its rows
        self.alive &= ~flights
        self.loop.halt(~self.alive[self.held])

    def permitted(self, flights: Sequence[int]) -> list[Permitted]:
        """The speaker's records of the words every mask permitted at each row said to each of ``flights`` (places in
        ``order``), each the flight's own: the rows of its sentence, to the row it ended in, and in each column the
        classes of its airport. A record does not change with the other flights of the loop or with the rows drawn
        after the flight ended. The loss reads the same words from it as from the
        speaker's whole record (`train.masked_log_probability` finds a row by its time). One call reads the speaker
        once."""
        flights = list(flights)
        held = [b for b in flights if b not in self.left]
        record = self.speaker.permitted([self._slot[b] for b in held]) if held else None
        place = {b: k for k, b in enumerate(held)}
        out = []
        for b in flights:
            if b in self.left:
                out.append(self.left[b].permitted)
                continue
            k, rows = place[b], len(self._said[b]) - int(self.given[b])         # its said rows (module docstring)
            candidates = len(self.geometries[b].candidates)
            masks = tuple(mask[k: k + 1, :rows, : len(column_words(c, self.words, candidates))].copy()
                          for c, mask in enumerate(record.masks))
            out.append(Permitted(masks, record.time_s[k: k + 1, :rows].copy(), record.own[k: k + 1, :rows].copy(),
                                 record.temperature, record.runway_weight[k: k + 1, :rows].copy(),
                                 record.positions[k: k + 1, :rows].copy(), record.heated))
        return out

    def sentences(self, split: str, flights: Sequence[int] | None = None) -> list[SentenceRows]:
        """Each flight's rows as the loop drew them: the inputs of its observed rows and of each row it
        said to the row it ended in, the words said as the targets — for `train.masked_log_probability` with
        `permitted`, through `batch.collate`; ``split`` the flights' split (a label of the rows); of the flights
        ``flights`` only (places in ``order``, in that order; every flight when not given)."""
        out = []
        for b in range(len(self.flights)) if flights is None else flights:
            inputs = self.left[b].inputs if b in self.left else self._own_inputs(b)
            said = len(self._said[b])
            targets = np.full((self.start + said, len(COLUMNS)), UNCHANGED, dtype=np.int64)
            targets[self.start:] = np.array(self._said[b], dtype=np.int64).reshape(said, len(COLUMNS))
            positions = np.full((self.start + said, len(COLUMNS)), np.nan, dtype=np.float32)
            positions[self.start:] = self.positions(b)
            out.append(SentenceRows(flight_key=self.flights[b]["dataset_id"], airport=self.geometries[b].code,
                                    split=split, first_step=self.start, targets=targets,
                                    target_positions=positions[:, RUNWAY + 1:],
                                    given=int(self.given[b]), **inputs))
        return out

    def _own_inputs(self, flight: int) -> dict[str, np.ndarray]:
        """The inputs of the rows of held ``flight``'s sentence (its own rows from its join tick to the row it ended
        in), by `SentenceRows` field: its candidates only."""
        said, join, k = len(self._said[flight]), int(self.join_ticks[flight]), self._slot[flight]
        rows = self._inputs[join: join + self.start + said]
        slots = len(self.geometries[flight].candidates)
        return {"time_s": np.array([r.time_s[k, 0] for r in rows]), "own": np.stack([r.own[k, 0] for r in rows]),
                "candidates": np.stack([r.candidates[k, 0, :slots] for r in rows]),
                "runway_in_force": np.array([r.runway_in_force[k, 0] for r in rows]),
                "go_around": np.array([r.go_around[k, 0] for r in rows]),
                "heading_in_force": np.stack([r.heading_in_force[k, 0] for r in rows]),
                "words_in_force": np.stack([r.words_in_force[k, 0] for r in rows]),
                "since": np.stack([r.since[k, 0] for r in rows]),
                "positions_in_force": np.stack([r.positions_in_force[k, 0] for r in rows])}

    def _leaving(self, flights: Sequence[int]) -> list[Left]:
        """The records of held ``flights``, no longer flown, as they leave the speaker and the executor. Their
        arrays are read-only: copies and joins share them."""
        out = []
        for b, permitted in zip(flights, self.permitted(flights)):
            k = self._slot[b]
            left = Left(None if self.ended[b] else self.loop.outcome(k), self.states(b), self._own_inputs(b),
                        permitted)
            for value in [left.states, *left.inputs.values(), *permitted.masks, permitted.time_s, permitted.own,
                          permitted.positions]:
                value.flags.writeable = False
            out.append(left)
        return out

    def outcome(self, flight: int) -> Outcome:
        """``flight``'s outcome by the judge (`Loop.outcome`), held or left; refused for a flight the executor is not
        done with (still flown, or ended by the caller)."""
        if flight not in self.left:
            return self.loop.outcome(self._slot[flight])
        if self.left[flight].outcome is None:
            raise ValueError(f"flight {flight} was ended by the caller: it has no judge's outcome")
        return self.left[flight].outcome

    def in_force(self, flight: int) -> Any:
        """The words in force of held ``flight`` (the speaker's, `Speaker.in_force`)."""
        return self.speaker.in_force[self._slot[flight]]

    def copy(self, flights: Sequence[int], device: torch.device | None = None) -> SpeakingLoop:
        """A loop of copies of the flights ``flights`` (places in ``order``, repeats permitted): the start's own copy of
        its flights (`Loop.copy`), the speaker's (`Speaker.copy`), the inputs' (`LoopRows.select`) and every record.
        Flown on with the same numbers, masks and input of the added modules, a copy draws what its original draws and
        flies it within the executor's bound; the loop copied is unchanged. ``device``: the copy's (this loop's when
        not given; a copy may be held in the host's memory and flown on the GPU later). A copy of a flight that left
        has its record."""
        index = list(flights)
        out = object.__new__(SpeakingLoop)
        out.held = self.held[index].copy()
        out.left = {n: self.left[b] for n, b in enumerate(index) if b in self.left}
        out._slot = np.cumsum(out.held) - 1
        slots = self._slot[index][out.held]
        if len(slots):
            out.loop = self.loop.copy(slots, device)
            out.speaker = self.speaker.copy(slots, device)
            out.rows_of = self.rows_of.select(slots, device)
        else:                                       # every flight copied has left: no speaker or executor
            out.loop = out.speaker = out.rows_of = None
        out.order, out.words, out.every, out.start, out.t = [self.order[i] for i in index], self.words, self.every, \
            self.start, self.t
        out.join_ticks = self.join_ticks[index].copy()
        out.given = self.given[index].copy()
        out._given_words = [self._given_words[i] for i in index]          # read only
        out.flights, out.geometries = [self.flights[i] for i in index], [self.geometries[i] for i in index]
        out.finals = [self.finals[i] for i in index]
        out.masks, out.approach_windows = self.masks, [self.approach_windows[i] for i in index]
        out.observed, out.alive, out.ended = self.observed[index].copy(), self.alive[index].copy(), self.ended[index].copy()
        out.current = None if self.current is None else self.current[index].copy()
        out.before = None if self.before is None else self.before[index].copy()
        out._inputs = [RowTensors(*(value[slots] for value in row)) for row in self._inputs] if len(slots) else []
        for name in ("_said", "_positions", "_flown", "_probability", "_word_probability", "_position_log_p",
                     "_truncated", "_permitted",
                     "_forced", "_on_final", "_blocked"):
            setattr(out, name, [list(getattr(self, name)[i]) for i in index])
        return out

    @staticmethod
    def together(parts: Sequence[tuple[SpeakingLoop, Sequence[int]]], device: torch.device, room: int | None,
                 spent: SpeakingLoop | None = None) -> SpeakingLoop:
        """Flights of several loops, each at its own tick, drawn and flown on as one loop (a backward batch's searches
        stepped together), on ``device``: ``parts`` each a loop from its first predicted step
        on and its flights (places in its ``order``, repeats permitted). Each part's clock is moved later by the ticks
        it is behind the latest, its flights' join ticks with it (module docstring: a flight joins the loop at its own
        tick), and the ticks before any flight joined are left out. Each flight keeps what `copy` keeps of it
        (`Loop.together`, `Speaker.together`, `LoopRows.together`) and its own rows: flown on with the same numbers,
        masks and input of the added modules, it draws what it draws in its own loop and flies it within the executor's
        bound. ``room``: the rows its speaker's cache has room for past the rows written (`Speaker.together`);
        ``spent``: a loop among the parts that nothing reads after (the one this loop replaces): its speaker's cache
        freed as it is copied. A flight no longer flown leaves the speaker and the executor here (module docstring): the
        loop keeps its record (`Left`)."""
        index = [np.asarray(list(flights), dtype=np.int64) for _, flights in parts]
        for loop, _ in parts:
            if loop.t < loop.start or (loop.speaker is not None and len(loop.speaker.said_rows) != loop.t - loop.start):
                raise ValueError("a loop goes with others from its first predicted step on, a row said each tick since")
        tick = max(loop.t - int(loop.join_ticks[i].min()) for (loop, _), i in zip(parts, index))
        shifts = [tick - loop.t for loop, _ in parts]
        moved = [(loop, i, shift) for (loop, _), i, shift in zip(parts, index, shifts)]
        first = parts[0][0]
        if len({loop.masks for loop, _ in parts}) != 1:
            raise ValueError(f"loops of several mask contracts are not one: {sorted({loop.masks.name for loop, _ in parts})}")
        out = object.__new__(SpeakingLoop)
        out.masks = first.masks
        # each flight still flown stays in the speaker and the executor; each other one leaves them with its record,
        # made once for a flight joined more than once (each part's records in one call)
        out.held = np.concatenate([loop.held[i] & loop.alive[i] for loop, i, _ in moved])
        records: dict[tuple[int, int], Left] = {}
        for loop, i, _ in moved:
            leaving = sorted({int(b) for b in i if loop.held[b] and not loop.alive[b]} - {b for key, b in records
                                                                                          if key == id(loop)})
            records.update({(id(loop), b): left for b, left in zip(leaving, loop._leaving(leaving))})
            records.update({(id(loop), b): left for b, left in loop.left.items()})
        out.left, n = {}, 0
        for loop, i, _ in moved:
            for b in i:
                if not (loop.held[b] and loop.alive[b]):
                    out.left[n] = records[(id(loop), int(b))]
                n += 1
        out._slot = np.cumsum(out.held) - 1
        kept = [(loop, loop._slot[i[loop.held[i] & loop.alive[i]]], shift) for loop, i, shift in moved]
        kept = [(loop, slots, shift) for loop, slots, shift in kept if len(slots)]
        if kept:
            out.loop = Loop.together([(loop.loop, slots, shift) for loop, slots, shift in kept], device)
            out.speaker = Speaker.together([(loop.speaker, slots, shift) for loop, slots, shift in kept], device, room,
                                           None if spent is None else spent.speaker)
            out.rows_of = LoopRows.together([(loop.rows_of, slots, shift) for loop, slots, shift in kept], device)
        else:                                       # no flight is flown: no speaker or executor
            out.loop = out.speaker = out.rows_of = None
        out.order = [loop.order[b] for loop, i, _ in moved for b in i]
        out.words, out.every, out.start, out.t = first.words, first.every, first.start, tick
        out.join_ticks = np.concatenate([loop.join_ticks[i] + shift for loop, i, shift in moved])
        out.given = np.concatenate([loop.given[i] for loop, i, _ in moved])
        for name in ("flights", "geometries", "finals", "_given_words", "approach_windows"):
            setattr(out, name, [getattr(loop, name)[b] for loop, i, _ in moved for b in i])
        for name in ("alive", "ended"):
            setattr(out, name, np.concatenate([getattr(loop, name)[i] for loop, i, _ in moved]))
        out.observed = _padded([observed for loop, i, _ in moved for observed in loop.observed[i]],
                               max(loop.observed.shape[1] for loop, _, _ in moved))
        out.current = np.concatenate([loop.current[i] for loop, i, _ in moved])
        out.before = np.concatenate([loop.before[i] for loop, i, _ in moved])
        out._inputs = _inputs_together(kept, tick) if kept else []
        for name in ("_said", "_positions", "_flown", "_probability", "_word_probability", "_position_log_p",
                     "_truncated", "_permitted",
                     "_forced", "_on_final", "_blocked"):
            setattr(out, name, [list(getattr(loop, name)[b]) for loop, i, _ in moved for b in i])
        return out

    def said(self, flight: int) -> np.ndarray:
        """``[M, 4]`` the words said to ``flight`` (its place in ``order``) from its first predicted step to the row it
        ended in (or the row said last)."""
        return np.array(self._said[flight], dtype=np.int64).reshape(-1, len(COLUMNS))

    def positions(self, flight: int) -> np.ndarray:
        """``[M, 4]`` the positions said to ``flight`` (its place in ``order``), row by row as `said` gives the words,
        NaN none."""
        return np.array(self._positions[flight], dtype=np.float64).reshape(-1, len(COLUMNS))

    def word_probability(self, flight: int) -> np.ndarray:
        """``[M, 4]`` the probability of each word drawn for ``flight`` (its place in ``order``), row by row as `said`
        gives the words, in the distribution it was drawn from (`Speaker.drawn_probability`: the masks and the
        temperature applied); NaN in a given row (module docstring: nothing was drawn)."""
        return np.array(self._word_probability[flight], dtype=np.float64).reshape(-1, len(COLUMNS))

    def position_log_p(self, flight: int) -> np.ndarray:
        """``[M, 6]`` the log-probabilities as drawn for ``flight`` (its place in ``order``) of each position column's
        "said", then of each one's position, row by row as `said` gives the words (`Speaker.drawn_position_log_p`); NaN
        in a given row."""
        return np.array(self._position_log_p[flight], dtype=np.float64).reshape(-1, 2 * len(POSITION_COLUMNS))

    def truncated_mass(self, flight: int) -> np.ndarray:
        """``[M]`` the altitude position's mixture mass outside [L, U] at each row of ``flight`` (its place in
        ``order``), row by row as `said` gives the words (`Speaker.truncated_mass`); NaN where no new altitude position
        was drawn (a given row, a position held)."""
        return np.array(self._truncated[flight], dtype=np.float64)

    def states(self, flight: int) -> np.ndarray:
        """``[rows, 6]`` ``flight``'s states on the 2 s rows from its row 0: observed before the first predicted step,
        flown from it — to the first row at or after the cycle the executor was done with it in, or to the end of the
        row it was ended in (or the row said last)."""
        if flight in self.left:
            return self.left[flight].states
        flown = self._flown[flight]
        if not self.alive[flight] and not self.ended[flight]:            # done by the executor: to its end
            done = int(self.loop.executor.done_cycle[self._slot[flight]])
            flown = flown[: int(np.ceil((done + 1) / self.loop.row_cycles)) + 1]
        observed = self.observed[flight, : (self.start + int(self.given[flight])) * self.every]
        return np.concatenate((observed, np.array(flown).reshape(-1, self.observed.shape[2])))

    def forced_go_around_rows(self, b: int) -> tuple[int, int]:
        """Flight ``b``'s rows whose go-around was forced, and those where it was due but "go-around" was not permitted
        (`vocabulary.masks.forced`)."""
        forced = self._forced[b]
        return sum(f for f, _ in forced), sum(r for _, r in forced)

    def generated(self, flights: Sequence[int] | None = None) -> list[Generated]:
        """The sentences of ``flights`` (places in ``order``; default every flight), each done by the executor
        (`Generated`, the judge's outcome); a flight still flown, or ended by the caller (its outcome is the caller's:
        `said`, `states`), is refused by name."""
        flights = range(len(self.order)) if flights is None else list(flights)
        open_ = [b for b in flights if self.alive[b] or self.ended[b]]
        if open_:
            raise ValueError(f"flights {open_} are still flown or were ended by the caller: no judge's outcome "
                             f"(`said`, `states`)")
        out = []
        for b in flights:
            outcome = self.outcome(b)               # why it ended: the judge's (the loop has no time-out flag)
            said = self._said[b]
            out.append(Generated(index=self.order[b], given=int(self.given[b]), words=self.said(b),
                                 positions=self.positions(b), states=self.states(b),
                                 outcome=outcome.outcome, crossing=outcome.crossing, timed_out=outcome.outcome == TIMEOUT,
                                 # the go-arounds of its own words: the speaker says an ended flight's rows too
                                 go_arounds=int(sum(row[RUNWAY] == RUNWAY_GO_AROUND for row in said)),
                                 word_probability=self.word_probability(b), position_log_p=self.position_log_p(b),
                                 truncated_mass=self.truncated_mass(b),
                                 go_around_probability=np.array(self._probability[b]),
                                 go_around_permitted=np.array(self._permitted[b], dtype=bool),
                                 on_final=np.array(self._on_final[b], dtype=bool),
                                 blocked={c: np.array([row[c] for row in self._blocked[b]], dtype=bool)
                                          for c in self._blocked[b][0]}))
        return out


def _inputs_together(parts: Sequence[tuple[SpeakingLoop, np.ndarray, int]], length: int) -> list[RowTensors]:
    """The inputs of every tick of a loop of flights together (`SpeakingLoop.together`), ``length`` ticks: ``parts``
    each a loop, its flights held on (their places in its speaker) and its shift; each part's inputs of those flights
    moved by its shift (a tick before its first: no row present); the candidates of every tick padded to the most of
    any (a copy's rows have its own batch's, fewer than those of the batch it was copied from)."""
    rows = [loop._inputs[max(-shift, 0):] for loop, _, shift in parts]
    most = max(r.valid.shape[1] for kept in rows for r in kept)

    def together(name: str) -> np.ndarray:                       # [B, length, ...]: one row a tick
        blocks = []
        for kept, (_, i, _) in zip(rows, parts):
            # the candidates' validity is a tick's [B, K]; every other input a tick's [B, 1, ...]; K padded to the most
            if name == "valid":
                ticks = [v if v.shape[1] == most else np.pad(v, ((0, 0), (0, most - v.shape[1])))
                         for v in (r.valid for r in kept)]
                block = np.stack(ticks, axis=1)[i]
            else:
                ticks = [getattr(r, name) for r in kept]
                if name == "candidates":
                    ticks = [c if c.shape[2] == most else np.pad(c, ((0, 0), (0, 0), (0, most - c.shape[2]), (0, 0)))
                             for c in ticks]
                block = np.concatenate(ticks, axis=1)[i]
            blocks.append(np.pad(block, [(0, 0), (length - block.shape[1], 0)] + [(0, 0)] * (block.ndim - 2)))
        return np.concatenate(blocks)

    values = {name: together(name) for name in RowTensors._fields}
    return [RowTensors(*(value[:, t] if name == "valid" else value[:, t: t + 1] for name, value in values.items()))
            for t in range(length)]


def _padded(observed: Sequence[np.ndarray], rows: int) -> np.ndarray:
    """``[B, rows, 6]``: each flight's observed rows, NaN past its own (a row no read reaches: module docstring)."""
    out = np.full((len(observed), rows, len(STATE_COLUMNS)), np.nan, dtype=np.result_type(*observed))
    for b, own in enumerate(observed):
        out[b, : len(own)] = own
    return out


def _on_cpu(rows: RowTensors) -> RowTensors:
    """A row's inputs as numpy arrays on the CPU (the loop keeps every row's for `SpeakingLoop.sentences`)."""
    return RowTensors(*(value.detach().cpu().numpy() for value in rows))
