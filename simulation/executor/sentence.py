"""Which value of each primitive (the word of each column) is in force at each control cycle: the instructions in force.

An instruction sequence (a sentence) is a grid of steps (its ROW INTERVAL ``step_s`` apart: the data's 2 s, or a coarser
Δ of the row-interval ablation) × the four primitives (columns); a cell holds a word or `UNCHANGED`. The word in force
at a SENTENCE TIME is the last one written in its column at or before it — step 0 writes every column. The runway column
gives two things: the RUNWAY IN FORCE R, its last candidate (a go-around does not change it), and the GO-AROUND STATE G,
true while its last word is "go-around". A heading word is relative to the course of R; the lateral law turns it into a
track when it hears it (`lateral`). A word is heard when it is said and says the value one step later (step targets):
the vocabulary's own meaning, and the executor takes nothing else. After the sentence's last step every word stays in force. `Sentences.at` looks the words
up at any sentence time.

POSITIONS (`vocabulary.positions`). Beside its classes a sentence has positions (``[N, 4]``, NaN where none is said): a
word of a numbered column flies lower + p · width of its class's band (`vocabulary.words` THE BANDS), p the column's
position in force. A position said alone under an unchanged class is a new word for the laws: the column's
``issued_step`` moves to its step, so the law flies to the new value as it would to a new class.

A sentence is said on its own rows: a cycle's sentence time is the time flown, and every word is heard once a
step, on the cycle that starts its row — a heading word says where the track is one step after the row it is heard at,
and the judge reads the flown track at rows (`judge.words_said`).

Design: vocabulary.md §3, §5.2 (D57, D58); multi_control.md §6.5 (D232).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np
import torch

from vocabulary.positions import check_positions, positions_in_force
from vocabulary.records import Refused
from vocabulary.words import ALTITUDE, ANGLE_CLASSES, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, SPEED, UNCHANGED, Words

#: A sentence time this close below a row's start (in rows) is read as that row: float round-off.
ROW_ROUNDING = 1e-9


def row_at(seconds, step_s: float):
    """The sentence row a sentence time falls in (torch or numpy) — the one reading of it the executor's lookup
    (`Sentences.at`) and the judge's filing of a word (`judge.words_said`) share."""
    scaled = seconds / step_s + ROW_ROUNDING
    return torch.floor(scaled).long() if isinstance(scaled, torch.Tensor) else np.floor(scaled).astype(np.int64)


@dataclass(frozen=True)
class WordsNow:
    """The words in force at one control cycle, ``[B]`` each.

    ``issued_step`` is ``[B, 4]``: the step each column's word in force was written at, so a law can tell a new
    word from the one it was already flying (two words may carry the same value); the runway column's is its last
    word's, "go-around" included."""

    runway: torch.Tensor          # long, the runway in force R (a candidate index)
    go_around: torch.Tensor       # bool, the go-around state G
    heading_rel_deg: torch.Tensor  # the heading word's track relative to the course of R, (−180, 180]
    angle_deg: torch.Tensor       # an angle class's path angle (ground, descending positive); NaN under a level class
    level_m: torch.Tensor         # a level class's level T above the airport elevation E; NaN under an angle class
                                  # (`Words`, THE TWO KINDS)
    speed_mps: torch.Tensor       # the speed target: a ground speed, or an indicated airspeed under an air frame
    issued_step: torch.Tensor     # long [B, 4]


class Seed(NamedTuple):
    """The words in force before step 0 of a flight taken over (`Spoken`'s): a class in every column, a candidate in the
    runway column, and their positions (NaN in the runway column)."""

    words: np.ndarray
    positions: np.ndarray


def seeded(grid: np.ndarray, positions: np.ndarray, seed: Seed | None) -> tuple[np.ndarray, np.ndarray]:
    """``grid`` and its ``positions`` as the executor hears them under ``seed`` (None: no seed): step 0 written over the
    seed — the seed's class and position where step 0 says no class; the seed's class and step 0's position where step
    0 says a position alone."""
    if seed is None:
        return grid, positions
    words = np.asarray(seed.words, dtype=np.int64)
    if (words == UNCHANGED).any() or words[RUNWAY] < 0:
        raise ValueError("a seed is a word in every column, a candidate in the runway column")
    heard, said = np.array(grid, dtype=np.int64), np.array(positions, dtype=np.float64)
    keep = heard[0] == UNCHANGED
    said[0] = np.where(keep & np.isnan(said[0]), seed.positions, said[0])
    heard[0] = np.where(keep, words, heard[0])
    return heard, said


def runway_in_force(grid: np.ndarray, seed: Seed | None = None) -> np.ndarray:
    """``[N]`` the runway in force at each step of ``grid``: the runway column's last candidate at or before it; before
    the first, the seed's (a go-around said at a taken-over flight's step 0 keeps the seed's runway in force, as
    `Spoken` does); with no seed, step 0's."""
    candidate = np.maximum.accumulate(np.where(grid[:, RUNWAY] >= 0, np.arange(len(grid)), 0))
    runway = np.asarray(grid[candidate, RUNWAY], dtype=np.int64)
    if seed is not None and grid[0, RUNWAY] < 0:
        runway = np.where(grid[candidate, RUNWAY] < 0, int(seed.words[RUNWAY]), runway)
    return runway


def filled(grid: np.ndarray, positions: np.ndarray, words: Words, seed: Seed | None = None
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(value, position, issued_step, runway)`` per step: each column's last class and last position written at or
    before each step, the step the later of the two was written at, and the runway in force (`runway_in_force`).
    ``seed``: the words in force before step 0 of a flight taken over (`seeded`), as `Spoken` hears its first step;
    None: step 0 writes every column itself. The positions are checked (`vocabulary.positions.check_positions`)."""
    grid, positions = seeded(grid, positions, seed)
    if (grid[0] == UNCHANGED).any() or (grid[0, RUNWAY] < 0 and seed is None):
        raise ValueError("a sentence's step 0 must write every column, a candidate in the runway column")
    check_positions(grid, positions)
    written = (grid != UNCHANGED) | ~np.isnan(positions)
    steps = np.where(written, np.arange(len(grid))[:, None], 0)
    issued = np.maximum.accumulate(steps, axis=0)
    classes = np.maximum.accumulate(np.where(grid != UNCHANGED, np.arange(len(grid))[:, None], 0), axis=0)
    return (np.take_along_axis(grid, classes, axis=0), positions_in_force(grid, positions), issued,
            runway_in_force(grid, seed))


class LawBands(NamedTuple):
    """Each numbered column's bands by class as the laws read them, float64 (the one table of them, read by the batch's
    `WordTables` and the single flight's `single.Sentence`): ``lower`` and ``width`` each ``(heading, level, speed)``
    (`Words.lower`, `Words.width`)."""

    lower: tuple[np.ndarray, np.ndarray, np.ndarray]
    width: tuple[np.ndarray, np.ndarray, np.ndarray]


#: The columns `LawBands` holds, in its order.
LAW_COLUMNS = (HEADING, ALTITUDE, SPEED)


def law_bands(words: Words) -> LawBands:
    """`LawBands` of the vocabulary ``words``."""
    return LawBands(lower=tuple(np.asarray(words.lower[c], dtype=np.float64) for c in LAW_COLUMNS),
                    width=tuple(np.asarray(words.width[c], dtype=np.float64) for c in LAW_COLUMNS))


def band_values(lower, width, position):
    """lower + p · width (torch or numpy)."""
    return lower + position * width


def altitude_values(altitude_class, value):
    """(angle_deg, level_m): the altitude word's ``value`` (its band value, `band_values`) as an angle under an angle
    class, as a level under a level class, NaN in the other (``[B]`` tensors, or one flight's scalars)."""
    if isinstance(value, torch.Tensor):
        level = altitude_class >= ANGLE_CLASSES
        nan = torch.full_like(value, math.nan)
        return torch.where(level, nan, value), torch.where(level, value, nan)
    return (math.nan, value) if altitude_class >= ANGLE_CLASSES else (value, math.nan)


def heading_wrapped(relative):
    """A relative heading in (−180°, 180°] (a band of the opposite class reaches past 180°)."""
    return relative - 360.0 * (relative > 180.0)


class WordTables:
    """Each column's word values as the laws read them (relative headings, altitudes, speeds), and a step's
    words in force → `WordsNow` — shared by whole sentences (`Sentences`) and sentences said a step at a time
    (`Spoken`)."""

    def __init__(self, words: Words, *, device: torch.device) -> None:
        self.words = words
        bands = law_bands(words)
        self.lower = [torch.as_tensor(v, device=device) for v in bands.lower]
        self.width = [torch.as_tensor(v, device=device) for v in bands.width]

    def now(self, value: torch.Tensor, position: torch.Tensor, issued: torch.Tensor, runway: torch.Tensor) -> WordsNow:
        """``value`` / ``position`` / ``issued``: ``[B, 4]``, the class and the position in force per column and the
        step the later was written at; ``runway`` ``[B]`` the runway in force."""
        heading, altitude, speed = (
            band_values(lower[value[:, column]], width[value[:, column]], position[:, column])
            for lower, width, column in zip(self.lower, self.width, LAW_COLUMNS))
        angle, level = altitude_values(value[:, ALTITUDE], altitude)
        return WordsNow(
            runway=runway, go_around=value[:, RUNWAY] == RUNWAY_GO_AROUND, heading_rel_deg=heading_wrapped(heading),
            angle_deg=angle, level_m=level, speed_mps=speed, issued_step=issued)


class Sentences:
    """A batch's sentences (``grids``: each ``[N_i, 4]``, a word grid of rows ``step_s`` apart, and its ``positions``;
    ``seeds``: each one's words in force before its row 0 when taken over, `filled`'s, None for none), looked up at any
    sentence time."""

    def __init__(self, grids: Sequence[np.ndarray], positions: Sequence[np.ndarray], words: Words, *, step_s: float,
                 device: torch.device, seeds: Sequence[Seed | None] | None = None) -> None:
        self.words, self.step_s = words, step_s
        width = max(len(grid) for grid in grids)
        value = np.zeros((len(grids), width, len(COLUMNS)), dtype=np.int64)
        position = np.full((len(grids), width, len(COLUMNS)), np.nan)
        issued = np.zeros((len(grids), width, len(COLUMNS)), dtype=np.int64)
        runway = np.zeros((len(grids), width), dtype=np.int64)
        seeds = [None] * len(grids) if seeds is None else seeds
        if len(seeds) != len(grids) or len(positions) != len(grids):
            raise ValueError(f"{len(seeds)} seeds and {len(positions)} positions for {len(grids)} sentences")
        for flight, (grid, said, seed) in enumerate(zip(grids, positions, seeds)):
            v, p, i, r = filled(np.asarray(grid, dtype=np.int64), np.asarray(said, dtype=np.float64), words, seed)
            n = len(grid)
            value[flight, :n], position[flight, :n], issued[flight, :n], runway[flight, :n] = v, p, i, r
            value[flight, n:], position[flight, n:], issued[flight, n:], runway[flight, n:] = v[-1], p[-1], i[-1], r[-1]
        self.value = torch.as_tensor(value, device=device)
        self.position = torch.as_tensor(position, device=device)
        self.issued = torch.as_tensor(issued, device=device)
        self.runway = torch.as_tensor(runway, device=device)
        self.rows = torch.as_tensor([len(grid) for grid in grids], device=device)
        self.tables = WordTables(words, device=device)

    def at(self, heard_s: torch.Tensor) -> WordsNow:
        """The words in force at each flight's sentence time ``[B]`` — the one of the last cycle that started a row
        (module docstring)."""
        batch = torch.arange(len(self.rows), device=self.rows.device)
        row = torch.minimum(row_at(heard_s, self.step_s).clamp(min=0), self.rows - 1)
        return self.tables.now(self.value[batch, row], self.position[batch, row], self.issued[batch, row],
                               self.runway[batch, row])


class Spoken:
    """Sentences said a step at a time (a closed loop: the speaker says a step, the executor flies it). `say` writes
    the next step's words — the first step every column, each later one a word or `UNCHANGED` per column — and `at`
    reads the words in force as `Sentences.at` does: the executor always hears the step just said.

    A multi-aircraft batch (``start_step``, the executor's ``start_cycle`` in steps) gives each flight its own first
    step: before it nothing said for the flight counts, at it every column must be written, and its words are issued at
    its own steps; `sentences` hands each flight's steps from its own first.

    A flight taken over (an aircraft airborne at the window's start) has a ``seed``: the words in force before its first
    step, one in every column, a candidate in the runway column. Its first step is the seed with the columns said at
    that step written over it, heard as its first step; a go-around may be said there, the seed's runway staying in
    force. A flight without a seed (its row of ``seed`` `UNCHANGED`, and every flight when no seed is given) writes
    every column at its first step itself. A seed's ``positions`` are its classes' positions (`Seed`, ``[B, 4]``).

    Each step says positions beside its classes (module docstring, POSITIONS; `vocabulary.positions`): ``[B, 4]``,
    NaN where none is said."""

    def __init__(self, batch: int, words: Words, *, step_s: float, device: torch.device,
                 start_step: np.ndarray | None = None, seed: Seed | None = None) -> None:
        self.step_s, self.device = step_s, device
        self.words = words
        self.tables = WordTables(words, device=device)
        self.value = torch.zeros((batch, len(COLUMNS)), dtype=torch.long, device=device)
        self.position = torch.full((batch, len(COLUMNS)), math.nan, dtype=torch.float64, device=device)
        self.issued = torch.zeros((batch, len(COLUMNS)), dtype=torch.long, device=device)
        self.runway = torch.zeros(batch, dtype=torch.long, device=device)
        self.start = (np.zeros(batch, dtype=np.int64) if start_step is None
                      else np.asarray(start_step, dtype=np.int64))
        if (self.start < 0).any():
            raise ValueError("a flight's start step is negative")
        self.staggered = bool((self.start != 0).any())
        #: [B, 4] each flight's words in force before its first step (`UNCHANGED`: none, class docstring)
        self.seed = (np.full((batch, len(COLUMNS)), UNCHANGED, dtype=np.int64) if seed is None
                     else np.asarray(seed.words, dtype=np.int64))
        self.seed_positions = (np.full((batch, len(COLUMNS)), np.nan) if seed is None
                               else np.asarray(seed.positions, dtype=np.float64))
        if self.seed.shape != (batch, len(COLUMNS)) or self.seed_positions.shape != self.seed.shape:
            raise ValueError(f"a seed of shape {self.seed.shape} for {batch} flights of {len(COLUMNS)} columns")
        with_seed = (self.seed != UNCHANGED).any(axis=1)
        if not ((self.seed[with_seed] != UNCHANGED).all() and (self.seed[with_seed, RUNWAY] >= 0).all()):
            raise ValueError("a seed is a word in every column, a candidate in the runway column, for each flight seeded")
        self.runway[torch.as_tensor(with_seed, device=device)] = torch.as_tensor(self.seed[with_seed, RUNWAY],
                                                                                 device=device)
        self.grid: list[np.ndarray] = []             # the steps said, each [B, 4] (UNCHANGED where nothing)
        self.said_positions: list[np.ndarray] = []   # their positions, each [B, 4] (NaN where none)

    @property
    def steps(self) -> int:
        """Steps said, from the batch's first."""
        return len(self.grid)

    def take(self, flights: np.ndarray, device: torch.device | None = None) -> Spoken:
        """A copy of the flights ``flights`` (``[K]``, repeats permitted): the words they were said, in force and
        when each was issued (`Executor.take`'s, for the words), on ``device`` (this one's when not given)."""
        out = copy.copy(self)
        index = torch.as_tensor(flights, dtype=torch.long, device=self.device)
        if device is not None and torch.device(device) != torch.device(self.device):
            out.device = torch.device(device)
            out.tables = WordTables(self.tables.words, device=out.device)
        out.value, out.position, out.issued, out.runway = (
            rows[index].clone().to(out.device) for rows in (self.value, self.position, self.issued, self.runway))
        out.start = self.start[flights].copy()
        out.staggered = bool((out.start != 0).any())
        out.seed = self.seed[flights].copy()
        out.seed_positions = self.seed_positions[flights].copy()
        out.grid = [row[flights].copy() for row in self.grid]
        out.said_positions = [row[flights].copy() for row in self.said_positions]
        return out

    @staticmethod
    def together(parts: Sequence[tuple[Spoken, np.ndarray, int]], device: torch.device) -> Spoken:
        """Flights of several `Spoken` as one multi-aircraft batch (`Executor.together`'s, for the words), on
        ``device``: ``parts`` each one, its flights (repeats permitted) and the steps its clock moves later by (below 0:
        its first steps, before any of its flights' first, are left out), so that every part is at one step. Each
        flight keeps what `take` keeps, its first step moved with its part."""
        steps = {spoken.steps + shift for spoken, _, shift in parts}
        if len(steps) != 1:
            raise ValueError(f"the parts' clocks, moved, are at the steps {sorted(steps)}, not one")
        (length,) = steps
        first = parts[0][0]
        out = copy.copy(first)
        out.device = torch.device(device)
        if out.device != torch.device(first.device):
            out.tables = WordTables(first.tables.words, device=out.device)
        index = [np.asarray(flights, dtype=np.int64) for _, flights, _ in parts]
        out.value, out.position, out.issued, out.runway = (
            torch.cat([getattr(s, name)[torch.as_tensor(i, device=s.device)].to(out.device)
                       for (s, _, _), i in zip(parts, index)]) for name in ("value", "position", "issued", "runway"))
        out.start = np.concatenate([s.start[i] + shift for (s, _, shift), i in zip(parts, index)])
        if (out.start < 0).any():
            raise ValueError("a part's steps left out are a flight's own")
        out.staggered = bool((out.start != 0).any())
        out.seed = np.concatenate([s.seed[i] for (s, _, _), i in zip(parts, index)])
        out.seed_positions = np.concatenate([s.seed_positions[i] for (s, _, _), i in zip(parts, index)])
        for name, nothing, dtype in (("grid", UNCHANGED, np.int64), ("said_positions", np.nan, np.float64)):
            blocks = []
            for (s, _, shift), i in zip(parts, index):      # each part's steps moved by its shift (before: none said)
                rows = getattr(s, name)
                kept = np.stack(rows)[:, i][max(-shift, 0):] if rows else np.zeros((0, len(i), len(COLUMNS)), dtype)
                blocks.append(np.concatenate((np.full((length - len(kept), len(i), len(COLUMNS)), nothing), kept)))
            setattr(out, name, list(np.concatenate(blocks, axis=1)) if length else [])
        return out

    def say(self, row: np.ndarray, positions: np.ndarray) -> None:
        """The next step's words, ``[B, 4]``, and their positions (``[B, 4]``, NaN where none is said); a flight's first
        step must write every column, over its seed (class docstring), and before it what is said for the flight is
        not its own. The positions are checked against the classes said and in force (`vocabulary.positions`)."""
        row, positions = np.asarray(row, dtype=np.int64), np.array(positions, dtype=np.float64)
        if positions.shape != row.shape:
            raise ValueError(f"positions of shape {positions.shape} for words of shape {row.shape}")
        if self.staggered:
            started = (self.start <= self.steps)[:, None]
            row, positions = np.where(started, row, UNCHANGED), np.where(started, positions, np.nan)
            first = self.start == self.steps
            own = torch.as_tensor(self.steps - self.start, device=self.device)[:, None].expand_as(self.issued)
        else:
            first = np.full(len(row), not self.grid)
        keep = first[:, None] & (row == UNCHANGED)
        positions = np.where(keep & np.isnan(positions), self.seed_positions, positions)
        row = np.where(keep, self.seed, row)
        if not ((row[first] != UNCHANGED).all() and ((row[first, RUNWAY] >= 0) | (self.seed[first, RUNWAY] >= 0)).all()):
            raise ValueError("a sentence's step 0 must write every column, a candidate in the runway column")
        try:
            check_positions(row, positions, first_row=False)
        except Refused as error:
            raise ValueError(f"positions refused: {error}") from None
        written = torch.as_tensor((row != UNCHANGED) | ~np.isnan(positions), device=self.device)
        said = torch.as_tensor(~np.isnan(positions), device=self.device)
        words = torch.as_tensor(row, device=self.device)
        self.runway = torch.where(words[:, RUNWAY] >= 0, words[:, RUNWAY], self.runway)
        classes = torch.as_tensor(row != UNCHANGED, device=self.device)
        self.value = torch.where(classes, words, self.value)
        # a class said starts its own position
        self.position = torch.where(said | classes, torch.as_tensor(positions, device=self.device), self.position)
        self.issued = torch.where(written, own if self.staggered else torch.full_like(self.issued, self.steps),
                                  self.issued)
        self.grid.append(row)
        self.said_positions.append(positions)

    def at(self, heard_s: torch.Tensor) -> WordsNow:
        """The words in force; ``heard_s`` each flight's own sentence time (a flight that has not started: anything)."""
        rows = row_at(heard_s, self.step_s)
        if not self.staggered:
            if bool((rows != self.steps - 1).any()):
                raise ValueError(f"heard at rows {sorted(set(rows.tolist()))}, but the step just said is {self.steps - 1}")
            return self.tables.now(self.value, self.position, self.issued, self.runway)
        expected = torch.as_tensor(self.steps - 1 - self.start, device=rows.device)
        started = expected >= 0
        if bool((rows != expected)[started].any()):
            raise ValueError(f"heard at rows {sorted(set(rows[started].tolist()))}, but the steps just said are "
                             f"{sorted(set(expected[started].tolist()))}")
        return self.tables.now(self.value, self.position, self.issued, self.runway)

    def sentences(self) -> np.ndarray:
        """``[B, steps, 4]``: every step said, each flight's from its own first (a later starter's last steps
        `UNCHANGED`)."""
        return self._own(self.grid, UNCHANGED)

    def positions(self) -> np.ndarray:
        """``[B, steps, 4]``: the positions of `sentences` (NaN where none is said)."""
        return self._own(self.said_positions, np.nan)

    def _own(self, steps: list[np.ndarray], nothing: float) -> np.ndarray:
        grid = np.stack(steps, axis=1)
        if not self.staggered:
            return grid
        out = np.full_like(grid, nothing)
        for flight, start in enumerate(self.start):
            own = max(grid.shape[1] - int(start), 0)               # none yet for a flight still to start
            out[flight, :own] = grid[flight, grid.shape[1] - own:]
        return out
