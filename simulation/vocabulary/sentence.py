"""Instructions → the instruction sequence (the sentence): one instruction (a row of four words, one value for each
primitive) per step.

Step 0 carries a concrete word in every column; every later step writes a word only where an instruction was issued,
"unchanged" elsewhere. A word equal to the column's last word is not an instruction and is dropped (so is a second
copy of one word in one step) — in the runway column the last word is "go-around" while one is in force, so the runway
said again after it is kept; in the heading column a word is its absolute track (its class under the course of the
runway in force at its row), so after a change of course the class in force is said again. Two different
instructions of one column in one step — checked on the full list, before anything is dropped — refuse the flight, and
so does any row the grammar refuses (`vocabulary.grammar.apply`; the words are observed, so rule 3 is read with no
reach), an incomplete step 0 included, and an instruction outside the sentence's rows.

POSITIONS (`vocabulary.positions`). Each word of a numbered column carries the value it was read from
(`Instruction.measured`); its position is that value's place in its class's band (`Words.band_position`). A word whose
class is the class in force (in the heading column: whose class says the track the class in force says) writes its
position alone when that differs from the position in force, and nothing when it does not; a word of another class
writes the class and its position. The sentence is the classes and the positions; both are checked
(`check_positions`).

Design: vocabulary.md §3.1, §3.3, §4.7 (D48, D58).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from dataclasses import replace

from vocabulary.grammar import NO_REACH, Ungrammatical, apply
from vocabulary.positions import SAME_POSITION, check_positions, no_positions
from vocabulary.records import Instruction, Refused
from vocabulary.words import ALTITUDE, COLUMNS, HEADING, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED, Words, same_track


def assemble(n_rows: int, instructions: list[Instruction], words: Words,
             courses_deg: Sequence[float]) -> tuple[np.ndarray, np.ndarray, list[Instruction]]:
    """The sentence of ``instructions`` (module docstring): its classes, its positions and the words kept (each with its
    position); ``courses_deg`` the candidates' courses, by candidate."""
    issued: dict[tuple[int, int], int] = {}
    for item in instructions:
        if not 0 <= item.row < n_rows:
            raise Refused("instruction outside the sentence", f"{COLUMNS[item.column]} at row {item.row} of {n_rows}")
        cell = (item.row, item.column)
        if cell in issued and issued[cell] != item.value:
            raise Refused("two instructions in one step",
                          f"{COLUMNS[item.column]} at row {item.row}: {issued[cell]} and {item.value}")
        issued[cell] = item.value
    missing = [COLUMNS[c] for c in range(len(COLUMNS)) if (0, c) not in issued]
    if missing:                              # a heading word reads the course of the runway and the track in force
        raise Refused("first step incomplete", f"no word for {missing}")
    grid = np.full((n_rows, len(COLUMNS)), UNCHANGED, dtype=np.int16)
    positions = no_positions(n_rows)
    last: list[int | None] = [None] * len(COLUMNS)
    held = [np.nan] * len(COLUMNS)              # the position in force of each column
    track: float | None = None                  # the track the heading class in force says (its class's own)
    runway = issued[(0, RUNWAY)]
    kept: list[Instruction] = []
    done: set[tuple[int, int]] = set()
    for item in sorted(instructions, key=lambda i: (i.row, i.column)):   # the runway column comes first in a row
        if item.column == RUNWAY and item.value != RUNWAY_GO_AROUND:
            runway = item.value
        if (item.row, item.column) in done:
            continue
        done.add((item.row, item.column))
        position = (math.nan if item.column == RUNWAY
                    else words.band_position(item.column, item.value, item.measured))
        if item.column == RUNWAY:
            same = item.row > 0 and last[RUNWAY] == item.value
        elif item.column == HEADING:
            said = words.heading_track_deg(item.value, courses_deg[runway])
            same = item.row > 0 and same_track(said, track)
            track = said
        else:
            same = item.row > 0 and last[item.column] == item.value
        if same and (math.isnan(position) or abs(position - held[item.column]) <= SAME_POSITION):
            continue
        if not same:
            grid[item.row, item.column] = item.value
            last[item.column] = item.value
        positions[item.row, item.column] = position
        held[item.column] = position
        kept.append(replace(item, position=position))
    check_grammar(grid, positions, words, len(courses_deg))
    check_positions(grid, positions)
    return grid, positions, kept


def check_grammar(grid: np.ndarray, positions: np.ndarray, words: Words, n_candidates: int) -> None:
    """Every row of ``grid`` through the grammar, rule 3 with no bound on the altitude targets said (``positions``'
    altitude column: the observed words of a labelled sentence); a refusal names the row."""
    for row in range(len(grid)):
        try:
            in_force = apply(None if row == 0 else in_force, grid[row], words, n_candidates,
                             float(positions[row, ALTITUDE]), NO_REACH)
        except Ungrammatical as error:
            raise Refused(error.reason, f"row {row}: {error.detail}") from None
