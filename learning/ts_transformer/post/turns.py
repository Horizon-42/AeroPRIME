"""How often an aircraft turns back: the reversals of its heading, bank and flight path angle, counted on a drawn
instruction sequence (a sentence) and on a flown track. The window loop records them for each commanded aircraft, and
the reversal term of the multi-aircraft post-training reward reads them.

Design: post_training.md §2 (D214); multi_control.md §2 (D260).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from labeller.artefact import STATE_COLUMNS
from vocabulary.envelope import bank_deg_from_turn_rate
from vocabulary.words import ANGLE, HEADING, RUNWAY, RUNWAY_GO_AROUND, UNCHANGED, Words


#: Banks at or below this (deg) are ignored when counting bank reversals: the small rolls while a heading is held are
#: not reversals.
BANK_FLOOR_DEG = 3.0


@dataclass(frozen=True)
class Turns:
    """The reversal counts of one aircraft, with the spans they are counted over.

    - ``heading_reversals``: heading instructions that turn the opposite way to the previous heading instruction
      (`heading_reversals`), counted over ``spoken_s`` (the instruction steps drawn times the step interval Δ).
    - ``bank_reversals``: changes of the bank's side (`bank_reversals`), counted over ``flown_s`` (the time flown from
      the first predicted step).
    - ``angle_reversals``: flight path instructions that change the nominal angle in the opposite direction to the
      previous flight path instruction (`angle_reversals`), counted over ``spoken_s``."""

    heading_reversals: int
    spoken_s: float
    bank_reversals: int
    flown_s: float
    angle_reversals: int


def heading_reversals(words: np.ndarray, n_heading: int) -> int:
    """Thesis: n_hdg (design symbols.md).

    The number of heading instructions in the drawn rows ``words [M, 5]`` that turn the opposite way to the
    previous heading instruction. A turn is the change of heading class taken the short way round. A runway instruction
    (a runway or a go-around) resets the comparison, so the next heading instruction is not compared with the one
    before it: the heading classes after it are relative to another course. Reversals counted so far are kept."""
    count, turn, last = 0, 0, None
    for row in np.asarray(words):
        if row[RUNWAY] != UNCHANGED:
            turn, last = 0, None
        if row[HEADING] == UNCHANGED:
            continue
        if last is not None:
            change = (int(row[HEADING]) - last + n_heading // 2) % n_heading - n_heading // 2
            if change != 0:
                count += int(turn != 0 and (change > 0) != (turn > 0))
                turn = change
        last = int(row[HEADING])
    return count


def angle_reversals(words: np.ndarray, vocabulary: Words) -> int:
    """Thesis: n_fpa (design symbols.md).

    The number of flight path instructions in the drawn rows ``words [M, 5]`` that change the nominal angle in the
    opposite direction to the previous flight path instruction. Nominal angles are `Words.angle_deg`'s: level 0, the
    descent classes positive, the climb negative. A go-around instruction resets the comparison, since the approach
    after it is a new one. Reversals counted so far are kept."""
    count, turn, last = 0, 0.0, None
    for row in np.asarray(words):
        if row[RUNWAY] == RUNWAY_GO_AROUND:
            turn, last = 0.0, None
        if row[ANGLE] == UNCHANGED:
            continue
        angle = vocabulary.angle_deg(int(row[ANGLE]))
        if last is not None and angle != last:
            change = angle - last
            count += int(turn != 0.0 and (change > 0.0) != (turn > 0.0))
            turn = change
        last = angle
    return count


def bank_deg(states: np.ndarray, row_s: float) -> np.ndarray:
    """The bank between each two consecutive 2 s rows of ``states [rows, 6]`` (`STATE_COLUMNS`), deg, right positive.
    It is the coordinated bank for the track rate at the mean ground speed of the two rows (`bank_deg_from_turn_rate`),
    so an observed and a flown track are measured the same way."""
    track = states[:, STATE_COLUMNS.index("track_deg")]
    speed = states[:, STATE_COLUMNS.index("ground_speed_mps")]
    rate = ((np.diff(track) + 180.0) % 360.0 - 180.0) / row_s
    return np.sign(rate) * bank_deg_from_turn_rate(rate, (speed[1:] + speed[:-1]) / 2.0)


def bank_reversals(states: np.ndarray, row_s: float) -> int:
    """The number of times the bank changes side over the 2 s rows of ``states [rows, 6]`` (`bank_deg`), counting
    only the rows whose bank is above `BANK_FLOOR_DEG`."""
    bank = bank_deg(states, row_s)
    sides = np.sign(bank[np.abs(bank) > BANK_FLOOR_DEG])
    return int((sides[1:] != sides[:-1]).sum())
